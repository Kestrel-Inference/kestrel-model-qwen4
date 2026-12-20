// SPDX-License-Identifier: Apache-2.0

//! Quantized host-store loading helpers for safetensors and GGUF Qwen4
//! checkpoints. Kept separate from the resident weight loaders so both paths
//! stay within source-file size bounds.

use kestrel_backend::PreparedWeight;
use kestrel_quant::NativeQuantFormat;
use kestrel_weights::{GgufQuantType, WeightReader};

use super::OffloadLoad;
use super::format::MatrixFormat;
use super::nvfp4::{
    concat_nvfp4_payload, detect_packed_nvfp4, read_nvfp4_linear_parts, read_nvfp4_linear_payload,
    read_packed_nvfp4_payload,
};
use super::store::{MatrixLocation, OffloadedExpert};
use crate::ModelError;
use crate::device::to_u64 as dim_u64;
use crate::error::weight_error;
use crate::qwen4::config::Qwen4TextConfig;
use crate::qwen4::gguf_load::{GgufLoader, reserve_weights};
use crate::qwen4::gguf_tensor::RawTensorReader;
use crate::qwen4::state::{MoeWeights, RoutedExperts};
use crate::qwen4::weights::merge_gate_up_names;

fn require_shape(reader: &WeightReader, name: &str, expected: &[u64]) -> Result<(), ModelError> {
    let shape = reader.shape(name).map_err(weight_error)?;
    if shape != expected {
        return Err(ModelError::Weights(format!(
            "tensor '{name}' has shape {shape:?}, expected {expected:?}"
        )));
    }
    Ok(())
}

fn reused_layer(
    target: &OffloadLoad,
    layer_idx: usize,
    experts: usize,
) -> Result<Option<Vec<OffloadedExpert>>, ModelError> {
    let Some(descriptors) = target.reused_layer(layer_idx) else {
        return Ok(None);
    };
    if descriptors.len() != experts {
        return Err(ModelError::Weights(format!(
            "reused expert pack layer {layer_idx} has {} experts, expected {experts}",
            descriptors.len()
        )));
    }
    Ok(Some(descriptors))
}

fn read_f32_tensor(
    reader: &WeightReader,
    name: &str,
    rows: u64,
    cols: u64,
) -> Result<Vec<f32>, ModelError> {
    require_shape(reader, name, &[rows, cols])?;
    let values = reader.read_f32(name).map_err(weight_error)?;
    let expected = rows
        .checked_mul(cols)
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(|| ModelError::Weights(format!("tensor '{name}' element count overflows")))?;
    if values.len() != expected {
        return Err(ModelError::Weights(format!(
            "tensor '{name}' has {} values, expected {expected}",
            values.len()
        )));
    }
    Ok(values)
}

fn read_concat_rows_f32(
    reader: &WeightReader,
    first: &str,
    second: &str,
    rows_per: u64,
    cols: u64,
) -> Result<Vec<f32>, ModelError> {
    let first_values = read_f32_tensor(reader, first, rows_per, cols)?;
    let second_values = read_f32_tensor(reader, second, rows_per, cols)?;
    let total = first_values
        .len()
        .checked_add(second_values.len())
        .ok_or_else(|| ModelError::Weights("concatenated expert values overflow".to_string()))?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(total)
        .map_err(|_| ModelError::Backend("failed to allocate expert gate/up values".to_string()))?;
    values.extend_from_slice(&first_values);
    values.extend_from_slice(&second_values);
    Ok(values)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
pub(crate) fn load_offloaded_hf_experts_per_expert(
    config: &Qwen4TextConfig,
    reader: &WeightReader,
    target: &OffloadLoad,
    mlp: &str,
    layer_idx: usize,
    experts: usize,
    intermediate: u64,
    hidden: u64,
) -> Result<Vec<OffloadedExpert>, ModelError> {
    let two_intermediate = intermediate
        .checked_mul(2)
        .ok_or_else(|| ModelError::Config("2 * moe_intermediate_size overflows".to_string()))?;
    if let Some(descriptors) = reused_layer(target, layer_idx, experts)? {
        return Ok(descriptors);
    }
    let formats = target.formats_for_layer(layer_idx)?;
    let mut out = Vec::new();
    out.try_reserve_exact(experts)
        .map_err(|_| ModelError::Backend("failed to reserve expert descriptors".to_string()))?;
    for expert in 0..experts {
        let (gate_name, up_name) = merge_gate_up_names(config, layer_idx, expert);
        let gate_up_label = format!("{mlp}.experts.{expert}.gate_up");
        let gate_up = if formats.gate_up == MatrixFormat::Nvfp4 {
            let gate_parts = read_nvfp4_linear_parts(reader, &gate_name, &[intermediate, hidden])?;
            let up_parts = read_nvfp4_linear_parts(reader, &up_name, &[intermediate, hidden])?;
            let (codes, scales) = concat_nvfp4_payload(
                &gate_up_label,
                &[gate_parts, up_parts],
                usize::try_from(intermediate)
                    .map_err(|_| ModelError::Weights("intermediate exceeds usize".to_string()))?,
                usize::try_from(hidden)
                    .map_err(|_| ModelError::Weights("hidden exceeds usize".to_string()))?,
            )?;
            target.store_nvfp4_matrix(&codes, &scales, two_intermediate, hidden, &gate_up_label)?
        } else {
            let gate_up_values =
                read_concat_rows_f32(reader, &gate_name, &up_name, intermediate, hidden)?;
            let location =
                target.store_matrix(&gate_up_values, two_intermediate, hidden, &gate_up_label)?;
            drop(gate_up_values);
            location
        };
        let down_name = format!("{mlp}.experts.{expert}.down_proj.weight");
        let down = if formats.down == MatrixFormat::Nvfp4 {
            let (data, scales) =
                read_nvfp4_linear_payload(reader, &down_name, &[hidden, intermediate])?;
            target.store_nvfp4_matrix(&data, &scales, hidden, intermediate, &down_name)?
        } else {
            let down_values = read_f32_tensor(reader, &down_name, hidden, intermediate)?;
            target.store_matrix(&down_values, hidden, intermediate, &down_name)?
        };
        out.push(OffloadedExpert { gate_up, down });
    }
    Ok(out)
}

pub(crate) fn load_offloaded_hf_experts_packed(
    reader: &WeightReader,
    target: &OffloadLoad,
    mlp: &str,
    layer_idx: usize,
    experts: usize,
    intermediate: u64,
    hidden: u64,
) -> Result<Vec<OffloadedExpert>, ModelError> {
    let experts_u64 = u64::try_from(experts)
        .map_err(|_| ModelError::Config("num_experts exceeds u64".to_string()))?;
    let two_intermediate = intermediate
        .checked_mul(2)
        .ok_or_else(|| ModelError::Config("2 * moe_intermediate_size overflows".to_string()))?;
    if let Some(descriptors) = reused_layer(target, layer_idx, experts)? {
        return Ok(descriptors);
    }
    let gate_up_name = format!("{mlp}.experts.gate_up_proj");
    let gate_up_shape = [experts_u64, two_intermediate, hidden];
    let down_name = format!("{mlp}.experts.down_proj");
    let down_shape = [experts_u64, hidden, intermediate];
    let formats = target.formats_for_layer(layer_idx)?;
    let gate_spec = if formats.gate_up == MatrixFormat::Nvfp4 {
        Some(
            detect_packed_nvfp4(
                reader,
                &gate_up_name,
                experts,
                usize::try_from(two_intermediate)
                    .map_err(|_| ModelError::Weights("gate_up rows exceed usize".to_string()))?,
                usize::try_from(hidden)
                    .map_err(|_| ModelError::Weights("hidden exceeds usize".to_string()))?,
            )?
            .ok_or_else(|| {
                ModelError::Weights(format!(
                    "packed NVFP4 expert source '{gate_up_name}' was not detected"
                ))
            })?,
        )
    } else {
        require_shape(reader, &gate_up_name, &gate_up_shape)?;
        None
    };
    let down_spec = if formats.down == MatrixFormat::Nvfp4 {
        Some(
            detect_packed_nvfp4(
                reader,
                &down_name,
                experts,
                usize::try_from(hidden)
                    .map_err(|_| ModelError::Weights("hidden exceeds usize".to_string()))?,
                usize::try_from(intermediate)
                    .map_err(|_| ModelError::Weights("intermediate exceeds usize".to_string()))?,
            )?
            .ok_or_else(|| {
                ModelError::Weights(format!(
                    "packed NVFP4 expert source '{down_name}' was not detected"
                ))
            })?,
        )
    } else {
        require_shape(reader, &down_name, &down_shape)?;
        None
    };
    let gate_reader = if gate_spec.is_none() {
        Some(RawTensorReader::open(reader, &gate_up_name)?)
    } else {
        None
    };
    let down_reader = if down_spec.is_none() {
        Some(RawTensorReader::open(reader, &down_name)?)
    } else {
        None
    };
    let gate_up_block = two_intermediate
        .checked_mul(hidden)
        .ok_or_else(|| ModelError::Weights("expert gate_up block size overflows".to_string()))?;
    let down_block = hidden
        .checked_mul(intermediate)
        .ok_or_else(|| ModelError::Weights("expert down block size overflows".to_string()))?;
    let mut out = Vec::new();
    out.try_reserve_exact(experts)
        .map_err(|_| ModelError::Backend("failed to reserve expert descriptors".to_string()))?;
    for expert in 0..experts {
        let expert_u64 = u64::try_from(expert)
            .map_err(|_| ModelError::Weights("expert index exceeds u64".to_string()))?;
        let gate_up_label = format!("{gate_up_name}[{expert}]");
        let gate_up = if let Some(spec) = &gate_spec {
            let (data, scales) = read_packed_nvfp4_payload(reader, spec, expert)?;
            target.store_nvfp4_matrix(&data, &scales, two_intermediate, hidden, &gate_up_label)?
        } else {
            let gate_offset = expert_u64.checked_mul(gate_up_block).ok_or_else(|| {
                ModelError::Weights("expert gate_up offset overflows".to_string())
            })?;
            let gate_up_values = gate_reader
                .as_ref()
                .ok_or_else(|| ModelError::Weights("missing dense gate reader".into()))?
                .read_f32_range(gate_offset, gate_up_block, &gate_up_label)?;
            let location =
                target.store_matrix(&gate_up_values, two_intermediate, hidden, &gate_up_label)?;
            drop(gate_up_values);
            location
        };
        let down_label = format!("{down_name}[{expert}]");
        let down = if let Some(spec) = &down_spec {
            let (data, scales) = read_packed_nvfp4_payload(reader, spec, expert)?;
            target.store_nvfp4_matrix(&data, &scales, hidden, intermediate, &down_label)?
        } else {
            let down_offset = expert_u64
                .checked_mul(down_block)
                .ok_or_else(|| ModelError::Weights("expert down offset overflows".to_string()))?;
            let down_values = down_reader
                .as_ref()
                .ok_or_else(|| ModelError::Weights("missing dense down reader".into()))?
                .read_f32_range(down_offset, down_block, &down_label)?;
            target.store_matrix(&down_values, hidden, intermediate, &down_label)?
        };
        out.push(OffloadedExpert { gate_up, down });
    }
    Ok(out)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
pub(crate) fn load_offloaded_gguf_moe(
    reader: &WeightReader,
    base: &str,
    target: &OffloadLoad,
    layer_idx: usize,
    experts: usize,
    experts_u64: u64,
    intermediate: u64,
    hidden: u64,
    shared: (
        PreparedWeight,
        PreparedWeight,
        PreparedWeight,
        PreparedWeight,
    ),
) -> Result<MoeWeights, ModelError> {
    let (router, shared_gate_up, shared_down, shared_gate_weight) = shared;
    let descriptors = load_offloaded_gguf_experts(
        reader,
        base,
        target,
        layer_idx,
        experts,
        experts_u64,
        intermediate,
        hidden,
    )?;
    Ok(MoeWeights {
        router,
        experts: crate::qwen4::state::RoutedExperts::Offloaded {
            experts: descriptors,
        },
        shared_gate_up,
        shared_down,
        shared_gate_weight,
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
pub(crate) fn load_offloaded_gguf_experts(
    reader: &WeightReader,
    base: &str,
    target: &OffloadLoad,
    layer_idx: usize,
    experts: usize,
    experts_u64: u64,
    intermediate: u64,
    hidden: u64,
) -> Result<Vec<OffloadedExpert>, ModelError> {
    let two_intermediate = intermediate
        .checked_mul(2)
        .ok_or_else(|| ModelError::Config("2*moe_intermediate_size overflows".to_string()))?;
    if let Some(descriptors) = reused_layer(target, layer_idx, experts)? {
        return Ok(descriptors);
    }
    let formats = target.formats_for_layer(layer_idx)?;
    let fused_name = format!("{base}.ffn_gate_up_exps.weight");
    let down_name = format!("{base}.ffn_down_exps.weight");
    let up_per_expert = intermediate
        .checked_mul(hidden)
        .ok_or_else(|| ModelError::Weights("expert gate/up size overflows".to_string()))?;
    let down_per_expert = hidden
        .checked_mul(intermediate)
        .ok_or_else(|| ModelError::Weights("expert down size overflows".to_string()))?;
    let down_reader = RawTensorReader::open(reader, &down_name)?;
    down_reader.require_shape(&[experts_u64, hidden, intermediate])?;
    let mut descriptors = Vec::new();
    descriptors
        .try_reserve_exact(experts)
        .map_err(|_| ModelError::Backend("failed to reserve expert descriptors".to_string()))?;
    if reader.has_tensor(&fused_name) {
        let fused = RawTensorReader::open(reader, &fused_name)?;
        fused.require_shape(&[experts_u64, two_intermediate, hidden])?;
        let per_expert = up_per_expert
            .checked_mul(2)
            .ok_or_else(|| ModelError::Weights("fused expert size overflows".to_string()))?;
        for expert in 0..experts {
            let expert_u64 = u64::try_from(expert)
                .map_err(|_| ModelError::Weights("expert index exceeds u64".to_string()))?;
            let offset = expert_u64
                .checked_mul(per_expert)
                .ok_or_else(|| ModelError::Weights("fused expert offset overflows".to_string()))?;
            let gate_up_label = format!("{fused_name}[{expert}]");
            let gate_up = load_gguf_matrix(
                &fused,
                offset,
                per_expert,
                two_intermediate,
                hidden,
                &gate_up_label,
                formats.gate_up,
                target,
            )?;
            let down_label = format!("{down_name}[{expert}]");
            let down_offset = expert_u64
                .checked_mul(down_per_expert)
                .ok_or_else(|| ModelError::Weights("expert down offset overflows".to_string()))?;
            let down = load_gguf_matrix(
                &down_reader,
                down_offset,
                down_per_expert,
                hidden,
                intermediate,
                &down_label,
                formats.down,
                target,
            )?;
            descriptors.push(OffloadedExpert { gate_up, down });
        }
    } else {
        let gate_name = format!("{base}.ffn_gate_exps.weight");
        let up_name = format!("{base}.ffn_up_exps.weight");
        let gate_reader = RawTensorReader::open(reader, &gate_name)?;
        let up_reader = RawTensorReader::open(reader, &up_name)?;
        gate_reader.require_shape(&[experts_u64, intermediate, hidden])?;
        up_reader.require_shape(&[experts_u64, intermediate, hidden])?;
        for expert in 0..experts {
            let expert_u64 = u64::try_from(expert)
                .map_err(|_| ModelError::Weights("expert index exceeds u64".to_string()))?;
            let offset = expert_u64
                .checked_mul(up_per_expert)
                .ok_or_else(|| ModelError::Weights("expert offset overflows".to_string()))?;
            let gate_label = format!("{gate_name}[{expert}]");
            let up_label = format!("{up_name}[{expert}]");
            let gate_up_label = format!("{gate_name}+{up_name}[{expert}]");
            let gate_up = load_gguf_gate_up_pair(
                &gate_reader,
                &up_reader,
                offset,
                up_per_expert,
                two_intermediate,
                hidden,
                &gate_label,
                &up_label,
                &gate_up_label,
                formats.gate_up,
                target,
            )?;
            let down_label = format!("{down_name}[{expert}]");
            let down_offset = expert_u64
                .checked_mul(down_per_expert)
                .ok_or_else(|| ModelError::Weights("expert down offset overflows".to_string()))?;
            let down = load_gguf_matrix(
                &down_reader,
                down_offset,
                down_per_expert,
                hidden,
                intermediate,
                &down_label,
                formats.down,
                target,
            )?;
            descriptors.push(OffloadedExpert { gate_up, down });
        }
    }
    Ok(descriptors)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
fn load_gguf_matrix(
    raw: &RawTensorReader<'_>,
    element_offset: u64,
    element_count: u64,
    rows: u64,
    cols: u64,
    label: &str,
    format: MatrixFormat,
    target: &OffloadLoad,
) -> Result<MatrixLocation, ModelError> {
    match format {
        MatrixFormat::Native(NativeQuantFormat::Gguf(quant)) => {
            require_reader_quant(raw, quant, label)?;
            let data = raw.read_raw_range(element_offset, element_count, label)?;
            target.store_native_matrix(&data, NativeQuantFormat::Gguf(quant), rows, cols, label)
        }
        MatrixFormat::Native(_) => Err(ModelError::Unsupported(format!(
            "{label}: GGUF source cannot be stored as a non-GGUF native format"
        ))),
        MatrixFormat::Nvfp4 => Err(ModelError::Unsupported(format!(
            "{label}: GGUF source cannot be stored as an NVFP4 matrix"
        ))),
        MatrixFormat::Canonical(canonical) => {
            require_target_canonical(target, canonical, label)?;
            let values = raw.read_f32_range(element_offset, element_count, label)?;
            target.store_matrix(&values, rows, cols, label)
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
fn load_gguf_gate_up_pair(
    gate: &RawTensorReader<'_>,
    up: &RawTensorReader<'_>,
    element_offset: u64,
    per_expert: u64,
    rows: u64,
    cols: u64,
    gate_label: &str,
    up_label: &str,
    label: &str,
    format: MatrixFormat,
    target: &OffloadLoad,
) -> Result<MatrixLocation, ModelError> {
    match format {
        MatrixFormat::Native(NativeQuantFormat::Gguf(quant)) => {
            require_reader_quant(gate, quant, gate_label)?;
            require_reader_quant(up, quant, up_label)?;
            let gate_raw = gate.read_raw_range(element_offset, per_expert, gate_label)?;
            let up_raw = up.read_raw_range(element_offset, per_expert, up_label)?;
            let total = gate_raw.len().checked_add(up_raw.len()).ok_or_else(|| {
                ModelError::Weights(format!("{label}: concatenated raw bytes overflow"))
            })?;
            let mut data = Vec::new();
            data.try_reserve_exact(total).map_err(|_| {
                ModelError::Backend(format!("failed to allocate {label} raw bytes"))
            })?;
            data.extend_from_slice(&gate_raw);
            data.extend_from_slice(&up_raw);
            drop(gate_raw);
            drop(up_raw);
            target.store_native_matrix(&data, NativeQuantFormat::Gguf(quant), rows, cols, label)
        }
        MatrixFormat::Native(_) => Err(ModelError::Unsupported(format!(
            "{label}: GGUF source cannot be stored as a non-GGUF native format"
        ))),
        MatrixFormat::Nvfp4 => Err(ModelError::Unsupported(format!(
            "{label}: GGUF source cannot be stored as an NVFP4 matrix"
        ))),
        MatrixFormat::Canonical(canonical) => {
            require_target_canonical(target, canonical, label)?;
            let gate_values = gate.read_f32_range(element_offset, per_expert, gate_label)?;
            let up_values = up.read_f32_range(element_offset, per_expert, up_label)?;
            let total = gate_values
                .len()
                .checked_add(up_values.len())
                .ok_or_else(|| {
                    ModelError::Weights(format!("{label}: concatenated values overflow"))
                })?;
            let mut combined = Vec::new();
            combined
                .try_reserve_exact(total)
                .map_err(|_| ModelError::Backend(format!("failed to allocate {label} values")))?;
            combined.extend_from_slice(&gate_values);
            combined.extend_from_slice(&up_values);
            drop(gate_values);
            drop(up_values);
            target.store_matrix(&combined, rows, cols, label)
        }
    }
}

fn require_reader_quant(
    raw: &RawTensorReader<'_>,
    quant: GgufQuantType,
    label: &str,
) -> Result<(), ModelError> {
    if raw.gguf_quant_type() != Some(quant) {
        return Err(ModelError::Weights(format!(
            "{label}: GGUF tensor quantization {:?} does not match planned {:?}",
            raw.gguf_quant_type(),
            quant
        )));
    }
    Ok(())
}

fn require_target_canonical(
    target: &OffloadLoad,
    canonical: kestrel_quant::QuantFormat,
    label: &str,
) -> Result<(), ModelError> {
    if target.canonical_format() != canonical {
        return Err(ModelError::Weights(format!(
            "{label}: canonical format {canonical:?} does not match store fallback {:?}",
            target.canonical_format()
        )));
    }
    Ok(())
}

impl<'a> GgufLoader<'a> {
    pub(crate) fn load_moe(&self, base: &str, layer_idx: usize) -> Result<MoeWeights, ModelError> {
        let config = self.settings.config;
        let hidden = dim_u64(config.hidden_size, "hidden_size")?;
        let experts = config.num_experts;
        let intermediate = dim_u64(config.moe_intermediate_size, "moe_intermediate_size")?;
        let shared = dim_u64(
            config.shared_expert_intermediate_size,
            "shared_expert_intermediate_size",
        )?;
        let experts_u64 = dim_u64(experts, "num_experts")?;
        let dense_mode = self.settings.options.dense;
        let expert_mode = self.settings.options.experts;

        let router = self.prep.load_prepared(
            &format!("{base}.ffn_gate_inp.weight"),
            &[experts_u64, hidden],
            dense_mode,
        )?;
        let shared_gate_name = format!("{base}.ffn_gate_shexp.weight");
        let shared_up_name = format!("{base}.ffn_up_shexp.weight");
        let two_shared = shared
            .checked_mul(2)
            .ok_or_else(|| ModelError::Config("2*shared_intermediate overflows".to_string()))?;
        let shared_gate_up = self.prep.load_concat_rows(
            &format!("{base}.ffn_gate_up_shexp"),
            &[&shared_gate_name, &shared_up_name],
            &[two_shared, hidden],
            dense_mode,
        )?;
        let shared_down = self.prep.load_prepared(
            &format!("{base}.ffn_down_shexp.weight"),
            &[hidden, shared],
            dense_mode,
        )?;
        let shared_gate_name = format!("{base}.ffn_gate_inp_shexp.weight");
        let shared_gate_shape = self
            .reader
            .shape(&shared_gate_name)
            .map_err(|error| ModelError::Weights(error.to_string()))?
            .to_vec();
        let shared_gate_values = if shared_gate_shape == [hidden]
            || shared_gate_shape == [1, hidden]
        {
            self.read_f32_values(&shared_gate_name)?
        } else {
            return Err(ModelError::Weights(format!(
                "tensor '{shared_gate_name}' has shape {shared_gate_shape:?}, expected [{hidden}] or [1, {hidden}]"
            )));
        };
        let shared_gate_weight = self.prep.prepare_f32_values(
            &shared_gate_name,
            &[1, hidden],
            &shared_gate_values,
            dense_mode,
        )?;

        let two_intermediate = intermediate
            .checked_mul(2)
            .ok_or_else(|| ModelError::Config("2*moe_intermediate_size overflows".to_string()))?;
        if let Some(target) = self.settings.offload {
            let shared = (router, shared_gate_up, shared_down, shared_gate_weight);
            return load_offloaded_gguf_moe(
                self.reader,
                base,
                target,
                layer_idx,
                experts,
                experts_u64,
                intermediate,
                hidden,
                shared,
            );
        }
        let fused_name = format!("{base}.ffn_gate_up_exps.weight");
        let mut gate_up_weights = Vec::new();
        reserve_weights(&mut gate_up_weights, experts)?;
        let mut down_weights = Vec::new();
        reserve_weights(&mut down_weights, experts)?;
        let up_per_expert = intermediate
            .checked_mul(hidden)
            .ok_or_else(|| ModelError::Weights("expert gate/up size overflows".to_string()))?;
        let down_per_expert = hidden
            .checked_mul(intermediate)
            .ok_or_else(|| ModelError::Weights("expert down size overflows".to_string()))?;
        let down_name = format!("{base}.ffn_down_exps.weight");
        let down_reader = RawTensorReader::open(self.reader, &down_name)?;
        down_reader.require_shape(&[experts_u64, hidden, intermediate])?;
        for expert in 0..experts {
            let down_offset = (expert as u64)
                .checked_mul(down_per_expert)
                .ok_or_else(|| ModelError::Weights("expert down offset overflows".to_string()))?;
            let down_values =
                down_reader.read_f32_range(down_offset, down_per_expert, &down_name)?;
            down_weights.push(self.prep.prepare_f32_values(
                &format!("{down_name}[{expert}]"),
                &[hidden, intermediate],
                &down_values,
                expert_mode,
            )?);
        }
        if self.reader.has_tensor(&fused_name) {
            let fused = RawTensorReader::open(self.reader, &fused_name)?;
            fused.require_shape(&[experts_u64, two_intermediate, hidden])?;
            let per_expert = up_per_expert
                .checked_mul(2)
                .ok_or_else(|| ModelError::Weights("fused expert size overflows".to_string()))?;
            for expert in 0..experts {
                let offset = (expert as u64).checked_mul(per_expert).ok_or_else(|| {
                    ModelError::Weights("fused expert offset overflows".to_string())
                })?;
                let values = fused.read_f32_range(offset, per_expert, &fused_name)?;
                gate_up_weights.push(self.prep.prepare_f32_values(
                    &format!("{fused_name}[{expert}]"),
                    &[two_intermediate, hidden],
                    &values,
                    expert_mode,
                )?);
            }
        } else {
            let gate_name = format!("{base}.ffn_gate_exps.weight");
            let up_name = format!("{base}.ffn_up_exps.weight");
            let gate_reader = RawTensorReader::open(self.reader, &gate_name)?;
            let up_reader = RawTensorReader::open(self.reader, &up_name)?;
            gate_reader.require_shape(&[experts_u64, intermediate, hidden])?;
            up_reader.require_shape(&[experts_u64, intermediate, hidden])?;
            for expert in 0..experts {
                let gate_offset = (expert as u64)
                    .checked_mul(up_per_expert)
                    .ok_or_else(|| ModelError::Weights("expert offset overflows".to_string()))?;
                let gate_values =
                    gate_reader.read_f32_range(gate_offset, up_per_expert, &gate_name)?;
                let up_values = up_reader.read_f32_range(gate_offset, up_per_expert, &up_name)?;
                let mut combined = Vec::new();
                combined
                    .try_reserve_exact(2 * gate_values.len())
                    .map_err(|_| {
                        ModelError::Backend("failed to allocate expert gate/up".to_string())
                    })?;
                combined.extend_from_slice(&gate_values);
                combined.extend_from_slice(&up_values);
                gate_up_weights.push(self.prep.prepare_f32_values(
                    &format!("{gate_name}+{up_name}[{expert}]"),
                    &[two_intermediate, hidden],
                    &combined,
                    expert_mode,
                )?);
            }
        }
        Ok(MoeWeights {
            router,
            experts: RoutedExperts::Resident {
                gate_up: gate_up_weights,
                down: down_weights,
            },
            shared_gate_up,
            shared_down,
            shared_gate_weight,
        })
    }
}
