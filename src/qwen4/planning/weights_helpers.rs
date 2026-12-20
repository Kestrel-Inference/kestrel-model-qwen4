// SPDX-License-Identifier: Apache-2.0

//! Qwen4 weight-estimation geometry and byte helpers.

use kestrel_backend_abi::{KESTREL_DTYPE_FP8_E4M3, KESTREL_DTYPE_FP8_E5M2, KESTREL_DTYPE_UINT8};
use kestrel_weights::{
    GgufQuantType, LinearQuantFormat, NVFP4_GROUP_SIZE, W4_GROUP_SIZE, WeightReader,
    detect_linear_quant,
};

use super::super::config::Qwen4TextConfig;
use super::super::options::Qwen4WeightQuant;
use crate::ModelError;
use crate::device;

pub(super) const F32_BYTES: u64 = 4;
const F16_BYTES: u64 = 2;

#[derive(Clone, Copy)]
pub(super) struct Geometry {
    pub(super) vocab: u64,
    pub(super) hidden: u64,
    pub(super) hc_hidden: u64,
    pub(super) lowrank: u64,
    pub(super) hc_count: u64,
    pub(super) conv_dim: u64,
    pub(super) value_dim: u64,
    pub(super) num_value_heads: u64,
    pub(super) value_head_dim: u64,
    pub(super) conv_kernel: u64,
    pub(super) head_dim: u64,
    pub(super) q_split_rows: u64,
    pub(super) q_rows: u64,
    pub(super) kv_rows: u64,
    pub(super) o_rows: u64,
    pub(super) o_cols: u64,
    pub(super) indexer_q_rows: u64,
    pub(super) indexer_k_rows: u64,
    pub(super) indexer_qk_rows: u64,
    pub(super) indexer_head_dim: u64,
    pub(super) num_experts: u64,
    pub(super) intermediate: u64,
    pub(super) two_intermediate: u64,
    pub(super) shared: u64,
    pub(super) two_shared: u64,
    pub(super) ple_embed_dim: u64,
    pub(super) ple_kernel: u64,
    pub(super) rotary_dim: u64,
}

impl Geometry {
    pub(super) fn new(config: &Qwen4TextConfig) -> Result<Self, ModelError> {
        let hidden = to_u64(config.hidden_size, "hidden_size")?;
        let num_heads = to_u64(config.num_attention_heads, "num_attention_heads")?;
        let num_kv_heads = to_u64(config.num_key_value_heads, "num_key_value_heads")?;
        let head_dim = to_u64(config.head_dim, "head_dim")?;
        let q_split_rows = device::checked_mul(num_heads, head_dim, "q split rows")?;
        let o_shape = config.o_proj_shape();
        let indexer_q_rows = to_u64(
            config.indexer_n_heads * config.indexer_head_dim,
            "indexer_q_rows",
        )?;
        let indexer_k_rows = to_u64(
            config.indexer_kv_heads * config.indexer_head_dim,
            "indexer_k_rows",
        )?;
        let intermediate = to_u64(config.moe_intermediate_size, "moe_intermediate_size")?;
        let shared = to_u64(
            config.shared_expert_intermediate_size,
            "shared_expert_intermediate_size",
        )?;
        Ok(Self {
            vocab: to_u64(config.vocab_size, "vocab_size")?,
            hidden,
            hc_hidden: to_u64(config.hc_hidden(), "hc_hidden")?,
            lowrank: to_u64(config.hc_lowrank, "hc_lowrank")?,
            hc_count: to_u64(config.hc_count, "hc_count")?,
            conv_dim: to_u64(config.conv_dim(), "conv_dim")?,
            value_dim: to_u64(config.value_dim(), "value_dim")?,
            num_value_heads: to_u64(config.linear_num_value_heads, "linear_num_value_heads")?,
            value_head_dim: to_u64(config.linear_value_head_dim, "linear_value_head_dim")?,
            conv_kernel: to_u64(config.linear_conv_kernel_dim, "linear_conv_kernel_dim")?,
            head_dim,
            q_split_rows,
            q_rows: device::checked_mul(q_split_rows, 2, "q_proj_rows")?,
            kv_rows: device::checked_mul(num_kv_heads, head_dim, "kv_proj_rows")?,
            o_rows: to_u64(o_shape[0], "o_proj_rows")?,
            o_cols: to_u64(o_shape[1], "o_proj_cols")?,
            indexer_q_rows,
            indexer_k_rows,
            indexer_qk_rows: to_u64(config.indexer_qk_rows(), "indexer_qk_rows")?,
            indexer_head_dim: to_u64(config.indexer_head_dim, "indexer_head_dim")?,
            num_experts: to_u64(config.num_experts, "num_experts")?,
            intermediate,
            two_intermediate: device::checked_mul(intermediate, 2, "2 * moe_intermediate")?,
            shared,
            two_shared: device::checked_mul(shared, 2, "2 * shared_intermediate")?,
            ple_embed_dim: to_u64(config.ple_embed_dim, "ple_embed_dim")?,
            ple_kernel: to_u64(config.ple_conv_kernel_size, "ple_conv_kernel_size")?,
            rotary_dim: to_u64(config.rotary_dim, "rotary_dim")?,
        })
    }
}

pub(super) fn native_gguf_matrix_bytes(
    reader: &WeightReader,
    name: &str,
    rows: u64,
    cols: u64,
) -> Result<Option<u64>, ModelError> {
    if !reader.is_gguf() {
        return Ok(None);
    }
    let info = reader
        .storage_info(name)
        .map_err(|error| ModelError::Weights(error.to_string()))?;
    let Some(ggml_type) = info.ggml_quant_type else {
        return Ok(None);
    };
    let quant = GgufQuantType::from_ggml_type(ggml_type).ok_or_else(|| {
        ModelError::Unsupported(format!(
            "GGUF tensor '{name}' uses unsupported GGML quantization type {ggml_type}"
        ))
    })?;
    native_bytes_for_quant(quant, rows, cols)
}

pub(super) fn native_gguf_concat_bytes(
    reader: &WeightReader,
    names: &[&str],
    rows: u64,
    cols: u64,
) -> Result<Option<u64>, ModelError> {
    if !reader.is_gguf() {
        return Ok(None);
    }
    let mut quant: Option<GgufQuantType> = None;
    for &name in names {
        let info = reader
            .storage_info(name)
            .map_err(|error| ModelError::Weights(error.to_string()))?;
        let Some(ggml_type) = info.ggml_quant_type else {
            return Ok(None);
        };
        let current = GgufQuantType::from_ggml_type(ggml_type).ok_or_else(|| {
            ModelError::Unsupported(format!(
                "GGUF tensor '{name}' uses unsupported GGML quantization type {ggml_type}"
            ))
        })?;
        if !cols.is_multiple_of(current.block_elements() as u64) {
            return Ok(None);
        }
        if let Some(previous) = quant {
            if previous != current {
                return Ok(None);
            }
        } else {
            quant = Some(current);
        }
    }
    let Some(quant) = quant else {
        return Ok(None);
    };
    native_bytes_for_quant(quant, rows, cols)
}

fn native_bytes_for_quant(
    quant: GgufQuantType,
    rows: u64,
    cols: u64,
) -> Result<Option<u64>, ModelError> {
    let block_elements = quant.block_elements() as u64;
    if cols == 0 || !cols.is_multiple_of(block_elements) {
        return Ok(None);
    }
    let row_bytes = (cols / block_elements)
        .checked_mul(quant.block_bytes() as u64)
        .ok_or_else(|| ModelError::Weights("native GGUF row bytes overflow".to_string()))?;
    let bytes = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| ModelError::Weights("native GGUF matrix bytes overflow".to_string()))?;
    Ok(Some(bytes))
}

pub(super) fn prepared_matrix_bytes(
    rows: u64,
    cols: u64,
    mode: Qwen4WeightQuant,
    _elem_size: u64,
) -> Result<u64, ModelError> {
    match mode {
        // Device plugins prepare dense float matrices as F32 regardless of the
        // requested compute dtype (quantized matrices keep their compact layout).
        Qwen4WeightQuant::Dense => product(&[rows, cols, F32_BYTES], "dense weight"),
        Qwen4WeightQuant::W8PerChannel => {
            if rows == 0 || cols == 0 {
                return Err(ModelError::Weights(
                    "W8 weight dimensions must be positive".to_string(),
                ));
            }
            let data = product(&[rows, cols], "W8 data")?;
            let scales = product(&[rows, F16_BYTES], "W8 scales")?;
            checked_add(data, scales, "W8 weight bytes")
        }
        Qwen4WeightQuant::W4Group32 => {
            if cols == 0 || !cols.is_multiple_of(W4_GROUP_SIZE) {
                return Err(ModelError::Unsupported(format!(
                    "INT4 group-32 weight columns {cols} must be positive and divisible by {W4_GROUP_SIZE}"
                )));
            }
            let data = product(&[rows, cols], "W4 elements")? / 2;
            let groups = cols / W4_GROUP_SIZE;
            let scales = product(&[rows, groups, F16_BYTES], "W4 scales")?;
            checked_add(data, scales, "W4 weight bytes")
        }
    }
}

pub(super) fn to_u64(value: usize, what: &str) -> Result<u64, ModelError> {
    u64::try_from(value).map_err(|_| ModelError::Weights(format!("{what} exceeds u64")))
}

pub(super) fn checked_add(left: u64, right: u64, what: &str) -> Result<u64, ModelError> {
    left.checked_add(right)
        .ok_or_else(|| ModelError::Weights(format!("{what} overflows u64")))
}

pub(super) fn checked_add_many(values: &[u64], what: &str) -> Result<u64, ModelError> {
    values
        .iter()
        .try_fold(0u64, |total, &value| checked_add(total, value, what))
}

pub(super) fn product(parts: &[u64], what: &str) -> Result<u64, ModelError> {
    parts
        .iter()
        .try_fold(1u64, |total, &value| total.checked_mul(value))
        .ok_or_else(|| ModelError::Weights(format!("{what} overflows u64")))
}

/// Prepared device bytes for an NVFP4 matrix (raw E2M1 codes + E4M3 group
/// scales; the 4-byte canonical global tail is kept on host/descriptor only).
pub(super) fn nvfp4_prepared_bytes(rows: u64, cols: u64) -> Result<u64, ModelError> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(NVFP4_GROUP_SIZE as u64) {
        return Err(ModelError::Weights(format!(
            "NVFP4 matrix [{rows}, {cols}] requires positive rows and cols divisible by {NVFP4_GROUP_SIZE}"
        )));
    }
    let data = product(&[rows, cols], "NVFP4 elements")? / 2;
    let scales = product(&[rows, cols / NVFP4_GROUP_SIZE as u64], "NVFP4 scales")?;
    checked_add(data, scales, "NVFP4 prepared bytes")
}

/// Detects the HF source quantization format for `name` (ending in `.weight`).
pub(super) fn linear_source_quant(
    reader: &WeightReader,
    name: &str,
) -> Result<Option<LinearQuantFormat>, ModelError> {
    if reader.is_gguf() {
        return Ok(None);
    }
    let prefix = name.strip_suffix(".weight").unwrap_or(name);
    let keys = detect_linear_quant(
        prefix,
        |key| reader.has_tensor(key),
        |key| reader.dtype(key).ok(),
    )
    .map_err(|error| ModelError::Weights(format!("quant detection for '{name}': {error}")))?;
    Ok(keys.map(|keys| keys.format))
}

/// Detects a quantized packed-3D expert matrix on `prefix` (e.g.
/// `model.layers.0.mlp.experts.gate_up_proj`).
pub(super) fn packed_source_quant(
    reader: &WeightReader,
    prefix: &str,
) -> Result<Option<LinearQuantFormat>, ModelError> {
    if reader.is_gguf() {
        return Ok(None);
    }
    let is_u8 = |key: &str| reader.dtype(key).ok() == Some(KESTREL_DTYPE_UINT8);
    let has = |key: &str| reader.has_tensor(key);
    if (has(&format!("{prefix}.weight_packed")) && has(&format!("{prefix}.weight_scale")))
        || (has(&format!("{prefix}_packed")) && has(&format!("{prefix}_scale")))
        || (is_u8(&format!("{prefix}.weight")) && has(&format!("{prefix}.weight_scale")))
    {
        return Ok(Some(LinearQuantFormat::Nvfp4Ct));
    }
    let is_fp8 = |key: &str| {
        matches!(
            reader.dtype(key),
            Ok(KESTREL_DTYPE_FP8_E4M3 | KESTREL_DTYPE_FP8_E5M2)
        )
    };
    if (is_fp8(&format!("{prefix}.weight"))
        && (has(&format!("{prefix}.weight_scale_inv")) || has(&format!("{prefix}.weight_scale"))))
        || (is_fp8(prefix)
            && (has(&format!("{prefix}_scale_inv"))
                || has(&format!("{prefix}_scale"))
                || has(&format!("{prefix}.scale_inv"))))
    {
        return Ok(Some(LinearQuantFormat::Fp8Block));
    }
    Ok(None)
}

fn quant_format_bytes(
    format: Option<LinearQuantFormat>,
    rows: u64,
    cols: u64,
    mode: Qwen4WeightQuant,
    elem_size: u64,
) -> Result<u64, ModelError> {
    match format {
        Some(LinearQuantFormat::Nvfp4Ct | LinearQuantFormat::Nvfp4ModelOpt) => {
            nvfp4_prepared_bytes(rows, cols)
        }
        _ => prepared_matrix_bytes(rows, cols, mode, elem_size),
    }
}

/// Prepared bytes for a quantized HF linear source, or `None` for a plain
/// dense source that keeps the existing dense estimate path.
pub(super) fn quant_linear_bytes(
    reader: &WeightReader,
    name: &str,
    rows: u64,
    cols: u64,
    mode: Qwen4WeightQuant,
    elem_size: u64,
) -> Result<Option<u64>, ModelError> {
    let Some(format) = linear_source_quant(reader, name)? else {
        return Ok(None);
    };
    if format == LinearQuantFormat::Dense {
        return Ok(None);
    }
    quant_format_bytes(Some(format), rows, cols, mode, elem_size).map(Some)
}

/// Prepared bytes for concatenated quantized sources, or `None` when every
/// source is a plain dense tensor.
pub(super) fn quant_concat_bytes(
    reader: &WeightReader,
    names: &[&str],
    rows: u64,
    cols: u64,
    mode: Qwen4WeightQuant,
    elem_size: u64,
) -> Result<Option<u64>, ModelError> {
    let mut any_quant = false;
    let mut all_nvfp4 = !names.is_empty();
    for &name in names {
        match linear_source_quant(reader, name)? {
            Some(LinearQuantFormat::Nvfp4Ct | LinearQuantFormat::Nvfp4ModelOpt) => {
                any_quant = true;
            }
            Some(LinearQuantFormat::Fp8Block) => {
                any_quant = true;
                all_nvfp4 = false;
            }
            _ => all_nvfp4 = false,
        }
    }
    if !any_quant {
        return Ok(None);
    }
    if all_nvfp4 {
        return nvfp4_prepared_bytes(rows, cols).map(Some);
    }
    prepared_matrix_bytes(rows, cols, mode, elem_size).map(Some)
}

/// Prepared bytes for a row-sliced quantized linear source (q_proj split,
/// indexer q/k split), or `None` for a plain dense source.
pub(super) fn quant_selected_bytes(
    reader: &WeightReader,
    name: &str,
    selected_rows: u64,
    cols: u64,
    mode: Qwen4WeightQuant,
    elem_size: u64,
) -> Result<Option<u64>, ModelError> {
    let Some(format) = linear_source_quant(reader, name)? else {
        return Ok(None);
    };
    if format == LinearQuantFormat::Dense {
        return Ok(None);
    }
    quant_format_bytes(Some(format), selected_rows, cols, mode, elem_size).map(Some)
}

/// Prepared bytes for packed-3D quantized experts `(gate_up, down)`, or `None`
/// when both packed sources are plain dense tensors.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
pub(super) fn quant_packed_experts_bytes(
    reader: &WeightReader,
    gate_prefix: &str,
    down_prefix: &str,
    gate_rows: u64,
    gate_cols: u64,
    down_rows: u64,
    down_cols: u64,
    experts: u64,
    mode: Qwen4WeightQuant,
    elem_size: u64,
) -> Result<Option<(u64, u64)>, ModelError> {
    let gate_format = packed_source_quant(reader, gate_prefix)?;
    let down_format = packed_source_quant(reader, down_prefix)?;
    if gate_format.is_none() && down_format.is_none() {
        return Ok(None);
    }
    let gate_per = quant_format_bytes(gate_format, gate_rows, gate_cols, mode, elem_size)?;
    let down_per = quant_format_bytes(down_format, down_rows, down_cols, mode, elem_size)?;
    let gate_bytes = gate_per
        .checked_mul(experts)
        .ok_or_else(|| ModelError::Weights("packed expert gate bytes overflow".to_string()))?;
    let down_bytes = down_per
        .checked_mul(experts)
        .ok_or_else(|| ModelError::Weights("packed expert down bytes overflow".to_string()))?;
    Ok(Some((gate_bytes, down_bytes)))
}
