// SPDX-License-Identifier: Apache-2.0

//! Packed 3-D expert tensor loading for NVFP4 and FP8-block Qwen4
//! checkpoints (`experts.gate_up_proj` / `experts.down_proj` with quant
//! suffixes: `.weight_packed`/`.weight_scale`/`.weight_global_scale`,
//! `.weight`/`.weight_scale`/`.weight_scale_2`, `_packed`/`_scale`, etc.).

use kestrel_backend::PreparedWeight;
use kestrel_backend_abi::{KESTREL_DTYPE_FP8_E4M3, KESTREL_DTYPE_FP8_E5M2, KESTREL_DTYPE_UINT8};
use kestrel_weights::{decode_to_f32, dtype_size_bytes, nvfp4_packed_expert};

use super::options::Qwen4WeightQuant;
use super::weight_prep::WeightPreparer;
use crate::ModelError;
use crate::error::weight_error;

fn quant_error(message: impl Into<String>) -> ModelError {
    ModelError::Weights(message.into())
}

enum PackedMatrixSpec {
    Nvfp4 {
        codes_key: String,
        scales_key: String,
        global_key: Option<String>,
        reciprocal: bool,
        rows: usize,
        cols: usize,
    },
    Fp8 {
        weight_key: String,
        scales_key: String,
        e5m2: bool,
        rows: usize,
        cols: usize,
        scale_rows: usize,
        scale_cols: usize,
        scale_elem_bytes: u64,
        scale_dtype: u32,
    },
}

fn check_shape(
    reader: &kestrel_weights::WeightReader,
    name: &str,
    expected: &[u64],
    what: &str,
) -> Result<(), ModelError> {
    let shape = reader.shape(name).map_err(weight_error)?;
    if shape != expected {
        return Err(quant_error(format!(
            "{what} tensor '{name}' has shape {shape:?}, expected {expected:?}"
        )));
    }
    Ok(())
}

impl WeightPreparer<'_> {
    fn detect_packed_matrix(
        &self,
        prefix: &str,
        experts: usize,
        rows: u64,
        cols: u64,
    ) -> Result<Option<PackedMatrixSpec>, ModelError> {
        if experts == 0 || rows == 0 || cols == 0 || !cols.is_multiple_of(16) {
            return Ok(None);
        }
        let rows_usize = usize::try_from(rows).map_err(|_| quant_error("rows exceed usize"))?;
        let cols_usize = usize::try_from(cols).map_err(|_| quant_error("cols exceed usize"))?;
        let codes_shape = [experts as u64, rows, cols / 2];
        let scales_shape = [experts as u64, rows, cols / 16];
        let global_keys = [
            format!("{prefix}.weight_scale_2"),
            format!("{prefix}.weight_global_scale"),
            format!("{prefix}_scale_2"),
            format!("{prefix}_global_scale"),
        ];
        let nv_candidates = [
            (
                format!("{prefix}.weight_packed"),
                format!("{prefix}.weight_scale"),
            ),
            (format!("{prefix}_packed"), format!("{prefix}_scale")),
            (format!("{prefix}.weight"), format!("{prefix}.weight_scale")),
        ];
        for (index, (codes_key, scales_key)) in nv_candidates.into_iter().enumerate() {
            let has_codes = self.reader.has_tensor(&codes_key);
            let has_scales = self.reader.has_tensor(&scales_key);
            if !has_codes || !has_scales {
                continue;
            }
            let codes_dtype = self.reader.dtype(&codes_key).map_err(weight_error)?;
            if codes_dtype != KESTREL_DTYPE_UINT8 {
                continue;
            }
            let scales_dtype = self.reader.dtype(&scales_key).map_err(weight_error)?;
            if scales_dtype != KESTREL_DTYPE_UINT8 && scales_dtype != KESTREL_DTYPE_FP8_E4M3 {
                return Err(quant_error(format!(
                    "NVFP4 packed scales '{scales_key}' must be UINT8/F8_E4M3, got dtype {scales_dtype}"
                )));
            }
            check_shape(self.reader, &codes_key, &codes_shape, "packed NVFP4 codes")?;
            check_shape(
                self.reader,
                &scales_key,
                &scales_shape,
                "packed NVFP4 scales",
            )?;
            let mut selected_global = None;
            for candidate in &global_keys {
                if self.reader.has_tensor(candidate) {
                    selected_global = Some(candidate.clone());
                    break;
                }
            }
            let reciprocal = match selected_global.as_deref() {
                Some(key) => !key.ends_with("scale_2"),
                None => index < 2,
            };
            return Ok(Some(PackedMatrixSpec::Nvfp4 {
                codes_key,
                scales_key,
                global_key: selected_global,
                reciprocal,
                rows: rows_usize,
                cols: cols_usize,
            }));
        }

        let fp8_candidates = [
            (
                format!("{prefix}.weight"),
                format!("{prefix}.weight_scale_inv"),
                format!("{prefix}.weight_scale"),
            ),
            (
                prefix.to_string(),
                format!("{prefix}_scale_inv"),
                format!("{prefix}_scale"),
            ),
        ];
        let weight_shape = [experts as u64, rows, cols];
        for (weight_key, scale_inv_key, scale_key) in fp8_candidates {
            if !self.reader.has_tensor(&weight_key) {
                continue;
            }
            let weight_dtype = self.reader.dtype(&weight_key).map_err(weight_error)?;
            let e5m2 = match weight_dtype {
                KESTREL_DTYPE_FP8_E4M3 => false,
                KESTREL_DTYPE_FP8_E5M2 => true,
                _ => continue,
            };
            let scales_key = if self.reader.has_tensor(&scale_inv_key) {
                scale_inv_key
            } else if self.reader.has_tensor(&scale_key) {
                scale_key
            } else {
                continue;
            };
            check_shape(self.reader, &weight_key, &weight_shape, "packed FP8 weight")?;
            let scale_shape = self.reader.shape(&scales_key).map_err(weight_error)?;
            let [s_experts, scale_rows, scale_cols] = scale_shape else {
                return Err(quant_error(format!(
                    "packed FP8 scale '{scales_key}' must be rank 3, got {scale_shape:?}"
                )));
            };
            if *s_experts != experts as u64 || *scale_rows == 0 || *scale_cols == 0 {
                return Err(quant_error(format!(
                    "packed FP8 scale '{scales_key}' shape {scale_shape:?} incompatible with {experts} experts"
                )));
            }
            let scale_dtype = self.reader.dtype(&scales_key).map_err(weight_error)?;
            let scale_elem_bytes = dtype_size_bytes(scale_dtype).ok_or_else(|| {
                quant_error(format!(
                    "packed FP8 scale '{scales_key}' has unsupported dtype {scale_dtype}"
                ))
            })? as u64;
            return Ok(Some(PackedMatrixSpec::Fp8 {
                weight_key,
                scales_key,
                e5m2,
                rows: rows_usize,
                cols: cols_usize,
                scale_rows: crate::qwen4::helpers::host_dimension(*scale_rows)?,
                scale_cols: crate::qwen4::helpers::host_dimension(*scale_cols)?,
                scale_elem_bytes,
                scale_dtype,
            }));
        }
        Ok(None)
    }

    fn packed_global_scales(
        &self,
        global_key: Option<&str>,
        reciprocal: bool,
        experts: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let Some(key) = global_key else {
            return Ok(vec![1.0; experts]);
        };
        let shape = self.reader.shape(key).map_err(weight_error)?;
        let raw = self.reader.read_raw(key).map_err(weight_error)?;
        let dtype = self.reader.dtype(key).map_err(weight_error)?;
        let values = decode_to_f32(&raw, dtype)
            .map_err(|error| quant_error(format!("packed global scale '{key}': {error}")))?;
        let per_expert: Vec<f32> = if values.len() == experts {
            values
        } else if values.len() == 1 {
            vec![values[0]; experts]
        } else {
            return Err(quant_error(format!(
                "packed global scale '{key}' shape {shape:?} has {} values, expected 1 or {experts}",
                values.len()
            )));
        };
        let mut out = Vec::with_capacity(experts);
        for (index, value) in per_expert.into_iter().enumerate() {
            let effective = if reciprocal {
                if value != 0.0 { 1.0 / value } else { 1.0 }
            } else {
                value
            };
            if !effective.is_finite() || effective <= 0.0 {
                return Err(quant_error(format!(
                    "packed expert {index} effective global scale {effective} must be finite and positive"
                )));
            }
            out.push(effective);
        }
        Ok(out)
    }

    fn load_packed_quant_expert(
        &self,
        label: &str,
        spec: &PackedMatrixSpec,
        expert: usize,
        global_scale: f32,
        mode: Qwen4WeightQuant,
    ) -> Result<PreparedWeight, ModelError> {
        match spec {
            PackedMatrixSpec::Nvfp4 {
                codes_key,
                scales_key,
                rows,
                cols,
                ..
            } => {
                let code_row = cols / 2;
                let group_row = cols / 16;
                let code_bytes = rows
                    .checked_mul(code_row)
                    .ok_or_else(|| quant_error(format!("{label}: code size overflows")))?;
                let scale_bytes = rows
                    .checked_mul(group_row)
                    .ok_or_else(|| quant_error(format!("{label}: scale size overflows")))?;
                let code_off = (expert as u64)
                    .checked_mul(code_bytes as u64)
                    .ok_or_else(|| quant_error(format!("{label}: code offset overflows")))?;
                let scale_off = (expert as u64)
                    .checked_mul(scale_bytes as u64)
                    .ok_or_else(|| quant_error(format!("{label}: scale offset overflows")))?;
                let codes = self
                    .reader
                    .read_stored_range(codes_key, code_off, code_bytes as u64)
                    .map_err(weight_error)?;
                let scales = self
                    .reader
                    .read_stored_range(scales_key, scale_off, scale_bytes as u64)
                    .map_err(weight_error)?;
                let (data, scales_with_global) =
                    nvfp4_packed_expert(&codes, &scales, *rows, *cols, global_scale)
                        .map_err(|error| ModelError::Weights(format!("{label}: {error}")))?;
                let shape = [*rows as u64, *cols as u64];
                self.prepare_nvfp4_payload(label, &shape, &data, &scales_with_global)
            }
            PackedMatrixSpec::Fp8 {
                weight_key,
                scales_key,
                e5m2,
                rows,
                cols,
                scale_rows,
                scale_cols,
                scale_elem_bytes,
                scale_dtype,
            } => {
                let weight_bytes = rows
                    .checked_mul(*cols)
                    .ok_or_else(|| quant_error(format!("{label}: weight size overflows")))?;
                let weight_off = (expert as u64)
                    .checked_mul(weight_bytes as u64)
                    .ok_or_else(|| quant_error(format!("{label}: weight offset overflows")))?;
                let weight_raw = self
                    .reader
                    .read_stored_range(weight_key, weight_off, weight_bytes as u64)
                    .map_err(weight_error)?;
                let scale_block_elems = scale_rows
                    .checked_mul(*scale_cols)
                    .ok_or_else(|| quant_error(format!("{label}: scale count overflows")))?;
                let scale_bytes = (scale_block_elems as u64)
                    .checked_mul(*scale_elem_bytes)
                    .ok_or_else(|| quant_error(format!("{label}: scale bytes overflow")))?;
                let scale_off = (expert as u64)
                    .checked_mul(scale_bytes)
                    .ok_or_else(|| quant_error(format!("{label}: scale offset overflows")))?;
                let scale_raw = self
                    .reader
                    .read_stored_range(scales_key, scale_off, scale_bytes)
                    .map_err(weight_error)?;
                let scale_values = decode_to_f32(&scale_raw, *scale_dtype).map_err(|error| {
                    ModelError::Weights(format!("{label}: FP8 scale decode failed: {error}"))
                })?;
                if scale_values.len() != scale_block_elems {
                    return Err(quant_error(format!(
                        "{label}: FP8 scale has {} values, expected {scale_block_elems}",
                        scale_values.len()
                    )));
                }
                let shape = [*rows as u64, *cols as u64];
                self.prepare_fp8_block_bytes(
                    label,
                    &shape,
                    &weight_raw,
                    &scale_values,
                    *scale_rows,
                    *scale_cols,
                    *e5m2,
                    mode,
                )
            }
        }
    }
}

/// Loads packed 3-D NVFP4/FP8 expert tensors for all experts. Returns `None`
/// when neither `gate_up_proj` nor `down_proj` is stored quantized (dense path).
#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn load_quantized_packed_experts(
    prep: &WeightPreparer<'_>,
    base_experts: &str,
    experts: usize,
    gate_up_rows: u64,
    hidden: u64,
    down_rows: u64,
    down_cols: u64,
    mode: Qwen4WeightQuant,
) -> Result<Option<(Vec<PreparedWeight>, Vec<PreparedWeight>)>, ModelError> {
    let gate_prefix = format!("{base_experts}.gate_up_proj");
    let down_prefix = format!("{base_experts}.down_proj");
    let gate_spec = prep.detect_packed_matrix(&gate_prefix, experts, gate_up_rows, hidden)?;
    let down_spec = prep.detect_packed_matrix(&down_prefix, experts, down_rows, down_cols)?;
    if gate_spec.is_none() && down_spec.is_none() {
        return Ok(None);
    }
    let (Some(gate_spec), Some(down_spec)) = (gate_spec, down_spec) else {
        return Err(ModelError::Unsupported(format!(
            "packed experts under '{base_experts}' must use the same quantized family for gate_up_proj and down_proj"
        )));
    };
    let gate_globals = match &gate_spec {
        PackedMatrixSpec::Nvfp4 {
            global_key,
            reciprocal,
            ..
        } => prep.packed_global_scales(global_key.as_deref(), *reciprocal, experts)?,
        PackedMatrixSpec::Fp8 { .. } => vec![1.0; experts],
    };
    let down_globals = match &down_spec {
        PackedMatrixSpec::Nvfp4 {
            global_key,
            reciprocal,
            ..
        } => prep.packed_global_scales(global_key.as_deref(), *reciprocal, experts)?,
        PackedMatrixSpec::Fp8 { .. } => vec![1.0; experts],
    };
    let mut gate_ups = Vec::new();
    gate_ups
        .try_reserve_exact(experts)
        .map_err(|_| ModelError::Backend("failed to reserve packed expert gate_up".to_string()))?;
    let mut downs = Vec::new();
    downs
        .try_reserve_exact(experts)
        .map_err(|_| ModelError::Backend("failed to reserve packed expert down".to_string()))?;
    for expert in 0..experts {
        let gate_label = format!("{gate_prefix}[{expert}]");
        gate_ups.push(prep.load_packed_quant_expert(
            &gate_label,
            &gate_spec,
            expert,
            gate_globals[expert],
            mode,
        )?);
        let down_label = format!("{down_prefix}[{expert}]");
        downs.push(prep.load_packed_quant_expert(
            &down_label,
            &down_spec,
            expert,
            down_globals[expert],
            mode,
        )?);
    }
    Ok(Some((gate_ups, downs)))
}
