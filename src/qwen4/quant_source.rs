// SPDX-License-Identifier: Apache-2.0

//! NVFP4 / FP8-block linear weight loading for Qwen4 checkpoints.
//!
//! NVFP4 source tensors are loaded directly into backend NVFP4 prepared
//! weights (data + E4M3 scales, no F32 expansion). FP8 block weights are
//! streamed row-chunk-wise and either encoded to the compute dtype (Dense
//! policy) or re-quantized to canonical W8/W4 storage; the Kestrel backend ABI does
//! not expose a native FP8-block prepared kind.

use kestrel_backend::{PreparedWeight, WeightView};
use kestrel_backend_abi::{KESTREL_DTYPE_FP8_E4M3, KESTREL_DTYPE_UINT8, KESTREL_ERR_UNSUPPORTED};
use kestrel_weights::{
    LinearQuantFormat, LinearQuantKeys, Nvfp4Part, dequantize_fp8_block_chunk_f32,
    dequantize_nvfp4_canonical_f32, detect_linear_quant, linear_effective_global_scale,
    nvfp4_concat_rows, nvfp4_scales_with_global, nvfp4_select_rows,
};

use super::options::Qwen4WeightQuant;
use super::weight_prep::WeightPreparer;
use crate::ModelError;
use crate::error::{backend_error, weight_error};

mod fp8;

const STREAM_CHUNK_BYTES: u64 = 4 * 1024 * 1024;

fn quant_error(message: impl Into<String>) -> ModelError {
    ModelError::Weights(message.into())
}

fn select_f32_rows(
    values: &[f32],
    total_rows: usize,
    cols: usize,
    rows: &[u64],
) -> Result<Vec<f32>, ModelError> {
    if values.len() != total_rows.saturating_mul(cols) {
        return Err(quant_error(format!(
            "source values length {} does not match [{total_rows}, {cols}]",
            values.len()
        )));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(rows.len().saturating_mul(cols))
        .map_err(|_| ModelError::Backend("failed to allocate selected rows".to_string()))?;
    for &row in rows {
        let row_usize = usize::try_from(row)
            .map_err(|_| quant_error(format!("row index {row} exceeds usize")))?;
        if row_usize >= total_rows {
            return Err(quant_error(format!(
                "row {row} is outside matrix with {total_rows} rows"
            )));
        }
        let start = row_usize * cols;
        out.extend_from_slice(&values[start..start + cols]);
    }
    Ok(out)
}

impl WeightPreparer<'_> {
    pub(super) fn detect_quant_source(
        &self,
        name: &str,
    ) -> Result<Option<LinearQuantKeys>, ModelError> {
        if self.reader.is_gguf() {
            return Ok(None);
        }
        let prefix = name.strip_suffix(".weight").unwrap_or(name);
        let keys = detect_linear_quant(
            prefix,
            |key| self.reader.has_tensor(key),
            |key| self.reader.dtype(key).ok(),
        )
        .map_err(|error| ModelError::Weights(format!("quant detection for '{name}': {error}")))?;
        Ok(keys)
    }

    fn require_tensor_shape(
        &self,
        name: &str,
        expected: &[u64],
        what: &str,
    ) -> Result<(), ModelError> {
        let shape = self.reader.shape(name).map_err(weight_error)?;
        if shape != expected {
            return Err(quant_error(format!(
                "{what} tensor '{name}' has shape {shape:?}, expected {expected:?}"
            )));
        }
        Ok(())
    }

    fn read_effective_global_scale(&self, keys: &LinearQuantKeys) -> Result<f32, ModelError> {
        let Some(key) = keys.global_key.as_deref() else {
            return match keys.format {
                LinearQuantFormat::Nvfp4Ct => Ok(1.0),
                _ => Err(quant_error(format!(
                    "NVFP4 ModelOpt weight '{}' is missing its global scale tensor",
                    keys.codes_key
                ))),
            };
        };
        let raw = self.reader.read_raw(key).map_err(weight_error)?;
        let dtype = self.reader.dtype(key).map_err(weight_error)?;
        let scale = linear_effective_global_scale(&raw, dtype, keys.format)
            .map_err(|error| ModelError::Weights(format!("scale '{key}': {error}")))?;
        Ok(scale)
    }

    fn read_nvfp4_parts(
        &self,
        name: &str,
        shape: &[u64],
        keys: &LinearQuantKeys,
    ) -> Result<(Vec<u8>, Vec<u8>, f32), ModelError> {
        let [rows, cols] = shape else {
            return Err(quant_error(format!(
                "NVFP4 weight '{name}' must be rank 2, got {shape:?}"
            )));
        };
        if *rows == 0 || *cols == 0 || !cols.is_multiple_of(16) {
            return Err(quant_error(format!(
                "NVFP4 weight '{name}' shape {shape:?} requires positive rows and cols divisible by 16"
            )));
        }
        let codes_shape = [*rows, cols / 2];
        let scales_shape = [*rows, cols / 16];
        self.require_tensor_shape(&keys.codes_key, &codes_shape, "NVFP4 codes")?;
        self.require_tensor_shape(&keys.scales_key, &scales_shape, "NVFP4 scales")?;
        let codes_dtype = self.reader.dtype(&keys.codes_key).map_err(weight_error)?;
        if codes_dtype != KESTREL_DTYPE_UINT8 {
            return Err(quant_error(format!(
                "NVFP4 codes '{}' must be UINT8, got dtype {codes_dtype}",
                keys.codes_key
            )));
        }
        let scales_dtype = self.reader.dtype(&keys.scales_key).map_err(weight_error)?;
        if scales_dtype != KESTREL_DTYPE_UINT8 && scales_dtype != KESTREL_DTYPE_FP8_E4M3 {
            return Err(quant_error(format!(
                "NVFP4 scales '{}' must be UINT8/F8_E4M3, got dtype {scales_dtype}",
                keys.scales_key
            )));
        }
        let global = self.read_effective_global_scale(keys)?;
        let codes = self
            .reader
            .read_raw(&keys.codes_key)
            .map_err(weight_error)?;
        let scales = self
            .reader
            .read_raw(&keys.scales_key)
            .map_err(weight_error)?;
        Ok((codes, scales, global))
    }

    pub(super) fn prepare_nvfp4_payload(
        &self,
        label: &str,
        shape: &[u64],
        codes: &[u8],
        scales_with_global: &[u8],
    ) -> Result<PreparedWeight, ModelError> {
        let view = WeightView::host_nvfp4(shape, codes, scales_with_global).map_err(|error| {
            ModelError::Weights(format!("invalid NVFP4 weight '{label}': {error}"))
        })?;
        match self.ctx.prepare_weight(&view) {
            Ok(weight) => Ok(weight),
            Err(kestrel_backend::BackendError::Status { code, .. })
                if code == KESTREL_ERR_UNSUPPORTED =>
            {
                Err(ModelError::Unsupported(format!(
                    "backend does not support NVFP4 prepared weight '{label}' (prepare_weight returned KESTREL_ERR_UNSUPPORTED)"
                )))
            }
            Err(error) => Err(backend_error(error)),
        }
    }

    fn prepare_nvfp4_from_parts(
        &self,
        label: &str,
        shape: &[u64],
        codes: &[u8],
        scales_e4m3: &[u8],
        global: f32,
    ) -> Result<PreparedWeight, ModelError> {
        let canonical_scales = nvfp4_scales_with_global(scales_e4m3, global)
            .map_err(|error| ModelError::Weights(format!("{label}: {error}")))?;
        self.prepare_nvfp4_payload(label, shape, codes, &canonical_scales)
    }

    /// Loads a non-dense linear tensor as FP32 values for mixed-format fallback
    /// paths. Returns `None` when the source is a dense float tensor.
    pub(super) fn load_linear_quant_values_f32(
        &self,
        name: &str,
        shape: &[u64],
    ) -> Result<Option<Vec<f32>>, ModelError> {
        let Some(keys) = self.detect_quant_source(name)? else {
            return Ok(None);
        };
        match keys.format {
            LinearQuantFormat::Dense => Ok(None),
            LinearQuantFormat::Nvfp4Ct | LinearQuantFormat::Nvfp4ModelOpt => {
                let (codes, scales_e4m3, global) = self.read_nvfp4_parts(name, shape, &keys)?;
                let canonical = nvfp4_scales_with_global(&scales_e4m3, global)
                    .map_err(|error| ModelError::Weights(format!("{name}: {error}")))?;
                let [rows, cols] = shape else {
                    return Err(quant_error(format!("weight '{name}' must be rank 2")));
                };
                let values = dequantize_nvfp4_canonical_f32(
                    &codes,
                    &canonical,
                    *rows as usize,
                    *cols as usize,
                )
                .map_err(|error| ModelError::Weights(format!("{name}: {error}")))?;
                Ok(Some(values))
            }
            LinearQuantFormat::Fp8Block => {
                let (scale_values, s_rows, s_cols, e5m2) =
                    self.read_fp8_scale_values(&keys, shape)?;
                let [rows_u64, cols_u64] = shape else {
                    return Err(quant_error(format!("weight '{name}' must be rank 2")));
                };
                let rows =
                    usize::try_from(*rows_u64).map_err(|_| quant_error("rows exceed usize"))?;
                let cols =
                    usize::try_from(*cols_u64).map_err(|_| quant_error("cols exceed usize"))?;
                let chunk_rows =
                    ((usize::try_from(STREAM_CHUNK_BYTES).unwrap_or(usize::MAX) / cols).max(1))
                        .min(rows);
                let mut values = Vec::new();
                values
                    .try_reserve_exact(rows.saturating_mul(cols))
                    .map_err(|_| {
                        ModelError::Backend(format!("failed to allocate '{name}' values"))
                    })?;
                let mut row = 0usize;
                while row < rows {
                    let n = chunk_rows.min(rows - row);
                    let start = (row as u64)
                        .checked_mul(*cols_u64)
                        .ok_or_else(|| quant_error("offset overflows"))?;
                    let len = (n as u64)
                        .checked_mul(*cols_u64)
                        .ok_or_else(|| quant_error("length overflows"))?;
                    let raw = self
                        .reader
                        .read_stored_range(&keys.codes_key, start, len)
                        .map_err(weight_error)?;
                    let chunk = dequantize_fp8_block_chunk_f32(
                        &raw,
                        &scale_values,
                        rows,
                        cols,
                        s_rows,
                        s_cols,
                        row,
                        e5m2,
                    )
                    .map_err(|error| ModelError::Weights(format!("{name}: {error}")))?;
                    values.extend_from_slice(&chunk);
                    row += n;
                }
                Ok(Some(values))
            }
        }
    }

    pub(super) fn load_quantized_linear(
        &self,
        name: &str,
        shape: &[u64],
        mode: Qwen4WeightQuant,
    ) -> Result<Option<PreparedWeight>, ModelError> {
        let Some(keys) = self.detect_quant_source(name)? else {
            return Ok(None);
        };
        match keys.format {
            LinearQuantFormat::Dense => Ok(None),
            LinearQuantFormat::Nvfp4Ct | LinearQuantFormat::Nvfp4ModelOpt => {
                let (codes, scales_e4m3, global) = self.read_nvfp4_parts(name, shape, &keys)?;
                Ok(Some(self.prepare_nvfp4_from_parts(
                    name,
                    shape,
                    &codes,
                    &scales_e4m3,
                    global,
                )?))
            }
            LinearQuantFormat::Fp8Block => Ok(Some(
                self.prepare_fp8_block_from_source(name, shape, &keys, mode)?,
            )),
        }
    }

    pub(super) fn load_quantized_concat_rows(
        &self,
        label: &str,
        names: &[&str],
        shape: &[u64],
        mode: Qwen4WeightQuant,
    ) -> Result<Option<PreparedWeight>, ModelError> {
        if self.reader.is_gguf() || names.is_empty() || shape.len() != 2 {
            return Ok(None);
        }
        let rows_per = shape[0] / names.len() as u64;
        if !shape[0].is_multiple_of(names.len() as u64) {
            return Ok(None);
        }
        let mut keys_vec = Vec::with_capacity(names.len());
        let mut all_nvfp4 = true;
        let mut any_quant = false;
        for &name in names {
            let keys = self.detect_quant_source(name)?;
            match &keys {
                Some(keys) if keys.is_nvfp4() => {
                    any_quant = true;
                }
                Some(keys) if keys.format == LinearQuantFormat::Fp8Block => {
                    any_quant = true;
                    all_nvfp4 = false;
                }
                _ => {
                    all_nvfp4 = false;
                }
            }
            keys_vec.push(keys);
        }
        if !any_quant {
            return Ok(None);
        }
        let part_shape = [rows_per, shape[1]];
        if all_nvfp4 {
            let mut parts = Vec::with_capacity(names.len());
            let mut codes_parts = Vec::with_capacity(names.len());
            let mut scales_parts = Vec::with_capacity(names.len());
            let mut globals = Vec::with_capacity(names.len());
            for (index, &name) in names.iter().enumerate() {
                let keys = keys_vec[index].as_ref().expect("nvfp4 keys");
                let (codes, scales_e4m3, global) =
                    self.read_nvfp4_parts(name, &part_shape, keys)?;
                codes_parts.push(codes);
                scales_parts.push(scales_e4m3);
                globals.push(global);
            }
            for index in 0..names.len() {
                parts.push(Nvfp4Part {
                    codes: codes_parts[index].as_slice(),
                    scales_e4m3: scales_parts[index].as_slice(),
                    effective_global_scale: globals[index],
                });
            }
            let (codes, scales_with_global) =
                nvfp4_concat_rows(&parts, rows_per as usize, shape[1] as usize)
                    .map_err(|error| ModelError::Weights(format!("{label}: {error}")))?;
            return self
                .prepare_nvfp4_payload(label, shape, &codes, &scales_with_global)
                .map(Some);
        }
        // Mixed or FP8 concat fallback: decode each source to f32 and apply
        // the requested dense/W8/W4 policy.
        let mut values = Vec::new();
        let per_values = usize::try_from(
            rows_per
                .checked_mul(shape[1])
                .ok_or_else(|| quant_error(format!("{label}: element count overflows")))?,
        )
        .map_err(|_| quant_error(format!("{label}: element count exceeds usize")))?;
        let total = per_values
            .checked_mul(names.len())
            .ok_or_else(|| quant_error(format!("{label}: total element count overflows")))?;
        values
            .try_reserve_exact(total)
            .map_err(|_| ModelError::Backend(format!("failed to allocate '{label}' values")))?;
        for (index, &name) in names.iter().enumerate() {
            let quant_values = match &keys_vec[index] {
                Some(keys) if keys.format != LinearQuantFormat::Dense => {
                    self.load_linear_quant_values_f32(name, &part_shape)?
                }
                _ => None,
            };
            if let Some(part) = quant_values {
                values.extend_from_slice(&part);
            } else {
                self.require_tensor_shape(name, &part_shape, "dense concat source")?;
                let part = self.reader.read_f32(name).map_err(weight_error)?;
                if part.len() != per_values {
                    return Err(quant_error(format!(
                        "source '{name}' has {} values, expected {per_values}",
                        part.len()
                    )));
                }
                values.extend_from_slice(&part);
            }
        }
        self.prepare_f32_values(label, shape, &values, mode)
            .map(Some)
    }

    pub(super) fn load_quantized_selected_rows(
        &self,
        name: &str,
        source_shape: &[u64],
        rows: &[u64],
        out_shape: &[u64],
        mode: Qwen4WeightQuant,
    ) -> Result<Option<PreparedWeight>, ModelError> {
        let Some(keys) = self.detect_quant_source(name)? else {
            return Ok(None);
        };
        if keys.format == LinearQuantFormat::Dense {
            return Ok(None);
        }
        let [total_rows, cols] = source_shape else {
            return Err(quant_error(format!("source '{name}' must be rank 2")));
        };
        if out_shape.len() != 2 || out_shape[0] != rows.len() as u64 || out_shape[1] != *cols {
            return Err(quant_error(format!(
                "selected rows shape {out_shape:?} does not match {} rows and {cols} cols",
                rows.len()
            )));
        }
        if keys.format == LinearQuantFormat::Fp8Block || keys.format == LinearQuantFormat::Dense {
            let values = self
                .load_linear_quant_values_f32(name, source_shape)?
                .ok_or_else(|| quant_error(format!("'{name}' did not decode as quantized")))?;
            let selected = select_f32_rows(&values, *total_rows as usize, *cols as usize, rows)?;
            return self
                .prepare_f32_values(name, out_shape, &selected, mode)
                .map(Some);
        }
        let (codes, scales_e4m3, global) = self.read_nvfp4_parts(name, source_shape, &keys)?;
        let (sel_codes, sel_scales) = nvfp4_select_rows(
            &codes,
            &scales_e4m3,
            *total_rows as usize,
            *cols as usize,
            rows,
            global,
        )
        .map_err(|error| ModelError::Weights(format!("{name}: {error}")))?;
        self.prepare_nvfp4_payload(name, out_shape, &sel_codes, &sel_scales)
            .map(Some)
    }

    pub(super) fn load_quantized_q_proj_split(
        &self,
        name: &str,
        source_shape: &[u64],
        split_shape: &[u64],
        q_rows: &[u64],
        gate_rows: &[u64],
        mode: Qwen4WeightQuant,
    ) -> Result<Option<(PreparedWeight, PreparedWeight)>, ModelError> {
        let Some(keys) = self.detect_quant_source(name)? else {
            return Ok(None);
        };
        if keys.format == LinearQuantFormat::Dense {
            return Ok(None);
        }
        let [total_rows, cols] = source_shape else {
            return Err(quant_error(format!("q_proj '{name}' must be rank 2")));
        };
        if keys.format == LinearQuantFormat::Fp8Block {
            let values = self
                .load_linear_quant_values_f32(name, source_shape)?
                .ok_or_else(|| quant_error(format!("'{name}' did not decode as FP8")))?;
            let q_values = select_f32_rows(&values, *total_rows as usize, *cols as usize, q_rows)?;
            let gate_values =
                select_f32_rows(&values, *total_rows as usize, *cols as usize, gate_rows)?;
            let q_weight =
                self.prepare_f32_values(&format!("{name}[q]"), split_shape, &q_values, mode)?;
            let gate_weight =
                self.prepare_f32_values(&format!("{name}[gate]"), split_shape, &gate_values, mode)?;
            return Ok(Some((q_weight, gate_weight)));
        }
        let (codes, scales_e4m3, global) = self.read_nvfp4_parts(name, source_shape, &keys)?;
        let (q_codes, q_scales) = nvfp4_select_rows(
            &codes,
            &scales_e4m3,
            *total_rows as usize,
            *cols as usize,
            q_rows,
            global,
        )
        .map_err(|error| ModelError::Weights(format!("{name}[q]: {error}")))?;
        let (g_codes, g_scales) = nvfp4_select_rows(
            &codes,
            &scales_e4m3,
            *total_rows as usize,
            *cols as usize,
            gate_rows,
            global,
        )
        .map_err(|error| ModelError::Weights(format!("{name}[gate]: {error}")))?;
        let q_weight =
            self.prepare_nvfp4_payload(&format!("{name}[q]"), split_shape, &q_codes, &q_scales)?;
        let gate_weight =
            self.prepare_nvfp4_payload(&format!("{name}[gate]"), split_shape, &g_codes, &g_scales)?;
        Ok(Some((q_weight, gate_weight)))
    }
}
