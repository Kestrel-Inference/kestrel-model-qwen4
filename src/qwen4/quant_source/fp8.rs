// SPDX-License-Identifier: Apache-2.0

//! Streaming FP8-block conversion for Qwen4 linear and expert weights.

use kestrel_backend::{PreparedWeight, WeightView};
use kestrel_backend_abi::{KESTREL_DTYPE_FP8_E4M3, KESTREL_DTYPE_FP8_E5M2};
use kestrel_weights::{
    LinearQuantKeys, decode_to_f32, dequantize_fp8_block_chunk_f32, dtype_size_bytes,
    encode_f32_values, fp8_scale_dims, quantize_w4_group32, quantize_w8_per_channel,
};

use super::super::options::Qwen4WeightQuant;
use super::super::weight_prep::WeightPreparer;
use super::{STREAM_CHUNK_BYTES, quant_error};
use crate::ModelError;
use crate::error::{backend_error, weight_error};

impl WeightPreparer<'_> {
    pub(crate) fn read_fp8_scale_values(
        &self,
        keys: &LinearQuantKeys,
        shape: &[u64],
    ) -> Result<(Vec<f32>, usize, usize, bool), ModelError> {
        let [rows, cols] = shape else {
            return Err(quant_error(format!(
                "FP8 weight '{}' must be rank 2, got {shape:?}",
                keys.codes_key
            )));
        };
        self.require_tensor_shape(&keys.codes_key, shape, "FP8 weight")?;
        let weight_dtype = self.reader.dtype(&keys.codes_key).map_err(weight_error)?;
        let e5m2 = match weight_dtype {
            KESTREL_DTYPE_FP8_E4M3 => false,
            KESTREL_DTYPE_FP8_E5M2 => true,
            other => {
                return Err(quant_error(format!(
                    "FP8 weight '{}' has non-FP8 dtype {other}",
                    keys.codes_key
                )));
            }
        };
        let scale_shape = self.reader.shape(&keys.scales_key).map_err(weight_error)?;
        let (s_rows, s_cols) = fp8_scale_dims(scale_shape).ok_or_else(|| {
            quant_error(format!(
                "unsupported FP8 scale shape {scale_shape:?} for '{}'",
                keys.scales_key
            ))
        })?;
        if s_rows == 0 || s_cols == 0 {
            return Err(quant_error(format!(
                "FP8 scale '{}' has zero dimension {scale_shape:?}",
                keys.scales_key
            )));
        }
        let scale_raw = self
            .reader
            .read_raw(&keys.scales_key)
            .map_err(weight_error)?;
        let scale_dtype = self.reader.dtype(&keys.scales_key).map_err(weight_error)?;
        let scale_values = decode_to_f32(&scale_raw, scale_dtype)
            .map_err(|error| quant_error(format!("scale '{}': {error}", keys.scales_key)))?;
        if scale_values.len() != s_rows.saturating_mul(s_cols) {
            return Err(quant_error(format!(
                "FP8 scale '{}' has {} values, expected [{s_rows}, {s_cols}]",
                keys.scales_key,
                scale_values.len()
            )));
        }
        let _ = (rows, cols);
        Ok((scale_values, s_rows, s_cols, e5m2))
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    fn convert_fp8_chunks<F>(
        &self,
        label: &str,
        shape: &[u64],
        scale_values: &[f32],
        s_rows: usize,
        s_cols: usize,
        e5m2: bool,
        mode: Qwen4WeightQuant,
        mut read_chunk: F,
    ) -> Result<PreparedWeight, ModelError>
    where
        F: FnMut(usize, usize) -> Result<Vec<u8>, ModelError>,
    {
        let [rows_u64, cols_u64] = shape else {
            return Err(quant_error(format!(
                "FP8 weight '{label}' must be rank 2, got {shape:?}"
            )));
        };
        let rows = usize::try_from(*rows_u64)
            .map_err(|_| quant_error(format!("weight '{label}' rows exceed usize")))?;
        let cols = usize::try_from(*cols_u64)
            .map_err(|_| quant_error(format!("weight '{label}' columns exceed usize")))?;
        if rows == 0 || cols == 0 {
            return Err(quant_error(format!(
                "weight '{label}' shape {shape:?} must be positive"
            )));
        }
        let chunk_rows =
            ((usize::try_from(STREAM_CHUNK_BYTES).unwrap_or(usize::MAX) / cols).max(1)).min(rows);
        match mode {
            Qwen4WeightQuant::Dense => {
                let elem = dtype_size_bytes(self.compute_dtype).ok_or_else(|| {
                    ModelError::Weights(format!(
                        "unsupported compute dtype {} for '{label}'",
                        self.compute_dtype
                    ))
                })?;
                let total = rows
                    .checked_mul(cols)
                    .and_then(|numel| numel.checked_mul(elem))
                    .ok_or_else(|| {
                        quant_error(format!("weight '{label}' dense byte size overflows"))
                    })?;
                let mut out = Vec::new();
                out.try_reserve_exact(total).map_err(|_| {
                    ModelError::Backend(format!("failed to allocate dense '{label}' bytes"))
                })?;
                let mut row = 0usize;
                while row < rows {
                    let n = chunk_rows.min(rows - row);
                    let raw = read_chunk(row, n)?;
                    let values = dequantize_fp8_block_chunk_f32(
                        &raw,
                        scale_values,
                        rows,
                        cols,
                        s_rows,
                        s_cols,
                        row,
                        e5m2,
                    )
                    .map_err(|error| ModelError::Weights(format!("{label}: {error}")))?;
                    out.extend_from_slice(
                        &encode_f32_values(&values, self.compute_dtype).map_err(weight_error)?,
                    );
                    row += n;
                }
                self.prepare_dense_bytes(label, shape, &out)
            }
            Qwen4WeightQuant::W8PerChannel | Qwen4WeightQuant::W4Group32 => {
                if mode == Qwen4WeightQuant::W4Group32 && !cols.is_multiple_of(32) {
                    return Err(ModelError::Unsupported(format!(
                        "weight '{label}' columns {cols} are not divisible by 32 for INT4 quantization"
                    )));
                }
                let rows_u64 = *rows_u64;
                let cols_u64 = *cols_u64;
                let (data_bytes, scale_bytes) = match mode {
                    Qwen4WeightQuant::W8PerChannel => (
                        rows_u64.checked_mul(cols_u64).ok_or_else(|| {
                            quant_error(format!("weight '{label}' W8 data overflows"))
                        })?,
                        rows_u64.checked_mul(2).ok_or_else(|| {
                            quant_error(format!("weight '{label}' W8 scales overflow"))
                        })?,
                    ),
                    Qwen4WeightQuant::W4Group32 => (
                        rows_u64
                            .checked_mul(cols_u64)
                            .and_then(|n| n.checked_div(2))
                            .ok_or_else(|| {
                                quant_error(format!("weight '{label}' W4 data overflows"))
                            })?,
                        rows_u64
                            .checked_mul(cols_u64 / 32)
                            .and_then(|count| count.checked_mul(2))
                            .ok_or_else(|| {
                                quant_error(format!("weight '{label}' W4 scales overflow"))
                            })?,
                    ),
                    Qwen4WeightQuant::Dense => unreachable!(),
                };
                let data_cap = usize::try_from(data_bytes).map_err(|_| {
                    quant_error(format!("weight '{label}' W8/W4 data exceeds usize"))
                })?;
                let scale_cap = usize::try_from(scale_bytes).map_err(|_| {
                    quant_error(format!("weight '{label}' W8/W4 scales exceeds usize"))
                })?;
                let mut data = Vec::new();
                data.try_reserve_exact(data_cap).map_err(|_| {
                    ModelError::Backend(format!("failed to allocate '{label}' data"))
                })?;
                let mut scales = Vec::new();
                scales.try_reserve_exact(scale_cap).map_err(|_| {
                    ModelError::Backend(format!("failed to allocate '{label}' scales"))
                })?;
                let mut row = 0usize;
                while row < rows {
                    let n = chunk_rows.min(rows - row);
                    let raw = read_chunk(row, n)?;
                    let values = dequantize_fp8_block_chunk_f32(
                        &raw,
                        scale_values,
                        rows,
                        cols,
                        s_rows,
                        s_cols,
                        row,
                        e5m2,
                    )
                    .map_err(|error| ModelError::Weights(format!("{label}: {error}")))?;
                    let (chunk_data, chunk_scales) = match mode {
                        Qwen4WeightQuant::W8PerChannel => {
                            quantize_w8_per_channel(&values, n as u64, cols_u64, label)
                        }
                        Qwen4WeightQuant::W4Group32 => {
                            quantize_w4_group32(&values, n as u64, cols_u64, label)
                        }
                        Qwen4WeightQuant::Dense => unreachable!(),
                    }
                    .map_err(weight_error)?;
                    data.extend_from_slice(&chunk_data);
                    scales.extend_from_slice(&chunk_scales);
                    row += n;
                }
                let view = match mode {
                    Qwen4WeightQuant::W8PerChannel => {
                        WeightView::host_per_channel_int8(shape, &data, &scales)
                    }
                    Qwen4WeightQuant::W4Group32 => {
                        WeightView::host_block_scaled_int4(shape, &data, &scales, 32)
                    }
                    Qwen4WeightQuant::Dense => unreachable!(),
                }
                .map_err(|error| {
                    ModelError::Weights(format!("invalid weight '{label}': {error}"))
                })?;
                self.ctx.prepare_weight(&view).map_err(backend_error)
            }
        }
    }

    pub(crate) fn prepare_fp8_block_from_source(
        &self,
        name: &str,
        shape: &[u64],
        keys: &LinearQuantKeys,
        mode: Qwen4WeightQuant,
    ) -> Result<PreparedWeight, ModelError> {
        let (scale_values, s_rows, s_cols, e5m2) = self.read_fp8_scale_values(keys, shape)?;
        let weight_key = keys.codes_key.clone();
        self.convert_fp8_chunks(
            name,
            shape,
            &scale_values,
            s_rows,
            s_cols,
            e5m2,
            mode,
            |row, n| {
                let rows_u64 =
                    u64::try_from(n).map_err(|_| quant_error("chunk rows exceed u64"))?;
                let cols = shape[1];
                let start = u64::try_from(row)
                    .map_err(|_| quant_error("chunk row index exceeds u64"))?
                    .checked_mul(cols)
                    .ok_or_else(|| quant_error("chunk byte offset overflows"))?;
                let len = rows_u64
                    .checked_mul(cols)
                    .ok_or_else(|| quant_error("chunk byte length overflows"))?;
                self.reader
                    .read_stored_range(&weight_key, start, len)
                    .map_err(weight_error)
            },
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub(crate) fn prepare_fp8_block_bytes(
        &self,
        label: &str,
        shape: &[u64],
        weight_bytes: &[u8],
        scale_values: &[f32],
        s_rows: usize,
        s_cols: usize,
        e5m2: bool,
        mode: Qwen4WeightQuant,
    ) -> Result<PreparedWeight, ModelError> {
        let cols = crate::qwen4::helpers::host_dimension(shape[1])?;
        if !weight_bytes.len().is_multiple_of(cols) {
            return Err(quant_error(format!(
                "FP8 expert weight '{label}' bytes {} not divisible by cols {cols}",
                weight_bytes.len()
            )));
        }
        self.convert_fp8_chunks(
            label,
            shape,
            scale_values,
            s_rows,
            s_cols,
            e5m2,
            mode,
            |row, n| {
                let start = row * cols;
                let end = start + n * cols;
                weight_bytes
                    .get(start..end)
                    .map(|sl| sl.to_vec())
                    .ok_or_else(|| quant_error(format!("FP8 expert '{label}' chunk out of range")))
            },
        )
    }
}
