// SPDX-License-Identifier: Apache-2.0

//! Shared weight preparation helpers for dense and quantized Qwen4 loading.

use kestrel_backend::{BackendError, Context, HostQuantKind, PreparedWeight, WeightView};
use kestrel_backend_abi::KESTREL_ERR_UNSUPPORTED;
use kestrel_weights::{
    GgufQuantType, W4_GROUP_SIZE, WeightReader, encode_f32_values, quantize_w4_group32,
    quantize_w8_per_channel,
};

use super::gguf_tensor::{RawQuantizedMatrix, RawTensorReader, raw_matrix_byte_len, raw_row_bytes};
use super::options::Qwen4WeightQuant;
use crate::ModelError;
use crate::error::{backend_error, weight_error};

pub(super) const fn host_quant_kind(quant: GgufQuantType) -> HostQuantKind {
    match quant {
        GgufQuantType::Q4_0 => HostQuantKind::GgufQ4_0,
        GgufQuantType::Q4_1 => HostQuantKind::GgufQ4_1,
        GgufQuantType::Q5_0 => HostQuantKind::GgufQ5_0,
        GgufQuantType::Q5_1 => HostQuantKind::GgufQ5_1,
        GgufQuantType::Q8_0 => HostQuantKind::GgufQ8_0,
        GgufQuantType::Q8_1 => HostQuantKind::GgufQ8_1,
        GgufQuantType::Q2_K => HostQuantKind::GgufQ2_K,
        GgufQuantType::Q3_K => HostQuantKind::GgufQ3_K,
        GgufQuantType::Q4_K => HostQuantKind::GgufQ4_K,
        GgufQuantType::Q5_K => HostQuantKind::GgufQ5_K,
        GgufQuantType::Q6_K => HostQuantKind::GgufQ6_K,
        GgufQuantType::Q8_K => HostQuantKind::GgufQ8_K,
        GgufQuantType::IQ4_NL => HostQuantKind::GgufIQ4_NL,
        GgufQuantType::IQ4_XS => HostQuantKind::GgufIQ4_XS,
        GgufQuantType::IQ3_XXS => HostQuantKind::GgufIQ3_XXS,
        GgufQuantType::IQ3_S => HostQuantKind::GgufIQ3_S,
        GgufQuantType::IQ2_XXS => HostQuantKind::GgufIQ2_XXS,
        GgufQuantType::IQ2_XS => HostQuantKind::GgufIQ2_XS,
        GgufQuantType::IQ2_S => HostQuantKind::GgufIQ2_S,
        GgufQuantType::IQ1_S => HostQuantKind::GgufIQ1_S,
        GgufQuantType::IQ1_M => HostQuantKind::GgufIQ1_M,
    }
}

pub(super) fn gather_raw_rows(
    raw: &[u8],
    quant: GgufQuantType,
    total_rows: u64,
    cols: u64,
    rows: &[u64],
    label: &str,
) -> Result<Vec<u8>, ModelError> {
    let row_bytes = raw_row_bytes(quant, cols, label)?;
    let expected = raw_matrix_byte_len(quant, total_rows, cols, label)?;
    if raw.len() as u64 != expected {
        return Err(ModelError::Weights(format!(
            "{label}: raw payload has {} bytes, expected {expected}",
            raw.len()
        )));
    }
    let row_bytes_usize = usize::try_from(row_bytes)
        .map_err(|_| ModelError::Weights(format!("{label}: row byte size exceeds usize")))?;
    let capacity = rows
        .len()
        .checked_mul(row_bytes_usize)
        .ok_or_else(|| ModelError::Weights(format!("{label}: gathered row bytes overflow")))?;
    let mut out = Vec::new();
    out.try_reserve_exact(capacity)
        .map_err(|_| ModelError::Backend(format!("failed to allocate {label} raw rows")))?;
    for &row in rows {
        if row >= total_rows {
            return Err(ModelError::Weights(format!(
                "{label}: row {row} is outside matrix with {total_rows} rows"
            )));
        }
        let start_u64 = row
            .checked_mul(row_bytes)
            .ok_or_else(|| ModelError::Weights(format!("{label}: row offset overflows")))?;
        let start = usize::try_from(start_u64)
            .map_err(|_| ModelError::Weights(format!("{label}: row offset exceeds usize")))?;
        let end = start
            .checked_add(row_bytes_usize)
            .ok_or_else(|| ModelError::Weights(format!("{label}: row range overflows")))?;
        let slice = raw
            .get(start..end)
            .ok_or_else(|| ModelError::Weights(format!("{label}: row {row} is out of payload")))?;
        out.extend_from_slice(slice);
    }
    Ok(out)
}

pub(super) fn concat_raw_matrices(
    quant: GgufQuantType,
    rows_per_part: u64,
    cols: u64,
    parts: &[&[u8]],
    label: &str,
) -> Result<Vec<u8>, ModelError> {
    let part_bytes = raw_matrix_byte_len(quant, rows_per_part, cols, label)?;
    let total = part_bytes
        .checked_mul(parts.len() as u64)
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(|| ModelError::Weights(format!("{label}: concatenated raw bytes overflow")))?;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| ModelError::Backend(format!("failed to allocate {label} raw bytes")))?;
    for (index, part) in parts.iter().enumerate() {
        if part.len() as u64 != part_bytes {
            return Err(ModelError::Weights(format!(
                "{label}: source {index} has {} raw bytes, expected {part_bytes}",
                part.len()
            )));
        }
        out.extend_from_slice(part);
    }
    Ok(out)
}

fn native_prepare_error(label: &str, kind: HostQuantKind, error: BackendError) -> ModelError {
    match error {
        BackendError::Status { code, .. } if code == KESTREL_ERR_UNSUPPORTED => {
            ModelError::Unsupported(format!(
                "backend does not support native GGUF weight kind {kind:?} for '{label}' (prepare_weight returned KESTREL_ERR_UNSUPPORTED); refusing to canonicalize"
            ))
        }
        other => backend_error(other),
    }
}

pub(super) struct WeightPreparer<'a> {
    pub(super) ctx: &'a Context,
    pub(super) reader: &'a WeightReader,
    pub(super) compute_dtype: u32,
}

impl<'a> WeightPreparer<'a> {
    pub(super) fn new(ctx: &'a Context, reader: &'a WeightReader, compute_dtype: u32) -> Self {
        Self {
            ctx,
            reader,
            compute_dtype,
        }
    }

    pub(super) fn require_shape(&self, name: &str, expected: &[u64]) -> Result<(), ModelError> {
        let shape = self.reader.shape(name).map_err(weight_error)?;
        if shape != expected {
            return Err(ModelError::Weights(format!(
                "tensor '{name}' has shape {shape:?}, expected {expected:?}"
            )));
        }
        Ok(())
    }

    pub(super) fn encode_dense(&self, values: &[f32]) -> Result<Vec<u8>, ModelError> {
        encode_f32_values(values, self.compute_dtype).map_err(weight_error)
    }

    pub(super) fn prepare_dense_bytes(
        &self,
        label: &str,
        shape: &[u64],
        bytes: &[u8],
    ) -> Result<PreparedWeight, ModelError> {
        let view = WeightView::host(self.compute_dtype, shape, bytes)
            .map_err(|error| ModelError::Weights(format!("invalid weight '{label}': {error}")))?;
        self.ctx.prepare_weight(&view).map_err(backend_error)
    }

    pub(super) fn prepare_f32_values(
        &self,
        label: &str,
        shape: &[u64],
        values: &[f32],
        mode: Qwen4WeightQuant,
    ) -> Result<PreparedWeight, ModelError> {
        if shape.len() != 2 {
            return Err(ModelError::Weights(format!(
                "weight '{label}' must be rank 2, got shape {shape:?}"
            )));
        }
        let expected = shape[0]
            .checked_mul(shape[1])
            .and_then(|count| usize::try_from(count).ok())
            .ok_or_else(|| {
                ModelError::Weights(format!("weight '{label}' element count overflows"))
            })?;
        if values.len() != expected {
            return Err(ModelError::Weights(format!(
                "weight '{label}' has {} values, expected shape {shape:?} ({expected})",
                values.len()
            )));
        }
        match mode {
            Qwen4WeightQuant::Dense => {
                let bytes = self.encode_dense(values)?;
                self.prepare_dense_bytes(label, shape, &bytes)
            }
            Qwen4WeightQuant::W4Group32 => {
                if !shape[1].is_multiple_of(W4_GROUP_SIZE) {
                    return Err(ModelError::Unsupported(format!(
                        "weight '{label}' columns {} are not divisible by {W4_GROUP_SIZE} for INT4 quantization",
                        shape[1]
                    )));
                }
                let (data, scales) =
                    quantize_w4_group32(values, shape[0], shape[1], label).map_err(weight_error)?;
                let view = WeightView::host_block_scaled_int4(shape, &data, &scales, 32).map_err(
                    |error| ModelError::Weights(format!("invalid INT4 weight '{label}': {error}")),
                )?;
                self.ctx.prepare_weight(&view).map_err(backend_error)
            }
            Qwen4WeightQuant::W8PerChannel => {
                let (data, scales) = quantize_w8_per_channel(values, shape[0], shape[1], label)
                    .map_err(weight_error)?;
                let view =
                    WeightView::host_per_channel_int8(shape, &data, &scales).map_err(|error| {
                        ModelError::Weights(format!("invalid INT8 weight '{label}': {error}"))
                    })?;
                self.ctx.prepare_weight(&view).map_err(backend_error)
            }
        }
    }

    pub(super) fn native_matrix_source(
        &self,
        name: &str,
        expected_shape: &[u64],
        label: &str,
    ) -> Result<Option<RawQuantizedMatrix>, ModelError> {
        let Some(raw) = RawTensorReader::open_if_quantized(self.reader, name)? else {
            return Ok(None);
        };
        raw.read_quantized_matrix(expected_shape, label)
    }

    pub(super) fn prepare_native_rows(
        &self,
        source: &RawQuantizedMatrix,
        label: &str,
        rows: &[u64],
    ) -> Result<PreparedWeight, ModelError> {
        if rows.is_empty() {
            return Err(ModelError::Weights(format!(
                "native weight '{label}' selects no rows"
            )));
        }
        let bytes = gather_raw_rows(
            &source.data,
            source.quant,
            source.rows,
            source.cols,
            rows,
            label,
        )?;
        let row_count = u64::try_from(rows.len())
            .map_err(|_| ModelError::Weights(format!("{label}: row count exceeds u64")))?;
        self.prepare_native_matrix(label, &[row_count, source.cols], source.quant, &bytes)
    }

    pub(super) fn prepare_native_matrix(
        &self,
        label: &str,
        shape: &[u64],
        quant: GgufQuantType,
        bytes: &[u8],
    ) -> Result<PreparedWeight, ModelError> {
        let kind = host_quant_kind(quant);
        let view = WeightView::host_native_quant(kind, shape, bytes).map_err(|error| {
            ModelError::Weights(format!("invalid native GGUF weight '{label}': {error}"))
        })?;
        self.ctx
            .prepare_weight(&view)
            .map_err(|error| native_prepare_error(label, kind, error))
    }

    pub(super) fn load_prepared(
        &self,
        name: &str,
        shape: &[u64],
        mode: Qwen4WeightQuant,
    ) -> Result<PreparedWeight, ModelError> {
        if let Some(prepared) = self.load_quantized_linear(name, shape, mode)? {
            return Ok(prepared);
        }
        self.require_shape(name, shape)?;
        if let Some(source) = self.native_matrix_source(name, shape, name)? {
            return self.prepare_native_matrix(name, shape, source.quant, &source.data);
        }
        match mode {
            Qwen4WeightQuant::Dense => {
                let bytes = self
                    .reader
                    .read_converted(name, self.compute_dtype)
                    .map_err(weight_error)?;
                let expected = shape
                    .iter()
                    .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
                    .and_then(|numel| {
                        kestrel_weights::dtype_size_bytes(self.compute_dtype)
                            .and_then(|size| numel.checked_mul(size as u64))
                    })
                    .ok_or_else(|| {
                        ModelError::Weights(format!("weight '{name}' size overflows"))
                    })?;
                if expected != bytes.len() as u64 {
                    return Err(ModelError::Weights(format!(
                        "tensor '{name}' converted length {} does not match expected {expected}",
                        bytes.len()
                    )));
                }
                self.prepare_dense_bytes(name, shape, &bytes)
            }
            _ => {
                let values = self.reader.read_f32(name).map_err(weight_error)?;
                self.prepare_f32_values(name, shape, &values, mode)
            }
        }
    }

    pub(super) fn load_concat_rows(
        &self,
        label: &str,
        names: &[&str],
        shape: &[u64],
        mode: Qwen4WeightQuant,
    ) -> Result<PreparedWeight, ModelError> {
        if names.is_empty() {
            return Err(ModelError::Weights(format!(
                "no source tensors for concatenated weight '{label}'"
            )));
        }
        if shape.len() != 2 || shape[1] == 0 {
            return Err(ModelError::Weights(format!(
                "concatenated weight '{label}' has invalid shape {shape:?}"
            )));
        }
        let cols = shape[1];
        if !shape[0].is_multiple_of(names.len() as u64) {
            return Err(ModelError::Weights(format!(
                "concatenated weight '{label}' rows {} are not divisible by {} sources",
                shape[0],
                names.len()
            )));
        }
        let rows_per = shape[0] / names.len() as u64;
        if let Some(prepared) = self.load_quantized_concat_rows(label, names, shape, mode)? {
            return Ok(prepared);
        }
        for &name in names {
            self.require_shape(name, &[rows_per, cols])?;
        }
        if let Some(prepared) = self.load_native_concat_rows(label, names, shape, rows_per, cols)? {
            return Ok(prepared);
        }
        match mode {
            Qwen4WeightQuant::Dense => {
                let (bytes, dims) = self
                    .reader
                    .concat_rows_converted(names, self.compute_dtype)
                    .map_err(weight_error)?;
                if dims != shape {
                    return Err(ModelError::Weights(format!(
                        "concatenated tensor '{label}' has shape {dims:?}, expected {shape:?}"
                    )));
                }
                let expected = rows_per
                    .checked_mul(cols)
                    .and_then(|numel| numel.checked_mul(names.len() as u64))
                    .and_then(|numel| {
                        kestrel_weights::dtype_size_bytes(self.compute_dtype)
                            .and_then(|size| numel.checked_mul(size as u64))
                    })
                    .ok_or_else(|| {
                        ModelError::Weights(format!("weight '{label}' size overflows"))
                    })?;
                if expected != bytes.len() as u64 {
                    return Err(ModelError::Weights(format!(
                        "concatenated tensor '{label}' has {} bytes, expected {expected}",
                        bytes.len()
                    )));
                }
                self.prepare_dense_bytes(label, shape, &bytes)
            }
            _ => {
                let per_values = rows_per
                    .checked_mul(cols)
                    .and_then(|count| usize::try_from(count).ok())
                    .ok_or_else(|| {
                        ModelError::Weights(format!("weight '{label}' size overflows"))
                    })?;
                let total = per_values.checked_mul(names.len()).ok_or_else(|| {
                    ModelError::Weights(format!("weight '{label}' total size overflows"))
                })?;
                let mut values = Vec::new();
                values.try_reserve_exact(total).map_err(|_| {
                    ModelError::Backend(format!("failed to allocate weight '{label}' values"))
                })?;
                for &name in names {
                    let part = self.reader.read_f32(name).map_err(weight_error)?;
                    if part.len() != per_values {
                        return Err(ModelError::Weights(format!(
                            "tensor '{name}' has {} values, expected {per_values}",
                            part.len()
                        )));
                    }
                    values.extend_from_slice(&part);
                }
                self.prepare_f32_values(label, shape, &values, mode)
            }
        }
    }

    fn load_native_concat_rows(
        &self,
        label: &str,
        names: &[&str],
        shape: &[u64],
        rows_per: u64,
        cols: u64,
    ) -> Result<Option<PreparedWeight>, ModelError> {
        if !self.reader.is_gguf() {
            return Ok(None);
        }
        let mut quant: Option<GgufQuantType> = None;
        for &name in names {
            let info = self.reader.storage_info(name).map_err(weight_error)?;
            let Some(ggml_type) = info.ggml_quant_type else {
                return Ok(None);
            };
            let source_quant = GgufQuantType::from_ggml_type(ggml_type).ok_or_else(|| {
                ModelError::Unsupported(format!(
                    "GGUF tensor '{name}' uses unsupported GGML quantization type {ggml_type}"
                ))
            })?;
            if !cols.is_multiple_of(source_quant.block_elements() as u64) {
                return Ok(None);
            }
            if let Some(previous) = quant {
                if previous != source_quant {
                    return Ok(None);
                }
            } else {
                quant = Some(source_quant);
            }
        }
        let Some(quant) = quant else {
            return Ok(None);
        };
        let mut parts = Vec::new();
        parts
            .try_reserve_exact(names.len())
            .map_err(|_| ModelError::Backend(format!("failed to allocate '{label}' sources")))?;
        for &name in names {
            let Some(raw) = RawTensorReader::open_if_quantized(self.reader, name)? else {
                return Ok(None);
            };
            let matrix = raw
                .read_quantized_matrix(&[rows_per, cols], name)?
                .ok_or_else(|| {
                    ModelError::Weights(format!(
                        "native concatenated weight '{label}' source '{name}' is not readable"
                    ))
                })?;
            parts.push(matrix.data);
        }
        let slices: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
        let bytes = concat_raw_matrices(quant, rows_per, cols, &slices, label)?;
        self.prepare_native_matrix(label, shape, quant, &bytes)
            .map(Some)
    }
}

/// Loads one packed expert tensor `[experts, rows, cols]` into prepared
/// per-expert weights using `mode` for each expert block.
#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn load_packed_experts(
    prep: &WeightPreparer<'_>,
    compute_dtype: u32,
    name: &str,
    packed_shape: &[u64],
    experts: usize,
    rows: u64,
    cols: u64,
    mode: Qwen4WeightQuant,
) -> Result<Vec<PreparedWeight>, ModelError> {
    use crate::error::weight_error;
    let shape = [rows, cols];
    let mut weights = Vec::new();
    weights.try_reserve_exact(experts).map_err(|_| {
        ModelError::Backend(format!("failed to reserve expert weights from '{name}'"))
    })?;
    match mode {
        Qwen4WeightQuant::Dense => {
            prep.require_shape(name, packed_shape)?;
            let bytes = prep
                .reader
                .read_converted(name, compute_dtype)
                .map_err(weight_error)?;
            let elem = kestrel_weights::dtype_size_bytes(compute_dtype).ok_or_else(|| {
                ModelError::Weights(format!("unsupported compute dtype {compute_dtype}"))
            })?;
            let block_bytes = rows
                .checked_mul(cols)
                .and_then(|count| count.checked_mul(elem as u64))
                .ok_or_else(|| {
                    ModelError::Weights(format!("packed block size for '{name}' overflows"))
                })?;
            let block_bytes_usize = usize::try_from(block_bytes).map_err(|_| {
                ModelError::Weights(format!("packed block byte size for '{name}' exceeds usize"))
            })?;
            let expected = block_bytes.checked_mul(experts as u64).ok_or_else(|| {
                ModelError::Weights(format!("packed tensor '{name}' size overflows"))
            })?;
            if bytes.len() as u64 != expected {
                return Err(ModelError::Weights(format!(
                    "packed tensor '{name}' has {} bytes, expected {expected}",
                    bytes.len()
                )));
            }
            for expert in 0..experts {
                let start = expert.checked_mul(block_bytes_usize).ok_or_else(|| {
                    ModelError::Weights(format!("packed offset for '{name}' overflows"))
                })?;
                let end = start + block_bytes_usize;
                let slice = bytes.get(start..end).ok_or_else(|| {
                    ModelError::Weights(format!(
                        "packed tensor '{name}' does not contain expert {expert}"
                    ))
                })?;
                weights.push(prep.prepare_dense_bytes(
                    &format!("{name}[{expert}]"),
                    &shape,
                    slice,
                )?);
            }
        }
        mode => {
            prep.require_shape(name, packed_shape)?;
            let values = prep.reader.read_f32(name).map_err(weight_error)?;
            let per_expert = rows
                .checked_mul(cols)
                .and_then(|count| usize::try_from(count).ok())
                .ok_or_else(|| ModelError::Weights(format!("packed tensor '{name}' overflows")))?;
            let expected = per_expert.checked_mul(experts).ok_or_else(|| {
                ModelError::Weights(format!("packed tensor '{name}' value count overflows"))
            })?;
            if values.len() != expected {
                return Err(ModelError::Weights(format!(
                    "packed tensor '{name}' has {} values, expected {expected}",
                    values.len()
                )));
            }
            for expert in 0..experts {
                let start = expert * per_expert;
                weights.push(prep.prepare_f32_values(
                    &format!("{name}[{expert}]"),
                    &shape,
                    &values[start..start + per_expert],
                    mode,
                )?);
            }
        }
    }
    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_row_gather_concat_and_quant_kind_mapping_are_exact() {
        let stored: Vec<u8> = (0..4 * 34).map(|index| (index % 251) as u8).collect();
        let permuted = gather_raw_rows(&stored, GgufQuantType::Q8_0, 4, 32, &[2, 0], "permute")
            .expect("gather rows");
        let mut expected = Vec::new();
        expected.extend_from_slice(&stored[68..102]);
        expected.extend_from_slice(&stored[..34]);
        assert_eq!(permuted, expected);
        let parts = [&stored[..68], &stored[68..]];
        let concatenated =
            concat_raw_matrices(GgufQuantType::Q8_0, 2, 32, &parts, "concat").expect("concat");
        assert_eq!(concatenated, stored);
        let q6_raw: Vec<u8> = (0..3 * 210).map(|index| (index % 251) as u8).collect();
        let q6_rows = gather_raw_rows(&q6_raw, GgufQuantType::Q6_K, 3, 256, &[2, 0], "q6k rows")
            .expect("q6k gather");
        assert_eq!(&q6_rows[..210], &q6_raw[420..630]);
        assert_eq!(&q6_rows[210..], &q6_raw[..210]);
        assert!(gather_raw_rows(&stored, GgufQuantType::Q8_0, 4, 32, &[4], "oob").is_err());
        assert!(
            gather_raw_rows(
                &stored[..stored.len() - 1],
                GgufQuantType::Q8_0,
                4,
                32,
                &[0],
                "short"
            )
            .is_err()
        );
        assert!(
            concat_raw_matrices(GgufQuantType::Q8_0, 2, 32, &[&stored[..34]], "bad part").is_err()
        );
        let view = WeightView::host_native_quant(HostQuantKind::GgufQ8_0, &[4, 32], &stored)
            .expect("native view validation");
        assert_eq!(view.shape(), [4, 32]);
        for quant in [
            GgufQuantType::Q4_0,
            GgufQuantType::Q4_1,
            GgufQuantType::Q5_0,
            GgufQuantType::Q5_1,
            GgufQuantType::Q8_0,
            GgufQuantType::Q8_1,
            GgufQuantType::Q2_K,
            GgufQuantType::Q3_K,
            GgufQuantType::Q4_K,
            GgufQuantType::Q5_K,
            GgufQuantType::Q6_K,
            GgufQuantType::Q8_K,
            GgufQuantType::IQ4_NL,
            GgufQuantType::IQ4_XS,
        ] {
            let kind = host_quant_kind(quant);
            assert_eq!(
                HostQuantKind::from_abi_quant_kind(kind.abi_quant_kind()),
                Some(kind)
            );
            assert_eq!(
                kind.native_block_info(),
                Some((quant.block_elements() as u32, quant.block_bytes() as u32))
            );
        }
    }

    #[test]
    fn unsupported_backend_native_kind_fails_closed() {
        let kind = HostQuantKind::GgufQ4_K;
        let error = native_prepare_error(
            "test.weight",
            kind,
            BackendError::status("prepare_weight", KESTREL_ERR_UNSUPPORTED),
        );
        match error {
            ModelError::Unsupported(message) => {
                assert!(message.contains("GgufQ4_K"));
                assert!(message.contains("KESTREL_ERR_UNSUPPORTED"));
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }
}
