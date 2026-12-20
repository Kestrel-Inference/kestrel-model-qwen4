// SPDX-License-Identifier: Apache-2.0

//! Device `ExpertPool` upload for routed experts, including native raw-block
//! descriptors and canonical conversion when a mixed-format model must use a
//! canonical pool.

use kestrel_backend::{
    BackendError, ExpertPool, ExpertUpload, HostQuantKind, HostQuantMatrix, Stream,
};
use kestrel_backend_abi::KESTREL_ERR_UNSUPPORTED;
use kestrel_quant::{NativeQuantFormat, QuantFormat};

use super::format::{MatrixFormat, decode_native_to_f32};
use super::store::{MatrixLocation, OffloadedExpert, OwnedExpertMatrices, quantize_for_format};
use crate::ModelError;

/// One expert in a batched device pool upload; the referenced matrices stay
/// alive until the batch call returns.
#[derive(Debug, Clone, Copy)]
pub(super) struct ExpertUploadRequest<'a> {
    pub(super) slot: u32,
    pub(super) expert: usize,
    pub(super) descriptor: &'a OffloadedExpert,
    pub(super) matrices: &'a OwnedExpertMatrices,
}

/// Reusable scratch for converting native blocks to canonical upload bytes,
/// one entry per expert in a batch.
#[derive(Default)]
struct UploadEntryScratch {
    gate_up_values: Vec<f32>,
    gate_up_data: Vec<u8>,
    gate_up_scales: Vec<u8>,
    down_values: Vec<f32>,
    down_data: Vec<u8>,
    down_scales: Vec<u8>,
}

impl UploadEntryScratch {
    fn clear(&mut self) {
        self.gate_up_values.clear();
        self.gate_up_data.clear();
        self.gate_up_scales.clear();
        self.down_values.clear();
        self.down_data.clear();
        self.down_scales.clear();
    }
}

#[derive(Default)]
pub(super) struct UploadScratch {
    entries: Vec<UploadEntryScratch>,
}

impl UploadScratch {
    fn ensure_entries(&mut self, len: usize) {
        if self.entries.len() < len {
            self.entries.resize_with(len, UploadEntryScratch::default);
        }
    }
}

pub(super) fn expert_cache_key(layer_idx: usize, expert: usize) -> Result<u64, ModelError> {
    let layer = u32::try_from(layer_idx)
        .map_err(|_| ModelError::Backend("layer exceeds u32".to_string()))?;
    let expert =
        u32::try_from(expert).map_err(|_| ModelError::Backend("expert exceeds u32".to_string()))?;
    Ok((u64::from(layer) << 32) | u64::from(expert))
}

/// Uploads a batch of experts with one `expert_pool_upload_batch` call.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
pub(super) fn upload_expert_batch(
    pool: &ExpertPool,
    stream: &Stream,
    pool_format: MatrixFormat,
    layer_idx: usize,
    requests: &[ExpertUploadRequest<'_>],
    scratch: &mut UploadScratch,
) -> Result<u64, ModelError> {
    scratch.ensure_entries(requests.len());
    for (index, request) in requests.iter().enumerate() {
        let entry = &mut scratch.entries[index];
        entry.clear();
        let cache_key = expert_cache_key(layer_idx, request.expert)?;
        {
            let _matrix = prepare_host_matrix(
                &request.descriptor.gate_up,
                "gate_up",
                cache_key,
                pool_format,
                &request.matrices.gate_up_data,
                &request.matrices.gate_up_scales,
                &mut entry.gate_up_values,
                &mut entry.gate_up_data,
                &mut entry.gate_up_scales,
            )?;
        }
        {
            let _matrix = prepare_host_matrix(
                &request.descriptor.down,
                "down",
                cache_key,
                pool_format,
                &request.matrices.down_data,
                &request.matrices.down_scales,
                &mut entry.down_values,
                &mut entry.down_data,
                &mut entry.down_scales,
            )?;
        }
    }
    let mut uploads = Vec::with_capacity(requests.len());
    let mut uploaded = 0u64;
    for (index, request) in requests.iter().enumerate() {
        let entry = &scratch.entries[index];
        let cache_key = expert_cache_key(layer_idx, request.expert)?;
        let gate_up = build_host_matrix(
            &request.descriptor.gate_up,
            cache_key,
            pool_format,
            &request.matrices.gate_up_data,
            &request.matrices.gate_up_scales,
            &entry.gate_up_data,
            &entry.gate_up_scales,
        );
        let down = build_host_matrix(
            &request.descriptor.down,
            cache_key,
            pool_format,
            &request.matrices.down_data,
            &request.matrices.down_scales,
            &entry.down_data,
            &entry.down_scales,
        );
        uploaded = uploaded
            .checked_add(gate_up.data.len() as u64)
            .and_then(|bytes| bytes.checked_add(gate_up.scales.len() as u64))
            .and_then(|bytes| bytes.checked_add(down.data.len() as u64))
            .and_then(|bytes| bytes.checked_add(down.scales.len() as u64))
            .ok_or_else(|| {
                ModelError::Backend("uploaded expert byte count overflows u64".to_string())
            })?;
        uploads.push(ExpertUpload {
            slot: request.slot,
            gate_up,
            down,
        });
    }
    pool.upload_batch(stream, &uploads).map_err(|error| {
        pool_error(
            error,
            pool_format.host_quant_kind(),
            "expert_pool_upload_batch",
        )
    })?;
    Ok(uploaded)
}

fn build_host_matrix<'a>(
    location: &MatrixLocation,
    cache_key: u64,
    pool_format: MatrixFormat,
    source_data: &'a [u8],
    source_scales: &'a [u8],
    converted_data: &'a [u8],
    converted_scales: &'a [u8],
) -> HostQuantMatrix<'a> {
    match pool_format {
        MatrixFormat::Canonical(format) => {
            let converted = matches!(
                location.format,
                MatrixFormat::Native(_) | MatrixFormat::Nvfp4
            );
            let (data, scales) = if converted {
                (converted_data, converted_scales)
            } else {
                (source_data, source_scales)
            };
            canonical_host_matrix(
                format,
                location.rows,
                location.cols,
                cache_key,
                data,
                scales,
            )
        }
        MatrixFormat::Native(_) => HostQuantMatrix {
            kind: pool_format.host_quant_kind(),
            rows: location.rows,
            cols: location.cols,
            cache_key,
            data: source_data,
            scales: &[],
        },
        MatrixFormat::Nvfp4 => HostQuantMatrix {
            kind: HostQuantKind::Nvfp4,
            rows: location.rows,
            cols: location.cols,
            cache_key,
            data: source_data,
            scales: source_scales,
        },
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
fn prepare_host_matrix<'a>(
    location: &MatrixLocation,
    label: &str,
    cache_key: u64,
    pool_format: MatrixFormat,
    source_data: &'a [u8],
    source_scales: &'a [u8],
    values_scratch: &'a mut Vec<f32>,
    data_scratch: &'a mut Vec<u8>,
    scales_scratch: &'a mut Vec<u8>,
) -> Result<HostQuantMatrix<'a>, ModelError> {
    let rows = location.rows;
    let cols = location.cols;
    match (pool_format, location.format) {
        (MatrixFormat::Native(pool_native), MatrixFormat::Native(matrix_native))
            if pool_native == matrix_native =>
        {
            let kind = MatrixFormat::Native(pool_native).host_quant_kind();
            HostQuantMatrix::native(kind, rows, cols, cache_key, source_data).map_err(|error| {
                ModelError::Backend(format!(
                    "failed to build native host matrix for {label}: {error}"
                ))
            })
        }
        (MatrixFormat::Native(pool_native), MatrixFormat::Native(matrix_native)) => {
            Err(ModelError::Unsupported(format!(
                "expert {label} native format {matrix_native:?} cannot be uploaded to a {pool_native:?} native pool",
            )))
        }
        (MatrixFormat::Native(_), MatrixFormat::Canonical(matrix_canonical)) => {
            Err(ModelError::Unsupported(format!(
                "expert {label} canonical format {matrix_canonical:?} cannot be uploaded to a native pool",
            )))
        }
        (MatrixFormat::Native(_), MatrixFormat::Nvfp4) => Err(ModelError::Unsupported(format!(
            "expert {label} NVFP4 matrix cannot be uploaded to a native pool",
        ))),
        (MatrixFormat::Canonical(pool_canonical), MatrixFormat::Canonical(matrix_canonical))
            if pool_canonical == matrix_canonical =>
        {
            Ok(canonical_host_matrix(
                pool_canonical,
                rows,
                cols,
                cache_key,
                source_data,
                source_scales,
            ))
        }
        (MatrixFormat::Canonical(pool_canonical), MatrixFormat::Canonical(matrix_canonical)) => {
            Err(ModelError::Unsupported(format!(
                "expert {label} canonical format {matrix_canonical:?} cannot be uploaded to canonical pool {pool_canonical:?}",
            )))
        }
        (MatrixFormat::Canonical(pool_canonical), MatrixFormat::Native(native_format)) => {
            convert_native_for_upload(
                label,
                pool_canonical,
                native_format,
                location,
                cache_key,
                source_data,
                values_scratch,
                data_scratch,
                scales_scratch,
            )
        }
        (MatrixFormat::Canonical(pool_canonical), MatrixFormat::Nvfp4) => convert_nvfp4_for_upload(
            label,
            pool_canonical,
            location,
            cache_key,
            source_data,
            source_scales,
            values_scratch,
            data_scratch,
            scales_scratch,
        ),
        (MatrixFormat::Nvfp4, MatrixFormat::Nvfp4) => {
            HostQuantMatrix::nvfp4(rows, cols, cache_key, source_data, source_scales).map_err(
                |error| {
                    ModelError::Backend(format!(
                        "failed to build NVFP4 host matrix for {label}: {error}"
                    ))
                },
            )
        }
        (MatrixFormat::Nvfp4, other) => Err(ModelError::Unsupported(format!(
            "expert {label} format {other:?} cannot be uploaded to an NVFP4 pool",
        ))),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
fn convert_nvfp4_for_upload<'a>(
    label: &str,
    pool_canonical: QuantFormat,
    location: &MatrixLocation,
    cache_key: u64,
    source_data: &'a [u8],
    source_scales: &'a [u8],
    values_scratch: &'a mut Vec<f32>,
    data_scratch: &'a mut Vec<u8>,
    scales_scratch: &'a mut Vec<u8>,
) -> Result<HostQuantMatrix<'a>, ModelError> {
    let values = super::nvfp4::canonical_entry_f32(
        source_data,
        source_scales,
        location.rows as usize,
        location.cols as usize,
        label,
    )?;
    *values_scratch = values;
    let (data, scales) = quantize_for_format(
        values_scratch,
        u64::from(location.rows),
        u64::from(location.cols),
        pool_canonical,
        label,
    )?;
    *data_scratch = data;
    *scales_scratch = scales;
    Ok(canonical_host_matrix(
        pool_canonical,
        location.rows,
        location.cols,
        cache_key,
        data_scratch.as_slice(),
        scales_scratch.as_slice(),
    ))
}

fn canonical_host_matrix<'a>(
    format: QuantFormat,
    rows: u32,
    cols: u32,
    cache_key: u64,
    data: &'a [u8],
    scales: &'a [u8],
) -> HostQuantMatrix<'a> {
    HostQuantMatrix {
        kind: MatrixFormat::Canonical(format).host_quant_kind(),
        rows,
        cols,
        cache_key,
        data,
        scales,
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
fn convert_native_for_upload<'a>(
    label: &str,
    pool_canonical: QuantFormat,
    native_format: NativeQuantFormat,
    location: &MatrixLocation,
    cache_key: u64,
    source_data: &'a [u8],
    values_scratch: &'a mut Vec<f32>,
    data_scratch: &'a mut Vec<u8>,
    scales_scratch: &'a mut Vec<u8>,
) -> Result<HostQuantMatrix<'a>, ModelError> {
    decode_native_to_f32(
        native_format,
        source_data,
        u64::from(location.rows),
        u64::from(location.cols),
        label,
        values_scratch,
    )?;
    let (data, scales) = quantize_for_format(
        values_scratch,
        u64::from(location.rows),
        u64::from(location.cols),
        pool_canonical,
        label,
    )?;
    *data_scratch = data;
    *scales_scratch = scales;
    Ok(canonical_host_matrix(
        pool_canonical,
        location.rows,
        location.cols,
        cache_key,
        data_scratch.as_slice(),
        scales_scratch.as_slice(),
    ))
}

/// Maps pool creation/upload backend failures to a clear fail-closed error
/// when the backend does not support the selected quant kind.
pub(super) fn pool_error(
    error: BackendError,
    kind: HostQuantKind,
    operation: &'static str,
) -> ModelError {
    if matches!(
        error,
        BackendError::Status { code, .. } if code == KESTREL_ERR_UNSUPPORTED
    ) {
        return ModelError::Unsupported(format!(
            "backend expert pool does not support {kind:?} matrices ({operation} returned KESTREL_ERR_UNSUPPORTED); refusing to silently convert expert formats"
        ));
    }
    ModelError::Backend(format!(
        "{operation} failed for {kind:?} expert matrices: {error}"
    ))
}

#[cfg(test)]
mod tests {
    use kestrel_quant::{NativeQuantFormat, QuantFormat};
    use kestrel_weights::GgufQuantType;

    use super::*;
    use crate::qwen4::offload::store::Segment;

    fn q4_k_raw(rows: u32, cols: u32) -> Vec<u8> {
        let blocks = rows as usize * (cols as usize / 256);
        let mut raw = Vec::with_capacity(blocks * 144);
        for block in 0..blocks {
            let mut bytes = [0u8; 144];
            bytes[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
            bytes[4..16].copy_from_slice(&[1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]);
            for (index, slot) in bytes[16..].iter_mut().enumerate() {
                *slot = (block * 7 + index * 13) as u8;
            }
            raw.extend_from_slice(&bytes);
        }
        raw
    }

    fn location(format: MatrixFormat, rows: u32, cols: u32) -> MatrixLocation {
        MatrixLocation {
            format,
            rows,
            cols,
            data: Segment { offset: 0, len: 0 },
            scales: Segment { offset: 0, len: 0 },
        }
    }

    #[test]
    fn batch_upload_unsupported_is_fail_closed() {
        let error = pool_error(
            BackendError::status("expert_pool_upload_batch", KESTREL_ERR_UNSUPPORTED),
            HostQuantKind::W4Group32,
            "expert_pool_upload_batch",
        );
        match error {
            ModelError::Unsupported(message) => {
                assert!(message.contains("expert_pool_upload_batch"));
                assert!(message.contains("KESTREL_ERR_UNSUPPORTED"));
                assert!(message.contains("refusing to silently convert"));
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    #[test]
    fn native_pool_upload_builds_raw_block_descriptor() {
        let raw = q4_k_raw(2, 256);
        let native = NativeQuantFormat::Gguf(GgufQuantType::Q4_K);
        let loc = location(MatrixFormat::Native(native), 2, 256);
        let mut values = Vec::new();
        let mut data = Vec::new();
        let mut scales = Vec::new();
        let matrix = prepare_host_matrix(
            &loc,
            "gate_up",
            42,
            MatrixFormat::Native(native),
            &raw,
            &[],
            &mut values,
            &mut data,
            &mut scales,
        )
        .expect("native host matrix");
        assert_eq!(matrix.kind, MatrixFormat::Native(native).host_quant_kind());
        assert_eq!(matrix.rows, 2);
        assert_eq!(matrix.cols, 256);
        assert_eq!(matrix.cache_key, 42);
        assert_eq!(matrix.data, raw.as_slice());
        assert!(matrix.scales.is_empty());
        assert!(values.is_empty() && data.is_empty() && scales.is_empty());
    }

    #[test]
    fn canonical_pool_upload_converts_native_blocks_to_canonical_bytes() {
        let raw = q4_k_raw(2, 256);
        let native = NativeQuantFormat::Gguf(GgufQuantType::Q4_K);
        let canonical = QuantFormat::W4Group32;
        let loc = location(MatrixFormat::Native(native), 2, 256);
        let mut values = Vec::new();
        let mut data = Vec::new();
        let mut scales = Vec::new();
        let matrix = prepare_host_matrix(
            &loc,
            "gate_up",
            7,
            MatrixFormat::Canonical(canonical),
            &raw,
            &[],
            &mut values,
            &mut data,
            &mut scales,
        )
        .expect("converted host matrix");
        let mut expected_values = Vec::new();
        decode_native_to_f32(native, &raw, 2, 256, "expected", &mut expected_values)
            .expect("decode native");
        let (expected_data, expected_scales) =
            quantize_for_format(&expected_values, 2, 256, canonical, "expected")
                .expect("quantize canonical");
        assert_eq!(matrix.kind, HostQuantKind::W4Group32);
        assert_eq!(matrix.data, expected_data.as_slice());
        assert_eq!(matrix.scales, expected_scales.as_slice());
    }

    #[test]
    fn native_pool_rejects_mismatched_native_and_canonical_formats() {
        let raw = q4_k_raw(2, 256);
        let native = NativeQuantFormat::Gguf(GgufQuantType::Q4_K);
        let loc = location(MatrixFormat::Native(native), 2, 256);
        let mut values = Vec::new();
        let mut data = Vec::new();
        let mut scales = Vec::new();
        let error = prepare_host_matrix(
            &loc,
            "gate_up",
            0,
            MatrixFormat::Native(NativeQuantFormat::Gguf(GgufQuantType::Q6_K)),
            &raw,
            &[],
            &mut values,
            &mut data,
            &mut scales,
        )
        .expect_err("mismatched native kinds must fail");
        assert!(matches!(error, ModelError::Unsupported(_)));
        let canonical_loc = location(MatrixFormat::Canonical(QuantFormat::W8PerChannel), 2, 256);
        let canonical_data = [0u8; 512];
        let canonical_scales = [0u8; 4];
        let error = prepare_host_matrix(
            &canonical_loc,
            "gate_up",
            0,
            MatrixFormat::Native(native),
            &canonical_data,
            &canonical_scales,
            &mut values,
            &mut data,
            &mut scales,
        )
        .expect_err("canonical matrix cannot enter native pool");
        assert!(matches!(error, ModelError::Unsupported(_)));
    }

    #[test]
    fn nvfp4_pool_upload_passes_canonical_payload_and_converts_to_canonical() {
        use kestrel_weights::{
            dequantize_nvfp4_canonical_f32, quantize_nvfp4_canonical,
            split_nvfp4_scales_with_global,
        };
        let rows = 2_u32;
        let cols = 32_u32;
        let values: Vec<f32> = (0..rows * cols)
            .map(|index| (index % 13) as f32 * 0.125 - 0.75)
            .collect();
        let (codes, scales) =
            quantize_nvfp4_canonical(&values, rows as usize, cols as usize, 0.5, "nvfp4")
                .expect("quantize NVFP4");
        let location = location(MatrixFormat::Nvfp4, rows, cols);
        let mut values_scratch = Vec::new();
        let mut data_scratch = Vec::new();
        let mut scales_scratch = Vec::new();
        let direct = prepare_host_matrix(
            &location,
            "gate_up",
            99,
            MatrixFormat::Nvfp4,
            &codes,
            &scales,
            &mut values_scratch,
            &mut data_scratch,
            &mut scales_scratch,
        )
        .expect("direct NVFP4 host matrix");
        assert_eq!(direct.kind, HostQuantKind::Nvfp4);
        assert_eq!(direct.data, codes.as_slice());
        assert_eq!(direct.scales, scales.as_slice());
        let decoded = dequantize_nvfp4_canonical_f32(&codes, &scales, rows as usize, cols as usize)
            .expect("decode NVFP4");
        assert_eq!(decoded.len(), values.len());
        assert!(split_nvfp4_scales_with_global(&scales).is_ok());

        let canonical = QuantFormat::W4Group32;
        let converted = prepare_host_matrix(
            &location,
            "gate_up",
            100,
            MatrixFormat::Canonical(canonical),
            &codes,
            &scales,
            &mut values_scratch,
            &mut data_scratch,
            &mut scales_scratch,
        )
        .expect("canonical converted NVFP4 host matrix");
        let (expected_data, expected_scales) =
            quantize_for_format(&decoded, rows as u64, cols as u64, canonical, "expected")
                .expect("quantize canonical");
        assert_eq!(converted.kind, HostQuantKind::W4Group32);
        assert_eq!(converted.data, expected_data.as_slice());
        assert_eq!(converted.scales, expected_scales.as_slice());

        let mut values_scratch = Vec::new();
        let mut data_scratch = Vec::new();
        let mut scales_scratch = Vec::new();
        let error = prepare_host_matrix(
            &location,
            "gate_up",
            100,
            MatrixFormat::Native(NativeQuantFormat::Gguf(GgufQuantType::Q8_0)),
            &codes,
            &scales,
            &mut values_scratch,
            &mut data_scratch,
            &mut scales_scratch,
        )
        .expect_err("NVFP4 matrix cannot enter native pool");
        assert!(matches!(error, ModelError::Unsupported(_)));
    }

    #[test]
    fn canonical_pool_upload_passes_matching_canonical_descriptor() {
        let canonical = QuantFormat::W8PerChannel;
        let loc = location(MatrixFormat::Canonical(canonical), 2, 4);
        let source_data = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        let source_scales = vec![9u8, 10, 11, 12];
        let mut values = Vec::new();
        let mut data = Vec::new();
        let mut scales = Vec::new();
        let matrix = prepare_host_matrix(
            &loc,
            "down",
            3,
            MatrixFormat::Canonical(canonical),
            &source_data,
            &source_scales,
            &mut values,
            &mut data,
            &mut scales,
        )
        .expect("canonical host matrix");
        assert_eq!(matrix.kind, HostQuantKind::W8PerChannel);
        assert_eq!(matrix.data, source_data.as_slice());
        assert_eq!(matrix.scales, source_scales.as_slice());
    }
}
