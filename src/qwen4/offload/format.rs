// SPDX-License-Identifier: Apache-2.0

//! Routed-expert matrix storage formats: canonical ABI quantized layouts and
//! native GGUF/MX raw block layouts, plus pack format codes.

use kestrel_backend::HostQuantKind;
use kestrel_quant::{NativeQuantFormat, QuantFormat};
use kestrel_weights::{GgufQuantType, MxFormat, NVFP4_GLOBAL_SCALE_BYTES, NVFP4_GROUP_SIZE};

use crate::ModelError;

const CODE_W4_GROUP32: u16 = 1;
const CODE_W8_PER_CHANNEL: u16 = 2;
const CODE_NVFP4: u16 = 3;
const CODE_GGUF_BASE: u16 = 1000;
const CODE_MX_BASE: u16 = 2000;
const CODE_MX_FP4: u16 = 1;
const CODE_MX_FP8_E4M3: u16 = 2;
const CODE_MX_FP8_E5M2: u16 = 3;
const MAX_NATIVE_BLOCK_ELEMENTS: usize = 256;

/// Storage format of one routed-expert matrix in the host store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MatrixFormat {
    Canonical(QuantFormat),
    Native(NativeQuantFormat),
    /// Canonical NVFP4 payload: raw E2M1 nibbles plus E4M3 group scales and
    /// the trailing 4-byte little-endian effective global scale.
    Nvfp4,
}

impl MatrixFormat {
    pub(crate) fn is_direct_upload(self) -> bool {
        matches!(self, Self::Native(_) | Self::Nvfp4)
    }

    pub(crate) fn host_quant_kind(self) -> HostQuantKind {
        match self {
            Self::Canonical(QuantFormat::W4Group32) => HostQuantKind::W4Group32,
            Self::Canonical(QuantFormat::W8PerChannel) => HostQuantKind::W8PerChannel,
            Self::Nvfp4 => HostQuantKind::Nvfp4,
            Self::Native(NativeQuantFormat::Gguf(quant)) => match quant {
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
            },
            Self::Native(NativeQuantFormat::Mx(format)) => match format {
                MxFormat::MxFp4E2M1 => HostQuantKind::MxFp4E2M1,
                MxFormat::MxFp8E4M3 => HostQuantKind::MxFp8E4M3,
                MxFormat::MxFp8E5M2 => HostQuantKind::MxFp8E5M2,
            },
        }
    }

    pub(crate) fn byte_lengths(self, rows: u64, cols: u64) -> Result<(u64, u64), ModelError> {
        match self {
            Self::Canonical(format) => canonical_byte_lengths(format, rows, cols),
            Self::Native(format) => native_byte_lengths(format, rows, cols),
            Self::Nvfp4 => nvfp4_byte_lengths(rows, cols),
        }
    }

    pub(crate) fn encode_code(self) -> Result<u16, ModelError> {
        Ok(match self {
            Self::Canonical(QuantFormat::W4Group32) => CODE_W4_GROUP32,
            Self::Canonical(QuantFormat::W8PerChannel) => CODE_W8_PER_CHANNEL,
            Self::Nvfp4 => CODE_NVFP4,
            Self::Native(NativeQuantFormat::Gguf(quant)) => {
                let id = quant.ggml_type();
                u16::try_from(id)
                    .ok()
                    .and_then(|id| CODE_GGUF_BASE.checked_add(id))
                    .filter(|&code| code < CODE_MX_BASE)
                    .ok_or_else(|| {
                        ModelError::Unsupported(format!(
                            "GGML type {id} exceeds the expert pack code range"
                        ))
                    })?
            }
            Self::Native(NativeQuantFormat::Mx(format)) => CODE_MX_BASE + mx_format_code(format),
        })
    }

    pub(crate) fn decode_code(code: u16) -> Result<Self, ModelError> {
        if code == CODE_W4_GROUP32 {
            return Ok(Self::Canonical(QuantFormat::W4Group32));
        }
        if code == CODE_W8_PER_CHANNEL {
            return Ok(Self::Canonical(QuantFormat::W8PerChannel));
        }
        if code == CODE_NVFP4 {
            return Ok(Self::Nvfp4);
        }
        if (CODE_GGUF_BASE..CODE_MX_BASE).contains(&code) {
            let ggml_type = u32::from(code - CODE_GGUF_BASE);
            if let Some(quant) = GgufQuantType::from_ggml_type(ggml_type) {
                return Ok(Self::Native(NativeQuantFormat::Gguf(quant)));
            }
        }
        if code > CODE_MX_BASE {
            let format = match code - CODE_MX_BASE {
                CODE_MX_FP4 => Some(MxFormat::MxFp4E2M1),
                CODE_MX_FP8_E4M3 => Some(MxFormat::MxFp8E4M3),
                CODE_MX_FP8_E5M2 => Some(MxFormat::MxFp8E5M2),
                _ => None,
            };
            if let Some(format) = format {
                return Ok(Self::Native(NativeQuantFormat::Mx(format)));
            }
        }
        Err(ModelError::Weights(format!(
            "unknown expert matrix format code {code}"
        )))
    }
}

fn mx_format_code(format: MxFormat) -> u16 {
    match format {
        MxFormat::MxFp4E2M1 => CODE_MX_FP4,
        MxFormat::MxFp8E4M3 => CODE_MX_FP8_E4M3,
        MxFormat::MxFp8E5M2 => CODE_MX_FP8_E5M2,
    }
}

/// Selects the device pool matrix format: a single uniform native kind is
/// uploaded directly, while mixed or canonical models use the fallback
/// canonical format.
pub(crate) fn select_pool_format(
    formats: &[MatrixFormat],
    canonical_format: QuantFormat,
) -> MatrixFormat {
    if let Some(first) = formats.first()
        && first.is_direct_upload()
        && formats.iter().all(|format| format == first)
    {
        return *first;
    }
    MatrixFormat::Canonical(canonical_format)
}

/// Per-layer storage formats for the fused gate_up matrix and down matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LayerFormats {
    pub gate_up: MatrixFormat,
    pub down: MatrixFormat,
}

/// Returns `(data_bytes, scales_bytes)` for a canonical quantized matrix.
pub(crate) fn canonical_byte_lengths(
    format: QuantFormat,
    rows: u64,
    cols: u64,
) -> Result<(u64, u64), ModelError> {
    let rows_usize = usize::try_from(rows)
        .map_err(|_| ModelError::Weights(format!("matrix rows {rows} exceed usize")))?;
    let cols_usize = usize::try_from(cols)
        .map_err(|_| ModelError::Weights(format!("matrix cols {cols} exceed usize")))?;
    let (data, scales) = format
        .matrix_bytes(rows_usize, cols_usize)
        .map_err(|error| ModelError::Weights(format!("invalid quantized matrix shape: {error}")))?;
    let data_u64 = u64::try_from(data)
        .map_err(|_| ModelError::Weights("quantized data byte length exceeds u64".to_string()))?;
    let scales_u64 = u64::try_from(scales)
        .map_err(|_| ModelError::Weights("quantized scale byte length exceeds u64".to_string()))?;
    Ok((data_u64, scales_u64))
}

fn nvfp4_byte_lengths(rows: u64, cols: u64) -> Result<(u64, u64), ModelError> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(NVFP4_GROUP_SIZE as u64) {
        return Err(ModelError::Weights(format!(
            "NVFP4 matrix [{rows}, {cols}] requires positive rows and columns divisible by {NVFP4_GROUP_SIZE}"
        )));
    }
    let data = rows
        .checked_mul(cols / 2)
        .ok_or_else(|| ModelError::Weights("NVFP4 data byte length overflows u64".to_string()))?;
    let scales = rows
        .checked_mul(cols / NVFP4_GROUP_SIZE as u64)
        .and_then(|count| count.checked_add(NVFP4_GLOBAL_SCALE_BYTES as u64))
        .ok_or_else(|| ModelError::Weights("NVFP4 scale byte length overflows u64".to_string()))?;
    Ok((data, scales))
}

/// Returns `(data_bytes, 0)` for a native GGUF/MX raw block matrix.
pub(crate) fn native_byte_lengths(
    format: NativeQuantFormat,
    rows: u64,
    cols: u64,
) -> Result<(u64, u64), ModelError> {
    let rows_usize = usize::try_from(rows)
        .map_err(|_| ModelError::Weights(format!("matrix rows {rows} exceed usize")))?;
    let cols_usize = usize::try_from(cols)
        .map_err(|_| ModelError::Weights(format!("matrix cols {cols} exceed usize")))?;
    let data = format
        .matrix_bytes(rows_usize, cols_usize)
        .map_err(|error| ModelError::Weights(format!("invalid native matrix shape: {error}")))?;
    let data_u64 = u64::try_from(data)
        .map_err(|_| ModelError::Weights("native matrix byte length exceeds u64".to_string()))?;
    Ok((data_u64, 0))
}

/// Decodes native raw block bytes into row-major f32 values, reusing `out`.
pub(crate) fn decode_native_to_f32(
    format: NativeQuantFormat,
    data: &[u8],
    rows: u64,
    cols: u64,
    label: &str,
    out: &mut Vec<f32>,
) -> Result<(), ModelError> {
    let expected = native_byte_lengths(format, rows, cols)?.0;
    if data.len() as u64 != expected {
        return Err(ModelError::Weights(format!(
            "{label}: native data has {} bytes, expected {expected}",
            data.len()
        )));
    }
    let elements = rows
        .checked_mul(cols)
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(|| ModelError::Weights(format!("{label}: element count overflows")))?;
    out.clear();
    out.try_reserve_exact(elements)
        .map_err(|_| ModelError::Backend(format!("failed to allocate {label} f32 values")))?;
    let block_elements = format.block_elements();
    let block_bytes = format.block_bytes();
    let mut decoded = [0.0f32; MAX_NATIVE_BLOCK_ELEMENTS];
    for block in data.chunks_exact(block_bytes) {
        let block_out = &mut decoded[..block_elements];
        match format {
            NativeQuantFormat::Gguf(quant) => quant
                .decode_block(block, block_out)
                .map_err(|error| ModelError::Weights(format!("{label}: {error}")))?,
            NativeQuantFormat::Mx(mx) => mx
                .decode_block(block, block_out)
                .map_err(|error| ModelError::Weights(format!("{label}: {error}")))?,
        }
        out.extend_from_slice(block_out);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_codes_roundtrip_all_supported_formats_and_reject_unknown() {
        let mut formats = vec![
            MatrixFormat::Canonical(QuantFormat::W4Group32),
            MatrixFormat::Canonical(QuantFormat::W8PerChannel),
            MatrixFormat::Nvfp4,
        ];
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
            formats.push(MatrixFormat::Native(NativeQuantFormat::Gguf(quant)));
        }
        for mx in [
            MxFormat::MxFp4E2M1,
            MxFormat::MxFp8E4M3,
            MxFormat::MxFp8E5M2,
        ] {
            formats.push(MatrixFormat::Native(NativeQuantFormat::Mx(mx)));
        }
        for format in formats {
            let code = format.encode_code().expect("encode");
            assert_eq!(MatrixFormat::decode_code(code).expect("decode"), format);
        }
        for code in [0, 4, 999, CODE_GGUF_BASE, 1999, CODE_MX_BASE + 9, u16::MAX] {
            assert!(
                MatrixFormat::decode_code(code).is_err(),
                "code {code} must be rejected"
            );
        }
    }

    #[test]
    fn byte_lengths_match_canonical_and_native_layouts() {
        let canonical = MatrixFormat::Canonical(QuantFormat::W4Group32);
        assert_eq!(
            canonical.byte_lengths(4, 32).expect("canonical bytes"),
            (4 * 16, 4 * 2)
        );
        let q8 = MatrixFormat::Native(NativeQuantFormat::Gguf(GgufQuantType::Q8_0));
        assert_eq!(q8.byte_lengths(4, 32).expect("q8 bytes"), (4 * 34, 0));
        let q4k = MatrixFormat::Native(NativeQuantFormat::Gguf(GgufQuantType::Q4_K));
        assert_eq!(q4k.byte_lengths(2, 256).expect("q4k bytes"), (2 * 144, 0));
        assert!(q4k.byte_lengths(2, 128).is_err());
        let nvfp4 = MatrixFormat::Nvfp4;
        assert_eq!(
            nvfp4.byte_lengths(4, 32).expect("nvfp4 bytes"),
            (4 * 16, 4 * 2 + 4)
        );
        assert!(nvfp4.byte_lengths(4, 24).is_err());
    }
}
