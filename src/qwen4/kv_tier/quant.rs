// SPDX-License-Identifier: Apache-2.0

//! Pure-host KV row quantization codecs for tiered Qwen4 KV storage.
//!
//! Storage row payload layouts per [`Qwen4KvQuant`] mode (all scales are
//! two-byte little-endian binary16 values):
//!
//! - `None`: compute-dtype bytes unchanged, `elements * elem_size` bytes.
//! - `Int8`: `elements` signed 8-bit codes followed by one f16 scale
//!   (`elements + 2` bytes). The scale is `f16(max_abs / 127)` and codes are
//!   `round(value / scale)` clamped to `[-127, 127]` (symmetric per row).
//! - `Fp8`: `elements` E4M3 bytes followed by one f16 scale
//!   (`elements + 2` bytes). The scale is `f16(max_abs / 448)` and each value
//!   is divided by the stored scale, clamped to `[-448, 448]`, and encoded with
//!   round-to-nearest-even (E4M3 `0x7e`/`0xfe` is the max finite magnitude
//!   `448`, `0x7f`/`0xff` is NaN and never emitted).
//! - `W4`: `elements / 2` packed data bytes (two two's-complement nibbles per
//!   byte, low nibble first) followed by one f16 scale per 32 elements
//!   (`elements / 2 + (elements / 32) * 2` bytes). Each group of 32 elements is
//!   symmetric-quantized with `f16(group_max_abs / 7)` and codes clamped to
//!   `[-8, 7]`. `elements` must be divisible by 32.
//!
//! Training-free KV rows are expected to be finite; encoding rejects
//! non-finite values and scales that overflow binary16. Unwritten (zero) rows
//! decode to zeros because a zero scale multiplies all codes to zero.

use kestrel_backend_abi::{KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use kestrel_weights::{
    decode_to_f32, encode_f32_values, quantize_w4_group32, quantize_w8_per_channel,
};

use crate::ModelError;

const FP8_E4M3_MAX: f32 = 448.0;
const FP8_E4M3_MIN_NORMAL: f32 = 0.015_625;
const W4_GROUP_SIZE: usize = 32;

/// Storage quantization mode for the tiered Qwen4 KV page store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Qwen4KvQuant {
    /// Store rows as raw compute-dtype bytes (default; exact roundtrip).
    #[default]
    None,
    /// Signed 8-bit per row with an f16 scale appended after the codes.
    Int8,
    /// E4M3 FP8 per row with an f16 scale appended after the codes.
    Fp8,
    /// Group-32 signed 4-bit codes (low nibble first, two's complement) with
    /// one f16 scale per 32 elements appended after the packed data.
    W4,
}

impl Qwen4KvQuant {
    /// Parses a quantization mode from `none`, `int8`, `fp8`, or `w4`
    /// (case-insensitive, surrounding whitespace ignored).
    pub fn parse_str(text: &str) -> Result<Self, ModelError> {
        match text.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "int8" => Ok(Self::Int8),
            "fp8" => Ok(Self::Fp8),
            "w4" => Ok(Self::W4),
            _ => Err(ModelError::Config(format!(
                "invalid KV quantization mode '{text}' (expected none, int8, fp8, or w4)"
            ))),
        }
    }

    /// Canonical lowercase mode name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Int8 => "int8",
            Self::Fp8 => "fp8",
            Self::W4 => "w4",
        }
    }

    /// Numeric mode code exposed to serve metrics (`none=0`, `int8=1`,
    /// `fp8=2`, `w4=3`).
    pub const fn code(self) -> u64 {
        match self {
            Self::None => 0,
            Self::Int8 => 1,
            Self::Fp8 => 2,
            Self::W4 => 3,
        }
    }

    pub(super) fn storage_row_bytes(
        self,
        elements: usize,
        elem_size: u64,
    ) -> Result<usize, ModelError> {
        if elements == 0 {
            return Err(ModelError::Config(
                "KV tier quantized rows require at least one element".to_string(),
            ));
        }
        match self {
            Self::None => {
                let bytes = u64::try_from(elements)
                    .ok()
                    .and_then(|count| count.checked_mul(elem_size))
                    .ok_or_else(|| {
                        ModelError::Config("KV tier row byte size overflows u64".to_string())
                    })?;
                usize::try_from(bytes).map_err(|_| {
                    ModelError::Config(
                        "KV tier row byte size exceeds addressable usize".to_string(),
                    )
                })
            }
            Self::Int8 | Self::Fp8 => elements.checked_add(2).ok_or_else(|| {
                ModelError::Config("KV tier quantized row byte size overflows usize".to_string())
            }),
            Self::W4 => {
                if !elements.is_multiple_of(W4_GROUP_SIZE) {
                    return Err(ModelError::Config(format!(
                        "KV tier w4 quantization requires row elements ({elements}) divisible by {W4_GROUP_SIZE}"
                    )));
                }
                let groups = elements / W4_GROUP_SIZE;
                let scales = groups.checked_mul(2).ok_or_else(|| {
                    ModelError::Config("KV tier w4 scale bytes overflow usize".to_string())
                })?;
                (elements / 2).checked_add(scales).ok_or_else(|| {
                    ModelError::Config("KV tier w4 row byte size overflows usize".to_string())
                })
            }
        }
    }

    pub(super) fn validate_compute_row(
        self,
        dtype: u32,
        elements: usize,
        compute_row_bytes: usize,
    ) -> Result<(), ModelError> {
        if self == Self::None {
            return Ok(());
        }
        let elem_size = compute_dtype_elem_size(dtype)?;
        let expected = elements.checked_mul(elem_size).ok_or_else(|| {
            ModelError::Config("KV tier compute row byte size overflows usize".to_string())
        })?;
        if expected != compute_row_bytes {
            return Err(ModelError::Backend(format!(
                "KV tier compute row geometry mismatch: dtype {dtype} needs {expected} bytes for {elements} elements, layout has {compute_row_bytes}"
            )));
        }
        Ok(())
    }

    /// Encodes one compute-dtype row into its storage row payload.
    ///
    /// `out` is cleared first; for `None` the bytes are copied unchanged.
    pub(super) fn encode_row(
        self,
        compute_row: &[u8],
        dtype: u32,
        elements: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), ModelError> {
        out.clear();
        if self == Self::None {
            out.extend_from_slice(compute_row);
            return Ok(());
        }
        let elem_size = compute_dtype_elem_size(dtype)?;
        let expected_bytes = elements.checked_mul(elem_size).ok_or_else(|| {
            ModelError::Config("KV tier compute row byte size overflows usize".to_string())
        })?;
        if compute_row.len() != expected_bytes {
            return Err(ModelError::Backend(format!(
                "KV tier compute row length {} does not match {elements} elements * {elem_size} bytes = {expected_bytes}",
                compute_row.len()
            )));
        }
        let values = decode_to_f32(compute_row, dtype).map_err(weight_error)?;
        match self {
            Self::None => unreachable!(),
            Self::Int8 => {
                let count = u64::try_from(elements).map_err(|_| {
                    ModelError::Backend("KV tier element count exceeds u64".to_string())
                })?;
                let (data, scales) = quantize_w8_per_channel(&values, 1, count, "KV tier int8 row")
                    .map_err(weight_error)?;
                out.try_reserve_exact(data.len() + scales.len())
                    .map_err(|_| {
                        ModelError::Backend("failed to allocate KV tier int8 row".to_string())
                    })?;
                out.extend_from_slice(&data);
                out.extend_from_slice(&scales);
            }
            Self::Fp8 => encode_fp8_row(&values, out)?,
            Self::W4 => {
                if !elements.is_multiple_of(W4_GROUP_SIZE) {
                    return Err(ModelError::Backend(format!(
                        "KV tier w4 row elements {elements} not divisible by {W4_GROUP_SIZE}"
                    )));
                }
                let count = u64::try_from(elements).map_err(|_| {
                    ModelError::Backend("KV tier element count exceeds u64".to_string())
                })?;
                let (data, scales) = quantize_w4_group32(&values, 1, count, "KV tier w4 row")
                    .map_err(weight_error)?;
                out.try_reserve_exact(data.len() + scales.len())
                    .map_err(|_| {
                        ModelError::Backend("failed to allocate KV tier w4 row".to_string())
                    })?;
                out.extend_from_slice(&data);
                out.extend_from_slice(&scales);
            }
        }
        let expected_storage = self.storage_row_bytes(elements, elem_size as u64)?;
        if out.len() != expected_storage {
            return Err(ModelError::Backend(format!(
                "KV tier encoded row has {} bytes, expected {expected_storage}",
                out.len()
            )));
        }
        Ok(())
    }

    /// Decodes one storage row payload back into compute-dtype bytes using
    /// `values` as reusable scratch storage.
    pub(super) fn decode_row_scratch(
        self,
        stored: &[u8],
        dtype: u32,
        elements: usize,
        out: &mut [u8],
        values: &mut Vec<f32>,
    ) -> Result<(), ModelError> {
        super::quant_codec::decode_row(self, stored, dtype, elements, out, values)
    }

    /// Decodes one storage row payload back into compute-dtype bytes.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn decode_row(
        self,
        stored: &[u8],
        dtype: u32,
        elements: usize,
        out: &mut [u8],
    ) -> Result<(), ModelError> {
        let mut values = Vec::new();
        self.decode_row_scratch(stored, dtype, elements, out, &mut values)
    }
}

fn compute_dtype_elem_size(dtype: u32) -> Result<usize, ModelError> {
    match dtype {
        KESTREL_DTYPE_F32 => Ok(4),
        KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16 => Ok(2),
        _ => Err(ModelError::Backend(format!(
            "KV tier quantization requires an f32, f16, or bf16 compute dtype, got {dtype}"
        ))),
    }
}

fn f16_scale(max_abs: f32, max_code: f32) -> Result<([u8; 2], f32), ModelError> {
    let raw = max_abs / max_code;
    let bytes = encode_f32_values(&[raw], KESTREL_DTYPE_F16).map_err(weight_error)?;
    let scale_bytes: [u8; 2] = bytes.as_slice().try_into().map_err(|_| {
        ModelError::Backend("KV tier f16 scale encoding returned wrong size".to_string())
    })?;
    let decoded = decode_to_f32(&scale_bytes, KESTREL_DTYPE_F16).map_err(weight_error)?;
    let scale = decoded.first().copied().ok_or_else(|| {
        ModelError::Backend("KV tier f16 scale decoding returned no value".to_string())
    })?;
    if !scale.is_finite() {
        return Err(ModelError::Backend(format!(
            "KV tier quant scale {raw} exceeds binary16 range"
        )));
    }
    Ok((scale_bytes, scale))
}

fn encode_fp8_row(values: &[f32], out: &mut Vec<u8>) -> Result<(), ModelError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(ModelError::Backend(
            "KV tier fp8 row cannot quantize non-finite values".to_string(),
        ));
    }
    let max_abs = values
        .iter()
        .fold(0.0f32, |acc, &value| acc.max(value.abs()));
    let (scale_bytes, scale) = f16_scale(max_abs, FP8_E4M3_MAX)?;
    out.try_reserve_exact(values.len() + scale_bytes.len())
        .map_err(|_| ModelError::Backend("failed to allocate KV tier fp8 row".to_string()))?;
    if scale == 0.0 {
        out.resize(out.len() + values.len(), 0u8);
    } else {
        for &value in values {
            let scaled = (value / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX);
            out.push(encode_e4m3(scaled));
        }
    }
    out.extend_from_slice(&scale_bytes);
    Ok(())
}

/// Encodes a finite f32 value clamped to E4M3's finite range `[-448, 448]`
/// with round-to-nearest-even, matching `kestrel_weights` E4M3 decoding.
fn encode_e4m3(value: f32) -> u8 {
    const SIGN: u8 = 0x80;
    if value.is_nan() {
        return 0x7f;
    }
    let sign = if value.is_sign_negative() { SIGN } else { 0 };
    let magnitude = value.abs();
    if magnitude == 0.0 {
        return sign;
    }
    if magnitude >= FP8_E4M3_MAX {
        return sign | 0x7e;
    }
    if magnitude < FP8_E4M3_MIN_NORMAL {
        let code = (magnitude * 512.0).round_ties_even();
        if code >= 8.0 {
            return sign | 0x08;
        }
        return sign | (code as u8);
    }
    let exponent = ((magnitude.to_bits() >> 23) as i32) - 127;
    let power = f32::from_bits(((exponent + 127) as u32) << 23);
    let fraction = (magnitude / power - 1.0) * 8.0;
    let mut mantissa = fraction.round_ties_even() as i32;
    let mut exp_field = exponent + 7;
    if mantissa == 8 {
        mantissa = 0;
        exp_field += 1;
    }
    if exp_field > 15 || (exp_field == 15 && mantissa >= 7) {
        return sign | 0x7e;
    }
    if exp_field <= 0 {
        return sign;
    }
    sign | (((exp_field as u8) & 0x0f) << 3) | (mantissa as u8)
}

fn weight_error(error: kestrel_weights::WeightError) -> ModelError {
    ModelError::Backend(format!("KV tier quant codec error: {error}"))
}

#[cfg(test)]
mod tests {
    use kestrel_backend_abi::{
        KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_FP8_E4M3,
    };
    use kestrel_weights::{decode_to_f32, encode_f32_values};

    use super::{Qwen4KvQuant, encode_e4m3};
    use crate::ModelError;

    fn synthetic_row(count: usize) -> Vec<f32> {
        (0..count)
            .map(|index| {
                let x = index as f32;
                let scale = 0.25 + (index % 7) as f32 * 0.4;
                scale * ((x * 0.37).sin() + 0.5 * (x * 0.11).cos())
            })
            .collect()
    }

    fn encode(values: &[f32], dtype: u32, quant: Qwen4KvQuant) -> Vec<u8> {
        let bytes = encode_f32_values(values, dtype).expect("encode compute row");
        let mut stored = Vec::new();
        quant
            .encode_row(&bytes, dtype, values.len(), &mut stored)
            .expect("encode storage row");
        stored
    }

    fn decode(stored: &[u8], dtype: u32, elements: usize, quant: Qwen4KvQuant) -> Vec<f32> {
        let elem_size = if dtype == KESTREL_DTYPE_F32 { 4 } else { 2 };
        let mut out = vec![0u8; elements * elem_size];
        quant
            .decode_row(stored, dtype, elements, &mut out)
            .expect("decode storage row");
        decode_to_f32(&out, dtype).expect("decode compute row")
    }

    #[test]
    fn parses_quant_modes_case_insensitively_and_rejects_invalid() {
        for (text, mode) in [
            ("none", Qwen4KvQuant::None),
            (" NONE ", Qwen4KvQuant::None),
            ("int8", Qwen4KvQuant::Int8),
            ("INT8", Qwen4KvQuant::Int8),
            (" fp8 ", Qwen4KvQuant::Fp8),
            ("W4", Qwen4KvQuant::W4),
        ] {
            assert_eq!(Qwen4KvQuant::parse_str(text).expect(text), mode);
        }
        assert_eq!(Qwen4KvQuant::None.as_str(), "none");
        assert_eq!(Qwen4KvQuant::Int8.as_str(), "int8");
        assert_eq!(Qwen4KvQuant::Fp8.as_str(), "fp8");
        assert_eq!(Qwen4KvQuant::W4.as_str(), "w4");
        assert_eq!(Qwen4KvQuant::None.code(), 0);
        assert_eq!(Qwen4KvQuant::Int8.code(), 1);
        assert_eq!(Qwen4KvQuant::Fp8.code(), 2);
        assert_eq!(Qwen4KvQuant::W4.code(), 3);
        assert!(matches!(
            Qwen4KvQuant::parse_str("int4"),
            Err(ModelError::Config(_))
        ));
        assert!(matches!(
            Qwen4KvQuant::parse_str(""),
            Err(ModelError::Config(_))
        ));
    }

    #[test]
    fn storage_row_bytes_match_documented_layouts() {
        assert_eq!(
            Qwen4KvQuant::None.storage_row_bytes(512, 4).expect("none"),
            2048
        );
        assert_eq!(
            Qwen4KvQuant::None.storage_row_bytes(512, 2).expect("none"),
            1024
        );
        assert_eq!(
            Qwen4KvQuant::Int8.storage_row_bytes(512, 4).expect("int8"),
            514
        );
        assert_eq!(
            Qwen4KvQuant::Fp8.storage_row_bytes(512, 4).expect("fp8"),
            514
        );
        assert_eq!(Qwen4KvQuant::W4.storage_row_bytes(512, 4).expect("w4"), 288);
        assert_eq!(
            Qwen4KvQuant::W4
                .storage_row_bytes(32, 4)
                .expect("one group"),
            16 + 2
        );
        assert!(matches!(
            Qwen4KvQuant::W4.storage_row_bytes(48, 4),
            Err(ModelError::Config(_))
        ));
        assert!(Qwen4KvQuant::W4.storage_row_bytes(0, 4).is_err());
    }

    #[test]
    fn quant_roundtrip_error_bounds_for_all_modes() {
        let elements = 512;
        let values = synthetic_row(elements);
        let max_abs = values.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));

        let stored = encode(&values, KESTREL_DTYPE_F32, Qwen4KvQuant::Int8);
        assert_eq!(stored.len(), 514);
        let decoded = decode(&stored, KESTREL_DTYPE_F32, elements, Qwen4KvQuant::Int8);
        let max_err = values
            .iter()
            .zip(&decoded)
            .fold(0.0f32, |acc, (&want, &got)| acc.max((want - got).abs()));
        assert!(
            max_err <= max_abs * 0.005,
            "int8 max_err {max_err} exceeds {}",
            max_abs * 0.005
        );

        let stored = encode(&values, KESTREL_DTYPE_F32, Qwen4KvQuant::Fp8);
        assert_eq!(stored.len(), 514);
        let decoded = decode(&stored, KESTREL_DTYPE_F32, elements, Qwen4KvQuant::Fp8);
        let max_err = values
            .iter()
            .zip(&decoded)
            .fold(0.0f32, |acc, (&want, &got)| acc.max((want - got).abs()));
        assert!(
            max_err <= max_abs * 0.07,
            "fp8 max_err {max_err} exceeds {}",
            max_abs * 0.07
        );

        let stored = encode(&values, KESTREL_DTYPE_F32, Qwen4KvQuant::W4);
        assert_eq!(stored.len(), 288);
        let decoded = decode(&stored, KESTREL_DTYPE_F32, elements, Qwen4KvQuant::W4);
        for (group, chunk) in values.as_chunks::<32>().0.iter().enumerate() {
            let group_max = chunk.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let out = &decoded[group * 32..(group + 1) * 32];
            let max_err = chunk
                .iter()
                .zip(out)
                .fold(0.0f32, |acc, (&want, &got)| acc.max((want - got).abs()));
            assert!(
                max_err <= group_max * 0.073 + 1e-7,
                "w4 group {group} max_err {max_err} exceeds group_max {group_max}"
            );
        }
    }

    #[test]
    fn fp8_exact_values_and_exhaustive_byte_roundtrip() {
        for raw in 0..=u8::MAX {
            if raw == 0x7f || raw == 0xff {
                assert!(
                    decode_to_f32(&[raw], KESTREL_DTYPE_FP8_E4M3)
                        .expect("decode nan")
                        .first()
                        .expect("one value")
                        .is_nan()
                );
                continue;
            }
            let value = decode_to_f32(&[raw], KESTREL_DTYPE_FP8_E4M3)
                .expect("decode fp8")
                .first()
                .copied()
                .expect("one value");
            assert_eq!(
                encode_e4m3(value),
                raw,
                "E4M3 byte 0x{raw:02x} ({value}) must re-encode identically"
            );
        }

        let mut values = vec![0.0f32; 512];
        let exact = [0.0f32, 1.0, -1.0, 0.5, 0.015625, 448.0, -448.0, 2.0];
        for (index, value) in exact.into_iter().enumerate() {
            values[index] = value;
        }
        let stored = encode(&values, KESTREL_DTYPE_F32, Qwen4KvQuant::Fp8);
        assert_eq!(stored.len(), 514);
        assert_eq!(stored[0], 0x00);
        assert_eq!(stored[1], 0x38);
        assert_eq!(stored[2], 0xb8);
        assert_eq!(stored[3], 0x30);
        assert_eq!(stored[4], 0x08);
        assert_eq!(stored[5], 0x7e);
        assert_eq!(stored[6], 0xfe);
        assert_eq!(stored[7], 0x40);
        let decoded = decode(&stored, KESTREL_DTYPE_F32, 512, Qwen4KvQuant::Fp8);
        for (got, want) in decoded.iter().zip(values.iter()) {
            assert!((got - want).abs() <= 1e-6, "{got} != {want}");
        }
    }

    #[test]
    fn w4_nibble_packing_low_nibble_first_and_appended_scales() {
        let mut values = vec![0.0f32; 32];
        values[0] = 1.0;
        values[1] = -1.0;
        values[2] = 7.0;
        values[3] = -7.0;
        let stored = encode(&values, KESTREL_DTYPE_F32, Qwen4KvQuant::W4);
        assert_eq!(stored.len(), 18);
        assert_eq!(
            stored[0], 0xf1,
            "low nibble is element 0, high is element 1"
        );
        assert_eq!(stored[1], 0x97, "element 2 = 7, element 3 = -7 (0x9)");
        assert_eq!(
            &stored[16..18],
            &[0x00, 0x3c],
            "f16 scale 1.0 little-endian"
        );
        let decoded = decode(&stored, KESTREL_DTYPE_F32, 32, Qwen4KvQuant::W4);
        for index in 0..4 {
            assert!((decoded[index] - values[index]).abs() <= 1e-6);
        }
    }

    #[test]
    fn zero_row_decodes_to_zeros_in_all_modes() {
        let values = vec![0.0f32; 64];
        for quant in [
            Qwen4KvQuant::None,
            Qwen4KvQuant::Int8,
            Qwen4KvQuant::Fp8,
            Qwen4KvQuant::W4,
        ] {
            let stored = encode(&values, KESTREL_DTYPE_F32, quant);
            assert_eq!(
                stored.len(),
                quant.storage_row_bytes(64, 4).expect("row bytes")
            );
            let decoded = decode(&stored, KESTREL_DTYPE_F32, 64, quant);
            assert!(decoded.iter().all(|&value| value == 0.0), "{quant:?}");
            assert!(decoded.iter().all(|value| value.is_sign_positive()));
        }
    }

    #[test]
    fn f16_and_bf16_compute_dtypes_roundtrip_through_codec() {
        let values = synthetic_row(64);
        for dtype in [KESTREL_DTYPE_F16, KESTREL_DTYPE_BF16] {
            let compute = encode_f32_values(&values, dtype).expect("encode compute");
            for quant in [
                Qwen4KvQuant::None,
                Qwen4KvQuant::Int8,
                Qwen4KvQuant::Fp8,
                Qwen4KvQuant::W4,
            ] {
                let mut stored = Vec::new();
                quant
                    .encode_row(&compute, dtype, values.len(), &mut stored)
                    .expect("encode row");
                assert_eq!(
                    stored.len(),
                    quant.storage_row_bytes(64, 2).expect("storage size")
                );
                let mut out = vec![0u8; compute.len()];
                quant
                    .decode_row(&stored, dtype, values.len(), &mut out)
                    .expect("decode row");
                assert_eq!(out.len(), compute.len());
                assert!(
                    decode_to_f32(&out, dtype)
                        .expect("decode")
                        .iter()
                        .all(|v| v.is_finite())
                );
                if quant == Qwen4KvQuant::None {
                    assert_eq!(out, compute);
                }
            }
        }
    }

    #[test]
    fn rejects_non_finite_values_and_bad_shapes() {
        let mut values = synthetic_row(64);
        values[3] = f32::NAN;
        for quant in [Qwen4KvQuant::Int8, Qwen4KvQuant::Fp8, Qwen4KvQuant::W4] {
            let bytes = encode_f32_values(&values, KESTREL_DTYPE_F32).expect("encode compute");
            let mut stored = Vec::new();
            assert!(
                matches!(
                    quant.encode_row(&bytes, KESTREL_DTYPE_F32, values.len(), &mut stored),
                    Err(ModelError::Backend(_))
                ),
                "{quant:?} must reject NaN"
            );
        }
        let compute = encode_f32_values(&synthetic_row(64), KESTREL_DTYPE_F32).expect("bytes");
        let mut stored = Vec::new();
        assert!(
            Qwen4KvQuant::Int8
                .encode_row(
                    &compute[..compute.len() - 4],
                    KESTREL_DTYPE_F32,
                    64,
                    &mut stored
                )
                .is_err()
        );
        assert!(
            Qwen4KvQuant::Int8
                .encode_row(&compute, KESTREL_DTYPE_FP8_E4M3, 64, &mut stored)
                .is_err()
        );
        let valid = encode(&synthetic_row(64), KESTREL_DTYPE_F32, Qwen4KvQuant::Int8);
        let mut out = vec![0u8; 64 * 4];
        assert!(
            Qwen4KvQuant::Int8
                .decode_row(&valid[..valid.len() - 1], KESTREL_DTYPE_F32, 64, &mut out)
                .is_err()
        );
        let mut short = vec![0u8; 64 * 4 - 4];
        assert!(
            Qwen4KvQuant::Int8
                .decode_row(&valid, KESTREL_DTYPE_F32, 64, &mut short)
                .is_err()
        );
        let mut stored64 = Vec::new();
        assert!(
            Qwen4KvQuant::W4
                .encode_row(&compute, KESTREL_DTYPE_F32, 48, &mut stored64)
                .is_err()
        );
        assert_eq!(stored64.len(), 0);
    }
}
