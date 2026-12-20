// SPDX-License-Identifier: Apache-2.0

//! Allocation-free KV row decode helpers and compute-dtype conversions.
//!
//! Bit-pattern conversions mirror the canonical codecs in `kestrel-weights`
//! exactly; the unit tests lock their parity against `encode_f32_values`,
//! `decode_to_f32`, and the affine dequantizers.

use kestrel_backend_abi::{KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};

use super::quant::Qwen4KvQuant;
use crate::ModelError;

const F32_SIGNIFICAND_BITS: u32 = 23;
const F32_EXP_BIAS: i32 = 127;
const F32_EXP_MASK: u32 = 0xff;
const F32_FRAC_MASK: u32 = 0x007f_ffff;
const F32_ABS_MASK: u32 = 0x7fff_ffff;
const F32_INF_BITS: u32 = 0x7f80_0000;
const F32_NAN_BASE_BITS: u32 = 0x7fc0_0000;

const F16_FRAC_BITS: u32 = 10;
const F16_FRAC_MASK: u32 = 0x03ff;
const F16_EXP_MASK: u32 = 0x1f;
const F16_SIGN_MASK: u32 = 0x8000;
const F16_IMPLICIT_BIT: u32 = 1 << F16_FRAC_BITS;
const F16_EXP_BIAS: i32 = 15;
const F16_MAX_EXP: i32 = 15;
const F16_MIN_NORMAL_EXP: i32 = -14;
const F16_DISCARDED_BITS: u32 = F32_SIGNIFICAND_BITS - F16_FRAC_BITS;
const F16_ROUND_BIT: u32 = 1 << (F16_DISCARDED_BITS - 1);
const F16_ROUND_MASK: u32 = (1 << F16_DISCARDED_BITS) - 1;
const F16_INF_BITS: u16 = 0x7c00;
const F16_QUIET_NAN_BITS: u16 = 0x7e00;

const BF16_QUIET_NAN_BIT: u16 = 0x0040;
const BF16_ROUND_BIAS: u32 = 0x7fff;

const E4M3_SIGN_MASK: u8 = 0x80;
const E4M3_EXP_BIAS: i32 = 7;
const E4M3_MANTISSA_BITS: u32 = 3;
const E4M3_MAX_EXP: u8 = 0x0f;
const E4M3_MIN_NORMAL_EXP: i32 = 1 - E4M3_EXP_BIAS;
const E4M3_NAN_FRAC: u32 = 0x07;

fn compute_dtype_elem_size(dtype: u32) -> Result<usize, ModelError> {
    match dtype {
        KESTREL_DTYPE_F32 => Ok(4),
        KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16 => Ok(2),
        _ => Err(ModelError::Backend(format!(
            "KV tier quantization requires an f32, f16, or bf16 compute dtype, got {dtype}"
        ))),
    }
}

pub(super) fn decode_row(
    quant: Qwen4KvQuant,
    stored: &[u8],
    dtype: u32,
    elements: usize,
    out: &mut [u8],
    values: &mut Vec<f32>,
) -> Result<(), ModelError> {
    if quant == Qwen4KvQuant::None {
        if out.len() != stored.len() {
            return Err(ModelError::Backend(format!(
                "KV tier stored row length {} does not match output length {}",
                stored.len(),
                out.len()
            )));
        }
        out.copy_from_slice(stored);
        return Ok(());
    }
    let elem_size = compute_dtype_elem_size(dtype)?;
    let expected_out = elements.checked_mul(elem_size).ok_or_else(|| {
        ModelError::Config("KV tier compute row byte size overflows usize".to_string())
    })?;
    if out.len() != expected_out {
        return Err(ModelError::Backend(format!(
            "KV tier decoded row output length {} does not match {elements} elements * {elem_size} bytes = {expected_out}",
            out.len()
        )));
    }
    let expected_storage = quant.storage_row_bytes(elements, elem_size as u64)?;
    if stored.len() != expected_storage {
        return Err(ModelError::Backend(format!(
            "KV tier stored row length {} does not match {elements} elements in {quant:?} mode ({expected_storage} bytes)",
            stored.len()
        )));
    }
    values.clear();
    values
        .try_reserve(elements)
        .map_err(|_| ModelError::Backend("failed to allocate KV tier decode values".to_string()))?;
    match quant {
        Qwen4KvQuant::None => unreachable!(),
        Qwen4KvQuant::Int8 => {
            let data = stored.get(..elements).ok_or_else(|| {
                ModelError::Backend("KV tier int8 row data is truncated".to_string())
            })?;
            let scale_bytes = stored.get(elements..).ok_or_else(|| {
                ModelError::Backend("KV tier int8 row scale is truncated".to_string())
            })?;
            let scale = f16_bits_to_f32(u16::from_ne_bytes([scale_bytes[0], scale_bytes[1]]));
            for &byte in data {
                values.push(f32::from(byte as i8) * scale);
            }
        }
        Qwen4KvQuant::Fp8 => {
            let data = stored.get(..elements).ok_or_else(|| {
                ModelError::Backend("KV tier fp8 row data is truncated".to_string())
            })?;
            let scale_bytes = stored.get(elements..).ok_or_else(|| {
                ModelError::Backend("KV tier fp8 row scale is truncated".to_string())
            })?;
            let scale = decode_f16_scale(scale_bytes)?;
            for &byte in data {
                values.push(decode_e4m3(byte) * scale);
            }
        }
        Qwen4KvQuant::W4 => {
            let data_len = elements / 2;
            let data = stored.get(..data_len).ok_or_else(|| {
                ModelError::Backend("KV tier w4 row data is truncated".to_string())
            })?;
            let scales = stored.get(data_len..).ok_or_else(|| {
                ModelError::Backend("KV tier w4 row scales are truncated".to_string())
            })?;
            let groups = elements / 32;
            let mut byte_pos = 0usize;
            let mut scale_pos = 0usize;
            for _group in 0..groups {
                let bits = u16::from_ne_bytes([scales[scale_pos], scales[scale_pos + 1]]);
                scale_pos += 2;
                let scale = f16_bits_to_f32(bits);
                for _pair in 0..16 {
                    let byte = data[byte_pos];
                    byte_pos += 1;
                    for half in 0..2 {
                        let nibble = (byte >> (half * 4)) & 0x0f;
                        let signed = ((nibble as i8) << 4) >> 4;
                        values.push(f32::from(signed) * scale);
                    }
                }
            }
        }
    }
    if values.len() != elements {
        return Err(ModelError::Backend(format!(
            "KV tier decoded row produced {} values, expected {elements}",
            values.len()
        )));
    }
    encode_compute_values(values, dtype, out)
}

fn decode_f16_scale(bytes: &[u8]) -> Result<f32, ModelError> {
    if bytes.len() != 2 {
        return Err(ModelError::Backend(format!(
            "KV tier fp8 row scale has {} bytes, expected 2",
            bytes.len()
        )));
    }
    let scale = f16_bits_to_f32(u16::from_ne_bytes([bytes[0], bytes[1]]));
    if !scale.is_finite() {
        return Err(ModelError::Backend(
            "KV tier fp8 row scale is not finite".to_string(),
        ));
    }
    Ok(scale)
}

fn encode_compute_values(values: &[f32], dtype: u32, out: &mut [u8]) -> Result<(), ModelError> {
    let elem_size = compute_dtype_elem_size(dtype)?;
    let expected = values
        .len()
        .checked_mul(elem_size)
        .ok_or_else(|| ModelError::Backend("KV tier encoded row size overflows".to_string()))?;
    if out.len() != expected {
        return Err(ModelError::Backend(format!(
            "KV tier decoded row output length {} does not match {expected} encoded bytes",
            out.len()
        )));
    }
    match dtype {
        KESTREL_DTYPE_F32 => {
            let (chunks, _) = out.as_chunks_mut::<4>();
            for (chunk, &value) in chunks.iter_mut().zip(values) {
                chunk.copy_from_slice(&value.to_ne_bytes());
            }
        }
        KESTREL_DTYPE_F16 => {
            let (chunks, _) = out.as_chunks_mut::<2>();
            for (chunk, &value) in chunks.iter_mut().zip(values) {
                chunk.copy_from_slice(&f32_to_f16_bits(value).to_ne_bytes());
            }
        }
        KESTREL_DTYPE_BF16 => {
            let (chunks, _) = out.as_chunks_mut::<2>();
            for (chunk, &value) in chunks.iter_mut().zip(values) {
                chunk.copy_from_slice(&f32_to_bf16_bits(value).to_ne_bytes());
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & F16_SIGN_MASK) << 16;
    let exp = ((bits as u32) >> F16_FRAC_BITS) & F16_EXP_MASK;
    let frac = (bits as u32) & F16_FRAC_MASK;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut mantissa = frac;
        let mut unbiased_exp = F16_MIN_NORMAL_EXP;
        while (mantissa & F16_IMPLICIT_BIT) == 0 {
            mantissa <<= 1;
            unbiased_exp -= 1;
        }
        let frac32 = (mantissa & F16_FRAC_MASK) << F16_DISCARDED_BITS;
        let exp32 = ((unbiased_exp + F32_EXP_BIAS) as u32) << F32_SIGNIFICAND_BITS;
        return f32::from_bits(sign | exp32 | frac32);
    }
    if exp == F16_EXP_MASK {
        if frac == 0 {
            return f32::from_bits(sign | F32_INF_BITS);
        }
        return f32::from_bits(sign | F32_NAN_BASE_BITS | (frac << F16_DISCARDED_BITS));
    }
    let exp32 = (exp + (F32_EXP_BIAS - F16_EXP_BIAS) as u32) << F32_SIGNIFICAND_BITS;
    f32::from_bits(sign | exp32 | (frac << F16_DISCARDED_BITS))
}

fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & F16_SIGN_MASK) as u16;
    let exp_bits = (bits >> F32_SIGNIFICAND_BITS) & F32_EXP_MASK;
    let frac = bits & F32_FRAC_MASK;

    if exp_bits == F32_EXP_MASK {
        if frac == 0 {
            return sign | F16_INF_BITS;
        }
        let payload = (frac >> F16_DISCARDED_BITS) as u16;
        return sign | F16_QUIET_NAN_BITS | payload;
    }
    if exp_bits == 0 {
        return sign;
    }
    let unbiased_exp = exp_bits as i32 - F32_EXP_BIAS;
    if unbiased_exp > F16_MAX_EXP {
        return sign | F16_INF_BITS;
    }
    if unbiased_exp >= F16_MIN_NORMAL_EXP {
        return sign | round_f16_normal(frac, unbiased_exp);
    }
    sign | round_f16_subnormal(frac, unbiased_exp)
}

fn round_f16_normal(frac: u32, unbiased_exp: i32) -> u16 {
    let exp_field = (unbiased_exp + F16_EXP_BIAS) as u32;
    let mut half = (exp_field << F16_FRAC_BITS) | (frac >> F16_DISCARDED_BITS);
    let rem = frac & F16_ROUND_MASK;
    if rem > F16_ROUND_BIT || (rem == F16_ROUND_BIT && (half & 1) == 1) {
        half += 1;
    }
    half as u16
}

fn round_f16_subnormal(frac: u32, unbiased_exp: i32) -> u16 {
    let shift = (-unbiased_exp - 1) as u32;
    if shift >= u32::BITS {
        return 0;
    }
    let sig = (1u32 << F32_SIGNIFICAND_BITS) | frac;
    let half = 1u32 << (shift - 1);
    let truncated = sig >> shift;
    let rem = sig & ((1u32 << shift) - 1);
    let mut rounded = truncated;
    if rem > half || (rem == half && (truncated & 1) == 1) {
        rounded += 1;
    }
    rounded as u16
}

fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let abs_bits = bits & F32_ABS_MASK;
    if abs_bits > F32_INF_BITS {
        return ((bits >> 16) as u16) | BF16_QUIET_NAN_BIT;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = BF16_ROUND_BIAS + lsb;
    ((bits + rounding_bias) >> 16) as u16
}

fn decode_e4m3(byte: u8) -> f32 {
    let sign = u32::from(byte & E4M3_SIGN_MASK) << 24;
    let exp = (byte >> 3) & E4M3_MAX_EXP;
    let frac = u32::from(byte & 0x07);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        return decode_fp8_subnormal(sign, frac, E4M3_MANTISSA_BITS, E4M3_MIN_NORMAL_EXP);
    }
    if exp == E4M3_MAX_EXP && frac == E4M3_NAN_FRAC {
        return f32::from_bits(sign | F32_NAN_BASE_BITS);
    }
    decode_fp8_normal(
        sign,
        frac,
        E4M3_MANTISSA_BITS,
        i32::from(exp) - E4M3_EXP_BIAS,
    )
}

fn decode_fp8_normal(sign: u32, frac: u32, mantissa_bits: u32, unbiased_exp: i32) -> f32 {
    let exp_bits = ((unbiased_exp + F32_EXP_BIAS) as u32) << 23;
    let frac_bits = frac << (23 - mantissa_bits);
    f32::from_bits(sign | exp_bits | frac_bits)
}

fn decode_fp8_subnormal(sign: u32, frac: u32, mantissa_bits: u32, min_normal_exp: i32) -> f32 {
    let implicit_bit = 1u32 << mantissa_bits;
    let mut mantissa = frac;
    let mut unbiased_exp = min_normal_exp;
    while (mantissa & implicit_bit) == 0 {
        mantissa <<= 1;
        unbiased_exp -= 1;
    }
    let exp_bits = ((unbiased_exp + F32_EXP_BIAS) as u32) << 23;
    let frac_bits = (mantissa & (implicit_bit - 1)) << (23 - mantissa_bits);
    f32::from_bits(sign | exp_bits | frac_bits)
}

#[cfg(test)]
mod tests {
    use kestrel_backend_abi::{
        KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_FP8_E4M3,
    };
    use kestrel_weights::{decode_to_f32, encode_f32_values};

    use super::{
        Qwen4KvQuant, decode_e4m3, encode_compute_values, f16_bits_to_f32, f32_to_bf16_bits,
        f32_to_f16_bits,
    };

    #[test]
    fn f16_and_e4m3_decoders_match_kestrel_weights_for_every_pattern() {
        let mut f16_bytes = Vec::with_capacity(65_536 * 2);
        for bits in 0..=u16::MAX {
            f16_bytes.extend_from_slice(&bits.to_ne_bytes());
        }
        let expected_f16 = decode_to_f32(&f16_bytes, KESTREL_DTYPE_F16).expect("decode F16");
        for bits in 0..=u16::MAX {
            assert_eq!(
                f16_bits_to_f32(bits).to_bits(),
                expected_f16[bits as usize].to_bits(),
                "F16 bits 0x{bits:04x}"
            );
        }

        let fp8_bytes: Vec<u8> = (0..=u8::MAX).collect();
        let expected_fp8 = decode_to_f32(&fp8_bytes, KESTREL_DTYPE_FP8_E4M3).expect("decode E4M3");
        for byte in 0..=u8::MAX {
            assert_eq!(
                decode_e4m3(byte).to_bits(),
                expected_fp8[byte as usize].to_bits(),
                "E4M3 byte 0x{byte:02x}"
            );
        }
    }

    #[test]
    fn compute_dtype_encoders_match_kestrel_weights() {
        let mut values = vec![
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            65_504.0,
            65_536.0,
            f32::MIN_POSITIVE,
            f32::from_bits(0x0000_0001),
            f32::from_bits(0x007f_ffff),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1.0e-8,
            -1.234_567_8,
        ];
        let mut state = 0x1234_5678u32;
        for _ in 0..1024 {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            values.push(f32::from_bits(state));
        }
        for dtype in [KESTREL_DTYPE_F16, KESTREL_DTYPE_BF16] {
            let expected = encode_f32_values(&values, dtype).expect("encode weights");
            let mut encoded = vec![0u8; expected.len()];
            encode_compute_values(&values, dtype, &mut encoded).expect("encode helper");
            assert_eq!(encoded, expected, "dtype {dtype}");
        }
        let f32_expected = encode_f32_values(&values, KESTREL_DTYPE_F32).expect("encode f32");
        let mut f32_encoded = vec![0u8; f32_expected.len()];
        encode_compute_values(&values, KESTREL_DTYPE_F32, &mut f32_encoded).expect("encode helper");
        assert_eq!(f32_encoded, f32_expected);
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_bf16_bits(1.0), 0x3f80);
    }

    #[test]
    fn scratch_decode_matches_weights_dequantizers_bitwise() {
        let elements = 64usize;
        let values: Vec<f32> = (0..elements)
            .map(|index| {
                let x = index as f32;
                (0.25 + (index % 5) as f32 * 0.4) * ((x * 0.37).sin() + 0.2)
            })
            .collect();
        let compute = encode_f32_values(&values, KESTREL_DTYPE_F32).expect("compute bytes");
        for quant in [Qwen4KvQuant::Int8, Qwen4KvQuant::Fp8, Qwen4KvQuant::W4] {
            let mut stored = Vec::new();
            quant
                .encode_row(&compute, KESTREL_DTYPE_F32, elements, &mut stored)
                .expect("encode storage row");
            let mut got = vec![0u8; compute.len()];
            let mut scratch = Vec::new();
            super::decode_row(
                quant,
                &stored,
                KESTREL_DTYPE_F32,
                elements,
                &mut got,
                &mut scratch,
            )
            .expect("decode scratch row");
            let expected = match quant {
                Qwen4KvQuant::Int8 => {
                    let data = &stored[..elements];
                    let scales = &stored[elements..];
                    let decoded = kestrel_weights::dequantize_w8_per_channel(
                        data,
                        scales,
                        1,
                        elements as u64,
                    )
                    .expect("weights int8 dequant");
                    encode_f32_values(&decoded, KESTREL_DTYPE_F32).expect("encode")
                }
                Qwen4KvQuant::Fp8 => {
                    let data = &stored[..elements];
                    let scale = decode_to_f32(&stored[elements..], KESTREL_DTYPE_F16)
                        .expect("scale")
                        .first()
                        .copied()
                        .expect("scale value");
                    let mut decoded =
                        decode_to_f32(data, KESTREL_DTYPE_FP8_E4M3).expect("fp8 decode");
                    for value in &mut decoded {
                        *value *= scale;
                    }
                    encode_f32_values(&decoded, KESTREL_DTYPE_F32).expect("encode")
                }
                Qwen4KvQuant::W4 => {
                    let data_len = elements / 2;
                    let decoded = kestrel_weights::dequantize_w4_group32(
                        &stored[..data_len],
                        &stored[data_len..],
                        1,
                        elements as u64,
                    )
                    .expect("weights w4 dequant");
                    encode_f32_values(&decoded, KESTREL_DTYPE_F32).expect("encode")
                }
                Qwen4KvQuant::None => unreachable!(),
            };
            assert_eq!(got, expected, "quant {quant:?}");
        }
    }
}
