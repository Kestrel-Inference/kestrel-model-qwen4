// SPDX-License-Identifier: Apache-2.0

//! Native GGUF block encoders for the synthetic Qwen4 fixture builder.

use kestrel_backend_abi::KESTREL_DTYPE_F16;
use kestrel_weights::{GgufQuantType, encode_f32_values};

const BLOCK_32: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixtureQuant {
    Dense,
    Native {
        gate_up: GgufQuantType,
        down: GgufQuantType,
    },
}
const BLOCK_256: usize = 256;
const Q8_0_BYTES: usize = 34;
const Q4_0_BYTES: usize = 18;
const Q4_K_BYTES: usize = 144;
const Q6_K_BYTES: usize = 210;

pub(super) fn encode_tensor(values: &[f32], quant: GgufQuantType) -> Result<Vec<u8>, String> {
    if values.is_empty() {
        return Err("cannot quantize an empty fixture tensor".to_string());
    }
    match quant {
        GgufQuantType::Q8_0 => encode_blocks(values, BLOCK_32, Q8_0_BYTES, encode_q8_0_block),
        GgufQuantType::Q4_0 => encode_blocks(values, BLOCK_32, Q4_0_BYTES, encode_q4_0_block),
        GgufQuantType::Q4_K => encode_blocks(values, BLOCK_256, Q4_K_BYTES, encode_q4_k_block),
        GgufQuantType::Q6_K => encode_blocks(values, BLOCK_256, Q6_K_BYTES, encode_q6_k_block),
        other => Err(format!(
            "fixture quantizer does not support {other:?}; supported: Q8_0, Q4_0, Q4_K, Q6_K"
        )),
    }
}

fn encode_blocks(
    values: &[f32],
    block_elements: usize,
    block_bytes: usize,
    encode: fn(&[f32], &mut [u8]) -> Result<(), String>,
) -> Result<Vec<u8>, String> {
    if !values.len().is_multiple_of(block_elements) {
        return Err(format!(
            "fixture tensor has {} values, not divisible by block size {block_elements}",
            values.len()
        ));
    }
    let blocks = values.len() / block_elements;
    let mut out = vec![0_u8; blocks * block_bytes];
    for (chunk, block) in values
        .chunks_exact(block_elements)
        .zip(out.chunks_exact_mut(block_bytes))
    {
        encode(chunk, block)?;
    }
    Ok(out)
}

fn f16_bits_and_value(value: f32) -> Result<([u8; 2], f32), String> {
    let bytes =
        encode_f32_values(&[value], KESTREL_DTYPE_F16).map_err(|error| error.to_string())?;
    let bits: [u8; 2] = bytes
        .as_slice()
        .try_into()
        .map_err(|_| "f16 scale encoding returned wrong byte length".to_string())?;
    let decoded = kestrel_weights::decode_to_f32(&bytes, KESTREL_DTYPE_F16)
        .map_err(|error| error.to_string())?;
    Ok((bits, decoded[0]))
}

fn scale_for(block: &[f32], divisor: f32) -> Result<([u8; 2], f32), String> {
    let max_abs = block
        .iter()
        .fold(0.0f32, |acc, &value| acc.max(value.abs()));
    if !max_abs.is_finite() {
        return Err("fixture tensor contains non-finite values".to_string());
    }
    let scale = if max_abs == 0.0 {
        0.0
    } else {
        max_abs / divisor
    };
    f16_bits_and_value(scale)
}

fn quantize_code(value: f32, scale: f32, min: i32, max: i32) -> i32 {
    if scale == 0.0 {
        return 0;
    }
    ((value / scale).round() as i32).clamp(min, max)
}

fn encode_q8_0_block(values: &[f32], block: &mut [u8]) -> Result<(), String> {
    let (scale_bits, scale) = scale_for(values, 127.0)?;
    block[..2].copy_from_slice(&scale_bits);
    for (slot, &value) in block[2..34].iter_mut().zip(values) {
        *slot = quantize_code(value, scale, -127, 127) as i8 as u8;
    }
    Ok(())
}

fn encode_q4_0_block(values: &[f32], block: &mut [u8]) -> Result<(), String> {
    let (scale_bits, scale) = scale_for(values, 7.0)?;
    block[..2].copy_from_slice(&scale_bits);
    let mut codes = [0u8; BLOCK_32];
    for (slot, &value) in codes.iter_mut().zip(values) {
        *slot = (quantize_code(value, scale, -7, 7) + 8) as u8;
    }
    for index in 0..16 {
        block[2 + index] = codes[index] | (codes[index + 16] << 4);
    }
    Ok(())
}

fn encode_q4_k_block(values: &[f32], block: &mut [u8]) -> Result<(), String> {
    let (d_bits, d) = scale_for(values, 7.0)?;
    block[..2].copy_from_slice(&d_bits);
    block[2..4].copy_from_slice(&d_bits);
    block[4..16].copy_from_slice(&[1, 1, 1, 1, 8, 8, 8, 8, 0x81, 0x81, 0x81, 0x81]);
    let mut codes = [0u8; BLOCK_256];
    for (slot, &value) in codes.iter_mut().zip(values) {
        *slot = (quantize_code(value, d, -7, 7) + 8) as u8;
    }
    for group in 0..4 {
        let low = &codes[group * 64..group * 64 + 32];
        let high = &codes[group * 64 + 32..group * 64 + 64];
        let qs = &mut block[16 + group * 32..16 + group * 32 + 32];
        for index in 0..32 {
            qs[index] = low[index] | (high[index] << 4);
        }
    }
    Ok(())
}

fn encode_q6_k_block(values: &[f32], block: &mut [u8]) -> Result<(), String> {
    let (d_bits, d) = scale_for(values, 31.0)?;
    block[208..210].copy_from_slice(&d_bits);
    block[192..208].fill(1);
    for half in 0..2 {
        let ql_base = 64 * half;
        let qh_base = 128 + 32 * half;
        let out_base = 128 * half;
        for quarter in 0..4 {
            for l in 0..32 {
                let value = values[out_base + 32 * quarter + l];
                let code = (quantize_code(value, d, -31, 31) + 32) as u8;
                let low = code & 0x0f;
                let high = (code >> 4) & 0x03;
                let ql_index = ql_base + l + (quarter & 1) * 32;
                if quarter < 2 {
                    block[ql_index] = (block[ql_index] & 0xf0) | low;
                } else {
                    block[ql_index] = (block[ql_index] & 0x0f) | (low << 4);
                }
                block[qh_base + l] |= high << (2 * quarter);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_values(len: usize) -> Vec<f32> {
        (0..len)
            .map(|index| {
                let x = index as f32 * 0.13 - 1.7;
                (x.sin() * 2.0 + (x * 0.5).cos()) * 0.75
            })
            .collect()
    }

    fn decode_blocks(quant: GgufQuantType, bytes: &[u8], count: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(count);
        let mut block = vec![0.0f32; quant.block_elements()];
        for raw in bytes.chunks_exact(quant.block_bytes()) {
            quant.decode_block(raw, &mut block).expect("decode block");
            out.extend_from_slice(&block);
        }
        out
    }

    #[test]
    fn fixture_quantizers_emit_valid_blocks_with_bounded_error() {
        for (quant, tolerance) in [
            (GgufQuantType::Q8_0, 0.03f32),
            (GgufQuantType::Q4_0, 0.35f32),
            (GgufQuantType::Q4_K, 0.35f32),
            (GgufQuantType::Q6_K, 0.12f32),
        ] {
            let values = sample_values(quant.block_elements() * 3);
            let bytes = encode_tensor(&values, quant).expect("encode");
            assert_eq!(bytes.len(), 3 * quant.block_bytes());
            let decoded = decode_blocks(quant, &bytes, values.len());
            assert_eq!(decoded.len(), values.len());
            let max_error = decoded
                .iter()
                .zip(&values)
                .map(|(&actual, &expected)| (actual - expected).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_error <= tolerance,
                "{quant:?} max error {max_error} exceeds {tolerance}"
            );
        }
    }

    #[test]
    fn fixture_quantizer_rejects_unaligned_and_unsupported_types() {
        assert!(encode_tensor(&[0.0; 31], GgufQuantType::Q8_0).is_err());
        assert!(encode_tensor(&[0.0; 32], GgufQuantType::Q2_K).is_err());
    }
}
