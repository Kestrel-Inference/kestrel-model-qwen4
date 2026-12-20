// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust CPU fallback for routed experts that could not be cached on the
//! device. Reuses host byte/f32 scratch buffers across layers and runs expert
//! contributions through Rayon without changing per-token accumulation order.

use kestrel_backend::Buffer;
use kestrel_backend_abi::{KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use kestrel_quant::NativeQuantError;
use kestrel_weights::{
    NVFP4_GLOBAL_SCALE_BYTES, NVFP4_GROUP_SIZE, append_f32_le_bytes_to_dtype, nvfp4_row_dot_f32,
    split_nvfp4_scales_with_global,
};
use rayon::prelude::*;

use super::super::forward::ForwardEnv;
use super::ExpertOffloadStats;
use super::store::{
    ExpertMatrixRef, HostExpertStore, Nvfp4MatrixRef, OffloadedExpert, OwnedExpertMatrices,
};
use crate::ModelError;
use crate::error::{backend_error, weight_error};

const MIXED_EXPERT_ROW_CHUNK: usize = 8;

mod mixed;
use mixed::run_mixed_expert_kernel;

type MatrixRefs<'a> = (ExpertMatrixRef<'a>, ExpertMatrixRef<'a>);

fn backend_msg(message: impl Into<String>) -> ModelError {
    ModelError::Backend(message.into())
}

fn fallback_quant_error(error: kestrel_quant::QuantError) -> ModelError {
    backend_msg(format!("expert CPU fallback failed: {error}"))
}

fn fallback_native_error(error: NativeQuantError) -> ModelError {
    backend_msg(format!("expert CPU fallback failed: {error}"))
}

/// Reusable host buffers for the CPU fallback path.
#[derive(Default)]
pub(super) struct FallbackScratch {
    hidden_bytes: Vec<u8>,
    out_bytes: Vec<u8>,
    hidden_values: Vec<f32>,
    out_values: Vec<f32>,
    out_f32_le: Vec<u8>,
    out_encoded: Vec<u8>,
    active_experts: Vec<usize>,
    fetched: Vec<OwnedExpertMatrices>,
    tasks: Vec<(usize, usize, f32)>,
    contrib_out: Vec<f32>,
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
pub(super) fn run_cpu_fallback(
    env: &ForwardEnv<'_>,
    hidden_in: &Buffer,
    out: &Buffer,
    tokens: usize,
    hidden: usize,
    intermediate: usize,
    offloaded_experts: &[OffloadedExpert],
    missing: &[Vec<(usize, f32)>],
    store: &HostExpertStore,
    stats: &mut ExpertOffloadStats,
    scratch: &mut FallbackScratch,
) -> Result<(), ModelError> {
    if tokens == 0 {
        return Ok(());
    }
    let elements = tokens
        .checked_mul(hidden)
        .ok_or_else(|| backend_msg("hidden element count overflows"))?;
    let byte_len = u64::try_from(elements)
        .ok()
        .and_then(|value| value.checked_mul(env.elem_size))
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| backend_msg("hidden byte length overflows usize"))?;
    if hidden_in.len() < byte_len as u64 || out.len() < byte_len as u64 {
        return Err(backend_msg("hidden/out buffer too small for CPU fallback"));
    }
    scratch.hidden_bytes.resize(byte_len, 0);
    scratch.out_bytes.resize(byte_len, 0);
    env.ctx
        .copy_d2h(env.stream, hidden_in, 0, &mut scratch.hidden_bytes)
        .map_err(backend_error)?;
    env.ctx
        .copy_d2h(env.stream, out, 0, &mut scratch.out_bytes)
        .map_err(backend_error)?;
    decode_into_f32(&scratch.hidden_bytes, env.dtype, &mut scratch.hidden_values)?;
    decode_into_f32(&scratch.out_bytes, env.dtype, &mut scratch.out_values)?;
    if scratch.hidden_values.len() != elements || scratch.out_values.len() != elements {
        return Err(backend_msg("decoded hidden/out length mismatch"));
    }
    let FallbackScratch {
        hidden_values,
        out_values,
        out_f32_le,
        out_encoded,
        active_experts,
        fetched,
        tasks,
        contrib_out,
        ..
    } = scratch;
    if hidden_values.len() != elements || out_values.len() != elements {
        return Err(backend_msg("decoded hidden/out length mismatch"));
    }
    // Fetch each missing expert once and reuse hosts buffers across calls.
    active_experts.clear();
    let mut active_count = 0usize;
    for (expert, entries) in missing.iter().enumerate() {
        if entries.is_empty() {
            continue;
        }
        let descriptor = &offloaded_experts[expert];
        if active_count < fetched.len() {
            store.fetch_expert_into(descriptor, &mut fetched[active_count])?;
        } else {
            let owned = store.fetch_expert(descriptor)?;
            fetched.push(owned);
        }
        {
            let owned = &fetched[active_count];
            let gate_up = owned.gate_up_ref(&descriptor.gate_up);
            let down = owned.down_ref(&descriptor.down);
            if gate_up.cols() != hidden || down.cols() != intermediate {
                return Err(ModelError::Weights(format!(
                    "expert {expert} geometry mismatch"
                )));
            }
            validate_matrix_ref(&gate_up, expert, "gate_up")?;
            validate_matrix_ref(&down, expert, "down")?;
        }
        active_experts.push(expert);
        active_count += 1;
    }
    fetched.truncate(active_count);
    let matrices: Vec<MatrixRefs<'_>> = active_experts
        .iter()
        .enumerate()
        .map(|(index, &expert)| {
            let descriptor = &offloaded_experts[expert];
            (
                fetched[index].gate_up_ref(&descriptor.gate_up),
                fetched[index].down_ref(&descriptor.down),
            )
        })
        .collect();
    let total_contribs: usize = missing.iter().map(Vec::len).sum();
    if total_contribs == 0 {
        return Ok(());
    }
    let threads = rayon::current_num_threads().max(1);
    let contribution_bytes = total_contribs.saturating_mul(hidden).saturating_mul(4);
    let use_contributions =
        tokens < threads && total_contribs > tokens && contribution_bytes <= 64 * 1024 * 1024;
    if use_contributions {
        // Expert-major tasks keep each token's accumulation order identical to
        // the sequential expert-outer/token-inner loop.
        tasks.clear();
        if tasks.capacity() < total_contribs {
            tasks
                .try_reserve(total_contribs)
                .map_err(|_| backend_msg("failed to allocate CPU fallback contribution tasks"))?;
        }
        for (active, &expert) in active_experts.iter().enumerate() {
            for &(token, prob) in &missing[expert] {
                tasks.push((token, active, prob));
            }
        }
        let contrib_len = total_contribs
            .checked_mul(hidden)
            .ok_or_else(|| backend_msg("CPU fallback contribution size overflows"))?;
        contrib_out.clear();
        contrib_out.resize(contrib_len, 0.0f32);
        let inner_parallel = total_contribs < threads;
        let tasks_ref: &[(usize, usize, f32)] = tasks;
        let matrices_ref: &[MatrixRefs<'_>] = &matrices;
        let hidden_ref: &[f32] = hidden_values;
        contrib_out
            .par_chunks_mut(hidden)
            .enumerate()
            .try_for_each_init(
                || vec![0.0f32; intermediate],
                |kernel_scratch, (task_index, chunk)| -> Result<(), ModelError> {
                    let (token, active, prob) = tasks_ref[task_index];
                    if prob == 0.0 {
                        return Ok(());
                    }
                    let (gate_up, down) = matrices_ref[active];
                    let x_start = token * hidden;
                    run_expert_kernel(
                        inner_parallel,
                        &hidden_ref[x_start..x_start + hidden],
                        chunk,
                        1.0,
                        gate_up,
                        down,
                        kernel_scratch,
                    )
                },
            )?;
        for (task_index, &(token, _, prob)) in tasks.iter().enumerate() {
            if prob == 0.0 {
                continue;
            }
            let src_start = task_index * hidden;
            let src = &contrib_out[src_start..src_start + hidden];
            let dst_start = token * hidden;
            let dst = &mut out_values[dst_start..dst_start + hidden];
            for (out_value, &acc) in dst.iter_mut().zip(src) {
                *out_value += prob * acc;
            }
        }
    } else {
        let workers = threads.min(tokens).max(1);
        let tokens_per_thread = tokens.div_ceil(workers);
        let block_len = tokens_per_thread
            .checked_mul(hidden)
            .ok_or_else(|| backend_msg("CPU fallback token block size overflows"))?;
        let inner_parallel = workers < threads;
        let active_ref: &[usize] = active_experts;
        let matrices_ref: &[MatrixRefs<'_>] = &matrices;
        let hidden_ref: &[f32] = hidden_values;
        out_values
            .par_chunks_mut(block_len)
            .enumerate()
            .try_for_each_init(
                || vec![0.0f32; intermediate],
                |kernel_scratch, (worker, chunk)| -> Result<(), ModelError> {
                    let first_token = worker * tokens_per_thread;
                    let row_count = chunk.len() / hidden;
                    for (active, &expert) in active_ref.iter().enumerate() {
                        let (gate_up, down) = matrices_ref[active];
                        for &(token, prob) in &missing[expert] {
                            if token < first_token || token >= first_token + row_count {
                                continue;
                            }
                            let local = token - first_token;
                            let x_start = token * hidden;
                            let out_start = local * hidden;
                            run_expert_kernel(
                                inner_parallel,
                                &hidden_ref[x_start..x_start + hidden],
                                &mut chunk[out_start..out_start + hidden],
                                prob,
                                gate_up,
                                down,
                                kernel_scratch,
                            )?;
                        }
                    }
                    Ok(())
                },
            )?;
    }
    stats.cpu_fallbacks = stats.cpu_fallbacks.saturating_add(total_contribs as u64);
    encode_out_values(out_values, env.dtype, out_f32_le, out_encoded)?;
    if out_encoded.len() != byte_len {
        return Err(backend_msg("CPU fallback encoded length mismatch"));
    }
    env.ctx
        .copy_h2d(env.stream, out_encoded, out, 0)
        .map_err(backend_error)?;
    Ok(())
}

fn validate_nvfp4_matrix(matrix: &Nvfp4MatrixRef<'_>) -> Result<(), String> {
    if matrix.rows == 0 || matrix.cols == 0 || !matrix.cols.is_multiple_of(NVFP4_GROUP_SIZE) {
        return Err(format!(
            "NVFP4 matrix [{}, {}] requires positive rows and cols divisible by {NVFP4_GROUP_SIZE}",
            matrix.rows, matrix.cols
        ));
    }
    let data_len = matrix
        .rows
        .checked_mul(matrix.cols / 2)
        .ok_or_else(|| "NVFP4 data length overflows".to_string())?;
    let scale_len = matrix
        .rows
        .checked_mul(matrix.cols / NVFP4_GROUP_SIZE)
        .and_then(|count| count.checked_add(NVFP4_GLOBAL_SCALE_BYTES))
        .ok_or_else(|| "NVFP4 scale length overflows".to_string())?;
    if matrix.data.len() != data_len {
        return Err(format!(
            "NVFP4 data has {} bytes, expected {data_len}",
            matrix.data.len()
        ));
    }
    if matrix.scales.len() != scale_len {
        return Err(format!(
            "NVFP4 scales have {} bytes, expected {scale_len}",
            matrix.scales.len()
        ));
    }
    split_nvfp4_scales_with_global(matrix.scales)
        .map(|_| ())
        .map_err(|error| error.to_string())
}

fn validate_matrix_ref(
    matrix: &ExpertMatrixRef<'_>,
    expert: usize,
    which: &str,
) -> Result<(), ModelError> {
    let message = match matrix {
        ExpertMatrixRef::Canonical(matrix) => {
            matrix.validate().err().map(|error| error.to_string())
        }
        ExpertMatrixRef::Native(matrix) => matrix.validate().err().map(|error| error.to_string()),
        ExpertMatrixRef::Nvfp4(matrix) => validate_nvfp4_matrix(matrix).err(),
    };
    match message {
        Some(message) => Err(ModelError::Weights(format!(
            "expert {expert} {which} invalid: {message}"
        ))),
        None => Ok(()),
    }
}

fn row_dot(matrix: ExpertMatrixRef<'_>, row: usize, input: &[f32]) -> Result<f32, ModelError> {
    match matrix {
        ExpertMatrixRef::Canonical(matrix) => {
            matrix.row_dot(row, input).map_err(fallback_quant_error)
        }
        ExpertMatrixRef::Native(matrix) => {
            matrix.row_dot(row, input).map_err(fallback_native_error)
        }
        ExpertMatrixRef::Nvfp4(matrix) => {
            let (scales, global) = split_nvfp4_scales_with_global(matrix.scales)
                .map_err(|error| ModelError::Weights(error.to_string()))?;
            nvfp4_row_dot_f32(
                matrix.data,
                scales,
                matrix.rows,
                matrix.cols,
                row,
                global,
                input,
            )
            .map_err(|error| ModelError::Weights(error.to_string()))
        }
    }
}

fn run_expert_kernel(
    parallel: bool,
    x: &[f32],
    out: &mut [f32],
    prob: f32,
    gate_up: ExpertMatrixRef<'_>,
    down: ExpertMatrixRef<'_>,
    scratch: &mut [f32],
) -> Result<(), ModelError> {
    match (gate_up, down) {
        (ExpertMatrixRef::Canonical(gate_up), ExpertMatrixRef::Canonical(down)) => {
            let result = if parallel {
                kestrel_quant::expert_forward_parallel(x, out, prob, gate_up, down, scratch)
            } else {
                kestrel_quant::expert_forward_with_scratch(x, out, prob, gate_up, down, scratch)
            };
            result.map_err(fallback_quant_error)
        }
        (ExpertMatrixRef::Native(gate_up), ExpertMatrixRef::Native(down)) => {
            let result = if parallel {
                kestrel_quant::expert_forward_native_parallel(x, out, prob, gate_up, down, scratch)
            } else {
                kestrel_quant::expert_forward_native_with_scratch(
                    x, out, prob, gate_up, down, scratch,
                )
            };
            result.map_err(fallback_native_error)
        }
        (gate_up, down) => run_mixed_expert_kernel(parallel, x, out, prob, gate_up, down, scratch),
    }
}

fn decode_into_f32(bytes: &[u8], dtype: u32, out: &mut Vec<f32>) -> Result<(), ModelError> {
    let elem_size = match dtype {
        KESTREL_DTYPE_F32 => 4usize,
        KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16 => 2usize,
        _ => {
            let decoded = kestrel_weights::decode_to_f32(bytes, dtype).map_err(weight_error)?;
            out.clear();
            out.extend_from_slice(&decoded);
            return Ok(());
        }
    };
    if !bytes.len().is_multiple_of(elem_size) {
        // Delegate to the canonical decoder for the exact error message.
        let _ = kestrel_weights::decode_to_f32(bytes, dtype).map_err(weight_error)?;
    }
    let len = bytes.len() / elem_size;
    out.clear();
    out.try_reserve(len)
        .map_err(|_| backend_msg("failed to allocate decoded CPU fallback values"))?;
    match dtype {
        KESTREL_DTYPE_F32 => {
            for chunk in bytes.as_chunks::<4>().0 {
                out.push(f32::from_ne_bytes(*chunk));
            }
        }
        KESTREL_DTYPE_F16 => {
            for chunk in bytes.as_chunks::<2>().0 {
                out.push(f16_bits_to_f32(u16::from_ne_bytes(*chunk)));
            }
        }
        KESTREL_DTYPE_BF16 => {
            for chunk in bytes.as_chunks::<2>().0 {
                out.push(f32::from_bits(u32::from(u16::from_ne_bytes(*chunk)) << 16));
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((u32::from(bits)) & 0x8000) << 16;
    let exp = (u32::from(bits) >> 10) & 0x1f;
    let frac = u32::from(bits) & 0x03ff;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut mantissa = frac;
        let mut unbiased_exp = -14i32;
        while mantissa & (1 << 10) == 0 {
            mantissa <<= 1;
            unbiased_exp -= 1;
        }
        let frac32 = (mantissa & 0x03ff) << 13;
        let exp32 = ((unbiased_exp + 127) as u32) << 23;
        return f32::from_bits(sign | exp32 | frac32);
    }
    if exp == 0x1f {
        if frac == 0 {
            return f32::from_bits(sign | 0x7f80_0000);
        }
        return f32::from_bits(sign | 0x7fc0_0000 | (frac << 13));
    }
    let exp32 = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | exp32 | (frac << 13))
}

fn encode_out_values(
    values: &[f32],
    dtype: u32,
    out_f32_le: &mut Vec<u8>,
    out_encoded: &mut Vec<u8>,
) -> Result<(), ModelError> {
    let byte_len = values
        .len()
        .checked_mul(4)
        .ok_or_else(|| backend_msg("CPU fallback f32 byte length overflows"))?;
    out_f32_le.clear();
    out_f32_le
        .try_reserve(byte_len)
        .map_err(|_| backend_msg("failed to allocate CPU fallback f32 bytes"))?;
    for &value in values {
        out_f32_le.extend_from_slice(&value.to_le_bytes());
    }
    out_encoded.clear();
    append_f32_le_bytes_to_dtype(out_f32_le, dtype, out_encoded).map_err(weight_error)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use kestrel_quant::NativeQuantFormat;

    use super::*;

    fn sample_values(len: usize, seed: f32) -> Vec<f32> {
        (0..len)
            .map(|index| {
                let x = index as f32 * 0.17 + seed;
                (x.sin() + 0.3 * (x * 0.7).cos()) * 2.0
            })
            .collect()
    }

    #[test]
    fn reusable_decode_matches_canonical_decode_for_compute_dtypes() {
        for dtype in [KESTREL_DTYPE_F32, KESTREL_DTYPE_F16, KESTREL_DTYPE_BF16] {
            let values = sample_values(37, 0.4);
            let bytes = kestrel_weights::encode_f32_values(&values, dtype).expect("encode");
            let expected = kestrel_weights::decode_to_f32(&bytes, dtype).expect("decode");
            let mut out: Vec<f32> = Vec::with_capacity(4);
            decode_into_f32(&bytes, dtype, &mut out).expect("first reusable decode");
            assert_eq!(out, expected);
            let capacity = out.capacity();
            let second = sample_values(11, 1.9);
            let second_bytes =
                kestrel_weights::encode_f32_values(&second, dtype).expect("encode second");
            let second_expected =
                kestrel_weights::decode_to_f32(&second_bytes, dtype).expect("decode second");
            decode_into_f32(&second_bytes, dtype, &mut out).expect("second reusable decode");
            assert_eq!(out, second_expected);
            assert!(out.capacity() >= capacity);
        }
        let bytes = vec![0u8; 6];
        assert!(matches!(
            decode_into_f32(&bytes, KESTREL_DTYPE_F32, &mut Vec::new()),
            Err(ModelError::Weights(_))
        ));
    }

    #[test]
    fn reusable_encode_matches_canonical_encode_for_compute_dtypes() {
        for dtype in [KESTREL_DTYPE_F32, KESTREL_DTYPE_F16, KESTREL_DTYPE_BF16] {
            let values = sample_values(29, 2.3);
            let expected = kestrel_weights::encode_f32_values(&values, dtype).expect("encode");
            let mut f32_le = Vec::new();
            let mut encoded = Vec::new();
            encode_out_values(&values, dtype, &mut f32_le, &mut encoded).expect("reusable encode");
            assert_eq!(encoded, expected);
            let second = sample_values(5, 0.1);
            let second_expected =
                kestrel_weights::encode_f32_values(&second, dtype).expect("encode second");
            encode_out_values(&second, dtype, &mut f32_le, &mut encoded)
                .expect("second reusable encode");
            assert_eq!(encoded, second_expected);
        }
    }

    #[test]
    fn f16_decode_matches_known_bits() {
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0xbc00), -1.0);
        assert_eq!(f16_bits_to_f32(0x7c00), f32::INFINITY);
        assert!(f16_bits_to_f32(0x7e00).is_nan());
    }

    fn q4_k_raw(blocks: usize) -> Vec<u8> {
        let mut raw = Vec::with_capacity(blocks * 144);
        for block in 0..blocks {
            let mut bytes = [0u8; 144];
            bytes[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
            bytes[4..16].copy_from_slice(&[1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]);
            for (index, slot) in bytes[16..].iter_mut().enumerate() {
                *slot = (block * 19 + index * 23) as u8;
            }
            raw.extend_from_slice(&bytes);
        }
        raw
    }

    fn q6_k_raw(blocks: usize) -> Vec<u8> {
        let mut raw = Vec::with_capacity(blocks * 210);
        for block in 0..blocks {
            let mut bytes = [0u8; 210];
            for (index, slot) in bytes[..192].iter_mut().enumerate() {
                *slot = (block * 31 + index * 11) as u8;
            }
            bytes[192..208].fill(1);
            bytes[208..210].copy_from_slice(&0x3800_u16.to_le_bytes());
            raw.extend_from_slice(&bytes);
        }
        raw
    }

    fn decode_native(format: NativeQuantFormat, raw: &[u8]) -> Vec<f32> {
        let mut out = Vec::new();
        let mut block = vec![0.0f32; format.block_elements()];
        for chunk in raw.chunks_exact(format.block_bytes()) {
            match format {
                NativeQuantFormat::Gguf(quant) => quant.decode_block(chunk, &mut block).unwrap(),
                NativeQuantFormat::Mx(mx) => mx.decode_block(chunk, &mut block).unwrap(),
            }
            out.extend_from_slice(&block);
        }
        out
    }

    fn canonical_w8(values: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
        kestrel_weights::quantize_w8_per_channel(values, rows as u64, cols as u64, "test")
            .expect("quantize w8")
    }

    fn mixed_reference(
        x: &[f32],
        out: &mut [f32],
        prob: f32,
        gate_up: ExpertMatrixRef<'_>,
        down: ExpertMatrixRef<'_>,
        scratch: &mut [f32],
    ) {
        let intermediate = down.cols();
        for (d, slot) in scratch.iter_mut().take(intermediate).enumerate() {
            let gate = row_dot(gate_up, d, x).expect("gate dot");
            let up = row_dot(gate_up, intermediate + d, x).expect("up dot");
            *slot = kestrel_quant::silu_f32(gate) * up;
        }
        for (h, out_value) in out.iter_mut().enumerate() {
            let acc = row_dot(down, h, &scratch[..intermediate]).expect("down dot");
            *out_value += prob * acc;
        }
    }

    #[test]
    fn native_and_mixed_dispatch_match_reference_without_changing_accumulation() {
        use kestrel_quant::{NativeQuantMatrixRef, QuantFormat, QuantMatrixRef};
        use kestrel_weights::GgufQuantType;

        let hidden = 256_usize;
        let intermediate = 256_usize;
        let gate_up_rows = 2 * intermediate;
        let gate_format = NativeQuantFormat::Gguf(GgufQuantType::Q4_K);
        let down_format = NativeQuantFormat::Gguf(GgufQuantType::Q6_K);
        let gate_raw = q4_k_raw(gate_up_rows * hidden / 256);
        let down_raw = q6_k_raw(hidden * intermediate / 256);
        let gate_decoded = decode_native(gate_format, &gate_raw);
        let down_decoded = decode_native(down_format, &down_raw);
        let (gate_data, gate_scales) = canonical_w8(&gate_decoded, gate_up_rows, hidden);
        let (down_data, down_scales) = canonical_w8(&down_decoded, hidden, intermediate);

        let native_gate_up = ExpertMatrixRef::Native(NativeQuantMatrixRef {
            format: gate_format,
            rows: gate_up_rows,
            cols: hidden,
            data: &gate_raw,
        });
        let native_down = ExpertMatrixRef::Native(NativeQuantMatrixRef {
            format: down_format,
            rows: hidden,
            cols: intermediate,
            data: &down_raw,
        });
        let canonical_gate_up = ExpertMatrixRef::Canonical(QuantMatrixRef {
            format: QuantFormat::W8PerChannel,
            rows: gate_up_rows,
            cols: hidden,
            data: &gate_data,
            scales: &gate_scales,
        });
        let canonical_down = ExpertMatrixRef::Canonical(QuantMatrixRef {
            format: QuantFormat::W8PerChannel,
            rows: hidden,
            cols: intermediate,
            data: &down_data,
            scales: &down_scales,
        });

        let x = sample_values(hidden, 0.3);
        let initial: Vec<f32> = (0..hidden).map(|index| index as f32 * 0.01 - 1.0).collect();
        let prob = 0.41f32;
        let mut scratch = vec![0.0f32; intermediate];

        let mut native_reference = initial.clone();
        kestrel_quant::expert_forward_native_with_scratch(
            &x,
            &mut native_reference,
            prob,
            match native_gate_up {
                ExpertMatrixRef::Native(matrix) => matrix,
                _ => unreachable!(),
            },
            match native_down {
                ExpertMatrixRef::Native(matrix) => matrix,
                _ => unreachable!(),
            },
            &mut scratch,
        )
        .expect("native reference");
        for parallel in [false, true] {
            let mut actual = initial.clone();
            run_expert_kernel(
                parallel,
                &x,
                &mut actual,
                prob,
                native_gate_up,
                native_down,
                &mut scratch,
            )
            .expect("native dispatch");
            assert_eq!(actual, native_reference);
        }

        let mut canonical_reference = initial.clone();
        kestrel_quant::expert_forward_with_scratch(
            &x,
            &mut canonical_reference,
            prob,
            match canonical_gate_up {
                ExpertMatrixRef::Canonical(matrix) => matrix,
                _ => unreachable!(),
            },
            match canonical_down {
                ExpertMatrixRef::Canonical(matrix) => matrix,
                _ => unreachable!(),
            },
            &mut scratch,
        )
        .expect("canonical reference");
        let mut canonical_actual = initial.clone();
        run_expert_kernel(
            false,
            &x,
            &mut canonical_actual,
            prob,
            canonical_gate_up,
            canonical_down,
            &mut scratch,
        )
        .expect("canonical dispatch");
        assert_eq!(canonical_actual, canonical_reference);

        for (gate_up, down, label) in [
            (native_gate_up, canonical_down, "native-gate/canonical-down"),
            (canonical_gate_up, native_down, "canonical-gate/native-down"),
            (native_gate_up, native_down, "native/native"),
            (canonical_gate_up, canonical_down, "canonical/canonical"),
        ] {
            let mut expected = initial.clone();
            mixed_reference(&x, &mut expected, prob, gate_up, down, &mut scratch);
            let mut sequential = initial.clone();
            run_expert_kernel(
                false,
                &x,
                &mut sequential,
                prob,
                gate_up,
                down,
                &mut scratch,
            )
            .expect("sequential dispatch");
            let mut parallel = initial.clone();
            run_expert_kernel(true, &x, &mut parallel, prob, gate_up, down, &mut scratch)
                .expect("parallel dispatch");
            for index in 0..hidden {
                assert_eq!(
                    sequential[index].to_bits(),
                    expected[index].to_bits(),
                    "{label} sequential[{index}]"
                );
                assert_eq!(
                    parallel[index].to_bits(),
                    expected[index].to_bits(),
                    "{label} parallel[{index}]"
                );
            }
        }

        let mut zero_native = initial.clone();
        run_expert_kernel(
            false,
            &x,
            &mut zero_native,
            0.0,
            native_gate_up,
            canonical_down,
            &mut scratch,
        )
        .expect("zero prob mixed");
        assert_eq!(zero_native, initial);
        let mut zero_canonical = initial.clone();
        run_expert_kernel(
            true,
            &x,
            &mut zero_canonical,
            0.0,
            canonical_gate_up,
            native_down,
            &mut scratch,
        )
        .expect("zero prob reversed mixed");
        assert_eq!(zero_canonical, initial);
    }
}
