// SPDX-License-Identifier: Apache-2.0

//! DFlash2 draft weight and per-slot ring KV state estimators.

use kestrel_dflash2::DraftConfig;

use super::super::dflash2::{DFlash2LoadOptions, RING_ALIGN};
use super::super::options::Qwen4WeightQuant;
use super::weights::{checked_add, checked_add_many, prepared_matrix_bytes, product, to_u64};
use crate::ModelError;
use crate::validate::compute_elem_size;

/// Estimates prepared device bytes for DFlash2 draft weights using the default
/// load-time policy (W8 per-channel for gemm matrices unless
/// `KESTREL_DFLASH2_DENSE_QUANT` overrides it) and `compute_dtype` for 1-D/3-D
/// norm and conv-kernel buffers. The draft RoPE cache and forward workspace are
/// excluded.
pub fn estimate_dflash2_weight_bytes(
    config: &DraftConfig,
    compute_dtype: u32,
) -> Result<u64, ModelError> {
    let options = DFlash2LoadOptions::from_env()?;
    estimate_dflash2_weight_bytes_with_options(config, compute_dtype, options)
}

/// Estimates prepared device bytes for DFlash2 draft weights using explicit
/// load-time quantization options matching [`DFlash2LoadOptions`].
pub fn estimate_dflash2_weight_bytes_with_options(
    config: &DraftConfig,
    compute_dtype: u32,
    options: DFlash2LoadOptions,
) -> Result<u64, ModelError> {
    validate_draft_config(config)?;
    let elem_size = compute_elem_size(compute_dtype)?;
    let hidden = to_u64(config.hidden_size, "hidden_size")?;
    let vocab = to_u64(config.vocab_size, "vocab_size")?;
    let layers = to_u64(config.num_hidden_layers, "num_hidden_layers")?;
    let q_dim = to_u64(config.q_dim(), "q_dim")?;
    let kv_dim = to_u64(config.kv_dim(), "kv_dim")?;
    let head_dim = to_u64(config.head_dim, "head_dim")?;
    let intermediate = to_u64(config.intermediate_size, "intermediate_size")?;
    let two_intermediate = checked_add(intermediate, intermediate, "dflash2 2*intermediate")?;
    let rank = to_u64(config.selector_rank, "selector_rank")?;
    let taps = to_u64(config.num_taps(), "num_taps")?;
    let kernel = to_u64(config.conv_kernel_size, "conv_kernel_size")?;
    let groups = to_u64(config.num_conv_groups(), "num_conv_groups")?;
    let conv_width = product(&[kernel, 2, groups], "dflash2 conv width")?;
    let mode = options.dense;

    // Rank-2 matrices that feed backend `gemm` (and the selector hidden
    // projection) follow `options.dense`. Selector codebooks stay dense.
    let fc_tap_bytes = prepared_matrix_bytes(hidden, hidden, mode, elem_size)?;
    let mut matrix_bytes = product(&[fc_tap_bytes, taps], "dflash2 fc bytes")?;
    matrix_bytes = checked_add(
        matrix_bytes,
        prepared_matrix_bytes(rank, hidden, mode, elem_size)?,
        "dflash2 weight bytes",
    )?;
    let codebook_bytes = prepared_matrix_bytes(vocab, rank, Qwen4WeightQuant::Dense, elem_size)?;
    matrix_bytes = checked_add(
        matrix_bytes,
        product(&[2, codebook_bytes], "dflash2 codebook bytes")?,
        "dflash2 weight bytes",
    )?;
    let per_layer_matrix = checked_add_many(
        &[
            prepared_matrix_bytes(q_dim, hidden, mode, elem_size)?,
            prepared_matrix_bytes(kv_dim, hidden, mode, elem_size)?,
            prepared_matrix_bytes(kv_dim, hidden, mode, elem_size)?,
            prepared_matrix_bytes(hidden, q_dim, mode, elem_size)?,
            prepared_matrix_bytes(conv_width, hidden, mode, elem_size)?,
            prepared_matrix_bytes(two_intermediate, hidden, mode, elem_size)?,
            prepared_matrix_bytes(hidden, intermediate, mode, elem_size)?,
            prepared_matrix_bytes(conv_width, hidden, mode, elem_size)?,
        ],
        "dflash2 layer weight bytes",
    )?;
    matrix_bytes = checked_add(
        matrix_bytes,
        product(&[per_layer_matrix, layers], "dflash2 layer bytes")?,
        "dflash2 weight bytes",
    )?;

    let mut buffer_elems = 0u64;
    buffer_elems = checked_add(
        buffer_elems,
        product(&[hidden, 2], "dflash2 top norms")?,
        "dflash2 buffer elements",
    )?;
    let per_layer_buffers = checked_add_many(
        &[
            product(&[hidden, 2], "dflash2 layer norms")?,
            product(&[head_dim, 2], "dflash2 attention norms")?,
            product(&[2, kernel, hidden, 2], "dflash2 conv base kernels")?,
        ],
        "dflash2 layer buffers",
    )?;
    buffer_elems = checked_add(
        buffer_elems,
        product(&[per_layer_buffers, layers], "dflash2 buffer total")?,
        "dflash2 buffer elements",
    )?;
    let buffer_bytes = buffer_elems
        .checked_mul(elem_size)
        .ok_or_else(|| ModelError::Weights("dflash2 buffer bytes overflow u64".to_string()))?;
    checked_add(matrix_bytes, buffer_bytes, "dflash2 weight bytes")
}

/// Total per-slot ring KV state bytes for one DFlash2 state slot across all
/// draft layers (`layers * 2 * ring_size * kv_heads * head_dim * elem_size`),
/// where `ring_size = align16(sliding_window + block_size)`.
pub fn estimate_dflash2_state_slot_bytes(
    config: &DraftConfig,
    compute_dtype: u32,
) -> Result<u64, ModelError> {
    validate_draft_config(config)?;
    let elem_size = compute_elem_size(compute_dtype)?;
    let sliding = to_u64(config.sliding_window, "sliding_window")?;
    let block = to_u64(config.block_size, "block_size")?;
    let raw_span = checked_add(sliding, block, "dflash2 ring span")?;
    let align = RING_ALIGN as u64;
    let ring_size = raw_span
        .checked_add(align - 1)
        .ok_or_else(|| ModelError::Weights("dflash2 ring size overflows u64".to_string()))?
        / align
        * align;
    let layers = to_u64(config.num_hidden_layers, "num_hidden_layers")?;
    let kv_heads = to_u64(config.num_key_value_heads, "num_key_value_heads")?;
    let head_dim = to_u64(config.head_dim, "head_dim")?;
    let elems_per_slot = product(
        &[layers, 2, ring_size, kv_heads, head_dim],
        "dflash2 ring slot",
    )?;
    elems_per_slot
        .checked_mul(elem_size)
        .ok_or_else(|| ModelError::Weights("dflash2 state slot bytes overflow u64".to_string()))
}

/// Total ring state bytes for `total_state_slots` DFlash2 slots (active plus
/// prefix-cache snapshot slots).
pub fn estimate_dflash2_state_bytes(
    config: &DraftConfig,
    compute_dtype: u32,
    total_state_slots: usize,
) -> Result<u64, ModelError> {
    let slot_bytes = estimate_dflash2_state_slot_bytes(config, compute_dtype)?;
    let slots = to_u64(total_state_slots, "total_state_slots")?;
    slot_bytes
        .checked_mul(slots)
        .ok_or_else(|| ModelError::Weights("dflash2 state bytes overflow u64".to_string()))
}

fn validate_draft_config(config: &DraftConfig) -> Result<(), ModelError> {
    config
        .validate()
        .map_err(|error| ModelError::Config(error.to_string()))
}
