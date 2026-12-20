// SPDX-License-Identifier: Apache-2.0

//! Tiered QSA attention execution for Qwen4 full-attention layers.
//!
//! Newly computed K/V rows are copied host-side into the 4KiB page store, the
//! indexer runs unchanged, and selected QSA positions are staged from the host
//! store into small reusable device buffers per query sub-batch before calling
//! `qsa_attention` with `block_size = 1`.

use super::super::forward::ForwardEnv;
use super::super::forward_ops::run_qsa_indexer;
use super::super::state::{DenseAttentionWeights, Qwen4Weights};
use super::super::workspace::Workspace;
use super::KvTierRuntime;
use super::stage::stage_and_attend;
use super::u32_usize;
use crate::ModelError;
use crate::error::backend_error;

pub(crate) fn run_tiered_qsa_attention(
    env: &ForwardEnv<'_>,
    attention: &DenseAttentionWeights,
    weights: &Qwen4Weights,
    ws: &Workspace,
    mixed: &kestrel_backend::Buffer,
    layer_idx: usize,
    kv_tier: &mut KvTierRuntime,
) -> Result<(), ModelError> {
    if !env.qsa_enabled {
        return Err(ModelError::Backend(
            "KV tier requires QSA attention to be enabled".to_string(),
        ));
    }
    write_new_kv_rows(env, ws, layer_idx, kv_tier)?;
    run_qsa_indexer(env, attention, mixed, weights, ws)?;
    stage_and_attend(env, ws, layer_idx, kv_tier)
}

fn write_new_kv_rows(
    env: &ForwardEnv<'_>,
    ws: &Workspace,
    layer_idx: usize,
    kv_tier: &mut KvTierRuntime,
) -> Result<(), ModelError> {
    let tokens = usize::try_from(env.token_count)
        .map_err(|_| ModelError::Backend("KV tier token count exceeds usize".to_string()))?;
    let num_kv_heads = env.config.num_key_value_heads;
    let head_dim = env.config.head_dim;
    let row_bytes = kv_tier.compute_row_bytes();
    let expected_row = (num_kv_heads as u64)
        .checked_mul(head_dim as u64)
        .and_then(|value| value.checked_mul(env.elem_size))
        .ok_or_else(|| ModelError::Backend("KV tier row bytes overflow".to_string()))?;
    if u64::try_from(row_bytes).ok() != Some(expected_row) {
        return Err(ModelError::Backend(format!(
            "KV tier compute row geometry mismatch: store row {row_bytes} bytes, expected {expected_row}; storage row {} bytes (quant {:?})",
            kv_tier.storage_row_bytes(),
            kv_tier.quant()
        )));
    }
    if kv_tier.storage_row_bytes() == 0 {
        return Err(ModelError::Backend(
            "KV tier storage row geometry must be positive".to_string(),
        ));
    }
    if env.host_positions.len() != tokens {
        return Err(ModelError::InvalidInput(
            "positions length does not match token count".to_string(),
        ));
    }
    let num_seqs = env.host_seq_lens.len();
    if env.host_query_lens.len() != num_seqs {
        return Err(ModelError::InvalidInput(
            "query_lens length does not match seq_lens".to_string(),
        ));
    }
    let block_size = usize::try_from(env.block_size)
        .map_err(|_| ModelError::Backend("KV tier block size exceeds usize".to_string()))?;
    let num_kv_blocks = usize::try_from(env.num_kv_blocks)
        .map_err(|_| ModelError::Backend("KV tier num_kv_blocks exceeds usize".to_string()))?;
    let max_blocks = env.host_max_blocks_per_seq;
    let expected_table_len = num_seqs
        .checked_mul(max_blocks)
        .ok_or_else(|| ModelError::InvalidInput("block_table length overflows".to_string()))?;
    if env.host_block_table.len() != expected_table_len {
        return Err(ModelError::InvalidInput(
            "block_table length does not match num_seqs * max_blocks_per_seq".to_string(),
        ));
    }
    let total_bytes = tokens
        .checked_mul(row_bytes)
        .ok_or_else(|| ModelError::Backend("KV tier token byte count overflows".to_string()))?;
    if u64::try_from(total_bytes)
        .ok()
        .is_none_or(|bytes| bytes > ws.k.len() || bytes > ws.v.len())
    {
        return Err(ModelError::Backend(format!(
            "KV tier K/V buffers are smaller than {total_bytes} bytes"
        )));
    }
    let total_bytes_u64 = u64::try_from(total_bytes)
        .map_err(|_| ModelError::Backend("KV tier token byte count exceeds u64".to_string()))?;
    let combined_bytes = total_bytes
        .checked_mul(2)
        .ok_or_else(|| ModelError::Backend("KV tier K/V staging size overflows".to_string()))?;
    let stage_bytes = u64::try_from(combined_bytes)
        .map_err(|_| ModelError::Backend("KV tier K/V staging size exceeds u64".to_string()))?;
    let slot = kv_tier.layer_slot(layer_idx)?;
    let KvTierRuntime {
        store,
        kv_stage,
        scratch,
        ..
    } = kv_tier;
    if kv_stage
        .as_ref()
        .is_none_or(|buffer| buffer.len() < stage_bytes)
    {
        *kv_stage = Some(env.ctx.alloc_buffer(stage_bytes).map_err(backend_error)?);
    }
    let stage = kv_stage.as_ref().ok_or_else(|| {
        ModelError::Backend("KV tier K/V staging buffer was not allocated".to_string())
    })?;
    if scratch.kv_host.len() < combined_bytes {
        let missing = combined_bytes - scratch.kv_host.len();
        scratch.kv_host.try_reserve_exact(missing).map_err(|_| {
            ModelError::Backend("failed to allocate KV tier K/V host scratch".to_string())
        })?;
        scratch.kv_host.resize(combined_bytes, 0);
    }
    env.ctx
        .copy_d2d(env.stream, stage, 0, &ws.k, 0, total_bytes_u64)
        .map_err(backend_error)?;
    env.ctx
        .copy_d2d(
            env.stream,
            stage,
            total_bytes_u64,
            &ws.v,
            0,
            total_bytes_u64,
        )
        .map_err(backend_error)?;
    env.ctx
        .copy_d2h(env.stream, stage, 0, &mut scratch.kv_host[..combined_bytes])
        .map_err(backend_error)?;
    let (k_host, v_host) = scratch.kv_host[..combined_bytes].split_at(total_bytes);
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(tokens)
        .map_err(|_| ModelError::Backend("failed to reserve KV tier row entries".to_string()))?;
    let mut flat_offset = 0usize;
    for seq in 0..num_seqs {
        let query_len = u32_usize(env.host_query_lens[seq], "query_len")?;
        let seq_len = u32_usize(env.host_seq_lens[seq], "seq_len")?;
        let row_base = seq
            .checked_mul(max_blocks)
            .ok_or_else(|| ModelError::InvalidInput("block_table row overflows".to_string()))?;
        for token_offset in 0..query_len {
            let token_index = flat_offset
                .checked_add(token_offset)
                .ok_or_else(|| ModelError::InvalidInput("token index overflows".to_string()))?;
            if token_index >= tokens {
                return Err(ModelError::InvalidInput(
                    "query_lens exceed token_ids length".to_string(),
                ));
            }
            let position = u32_usize(env.host_positions[token_index], "position")?;
            if position >= seq_len {
                return Err(ModelError::InvalidInput(format!(
                    "position {position} for token {token_index} is outside seq_len {seq_len}"
                )));
            }
            let block_pos = position / block_size;
            let block_offset = position % block_size;
            let table_index = row_base.checked_add(block_pos).ok_or_else(|| {
                ModelError::InvalidInput("block_table index overflows".to_string())
            })?;
            let block_id = *env.host_block_table.get(table_index).ok_or_else(|| {
                ModelError::InvalidInput("block_table index is out of range".to_string())
            })?;
            if block_id < 0 || block_id as usize >= num_kv_blocks {
                return Err(ModelError::InvalidInput(format!(
                    "block id {block_id} is outside num_kv_blocks {num_kv_blocks}"
                )));
            }
            let start = token_index
                .checked_mul(row_bytes)
                .ok_or_else(|| ModelError::Backend("KV tier row offset overflows".to_string()))?;
            let end = start
                .checked_add(row_bytes)
                .ok_or_else(|| ModelError::Backend("KV tier row range overflows".to_string()))?;
            entries.push((
                block_id as usize,
                block_offset,
                &k_host[start..end],
                &v_host[start..end],
            ));
        }
        flat_offset = flat_offset
            .checked_add(query_len)
            .ok_or_else(|| ModelError::InvalidInput("token offset overflows".to_string()))?;
    }
    if flat_offset != tokens {
        return Err(ModelError::InvalidInput(
            "query_lens do not cover token_ids".to_string(),
        ));
    }
    if !entries.is_empty() {
        store.write_rows(slot, &entries, env.dtype)?;
    }
    Ok(())
}
