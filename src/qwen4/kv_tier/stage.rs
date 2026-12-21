// SPDX-License-Identifier: Apache-2.0

//! Staged QSA attention over the host-tiered KV store.
//!
//! Selected rows are planned per query sub-batch, prefetched asynchronously
//! for the next sub-batch before the current GPU attention call, and consumed
//! from the host page cache before being uploaded to device staging buffers.

use kestrel_backend::TensorView;
use kestrel_backend_abi::{KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT32};
use kestrel_model_qwen4_ext::QsaAttentionArgs;

use super::super::forward::{ForwardEnv, dim_u32, dim_u64};
use super::super::workspace::Workspace;
use super::stage_plan::{SelectionGeometry, SubBatchCursor};
use super::{KvTierRuntime, KvTierScratch, ensure_stage_buffers};
use crate::ModelError;
use crate::device;
use crate::error::backend_error;

pub(super) fn stage_and_attend(
    env: &ForwardEnv<'_>,
    ws: &Workspace,
    layer_idx: usize,
    kv_tier: &mut KvTierRuntime,
) -> Result<(), ModelError> {
    let tokens = usize::try_from(env.token_count)
        .map_err(|_| ModelError::Backend("KV tier token count exceeds usize".to_string()))?;
    let selected_width = kv_tier.selected_width();
    if selected_width == 0 || selected_width != env.config.indexer_selected_width() {
        return Err(ModelError::Backend(format!(
            "KV tier selected width {selected_width} does not match config {}",
            env.config.indexer_selected_width()
        )));
    }
    let num_q_heads = env.config.num_attention_heads;
    let num_kv_heads = env.config.num_key_value_heads;
    let head_dim = env.config.head_dim;
    let num_q_heads_u64 = dim_u64(num_q_heads, "num_attention_heads")?;
    let num_kv_heads_u64 = dim_u64(num_kv_heads, "num_key_value_heads")?;
    let head_dim_u64 = dim_u64(head_dim, "head_dim")?;
    let selected_width_u64 = dim_u64(selected_width, "selected width")?;
    let row_bytes = kv_tier.compute_row_bytes();
    let query_batch = kv_tier.query_batch();
    let slot = kv_tier.layer_slot(layer_idx)?;

    let selected_entries = tokens
        .checked_mul(selected_width)
        .ok_or_else(|| ModelError::Backend("KV tier selected matrix overflows".to_string()))?;
    let selected_bytes_len = selected_entries
        .checked_mul(4)
        .ok_or_else(|| ModelError::Backend("KV tier selected bytes overflow".to_string()))?;
    let KvTierRuntime {
        store,
        scratch,
        stage,
        staged_tokens,
        attention_calls,
        ..
    } = kv_tier;
    store.discard_prefetches();
    let KvTierScratch {
        selected_bytes,
        key_map,
        upload_host,
        current_plan,
        next_plan,
        ..
    } = scratch;
    if selected_bytes.len() < selected_bytes_len {
        selected_bytes.resize(selected_bytes_len, 0);
    }
    env.ctx
        .copy_d2h(
            env.stream,
            &ws.idx_selected,
            0,
            &mut selected_bytes[..selected_bytes_len],
        )
        .map_err(backend_error)?;
    let selected_words = selected_bytes[..selected_bytes_len].as_chunks::<4>().0;

    let block_size = usize::try_from(env.block_size)
        .map_err(|_| ModelError::Backend("KV tier block size exceeds usize".to_string()))?;
    let num_kv_blocks = usize::try_from(env.num_kv_blocks)
        .map_err(|_| ModelError::Backend("KV tier num_kv_blocks exceeds usize".to_string()))?;
    let geometry = SelectionGeometry {
        tokens,
        block_size,
        num_kv_blocks,
        selected_width,
    };
    let mut cursor = SubBatchCursor::new(env, &geometry)?;
    let mut has_current = match cursor.next(env, query_batch)? {
        Some(descriptor) => {
            current_plan.build(env, selected_words, &geometry, descriptor, key_map)?;
            store.prefetch_rows(slot, &current_plan.keys)?;
            true
        }
        None => false,
    };
    while has_current {
        let has_next = match cursor.next(env, query_batch)? {
            Some(descriptor) => {
                next_plan.build(env, selected_words, &geometry, descriptor, key_map)?;
                store.prefetch_rows(slot, &next_plan.keys)?;
                true
            }
            None => false,
        };
        let flat_start = current_plan.flat_start;
        let sub_count = current_plan.sub_count;
        let keys = current_plan.keys.as_slice();
        let remapped = current_plan.remapped.as_slice();
        let staged_rows = keys.len();
        if staged_rows == 0 {
            let zero_bytes = device::checked_mul(
                device::checked_mul(
                    device::checked_mul(
                        dim_u64(sub_count, "sub_count")?,
                        num_q_heads_u64,
                        "attn zero elements",
                    )?,
                    head_dim_u64,
                    "attn zero elements",
                )?,
                env.elem_size,
                "attn zero bytes",
            )?;
            let offset_bytes =
                q_offset_bytes(flat_start, num_q_heads_u64, head_dim_u64, env.elem_size)?;
            env.ctx
                .memset_bytes(env.stream, &ws.attn_out, offset_bytes, 0, zero_bytes)
                .map_err(backend_error)?;
        } else {
            let max_rows = staged_rows.max(sub_count);
            let staged_bytes_len = staged_rows
                .checked_mul(row_bytes)
                .ok_or_else(|| ModelError::Backend("KV tier staged bytes overflow".to_string()))?;
            let max_rows_bytes = max_rows
                .checked_mul(row_bytes)
                .ok_or_else(|| ModelError::Backend("KV tier staged bytes overflow".to_string()))?;
            let kv_host_len = max_rows_bytes
                .checked_mul(2)
                .ok_or_else(|| ModelError::Backend("KV tier staged bytes overflow".to_string()))?;
            let selected_stage_len = remapped.len().checked_mul(4).ok_or_else(|| {
                ModelError::Backend("KV tier staged selection overflows".to_string())
            })?;
            if max_rows > i32::MAX as usize {
                return Err(ModelError::Backend(
                    "KV tier staged row count exceeds i32".to_string(),
                ));
            }
            let block_table_len = max_rows.checked_mul(4).ok_or_else(|| {
                ModelError::Backend("KV tier block table size overflows".to_string())
            })?;
            let block_table_off = selected_stage_len;
            let seq_len_off = block_table_off
                .checked_add(block_table_len)
                .ok_or_else(|| ModelError::Backend("KV tier meta offset overflows".to_string()))?;
            let query_len_off = seq_len_off
                .checked_add(4)
                .ok_or_else(|| ModelError::Backend("KV tier meta offset overflows".to_string()))?;
            let meta_len = query_len_off
                .checked_add(4)
                .ok_or_else(|| ModelError::Backend("KV tier meta size overflows".to_string()))?;
            let total_len = kv_host_len
                .checked_add(meta_len)
                .ok_or_else(|| ModelError::Backend("KV tier staging size overflows".to_string()))?;
            if upload_host.len() < total_len {
                upload_host
                    .try_reserve(total_len - upload_host.len())
                    .map_err(|_| {
                        ModelError::Backend(
                            "failed to allocate KV tier staging host buffer".to_string(),
                        )
                    })?;
                upload_host.resize(total_len, 0);
            }
            {
                let (kv_part, meta_part) = upload_host[..total_len].split_at_mut(kv_host_len);
                let (k_flat, v_flat) = kv_part.split_at_mut(max_rows_bytes);
                store.read_rows_into(
                    slot,
                    keys,
                    &mut k_flat[..staged_bytes_len],
                    &mut v_flat[..staged_bytes_len],
                    env.dtype,
                )?;
                if max_rows > staged_rows {
                    k_flat[staged_bytes_len..max_rows_bytes].fill(0);
                    v_flat[staged_bytes_len..max_rows_bytes].fill(0);
                }
                {
                    let (chunks, _) = meta_part[..selected_stage_len].as_chunks_mut::<4>();
                    for (dst, &value) in chunks.iter_mut().zip(remapped.iter()) {
                        dst.copy_from_slice(&value.to_ne_bytes());
                    }
                }
                {
                    let (chunks, _) = meta_part[block_table_off..block_table_off + block_table_len]
                        .as_chunks_mut::<4>();
                    for (index, dst) in chunks.iter_mut().enumerate() {
                        let value = i32::try_from(index).map_err(|_| {
                            ModelError::Backend("KV tier staged row index exceeds i32".to_string())
                        })?;
                        dst.copy_from_slice(&value.to_ne_bytes());
                    }
                }
                let seq_len_u32 = u32::try_from(max_rows).map_err(|_| {
                    ModelError::Backend("KV tier staged seq_len exceeds u32".to_string())
                })?;
                let query_len_u32 = u32::try_from(sub_count).map_err(|_| {
                    ModelError::Backend("KV tier query sub-batch exceeds u32".to_string())
                })?;
                meta_part[seq_len_off..seq_len_off + 4].copy_from_slice(&seq_len_u32.to_ne_bytes());
                meta_part[query_len_off..query_len_off + 4]
                    .copy_from_slice(&query_len_u32.to_ne_bytes());
            }
            let max_rows_u64 = dim_u64(max_rows, "staged rows")?;
            let sub_count_u64 = dim_u64(sub_count, "sub_count")?;
            let kv_plane_bytes = dim_u64(max_rows_bytes, "staged kv bytes")?;
            let meta_base = dim_u64(kv_host_len, "staged kv bytes")?;
            let block_table_off_u64 = meta_base
                .checked_add(dim_u64(block_table_off, "block table offset")?)
                .ok_or_else(|| {
                    ModelError::Backend("KV tier metadata offset overflows u64".to_string())
                })?;
            let seq_len_off_u64 = meta_base
                .checked_add(dim_u64(seq_len_off, "seq len offset")?)
                .ok_or_else(|| {
                    ModelError::Backend("KV tier metadata offset overflows u64".to_string())
                })?;
            let query_len_off_u64 = meta_base
                .checked_add(dim_u64(query_len_off, "query len offset")?)
                .ok_or_else(|| {
                    ModelError::Backend("KV tier metadata offset overflows u64".to_string())
                })?;
            let offset_bytes =
                q_offset_bytes(flat_start, num_q_heads_u64, head_dim_u64, env.elem_size)?;
            {
                let stage = ensure_stage_buffers(
                    env.ctx,
                    row_bytes,
                    selected_width,
                    stage,
                    max_rows,
                    sub_count,
                )?;
                env.ctx
                    .copy_h2d(env.stream, &upload_host[..total_len], &stage.upload, 0)
                    .map_err(backend_error)?;
                let kv_shape = [max_rows_u64, 1, num_kv_heads_u64, head_dim_u64];
                let qsa_ops = env.qwen4_qsa.ok_or_else(|| {
                    ModelError::Backend("Qwen4 QSA backend extension is unavailable".to_string())
                })?;
                qsa_ops
                    .qsa_attention(
                        env.ctx,
                        env.stream,
                        &QsaAttentionArgs {
                            q: TensorView::dense_at(
                                &ws.q,
                                env.dtype,
                                &[sub_count_u64, num_q_heads_u64, head_dim_u64],
                                offset_bytes,
                            )
                            .map_err(backend_error)?,
                            k_cache: TensorView::dense_at(&stage.upload, env.dtype, &kv_shape, 0)
                                .map_err(backend_error)?,
                            v_cache: TensorView::dense_at(
                                &stage.upload,
                                env.dtype,
                                &kv_shape,
                                kv_plane_bytes,
                            )
                            .map_err(backend_error)?,
                            out: TensorView::dense_at(
                                &ws.attn_out,
                                env.dtype,
                                &[sub_count_u64, num_q_heads_u64, head_dim_u64],
                                offset_bytes,
                            )
                            .map_err(backend_error)?,
                            block_table: TensorView::dense_at(
                                &stage.upload,
                                KESTREL_DTYPE_INT32,
                                &[1, max_rows_u64],
                                block_table_off_u64,
                            )
                            .map_err(backend_error)?,
                            seq_lens: TensorView::dense_at(
                                &stage.upload,
                                KESTREL_DTYPE_UINT32,
                                &[1],
                                seq_len_off_u64,
                            )
                            .map_err(backend_error)?,
                            query_lens: TensorView::dense_at(
                                &stage.upload,
                                KESTREL_DTYPE_UINT32,
                                &[1],
                                query_len_off_u64,
                            )
                            .map_err(backend_error)?,
                            selected_indices: TensorView::dense_at(
                                &stage.upload,
                                KESTREL_DTYPE_INT32,
                                &[sub_count_u64, selected_width_u64],
                                meta_base,
                            )
                            .map_err(backend_error)?,
                            softmax_scale: crate::qwen4::helpers::attention_scale(head_dim)?,
                            num_q_heads: dim_u32(num_q_heads, "num_attention_heads")?,
                            num_kv_heads: dim_u32(num_kv_heads, "num_key_value_heads")?,
                            head_dim: dim_u32(head_dim, "head_dim")?,
                            block_size: 1,
                        },
                    )
                    .map_err(backend_error)?;
            }
            let staged_rows_u64 = u64::try_from(staged_rows).map_err(|_| {
                ModelError::Backend("KV tier staged row count exceeds u64".to_string())
            })?;
            *staged_tokens = staged_tokens.saturating_add(staged_rows_u64);
            *attention_calls = attention_calls.saturating_add(1);
        }
        if has_next {
            std::mem::swap(current_plan, next_plan);
        } else {
            has_current = false;
        }
    }
    Ok(())
}

fn q_offset_bytes(
    flat_start: usize,
    num_q_heads: u64,
    head_dim: u64,
    elem_size: u64,
) -> Result<u64, ModelError> {
    let start_u64 = u64::try_from(flat_start)
        .map_err(|_| ModelError::Backend("KV tier token offset exceeds u64".to_string()))?;
    let elems = device::checked_mul(start_u64, num_q_heads, "attention q offset")?;
    let elems = device::checked_mul(elems, head_dim, "attention q offset")?;
    device::checked_mul(elems, elem_size, "attention q byte offset")
}
