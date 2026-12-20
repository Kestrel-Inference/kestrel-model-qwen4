// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{Context, Stream};

use super::super::taps::Qwen4Taps;
use super::common::{gemm_buffer, gemm_view, rms_norm_buffers, rope_in_place, view_at, write_ring};
use super::{DFlash2Draft, ModelError, dflash_slot_error};

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn append_context_taps(
    draft: &mut DFlash2Draft,
    ctx: &Context,
    stream: &Stream,
    slot: usize,
    taps: &Qwen4Taps<'_>,
    row_offset: usize,
    rows: usize,
    start_position: usize,
) -> Result<(), ModelError> {
    if slot >= draft.active_slots {
        return Err(dflash_slot_error(slot, draft.active_slots));
    }
    let expected_start = draft.context_ends[slot];
    if start_position != expected_start {
        return Err(ModelError::InvalidInput(format!(
            "dflash2 slot {slot} context starts at {start_position}, expected {expected_start}"
        )));
    }
    if rows == 0 {
        return Ok(());
    }
    let config = draft.config.clone();
    let num_taps = config.num_taps();
    if taps.num_taps != num_taps {
        return Err(ModelError::InvalidInput(format!(
            "dflash2 expects {num_taps} target taps, got {}",
            taps.num_taps
        )));
    }
    if taps.dtype != draft.compute_dtype {
        return Err(ModelError::InvalidInput(format!(
            "dflash2 tap dtype {} does not match draft compute dtype {}",
            taps.dtype, draft.compute_dtype
        )));
    }
    if taps.hidden != config.hidden_size {
        return Err(ModelError::InvalidInput(format!(
            "dflash2 tap hidden {} does not match draft hidden {}",
            taps.hidden, config.hidden_size
        )));
    }
    if taps.rows != 0 && row_offset.saturating_add(rows) > taps.rows {
        return Err(ModelError::InvalidInput(format!(
            "dflash2 tap rows {row_offset}+{rows} exceed available rows {}",
            taps.rows
        )));
    }
    let end_position = start_position
        .checked_add(rows)
        .ok_or_else(|| ModelError::InvalidInput("dflash2 context end overflows".to_string()))?;
    if end_position > draft.max_context {
        return Err(ModelError::InvalidInput(format!(
            "dflash2 context end {end_position} exceeds max_context {}",
            draft.max_context
        )));
    }
    let dtype = draft.compute_dtype;
    let elem_size = draft.elem_size;
    let hidden = config.hidden_size;
    let num_kv_heads = config.num_key_value_heads;
    let head_dim = config.head_dim;
    let num_q_heads = config.num_attention_heads;
    let kv_dim = config.kv_dim();
    let eps = config.rms_norm_eps;
    let ring_size = draft.ring_size;
    let ring_offset = draft.ring_offset(slot)?;
    let chunk_capacity = draft.workspace.chunk_capacity;
    let taps_rows = taps.rows;

    let mut processed = 0usize;
    while processed < rows {
        let count = (rows - processed).min(chunk_capacity);
        let chunk_start = start_position + processed;
        draft
            .workspace
            .upload_context_metadata(ctx, stream, chunk_start, count, ring_size)?;
        let count_u64 = count as u64;
        let hidden_u64 = hidden as u64;
        let row_bytes = hidden as u64 * elem_size;
        for (tap_index, fc_tap) in draft.weights.fc_taps.iter().enumerate() {
            let row_index = tap_index
                .checked_mul(taps_rows)
                .and_then(|value| value.checked_add(row_offset + processed))
                .ok_or_else(|| ModelError::Backend("dflash2 tap offset overflows".to_string()))?;
            let byte_offset = (row_index as u64)
                .checked_mul(row_bytes)
                .ok_or_else(|| ModelError::Backend("dflash2 tap bytes overflow".to_string()))?;
            let input = view_at(taps.buffer, dtype, &[count_u64, hidden_u64], byte_offset)?;
            gemm_view(
                ctx,
                stream,
                dtype,
                input,
                fc_tap,
                &draft.workspace.ctx_proj,
                count_u64,
                hidden_u64,
                hidden_u64,
                if tap_index == 0 { 0.0 } else { 1.0 },
            )?;
        }
        rms_norm_buffers(
            ctx,
            stream,
            dtype,
            &draft.workspace.ctx_proj,
            &draft.weights.hidden_norm,
            &draft.workspace.ctx_norm,
            count_u64,
            hidden_u64,
            eps,
        )?;
        let workspace = &draft.workspace;
        for (layer_index, layer) in draft.weights.layers.iter().enumerate() {
            let ring = &draft.rings[layer_index];
            gemm_buffer(
                ctx,
                stream,
                dtype,
                &workspace.ctx_norm,
                &layer.attention.k_proj,
                &workspace.ctx_k_raw,
                count_u64,
                hidden_u64,
                kv_dim as u64,
                0.0,
            )?;
            rms_norm_buffers(
                ctx,
                stream,
                dtype,
                &workspace.ctx_k_raw,
                &layer.attention.k_norm,
                &workspace.ctx_k,
                count_u64 * num_kv_heads as u64,
                head_dim as u64,
                eps,
            )?;
            gemm_buffer(
                ctx,
                stream,
                dtype,
                &workspace.ctx_norm,
                &layer.attention.v_proj,
                &workspace.ctx_v,
                count_u64,
                hidden_u64,
                kv_dim as u64,
                0.0,
            )?;
            rope_in_place(
                ctx,
                stream,
                dtype,
                &workspace.ctx_dummy_q,
                Some(&workspace.ctx_k),
                workspace.positions_view(count_u64)?,
                &workspace.rope_cache,
                draft.rope_max_positions,
                count_u64,
                num_q_heads as u64,
                num_kv_heads as u64,
                head_dim as u64,
            )?;
            write_ring(
                ctx,
                stream,
                dtype,
                ring,
                ring_offset,
                &workspace.ctx_k,
                &workspace.ctx_v,
                workspace.slot_mapping_view(count_u64)?,
                count_u64,
                ring_size as u64,
                num_kv_heads as u64,
                head_dim as u64,
            )?;
        }
        processed += count;
    }
    draft.context_ends[slot] = end_position;
    Ok(())
}
