// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{AddArgs, Context, PreparedWeight, SiluAndMulArgs, Stream, TopkArgs};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_dflash2::DraftBlockProposal;
use kestrel_model_dflash2_ext::{Dflash2AttentionArgs, Dflash2ConvArgs, Dflash2SelectorArgs};

use super::common::{
    embedding_lookup, gemm_buffer, gemm_view, rms_norm_buffers, rope_in_place, view, view_at,
    write_ring,
};
use super::{DFlash2Draft, ModelError, dflash_slot_error};
use crate::device;
use crate::error::backend_error;

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn propose_block(
    draft: &mut DFlash2Draft,
    ctx: &Context,
    stream: &Stream,
    slot: usize,
    anchor_token_id: u32,
    anchor_position: usize,
    target_embed: &PreparedWeight,
    target_lm_head: &PreparedWeight,
    temperature: f32,
    uniforms: Option<&[f32]>,
) -> Result<DraftBlockProposal, ModelError> {
    let dflash2_ops = draft.dflash2_ops;
    if slot >= draft.active_slots {
        return Err(dflash_slot_error(slot, draft.active_slots));
    }
    let config = draft.config.clone();
    let rows_total = config.block_size;
    let proposal_rows = rows_total - 1;
    let context_end = draft.context_ends[slot];
    if anchor_position != context_end {
        return Err(ModelError::InvalidInput(format!(
            "dflash2 anchor position {anchor_position} does not match slot {slot} context length {context_end}"
        )));
    }
    let rope_needed = anchor_position
        .checked_add(rows_total)
        .ok_or_else(|| ModelError::InvalidInput("dflash2 block positions overflow".to_string()))?;
    if rope_needed > draft.rope_max_positions {
        return Err(ModelError::InvalidInput(format!(
            "dflash2 block positions exceed rope capacity {}",
            draft.rope_max_positions
        )));
    }
    if anchor_token_id as usize >= config.vocab_size {
        return Err(ModelError::InvalidInput(format!(
            "dflash2 anchor token id {anchor_token_id} is outside vocab_size {}",
            config.vocab_size
        )));
    }
    if !temperature.is_finite() {
        return Err(ModelError::InvalidInput(
            "dflash2 selector temperature must be finite".to_string(),
        ));
    }
    if (config.output_multiplier - 1.0).abs() > f32::EPSILON {
        return Err(ModelError::Unsupported(format!(
            "dflash2 output_multiplier {} is not supported; expected 1.0",
            config.output_multiplier
        )));
    }
    let uniform_values = if temperature > 0.0 {
        let values = uniforms.ok_or_else(|| {
            ModelError::InvalidInput("dflash2 sampled proposals require uniforms".to_string())
        })?;
        if values.len() != proposal_rows {
            return Err(ModelError::InvalidInput(format!(
                "dflash2 uniforms length {} must equal {proposal_rows}",
                values.len()
            )));
        }
        for (index, &value) in values.iter().enumerate() {
            if !value.is_finite() || !(0.0..1.0).contains(&value) {
                return Err(ModelError::InvalidInput(format!(
                    "dflash2 uniform[{index}]={value} must be in [0, 1)"
                )));
            }
        }
        Some(values)
    } else {
        None
    };

    let dtype = draft.compute_dtype;
    let elem_size = draft.elem_size;
    let hidden = config.hidden_size;
    let num_heads = config.num_attention_heads;
    let num_kv_heads = config.num_key_value_heads;
    let head_dim = config.head_dim;
    let num_groups = config.num_conv_groups();
    let group_size = config.conv_group_size;
    let kernel = config.conv_kernel_size;
    let conv_width = 2 * kernel * num_groups;
    let eps = config.rms_norm_eps;
    let ring_size = draft.ring_size;
    let ring_offset = draft.ring_offset(slot)?;
    let b = rows_total as u64;
    let h = hidden as u64;
    let q_dim = config.q_dim() as u64;
    let kv_dim = config.kv_dim() as u64;

    let mask = u32::try_from(config.mask_token_id)
        .map_err(|_| ModelError::Config("dflash2 mask_token_id invalid".to_string()))?;
    draft.workspace.upload_block_metadata(
        ctx,
        stream,
        anchor_token_id,
        mask,
        anchor_position,
        rows_total,
        ring_size,
        uniform_values,
    )?;

    {
        let ws = &draft.workspace;
        embedding_lookup(
            ctx,
            stream,
            dtype,
            target_embed,
            ws.token_ids_view(b)?,
            &ws.hidden_a,
            b,
            h,
        )?;
    }

    for (layer_index, layer) in draft.weights.layers.iter().enumerate() {
        let ws = &draft.workspace;
        rms_norm_buffers(
            ctx,
            stream,
            dtype,
            &ws.hidden_a,
            &layer.input_layernorm,
            &ws.norm,
            b,
            h,
            eps,
        )?;
        gemm_buffer(
            ctx,
            stream,
            dtype,
            &ws.norm,
            &layer.attention_conv.kernel_projection,
            &ws.delta,
            b,
            h,
            conv_width as u64,
            0.0,
        )?;
        dflash2_ops
            .dflash2_conv(
                ctx,
                stream,
                &Dflash2ConvArgs {
                    input: view(&ws.norm, dtype, &[b, h])?,
                    delta: view(&ws.delta, dtype, &[b, conv_width as u64])?,
                    base_kernel: view(
                        &layer.attention_conv.base_kernel,
                        dtype,
                        &[2, kernel as u64, h],
                    )?,
                    out: view(&ws.conv_in, dtype, &[b, h])?,
                    hidden_size: device::to_u32(h, "hidden_size")?,
                    group_size: device::to_u32(group_size as u64, "group_size")?,
                    kernel_size: device::to_u32(kernel as u64, "kernel_size")?,
                    block_size: device::to_u32(b, "block_size")?,
                    side: 0,
                },
            )
            .map_err(backend_error)?;
        gemm_buffer(
            ctx,
            stream,
            dtype,
            &ws.conv_in,
            &layer.attention.q_proj,
            &ws.q_raw,
            b,
            h,
            q_dim,
            0.0,
        )?;
        rms_norm_buffers(
            ctx,
            stream,
            dtype,
            &ws.q_raw,
            &layer.attention.q_norm,
            &ws.q,
            b * num_heads as u64,
            head_dim as u64,
            eps,
        )?;
        gemm_buffer(
            ctx,
            stream,
            dtype,
            &ws.conv_in,
            &layer.attention.k_proj,
            &ws.k_raw,
            b,
            h,
            kv_dim,
            0.0,
        )?;
        rms_norm_buffers(
            ctx,
            stream,
            dtype,
            &ws.k_raw,
            &layer.attention.k_norm,
            &ws.k,
            b * num_kv_heads as u64,
            head_dim as u64,
            eps,
        )?;
        gemm_buffer(
            ctx,
            stream,
            dtype,
            &ws.conv_in,
            &layer.attention.v_proj,
            &ws.v,
            b,
            h,
            kv_dim,
            0.0,
        )?;
        rope_in_place(
            ctx,
            stream,
            dtype,
            &ws.q,
            Some(&ws.k),
            ws.positions_view(b)?,
            &ws.rope_cache,
            draft.rope_max_positions,
            b,
            num_heads as u64,
            num_kv_heads as u64,
            head_dim as u64,
        )?;
        let ring = &draft.rings[layer_index];
        write_ring(
            ctx,
            stream,
            dtype,
            ring,
            ring_offset,
            &ws.k,
            &ws.v,
            ws.slot_mapping_view(b)?,
            b,
            ring_size as u64,
            num_kv_heads as u64,
            head_dim as u64,
        )?;
        let softmax_scale = (1.0 / (head_dim as f64).sqrt()) as f32;
        dflash2_ops
            .dflash2_attention(
                ctx,
                stream,
                &Dflash2AttentionArgs {
                    q: view(&ws.q, dtype, &[b, num_heads as u64, head_dim as u64])?,
                    k_cache: view_at(
                        &ring.k,
                        dtype,
                        &[ring_size as u64, num_kv_heads as u64, head_dim as u64],
                        ring_offset,
                    )?,
                    v_cache: view_at(
                        &ring.v,
                        dtype,
                        &[ring_size as u64, num_kv_heads as u64, head_dim as u64],
                        ring_offset,
                    )?,
                    out: view(&ws.attn_out, dtype, &[b, num_heads as u64, head_dim as u64])?,
                    positions: ws.positions_view(b)?,
                    softmax_scale,
                    window_left: device::to_u32((config.sliding_window - 1) as u64, "window_left")?,
                    ring_size: device::to_u32(ring_size as u64, "ring_size")?,
                    num_q_heads: device::to_u32(num_heads as u64, "num_q_heads")?,
                    num_kv_heads: device::to_u32(num_kv_heads as u64, "num_kv_heads")?,
                    head_dim: device::to_u32(head_dim as u64, "head_dim")?,
                    block_size: device::to_u32(b, "block_size")?,
                },
            )
            .map_err(backend_error)?;
        gemm_buffer(
            ctx,
            stream,
            dtype,
            &ws.attn_out,
            &layer.attention.o_proj,
            &ws.linear_out,
            b,
            q_dim,
            h,
            0.0,
        )?;
        dflash2_ops
            .dflash2_conv(
                ctx,
                stream,
                &Dflash2ConvArgs {
                    input: view(&ws.linear_out, dtype, &[b, h])?,
                    delta: view(&ws.delta, dtype, &[b, conv_width as u64])?,
                    base_kernel: view(
                        &layer.attention_conv.base_kernel,
                        dtype,
                        &[2, kernel as u64, h],
                    )?,
                    out: view(&ws.conv_finish, dtype, &[b, h])?,
                    hidden_size: device::to_u32(h, "hidden_size")?,
                    group_size: device::to_u32(group_size as u64, "group_size")?,
                    kernel_size: device::to_u32(kernel as u64, "kernel_size")?,
                    block_size: device::to_u32(b, "block_size")?,
                    side: 1,
                },
            )
            .map_err(backend_error)?;
        ctx.add(
            stream,
            &AddArgs {
                a: view(&ws.hidden_a, dtype, &[b, h])?,
                b: view(&ws.conv_finish, dtype, &[b, h])?,
                out: view(&ws.hidden_b, dtype, &[b, h])?,
            },
        )
        .map_err(backend_error)?;

        rms_norm_buffers(
            ctx,
            stream,
            dtype,
            &ws.hidden_b,
            &layer.post_attention_layernorm,
            &ws.norm,
            b,
            h,
            eps,
        )?;
        gemm_buffer(
            ctx,
            stream,
            dtype,
            &ws.norm,
            &layer.mlp_conv.kernel_projection,
            &ws.delta,
            b,
            h,
            conv_width as u64,
            0.0,
        )?;
        dflash2_ops
            .dflash2_conv(
                ctx,
                stream,
                &Dflash2ConvArgs {
                    input: view(&ws.norm, dtype, &[b, h])?,
                    delta: view(&ws.delta, dtype, &[b, conv_width as u64])?,
                    base_kernel: view(&layer.mlp_conv.base_kernel, dtype, &[2, kernel as u64, h])?,
                    out: view(&ws.conv_in, dtype, &[b, h])?,
                    hidden_size: device::to_u32(h, "hidden_size")?,
                    group_size: device::to_u32(group_size as u64, "group_size")?,
                    kernel_size: device::to_u32(kernel as u64, "kernel_size")?,
                    block_size: device::to_u32(b, "block_size")?,
                    side: 0,
                },
            )
            .map_err(backend_error)?;
        gemm_buffer(
            ctx,
            stream,
            dtype,
            &ws.conv_in,
            &layer.mlp.gate_up,
            &ws.gate_up,
            b,
            h,
            2 * config.intermediate_size as u64,
            0.0,
        )?;
        ctx.silu_and_mul(
            stream,
            &SiluAndMulArgs {
                input: view(
                    &ws.gate_up,
                    dtype,
                    &[b, 2 * config.intermediate_size as u64],
                )?,
                out: view(&ws.mlp_hidden, dtype, &[b, config.intermediate_size as u64])?,
            },
        )
        .map_err(backend_error)?;
        gemm_buffer(
            ctx,
            stream,
            dtype,
            &ws.mlp_hidden,
            &layer.mlp.down_proj,
            &ws.linear_out,
            b,
            config.intermediate_size as u64,
            h,
            0.0,
        )?;
        dflash2_ops
            .dflash2_conv(
                ctx,
                stream,
                &Dflash2ConvArgs {
                    input: view(&ws.linear_out, dtype, &[b, h])?,
                    delta: view(&ws.delta, dtype, &[b, conv_width as u64])?,
                    base_kernel: view(&layer.mlp_conv.base_kernel, dtype, &[2, kernel as u64, h])?,
                    out: view(&ws.conv_finish, dtype, &[b, h])?,
                    hidden_size: device::to_u32(h, "hidden_size")?,
                    group_size: device::to_u32(group_size as u64, "group_size")?,
                    kernel_size: device::to_u32(kernel as u64, "kernel_size")?,
                    block_size: device::to_u32(b, "block_size")?,
                    side: 1,
                },
            )
            .map_err(backend_error)?;
        ctx.add(
            stream,
            &AddArgs {
                a: view(&ws.hidden_b, dtype, &[b, h])?,
                b: view(&ws.conv_finish, dtype, &[b, h])?,
                out: view(&ws.hidden_a, dtype, &[b, h])?,
            },
        )
        .map_err(backend_error)?;
    }

    let ws = &draft.workspace;
    rms_norm_buffers(
        ctx,
        stream,
        dtype,
        &ws.hidden_a,
        &draft.weights.norm,
        &ws.final_hidden,
        b,
        h,
        eps,
    )?;
    let proposal_rows_u64 = proposal_rows as u64;
    let row_bytes = h * elem_size;
    let input_view = view_at(&ws.final_hidden, dtype, &[proposal_rows_u64, h], row_bytes)?;
    gemm_view(
        ctx,
        stream,
        dtype,
        input_view,
        target_lm_head,
        &ws.logits,
        proposal_rows_u64,
        h,
        config.vocab_size as u64,
        0.0,
    )?;
    ctx.topk(
        stream,
        &TopkArgs {
            logits: view(
                &ws.logits,
                dtype,
                &[proposal_rows_u64, config.vocab_size as u64],
            )?,
            out_indices: ws.candidate_ids_view(proposal_rows_u64, config.selector_top_k as u64)?,
            out_values: Some(view(
                &ws.topk_logits,
                KESTREL_DTYPE_F32,
                &[proposal_rows_u64, config.selector_top_k as u64],
            )?),
            rows: device::to_u32(proposal_rows_u64, "rows")?,
            vocab: device::to_u32(config.vocab_size as u64, "vocab")?,
            k: device::to_u32(config.selector_top_k as u64, "k")?,
        },
    )
    .map_err(backend_error)?;
    let selector_input = view_at(&ws.final_hidden, dtype, &[proposal_rows_u64, h], row_bytes)?;
    gemm_view(
        ctx,
        stream,
        dtype,
        selector_input,
        &draft.weights.selector_hidden_projection,
        &ws.hidden_proj,
        proposal_rows_u64,
        h,
        config.selector_rank as u64,
        0.0,
    )?;
    let uniforms_view = match uniform_values {
        Some(values) => Some(ws.uniforms_view(values.len() as u64)?),
        None => None,
    };
    let top_k_u64 = config.selector_top_k as u64;
    let selector_q = ws.selector_q_view(proposal_rows_u64, top_k_u64)?;
    dflash2_ops
        .dflash2_selector(
            ctx,
            stream,
            &Dflash2SelectorArgs {
                hidden_proj: view(
                    &ws.hidden_proj,
                    dtype,
                    &[proposal_rows_u64, config.selector_rank as u64],
                )?,
                candidate_ids: ws.candidate_ids_view(proposal_rows_u64, top_k_u64)?,
                unary_logits: view(
                    &ws.topk_logits,
                    KESTREL_DTYPE_F32,
                    &[proposal_rows_u64, top_k_u64],
                )?,
                predecessor_codebook: &draft.weights.predecessor_codebook,
                successor_codebook: &draft.weights.successor_codebook,
                out_proposals: ws.proposals_view(proposal_rows_u64)?,
                out_q: Some(selector_q),
                uniforms: uniforms_view,
                anchor_id: anchor_token_id,
                temperature,
                rows: device::to_u32(proposal_rows_u64, "rows")?,
                topk: device::to_u32(top_k_u64, "topk")?,
                rank: device::to_u32(config.selector_rank as u64, "rank")?,
                vocab: device::to_u32(config.vocab_size as u64, "vocab")?,
            },
        )
        .map_err(backend_error)?;
    let layout = ws.selector_layout;
    let host_len = usize::try_from(layout.total_bytes)
        .map_err(|_| ModelError::Backend("dflash2 selector output exceeds usize".to_string()))?;
    let mut bytes = vec![0_u8; host_len];
    ctx.copy_d2h(stream, &ws.selector_out, 0, &mut bytes)
        .map_err(backend_error)?;
    let q_elements = proposal_rows
        .checked_mul(config.selector_top_k)
        .ok_or_else(|| {
            ModelError::Backend("dflash2 selector q element count overflows usize".to_string())
        })?;
    let proposals = read_selector_u32(&bytes, layout.proposals_offset, proposal_rows, "proposals")?;
    let candidate_ids = read_selector_u32(
        &bytes,
        layout.candidate_ids_offset,
        q_elements,
        "candidate ids",
    )?;
    let q_probs = read_selector_f32(&bytes, layout.q_offset, q_elements, "q probs")?;
    Ok(DraftBlockProposal {
        proposals,
        candidate_ids,
        q_probs,
        top_k: config.selector_top_k,
    })
}

fn selector_host_slice<'a>(
    bytes: &'a [u8],
    offset: u64,
    count: usize,
    what: &str,
) -> Result<&'a [[u8; 4]], ModelError> {
    let start = usize::try_from(offset).map_err(|_| {
        ModelError::Backend(format!("dflash2 selector {what} offset exceeds usize"))
    })?;
    let len = count
        .checked_mul(4)
        .ok_or_else(|| ModelError::Backend(format!("dflash2 selector {what} length overflows")))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| ModelError::Backend(format!("dflash2 selector {what} range overflows")))?;
    let slice = bytes.get(start..end).ok_or_else(|| {
        ModelError::Backend(format!(
            "dflash2 selector {what} host range is out of bounds"
        ))
    })?;
    let (chunks, remainder) = slice.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(ModelError::Backend(format!(
            "dflash2 selector {what} is not 4-byte aligned"
        )));
    }
    Ok(chunks)
}

fn read_selector_u32(
    bytes: &[u8],
    offset: u64,
    count: usize,
    what: &str,
) -> Result<Vec<u32>, ModelError> {
    let chunks = selector_host_slice(bytes, offset, count, what)?;
    Ok(chunks
        .iter()
        .map(|&word| u32::from_ne_bytes(word))
        .collect())
}

fn read_selector_f32(
    bytes: &[u8],
    offset: u64,
    count: usize,
    what: &str,
) -> Result<Vec<f32>, ModelError> {
    let chunks = selector_host_slice(bytes, offset, count, what)?;
    Ok(chunks
        .iter()
        .map(|&word| f32::from_ne_bytes(word))
        .collect())
}
