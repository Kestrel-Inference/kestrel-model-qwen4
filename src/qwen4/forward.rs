// SPDX-License-Identifier: Apache-2.0

//! Host-driven forward execution for the Qwen4-MoE text model.

use kestrel_backend::{Buffer, Context, Stream};
use kestrel_backend_abi::KESTREL_DTYPE_INT32;
use kestrel_model_qwen4_ext::HyperConnectionPostArgs;
use kestrel_vision_ext::{ScatterEmbedArgs, VisionOps};

use super::forward_ops::{
    apply_final_mixer, run_attention, run_hc_post, run_hc_pre, run_linear, run_moe, run_ple,
};
use super::forward_ple::prepare_ple_inputs;
use super::forward_support::reset_state_slot_impl;
use super::helpers::{ValidatedForward, validate_forward_input};
use super::kv_tier::KvTierRuntime;
use super::model::{
    PendingForward, Qwen4ForwardExtras, Qwen4ForwardInput, Qwen4ForwardOutput, Qwen4LastLogits,
    Qwen4Model,
};
use super::offload::OffloadRuntime;
use super::taps::capture_layer_tap;
use super::workspace::{Workspace, ensure_workspace, pack_forward_metadata};
use crate::ModelError;
use crate::device;
use crate::error::backend_error;

pub(super) use super::forward_support::{ForwardEnv, dense_view, dim_u32, dim_u64};

pub(super) fn forward(
    model: &mut Qwen4Model,
    ctx: &Context,
    stream: &Stream,
    input: &Qwen4ForwardInput<'_>,
) -> Result<Qwen4ForwardOutput, ModelError> {
    let extras = Qwen4ForwardExtras::default();
    forward_with_extras(model, ctx, stream, input, &extras)
}

pub(super) fn forward_with_extras(
    model: &mut Qwen4Model,
    ctx: &Context,
    stream: &Stream,
    input: &Qwen4ForwardInput<'_>,
    extras: &Qwen4ForwardExtras<'_>,
) -> Result<Qwen4ForwardOutput, ModelError> {
    prepare_forward_step_impl(model, ctx, stream, input, extras)?;
    compute_forward_hidden_impl(model, ctx, stream, input, extras)?;
    finish_forward_step_impl(model)?;
    let tokens = device::to_u64(input.token_ids.len(), "token count")?;
    let vocab = device::to_u64(model.config.vocab_size, "vocab_size")?;
    let logits = device::alloc_shape(ctx, &[tokens, vocab], model.elem_size)?;
    {
        let workspace = model
            .workspace
            .as_ref()
            .ok_or_else(|| ModelError::Backend("Qwen4 workspace was not allocated".to_string()))?;
        run_lm_head(model, ctx, stream, &workspace.hidden_final, tokens, &logits)?;
    }
    Ok(Qwen4ForwardOutput {
        logits,
        logits_dtype: model.compute_dtype,
        rows: input.token_ids.len(),
        vocab_size: model.config.vocab_size,
    })
}

pub(super) fn forward_last_logits(
    model: &mut Qwen4Model,
    ctx: &Context,
    stream: &Stream,
    input: &Qwen4ForwardInput<'_>,
) -> Result<Qwen4LastLogits, ModelError> {
    let extras = Qwen4ForwardExtras::default();
    forward_last_logits_with_extras(model, ctx, stream, input, &extras)
}

pub(super) fn forward_last_logits_with_extras(
    model: &mut Qwen4Model,
    ctx: &Context,
    stream: &Stream,
    input: &Qwen4ForwardInput<'_>,
    extras: &Qwen4ForwardExtras<'_>,
) -> Result<Qwen4LastLogits, ModelError> {
    prepare_forward_step_impl(model, ctx, stream, input, extras)?;
    compute_forward_hidden_impl(model, ctx, stream, input, extras)?;
    finish_forward_step_impl(model)?;
    compute_last_logits_rows(model, ctx, stream, input)
}

fn compute_forward_last_logits_impl(
    model: &mut Qwen4Model,
    ctx: &Context,
    stream: &Stream,
    input: &Qwen4ForwardInput<'_>,
    extras: &Qwen4ForwardExtras<'_>,
) -> Result<Qwen4LastLogits, ModelError> {
    compute_forward_hidden_impl(model, ctx, stream, input, extras)?;
    compute_last_logits_rows(model, ctx, stream, input)
}

fn compute_last_logits_rows(
    model: &Qwen4Model,
    ctx: &Context,
    stream: &Stream,
    input: &Qwen4ForwardInput<'_>,
) -> Result<Qwen4LastLogits, ModelError> {
    let tokens = input.token_ids.len();
    let num_seqs = input.seq_lens.len();
    let hidden = device::to_u64(model.config.hidden_size, "hidden_size")?;
    let row_bytes = hidden
        .checked_mul(model.elem_size)
        .ok_or_else(|| ModelError::Backend("hidden row bytes overflow".to_string()))?;
    let workspace = model
        .workspace
        .as_ref()
        .ok_or_else(|| ModelError::Backend("Qwen4 workspace was not allocated".to_string()))?;
    if tokens == num_seqs {
        run_lm_head(
            model,
            ctx,
            stream,
            &workspace.hidden_final,
            device::to_u64(num_seqs, "num_seqs")?,
            &workspace.logits,
        )?;
    } else {
        let mut offset = 0_usize;
        for (seq, &query_len) in input.query_lens.iter().enumerate() {
            let len = usize::try_from(query_len)
                .map_err(|_| ModelError::InvalidInput("query_len exceeds usize".to_string()))?;
            let end = offset
                .checked_add(len)
                .ok_or_else(|| ModelError::InvalidInput("token offset overflows".to_string()))?;
            let last_row = end
                .checked_sub(1)
                .ok_or_else(|| ModelError::InvalidInput("zero query length".to_string()))?;
            let src_offset = u64::try_from(last_row)
                .ok()
                .and_then(|row| row.checked_mul(row_bytes))
                .ok_or_else(|| ModelError::Backend("last hidden offset overflows".to_string()))?;
            let dst_offset = u64::try_from(seq)
                .ok()
                .and_then(|row| row.checked_mul(row_bytes))
                .ok_or_else(|| {
                    ModelError::Backend("compacted hidden offset overflows".to_string())
                })?;
            ctx.copy_d2d(
                stream,
                &workspace.last_hidden,
                dst_offset,
                &workspace.hidden_final,
                src_offset,
                row_bytes,
            )
            .map_err(backend_error)?;
            offset = end;
        }
        if offset != tokens {
            return Err(ModelError::InvalidInput(
                "query_lens do not cover token_ids".to_string(),
            ));
        }
        run_lm_head(
            model,
            ctx,
            stream,
            &workspace.last_hidden,
            device::to_u64(num_seqs, "num_seqs")?,
            &workspace.logits,
        )?;
    }
    Ok(Qwen4LastLogits {
        logits_dtype: model.compute_dtype,
        rows: num_seqs,
        vocab_size: model.config.vocab_size,
    })
}

fn validate_extras(
    model: &Qwen4Model,
    ctx: &Context,
    extras: &Qwen4ForwardExtras<'_>,
    validated: &ValidatedForward,
) -> Result<bool, ModelError> {
    let mut mrope_active = false;
    if let Some(mrope) = extras.mrope.as_ref() {
        if mrope.coords.len() != validated.tokens {
            return Err(ModelError::InvalidInput(format!(
                "mrope coords length {} does not match token count {}",
                mrope.coords.len(),
                validated.tokens
            )));
        }
        let max_context = model.max_context as u64;
        for (index, coord) in mrope.coords.iter().enumerate() {
            for &value in coord {
                if value < 0 || u64::try_from(value).unwrap_or(u64::MAX) >= max_context {
                    return Err(ModelError::InvalidInput(format!(
                        "mrope coord {coord:?} at token {index} is outside [0, {max_context})"
                    )));
                }
            }
        }
        super::mrope::validate_mrope_section(model.config.rotary_dim, model.config.mrope_section)?;
        mrope_active = true;
    }
    if !extras.media.is_empty() {
        let vision = model.vision.as_ref().ok_or_else(|| {
            ModelError::Unsupported(
                "vision media requested but this checkpoint has no vision tower weights"
                    .to_string(),
            )
        })?;
        let _ = vision.require_ops()?;
        if vision.text_hidden_size() != model.config.hidden_size {
            return Err(ModelError::Weights(format!(
                "vision text hidden size {} does not match text hidden_size {}",
                vision.text_hidden_size(),
                model.config.hidden_size
            )));
        }
        let hidden_bytes = device::to_u64(model.config.hidden_size, "hidden_size")?
            .checked_mul(model.elem_size)
            .ok_or_else(|| ModelError::Backend("vision hidden row bytes overflow".to_string()))?;
        for (index, scatter) in extras.media.iter().enumerate() {
            if scatter.rows == 0 {
                return Err(ModelError::InvalidInput(format!(
                    "vision media scatter {index} has zero rows"
                )));
            }
            if !scatter.source.belongs_to_context(ctx) {
                return Err(ModelError::InvalidInput(format!(
                    "vision media scatter {index} source belongs to another context"
                )));
            }
            if !scatter.positions.belongs_to_context(ctx) {
                return Err(ModelError::InvalidInput(format!(
                    "vision media scatter {index} positions belong to another context"
                )));
            }
            let needed = device::to_u64(scatter.rows, "vision media rows")?
                .checked_mul(hidden_bytes)
                .ok_or_else(|| {
                    ModelError::Backend("vision media source size overflows".to_string())
                })?;
            if scatter.source.len() < needed {
                return Err(ModelError::InvalidInput(format!(
                    "vision media scatter {index} source has {} bytes, expected at least {needed}",
                    scatter.source.len()
                )));
            }
            let positions_needed = device::to_u64(scatter.rows, "vision media rows")?
                .checked_mul(4)
                .ok_or_else(|| {
                    ModelError::Backend("vision media positions size overflows".to_string())
                })?;
            if scatter.positions.len() < positions_needed {
                return Err(ModelError::InvalidInput(format!(
                    "vision media scatter {index} positions have {} bytes, expected at least {positions_needed}",
                    scatter.positions.len()
                )));
            }
        }
    }
    Ok(mrope_active)
}

fn prepare_forward_step_impl(
    model: &mut Qwen4Model,
    ctx: &Context,
    stream: &Stream,
    input: &Qwen4ForwardInput<'_>,
    extras: &Qwen4ForwardExtras<'_>,
) -> Result<(), ModelError> {
    model.pending_forward = None;
    let validated = validate_forward_input(
        input,
        model.max_context,
        model.block_size,
        model.num_kv_blocks,
        model.active_state_slots,
        model.config.vocab_size,
    )?;
    let mrope_active = validate_extras(model, ctx, extras, &validated)?;
    let (rows_by_layer, pending_histories) = prepare_ple_inputs(model, input, &validated)?;
    let ple_layers = model
        .weights
        .layers
        .iter()
        .filter(|layer| layer.ple.is_some())
        .count();
    let old_metadata = model
        .workspace
        .as_ref()
        .map(|ws| ws.metadata.raw_handle() as usize);
    {
        let Qwen4Model {
            workspace: workspace_slot,
            weights,
            config,
            elem_size,
            max_context,
            block_size,
            active_state_slots,
            compute_dtype,
            tap_capture,
            workspace_generation,
            pending_forward,
            ..
        } = model;
        let workspace = ensure_workspace(
            workspace_slot,
            ctx,
            stream,
            config,
            *elem_size,
            validated.tokens,
            validated.num_seqs,
            input.max_blocks_per_seq,
            *max_context,
            *block_size,
            *active_state_slots,
            *compute_dtype,
            ple_layers,
            tap_capture.as_ref(),
        )?;
        copy_metadata(workspace, ctx, stream, input)?;
        workspace.upload_ple_embeddings(
            weights,
            config,
            *compute_dtype,
            *elem_size,
            ctx,
            stream,
            validated.tokens,
            &rows_by_layer,
        )?;
        if mrope_active {
            let coords = extras
                .mrope
                .as_ref()
                .ok_or_else(|| ModelError::Backend("mrope extras missing".to_string()))?
                .coords;
            workspace.upload_mrope(ctx, stream, config, coords)?;
        }
        if let Some(taps) = workspace.taps.as_mut() {
            taps.rows = 0;
        }
        let new_metadata = workspace.metadata.raw_handle() as usize;
        if old_metadata != Some(new_metadata) {
            *workspace_generation = workspace_generation.wrapping_add(1);
        }
        *pending_forward = Some(PendingForward {
            validated,
            pending_histories,
            mrope_active,
        });
    }
    Ok(())
}

fn compute_forward_hidden_impl(
    model: &mut Qwen4Model,
    ctx: &Context,
    stream: &Stream,
    input: &Qwen4ForwardInput<'_>,
    extras: &Qwen4ForwardExtras<'_>,
) -> Result<(), ModelError> {
    let pending = model
        .pending_forward
        .as_ref()
        .ok_or_else(|| ModelError::Backend("forward step was not prepared".to_string()))?;
    let validated = pending.validated;
    let mrope_active = pending.mrope_active;
    let compute_dtype = model.compute_dtype;
    let elem_size = model.elem_size;
    let max_context = model.max_context;
    let block_size = model.block_size;
    let num_kv_blocks = model.num_kv_blocks;
    let qwen4_ops = model.qwen4_ops;
    let qwen4_qsa = model.qwen4_qsa;
    let vision_ops: Option<VisionOps> = model.vision.as_ref().and_then(|vision| vision.ops);
    let state_slots = device::to_u64(model.total_state_slots(), "state_slots")?;
    let max_blocks_per_seq = device::to_u64(input.max_blocks_per_seq, "max_blocks_per_seq")?;
    if let (Some(experts), Some(tier)) = (&mut model.offload, &mut model.kv_tier) {
        experts.rebalance(ctx, stream, tier, validated.tokens)?;
    }
    let token_count = device::to_u64(validated.tokens, "token count")?;
    let num_seqs = device::to_u64(validated.num_seqs, "num_seqs")?;
    let Qwen4Model {
        workspace,
        weights,
        config,
        offload,
        kv_tier,
        ..
    } = model;
    let workspace = workspace
        .as_ref()
        .ok_or_else(|| ModelError::Backend("Qwen4 workspace was not allocated".to_string()))?;
    let env = ForwardEnv {
        ctx,
        stream,
        dtype: compute_dtype,
        elem_size,
        config: &*config,
        qwen4_ops: &qwen4_ops,
        qwen4_qsa: qwen4_qsa.as_ref(),
        token_count,
        num_seqs,
        state_slots,
        block_size: device::to_u64(block_size, "block_size")?,
        num_kv_blocks: device::to_u64(num_kv_blocks, "num_kv_blocks")?,
        max_blocks_per_seq,
        max_context: device::to_u64(max_context, "max_context")?,
        metadata: workspace.metadata_views(),
        use_decode_attention: validated.use_decode_attention,
        qsa_enabled: config.qsa_enabled(max_context),
        mrope_active,
        host_positions: input.positions,
        host_block_table: input.block_table,
        host_max_blocks_per_seq: input.max_blocks_per_seq,
        host_seq_lens: input.seq_lens,
        host_query_lens: input.query_lens,
    };
    run_model(
        &env,
        &*weights,
        offload.as_mut(),
        kv_tier.as_mut(),
        workspace,
        extras,
        vision_ops,
    )
}

fn finish_forward_step_impl(model: &mut Qwen4Model) -> Result<(), ModelError> {
    let pending = model
        .pending_forward
        .take()
        .ok_or_else(|| ModelError::Backend("forward step was not prepared".to_string()))?;
    if let Some(taps) = model
        .workspace
        .as_mut()
        .and_then(|workspace| workspace.taps.as_mut())
    {
        taps.rows = pending.validated.tokens;
    }
    for (slot, history) in pending.pending_histories {
        let entry = model
            .ple_history
            .get_mut(slot)
            .ok_or_else(|| ModelError::Backend(format!("PLE history slot {slot} is missing")))?;
        *entry = history;
    }
    Ok(())
}

impl Qwen4Model {
    pub(crate) fn prepare_forward_step_with_extras(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        input: &Qwen4ForwardInput<'_>,
        extras: &Qwen4ForwardExtras<'_>,
    ) -> Result<(), ModelError> {
        prepare_forward_step_impl(self, ctx, stream, input, extras)
    }

    pub(crate) fn compute_forward_last_logits_with_extras(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        input: &Qwen4ForwardInput<'_>,
        extras: &Qwen4ForwardExtras<'_>,
    ) -> Result<Qwen4LastLogits, ModelError> {
        if self.pending_forward.is_none() {
            return Err(ModelError::Backend(
                "forward step was not prepared".to_string(),
            ));
        }
        compute_forward_last_logits_impl(self, ctx, stream, input, extras)
    }

    pub(crate) fn finish_forward_step(&mut self) -> Result<(), ModelError> {
        finish_forward_step_impl(self)
    }
}

fn run_lm_head(
    model: &Qwen4Model,
    ctx: &Context,
    stream: &Stream,
    hidden: &Buffer,
    rows: u64,
    logits: &Buffer,
) -> Result<(), ModelError> {
    let hidden_width = device::to_u64(model.config.hidden_size, "hidden_size")?;
    let vocab = device::to_u64(model.config.vocab_size, "vocab_size")?;
    let lm_head = match &model.weights.lm_head {
        Some(weight) => weight,
        None => &model.weights.embed,
    };
    device::gemm(
        ctx,
        stream,
        model.compute_dtype,
        &device::LinearOp {
            input: hidden,
            weight: lm_head,
            bias: None,
            out: logits,
            rows,
            input_width: hidden_width,
            output_width: vocab,
        },
    )
}

fn copy_metadata(
    workspace: &mut Workspace,
    ctx: &Context,
    stream: &Stream,
    input: &Qwen4ForwardInput<'_>,
) -> Result<(), ModelError> {
    let layout = workspace.metadata_layout;
    let used = pack_forward_metadata(&layout, &mut workspace.metadata_host, input)?;
    ctx.copy_h2d(
        stream,
        &workspace.metadata_host[..used],
        &workspace.metadata,
        0,
    )
    .map_err(backend_error)
}

pub(super) fn reset_state_slot(
    model: &mut Qwen4Model,
    ctx: &Context,
    stream: &Stream,
    slot: usize,
) -> Result<(), ModelError> {
    reset_state_slot_impl(model, ctx, stream, slot)
}

fn run_model(
    env: &ForwardEnv<'_>,
    weights: &super::state::Qwen4Weights,
    offload: Option<&mut OffloadRuntime>,
    mut kv_tier: Option<&mut KvTierRuntime>,
    ws: &Workspace,
    extras: &Qwen4ForwardExtras<'_>,
    vision_ops: Option<VisionOps>,
) -> Result<(), ModelError> {
    let hidden = dim_u64(env.config.hidden_size, "hidden_size")?;
    let hc_hidden = dim_u64(env.config.hc_hidden(), "hc_hidden")?;
    let hc_count = dim_u64(env.config.hc_count, "hc_count")?;
    let token_ids = env.token_ids()?;
    let out = dense_view(&ws.embed_hidden, env.dtype, &[env.token_count, hidden])?;
    env.ctx
        .embedding_lookup(
            env.stream,
            &kestrel_backend::EmbeddingArgs {
                weight: &weights.embed,
                token_ids,
                out,
            },
        )
        .map_err(backend_error)?;
    if !extras.media.is_empty() {
        let ops = vision_ops.ok_or_else(|| {
            ModelError::Backend("vision ops unavailable during media scatter".to_string())
        })?;
        let tokens_u32 = device::to_u32(env.token_count, "token count")?;
        let hidden_u32 = dim_u32(env.config.hidden_size, "hidden_size")?;
        for scatter in extras.media {
            let rows = dim_u64(scatter.rows, "media rows")?;
            let rows_u32 = dim_u32(scatter.rows, "media rows")?;
            let src = dense_view(scatter.source, env.dtype, &[rows, hidden])?;
            let positions = dense_view(scatter.positions, KESTREL_DTYPE_INT32, &[rows])?;
            let dst = dense_view(&ws.embed_hidden, env.dtype, &[env.token_count, hidden])?;
            ops.scatter_embed(
                env.ctx,
                env.stream,
                &ScatterEmbedArgs {
                    src,
                    positions,
                    dst,
                    count: rows_u32,
                    tokens: tokens_u32,
                    hidden_size: hidden_u32,
                    flags: 0,
                },
            )
            .map_err(backend_error)?;
        }
    }
    env.ctx
        .memset_bytes(env.stream, &ws.hyper_a, 0, 0, ws.hyper_a.len())
        .map_err(backend_error)?;
    env.qwen4_ops
        .hyper_connection_post(
            env.ctx,
            env.stream,
            &HyperConnectionPostArgs {
                residual: dense_view(&ws.hyper_a, env.dtype, &[env.token_count, hc_hidden])?,
                block_out: dense_view(&ws.embed_hidden, env.dtype, &[env.token_count, hidden])?,
                inject_w: dense_view(&ws.ones, env.dtype, &[env.token_count, hc_count])?,
                out: dense_view(&ws.hyper_b, env.dtype, &[env.token_count, hc_hidden])?,
                hc_count: dim_u32(env.config.hc_count, "hc_count")?,
                hidden_size: dim_u32(env.config.hidden_size, "hidden_size")?,
            },
        )
        .map_err(backend_error)?;
    let mut current: &Buffer = &ws.hyper_b;
    let mut scratch: &Buffer = &ws.hyper_a;
    let mut offload = offload;
    let mut ple_slot = 0_usize;
    for (layer_idx, layer) in weights.layers.iter().enumerate() {
        if let Some(ple) = &layer.ple {
            let embeddings = ws.ple_embeddings.get(ple_slot).ok_or_else(|| {
                ModelError::Backend(format!(
                    "missing PLE embedding buffer for layer {layer_idx}"
                ))
            })?;
            ple_slot = ple_slot.checked_add(1).ok_or_else(|| {
                ModelError::Backend("PLE layer count overflows usize".to_string())
            })?;
            run_ple(env, ple, embeddings, current, scratch)?;
            std::mem::swap(&mut current, &mut scratch);
        }
        run_hc_pre(env, &layer.attn_hc, current, &ws.mixed, &ws.inject)?;
        if let Some(taps) = ws.taps.as_ref() {
            capture_layer_tap(
                env.ctx,
                env.stream,
                env.elem_size,
                hidden,
                env.token_count,
                layer_idx,
                &ws.mixed,
                taps,
            )?;
        }
        match &layer.attention {
            super::state::AttentionWeights::Linear(linear) => {
                run_linear(env, linear, &ws.mixed, &ws.block_out, ws)?;
            }
            super::state::AttentionWeights::Indexed(attention) => {
                let tier = kv_tier.as_deref_mut();
                run_attention(
                    env,
                    attention,
                    &ws.mixed,
                    &ws.block_out,
                    weights,
                    ws,
                    layer_idx,
                    tier,
                )?;
            }
        }
        run_hc_post(env, current, &ws.block_out, &ws.inject, scratch)?;
        std::mem::swap(&mut current, &mut scratch);
        run_hc_pre(env, &layer.mlp_hc, current, &ws.mixed, &ws.inject)?;
        run_moe(
            env,
            layer_idx,
            &layer.moe,
            &ws.mixed,
            &ws.block_out,
            offload.as_deref_mut(),
        )?;
        run_hc_post(env, current, &ws.block_out, &ws.inject, scratch)?;
        std::mem::swap(&mut current, &mut scratch);
    }
    apply_final_mixer(env, &weights.final_mixer, current, ws)?;
    Ok(())
}
