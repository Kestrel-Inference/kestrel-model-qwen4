// SPDX-License-Identifier: Apache-2.0

//! Per-layer Qwen4-MoE forward operations (HC, PLE, GDN, attention, MoE).

use kestrel_backend::{
    Buffer, KvCacheWriteArgs, MoeForwardArgs, PagedAttentionArgs, RopeArgs, SigmoidMulArgs,
};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT32};
use kestrel_model_qwen4_ext::{
    GdnCoreArgs, HyperConnectionPostArgs, HyperConnectionPreArgs, PleEmbeddedArgs,
    QsaAttentionArgs, QsaIndexerArgs,
};

use super::config::Qwen4OutputGateType;
use super::forward::{ForwardEnv, dense_view, dim_u32, dim_u64};
use super::kv_tier::{KvTierRuntime, run_tiered_qsa_attention};
use super::offload::OffloadRuntime;
use super::state::{
    DenseAttentionWeights, HcWeights, LinearWeights, MoeWeights, PleWeights, Qwen4Weights,
    RoutedExperts,
};
use super::workspace::Workspace;
use crate::ModelError;
use crate::device;
use crate::error::backend_error;

const GDN_L2NORM_EPS: f32 = 1e-6;

pub(super) fn run_hc_pre(
    env: &ForwardEnv<'_>,
    hc: &HcWeights,
    input: &Buffer,
    mixed: &Buffer,
    inject: &Buffer,
) -> Result<(), ModelError> {
    let hidden = dim_u64(env.config.hidden_size, "hidden_size")?;
    let hc_hidden = dim_u64(env.config.hc_hidden(), "hc_hidden")?;
    let hc_count = dim_u64(env.config.hc_count, "hc_count")?;
    let inject_weight = hc.inject.as_ref().ok_or_else(|| {
        ModelError::Backend("layer hyper-connection is missing inject weight".to_string())
    })?;
    env.qwen4_ops
        .hyper_connection_pre(
            env.ctx,
            env.stream,
            &HyperConnectionPreArgs {
                input: dense_view(input, env.dtype, &[env.token_count, hc_hidden])?,
                norm_weight: dense_view(&hc.norm, env.dtype, &[hc_hidden])?,
                down_weight: &hc.down,
                up_weight: &hc.up,
                inject_weight: Some(inject_weight),
                mixed_out: dense_view(mixed, env.dtype, &[env.token_count, hidden])?,
                inject_out: Some(dense_view(inject, env.dtype, &[env.token_count, hc_count])?),
                eps: env.config.rms_norm_eps,
                hc_count: dim_u32(env.config.hc_count, "hc_count")?,
                hidden_size: dim_u32(env.config.hidden_size, "hidden_size")?,
                lowrank: dim_u32(env.config.hc_lowrank, "hc_lowrank")?,
            },
        )
        .map_err(backend_error)
}

pub(super) fn run_hc_post(
    env: &ForwardEnv<'_>,
    residual: &Buffer,
    block_out: &Buffer,
    inject: &Buffer,
    out: &Buffer,
) -> Result<(), ModelError> {
    let hidden = dim_u64(env.config.hidden_size, "hidden_size")?;
    let hc_hidden = dim_u64(env.config.hc_hidden(), "hc_hidden")?;
    let hc_count = dim_u64(env.config.hc_count, "hc_count")?;
    env.qwen4_ops
        .hyper_connection_post(
            env.ctx,
            env.stream,
            &HyperConnectionPostArgs {
                residual: dense_view(residual, env.dtype, &[env.token_count, hc_hidden])?,
                block_out: dense_view(block_out, env.dtype, &[env.token_count, hidden])?,
                inject_w: dense_view(inject, env.dtype, &[env.token_count, hc_count])?,
                out: dense_view(out, env.dtype, &[env.token_count, hc_hidden])?,
                hc_count: dim_u32(env.config.hc_count, "hc_count")?,
                hidden_size: dim_u32(env.config.hidden_size, "hidden_size")?,
            },
        )
        .map_err(backend_error)
}

pub(super) fn run_ple(
    env: &ForwardEnv<'_>,
    ple: &PleWeights,
    embeddings: &Buffer,
    hyper_in: &Buffer,
    hyper_out: &Buffer,
) -> Result<(), ModelError> {
    let hc_hidden = dim_u64(env.config.hc_hidden(), "hc_hidden")?;
    let ple_embed_dim = dim_u64(env.config.ple_embed_dim, "ple_embed_dim")?;
    let kernel = dim_u64(env.config.ple_conv_kernel_size, "ple_conv_kernel_size")?;
    let dilation = dim_u64(env.config.ngram_size, "ngram_size")?;
    let history = kernel
        .checked_sub(1)
        .and_then(|value| value.checked_mul(dilation))
        .ok_or_else(|| ModelError::Config("PLE conv history length overflows".to_string()))?;
    env.qwen4_ops
        .ple_forward_embedded(
            env.ctx,
            env.stream,
            &PleEmbeddedArgs {
                hyper: dense_view(hyper_in, env.dtype, &[env.token_count, hc_hidden])?,
                embeddings: dense_view(embeddings, env.dtype, &[env.token_count, ple_embed_dim])?,
                key_weight: &ple.key_proj,
                value_weight: &ple.value_proj,
                norm_key: dense_view(&ple.norm_key, env.dtype, &[hc_hidden])?,
                norm_query: dense_view(&ple.norm_query, env.dtype, &[hc_hidden])?,
                norm_conv: dense_view(&ple.norm_conv, env.dtype, &[hc_hidden])?,
                conv_weight: dense_view(&ple.conv_weight, env.dtype, &[hc_hidden, kernel])?,
                out: dense_view(hyper_out, env.dtype, &[env.token_count, hc_hidden])?,
                conv_state: dense_view(
                    &ple.conv_state,
                    env.dtype,
                    &[env.state_slots, hc_hidden, history],
                )?,
                seq_slots: env.seq_slots()?,
                query_lens: env.query_lens()?,
                eps: env.config.rms_norm_eps,
                hc_count: dim_u32(env.config.hc_count, "hc_count")?,
                hidden_size: dim_u32(env.config.hidden_size, "hidden_size")?,
                ple_embed_dim: dim_u32(env.config.ple_embed_dim, "ple_embed_dim")?,
                ple_conv_kernel: dim_u32(env.config.ple_conv_kernel_size, "ple_conv_kernel_size")?,
                conv_dilation: dim_u32(env.config.ngram_size, "ngram_size")?,
            },
        )
        .map_err(backend_error)
}

pub(super) fn run_linear(
    env: &ForwardEnv<'_>,
    linear: &LinearWeights,
    mixed: &Buffer,
    block_out: &Buffer,
    ws: &Workspace,
) -> Result<(), ModelError> {
    let hidden = dim_u64(env.config.hidden_size, "hidden_size")?;
    let conv_dim = dim_u64(env.config.conv_dim(), "conv_dim")?;
    let value_dim = dim_u64(env.config.value_dim(), "value_dim")?;
    let num_v_heads = dim_u64(env.config.linear_num_value_heads, "linear_num_value_heads")?;
    let key_head_dim = dim_u64(env.config.linear_key_head_dim, "linear_key_head_dim")?;
    let value_head_dim = dim_u64(env.config.linear_value_head_dim, "linear_value_head_dim")?;
    let kernel = dim_u64(env.config.linear_conv_kernel_dim, "linear_conv_kernel_dim")?;
    let history = kernel
        .checked_sub(1)
        .ok_or_else(|| ModelError::Config("linear_conv_kernel_dim must be positive".to_string()))?;
    gemm_linear(env, mixed, &linear.in_proj_qkv, &ws.qkv, hidden, conv_dim)?;
    gemm_linear(env, mixed, &linear.in_proj_z, &ws.z, hidden, value_dim)?;
    gemm_linear(env, mixed, &linear.in_proj_b, &ws.b, hidden, num_v_heads)?;
    gemm_linear(env, mixed, &linear.in_proj_a, &ws.a, hidden, num_v_heads)?;
    env.qwen4_ops
        .gdn_core(
            env.ctx,
            env.stream,
            &GdnCoreArgs {
                qkv: dense_view(&ws.qkv, env.dtype, &[env.token_count, conv_dim])?,
                z: dense_view(&ws.z, env.dtype, &[env.token_count, value_dim])?,
                b: dense_view(&ws.b, env.dtype, &[env.token_count, num_v_heads])?,
                a: dense_view(&ws.a, env.dtype, &[env.token_count, num_v_heads])?,
                conv_weight: dense_view(&linear.conv_weight, env.dtype, &[conv_dim, kernel])?,
                dt_bias: dense_view(&linear.dt_bias, KESTREL_DTYPE_F32, &[num_v_heads])?,
                a_log: dense_view(&linear.a_log, KESTREL_DTYPE_F32, &[num_v_heads])?,
                norm_weight: dense_view(&linear.norm_weight, env.dtype, &[value_head_dim])?,
                out: dense_view(&ws.gdn_out, env.dtype, &[env.token_count, value_dim])?,
                conv_state: dense_view(
                    &linear.conv_state,
                    env.dtype,
                    &[env.state_slots, conv_dim, history],
                )?,
                ssm_state: dense_view(
                    &linear.ssm_state,
                    KESTREL_DTYPE_F32,
                    &[env.state_slots, num_v_heads, key_head_dim, value_head_dim],
                )?,
                seq_slots: env.seq_slots()?,
                query_lens: env.query_lens()?,
                rms_eps: env.config.rms_norm_eps,
                l2norm_eps: GDN_L2NORM_EPS,
                num_k_heads: dim_u32(env.config.linear_num_key_heads, "linear_num_key_heads")?,
                num_v_heads: dim_u32(env.config.linear_num_value_heads, "linear_num_value_heads")?,
                key_head_dim: dim_u32(env.config.linear_key_head_dim, "linear_key_head_dim")?,
                value_head_dim: dim_u32(env.config.linear_value_head_dim, "linear_value_head_dim")?,
                conv_kernel: dim_u32(env.config.linear_conv_kernel_dim, "linear_conv_kernel_dim")?,
                sigmoid_gate: env.config.output_gate_type == Qwen4OutputGateType::Sigmoid,
            },
        )
        .map_err(backend_error)?;
    gemm_linear(
        env,
        &ws.gdn_out,
        &linear.out_proj,
        block_out,
        value_dim,
        hidden,
    )
}

pub(super) fn run_qsa_indexer(
    env: &ForwardEnv<'_>,
    attention: &DenseAttentionWeights,
    mixed: &Buffer,
    weights: &Qwen4Weights,
    ws: &Workspace,
) -> Result<(), ModelError> {
    let config = env.config;
    let hidden = dim_u64(config.hidden_size, "hidden_size")?;
    let head_dim_u64 = dim_u64(config.indexer_head_dim, "indexer_head_dim")?;
    let num_heads_u64 = dim_u64(config.indexer_n_heads, "indexer_n_heads")?;
    let kv_heads_u64 = dim_u64(config.indexer_kv_heads, "indexer_kv_heads")?;
    let ratio_u64 = dim_u64(config.indexer_compress_ratio, "indexer_compress_ratio")?;
    let q_width = dim_u64(
        config.indexer_n_heads * config.indexer_head_dim,
        "indexer q width",
    )?;
    let k_width = dim_u64(
        config.indexer_kv_heads * config.indexer_head_dim,
        "indexer k width",
    )?;
    gemm_linear(
        env,
        mixed,
        &attention.index_q_weight,
        &ws.idx_q,
        hidden,
        q_width,
    )?;
    gemm_linear(
        env,
        mixed,
        &attention.index_k_weight,
        &ws.idx_k,
        hidden,
        k_width,
    )?;
    let q_rows = device::checked_mul(env.token_count, num_heads_u64, "indexer q norm rows")?;
    device::rms_norm(
        env.ctx,
        env.stream,
        env.dtype,
        &device::RmsNormOp {
            input: &ws.idx_q,
            weight: &attention.index_q_norm,
            out: &ws.idx_q,
            rows: q_rows,
            hidden: head_dim_u64,
            eps: config.rms_norm_eps,
        },
    )?;
    let rotary_dim = dim_u32(config.rotary_dim, "rotary_dim")?;
    let rotary_dim_u64 = dim_u64(config.rotary_dim, "rotary_dim")?;
    env.ctx
        .rope(
            env.stream,
            &RopeArgs {
                q: dense_view(
                    &ws.idx_q,
                    env.dtype,
                    &[env.token_count, num_heads_u64, head_dim_u64],
                )?,
                k: None,
                positions: env.positions()?,
                cos_sin_cache: dense_view(
                    &weights.cos_sin_cache,
                    KESTREL_DTYPE_F32,
                    &[env.max_context, rotary_dim_u64],
                )?,
                rotary_dim,
                interleaved: false,
            },
        )
        .map_err(backend_error)?;
    let max_context_usize = usize::try_from(env.max_context)
        .map_err(|_| ModelError::Backend("max_context exceeds usize".to_string()))?;
    let max_groups = dim_u64(
        config.indexer_max_groups(max_context_usize),
        "indexer_max_groups",
    )?;
    let selected_width = dim_u64(config.indexer_selected_width(), "indexer_selected_width")?;
    let qsa_ops = env.qwen4_qsa.ok_or_else(|| {
        ModelError::Backend("Qwen4 QSA backend extension is unavailable".to_string())
    })?;
    qsa_ops
        .qsa_indexer(
            env.ctx,
            env.stream,
            &QsaIndexerArgs {
                q: dense_view(
                    &ws.idx_q,
                    env.dtype,
                    &[env.token_count, num_heads_u64, head_dim_u64],
                )?,
                k_raw: dense_view(
                    &ws.idx_k,
                    env.dtype,
                    &[env.token_count, kv_heads_u64, head_dim_u64],
                )?,
                k_norm: dense_view(&attention.index_k_norm, env.dtype, &[head_dim_u64])?,
                positions: env.positions()?,
                cos_sin_cache: dense_view(
                    &weights.cos_sin_cache,
                    KESTREL_DTYPE_F32,
                    &[env.max_context, rotary_dim_u64],
                )?,
                seq_slots: env.seq_slots()?,
                seq_lens: env.seq_lens()?,
                query_lens: env.query_lens()?,
                pooled_keys: dense_view(
                    &attention.index_pooled_keys,
                    env.dtype,
                    &[env.state_slots, max_groups, kv_heads_u64, head_dim_u64],
                )?,
                tail_keys: dense_view(
                    &attention.index_tail_keys,
                    env.dtype,
                    &[env.state_slots, ratio_u64, kv_heads_u64, head_dim_u64],
                )?,
                tail_group_start_pos: dense_view(
                    &attention.index_tail_group_start_pos,
                    KESTREL_DTYPE_UINT32,
                    &[env.state_slots],
                )?,
                selected_out: dense_view(
                    &ws.idx_selected,
                    KESTREL_DTYPE_INT32,
                    &[env.token_count, selected_width],
                )?,
                eps: config.rms_norm_eps,
                rotary_dim,
                num_heads: dim_u32(config.indexer_n_heads, "indexer_n_heads")?,
                kv_heads: dim_u32(config.indexer_kv_heads, "indexer_kv_heads")?,
                head_dim: dim_u32(config.indexer_head_dim, "indexer_head_dim")?,
                compress_ratio: dim_u32(config.indexer_compress_ratio, "indexer_compress_ratio")?,
                budget: dim_u32(config.indexer_budget, "indexer_budget")?,
                interleaved: false,
            },
        )
        .map_err(backend_error)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn run_attention(
    env: &ForwardEnv<'_>,
    attention: &DenseAttentionWeights,
    mixed: &Buffer,
    block_out: &Buffer,
    weights: &Qwen4Weights,
    ws: &Workspace,
    layer_idx: usize,
    kv_tier: Option<&mut KvTierRuntime>,
) -> Result<(), ModelError> {
    let hidden = dim_u64(env.config.hidden_size, "hidden_size")?;
    let num_heads = env.config.num_attention_heads;
    let num_kv_heads = env.config.num_key_value_heads;
    let head_dim = env.config.head_dim;
    let q_width = dim_u64(
        num_heads
            .checked_mul(head_dim)
            .ok_or_else(|| ModelError::Config("q width overflows".to_string()))?,
        "q width",
    )?;
    let kv_width = dim_u64(env.config.kv_proj_rows(), "kv width")?;
    let head_dim_u64 = dim_u64(head_dim, "head_dim")?;
    let num_heads_u64 = dim_u64(num_heads, "num_attention_heads")?;
    let num_kv_heads_u64 = dim_u64(num_kv_heads, "num_key_value_heads")?;

    gemm_linear(env, mixed, &attention.q_weight, &ws.q, hidden, q_width)?;
    gemm_linear(
        env,
        mixed,
        &attention.gate_weight,
        &ws.gate,
        hidden,
        q_width,
    )?;
    gemm_linear(env, mixed, &attention.k_weight, &ws.k, hidden, kv_width)?;
    gemm_linear(env, mixed, &attention.v_weight, &ws.v, hidden, kv_width)?;

    let q_rows = device::checked_mul(env.token_count, num_heads_u64, "q norm rows")?;
    device::rms_norm(
        env.ctx,
        env.stream,
        env.dtype,
        &device::RmsNormOp {
            input: &ws.q,
            weight: &attention.q_norm,
            out: &ws.q,
            rows: q_rows,
            hidden: head_dim_u64,
            eps: env.config.rms_norm_eps,
        },
    )?;
    let k_rows = device::checked_mul(env.token_count, num_kv_heads_u64, "k norm rows")?;
    device::rms_norm(
        env.ctx,
        env.stream,
        env.dtype,
        &device::RmsNormOp {
            input: &ws.k,
            weight: &attention.k_norm,
            out: &ws.k,
            rows: k_rows,
            hidden: head_dim_u64,
            eps: env.config.rms_norm_eps,
        },
    )?;
    let rotary_dim = dim_u32(env.config.rotary_dim, "rotary_dim")?;
    let rotary_dim_u64 = dim_u64(env.config.rotary_dim, "rotary_dim")?;
    let (rope_positions, rope_cache) = if env.mrope_active {
        let (cache, positions) = ws
            .mrope_views(env.token_count, rotary_dim_u64)?
            .ok_or_else(|| {
                ModelError::Backend("M-RoPE workspace buffers are missing".to_string())
            })?;
        (positions, cache)
    } else {
        (
            env.positions()?,
            dense_view(
                &weights.cos_sin_cache,
                KESTREL_DTYPE_F32,
                &[env.max_context, rotary_dim_u64],
            )?,
        )
    };
    env.ctx
        .rope(
            env.stream,
            &RopeArgs {
                q: dense_view(
                    &ws.q,
                    env.dtype,
                    &[env.token_count, num_heads_u64, head_dim_u64],
                )?,
                k: Some(dense_view(
                    &ws.k,
                    env.dtype,
                    &[env.token_count, num_kv_heads_u64, head_dim_u64],
                )?),
                positions: rope_positions,
                cos_sin_cache: rope_cache,
                rotary_dim,
                interleaved: false,
            },
        )
        .map_err(backend_error)?;
    if let Some(tier) = kv_tier {
        run_tiered_qsa_attention(env, attention, weights, ws, mixed, layer_idx, tier)?;
    } else {
        let k_cache = attention.k_cache.as_ref().ok_or_else(|| {
            ModelError::Backend("indexed attention device k_cache is missing".to_string())
        })?;
        let v_cache = attention.v_cache.as_ref().ok_or_else(|| {
            ModelError::Backend("indexed attention device v_cache is missing".to_string())
        })?;
        let cache_shape = [
            env.num_kv_blocks,
            env.block_size,
            num_kv_heads_u64,
            head_dim_u64,
        ];
        env.ctx
            .kv_cache_write(
                env.stream,
                &KvCacheWriteArgs {
                    k_cache: dense_view(k_cache, env.dtype, &cache_shape)?,
                    v_cache: dense_view(v_cache, env.dtype, &cache_shape)?,
                    k: dense_view(
                        &ws.k,
                        env.dtype,
                        &[env.token_count, num_kv_heads_u64, head_dim_u64],
                    )?,
                    v: dense_view(
                        &ws.v,
                        env.dtype,
                        &[env.token_count, num_kv_heads_u64, head_dim_u64],
                    )?,
                    slot_mapping: env.slot_mapping()?,
                },
            )
            .map_err(backend_error)?;
        if env.qsa_enabled {
            run_qsa_indexer(env, attention, mixed, weights, ws)?;
            let qsa_ops = env.qwen4_qsa.ok_or_else(|| {
                ModelError::Backend("Qwen4 QSA backend extension is unavailable".to_string())
            })?;
            qsa_ops
                .qsa_attention(
                    env.ctx,
                    env.stream,
                    &QsaAttentionArgs {
                        q: dense_view(
                            &ws.q,
                            env.dtype,
                            &[env.token_count, num_heads_u64, head_dim_u64],
                        )?,
                        k_cache: dense_view(k_cache, env.dtype, &cache_shape)?,
                        v_cache: dense_view(v_cache, env.dtype, &cache_shape)?,
                        out: dense_view(
                            &ws.attn_out,
                            env.dtype,
                            &[env.token_count, num_heads_u64, head_dim_u64],
                        )?,
                        block_table: env.block_table()?,
                        seq_lens: env.seq_lens()?,
                        query_lens: env.query_lens()?,
                        selected_indices: dense_view(
                            &ws.idx_selected,
                            KESTREL_DTYPE_INT32,
                            &[
                                env.token_count,
                                dim_u64(env.config.indexer_selected_width(), "selected width")?,
                            ],
                        )?,
                        softmax_scale: crate::qwen4::helpers::attention_scale(head_dim)?,
                        num_q_heads: dim_u32(num_heads, "num_attention_heads")?,
                        num_kv_heads: dim_u32(num_kv_heads, "num_key_value_heads")?,
                        head_dim: dim_u32(head_dim, "head_dim")?,
                        block_size: device::to_u32(env.block_size, "block_size")?,
                    },
                )
                .map_err(backend_error)?;
        } else {
            let attention_args = PagedAttentionArgs {
                q: dense_view(
                    &ws.q,
                    env.dtype,
                    &[env.token_count, num_heads_u64, head_dim_u64],
                )?,
                k_cache: dense_view(k_cache, env.dtype, &cache_shape)?,
                v_cache: dense_view(v_cache, env.dtype, &cache_shape)?,
                out: dense_view(
                    &ws.attn_out,
                    env.dtype,
                    &[env.token_count, num_heads_u64, head_dim_u64],
                )?,
                block_table: env.block_table()?,
                seq_lens: env.seq_lens()?,
                query_lens: if env.use_decode_attention {
                    None
                } else {
                    Some(env.query_lens()?)
                },
                softmax_scale: crate::qwen4::helpers::attention_scale(head_dim)?,
                sliding_window: 0,
                num_q_heads: dim_u32(num_heads, "num_attention_heads")?,
                num_kv_heads: dim_u32(num_kv_heads, "num_key_value_heads")?,
                head_dim: dim_u32(head_dim, "head_dim")?,
                block_size: device::to_u32(env.block_size, "block_size")?,
                causal: true,
            };
            if env.use_decode_attention {
                env.ctx
                    .paged_attention_decode(env.stream, &attention_args)
                    .map_err(backend_error)?;
            } else {
                env.ctx
                    .paged_attention_prefill(env.stream, &attention_args)
                    .map_err(backend_error)?;
            }
        }
    }
    env.ctx
        .sigmoid_mul(
            env.stream,
            &SigmoidMulArgs {
                value: dense_view(&ws.attn_out, env.dtype, &[env.token_count, q_width])?,
                gate: dense_view(&ws.gate, env.dtype, &[env.token_count, q_width])?,
                out: dense_view(&ws.attn_gated, env.dtype, &[env.token_count, q_width])?,
            },
        )
        .map_err(backend_error)?;
    gemm_linear(
        env,
        &ws.attn_gated,
        &attention.o_weight,
        block_out,
        q_width,
        hidden,
    )
}

pub(super) fn run_moe(
    env: &ForwardEnv<'_>,
    layer_idx: usize,
    moe: &MoeWeights,
    hidden_in: &Buffer,
    out: &Buffer,
    offload: Option<&mut OffloadRuntime>,
) -> Result<(), ModelError> {
    let hidden = dim_u64(env.config.hidden_size, "hidden_size")?;
    let experts = env.config.num_experts;
    match &moe.experts {
        RoutedExperts::Resident { gate_up, down } => {
            if gate_up.len() != experts || down.len() != experts {
                return Err(ModelError::Backend(format!(
                    "MoE expert weights have {} gate/up and {} down entries, expected {experts}",
                    gate_up.len(),
                    down.len()
                )));
            }
            let mut gate_up_refs = Vec::new();
            gate_up_refs.try_reserve_exact(experts).map_err(|_| {
                ModelError::Backend("failed to reserve expert references".to_string())
            })?;
            for weight in gate_up {
                gate_up_refs.push(weight);
            }
            let mut down_refs = Vec::new();
            down_refs.try_reserve_exact(experts).map_err(|_| {
                ModelError::Backend("failed to reserve expert references".to_string())
            })?;
            for weight in down {
                down_refs.push(weight);
            }
            env.ctx
                .moe_forward(
                    env.stream,
                    &MoeForwardArgs {
                        hidden: dense_view(hidden_in, env.dtype, &[env.token_count, hidden])?,
                        out: dense_view(out, env.dtype, &[env.token_count, hidden])?,
                        router_weight: &moe.router,
                        expert_gate_up: &gate_up_refs,
                        expert_down: &down_refs,
                        shared_gate_up: Some(&moe.shared_gate_up),
                        shared_down: Some(&moe.shared_down),
                        shared_gate_weight: Some(&moe.shared_gate_weight),
                        num_experts: dim_u32(env.config.num_experts, "num_experts")?,
                        top_k: dim_u32(env.config.num_experts_per_tok, "num_experts_per_tok")?,
                        moe_intermediate_size: dim_u32(
                            env.config.moe_intermediate_size,
                            "moe_intermediate_size",
                        )?,
                        shared_intermediate_size: dim_u32(
                            env.config.shared_expert_intermediate_size,
                            "shared_expert_intermediate_size",
                        )?,
                        hidden_size: dim_u32(env.config.hidden_size, "hidden_size")?,
                        norm_topk_prob: env.config.norm_topk_prob,
                    },
                )
                .map_err(backend_error)
        }
        RoutedExperts::Offloaded {
            experts: descriptors,
        } => {
            let runtime = offload.ok_or_else(|| {
                ModelError::Backend(format!(
                    "decoder layer {layer_idx} has offloaded routed experts but no offload runtime"
                ))
            })?;
            super::offload::run_offloaded_moe(
                env,
                layer_idx,
                moe,
                descriptors,
                runtime,
                hidden_in,
                out,
            )
        }
    }
}

pub(super) fn apply_final_mixer(
    env: &ForwardEnv<'_>,
    mixer: &HcWeights,
    hyper: &Buffer,
    ws: &Workspace,
) -> Result<(), ModelError> {
    let hidden = dim_u64(env.config.hidden_size, "hidden_size")?;
    let hc_hidden = dim_u64(env.config.hc_hidden(), "hc_hidden")?;
    env.qwen4_ops
        .hyper_connection_pre(
            env.ctx,
            env.stream,
            &HyperConnectionPreArgs {
                input: dense_view(hyper, env.dtype, &[env.token_count, hc_hidden])?,
                norm_weight: dense_view(&mixer.norm, env.dtype, &[hc_hidden])?,
                down_weight: &mixer.down,
                up_weight: &mixer.up,
                inject_weight: None,
                mixed_out: dense_view(&ws.hidden_final, env.dtype, &[env.token_count, hidden])?,
                inject_out: None,
                eps: env.config.rms_norm_eps,
                hc_count: dim_u32(env.config.hc_count, "hc_count")?,
                hidden_size: dim_u32(env.config.hidden_size, "hidden_size")?,
                lowrank: dim_u32(env.config.hc_lowrank, "hc_lowrank")?,
            },
        )
        .map_err(backend_error)
}

fn gemm_linear(
    env: &ForwardEnv<'_>,
    input: &Buffer,
    weight: &kestrel_backend::PreparedWeight,
    out: &Buffer,
    input_width: u64,
    output_width: u64,
) -> Result<(), ModelError> {
    device::gemm(
        env.ctx,
        env.stream,
        env.dtype,
        &device::LinearOp {
            input,
            weight,
            bias: None,
            out,
            rows: env.token_count,
            input_width,
            output_width,
        },
    )
}
