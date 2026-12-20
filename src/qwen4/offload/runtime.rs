// SPDX-License-Identifier: Apache-2.0

//! Tiered routed-expert execution for Qwen4-MoE offload: device-cached experts
//! plus pure-Rust quantized host fallback for cache misses.

mod rebalance;
use rebalance::PoolBudget;
use std::collections::HashSet;
use std::path::Path;

use kestrel_backend::{
    Buffer, Context, ExpertPool, ExpertPoolLayout, MoeForwardCachedArgs, MoeRouteArgs, TensorView,
};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_UINT32};
use kestrel_quant::QuantFormat;

use super::super::config::Qwen4TextConfig;
use super::super::forward::{ForwardEnv, dense_view, dim_u32, dim_u64};
use super::super::state::{MoeWeights, Qwen4Weights, RoutedExperts};
use super::cache::{ExpertCache, ExpertKey, slot_u32};
use super::fallback::{FallbackScratch, run_cpu_fallback};
use super::format::{LayerFormats, MatrixFormat, select_pool_format};
use super::install::{LayerResident, populate_expert_slots};
use super::prefetch::{PrefetchScratch, prefetch_batch_limit};
use super::store::{HostExpertStore, MatrixLocation, OffloadedExpert};
use super::upload::{self, UploadScratch};
use super::{ExpertOffloadStats, Qwen4OffloadConfig};
use crate::ModelError;
use crate::error::backend_error;

fn backend_msg(message: impl Into<String>) -> ModelError {
    ModelError::Backend(message.into())
}
fn weights_msg(message: impl Into<String>) -> ModelError {
    ModelError::Weights(message.into())
}
fn config_msg(message: impl Into<String>) -> ModelError {
    ModelError::Config(message.into())
}
fn config_u32(value: u64, what: &str) -> Result<u32, ModelError> {
    u32::try_from(value).map_err(|_| config_msg(format!("{what} exceeds u32")))
}

/// Combined route buffer device views: selected_idx at offset 0 and
/// selected_prob immediately after it at a 4-byte-aligned byte offset.
struct RouteViews<'a> {
    idx: TensorView<'a>,
    prob: TensorView<'a>,
}

fn route_views<'a>(
    route: &'a Buffer,
    tokens_u64: u64,
    top_k_u64: u64,
    prob_offset: u64,
) -> Result<RouteViews<'a>, ModelError> {
    let shape = [tokens_u64, top_k_u64];
    Ok(RouteViews {
        idx: TensorView::dense_at(route, KESTREL_DTYPE_UINT32, &shape, 0).map_err(backend_error)?,
        prob: TensorView::dense_at(route, KESTREL_DTYPE_F32, &shape, prob_offset)
            .map_err(backend_error)?,
    })
}

struct OffloadScratch {
    token_capacity: usize,
    /// Device route buffer: `[tokens * top_k u32 idx | tokens * top_k f32 prob]`
    /// for the active token count, sized for `token_capacity`.
    route: Buffer,
    route_host: Vec<u8>,
    selected_idx: Vec<u32>,
    selected_prob: Vec<f32>,
    selected_flags: Vec<bool>,
    pinned: HashSet<ExpertKey>,
    missing: Vec<Vec<(usize, f32)>>,
    expert_slots: Buffer,
    expert_slots_host: Vec<u32>,
    expert_slots_bytes: Vec<u8>,
}

/// Mutable host-side runtime state for tiered routed-expert execution.
pub(crate) struct OffloadRuntime {
    store: HostExpertStore,
    pool: Option<ExpertPool>,
    budget: PoolBudget,
    cache: ExpertCache,
    stats: ExpertOffloadStats,
    scratch: Option<OffloadScratch>,
    fallback: FallbackScratch,
    upload: UploadScratch,
    prefetch: PrefetchScratch,
    layers: Vec<LayerResident>,
    prefetch_batch_limit: usize,
    pool_format: MatrixFormat,
    layer_formats: Vec<LayerFormats>,
    hidden_size: usize,
    intermediate_size: usize,
    num_experts: usize,
    top_k: usize,
}

impl OffloadRuntime {
    pub(crate) fn new(
        ctx: &Context,
        config: &Qwen4TextConfig,
        offload_config: &Qwen4OffloadConfig,
        format: QuantFormat,
        store: HostExpertStore,
    ) -> Result<Self, ModelError> {
        let hidden = config.hidden_size;
        let intermediate = config.moe_intermediate_size;
        let experts = config.num_experts;
        let top_k = config.num_experts_per_tok;
        if experts == 0 || top_k == 0 || top_k > experts {
            return Err(config_msg(format!(
                "offload requires 0 < top_k <= num_experts, got {top_k}/{experts}"
            )));
        }
        if hidden == 0 || intermediate == 0 {
            return Err(config_msg(format!(
                "offload requires positive hidden/intermediate, got {hidden}/{intermediate}"
            )));
        }
        let canonical = store.canonical_format();
        if canonical != format {
            return Err(weights_msg(format!(
                "expert store canonical format {canonical:?} does not match configured {format:?}"
            )));
        }
        let layer_formats = if store.layer_formats().is_empty() {
            let canonical_formats = LayerFormats {
                gate_up: MatrixFormat::Canonical(format),
                down: MatrixFormat::Canonical(format),
            };
            vec![canonical_formats; config.num_hidden_layers]
        } else {
            store.layer_formats().to_vec()
        };
        if layer_formats.len() != config.num_hidden_layers {
            return Err(weights_msg(format!(
                "expert store has {} layer format entries, expected {}",
                layer_formats.len(),
                config.num_hidden_layers
            )));
        }
        let hidden_u64 = to_u64(hidden, "hidden_size")?;
        let intermediate_u64 = to_u64(intermediate, "moe_intermediate_size")?;
        let two_intermediate = intermediate_u64
            .checked_mul(2)
            .ok_or_else(|| config_msg("2 * moe_intermediate_size overflows u64"))?;
        let mut pool_format = select_pool_format(store.formats(), canonical);
        let (gate_up_data, gate_up_scales) =
            pool_format.byte_lengths(two_intermediate, hidden_u64)?;
        let (down_data, down_scales) = pool_format.byte_lengths(hidden_u64, intermediate_u64)?;
        let slot_bytes = gate_up_data
            .checked_add(gate_up_scales)
            .and_then(|value| value.checked_add(down_data))
            .and_then(|value| value.checked_add(down_scales))
            .ok_or_else(|| weights_msg("expert cache slot size overflows u64"))?;
        let total_experts = config
            .num_hidden_layers
            .checked_mul(experts)
            .and_then(|value| u64::try_from(value).ok())
            .ok_or_else(|| config_msg("total routed expert count overflows"))?;
        let raw_slots = offload_config
            .vram_cache_bytes
            .checked_div(slot_bytes)
            .unwrap_or(0);
        let capped_slots = raw_slots.min(total_experts).min(u64::from(u32::MAX));
        let max_slots_u32 = u32::try_from(capped_slots)
            .map_err(|_| config_msg("expert cache slot count exceeds u32"))?;
        let max_slots = usize::try_from(capped_slots)
            .map_err(|_| config_msg("expert cache slot count exceeds usize"))?;
        if max_slots == 0 && !matches!(pool_format, MatrixFormat::Canonical(_)) {
            pool_format = MatrixFormat::Canonical(canonical);
        }
        let gate_up_rows = config_u32(two_intermediate, "gate_up rows")?;
        let gate_up_cols = config_u32(hidden_u64, "hidden size")?;
        let down_cols = config_u32(intermediate_u64, "moe_intermediate_size")?;
        let layout = ExpertPoolLayout {
            gate_up_rows,
            gate_up_cols,
            down_rows: gate_up_cols,
            down_cols,
            quant_kind: pool_format.host_quant_kind(),
        };
        let pool = ctx
            .create_expert_pool(max_slots_u32, layout)
            .map_err(|error| upload::pool_error(error, layout.quant_kind, "expert_pool_create"))?;
        let store_path = store.path().map(Path::to_path_buf);
        let stats = ExpertOffloadStats {
            max_slots,
            store_path,
            ..ExpertOffloadStats::default()
        };
        let layers = (0..config.num_hidden_layers)
            .map(|_| LayerResident::new(experts))
            .collect();
        Ok(Self {
            store,
            pool: Some(pool),
            budget: PoolBudget::new(layout, slot_bytes, total_experts),
            cache: ExpertCache::new(max_slots),
            stats,
            scratch: None,
            fallback: FallbackScratch::default(),
            upload: UploadScratch::default(),
            prefetch: PrefetchScratch::default(),
            layers,
            prefetch_batch_limit: prefetch_batch_limit(slot_bytes),
            pool_format,
            layer_formats,
            hidden_size: hidden,
            intermediate_size: intermediate,
            num_experts: experts,
            top_k,
        })
    }

    pub(crate) fn stats(&self) -> ExpertOffloadStats {
        let mut stats = self.stats.clone();
        stats.resident_slots = self.cache.occupied();
        stats.max_slots = self.cache.max_slots();
        stats
    }
}

/// Validates that every decoder layer has offloaded routed-expert descriptors
/// matching the configured quantized layout and host store bounds.
pub(crate) fn validate_offloaded_weights(
    weights: &Qwen4Weights,
    config: &Qwen4TextConfig,
    runtime: &OffloadRuntime,
) -> Result<(), ModelError> {
    let hidden =
        u32::try_from(config.hidden_size).map_err(|_| config_msg("hidden_size exceeds u32"))?;
    let intermediate = u32::try_from(config.moe_intermediate_size)
        .map_err(|_| config_msg("moe_intermediate_size exceeds u32"))?;
    let two_intermediate = intermediate
        .checked_mul(2)
        .ok_or_else(|| config_msg("2 * moe_intermediate_size exceeds u32"))?;
    let store_len = runtime.store.len_bytes();
    if runtime.layer_formats.len() != config.num_hidden_layers {
        return Err(weights_msg(format!(
            "expert offload runtime has {} layer formats, expected {}",
            runtime.layer_formats.len(),
            config.num_hidden_layers
        )));
    }
    if weights.layers.len() != config.num_hidden_layers {
        return Err(backend_msg(format!(
            "model has {} layers, expected {}",
            weights.layers.len(),
            config.num_hidden_layers
        )));
    }
    for (layer_idx, layer) in weights.layers.iter().enumerate() {
        let descriptors = match &layer.moe.experts {
            RoutedExperts::Offloaded { experts } => experts,
            RoutedExperts::Resident { .. } => {
                return Err(backend_msg(format!(
                    "layer {layer_idx} has resident routed experts with offload active"
                )));
            }
        };
        if descriptors.len() != config.num_experts {
            return Err(weights_msg(format!(
                "layer {layer_idx} has {} experts, expected {}",
                descriptors.len(),
                config.num_experts
            )));
        }
        let formats = runtime.layer_formats[layer_idx];
        for (expert_idx, descriptor) in descriptors.iter().enumerate() {
            validate_location(
                &descriptor.gate_up,
                formats.gate_up,
                two_intermediate,
                hidden,
                store_len,
                layer_idx,
                expert_idx,
                "gate_up",
            )?;
            validate_location(
                &descriptor.down,
                formats.down,
                hidden,
                intermediate,
                store_len,
                layer_idx,
                expert_idx,
                "down",
            )?;
        }
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
fn validate_location(
    location: &MatrixLocation,
    format: MatrixFormat,
    rows: u32,
    cols: u32,
    store_len: u64,
    layer_idx: usize,
    expert_idx: usize,
    which: &str,
) -> Result<(), ModelError> {
    if location.format != format || location.rows != rows || location.cols != cols {
        return Err(weights_msg(format!(
            "layer {layer_idx} expert {expert_idx} {which} layout {:?} [{}x{}] != {format:?} [{rows}x{cols}]",
            location.format, location.rows, location.cols
        )));
    }
    let (expected_data, expected_scales) = format.byte_lengths(u64::from(rows), u64::from(cols))?;
    if location.data.len != expected_data || location.scales.len != expected_scales {
        return Err(weights_msg(format!(
            "layer {layer_idx} expert {expert_idx} {which} segment lengths mismatch"
        )));
    }
    for segment in [location.data, location.scales] {
        let end = segment
            .end()
            .ok_or_else(|| weights_msg("expert store segment range overflows u64"))?;
        if end > store_len {
            return Err(weights_msg(format!(
                "layer {layer_idx} expert {expert_idx} {which} ends at {end} > store {store_len}"
            )));
        }
    }
    Ok(())
}

pub(crate) fn run_offloaded_moe(
    env: &ForwardEnv<'_>,
    layer_idx: usize,
    moe: &MoeWeights,
    offloaded_experts: &[OffloadedExpert],
    runtime: &mut OffloadRuntime,
    hidden_in: &Buffer,
    out: &Buffer,
) -> Result<(), ModelError> {
    let hidden = runtime.hidden_size;
    let intermediate = runtime.intermediate_size;
    let experts = runtime.num_experts;
    let top_k = runtime.top_k;
    let pool_format = runtime.pool_format;
    if env.config.hidden_size != hidden
        || env.config.moe_intermediate_size != intermediate
        || env.config.num_experts != experts
        || env.config.num_experts_per_tok != top_k
    {
        return Err(backend_msg(
            "expert offload runtime geometry does not match model config",
        ));
    }
    if offloaded_experts.len() != experts {
        return Err(backend_msg(format!(
            "decoder layer {layer_idx} has {} offloaded experts, expected {experts}",
            offloaded_experts.len()
        )));
    }
    if layer_idx >= runtime.layers.len() {
        return Err(backend_msg(format!(
            "decoder layer {layer_idx} is outside offload layer count {}",
            runtime.layers.len()
        )));
    }
    let tokens = usize::try_from(env.token_count).map_err(|_| backend_msg("tokens > usize"))?;
    let prefetch_batch_limit = runtime.prefetch_batch_limit;
    let OffloadRuntime {
        store,
        pool,
        cache,
        stats,
        scratch,
        fallback,
        upload,
        prefetch,
        layers,
        ..
    } = runtime;
    let pool = pool
        .as_ref()
        .ok_or_else(|| backend_msg("expert pool unavailable"))?;
    let scratch = ensure_scratch(scratch, env.ctx, tokens, top_k, experts)?;
    let OffloadScratch {
        route,
        route_host,
        selected_idx,
        selected_prob,
        selected_flags,
        pinned,
        missing,
        expert_slots,
        expert_slots_host,
        expert_slots_bytes,
        ..
    } = scratch;
    let hidden_u64 = dim_u64(hidden, "hidden_size")?;
    let experts_u64 = dim_u64(experts, "num_experts")?;
    let top_k_u64 = dim_u64(top_k, "top_k")?;
    let tokens_u64 = env.token_count;
    let route_len = tokens
        .checked_mul(top_k)
        .ok_or_else(|| backend_msg("route selection count overflows"))?;
    let route_len_u64 =
        u64::try_from(route_len).map_err(|_| backend_msg("route selection count exceeds u64"))?;
    let route_bytes_len = route_len
        .checked_mul(4)
        .ok_or_else(|| backend_msg("route byte size overflows"))?;
    let prob_offset =
        u64::try_from(route_bytes_len).map_err(|_| backend_msg("route byte offset exceeds u64"))?;
    let combined_len = route_bytes_len
        .checked_mul(2)
        .ok_or_else(|| backend_msg("combined route byte size overflows"))?;
    if combined_len as u64 > route.len() {
        return Err(backend_msg(format!(
            "combined route copy of {combined_len} bytes exceeds buffer length {}",
            route.len()
        )));
    }
    let views = route_views(route, tokens_u64, top_k_u64, prob_offset)?;
    env.ctx
        .moe_route(
            env.stream,
            &MoeRouteArgs {
                hidden: dense_view(hidden_in, env.dtype, &[tokens_u64, hidden_u64])?,
                router_weight: &moe.router,
                selected_idx: views.idx,
                selected_prob: views.prob,
                num_experts: dim_u32(experts, "num_experts")?,
                top_k: dim_u32(top_k, "top_k")?,
                hidden_size: dim_u32(hidden, "hidden_size")?,
                norm_topk_prob: env.config.norm_topk_prob,
            },
        )
        .map_err(backend_error)?;
    // All-resident fast path: every expert of this layer is cached, so route
    // selection and expert slots need no host sync at all.
    if layers
        .get(layer_idx)
        .is_some_and(|layer| layer.is_full(experts))
    {
        let layer = layers.get(layer_idx).ok_or_else(|| {
            backend_msg(format!("decoder layer {layer_idx} residency state missing"))
        })?;
        let slots_buf = layer.slots_buf().ok_or_else(|| {
            backend_msg(format!("decoder layer {layer_idx} slots buffer missing"))
        })?;
        let views = route_views(route, tokens_u64, top_k_u64, prob_offset)?;
        env.ctx
            .moe_forward_cached(
                env.stream,
                &MoeForwardCachedArgs {
                    hidden: dense_view(hidden_in, env.dtype, &[tokens_u64, hidden_u64])?,
                    out: dense_view(out, env.dtype, &[tokens_u64, hidden_u64])?,
                    selected_idx: views.idx,
                    selected_prob: views.prob,
                    expert_slots: dense_view(slots_buf, KESTREL_DTYPE_UINT32, &[experts_u64])?,
                    pool,
                    shared_gate_up: Some(&moe.shared_gate_up),
                    shared_down: Some(&moe.shared_down),
                    shared_gate_weight: Some(&moe.shared_gate_weight),
                    num_experts: dim_u32(experts, "num_experts")?,
                    top_k: dim_u32(top_k, "top_k")?,
                    moe_intermediate_size: dim_u32(intermediate, "moe_intermediate_size")?,
                    shared_intermediate_size: dim_u32(
                        env.config.shared_expert_intermediate_size,
                        "shared_expert_intermediate_size",
                    )?,
                    hidden_size: dim_u32(hidden, "hidden_size")?,
                },
            )
            .map_err(backend_error)?;
        stats.hits = stats.hits.saturating_add(route_len_u64);
        stats.resident_slots = cache.occupied();
        return Ok(());
    }
    {
        let route_host_len = route_host.len();
        let combined = route_host.get_mut(..combined_len).ok_or_else(|| {
            backend_msg(format!(
                "route host buffer {route_host_len} bytes is smaller than combined route bytes {combined_len}"
            ))
        })?;
        env.ctx
            .copy_d2h(env.stream, route, 0, combined)
            .map_err(backend_error)?;
    }
    let (idx_bytes, prob_bytes) = route_host[..combined_len].split_at(route_bytes_len);
    decode_u32_ne_into(idx_bytes, route_len, "u32", selected_idx)?;
    decode_f32_ne_into(prob_bytes, route_len, "f32", selected_prob)?;
    for (position, &expert) in selected_idx.iter().enumerate() {
        if expert as usize >= experts {
            return Err(backend_msg(format!(
                "expert {expert}@{position} >= {experts}"
            )));
        }
    }
    selected_flags.fill(false);
    for &expert in selected_idx.iter() {
        selected_flags[expert as usize] = true;
    }
    pinned.clear();
    for (expert, &selected) in selected_flags.iter().enumerate() {
        if selected {
            pinned.insert(ExpertKey::new(layer_idx, expert));
        }
    }
    for entries in missing.iter_mut() {
        entries.clear();
    }
    populate_expert_slots(
        layer_idx,
        offloaded_experts,
        selected_flags.as_slice(),
        pinned,
        cache,
        layers,
        stats,
        store,
        prefetch,
        prefetch_batch_limit,
        expert_slots_host,
        |requests| {
            upload::upload_expert_batch(pool, env.stream, pool_format, layer_idx, requests, upload)
        },
    )?;
    for (dst, &slot) in expert_slots_bytes
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(expert_slots_host.iter())
    {
        *dst = slot.to_ne_bytes();
    }
    if expert_slots_bytes.len() as u64 > expert_slots.len() {
        return Err(backend_msg(format!(
            "expert slots copy of {} bytes exceeds buffer length {}",
            expert_slots_bytes.len(),
            expert_slots.len()
        )));
    }
    env.ctx
        .copy_h2d(env.stream, expert_slots_bytes, expert_slots, 0)
        .map_err(backend_error)?;
    let views = route_views(route, tokens_u64, top_k_u64, prob_offset)?;
    env.ctx
        .moe_forward_cached(
            env.stream,
            &MoeForwardCachedArgs {
                hidden: dense_view(hidden_in, env.dtype, &[tokens_u64, hidden_u64])?,
                out: dense_view(out, env.dtype, &[tokens_u64, hidden_u64])?,
                selected_idx: views.idx,
                selected_prob: views.prob,
                expert_slots: dense_view(expert_slots, KESTREL_DTYPE_UINT32, &[experts_u64])?,
                pool,
                shared_gate_up: Some(&moe.shared_gate_up),
                shared_down: Some(&moe.shared_down),
                shared_gate_weight: Some(&moe.shared_gate_weight),
                num_experts: dim_u32(experts, "num_experts")?,
                top_k: dim_u32(top_k, "top_k")?,
                moe_intermediate_size: dim_u32(intermediate, "moe_intermediate_size")?,
                shared_intermediate_size: dim_u32(
                    env.config.shared_expert_intermediate_size,
                    "shared_expert_intermediate_size",
                )?,
                hidden_size: dim_u32(hidden, "hidden_size")?,
            },
        )
        .map_err(backend_error)?;
    let mut any_missing = false;
    for token in 0..tokens {
        let base = token * top_k;
        for rank in 0..top_k {
            let index = base + rank;
            let expert = selected_idx[index] as usize;
            if expert_slots_host[expert] == u32::MAX {
                missing[expert].push((token, selected_prob[index]));
                any_missing = true;
            }
        }
    }
    if any_missing {
        run_cpu_fallback(
            env,
            hidden_in,
            out,
            tokens,
            hidden,
            intermediate,
            offloaded_experts,
            missing,
            &*store,
            stats,
            fallback,
        )?;
    }
    let needs_slot_upload = layers
        .get(layer_idx)
        .is_some_and(|layer| layer.needs_slots_upload(experts));
    if needs_slot_upload {
        for (expert, slot_out) in expert_slots_host.iter_mut().enumerate() {
            let key = ExpertKey::new(layer_idx, expert);
            let slot = cache.lookup(key).ok_or_else(|| {
                backend_msg(format!(
                    "layer {layer_idx} expert {expert} missing from full cache"
                ))
            })?;
            *slot_out = slot_u32(slot)?;
        }
        for (dst, &slot) in expert_slots_bytes
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(expert_slots_host.iter())
        {
            *dst = slot.to_ne_bytes();
        }
        let slots_bytes_len = u64::try_from(expert_slots_bytes.len())
            .map_err(|_| backend_msg("expert slots byte length exceeds u64"))?;
        let layer = layers.get_mut(layer_idx).ok_or_else(|| {
            backend_msg(format!("decoder layer {layer_idx} residency state missing"))
        })?;
        if layer.slots_buf().is_none() {
            let buffer = env
                .ctx
                .alloc_buffer(slots_bytes_len)
                .map_err(backend_error)?;
            layer.set_slots_buf(buffer);
        }
        let slots_buf = layer.slots_buf().ok_or_else(|| {
            backend_msg(format!("decoder layer {layer_idx} slots buffer missing"))
        })?;
        env.ctx
            .copy_h2d(env.stream, expert_slots_bytes, slots_buf, 0)
            .map_err(backend_error)?;
        layer.mark_slots_ready();
    }
    stats.resident_slots = cache.occupied();
    Ok(())
}

fn ensure_scratch<'a>(
    scratch: &'a mut Option<OffloadScratch>,
    ctx: &Context,
    tokens: usize,
    top_k: usize,
    experts: usize,
) -> Result<&'a mut OffloadScratch, ModelError> {
    let reusable = scratch.as_ref().is_some_and(|existing| {
        existing.token_capacity >= tokens && existing.expert_slots_host.len() == experts
    });
    if !reusable {
        let capacity = tokens.max(1);
        let capacity_u64 = to_u64(capacity, "token capacity")?;
        let top_k_u64 = to_u64(top_k, "top_k")?;
        let capacity_route_len = capacity_u64
            .checked_mul(top_k_u64)
            .ok_or_else(|| backend_msg("route capacity overflows u64"))?;
        let capacity_route_bytes = capacity_route_len
            .checked_mul(4)
            .ok_or_else(|| backend_msg("route byte size overflows u64"))?;
        let route_total = capacity_route_bytes
            .checked_mul(2)
            .ok_or_else(|| backend_msg("combined route byte size overflows u64"))?;
        let slots_bytes = to_u64(experts, "experts")?
            .checked_mul(4)
            .ok_or_else(|| backend_msg("expert slots byte size overflows u64"))?;
        let route = ctx.alloc_buffer(route_total).map_err(backend_error)?;
        let expert_slots = ctx.alloc_buffer(slots_bytes).map_err(backend_error)?;
        let route_host_len = usize::try_from(route_total)
            .map_err(|_| backend_msg("route host byte size > usize"))?;
        let route_len = usize::try_from(capacity_route_len)
            .map_err(|_| backend_msg("route selection count > usize"))?;
        let slots_host_bytes = usize::try_from(slots_bytes)
            .map_err(|_| backend_msg("expert slots byte size > usize"))?;
        *scratch = Some(OffloadScratch {
            token_capacity: capacity,
            route,
            route_host: vec![0u8; route_host_len],
            selected_idx: Vec::with_capacity(route_len),
            selected_prob: Vec::with_capacity(route_len),
            selected_flags: vec![false; experts],
            pinned: HashSet::with_capacity(experts),
            missing: vec![Vec::new(); experts],
            expert_slots,
            expert_slots_host: vec![u32::MAX; experts],
            expert_slots_bytes: vec![0u8; slots_host_bytes],
        });
    }
    scratch
        .as_mut()
        .ok_or_else(|| backend_msg("expert offload scratch missing"))
}

fn decode_ne_into<T>(
    bytes: &[u8],
    expected: usize,
    what: &str,
    out: &mut Vec<T>,
    decode: impl Fn([u8; 4]) -> T,
) -> Result<(), ModelError> {
    let expected_bytes = expected
        .checked_mul(4)
        .ok_or_else(|| backend_msg(format!("{what} decode byte count overflows")))?;
    if bytes.len() != expected_bytes {
        return Err(backend_msg(format!(
            "{what} decode expected {expected_bytes} bytes, got {}",
            bytes.len()
        )));
    }
    out.clear();
    if out.capacity() < expected {
        out.try_reserve_exact(expected)
            .map_err(|_| backend_msg(format!("failed to allocate {what} decode buffer")))?;
    }
    for chunk in bytes.as_chunks::<4>().0 {
        out.push(decode(*chunk));
    }
    Ok(())
}

fn decode_u32_ne_into(
    bytes: &[u8],
    expected: usize,
    what: &str,
    out: &mut Vec<u32>,
) -> Result<(), ModelError> {
    decode_ne_into(bytes, expected, what, out, u32::from_ne_bytes)
}

fn decode_f32_ne_into(
    bytes: &[u8],
    expected: usize,
    what: &str,
    out: &mut Vec<f32>,
) -> Result<(), ModelError> {
    decode_ne_into(bytes, expected, what, out, f32::from_ne_bytes)
}

fn to_u64(value: usize, what: &str) -> Result<u64, ModelError> {
    u64::try_from(value).map_err(|_| config_msg(format!("{what} exceeds u64")))
}
