// SPDX-License-Identifier: Apache-2.0

//! Per-state-slot recurrent state snapshot/restore for speculative rollback.
//!
//! Qwen4 mutates per-slot recurrent state across forward passes: GDN
//! `conv_state`/`ssm_state`, QSA indexer `pooled_keys`/`tail_keys`/
//! `tail_group_start_pos`, PLE `conv_state`, and host-side `ple_history`.
//! Shadow buffers and PLE history clones are allocated lazily on the first
//! snapshot and reused; restore copies back only the requested slot.
//!
//! Per-layer `k_cache`/`v_cache` are indexed by KV block slots rather than
//! state slots and do not need rollback: attention is bounded by `seq_lens`,
//! and the next forward at the rolled-back sequence length overwrites any
//! rejected `slot_mapping` entries before they can be read.

use kestrel_backend::{Buffer, Context, Stream};

use super::model::Qwen4Model;
use super::state::{
    AttentionWeights, LayerWeights, Qwen4Weights, SlotStateLayout, copy_state_slot,
    validate_state_slot, zero_state_slot,
};
use crate::ModelError;
use crate::device;
use crate::error::backend_error;

#[derive(Default)]
struct LayerShadowState {
    gdn_conv: Option<Buffer>,
    gdn_ssm: Option<Buffer>,
    index_pooled: Option<Buffer>,
    index_tail: Option<Buffer>,
    index_tail_pos: Option<Buffer>,
    ple_conv: Option<Buffer>,
}

pub(super) struct RollbackState {
    valid: Vec<bool>,
    layers: Vec<LayerShadowState>,
    ple_history: Vec<Vec<u32>>,
}

impl RollbackState {
    fn allocate(
        ctx: &Context,
        weights: &Qwen4Weights,
        layout: &SlotStateLayout,
        active_state_slots: usize,
    ) -> Result<Self, ModelError> {
        let active_slots = device::to_u64(active_state_slots, "active_state_slots")?;
        let shadow_bytes = |slot_bytes: u64, label: &str| -> Result<u64, ModelError> {
            device::checked_mul(active_slots, slot_bytes, label)
        };
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(weights.layers.len())
            .map_err(|_| {
                ModelError::Backend("failed to reserve rollback shadow layers".to_string())
            })?;
        for layer in &weights.layers {
            let mut shadow = LayerShadowState::default();
            match &layer.attention {
                AttentionWeights::Linear(_) => {
                    shadow.gdn_conv = Some(
                        ctx.alloc_buffer(shadow_bytes(layout.gdn_conv, "gdn conv shadow")?)
                            .map_err(backend_error)?,
                    );
                    shadow.gdn_ssm = Some(
                        ctx.alloc_buffer(shadow_bytes(layout.gdn_ssm, "gdn ssm shadow")?)
                            .map_err(backend_error)?,
                    );
                }
                AttentionWeights::Indexed(_) => {
                    shadow.index_pooled = Some(
                        ctx.alloc_buffer(shadow_bytes(
                            layout.index_pooled,
                            "indexer pooled shadow",
                        )?)
                        .map_err(backend_error)?,
                    );
                    shadow.index_tail = Some(
                        ctx.alloc_buffer(shadow_bytes(layout.index_tail, "indexer tail shadow")?)
                            .map_err(backend_error)?,
                    );
                    shadow.index_tail_pos = Some(
                        ctx.alloc_buffer(shadow_bytes(
                            layout.index_tail_pos,
                            "indexer tail pos shadow",
                        )?)
                        .map_err(backend_error)?,
                    );
                }
            }
            if layer.ple.is_some() {
                shadow.ple_conv = Some(
                    ctx.alloc_buffer(shadow_bytes(layout.ple_conv, "PLE conv shadow")?)
                        .map_err(backend_error)?,
                );
            }
            layers.push(shadow);
        }
        let ple_history = (0..active_state_slots).map(|_| Vec::new()).collect();
        let valid = vec![false; active_state_slots];
        Ok(Self {
            valid,
            layers,
            ple_history,
        })
    }

    pub(super) fn invalidate_slot(&mut self, slot: usize) {
        if let Some(valid) = self.valid.get_mut(slot) {
            *valid = false;
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
fn copy_layer_state(
    ctx: &Context,
    stream: &Stream,
    layer: &LayerWeights,
    shadow: &LayerShadowState,
    slot: u64,
    layout: &SlotStateLayout,
    to_shadow: bool,
) -> Result<(), ModelError> {
    let copy = |dst: &Buffer, src: &Buffer, bytes: u64, label: &str| -> Result<(), ModelError> {
        copy_state_slot(ctx, stream, dst, slot, src, slot, bytes, label)
    };
    match &layer.attention {
        AttentionWeights::Linear(linear) => {
            let conv_shadow = shadow.gdn_conv.as_ref().ok_or_else(|| {
                ModelError::Backend("rollback shadow is missing GDN conv state".to_string())
            })?;
            let ssm_shadow = shadow.gdn_ssm.as_ref().ok_or_else(|| {
                ModelError::Backend("rollback shadow is missing GDN ssm state".to_string())
            })?;
            if to_shadow {
                copy(conv_shadow, &linear.conv_state, layout.gdn_conv, "gdn conv")?;
                copy(ssm_shadow, &linear.ssm_state, layout.gdn_ssm, "gdn ssm")?;
            } else {
                copy(&linear.conv_state, conv_shadow, layout.gdn_conv, "gdn conv")?;
                copy(&linear.ssm_state, ssm_shadow, layout.gdn_ssm, "gdn ssm")?;
            }
        }
        AttentionWeights::Indexed(attention) => {
            let pooled_shadow = shadow.index_pooled.as_ref().ok_or_else(|| {
                ModelError::Backend("rollback shadow is missing indexer pooled state".to_string())
            })?;
            let tail_shadow = shadow.index_tail.as_ref().ok_or_else(|| {
                ModelError::Backend("rollback shadow is missing indexer tail state".to_string())
            })?;
            let tail_pos_shadow = shadow.index_tail_pos.as_ref().ok_or_else(|| {
                ModelError::Backend("rollback shadow is missing indexer tail pos".to_string())
            })?;
            if to_shadow {
                copy(
                    pooled_shadow,
                    &attention.index_pooled_keys,
                    layout.index_pooled,
                    "indexer pooled",
                )?;
                copy(
                    tail_shadow,
                    &attention.index_tail_keys,
                    layout.index_tail,
                    "indexer tail",
                )?;
                copy(
                    tail_pos_shadow,
                    &attention.index_tail_group_start_pos,
                    layout.index_tail_pos,
                    "indexer tail pos",
                )?;
            } else {
                copy(
                    &attention.index_pooled_keys,
                    pooled_shadow,
                    layout.index_pooled,
                    "indexer pooled",
                )?;
                copy(
                    &attention.index_tail_keys,
                    tail_shadow,
                    layout.index_tail,
                    "indexer tail",
                )?;
                copy(
                    &attention.index_tail_group_start_pos,
                    tail_pos_shadow,
                    layout.index_tail_pos,
                    "indexer tail pos",
                )?;
            }
        }
    }
    if let Some(ple) = &layer.ple {
        let ple_shadow = shadow.ple_conv.as_ref().ok_or_else(|| {
            ModelError::Backend("rollback shadow is missing PLE conv state".to_string())
        })?;
        if to_shadow {
            copy(ple_shadow, &ple.conv_state, layout.ple_conv, "PLE conv")?;
        } else {
            copy(&ple.conv_state, ple_shadow, layout.ple_conv, "PLE conv")?;
        }
    }
    Ok(())
}

fn clear_layer_shadow(
    ctx: &Context,
    stream: &Stream,
    shadow: &LayerShadowState,
    slot: u64,
    layout: &SlotStateLayout,
) -> Result<(), ModelError> {
    if let Some(buffer) = &shadow.gdn_conv {
        zero_state_slot(
            ctx,
            stream,
            buffer,
            slot,
            layout.gdn_conv,
            "gdn conv shadow",
        )?;
    }
    if let Some(buffer) = &shadow.gdn_ssm {
        zero_state_slot(ctx, stream, buffer, slot, layout.gdn_ssm, "gdn ssm shadow")?;
    }
    if let Some(buffer) = &shadow.index_pooled {
        zero_state_slot(
            ctx,
            stream,
            buffer,
            slot,
            layout.index_pooled,
            "indexer pooled shadow",
        )?;
    }
    if let Some(buffer) = &shadow.index_tail {
        zero_state_slot(
            ctx,
            stream,
            buffer,
            slot,
            layout.index_tail,
            "indexer tail shadow",
        )?;
    }
    if let Some(buffer) = &shadow.index_tail_pos {
        zero_state_slot(
            ctx,
            stream,
            buffer,
            slot,
            layout.index_tail_pos,
            "indexer tail pos shadow",
        )?;
    }
    if let Some(buffer) = &shadow.ple_conv {
        zero_state_slot(
            ctx,
            stream,
            buffer,
            slot,
            layout.ple_conv,
            "PLE conv shadow",
        )?;
    }
    Ok(())
}

pub(super) fn copy_history_slot(
    target: &mut Vec<u32>,
    source: &[u32],
    label: &str,
) -> Result<(), ModelError> {
    if target.len() == source.len() {
        target.copy_from_slice(source);
        return Ok(());
    }
    target.clear();
    target
        .try_reserve_exact(source.len())
        .map_err(|_| ModelError::Backend(format!("failed to allocate {label} PLE history")))?;
    target.extend_from_slice(source);
    Ok(())
}

pub(super) fn snapshot_state_slot(
    model: &mut Qwen4Model,
    ctx: &Context,
    stream: &Stream,
    slot: usize,
) -> Result<(), ModelError> {
    let active_state_slots = model.active_state_slots;
    let Qwen4Model {
        config,
        elem_size,
        max_context,
        weights,
        ple_history,
        rollback,
        ..
    } = model;
    let slot_u64 = validate_state_slot(slot, active_state_slots)?;
    let layout = SlotStateLayout::new(config, *elem_size, *max_context)?;
    if rollback.is_none() {
        *rollback = Some(RollbackState::allocate(
            ctx,
            weights,
            &layout,
            active_state_slots,
        )?);
    }
    let shadows = rollback
        .as_mut()
        .ok_or_else(|| ModelError::Backend("rollback shadow was not allocated".to_string()))?;
    if shadows.layers.len() != weights.layers.len() {
        return Err(ModelError::Backend(
            "rollback shadow layer count does not match model layers".to_string(),
        ));
    }
    for (layer, shadow) in weights.layers.iter().zip(shadows.layers.iter()) {
        copy_layer_state(ctx, stream, layer, shadow, slot_u64, &layout, true)?;
    }
    let live_history = ple_history
        .get(slot)
        .ok_or_else(|| ModelError::Backend(format!("PLE history slot {slot} is missing")))?;
    let shadow_history = shadows.ple_history.get_mut(slot).ok_or_else(|| {
        ModelError::Backend(format!("rollback PLE history slot {slot} is missing"))
    })?;
    copy_history_slot(shadow_history, live_history, "rollback")?;
    let valid = shadows
        .valid
        .get_mut(slot)
        .ok_or_else(|| ModelError::Backend(format!("rollback slot {slot} is missing")))?;
    *valid = true;
    stream.sync().map_err(backend_error)?;
    Ok(())
}

pub(super) fn restore_state_slot(
    model: &mut Qwen4Model,
    ctx: &Context,
    stream: &Stream,
    slot: usize,
) -> Result<(), ModelError> {
    let active_state_slots = model.active_state_slots;
    let Qwen4Model {
        config,
        elem_size,
        max_context,
        weights,
        ple_history,
        rollback,
        ..
    } = model;
    let slot_u64 = validate_state_slot(slot, active_state_slots)?;
    let layout = SlotStateLayout::new(config, *elem_size, *max_context)?;
    let shadows = rollback.as_mut().ok_or_else(|| {
        ModelError::InvalidInput(format!("state slot {slot} has no rollback snapshot"))
    })?;
    if !shadows.valid.get(slot).copied().unwrap_or(false) {
        return Err(ModelError::InvalidInput(format!(
            "state slot {slot} has no rollback snapshot"
        )));
    }
    if shadows.layers.len() != weights.layers.len() {
        return Err(ModelError::Backend(
            "rollback shadow layer count does not match model layers".to_string(),
        ));
    }
    for (layer, shadow) in weights.layers.iter().zip(shadows.layers.iter()) {
        copy_layer_state(ctx, stream, layer, shadow, slot_u64, &layout, false)?;
    }
    let shadow_history = shadows.ple_history.get(slot).ok_or_else(|| {
        ModelError::Backend(format!("rollback PLE history slot {slot} is missing"))
    })?;
    let live_history = ple_history
        .get_mut(slot)
        .ok_or_else(|| ModelError::Backend(format!("PLE history slot {slot} is missing")))?;
    copy_history_slot(live_history, shadow_history, "model")?;
    stream.sync().map_err(backend_error)?;
    Ok(())
}

pub(super) fn clear_shadow_slot(
    model: &mut Qwen4Model,
    ctx: &Context,
    stream: &Stream,
    slot: usize,
    layout: &SlotStateLayout,
) -> Result<(), ModelError> {
    let Some(shadows) = model.rollback.as_mut() else {
        return Ok(());
    };
    let slot_u64 = validate_state_slot(slot, model.active_state_slots)?;
    for shadow in &shadows.layers {
        clear_layer_shadow(ctx, stream, shadow, slot_u64, layout)?;
    }
    if let Some(history) = shadows.ple_history.get_mut(slot) {
        history.clear();
    }
    if let Some(valid) = shadows.valid.get_mut(slot) {
        *valid = false;
    }
    Ok(())
}
