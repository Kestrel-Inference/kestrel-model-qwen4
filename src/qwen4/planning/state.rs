// SPDX-License-Identifier: Apache-2.0

//! Per-state-slot and total Qwen4 recurrent/convolution state estimators.

use super::super::config::{Qwen4LayerKind, Qwen4TextConfig};
use super::super::state::SlotStateLayout;
use super::weights_helpers::{checked_add, to_u64};
use crate::ModelError;
use crate::validate::compute_elem_size;

/// Total mutable state bytes for one Qwen4 state slot across all decoder
/// layers: GDN conv (compute dtype) + GDN SSM (F32), QSA pooled/tail (compute
/// dtype) + tail group position (F32), and PLE conv (compute dtype).
pub fn estimate_qwen4_state_slot_bytes(
    config: &Qwen4TextConfig,
    compute_dtype: u32,
    max_context: usize,
) -> Result<u64, ModelError> {
    if max_context == 0 {
        return Err(ModelError::Config(
            "max_context must be positive, got 0".to_string(),
        ));
    }
    let elem_size = compute_elem_size(compute_dtype)?;
    let layout = SlotStateLayout::new(config, elem_size, max_context)?;
    let mut total = 0u64;
    for layer_idx in 0..config.num_hidden_layers {
        match config.layer_kind(layer_idx) {
            Some(Qwen4LayerKind::LinearAttention) => {
                total = checked_add(total, layout.gdn_conv, "Qwen4 state slot bytes")?;
                total = checked_add(total, layout.gdn_ssm, "Qwen4 state slot bytes")?;
            }
            Some(Qwen4LayerKind::IndexedAttention) => {
                total = checked_add(total, layout.index_pooled, "Qwen4 state slot bytes")?;
                total = checked_add(total, layout.index_tail, "Qwen4 state slot bytes")?;
                total = checked_add(total, layout.index_tail_pos, "Qwen4 state slot bytes")?;
            }
            None => {
                return Err(ModelError::Config(format!(
                    "missing layer kind for layer {layer_idx}"
                )));
            }
        }
        if config.is_ple_layer(layer_idx) {
            total = checked_add(total, layout.ple_conv, "Qwen4 state slot bytes")?;
        }
    }
    Ok(total)
}

/// Total mutable state bytes for `total_state_slots` Qwen4 state slots
/// (active slots plus prefix-cache snapshot slots).
pub fn estimate_qwen4_state_bytes(
    config: &Qwen4TextConfig,
    compute_dtype: u32,
    max_context: usize,
    total_state_slots: usize,
) -> Result<u64, ModelError> {
    let slot_bytes = estimate_qwen4_state_slot_bytes(config, compute_dtype, max_context)?;
    let slots = to_u64(total_state_slots, "total_state_slots")?;
    slot_bytes
        .checked_mul(slots)
        .ok_or_else(|| ModelError::Weights("Qwen4 state bytes overflow u64".to_string()))
}
