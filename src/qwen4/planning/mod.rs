// SPDX-License-Identifier: Apache-2.0

//! Prepared target weights and state plus all persistent draft allocations.
//! Target KV pages and transient target workspaces are budgeted separately.
mod state;
mod vision;
mod weights;
mod weights_helpers;

pub use state::{estimate_qwen4_state_bytes, estimate_qwen4_state_slot_bytes};
pub use weights::{
    Qwen4WeightBreakdown, estimate_qwen4_weight_breakdown, estimate_qwen4_weight_bytes,
};

use super::draft::{DraftPlan, draft_error};

use super::config::{Qwen4LayerKind, Qwen4TextConfig};
use crate::ModelError;

/// Number of decoder layers that allocate KV cache (full/indexed attention
/// layers; linear-attention layers carry recurrent state instead).
pub fn full_attention_layer_count(config: &Qwen4TextConfig) -> usize {
    config
        .layer_types
        .iter()
        .filter(|&&kind| kind == Qwen4LayerKind::IndexedAttention)
        .count()
}

/// Prepared target/draft byte breakdown used by load planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4DeviceEstimate {
    pub target_weight_bytes: u64,
    pub target_state_bytes: u64,
    pub draft_weight_bytes: u64,
    pub draft_state_bytes: u64,
    pub draft_workspace_bytes: u64,
}

impl Qwen4DeviceEstimate {
    pub fn total_weight_bytes(&self) -> u64 {
        self.target_weight_bytes + self.draft_weight_bytes
    }

    pub fn fixed_overhead_bytes(&self) -> u64 {
        self.target_state_bytes + self.draft_state_bytes + self.draft_workspace_bytes
    }

    pub fn total_device_bytes(&self) -> u64 {
        self.total_weight_bytes() + self.fixed_overhead_bytes()
    }
}

/// Combines the selected target weight budget with fixed state and draft allocations.
pub fn estimate_residency(
    config: &Qwen4TextConfig,
    compute_dtype: u32,
    max_context: usize,
    total_state_slots: usize,
    draft: Option<&DraftPlan>,
    target_weight_bytes: u64,
) -> Result<Qwen4DeviceEstimate, ModelError> {
    let target_state_bytes =
        estimate_qwen4_state_bytes(config, compute_dtype, max_context, total_state_slots)?;
    let (draft_weight_bytes, draft_state_bytes, draft_workspace_bytes) = match draft {
        None => (0, 0, 0),
        Some(plan) => (
            kestrel_dflash2::estimate_weight_bytes(&plan.config, compute_dtype, plan.options)
                .map_err(draft_error)?,
            kestrel_dflash2::estimate_state_bytes(&plan.config, compute_dtype, total_state_slots)
                .map_err(draft_error)?,
            kestrel_dflash2::estimate_workspace_bytes(&plan.config, compute_dtype, max_context)
                .map_err(draft_error)?,
        ),
    };
    let weight_total = target_weight_bytes
        .checked_add(draft_weight_bytes)
        .ok_or_else(|| ModelError::Weights("Qwen4 weight estimate overflows u64".to_string()))?;
    let state_total = target_state_bytes
        .checked_add(draft_state_bytes)
        .and_then(|bytes| bytes.checked_add(draft_workspace_bytes))
        .ok_or_else(|| ModelError::Weights("Qwen4 state estimate overflows u64".to_string()))?;
    weight_total
        .checked_add(state_total)
        .ok_or_else(|| ModelError::Weights("Qwen4 device estimate overflows u64".to_string()))?;
    Ok(Qwen4DeviceEstimate {
        target_weight_bytes,
        target_state_bytes,
        draft_weight_bytes,
        draft_state_bytes,
        draft_workspace_bytes,
    })
}

#[cfg(test)]
mod tests;
