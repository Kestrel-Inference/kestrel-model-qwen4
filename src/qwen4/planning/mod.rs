// SPDX-License-Identifier: Apache-2.0

//! Backend-neutral Qwen4-MoE and DFlash2 prepared-memory estimators.
//!
//! The estimators mirror the device allocations performed by the host loaders
//! and `SlotStateLayout` without loading any tensor data: prepared matrices
//! follow `options.dense` / `options.experts` (device plugins prepare dense
//! float matrices as F32, INT8 per-channel, INT4 group-32), buffers follow the
//! compute dtype except explicitly F32 buffers, and the host-only PLE n-gram
//! table, paged KV cache, and forward workspaces are excluded. Post-load VRAM
//! guards remain enabled to catch backend-specific fragmentation or extra
//! workspace allocations.

mod dflash;
mod state;
mod vision;
mod weights;
mod weights_helpers;

pub use dflash::{
    estimate_dflash2_state_bytes, estimate_dflash2_state_slot_bytes, estimate_dflash2_weight_bytes,
    estimate_dflash2_weight_bytes_with_options,
};
pub use state::{estimate_qwen4_state_bytes, estimate_qwen4_state_slot_bytes};
pub use weights::{
    Qwen4WeightBreakdown, estimate_qwen4_weight_breakdown, estimate_qwen4_weight_bytes,
};

use kestrel_dflash2::DraftConfig;
use kestrel_weights::WeightReader;

use super::config::{Qwen4LayerKind, Qwen4TextConfig};
use super::options::Qwen4LoadOptions;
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
}

impl Qwen4DeviceEstimate {
    pub fn total_weight_bytes(&self) -> u64 {
        self.target_weight_bytes + self.draft_weight_bytes
    }

    pub fn fixed_overhead_bytes(&self) -> u64 {
        self.target_state_bytes + self.draft_state_bytes
    }

    pub fn total_device_bytes(&self) -> u64 {
        self.total_weight_bytes() + self.fixed_overhead_bytes()
    }
}

/// Breaks down expected target/draft prepared weights and recurrent state
/// bytes for load planning. KV cache blocks and forward workspaces are not
/// included.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
pub fn estimate_qwen4_device_breakdown(
    config: &Qwen4TextConfig,
    reader: &WeightReader,
    options: Qwen4LoadOptions,
    compute_dtype: u32,
    max_context: usize,
    active_state_slots: usize,
    prefix_state_slots: usize,
    draft: Option<&DraftConfig>,
) -> Result<Qwen4DeviceEstimate, ModelError> {
    let total_state_slots = active_state_slots
        .checked_add(prefix_state_slots)
        .ok_or_else(|| ModelError::Config("state slot count overflows usize".to_string()))?;
    let target_weight_bytes =
        estimate_qwen4_weight_bytes(config, reader, options, compute_dtype, max_context)?;
    estimate_residency(
        config,
        compute_dtype,
        max_context,
        total_state_slots,
        draft,
        target_weight_bytes,
    )
}

pub(crate) fn estimate_residency(
    config: &Qwen4TextConfig,
    compute_dtype: u32,
    max_context: usize,
    total_state_slots: usize,
    draft: Option<&DraftConfig>,
    target_weight_bytes: u64,
) -> Result<Qwen4DeviceEstimate, ModelError> {
    let target_state_bytes =
        estimate_qwen4_state_bytes(config, compute_dtype, max_context, total_state_slots)?;
    let (draft_weight_bytes, draft_state_bytes) = match draft {
        None => (0, 0),
        Some(draft_config) => (
            estimate_dflash2_weight_bytes(draft_config, compute_dtype)?,
            estimate_dflash2_state_bytes(draft_config, compute_dtype, total_state_slots)?,
        ),
    };
    let weight_total = target_weight_bytes
        .checked_add(draft_weight_bytes)
        .ok_or_else(|| ModelError::Weights("Qwen4 weight estimate overflows u64".to_string()))?;
    let state_total = target_state_bytes
        .checked_add(draft_state_bytes)
        .ok_or_else(|| ModelError::Weights("Qwen4 state estimate overflows u64".to_string()))?;
    weight_total
        .checked_add(state_total)
        .ok_or_else(|| ModelError::Weights("Qwen4 device estimate overflows u64".to_string()))?;
    Ok(Qwen4DeviceEstimate {
        target_weight_bytes,
        target_state_bytes,
        draft_weight_bytes,
        draft_state_bytes,
    })
}

/// Aggregates prepared target + optional draft weights and active + prefix
/// state-slot bytes into one expected device-memory total. KV cache blocks and
/// forward workspaces are excluded.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
pub fn estimate_qwen4_device_bytes(
    config: &Qwen4TextConfig,
    reader: &WeightReader,
    options: Qwen4LoadOptions,
    compute_dtype: u32,
    max_context: usize,
    active_state_slots: usize,
    prefix_state_slots: usize,
    draft: Option<&DraftConfig>,
) -> Result<u64, ModelError> {
    let estimate = estimate_qwen4_device_breakdown(
        config,
        reader,
        options,
        compute_dtype,
        max_context,
        active_state_slots,
        prefix_state_slots,
        draft,
    )?;
    Ok(estimate.total_device_bytes())
}

#[cfg(test)]
mod tests;
