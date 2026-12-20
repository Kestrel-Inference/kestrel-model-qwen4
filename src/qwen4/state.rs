// SPDX-License-Identifier: Apache-2.0

//! Loaded device-side weights and per-layer state for Qwen4-MoE.

use std::sync::Arc;

use kestrel_backend::{Buffer, Context, PreparedWeight, Stream};

use super::config::Qwen4TextConfig;
use super::ngram::NgramConfig;
use super::offload::{OffloadLoad, OffloadedExpert};
use super::options::Qwen4LoadOptions;
use super::ple_table::PleHostTable;
use crate::ModelError;
use crate::device;
use crate::error::backend_error;

const F32_ELEM_BYTES: u64 = 4;

pub(super) struct HcWeights {
    pub(super) norm: Buffer,
    pub(super) down: PreparedWeight,
    pub(super) up: PreparedWeight,
    pub(super) inject: Option<PreparedWeight>,
}

pub(super) struct LinearWeights {
    pub(super) in_proj_qkv: PreparedWeight,
    pub(super) in_proj_z: PreparedWeight,
    pub(super) in_proj_b: PreparedWeight,
    pub(super) in_proj_a: PreparedWeight,
    pub(super) conv_weight: Buffer,
    pub(super) dt_bias: Buffer,
    pub(super) a_log: Buffer,
    pub(super) norm_weight: Buffer,
    pub(super) out_proj: PreparedWeight,
    pub(super) conv_state: Buffer,
    pub(super) ssm_state: Buffer,
}

pub(super) struct DenseAttentionWeights {
    pub(super) q_weight: PreparedWeight,
    pub(super) gate_weight: PreparedWeight,
    pub(super) k_weight: PreparedWeight,
    pub(super) v_weight: PreparedWeight,
    pub(super) o_weight: PreparedWeight,
    pub(super) q_norm: Buffer,
    pub(super) k_norm: Buffer,
    pub(super) index_q_weight: PreparedWeight,
    pub(super) index_k_weight: PreparedWeight,
    pub(super) index_q_norm: Buffer,
    pub(super) index_k_norm: Buffer,
    pub(super) index_pooled_keys: Buffer,
    pub(super) index_tail_keys: Buffer,
    pub(super) index_tail_group_start_pos: Buffer,
    /// Device KV caches; `None` in tiered-KV mode where KV rows live in the
    /// host page store and are staged per query sub-batch.
    pub(super) k_cache: Option<Buffer>,
    pub(super) v_cache: Option<Buffer>,
}

pub(super) enum AttentionWeights {
    Linear(LinearWeights),
    Indexed(DenseAttentionWeights),
}

pub(super) struct PleWeights {
    pub(super) ngram: NgramConfig,
    pub(super) key_proj: PreparedWeight,
    pub(super) value_proj: PreparedWeight,
    pub(super) norm_key: Buffer,
    pub(super) norm_query: Buffer,
    pub(super) norm_conv: Buffer,
    pub(super) conv_weight: Buffer,
    pub(super) conv_state: Buffer,
}

pub(super) enum RoutedExperts {
    /// Routed experts prepared on the device (all-resident fast path).
    Resident {
        gate_up: Vec<PreparedWeight>,
        down: Vec<PreparedWeight>,
    },
    /// Routed experts quantized in the host store with tiered device caching.
    Offloaded { experts: Vec<OffloadedExpert> },
}

pub(super) struct MoeWeights {
    pub(super) router: PreparedWeight,
    pub(super) experts: RoutedExperts,
    pub(super) shared_gate_up: PreparedWeight,
    pub(super) shared_down: PreparedWeight,
    pub(super) shared_gate_weight: PreparedWeight,
}

pub(super) struct LayerWeights {
    pub(super) attn_hc: HcWeights,
    pub(super) mlp_hc: HcWeights,
    pub(super) attention: AttentionWeights,
    pub(super) moe: MoeWeights,
    pub(super) ple: Option<PleWeights>,
}

pub(super) struct Qwen4Weights {
    pub(super) embed: PreparedWeight,
    /// `None` means `lm_head` is tied to `embed`.
    pub(super) lm_head: Option<PreparedWeight>,
    pub(super) cos_sin_cache: Buffer,
    pub(super) final_mixer: HcWeights,
    pub(super) layers: Vec<LayerWeights>,
    pub(super) ple_table: Option<Arc<PleHostTable>>,
}

pub(super) struct LoadSettings<'a> {
    pub(super) config: &'a Qwen4TextConfig,
    pub(super) options: Qwen4LoadOptions,
    pub(super) compute_dtype: u32,
    pub(super) elem_size: u64,
    pub(super) max_context: usize,
    pub(super) block_size: usize,
    pub(super) num_kv_blocks: usize,
    /// Total allocated state slots (active plus prefix slots).
    pub(super) total_state_slots: usize,
    /// Host routed-expert store target when tiered expert offload is active.
    pub(super) offload: Option<&'a OffloadLoad>,
    /// True when full-attention KV is stored host-side instead of on device.
    pub(super) kv_tier_enabled: bool,
}

/// Per-state-slot byte sizes of all mutable recurrent state buffers.
pub(super) struct SlotStateLayout {
    pub(super) gdn_conv: u64,
    pub(super) gdn_ssm: u64,
    pub(super) index_pooled: u64,
    pub(super) index_tail: u64,
    pub(super) index_tail_pos: u64,
    pub(super) ple_conv: u64,
}

impl SlotStateLayout {
    pub(super) fn new(
        config: &Qwen4TextConfig,
        elem_size: u64,
        max_context: usize,
    ) -> Result<Self, ModelError> {
        let conv_dim = device::to_u64(config.conv_dim(), "conv_dim")?;
        let kernel = device::to_u64(config.linear_conv_kernel_dim, "linear_conv_kernel_dim")?;
        let conv_history = kernel.checked_sub(1).ok_or_else(|| {
            ModelError::Config("linear_conv_kernel_dim must be positive".to_string())
        })?;
        let num_v_heads = device::to_u64(config.linear_num_value_heads, "linear_num_value_heads")?;
        let key_head_dim = device::to_u64(config.linear_key_head_dim, "linear_key_head_dim")?;
        let value_head_dim = device::to_u64(config.linear_value_head_dim, "linear_value_head_dim")?;
        let hc_hidden = device::to_u64(config.hc_hidden(), "hc_hidden")?;
        let ple_kernel = device::to_u64(config.ple_conv_kernel_size, "ple_conv_kernel_size")?;
        let dilation = device::to_u64(config.ngram_size, "ngram_size")?;
        let ple_history_len = ple_kernel
            .checked_sub(1)
            .and_then(|value| value.checked_mul(dilation))
            .ok_or_else(|| ModelError::Config("PLE conv history length overflows".to_string()))?;
        let indexer_max_groups =
            device::to_u64(config.indexer_max_groups(max_context), "indexer_max_groups")?;
        let indexer_ratio =
            device::to_u64(config.indexer_compress_ratio, "indexer_compress_ratio")?;
        let indexer_kv_heads = device::to_u64(config.indexer_kv_heads, "indexer_kv_heads")?;
        let indexer_head_dim = device::to_u64(config.indexer_head_dim, "indexer_head_dim")?;

        let gdn_conv = device::checked_mul(
            device::checked_mul(conv_dim, conv_history, "conv state")?,
            elem_size,
            "conv state bytes",
        )?;
        let ssm_elems = device::checked_mul(
            device::checked_mul(num_v_heads, key_head_dim, "ssm state")?,
            value_head_dim,
            "ssm state",
        )?;
        let gdn_ssm = device::checked_mul(ssm_elems, F32_ELEM_BYTES, "ssm bytes")?;
        let pooled_elems = device::checked_mul(
            device::checked_mul(indexer_max_groups, indexer_kv_heads, "indexer pooled state")?,
            indexer_head_dim,
            "indexer pooled state",
        )?;
        let index_pooled = device::checked_mul(pooled_elems, elem_size, "indexer pooled bytes")?;
        let tail_elems = device::checked_mul(
            device::checked_mul(indexer_ratio, indexer_kv_heads, "indexer tail state")?,
            indexer_head_dim,
            "indexer tail state",
        )?;
        let index_tail = device::checked_mul(tail_elems, elem_size, "indexer tail bytes")?;
        let ple_elems = device::checked_mul(hc_hidden, ple_history_len, "PLE conv state")?;
        let ple_conv = device::checked_mul(ple_elems, elem_size, "PLE conv state bytes")?;
        Ok(Self {
            gdn_conv,
            gdn_ssm,
            index_pooled,
            index_tail,
            index_tail_pos: F32_ELEM_BYTES,
            ple_conv,
        })
    }
}

pub(super) fn validate_state_slot(slot: usize, state_slots: usize) -> Result<u64, ModelError> {
    if slot >= state_slots {
        return Err(ModelError::InvalidInput(format!(
            "state slot {slot} is outside state_slots {state_slots}"
        )));
    }
    device::to_u64(slot, "state slot")
}

pub(super) fn zero_state_slot(
    ctx: &Context,
    stream: &Stream,
    buffer: &Buffer,
    slot: u64,
    slot_bytes: u64,
    label: &str,
) -> Result<(), ModelError> {
    if slot_bytes == 0 {
        return Ok(());
    }
    let offset = device::checked_mul(slot, slot_bytes, label)?;
    let end = offset
        .checked_add(slot_bytes)
        .ok_or_else(|| ModelError::Backend(format!("{label} slice range overflows")))?;
    if end > buffer.len() {
        return Err(ModelError::Backend(format!(
            "{label} slice {offset}..{end} exceeds buffer length {}",
            buffer.len()
        )));
    }
    ctx.memset_bytes(stream, buffer, offset, 0, slot_bytes)
        .map_err(backend_error)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn copy_state_slot(
    ctx: &Context,
    stream: &Stream,
    dst: &Buffer,
    dst_slot: u64,
    src: &Buffer,
    src_slot: u64,
    slot_bytes: u64,
    label: &str,
) -> Result<(), ModelError> {
    if slot_bytes == 0 {
        return Ok(());
    }
    let dst_offset = device::checked_mul(dst_slot, slot_bytes, label)?;
    let src_offset = device::checked_mul(src_slot, slot_bytes, label)?;
    ctx.copy_d2d(stream, dst, dst_offset, src, src_offset, slot_bytes)
        .map_err(backend_error)
}
