// SPDX-License-Identifier: Apache-2.0

//! Forward environment, views and state reset helpers for Qwen4.

use kestrel_backend::{Buffer, Context, Stream, TensorView};
use kestrel_model_qwen4_ext::{Qwen4Ops, Qwen4QsaOps};

use super::config::Qwen4TextConfig;
use super::model::Qwen4Model;
use super::state::{AttentionWeights, SlotStateLayout, validate_state_slot, zero_state_slot};
use super::workspace::MetadataViews;
use crate::ModelError;
use crate::device;
use crate::error::backend_error;

pub(super) struct ForwardEnv<'a> {
    pub(super) ctx: &'a Context,
    pub(super) stream: &'a Stream,
    pub(super) dtype: u32,
    pub(super) elem_size: u64,
    pub(super) config: &'a Qwen4TextConfig,
    pub(super) qwen4_ops: &'a Qwen4Ops,
    pub(super) qwen4_qsa: Option<&'a Qwen4QsaOps>,
    pub(super) token_count: u64,
    pub(super) num_seqs: u64,
    pub(super) state_slots: u64,
    pub(super) block_size: u64,
    pub(super) num_kv_blocks: u64,
    pub(super) max_blocks_per_seq: u64,
    pub(super) max_context: u64,
    pub(super) metadata: MetadataViews<'a>,
    pub(super) use_decode_attention: bool,
    pub(super) qsa_enabled: bool,
    pub(super) mrope_active: bool,
    pub(super) host_positions: &'a [u32],
    pub(super) host_block_table: &'a [i32],
    pub(super) host_max_blocks_per_seq: usize,
    pub(super) host_seq_lens: &'a [u32],
    pub(super) host_query_lens: &'a [u32],
}

impl<'a> ForwardEnv<'a> {
    pub(super) fn token_ids(&self) -> Result<TensorView<'a>, ModelError> {
        self.metadata.token_ids(self.token_count)
    }

    pub(super) fn positions(&self) -> Result<TensorView<'a>, ModelError> {
        self.metadata.positions(self.token_count)
    }

    pub(super) fn slot_mapping(&self) -> Result<TensorView<'a>, ModelError> {
        self.metadata.slot_mapping(self.token_count)
    }

    pub(super) fn block_table(&self) -> Result<TensorView<'a>, ModelError> {
        self.metadata
            .block_table(self.num_seqs, self.max_blocks_per_seq)
    }

    pub(super) fn seq_lens(&self) -> Result<TensorView<'a>, ModelError> {
        self.metadata.seq_lens(self.num_seqs)
    }

    pub(super) fn query_lens(&self) -> Result<TensorView<'a>, ModelError> {
        self.metadata.query_lens(self.num_seqs)
    }

    pub(super) fn seq_slots(&self) -> Result<TensorView<'a>, ModelError> {
        self.metadata.seq_slots(self.num_seqs)
    }
}

pub(super) fn dense_view<'a>(
    buffer: &'a Buffer,
    dtype: u32,
    shape: &[u64],
) -> Result<TensorView<'a>, ModelError> {
    TensorView::dense(buffer, dtype, shape).map_err(backend_error)
}

pub(super) fn dim_u64(value: usize, what: &str) -> Result<u64, ModelError> {
    device::to_u64(value, what)
}

pub(super) fn dim_u32(value: usize, what: &str) -> Result<u32, ModelError> {
    let value_u64 = dim_u64(value, what)?;
    device::to_u32(value_u64, what)
}

pub(super) fn reset_state_slot_impl(
    model: &mut Qwen4Model,
    ctx: &Context,
    stream: &Stream,
    slot: usize,
) -> Result<(), ModelError> {
    let slot_u64 = validate_state_slot(slot, model.active_state_slots)?;
    let layout = SlotStateLayout::new(&model.config, model.elem_size, model.max_context)?;

    for layer in &model.weights.layers {
        if let AttentionWeights::Linear(linear) = &layer.attention {
            zero_state_slot(
                ctx,
                stream,
                &linear.conv_state,
                slot_u64,
                layout.gdn_conv,
                "conv state",
            )?;
            zero_state_slot(
                ctx,
                stream,
                &linear.ssm_state,
                slot_u64,
                layout.gdn_ssm,
                "ssm state",
            )?;
        }
        if let AttentionWeights::Indexed(attention) = &layer.attention {
            zero_state_slot(
                ctx,
                stream,
                &attention.index_pooled_keys,
                slot_u64,
                layout.index_pooled,
                "indexer pooled state",
            )?;
            zero_state_slot(
                ctx,
                stream,
                &attention.index_tail_keys,
                slot_u64,
                layout.index_tail,
                "indexer tail state",
            )?;
            zero_state_slot(
                ctx,
                stream,
                &attention.index_tail_group_start_pos,
                slot_u64,
                layout.index_tail_pos,
                "indexer tail pos",
            )?;
        }
        if let Some(ple) = &layer.ple {
            zero_state_slot(
                ctx,
                stream,
                &ple.conv_state,
                slot_u64,
                layout.ple_conv,
                "PLE conv state",
            )?;
        }
    }
    let has_ple = model.weights.layers.iter().any(|layer| layer.ple.is_some());
    if has_ple {
        let history = model
            .ple_history
            .get_mut(slot)
            .ok_or_else(|| ModelError::Backend(format!("PLE history slot {slot} is missing")))?;
        history.clear();
        history
            .try_reserve_exact(model.ple_context_len)
            .map_err(|_| ModelError::Backend("failed to allocate PLE history".to_string()))?;
        history.resize(model.ple_context_len, model.eos_token_id);
    }
    super::rollback::clear_shadow_slot(model, ctx, stream, slot, &layout)?;
    stream.sync().map_err(backend_error)?;
    Ok(())
}
