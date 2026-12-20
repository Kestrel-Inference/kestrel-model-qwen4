// SPDX-License-Identifier: Apache-2.0

//! Host orchestration for the DFlash2 draft model on top of the backend ABI:
//! context projection from target taps, per-slot ring KV caches, the five
//! draft layers (grouped dynamic conv, sliding-window GQA, MLP), target
//! lm_head top-k and the candidate selector.

mod common;
mod context;
mod forward;
mod options;
mod weights;
mod workspace;

pub use options::DFlash2LoadOptions;

use kestrel_backend::{Buffer, Context, PreparedWeight, Stream};
use kestrel_dflash2::{DraftConfig, DraftError};
use kestrel_model_dflash2_ext::Dflash2Ops;
use kestrel_weights::WeightReader;

use super::options::Qwen4WeightQuant;
use super::taps::Qwen4Taps;
use crate::ModelError;
use crate::device;
use crate::error::backend_error;
use crate::validate::compute_elem_size;

pub(super) const RING_ALIGN: usize = 16;

pub struct DFlash2Draft {
    config: DraftConfig,
    compute_dtype: u32,
    elem_size: u64,
    max_context: usize,
    ring_size: usize,
    ring_slot_bytes: u64,
    rope_max_positions: usize,
    active_slots: usize,
    prefix_slots: usize,
    load_options: DFlash2LoadOptions,
    dflash2_ops: Dflash2Ops,
    weights: weights::DraftWeights,
    workspace: workspace::DraftWorkspace,
    rings: Vec<workspace::RingKv>,
    context_ends: Vec<usize>,
}

impl DFlash2Draft {
    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub fn load(
        ctx: &Context,
        stream: &Stream,
        config: DraftConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        state_slots: usize,
        max_context: usize,
    ) -> Result<Self, ModelError> {
        let options = DFlash2LoadOptions::from_env()?;
        Self::load_with_options(
            ctx,
            stream,
            config,
            reader,
            compute_dtype,
            state_slots,
            max_context,
            options,
        )
    }

    /// Loads a draft model with explicit load-time quantization options.
    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub fn load_with_options(
        ctx: &Context,
        stream: &Stream,
        config: DraftConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        state_slots: usize,
        max_context: usize,
        options: DFlash2LoadOptions,
    ) -> Result<Self, ModelError> {
        Self::load_with_slots(
            ctx,
            stream,
            config,
            reader,
            compute_dtype,
            state_slots,
            0,
            max_context,
            options,
        )
    }

    /// Loads a draft model with `active_slots` request-visible state slots
    /// plus `prefix_slots` additional slots that can hold cached prefix state
    /// via [`Self::copy_slot`].
    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub fn load_with_prefix_slots(
        ctx: &Context,
        stream: &Stream,
        config: DraftConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        active_slots: usize,
        prefix_slots: usize,
        max_context: usize,
    ) -> Result<Self, ModelError> {
        let options = DFlash2LoadOptions::from_env()?;
        Self::load_with_prefix_slots_and_options(
            ctx,
            stream,
            config,
            reader,
            compute_dtype,
            active_slots,
            prefix_slots,
            max_context,
            options,
        )
    }

    /// Loads a draft model with active + prefix slots and explicit load-time
    /// quantization options.
    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub fn load_with_prefix_slots_and_options(
        ctx: &Context,
        stream: &Stream,
        config: DraftConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        active_slots: usize,
        prefix_slots: usize,
        max_context: usize,
        options: DFlash2LoadOptions,
    ) -> Result<Self, ModelError> {
        Self::load_with_slots(
            ctx,
            stream,
            config,
            reader,
            compute_dtype,
            active_slots,
            prefix_slots,
            max_context,
            options,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    fn load_with_slots(
        ctx: &Context,
        stream: &Stream,
        config: DraftConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        active_slots: usize,
        prefix_slots: usize,
        max_context: usize,
        options: DFlash2LoadOptions,
    ) -> Result<Self, ModelError> {
        config.validate().map_err(map_draft_error)?;
        if config.conv_kernel_size != 2 {
            return Err(ModelError::Unsupported(format!(
                "dflash2 conv_kernel_size {} is not supported; expected 2",
                config.conv_kernel_size
            )));
        }
        if active_slots == 0 {
            return Err(ModelError::Config(
                "dflash2 state_slots must be positive".to_string(),
            ));
        }
        let total_slots = active_slots
            .checked_add(prefix_slots)
            .ok_or_else(|| ModelError::Config("dflash2 state slot count overflows".to_string()))?;
        if max_context == 0 {
            return Err(ModelError::Config(
                "dflash2 max_context must be positive".to_string(),
            ));
        }
        let elem_size = compute_elem_size(compute_dtype)?;
        let dflash2_ops = Dflash2Ops::from_context(ctx).map_err(|error| {
            ModelError::Backend(format!(
                "DFlash2 backend dflash2.ops extension is unavailable: {error}"
            ))
        })?;
        let ring_size = config
            .sliding_window
            .checked_add(config.block_size)
            .ok_or_else(|| ModelError::Config("dflash2 ring size overflows".to_string()))?
            .next_multiple_of(RING_ALIGN);
        let rope_max_positions = max_context
            .checked_add(config.block_size)
            .ok_or_else(|| ModelError::Config("dflash2 rope capacity overflows".to_string()))?;
        let ring_slot_bytes = workspace::ring_slot_bytes(&config, elem_size, ring_size)?;
        let weights = weights::load(ctx, stream, reader, &config, compute_dtype, options)?;
        let workspace = workspace::allocate(ctx, stream, &config, elem_size, rope_max_positions)?;
        let rings = workspace::allocate_rings(ctx, &config, elem_size, ring_size, total_slots)?;
        let mut context_ends = Vec::new();
        context_ends.try_reserve_exact(total_slots).map_err(|_| {
            ModelError::Backend("failed to allocate dflash2 slot state".to_string())
        })?;
        context_ends.resize(total_slots, 0);
        stream.sync().map_err(backend_error)?;
        Ok(Self {
            config,
            compute_dtype,
            elem_size,
            max_context,
            ring_size,
            ring_slot_bytes,
            rope_max_positions,
            active_slots,
            prefix_slots,
            load_options: options,
            dflash2_ops,
            weights,
            workspace,
            rings,
            context_ends,
        })
    }

    /// Load-time quantization options used for this draft model.
    pub fn load_options(&self) -> DFlash2LoadOptions {
        self.load_options
    }

    /// Storage format selected for DFlash2 draft matrices that use `gemm`.
    pub fn dense_quant(&self) -> Qwen4WeightQuant {
        self.load_options.dense
    }

    pub fn config(&self) -> &DraftConfig {
        &self.config
    }

    pub fn compute_dtype(&self) -> u32 {
        self.compute_dtype
    }

    pub fn max_context(&self) -> usize {
        self.max_context
    }

    pub fn ring_size(&self) -> usize {
        self.ring_size
    }

    /// Number of request-visible state slots accepted by reset, context append,
    /// and proposal calls.
    pub fn active_slots(&self) -> usize {
        self.active_slots
    }

    pub fn prefix_slots(&self) -> usize {
        self.prefix_slots
    }

    pub fn total_slots(&self) -> usize {
        self.active_slots + self.prefix_slots
    }

    /// Total allocated state slots; equals `active_slots()` when no prefix
    /// slots are configured.
    pub fn slot_count(&self) -> usize {
        self.total_slots()
    }

    /// 0-based target decoder layers whose attention input taps feed the draft
    /// context (`target_layer_ids + 1`).
    pub fn tap_layers(&self) -> Result<Vec<usize>, ModelError> {
        let mut layers = Vec::with_capacity(self.config.target_layer_ids.len());
        for &layer in &self.config.target_layer_ids {
            layers.push(layer.checked_add(1).ok_or_else(|| {
                ModelError::Config("dflash2 target layer id overflows".to_string())
            })?);
        }
        Ok(layers)
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        if slot >= self.active_slots {
            return Err(dflash_slot_error(slot, self.active_slots));
        }
        self.context_ends[slot] = 0;
        Ok(())
    }

    pub fn context_end(&self, slot: usize) -> Option<usize> {
        self.context_ends.get(slot).copied()
    }

    /// Copies `context_end` and every per-layer ring K/V slot slice from
    /// `src_slot` to `dst_slot`. Both slots are addressed in
    /// `0..total_slots`, so active slots can be saved to and restored from
    /// cached prefix slots.
    pub fn copy_slot(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        src_slot: usize,
        dst_slot: usize,
    ) -> Result<(), ModelError> {
        let total_slots = self.total_slots();
        if src_slot >= total_slots {
            return Err(dflash_slot_error(src_slot, total_slots));
        }
        if dst_slot >= total_slots {
            return Err(dflash_slot_error(dst_slot, total_slots));
        }
        if src_slot != dst_slot {
            let src_offset = self.ring_offset(src_slot)?;
            let dst_offset = self.ring_offset(dst_slot)?;
            for ring in &self.rings {
                ctx.copy_d2d(
                    stream,
                    &ring.k,
                    dst_offset,
                    &ring.k,
                    src_offset,
                    self.ring_slot_bytes,
                )
                .map_err(backend_error)?;
                ctx.copy_d2d(
                    stream,
                    &ring.v,
                    dst_offset,
                    &ring.v,
                    src_offset,
                    self.ring_slot_bytes,
                )
                .map_err(backend_error)?;
            }
            let context_end = self.context_ends[src_slot];
            self.context_ends[dst_slot] = context_end;
        }
        stream.sync().map_err(backend_error)?;
        Ok(())
    }

    fn ring_offset(&self, slot: usize) -> Result<u64, ModelError> {
        let slot_u64 = device::to_u64(slot, "dflash2 slot")?;
        device::checked_mul(slot_u64, self.ring_slot_bytes, "dflash2 ring offset")
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub fn append_context_taps(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        slot: usize,
        taps: &Qwen4Taps<'_>,
        row_offset: usize,
        rows: usize,
        start_position: usize,
    ) -> Result<(), ModelError> {
        context::append_context_taps(
            self,
            ctx,
            stream,
            slot,
            taps,
            row_offset,
            rows,
            start_position,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub fn propose_block(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        slot: usize,
        anchor_token_id: u32,
        anchor_position: usize,
        target_embed: &PreparedWeight,
        target_lm_head: &PreparedWeight,
        temperature: f32,
        uniforms: Option<&[f32]>,
    ) -> Result<kestrel_dflash2::DraftBlockProposal, ModelError> {
        forward::propose_block(
            self,
            ctx,
            stream,
            slot,
            anchor_token_id,
            anchor_position,
            target_embed,
            target_lm_head,
            temperature,
            uniforms,
        )
    }

    pub fn block_hidden(&self) -> &Buffer {
        &self.workspace.final_hidden
    }

    pub fn block_hidden_rows(&self) -> usize {
        self.config.block_size
    }

    pub fn context_chunk_capacity(&self) -> usize {
        self.workspace.chunk_capacity
    }
}

pub(super) fn dflash_slot_error(slot: usize, count: usize) -> ModelError {
    ModelError::InvalidInput(format!(
        "dflash2 state slot {slot} is outside slot count {count}"
    ))
}

fn map_draft_error(error: DraftError) -> ModelError {
    match error {
        DraftError::Config(message) => ModelError::Config(message),
        DraftError::Unsupported(message) => ModelError::Unsupported(message),
        DraftError::Weight(error) => ModelError::Weights(error.to_string()),
        DraftError::Shape(message) => ModelError::Weights(message),
        DraftError::Io { path, message } => ModelError::Weights(format!("{path}: {message}")),
        DraftError::Selector(message) => ModelError::InvalidInput(message),
    }
}
