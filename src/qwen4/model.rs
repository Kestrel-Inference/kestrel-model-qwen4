// SPDX-License-Identifier: Apache-2.0

//! Host-side Qwen4-MoE text model: loading, forward pass, and state reset.

use kestrel_backend::{Buffer, Context, PreparedWeight, Stream};
use kestrel_model_qwen4_ext::{Qwen4Ops, Qwen4QsaOps};
use kestrel_vision::RgbImage;
use kestrel_vision_ext::VisionOps;
use kestrel_weights::WeightReader;

use super::config::Qwen4TextConfig;
use super::forward;
use super::helpers::ValidatedForward;
use super::kv_tier::{KvTierRuntime, KvTierStats, Qwen4KvTierConfig};
use super::load;
use super::offload::{
    ExpertOffloadStats, OffloadLoad, OffloadRuntime, Qwen4OffloadConfig, validate_offloaded_weights,
};
use super::options::{Qwen4LoadOptions, Qwen4WeightQuant};
use super::rollback::{self, RollbackState};
use super::state::{LoadSettings, Qwen4Weights};
use super::state_copy;
use super::taps::{Qwen4Taps, TapCapture};
use super::vision::{VisionEncodeOutput, VisionRuntime, load_vision_weights};
use super::workspace::{Workspace, workspace_needs_growth};
use crate::ModelError;
use crate::validate::compute_elem_size;

/// Per packed token 3D M-RoPE coordinates for one forward call.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4MropeInput<'a> {
    pub coords: &'a [[i32; 3]],
}

/// One vision scatter application for a forward call: source rows
/// `[rows, hidden]` and `INT32 [rows]` destination positions in the packed
/// forward token buffer (`< 0` rows are skipped).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4MediaScatter<'a> {
    pub source: &'a Buffer,
    pub positions: &'a Buffer,
    pub rows: usize,
}

/// Optional per-forward multimodal extras (default empty: text-only path).
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4ForwardExtras<'a> {
    pub mrope: Option<Qwen4MropeInput<'a>>,
    pub media: &'a [Qwen4MediaScatter<'a>],
}

impl<'a> Qwen4ForwardExtras<'a> {
    pub const EMPTY: Self = Self {
        mrope: None,
        media: &[],
    };
}

/// Packed forward input for one Qwen4-MoE text model call.
///
/// Tokens are packed in sequence order; `query_lens` gives the token count per
/// sequence (summing to `token_ids.len()`), and `seq_lens` gives the total KV
/// length (cached + new) per sequence.
#[derive(Debug)]
pub struct Qwen4ForwardInput<'a> {
    pub token_ids: &'a [u32],
    pub positions: &'a [u32],
    pub slot_mapping: &'a [i32],
    /// Row-major `[num_seqs, max_blocks_per_seq]` block ids.
    pub block_table: &'a [i32],
    pub max_blocks_per_seq: usize,
    pub seq_lens: &'a [u32],
    pub query_lens: &'a [u32],
    /// State slot per sequence (distinct, `< active_state_slots`).
    pub seq_slots: &'a [u32],
}

/// Forward result: logits for every input token `[rows, vocab_size]` in the
/// model's compute dtype.
#[derive(Debug)]
pub struct Qwen4ForwardOutput {
    pub logits: Buffer,
    pub logits_dtype: u32,
    pub rows: usize,
    pub vocab_size: usize,
}

/// Result metadata for `forward_last_logits`: logits are computed only for
/// the last token of each sequence into the model's reusable logits buffer.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4LastLogits {
    pub logits_dtype: u32,
    pub rows: usize,
    pub vocab_size: usize,
}

pub(super) struct PendingForward {
    pub(super) validated: ValidatedForward,
    pub(super) pending_histories: Vec<(usize, Vec<u32>)>,
    pub(super) mrope_active: bool,
}

/// Loaded Qwen4-MoE text model with per-layer attention, GDN, PLE, and MoE
/// weights plus recurrent/convolution state slots owned by the model.
pub struct Qwen4Model {
    pub(super) config: Qwen4TextConfig,
    pub(super) compute_dtype: u32,
    pub(super) elem_size: u64,
    pub(super) max_context: usize,
    pub(super) block_size: usize,
    pub(super) num_kv_blocks: usize,
    pub(super) active_state_slots: usize,
    pub(super) prefix_state_slots: usize,
    pub(super) weights: Qwen4Weights,
    /// PLE token history per allocated state slot (length `ngram_size - 1`).
    pub(super) ple_history: Vec<Vec<u32>>,
    pub(super) ple_context_len: usize,
    pub(super) eos_token_id: u32,
    pub(super) workspace: Option<Workspace>,
    pub(super) workspace_generation: u64,
    pub(super) pending_forward: Option<PendingForward>,
    pub(super) tap_capture: Option<TapCapture>,
    pub(super) rollback: Option<RollbackState>,
    pub(super) offload: Option<OffloadRuntime>,
    pub(super) offload_store_reused: bool,
    pub(super) kv_tier: Option<KvTierRuntime>,
    pub(super) qwen4_ops: Qwen4Ops,
    pub(super) qwen4_qsa: Option<Qwen4QsaOps>,
    pub(super) vision: Option<VisionRuntime>,
}

impl Qwen4Model {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        ctx: &Context,
        stream: &Stream,
        config: Qwen4TextConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        max_context: usize,
        block_size: usize,
        num_kv_blocks: usize,
        state_slots: usize,
    ) -> Result<Self, ModelError> {
        let options = Qwen4LoadOptions::for_reader(reader).with_env_overrides()?;
        Self::load_with_options(
            ctx,
            stream,
            config,
            reader,
            compute_dtype,
            max_context,
            block_size,
            num_kv_blocks,
            state_slots,
            options,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_options(
        ctx: &Context,
        stream: &Stream,
        config: Qwen4TextConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        max_context: usize,
        block_size: usize,
        num_kv_blocks: usize,
        state_slots: usize,
        options: Qwen4LoadOptions,
    ) -> Result<Self, ModelError> {
        Self::load_with_slots(
            ctx,
            stream,
            config,
            reader,
            compute_dtype,
            max_context,
            block_size,
            num_kv_blocks,
            state_slots,
            0,
            options,
            None,
            None,
        )
    }

    /// Loads a model with `active_state_slots` request-visible state slots
    /// and no extra prefix snapshot slots.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_options_and_offload(
        ctx: &Context,
        stream: &Stream,
        config: Qwen4TextConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        max_context: usize,
        block_size: usize,
        num_kv_blocks: usize,
        state_slots: usize,
        options: Qwen4LoadOptions,
        offload: Option<Qwen4OffloadConfig>,
    ) -> Result<Self, ModelError> {
        Self::load_with_slots(
            ctx,
            stream,
            config,
            reader,
            compute_dtype,
            max_context,
            block_size,
            num_kv_blocks,
            state_slots,
            0,
            options,
            offload,
            None,
        )
    }

    /// Loads a model with `active_state_slots` request-visible state slots
    /// plus `prefix_state_slots` additional slots that can hold cached prefix
    /// snapshots via [`Self::copy_state_slot`].
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_prefix_slots(
        ctx: &Context,
        stream: &Stream,
        config: Qwen4TextConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        max_context: usize,
        block_size: usize,
        num_kv_blocks: usize,
        active_state_slots: usize,
        prefix_state_slots: usize,
    ) -> Result<Self, ModelError> {
        let options = Qwen4LoadOptions::for_reader(reader).with_env_overrides()?;
        Self::load_with_slots(
            ctx,
            stream,
            config,
            reader,
            compute_dtype,
            max_context,
            block_size,
            num_kv_blocks,
            active_state_slots,
            prefix_state_slots,
            options,
            None,
            None,
        )
    }

    /// Loads a model with `active_state_slots` request-visible state slots,
    /// `prefix_state_slots` prefix snapshot slots, explicit load options, and
    /// optional tiered routed-expert offload configuration.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_prefix_slots_and_offload(
        ctx: &Context,
        stream: &Stream,
        config: Qwen4TextConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        max_context: usize,
        block_size: usize,
        num_kv_blocks: usize,
        active_state_slots: usize,
        prefix_state_slots: usize,
        options: Qwen4LoadOptions,
        offload: Option<Qwen4OffloadConfig>,
    ) -> Result<Self, ModelError> {
        Self::load_with_slots(
            ctx,
            stream,
            config,
            reader,
            compute_dtype,
            max_context,
            block_size,
            num_kv_blocks,
            active_state_slots,
            prefix_state_slots,
            options,
            offload,
            None,
        )
    }

    /// Loads a model with request-visible and prefix state slots, explicit
    /// load options, optional routed-expert offload, and optional host-tiered
    /// full-attention KV storage.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_prefix_slots_offload_and_kv_tier(
        ctx: &Context,
        stream: &Stream,
        config: Qwen4TextConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        max_context: usize,
        block_size: usize,
        num_kv_blocks: usize,
        active_state_slots: usize,
        prefix_state_slots: usize,
        options: Qwen4LoadOptions,
        offload: Option<Qwen4OffloadConfig>,
        kv_tier: Option<Qwen4KvTierConfig>,
    ) -> Result<Self, ModelError> {
        Self::load_with_slots(
            ctx,
            stream,
            config,
            reader,
            compute_dtype,
            max_context,
            block_size,
            num_kv_blocks,
            active_state_slots,
            prefix_state_slots,
            options,
            offload,
            kv_tier,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_with_slots(
        ctx: &Context,
        stream: &Stream,
        config: Qwen4TextConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        max_context: usize,
        block_size: usize,
        num_kv_blocks: usize,
        active_state_slots: usize,
        prefix_state_slots: usize,
        options: Qwen4LoadOptions,
        offload: Option<Qwen4OffloadConfig>,
        kv_tier: Option<Qwen4KvTierConfig>,
    ) -> Result<Self, ModelError> {
        if max_context == 0 {
            return Err(ModelError::Config(
                "max_context must be positive, got 0".to_string(),
            ));
        }
        if block_size == 0 {
            return Err(ModelError::Config(
                "block_size must be positive, got 0".to_string(),
            ));
        }
        if num_kv_blocks == 0 {
            return Err(ModelError::Config(
                "num_kv_blocks must be positive, got 0".to_string(),
            ));
        }
        if active_state_slots == 0 {
            return Err(ModelError::Config(
                "state_slots must be positive, got 0".to_string(),
            ));
        }
        let total_state_slots = active_state_slots
            .checked_add(prefix_state_slots)
            .ok_or_else(|| ModelError::Config("state slot count overflows usize".to_string()))?;
        if max_context > config.max_position_embeddings {
            return Err(ModelError::Unsupported(format!(
                "max_context {max_context} exceeds max_position_embeddings {}",
                config.max_position_embeddings
            )));
        }
        if kv_tier.is_some() && !config.qsa_enabled(max_context) {
            return Err(ModelError::Unsupported(format!(
                "Qwen4 KV tier requires QSA attention: max_context {max_context} must exceed \
                 indexer selected width {}",
                config.indexer_selected_width()
            )));
        }
        let elem_size = compute_elem_size(compute_dtype)?;
        let qwen4_ops = Qwen4Ops::from_context(ctx).map_err(|error| {
            ModelError::Backend(format!(
                "Qwen4 backend qwen4.ops extension is unavailable: {error}"
            ))
        })?;
        let qwen4_qsa = if config.qsa_enabled(max_context) {
            Some(Qwen4QsaOps::from_context(ctx).map_err(|error| {
                ModelError::Backend(format!(
                    "Qwen4 backend qwen4.qsa.ops extension is unavailable: {error}"
                ))
            })?)
        } else {
            None
        };
        let kv_tier_runtime = match kv_tier.as_ref() {
            Some(tier_config) => Some(KvTierRuntime::new(
                &config,
                elem_size,
                block_size,
                num_kv_blocks,
                tier_config,
            )?),
            None => None,
        };
        let kv_tier_enabled = kv_tier_runtime.is_some();
        let (weights, offload_runtime, offload_store_reused) = if let Some(offload_config) = offload
        {
            let format = match options.experts {
                Qwen4WeightQuant::Dense
                    if super::offload::has_nvfp4_routed_experts(&config, reader)? =>
                {
                    kestrel_quant::QuantFormat::W4Group32
                }
                other => super::offload::expert_format_for_quant(other)?,
            };
            let store_dir = offload_config.prepare_store_dir()?;
            let load_target = OffloadLoad::open(format, &config, reader, store_dir)?;
            let weights = {
                let settings = LoadSettings {
                    config: &config,
                    options,
                    compute_dtype,
                    elem_size,
                    max_context,
                    block_size,
                    num_kv_blocks,
                    total_state_slots,
                    offload: Some(&load_target),
                    kv_tier_enabled,
                };
                load::load_weights(ctx, stream, reader, &settings)?
            };
            let store_reused = load_target.reused();
            let store = load_target.into_store()?;
            let runtime = OffloadRuntime::new(ctx, &config, &offload_config, format, store)?;
            validate_offloaded_weights(&weights, &config, &runtime)?;
            (weights, Some(runtime), store_reused)
        } else {
            let settings = LoadSettings {
                config: &config,
                options,
                compute_dtype,
                elem_size,
                max_context,
                block_size,
                num_kv_blocks,
                total_state_slots,
                offload: None,
                kv_tier_enabled,
            };
            let weights = load::load_weights(ctx, stream, reader, &settings)?;
            (weights, None, false)
        };
        let vision = match config.vision.as_ref() {
            Some(vision_config) => {
                match load_vision_weights(
                    ctx,
                    stream,
                    reader,
                    vision_config,
                    compute_dtype,
                    elem_size,
                )? {
                    Some(vision_weights) => Some(VisionRuntime::new(
                        vision_config.clone(),
                        vision_weights,
                        VisionOps::from_context(ctx).ok(),
                        compute_dtype,
                        elem_size,
                    )?),
                    None => None,
                }
            }
            None => None,
        };
        let ple_context_len = config.ngram_size.saturating_sub(1);
        let eos_token_id = config.eos_token_id;
        let has_ple = !config.ple_layer_ids.is_empty();
        let ple_history = if has_ple {
            vec![vec![eos_token_id; ple_context_len]; total_state_slots]
        } else {
            vec![Vec::new(); total_state_slots]
        };
        Ok(Self {
            config,
            compute_dtype,
            elem_size,
            max_context,
            block_size,
            num_kv_blocks,
            active_state_slots,
            prefix_state_slots,
            weights,
            ple_history,
            ple_context_len,
            eos_token_id,
            workspace: None,
            workspace_generation: 0,
            pending_forward: None,
            tap_capture: None,
            rollback: None,
            offload: offload_runtime,
            offload_store_reused,
            kv_tier: kv_tier_runtime,
            qwen4_ops,
            qwen4_qsa,
            vision,
        })
    }

    pub fn config(&self) -> &Qwen4TextConfig {
        &self.config
    }

    pub fn compute_dtype(&self) -> u32 {
        self.compute_dtype
    }

    pub fn max_context(&self) -> usize {
        self.max_context
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn num_kv_blocks(&self) -> usize {
        self.num_kv_blocks
    }

    /// True when routed-expert host offload with tiered device caching is
    /// active for this model.
    pub fn offload_enabled(&self) -> bool {
        self.offload.is_some()
    }

    /// Cumulative routed-expert offload counters, or `None` when offload is
    /// disabled.
    pub fn expert_offload_stats(&self) -> Option<ExpertOffloadStats> {
        self.offload.as_ref().map(OffloadRuntime::stats)
    }

    /// True when this model load reused an existing validated `experts.qpack`
    /// instead of rebuilding/requantizing routed experts.
    pub fn expert_store_reused(&self) -> bool {
        self.offload_store_reused
    }

    /// True when host-tiered full-attention KV storage is active for this
    /// model.
    pub fn kv_tier_enabled(&self) -> bool {
        self.kv_tier.is_some()
    }

    /// Cumulative host-tiered KV counters, or `None` when KV tier is disabled.
    pub fn kv_tier_stats(&self) -> Option<KvTierStats> {
        self.kv_tier.as_ref().map(KvTierRuntime::stats)
    }

    /// Loaded vision tower runtime, or `None` when this checkpoint has no
    /// vision tower weights.
    pub fn vision_runtime(&self) -> Option<&VisionRuntime> {
        self.vision.as_ref()
    }

    /// True when a vision tower is loaded for this model.
    pub fn has_vision_tower(&self) -> bool {
        self.vision.is_some()
    }

    /// Encodes RGB images through the loaded vision tower in input order.
    pub fn encode_vision_images(
        &self,
        ctx: &Context,
        stream: &Stream,
        images: &[RgbImage],
    ) -> Result<VisionEncodeOutput, ModelError> {
        let vision = self.vision.as_ref().ok_or_else(|| {
            ModelError::Unsupported(
                "vision media requested but this checkpoint has no vision tower weights"
                    .to_string(),
            )
        })?;
        vision.encode_images(ctx, stream, images)
    }

    /// Number of request-visible state slots accepted by forward passes,
    /// resets, snapshots, and restores.
    pub fn state_slots(&self) -> usize {
        self.active_state_slots
    }

    pub fn active_state_slots(&self) -> usize {
        self.active_state_slots
    }

    pub fn prefix_state_slots(&self) -> usize {
        self.prefix_state_slots
    }

    pub fn total_state_slots(&self) -> usize {
        self.active_state_slots + self.prefix_state_slots
    }

    pub(crate) fn decode_graph_eligible(&self) -> bool {
        self.offload.is_none() && self.kv_tier.is_none() && self.tap_capture.is_none()
    }

    pub(crate) fn workspace_generation(&self) -> u64 {
        self.workspace_generation
    }

    pub(crate) fn workspace_would_grow(
        &self,
        tokens: usize,
        num_seqs: usize,
        max_blocks_per_seq: usize,
    ) -> bool {
        workspace_needs_growth(
            self.workspace.as_ref(),
            tokens,
            num_seqs,
            max_blocks_per_seq,
            self.max_context,
            self.block_size,
        )
    }

    /// Target token embedding weight shared with the DFlash2 drafter.
    pub fn embedding_weight(&self) -> &PreparedWeight {
        &self.weights.embed
    }

    /// Target output projection weight (`embed` when tied) shared with the
    /// DFlash2 drafter.
    pub fn lm_head_weight(&self) -> &PreparedWeight {
        self.weights.lm_head.as_ref().unwrap_or(&self.weights.embed)
    }

    pub fn forward(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        input: &Qwen4ForwardInput<'_>,
    ) -> Result<Qwen4ForwardOutput, ModelError> {
        forward::forward(self, ctx, stream, input)
    }

    /// Runs one forward pass and computes logits only for the last token of
    /// each sequence, writing them into the reusable workspace buffer returned
    /// by [`Self::logits_buffer`].
    pub fn forward_last_logits(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        input: &Qwen4ForwardInput<'_>,
    ) -> Result<Qwen4LastLogits, ModelError> {
        forward::forward_last_logits(self, ctx, stream, input)
    }

    /// Runs one forward pass with optional M-RoPE coordinates and vision
    /// scatter inputs.
    pub fn forward_with_extras(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        input: &Qwen4ForwardInput<'_>,
        extras: &Qwen4ForwardExtras<'_>,
    ) -> Result<Qwen4ForwardOutput, ModelError> {
        forward::forward_with_extras(self, ctx, stream, input, extras)
    }

    /// Runs one last-logits forward pass with optional M-RoPE and vision
    /// scatter inputs.
    pub fn forward_last_logits_with_extras(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        input: &Qwen4ForwardInput<'_>,
        extras: &Qwen4ForwardExtras<'_>,
    ) -> Result<Qwen4LastLogits, ModelError> {
        forward::forward_last_logits_with_extras(self, ctx, stream, input, extras)
    }

    /// Reusable logits buffer populated by the most recent
    /// `forward_last_logits` call.
    pub fn logits_buffer(&self) -> Option<&Buffer> {
        self.workspace.as_ref().map(|workspace| &workspace.logits)
    }

    pub fn reset_state_slot(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        slot: usize,
    ) -> Result<(), ModelError> {
        forward::reset_state_slot(self, ctx, stream, slot)
    }

    /// Enables hidden-state tap capture for the given 0-based decoder layer
    /// indices. Each tap captures the attention input `mixed` produced by that
    /// layer's post-PLE hyper-connection mix, in the supplied layer order.
    /// Storage is allocated on the next forward pass (sized to the workspace
    /// token capacity and grown with it) and freed on reconfiguration;
    /// existing model paths allocate nothing while capture is disabled.
    pub fn enable_tap_capture(&mut self, layers: &[usize]) -> Result<(), ModelError> {
        let capture = TapCapture {
            layers: layers.to_vec(),
        };
        capture.validate(self.config.num_hidden_layers)?;
        self.tap_capture = Some(capture);
        self.workspace_generation = self.workspace_generation.wrapping_add(1);
        if let Some(workspace) = self.workspace.as_mut() {
            workspace.taps = None;
        }
        Ok(())
    }

    /// Returns the active tap capture configuration, if enabled.
    pub fn tap_capture(&self) -> Option<&TapCapture> {
        self.tap_capture.as_ref()
    }

    /// Returns the tap buffer populated by the most recent forward pass.
    ///
    /// The valid prefix is `[num_taps, rows, hidden]` contiguous in `dtype`,
    /// where `rows` is the token count of the last call (`forward` or
    /// `forward_last_logits`) and tap slot `i` corresponds to `layers[i]`.
    /// Returns `None` when tap capture is disabled or no forward has completed
    /// since it was enabled.
    pub fn last_taps(&self) -> Option<Qwen4Taps<'_>> {
        let capture = self.tap_capture.as_ref()?;
        let workspace = self.workspace.as_ref()?;
        let taps = workspace.taps.as_ref()?;
        if taps.rows == 0 || taps.layers != capture.layers {
            return None;
        }
        Some(Qwen4Taps {
            buffer: &taps.buffer,
            dtype: self.compute_dtype,
            num_taps: taps.layers.len(),
            rows: taps.rows,
            hidden: self.config.hidden_size,
            layers: &taps.layers,
        })
    }

    /// Lazily allocates per-slot recurrent-state shadow storage on first use
    /// and copies `slot`'s GDN/PLE/QSA device state plus host PLE history into
    /// it. KV cache entries are not snapshotted (they are bounded by
    /// `seq_lens` and overwritten via `slot_mapping`).
    pub fn snapshot_state_slot(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        slot: usize,
    ) -> Result<(), ModelError> {
        rollback::snapshot_state_slot(self, ctx, stream, slot)
    }

    /// Copies all mutable recurrent state for one state slot into another:
    /// GDN conv/SSM, QSA indexer pooled/tail/tail-position, PLE conv state,
    /// and host PLE token history. Both slots are addressed in
    /// `0..total_state_slots`, so cached prefix slots can be saved or restored.
    /// Invalidates any rollback snapshot previously taken for `dst_slot`.
    pub fn copy_state_slot(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        src_slot: usize,
        dst_slot: usize,
    ) -> Result<(), ModelError> {
        state_copy::copy_state_slot(self, ctx, stream, src_slot, dst_slot)
    }

    /// Restores `slot`'s recurrent state and PLE history from the snapshot
    /// taken by [`Self::snapshot_state_slot`], rolling back any state advanced
    /// by rejected speculative tokens. The snapshot remains valid for repeated
    /// restores until overwritten or invalidated by [`Self::reset_state_slot`].
    pub fn restore_state_slot(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        slot: usize,
    ) -> Result<(), ModelError> {
        rollback::restore_state_slot(self, ctx, stream, slot)
    }
}
