// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::path::Path;

use crate::qwen4::{
    DFlash2Config, DFlash2Draft, DFlash2LoadOptions, ExpertOffloadStats, KvTierStats,
    Qwen4KvTierConfig, Qwen4Model, Qwen4OffloadConfig, Qwen4TextConfig,
};
use kestrel_backend::{Context, Plugin, Stream};
use kestrel_kv::{HybridPrefixCache, PagedKvPool};
use kestrel_plan::{DeviceCandidate, ExecutionPlan};
use kestrel_weights::WeightReader;

use super::config::Qwen4EngineConfig;
use super::decode_graph::DecodeGraphRuntime;
use super::load_plan::LoadPlan;
use super::media::BatchMediaEntry;
use super::prefix::{PrefixSequenceState, validate_prefix_state_config};
use kestrel_engine::types::{EngineError, SpecDecodeStats, StageBackend};
use kestrel_engine::vram::validate_post_load_vram;
use kestrel_engine::{backend_error, validate_stage_plan};

pub struct Qwen4Engine {
    pub(super) decode_graph: DecodeGraphRuntime,
    _plugin: Plugin,
    pub(super) context: Context,
    pub(super) stream: Stream,
    pub(super) model: Qwen4Model,
    pub(super) pool: PagedKvPool,
    pub(super) plan: ExecutionPlan,
    pub(super) config: Qwen4TextConfig,
    pub(super) state_slots: usize,
    pub(super) draft: Option<DFlash2Draft>,
    pub(super) prefill_chunk_tokens: usize,
    pub(super) spec_stats: SpecDecodeStats,
    pub(super) prefix_cache: Option<HybridPrefixCache>,
    pub(super) prefix_sequences: HashMap<usize, PrefixSequenceState>,
    /// Per-request media projections/M-RoPE state for the active eager batch
    /// (empty when no request in the batch carries media).
    pub(super) batch_media: Vec<Option<BatchMediaEntry>>,
    pub(super) batch_has_media: bool,
}

impl Qwen4Engine {
    pub fn load(
        plugin_path: &Path,
        model_dir: &Path,
        config: Qwen4EngineConfig,
    ) -> Result<Self, EngineError> {
        let backend = StageBackend {
            plugin_path: plugin_path.to_path_buf(),
            device_index: 0,
        };
        Self::load_stages(&[backend], model_dir, config)
    }

    pub fn load_stages(
        backends: &[StageBackend],
        model_dir: &Path,
        config: Qwen4EngineConfig,
    ) -> Result<Self, EngineError> {
        Self::load_stages_inner(backends, model_dir, config, Default::default())
    }

    /// Loads a Qwen4 engine with explicit routed-expert offload and KV-tier
    /// configurations, bypassing environment discovery for both tiers.
    /// `None` disables the respective tier.
    pub fn load_stages_with_tier_configs(
        backends: &[StageBackend],
        model_dir: &Path,
        mut config: Qwen4EngineConfig,
        offload: Option<Qwen4OffloadConfig>,
        kv_tier: Option<Qwen4KvTierConfig>,
    ) -> Result<Self, EngineError> {
        config.runtime.tier_configs = Some((offload, kv_tier));
        Self::load_stages_inner(backends, model_dir, config, Default::default())
    }

    /// Resource ceilings for model packages sharing this engine, in bytes.
    pub fn load_stages_with_backing(
        backends: &[StageBackend],
        model_dir: &Path,
        config: Qwen4EngineConfig,
        ram: Option<u64>,
        ssd: Option<u64>,
        root: Option<std::path::PathBuf>,
    ) -> Result<Self, EngineError> {
        Self::load_stages_inner(
            backends,
            model_dir,
            config,
            super::BackingBudget { ram, ssd, root },
        )
    }

    pub(crate) fn load_stages_inner(
        backends: &[StageBackend],
        model_dir: &Path,
        config: Qwen4EngineConfig,
        budget: super::BackingBudget,
    ) -> Result<Self, EngineError> {
        config.validate_limits()?;
        validate_prefix_state_config(&config)?;
        let backend = match backends {
            [] => {
                return Err(EngineError::InvalidArgument(
                    "at least one stage backend is required".to_string(),
                ));
            }
            [backend] => backend,
            _ => {
                return Err(EngineError::Unsupported(
                    "multi-stage Qwen4 not yet supported".to_string(),
                ));
            }
        };
        let model_config = Qwen4TextConfig::from_dir(model_dir).map_err(EngineError::Model)?;
        let reader = WeightReader::open(model_dir)?;
        let plugin = Plugin::load(&backend.plugin_path).map_err(backend_error)?;
        let device_count = plugin.device_count();
        if device_count == 0 {
            return Err(EngineError::Unsupported(
                "stage 0 backend plugin exposes no devices".to_string(),
            ));
        }
        if backend.device_index >= device_count {
            return Err(EngineError::InvalidArgument(format!(
                "stage 0 device_index {} is out of range for device count {device_count}",
                backend.device_index
            )));
        }
        let caps = plugin
            .device_caps(backend.device_index)
            .map_err(backend_error)?;
        let plugin_name = plugin.metadata().name.clone();
        let device = DeviceCandidate {
            plugin_id: plugin_name.clone(),
            device_index: backend.device_index,
            caps,
        };
        let draft_plan = match &config.dflash2_model_dir {
            None => None,
            Some(draft_dir) => {
                let draft_config = DFlash2Config::from_dir(draft_dir).map_err(|error| {
                    EngineError::Model(crate::ModelError::Config(error.to_string()))
                })?;
                if draft_config.vocab_size != model_config.vocab_size {
                    return Err(EngineError::Unsupported(format!(
                        "dflash2 draft vocab_size {} does not match target vocab_size {}",
                        draft_config.vocab_size, model_config.vocab_size
                    )));
                }
                if draft_config.hidden_size != model_config.hidden_size {
                    return Err(EngineError::Unsupported(format!(
                        "dflash2 draft hidden_size {} does not match target hidden_size {}",
                        draft_config.hidden_size, model_config.hidden_size
                    )));
                }
                let mut tap_layers = Vec::with_capacity(draft_config.target_layer_ids.len());
                for &layer in &draft_config.target_layer_ids {
                    let tap = layer.checked_add(1).ok_or_else(|| {
                        EngineError::Unsupported("dflash2 target layer id overflows".to_string())
                    })?;
                    if tap >= model_config.num_hidden_layers {
                        return Err(EngineError::Unsupported(format!(
                            "dflash2 tap layer {tap} is outside target num_hidden_layers {}",
                            model_config.num_hidden_layers
                        )));
                    }
                    tap_layers.push(tap);
                }
                Some((draft_dir.clone(), draft_config, tap_layers))
            }
        };
        let mut load = LoadPlan::resolve(
            &device,
            &config,
            &model_config,
            &reader,
            draft_plan.as_ref().map(|(_, draft, _)| draft),
        )?;
        budget.apply(&mut load, &model_config, &reader)?;
        let LoadPlan {
            plan,
            options,
            offload,
            kv_tier,
            shared,
        } = load;
        validate_stage_plan(&plan, 1, model_config.num_hidden_layers)?;
        let stage = plan
            .stages
            .first()
            .ok_or_else(|| EngineError::Unsupported("execution plan has no stages".to_string()))?;
        if stage.device.plugin_id != plugin_name
            || stage.device.device_index != backend.device_index
        {
            return Err(EngineError::Unsupported(format!(
                "execution plan stage 0 device {}/{} does not match backend {}/{}",
                stage.device.plugin_id,
                stage.device.device_index,
                plugin_name,
                backend.device_index
            )));
        }
        let context = plugin
            .open_context(stage.device.device_index)
            .map_err(backend_error)?;
        let stream = context.create_stream().map_err(backend_error)?;
        let state_slots = config.max_sequences;
        let prefix_state_slots = config.prefix_state_slots;
        let prefix_start = i32::try_from(state_slots)
            .map_err(|_| EngineError::InvalidArgument("state slot count exceeds i32".into()))?;
        if prefix_state_slots > (i32::MAX - prefix_start) as usize {
            return Err(EngineError::InvalidArgument(
                "prefix state slot range exceeds i32".into(),
            ));
        }
        let use_prefix_cache = prefix_state_slots > 0;
        let mut model = Qwen4Model::load_with_prefix_slots_offload_and_kv_tier(
            &context,
            &stream,
            model_config.clone(),
            &reader,
            stage.compute_dtype,
            plan.max_context,
            plan.block_size,
            stage.num_kv_blocks,
            state_slots,
            prefix_state_slots,
            options,
            offload,
            kv_tier,
        )?;
        if let Some((combined, cap)) = shared {
            model.share_staging_budget(combined, cap);
        }
        if model.active_state_slots() != state_slots
            || model.prefix_state_slots() != prefix_state_slots
        {
            return Err(EngineError::Backend(format!(
                "Qwen4 model loaded {} active and {} prefix state slots, expected {state_slots} and {prefix_state_slots}",
                model.active_state_slots(),
                model.prefix_state_slots()
            )));
        }
        let draft = match draft_plan {
            None => None,
            Some((draft_dir, draft_config, tap_layers)) => {
                let draft_reader = WeightReader::open(&draft_dir)?;
                let draft_options = match config.runtime.dflash2_load_options {
                    Some(options) => options,
                    None => DFlash2LoadOptions::from_env().map_err(EngineError::Model)?,
                };
                let draft = if use_prefix_cache {
                    DFlash2Draft::load_with_prefix_slots_and_options(
                        &context,
                        &stream,
                        draft_config,
                        &draft_reader,
                        stage.compute_dtype,
                        state_slots,
                        prefix_state_slots,
                        plan.max_context,
                        draft_options,
                    )
                } else {
                    DFlash2Draft::load_with_options(
                        &context,
                        &stream,
                        draft_config,
                        &draft_reader,
                        stage.compute_dtype,
                        state_slots,
                        plan.max_context,
                        draft_options,
                    )
                }
                .map_err(EngineError::Model)?;
                if draft.active_slots() != state_slots || draft.prefix_slots() != prefix_state_slots
                {
                    return Err(EngineError::Backend(format!(
                        "dflash2 loaded {} active and {} prefix slots, expected {state_slots} and {prefix_state_slots}",
                        draft.active_slots(),
                        draft.prefix_slots()
                    )));
                }
                model.enable_tap_capture(&tap_layers)?;
                Some(draft)
            }
        };
        validate_post_load_vram(
            &plugin,
            backend.device_index,
            config.post_load_vram_reserve_bytes,
            "qwen4",
        )?;
        let mut pool = PagedKvPool::new(stage.num_kv_blocks, plan.block_size, use_prefix_cache);
        pool.set_requires_state_component(use_prefix_cache);
        let prefix_cache = use_prefix_cache.then(|| {
            let mut cache = HybridPrefixCache::new_state_slots(prefix_start, prefix_state_slots)
                .with_endpoint_capacity(config.max_sequences);
            cache.set_eviction_policy(config.radix_eviction_policy);
            cache.set_checkpoint_level(config.hybrid_checkpoints_level);
            cache
        });
        Ok(Self {
            decode_graph: DecodeGraphRuntime::new(),
            _plugin: plugin,
            context,
            stream,
            model,
            pool,
            plan,
            config: model_config,
            state_slots,
            draft,
            prefill_chunk_tokens: config.prefill_chunk_tokens,
            spec_stats: SpecDecodeStats::default(),
            prefix_cache,
            prefix_sequences: HashMap::new(),
            batch_media: Vec::new(),
            batch_has_media: false,
        })
    }

    pub fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }

    pub fn config(&self) -> &Qwen4TextConfig {
        &self.config
    }

    pub fn state_slots(&self) -> usize {
        self.state_slots
    }

    pub fn dflash2_active(&self) -> bool {
        self.draft.is_some()
    }

    pub fn spec_stats(&self) -> SpecDecodeStats {
        self.spec_stats
    }

    /// True when routed-expert host offload with tiered device caching is active.
    pub fn offload_enabled(&self) -> bool {
        self.model.offload_enabled()
    }

    /// Cumulative routed-expert offload counters, or `None` when offload is disabled.
    pub fn expert_offload_stats(&self) -> Option<ExpertOffloadStats> {
        self.model.expert_offload_stats()
    }

    /// True when tiered host/SSD KV cache is active.
    pub fn kv_tier_enabled(&self) -> bool {
        self.model.kv_tier_enabled()
    }

    /// Cumulative tiered KV counters, or `None` when tiered KV is disabled.
    pub fn kv_tier_stats(&self) -> Option<KvTierStats> {
        self.model.kv_tier_stats()
    }
}
