// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::path::Path;

use crate::qwen4::{
    DFlash2Config, DFlash2Draft, DFlash2LoadOptions, ExpertOffloadStats, KvTierStats,
    Qwen4KvTierConfig, Qwen4LoadOptions, Qwen4Model, Qwen4OffloadConfig, Qwen4TextConfig,
    Qwen4WeightBreakdown, estimate_qwen4_device_breakdown, estimate_qwen4_weight_breakdown,
    full_attention_layer_count,
};
use kestrel_backend::{Context, Plugin, Stream};
use kestrel_kv::{HybridPrefixCache, PagedKvPool};
use kestrel_plan::{
    DeviceCandidate, ExecutionPlan, PlanModel, PlanRequest, plan_execution_with_fixed_overhead,
    select_compute_dtype,
};
use kestrel_weights::WeightReader;

use super::config::Qwen4EngineConfig;
use super::decode_graph::DecodeGraphRuntime;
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
        Self::load_stages_inner(backends, model_dir, config)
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
        Self::load_stages_inner(backends, model_dir, config)
    }

    fn load_stages_inner(
        backends: &[StageBackend],
        model_dir: &Path,
        config: Qwen4EngineConfig,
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
        let candidates = [DeviceCandidate {
            plugin_id: plugin_name.clone(),
            device_index: backend.device_index,
            caps,
        }];
        let required_kv_blocks = config
            .max_context
            .div_ceil(config.block_size)
            .checked_mul(config.max_sequences)
            .ok_or_else(|| {
                EngineError::InvalidArgument("Qwen4 KV block requirement overflows".to_string())
            })?;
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
        let options = match config.runtime.load_options {
            Some(options) => options,
            None => Qwen4LoadOptions::for_reader(&reader)
                .with_env_overrides()
                .map_err(EngineError::Model)?,
        };
        let (offload, kv_tier) = match &config.runtime.tier_configs {
            Some((offload, kv_tier)) => (offload.clone(), kv_tier.clone()),
            None => (
                Qwen4OffloadConfig::from_env().map_err(EngineError::Model)?,
                Qwen4KvTierConfig::from_env().map_err(EngineError::Model)?,
            ),
        };
        let compute_dtype = select_compute_dtype(&candidates[0], config.compute_dtype)?;
        let weight_breakdown = estimate_qwen4_weight_breakdown(
            &model_config,
            &reader,
            options,
            compute_dtype,
            config.max_context,
        )
        .map_err(EngineError::Model)?;
        let target_weight_bytes = planned_qwen4_weight_bytes(weight_breakdown, offload.as_ref());
        let estimate = estimate_qwen4_device_breakdown(
            &model_config,
            &reader,
            options,
            compute_dtype,
            config.max_context,
            config.max_sequences,
            config.prefix_state_slots,
            draft_plan.as_ref().map(|(_, draft_config, _)| draft_config),
        )
        .map_err(EngineError::Model)?;
        // Keep optional DFlash2 draft weights resident in the planner charge,
        // matching `estimate.total_weight_bytes()` when offload is disabled.
        let planned_weight_bytes = target_weight_bytes + estimate.draft_weight_bytes;
        let vram_reported =
            candidates[0].caps.vram_free_bytes > 0 || candidates[0].caps.vram_total_bytes > 0;
        let (kv_cache_resident, kv_blocks_per_stage) = qwen4_plan_kv_policy(
            &config,
            required_kv_blocks,
            vram_reported,
            kv_tier.is_some(),
        );
        let plan_request = PlanRequest {
            model: PlanModel {
                num_layers: model_config.num_hidden_layers,
                num_kv_layers: full_attention_layer_count(&model_config),
                num_kv_heads: model_config.num_key_value_heads,
                head_dim: model_config.head_dim,
                weight_bytes: planned_weight_bytes,
            },
            pipeline_stages: 1,
            block_size: config.block_size,
            max_context: config.max_context,
            max_sequences: config.max_sequences,
            preferred_dtype: config.compute_dtype,
            kv_blocks_per_stage,
            kv_cache_resident,
        };
        let plan = plan_execution_with_fixed_overhead(
            &candidates,
            &plan_request,
            estimate.fixed_overhead_bytes(),
        )?;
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
            let mut cache =
                HybridPrefixCache::new_state_slots(state_slots as i32, prefix_state_slots)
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

/// Selects planner KV residency and per-stage block override for Qwen4.
///
/// Tiered KV is never charged as resident VRAM and leaves capacity derivation
/// to the planner's tiered branch unless the caller supplied an explicit
/// `kv_blocks_override`. Non-tiered devices that report no VRAM keep the
/// explicit-required-blocks fallback.
pub(crate) fn qwen4_plan_kv_policy(
    config: &Qwen4EngineConfig,
    required_kv_blocks: usize,
    vram_reported: bool,
    kv_tier_enabled: bool,
) -> (bool, Option<usize>) {
    let kv_cache_resident = !kv_tier_enabled;
    let kv_blocks_per_stage = match config.kv_blocks_override {
        Some(blocks) => Some(blocks.max(required_kv_blocks)),
        None if kv_tier_enabled || vram_reported => None,
        None => Some(required_kv_blocks),
    };
    (kv_cache_resident, kv_blocks_per_stage)
}

/// Weight bytes charged to the planner for Qwen4 prepared weights.
///
/// With routed-expert offload enabled, only the dense/non-routed partition plus
/// the bounded host-to-device expert cache fits in device memory; the remaining
/// routed-expert bytes live in the host store and are streamed on demand.
pub(crate) fn planned_qwen4_weight_bytes(
    breakdown: Qwen4WeightBreakdown,
    offload: Option<&Qwen4OffloadConfig>,
) -> u64 {
    match offload {
        Some(config) => {
            breakdown.dense_weight_bytes
                + breakdown.expert_weight_bytes.min(config.vram_cache_bytes)
        }
        None => breakdown.dense_weight_bytes + breakdown.expert_weight_bytes,
    }
}

#[cfg(test)]
mod tests {
    use crate::qwen4::{Qwen4OffloadConfig, Qwen4WeightBreakdown};

    use super::{planned_qwen4_weight_bytes, qwen4_plan_kv_policy};
    use crate::engine::Qwen4EngineConfig;

    fn config() -> Qwen4EngineConfig {
        Qwen4EngineConfig {
            prefix_state_slots: 0,
            radix_eviction_policy: Default::default(),
            hybrid_checkpoints_level: Default::default(),
            post_load_vram_reserve_bytes: 0,
            max_context: 1_048_576,
            max_sequences: 1,
            block_size: 16,
            compute_dtype: None,
            kv_blocks_override: None,
            dflash2_model_dir: None,
            prefill_chunk_tokens: 0,
            runtime: Default::default(),
        }
    }

    #[test]
    fn planned_weight_bytes_charges_dense_plus_bounded_expert_cache() {
        let breakdown = Qwen4WeightBreakdown {
            dense_weight_bytes: 1_000,
            expert_weight_bytes: 9_000,
        };
        assert_eq!(planned_qwen4_weight_bytes(breakdown, None), 10_000);

        let capped = Qwen4OffloadConfig {
            vram_cache_bytes: 2_500,
            store_dir: None,
        };
        assert_eq!(planned_qwen4_weight_bytes(breakdown, Some(&capped)), 3_500);

        let oversized = Qwen4OffloadConfig {
            vram_cache_bytes: 50_000,
            store_dir: None,
        };
        assert_eq!(
            planned_qwen4_weight_bytes(breakdown, Some(&oversized)),
            10_000
        );

        let zero_cache = Qwen4OffloadConfig {
            vram_cache_bytes: 0,
            store_dir: None,
        };
        assert_eq!(
            planned_qwen4_weight_bytes(breakdown, Some(&zero_cache)),
            1_000
        );
    }

    #[test]
    fn engine_config_accepts_1m_context() {
        assert!(config().validate_limits().is_ok());
    }

    #[test]
    fn kv_policy_disables_vram_kv_charge_for_tiered_config() {
        let mut value = config();
        let required = 65_536;
        assert_eq!(
            qwen4_plan_kv_policy(&value, required, true, true),
            (false, None)
        );
        assert_eq!(
            qwen4_plan_kv_policy(&value, required, false, true),
            (false, None)
        );
        assert_eq!(
            qwen4_plan_kv_policy(&value, required, true, false),
            (true, None)
        );
        assert_eq!(
            qwen4_plan_kv_policy(&value, required, false, false),
            (true, Some(required))
        );

        value.kv_blocks_override = Some(required + 16);
        assert_eq!(
            qwen4_plan_kv_policy(&value, required, true, true),
            (false, Some(required + 16))
        );
        value.kv_blocks_override = Some(required - 1);
        assert_eq!(
            qwen4_plan_kv_policy(&value, required, true, true),
            (false, Some(required))
        );
    }
}
