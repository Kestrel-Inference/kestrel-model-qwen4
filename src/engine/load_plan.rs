// SPDX-License-Identifier: Apache-2.0

use super::config::Qwen4EngineConfig;
use super::placement::Placement;
use crate::qwen4::{
    DFlash2Config, Qwen4KvTierConfig, Qwen4LoadOptions, Qwen4OffloadConfig, Qwen4TextConfig,
    Qwen4WeightBreakdown, estimate_qwen4_weight_breakdown, full_attention_layer_count,
};
use kestrel_engine::EngineError;
use kestrel_plan::{DeviceCandidate, ExecutionPlan, PlanModel, PlanRequest, select_compute_dtype};
use kestrel_weights::WeightReader;

pub(super) struct LoadPlan {
    pub plan: ExecutionPlan,
    pub options: Qwen4LoadOptions,
    pub offload: Option<Qwen4OffloadConfig>,
    pub kv_tier: Option<Qwen4KvTierConfig>,
    pub shared: Option<(u64, u64)>,
}

impl LoadPlan {
    pub fn resolve(
        device: &DeviceCandidate,
        config: &Qwen4EngineConfig,
        model_config: &Qwen4TextConfig,
        reader: &WeightReader,
        draft: Option<&DFlash2Config>,
    ) -> Result<Self, EngineError> {
        let required_kv_blocks = config
            .max_context
            .div_ceil(config.block_size)
            .checked_mul(config.max_sequences)
            .ok_or_else(|| {
                EngineError::InvalidArgument("Qwen4 KV block requirement overflows".to_string())
            })?;
        let options = match config.runtime.load_options {
            Some(options) => options,
            None => Qwen4LoadOptions::for_reader(reader)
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
        let compute_dtype = select_compute_dtype(device, config.compute_dtype)?;
        let weight_breakdown = estimate_qwen4_weight_breakdown(
            model_config,
            reader,
            options,
            compute_dtype,
            config.max_context,
        )
        .map_err(EngineError::Model)?;
        let target_weight_bytes = planned_qwen4_weight_bytes(weight_breakdown, offload.as_ref());
        let slots = config
            .max_sequences
            .checked_add(config.prefix_state_slots)
            .ok_or_else(|| EngineError::InvalidArgument("state slot count overflow".into()))?;
        let estimate = crate::qwen4::estimate_residency(
            model_config,
            compute_dtype,
            config.max_context,
            slots,
            draft,
            target_weight_bytes,
        )
        .map_err(EngineError::Model)?;
        let planned_weight_bytes = estimate.total_weight_bytes();
        let vram_reported = device.caps.vram_free_bytes > 0 || device.caps.vram_total_bytes > 0;
        let (kv_cache_resident, kv_blocks_per_stage) =
            qwen4_plan_kv_policy(config, required_kv_blocks, vram_reported, kv_tier.is_some());
        let plan_request = PlanRequest {
            model: PlanModel {
                num_layers: model_config.num_hidden_layers,
                num_kv_layers: full_attention_layer_count(model_config),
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
        let automatic = config.runtime.tier_configs.is_none();
        let expert_cap = target_weight_bytes - weight_breakdown.dense_weight_bytes;
        let can_offload = offload.is_some()
            || (automatic
                && vram_reported
                && (options.experts != crate::qwen4::Qwen4WeightQuant::Dense
                    || crate::qwen4::has_nvfp4_routed_experts(model_config, reader)
                        .map_err(EngineError::Model)?));
        let movable = if can_offload { expert_cap } else { 0 };
        let tier_workspace = if automatic || kv_tier.is_some() {
            tier_workspace(model_config, config, compute_dtype)?
        } else {
            None
        };
        let fixed = estimate
            .fixed_overhead_bytes()
            .checked_add(config.post_load_vram_reserve_bytes)
            .ok_or_else(|| {
                EngineError::InvalidArgument("state and VRAM reserve overflow".into())
            })?;
        let placement = Placement::resolve(device, plan_request, fixed, movable, tier_workspace)?;
        let shared = if placement.tier_kv && movable > placement.expert_bytes {
            let combined = placement
                .expert_bytes
                .checked_add(tier_workspace.unwrap_or_default())
                .ok_or_else(|| {
                    EngineError::InvalidArgument("shared device budget overflow".into())
                })?;
            Some((combined, movable))
        } else {
            None
        };
        let offload = match offload {
            Some(config) => Some(Qwen4OffloadConfig {
                vram_cache_bytes: placement.expert_bytes,
                ..config
            }),
            None if placement.expert_bytes < movable => Some(Qwen4OffloadConfig {
                vram_cache_bytes: placement.expert_bytes,
                store_dir: None,
            }),
            None => None,
        };
        let kv_tier = kv_tier.or_else(|| {
            placement.tier_kv.then(|| Qwen4KvTierConfig {
                ram_cache_bytes: tier_workspace.unwrap_or_default(),
                ..Default::default()
            })
        });
        Ok(Self {
            plan: placement.plan,
            shared,
            options,
            offload,
            kv_tier,
        })
    }
}

fn tier_workspace(
    model_config: &Qwen4TextConfig,
    config: &Qwen4EngineConfig,
    compute_dtype: u32,
) -> Result<Option<u64>, EngineError> {
    if !model_config.qsa_enabled(config.max_context) {
        return Ok(None);
    }
    let elem_size =
        crate::validate::compute_elem_size(compute_dtype).map_err(EngineError::Model)?;
    let max_tokens = config
        .max_context
        .checked_mul(config.max_sequences)
        .ok_or_else(|| EngineError::InvalidArgument("prefill capacity overflow".into()))?;
    let tokens = match config.prefill_chunk_tokens {
        0 => max_tokens,
        limit => max_tokens.min(limit.max(config.max_sequences)),
    };
    Ok(Some(
        crate::qwen4::tier_workspace_bytes(model_config, elem_size, tokens)
            .map_err(EngineError::Model)?,
    ))
}

fn qwen4_plan_kv_policy(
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
fn planned_qwen4_weight_bytes(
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
