// SPDX-License-Identifier: Apache-2.0

//! Parses `KestrelModelCreateArgs::options_json` into a [`Qwen4EngineConfig`].
//!
//! All keys are camelCase JSON option names; unknown keys, malformed values,
//! and dependent-option violations are reported as invalid arguments.

use std::path::{Path, PathBuf};

use kestrel_kv::{HybridCheckpointLevel, RadixEvictionPolicy};
use serde_json::{Map, Value};

use super::super::engine::{Qwen4EngineConfig, Qwen4RuntimeOptions, default_dflash2_sidecar_dir};
use crate::qwen4::{
    DraftLoadOptions, Qwen4KvQuant, Qwen4KvTierConfig, Qwen4LoadOptions, Qwen4OffloadConfig,
    Qwen4WeightQuant,
};

pub(super) const DEFAULT_PREFILL_CHUNK_TOKENS: usize = 512;
pub(super) const DEFAULT_PREFIX_STATE_SLOTS: usize = 4;
pub(super) const DEFAULT_POST_LOAD_VRAM_RESERVE_BYTES: u64 = 512 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

pub(super) struct BaseCreateConfig<'a> {
    pub(super) max_context: usize,
    pub(super) max_sequences: usize,
    pub(super) block_size: usize,
    pub(super) compute_dtype: Option<u32>,
    pub(super) kv_blocks_override: Option<usize>,
    pub(super) model_dir: &'a Path,
}

pub(super) fn parse_engine_config(
    base: BaseCreateConfig<'_>,
    options_json: &[u8],
) -> Result<(Qwen4EngineConfig, crate::engine::BackingBudget), String> {
    let mut budget = crate::engine::BackingBudget::default();
    let options = parse_options_object(options_json)?;
    let mut prefill_chunk_tokens: Option<usize> = None;
    let mut prefix_state_slots: Option<usize> = None;
    let mut radix_eviction_policy: Option<RadixEvictionPolicy> = None;
    let mut hybrid_checkpoints_level: Option<HybridCheckpointLevel> = None;
    let mut vram_reserve_bytes: Option<u64> = None;
    let mut dflash2_model_dir: Option<PathBuf> = None;
    let mut disable_dflash2: Option<bool> = None;
    let mut dense_quant: Option<Qwen4WeightQuant> = None;
    let mut expert_quant: Option<Qwen4WeightQuant> = None;
    let mut dflash2_dense_quant = None;
    let mut expert_vram_mb: Option<u64> = None;
    let mut expert_store_dir: Option<PathBuf> = None;
    let mut kv_tier_ram_mb: Option<u64> = None;
    let mut kv_store_dir: Option<PathBuf> = None;
    let mut kv_quant: Option<Qwen4KvQuant> = None;

    for (key, value) in &options {
        match key.as_str() {
            "prefillChunkTokens" => {
                prefill_chunk_tokens = Some(usize_option(key, value)?);
            }
            "prefixStateSlots" => {
                prefix_state_slots = Some(usize_option(key, value)?);
            }
            "radixEvictionPolicy" => {
                let text = string_option(key, value)?;
                radix_eviction_policy = Some(
                    RadixEvictionPolicy::parse_str(&text)
                        .map_err(|error| format!("{key}: {error}"))?,
                );
            }
            "hybridCheckpointsLevel" => {
                let text = string_option(key, value)?;
                hybrid_checkpoints_level = Some(
                    HybridCheckpointLevel::parse_str(&text)
                        .map_err(|error| format!("{key}: {error}"))?,
                );
            }
            "tierRamMb" => budget.ram = Some(mib_to_bytes(key, u64_option(key, value)?)?),
            "tierSsdMb" => budget.ssd = Some(mib_to_bytes(key, u64_option(key, value)?)?),
            "tierStoreDir" => budget.root = Some(path_option(key, value)?),
            "vramReserveBytes" => {
                vram_reserve_bytes = Some(u64_option(key, value)?);
            }
            "dflash2ModelDir" => {
                dflash2_model_dir = Some(path_option(key, value)?);
            }
            "disableDflash2" => {
                disable_dflash2 = Some(bool_option(key, value)?);
            }
            "denseQuant" => {
                dense_quant = Some(quant_option(key, value)?);
            }
            "expertQuant" => {
                expert_quant = Some(quant_option(key, value)?);
            }
            "dflash2DenseQuant" => {
                let text = string_option(key, value)?;
                let parsed = DraftLoadOptions::parse_dense(&text)
                    .map_err(|message| format!("{key}: {message}"))?;
                dflash2_dense_quant = Some(parsed);
            }
            "expertVramMb" => {
                expert_vram_mb = Some(u64_option(key, value)?);
            }
            "expertStoreDir" => {
                expert_store_dir = Some(path_option(key, value)?);
            }
            "kvTierRamMb" => {
                kv_tier_ram_mb = Some(u64_option(key, value)?);
            }
            "kvStoreDir" => {
                kv_store_dir = Some(path_option(key, value)?);
            }
            "kvQuant" => {
                let text = string_option(key, value)?;
                let parsed =
                    Qwen4KvQuant::parse_str(&text).map_err(|error| format!("{key}: {error}"))?;
                kv_quant = Some(parsed);
            }
            other => {
                return Err(format!("unknown engine option `{other}`"));
            }
        }
    }

    if disable_dflash2 == Some(true) && dflash2_model_dir.is_some() {
        return Err("disableDflash2 cannot be combined with dflash2ModelDir".to_string());
    }
    if expert_store_dir.is_some() && expert_vram_mb.is_none() {
        return Err("expertStoreDir requires expertVramMb".to_string());
    }
    if kv_store_dir.is_some() && kv_tier_ram_mb.is_none() {
        return Err("kvStoreDir requires kvTierRamMb".to_string());
    }
    let resolved_dflash2_model_dir = if disable_dflash2 == Some(true) {
        None
    } else if let Some(dir) = dflash2_model_dir {
        Some(dir)
    } else {
        default_dflash2_sidecar_dir(base.model_dir)
    };

    let load_options = if dense_quant.is_some() || expert_quant.is_some() {
        Some(Qwen4LoadOptions {
            dense: dense_quant.unwrap_or_default(),
            experts: expert_quant.unwrap_or_default(),
        })
    } else {
        None
    };
    let dflash2_load_options = dflash2_dense_quant.map(DraftLoadOptions::new);

    let offload = match expert_vram_mb {
        Some(mb) => Some(Qwen4OffloadConfig {
            vram_cache_bytes: mib_to_bytes("expertVramMb", mb)?,
            store_dir: expert_store_dir.take(),
        }),
        None => None,
    };
    let kv_tier = match kv_tier_ram_mb {
        Some(mb) => Some(Qwen4KvTierConfig {
            ram_cache_bytes: mib_to_bytes("kvTierRamMb", mb)?,
            store_dir: kv_store_dir.take(),
            quant: kv_quant.unwrap_or_default(),
        }),
        None => None,
    };
    let tier_configs = if expert_vram_mb.is_some() || kv_tier_ram_mb.is_some() {
        Some((offload, kv_tier))
    } else {
        None
    };

    Ok((
        Qwen4EngineConfig {
            max_context: base.max_context,
            max_sequences: base.max_sequences,
            block_size: base.block_size,
            compute_dtype: base.compute_dtype,
            kv_blocks_override: base.kv_blocks_override,
            dflash2_model_dir: resolved_dflash2_model_dir,
            prefill_chunk_tokens: prefill_chunk_tokens.unwrap_or(DEFAULT_PREFILL_CHUNK_TOKENS),
            prefix_state_slots: prefix_state_slots.unwrap_or(DEFAULT_PREFIX_STATE_SLOTS),
            radix_eviction_policy: radix_eviction_policy.unwrap_or_default(),
            hybrid_checkpoints_level: hybrid_checkpoints_level.unwrap_or_default(),
            post_load_vram_reserve_bytes: vram_reserve_bytes
                .unwrap_or(DEFAULT_POST_LOAD_VRAM_RESERVE_BYTES),
            runtime: Qwen4RuntimeOptions {
                load_options,
                tier_configs,
                dflash2_load_options,
            },
        },
        budget,
    ))
}

fn parse_options_object(options_json: &[u8]) -> Result<Map<String, Value>, String> {
    if options_json.is_empty() {
        return Ok(Map::new());
    }
    let text = std::str::from_utf8(options_json)
        .map_err(|error| format!("options_json is not valid UTF-8: {error}"))?;
    let value: Value = serde_json::from_str(text)
        .map_err(|error| format!("options_json is not valid JSON: {error}"))?;
    match value {
        Value::Object(map) => Ok(map),
        _ => Err("options_json must be a JSON object".to_string()),
    }
}

fn u64_option(key: &str, value: &Value) -> Result<u64, String> {
    match value {
        Value::Number(number) => number
            .as_u64()
            .ok_or_else(|| format!("{key} must be a non-negative integer")),
        Value::String(text) => text
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("{key} must be a non-negative integer, got '{text}'")),
        _ => Err(format!("{key} must be a non-negative integer")),
    }
}

fn usize_option(key: &str, value: &Value) -> Result<usize, String> {
    let raw = u64_option(key, value)?;
    let max = u64::try_from(usize::MAX).unwrap_or(u64::MAX);
    if raw > max {
        return Err(format!("{key} value {raw} does not fit in usize"));
    }
    usize::try_from(raw).map_err(|_| format!("{key} value {raw} does not fit in usize"))
}

fn string_option(key: &str, value: &Value) -> Result<String, String> {
    match value {
        Value::String(text) => Ok(text.clone()),
        _ => Err(format!("{key} must be a string")),
    }
}

fn path_option(key: &str, value: &Value) -> Result<PathBuf, String> {
    let text = string_option(key, value)?;
    if text.trim().is_empty() {
        return Err(format!("{key} must not be empty"));
    }
    Ok(PathBuf::from(text))
}

fn bool_option(key: &str, value: &Value) -> Result<bool, String> {
    match value {
        Value::Bool(flag) => Ok(*flag),
        Value::String(text) => match text.trim().to_ascii_lowercase().as_str() {
            "true" | "1" => Ok(true),
            "false" | "0" => Ok(false),
            _ => Err(format!("{key} must be a boolean, got '{text}'")),
        },
        Value::Number(number) => match number.as_u64() {
            Some(0) => Ok(false),
            Some(1) => Ok(true),
            _ => Err(format!("{key} must be a boolean")),
        },
        _ => Err(format!("{key} must be a boolean")),
    }
}

fn quant_option(key: &str, value: &Value) -> Result<Qwen4WeightQuant, String> {
    let text = string_option(key, value)?;
    Qwen4WeightQuant::parse(&text).map_err(|message| format!("{key}: {message}"))
}

fn mib_to_bytes(key: &str, mb: u64) -> Result<u64, String> {
    mb.checked_mul(MIB)
        .ok_or_else(|| format!("{key} value {mb} MiB overflows u64 bytes"))
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use kestrel_kv::{HybridCheckpointLevel, RadixEvictionPolicy};

    use super::{
        BaseCreateConfig, DEFAULT_POST_LOAD_VRAM_RESERVE_BYTES, DEFAULT_PREFILL_CHUNK_TOKENS,
        DEFAULT_PREFIX_STATE_SLOTS, parse_engine_config,
    };
    use crate::qwen4::{DraftLoadOptions, Qwen4KvQuant, Qwen4OffloadConfig, Qwen4WeightQuant};

    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

    fn base(model_dir: &std::path::Path) -> BaseCreateConfig<'_> {
        BaseCreateConfig {
            max_context: 128,
            max_sequences: 2,
            block_size: 16,
            compute_dtype: Some(kestrel_backend_abi::KESTREL_DTYPE_F32),
            kv_blocks_override: Some(64),
            model_dir,
        }
    }

    fn parse(
        model_dir: &std::path::Path,
        json: &str,
    ) -> Result<crate::engine::Qwen4EngineConfig, String> {
        parse_engine_config(base(model_dir), json.as_bytes()).map(|pair| pair.0)
    }

    #[test]
    fn empty_options_apply_adapter_defaults() {
        let config =
            parse(std::path::Path::new("model-without-sidecar"), "{}").expect("empty options");
        assert_eq!(config.max_context, 128);
        assert_eq!(config.max_sequences, 2);
        assert_eq!(config.block_size, 16);
        assert_eq!(
            config.compute_dtype,
            Some(kestrel_backend_abi::KESTREL_DTYPE_F32)
        );
        assert_eq!(config.kv_blocks_override, Some(64));
        assert_eq!(config.prefill_chunk_tokens, DEFAULT_PREFILL_CHUNK_TOKENS);
        assert_eq!(config.prefix_state_slots, DEFAULT_PREFIX_STATE_SLOTS);
        assert_eq!(
            config.post_load_vram_reserve_bytes,
            DEFAULT_POST_LOAD_VRAM_RESERVE_BYTES
        );
        assert_eq!(config.radix_eviction_policy, RadixEvictionPolicy::StateCost);
        assert_eq!(
            config.hybrid_checkpoints_level,
            HybridCheckpointLevel::ForkEndpoint
        );
        assert!(config.dflash2_model_dir.is_none());
        assert!(config.runtime.load_options.is_none());
        assert!(config.runtime.tier_configs.is_none());
        assert!(config.runtime.dflash2_load_options.is_none());

        let empty = parse_engine_config(base(std::path::Path::new("m")), b"")
            .expect("empty bytes options")
            .0;
        assert_eq!(empty, config);
    }

    #[test]
    fn options_override_every_supported_field() {
        let json = r#"{
            "prefillChunkTokens": "256",
            "prefixStateSlots": 8,
            "radixEvictionPolicy": "lru",
            "hybridCheckpointsLevel": "chunked",
            "vramReserveBytes": "1048576",
            "dflash2ModelDir": "draft-dir",
            "denseQuant": "w8",
            "expertQuant": "W4",
            "dflash2DenseQuant": "none",
            "expertVramMb": 512,
            "expertStoreDir": "experts-dir",
            "kvTierRamMb": "64",
            "kvStoreDir": "kv-dir",
            "kvQuant": "fp8"
        }"#;
        let config = parse(std::path::Path::new("model"), json).expect("valid options");
        assert_eq!(config.prefill_chunk_tokens, 256);
        assert_eq!(config.prefix_state_slots, 8);
        assert_eq!(config.radix_eviction_policy, RadixEvictionPolicy::Lru);
        assert_eq!(
            config.hybrid_checkpoints_level,
            HybridCheckpointLevel::Chunked
        );
        assert_eq!(config.post_load_vram_reserve_bytes, 1_048_576);
        assert_eq!(
            config.dflash2_model_dir,
            Some(std::path::PathBuf::from("draft-dir"))
        );
        let runtime = &config.runtime;
        let load = runtime.load_options.expect("load options");
        assert_eq!(load.dense, Qwen4WeightQuant::W8PerChannel);
        assert_eq!(load.experts, Qwen4WeightQuant::W4Group32);
        assert_eq!(
            runtime.dflash2_load_options,
            Some(DraftLoadOptions::new(
                kestrel_dflash2::DraftDenseQuant::Native
            ))
        );
        let (offload, kv_tier) = runtime.tier_configs.clone().expect("tier configs");
        assert_eq!(
            offload,
            Some(Qwen4OffloadConfig {
                vram_cache_bytes: 512 * 1024 * 1024,
                store_dir: Some(std::path::PathBuf::from("experts-dir")),
            })
        );
        let kv_tier = kv_tier.expect("kv tier config");
        assert_eq!(kv_tier.ram_cache_bytes, 64 * 1024 * 1024);
        assert_eq!(kv_tier.store_dir, Some(std::path::PathBuf::from("kv-dir")));
        assert_eq!(kv_tier.quant, Qwen4KvQuant::Fp8);
    }

    #[test]
    fn boolean_strings_and_numeric_values_parse_robustly() {
        assert_eq!(
            parse(std::path::Path::new("m"), r#"{"disableDflash2": "true"}"#)
                .expect("string true")
                .dflash2_model_dir,
            None
        );
        let disabled =
            parse(std::path::Path::new("m"), r#"{"disableDflash2": true}"#).expect("bool true");
        assert!(disabled.dflash2_model_dir.is_none());
        let enabled = parse(
            std::path::Path::new("m"),
            r#"{"disableDflash2": false, "prefillChunkTokens": 32}"#,
        )
        .expect("bool false");
        assert_eq!(enabled.prefill_chunk_tokens, 32);
        assert!(
            parse(
                std::path::Path::new("m"),
                r#"{"prefillChunkTokens": "not-a-number"}"#
            )
            .is_err()
        );
        assert!(parse(std::path::Path::new("m"), r#"{"disableDflash2": "maybe"}"#).is_err());
    }

    #[test]
    fn auto_sidecar_is_resolved_when_present() {
        let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "kestrel-model-qwen4-options-{}-{id}",
            std::process::id()
        ));
        let sidecar = dir.join("dflash2");
        fs::create_dir_all(&sidecar).expect("create sidecar dir");
        fs::write(sidecar.join("config.json"), b"{}").expect("write config");
        fs::write(sidecar.join("model.safetensors"), b"").expect("write weights");

        let config = parse(&dir, "{}").expect("options with sidecar");
        assert_eq!(config.dflash2_model_dir, Some(sidecar.clone()));

        let disabled = parse(&dir, r#"{"disableDflash2": "true"}"#).expect("disabled");
        assert!(disabled.dflash2_model_dir.is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn kv_quant_without_tier_ram_is_ignored_like_env_defaults() {
        let config = parse(std::path::Path::new("m"), r#"{"kvQuant": "w4"}"#)
            .expect("kvQuant alone is inert");
        assert!(config.runtime.tier_configs.is_none());
    }

    #[test]
    fn invalid_options_are_rejected() {
        for (json, needle) in [
            (r#"{"unknownKey": 1}"#, "unknown engine option"),
            ("not json", "not valid JSON"),
            (r#"[]"#, "JSON object"),
            (r#"{"prefillChunkTokens": -1}"#, "prefillChunkTokens"),
            (r#"{"denseQuant": "fp8"}"#, "denseQuant"),
            (r#"{"expertQuant": 4}"#, "expertQuant"),
            (r#"{"radixEvictionPolicy": "fifo"}"#, "radixEvictionPolicy"),
            (
                r#"{"hybridCheckpointsLevel": "wrong"}"#,
                "hybridCheckpointsLevel",
            ),
            (
                r#"{"kvStoreDir": "dir"}"#,
                "kvStoreDir requires kvTierRamMb",
            ),
            (
                r#"{"expertStoreDir": "dir"}"#,
                "expertStoreDir requires expertVramMb",
            ),
            (
                r#"{"disableDflash2": true, "dflash2ModelDir": "dir"}"#,
                "cannot be combined",
            ),
            (r#"{"dflash2ModelDir": ""}"#, "must not be empty"),
            (
                r#"{"expertVramMb": 18446744073709551615}"#,
                "overflows u64 bytes",
            ),
        ] {
            let error =
                parse(std::path::Path::new("m"), json).expect_err("invalid options must fail");
            assert!(error.contains(needle), "{json}: {error}");
        }
    }
}
