// SPDX-License-Identifier: Apache-2.0

//! Engine configuration for the Qwen4 model package.

use std::path::{Path, PathBuf};

use kestrel_engine::EngineError;
use kestrel_kv::{HybridCheckpointLevel, RadixEvictionPolicy};

use crate::qwen4::{DFlash2LoadOptions, Qwen4KvTierConfig, Qwen4LoadOptions, Qwen4OffloadConfig};

/// Returns `<model_dir>/dflash2` when it contains a DFlash2 draft manifest and
/// safetensors checkpoint, for automatic sidecar discovery.
pub fn default_dflash2_sidecar_dir(model_dir: &Path) -> Option<PathBuf> {
    let candidate = model_dir.join("dflash2");
    let has_config = candidate.join("config.json").is_file();
    let has_weights = candidate.join("model.safetensors").is_file()
        || candidate.join("model.safetensors.index.json").is_file();
    (has_config && has_weights).then_some(candidate)
}

/// Optional explicit runtime overrides parsed from model-package options.
///
/// Each field is `None` when the caller did not supply an override; the engine
/// then falls back to its environment/config discovery defaults.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Qwen4RuntimeOptions {
    pub load_options: Option<Qwen4LoadOptions>,
    pub tier_configs: Option<(Option<Qwen4OffloadConfig>, Option<Qwen4KvTierConfig>)>,
    pub dflash2_load_options: Option<DFlash2LoadOptions>,
}

/// Engine configuration for the Qwen4 model package.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4EngineConfig {
    pub max_context: usize,
    pub max_sequences: usize,
    pub block_size: usize,
    pub compute_dtype: Option<u32>,
    pub kv_blocks_override: Option<usize>,
    /// Optional DFlash2 draft checkpoint directory. `None` disables
    /// speculative drafting and keeps the normal decode path.
    pub dflash2_model_dir: Option<PathBuf>,
    /// Maximum number of prompt tokens per prefill forward pass. `0` disables
    /// chunking and runs one batched prefill forward for all active sequences.
    pub prefill_chunk_tokens: usize,
    /// Dedicated hybrid prefix-state snapshot slots. `0` disables
    /// cross-request prefix state checkpoints.
    pub prefix_state_slots: usize,
    /// Hybrid prefix checkpoint eviction ordering.
    pub radix_eviction_policy: RadixEvictionPolicy,
    /// Hybrid prefix checkpoint tier policy.
    pub hybrid_checkpoints_level: HybridCheckpointLevel,
    /// Minimum free device VRAM required after loading (`0` disables the guard).
    pub post_load_vram_reserve_bytes: u64,
    /// Explicit runtime overrides from model-package options.
    pub runtime: Qwen4RuntimeOptions,
}

impl Qwen4EngineConfig {
    /// Validates generic runtime limits with the shared host error messages.
    pub fn validate_limits(&self) -> Result<(), EngineError> {
        kestrel_engine::validate_runtime_limits(
            self.max_context,
            self.max_sequences,
            self.block_size,
            self.kv_blocks_override,
        )
    }
}
