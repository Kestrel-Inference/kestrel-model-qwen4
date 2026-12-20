// SPDX-License-Identifier: Apache-2.0

//! Host-side tiered quantized routed-expert offload for Qwen4-MoE.
//!
//! When enabled, routed expert matrices are stored once during loading into a
//! host store (memory-backed or a page-aligned pack file) and are not prepared
//! on the device. GGUF quantized expert tensors keep their native raw blocks;
//! other sources use canonical W4/W8 bytes. A bounded device `ExpertPool`
//! caches frequently selected experts under an LRU policy; selected experts
//! that do not fit are computed on the host with the CPU quantized kernels and
//! accumulated into the layer output.
//!
//! Partial layers copy the selected route once as a combined idx/prob host
//! buffer. Once every expert of a layer is resident, its slot map is cached on
//! the device and the layer runs `moe_route` -> `moe_forward_cached` without a
//! host sync. Expert uploads remain one `expert_pool_upload` ABI call per miss;
//! the backend ABI has no batched upload entry.

mod cache;
mod fallback;
mod format;
mod install;
mod load_experts;
mod nvfp4;
mod pack;
mod prefetch;
mod runtime;
mod store;
mod upload;

#[cfg(test)]
mod tests;

pub(super) use load_experts::{
    load_offloaded_hf_experts_packed, load_offloaded_hf_experts_per_expert,
};
pub(super) use pack::has_nvfp4_routed_experts;
pub(super) use runtime::{OffloadRuntime, run_offloaded_moe, validate_offloaded_weights};
pub(super) use store::{MatrixLocation, OffloadedExpert};

use format::LayerFormats;
use format::MatrixFormat;
use pack::PackIdentity;
use store::{HostExpertStore, quantize_for_format};

use std::path::{Path, PathBuf};

use kestrel_quant::{NativeQuantFormat, QuantFormat};
use kestrel_weights::WeightReader;

use super::config::Qwen4TextConfig;
use super::options::Qwen4WeightQuant;
use crate::ModelError;

const VRAM_MB_ENV: &str = "KESTREL_EXPERT_VRAM_MB";
const STORE_DIR_ENV: &str = "KESTREL_EXPERT_STORE_DIR";
const MIB: u64 = 1024 * 1024;

/// Configuration for host-backed routed-expert offload with a bounded device
/// expert cache.
///
/// Presence of `KESTREL_EXPERT_VRAM_MB` enables offload through
/// [`Self::from_env`]; `KESTREL_EXPERT_STORE_DIR` selects a file-backed host
/// store (default is memory backing, suitable for small test models).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4OffloadConfig {
    /// Maximum device bytes reserved for cached routed-expert slots. The
    /// loader converts this to `floor(vram_cache_bytes / slot_bytes)` slots
    /// capped at the total number of routed experts.
    pub vram_cache_bytes: u64,
    /// Directory for the file-backed `experts.qpack` host store. `None` keeps
    /// the quantized expert bytes in host memory.
    pub store_dir: Option<PathBuf>,
}

impl Qwen4OffloadConfig {
    /// Reads load-time offload configuration from the environment.
    ///
    /// Returns `Ok(None)` when `KESTREL_EXPERT_VRAM_MB` is unset. The
    /// environment is read only here during model loading, never on a forward
    /// hot path.
    pub fn from_env() -> Result<Option<Self>, ModelError> {
        Self::from_env_entries(
            std::env::var_os(VRAM_MB_ENV).map(|value| (VRAM_MB_ENV, value)),
            std::env::var_os(STORE_DIR_ENV).map(|value| (STORE_DIR_ENV, value)),
        )
    }

    fn from_env_entries(
        vram_entry: Option<(&'static str, std::ffi::OsString)>,
        store_entry: Option<(&'static str, std::ffi::OsString)>,
    ) -> Result<Option<Self>, ModelError> {
        let Some((vram_env, raw_mb)) = vram_entry else {
            return Ok(None);
        };
        let text = raw_mb
            .to_str()
            .ok_or_else(|| ModelError::Config(format!("{vram_env} is not valid UTF-8")))?;
        let vram_cache_bytes = parse_vram_mb_named(text, vram_env)?;
        let store_dir = match store_entry {
            None => None,
            Some((store_env, raw_dir)) => {
                let path = PathBuf::from(raw_dir);
                if path.as_os_str().is_empty() {
                    return Err(ModelError::Config(format!("{store_env} must not be empty")));
                }
                std::fs::create_dir_all(&path).map_err(|error| {
                    ModelError::Config(format!(
                        "failed to create {store_env} directory '{}': {error}",
                        path.display()
                    ))
                })?;
                Some(path)
            }
        };
        Ok(Some(Self {
            vram_cache_bytes,
            store_dir,
        }))
    }

    /// Validates that the configured store directory exists (creating it when
    /// file-backed).
    pub(super) fn prepare_store_dir(&self) -> Result<Option<&Path>, ModelError> {
        let Some(dir) = self.store_dir.as_deref() else {
            return Ok(None);
        };
        std::fs::create_dir_all(dir).map_err(|error| {
            ModelError::Weights(format!(
                "failed to create expert store directory '{}': {error}",
                dir.display()
            ))
        })?;
        Ok(Some(dir))
    }
}

/// Cumulative stats for host-offloaded routed-expert execution.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ExpertOffloadStats {
    /// Distinct selected `(layer, expert)` cache lookups that hit; an
    /// all-resident layer counts selected `(token, rank)` dispatches because it
    /// skips the route host sync.
    pub hits: u64,
    /// Distinct selected `(layer, expert)` cache lookups that missed.
    pub misses: u64,
    /// Successful device pool uploads performed for cache misses.
    pub uploads: u64,
    /// Cached expert slots evicted to make room for a miss.
    pub evictions: u64,
    /// Quantized bytes (data + scales, after any canonical upload conversion)
    /// uploaded to the device pool.
    pub upload_bytes: u64,
    /// Missing `(token, rank)` expert contributions computed with CPU kernels.
    pub cpu_fallbacks: u64,
    /// Number of device cache slots currently occupied.
    pub resident_slots: usize,
    /// Maximum number of device cache slots configured for the pool.
    pub max_slots: usize,
    /// Pack file path when the host store is file-backed.
    pub store_path: Option<PathBuf>,
}

#[cfg(test)]
pub(super) fn parse_vram_mb(text: &str) -> Result<u64, ModelError> {
    parse_vram_mb_named(text, VRAM_MB_ENV)
}

fn parse_vram_mb_named(text: &str, env_name: &str) -> Result<u64, ModelError> {
    let trimmed = text.trim();
    let mb: u64 = trimmed.parse().map_err(|_| {
        ModelError::Config(format!(
            "{env_name} must be a non-negative integer number of MiB, got '{text}'"
        ))
    })?;
    mb.checked_mul(MIB)
        .ok_or_else(|| ModelError::Config(format!("{env_name} value {mb} MiB overflows u64 bytes")))
}

/// Maps configured routed-expert storage to a supported quantized host
/// format. Dense routed experts cannot be offloaded.
pub(super) fn expert_format_for_quant(
    quant: Qwen4WeightQuant,
) -> Result<kestrel_quant::QuantFormat, ModelError> {
    match quant {
        Qwen4WeightQuant::W4Group32 => Ok(kestrel_quant::QuantFormat::W4Group32),
        Qwen4WeightQuant::W8PerChannel => Ok(kestrel_quant::QuantFormat::W8PerChannel),
        Qwen4WeightQuant::Dense => Err(ModelError::Unsupported(
            "Qwen4 expert offload requires quantized routed experts (W4Group32 or W8PerChannel); \
             routed experts are configured as Dense; set KESTREL_EXPERT_QUANT=w4 or w8"
                .to_string(),
        )),
    }
}

/// Shared loading target used by the HF and GGUF MoE loaders to quantize and
/// append routed experts into the host store. When an existing validated pack
/// is reused, the loader returns precomputed descriptors for each layer without
/// reading or quantizing routed-expert tensors.
pub(super) struct OffloadLoad {
    format: QuantFormat,
    layer_formats: Vec<LayerFormats>,
    store: std::cell::RefCell<HostExpertStore>,
    reused_layers: Option<Vec<Vec<OffloadedExpert>>>,
}

impl OffloadLoad {
    /// Creates a fresh loading target (memory-backed when `store_dir` is
    /// `None`). File-backed stores build into a temp pack and require
    /// [`Self::into_store`] to seal.
    #[cfg(test)]
    pub(super) fn new(format: QuantFormat, store_dir: Option<&Path>) -> Result<Self, ModelError> {
        let store = HostExpertStore::new(format, store_dir)?;
        Ok(Self {
            format,
            layer_formats: Vec::new(),
            store: std::cell::RefCell::new(store),
            reused_layers: None,
        })
    }

    /// Opens a reusable pack when the existing `experts.qpack` matches the
    /// source fingerprint, geometry, per-layer formats, layout version, and
    /// expected total length; otherwise prepares a fresh temporary pack.
    pub(super) fn open(
        format: QuantFormat,
        config: &Qwen4TextConfig,
        reader: &WeightReader,
        store_dir: Option<&Path>,
    ) -> Result<Self, ModelError> {
        let identity = PackIdentity::for_model(format, config, reader)?;
        let store = HostExpertStore::open_for_identity(&identity, store_dir)?;
        let reused_layers = if store.reused() {
            Some(identity.plan()?.layers)
        } else {
            None
        };
        Ok(Self {
            format,
            layer_formats: identity.layer_formats,
            store: std::cell::RefCell::new(store),
            reused_layers,
        })
    }

    pub(super) fn reused(&self) -> bool {
        self.store.borrow().reused()
    }

    pub(super) fn canonical_format(&self) -> QuantFormat {
        self.format
    }

    /// Returns planned descriptors for `layer_idx` when this load reused an
    /// existing pack.
    pub(super) fn reused_layer(&self, layer_idx: usize) -> Option<Vec<OffloadedExpert>> {
        self.reused_layers
            .as_ref()
            .and_then(|layers| layers.get(layer_idx))
            .cloned()
    }

    /// Returns the storage formats planned for `layer_idx`. Generic fresh
    /// targets without a model identity use the configured canonical format.
    pub(super) fn formats_for_layer(&self, layer_idx: usize) -> Result<LayerFormats, ModelError> {
        if let Some(formats) = self.layer_formats.get(layer_idx) {
            return Ok(*formats);
        }
        if self.layer_formats.is_empty() {
            let canonical = MatrixFormat::Canonical(self.format);
            return Ok(LayerFormats {
                gate_up: canonical,
                down: canonical,
            });
        }
        Err(ModelError::Weights(format!(
            "expert load target has no format plan for layer {layer_idx}"
        )))
    }

    /// Quantizes one routed-expert matrix as canonical f32-derived bytes and
    /// appends it to the host store.
    pub(super) fn store_matrix(
        &self,
        values: &[f32],
        rows: u64,
        cols: u64,
        label: &str,
    ) -> Result<MatrixLocation, ModelError> {
        if self.reused_layers.is_some() {
            return Err(ModelError::Weights(format!(
                "reused expert pack attempted to store matrix '{label}'"
            )));
        }
        let (data, scales) = quantize_for_format(values, rows, cols, self.format, label)?;
        let mut store = self.store.borrow_mut();
        store.append_matrix(
            MatrixFormat::Canonical(self.format),
            rows,
            cols,
            &data,
            &scales,
        )
    }

    /// Appends one canonical NVFP4 matrix payload (codes + scales with trailing
    /// global scale) directly to the host store.
    pub(super) fn store_nvfp4_matrix(
        &self,
        data: &[u8],
        scales_with_global: &[u8],
        rows: u64,
        cols: u64,
        label: &str,
    ) -> Result<MatrixLocation, ModelError> {
        if self.reused_layers.is_some() {
            return Err(ModelError::Weights(format!(
                "reused expert pack attempted to store matrix '{label}'"
            )));
        }
        let mut store = self.store.borrow_mut();
        store.append_matrix(MatrixFormat::Nvfp4, rows, cols, data, scales_with_global)
    }

    /// Appends one native raw block matrix directly to the host store without
    /// dequantize/requantize.
    pub(super) fn store_native_matrix(
        &self,
        data: &[u8],
        format: NativeQuantFormat,
        rows: u64,
        cols: u64,
        label: &str,
    ) -> Result<MatrixLocation, ModelError> {
        if self.reused_layers.is_some() {
            return Err(ModelError::Weights(format!(
                "reused expert pack attempted to store matrix '{label}'"
            )));
        }
        let mut store = self.store.borrow_mut();
        store.append_matrix(MatrixFormat::Native(format), rows, cols, data, &[])
    }

    /// Seals a file-backed temporary pack over `experts.qpack` and returns the
    /// finished store.
    pub(super) fn into_store(self) -> Result<HostExpertStore, ModelError> {
        let mut store = self.store.into_inner();
        store.seal()?;
        Ok(store)
    }
}
