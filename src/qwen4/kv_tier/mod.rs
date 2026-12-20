// SPDX-License-Identifier: Apache-2.0

//! Host-tiered Qwen4 full-attention KV storage with 4KiB pages and bounded
//! device staging for sparse QSA attention.
//!
//! K and V matrices for every full-attention layer and physical KV block are
//! concatenated into one fixed byte stream with deterministic continuous page
//! addressing: `page_id = global_byte_offset / 4096` and
//! `total_pages = ceil(num_matrices * matrix_bytes / 4096)` (see
//! [`layout::TierLayout`]). No per-matrix padding is added, so rows and
//! matrices may share pages or cross page boundaries.
//!
//! Rows are stored in the configured [`Qwen4KvQuant`] layout:
//! `none` keeps raw compute-dtype bytes, `int8` stores signed 8-bit codes plus
//! one appended f16 row scale, `fp8` stores E4M3 codes plus one appended f16
//! row scale, and `w4` stores group-32 packed nibbles (low nibble first,
//! two's complement) plus one appended f16 scale per group. See
//! [`quant::Qwen4KvQuant`] for exact payload byte layouts and error bounds.

mod file_backing;
mod forward;
mod layout;
mod memory_cache;
mod quant;
mod quant_codec;
mod stage;
mod stage_plan;
mod store;

#[cfg(test)]
mod prefetch_tests;

#[cfg(test)]
mod tests;

pub(super) use forward::run_tiered_qsa_attention;
pub use quant::Qwen4KvQuant;

use std::collections::HashMap;
use std::ffi::OsString;
use std::path::PathBuf;

use kestrel_backend::{Buffer, Context};

use super::config::{Qwen4LayerKind, Qwen4TextConfig};
use crate::ModelError;
use crate::error::backend_error;

use layout::TierLayout;
use stage_plan::SubBatchPlan;
use store::KvTierStore;

const RAM_MB_ENV: &str = "KESTREL_KV_TIER_RAM_MB";
const STORE_DIR_ENV: &str = "KESTREL_KV_STORE_DIR";
const QUANT_ENV: &str = "KESTREL_KV_QUANT";
/// Load-time tuning for the number of query tokens per staged QSA sub-batch.
/// Valid values are `1..=64`; the default is 16. Read once when the KV tier
/// runtime is constructed, never on a forward hot path.
const QUERY_BATCH_ENV: &str = "KESTREL_KV_TIER_QUERY_BATCH";
const DEFAULT_QUERY_BATCH: usize = 16;
const QUERY_BATCH_MIN: usize = 1;
const QUERY_BATCH_MAX: usize = 64;
pub(super) const STORE_FILE_NAME: &str = "kv-pages.bin";
const MIB: u64 = 1024 * 1024;

/// Configuration for host-tiered Qwen4 full-attention KV storage.
///
/// Presence of `KESTREL_KV_TIER_RAM_MB` enables tiered KV through
/// [`Self::from_env`]. `KESTREL_KV_STORE_DIR` selects a file-backed host store
/// at `<dir>/kv-pages.bin`; when unset the store is sparse memory-backed.
/// `KESTREL_KV_QUANT` selects the storage encoding (`none`, `int8`, `fp8`, `w4`;
/// default `none`). `KESTREL_KV_TIER_QUERY_BATCH` optionally picks the staged QSA
/// query sub-batch size (`1..=64`, default 16). `ram_cache_bytes` below one page
/// is clamped to one 4096-byte page.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Qwen4KvTierConfig {
    /// Maximum host RAM bytes reserved for the 4KiB page cache. The runtime
    /// rounds up to whole pages and keeps at least one page.
    pub ram_cache_bytes: u64,
    /// Directory for the file-backed `kv-pages.bin` host store. `None` keeps
    /// all KV pages in sparse host memory.
    pub store_dir: Option<PathBuf>,
    /// Storage quantization mode for KV rows. Defaults to [`Qwen4KvQuant::None`].
    pub quant: Qwen4KvQuant,
}

impl Qwen4KvTierConfig {
    /// Reads load-time KV tier configuration from the environment.
    ///
    /// Returns `Ok(None)` when `KESTREL_KV_TIER_RAM_MB` is unset. The environment
    /// is read only here during model loading, never on a forward hot path.
    pub fn from_env() -> Result<Option<Self>, ModelError> {
        Self::from_env_entries(
            std::env::var_os(RAM_MB_ENV).map(|value| (RAM_MB_ENV, value)),
            std::env::var_os(STORE_DIR_ENV).map(|value| (STORE_DIR_ENV, value)),
            std::env::var_os(QUANT_ENV).map(|value| (QUANT_ENV, value)),
        )
    }

    fn from_env_entries(
        ram_entry: Option<(&'static str, OsString)>,
        store_entry: Option<(&'static str, OsString)>,
        quant_entry: Option<(&'static str, OsString)>,
    ) -> Result<Option<Self>, ModelError> {
        let Some((ram_env, raw_mb)) = ram_entry else {
            return Ok(None);
        };
        let text = raw_mb
            .to_str()
            .ok_or_else(|| ModelError::Config(format!("{ram_env} is not valid UTF-8")))?;
        let quant_text =
            match &quant_entry {
                None => None,
                Some((quant_env, value)) => Some(value.to_str().ok_or_else(|| {
                    ModelError::Config(format!("{quant_env} is not valid UTF-8"))
                })?),
            };
        let (store_env, store_dir) = match store_entry {
            None => (STORE_DIR_ENV, None),
            Some((store_env, value)) => (store_env, Some(value)),
        };
        let config = Self::from_text_named(text, ram_env, store_dir, store_env, quant_text)?;
        if let Some(dir) = &config.store_dir {
            std::fs::create_dir_all(dir).map_err(|error| {
                ModelError::Config(format!(
                    "failed to create {store_env} directory '{}': {error}",
                    dir.display()
                ))
            })?;
        }
        Ok(Some(config))
    }

    #[cfg(test)]
    fn from_text(
        ram_mb: &str,
        store_dir: Option<OsString>,
        quant: Option<&str>,
    ) -> Result<Self, ModelError> {
        Self::from_text_named(ram_mb, RAM_MB_ENV, store_dir, STORE_DIR_ENV, quant)
    }

    fn from_text_named(
        ram_mb: &str,
        ram_env: &str,
        store_dir: Option<OsString>,
        store_env: &str,
        quant: Option<&str>,
    ) -> Result<Self, ModelError> {
        let ram_cache_bytes = parse_ram_mb_named(ram_mb, ram_env)?;
        let store_dir = match store_dir {
            None => None,
            Some(raw_dir) => {
                let path = PathBuf::from(raw_dir);
                if path.as_os_str().is_empty() {
                    return Err(ModelError::Config(format!("{store_env} must not be empty")));
                }
                Some(path)
            }
        };
        let quant = match quant {
            None => Qwen4KvQuant::None,
            Some(text) => Qwen4KvQuant::parse_str(text)?,
        };
        Ok(Self {
            ram_cache_bytes,
            store_dir,
            quant,
        })
    }

    /// Path of the file-backed KV page store when a store directory is set.
    pub fn store_file_path(&self) -> Option<PathBuf> {
        self.store_dir.as_ref().map(|dir| dir.join(STORE_FILE_NAME))
    }
}

/// Cumulative stats for host-tiered Qwen4 KV execution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KvTierStats {
    /// 4KiB pages read from the backing store: synchronous cache-miss loads
    /// plus accepted asynchronous prefetch reads, counted once per page read.
    pub page_reads: u64,
    /// 4KiB pages written through to the backing store.
    pub page_writes: u64,
    /// Host page cache hits for page loads.
    pub cache_hits: u64,
    /// Host page cache misses for page loads.
    pub cache_misses: u64,
    /// Host page cache LRU evictions.
    pub evictions: u64,
    /// KV token rows staged into device buffers for tiered QSA attention.
    pub staged_tokens: u64,
    /// Tiered `qsa_attention` calls issued.
    pub attention_calls: u64,
    /// Configured KV storage quantization mode.
    pub quant: Qwen4KvQuant,
}

pub(super) struct StageBuffers {
    pub(super) rows: usize,
    pub(super) tokens: usize,
    /// Single staging allocation: contiguous K then V rows followed by the
    /// current sub-batch's selected indices, identity block table, seq_len and
    /// query_len so one H2D copy uploads both matrices and metadata.
    pub(super) upload: Buffer,
}

/// Reusable host staging buffers shared across layers and query sub-batches.
#[derive(Default)]
struct KvTierScratch {
    selected_bytes: Vec<u8>,
    key_map: HashMap<(usize, usize), i32>,
    upload_host: Vec<u8>,
    kv_host: Vec<u8>,
    current_plan: SubBatchPlan,
    next_plan: SubBatchPlan,
}

/// Mutable host-side KV tier runtime attached to a loaded Qwen4 model.
pub(crate) struct KvTierRuntime {
    store: KvTierStore,
    layer_slots: Vec<Option<usize>>,
    selected_width: usize,
    query_batch: usize,
    stage: Option<StageBuffers>,
    kv_stage: Option<Buffer>,
    scratch: KvTierScratch,
    staged_tokens: u64,
    attention_calls: u64,
}

impl KvTierRuntime {
    pub(super) fn new(
        config: &Qwen4TextConfig,
        elem_size: u64,
        block_size: usize,
        num_kv_blocks: usize,
        tier_config: &Qwen4KvTierConfig,
    ) -> Result<Self, ModelError> {
        if config.num_key_value_heads == 0 || config.head_dim == 0 {
            return Err(ModelError::Config(
                "KV tier requires positive QKV head geometry".to_string(),
            ));
        }
        let selected_width = config.indexer_selected_width();
        if selected_width == 0 {
            return Err(ModelError::Config(
                "KV tier requires a positive QSA selected-index width".to_string(),
            ));
        }
        let mut layer_slots = Vec::new();
        layer_slots
            .try_reserve_exact(config.num_hidden_layers)
            .map_err(|_| ModelError::Backend("failed to allocate KV tier layer map".to_string()))?;
        let mut num_kv_layers = 0usize;
        for layer_idx in 0..config.num_hidden_layers {
            match config.layer_kind(layer_idx) {
                Some(Qwen4LayerKind::IndexedAttention) => {
                    layer_slots.push(Some(num_kv_layers));
                    num_kv_layers += 1;
                }
                Some(Qwen4LayerKind::LinearAttention) => layer_slots.push(None),
                None => {
                    return Err(ModelError::Config(format!(
                        "KV tier layer type for decoder layer {layer_idx} is missing"
                    )));
                }
            }
        }
        let layout = TierLayout::new(
            num_kv_layers,
            num_kv_blocks,
            block_size,
            config.num_key_value_heads,
            config.head_dim,
            elem_size,
            tier_config.quant,
        )?;
        let store = KvTierStore::new(
            layout,
            tier_config.ram_cache_bytes,
            tier_config.store_dir.as_deref(),
        )?;
        let query_batch = query_batch_from_env()?;
        Ok(Self {
            store,
            layer_slots,
            selected_width,
            query_batch,
            stage: None,
            kv_stage: None,
            scratch: KvTierScratch::default(),
            staged_tokens: 0,
            attention_calls: 0,
        })
    }

    pub(super) fn stats(&self) -> KvTierStats {
        let mut stats = self.store.stats();
        stats.staged_tokens = self.staged_tokens;
        stats.attention_calls = self.attention_calls;
        stats
    }

    /// Device compute-dtype bytes per K/V row.
    pub(super) fn compute_row_bytes(&self) -> usize {
        self.store.layout().compute_row_bytes
    }

    /// Stored bytes per K/V row in the configured quantization layout.
    pub(super) fn storage_row_bytes(&self) -> usize {
        self.store.layout().storage_row_bytes
    }

    pub(super) fn quant(&self) -> Qwen4KvQuant {
        self.store.layout().quant
    }

    pub(super) fn selected_width(&self) -> usize {
        self.selected_width
    }

    pub(super) fn layer_slot(&self, layer_idx: usize) -> Result<usize, ModelError> {
        let entry = self.layer_slots.get(layer_idx).copied().ok_or_else(|| {
            ModelError::Backend(format!(
                "KV tier decoder layer {layer_idx} is outside layer count {}",
                self.layer_slots.len()
            ))
        })?;
        entry.ok_or_else(|| {
            ModelError::Backend(format!(
                "KV tier attention requested for non-full-attention decoder layer {layer_idx}"
            ))
        })
    }

    pub(crate) fn staging_bytes(&self, tokens: usize) -> Result<u64, ModelError> {
        workspace_bytes(
            self.selected_width as u64,
            self.compute_row_bytes() as u64,
            self.query_batch,
            tokens,
        )
    }

    pub(crate) fn release_staging(&mut self) {
        self.stage = None;
        self.kv_stage = None;
    }

    pub(super) fn query_batch(&self) -> usize {
        self.query_batch
    }
}

fn upload_size(
    rows_u64: u64,
    tokens_u64: u64,
    selected_width_u64: u64,
    row_bytes: u64,
) -> Result<u64, ModelError> {
    let kv_bytes = rows_u64
        .checked_mul(row_bytes)
        .and_then(|value| value.checked_mul(2))
        .ok_or_else(|| ModelError::Backend("KV tier stage size overflows u64".to_string()))?;
    let selected_bytes = tokens_u64
        .checked_mul(selected_width_u64)
        .and_then(|value| value.checked_mul(4))
        .ok_or_else(|| {
            ModelError::Backend("KV tier selected stage size overflows u64".to_string())
        })?;
    let block_table_bytes = rows_u64.checked_mul(4).ok_or_else(|| {
        ModelError::Backend("KV tier block table stage size overflows u64".to_string())
    })?;
    let meta_bytes = selected_bytes
        .checked_add(block_table_bytes)
        .and_then(|value| value.checked_add(8))
        .ok_or_else(|| {
            ModelError::Backend("KV tier metadata stage size overflows u64".to_string())
        })?;
    let upload_bytes = kv_bytes
        .checked_add(meta_bytes)
        .ok_or_else(|| ModelError::Backend("KV tier staging size overflows u64".to_string()))?;
    Ok(upload_bytes)
}

pub(crate) fn backing_pages(
    config: &Qwen4TextConfig,
    elem_size: u64,
    blocks: usize,
    block_size: usize,
    tier: &Qwen4KvTierConfig,
) -> Result<(u64, u64), ModelError> {
    let layout = TierLayout::new(
        super::full_attention_layer_count(config),
        blocks,
        block_size,
        config.num_key_value_heads,
        config.head_dim,
        elem_size,
        tier.quant,
    )?;
    let page = kestrel_storage::PAGE_SIZE as u64;
    let bytes = |pages: u64| {
        pages
            .checked_mul(page)
            .ok_or_else(|| ModelError::Config("KV backing size overflows".into()))
    };
    Ok((
        bytes(layout.total_pages)?,
        bytes(tier.ram_cache_bytes.max(1).div_ceil(page))?,
    ))
}

pub(crate) fn tier_workspace_bytes(
    config: &Qwen4TextConfig,
    elem_size: u64,
    tokens: usize,
) -> Result<u64, ModelError> {
    let overflow = || ModelError::Config("KV staging geometry overflows u64".into());
    let width = config.indexer_selected_width() as u64;
    let row_bytes = (config.num_key_value_heads as u64)
        .checked_mul(config.head_dim as u64)
        .and_then(|n| n.checked_mul(elem_size))
        .ok_or_else(overflow)?;
    workspace_bytes(width, row_bytes, query_batch_from_env()?, tokens)
}

fn workspace_bytes(
    width: u64,
    row_bytes: u64,
    query_batch: usize,
    tokens: usize,
) -> Result<u64, ModelError> {
    let overflow = || ModelError::Config("KV staging geometry overflows u64".into());
    let batch = query_batch.min(tokens) as u64;
    let rows = width.checked_mul(batch).ok_or_else(overflow)?;
    let reads = upload_size(rows, batch, width, row_bytes)?;
    (tokens as u64)
        .checked_mul(row_bytes)
        .and_then(|n| n.checked_mul(2))
        .and_then(|writes| reads.checked_add(writes))
        .ok_or_else(overflow)
}

/// Ensures reusable device staging buffers cover `rows` staged rows and
/// `tokens` query tokens, growing them monotonically without reallocating.
#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn ensure_stage_buffers<'a>(
    ctx: &Context,
    compute_row_bytes: usize,
    selected_width: usize,
    stage: &'a mut Option<StageBuffers>,
    rows: usize,
    tokens: usize,
) -> Result<&'a mut StageBuffers, ModelError> {
    let rows = rows.max(1);
    let tokens = tokens.max(1);
    let expand = match stage {
        None => true,
        Some(stage) => rows > stage.rows || tokens > stage.tokens,
    };
    if expand {
        let new_rows = rows.max(stage.as_ref().map_or(0, |stage| stage.rows));
        let new_tokens = tokens.max(stage.as_ref().map_or(0, |stage| stage.tokens));
        let row_bytes = u64::try_from(compute_row_bytes)
            .map_err(|_| ModelError::Backend("KV tier row bytes exceed u64".to_string()))?;
        let rows_u64 = u64::try_from(new_rows)
            .map_err(|_| ModelError::Backend("KV tier stage rows exceed u64".to_string()))?;
        let selected_width_u64 = u64::try_from(selected_width)
            .map_err(|_| ModelError::Backend("KV tier selected width exceeds u64".to_string()))?;
        let tokens_u64 = u64::try_from(new_tokens)
            .map_err(|_| ModelError::Backend("KV tier stage tokens exceed u64".to_string()))?;
        let upload_bytes = upload_size(rows_u64, tokens_u64, selected_width_u64, row_bytes)?;
        let upload = ctx.alloc_buffer(upload_bytes).map_err(backend_error)?;
        *stage = Some(StageBuffers {
            rows: new_rows,
            tokens: new_tokens,
            upload,
        });
    }
    stage
        .as_mut()
        .ok_or_else(|| ModelError::Backend("KV tier stage buffers were not allocated".to_string()))
}

#[cfg(test)]
fn parse_query_batch(text: &str) -> Result<usize, ModelError> {
    parse_query_batch_named(text, QUERY_BATCH_ENV)
}

fn parse_query_batch_named(text: &str, env_name: &str) -> Result<usize, ModelError> {
    let trimmed = text.trim();
    let value: usize = trimmed.parse().map_err(|_| {
        ModelError::Config(format!(
            "{env_name} must be an integer in {QUERY_BATCH_MIN}..={QUERY_BATCH_MAX}, got '{text}'"
        ))
    })?;
    if !(QUERY_BATCH_MIN..=QUERY_BATCH_MAX).contains(&value) {
        return Err(ModelError::Config(format!(
            "{env_name} must be in {QUERY_BATCH_MIN}..={QUERY_BATCH_MAX}, got {value}"
        )));
    }
    Ok(value)
}

fn query_batch_from_env() -> Result<usize, ModelError> {
    query_batch_from_env_entry(
        std::env::var_os(QUERY_BATCH_ENV).map(|value| (QUERY_BATCH_ENV, value)),
    )
}

fn query_batch_from_env_entry(
    entry: Option<(&'static str, OsString)>,
) -> Result<usize, ModelError> {
    match entry {
        None => Ok(DEFAULT_QUERY_BATCH),
        Some((env_name, raw)) => {
            let text = raw
                .to_str()
                .ok_or_else(|| ModelError::Config(format!("{env_name} is not valid UTF-8")))?;
            parse_query_batch_named(text, env_name)
        }
    }
}

#[cfg(test)]
fn parse_ram_mb(text: &str) -> Result<u64, ModelError> {
    parse_ram_mb_named(text, RAM_MB_ENV)
}

fn parse_ram_mb_named(text: &str, env_name: &str) -> Result<u64, ModelError> {
    let trimmed = text.trim();
    let mb: u64 = trimmed.parse().map_err(|_| {
        ModelError::Config(format!(
            "{env_name} must be a non-negative integer number of MiB, got '{text}'"
        ))
    })?;
    mb.checked_mul(MIB)
        .ok_or_else(|| ModelError::Config(format!("{env_name} value {mb} MiB overflows u64 bytes")))
}

pub(super) fn u32_usize(value: u32, what: &str) -> Result<usize, ModelError> {
    usize::try_from(value)
        .map_err(|_| ModelError::InvalidInput(format!("{what} {value} exceeds usize")))
}
