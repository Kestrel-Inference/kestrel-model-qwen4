// SPDX-License-Identifier: Apache-2.0

//! Normalized host-side configuration for the Qwen4-MoE / Qwen4-Exp text model.
//!
//! Mirrors `Qwen4MoeTextConfig.__post_init__` / `validate_architecture` from
//! `transformers` 5.27.1 (and the `Qwen4MoeConfig` / `Qwen4ExpConfig` wrappers),
//! while accepting the flat `qwen4_moe_text` / `qwen4_exp_text` JSON and the
//! nested `qwen4_moe` / `qwen4_exp` JSON (`text_config`). Vision fields from top-level `vision_config` and root special token ids
//! are parsed alongside text M-RoPE parameters; other non-text keys are ignored.

use super::ngram::NgramHeadLayout;
use super::vision::Qwen4VisionConfig;

pub const QWEN4_TEXT_MODEL_TYPE: &str = "qwen4_moe_text";
pub const QWEN4_MOE_MODEL_TYPE: &str = "qwen4_moe";
pub const QWEN4_EXP_TEXT_MODEL_TYPE: &str = "qwen4_exp_text";
pub const QWEN4_EXP_MODEL_TYPE: &str = "qwen4_exp";
pub const SUPPORTED_QWEN4_ARCHITECTURES: &[&str] = &[
    "Qwen4MoeForCausalLM",
    "Qwen4MoeForConditionalGeneration",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
];
/// `RotaryEmbeddingConfigMixin.default_theta`, inherited by `Qwen4MoeTextConfig`.
pub const DEFAULT_ROPE_THETA: f64 = 10_000.0;
pub const DEFAULT_PARTIAL_ROTARY_FACTOR: f64 = 1.0;

const CONFIG_FILE_NAME: &str = "config.json";
const DEFAULT_MAX_POSITION_EMBEDDINGS: usize = 32_768;
const DEFAULT_RMS_NORM_EPS: f64 = 1e-6;
const DEFAULT_FULL_ATTENTION_INTERVAL: usize = 4;
const DEFAULT_NUM_KEY_VALUE_HEADS: usize = 2;
const DEFAULT_HEAD_DIM: usize = 256;
const DEFAULT_NUM_EXPERTS: usize = 512;
const DEFAULT_NUM_EXPERTS_PER_TOK: usize = 10;
const DEFAULT_MOE_INTERMEDIATE_SIZE: usize = 512;
const DEFAULT_SHARED_EXPERT_INTERMEDIATE_SIZE: usize = 512;
const DEFAULT_HC_COUNT: usize = 4;
const DEFAULT_HC_LOWRANK: usize = 320;
const DEFAULT_LINEAR_CONV_KERNEL_DIM: usize = 4;
const DEFAULT_LINEAR_KEY_HEAD_DIM: usize = 128;
const DEFAULT_LINEAR_VALUE_HEAD_DIM: usize = 128;
const DEFAULT_LINEAR_NUM_KEY_HEADS: usize = 16;
const DEFAULT_LINEAR_NUM_VALUE_HEADS: usize = 32;
const DEFAULT_INDEXER_N_HEADS: usize = 4;
const DEFAULT_INDEXER_KV_HEADS: usize = 1;
const DEFAULT_INDEXER_HEAD_DIM: usize = 256;
const DEFAULT_INDEXER_BUDGET: usize = 2048;
const DEFAULT_INDEXER_COMPRESS_RATIO: usize = 4;
const DEFAULT_PLE_CONV_KERNEL_SIZE: usize = 4;
const DEFAULT_NGRAM_SIZE: usize = 3;
const DEFAULT_HEADS_PER_NGRAM: usize = 8;
const DEFAULT_NGRAM_VOCAB_SIZE_BASE: usize = 20_000_000;
const DEFAULT_MAKE_NGRAM_VOCAB_SIZE_DIVISIBLE_BY: usize = 128;
const DEFAULT_SEED: i64 = 1234;
const DEFAULT_SPLIT_NGRAM_PARTS: usize = 512;

/// Per-layer attention family after Qwen4 normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4LayerKind {
    LinearAttention,
    IndexedAttention,
}

/// Effective activation used by the GDN output-gated RMSNorm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4OutputGateType {
    Sigmoid,
    Silu,
}

/// Normalized Qwen4-MoE text configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4TextConfig {
    /// True when parsed from a nested `qwen4_moe` config (`text_config`).
    pub nested: bool,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub hidden_act: String,
    pub output_gate_type: Qwen4OutputGateType,
    pub tie_word_embeddings: bool,
    pub eos_token_id: u32,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub norm_topk_prob: bool,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub layer_types: Vec<Qwen4LayerKind>,
    /// Sorted, deduplicated, one-based decoder layer ids that own PLE.
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub make_ngram_vocab_size_divisible_by: usize,
    pub seed: i64,
    pub split_ngram_parts: usize,
    ngram_layout: NgramHeadLayout,
    /// Parsed top-level vision tower configuration (None for text-only configs).
    pub vision: Option<Qwen4VisionConfig>,
    /// Root-level multimodal special token ids (defaults when absent).
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    pub image_token_id: u32,
    pub video_token_id: u32,
    /// 3D M-RoPE axis half-dimension section (sums to rotary_dim / 2).
    pub mrope_section: [i32; 3],
    /// True when M-RoPE rotary indices interleave T/H/W axes.
    pub mrope_interleaved: bool,
}

impl Qwen4TextConfig {
    pub fn ngram_layout(&self) -> &NgramHeadLayout {
        &self.ngram_layout
    }

    pub fn ngram_heads(&self) -> usize {
        self.ngram_layout.ngram_heads
    }

    pub fn head_dim_per_ngram(&self) -> usize {
        self.ngram_layout.head_dim_per_ngram
    }

    pub fn padded_vocab_size(&self) -> usize {
        self.ngram_layout.padded_vocab_size
    }

    /// Alias for [`Self::padded_vocab_size`] (number of embedding table rows).
    pub fn padded_vocab_rows(&self) -> usize {
        self.padded_vocab_size()
    }

    pub fn head_vocab_sizes(&self) -> &[u32] {
        &self.ngram_layout.head_vocab_sizes
    }

    pub fn head_offsets(&self) -> &[u32] {
        &self.ngram_layout.head_offsets
    }

    pub fn shard_count(&self) -> usize {
        self.split_ngram_parts
    }

    /// Rows per n-gram embedding shard (single table when `shard_count == 1`).
    pub fn ngram_shard_rows(&self) -> usize {
        if self.split_ngram_parts == 0 {
            return 0;
        }
        self.padded_vocab_size() / self.split_ngram_parts
    }

    /// GatedDeltaNet key dimension (`linear_num_key_heads * linear_key_head_dim`).
    pub fn key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    pub fn value_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    pub fn conv_dim(&self) -> usize {
        self.key_dim() * 2 + self.value_dim()
    }

    /// `q_proj.weight` output rows (`2 * num_attention_heads * head_dim`).
    pub fn q_proj_rows(&self) -> usize {
        self.num_attention_heads * self.head_dim * 2
    }

    /// `k_proj`/`v_proj` output rows (`num_key_value_heads * head_dim`).
    pub fn kv_proj_rows(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn o_proj_rows(&self) -> usize {
        self.hidden_size
    }

    pub fn o_proj_cols(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    /// `o_proj.weight` shape `[hidden_size, num_attention_heads * head_dim]`.
    pub fn o_proj_shape(&self) -> [usize; 2] {
        [self.o_proj_rows(), self.o_proj_cols()]
    }

    /// `indexer.index_qk_proj.weight` output rows.
    pub fn indexer_qk_rows(&self) -> usize {
        (self.indexer_n_heads + self.indexer_kv_heads) * self.indexer_head_dim
    }

    /// Maximum number of complete QSA compression groups for `max_context`.
    pub fn indexer_max_groups(&self, max_context: usize) -> usize {
        max_context.div_ceil(self.indexer_compress_ratio).max(1)
    }

    /// Per-query-token width of the QSA selected-index list (`budget + R - 1`).
    pub fn indexer_selected_width(&self) -> usize {
        self.indexer_budget
            .saturating_add(self.indexer_compress_ratio.saturating_sub(1))
    }

    /// Dense attention equals sparse attention for sequence lengths up to
    /// `budget + compress_ratio - 1`; larger contexts require the QSA path.
    pub fn qsa_enabled(&self, max_context: usize) -> bool {
        max_context > self.indexer_selected_width()
    }

    /// Flattened hyper-connection feature width (`hc_count * hidden_size`).
    pub fn hc_hidden(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    pub fn layer_kind(&self, layer_idx: usize) -> Option<Qwen4LayerKind> {
        self.layer_types.get(layer_idx).copied()
    }

    /// 0-based decoder layer index of the first PLE layer (if any).
    pub fn ple_layer_index(&self) -> Option<usize> {
        self.ple_layer_ids.first().and_then(|&id| id.checked_sub(1))
    }

    /// All 0-based decoder layer indices carrying PLE, in sorted order.
    pub fn ple_layer_indices(&self) -> Vec<usize> {
        self.ple_layer_ids
            .iter()
            .filter_map(|&id| id.checked_sub(1))
            .collect()
    }

    /// Slot/index of `layer_idx` within the sorted PLE list; this is the
    /// `ple_layer_index` argument used by `Qwen4MoeTextNGramEmbedding`.
    pub fn ple_slot(&self, layer_idx: usize) -> Option<usize> {
        self.ple_layer_ids
            .iter()
            .position(|&id| id == layer_idx + 1)
    }

    pub fn is_ple_layer(&self, layer_idx: usize) -> bool {
        self.ple_slot(layer_idx).is_some()
    }

    /// Cache conv-state count: GDN state + PLE conv/context states vs GDN only.
    pub fn number_of_conv_states(&self) -> usize {
        if self.ple_layer_ids.is_empty() { 1 } else { 3 }
    }

    /// Checkpoint tensor prefix for text-model tensors.
    pub fn tensor_prefix(&self) -> &'static str {
        if self.nested {
            "model.language_model."
        } else {
            "model."
        }
    }
}

mod parse;
