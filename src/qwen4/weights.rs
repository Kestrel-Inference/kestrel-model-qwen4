// SPDX-License-Identifier: Apache-2.0

//! Pure-host tensor layout/name helpers for the Qwen4-MoE text model.
//!
//! Shapes follow PyTorch `nn.Linear` weight conventions `[out_features,
//! in_features]` (plus extra dims for depthwise `conv1d` and packed expert
//! tensors). Both flat mini checkpoints (`model.` prefix, per-expert tensors)
//! and official nested checkpoints (`model.language_model.` prefix, packed
//! `experts.gate_up_proj` / `experts.down_proj`) are described.

use super::config::{Qwen4LayerKind, Qwen4TextConfig};
use super::ngram::{NgramConfig, NgramHeadLayout};

/// Expected tensor name and shape (row-major dimensions).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<u64>,
}

impl TensorSpec {
    pub fn new(name: impl Into<String>, shape: &[u64]) -> Self {
        Self {
            name: name.into(),
            shape: shape.to_vec(),
        }
    }
}

/// Routed-expert checkpoint storage variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertLayout {
    /// Mini checkpoint: `mlp.experts.{e}.{gate,up,down}_proj.weight`.
    PerExpert,
    /// Official checkpoint: `mlp.experts.gate_up_proj` and `mlp.experts.down_proj`.
    Packed,
}

/// PLE tensors for one decoder layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleTensorLayout {
    pub layer_idx: usize,
    pub key_proj: TensorSpec,
    pub value_proj: TensorSpec,
    pub norm_key: TensorSpec,
    pub norm_query: TensorSpec,
    pub norm_conv: TensorSpec,
    pub conv1d: TensorSpec,
    pub layer_multipliers: TensorSpec,
    pub ngram_heads_offsets: TensorSpec,
    pub ngram_heads_vocab_sizes: TensorSpec,
    /// Either one `ngram_embedding.weight` (single shard) or
    /// `ngram_embedding.shard_{i}.weight` for each configured shard.
    pub ngram_embedding: Vec<TensorSpec>,
}

impl PleTensorLayout {
    pub fn tensors(&self) -> Vec<TensorSpec> {
        let mut tensors = vec![
            self.key_proj.clone(),
            self.value_proj.clone(),
            self.norm_key.clone(),
            self.norm_query.clone(),
            self.norm_conv.clone(),
            self.conv1d.clone(),
            self.layer_multipliers.clone(),
            self.ngram_heads_offsets.clone(),
            self.ngram_heads_vocab_sizes.clone(),
        ];
        tensors.extend(self.ngram_embedding.iter().cloned());
        tensors
    }
}

/// All expected tensors for one decoder layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerTensorLayout {
    pub layer_idx: usize,
    pub kind: Qwen4LayerKind,
    pub attn_hyper_connection: Vec<TensorSpec>,
    pub mlp_hyper_connection: Vec<TensorSpec>,
    pub linear_attn: Vec<TensorSpec>,
    pub self_attn: Vec<TensorSpec>,
    pub mlp_shared: Vec<TensorSpec>,
    pub mlp_experts: Vec<TensorSpec>,
    pub ple: Option<PleTensorLayout>,
}

impl LayerTensorLayout {
    pub fn mlp_tensors(&self) -> Vec<TensorSpec> {
        let mut tensors = self.mlp_shared.clone();
        tensors.extend(self.mlp_experts.iter().cloned());
        tensors
    }

    pub fn tensors(&self) -> Vec<TensorSpec> {
        let mut tensors = Vec::new();
        tensors.extend(self.attn_hyper_connection.iter().cloned());
        tensors.extend(self.mlp_hyper_connection.iter().cloned());
        tensors.extend(self.linear_attn.iter().cloned());
        tensors.extend(self.self_attn.iter().cloned());
        tensors.extend(self.mlp_shared.iter().cloned());
        tensors.extend(self.mlp_experts.iter().cloned());
        if let Some(ple) = &self.ple {
            tensors.extend(ple.tensors());
        }
        tensors
    }
}

/// Full expected text-model tensor layout (plus top-level `lm_head.weight`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelTensorLayout {
    pub embed_tokens: TensorSpec,
    pub lm_head: TensorSpec,
    pub final_hyper_connection_mixer: Vec<TensorSpec>,
    pub layers: Vec<LayerTensorLayout>,
}

impl ModelTensorLayout {
    pub fn tensors(&self) -> Vec<TensorSpec> {
        let mut tensors = vec![self.embed_tokens.clone(), self.lm_head.clone()];
        tensors.extend(self.final_hyper_connection_mixer.iter().cloned());
        for layer in &self.layers {
            tensors.extend(layer.tensors());
        }
        tensors
    }
}

/// Default routed-expert layout for known checkpoints: flat mini configs use
/// per-expert tensors, nested official configs use packed 3-D tensors.
pub fn default_expert_layout(config: &Qwen4TextConfig) -> ExpertLayout {
    if config.nested {
        ExpertLayout::Packed
    } else {
        ExpertLayout::PerExpert
    }
}

/// Build the full expected layout using an explicit expert storage variant.
pub fn expected_layout(config: &Qwen4TextConfig, expert_layout: ExpertLayout) -> ModelTensorLayout {
    let prefix = config.tensor_prefix();
    let embed_tokens = shape_spec(
        format!("{prefix}embed_tokens.weight"),
        &[config.vocab_size, config.hidden_size],
    );
    let lm_head = shape_spec(
        "lm_head.weight".to_string(),
        &[config.vocab_size, config.hidden_size],
    );
    let final_hyper_connection_mixer =
        final_hyper_connection_tensors(config, &format!("{prefix}hyper_connection_mixer"));
    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for layer_idx in 0..config.num_hidden_layers {
        let kind = match config.layer_kind(layer_idx) {
            Some(kind) => kind,
            None => Qwen4LayerKind::LinearAttention,
        };
        let layer_base = format!("{prefix}layers.{layer_idx}");
        let attn_hyper_connection =
            hyper_connection_tensors(config, &format!("{layer_base}.attn_hyper_connection"));
        let mlp_hyper_connection =
            hyper_connection_tensors(config, &format!("{layer_base}.mlp_hyper_connection"));
        let (linear_attn, self_attn) = match kind {
            Qwen4LayerKind::LinearAttention => (
                linear_attn_tensors(config, &format!("{layer_base}.linear_attn")),
                Vec::new(),
            ),
            Qwen4LayerKind::IndexedAttention => (
                Vec::new(),
                self_attn_tensors(config, &format!("{layer_base}.self_attn")),
            ),
        };
        let mlp_shared = mlp_shared_tensors(config, &format!("{layer_base}.mlp"));
        let mlp_experts = mlp_expert_tensors(config, &format!("{layer_base}.mlp"), expert_layout);
        let ple = ple_tensor_layout(config, layer_idx);
        layers.push(LayerTensorLayout {
            layer_idx,
            kind,
            attn_hyper_connection,
            mlp_hyper_connection,
            linear_attn,
            self_attn,
            mlp_shared,
            mlp_experts,
            ple,
        });
    }
    ModelTensorLayout {
        embed_tokens,
        lm_head,
        final_hyper_connection_mixer,
        layers,
    }
}

/// Build the full expected layout using [`default_expert_layout`].
pub fn expected_layout_default(config: &Qwen4TextConfig) -> ModelTensorLayout {
    expected_layout(config, default_expert_layout(config))
}

/// All expected tensor specs using [`default_expert_layout`].
pub fn expected_tensors(config: &Qwen4TextConfig) -> Vec<TensorSpec> {
    expected_layout_default(config).tensors()
}

/// All expected tensor specs using an explicit expert storage variant.
pub fn expected_tensors_with(
    config: &Qwen4TextConfig,
    expert_layout: ExpertLayout,
) -> Vec<TensorSpec> {
    expected_layout(config, expert_layout).tensors()
}

/// Alias for [`expected_tensors`] (all text-model tensors plus `lm_head.weight`).
pub fn expected_core_tensors(config: &Qwen4TextConfig) -> Vec<TensorSpec> {
    expected_tensors(config)
}

/// PLE tensor layout for one decoder layer, or `None` when that layer has no PLE.
pub fn ple_tensor_layout(config: &Qwen4TextConfig, layer_idx: usize) -> Option<PleTensorLayout> {
    let slot = config.ple_slot(layer_idx)?;
    Some(build_ple_tensor_layout(config, layer_idx, slot))
}

fn build_ple_tensor_layout(
    config: &Qwen4TextConfig,
    layer_idx: usize,
    slot: usize,
) -> PleTensorLayout {
    let prefix = config.tensor_prefix();
    let base = format!("{prefix}layers.{layer_idx}.ple");
    let embedding_base = format!("{base}.ple_embedding");
    let hc_hidden = config.hc_hidden();
    let layout = ngram_layout_for_slot(config, slot);
    let ngram_embedding = if config.shard_count() <= 1 {
        vec![shape_spec(
            format!("{embedding_base}.ngram_embedding.weight"),
            &[layout.padded_vocab_size, layout.head_dim_per_ngram],
        )]
    } else {
        let shard_rows = if config.shard_count() == 0 {
            0
        } else {
            layout.padded_vocab_size / config.shard_count()
        };
        (0..config.shard_count())
            .map(|shard| {
                shape_spec(
                    format!("{embedding_base}.ngram_embedding.shard_{shard}.weight"),
                    &[shard_rows, layout.head_dim_per_ngram],
                )
            })
            .collect()
    };
    PleTensorLayout {
        layer_idx,
        key_proj: shape_spec(
            format!("{base}.key_proj.weight"),
            &[hc_hidden, config.ple_embed_dim],
        ),
        value_proj: shape_spec(
            format!("{base}.value_proj.weight"),
            &[config.hidden_size, config.ple_embed_dim],
        ),
        norm_key: shape_spec(format!("{base}.norm_key.weight"), &[hc_hidden]),
        norm_query: shape_spec(format!("{base}.norm_query.weight"), &[hc_hidden]),
        norm_conv: shape_spec(format!("{base}.norm_conv.weight"), &[hc_hidden]),
        conv1d: shape_spec(
            format!("{base}.conv1d.weight"),
            &[hc_hidden, 1, config.ple_conv_kernel_size],
        ),
        layer_multipliers: shape_spec(
            format!("{embedding_base}.layer_multipliers"),
            &[config.ngram_size],
        ),
        ngram_heads_offsets: shape_spec(
            format!("{embedding_base}.ngram_heads_offsets"),
            &[layout.ngram_heads],
        ),
        ngram_heads_vocab_sizes: shape_spec(
            format!("{embedding_base}.ngram_heads_vocab_sizes"),
            &[layout.ngram_heads],
        ),
        ngram_embedding,
    }
}

fn ngram_layout_for_slot(config: &Qwen4TextConfig, slot: usize) -> NgramHeadLayout {
    match NgramConfig::with_ple_slot(config, slot) {
        Ok(ngram) => NgramHeadLayout {
            ngram_heads: ngram.ngram_heads,
            head_vocab_sizes: ngram.head_vocab_sizes,
            head_offsets: ngram.head_offsets,
            total_vocab_size: ngram.total_vocab_size,
            padded_vocab_size: ngram.padded_vocab_size,
            head_dim_per_ngram: ngram.head_dim_per_ngram,
        },
        Err(_) => config.ngram_layout().clone(),
    }
}

fn final_hyper_connection_tensors(config: &Qwen4TextConfig, base: &str) -> Vec<TensorSpec> {
    let hc_hidden = config.hc_hidden();
    vec![
        shape_spec(format!("{base}.hc_norm.weight"), &[hc_hidden]),
        shape_spec(
            format!("{base}.input_mix_weight_down.weight"),
            &[config.hc_lowrank, hc_hidden],
        ),
        shape_spec(
            format!("{base}.input_mix_weight_up.weight"),
            &[hc_hidden, config.hc_lowrank],
        ),
    ]
}

fn hyper_connection_tensors(config: &Qwen4TextConfig, base: &str) -> Vec<TensorSpec> {
    let hc_hidden = config.hc_hidden();
    vec![
        shape_spec(format!("{base}.hc_norm.weight"), &[hc_hidden]),
        shape_spec(
            format!("{base}.input_mix_weight_down.weight"),
            &[config.hc_lowrank, hc_hidden],
        ),
        shape_spec(
            format!("{base}.input_mix_weight_up.weight"),
            &[hc_hidden, config.hc_lowrank],
        ),
        shape_spec(
            format!("{base}.block_inject_weight.weight"),
            &[config.hc_count, hc_hidden],
        ),
    ]
}

fn linear_attn_tensors(config: &Qwen4TextConfig, base: &str) -> Vec<TensorSpec> {
    let hidden = config.hidden_size;
    let value_dim = config.value_dim();
    let num_value_heads = config.linear_num_value_heads;
    vec![
        shape_spec(
            format!("{base}.in_proj_qkv.weight"),
            &[config.conv_dim(), hidden],
        ),
        shape_spec(format!("{base}.in_proj_z.weight"), &[value_dim, hidden]),
        shape_spec(
            format!("{base}.in_proj_b.weight"),
            &[num_value_heads, hidden],
        ),
        shape_spec(
            format!("{base}.in_proj_a.weight"),
            &[num_value_heads, hidden],
        ),
        shape_spec(
            format!("{base}.conv1d.weight"),
            &[config.conv_dim(), 1, config.linear_conv_kernel_dim],
        ),
        shape_spec(format!("{base}.dt_bias"), &[num_value_heads]),
        shape_spec(format!("{base}.A_log"), &[num_value_heads]),
        shape_spec(
            format!("{base}.norm.weight"),
            &[config.linear_value_head_dim],
        ),
        shape_spec(format!("{base}.out_proj.weight"), &[hidden, value_dim]),
    ]
}

fn self_attn_tensors(config: &Qwen4TextConfig, base: &str) -> Vec<TensorSpec> {
    let hidden = config.hidden_size;
    let o_shape = config.o_proj_shape();
    vec![
        shape_spec(
            format!("{base}.q_proj.weight"),
            &[config.q_proj_rows(), hidden],
        ),
        shape_spec(
            format!("{base}.k_proj.weight"),
            &[config.kv_proj_rows(), hidden],
        ),
        shape_spec(
            format!("{base}.v_proj.weight"),
            &[config.kv_proj_rows(), hidden],
        ),
        shape_spec(format!("{base}.o_proj.weight"), &[o_shape[0], o_shape[1]]),
        shape_spec(format!("{base}.q_norm.weight"), &[config.head_dim]),
        shape_spec(format!("{base}.k_norm.weight"), &[config.head_dim]),
        shape_spec(
            format!("{base}.indexer.index_qk_proj.weight"),
            &[config.indexer_qk_rows(), hidden],
        ),
        shape_spec(
            format!("{base}.indexer.q_layernorm.weight"),
            &[config.indexer_head_dim],
        ),
        shape_spec(
            format!("{base}.indexer.k_layernorm.weight"),
            &[config.indexer_head_dim],
        ),
    ]
}

fn mlp_shared_tensors(config: &Qwen4TextConfig, base: &str) -> Vec<TensorSpec> {
    let hidden = config.hidden_size;
    let shared = config.shared_expert_intermediate_size;
    vec![
        shape_spec(format!("{base}.gate.weight"), &[config.num_experts, hidden]),
        shape_spec(
            format!("{base}.shared_expert.gate_proj.weight"),
            &[shared, hidden],
        ),
        shape_spec(
            format!("{base}.shared_expert.up_proj.weight"),
            &[shared, hidden],
        ),
        shape_spec(
            format!("{base}.shared_expert.down_proj.weight"),
            &[hidden, shared],
        ),
        shape_spec(format!("{base}.shared_expert_gate.weight"), &[1, hidden]),
    ]
}

fn mlp_expert_tensors(
    config: &Qwen4TextConfig,
    base: &str,
    expert_layout: ExpertLayout,
) -> Vec<TensorSpec> {
    let hidden = config.hidden_size;
    let intermediate = config.moe_intermediate_size;
    match expert_layout {
        ExpertLayout::PerExpert => {
            let mut tensors = Vec::with_capacity(config.num_experts.saturating_mul(3));
            for expert in 0..config.num_experts {
                let expert_base = format!("{base}.experts.{expert}");
                tensors.push(shape_spec(
                    format!("{expert_base}.gate_proj.weight"),
                    &[intermediate, hidden],
                ));
                tensors.push(shape_spec(
                    format!("{expert_base}.up_proj.weight"),
                    &[intermediate, hidden],
                ));
                tensors.push(shape_spec(
                    format!("{expert_base}.down_proj.weight"),
                    &[hidden, intermediate],
                ));
            }
            tensors
        }
        ExpertLayout::Packed => vec![
            shape_spec(
                format!("{base}.experts.gate_up_proj"),
                &[config.num_experts, 2 * intermediate, hidden],
            ),
            shape_spec(
                format!("{base}.experts.down_proj"),
                &[config.num_experts, hidden, intermediate],
            ),
        ],
    }
}

/// Row indices of the interleaved per-head query/gate halves of
/// `self_attn.q_proj.weight`: for head `h`, Q rows occupy
/// `[h*2*D, h*2*D + D)` and gate rows `[h*2*D + D, h*2*D + 2*D)`.
pub fn q_proj_row_indices(num_attention_heads: usize, head_dim: usize) -> (Vec<u64>, Vec<u64>) {
    let capacity = num_attention_heads.saturating_mul(head_dim);
    let mut q_rows = Vec::with_capacity(capacity);
    let mut gate_rows = Vec::with_capacity(capacity);
    let d = head_dim as u64;
    let stride = 2u64.saturating_mul(d);
    for head in 0..num_attention_heads {
        let base = (head as u64).saturating_mul(stride);
        q_rows.extend((0..d).map(|offset| base + offset));
        gate_rows.extend((0..d).map(|offset| base + d + offset));
    }
    (q_rows, gate_rows)
}

/// Names of the per-expert `gate_proj` and `up_proj` tensors to merge (in that
/// order) into an official packed `gate_up_proj` row block.
pub fn merge_gate_up_names(
    config: &Qwen4TextConfig,
    layer_idx: usize,
    expert_idx: usize,
) -> (String, String) {
    let prefix = config.tensor_prefix();
    let base = format!("{prefix}layers.{layer_idx}.mlp.experts.{expert_idx}");
    (
        format!("{base}.gate_proj.weight"),
        format!("{base}.up_proj.weight"),
    )
}

/// In-place `weight + 1` used by `Qwen4MoeTextRMSNorm` (`1.0 + self.weight`).
pub fn effective_gamma(values: &mut [f32]) {
    for value in values {
        *value += 1.0;
    }
}

fn shape_spec(name: impl Into<String>, shape: &[usize]) -> TensorSpec {
    let dims: Vec<u64> = shape.iter().map(|&dim| dim as u64).collect();
    TensorSpec::new(name, &dims)
}
