// SPDX-License-Identifier: Apache-2.0

//! Parsing and validation for Qwen4 text/vision configuration values.

use std::path::Path;

use num_traits::ToPrimitive;
use serde::Deserialize;
use serde_json::Value;

use kestrel_vision::default_mrope_section;

use super::super::config_raw::{
    QWEN4_ALIAS_OUTER_MODEL_TYPES, QWEN4_ALIAS_TEXT_MODEL_TYPES, is_supported_text_model_type,
    optional_bool, parse_eos_token_id, parse_rope_parameters, read_config_value, resolve_dir_eos,
    validate_architectures,
};
use super::super::ngram::compute_head_layout;
use super::super::vision::{Qwen4VisionConfig, Qwen4VisionSpecialTokens};
use super::{
    CONFIG_FILE_NAME, DEFAULT_FULL_ATTENTION_INTERVAL, DEFAULT_HC_COUNT, DEFAULT_HC_LOWRANK,
    DEFAULT_HEAD_DIM, DEFAULT_HEADS_PER_NGRAM, DEFAULT_INDEXER_BUDGET,
    DEFAULT_INDEXER_COMPRESS_RATIO, DEFAULT_INDEXER_HEAD_DIM, DEFAULT_INDEXER_KV_HEADS,
    DEFAULT_INDEXER_N_HEADS, DEFAULT_LINEAR_CONV_KERNEL_DIM, DEFAULT_LINEAR_KEY_HEAD_DIM,
    DEFAULT_LINEAR_NUM_KEY_HEADS, DEFAULT_LINEAR_NUM_VALUE_HEADS, DEFAULT_LINEAR_VALUE_HEAD_DIM,
    DEFAULT_MAKE_NGRAM_VOCAB_SIZE_DIVISIBLE_BY, DEFAULT_MAX_POSITION_EMBEDDINGS,
    DEFAULT_MOE_INTERMEDIATE_SIZE, DEFAULT_NGRAM_SIZE, DEFAULT_NGRAM_VOCAB_SIZE_BASE,
    DEFAULT_NUM_EXPERTS, DEFAULT_NUM_EXPERTS_PER_TOK, DEFAULT_NUM_KEY_VALUE_HEADS,
    DEFAULT_PARTIAL_ROTARY_FACTOR, DEFAULT_PLE_CONV_KERNEL_SIZE, DEFAULT_RMS_NORM_EPS,
    DEFAULT_ROPE_THETA, DEFAULT_SEED, DEFAULT_SHARED_EXPERT_INTERMEDIATE_SIZE,
    DEFAULT_SPLIT_NGRAM_PARTS, QWEN4_EXP_MODEL_TYPE, QWEN4_EXP_TEXT_MODEL_TYPE,
    QWEN4_MOE_MODEL_TYPE, QWEN4_TEXT_MODEL_TYPE, Qwen4LayerKind, Qwen4OutputGateType,
    Qwen4TextConfig,
};
use crate::ModelError;

#[derive(Debug, Deserialize)]
struct RawTextConfig {
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    rms_norm_eps: Option<f64>,
    hidden_act: Option<String>,
    output_gate_type: Option<String>,
    tie_word_embeddings: Option<bool>,
    eos_token_id: Option<Value>,
    max_position_embeddings: Option<usize>,
    rope_parameters: Option<Value>,
    rope_scaling: Option<Value>,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    rope_type: Option<String>,
    num_experts: Option<usize>,
    num_experts_per_tok: Option<usize>,
    norm_topk_prob: Option<bool>,
    moe_intermediate_size: Option<usize>,
    shared_expert_intermediate_size: Option<usize>,
    hc_count: Option<usize>,
    hc_lowrank: Option<usize>,
    linear_conv_kernel_dim: Option<usize>,
    linear_key_head_dim: Option<usize>,
    linear_value_head_dim: Option<usize>,
    linear_num_key_heads: Option<usize>,
    linear_num_value_heads: Option<usize>,
    indexer_n_heads: Option<usize>,
    indexer_kv_heads: Option<usize>,
    indexer_head_dim: Option<usize>,
    indexer_budget: Option<usize>,
    indexer_compress_ratio: Option<usize>,
    layer_types: Option<Vec<String>>,
    full_attention_interval: Option<usize>,
    ple_layer_ids: Option<Vec<i64>>,
    ple_embed_dim: Option<usize>,
    ple_conv_kernel_size: Option<usize>,
    ngram_size: Option<usize>,
    heads_per_ngram: Option<usize>,
    ngram_vocab_size_base: Option<usize>,
    make_ngram_vocab_size_divisible_by: Option<usize>,
    seed: Option<i64>,
    split_ngram_parts: Option<usize>,
}

impl Qwen4TextConfig {
    pub fn from_json_str(json: &str) -> Result<Self, ModelError> {
        let value: Value = serde_json::from_str(json)
            .map_err(|error| ModelError::Config(format!("invalid config JSON: {error}")))?;
        Self::from_value(&value)
    }

    pub fn from_file(path: &Path) -> Result<Self, ModelError> {
        let json = std::fs::read_to_string(path).map_err(|error| {
            ModelError::Config(format!(
                "failed to read config file {}: {error}",
                path.display()
            ))
        })?;
        Self::from_json_str(&json)
    }

    pub fn from_dir(dir: &Path) -> Result<Self, ModelError> {
        let value = read_config_value(&dir.join(CONFIG_FILE_NAME))?;
        Self::from_value_with_dir(&value, Some(dir))
    }

    pub fn from_value(value: &Value) -> Result<Self, ModelError> {
        Self::from_value_with_dir(value, None)
    }

    fn from_value_with_dir(value: &Value, model_dir: Option<&Path>) -> Result<Self, ModelError> {
        let object = value
            .as_object()
            .ok_or_else(|| ModelError::Config("config JSON must be an object".to_string()))?;
        validate_architectures(object)?;
        let model_type = match object.get("model_type") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(text.as_str()),
            Some(_) => {
                return Err(ModelError::Config(
                    "model_type must be a string".to_string(),
                ));
            }
        };
        let nested = match model_type {
            Some(QWEN4_MOE_MODEL_TYPE) | Some(QWEN4_EXP_MODEL_TYPE) => true,
            Some(QWEN4_TEXT_MODEL_TYPE) | Some(QWEN4_EXP_TEXT_MODEL_TYPE) => false,
            Some(other) if QWEN4_ALIAS_TEXT_MODEL_TYPES.contains(&other) => false,
            Some(other) if QWEN4_ALIAS_OUTER_MODEL_TYPES.contains(&other) => {
                object.contains_key("text_config")
            }
            Some(other) => {
                return Err(ModelError::Unsupported(format!(
                    "unsupported Qwen4 model_type '{other}'"
                )));
            }
            None => object.contains_key("text_config"),
        };
        let (text_value, top_tie, outer_eos) = if nested {
            let text = object.get("text_config").ok_or_else(|| {
                ModelError::Config("nested Qwen4 config is missing text_config".to_string())
            })?;
            if !text.is_object() {
                return Err(ModelError::Config(
                    "text_config must be an object".to_string(),
                ));
            }
            if let Some(inner_model_type) = text.get("model_type") {
                match inner_model_type {
                    Value::Null => {}
                    Value::String(inner) if is_supported_text_model_type(model_type, inner) => {}
                    Value::String(inner) => {
                        return Err(ModelError::Unsupported(format!(
                            "unsupported text_config model_type '{inner}'"
                        )));
                    }
                    _ => {
                        return Err(ModelError::Config(
                            "text_config.model_type must be a string".to_string(),
                        ));
                    }
                }
            }
            let top_tie = optional_bool(object.get("tie_word_embeddings"), "tie_word_embeddings")?;
            (text, top_tie, object.get("eos_token_id"))
        } else {
            (value, None, None)
        };
        let raw: RawTextConfig = serde_json::from_value(text_value.clone())
            .map_err(|error| ModelError::Config(format!("invalid Qwen4 text config: {error}")))?;
        let mut eos_value = raw.eos_token_id.clone();
        if eos_value.as_ref().is_none_or(Value::is_null) {
            eos_value = outer_eos.or_else(|| object.get("eos_token_id")).cloned();
        }
        let metadata_eos = if eos_value.as_ref().is_none_or(Value::is_null) {
            resolve_dir_eos(model_dir)?
        } else {
            None
        };
        let vision = Qwen4VisionConfig::parse(value)?;
        let tokens = Qwen4VisionSpecialTokens::from_config_value(value)?;
        Self::from_raw(
            raw,
            nested,
            top_tie,
            eos_value.as_ref(),
            metadata_eos,
            vision,
            tokens,
        )
    }

    fn from_raw(
        raw: RawTextConfig,
        nested: bool,
        top_tie: Option<bool>,
        eos_value: Option<&Value>,
        metadata_eos: Option<u32>,
        vision: Option<Qwen4VisionConfig>,
        tokens: Qwen4VisionSpecialTokens,
    ) -> Result<Self, ModelError> {
        require_positive(raw.vocab_size, "vocab_size")?;
        require_positive(raw.hidden_size, "hidden_size")?;
        require_positive(raw.num_hidden_layers, "num_hidden_layers")?;
        require_positive(raw.num_attention_heads, "num_attention_heads")?;

        let num_key_value_heads = raw
            .num_key_value_heads
            .unwrap_or(DEFAULT_NUM_KEY_VALUE_HEADS);
        require_positive(num_key_value_heads, "num_key_value_heads")?;
        if !raw.num_attention_heads.is_multiple_of(num_key_value_heads) {
            return Err(ModelError::Config(format!(
                "num_attention_heads {} must be divisible by num_key_value_heads {}",
                raw.num_attention_heads, num_key_value_heads
            )));
        }

        let head_dim = raw.head_dim.unwrap_or(DEFAULT_HEAD_DIM);
        require_positive(head_dim, "head_dim")?;
        let max_position_embeddings = raw
            .max_position_embeddings
            .unwrap_or(DEFAULT_MAX_POSITION_EMBEDDINGS);
        require_positive(max_position_embeddings, "max_position_embeddings")?;

        let rms_norm_eps_f64 = raw.rms_norm_eps.unwrap_or(DEFAULT_RMS_NORM_EPS);
        if !rms_norm_eps_f64.is_finite() || rms_norm_eps_f64 < 0.0 {
            return Err(ModelError::Config(
                "rms_norm_eps must be finite and non-negative".to_string(),
            ));
        }
        let rms_norm_eps = rms_norm_eps_f64
            .to_f32()
            .filter(|value| value.is_finite())
            .ok_or_else(|| {
                ModelError::Config(
                    "rms_norm_eps must be representable as a finite non-negative f32".to_string(),
                )
            })?;

        let hidden_act = raw.hidden_act.as_deref().unwrap_or("silu").to_string();
        if hidden_act != "silu" {
            return Err(ModelError::Unsupported(format!(
                "hidden_act '{hidden_act}' is not supported; expected 'silu'"
            )));
        }
        let gate_activation = raw
            .output_gate_type
            .as_deref()
            .unwrap_or(hidden_act.as_str());
        let output_gate_type = match gate_activation {
            "sigmoid" => Qwen4OutputGateType::Sigmoid,
            "silu" => Qwen4OutputGateType::Silu,
            other => {
                return Err(ModelError::Unsupported(format!(
                    "unsupported output_gate_type '{other}'; expected 'sigmoid' or 'silu'"
                )));
            }
        };

        let (rope_theta, partial_rotary_factor, rope_type) = parse_rope_parameters(
            raw.rope_parameters.as_ref(),
            raw.rope_theta,
            raw.partial_rotary_factor,
            raw.rope_type.clone(),
        )?;
        if let Some(rope_type) = rope_type
            && rope_type != "default"
        {
            return Err(ModelError::Unsupported(format!(
                "unsupported rope_type '{rope_type}'; expected 'default'"
            )));
        }
        let rope_theta = rope_theta.unwrap_or(DEFAULT_ROPE_THETA);
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(ModelError::Config(
                "rope_theta must be finite and positive".to_string(),
            ));
        }
        let partial_rotary_factor = partial_rotary_factor.unwrap_or(DEFAULT_PARTIAL_ROTARY_FACTOR);
        if !partial_rotary_factor.is_finite() || partial_rotary_factor <= 0.0 {
            return Err(ModelError::Config(
                "partial_rotary_factor must be finite and positive".to_string(),
            ));
        }
        let rotary_dim = (head_dim as f64 * partial_rotary_factor)
            .to_usize()
            .ok_or_else(|| ModelError::Config("rotary_dim exceeds addressable size".to_string()))?;
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
            return Err(ModelError::Config(format!(
                "rotary_dim {rotary_dim} derived from head_dim {head_dim} and partial_rotary_factor {partial_rotary_factor} must be a positive even integer"
            )));
        }
        if rotary_dim > head_dim {
            return Err(ModelError::Config(format!(
                "rotary_dim {rotary_dim} must not exceed head_dim {head_dim}"
            )));
        }
        if let Some(vision_config) = &vision {
            vision_config.validate_text_hidden(raw.hidden_size)?;
        }
        let (explicit_mrope_section, explicit_mrope_interleaved) =
            parse_mrope_parameters(raw.rope_parameters.as_ref().or(raw.rope_scaling.as_ref()))?;
        let mrope_section = match explicit_mrope_section {
            Some(section) => {
                if section.iter().any(|&value| value < 0) {
                    return Err(ModelError::Config(format!(
                        "mrope_section {section:?} must be non-negative"
                    )));
                }
                let sum: i32 = section
                    .iter()
                    .try_fold(0i32, |total, &value| total.checked_add(value))
                    .ok_or_else(|| {
                        ModelError::Config("mrope_section sum overflows i32".to_string())
                    })?;
                if sum as usize != rotary_dim / 2 {
                    return Err(ModelError::Config(format!(
                        "mrope_section {section:?} sum {sum} must equal rotary_dim/2 {}",
                        rotary_dim / 2
                    )));
                }
                section
            }
            None => default_mrope_section(rotary_dim),
        };
        let mrope_interleaved = explicit_mrope_interleaved.unwrap_or(false);

        let num_experts = raw.num_experts.unwrap_or(DEFAULT_NUM_EXPERTS);
        require_positive(num_experts, "num_experts")?;
        let num_experts_per_tok = raw
            .num_experts_per_tok
            .unwrap_or(DEFAULT_NUM_EXPERTS_PER_TOK);
        if num_experts_per_tok == 0 || num_experts_per_tok > num_experts {
            return Err(ModelError::Config(format!(
                "num_experts_per_tok {num_experts_per_tok} must be in 1..={num_experts}"
            )));
        }
        let norm_topk_prob = raw.norm_topk_prob.unwrap_or(true);
        let moe_intermediate_size = raw
            .moe_intermediate_size
            .unwrap_or(DEFAULT_MOE_INTERMEDIATE_SIZE);
        require_positive(moe_intermediate_size, "moe_intermediate_size")?;
        let shared_expert_intermediate_size = raw
            .shared_expert_intermediate_size
            .unwrap_or(DEFAULT_SHARED_EXPERT_INTERMEDIATE_SIZE);
        require_positive(
            shared_expert_intermediate_size,
            "shared_expert_intermediate_size",
        )?;

        let hc_count = raw.hc_count.unwrap_or(DEFAULT_HC_COUNT);
        if hc_count <= 1 {
            return Err(ModelError::Config(format!(
                "hc_count must be greater than 1, got {hc_count}"
            )));
        }
        let hc_lowrank = raw.hc_lowrank.unwrap_or(DEFAULT_HC_LOWRANK);
        require_positive(hc_lowrank, "hc_lowrank")?;

        let linear_conv_kernel_dim = raw
            .linear_conv_kernel_dim
            .unwrap_or(DEFAULT_LINEAR_CONV_KERNEL_DIM);
        require_positive(linear_conv_kernel_dim, "linear_conv_kernel_dim")?;
        let linear_key_head_dim = raw
            .linear_key_head_dim
            .unwrap_or(DEFAULT_LINEAR_KEY_HEAD_DIM);
        require_positive(linear_key_head_dim, "linear_key_head_dim")?;
        let linear_value_head_dim = raw
            .linear_value_head_dim
            .unwrap_or(DEFAULT_LINEAR_VALUE_HEAD_DIM);
        require_positive(linear_value_head_dim, "linear_value_head_dim")?;
        let linear_num_key_heads = raw
            .linear_num_key_heads
            .unwrap_or(DEFAULT_LINEAR_NUM_KEY_HEADS);
        require_positive(linear_num_key_heads, "linear_num_key_heads")?;
        let linear_num_value_heads = raw
            .linear_num_value_heads
            .unwrap_or(DEFAULT_LINEAR_NUM_VALUE_HEADS);
        require_positive(linear_num_value_heads, "linear_num_value_heads")?;
        if !linear_num_value_heads.is_multiple_of(linear_num_key_heads) {
            return Err(ModelError::Config(format!(
                "linear_num_value_heads {linear_num_value_heads} must be divisible by linear_num_key_heads {linear_num_key_heads}"
            )));
        }

        let indexer_n_heads = raw.indexer_n_heads.unwrap_or(DEFAULT_INDEXER_N_HEADS);
        let indexer_kv_heads = raw.indexer_kv_heads.unwrap_or(DEFAULT_INDEXER_KV_HEADS);
        let indexer_head_dim = raw.indexer_head_dim.unwrap_or(DEFAULT_INDEXER_HEAD_DIM);
        let indexer_budget = raw.indexer_budget.unwrap_or(DEFAULT_INDEXER_BUDGET);
        let indexer_compress_ratio = raw
            .indexer_compress_ratio
            .unwrap_or(DEFAULT_INDEXER_COMPRESS_RATIO);
        require_positive(indexer_n_heads, "indexer_n_heads")?;
        require_positive(indexer_kv_heads, "indexer_kv_heads")?;
        require_positive(indexer_head_dim, "indexer_head_dim")?;
        require_positive(indexer_budget, "indexer_budget")?;
        require_positive(indexer_compress_ratio, "indexer_compress_ratio")?;
        if indexer_kv_heads != 1 {
            return Err(ModelError::Config(format!(
                "Qwen4-Exp QSA requires indexer_kv_heads=1, got {indexer_kv_heads}"
            )));
        }
        if !indexer_budget.is_multiple_of(indexer_compress_ratio) {
            return Err(ModelError::Config(format!(
                "indexer_budget {indexer_budget} must be divisible by indexer_compress_ratio {indexer_compress_ratio}"
            )));
        }
        if rotary_dim > indexer_head_dim {
            return Err(ModelError::Config(format!(
                "rotary_dim {rotary_dim} must not exceed indexer_head_dim {indexer_head_dim}"
            )));
        }

        let layer_types = normalize_layer_types(&raw, raw.num_hidden_layers)?;
        let mut ple_layer_ids = Vec::new();
        if let Some(ids) = raw.ple_layer_ids {
            for id in ids {
                let id_usize = usize::try_from(id).map_err(|_| {
                    ModelError::Config(format!("ple_layer_ids entry {id} must be positive"))
                })?;
                if id_usize == 0 || id_usize > raw.num_hidden_layers {
                    return Err(ModelError::Config(format!(
                        "ple_layer_ids entry {id} must be in 1..={}",
                        raw.num_hidden_layers
                    )));
                }
                ple_layer_ids.push(id_usize);
            }
            // `Qwen4MoeTextConfig.__post_init__` sorts and deduplicates.
            ple_layer_ids.sort_unstable();
            ple_layer_ids.dedup();
            for &id in &ple_layer_ids {
                match layer_types.get(id - 1) {
                    Some(Qwen4LayerKind::LinearAttention) => {}
                    _ => {
                        return Err(ModelError::Config(format!(
                            "PLE layer id {id} must reference a linear_attention layer"
                        )));
                    }
                }
            }
        }
        let eos_token_id = match metadata_eos {
            Some(id) => id,
            None => parse_eos_token_id(eos_value)?,
        };

        let ple_embed_dim = raw.ple_embed_dim.unwrap_or(raw.hidden_size);
        require_positive(ple_embed_dim, "ple_embed_dim")?;
        let ple_conv_kernel_size = raw
            .ple_conv_kernel_size
            .unwrap_or(DEFAULT_PLE_CONV_KERNEL_SIZE);
        require_positive(ple_conv_kernel_size, "ple_conv_kernel_size")?;

        let ngram_size = raw.ngram_size.unwrap_or(DEFAULT_NGRAM_SIZE);
        if ngram_size < 2 {
            return Err(ModelError::Config(format!(
                "ngram_size {ngram_size} must be at least 2"
            )));
        }
        let heads_per_ngram = raw.heads_per_ngram.unwrap_or(DEFAULT_HEADS_PER_NGRAM);
        require_positive(heads_per_ngram, "heads_per_ngram")?;
        let ngram_vocab_size_base = raw
            .ngram_vocab_size_base
            .unwrap_or(DEFAULT_NGRAM_VOCAB_SIZE_BASE);
        require_positive(ngram_vocab_size_base, "ngram_vocab_size_base")?;
        let make_ngram_vocab_size_divisible_by = raw
            .make_ngram_vocab_size_divisible_by
            .unwrap_or(DEFAULT_MAKE_NGRAM_VOCAB_SIZE_DIVISIBLE_BY);
        require_positive(
            make_ngram_vocab_size_divisible_by,
            "make_ngram_vocab_size_divisible_by",
        )?;
        let seed = raw.seed.unwrap_or(DEFAULT_SEED);
        let split_ngram_parts = raw.split_ngram_parts.unwrap_or(DEFAULT_SPLIT_NGRAM_PARTS);
        require_positive(split_ngram_parts, "split_ngram_parts")?;

        // Derived metadata for slot 0 (the first PLE layer), matching the
        // checkpoint's first PLE module. It also validates ngram_heads,
        // ple_embed_dim divisibility, prime-vocab sizes and u32 row bounds.
        let ngram_layout = compute_head_layout(
            ngram_size,
            heads_per_ngram,
            ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by,
            0,
            ple_embed_dim,
        )?;
        if !ngram_layout
            .padded_vocab_size
            .is_multiple_of(split_ngram_parts)
        {
            return Err(ModelError::Config(format!(
                "padded n-gram vocab size {} must be divisible by split_ngram_parts {split_ngram_parts}",
                ngram_layout.padded_vocab_size
            )));
        }

        let tie_word_embeddings = raw.tie_word_embeddings.or(top_tie).unwrap_or(false);
        Ok(Self {
            nested,
            vocab_size: raw.vocab_size,
            hidden_size: raw.hidden_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads,
            head_dim,
            rotary_dim,
            rope_theta,
            partial_rotary_factor,
            max_position_embeddings,
            rms_norm_eps,
            hidden_act,
            output_gate_type,
            tie_word_embeddings,
            eos_token_id,
            num_experts,
            num_experts_per_tok,
            norm_topk_prob,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            hc_count,
            hc_lowrank,
            linear_conv_kernel_dim,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_num_key_heads,
            linear_num_value_heads,
            indexer_n_heads,
            indexer_kv_heads,
            indexer_head_dim,
            indexer_budget,
            indexer_compress_ratio,
            layer_types,
            ple_layer_ids,
            ple_embed_dim,
            ple_conv_kernel_size,
            ngram_size,
            heads_per_ngram,
            ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by,
            seed,
            split_ngram_parts,
            ngram_layout,
            vision,
            vision_start_token_id: tokens.vision_start_token_id,
            vision_end_token_id: tokens.vision_end_token_id,
            image_token_id: tokens.image_token_id,
            video_token_id: tokens.video_token_id,
            mrope_section,
            mrope_interleaved,
        })
    }
}

fn parse_mrope_parameters(
    value: Option<&Value>,
) -> Result<(Option<[i32; 3]>, Option<bool>), ModelError> {
    let Some(value) = value else {
        return Ok((None, None));
    };
    if value.is_null() {
        return Ok((None, None));
    }
    let object = value.as_object().ok_or_else(|| {
        ModelError::Config("rope_parameters/rope_scaling must be an object or null".to_string())
    })?;
    let section = match object.get("mrope_section") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let items = value.as_array().ok_or_else(|| {
                ModelError::Config("mrope_section must be an array of 3 integers".to_string())
            })?;
            if items.len() != 3 {
                return Err(ModelError::Config(format!(
                    "mrope_section must have 3 entries, got {}",
                    items.len()
                )));
            }
            let mut parsed = [0i32; 3];
            for (index, item) in items.iter().enumerate() {
                let raw = item.as_i64().ok_or_else(|| {
                    ModelError::Config("mrope_section entries must be integers".to_string())
                })?;
                parsed[index] = i32::try_from(raw).map_err(|_| {
                    ModelError::Config("mrope_section entry exceeds i32".to_string())
                })?;
            }
            Some(parsed)
        }
    };
    let interleaved = match object
        .get("mrope_interleaved")
        .or_else(|| object.get("interleaved_mrope"))
    {
        None | Some(Value::Null) => None,
        Some(Value::Bool(flag)) => Some(*flag),
        Some(_) => {
            return Err(ModelError::Config(
                "mrope_interleaved must be a boolean".to_string(),
            ));
        }
    };
    Ok((section, interleaved))
}

fn normalize_layer_types(
    raw: &RawTextConfig,
    num_hidden_layers: usize,
) -> Result<Vec<Qwen4LayerKind>, ModelError> {
    if let Some(names) = &raw.layer_types {
        if names.len() != num_hidden_layers {
            return Err(ModelError::Config(format!(
                "layer_types length {} does not match num_hidden_layers {num_hidden_layers}",
                names.len()
            )));
        }
        let mut kinds = Vec::with_capacity(names.len());
        for name in names {
            let kind = match name.as_str() {
                "linear_attention" => Qwen4LayerKind::LinearAttention,
                // Official checkpoints spell QSA layers "full_attention";
                // post-init rewrites them to "indexed_attention".
                "indexed_attention" | "full_attention" => Qwen4LayerKind::IndexedAttention,
                other => {
                    return Err(ModelError::Unsupported(format!(
                        "unsupported Qwen4 layer type '{other}'"
                    )));
                }
            };
            kinds.push(kind);
        }
        return Ok(kinds);
    }
    let interval = raw
        .full_attention_interval
        .unwrap_or(DEFAULT_FULL_ATTENTION_INTERVAL);
    if interval == 0 {
        return Err(ModelError::Config(
            "full_attention_interval must be positive".to_string(),
        ));
    }
    Ok((0..num_hidden_layers)
        .map(|layer_idx| {
            if layer_idx % interval == interval - 1 {
                Qwen4LayerKind::IndexedAttention
            } else {
                Qwen4LayerKind::LinearAttention
            }
        })
        .collect())
}

fn require_positive(value: usize, name: &str) -> Result<(), ModelError> {
    if value == 0 {
        return Err(ModelError::Config(format!("{name} must be positive")));
    }
    Ok(())
}
