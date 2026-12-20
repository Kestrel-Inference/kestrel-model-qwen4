// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;

use kestrel_model_qwen4::qwen4::{
    ModelError, Qwen4LayerKind, Qwen4OutputGateType, Qwen4TextConfig,
};
use serde_json::{Value, json};

const MINI_CONFIG: &str = include_str!("fixtures/qwen4_mini_config.json");
const OFFICIAL_CONFIG: &str = include_str!("fixtures/qwen4_official_config.json");

fn mini() -> Qwen4TextConfig {
    Qwen4TextConfig::from_json_str(MINI_CONFIG).expect("parse mini config")
}

fn official() -> Qwen4TextConfig {
    Qwen4TextConfig::from_json_str(OFFICIAL_CONFIG).expect("parse official config")
}

fn mini_value() -> Value {
    serde_json::from_str(MINI_CONFIG).expect("mini fixture JSON")
}

fn parse(value: &Value) -> Result<Qwen4TextConfig, ModelError> {
    Qwen4TextConfig::from_json_str(&value.to_string())
}

fn assert_config_error(result: Result<Qwen4TextConfig, ModelError>) {
    assert!(
        matches!(result, Err(ModelError::Config(_))),
        "expected config error, got {result:?}"
    );
}

fn assert_unsupported(result: Result<Qwen4TextConfig, ModelError>) {
    assert!(
        matches!(result, Err(ModelError::Unsupported(_))),
        "expected unsupported error, got {result:?}"
    );
}

fn interval_kinds(layers: usize, interval: usize) -> Vec<Qwen4LayerKind> {
    (0..layers)
        .map(|index| {
            if index % interval == interval - 1 {
                Qwen4LayerKind::IndexedAttention
            } else {
                Qwen4LayerKind::LinearAttention
            }
        })
        .collect()
}

#[test]
fn mini_config_matches_checkpoint_values() {
    let cfg = mini();
    assert!(!cfg.nested);
    assert_eq!(cfg.tensor_prefix(), "model.");
    assert_eq!(cfg.vocab_size, 6400);
    assert_eq!(cfg.hidden_size, 640);
    assert_eq!(cfg.num_hidden_layers, 12);
    assert_eq!(cfg.num_attention_heads, 10);
    assert_eq!(cfg.num_key_value_heads, 2);
    assert_eq!(cfg.head_dim, 64);
    assert_eq!(cfg.rotary_dim, 16);
    assert_eq!(cfg.rope_theta, 1_000_000.0);
    assert_eq!(cfg.partial_rotary_factor, 0.25);
    assert_eq!(cfg.max_position_embeddings, 32_768);
    assert_eq!(cfg.rms_norm_eps, 1e-6_f32);
    assert_eq!(cfg.hidden_act, "silu");
    assert_eq!(cfg.output_gate_type, Qwen4OutputGateType::Sigmoid);
    assert!(cfg.tie_word_embeddings);
    assert_eq!(cfg.eos_token_id, 2);
    assert_eq!(cfg.num_experts, 16);
    assert_eq!(cfg.num_experts_per_tok, 2);
    assert!(cfg.norm_topk_prob);
    assert_eq!(cfg.moe_intermediate_size, 320);
    assert_eq!(cfg.shared_expert_intermediate_size, 320);
    assert_eq!(cfg.hc_count, 4);
    assert_eq!(cfg.hc_lowrank, 80);
    assert_eq!(cfg.linear_conv_kernel_dim, 4);
    assert_eq!(cfg.linear_key_head_dim, 64);
    assert_eq!(cfg.linear_value_head_dim, 64);
    assert_eq!(cfg.linear_num_key_heads, 4);
    assert_eq!(cfg.linear_num_value_heads, 8);
    assert_eq!(cfg.indexer_n_heads, 4);
    assert_eq!(cfg.indexer_kv_heads, 1);
    assert_eq!(cfg.indexer_head_dim, 64);
    assert_eq!(cfg.indexer_budget, 512);
    assert_eq!(cfg.indexer_compress_ratio, 4);
    assert_eq!(cfg.layer_types, interval_kinds(12, 4));
    assert_eq!(
        cfg.layer_types,
        vec![
            Qwen4LayerKind::LinearAttention,
            Qwen4LayerKind::LinearAttention,
            Qwen4LayerKind::LinearAttention,
            Qwen4LayerKind::IndexedAttention,
            Qwen4LayerKind::LinearAttention,
            Qwen4LayerKind::LinearAttention,
            Qwen4LayerKind::LinearAttention,
            Qwen4LayerKind::IndexedAttention,
            Qwen4LayerKind::LinearAttention,
            Qwen4LayerKind::LinearAttention,
            Qwen4LayerKind::LinearAttention,
            Qwen4LayerKind::IndexedAttention,
        ]
    );
    assert_eq!(cfg.ple_layer_ids, vec![2]);
    assert_eq!(cfg.ple_layer_index(), Some(1));
    assert_eq!(cfg.ple_layer_indices(), vec![1]);
    assert_eq!(cfg.ple_slot(1), Some(0));
    assert_eq!(cfg.ple_slot(0), None);
    assert!(cfg.is_ple_layer(1));
    assert_eq!(cfg.number_of_conv_states(), 3);
    assert_eq!(cfg.ple_embed_dim, 640);
    assert_eq!(cfg.ple_conv_kernel_size, 4);
    assert_eq!(cfg.ngram_size, 3);
    assert_eq!(cfg.heads_per_ngram, 4);
    assert_eq!(cfg.ngram_heads(), 8);
    assert_eq!(cfg.head_dim_per_ngram(), 80);
    assert_eq!(cfg.ngram_vocab_size_base, 32_768);
    assert_eq!(cfg.make_ngram_vocab_size_divisible_by, 128);
    assert_eq!(cfg.seed, 1234);
    assert_eq!(cfg.split_ngram_parts, 16);
    assert_eq!(cfg.shard_count(), 16);
    assert_eq!(cfg.padded_vocab_size(), 262_400);
    assert_eq!(cfg.padded_vocab_rows(), 262_400);
    assert_eq!(cfg.ngram_shard_rows(), 16_400);
    assert_eq!(
        cfg.head_vocab_sizes(),
        &[32771, 32779, 32783, 32789, 32797, 32801, 32803, 32831]
    );
    assert_eq!(
        cfg.head_offsets(),
        &[0, 32771, 65550, 98333, 131122, 163919, 196720, 229523]
    );
    let layout = cfg.ngram_layout();
    assert_eq!(layout.ngram_heads, 8);
    assert_eq!(layout.total_vocab_size, 262_354);
    assert_eq!(layout.head_dim_per_ngram, 80);

    assert_eq!(cfg.key_dim(), 256);
    assert_eq!(cfg.value_dim(), 512);
    assert_eq!(cfg.conv_dim(), 1024);
    assert_eq!(cfg.q_proj_rows(), 1280);
    assert_eq!(cfg.kv_proj_rows(), 128);
    assert_eq!(cfg.o_proj_shape(), [640, 640]);
    assert_eq!(cfg.indexer_qk_rows(), 320);
    assert_eq!(cfg.hc_hidden(), 2560);
    assert_eq!(cfg.layer_kind(0), Some(Qwen4LayerKind::LinearAttention));
    assert_eq!(cfg.layer_kind(3), Some(Qwen4LayerKind::IndexedAttention));
    assert_eq!(cfg.layer_kind(12), None);
}

#[test]
fn official_config_matches_spec() {
    let cfg = official();
    assert!(cfg.nested);
    assert_eq!(cfg.tensor_prefix(), "model.language_model.");
    assert_eq!(cfg.vocab_size, 248_320);
    assert_eq!(cfg.hidden_size, 2048);
    assert_eq!(cfg.num_hidden_layers, 40);
    assert_eq!(cfg.num_attention_heads, 16);
    assert_eq!(cfg.num_key_value_heads, 2);
    assert_eq!(cfg.head_dim, 256);
    assert_eq!(cfg.rotary_dim, 64);
    assert_eq!(cfg.rope_theta, 10_000_000.0);
    assert_eq!(cfg.partial_rotary_factor, 0.25);
    assert_eq!(cfg.max_position_embeddings, 1_048_576);
    assert_eq!(cfg.rms_norm_eps, 1e-6_f32);
    assert_eq!(cfg.hidden_act, "silu");
    assert_eq!(cfg.output_gate_type, Qwen4OutputGateType::Sigmoid);
    assert!(!cfg.tie_word_embeddings);
    assert_eq!(cfg.eos_token_id, 248_044);
    assert_eq!(cfg.num_experts, 256);
    assert_eq!(cfg.num_experts_per_tok, 8);
    assert!(cfg.norm_topk_prob);
    assert_eq!(cfg.moe_intermediate_size, 512);
    assert_eq!(cfg.shared_expert_intermediate_size, 512);
    assert_eq!(cfg.hc_count, 4);
    assert_eq!(cfg.hc_lowrank, 256);
    assert_eq!(cfg.linear_conv_kernel_dim, 4);
    assert_eq!(cfg.linear_key_head_dim, 128);
    assert_eq!(cfg.linear_value_head_dim, 128);
    assert_eq!(cfg.linear_num_key_heads, 16);
    assert_eq!(cfg.linear_num_value_heads, 32);
    assert_eq!(cfg.indexer_n_heads, 4);
    assert_eq!(cfg.indexer_kv_heads, 1);
    assert_eq!(cfg.indexer_head_dim, 128);
    assert_eq!(cfg.indexer_budget, 2048);
    assert_eq!(cfg.indexer_compress_ratio, 4);
    assert_eq!(cfg.layer_types.len(), 40);
    assert_eq!(cfg.layer_types, interval_kinds(40, 4));
    for layer in [3, 7, 11, 15, 19, 23, 27, 31, 35, 39] {
        assert_eq!(
            cfg.layer_kind(layer),
            Some(Qwen4LayerKind::IndexedAttention)
        );
    }
    assert_eq!(cfg.layer_kind(0), Some(Qwen4LayerKind::LinearAttention));
    assert_eq!(cfg.ple_layer_ids, vec![2]);
    assert_eq!(cfg.ple_layer_index(), Some(1));
    assert_eq!(cfg.ple_slot(1), Some(0));
    assert_eq!(cfg.number_of_conv_states(), 3);
    assert_eq!(cfg.ple_embed_dim, 2048);
    assert_eq!(cfg.ple_conv_kernel_size, 4);
    assert_eq!(cfg.ngram_size, 3);
    assert_eq!(cfg.heads_per_ngram, 8);
    assert_eq!(cfg.ngram_heads(), 16);
    assert_eq!(cfg.head_dim_per_ngram(), 128);
    assert_eq!(cfg.ngram_vocab_size_base, 10_000_000);
    assert_eq!(cfg.make_ngram_vocab_size_divisible_by, 512);
    assert_eq!(cfg.seed, 1234);
    assert_eq!(cfg.split_ngram_parts, 128);
    assert_eq!(cfg.shard_count(), 128);
    assert_eq!(cfg.padded_vocab_size(), 160_003_584);
    assert_eq!(cfg.ngram_shard_rows(), 1_250_028);
    assert_eq!(
        cfg.head_vocab_sizes(),
        &[
            10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
            10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
        ]
    );
    assert_eq!(
        cfg.head_offsets(),
        &[
            0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960,
            90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
        ]
    );
    assert_eq!(cfg.ngram_layout().total_vocab_size, 160_003_086);

    assert_eq!(cfg.key_dim(), 2048);
    assert_eq!(cfg.value_dim(), 4096);
    assert_eq!(cfg.conv_dim(), 8192);
    assert_eq!(cfg.q_proj_rows(), 8192);
    assert_eq!(cfg.kv_proj_rows(), 512);
    assert_eq!(cfg.o_proj_shape(), [2048, 4096]);
    assert_eq!(cfg.indexer_qk_rows(), 640);
    assert_eq!(cfg.hc_hidden(), 8192);
}

#[test]
fn nested_and_flat_shapes_parse_and_ignore_non_text_fields() {
    let mut nested = json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "vision_config": {"anything": [1, 2, 3]},
        "image_token_id": 248056,
        "tie_word_embeddings": true,
        "text_config": mini_value(),
    });
    let cfg = parse(&nested).expect("nested mini text_config");
    assert!(cfg.nested);
    assert_eq!(cfg.tensor_prefix(), "model.language_model.");
    assert_eq!(cfg.vocab_size, 6400);
    assert_eq!(cfg.eos_token_id, 2);
    assert!(cfg.tie_word_embeddings);

    // text_config tie_word_embeddings wins over outer; absent falls back to outer.
    nested["text_config"]["tie_word_embeddings"] = json!(false);
    assert!(
        !parse(&nested)
            .expect("nested tie override")
            .tie_word_embeddings
    );
    nested["text_config"]
        .as_object_mut()
        .expect("object")
        .remove("tie_word_embeddings");
    assert!(
        parse(&nested)
            .expect("nested outer tie fallback")
            .tie_word_embeddings
    );

    // mtp fields in text_config are ignored.
    let mut with_mtp = mini_value();
    with_mtp["mtp"] = json!({"num_hidden_layers": 99, "weird": true});
    with_mtp["num_mtp_layers"] = json!(3);
    with_mtp["mtp_layer_types"] = json!(["full_attention"]);
    assert_eq!(parse(&with_mtp).expect("mtp ignored"), mini());
}

#[test]
fn layer_types_default_and_full_attention_normalization() {
    let original = mini();
    let mut no_layer_types = mini_value();
    no_layer_types
        .as_object_mut()
        .expect("object")
        .remove("layer_types");
    assert_eq!(
        parse(&no_layer_types)
            .expect("interval-derived")
            .layer_types,
        original.layer_types
    );

    let mut no_interval = no_layer_types.clone();
    no_interval
        .as_object_mut()
        .expect("object")
        .remove("full_attention_interval");
    assert_eq!(
        parse(&no_interval).expect("default interval").layer_types,
        original.layer_types
    );

    let mut interval_two = no_layer_types.clone();
    interval_two["full_attention_interval"] = json!(2);
    interval_two["ple_layer_ids"] = json!([]);
    assert_eq!(
        parse(&interval_two).expect("interval 2").layer_types,
        interval_kinds(12, 2)
    );

    let mut all_full = mini_value();
    all_full["layer_types"] = json!(vec!["full_attention"; 12]);
    all_full["ple_layer_ids"] = json!([]);
    assert_eq!(
        parse(&all_full).expect("full rewritten").layer_types,
        vec![Qwen4LayerKind::IndexedAttention; 12]
    );

    let mut mixed = mini_value();
    mixed["layer_types"] = json!(["full_attention", "linear_attention", "indexed_attention"])
        .as_array()
        .expect("array")
        .iter()
        .cloned()
        .cycle()
        .take(12)
        .collect::<Vec<_>>()
        .into();
    let parsed = parse(&mixed).expect("mixed normalized");
    assert_eq!(parsed.layer_kind(0), Some(Qwen4LayerKind::IndexedAttention));
    assert_eq!(parsed.layer_kind(1), Some(Qwen4LayerKind::LinearAttention));
    assert_eq!(parsed.layer_kind(2), Some(Qwen4LayerKind::IndexedAttention));

    let mut wrong_len = mini_value();
    wrong_len["layer_types"] = json!(vec!["linear_attention"; 11]);
    assert_config_error(parse(&wrong_len));

    let mut bad_name = mini_value();
    bad_name["layer_types"] = json!(vec!["sliding_attention"; 12]);
    assert_unsupported(parse(&bad_name));

    let mut zero_interval = no_layer_types;
    zero_interval["full_attention_interval"] = json!(0);
    assert_config_error(parse(&zero_interval));
}

#[test]
fn official_full_attention_spelling_is_rewritten() {
    let value: Value = serde_json::from_str(OFFICIAL_CONFIG).expect("official JSON");
    assert!(
        value["text_config"]["layer_types"]
            .as_array()
            .expect("layer_types")
            .iter()
            .any(|kind| kind == "full_attention")
    );
    let cfg = official();
    assert!(cfg.layer_types.iter().all(|kind| matches!(
        kind,
        Qwen4LayerKind::LinearAttention | Qwen4LayerKind::IndexedAttention
    )));
}

#[test]
fn ple_layer_ids_are_sorted_deduplicated_and_validated() {
    let mut multi = mini_value();
    multi["ple_layer_ids"] = json!([11, 2, 2]);
    let cfg = parse(&multi).expect("multi PLE sorted/deduped");
    assert_eq!(cfg.ple_layer_ids, vec![2, 11]);
    assert_eq!(cfg.ple_layer_indices(), vec![1, 10]);
    assert_eq!(cfg.ple_layer_index(), Some(1));
    assert_eq!(cfg.ple_slot(1), Some(0));
    assert_eq!(cfg.ple_slot(10), Some(1));
    assert_eq!(cfg.ple_slot(2), None);
    assert_eq!(cfg.number_of_conv_states(), 3);

    let mut on_indexed = mini_value();
    on_indexed["ple_layer_ids"] = json!([4]);
    assert_config_error(parse(&on_indexed));

    for bad in [json!(0), json!(13), json!(-1)] {
        let mut value = mini_value();
        value["ple_layer_ids"] = json!([bad.clone()]);
        assert_config_error(parse(&value));
    }

    let mut disabled = mini_value();
    disabled["ple_layer_ids"] = Value::Null;
    disabled["ple_embed_dim"] = Value::Null;
    let cfg = parse(&disabled).expect("PLE disabled");
    assert!(cfg.ple_layer_ids.is_empty());
    assert_eq!(cfg.ple_layer_index(), None);
    assert_eq!(cfg.number_of_conv_states(), 1);
    assert_eq!(cfg.ple_embed_dim, cfg.hidden_size);
    assert_eq!(cfg.padded_vocab_size(), 262_400);
}

#[test]
fn eos_token_id_accepts_int_or_list_first_element() {
    let mut list = mini_value();
    list["eos_token_id"] = json!([7, 9]);
    assert_eq!(parse(&list).expect("eos list").eos_token_id, 7);

    for bad in [
        json!([]),
        json!([-1]),
        json!("2"),
        json!(2.5),
        json!(-1),
        Value::Null,
    ] {
        let mut value = mini_value();
        value["eos_token_id"] = bad;
        assert_config_error(parse(&value));
    }
    let mut missing = mini_value();
    missing
        .as_object_mut()
        .expect("object")
        .remove("eos_token_id");
    assert_config_error(parse(&missing));
}

#[test]
fn rope_parameters_extraction_and_defaults() {
    let mut top_level = mini_value();
    top_level
        .as_object_mut()
        .expect("object")
        .remove("rope_parameters");
    top_level["rope_theta"] = json!(123_456.0);
    top_level["partial_rotary_factor"] = json!(0.5);
    let cfg = parse(&top_level).expect("top-level rope fields");
    assert_eq!(cfg.rope_theta, 123_456.0);
    assert_eq!(cfg.partial_rotary_factor, 0.5);
    assert_eq!(cfg.rotary_dim, 32);

    let mut defaults = top_level.clone();
    defaults
        .as_object_mut()
        .expect("object")
        .remove("rope_theta");
    defaults
        .as_object_mut()
        .expect("object")
        .remove("partial_rotary_factor");
    let cfg = parse(&defaults).expect("default rope fields");
    assert_eq!(cfg.rope_theta, 10_000.0);
    assert_eq!(cfg.partial_rotary_factor, 1.0);
    assert_eq!(cfg.rotary_dim, 64);

    let mut nested_wins = top_level.clone();
    nested_wins["rope_parameters"] =
        json!({"rope_theta": 5_000_000.0, "partial_rotary_factor": 0.25});
    let cfg = parse(&nested_wins).expect("nested rope wins");
    assert_eq!(cfg.rope_theta, 5_000_000.0);
    assert_eq!(cfg.rotary_dim, 16);

    let mut nested_partial_fallback = top_level.clone();
    nested_partial_fallback["rope_parameters"] = json!({"rope_theta": 5_000_000.0});
    let cfg = parse(&nested_partial_fallback).expect("top-level partial fallback");
    assert_eq!(cfg.rope_theta, 5_000_000.0);
    assert_eq!(cfg.partial_rotary_factor, 0.5);
    assert_eq!(cfg.rotary_dim, 32);

    let mut null_params = top_level.clone();
    null_params["rope_parameters"] = Value::Null;
    assert_eq!(
        parse(&null_params)
            .expect("null rope_parameters")
            .rope_theta,
        123_456.0
    );

    for (partial, expected_bad) in [(0.0, true), (-0.25, true), (0.05, true), (1.1, true)] {
        let mut value = top_level.clone();
        value
            .as_object_mut()
            .expect("object")
            .remove("rope_parameters");
        value["partial_rotary_factor"] = json!(partial);
        let result = parse(&value);
        assert_eq!(result.is_err(), expected_bad, "partial factor {partial}");
        if expected_bad {
            assert_config_error(result);
        }
    }

    let mut rotary_exceeds_indexer = mini_value();
    rotary_exceeds_indexer["indexer_head_dim"] = json!(8);
    assert_config_error(parse(&rotary_exceeds_indexer));

    let mut bad_type = mini_value();
    bad_type["rope_parameters"] = json!({"rope_type": "linear"});
    assert_unsupported(parse(&bad_type));

    let mut bad_params_type = mini_value();
    bad_params_type["rope_parameters"] = json!([]);
    assert_config_error(parse(&bad_params_type));

    for theta in [json!(0.0), json!(-1.0)] {
        let mut value = mini_value();
        value["rope_parameters"] = json!({"rope_theta": theta, "rope_type": "default"});
        assert_config_error(parse(&value));
    }
}

#[test]
fn hidden_act_and_output_gate_type_validation() {
    let base = mini_value();

    let mut gelu = base.clone();
    gelu["hidden_act"] = json!("gelu_pytorch_tanh");
    assert_unsupported(parse(&gelu));

    let mut gate_default = base.clone();
    gate_default["hidden_act"] = json!("silu");
    gate_default
        .as_object_mut()
        .expect("object")
        .remove("output_gate_type");
    assert_eq!(
        parse(&gate_default).expect("default gate").output_gate_type,
        Qwen4OutputGateType::Silu
    );

    let mut gate_null = base.clone();
    gate_null["output_gate_type"] = Value::Null;
    assert_eq!(
        parse(&gate_null).expect("null gate").output_gate_type,
        Qwen4OutputGateType::Silu
    );

    let mut gate_silu = base.clone();
    gate_silu["output_gate_type"] = json!("silu");
    assert_eq!(
        parse(&gate_silu).expect("silu gate").output_gate_type,
        Qwen4OutputGateType::Silu
    );

    let mut gate_bad = base;
    gate_bad["output_gate_type"] = json!("gelu");
    assert_unsupported(parse(&gate_bad));
}

#[test]
fn rejects_invalid_zero_and_negative_dimensions() {
    let zero_fields = [
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "max_position_embeddings",
        "num_experts",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "hc_lowrank",
        "linear_conv_kernel_dim",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "indexer_n_heads",
        "indexer_head_dim",
        "indexer_budget",
        "indexer_compress_ratio",
        "ple_embed_dim",
        "ple_conv_kernel_size",
        "heads_per_ngram",
        "ngram_vocab_size_base",
        "make_ngram_vocab_size_divisible_by",
        "split_ngram_parts",
    ];
    for field in zero_fields {
        let mut value = mini_value();
        value[field] = json!(0);
        assert_config_error(parse(&value));
    }

    let mut negative = mini_value();
    negative["hidden_size"] = json!(-1);
    assert_config_error(parse(&negative));

    let mut negative_eps = mini_value();
    negative_eps["rms_norm_eps"] = json!(-1e-6);
    assert_config_error(parse(&negative_eps));

    let mut zero_eps = mini_value();
    zero_eps["rms_norm_eps"] = json!(0.0);
    assert_eq!(
        parse(&zero_eps).expect("zero eps allowed").rms_norm_eps,
        0.0
    );
}

#[test]
fn rejects_invalid_dimension_relations_and_ngram_shape() {
    let config_errors: Vec<(&str, Value)> = vec![
        ("num_key_value_heads", json!(3)),
        ("num_experts", json!(0)),
        ("num_experts_per_tok", json!(0)),
        ("num_experts_per_tok", json!(17)),
        ("hc_count", json!(1)),
        ("linear_num_value_heads", json!(6)),
        ("linear_num_key_heads", json!(3)),
        ("indexer_kv_heads", json!(2)),
        ("indexer_budget", json!(513)),
        ("ngram_size", json!(1)),
        ("heads_per_ngram", json!(0)),
        ("ple_embed_dim", json!(641)),
        ("split_ngram_parts", json!(3)),
        ("linear_num_key_heads", json!(0)),
    ];
    for (field, bad) in config_errors {
        let mut value = mini_value();
        value[field] = bad.clone();
        assert_config_error(parse(&value));
    }

    // split_ngram_parts == 1 is valid even without sharding divisibility concerns.
    let mut single = mini_value();
    single["split_ngram_parts"] = json!(1);
    let cfg = parse(&single).expect("single ngram table");
    assert_eq!(cfg.shard_count(), 1);
    assert_eq!(cfg.ngram_shard_rows(), 262_400);
}

#[test]
fn rejects_unsupported_model_types_architectures_and_missing_fields() {
    for raw in ["{", "[]", "null", "42"] {
        assert_config_error(Qwen4TextConfig::from_json_str(raw));
    }

    let mut other_type = mini_value();
    other_type["model_type"] = json!("qwen3");
    assert_unsupported(parse(&other_type));

    let mut missing_core = mini_value();
    missing_core
        .as_object_mut()
        .expect("object")
        .remove("hidden_size");
    assert_config_error(parse(&missing_core));

    let mut bad_arch = mini_value();
    bad_arch["architectures"] = json!(["UnknownForCausalLM"]);
    assert_unsupported(parse(&bad_arch));

    let mut bad_arch_type = mini_value();
    bad_arch_type["architectures"] = json!("Qwen4MoeForCausalLM");
    assert_config_error(parse(&bad_arch_type));

    let nested_missing_text = json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
    });
    assert_config_error(parse(&nested_missing_text));

    let mut nested_bad_text_type = json!({
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": mini_value(),
    });
    nested_bad_text_type["text_config"]["model_type"] = json!("qwen4_moe_vision");
    assert_unsupported(parse(&nested_bad_text_type));
}

#[test]
fn accepts_qwen4_exp_model_types_and_architectures() {
    let mut flat = mini_value();
    flat["model_type"] = json!("qwen4_exp_text");
    flat["architectures"] = json!(["Qwen4ExpForCausalLM"]);
    let cfg = parse(&flat).expect("flat qwen4_exp_text");
    assert!(!cfg.nested);
    assert_eq!(cfg.tensor_prefix(), "model.");
    assert_eq!(cfg.vocab_size, 6400);

    let mut nested_text = mini_value();
    nested_text["model_type"] = json!("qwen4_exp_text");
    nested_text
        .as_object_mut()
        .expect("object")
        .remove("architectures");
    nested_text
        .as_object_mut()
        .expect("object")
        .remove("tie_word_embeddings");
    let mut nested = json!({
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "tie_word_embeddings": true,
        "text_config": nested_text,
    });
    let cfg = parse(&nested).expect("nested qwen4_exp");
    assert!(cfg.nested);
    assert_eq!(cfg.tensor_prefix(), "model.language_model.");
    assert_eq!(cfg.eos_token_id, 2);
    assert!(cfg.tie_word_embeddings);

    nested.as_object_mut().expect("object").remove("model_type");
    let cfg = parse(&nested).expect("nested qwen4_exp_text without outer model_type");
    assert!(cfg.nested);
    assert_eq!(cfg.tensor_prefix(), "model.language_model.");

    let mut bad_exp_type = mini_value();
    bad_exp_type["model_type"] = json!("qwen4_exp_vision");
    assert_unsupported(parse(&bad_exp_type));

    for arch in [
        "Qwen4Exp",
        "Qwen4ExpForSequenceClassification",
        "Qwen4ExpMoeForCausalLM",
    ] {
        let mut bad_arch = mini_value();
        bad_arch["architectures"] = json!([arch]);
        assert_unsupported(parse(&bad_arch));
    }

    let missing_text = json!({
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
    });
    assert_config_error(parse(&missing_text));

    let mut mismatch = {
        let mut text = mini_value();
        text["model_type"] = json!("qwen4_exp_text");
        text.as_object_mut()
            .expect("object")
            .remove("architectures");
        json!({
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "model_type": "qwen4_exp",
            "text_config": text,
        })
    };
    mismatch["text_config"]["model_type"] = json!("qwen4_moe_text");
    assert_unsupported(parse(&mismatch));

    let mut reverse_mismatch = json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": mini_value(),
    });
    reverse_mismatch["text_config"]["model_type"] = json!("qwen4_exp_text");
    assert_unsupported(parse(&reverse_mismatch));
}

#[test]
fn loads_from_file() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("qwen4_mini_config.json");
    let cfg = Qwen4TextConfig::from_file(&path).expect("load fixture from file");
    assert_eq!(cfg, mini());
}
