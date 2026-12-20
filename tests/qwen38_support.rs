// SPDX-License-Identifier: Apache-2.0

use kestrel_chat::chat_template::ChatRequestMessage;
use kestrel_chat::tokenizer::test_fixture::TestModelDir;
use kestrel_model_protocol::{GenerationDefaultsDto, ModelProtocol};
use kestrel_model_qwen4::protocol::{Qwen4Protocol, Qwen4Template};
use kestrel_model_qwen4::qwen4::{
    ModelError, Qwen4LayerKind, Qwen4OutputGateType, Qwen4TextConfig,
};
use serde_json::{Value, json};

const QWEN38_CONFIG: &str = include_str!("fixtures/qwen38_official_config.json");
const QWEN38_CHAT_TEMPLATE: &str = include_str!("fixtures/qwen38_chat_template.jinja");
const TEST_IM_END_ID: u32 = 2;
const TEST_ENDOFTEXT_ID: u32 = 3;
const IM_END_TOKEN: &str = "<|im_end|>";

fn qwen38_value() -> Value {
    serde_json::from_str(QWEN38_CONFIG).expect("Qwen3.8 fixture JSON")
}

fn write_qwen38_config(dir: &TestModelDir, eos_token_id: Option<Value>) {
    let mut config = qwen38_value();
    let text_config = config["text_config"]
        .as_object_mut()
        .expect("nested text_config");
    match eos_token_id {
        Some(value) => {
            text_config.insert("eos_token_id".to_string(), value);
        }
        None => {
            text_config.remove("eos_token_id");
        }
    }
    config
        .as_object_mut()
        .expect("config object")
        .remove("eos_token_id");
    dir.write_json("config.json", &config);
}

fn message(role: &str, content: &str, reasoning: Option<&str>) -> ChatRequestMessage {
    ChatRequestMessage {
        role: role.to_string(),
        content: Some(json!(content)),
        reasoning_content: reasoning.map(str::to_string),
        reasoning: None,
        tool_calls: None,
        name: None,
        tool_call_id: None,
        id: None,
    }
}

fn qwen38_protocol_dir() -> TestModelDir {
    let dir = TestModelDir::with_thinking_tokenizer();
    write_qwen38_config(&dir, None);
    dir.write_json(
        "generation_config.json",
        &json!({
            "bos_token_id": TEST_IM_END_ID,
            "do_sample": true,
            "eos_token_id": [TEST_IM_END_ID, TEST_ENDOFTEXT_ID],
            "pad_token_id": TEST_IM_END_ID,
            "temperature": 1.0,
            "top_k": 20,
            "top_p": 0.95
        }),
    );
    dir.write_json(
        "tokenizer_config.json",
        &json!({
            "tokenizer_class": "Qwen2Tokenizer",
            "eos_token": IM_END_TOKEN,
            "added_tokens_decoder": {
                "1": {"content": "<|im_start|>"},
                "2": {"content": IM_END_TOKEN},
                "3": {"content": "<|endoftext|>"}
            }
        }),
    );
    dir.write_raw("chat_template.jinja", QWEN38_CHAT_TEMPLATE);
    dir
}

#[test]
fn official_qwen38_nested_config_matches_geometry_and_ngram_layout() {
    let cfg = Qwen4TextConfig::from_json_str(QWEN38_CONFIG).expect("parse Qwen3.8 config");
    assert!(cfg.nested);
    assert_eq!(cfg.tensor_prefix(), "model.language_model.");
    assert_eq!(cfg.vocab_size, 248_320);
    assert_eq!(cfg.hidden_size, 2560);
    assert_eq!(cfg.num_hidden_layers, 48);
    assert_eq!(cfg.num_attention_heads, 24);
    assert_eq!(cfg.num_key_value_heads, 2);
    assert_eq!(cfg.head_dim, 256);
    assert_eq!(cfg.rotary_dim, 64);
    assert_eq!(cfg.rope_theta, 10_000_000.0);
    assert_eq!(cfg.partial_rotary_factor, 0.25);
    assert_eq!(cfg.max_position_embeddings, 262_144);
    assert_eq!(cfg.rms_norm_eps, 1e-6_f32);
    assert_eq!(cfg.hidden_act, "silu");
    assert_eq!(cfg.output_gate_type, Qwen4OutputGateType::Sigmoid);
    assert!(!cfg.tie_word_embeddings);
    assert_eq!(cfg.eos_token_id, 248_044);
    assert_eq!(cfg.num_experts, 512);
    assert_eq!(cfg.num_experts_per_tok, 10);
    assert!(cfg.norm_topk_prob);
    assert_eq!(cfg.moe_intermediate_size, 640);
    assert_eq!(cfg.shared_expert_intermediate_size, 640);
    assert_eq!(cfg.hc_count, 4);
    assert_eq!(cfg.hc_lowrank, 320);
    assert_eq!(cfg.linear_conv_kernel_dim, 4);
    assert_eq!(cfg.linear_key_head_dim, 128);
    assert_eq!(cfg.linear_value_head_dim, 128);
    assert_eq!(cfg.linear_num_key_heads, 16);
    assert_eq!(cfg.linear_num_value_heads, 48);
    assert_eq!(cfg.indexer_n_heads, 4);
    assert_eq!(cfg.indexer_kv_heads, 1);
    assert_eq!(cfg.indexer_head_dim, 128);
    assert_eq!(cfg.indexer_budget, 2048);
    assert_eq!(cfg.indexer_compress_ratio, 4);
    assert_eq!(cfg.layer_types.len(), 48);
    for (index, kind) in cfg.layer_types.iter().enumerate() {
        let expected = if index % 4 == 3 {
            Qwen4LayerKind::IndexedAttention
        } else {
            Qwen4LayerKind::LinearAttention
        };
        assert_eq!(*kind, expected, "layer {index}");
    }
    assert_eq!(cfg.layer_kind(0), Some(Qwen4LayerKind::LinearAttention));
    assert_eq!(cfg.layer_kind(3), Some(Qwen4LayerKind::IndexedAttention));
    assert_eq!(cfg.layer_kind(47), Some(Qwen4LayerKind::IndexedAttention));
    assert_eq!(cfg.layer_kind(48), None);
    assert_eq!(cfg.ple_layer_ids, vec![2]);
    assert_eq!(cfg.ple_layer_index(), Some(1));
    assert_eq!(cfg.ple_layer_indices(), vec![1]);
    assert_eq!(cfg.ple_slot(1), Some(0));
    assert_eq!(cfg.ple_slot(2), None);
    assert!(cfg.is_ple_layer(1));
    assert_eq!(cfg.number_of_conv_states(), 3);
    assert_eq!(cfg.ple_embed_dim, 2560);
    assert_eq!(cfg.ple_conv_kernel_size, 4);
    assert_eq!(cfg.ngram_size, 3);
    assert_eq!(cfg.heads_per_ngram, 8);
    assert_eq!(cfg.ngram_heads(), 16);
    assert_eq!(cfg.head_dim_per_ngram(), 160);
    assert_eq!(cfg.ngram_vocab_size_base, 20_000_000);
    assert_eq!(cfg.make_ngram_vocab_size_divisible_by, 128);
    assert_eq!(cfg.seed, 1234);
    assert_eq!(cfg.split_ngram_parts, 128);
    assert_eq!(cfg.shard_count(), 128);
    assert_eq!(
        cfg.head_vocab_sizes(),
        &[
            20_000_003, 20_000_023, 20_000_033, 20_000_047, 20_000_059, 20_000_063, 20_000_069,
            20_000_077, 20_000_081, 20_000_093, 20_000_107, 20_000_147, 20_000_153, 20_000_159,
            20_000_161, 20_000_171,
        ]
    );
    assert_eq!(
        cfg.head_offsets(),
        &[
            0,
            20_000_003,
            40_000_026,
            60_000_059,
            80_000_106,
            100_000_165,
            120_000_228,
            140_000_297,
            160_000_374,
            180_000_455,
            200_000_548,
            220_000_655,
            240_000_802,
            260_000_955,
            280_001_114,
            300_001_275,
        ]
    );
    assert_eq!(cfg.ngram_layout().total_vocab_size, 320_001_446);
    assert_eq!(cfg.padded_vocab_size(), 320_001_536);
    assert_eq!(cfg.ngram_shard_rows(), 2_500_012);
    assert_eq!(cfg.key_dim(), 2048);
    assert_eq!(cfg.value_dim(), 6144);
    assert_eq!(cfg.conv_dim(), 10_240);
    assert_eq!(cfg.q_proj_rows(), 12_288);
    assert_eq!(cfg.kv_proj_rows(), 512);
    assert_eq!(cfg.o_proj_shape(), [2560, 6144]);
    assert_eq!(cfg.indexer_qk_rows(), 640);
    assert_eq!(cfg.hc_hidden(), 10_240);
    assert!(cfg.qsa_enabled(cfg.indexer_selected_width() + 1));
    assert_eq!(cfg.rotary_dim, 64);
    assert_eq!(cfg.mrope_section, [11, 11, 10]);
    assert!(cfg.mrope_interleaved);
    assert_eq!(cfg.vision_start_token_id, 248_053);
    assert_eq!(cfg.vision_end_token_id, 248_054);
    assert_eq!(cfg.image_token_id, 248_056);
    assert_eq!(cfg.video_token_id, 248_057);
    let vision = cfg.vision.as_ref().expect("vision_config parsed");
    assert_eq!(vision.depth, 27);
    assert_eq!(vision.hidden_size, 1_152);
    assert_eq!(vision.intermediate_size, 4_304);
    assert_eq!(vision.num_heads, 16);
    assert_eq!(vision.head_dim, 72);
    assert_eq!(vision.patch_size, 16);
    assert_eq!(vision.temporal_patch_size, 2);
    assert_eq!(vision.merge_size, 2);
    assert_eq!(vision.num_position_embeddings, 2_304);
    assert_eq!(vision.position_side, 48);
    assert_eq!(vision.out_hidden_size, 2_560);
    assert_eq!(vision.in_channels, 3);
    assert_eq!(vision.min_pixels, 64 * 32 * 32);
    assert_eq!(vision.max_pixels, 1280 * 32 * 32);
    assert!(vision.gelu_tanh);
    assert!(vision.merge_grouped_patches);
    assert!(vision.dst_channel_first_patches);
}

#[test]
fn qwen38_flat_text_config_and_causal_lm_architecture_parse() {
    let mut value = qwen38_value();
    let mut text = value
        .as_object_mut()
        .expect("config object")
        .remove("text_config")
        .expect("text_config");
    text["model_type"] = json!("qwen4_exp_text");
    text["architectures"] = json!(["Qwen4ExpForCausalLM"]);
    let cfg = Qwen4TextConfig::from_json_str(&text.to_string()).expect("flat Qwen3.8 config");
    assert!(!cfg.nested);
    assert_eq!(cfg.tensor_prefix(), "model.");
    assert_eq!(cfg.hidden_size, 2560);
    assert_eq!(cfg.num_hidden_layers, 48);
    assert_eq!(cfg.linear_num_value_heads, 48);
    assert_eq!(cfg.ngram_heads(), 16);
    assert_eq!(cfg.ple_layer_ids, vec![2]);
    assert_eq!(cfg.eos_token_id, 248_044);
}

#[test]
fn from_json_str_still_requires_eos_without_metadata_lookup() {
    let mut config = qwen38_value();
    config["text_config"]
        .as_object_mut()
        .expect("nested text_config")
        .remove("eos_token_id");
    let error = Qwen4TextConfig::from_json_str(&config.to_string())
        .expect_err("missing eos must require metadata or explicit value");
    assert!(matches!(error, ModelError::Config(_)), "{error:?}");
    assert!(error.to_string().contains("eos_token_id is required"));
}

#[test]
fn from_dir_prefers_generation_config_eos_list_first_value() {
    let dir = TestModelDir::empty();
    write_qwen38_config(&dir, None);
    dir.write_json(
        "generation_config.json",
        &json!({
            "bos_token_id": 248_044,
            "eos_token_id": [248_046, 248_044],
            "pad_token_id": 248_044,
            "temperature": 1.0,
            "top_k": 20,
            "top_p": 0.95
        }),
    );
    dir.write_json(
        "tokenizer_config.json",
        &json!({
            "eos_token": "<|endoftext|>",
            "added_tokens_decoder": {
                "248044": {"content": "<|endoftext|>"}
            }
        }),
    );
    let cfg = Qwen4TextConfig::from_dir(dir.path()).expect("generation config fallback");
    assert_eq!(cfg.eos_token_id, 248_046);
    assert_eq!(cfg.hidden_size, 2560);

    dir.write_json("generation_config.json", &json!({"eos_token_id": 248_045}));
    let cfg = Qwen4TextConfig::from_dir(dir.path()).expect("generation scalar fallback");
    assert_eq!(cfg.eos_token_id, 248_045);
}

#[test]
fn from_dir_prefers_explicit_config_eos_over_generation_metadata() {
    let dir = TestModelDir::empty();
    write_qwen38_config(&dir, Some(json!([248_045, 248_046])));
    dir.write_json(
        "generation_config.json",
        &json!({"eos_token_id": [248_046, 248_044]}),
    );
    let cfg = Qwen4TextConfig::from_dir(dir.path()).expect("explicit config eos");
    assert_eq!(cfg.eos_token_id, 248_045);
}

#[test]
fn from_dir_maps_tokenizer_config_eos_token_when_generation_metadata_missing() {
    let dir = TestModelDir::empty();
    write_qwen38_config(&dir, None);
    dir.write_json(
        "tokenizer_config.json",
        &json!({
            "eos_token": IM_END_TOKEN,
            "added_tokens_decoder": {
                "248044": {"content": "<|endoftext|>", "special": true},
                "248046": {"content": IM_END_TOKEN, "special": true}
            }
        }),
    );
    let cfg = Qwen4TextConfig::from_dir(dir.path()).expect("tokenizer config fallback");
    assert_eq!(cfg.eos_token_id, 248_046);

    dir.write_json(
        "tokenizer_config.json",
        &json!({
            "eos_token": {"content": IM_END_TOKEN},
            "added_tokens_decoder": {
                "248046": {"content": IM_END_TOKEN, "special": true}
            }
        }),
    );
    let cfg = Qwen4TextConfig::from_dir(dir.path()).expect("object eos token fallback");
    assert_eq!(cfg.eos_token_id, 248_046);

    dir.write_json(
        "generation_config.json",
        &json!({"temperature": 1.0, "eos_token_id": null}),
    );
    let cfg = Qwen4TextConfig::from_dir(dir.path()).expect("null generation eos fallback");
    assert_eq!(cfg.eos_token_id, 248_046);

    // Flat configs use the same directory metadata fallback.
    let flat_dir = TestModelDir::empty();
    let mut flat = qwen38_value()
        .as_object_mut()
        .expect("config object")
        .remove("text_config")
        .expect("text_config");
    flat["model_type"] = json!("qwen4_exp_text");
    flat.as_object_mut()
        .expect("flat object")
        .remove("eos_token_id");
    flat_dir.write_json("config.json", &flat);
    flat_dir.write_json(
        "tokenizer_config.json",
        &json!({
            "eos_token": IM_END_TOKEN,
            "added_tokens_decoder": {
                "248046": {"content": IM_END_TOKEN}
            }
        }),
    );
    let cfg = Qwen4TextConfig::from_dir(flat_dir.path()).expect("flat fallback");
    assert_eq!(cfg.eos_token_id, 248_046);
}

#[test]
fn from_dir_rejects_missing_invalid_and_ambiguous_eos_metadata() {
    let missing = TestModelDir::empty();
    write_qwen38_config(&missing, None);
    let error = Qwen4TextConfig::from_dir(missing.path()).expect_err("missing metadata");
    assert!(matches!(error, ModelError::Config(_)), "{error:?}");
    assert!(error.to_string().contains("eos_token_id is required"));

    let invalid_generation = [
        (json!({"eos_token_id": []}), "must not be empty"),
        (json!({"eos_token_id": ["248046"]}), "must be an integer"),
        (json!({"eos_token_id": [-1]}), "outside the u32 token range"),
        (
            json!({"eos_token_id": 4_294_967_296u64}),
            "outside the u32 token range",
        ),
        (json!([]), "must be a JSON object"),
    ];
    for (generation, fragment) in invalid_generation {
        let dir = TestModelDir::empty();
        write_qwen38_config(&dir, None);
        dir.write_json("generation_config.json", &generation);
        let error = Qwen4TextConfig::from_dir(dir.path())
            .expect_err("invalid generation metadata must fail");
        assert!(matches!(error, ModelError::Config(_)), "{error:?}");
        assert!(
            error.to_string().contains(fragment),
            "message {:?} missing {fragment:?}",
            error.to_string()
        );
    }

    let malformed_generation = TestModelDir::empty();
    write_qwen38_config(&malformed_generation, None);
    malformed_generation.write_raw("generation_config.json", "{not json");
    let error = Qwen4TextConfig::from_dir(malformed_generation.path())
        .expect_err("malformed generation metadata");
    assert!(error.to_string().contains("invalid generation_config.json"));

    let missing_mapping = TestModelDir::empty();
    write_qwen38_config(&missing_mapping, None);
    missing_mapping.write_json(
        "tokenizer_config.json",
        &json!({
            "eos_token": IM_END_TOKEN,
            "added_tokens_decoder": {
                "248044": {"content": "<|endoftext|>"}
            }
        }),
    );
    let error = Qwen4TextConfig::from_dir(missing_mapping.path())
        .expect_err("unmapped eos token must fail");
    assert!(error.to_string().contains("could not be resolved"));

    let ambiguous_mapping = TestModelDir::empty();
    write_qwen38_config(&ambiguous_mapping, None);
    ambiguous_mapping.write_json(
        "tokenizer_config.json",
        &json!({
            "eos_token": IM_END_TOKEN,
            "added_tokens_decoder": {
                "248045": {"content": IM_END_TOKEN},
                "248046": {"content": IM_END_TOKEN}
            }
        }),
    );
    let error = Qwen4TextConfig::from_dir(ambiguous_mapping.path())
        .expect_err("duplicate token mapping must fail");
    assert!(error.to_string().contains("ambiguous"));

    let conflicting_mapping = TestModelDir::empty();
    write_qwen38_config(&conflicting_mapping, None);
    conflicting_mapping.write_json(
        "tokenizer_config.json",
        &json!({
            "eos_token": IM_END_TOKEN,
            "eos_token_id": 248044,
            "added_tokens_decoder": {
                "248046": {"content": IM_END_TOKEN}
            }
        }),
    );
    let error = Qwen4TextConfig::from_dir(conflicting_mapping.path())
        .expect_err("conflicting tokenizer eos metadata must fail");
    assert!(error.to_string().contains("ambiguous"));

    let malformed_tokenizer = TestModelDir::empty();
    write_qwen38_config(&malformed_tokenizer, None);
    malformed_tokenizer.write_raw("tokenizer_config.json", "{not json");
    let error = Qwen4TextConfig::from_dir(malformed_tokenizer.path())
        .expect_err("malformed tokenizer metadata");
    assert!(error.to_string().contains("invalid tokenizer_config.json"));

    let bad_token_type = TestModelDir::empty();
    write_qwen38_config(&bad_token_type, None);
    bad_token_type.write_json("tokenizer_config.json", &json!({"eos_token": 7}));
    let error =
        Qwen4TextConfig::from_dir(bad_token_type.path()).expect_err("invalid tokenizer eos type");
    assert!(error.to_string().contains("eos_token must be"));
}

#[test]
fn qwen38_protocol_info_defaults_stops_and_external_template_chat_render() {
    let dir = qwen38_protocol_dir();
    let protocol = Qwen4Protocol::new(dir.path()).expect("load Qwen3.8 protocol");
    let info = protocol.info().expect("info");
    assert_eq!(info.model_family, "qwen4_exp");
    assert_eq!(info.architecture, "Qwen4ExpForConditionalGeneration");
    assert_eq!(info.vocab_size, 248_320);
    assert_eq!(info.context_length, 262_144);
    assert_eq!(
        info.defaults,
        GenerationDefaultsDto {
            temperature: Some(1.0),
            top_p: Some(0.95),
            top_k: Some(20),
            min_p: None,
        }
    );
    assert_eq!(info.stop_token_ids, vec![TEST_IM_END_ID, TEST_ENDOFTEXT_ID]);
    assert!(info.stop_strings.is_empty());
    assert_eq!(protocol.generation_defaults().temperature, Some(1.0));
    assert_eq!(protocol.tokenizer().eos_token_ids(), vec![2, 3]);

    let template = Qwen4Template::load(dir.path()).expect("load external Qwen3.8 template");
    let simple = vec![message("user", "Hi", None)];
    let default_prompt = template
        .render(&simple, None, None)
        .expect("render default Qwen3.8 prompt");
    assert!(
        default_prompt
            .prompt
            .starts_with("<|im_start|>system\nReasoning effort is set to xhigh.")
    );
    assert!(
        default_prompt
            .prompt
            .ends_with("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n")
    );
    assert!(default_prompt.open_thinking);
    assert!(default_prompt.segments.is_none());

    let closed_kwargs = json!({"enable_thinking": false});
    let closed_prompt = template
        .render(&simple, None, closed_kwargs.as_object())
        .expect("render closed Qwen3.8 prompt");
    assert!(!closed_prompt.open_thinking);
    assert!(
        closed_prompt
            .prompt
            .ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    );
    assert!(!closed_prompt.prompt.contains("Reasoning effort is set to"));

    let history = vec![
        message("user", "q1", None),
        message("assistant", "a1", Some("r1")),
        message("user", "q2", None),
    ];
    let preserve_kwargs = json!({"enable_thinking": true});
    let preserved = template
        .render(&history, None, preserve_kwargs.as_object())
        .expect("render preserved thinking");
    assert!(preserved.prompt.contains("<think>\nr1\n</think>\n\na1"));
    let prune_kwargs = json!({"enable_thinking": true, "preserve_thinking": false});
    let pruned = template
        .render(&history, None, prune_kwargs.as_object())
        .expect("render pruned thinking");
    assert!(!pruned.prompt.contains("r1"));
    assert!(
        pruned
            .prompt
            .contains("<|im_start|>assistant\na1<|im_end|>\n")
    );

    let closed_request = json!({
        "messages": [{"role": "user", "content": "hello"}],
        "chat_template_kwargs": {
            "enable_thinking": false,
            "preserve_thinking": false
        }
    });
    let rendered = protocol
        .chat_render(closed_request.as_object().expect("request object"))
        .expect("protocol chat render closed");
    let expected_prompt =
        "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    assert_eq!(
        rendered.tokens,
        protocol
            .tokenize(expected_prompt, false)
            .expect("tokenize expected closed prompt")
    );
    assert!(!rendered.open_thinking);
    assert!(rendered.thinking_budget_max.is_none());
    assert_eq!(rendered.stop_token_ids, vec![TEST_IM_END_ID]);
    assert!(rendered.stop_strings.is_empty());

    let open_request = json!({
        "messages": [{"role": "user", "content": "hello"}],
        "chat_template_kwargs": {"enable_thinking": true}
    });
    let rendered = protocol
        .chat_render(open_request.as_object().expect("request object"))
        .expect("protocol chat render open");
    let expected_prompt = concat!(
        "<|im_start|>system\n",
        "Reasoning effort is set to xhigh. Please think carefully through the task, ",
        "validate key assumptions, consider plausible alternatives, and prioritize ",
        "correctness, consistency, and clarity in the final answer.<|im_end|>\n",
        "<|im_start|>user\nhello<|im_end|>\n",
        "<|im_start|>assistant\n<think>\n"
    );
    assert_eq!(
        rendered.tokens,
        protocol
            .tokenize(expected_prompt, false)
            .expect("tokenize expected open prompt")
    );
    assert!(rendered.open_thinking);
    assert_eq!(rendered.stop_token_ids, vec![TEST_IM_END_ID]);
}
