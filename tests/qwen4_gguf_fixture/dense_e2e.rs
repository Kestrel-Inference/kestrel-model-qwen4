// SPDX-License-Identifier: Apache-2.0

//! Native dense-weight GGUF validation: synthetic fixture/planner checks
//! (non-ignored) and mini-model logits vs decoded-direct reference (ignored).

use kestrel_model_qwen4::Qwen4LoadConfig;
use std::fs;
use std::path::Path;

use kestrel_backend::{Context, Plugin, Stream};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_model_qwen4::qwen4::{estimate_qwen4_weight_breakdown, estimate_qwen4_weight_bytes};
use kestrel_model_qwen4::{Qwen4LoadOptions, Qwen4Model, Qwen4TextConfig, Qwen4WeightQuant};
use kestrel_weights::{GgufQuantType, WeightReader};

use super::{
    BLOCK_SIZE, MAX_CONTEXT, NUM_KV_BLOCKS, STATE_SLOTS, TempDir, argmax_row, json_u32_list,
    max_abs_diff, prefill, read_json, require_plugin_path, resolve_model_dir,
};
use crate::qwen4_gguf_fixture::{
    FixtureDenseQuant, FixtureLayout, FixtureQuant, write_qwen4_gguf_with_dense_quant,
    write_qwen4_gguf_with_dense_reference,
};

const NATIVE_DENSE_LOGIT_TOLERANCE: f64 = 5e-3;
const NATIVE_DENSE_RAW_DIFF_TOLERANCE: f32 = 1e-5;

const SYNTHETIC_CONFIG_JSON: &str = r#"{
  "model_type": "qwen4_moe_text",
  "architectures": ["Qwen4MoeForCausalLM"],
  "vocab_size": 64,
  "hidden_size": 256,
  "num_hidden_layers": 4,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 64,
  "max_position_embeddings": 128,
  "num_experts": 4,
  "num_experts_per_tok": 1,
  "moe_intermediate_size": 256,
  "shared_expert_intermediate_size": 256,
  "hc_count": 2,
  "hc_lowrank": 256,
  "linear_conv_kernel_dim": 4,
  "linear_key_head_dim": 64,
  "linear_value_head_dim": 64,
  "linear_num_key_heads": 2,
  "linear_num_value_heads": 4,
  "indexer_n_heads": 2,
  "indexer_kv_heads": 1,
  "indexer_head_dim": 64,
  "indexer_budget": 8,
  "indexer_compress_ratio": 4,
  "layer_types": [
    "linear_attention",
    "indexed_attention",
    "linear_attention",
    "indexed_attention"
  ],
  "ple_layer_ids": [1],
  "ple_embed_dim": 256,
  "ple_conv_kernel_size": 4,
  "ngram_size": 2,
  "heads_per_ngram": 1,
  "ngram_vocab_size_base": 8,
  "make_ngram_vocab_size_divisible_by": 4,
  "split_ngram_parts": 1,
  "tie_word_embeddings": true,
  "eos_token_id": 2,
  "rms_norm_eps": 1e-6,
  "hidden_act": "silu",
  "output_gate_type": "sigmoid"
}"#;

fn write_synthetic_safetensors(model_dir: &Path, config: &Qwen4TextConfig) {
    use kestrel_model_qwen4::qwen4::expected_tensors;

    let mut header = serde_json::Map::new();
    let mut offset = 0_u64;
    for spec in expected_tensors(config) {
        let len = spec.shape.iter().product::<u64>() * 2;
        header.insert(
            spec.name,
            serde_json::json!({
                "dtype": "F16",
                "shape": spec.shape,
                "data_offsets": [offset, offset + len],
            }),
        );
        offset += len;
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))
        .expect("serialize safetensors header");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&header_bytes);
    bytes.resize(bytes.len() + offset as usize, 0);
    fs::write(model_dir.join("model.safetensors"), bytes).expect("write synthetic safetensors");
}

fn write_synthetic_model(model_dir: &Path) -> Qwen4TextConfig {
    fs::create_dir_all(model_dir).expect("create synthetic model dir");
    fs::write(model_dir.join("config.json"), SYNTHETIC_CONFIG_JSON)
        .expect("write synthetic config");
    let config =
        Qwen4TextConfig::from_json_str(SYNTHETIC_CONFIG_JSON).expect("parse synthetic config");
    write_synthetic_safetensors(model_dir, &config);
    config
}

fn assert_ggml_type(reader: &WeightReader, name: &str, expected: Option<GgufQuantType>) {
    let info = reader.storage_info(name).unwrap_or_else(|error| {
        panic!("storage info for {name}: {error}");
    });
    let actual = info
        .ggml_quant_type
        .map(GgufQuantType::from_ggml_type)
        .unwrap_or(None);
    assert_eq!(actual, expected, "GGUF storage type for {name}");
}

fn q8_native_bytes(rows: u64, cols: u64) -> u64 {
    rows * (cols / 32) * 34
}

fn write_pair_fixture(
    tag: &str,
    layout: FixtureLayout,
    dense: FixtureDenseQuant,
) -> (TempDir, TempDir, Qwen4TextConfig) {
    let source = TempDir::new(&format!("{tag}-source"));
    let config = write_synthetic_model(&source.path);
    let quant = TempDir::new(&format!("{tag}-quant"));
    fs::copy(
        source.path.join("config.json"),
        quant.path.join("config.json"),
    )
    .expect("copy config");
    write_qwen4_gguf_with_dense_quant(
        &source.path,
        &quant.path.join("model.gguf"),
        layout,
        FixtureQuant::Dense,
        dense,
    )
    .expect("write quantized dense fixture");
    let reference = TempDir::new(&format!("{tag}-reference"));
    fs::copy(
        source.path.join("config.json"),
        reference.path.join("config.json"),
    )
    .expect("copy config");
    write_qwen4_gguf_with_dense_reference(
        &source.path,
        &reference.path.join("model.gguf"),
        layout,
        FixtureQuant::Dense,
        dense,
    )
    .expect("write dense reference fixture");
    // Both GGUF outputs are written before `source` is dropped.
    (quant, reference, config)
}

#[test]
fn synthetic_native_dense_fixture_encodes_types_and_plans_raw_bytes() {
    for (layout, tag) in [
        (FixtureLayout::Merged, "native-dense-fixture-merged"),
        (FixtureLayout::Separate, "native-dense-fixture-separate"),
    ] {
        let (quant_dir, reference_dir, config) =
            write_pair_fixture(tag, layout, FixtureDenseQuant::Mixed);
        let quant_reader =
            WeightReader::open(&quant_dir.path.join("model.gguf")).expect("open quant fixture");
        let reference_reader =
            WeightReader::open(&reference_dir.path.join("model.gguf")).expect("open ref fixture");
        assert!(quant_reader.is_gguf());
        assert!(reference_reader.is_gguf());
        assert_ggml_type(
            &quant_reader,
            "token_embd.weight",
            Some(GgufQuantType::Q8_0),
        );
        match layout {
            FixtureLayout::Merged => {
                assert_ggml_type(
                    &quant_reader,
                    "blk.0.hc_attn_down_inject.weight",
                    Some(GgufQuantType::Q4_K),
                );
                assert_ggml_type(
                    &quant_reader,
                    "blk.0.attn_qkv_gate.weight",
                    Some(GgufQuantType::Q4_0),
                );
            }
            FixtureLayout::Separate => {
                assert_ggml_type(
                    &quant_reader,
                    "blk.0.hc_attn_down.weight",
                    Some(GgufQuantType::Q4_K),
                );
                assert_ggml_type(
                    &quant_reader,
                    "blk.0.hc_attn_inject.weight",
                    Some(GgufQuantType::Q4_K),
                );
                assert_ggml_type(
                    &quant_reader,
                    "blk.0.attn_qkv.weight",
                    Some(GgufQuantType::Q4_0),
                );
                assert_ggml_type(
                    &quant_reader,
                    "blk.0.attn_gate.weight",
                    Some(GgufQuantType::Q4_0),
                );
            }
        }
        assert_ggml_type(
            &quant_reader,
            "blk.0.ssm_out.weight",
            Some(GgufQuantType::Q6_K),
        );
        assert_ggml_type(
            &quant_reader,
            "blk.0.ffn_gate_shexp.weight",
            Some(GgufQuantType::Q8_0),
        );
        assert_ggml_type(
            &quant_reader,
            "blk.0.ffn_up_shexp.weight",
            Some(GgufQuantType::Q4_0),
        );
        assert_ggml_type(
            &quant_reader,
            "blk.0.ffn_gate_inp.weight",
            Some(GgufQuantType::Q4_0),
        );
        assert_ggml_type(
            &quant_reader,
            "blk.0.ffn_gate_inp_shexp.weight",
            Some(GgufQuantType::Q8_0),
        );
        assert_ggml_type(
            &quant_reader,
            "blk.3.indexer.q_proj.weight",
            Some(GgufQuantType::Q8_0),
        );
        assert_ggml_type(
            &quant_reader,
            "blk.0.ple_key.weight",
            Some(GgufQuantType::Q8_0),
        );
        assert_ggml_type(
            &quant_reader,
            "blk.0.ple_value.weight",
            Some(GgufQuantType::Q8_0),
        );
        assert_ggml_type(&quant_reader, "blk.0.ssm_conv1d.weight", None);
        assert_ggml_type(&quant_reader, "blk.0.hc_attn_norm.weight", None);
        assert_eq!(
            quant_reader
                .read_stored("token_embd.weight")
                .expect("stored token embd")
                .len() as u64,
            q8_native_bytes(64, 256)
        );
        assert_ggml_type(&reference_reader, "token_embd.weight", None);
        assert_eq!(
            reference_reader
                .storage_info("token_embd.weight")
                .expect("ref info")
                .stored_len,
            64 * 256 * 4
        );
        let sample_names: &[&str] = match layout {
            FixtureLayout::Merged => &[
                "token_embd.weight",
                "blk.0.attn_qkv_gate.weight",
                "blk.0.hc_attn_down_inject.weight",
                "blk.0.ssm_out.weight",
                "blk.0.ffn_up_shexp.weight",
                "blk.3.attn_q.weight",
                "blk.0.ple_key.weight",
            ],
            FixtureLayout::Separate => &[
                "token_embd.weight",
                "blk.0.attn_qkv.weight",
                "blk.0.hc_attn_down.weight",
                "blk.0.hc_attn_inject.weight",
                "blk.0.ssm_out.weight",
                "blk.0.ffn_up_shexp.weight",
                "blk.3.attn_q.weight",
                "blk.0.ple_key.weight",
            ],
        };
        for name in sample_names {
            let quant_values = quant_reader.read_f32(name).expect("quant values");
            let reference_values = reference_reader.read_f32(name).expect("reference values");
            assert_eq!(quant_values.len(), reference_values.len(), "{name} length");
            let max_diff = quant_values
                .iter()
                .zip(&reference_values)
                .map(|(&left, &right)| (left - right).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff <= NATIVE_DENSE_RAW_DIFF_TOLERANCE,
                "{name} decoded value diff {max_diff} exceeds tolerance"
            );
        }
        for dense_mode in [Qwen4WeightQuant::Dense, Qwen4WeightQuant::W8PerChannel] {
            let options = Qwen4LoadOptions {
                dense: dense_mode,
                experts: Qwen4WeightQuant::Dense,
            };
            let quant_estimate = estimate_qwen4_weight_bytes(
                &config,
                &quant_reader,
                options,
                KESTREL_DTYPE_F32,
                MAX_CONTEXT,
            )
            .expect("planner accepts native dense fixture");
            let reference_estimate = estimate_qwen4_weight_bytes(
                &config,
                &reference_reader,
                options,
                KESTREL_DTYPE_F32,
                MAX_CONTEXT,
            )
            .expect("planner reference estimate");
            assert!(
                quant_estimate < reference_estimate,
                "{tag} {dense_mode:?} native estimate {quant_estimate} must beat reference {reference_estimate}"
            );
            let breakdown = estimate_qwen4_weight_breakdown(
                &config,
                &quant_reader,
                options,
                KESTREL_DTYPE_F32,
                MAX_CONTEXT,
            )
            .expect("planner native breakdown");
            assert_eq!(
                breakdown.dense_weight_bytes + breakdown.expert_weight_bytes,
                quant_estimate
            );
        }
    }
}

fn load_with_options(
    ctx: &Context,
    stream: &Stream,
    config: Qwen4TextConfig,
    dir: &Path,
    options: Qwen4LoadOptions,
) -> Qwen4Model {
    let reader = WeightReader::open(dir).expect("open fixture directory");
    Qwen4Model::load(
        ctx,
        stream,
        config,
        &reader,
        Qwen4LoadConfig {
            compute_dtype: KESTREL_DTYPE_F32,
            max_context: MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: NUM_KV_BLOCKS,
            active_state_slots: STATE_SLOTS,
            prefix_state_slots: 0,
            options,
            offload: None,
            kv_tier: None,
        },
    )
    .expect("load Qwen4 model")
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and mini-qwen4-moe-160m checkpoint"]
fn qwen4_mini_gguf_native_dense_matches_dequantized_reference() {
    let plugin_path = require_plugin_path();
    let model_dir = resolve_model_dir();
    let config =
        Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("parse mini config");
    let reference = read_json(&model_dir.join("reference.json"));
    let raw_prompt = json_u32_list(&reference["prompts"]["raw_tokens"]["input_ids"]);
    let plugin = Plugin::load(&plugin_path).expect("load backend plugin");
    let ctx = plugin.open_context(0).expect("open backend context");
    let stream = ctx.create_stream().expect("create stream");
    let cases = [
        (
            FixtureLayout::Merged,
            FixtureDenseQuant::Q8_0,
            "native-dense-q8",
        ),
        (
            FixtureLayout::Merged,
            FixtureDenseQuant::Mixed,
            "native-dense-mixed",
        ),
        (
            FixtureLayout::Separate,
            FixtureDenseQuant::Mixed,
            "native-dense-separate-mixed",
        ),
    ];
    for (layout, dense, tag) in cases {
        let quant = TempDir::new(&format!("{tag}-quant"));
        fs::copy(
            model_dir.join("config.json"),
            quant.path.join("config.json"),
        )
        .expect("copy config");
        let stats = write_qwen4_gguf_with_dense_quant(
            &model_dir,
            &quant.path.join("model.gguf"),
            layout,
            FixtureQuant::Dense,
            dense,
        )
        .expect("write quantized dense GGUF");
        assert!(stats.tensor_count > 0 && stats.payload_bytes > 0);
        let reference_dir = TempDir::new(&format!("{tag}-reference"));
        fs::copy(
            model_dir.join("config.json"),
            reference_dir.path.join("config.json"),
        )
        .expect("copy config");
        write_qwen4_gguf_with_dense_reference(
            &model_dir,
            &reference_dir.path.join("model.gguf"),
            layout,
            FixtureQuant::Dense,
            dense,
        )
        .expect("write dense reference GGUF");
        let quant_reader =
            WeightReader::open(&quant.path.join("model.gguf")).expect("open quant reader");
        let reference_reader = WeightReader::open(&reference_dir.path.join("model.gguf"))
            .expect("open reference reader");
        assert_ggml_type(
            &quant_reader,
            "token_embd.weight",
            Some(GgufQuantType::Q8_0),
        );
        if dense == FixtureDenseQuant::Mixed {
            assert_ggml_type(
                &quant_reader,
                "blk.0.ffn_up_shexp.weight",
                Some(GgufQuantType::Q4_0),
            );
            assert_ggml_type(
                &quant_reader,
                "blk.0.ssm_out.weight",
                Some(GgufQuantType::Q6_K),
            );
            match layout {
                FixtureLayout::Merged => assert_ggml_type(
                    &quant_reader,
                    "blk.0.hc_attn_down_inject.weight",
                    Some(GgufQuantType::Q4_K),
                ),
                FixtureLayout::Separate => assert_ggml_type(
                    &quant_reader,
                    "blk.0.hc_attn_down.weight",
                    Some(GgufQuantType::Q4_K),
                ),
            }
        }
        let options = Qwen4LoadOptions {
            dense: Qwen4WeightQuant::Dense,
            experts: Qwen4WeightQuant::Dense,
        };
        let quant_estimate = estimate_qwen4_weight_bytes(
            &config,
            &quant_reader,
            options,
            KESTREL_DTYPE_F32,
            MAX_CONTEXT,
        )
        .expect("planner accepts native dense GGUF");
        let reference_estimate = estimate_qwen4_weight_bytes(
            &config,
            &reference_reader,
            options,
            KESTREL_DTYPE_F32,
            MAX_CONTEXT,
        )
        .expect("planner reference");
        assert!(
            quant_estimate < reference_estimate,
            "{tag} native estimate {quant_estimate} must be below reference {reference_estimate}"
        );
        let mut quant_model =
            load_with_options(&ctx, &stream, config.clone(), &quant.path, options);
        let mut reference_model =
            load_with_options(&ctx, &stream, config.clone(), &reference_dir.path, options);
        let quant_logits = prefill(&ctx, &stream, &mut quant_model, &raw_prompt);
        let reference_logits = prefill(&ctx, &stream, &mut reference_model, &raw_prompt);
        let diff = max_abs_diff(
            &quant_logits,
            &reference_logits,
            &format!("{tag} hybrid logits"),
        );
        assert!(
            diff <= NATIVE_DENSE_LOGIT_TOLERANCE,
            "{tag} native dense diff {diff:.9e} exceeds {NATIVE_DENSE_LOGIT_TOLERANCE}"
        );
        let quant_argmax =
            argmax_row(&quant_logits[3 * super::VOCAB_SIZE..4 * super::VOCAB_SIZE]).0;
        let reference_argmax =
            argmax_row(&reference_logits[3 * super::VOCAB_SIZE..4 * super::VOCAB_SIZE]).0;
        assert_eq!(quant_argmax, reference_argmax, "{tag} argmax");
        drop(quant_model);
        drop(reference_model);
        if tag == "native-dense-mixed" {
            let w8 = Qwen4LoadOptions {
                dense: Qwen4WeightQuant::W8PerChannel,
                experts: Qwen4WeightQuant::Dense,
            };
            estimate_qwen4_weight_bytes(&config, &quant_reader, w8, KESTREL_DTYPE_F32, MAX_CONTEXT)
                .expect("planner accepts native dense with W8 canonical fallbacks");
            let mut quant_w8 = load_with_options(&ctx, &stream, config.clone(), &quant.path, w8);
            let quant_w8_logits = prefill(&ctx, &stream, &mut quant_w8, &raw_prompt);
            assert_eq!(quant_w8_logits.len(), quant_logits.len());
            assert!(
                quant_w8_logits.iter().all(|value| value.is_finite()),
                "{tag} W8 native dense logits must be finite"
            );
        }
    }
}
