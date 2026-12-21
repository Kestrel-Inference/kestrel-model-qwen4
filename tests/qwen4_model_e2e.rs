// SPDX-License-Identifier: Apache-2.0

//! Golden end-to-end validation of the Qwen4-MoE text host model against the
//! downloaded mini checkpoint and precomputed reference outputs.

use kestrel_model_qwen4::Qwen4LoadConfig;
use std::path::{Path, PathBuf};

use kestrel_backend::{Context, Plugin, Stream};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_model_qwen4::{Qwen4ForwardInput, Qwen4ForwardOutput, Qwen4Model, Qwen4TextConfig};
use kestrel_weights::{WeightReader, decode_to_f32, dtype_size_bytes};
use serde_json::Value;

const MAX_CONTEXT: usize = 128;
const BLOCK_SIZE: usize = 16;
const NUM_KV_BLOCKS: usize = 32;
const STATE_SLOTS: usize = 1;
const MAX_BLOCKS_PER_SEQ: usize = 4;
const BLOCK_TABLE: [i32; 4] = [0, 1, 2, 3];
const RAW_GREEDY_DECODE_STEPS: usize = 10;
const VOCAB_SIZE: usize = 6400;
const LOGIT_TOLERANCE: f64 = 1e-2;

fn resolve_plugin_path() -> PathBuf {
    if let Some(path) = std::env::var_os("KESTREL_REF_PLUGIN_PATH") {
        return PathBuf::from(path);
    }
    let debug_dir = match std::env::var_os("CARGO_TARGET_DIR") {
        Some(target_dir) => PathBuf::from(target_dir).join("debug"),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("target")
            .join("debug"),
    };
    let library = if cfg!(target_os = "windows") {
        "kestrel_backend_cpu.dll"
    } else if cfg!(target_os = "macos") {
        "libkestrel_backend_cpu.dylib"
    } else {
        "libkestrel_backend_cpu.so"
    };
    debug_dir.join(library)
}

fn require_plugin_path() -> PathBuf {
    let plugin_path = resolve_plugin_path();
    assert!(
        plugin_path.is_file(),
        "built kestrel-backend-cpu cdylib not found at {}; build it with `cargo build --manifest-path crates/Cargo.toml -p kestrel-backend-cpu`",
        plugin_path.display()
    );
    plugin_path
}

fn resolve_model_dir() -> PathBuf {
    std::env::var_os("KESTREL_TEST_MODEL_DIR")
        .map(PathBuf::from)
        .expect("set KESTREL_TEST_MODEL_DIR to the mini-qwen4-moe-160m model directory")
}

fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("parse {}: {error}", path.display()))
}

fn json_u32_list(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .expect("JSON array")
        .iter()
        .map(|item| {
            let number = item.as_u64().expect("JSON integer");
            u32::try_from(number).expect("u32 token id")
        })
        .collect()
}

fn json_f32_list(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .expect("JSON array")
        .iter()
        .map(|item| item.as_f64().expect("JSON number") as f32)
        .collect()
}

fn json_logits_flat(document: &Value) -> Vec<f32> {
    let rows = document["logits"].as_array().expect("logits array");
    let mut flat = Vec::new();
    for row in rows {
        flat.extend(json_f32_list(row));
    }
    flat
}

fn read_logits(ctx: &Context, stream: &Stream, output: &Qwen4ForwardOutput) -> Vec<f32> {
    let elem_size = dtype_size_bytes(output.logits_dtype).expect("dtype element size");
    let count = output
        .rows
        .checked_mul(output.vocab_size)
        .expect("logits element count");
    let bytes_len = count.checked_mul(elem_size).expect("logits byte count");
    let mut bytes = vec![0_u8; bytes_len];
    ctx.copy_d2h(stream, &output.logits, 0, &mut bytes)
        .expect("copy logits device to host");
    decode_to_f32(&bytes, output.logits_dtype).expect("decode logits")
}

fn argmax_row(row: &[f32]) -> (usize, f32) {
    let mut best_index = 0_usize;
    let mut best_value = row[0];
    for (index, &value) in row.iter().enumerate().skip(1) {
        if value > best_value {
            best_index = index;
            best_value = value;
        }
    }
    (best_index, best_value)
}

fn top5_row(row: &[f32]) -> Vec<(usize, f32)> {
    let mut pairs: Vec<(usize, f32)> = row.iter().enumerate().map(|(i, &v)| (i, v)).collect();
    pairs.sort_by(|left, right| {
        right
            .1
            .partial_cmp(&left.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.0.cmp(&right.0))
    });
    pairs.truncate(5);
    pairs
}

fn max_abs_diff(actual: &[f32], expected: &[f32], label: &str) -> f64 {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label} length mismatch: {} vs {}",
        actual.len(),
        expected.len()
    );
    let mut maximum = 0.0_f64;
    let mut worst_index = 0_usize;
    for (index, (&got, &want)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (f64::from(got) - f64::from(want)).abs();
        if diff > maximum {
            maximum = diff;
            worst_index = index;
        }
    }
    println!("{label}: max_abs_diff={maximum:.9e} worst_index={worst_index}");
    maximum
}

fn top5_ids(pairs: &[(usize, f32)]) -> Vec<usize> {
    pairs.iter().map(|&(index, _)| index).collect()
}

fn expected_top5_ids(reference: &Value, prompt: &str) -> Vec<usize> {
    reference["results"][prompt]["first_forward"]["last_position"]["top20"]
        .as_array()
        .expect("top20 array")
        .iter()
        .take(5)
        .map(|entry| {
            usize::try_from(entry["token_id"].as_u64().expect("top20 token_id"))
                .expect("top20 token index")
        })
        .collect()
}

fn prefill(ctx: &Context, stream: &Stream, model: &mut Qwen4Model, prompt_ids: &[u32]) -> Vec<f32> {
    let len = prompt_ids.len();
    let positions: Vec<u32> = (0..len)
        .map(|index| u32::try_from(index).expect("position"))
        .collect();
    let slot_mapping: Vec<i32> = (0..len)
        .map(|index| i32::try_from(index).expect("slot mapping"))
        .collect();
    let seq_lens = [u32::try_from(len).expect("seq len")];
    let query_lens = [u32::try_from(len).expect("query len")];
    let seq_slots = [0_u32];
    let output = model
        .forward(
            ctx,
            stream,
            &Qwen4ForwardInput {
                token_ids: prompt_ids,
                positions: &positions,
                slot_mapping: &slot_mapping,
                block_table: &BLOCK_TABLE,
                max_blocks_per_seq: MAX_BLOCKS_PER_SEQ,
                seq_lens: &seq_lens,
                query_lens: &query_lens,
                seq_slots: &seq_slots,
            },
        )
        .expect("prefill forward");
    assert_eq!(output.rows, len);
    assert_eq!(output.vocab_size, VOCAB_SIZE);
    assert_eq!(output.logits_dtype, KESTREL_DTYPE_F32);
    read_logits(ctx, stream, &output)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
fn greedy_decode(
    ctx: &Context,
    stream: &Stream,
    model: &mut Qwen4Model,
    start_position: u32,
    first_token: u32,
    decode_steps: usize,
) -> Vec<u32> {
    let mut generated = vec![first_token];
    for position in (start_position..).take(decode_steps) {
        let token = *generated.last().expect("generated token");
        let token_ids = [token];
        let positions = [position];
        let slot_mapping = [i32::try_from(position).expect("decode slot mapping")];
        let seq_lens = [position + 1];
        let query_lens = [1_u32];
        let seq_slots = [0_u32];
        let output = model
            .forward(
                ctx,
                stream,
                &Qwen4ForwardInput {
                    token_ids: &token_ids,
                    positions: &positions,
                    slot_mapping: &slot_mapping,
                    block_table: &BLOCK_TABLE,
                    max_blocks_per_seq: MAX_BLOCKS_PER_SEQ,
                    seq_lens: &seq_lens,
                    query_lens: &query_lens,
                    seq_slots: &seq_slots,
                },
            )
            .expect("decode forward");
        assert_eq!(output.rows, 1);
        assert_eq!(output.vocab_size, VOCAB_SIZE);
        let logits = read_logits(ctx, stream, &output);
        let (next_index, next_value) = argmax_row(&logits);
        let next_token = u32::try_from(next_index).expect("next token id");
        println!(
            "  decode pos={position} fed={token} -> argmax={next_token} logit={next_value:.6}"
        );
        generated.push(next_token);
    }
    generated
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and mini-qwen4-moe-160m model/checkpoint"]
fn qwen4_mini_golden_raw_chat_and_greedy() {
    let plugin_path = require_plugin_path();
    let model_dir = resolve_model_dir();
    let config =
        Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("parse mini config");
    let reader = WeightReader::open(&model_dir.join("model.safetensors"))
        .expect("open mini model.safetensors");
    let plugin = Plugin::load(&plugin_path).expect("load kestrel-backend-cpu plugin");
    let ctx = plugin.open_context(0).expect("open backend context");
    let stream = ctx.create_stream().expect("create stream");
    let mut model = Qwen4Model::load(
        &ctx,
        &stream,
        config,
        &reader,
        Qwen4LoadConfig {
            compute_dtype: KESTREL_DTYPE_F32,
            max_context: MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: NUM_KV_BLOCKS,
            active_state_slots: STATE_SLOTS,
            prefix_state_slots: 0,
            options: kestrel_model_qwen4::Qwen4LoadOptions::for_reader(&reader),
            offload: None,
            kv_tier: None,
        },
    )
    .expect("load Qwen4Model");
    assert_eq!(model.compute_dtype(), KESTREL_DTYPE_F32);
    assert_eq!(model.max_context(), MAX_CONTEXT);
    assert_eq!(model.block_size(), BLOCK_SIZE);
    assert_eq!(model.num_kv_blocks(), NUM_KV_BLOCKS);
    assert_eq!(model.state_slots(), STATE_SLOTS);

    let reference = read_json(&model_dir.join("reference.json"));
    let raw_tokens_json = read_json(&model_dir.join("logits_raw_tokens.json"));
    let raw_reference_logits = json_logits_flat(&raw_tokens_json);
    assert_eq!(raw_reference_logits.len(), 4 * VOCAB_SIZE);

    // 1. Raw-token prompt prefill and last-row logits comparison.
    let raw_prompt = json_u32_list(&reference["prompts"]["raw_tokens"]["input_ids"]);
    assert_eq!(raw_prompt, vec![1, 100, 200, 300]);
    println!("=== raw_tokens prefill (prompt={raw_prompt:?}) ===");
    let raw_logits = prefill(&ctx, &stream, &mut model, &raw_prompt);
    assert_eq!(raw_logits.len(), 4 * VOCAB_SIZE);
    for row in 0..4 {
        let start = row * VOCAB_SIZE;
        let row_diff = max_abs_diff(
            &raw_logits[start..start + VOCAB_SIZE],
            &raw_reference_logits[start..start + VOCAB_SIZE],
            &format!("raw row {row}"),
        );
        println!("raw row {row} max_abs_diff={row_diff:.9e}");
    }
    let raw_last = &raw_logits[3 * VOCAB_SIZE..4 * VOCAB_SIZE];
    let raw_expected_last = &raw_reference_logits[3 * VOCAB_SIZE..4 * VOCAB_SIZE];
    let raw_last_diff = max_abs_diff(raw_last, raw_expected_last, "raw last row");
    let (raw_argmax, raw_argmax_logit) = argmax_row(raw_last);
    let raw_top5 = top5_row(raw_last);
    println!(
        "raw last argmax={raw_argmax} logit={raw_argmax_logit:.6} top5={:?}",
        raw_top5
    );
    assert_eq!(raw_argmax, 823);
    assert_eq!(
        top5_ids(&raw_top5),
        expected_top5_ids(&reference, "raw_tokens")
    );
    assert!(
        raw_last_diff <= LOGIT_TOLERANCE,
        "raw last row max_abs_diff {raw_last_diff:.6e} exceeds {LOGIT_TOLERANCE}"
    );

    // 2. Greedy decode from the raw prompt (10 single-token decode steps).
    println!("=== raw_tokens greedy decode ===");
    let raw_greedy_reference =
        json_u32_list(&reference["results"]["raw_tokens"]["greedy_manual"]["generated_ids"]);
    let raw_greedy = greedy_decode(
        &ctx,
        &stream,
        &mut model,
        4,
        u32::try_from(raw_argmax).expect("raw argmax token"),
        RAW_GREEDY_DECODE_STEPS,
    );
    println!("raw greedy generated (11 tokens incl. extra step)={raw_greedy:?}");
    assert_eq!(
        &raw_greedy[..raw_greedy_reference.len()],
        raw_greedy_reference.as_slice()
    );
    println!("raw greedy first 10 tokens match reference exactly");

    // 3. Chat prompts (Chinese and English): fresh state each time.
    for (prompt_name, logits_file) in [
        ("chat_zh", "logits_chat_zh.json"),
        ("chat_en", "logits_chat_en.json"),
    ] {
        model
            .reset_state_slot(&ctx, &stream, 0)
            .expect("reset state slot");
        let prompt_ids = json_u32_list(&reference["prompts"][prompt_name]["input_ids"]);
        let prompt_len = prompt_ids.len();
        println!("=== {prompt_name} prefill (len={prompt_len}) ===");
        let prompt_logits = prefill(&ctx, &stream, &mut model, &prompt_ids);
        let last = &prompt_logits[(prompt_len - 1) * VOCAB_SIZE..prompt_len * VOCAB_SIZE];
        let chat_json = read_json(&model_dir.join(logits_file));
        let expected = json_f32_list(&chat_json["logits"]);
        assert_eq!(expected.len(), VOCAB_SIZE);
        let diff = max_abs_diff(last, &expected, &format!("{prompt_name} last row"));
        let (argmax, argmax_logit) = argmax_row(last);
        let top5 = top5_row(last);
        println!(
            "{prompt_name} last argmax={argmax} logit={argmax_logit:.6} top5={:?}",
            top5
        );
        let expected_argmax = usize::try_from(
            reference["results"][prompt_name]["first_forward"]["last_position"]["argmax_token_id"]
                .as_u64()
                .expect("reference argmax"),
        )
        .expect("argmax index");
        assert_eq!(argmax, expected_argmax, "{prompt_name} argmax");
        assert_eq!(
            top5_ids(&top5),
            expected_top5_ids(&reference, prompt_name),
            "{prompt_name} top5"
        );
        assert!(
            diff <= LOGIT_TOLERANCE,
            "{prompt_name} last row max_abs_diff {diff:.6e} exceeds {LOGIT_TOLERANCE}"
        );

        let expected_greedy =
            json_u32_list(&reference["results"][prompt_name]["greedy_manual"]["generated_ids"]);
        let generated = greedy_decode(
            &ctx,
            &stream,
            &mut model,
            u32::try_from(prompt_len).expect("prompt length"),
            u32::try_from(argmax).expect("chat argmax token"),
            expected_greedy.len() - 1,
        );
        println!("{prompt_name} greedy generated={generated:?}");
        assert_eq!(generated, expected_greedy, "{prompt_name} greedy tokens");
    }
    println!("qwen4 mini golden validation passed");
}

#[allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
fn forward_segment(
    ctx: &Context,
    stream: &Stream,
    model: &mut Qwen4Model,
    start_position: u32,
    token_ids: &[u32],
    seq_len: u32,
    query_len: u32,
    seq_slot: u32,
    block_table: &[i32],
    max_blocks_per_seq: usize,
) -> Vec<f32> {
    let positions: Vec<u32> = (start_position..start_position + token_ids.len() as u32).collect();
    let slot_mapping: Vec<i32> = positions
        .iter()
        .map(|&position| i32::try_from(position).expect("slot mapping"))
        .collect();
    let output = model
        .forward(
            ctx,
            stream,
            &Qwen4ForwardInput {
                token_ids,
                positions: &positions,
                slot_mapping: &slot_mapping,
                block_table,
                max_blocks_per_seq,
                seq_lens: &[seq_len],
                query_lens: &[query_len],
                seq_slots: &[seq_slot],
            },
        )
        .expect("Qwen4 segment forward");
    assert_eq!(output.rows, token_ids.len());
    read_logits(ctx, stream, &output)
}

fn load_qwen4_test_model(
    ctx: &Context,
    stream: &Stream,
    config: Qwen4TextConfig,
    reader: &WeightReader,
    max_context: usize,
    num_kv_blocks: usize,
) -> Qwen4Model {
    Qwen4Model::load(
        ctx,
        stream,
        config,
        reader,
        Qwen4LoadConfig {
            compute_dtype: KESTREL_DTYPE_F32,
            max_context,
            block_size: BLOCK_SIZE,
            num_kv_blocks,
            active_state_slots: STATE_SLOTS,
            prefix_state_slots: 0,
            options: kestrel_model_qwen4::Qwen4LoadOptions::for_reader(reader),
            offload: None,
            kv_tier: None,
        },
    )
    .expect("load Qwen4Model")
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and mini-qwen4-moe-160m model/checkpoint"]
fn qwen4_qsa_short_context_matches_dense() {
    let plugin_path = require_plugin_path();
    let model_dir = resolve_model_dir();
    let config =
        Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("parse mini config");
    let reader = WeightReader::open(&model_dir.join("model.safetensors"))
        .expect("open mini model.safetensors");
    let plugin = Plugin::load(&plugin_path).expect("load kestrel-backend-cpu plugin");
    let ctx = plugin.open_context(0).expect("open backend context");
    let stream = ctx.create_stream().expect("create stream");
    let max_blocks = 64usize;
    let block_table: Vec<i32> = (0..max_blocks as i32).collect();

    let mut dense = load_qwen4_test_model(&ctx, &stream, config.clone(), &reader, 128, 128);
    let mut qsa = load_qwen4_test_model(&ctx, &stream, config, &reader, 1024, 128);
    for prompt in [
        vec![1_u32, 100, 200, 300],
        vec![
            1, 832, 311, 234, 1968, 2, 234, 1, 1388, 570, 811, 234, 25, 234, 234, 26, 234, 234,
        ],
    ] {
        let prompt_len = u32::try_from(prompt.len()).expect("prompt length");
        let dense_logits = forward_segment(
            &ctx,
            &stream,
            &mut dense,
            0,
            &prompt,
            prompt_len,
            prompt_len,
            0,
            &block_table,
            max_blocks,
        );
        let qsa_logits = forward_segment(
            &ctx,
            &stream,
            &mut qsa,
            0,
            &prompt,
            prompt_len,
            prompt_len,
            0,
            &block_table,
            max_blocks,
        );
        let diff = max_abs_diff(&dense_logits, &qsa_logits, "dense vs qsa short prompt");
        assert!(
            diff <= 2e-3,
            "QSA short-context logits differ from dense by {diff:.6e}"
        );
    }
    println!("QSA short-context dense equivalence passed");
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and mini-qwen4-moe-160m model/checkpoint"]
fn qwen4_qsa_sparse_chunked_and_deterministic() {
    let plugin_path = require_plugin_path();
    let model_dir = resolve_model_dir();
    let mut config =
        Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("parse mini config");
    config.indexer_budget = 8;
    config.indexer_compress_ratio = 4;
    let reader = WeightReader::open(&model_dir.join("model.safetensors"))
        .expect("open mini model.safetensors");
    let plugin = Plugin::load(&plugin_path).expect("load kestrel-backend-cpu plugin");
    let ctx = plugin.open_context(0).expect("open backend context");
    let stream = ctx.create_stream().expect("create stream");
    let max_blocks = 4usize;
    let block_table = [0_i32, 1, 2, 3];
    let prompt: Vec<u32> = (0..24)
        .map(|index| u32::try_from(1 + (index * 37) % 6399).expect("token id"))
        .collect();
    let prompt_len = u32::try_from(prompt.len()).expect("prompt length");
    let mut model = load_qwen4_test_model(&ctx, &stream, config, &reader, 64, 16);

    let one_shot = forward_segment(
        &ctx,
        &stream,
        &mut model,
        0,
        &prompt,
        prompt_len,
        prompt_len,
        0,
        &block_table,
        max_blocks,
    );
    let last_row = &one_shot[23 * VOCAB_SIZE..24 * VOCAB_SIZE];
    let (next_token, _) = argmax_row(last_row);
    println!("QSA sparse one-shot next token={next_token}");

    model
        .reset_state_slot(&ctx, &stream, 0)
        .expect("reset state slot");
    let _ = forward_segment(
        &ctx,
        &stream,
        &mut model,
        0,
        &prompt[..10],
        10,
        10,
        0,
        &block_table,
        max_blocks,
    );
    let chunked = forward_segment(
        &ctx,
        &stream,
        &mut model,
        10,
        &prompt[10..],
        prompt_len,
        14,
        0,
        &block_table,
        max_blocks,
    );
    let chunked_last = &chunked[13 * VOCAB_SIZE..14 * VOCAB_SIZE];
    let diff = max_abs_diff(last_row, chunked_last, "QSA chunked vs one-shot");
    assert!(diff <= 1e-4, "QSA chunked last logits differ by {diff:.6e}");

    model
        .reset_state_slot(&ctx, &stream, 0)
        .expect("reset state slot");
    let repeated = forward_segment(
        &ctx,
        &stream,
        &mut model,
        0,
        &prompt,
        prompt_len,
        prompt_len,
        0,
        &block_table,
        max_blocks,
    );
    let repeated_last = &repeated[23 * VOCAB_SIZE..24 * VOCAB_SIZE];
    let diff = max_abs_diff(last_row, repeated_last, "QSA deterministic repeat");
    assert!(diff <= 1e-5, "QSA repeat logits differ by {diff:.6e}");
    println!("QSA sparse chunked-state and determinism passed");
}
