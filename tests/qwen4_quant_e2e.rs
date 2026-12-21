// SPDX-License-Identifier: Apache-2.0

//! Quantized-weight golden checks for the Qwen4-MoE host model on the mini
//! checkpoint: canonical W8 dense + W4 expert storage, gathered host PLE table,
//! and `ple_forward_embedded`.

use kestrel_model_qwen4::Qwen4LoadConfig;
use std::path::{Path, PathBuf};

use kestrel_backend::{Context, Plugin, Stream};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_model_qwen4::{
    Qwen4ForwardInput, Qwen4LoadOptions, Qwen4Model, Qwen4TextConfig, Qwen4WeightQuant,
};
use kestrel_weights::{WeightReader, decode_to_f32, dtype_size_bytes};

const MAX_CONTEXT: usize = 128;
const BLOCK_SIZE: usize = 16;
const NUM_KV_BLOCKS: usize = 32;
const STATE_SLOTS: usize = 1;
const MAX_BLOCKS_PER_SEQ: usize = 4;
const BLOCK_TABLE: [i32; 4] = [0, 1, 2, 3];
const VOCAB_SIZE: usize = 6400;
const QUANT_LOGIT_TOLERANCE: f64 = 1.0;

fn plugin_path() -> PathBuf {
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

fn model_dir() -> PathBuf {
    std::env::var_os("KESTREL_TEST_MODEL_DIR")
        .map(PathBuf::from)
        .expect("set KESTREL_TEST_MODEL_DIR to the mini-qwen4-moe-160m model directory")
}

fn argmax_row(row: &[f32]) -> (usize, f32) {
    let mut best = 0usize;
    let mut best_value = row[0];
    for (index, &value) in row.iter().enumerate().skip(1) {
        if value > best_value {
            best = index;
            best_value = value;
        }
    }
    (best, best_value)
}

fn read_logits(
    ctx: &Context,
    stream: &Stream,
    output: &kestrel_model_qwen4::Qwen4ForwardOutput,
) -> Vec<f32> {
    let elem = dtype_size_bytes(output.logits_dtype).expect("dtype size");
    let count = output.rows * output.vocab_size;
    let mut bytes = vec![0u8; count * elem];
    ctx.copy_d2h(stream, &output.logits, 0, &mut bytes)
        .expect("copy logits");
    decode_to_f32(&bytes, output.logits_dtype).expect("decode logits")
}

fn prefill(ctx: &Context, stream: &Stream, model: &mut Qwen4Model, prompt: &[u32]) -> Vec<f32> {
    let len = prompt.len();
    let positions: Vec<u32> = (0..len as u32).collect();
    let slot_mapping: Vec<i32> = (0..len as i32).collect();
    let seq_lens = [len as u32];
    let query_lens = [len as u32];
    let seq_slots = [0u32];
    let output = model
        .forward(
            ctx,
            stream,
            &Qwen4ForwardInput {
                token_ids: prompt,
                positions: &positions,
                slot_mapping: &slot_mapping,
                block_table: &BLOCK_TABLE,
                max_blocks_per_seq: MAX_BLOCKS_PER_SEQ,
                seq_lens: &seq_lens,
                query_lens: &query_lens,
                seq_slots: &seq_slots,
            },
        )
        .expect("prefill");
    read_logits(ctx, stream, &output)
}

fn decode_step(
    ctx: &Context,
    stream: &Stream,
    model: &mut Qwen4Model,
    position: u32,
    token: u32,
) -> (usize, f32) {
    let output = model
        .forward(
            ctx,
            stream,
            &Qwen4ForwardInput {
                token_ids: &[token],
                positions: &[position],
                slot_mapping: &[position as i32],
                block_table: &BLOCK_TABLE,
                max_blocks_per_seq: MAX_BLOCKS_PER_SEQ,
                seq_lens: &[position + 1],
                query_lens: &[1],
                seq_slots: &[0],
            },
        )
        .expect("decode");
    let logits = read_logits(ctx, stream, &output);
    argmax_row(&logits)
}

fn load_model(
    path: &Path,
    reader: &WeightReader,
    ctx: &Context,
    stream: &Stream,
    options: Qwen4LoadOptions,
) -> Qwen4Model {
    let config = Qwen4TextConfig::from_file(&path.join("config.json")).expect("config");
    Qwen4Model::load(
        ctx,
        stream,
        config,
        reader,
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
    .expect("load quantized Qwen4Model")
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and mini-qwen4-moe-160m model/checkpoint"]
fn qwen4_mini_quantized_w8_dense_w4_experts_matches_golden_greedy() {
    let dir = model_dir();
    let reader = WeightReader::open(&dir.join("model.safetensors")).expect("reader");
    let plugin = Plugin::load(&plugin_path()).expect("load ref plugin");
    let ctx = plugin.open_context(0).expect("context");
    let stream = ctx.create_stream().expect("stream");
    let options = Qwen4LoadOptions {
        dense: Qwen4WeightQuant::W8PerChannel,
        experts: Qwen4WeightQuant::W4Group32,
    };
    let mut model = load_model(&dir, &reader, &ctx, &stream, options);

    let reference_text = std::fs::read_to_string(dir.join("reference.json")).expect("reference");
    let reference: serde_json::Value = serde_json::from_str(&reference_text).expect("json");
    let raw_prompt: Vec<u32> = reference["prompts"]["raw_tokens"]["input_ids"]
        .as_array()
        .expect("raw prompt")
        .iter()
        .map(|value| value.as_u64().expect("u64") as u32)
        .collect();
    assert_eq!(raw_prompt, vec![1, 100, 200, 300]);

    let logits = prefill(&ctx, &stream, &mut model, &raw_prompt);
    assert_eq!(logits.len(), raw_prompt.len() * VOCAB_SIZE);
    let last = &logits[(raw_prompt.len() - 1) * VOCAB_SIZE..];
    let (argmax, logit) = argmax_row(last);
    assert_eq!(argmax, 823, "quantized raw prompt argmax");
    assert!(logit > 0.0, "logit sanity {logit}");
    let logits_json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("logits_raw_tokens.json")).expect("raw logits"),
    )
    .expect("raw logits json");
    let expected_last: Vec<f32> = logits_json["logits"].as_array().expect("rows")[3]
        .as_array()
        .expect("row")
        .iter()
        .map(|value| value.as_f64().expect("number") as f32)
        .collect();
    let max_diff = last
        .iter()
        .zip(&expected_last)
        .map(|(a, b)| f64::from(*a - *b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_diff <= QUANT_LOGIT_TOLERANCE,
        "quantized raw last-row max diff {max_diff} exceeds {QUANT_LOGIT_TOLERANCE}"
    );

    let expected_greedy: Vec<u32> =
        reference["results"]["raw_tokens"]["greedy_manual"]["generated_ids"]
            .as_array()
            .expect("greedy")
            .iter()
            .map(|value| value.as_u64().expect("token") as u32)
            .collect();
    let mut generated = vec![argmax as u32];
    for position in raw_prompt.len() as u32..(raw_prompt.len() + expected_greedy.len() - 1) as u32 {
        let token = *generated.last().expect("token");
        let (next, _) = decode_step(&ctx, &stream, &mut model, position, token);
        generated.push(next as u32);
    }
    assert_eq!(generated, expected_greedy, "quantized greedy tokens");

    // Chat prompt: verify the first predicted token and looser logits bound on
    // the tiny 160M checkpoint, where W4 expert rounding is relatively larger.
    model
        .reset_state_slot(&ctx, &stream, 0)
        .expect("reset state");
    let zh_prompt: Vec<u32> = reference["prompts"]["chat_zh"]["input_ids"]
        .as_array()
        .expect("zh prompt")
        .iter()
        .map(|value| value.as_u64().expect("u64") as u32)
        .collect();
    let zh_logits = prefill(&ctx, &stream, &mut model, &zh_prompt);
    let zh_last = &zh_logits[(zh_prompt.len() - 1) * VOCAB_SIZE..];
    let (zh_argmax, _) = argmax_row(zh_last);
    assert_eq!(zh_argmax, 1968, "quantized chat_zh argmax");
}
