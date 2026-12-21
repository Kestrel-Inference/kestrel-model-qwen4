// SPDX-License-Identifier: Apache-2.0

//! End-to-end validation of the Qwen4 `qwen4exp` GGUF loader: converts the
//! mini safetensors checkpoint into a temporary GGUF file, loads it through
//! the host GGUF path, and compares outputs with the dense safetensors golden
//! reference.

#[path = "qwen4_gguf_fixture/dense_e2e.rs"]
mod dense_e2e;
#[path = "qwen4_gguf_fixture/native_e2e.rs"]
mod native_e2e;
#[path = "qwen4_gguf_fixture/qpack.rs"]
mod qpack;
mod qwen4_gguf_fixture;

use kestrel_model_qwen4::Qwen4LoadConfig;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use kestrel_backend::{Context, Plugin, Stream};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_model_qwen4::{
    Qwen4ForwardInput, Qwen4ForwardOutput, Qwen4LoadOptions, Qwen4Model, Qwen4OffloadConfig,
    Qwen4TextConfig, Qwen4WeightQuant,
};
use kestrel_weights::{WeightReader, decode_to_f32, dtype_size_bytes};
use qpack::{expected_qpack_len, verify_qpack_file, w4_matrix_bytes};
use qwen4_gguf_fixture::{FixtureLayout, FixtureQuant, FixtureStats, write_qwen4_gguf};
use serde_json::Value;

const MAX_CONTEXT: usize = 128;
const BLOCK_SIZE: usize = 16;
const NUM_KV_BLOCKS: usize = 32;
const STATE_SLOTS: usize = 1;
const MAX_BLOCKS_PER_SEQ: usize = 4;
const BLOCK_TABLE: [i32; 4] = [0, 1, 2, 3];
const RAW_GREEDY_DECODE_STEPS: usize = 10;
const VOCAB_SIZE: usize = 6400;
const LOGIT_TOLERANCE: f64 = 1e-3;
const OFFLOAD_LOGIT_TOLERANCE: f64 = 2e-2;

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

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|value| value.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "kestrel-qwen4-gguf-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path)
            .unwrap_or_else(|error| panic!("create {}: {error}", path.display()));
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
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

fn build_gguf_fixture(model_dir: &Path, temp_dir: &Path, layout: FixtureLayout) -> FixtureStats {
    fs::copy(model_dir.join("config.json"), temp_dir.join("config.json"))
        .expect("copy config.json into fixture directory");
    let stats = write_qwen4_gguf(model_dir, &temp_dir.join("model.gguf"), layout)
        .expect("write qwen4exp GGUF fixture");
    println!(
        "fixture ({layout:?}) {}: {} tensors, {} payload bytes",
        temp_dir.join("model.gguf").display(),
        stats.tensor_count,
        stats.payload_bytes
    );
    stats
}

fn load_gguf_model(
    ctx: &Context,
    stream: &Stream,
    config: Qwen4TextConfig,
    fixture_dir: &Path,
) -> Qwen4Model {
    let reader = WeightReader::open(fixture_dir).expect("open GGUF fixture directory");
    assert!(
        reader.is_gguf(),
        "WeightReader must select the GGUF fixture"
    );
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
            options: Qwen4LoadOptions {
                dense: Qwen4WeightQuant::Dense,
                experts: Qwen4WeightQuant::Dense,
            },
            offload: None,
            kv_tier: None,
        },
    )
    .expect("load Qwen4Model from GGUF")
}

fn load_gguf_offload_model(
    ctx: &Context,
    stream: &Stream,
    config: Qwen4TextConfig,
    fixture_dir: &Path,
    options: Qwen4LoadOptions,
    offload: Option<Qwen4OffloadConfig>,
) -> Qwen4Model {
    let reader = WeightReader::open(fixture_dir).expect("open GGUF fixture directory");
    assert!(
        reader.is_gguf(),
        "WeightReader must select the GGUF fixture"
    );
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
            offload,
            kv_tier: None,
        },
    )
    .expect("load offloaded Qwen4Model from GGUF")
}

fn check_raw_prompt(
    ctx: &Context,
    stream: &Stream,
    model: &mut Qwen4Model,
    model_dir: &Path,
    reference: &Value,
    label: &str,
) -> (usize, f32) {
    let raw_tokens_json = read_json(&model_dir.join("logits_raw_tokens.json"));
    let raw_reference_logits = json_logits_flat(&raw_tokens_json);
    assert_eq!(raw_reference_logits.len(), 4 * VOCAB_SIZE);
    let raw_prompt = json_u32_list(&reference["prompts"]["raw_tokens"]["input_ids"]);
    assert_eq!(raw_prompt, vec![1, 100, 200, 300]);
    println!("=== {label} raw_tokens prefill (prompt={raw_prompt:?}) ===");
    let raw_logits = prefill(ctx, stream, model, &raw_prompt);
    assert_eq!(raw_logits.len(), 4 * VOCAB_SIZE);
    for row in 0..4 {
        let start = row * VOCAB_SIZE;
        let row_diff = max_abs_diff(
            &raw_logits[start..start + VOCAB_SIZE],
            &raw_reference_logits[start..start + VOCAB_SIZE],
            &format!("{label} raw row {row}"),
        );
        assert!(
            row_diff <= LOGIT_TOLERANCE,
            "{label} raw row {row} max_abs_diff {row_diff:.9e} exceeds {LOGIT_TOLERANCE}"
        );
    }
    let raw_last = &raw_logits[3 * VOCAB_SIZE..4 * VOCAB_SIZE];
    let (raw_argmax, raw_argmax_logit) = argmax_row(raw_last);
    let raw_top5 = top5_row(raw_last);
    assert_eq!(raw_argmax, 823, "{label} raw argmax");
    assert_eq!(
        top5_ids(&raw_top5),
        expected_top5_ids(reference, "raw_tokens"),
        "{label} raw top5"
    );

    let raw_greedy_reference =
        json_u32_list(&reference["results"]["raw_tokens"]["greedy_manual"]["generated_ids"]);
    let raw_greedy = greedy_decode(
        ctx,
        stream,
        model,
        4,
        u32::try_from(raw_argmax).expect("raw argmax token"),
        RAW_GREEDY_DECODE_STEPS,
    );
    assert_eq!(
        &raw_greedy[..raw_greedy_reference.len()],
        raw_greedy_reference.as_slice(),
        "{label} raw greedy tokens"
    );
    (raw_argmax, raw_argmax_logit)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
fn check_chat_prompt(
    ctx: &Context,
    stream: &Stream,
    model: &mut Qwen4Model,
    model_dir: &Path,
    reference: &Value,
    prompt_name: &str,
    logits_file: &str,
    label: &str,
    check_greedy: bool,
) {
    model
        .reset_state_slot(ctx, stream, 0)
        .expect("reset state slot");
    let prompt_ids = json_u32_list(&reference["prompts"][prompt_name]["input_ids"]);
    let prompt_len = prompt_ids.len();
    let prompt_logits = prefill(ctx, stream, model, &prompt_ids);
    let last = &prompt_logits[(prompt_len - 1) * VOCAB_SIZE..prompt_len * VOCAB_SIZE];
    let chat_json = read_json(&model_dir.join(logits_file));
    let expected = json_f32_list(&chat_json["logits"]);
    assert_eq!(expected.len(), VOCAB_SIZE);
    let diff = max_abs_diff(last, &expected, &format!("{label} {prompt_name} last row"));
    let (argmax, _) = argmax_row(last);
    let top5 = top5_row(last);
    let expected_argmax = usize::try_from(
        reference["results"][prompt_name]["first_forward"]["last_position"]["argmax_token_id"]
            .as_u64()
            .expect("reference argmax"),
    )
    .expect("argmax index");
    assert_eq!(argmax, expected_argmax, "{label} {prompt_name} argmax");
    assert_eq!(
        top5_ids(&top5),
        expected_top5_ids(reference, prompt_name),
        "{label} {prompt_name} top5"
    );
    assert!(
        diff <= LOGIT_TOLERANCE,
        "{label} {prompt_name} last row max_abs_diff {diff:.9e} exceeds {LOGIT_TOLERANCE}"
    );
    if check_greedy {
        let expected_greedy =
            json_u32_list(&reference["results"][prompt_name]["greedy_manual"]["generated_ids"]);
        let generated = greedy_decode(
            ctx,
            stream,
            model,
            u32::try_from(prompt_len).expect("prompt length"),
            u32::try_from(argmax).expect("chat argmax token"),
            expected_greedy.len() - 1,
        );
        assert_eq!(
            generated, expected_greedy,
            "{label} {prompt_name} greedy tokens"
        );
    }
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and mini-qwen4-moe-160m checkpoint"]
fn qwen4_mini_gguf_loader_matches_dense_golden() {
    let plugin_path = require_plugin_path();
    let model_dir = resolve_model_dir();
    let config =
        Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("parse mini config");
    assert!(
        config.tie_word_embeddings,
        "mini checkpoint uses tied embeddings"
    );
    let reference = read_json(&model_dir.join("reference.json"));
    let plugin = Plugin::load(&plugin_path).expect("load kestrel-backend-cpu plugin");
    let ctx = plugin.open_context(0).expect("open backend context");
    let stream = ctx.create_stream().expect("create stream");

    // 1. Fused qwen4exp tensor layout: full golden validation.
    {
        let temp = TempDir::new("merged");
        let stats = build_gguf_fixture(&model_dir, &temp.path, FixtureLayout::Merged);
        assert!(stats.tensor_count > 0);
        assert!(stats.payload_bytes > 0);
        let mut model = load_gguf_model(&ctx, &stream, config.clone(), &temp.path);
        assert_eq!(model.compute_dtype(), KESTREL_DTYPE_F32);
        assert_eq!(model.max_context(), MAX_CONTEXT);
        check_raw_prompt(
            &ctx,
            &stream,
            &mut model,
            &model_dir,
            &reference,
            "gguf-merged",
        );
        for (prompt_name, logits_file) in [
            ("chat_zh", "logits_chat_zh.json"),
            ("chat_en", "logits_chat_en.json"),
        ] {
            check_chat_prompt(
                &ctx,
                &stream,
                &mut model,
                &model_dir,
                &reference,
                prompt_name,
                logits_file,
                "gguf-merged",
                true,
            );
        }
    }

    // 2. Separate-projection layout: exercises the alternative tensor names
    // and shapes accepted by the loader.
    {
        let temp = TempDir::new("separate");
        let stats = build_gguf_fixture(&model_dir, &temp.path, FixtureLayout::Separate);
        assert!(stats.tensor_count > 0);
        assert!(stats.payload_bytes > 0);
        let mut model = load_gguf_model(&ctx, &stream, config, &temp.path);
        check_raw_prompt(
            &ctx,
            &stream,
            &mut model,
            &model_dir,
            &reference,
            "gguf-separate",
        );
        check_chat_prompt(
            &ctx,
            &stream,
            &mut model,
            &model_dir,
            &reference,
            "chat_zh",
            "logits_chat_zh.json",
            "gguf-separate",
            false,
        );
    }
    println!("qwen4 GGUF loader golden validation passed");
}

#[test]
#[ignore = "requires built backend cdylib and mini-qwen4-moe-160m checkpoint"]
fn qwen4_mini_gguf_offload_matches_resident_and_tracks_stats() {
    let plugin_path = require_plugin_path();
    let model_dir = resolve_model_dir();
    let config =
        Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("parse mini config");
    let reference = read_json(&model_dir.join("reference.json"));
    let plugin = Plugin::load(&plugin_path).expect("load backend plugin");
    let ctx = plugin.open_context(0).expect("open backend context");
    let stream = ctx.create_stream().expect("create stream");
    let options = Qwen4LoadOptions {
        dense: Qwen4WeightQuant::W8PerChannel,
        experts: Qwen4WeightQuant::W4Group32,
    };
    let raw_prompt = json_u32_list(&reference["prompts"]["raw_tokens"]["input_ids"]);
    assert_eq!(raw_prompt, vec![1, 100, 200, 300]);
    let hidden = u64::try_from(config.hidden_size).expect("hidden_size u64");
    let intermediate =
        u64::try_from(config.moe_intermediate_size).expect("moe_intermediate_size u64");
    let (gu_data, gu_scales) = w4_matrix_bytes(2 * intermediate, hidden);
    let (down_data, down_scales) = w4_matrix_bytes(hidden, intermediate);
    let slot_bytes = gu_data + gu_scales + down_data + down_scales;

    for layout in [FixtureLayout::Merged, FixtureLayout::Separate] {
        let temp = TempDir::new(match layout {
            FixtureLayout::Merged => "offload-merged",
            FixtureLayout::Separate => "offload-separate",
        });
        let fixture_stats = build_gguf_fixture(&model_dir, &temp.path, layout);
        assert!(fixture_stats.tensor_count > 0);
        assert!(fixture_stats.payload_bytes > 0);
        let mut resident =
            load_gguf_offload_model(&ctx, &stream, config.clone(), &temp.path, options, None);
        assert!(!resident.offload_enabled());
        assert!(resident.expert_offload_stats().is_none());
        let resident_logits = prefill(&ctx, &stream, &mut resident, &raw_prompt);
        let resident_argmax = argmax_row(&resident_logits[3 * VOCAB_SIZE..4 * VOCAB_SIZE]).0;
        drop(resident);
        let load_offloaded = |offload: Qwen4OffloadConfig| {
            load_gguf_offload_model(
                &ctx,
                &stream,
                config.clone(),
                &temp.path,
                options,
                Some(offload),
            )
        };
        // 1. CPU-only fallback: zero device cache slots, no pack file.
        let mut cpu_only = load_offloaded(Qwen4OffloadConfig {
            vram_cache_bytes: 0,
            store_dir: None,
        });
        assert!(cpu_only.offload_enabled());
        let cpu_logits = prefill(&ctx, &stream, &mut cpu_only, &raw_prompt);
        let cpu_diff = max_abs_diff(
            &cpu_logits,
            &resident_logits,
            &format!("offload-{layout:?}-cpu-only logits"),
        );
        assert!(
            cpu_diff <= OFFLOAD_LOGIT_TOLERANCE,
            "offload {layout:?} CPU-only diff {cpu_diff:.9e} exceeds {OFFLOAD_LOGIT_TOLERANCE}"
        );
        let cpu_argmax = argmax_row(&cpu_logits[3 * VOCAB_SIZE..4 * VOCAB_SIZE]).0;
        assert_eq!(cpu_argmax, resident_argmax, "{layout:?} CPU-only argmax");
        let stats = cpu_only
            .expert_offload_stats()
            .expect("CPU-only offload stats");
        assert_eq!(stats.max_slots, 0);
        assert_eq!(stats.resident_slots, 0);
        assert_eq!(stats.hits, 0);
        assert!(stats.misses > 0, "expected misses: {stats:?}");
        assert_eq!(stats.uploads, 0);
        assert_eq!(stats.evictions, 0);
        assert_eq!(stats.upload_bytes, 0);
        assert!(stats.cpu_fallbacks > 0, "expected fallbacks: {stats:?}");
        assert!(stats.store_path.is_none());
        drop(cpu_only);
        // 2. File-backed two-slot cache: uploads, evictions and CPU fallbacks.
        let store_dir = temp.path.join("expert-store");
        let file_offload = || Qwen4OffloadConfig {
            vram_cache_bytes: slot_bytes * 2,
            store_dir: Some(store_dir.clone()),
        };
        let mut file_cache = load_offloaded(file_offload());
        assert!(file_cache.offload_enabled());
        let file_logits = prefill(&ctx, &stream, &mut file_cache, &raw_prompt);
        let file_diff = max_abs_diff(
            &file_logits,
            &resident_logits,
            &format!("offload-{layout:?}-file-cache logits"),
        );
        assert!(
            file_diff <= OFFLOAD_LOGIT_TOLERANCE,
            "offload {layout:?} file-cache diff {file_diff:.9e} exceeds {OFFLOAD_LOGIT_TOLERANCE}"
        );
        let file_argmax = argmax_row(&file_logits[3 * VOCAB_SIZE..4 * VOCAB_SIZE]).0;
        assert_eq!(file_argmax, resident_argmax, "{layout:?} file-cache argmax");
        let stats = file_cache
            .expert_offload_stats()
            .expect("file-cache offload stats");
        assert_eq!(stats.max_slots, 2);
        assert!(stats.resident_slots > 0);
        assert!(stats.resident_slots <= stats.max_slots);
        assert!(stats.misses > 0, "expected misses: {stats:?}");
        assert!(stats.uploads > 0, "expected uploads: {stats:?}");
        assert!(stats.upload_bytes > 0, "expected upload bytes: {stats:?}");
        assert!(
            stats.evictions > 0 || stats.hits > 0,
            "expected evictions or hits: {stats:?}"
        );
        assert!(stats.cpu_fallbacks > 0, "expected fallbacks: {stats:?}");
        let expected_path = store_dir.join("experts.qpack");
        assert_eq!(stats.store_path.as_deref(), Some(expected_path.as_path()));
        assert!(!file_cache.expert_store_reused(), "{layout:?}: fresh store");
        let qpack_len = expected_qpack_len(&config);
        let fingerprint = verify_qpack_file(
            &expected_path,
            qpack_len,
            &config,
            FixtureQuant::Dense,
            1,
            None,
        );
        let modified_first = fs::metadata(&expected_path)
            .expect("meta")
            .modified()
            .expect("mtime");
        drop(file_cache);
        // 3. Reloading the same source reuses the sealed pack without rewrite.
        let mut reused = load_offloaded(file_offload());
        assert!(
            reused.expert_store_reused(),
            "{layout:?}: second load must reuse the sealed pack"
        );
        let reused_logits = prefill(&ctx, &stream, &mut reused, &raw_prompt);
        assert!(
            max_abs_diff(&reused_logits, &file_logits, "reused") <= OFFLOAD_LOGIT_TOLERANCE,
            "{layout:?}: reused logits diverge from fresh build"
        );
        let modified_after = fs::metadata(&expected_path)
            .expect("meta")
            .modified()
            .expect("mtime");
        assert_eq!(modified_after, modified_first, "{layout:?}: pack rewritten");
        verify_qpack_file(
            &expected_path,
            qpack_len,
            &config,
            FixtureQuant::Dense,
            1,
            Some(&fingerprint),
        );
        drop(reused);
        // 4. A source whose bytes/length changed must rebuild.
        fs::OpenOptions::new()
            .append(true)
            .open(temp.path.join("model.gguf"))
            .expect("open fixture GGUF")
            .write_all(&[0_u8])
            .expect("append byte");
        let rebuilt = load_offloaded(file_offload());
        assert!(
            !rebuilt.expert_store_reused(),
            "{layout:?}: changed source fingerprint must rebuild the pack"
        );
        assert_ne!(
            verify_qpack_file(
                &expected_path,
                qpack_len,
                &config,
                FixtureQuant::Dense,
                1,
                None,
            ),
            fingerprint,
            "{layout:?}: rebuilt pack must store the updated source fingerprint"
        );
        drop(rebuilt);
    }
}
