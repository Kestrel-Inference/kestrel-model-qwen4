// SPDX-License-Identifier: Apache-2.0

//! End-to-end checks for Qwen4 hidden-state tap capture on the mini
//! checkpoint: prefill, chunked prefill, decode, forward_last_logits,
//! quantized weights, and GGUF loading.

#[allow(
    dead_code,
    reason = "Each integration binary uses a subset of the shared fixture"
)]
mod qwen4_gguf_fixture;

use kestrel_model_qwen4::Qwen4LoadConfig;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use kestrel_backend::{Buffer, Context, Plugin, Stream};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_model_qwen4::{
    Qwen4ForwardInput, Qwen4ForwardOutput, Qwen4LoadOptions, Qwen4Model, Qwen4TextConfig,
    Qwen4WeightQuant,
};
use kestrel_weights::{WeightReader, decode_to_f32, dtype_size_bytes};
use qwen4_gguf_fixture::{FixtureLayout, write_qwen4_gguf};

const BLOCK_SIZE: usize = 16;
const STATE_SLOTS: usize = 1;
const VOCAB_SIZE: usize = 6400;
const TAP_LAYERS: [usize; 4] = [1, 5, 9, 11];
const MAX_CONTEXT: usize = 128;
const NUM_KV_BLOCKS: usize = 32;
const MAX_BLOCKS: usize = 4;
const BLOCK_TABLE: [i32; 4] = [0, 1, 2, 3];
const RAW_PROMPT: [u32; 4] = [1, 100, 200, 300];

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

fn read_logits(ctx: &Context, stream: &Stream, output: &Qwen4ForwardOutput) -> Vec<f32> {
    read_buffer_logits(
        ctx,
        stream,
        &output.logits,
        output.rows,
        output.vocab_size,
        output.logits_dtype,
    )
}

fn read_buffer_logits(
    ctx: &Context,
    stream: &Stream,
    buffer: &Buffer,
    rows: usize,
    vocab_size: usize,
    dtype: u32,
) -> Vec<f32> {
    let elem_size = dtype_size_bytes(dtype).expect("dtype element size");
    let count = rows.checked_mul(vocab_size).expect("logits element count");
    let bytes_len = count.checked_mul(elem_size).expect("logits byte count");
    let mut bytes = vec![0_u8; bytes_len];
    ctx.copy_d2h(stream, buffer, 0, &mut bytes)
        .expect("copy logits device to host");
    decode_to_f32(&bytes, dtype).expect("decode logits")
}

struct TapSnapshot {
    data: Vec<f32>,
    dtype: u32,
    num_taps: usize,
    rows: usize,
    hidden: usize,
    buffer_len: u64,
    layers: Vec<usize>,
}

fn read_taps(ctx: &Context, stream: &Stream, model: &Qwen4Model) -> Option<TapSnapshot> {
    let taps = model.last_taps()?;
    let elem_size = dtype_size_bytes(taps.dtype).expect("dtype element size");
    let count = taps
        .num_taps
        .checked_mul(taps.rows)
        .and_then(|value| value.checked_mul(taps.hidden))
        .expect("tap element count");
    let bytes_len = count.checked_mul(elem_size).expect("tap byte count");
    let mut bytes = vec![0_u8; bytes_len];
    ctx.copy_d2h(stream, taps.buffer, 0, &mut bytes)
        .expect("copy taps device to host");
    let data = decode_to_f32(&bytes, taps.dtype).expect("decode taps");
    Some(TapSnapshot {
        data,
        dtype: taps.dtype,
        num_taps: taps.num_taps,
        rows: taps.rows,
        hidden: taps.hidden,
        buffer_len: taps.buffer.len(),
        layers: taps.layers.to_vec(),
    })
}

struct SegmentResult {
    logits: Vec<f32>,
    taps: Option<TapSnapshot>,
}

#[allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
fn run_segment(
    ctx: &Context,
    stream: &Stream,
    model: &mut Qwen4Model,
    start_position: u32,
    token_ids: &[u32],
    seq_len: u32,
    query_len: u32,
) -> SegmentResult {
    let len = u32::try_from(token_ids.len()).expect("segment length");
    let positions: Vec<u32> = (start_position..start_position + len).collect();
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
                block_table: &BLOCK_TABLE,
                max_blocks_per_seq: MAX_BLOCKS,
                seq_lens: &[seq_len],
                query_lens: &[query_len],
                seq_slots: &[0],
            },
        )
        .expect("Qwen4 segment forward");
    assert_eq!(output.rows, token_ids.len());
    assert_eq!(output.vocab_size, VOCAB_SIZE);
    let logits = read_logits(ctx, stream, &output);
    let taps = read_taps(ctx, stream, model);
    SegmentResult { logits, taps }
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

fn max_abs_diff(actual: &[f32], expected: &[f32], label: &str) -> f64 {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label} length mismatch: {} vs {}",
        actual.len(),
        expected.len()
    );
    let mut maximum = 0.0_f64;
    for (&got, &want) in actual.iter().zip(expected.iter()) {
        let diff = (f64::from(got) - f64::from(want)).abs();
        if diff > maximum {
            maximum = diff;
        }
    }
    println!("{label}: max_abs_diff={maximum:.9e}");
    maximum
}

fn assert_taps_valid(taps: &TapSnapshot, expected_rows: usize, expected_hidden: usize) {
    assert_eq!(taps.dtype, KESTREL_DTYPE_F32);
    assert_eq!(taps.num_taps, TAP_LAYERS.len());
    assert_eq!(taps.layers, TAP_LAYERS);
    assert_eq!(taps.rows, expected_rows);
    assert_eq!(taps.hidden, expected_hidden);
    let valid_elems = taps
        .num_taps
        .checked_mul(taps.rows)
        .and_then(|value| value.checked_mul(taps.hidden))
        .expect("tap element count");
    assert_eq!(taps.data.len(), valid_elems);
    let elem_size = dtype_size_bytes(taps.dtype).expect("dtype size");
    let valid_bytes = u64::try_from(valid_elems)
        .ok()
        .and_then(|count| count.checked_mul(u64::try_from(elem_size).ok()?))
        .expect("tap bytes");
    assert!(
        taps.buffer_len >= valid_bytes,
        "tap buffer {} bytes < valid {valid_bytes}",
        taps.buffer_len
    );
    assert!(taps.data.iter().all(|value| value.is_finite()));
    assert!(
        taps.data.iter().any(|value| value.abs() > 1e-6),
        "tap values are unexpectedly all zero"
    );
}

fn load_dense_model(
    ctx: &Context,
    stream: &Stream,
    config: Qwen4TextConfig,
    reader: &WeightReader,
) -> Qwen4Model {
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
            options: Qwen4LoadOptions::for_reader(reader),
            offload: None,
            kv_tier: None,
        },
    )
    .expect("load Qwen4Model")
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and mini-qwen4-moe-160m model/checkpoint"]
fn qwen4_taps_dense_prefill_chunked_decode_and_parity() {
    let plugin_path = require_plugin_path();
    let model_dir = resolve_model_dir();
    let config =
        Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("parse mini config");
    let hidden = config.hidden_size;
    let reader = WeightReader::open(&model_dir.join("model.safetensors"))
        .expect("open mini model.safetensors");
    let plugin = Plugin::load(&plugin_path).expect("load kestrel-backend-cpu plugin");
    let ctx = plugin.open_context(0).expect("open backend context");
    let stream = ctx.create_stream().expect("create stream");

    let mut model = load_dense_model(&ctx, &stream, config.clone(), &reader);
    assert!(model.last_taps().is_none());
    assert!(model.tap_capture().is_none());
    assert!(model.enable_tap_capture(&[]).is_err());
    assert!(model.enable_tap_capture(&[12]).is_err());
    assert!(model.enable_tap_capture(&[1, 5, 1]).is_err());
    assert!(model.tap_capture().is_none());
    model
        .enable_tap_capture(&TAP_LAYERS)
        .expect("enable tap capture");
    assert_eq!(
        model.tap_capture().expect("capture config").layers(),
        TAP_LAYERS
    );
    assert!(model.last_taps().is_none());

    let prefill = run_segment(
        &ctx,
        &stream,
        &mut model,
        0,
        &RAW_PROMPT,
        RAW_PROMPT.len() as u32,
        RAW_PROMPT.len() as u32,
    );
    let taps1 = prefill.taps.expect("prefill taps");
    assert_taps_valid(&taps1, RAW_PROMPT.len(), hidden);

    // Repeat determinism after reset.
    model
        .reset_state_slot(&ctx, &stream, 0)
        .expect("reset state slot");
    let repeat = run_segment(
        &ctx,
        &stream,
        &mut model,
        0,
        &RAW_PROMPT,
        RAW_PROMPT.len() as u32,
        RAW_PROMPT.len() as u32,
    );
    let taps2 = repeat.taps.expect("repeat taps");
    assert_taps_valid(&taps2, RAW_PROMPT.len(), hidden);
    assert!(max_abs_diff(&prefill.logits, &repeat.logits, "prefill logits repeat") <= 1e-6);
    assert!(max_abs_diff(&taps1.data, &taps2.data, "tap repeat") <= 1e-6);

    // Non-tap model must match logits exactly and allocate no taps.
    let mut plain_model = load_dense_model(&ctx, &stream, config.clone(), &reader);
    let plain = run_segment(
        &ctx,
        &stream,
        &mut plain_model,
        0,
        &RAW_PROMPT,
        RAW_PROMPT.len() as u32,
        RAW_PROMPT.len() as u32,
    );
    assert!(plain.taps.is_none());
    assert!(plain_model.last_taps().is_none());
    assert!(max_abs_diff(&prefill.logits, &plain.logits, "taps vs non-tap logits") <= 1e-6);

    // Enabling capture after workspace allocation allocates taps lazily.
    plain_model
        .enable_tap_capture(&TAP_LAYERS)
        .expect("late tap enable");
    plain_model
        .reset_state_slot(&ctx, &stream, 0)
        .expect("reset state slot");
    let late = run_segment(
        &ctx,
        &stream,
        &mut plain_model,
        0,
        &RAW_PROMPT,
        RAW_PROMPT.len() as u32,
        RAW_PROMPT.len() as u32,
    );
    let late_taps = late.taps.expect("late taps");
    assert_taps_valid(&late_taps, RAW_PROMPT.len(), hidden);
    assert!(max_abs_diff(&prefill.logits, &late.logits, "late enable logits") <= 1e-6);

    // forward_last_logits path also captures full-token taps.
    model
        .reset_state_slot(&ctx, &stream, 0)
        .expect("reset state slot");
    let positions: Vec<u32> = (0..RAW_PROMPT.len() as u32).collect();
    let slot_mapping: Vec<i32> = (0..RAW_PROMPT.len() as i32).collect();
    let seq_len = RAW_PROMPT.len() as u32;
    let last_output = model
        .forward_last_logits(
            &ctx,
            &stream,
            &Qwen4ForwardInput {
                token_ids: &RAW_PROMPT,
                positions: &positions,
                slot_mapping: &slot_mapping,
                block_table: &BLOCK_TABLE,
                max_blocks_per_seq: MAX_BLOCKS,
                seq_lens: &[seq_len],
                query_lens: &[seq_len],
                seq_slots: &[0],
            },
        )
        .expect("forward_last_logits");
    assert_eq!(last_output.rows, 1);
    let last_logits_buffer = model.logits_buffer().expect("logits buffer");
    let last_logits = read_buffer_logits(
        &ctx,
        &stream,
        last_logits_buffer,
        1,
        VOCAB_SIZE,
        last_output.logits_dtype,
    );
    let taps_last = read_taps(&ctx, &stream, &model).expect("last logits taps");
    assert_taps_valid(&taps_last, RAW_PROMPT.len(), hidden);
    // The m=1 GEMV path and the tiled prefill GEMM accumulate f32 in
    // different orders, so last-row logits differ by a few ulps.
    assert!(
        max_abs_diff(
            &last_logits,
            &prefill.logits[(RAW_PROMPT.len() - 1) * VOCAB_SIZE..],
            "forward_last_logits vs full prefill"
        ) <= 2e-5
    );
    assert!(max_abs_diff(&taps1.data, &taps_last.data, "last logits taps") <= 2e-5);

    // Chunked prefill: tap rows for the second chunk match the one-shot rows.
    model
        .reset_state_slot(&ctx, &stream, 0)
        .expect("reset state slot");
    let first_chunk = run_segment(&ctx, &stream, &mut model, 0, &RAW_PROMPT[..2], 2, 2);
    let first_taps = first_chunk.taps.expect("first chunk taps");
    assert_taps_valid(&first_taps, 2, hidden);
    let second_chunk = run_segment(&ctx, &stream, &mut model, 2, &RAW_PROMPT[2..], 4, 2);
    let second_taps = second_chunk.taps.expect("second chunk taps");
    assert_taps_valid(&second_taps, 2, hidden);
    for tap_slot in 0..TAP_LAYERS.len() {
        let full_base = (tap_slot * RAW_PROMPT.len() + 2) * hidden;
        let chunk_base = tap_slot * 2 * hidden;
        let diff = max_abs_diff(
            &second_taps.data[chunk_base..chunk_base + 2 * hidden],
            &taps1.data[full_base..full_base + 2 * hidden],
            &format!("chunked tap slot {tap_slot}"),
        );
        assert!(diff <= 1e-4, "chunked tap slot {tap_slot} diff {diff:.6e}");
    }

    // Single-token decode captures one tap row.
    model
        .reset_state_slot(&ctx, &stream, 0)
        .expect("reset state slot");
    let prefill_again = run_segment(
        &ctx,
        &stream,
        &mut model,
        0,
        &RAW_PROMPT,
        RAW_PROMPT.len() as u32,
        RAW_PROMPT.len() as u32,
    );
    let next_token = argmax_row(&prefill_again.logits[(RAW_PROMPT.len() - 1) * VOCAB_SIZE..]).0;
    let decode = run_segment(
        &ctx,
        &stream,
        &mut model,
        4,
        &[u32::try_from(next_token).expect("next token")],
        5,
        1,
    );
    assert_eq!(decode.logits.len(), VOCAB_SIZE);
    let decode_taps = decode.taps.expect("decode taps");
    assert_taps_valid(&decode_taps, 1, hidden);

    // Growing workspace reallocates taps at the new token capacity.
    model
        .reset_state_slot(&ctx, &stream, 0)
        .expect("reset state slot");
    let grow_prompt = [1_u32, 100, 200, 300, 400, 500, 600, 700];
    let grown = run_segment(
        &ctx,
        &stream,
        &mut model,
        0,
        &grow_prompt,
        grow_prompt.len() as u32,
        grow_prompt.len() as u32,
    );
    let grown_taps = grown.taps.expect("grown taps");
    assert_taps_valid(&grown_taps, grow_prompt.len(), hidden);
    let expected_bytes =
        u64::try_from(TAP_LAYERS.len() * grow_prompt.len() * hidden * 4).expect("grown tap bytes");
    assert_eq!(
        grown_taps.buffer_len, expected_bytes,
        "tap buffer should be resized with workspace token capacity"
    );
    println!("tap dense prefill/chunked/decode/grow checks passed");
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and mini-qwen4-moe-160m model/checkpoint"]
fn qwen4_taps_quantized_and_gguf_capture() {
    let plugin_path = require_plugin_path();
    let model_dir = resolve_model_dir();
    let config =
        Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("parse mini config");
    let hidden = config.hidden_size;
    let reader = WeightReader::open(&model_dir.join("model.safetensors"))
        .expect("open mini model.safetensors");
    let plugin = Plugin::load(&plugin_path).expect("load kestrel-backend-cpu plugin");
    let ctx = plugin.open_context(0).expect("open backend context");
    let stream = ctx.create_stream().expect("create stream");

    let mut quant_model = Qwen4Model::load(
        &ctx,
        &stream,
        config.clone(),
        &reader,
        Qwen4LoadConfig {
            compute_dtype: KESTREL_DTYPE_F32,
            max_context: MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: NUM_KV_BLOCKS,
            active_state_slots: STATE_SLOTS,
            prefix_state_slots: 0,
            options: Qwen4LoadOptions {
                dense: Qwen4WeightQuant::W8PerChannel,
                experts: Qwen4WeightQuant::W4Group32,
            },
            offload: None,
            kv_tier: None,
        },
    )
    .expect("load quantized Qwen4Model");
    quant_model
        .enable_tap_capture(&TAP_LAYERS)
        .expect("enable quant taps");
    let quant = run_segment(
        &ctx,
        &stream,
        &mut quant_model,
        0,
        &RAW_PROMPT,
        RAW_PROMPT.len() as u32,
        RAW_PROMPT.len() as u32,
    );
    let quant_taps = quant.taps.expect("quantized taps");
    assert_taps_valid(&quant_taps, RAW_PROMPT.len(), hidden);
    let quant_argmax = argmax_row(&quant.logits[(RAW_PROMPT.len() - 1) * VOCAB_SIZE..]).0;
    assert_eq!(quant_argmax, 823, "quantized raw prompt argmax");

    let temp = TempDir::new("taps");
    fs::copy(model_dir.join("config.json"), temp.path.join("config.json"))
        .expect("copy config.json");
    let stats = write_qwen4_gguf(
        &model_dir,
        &temp.path.join("model.gguf"),
        FixtureLayout::Merged,
    )
    .expect("write qwen4exp GGUF fixture");
    assert!(stats.tensor_count > 0);
    assert!(stats.payload_bytes > 0);
    let gguf_reader = WeightReader::open(&temp.path).expect("open GGUF fixture directory");
    assert!(gguf_reader.is_gguf());
    let mut gguf_model = Qwen4Model::load(
        &ctx,
        &stream,
        config,
        &gguf_reader,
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
    .expect("load Qwen4Model from GGUF");
    gguf_model
        .enable_tap_capture(&TAP_LAYERS)
        .expect("enable gguf taps");
    let gguf = run_segment(
        &ctx,
        &stream,
        &mut gguf_model,
        0,
        &RAW_PROMPT,
        RAW_PROMPT.len() as u32,
        RAW_PROMPT.len() as u32,
    );
    let gguf_taps = gguf.taps.expect("gguf taps");
    assert_taps_valid(&gguf_taps, RAW_PROMPT.len(), hidden);
    let gguf_argmax = argmax_row(&gguf.logits[(RAW_PROMPT.len() - 1) * VOCAB_SIZE..]).0;
    assert_eq!(gguf_argmax, 823, "GGUF raw prompt argmax");
    println!("quantized and GGUF tap capture passed");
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
            "kestrel-qwen4-taps-{tag}-{}-{nanos}",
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
