// SPDX-License-Identifier: Apache-2.0

//! End-to-end checks for Qwen4 per-slot recurrent-state snapshot/restore
//! rollback in dense and QSA modes on the mini checkpoint.

use kestrel_model_qwen4::Qwen4LoadConfig;
use std::path::PathBuf;

use kestrel_backend::{Context, Plugin, Stream};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_model_qwen4::{Qwen4ForwardInput, Qwen4ForwardOutput, Qwen4Model, Qwen4TextConfig};
use kestrel_weights::{WeightReader, decode_to_f32, dtype_size_bytes};

const BLOCK_SIZE: usize = 16;
const STATE_SLOTS: usize = 1;
const VOCAB_SIZE: usize = 6400;
const LOGIT_TOLERANCE: f64 = 1e-4;
const TAP_LAYERS: [usize; 4] = [1, 5, 9, 11];
const DENSE_MAX_CONTEXT: usize = 128;
const DENSE_NUM_KV_BLOCKS: usize = 32;
const DENSE_MAX_BLOCKS: usize = 4;
const DENSE_BLOCK_TABLE: [i32; 4] = [0, 1, 2, 3];
const QSA_MAX_CONTEXT: usize = 1024;
const QSA_NUM_KV_BLOCKS: usize = 128;
const QSA_MAX_BLOCKS: usize = 64;
const RAW_PROMPT: [u32; 4] = [1, 100, 200, 300];
const QSA_PROMPT_LEN: usize = 40;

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

fn read_taps(ctx: &Context, stream: &Stream, model: &Qwen4Model) -> Option<Vec<f32>> {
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
    Some(decode_to_f32(&bytes, taps.dtype).expect("decode taps"))
}

struct SegmentResult {
    logits: Vec<f32>,
    taps: Option<Vec<f32>>,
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
    block_table: &[i32],
    max_blocks_per_seq: usize,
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
                block_table,
                max_blocks_per_seq,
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

fn load_model(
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
fn qwen4_rollback_dense_matches_fresh_state() {
    let plugin_path = require_plugin_path();
    let model_dir = resolve_model_dir();
    let config =
        Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("parse mini config");
    let reader = WeightReader::open(&model_dir.join("model.safetensors"))
        .expect("open mini model.safetensors");
    let plugin = Plugin::load(&plugin_path).expect("load kestrel-backend-cpu plugin");
    let ctx = plugin.open_context(0).expect("open backend context");
    let stream = ctx.create_stream().expect("create stream");
    let mut model = load_model(
        &ctx,
        &stream,
        config,
        &reader,
        DENSE_MAX_CONTEXT,
        DENSE_NUM_KV_BLOCKS,
    );

    assert!(
        model.restore_state_slot(&ctx, &stream, 0).is_err(),
        "restore before snapshot must fail"
    );
    assert!(
        model.snapshot_state_slot(&ctx, &stream, 1).is_err(),
        "snapshot out of range must fail"
    );

    let prompt_len = RAW_PROMPT.len() as u32;
    let prefill = run_segment(
        &ctx,
        &stream,
        &mut model,
        0,
        &RAW_PROMPT,
        prompt_len,
        prompt_len,
        &DENSE_BLOCK_TABLE,
        DENSE_MAX_BLOCKS,
    );
    let prefill_last = &prefill.logits[(RAW_PROMPT.len() - 1) * VOCAB_SIZE..];
    let token_a = u32::try_from(argmax_row(prefill_last).0).expect("argmax token");
    let token_b = 1000_u32;

    model
        .snapshot_state_slot(&ctx, &stream, 0)
        .expect("snapshot state slot");
    let verify_tokens = [token_a, 300, 400, 500, 600, 700, 800, 900];
    let verify_first = run_segment(
        &ctx,
        &stream,
        &mut model,
        4,
        &verify_tokens,
        12,
        8,
        &DENSE_BLOCK_TABLE,
        DENSE_MAX_BLOCKS,
    );
    assert_eq!(verify_first.logits.len(), 8 * VOCAB_SIZE);

    model
        .restore_state_slot(&ctx, &stream, 0)
        .expect("restore state slot");
    let verify_second = run_segment(
        &ctx,
        &stream,
        &mut model,
        4,
        &verify_tokens,
        12,
        8,
        &DENSE_BLOCK_TABLE,
        DENSE_MAX_BLOCKS,
    );
    let repeat_diff = max_abs_diff(
        &verify_first.logits,
        &verify_second.logits,
        "verify block rollback repeat",
    );
    assert!(
        repeat_diff <= LOGIT_TOLERANCE,
        "verify repeat diff {repeat_diff:.6e} exceeds {LOGIT_TOLERANCE}"
    );

    model
        .restore_state_slot(&ctx, &stream, 0)
        .expect("restore state slot");
    let restored_a = run_segment(
        &ctx,
        &stream,
        &mut model,
        4,
        &[token_a],
        5,
        1,
        &DENSE_BLOCK_TABLE,
        DENSE_MAX_BLOCKS,
    );
    model
        .restore_state_slot(&ctx, &stream, 0)
        .expect("restore state slot");
    let restored_b = run_segment(
        &ctx,
        &stream,
        &mut model,
        4,
        &[token_b],
        5,
        1,
        &DENSE_BLOCK_TABLE,
        DENSE_MAX_BLOCKS,
    );
    let token_diff = max_abs_diff(
        &restored_a.logits,
        &restored_b.logits,
        "different token logits",
    );
    assert!(
        token_diff > 1e-4,
        "different tokens produced identical logits"
    );
    assert!(
        max_abs_diff(
            &restored_a.logits,
            &verify_first.logits[..VOCAB_SIZE],
            "restored decode vs verify first row"
        ) <= 1e-3
    );

    // Fresh reference: reset, prefill, then decode the same tokens.
    model
        .reset_state_slot(&ctx, &stream, 0)
        .expect("reset state slot");
    assert!(
        model.restore_state_slot(&ctx, &stream, 0).is_err(),
        "reset must invalidate snapshot"
    );
    let fresh_prefill = run_segment(
        &ctx,
        &stream,
        &mut model,
        0,
        &RAW_PROMPT,
        prompt_len,
        prompt_len,
        &DENSE_BLOCK_TABLE,
        DENSE_MAX_BLOCKS,
    );
    assert!(
        max_abs_diff(
            &fresh_prefill.logits,
            &prefill.logits,
            "fresh prefill repeat"
        ) <= 1e-6
    );
    let fresh_a = run_segment(
        &ctx,
        &stream,
        &mut model,
        4,
        &[token_a],
        5,
        1,
        &DENSE_BLOCK_TABLE,
        DENSE_MAX_BLOCKS,
    );
    model
        .reset_state_slot(&ctx, &stream, 0)
        .expect("reset state slot");
    let _ = run_segment(
        &ctx,
        &stream,
        &mut model,
        0,
        &RAW_PROMPT,
        prompt_len,
        prompt_len,
        &DENSE_BLOCK_TABLE,
        DENSE_MAX_BLOCKS,
    );
    let fresh_b = run_segment(
        &ctx,
        &stream,
        &mut model,
        4,
        &[token_b],
        5,
        1,
        &DENSE_BLOCK_TABLE,
        DENSE_MAX_BLOCKS,
    );
    let diff_a = max_abs_diff(&restored_a.logits, &fresh_a.logits, "restored vs fresh A");
    let diff_b = max_abs_diff(&restored_b.logits, &fresh_b.logits, "restored vs fresh B");
    assert!(
        diff_a <= LOGIT_TOLERANCE,
        "restored A differs by {diff_a:.6e}"
    );
    assert!(
        diff_b <= LOGIT_TOLERANCE,
        "restored B differs by {diff_b:.6e}"
    );
    println!("dense rollback snapshot/restore passed");
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and mini-qwen4-moe-160m model/checkpoint"]
fn qwen4_rollback_qsa_verify_chunk_and_taps() {
    let plugin_path = require_plugin_path();
    let model_dir = resolve_model_dir();
    let config =
        Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("parse mini config");
    assert!(
        config.qsa_enabled(QSA_MAX_CONTEXT),
        "mini config must enable QSA at max_context {QSA_MAX_CONTEXT}"
    );
    let hidden = config.hidden_size;
    let reader = WeightReader::open(&model_dir.join("model.safetensors"))
        .expect("open mini model.safetensors");
    let plugin = Plugin::load(&plugin_path).expect("load kestrel-backend-cpu plugin");
    let ctx = plugin.open_context(0).expect("open backend context");
    let stream = ctx.create_stream().expect("create stream");
    let block_table: Vec<i32> = (0..QSA_MAX_BLOCKS as i32).collect();
    let mut model = Qwen4Model::load(
        &ctx,
        &stream,
        config,
        &reader,
        Qwen4LoadConfig {
            compute_dtype: KESTREL_DTYPE_F32,
            max_context: QSA_MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: QSA_NUM_KV_BLOCKS,
            active_state_slots: STATE_SLOTS,
            prefix_state_slots: 1,
            options: kestrel_model_qwen4::Qwen4LoadOptions::for_reader(&reader),
            offload: None,
            kv_tier: None,
        },
    )
    .expect("load Qwen4Model with prefix slots");
    model
        .enable_tap_capture(&TAP_LAYERS)
        .expect("enable QSA taps");

    let prompt: Vec<u32> = (0..QSA_PROMPT_LEN)
        .map(|index| u32::try_from(1 + (index * 37) % 6399).expect("prompt token"))
        .collect();
    let prompt_len = u32::try_from(prompt.len()).expect("prompt length");
    let prefill = run_segment(
        &ctx,
        &stream,
        &mut model,
        0,
        &prompt,
        prompt_len,
        prompt_len,
        &block_table,
        QSA_MAX_BLOCKS,
    );
    let prefill_last = &prefill.logits[(prompt.len() - 1) * VOCAB_SIZE..];
    let token_a = u32::try_from(argmax_row(prefill_last).0).expect("argmax token");
    let prefill_taps = prefill.taps.expect("QSA prefill taps");
    assert_eq!(prefill_taps.len(), TAP_LAYERS.len() * prompt.len() * hidden);
    assert!(prefill_taps.iter().all(|value| value.is_finite()));

    model
        .snapshot_state_slot(&ctx, &stream, 0)
        .expect("snapshot QSA slot");
    model
        .copy_state_slot(&ctx, &stream, 0, 1)
        .expect("copy QSA slot to prefix slot");
    let verify_tokens = [token_a, 123, 456, 789, 321, 654, 987, 111];
    let verify_len = u32::try_from(verify_tokens.len()).expect("verify length");
    let verify_start = prompt_len;
    let verify_seq_len = prompt_len + verify_len;
    let verify_first = run_segment(
        &ctx,
        &stream,
        &mut model,
        verify_start,
        &verify_tokens,
        verify_seq_len,
        verify_len,
        &block_table,
        QSA_MAX_BLOCKS,
    );
    assert_eq!(verify_first.logits.len(), verify_tokens.len() * VOCAB_SIZE);
    let verify_taps = verify_first.taps.expect("QSA verify taps");
    assert_eq!(
        verify_taps.len(),
        TAP_LAYERS.len() * verify_tokens.len() * hidden
    );

    model
        .restore_state_slot(&ctx, &stream, 0)
        .expect("restore QSA slot");
    let verify_second = run_segment(
        &ctx,
        &stream,
        &mut model,
        verify_start,
        &verify_tokens,
        verify_seq_len,
        verify_len,
        &block_table,
        QSA_MAX_BLOCKS,
    );
    let repeat_diff = max_abs_diff(
        &verify_first.logits,
        &verify_second.logits,
        "QSA verify block rollback repeat",
    );
    assert!(
        repeat_diff <= LOGIT_TOLERANCE,
        "QSA verify repeat diff {repeat_diff:.6e} exceeds {LOGIT_TOLERANCE}"
    );
    let taps_second = verify_second.taps.expect("QSA verify taps repeat");
    assert!(max_abs_diff(&verify_taps, &taps_second, "QSA verify taps repeat") <= 1e-6);

    model
        .restore_state_slot(&ctx, &stream, 0)
        .expect("restore QSA slot");
    let restored_decode = run_segment(
        &ctx,
        &stream,
        &mut model,
        verify_start,
        &[token_a],
        prompt_len + 1,
        1,
        &block_table,
        QSA_MAX_BLOCKS,
    );

    model
        .reset_state_slot(&ctx, &stream, 0)
        .expect("reset QSA slot");
    let fresh_prefill = run_segment(
        &ctx,
        &stream,
        &mut model,
        0,
        &prompt,
        prompt_len,
        prompt_len,
        &block_table,
        QSA_MAX_BLOCKS,
    );
    let prefill_diff = max_abs_diff(
        &fresh_prefill.logits,
        &prefill.logits,
        "QSA fresh prefill repeat",
    );
    assert!(
        prefill_diff <= LOGIT_TOLERANCE,
        "QSA prefill repeat diff {prefill_diff:.6e}"
    );
    let fresh_decode = run_segment(
        &ctx,
        &stream,
        &mut model,
        verify_start,
        &[token_a],
        prompt_len + 1,
        1,
        &block_table,
        QSA_MAX_BLOCKS,
    );
    let decode_diff = max_abs_diff(
        &restored_decode.logits,
        &fresh_decode.logits,
        "QSA restored vs fresh decode",
    );
    assert!(
        decode_diff <= LOGIT_TOLERANCE,
        "QSA restored decode differs by {decode_diff:.6e}"
    );
    let row0_diff = max_abs_diff(
        &restored_decode.logits,
        &verify_first.logits[..VOCAB_SIZE],
        "QSA decode vs verify first row",
    );
    assert!(
        row0_diff <= 1e-2,
        "QSA verify first row differs from restore path by {row0_diff:.6e}"
    );

    model
        .reset_state_slot(&ctx, &stream, 0)
        .expect("reset before prefix restore");
    model
        .copy_state_slot(&ctx, &stream, 1, 0)
        .expect("restore QSA slot from prefix slot");
    let prefix_decode = run_segment(
        &ctx,
        &stream,
        &mut model,
        verify_start,
        &[token_a],
        prompt_len + 1,
        1,
        &block_table,
        QSA_MAX_BLOCKS,
    );
    let prefix_diff = max_abs_diff(
        &restored_decode.logits,
        &prefix_decode.logits,
        "QSA prefix copy decode",
    );
    assert!(
        prefix_diff <= LOGIT_TOLERANCE,
        "QSA prefix copy decode differs by {prefix_diff:.6e}"
    );
    println!("QSA rollback and taps passed");
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and mini-qwen4-moe-160m model/checkpoint"]
fn qwen4_prefix_slots_copy_and_active_validation() {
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
            max_context: DENSE_MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: DENSE_NUM_KV_BLOCKS,
            active_state_slots: 1,
            prefix_state_slots: 1,
            options: kestrel_model_qwen4::Qwen4LoadOptions::for_reader(&reader),
            offload: None,
            kv_tier: None,
        },
    )
    .expect("load Qwen4Model with prefix slots");
    assert_eq!(model.state_slots(), 1);
    assert_eq!(model.active_state_slots(), 1);
    assert_eq!(model.prefix_state_slots(), 1);
    assert_eq!(model.total_state_slots(), 2);

    for (src, dst) in [(0_usize, 2_usize), (2, 0), (usize::MAX, 0), (0, usize::MAX)] {
        assert!(
            model.copy_state_slot(&ctx, &stream, src, dst).is_err(),
            "copy {src}->{dst} out of range must fail"
        );
    }
    assert!(
        model.snapshot_state_slot(&ctx, &stream, 1).is_err(),
        "snapshot prefix slot must fail"
    );
    assert!(
        model.restore_state_slot(&ctx, &stream, 1).is_err(),
        "restore prefix slot must fail"
    );
    assert!(
        model.reset_state_slot(&ctx, &stream, 1).is_err(),
        "reset prefix slot must fail"
    );

    let prefix_input = Qwen4ForwardInput {
        token_ids: &[1],
        positions: &[0],
        slot_mapping: &[0],
        block_table: &DENSE_BLOCK_TABLE,
        max_blocks_per_seq: DENSE_MAX_BLOCKS,
        seq_lens: &[1],
        query_lens: &[1],
        seq_slots: &[1],
    };
    assert!(
        model.forward(&ctx, &stream, &prefix_input).is_err(),
        "forward must reject a prefix state slot"
    );

    let prompt_len = RAW_PROMPT.len() as u32;
    let prefill = run_segment(
        &ctx,
        &stream,
        &mut model,
        0,
        &RAW_PROMPT,
        prompt_len,
        prompt_len,
        &DENSE_BLOCK_TABLE,
        DENSE_MAX_BLOCKS,
    );
    let prefill_last = &prefill.logits[(RAW_PROMPT.len() - 1) * VOCAB_SIZE..];
    let token_a = u32::try_from(argmax_row(prefill_last).0).expect("argmax token");
    let verify_tokens = [token_a, 300, 400, 500, 600, 700, 800, 900];

    model
        .snapshot_state_slot(&ctx, &stream, 0)
        .expect("snapshot active slot");
    model
        .copy_state_slot(&ctx, &stream, 0, 1)
        .expect("copy active slot to prefix slot");
    model
        .restore_state_slot(&ctx, &stream, 0)
        .expect("copying active slot must preserve its snapshot");
    let first = run_segment(
        &ctx,
        &stream,
        &mut model,
        4,
        &verify_tokens,
        12,
        8,
        &DENSE_BLOCK_TABLE,
        DENSE_MAX_BLOCKS,
    );

    model
        .snapshot_state_slot(&ctx, &stream, 0)
        .expect("snapshot before overwrite");
    model
        .copy_state_slot(&ctx, &stream, 1, 0)
        .expect("copy prefix slot to active slot");
    assert!(
        model.restore_state_slot(&ctx, &stream, 0).is_err(),
        "copy into active slot must invalidate rollback snapshot"
    );

    model
        .reset_state_slot(&ctx, &stream, 0)
        .expect("reset active slot");
    model
        .copy_state_slot(&ctx, &stream, 1, 0)
        .expect("restore active slot from prefix slot");
    let second = run_segment(
        &ctx,
        &stream,
        &mut model,
        4,
        &verify_tokens,
        12,
        8,
        &DENSE_BLOCK_TABLE,
        DENSE_MAX_BLOCKS,
    );
    let diff = max_abs_diff(
        &first.logits,
        &second.logits,
        "prefix slot copy verify repeat",
    );
    assert!(
        diff <= LOGIT_TOLERANCE,
        "prefix slot copy diff {diff:.6e} exceeds {LOGIT_TOLERANCE}"
    );
    println!("prefix slot copy and active validation passed");
}
