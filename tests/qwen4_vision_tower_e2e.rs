// SPDX-License-Identifier: Apache-2.0

//! Vision tower golden tests against a naive host FP64 reference.

#[allow(
    dead_code,
    reason = "Each integration binary uses a subset of the shared fixture"
)]
mod vision_fixture;

use kestrel_backend::{Context, Plugin, Stream};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_model_qwen4::Qwen4LoadConfig;
use kestrel_model_qwen4::qwen4::{
    Qwen4LoadOptions, Qwen4Model, VisionRuntime, estimate_qwen4_weight_bytes, load_vision_weights,
};
use kestrel_weights::{WeightReader, decode_to_f32};

use vision_fixture::{
    TempDir, available_plugin_path, naive_vision_forward, test_image, tiny_config, write_model_dir,
    write_model_dir_with_vision_prefix,
};

fn read_rows(
    ctx: &Context,
    stream: &Stream,
    buffer: &kestrel_backend::Buffer,
    count: usize,
) -> Vec<f32> {
    let mut bytes = vec![0u8; count * 4];
    ctx.copy_d2h(stream, buffer, 0, &mut bytes)
        .expect("copy buffer");
    decode_to_f32(&bytes, KESTREL_DTYPE_F32).expect("decode f32")
}

#[test]
fn vision_tower_matches_naive_fp64_reference_and_repeats_images() {
    let Some(plugin_path) = available_plugin_path() else {
        println!("skip: ref backend plugin not built");
        return;
    };
    let dir = TempDir::new("tower-golden");
    let config = write_model_dir(dir.path(), true);
    let vision_config = config.vision.clone().expect("vision config");
    let plugin = Plugin::load(&plugin_path).expect("load plugin");
    let ctx = plugin.open_context(0).expect("context");
    let stream = ctx.create_stream().expect("stream");
    let reader = WeightReader::open(dir.path()).expect("open model reader");
    let model = Qwen4Model::load(
        &ctx,
        &stream,
        config.clone(),
        &reader,
        Qwen4LoadConfig {
            compute_dtype: KESTREL_DTYPE_F32,
            max_context: 64,
            block_size: 16,
            num_kv_blocks: 16,
            active_state_slots: 1,
            prefix_state_slots: 0,
            options: Qwen4LoadOptions::default(),
            offload: None,
            kv_tier: None,
        },
    )
    .expect("load model");
    assert!(model.has_vision_tower());

    let image = test_image(4, 4, 1);
    let output = model
        .encode_vision_images(&ctx, &stream, std::slice::from_ref(&image))
        .expect("encode image");
    let expected = naive_vision_forward(&vision_config, &image);
    assert_eq!(output.text_hidden, vision_config.out_hidden_size);
    assert_eq!(expected.len(), output.rows * output.text_hidden);
    assert_eq!(output.rows, 64, "4x4 image merges to 8x8=64 tokens");
    let actual = read_rows(
        &ctx,
        &stream,
        &output.buffer,
        output.rows * output.text_hidden,
    );
    let mut max_diff = 0.0f64;
    for (index, (&actual, &expected)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (f64::from(actual) - expected).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        assert!(
            diff < 5e-3,
            "tower mismatch at index {index}: actual {actual} expected {expected} (max diff {max_diff})"
        );
    }
    println!("vision tower max abs diff vs FP64 reference: {max_diff}");

    let output_pair = model
        .encode_vision_images(&ctx, &stream, &[image.clone(), image.clone()])
        .expect("encode repeated image");
    assert_eq!(output_pair.rows, 128);
    let rows = read_rows(
        &ctx,
        &stream,
        &output_pair.buffer,
        output_pair.rows * output_pair.text_hidden,
    );
    let half = output_pair.rows / 2 * output_pair.text_hidden;
    for (index, (&left, &right)) in rows[..half].iter().zip(rows[half..].iter()).enumerate() {
        assert!(
            (left - right).abs() < 1e-6,
            "repeated image row mismatch at {index}: {left} vs {right}"
        );
    }
}

#[test]
fn missing_vision_ops_extension_fails_closed() {
    let Some(plugin_path) = available_plugin_path() else {
        println!("skip: ref backend plugin not built");
        return;
    };
    let dir = TempDir::new("tower-no-ops");
    let config = write_model_dir(dir.path(), true);
    let vision_config = config.vision.clone().expect("vision config");
    let plugin = Plugin::load(&plugin_path).expect("load plugin");
    let ctx = plugin.open_context(0).expect("context");
    let stream = ctx.create_stream().expect("stream");
    let reader = WeightReader::open(dir.path()).expect("open model reader");
    let weights = load_vision_weights(&ctx, &stream, &reader, &vision_config, KESTREL_DTYPE_F32, 4)
        .expect("load vision weights")
        .expect("vision tower present");
    let runtime =
        VisionRuntime::new(vision_config, weights, None, KESTREL_DTYPE_F32, 4).expect("runtime");
    assert!(!runtime.extension_available());
    let image = test_image(4, 4, 2);
    let error = runtime
        .encode_images(&ctx, &stream, &[image])
        .expect_err("missing vision ops must fail");
    assert!(
        matches!(error, kestrel_model_qwen4::ModelError::Unsupported(_)),
        "unexpected error: {error}"
    );
    assert!(error.to_string().contains("kestrel.vision.ops"));
    // Silence unused helper lint only when tests are filtered.
    let _ = tiny_config();
}

#[test]
fn vision_weights_with_bare_visual_prefix_are_detected() {
    let Some(plugin_path) = available_plugin_path() else {
        println!("skip: ref backend plugin not built");
        return;
    };
    let dir = TempDir::new("tower-visual-prefix");
    let config = write_model_dir_with_vision_prefix(dir.path(), true, "visual");
    let plugin = Plugin::load(&plugin_path).expect("load plugin");
    let ctx = plugin.open_context(0).expect("context");
    let stream = ctx.create_stream().expect("stream");
    let reader = WeightReader::open(dir.path()).expect("open model reader");
    let model = Qwen4Model::load(
        &ctx,
        &stream,
        config,
        &reader,
        Qwen4LoadConfig {
            compute_dtype: KESTREL_DTYPE_F32,
            max_context: 64,
            block_size: 16,
            num_kv_blocks: 16,
            active_state_slots: 1,
            prefix_state_slots: 0,
            options: Qwen4LoadOptions::default(),
            offload: None,
            kv_tier: None,
        },
    )
    .expect("load model with bare visual. prefix");
    assert!(model.has_vision_tower());
    let image = test_image(4, 4, 8);
    let output = model
        .encode_vision_images(&ctx, &stream, &[image])
        .expect("encode");
    assert_eq!(output.rows, 64);
}

#[test]
fn planning_weight_estimate_includes_vision_tower_weights() {
    let text_dir = TempDir::new("estimate-text");
    let text_config = write_model_dir(text_dir.path(), false);
    let vision_dir = TempDir::new("estimate-vision");
    let vision_config = write_model_dir(vision_dir.path(), true);
    let text_reader = WeightReader::open(text_dir.path()).expect("text reader");
    let vision_reader = WeightReader::open(vision_dir.path()).expect("vision reader");
    let without = estimate_qwen4_weight_bytes(
        &text_config,
        &text_reader,
        Qwen4LoadOptions::default(),
        KESTREL_DTYPE_F32,
        64,
    )
    .expect("text estimate");
    let with = estimate_qwen4_weight_bytes(
        &vision_config,
        &vision_reader,
        Qwen4LoadOptions::default(),
        KESTREL_DTYPE_F32,
        64,
    )
    .expect("vision estimate");
    assert!(
        with > without,
        "vision weights must increase planner estimate: with={with} without={without}"
    );
    let delta = with - without;
    // Dense prepared vision linears (F32) + compute-dtype norm/bias buffers.
    let vision = vision_config.vision.as_ref().expect("vision config");
    let h = vision.hidden_size as u64;
    let inter = vision.intermediate_size as u64;
    let patch_dim = vision.patch_dim() as u64;
    let merged_dim = vision.merged_dim() as u64;
    let projector = 32u64;
    let linears = h * patch_dim
        + (vision.depth as u64) * (3 * h * h + h * h + inter * h + h * inter)
        + projector * merged_dim
        + vision.out_hidden_size as u64 * projector;
    let biases = h
        + (vision.depth as u64) * (9 * h + inter)
        + 2 * h
        + projector
        + vision.out_hidden_size as u64;
    let expected = (linears + biases) * 4;
    assert_eq!(
        delta, expected,
        "vision planner estimate must match prepared bytes"
    );
}
