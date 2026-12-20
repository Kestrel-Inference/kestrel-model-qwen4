// SPDX-License-Identifier: Apache-2.0

//! Synthetic tiny Qwen4 vision-tower engine tests: media prefill parity,
//! repeated images, text-only invariance, prefix bypass and DFlash2 fallback.

#[allow(
    dead_code,
    reason = "Each integration binary uses a subset of the shared fixture"
)]
mod dflash2_fixture;
#[allow(
    dead_code,
    reason = "Each integration binary uses a subset of the shared fixture"
)]
mod vision_fixture;

use std::fs;
use std::path::Path;

use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_engine::{
    EngineError, FinishReason, GenerateOutput, GenerateRequest, RequestMedia, SamplingParams,
};
use kestrel_model_protocol::fnv1a_64_rgb_image;
use kestrel_model_qwen4::{Qwen4Engine, Qwen4EngineConfig};
use kestrel_vision::RgbImage;
use vision_fixture::{
    IMAGE_PAD_ID, TempDir, VISION_END_ID, VISION_START_ID, available_plugin_path, test_image,
    tiny_config, write_model_dir,
};

const MAX_CONTEXT: usize = 256;
const MAX_SEQUENCES: usize = 2;
const BLOCK_SIZE: usize = 16;
const KV_BLOCKS: usize = 64;

fn engine_config(
    prefill_chunk_tokens: usize,
    prefix_state_slots: usize,
    dflash2_model_dir: Option<std::path::PathBuf>,
) -> Qwen4EngineConfig {
    Qwen4EngineConfig {
        max_context: MAX_CONTEXT,
        max_sequences: MAX_SEQUENCES,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(KV_BLOCKS),
        dflash2_model_dir,
        prefill_chunk_tokens,
        prefix_state_slots,
        radix_eviction_policy: Default::default(),
        hybrid_checkpoints_level: Default::default(),
        post_load_vram_reserve_bytes: 0,
        runtime: Default::default(),
    }
}

fn load_engine(plugin_path: &Path, model_dir: &Path, config: Qwen4EngineConfig) -> Qwen4Engine {
    Qwen4Engine::load(plugin_path, model_dir, config)
        .unwrap_or_else(|error| panic!("load engine from {}: {error}", model_dir.display()))
}

fn media_request(images: &[RgbImage], max_new_tokens: usize) -> GenerateRequest {
    let config = tiny_config();
    let vision = config.vision.as_ref().expect("vision config");
    let mut prompt = vec![1u32, 2, 3];
    let mut media = Vec::with_capacity(images.len());
    for (index, image) in images.iter().enumerate() {
        let width = u32::try_from(image.width).expect("width u32");
        let height = u32::try_from(image.height).expect("height u32");
        let grid = vision.plan_grid(width, height).expect("plan grid");
        let token_count = grid.merged_h * grid.merged_w;
        let token_offset = prompt.len() + 1;
        prompt.push(VISION_START_ID);
        prompt.extend(std::iter::repeat_n(IMAGE_PAD_ID, token_count));
        prompt.push(VISION_END_ID);
        let token_offset_u32 = u32::try_from(token_offset).expect("token offset u32");
        let token_count_u32 = u32::try_from(token_count).expect("token count u32");
        media.push(RequestMedia {
            media_index: index as u32,
            kind: 0,
            width,
            height,
            frame_count: 1,
            content_hash: fnv1a_64_rgb_image(width, height, &image.data),
            grid_t: 1,
            grid_h: u32::try_from(grid.merged_h).expect("grid_h u32"),
            grid_w: u32::try_from(grid.merged_w).expect("grid_w u32"),
            token_offset: token_offset_u32,
            token_count: token_count_u32,
            pixels: image.data.clone(),
            visual_token_positions: (token_offset_u32..token_offset_u32 + token_count_u32)
                .collect(),
        });
    }
    prompt.extend_from_slice(&[4u32, 5, 6]);
    GenerateRequest {
        prompt,
        max_new_tokens,
        sampling: SamplingParams::greedy(),
        stop_tokens: Vec::new(),
        session_id: 0,
        thinking_budget: None,
        media,
    }
}

fn text_request(prompt: &[u32], max_new_tokens: usize) -> GenerateRequest {
    GenerateRequest {
        prompt: prompt.to_vec(),
        max_new_tokens,
        sampling: SamplingParams::greedy(),
        stop_tokens: Vec::new(),
        session_id: 0,
        thinking_budget: None,
        media: Vec::new(),
    }
}

fn single_output(engine: &mut Qwen4Engine, request: &GenerateRequest) -> GenerateOutput {
    let mut outputs = engine
        .generate_batch(std::slice::from_ref(request))
        .expect("generate media request");
    assert_eq!(outputs.len(), 1);
    outputs.remove(0)
}

fn assert_single_parity(label: &str, left: &GenerateOutput, right: &GenerateOutput) {
    assert_eq!(left.tokens, right.tokens, "{label}: tokens");
    assert_eq!(left.finish_reason, right.finish_reason, "{label}: finish");
}

#[test]
fn qwen4_engine_media_single_vs_chunked_repeated_and_text_only() {
    let Some(plugin_path) = available_plugin_path() else {
        println!("skip: ref backend plugin not built");
        return;
    };
    let dir = TempDir::new("media-engine");
    write_model_dir(dir.path(), true);
    let mut baseline = load_engine(&plugin_path, dir.path(), engine_config(0, 0, None));
    let mut chunked = load_engine(&plugin_path, dir.path(), engine_config(17, 0, None));

    let image = test_image(4, 4, 3);
    let request = media_request(std::slice::from_ref(&image), 5);
    let graph_before = (
        baseline.decode_graph_captures(),
        baseline.decode_graph_replays(),
    );
    let base_out = single_output(&mut baseline, &request);
    let graph_after = (
        baseline.decode_graph_captures(),
        baseline.decode_graph_replays(),
    );
    assert_eq!(
        graph_after, graph_before,
        "media decode must skip graph capture/replay"
    );
    let chunk_out = single_output(&mut chunked, &request);
    assert_single_parity("single vs chunked media", &base_out, &chunk_out);
    assert_eq!(base_out.tokens.len(), 5);
    assert_eq!(base_out.finish_reason, FinishReason::Length);

    // Repeated identical image in one prompt.
    let repeated = media_request(&[image.clone(), image.clone()], 4);
    let repeated_base = single_output(&mut baseline, &repeated);
    let repeated_chunk = single_output(&mut chunked, &repeated);
    assert_single_parity(
        "repeated image single vs chunked",
        &repeated_base,
        &repeated_chunk,
    );

    // Text-only outputs are identical with and without vision tower weights.
    let text_dir = TempDir::new("text-only");
    write_model_dir(text_dir.path(), false);
    let mut text_only = load_engine(&plugin_path, text_dir.path(), engine_config(0, 0, None));
    let text = text_request(&[1, 2, 3, 4, 5, 6], 5);
    let vision_text = single_output(&mut baseline, &text);
    let plain_text = single_output(&mut text_only, &text);
    assert_single_parity("text-only invariance", &vision_text, &plain_text);

    // Text-only chunked matches text-only unchunked on the vision checkpoint.
    let chunk_text = single_output(&mut chunked, &text);
    assert_single_parity("text-only chunked", &vision_text, &chunk_text);
}

#[test]
fn qwen4_engine_mixed_text_and_media_batch_matches_individual_runs() {
    let Some(plugin_path) = available_plugin_path() else {
        println!("skip: ref backend plugin not built");
        return;
    };
    let dir = TempDir::new("media-mixed-batch");
    write_model_dir(dir.path(), true);
    let mut batch_engine = load_engine(&plugin_path, dir.path(), engine_config(0, 0, None));
    let mut single_engine = load_engine(&plugin_path, dir.path(), engine_config(0, 0, None));

    let image = test_image(4, 4, 7);
    let requests = vec![
        media_request(std::slice::from_ref(&image), 4),
        text_request(&[1, 2, 3, 4, 5, 6], 4),
    ];
    let batch = batch_engine
        .generate_batch(&requests)
        .expect("mixed batch generate");
    assert_eq!(batch.len(), 2);
    let media_alone = single_output(&mut single_engine, &requests[0]);
    let text_alone = single_output(&mut single_engine, &requests[1]);
    assert_single_parity("mixed batch media vs alone", &batch[0], &media_alone);
    assert_single_parity("mixed batch text vs alone", &batch[1], &text_alone);

    // Mixed reversed order also works and matches.
    let reversed = vec![requests[1].clone(), requests[0].clone()];
    let batch_rev = batch_engine
        .generate_batch(&reversed)
        .expect("mixed reversed batch generate");
    assert_single_parity("mixed reversed text", &batch_rev[0], &text_alone);
    assert_single_parity("mixed reversed media", &batch_rev[1], &media_alone);

    // Two media requests with different post-merge grids produce different
    // per-sequence M-RoPE deltas; batch outputs match individual runs.
    let wide = test_image(8, 4, 9);
    let two_media = vec![
        media_request(std::slice::from_ref(&image), 4),
        media_request(std::slice::from_ref(&wide), 4),
    ];
    let two_batch = batch_engine
        .generate_batch(&two_media)
        .expect("two media batch generate");
    let first_alone = single_output(&mut single_engine, &two_media[0]);
    let second_alone = single_output(&mut single_engine, &two_media[1]);
    assert_single_parity("two media batch[0]", &two_batch[0], &first_alone);
    assert_single_parity("two media batch[1]", &two_batch[1], &second_alone);
}

#[test]
fn qwen4_engine_media_bypasses_prefix_cache() {
    let Some(plugin_path) = available_plugin_path() else {
        println!("skip: ref backend plugin not built");
        return;
    };
    let dir = TempDir::new("media-prefix");
    write_model_dir(dir.path(), true);
    let mut engine = load_engine(&plugin_path, dir.path(), engine_config(0, 2, None));
    let before = engine.prefix_cache_stats().expect("prefix cache stats");
    assert_eq!(before.hits, 0);
    assert_eq!(before.misses, 0);
    assert_eq!(before.cached_blocks, 0);

    let image = test_image(4, 4, 4);
    let request = media_request(std::slice::from_ref(&image), 4);
    let _ = single_output(&mut engine, &request);
    let after = engine.prefix_cache_stats().expect("prefix cache stats");
    assert_eq!(after.hits, 0, "media batch must not consult prefix cache");
    assert_eq!(
        after.misses, 0,
        "media batch must bypass prefix cache misses"
    );
    assert_eq!(
        after.cached_blocks, 0,
        "media batch must not publish prefix blocks"
    );

    // The same media request again must also remain a bypass.
    let _ = single_output(&mut engine, &request);
    let again = engine.prefix_cache_stats().expect("prefix cache stats");
    assert_eq!(again, after);

    // Text-only requests still use the prefix cache normally.
    let text = text_request(&[1, 2, 3, 4, 5, 6], 3);
    let _ = single_output(&mut engine, &text);
    let after_text = engine.prefix_cache_stats().expect("prefix cache stats");
    assert!(
        after_text.misses > after.misses
            || after_text.hits > after.hits
            || after_text.cached_blocks > 0,
        "text-only prefix path should update stats: {after_text:?}"
    );
}

#[test]
fn qwen4_engine_media_falls_back_from_dflash2_speculation() {
    let Some(plugin_path) = available_plugin_path() else {
        println!("skip: ref backend plugin not built");
        return;
    };
    let dir = TempDir::new("media-dflash");
    write_model_dir(dir.path(), true);
    let draft_dir = TempDir::new("media-draft");
    let spec = dflash2_fixture::draft_spec(&dir.path().join("config.json"));
    spec.write_safetensors(&draft_dir.path().join("model.safetensors"));
    fs::write(
        draft_dir.path().join("config.json"),
        spec.config_json().to_string(),
    )
    .expect("write draft config");

    let mut baseline = load_engine(&plugin_path, dir.path(), engine_config(0, 0, None));
    let mut candidate = load_engine(
        &plugin_path,
        dir.path(),
        engine_config(0, 0, Some(draft_dir.path().to_path_buf())),
    );
    assert!(candidate.dflash2_active());

    let image = test_image(4, 4, 5);
    let request = media_request(std::slice::from_ref(&image), 6);
    let base_out = single_output(&mut baseline, &request);
    let media_out = single_output(&mut candidate, &request);
    assert_single_parity("media DFlash2 fallback", &base_out, &media_out);
    let spec_stats = candidate.spec_stats();
    assert_eq!(spec_stats.draft_rounds, 0, "media batch must not draft");
    assert_eq!(spec_stats.draft_proposed, 0, "media batch must not propose");

    // Text-only requests still work on the speculative engine.
    let text = text_request(&[1, 2, 3, 4, 5, 6, 7, 8], 4);
    let base_text = single_output(&mut baseline, &text);
    let spec_text = single_output(&mut candidate, &text);
    assert_single_parity("post-media text speculative", &base_text, &spec_text);
}

#[test]
fn qwen4_engine_media_missing_tower_and_malformed_plans_fail_closed() {
    let Some(plugin_path) = available_plugin_path() else {
        println!("skip: ref backend plugin not built");
        return;
    };
    let text_dir = TempDir::new("media-no-tower");
    write_model_dir(text_dir.path(), false);
    let mut engine = load_engine(&plugin_path, text_dir.path(), engine_config(0, 0, None));
    let image = test_image(4, 4, 6);
    let request = media_request(std::slice::from_ref(&image), 2);
    let error = engine
        .generate_batch(std::slice::from_ref(&request))
        .expect_err("missing vision tower must fail closed");
    assert!(
        matches!(error, EngineError::Unsupported(_)),
        "unexpected error: {error}"
    );
    assert!(
        error.to_string().contains("vision"),
        "error should mention vision: {error}"
    );

    let vision_dir = TempDir::new("media-bad-plan");
    write_model_dir(vision_dir.path(), true);
    let mut engine = load_engine(&plugin_path, vision_dir.path(), engine_config(0, 0, None));

    let mut bad_hash = media_request(std::slice::from_ref(&image), 2);
    bad_hash.media[0].content_hash ^= 1;
    let error = engine
        .generate_batch(std::slice::from_ref(&bad_hash))
        .expect_err("bad hash must fail");
    assert!(matches!(error, EngineError::InvalidArgument(_)), "{error}");

    let mut bad_grid = media_request(std::slice::from_ref(&image), 2);
    bad_grid.media[0].grid_w = bad_grid.media[0].grid_w.saturating_add(1);
    let error = engine
        .generate_batch(std::slice::from_ref(&bad_grid))
        .expect_err("bad grid must fail");
    assert!(matches!(error, EngineError::InvalidArgument(_)), "{error}");

    let mut video = media_request(std::slice::from_ref(&image), 2);
    video.media[0].kind = 1;
    let error = engine
        .generate_batch(std::slice::from_ref(&video))
        .expect_err("video must fail closed");
    assert!(matches!(error, EngineError::Unsupported(_)), "{error}");
}
