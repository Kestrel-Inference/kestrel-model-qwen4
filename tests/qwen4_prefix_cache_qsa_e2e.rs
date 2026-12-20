// SPDX-License-Identifier: Apache-2.0

//! End-to-end Qwen4 QSA long-context prefix-cache verification on the
//! mini-Qwen4 checkpoint: `max_context` above `indexer_selected_width()` enables
//! the sparse QSA indexer, and block boundaries not aligned to the compression
//! ratio leave non-empty QSA tail state that must be snapshotted/restored
//! together with pooled keys for cached prompts to match a cold engine.

use std::path::{Path, PathBuf};

use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_engine::{
    FinishReason, GenerateOutput, GenerateRequest, PrefixCacheStats, SamplingParams,
};
use kestrel_model_qwen4::{Qwen4Engine, Qwen4EngineConfig};

const MAX_CONTEXT: usize = 1024;
const MAX_SEQUENCES: usize = 1;
const BLOCK_SIZE: usize = 6;
const PREFIX_SLOTS: usize = 4;
const PREFILL_CHUNK: usize = 16;
const MINI_INDEXER_BUDGET: usize = 512;
const MINI_INDEXER_RATIO: usize = 4;
const TAIL_STATE_PROMPT_LEN: usize = 18;
const DECODE_BOUNDARY_PROMPT_LEN: usize = 17;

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

fn resolve_fixture() -> Option<(PathBuf, PathBuf)> {
    let plugin_path = resolve_plugin_path();
    if !plugin_path.is_file() {
        println!(
            "skip: kestrel-backend-cpu plugin not found at {}",
            plugin_path.display()
        );
        return None;
    }
    let Some(model_dir) = std::env::var_os("KESTREL_TEST_MODEL_DIR") else {
        println!("skip: KESTREL_TEST_MODEL_DIR is not set");
        return None;
    };
    let model_dir = PathBuf::from(model_dir);
    if !model_dir.join("config.json").is_file() || !model_dir.join("model.safetensors").is_file() {
        println!(
            "skip: Qwen4 model files are missing under {}",
            model_dir.display()
        );
        return None;
    }
    Some((plugin_path, model_dir))
}

fn engine_config(prefix_state_slots: usize) -> Qwen4EngineConfig {
    Qwen4EngineConfig {
        max_context: MAX_CONTEXT,
        max_sequences: MAX_SEQUENCES,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(MAX_CONTEXT.div_ceil(BLOCK_SIZE)),
        dflash2_model_dir: None,
        prefill_chunk_tokens: PREFILL_CHUNK,
        prefix_state_slots,
        radix_eviction_policy: Default::default(),
        hybrid_checkpoints_level: Default::default(),
        post_load_vram_reserve_bytes: 0,
        runtime: Default::default(),
    }
}

fn load_engine(plugin_path: &Path, model_dir: &Path, config: Qwen4EngineConfig) -> Qwen4Engine {
    Qwen4Engine::load(plugin_path, model_dir, config)
        .unwrap_or_else(|error| panic!("load Qwen4 engine from {}: {error}", model_dir.display()))
}

fn prompt_pattern(len: usize, salt: usize) -> Vec<u32> {
    let base = [
        1u32, 100, 200, 300, 832, 311, 234, 1968, 2, 1388, 570, 811, 25, 26,
    ];
    (0..len)
        .map(|index| base[(index + salt) % base.len()])
        .collect()
}

fn extension_tokens(len: usize) -> Vec<u32> {
    (0..len)
        .map(|index| 20 + (index as u32 * 37) % 900)
        .collect()
}

fn greedy(prompt: &[u32], max_new_tokens: usize) -> GenerateRequest {
    GenerateRequest {
        session_id: 0,
        thinking_budget: None,
        prompt: prompt.to_vec(),
        max_new_tokens,
        sampling: SamplingParams::greedy(),
        stop_tokens: Vec::new(),
        media: Vec::new(),
    }
}

fn sampled(prompt: &[u32], max_new_tokens: usize) -> GenerateRequest {
    GenerateRequest {
        session_id: 0,
        thinking_budget: None,
        prompt: prompt.to_vec(),
        max_new_tokens,
        sampling: SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 20,
            min_p: 0.0,
            seed: 42,
        },
        stop_tokens: Vec::new(),
        media: Vec::new(),
    }
}

fn generate_one(engine: &mut Qwen4Engine, request: GenerateRequest) -> GenerateOutput {
    let mut outputs = engine
        .generate_batch(std::slice::from_ref(&request))
        .expect("generate one request");
    assert_eq!(outputs.len(), 1);
    outputs.remove(0)
}

fn generate_streaming(
    engine: &mut Qwen4Engine,
    request: GenerateRequest,
) -> (GenerateOutput, Vec<u32>) {
    let mut emitted = Vec::new();
    let mut outputs = engine
        .generate_batch_streaming(std::slice::from_ref(&request), |_, token| {
            emitted.push(token)
        })
        .expect("generate streaming request");
    assert_eq!(outputs.len(), 1);
    let output = outputs.remove(0);
    assert_eq!(emitted, output.tokens, "streamed tokens must match output");
    (output, emitted)
}

fn stats_of(engine: &Qwen4Engine) -> PrefixCacheStats {
    engine
        .prefix_cache_stats()
        .expect("prefix cache stats must be exposed")
}

fn assert_prefix_hit(
    before: &PrefixCacheStats,
    after: &PrefixCacheStats,
    min_tokens: u64,
    label: &str,
) {
    assert!(
        after.hits > before.hits,
        "{label}: expected a prefix hit; before {before:?} after {after:?}"
    );
    let matched = after.matched_tokens.saturating_sub(before.matched_tokens);
    assert!(
        matched >= min_tokens,
        "{label}: matched {matched} tokens, expected at least {min_tokens}; after {after:?}"
    );
    assert!(
        matched.is_multiple_of(BLOCK_SIZE as u64),
        "{label}: matched tokens {matched} must be block aligned; after {after:?}"
    );
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and KESTREL_TEST_MODEL_DIR mini checkpoint"]
fn qwen4_prefix_cache_qsa_long_context_matches_baseline() {
    let Some((plugin_path, model_dir)) = resolve_fixture() else {
        return;
    };
    let mut baseline = load_engine(&plugin_path, &model_dir, engine_config(0));
    let mut cached = load_engine(&plugin_path, &model_dir, engine_config(PREFIX_SLOTS));
    let config = cached.config();
    assert_eq!(config.indexer_budget, MINI_INDEXER_BUDGET);
    assert_eq!(config.indexer_compress_ratio, MINI_INDEXER_RATIO);
    assert!(
        config.qsa_enabled(MAX_CONTEXT),
        "max_context {MAX_CONTEXT} must enable the QSA sparse indexer"
    );
    assert!(config.indexer_selected_width() < MAX_CONTEXT);
    assert!(baseline.prefix_cache_stats().is_none());
    assert!(baseline.prefix_cache_tier_metrics().is_none());
    let tier0 = cached
        .prefix_cache_tier_metrics()
        .expect("cached tier metrics");
    assert_eq!(tier0.capacity, PREFIX_SLOTS);
    assert_eq!(tier0.free_slots, PREFIX_SLOTS);
    assert_eq!(tier0.endpoint_count, 0);

    let p1 = prompt_pattern(TAIL_STATE_PROMPT_LEN, 0);
    assert_eq!(p1.len() % BLOCK_SIZE, 0);
    assert_ne!(
        p1.len() % MINI_INDEXER_RATIO,
        0,
        "prompt must end with non-empty QSA tail state at its block boundary"
    );
    let first_request = greedy(&p1, 3);
    let base_first = generate_one(&mut baseline, first_request.clone());
    let cached_first = generate_one(&mut cached, first_request);
    assert_eq!(base_first, cached_first, "cold turn outputs must match");
    assert_eq!(cached_first.finish_reason, FinishReason::Length);
    let stats1 = stats_of(&cached);
    assert_eq!(stats1.hits, 0, "cold turn must miss: {stats1:?}");
    assert!(
        stats1.misses >= 1,
        "cold turn must record a miss: {stats1:?}"
    );
    assert!(stats1.cached_blocks >= 1, "cold turn stats: {stats1:?}");
    let tier1 = cached
        .prefix_cache_tier_metrics()
        .expect("cached tier metrics");
    assert!(tier1.endpoint_count >= 1, "tier after cold turn: {tier1:?}");
    assert!(
        tier1.free_slots < PREFIX_SLOTS,
        "tier after cold turn: {tier1:?}"
    );

    let mut p2 = p1.clone();
    p2.extend_from_slice(&extension_tokens(8));
    assert_eq!(p2.len(), 26);
    let before_p2 = stats_of(&cached);
    let base_second = generate_streaming(&mut baseline, greedy(&p2, 2));
    let cached_second = generate_streaming(&mut cached, greedy(&p2, 2));
    assert_eq!(
        cached_second, base_second,
        "prefill prefix-hit streaming outputs"
    );
    let after_p2 = stats_of(&cached);
    assert_prefix_hit(
        &before_p2,
        &after_p2,
        TAIL_STATE_PROMPT_LEN as u64,
        "prefill prefix hit",
    );

    let before_sampled = stats_of(&cached);
    let base_sampled = generate_streaming(&mut baseline, sampled(&p2, 2));
    let cached_sampled = generate_streaming(&mut cached, sampled(&p2, 2));
    assert_eq!(cached_sampled, base_sampled, "sampled streaming outputs");
    assert_prefix_hit(
        &before_sampled,
        &stats_of(&cached),
        TAIL_STATE_PROMPT_LEN as u64,
        "sampled prefix hit",
    );

    let p3 = prompt_pattern(DECODE_BOUNDARY_PROMPT_LEN, 5);
    let base_third = generate_one(&mut baseline, greedy(&p3, 2));
    let cached_third = generate_one(&mut cached, greedy(&p3, 2));
    assert_eq!(base_third, cached_third, "decode-boundary turn outputs");
    assert!(
        !cached_third.tokens.is_empty(),
        "decode boundary turn must generate at least one token"
    );
    let mut p4 = p3.clone();
    p4.push(cached_third.tokens[0]);
    p4.extend_from_slice(&extension_tokens(8));
    assert_eq!(p4.len(), 26);
    assert_eq!(
        DECODE_BOUNDARY_PROMPT_LEN % BLOCK_SIZE,
        BLOCK_SIZE - 1,
        "prompt must cross a block boundary on its first decode token"
    );
    assert_ne!(
        (DECODE_BOUNDARY_PROMPT_LEN + 1) % MINI_INDEXER_RATIO,
        0,
        "decode-boundary snapshot must carry non-empty QSA tail state"
    );
    let before_p4 = stats_of(&cached);
    let base_fourth = generate_streaming(&mut baseline, greedy(&p4, 2));
    let cached_fourth = generate_streaming(&mut cached, greedy(&p4, 2));
    assert_eq!(
        cached_fourth, base_fourth,
        "decode-boundary prefix-hit outputs"
    );
    assert_prefix_hit(
        &before_p4,
        &stats_of(&cached),
        (DECODE_BOUNDARY_PROMPT_LEN as u64 / BLOCK_SIZE as u64) * BLOCK_SIZE as u64
            + BLOCK_SIZE as u64,
        "decode-boundary snapshot hit",
    );
    println!("qwen4 QSA long-context prefix-cache e2e passed");
}
