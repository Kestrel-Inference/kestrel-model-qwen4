// SPDX-License-Identifier: Apache-2.0

//! End-to-end Qwen4 hybrid prefix cache checks: multi-turn state checkpoint
//! reuse across requests must be token-for-token identical to a cold engine for
//! greedy/sampled, unchunked/chunked, batched, speculative-Draft and finish
//! edge-case paths.

use std::fs;
use std::path::{Path, PathBuf};

use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_engine::{
    FinishReason, GenerateOutput, GenerateRequest, PrefixCacheStats, SamplingParams,
};
use kestrel_model_qwen4::{Qwen4Engine, Qwen4EngineConfig};

#[allow(
    dead_code,
    reason = "Each integration binary uses a subset of the shared fixture"
)]
mod dflash2_fixture;

const MAX_CONTEXT: usize = 128;
const MAX_SEQUENCES: usize = 2;
const BLOCK_SIZE: usize = 16;
const KV_BLOCKS: usize = 64;
const PREFIX_SLOTS: usize = 4;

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

fn engine_config(
    prefix_state_slots: usize,
    prefill_chunk_tokens: usize,
    dflash2_model_dir: Option<PathBuf>,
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

fn sampling_params(temperature: f32, top_p: f32, top_k: u32, seed: u64) -> SamplingParams {
    SamplingParams {
        temperature,
        top_p,
        top_k,
        min_p: 0.0,
        seed,
    }
}

fn request(
    prompt: &[u32],
    max_new_tokens: usize,
    sampling: SamplingParams,
    session_id: u64,
    stop_tokens: &[u32],
) -> GenerateRequest {
    GenerateRequest {
        prompt: prompt.to_vec(),
        max_new_tokens,
        sampling,
        stop_tokens: stop_tokens.to_vec(),
        session_id,
        thinking_budget: None,
        media: Vec::new(),
    }
}

fn greedy(prompt: &[u32], max_new_tokens: usize, session_id: u64) -> GenerateRequest {
    request(
        prompt,
        max_new_tokens,
        SamplingParams::greedy(),
        session_id,
        &[],
    )
}

fn generate_one(engine: &mut Qwen4Engine, request: GenerateRequest) -> GenerateOutput {
    let mut outputs = engine
        .generate_batch(std::slice::from_ref(&request))
        .expect("generate one request");
    assert_eq!(outputs.len(), 1);
    outputs.remove(0)
}

struct StreamRun {
    outputs: Vec<GenerateOutput>,
    traces: Vec<Vec<u32>>,
    events: Vec<(usize, u32)>,
}

fn streamed(engine: &mut Qwen4Engine, requests: &[GenerateRequest]) -> StreamRun {
    let mut events = Vec::new();
    let mut traces = vec![Vec::new(); requests.len()];
    let outputs = engine
        .generate_batch_streaming(requests, |index, token| {
            events.push((index, token));
            traces[index].push(token);
        })
        .expect("stream batch");
    StreamRun {
        outputs,
        traces,
        events,
    }
}

fn assert_same_run(label: &str, left: &StreamRun, right: &StreamRun) {
    assert_eq!(left.outputs, right.outputs, "{label}: outputs");
    assert_eq!(left.traces, right.traces, "{label}: traces");
    assert_eq!(left.events, right.events, "{label}: events");
}

fn stats_of(engine: &Qwen4Engine) -> PrefixCacheStats {
    engine
        .prefix_cache_stats()
        .expect("prefix cache stats must be exposed")
}

fn second_turn_prompt(first_prompt: &[u32], generated: &[u32], suffix_len: usize) -> Vec<u32> {
    let mut prompt = first_prompt.to_vec();
    prompt.extend_from_slice(&generated[..generated.len().min(8)]);
    prompt.extend_from_slice(&extension_tokens(suffix_len));
    prompt
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and KESTREL_TEST_MODEL_DIR mini checkpoint"]
fn qwen4_prefix_cache_multi_turn_matches_baseline_and_reuses_state() {
    let Some((plugin_path, model_dir)) = resolve_fixture() else {
        return;
    };
    let mut baseline = load_engine(&plugin_path, &model_dir, engine_config(0, 0, None));
    let mut cached = load_engine(
        &plugin_path,
        &model_dir,
        engine_config(PREFIX_SLOTS, 0, None),
    );
    assert!(baseline.prefix_cache_stats().is_none());
    assert!(baseline.prefix_cache_tier_metrics().is_none());
    let tier0 = cached
        .prefix_cache_tier_metrics()
        .expect("cached tier metrics");
    assert_eq!(tier0.capacity, PREFIX_SLOTS);
    assert_eq!(tier0.free_slots, PREFIX_SLOTS);

    let p1 = prompt_pattern(40, 0);
    let first_request = greedy(&p1, 10, 7);
    let base_first = generate_one(&mut baseline, first_request.clone());
    let cached_first = generate_one(&mut cached, first_request);
    assert_eq!(cached_first, base_first, "turn 1 outputs must match");

    let stats1 = stats_of(&cached);
    assert!(stats1.cached_blocks >= 1, "stats after turn 1: {stats1:?}");
    assert_eq!(stats1.hits, 0, "cold turn must miss: {stats1:?}");
    assert!(stats1.misses >= 1, "cold turn must record miss: {stats1:?}");
    let tier1 = cached
        .prefix_cache_tier_metrics()
        .expect("cached tier metrics");
    assert_eq!(tier1.endpoint_count, 1, "tier after turn 1: {tier1:?}");
    assert_eq!(tier1.free_slots, PREFIX_SLOTS - 1);

    let p2 = second_turn_prompt(&p1, &cached_first.tokens, 20);
    assert_eq!(p2.len(), 68);
    let second_request = greedy(&p2, 4, 7);
    let base_second = generate_one(&mut baseline, second_request.clone());
    let cached_second = generate_one(&mut cached, second_request);
    assert_eq!(cached_second, base_second, "turn 2 outputs must match");

    let stats2 = stats_of(&cached);
    assert!(stats2.hits > 0, "turn 2 must hit checkpoint: {stats2:?}");
    assert!(
        stats2.matched_tokens > 0,
        "turn 2 matched tokens: {stats2:?}"
    );
    assert!(
        stats2.matched_tokens.is_multiple_of(BLOCK_SIZE as u64),
        "matched tokens must stay block aligned: {stats2:?}"
    );

    let other_prompt = prompt_pattern(24, 5);
    let misses_before = stats_of(&cached).misses;
    let cold = generate_one(&mut cached, greedy(&other_prompt, 2, 0));
    assert_eq!(cold.finish_reason, FinishReason::Length);
    assert_eq!(cold.tokens.len(), 2);
    let stats_cold = stats_of(&cached);
    assert!(
        stats_cold.misses > misses_before,
        "cold different prompt must record a miss: {stats_cold:?} (before {misses_before})"
    );
    assert_eq!(
        generate_one(&mut baseline, greedy(&other_prompt, 2, 0)),
        cold
    );

    let mut chunked = load_engine(
        &plugin_path,
        &model_dir,
        engine_config(PREFIX_SLOTS, 16, None),
    );
    assert_eq!(
        generate_one(&mut chunked, greedy(&p1, 10, 7)),
        base_first,
        "chunked turn 1 outputs must match"
    );
    assert_eq!(
        generate_one(&mut chunked, greedy(&p2, 4, 7)),
        base_second,
        "chunked turn 2 outputs must match"
    );
    assert!(stats_of(&chunked).hits > 0, "chunked turn 2 must hit");
    assert!(stats_of(&chunked).matched_tokens > 0);

    let batch_requests = [greedy(&p2, 2, 3), greedy(&other_prompt, 2, 4)];
    let base_batch = baseline
        .generate_batch(&batch_requests)
        .expect("baseline mixed batch");
    let chunked_batch = chunked
        .generate_batch(&batch_requests)
        .expect("chunked prefix mixed batch");
    assert_eq!(chunked_batch, base_batch, "mixed batch outputs must match");
    assert!(stats_of(&chunked).hits > 0, "batch must reuse a checkpoint");
    println!("qwen4 prefix multi-turn greedy/chunked e2e passed");
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and KESTREL_TEST_MODEL_DIR mini checkpoint"]
fn qwen4_prefix_cache_sampled_streaming_and_finish_edges_match_baseline() {
    let Some((plugin_path, model_dir)) = resolve_fixture() else {
        return;
    };
    let mut baseline = load_engine(&plugin_path, &model_dir, engine_config(0, 0, None));
    let mut cached = load_engine(
        &plugin_path,
        &model_dir,
        engine_config(PREFIX_SLOTS, 0, None),
    );
    let p1 = prompt_pattern(40, 2);
    let sampled = sampling_params(0.7, 0.9, 20, 42);
    let first_request = request(&p1, 10, sampled.clone(), 11, &[]);
    let base_first = streamed(&mut baseline, std::slice::from_ref(&first_request));
    let cached_first = streamed(&mut cached, std::slice::from_ref(&first_request));
    assert_same_run("sampled turn 1", &cached_first, &base_first);

    let p2 = second_turn_prompt(&p1, &cached_first.outputs[0].tokens, 20);
    let second_request = request(&p2, 4, sampled.clone(), 11, &[]);
    let base_second = streamed(&mut baseline, std::slice::from_ref(&second_request));
    let cached_second = streamed(&mut cached, std::slice::from_ref(&second_request));
    assert_same_run("sampled turn 2", &cached_second, &base_second);
    let stats = stats_of(&cached);
    assert!(
        stats.hits > 0 && stats.matched_tokens > 0,
        "stats: {stats:?}"
    );

    let greedy_probe = generate_one(&mut baseline, greedy(&p2, 4, 0));
    let first_token = greedy_probe.tokens[0];
    let stop_request = request(&p2, 4, SamplingParams::greedy(), 0, &[first_token]);
    let base_stop = generate_one(&mut baseline, stop_request.clone());
    let cached_stop = generate_one(&mut cached, stop_request);
    assert_eq!(cached_stop, base_stop, "stop-token outputs must match");
    assert_eq!(cached_stop.finish_reason, FinishReason::StopToken);
    assert_eq!(cached_stop.tokens, vec![first_token]);

    let one_request = greedy(&p2, 1, 0);
    assert_eq!(
        generate_one(&mut cached, one_request.clone()),
        generate_one(&mut baseline, one_request),
        "max_new_tokens=1 outputs must match"
    );

    let zero_request = greedy(&p2, 0, 0);
    let base_zero = generate_one(&mut baseline, zero_request.clone());
    let cached_zero = generate_one(&mut cached, zero_request);
    assert_eq!(cached_zero, base_zero);
    assert!(cached_zero.tokens.is_empty());
    assert_eq!(cached_zero.finish_reason, FinishReason::Length);
    println!("qwen4 prefix sampled/streaming/edge e2e passed");
}

#[test]
#[ignore = "requires built backend plugin and KESTREL_TEST_MODEL_DIR Qwen4 checkpoint"]
fn qwen4_prefix_cache_dflash2_restore_matches_baseline() {
    let Some((plugin_path, model_dir)) = resolve_fixture() else {
        return;
    };
    let draft_dir = dflash2_fixture::TempDir::new("kestrel-qwen4-prefix-dflash2");
    let spec = dflash2_fixture::draft_spec(&model_dir.join("config.json"));
    spec.write_safetensors(&draft_dir.path().join("model.safetensors"));
    fs::write(
        draft_dir.path().join("config.json"),
        spec.config_json().to_string(),
    )
    .expect("write draft config.json");

    let plain_config = engine_config(0, 0, None);
    let mut spec_base_config = engine_config(0, 0, Some(draft_dir.path().to_path_buf()));
    spec_base_config.max_context = MAX_CONTEXT;
    let mut spec_cached_config =
        engine_config(PREFIX_SLOTS, 16, Some(draft_dir.path().to_path_buf()));
    spec_cached_config.max_context = MAX_CONTEXT;

    let mut plain = load_engine(&plugin_path, &model_dir, plain_config);
    let mut spec_base = load_engine(&plugin_path, &model_dir, spec_base_config);
    let mut spec_cached = load_engine(&plugin_path, &model_dir, spec_cached_config);
    assert!(spec_cached.dflash2_active());

    let p1 = prompt_pattern(40, 3);
    let first_request = greedy(&p1, 10, 5);
    let plain_first = generate_one(&mut plain, first_request.clone());
    let base_first = generate_one(&mut spec_base, first_request.clone());
    let cached_first = generate_one(&mut spec_cached, first_request);
    assert_eq!(base_first, plain_first, "draft baseline turn 1 vs plain");
    assert_eq!(cached_first, base_first, "prefix+draft turn 1 vs baseline");

    let p2 = second_turn_prompt(&p1, &cached_first.tokens, 20);
    let second_request = greedy(&p2, 4, 5);
    let plain_second = generate_one(&mut plain, second_request.clone());
    let base_second = generate_one(&mut spec_base, second_request.clone());
    let cached_second = generate_one(&mut spec_cached, second_request);
    assert_eq!(base_second, plain_second, "draft baseline turn 2 vs plain");
    assert_eq!(
        cached_second, base_second,
        "prefix+draft turn 2 vs baseline"
    );
    assert!(spec_base.spec_stats().draft_rounds > 0);
    assert!(spec_cached.spec_stats().draft_rounds > 0);
    let stats = stats_of(&spec_cached);
    assert!(
        stats.hits > 0,
        "prefix+draft must hit checkpoint: {stats:?}"
    );
    assert!(
        stats.matched_tokens > 0,
        "prefix+draft matched tokens: {stats:?}"
    );

    let sampled = sampling_params(0.7, 0.9, 20, 42);
    let sampled_request = request(&p2, 4, sampled, 0, &[]);
    let plain_sampled = generate_one(&mut plain, sampled_request.clone());
    let base_sampled = generate_one(&mut spec_base, sampled_request.clone());
    let cached_sampled = generate_one(&mut spec_cached, sampled_request);
    // Exact rejection changes the non-greedy RNG stream; prefix/draft sampled
    // paths only need to stay valid for the requested length/finish reason.
    assert_eq!(
        base_sampled.finish_reason, plain_sampled.finish_reason,
        "draft sampled finish vs plain"
    );
    assert_eq!(
        cached_sampled.finish_reason, base_sampled.finish_reason,
        "prefix+draft sampled finish vs baseline"
    );
    assert_eq!(
        base_sampled.tokens.len(),
        plain_sampled.tokens.len(),
        "draft sampled length vs plain"
    );
    assert_eq!(
        cached_sampled.tokens.len(),
        base_sampled.tokens.len(),
        "prefix+draft sampled length vs baseline"
    );
    println!("qwen4 prefix dflash2 restore e2e passed");
}
