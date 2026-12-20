// SPDX-License-Identifier: Apache-2.0

//! End-to-end ThinkingBudget enforcement on Qwen4 engine sampling paths:
//! non-speculative prefill/decode, chunked prefill, hybrid prefix cache
//! prefill/decode, and DFlash2 speculative verify (plain and prefix cached).

use std::fs;
use std::path::{Path, PathBuf};

use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_engine::{
    FinishReason, GenerateOutput, GenerateRequest, SamplingParams, ThinkingBudget,
};
use kestrel_model_qwen4::{Qwen4Engine, Qwen4EngineConfig};
use serde_json::Value;

#[allow(
    dead_code,
    reason = "Each integration binary uses a subset of the shared fixture"
)]
mod dflash2_fixture;
use dflash2_fixture::{TempDir, draft_spec, resolve_fixture};

const MAX_CONTEXT: usize = 128;
const MAX_SEQUENCES: usize = 2;
const BLOCK_SIZE: usize = 16;
const KV_BLOCKS: usize = 64;
const PREFIX_SLOTS: usize = 4;
const MAX_NEW_TOKENS: usize = 6;
const PROMPT: [u32; 4] = [1, 100, 200, 300];
const FORCED_INDEX: usize = 2;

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

fn model_vocab_size(model_dir: &Path) -> u32 {
    let text = fs::read_to_string(model_dir.join("config.json")).expect("read target config");
    let value: Value = serde_json::from_str(&text).expect("parse target config");
    let text_config = value.get("text_config").unwrap_or(&value);
    let vocab = text_config["vocab_size"]
        .as_u64()
        .expect("config vocab_size");
    u32::try_from(vocab).expect("vocab_size fits u32")
}

fn choose_close_token(vocab: u32, baseline: &[u32]) -> u32 {
    let mut candidate = vocab - 1;
    while baseline
        .iter()
        .take(FORCED_INDEX + 1)
        .any(|&token| token == candidate)
    {
        candidate -= 1;
    }
    candidate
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

fn request(
    prompt: &[u32],
    max_new_tokens: usize,
    sampling: SamplingParams,
    thinking_budget: Option<ThinkingBudget>,
) -> GenerateRequest {
    GenerateRequest {
        session_id: 0,
        thinking_budget,
        prompt: prompt.to_vec(),
        max_new_tokens,
        sampling,
        stop_tokens: Vec::new(),
        media: Vec::new(),
    }
}

fn greedy_budget(
    prompt: &[u32],
    max_new_tokens: usize,
    max_tokens: usize,
    close_token: u32,
) -> GenerateRequest {
    request(
        prompt,
        max_new_tokens,
        SamplingParams::greedy(),
        Some(ThinkingBudget {
            max_tokens,
            close_token,
        }),
    )
}

fn sampled_params() -> SamplingParams {
    SamplingParams {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 20,
        min_p: 0.0,
        seed: 42,
    }
}

fn generate_one(engine: &mut Qwen4Engine, request: GenerateRequest) -> GenerateOutput {
    let mut outputs = engine
        .generate_batch(std::slice::from_ref(&request))
        .expect("generate one request");
    assert_eq!(outputs.len(), 1);
    outputs.remove(0)
}

fn generate_streaming_one(
    engine: &mut Qwen4Engine,
    request: GenerateRequest,
) -> (GenerateOutput, Vec<u32>) {
    let mut trace = Vec::new();
    let mut outputs = engine
        .generate_batch_streaming(std::slice::from_ref(&request), |index, token| {
            assert_eq!(index, 0);
            trace.push(token);
        })
        .expect("stream one request");
    assert_eq!(outputs.len(), 1);
    let output = outputs.remove(0);
    assert_eq!(
        trace, output.tokens,
        "callback tokens must match output tokens"
    );
    (output, trace)
}

fn assert_forced_close(
    label: &str,
    output: &GenerateOutput,
    baseline_tokens: &[u32],
    close_token: u32,
    expected_len: usize,
    vocab: u32,
) {
    assert_eq!(output.tokens.len(), expected_len, "{label}: output length");
    assert_eq!(
        output.finish_reason,
        FinishReason::Length,
        "{label}: finish"
    );
    assert_eq!(
        &output.tokens[..FORCED_INDEX],
        &baseline_tokens[..FORCED_INDEX],
        "{label}: tokens before forced close"
    );
    assert_eq!(
        output.tokens[FORCED_INDEX], close_token,
        "{label}: forced close token"
    );
    assert_ne!(
        baseline_tokens[FORCED_INDEX], close_token,
        "{label}: baseline token at forced index must differ"
    );
    for (index, &token) in output.tokens.iter().enumerate() {
        assert!(
            token < vocab,
            "{label}: token {token} at index {index} outside vocab {vocab}"
        );
    }
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and KESTREL_TEST_MODEL_DIR mini checkpoint"]
fn qwen4_thinking_budget_enforced_across_sampling_paths() {
    let Some((plugin_path, model_dir)) = resolve_fixture() else {
        return;
    };
    let vocab = model_vocab_size(&model_dir);
    let p1 = prompt_pattern(24, 0);
    let p2_seed = extension_tokens(10);

    let mut baseline = load_engine(&plugin_path, &model_dir, engine_config(0, 0, None));
    let base = generate_one(
        &mut baseline,
        request(&PROMPT, MAX_NEW_TOKENS, SamplingParams::greedy(), None),
    );
    assert_eq!(base.tokens.len(), MAX_NEW_TOKENS);
    assert_eq!(base.finish_reason, FinishReason::Length);
    let base_tokens = base.tokens.clone();
    let close = choose_close_token(vocab, &base_tokens);

    let budget_request = greedy_budget(&PROMPT, MAX_NEW_TOKENS, FORCED_INDEX, close);
    let base_budget = generate_one(&mut baseline, budget_request.clone());
    assert_forced_close(
        "baseline greedy",
        &base_budget,
        &base_tokens,
        close,
        MAX_NEW_TOKENS,
        vocab,
    );
    let (base_stream, _trace) = generate_streaming_one(&mut baseline, budget_request.clone());
    assert_eq!(base_stream, base_budget, "baseline streamed budget output");

    let natural_request = greedy_budget(&PROMPT, MAX_NEW_TOKENS, FORCED_INDEX, base_tokens[0]);
    let base_natural = generate_one(&mut baseline, natural_request.clone());
    assert_eq!(
        base_natural.tokens, base_tokens,
        "natural close token must deactivate the budget"
    );
    assert_eq!(base_natural.finish_reason, FinishReason::Length);

    let one_request = greedy_budget(&PROMPT, 1, FORCED_INDEX, close);
    let base_one = generate_one(&mut baseline, one_request.clone());
    assert_eq!(base_one.tokens, vec![base_tokens[0]]);
    assert_eq!(base_one.finish_reason, FinishReason::Length);

    let zero_request = greedy_budget(&PROMPT, 4, 0, close);
    let base_zero = generate_one(&mut baseline, zero_request.clone());
    assert_eq!(base_zero.tokens.len(), 4);
    assert_eq!(base_zero.tokens[0], close, "zero budget forces first token");
    assert_eq!(base_zero.finish_reason, FinishReason::Length);

    let p1_budget_request = greedy_budget(&p1, 4, FORCED_INDEX, close);
    let base_p1_budget = generate_one(&mut baseline, p1_budget_request.clone());
    assert_eq!(base_p1_budget.tokens.len(), 4);
    assert_eq!(base_p1_budget.tokens[FORCED_INDEX], close);
    let mut p2 = p1.clone();
    p2.extend_from_slice(&base_p1_budget.tokens);
    p2.extend_from_slice(&p2_seed);
    let p2_budget_request = greedy_budget(&p2, 4, FORCED_INDEX, close);
    let base_p2_budget = generate_one(&mut baseline, p2_budget_request.clone());
    assert_eq!(base_p2_budget.tokens.len(), 4);
    assert_eq!(base_p2_budget.tokens[FORCED_INDEX], close);
    let p1_zero_request = greedy_budget(&p1, 4, 0, close);
    let base_p1_zero = generate_one(&mut baseline, p1_zero_request.clone());
    assert_eq!(base_p1_zero.tokens[0], close);

    let sampled_budget_request = request(
        &PROMPT,
        MAX_NEW_TOKENS,
        sampled_params(),
        Some(ThinkingBudget {
            max_tokens: FORCED_INDEX,
            close_token: close,
        }),
    );
    let base_sampled_budget = generate_one(&mut baseline, sampled_budget_request.clone());
    let sampled_baseline = generate_one(
        &mut baseline,
        request(&PROMPT, MAX_NEW_TOKENS, sampled_params(), None),
    );
    assert_eq!(
        &base_sampled_budget.tokens[..FORCED_INDEX],
        &sampled_baseline.tokens[..FORCED_INDEX],
        "sampled tokens before forced close"
    );
    assert_eq!(base_sampled_budget.tokens[FORCED_INDEX], close);
    assert_eq!(base_sampled_budget.tokens.len(), MAX_NEW_TOKENS);
    drop(baseline);

    let mut chunked = load_engine(&plugin_path, &model_dir, engine_config(0, 3, None));
    let chunked_budget = generate_one(&mut chunked, budget_request.clone());
    assert_eq!(chunked_budget, base_budget, "chunked prefill budget");
    let (chunked_stream, _) = generate_streaming_one(&mut chunked, budget_request.clone());
    assert_eq!(chunked_stream, base_budget, "chunked streamed budget");
    let chunked_zero = generate_one(&mut chunked, zero_request.clone());
    assert_eq!(chunked_zero, base_zero, "chunked zero-budget output");
    drop(chunked);

    let mut prefix = load_engine(
        &plugin_path,
        &model_dir,
        engine_config(PREFIX_SLOTS, 16, None),
    );
    let prefix_p1 = generate_one(&mut prefix, p1_budget_request.clone());
    assert_eq!(prefix_p1, base_p1_budget, "prefix prefill budget");
    let prefix_p2 = generate_one(&mut prefix, p2_budget_request.clone());
    assert_eq!(prefix_p2, base_p2_budget, "prefix cached decode budget");
    let prefix_zero = generate_one(&mut prefix, p1_zero_request.clone());
    assert_eq!(
        prefix_zero, base_p1_zero,
        "prefix prefill zero-budget output"
    );
    let stats = prefix
        .prefix_cache_stats()
        .expect("prefix cache stats must be exposed");
    assert!(
        stats.hits > 0 && stats.matched_tokens > 0,
        "prefix cache must hit on turn 2: {stats:?}"
    );
    drop(prefix);

    let draft_dir = TempDir::new("kestrel-qwen4-thinking-draft");
    let spec = draft_spec(&model_dir.join("config.json"));
    spec.write_safetensors(&draft_dir.path().join("model.safetensors"));
    fs::write(
        draft_dir.path().join("config.json"),
        spec.config_json().to_string(),
    )
    .expect("write draft config.json");
    let draft_path = Some(draft_dir.path().to_path_buf());

    let mut spec_engine = load_engine(
        &plugin_path,
        &model_dir,
        engine_config(0, 0, draft_path.clone()),
    );
    assert!(spec_engine.dflash2_active());
    let spec_budget = generate_one(&mut spec_engine, budget_request.clone());
    assert_forced_close(
        "dflash2 greedy",
        &spec_budget,
        &base_tokens,
        close,
        MAX_NEW_TOKENS,
        vocab,
    );
    assert_eq!(spec_budget, base_budget, "dflash2 matches non-draft budget");
    let (spec_stream, _) = generate_streaming_one(&mut spec_engine, budget_request.clone());
    assert_eq!(spec_stream, base_budget, "dflash2 streamed budget");
    let spec_zero = generate_one(&mut spec_engine, zero_request);
    assert_eq!(spec_zero, base_zero, "dflash2 zero-budget output");
    let spec_natural = generate_one(&mut spec_engine, natural_request);
    assert_eq!(spec_natural, base_natural, "dflash2 natural close");
    let spec_one = generate_one(&mut spec_engine, one_request);
    assert_eq!(spec_one, base_one, "dflash2 single-token budget");
    let spec_sampled = generate_one(&mut spec_engine, sampled_budget_request);
    // Exact rejection changes the non-greedy RNG stream; verify the budget
    // invariants rather than comparing sampled tokens with the no-draft path.
    assert_eq!(spec_sampled.finish_reason, FinishReason::Length);
    assert_eq!(spec_sampled.tokens.len(), MAX_NEW_TOKENS);
    assert_eq!(spec_sampled.tokens[FORCED_INDEX], close);
    assert!(
        spec_sampled.tokens.iter().all(|&token| token < vocab),
        "dflash2 sampled budget tokens must stay in vocab"
    );
    let stats = spec_engine.spec_stats();
    assert!(stats.draft_rounds > 0, "dflash2 stats: {stats:?}");
    assert!(stats.delivered_tokens > 0, "dflash2 stats: {stats:?}");
    drop(spec_engine);

    let mut spec_prefix = load_engine(
        &plugin_path,
        &model_dir,
        engine_config(PREFIX_SLOTS, 16, draft_path),
    );
    assert!(spec_prefix.dflash2_active());
    let spec_prefix_p1 = generate_one(&mut spec_prefix, p1_budget_request);
    assert_eq!(
        spec_prefix_p1, base_p1_budget,
        "prefix+dflash2 turn 1 budget"
    );
    let spec_prefix_p2 = generate_one(&mut spec_prefix, p2_budget_request);
    assert_eq!(
        spec_prefix_p2, base_p2_budget,
        "prefix+dflash2 turn 2 budget"
    );
    let spec_prefix_zero = generate_one(&mut spec_prefix, p1_zero_request);
    assert_eq!(
        spec_prefix_zero, base_p1_zero,
        "prefix+dflash2 zero-budget output"
    );
    let stats = spec_prefix
        .prefix_cache_stats()
        .expect("prefix cache stats must be exposed");
    assert!(
        stats.hits > 0 && stats.matched_tokens > 0,
        "prefix+dflash2 must hit on turn 2: {stats:?}"
    );
    let spec_stats = spec_prefix.spec_stats();
    assert!(
        spec_stats.draft_rounds > 0,
        "prefix+dflash2 stats: {spec_stats:?}"
    );
}
