// SPDX-License-Identifier: Apache-2.0

use std::path::{Path, PathBuf};

use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_engine::{
    EngineError, FinishReason, GenerateOutput, GenerateRequest, SamplingParams, StageBackend,
};
use kestrel_model_qwen4::{Qwen4Engine, Qwen4EngineConfig};

const MAX_CONTEXT: usize = 128;
const MAX_SEQUENCES: usize = 2;
const BLOCK_SIZE: usize = 16;
const KV_BLOCKS: usize = 64;
const MAX_NEW_TOKENS: usize = 10;
const RAW_PROMPT: [u32; 4] = [1, 100, 200, 300];
const RAW_EXPECTED: [u32; 10] = [823, 47, 299, 47, 299, 47, 299, 47, 299, 47];
const CHAT_ZH_PROMPT: [u32; 18] = [
    1, 832, 311, 234, 1968, 2, 234, 1, 1388, 570, 811, 234, 25, 234, 234, 26, 234, 234,
];
const CHAT_ZH_EXPECTED: [u32; 10] = [1968, 1364, 5745, 4457, 302, 1968, 1364, 5745, 4457, 302];
const CHAT_EN_PROMPT: [u32; 18] = [
    1, 832, 311, 234, 1602, 2, 234, 1, 1388, 570, 811, 234, 25, 234, 234, 26, 234, 234,
];
const CHAT_EN_EXPECTED: [u32; 10] = [1602, 36, 1343, 628, 299, 4003, 1144, 2437, 124, 47];
const BATCH_MAX_NEW_TOKENS: usize = 6;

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

fn engine_config() -> Qwen4EngineConfig {
    engine_config_with_prefill_chunk(0)
}

fn engine_config_with_prefill_chunk(prefill_chunk_tokens: usize) -> Qwen4EngineConfig {
    Qwen4EngineConfig {
        prefix_state_slots: 0,
        radix_eviction_policy: Default::default(),
        hybrid_checkpoints_level: Default::default(),
        post_load_vram_reserve_bytes: 0,
        max_context: MAX_CONTEXT,
        max_sequences: MAX_SEQUENCES,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(KV_BLOCKS),
        dflash2_model_dir: None,
        prefill_chunk_tokens,
        runtime: Default::default(),
    }
}

fn load_qwen4_engine(plugin_path: &Path, model_dir: &Path) -> Qwen4Engine {
    load_qwen4_engine_with_config(plugin_path, model_dir, engine_config())
}

fn load_qwen4_engine_with_config(
    plugin_path: &Path,
    model_dir: &Path,
    config: Qwen4EngineConfig,
) -> Qwen4Engine {
    Qwen4Engine::load(plugin_path, model_dir, config)
        .unwrap_or_else(|error| panic!("load Qwen4 engine from {}: {error}", model_dir.display()))
}

fn greedy_request(prompt: &[u32], max_new_tokens: usize) -> GenerateRequest {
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

fn request_with_stops(prompt: &[u32], max_new_tokens: usize, stops: &[u32]) -> GenerateRequest {
    GenerateRequest {
        session_id: 0,
        thinking_budget: None,
        prompt: prompt.to_vec(),
        max_new_tokens,
        sampling: SamplingParams::greedy(),
        stop_tokens: stops.to_vec(),
        media: Vec::new(),
    }
}

fn assert_greedy_length(label: &str, outputs: &[GenerateOutput], expected: &[u32]) {
    assert_eq!(outputs.len(), 1, "{label} output count");
    assert_eq!(outputs[0].tokens.as_slice(), expected, "{label} tokens");
    assert_eq!(
        outputs[0].finish_reason,
        FinishReason::Length,
        "{label} finish reason"
    );
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and KESTREL_TEST_MODEL_DIR mini checkpoint"]
fn qwen4_engine_matches_reference_batch_streaming_and_stops() {
    let Some((plugin_path, model_dir)) = resolve_fixture() else {
        return;
    };

    let two_stage_backends = [
        StageBackend {
            plugin_path: plugin_path.clone(),
            device_index: 0,
        },
        StageBackend {
            plugin_path: plugin_path.clone(),
            device_index: 0,
        },
    ];
    let multi_stage_error =
        match Qwen4Engine::load_stages(&two_stage_backends, &model_dir, engine_config()) {
            Ok(_) => panic!("multi-stage Qwen4 must be rejected"),
            Err(error) => error,
        };
    assert!(matches!(multi_stage_error, EngineError::Unsupported(_)));
    assert!(multi_stage_error.to_string().contains("multi-stage Qwen4"));
    println!("multi-stage rejection: {multi_stage_error}");

    let qsa_config = Qwen4EngineConfig {
        prefix_state_slots: 0,
        radix_eviction_policy: Default::default(),
        hybrid_checkpoints_level: Default::default(),
        post_load_vram_reserve_bytes: 0,
        max_context: 1024,
        max_sequences: 1,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(128),
        dflash2_model_dir: None,
        prefill_chunk_tokens: 0,
        runtime: Default::default(),
    };
    let mut qsa_engine = match Qwen4Engine::load(&plugin_path, &model_dir, qsa_config) {
        Ok(engine) => engine,
        Err(error) => panic!("max_context above indexer_budget must load in QSA mode: {error}"),
    };
    let qsa_outputs = qsa_engine
        .generate(
            &[RAW_PROMPT.to_vec()],
            MAX_NEW_TOKENS,
            SamplingParams::greedy(),
        )
        .expect("QSA engine generate raw prompt");
    assert_greedy_length("qsa raw", &qsa_outputs, &RAW_EXPECTED);
    println!("QSA engine raw tokens: {:?}", qsa_outputs[0].tokens);

    let over_position_config = Qwen4EngineConfig {
        prefix_state_slots: 0,
        radix_eviction_policy: Default::default(),
        hybrid_checkpoints_level: Default::default(),
        post_load_vram_reserve_bytes: 0,
        max_context: 32_769,
        max_sequences: 1,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(2_049),
        dflash2_model_dir: None,
        prefill_chunk_tokens: 0,
        runtime: Default::default(),
    };
    let over_position_error =
        match Qwen4Engine::load(&plugin_path, &model_dir, over_position_config) {
            Ok(_) => panic!("max_context above max_position_embeddings must fail"),
            Err(error) => error,
        };
    assert!(
        over_position_error
            .to_string()
            .contains("max_position_embeddings")
    );
    println!("max_context position limit rejection: {over_position_error}");

    let mut engine = load_qwen4_engine(&plugin_path, &model_dir);

    let raw_outputs = engine
        .generate(
            &[RAW_PROMPT.to_vec()],
            MAX_NEW_TOKENS,
            SamplingParams::greedy(),
        )
        .expect("generate raw prompt");
    assert_greedy_length("raw", &raw_outputs, &RAW_EXPECTED);
    println!("raw tokens: {:?}", raw_outputs[0].tokens);

    let zh_request = greedy_request(&CHAT_ZH_PROMPT, MAX_NEW_TOKENS);
    let zh_outputs = engine
        .generate_batch(std::slice::from_ref(&zh_request))
        .expect("generate chat_zh prompt");
    assert_greedy_length("chat_zh", &zh_outputs, &CHAT_ZH_EXPECTED);
    println!("chat_zh tokens: {:?}", zh_outputs[0].tokens);

    let en_request = greedy_request(&CHAT_EN_PROMPT, MAX_NEW_TOKENS);
    let en_outputs = engine
        .generate_batch(std::slice::from_ref(&en_request))
        .expect("generate chat_en prompt");
    assert_greedy_length("chat_en", &en_outputs, &CHAT_EN_EXPECTED);
    println!("chat_en tokens: {:?}", en_outputs[0].tokens);

    let batch_requests = [
        greedy_request(&RAW_PROMPT, BATCH_MAX_NEW_TOKENS),
        greedy_request(&CHAT_ZH_PROMPT, BATCH_MAX_NEW_TOKENS),
    ];
    let batched = engine
        .generate_batch(&batch_requests)
        .expect("generate mixed batch");
    assert_eq!(batched.len(), 2);
    assert_eq!(
        batched[0].tokens.as_slice(),
        &RAW_EXPECTED[..BATCH_MAX_NEW_TOKENS],
        "batch raw tokens"
    );
    assert_eq!(
        batched[1].tokens.as_slice(),
        &CHAT_ZH_EXPECTED[..BATCH_MAX_NEW_TOKENS],
        "batch chat_zh tokens"
    );
    assert_eq!(batched[0].finish_reason, FinishReason::Length);
    assert_eq!(batched[1].finish_reason, FinishReason::Length);
    println!("batched raw tokens: {:?}", batched[0].tokens);
    println!("batched chat_zh tokens: {:?}", batched[1].tokens);

    let mut events = Vec::new();
    let mut traces = vec![Vec::new(); batch_requests.len()];
    let streamed = engine
        .generate_batch_streaming(&batch_requests, |index, token| {
            events.push((index, token));
            traces[index].push(token);
        })
        .expect("stream mixed batch");
    assert_eq!(streamed, batched, "streamed outputs match batch outputs");
    for (index, (trace, output)) in traces.iter().zip(&streamed).enumerate() {
        assert_eq!(
            trace, &output.tokens,
            "streamed token trace for request {index}"
        );
    }
    let mut expected_events = Vec::with_capacity(BATCH_MAX_NEW_TOKENS * 2);
    for step in 0..BATCH_MAX_NEW_TOKENS {
        expected_events.push((0, RAW_EXPECTED[step]));
        expected_events.push((1, CHAT_ZH_EXPECTED[step]));
    }
    assert_eq!(events, expected_events, "streaming callback order");
    println!("streaming events: {events:?}");

    let stop_request = request_with_stops(&RAW_PROMPT, MAX_NEW_TOKENS, &[RAW_EXPECTED[0]]);
    let stopped = engine
        .generate_batch(std::slice::from_ref(&stop_request))
        .expect("generate with stop token");
    assert_eq!(stopped.len(), 1);
    assert_eq!(stopped[0].tokens, vec![RAW_EXPECTED[0]]);
    assert_eq!(stopped[0].finish_reason, FinishReason::StopToken);
    println!("stop token output: {:?}", stopped[0].tokens);

    let zero_request = greedy_request(&RAW_PROMPT, 0);
    let zero = engine
        .generate_batch(std::slice::from_ref(&zero_request))
        .expect("generate zero tokens");
    assert_eq!(zero.len(), 1);
    assert!(zero[0].tokens.is_empty());
    assert_eq!(zero[0].finish_reason, FinishReason::Length);
    let mut zero_callback_calls = 0usize;
    let zero_streamed = engine
        .generate_batch_streaming(std::slice::from_ref(&zero_request), |_, _| {
            zero_callback_calls += 1;
        })
        .expect("stream zero tokens");
    assert_eq!(zero_streamed, zero);
    assert_eq!(zero_callback_calls, 0);

    let empty = engine.generate_batch(&[]).expect("empty batch");
    assert!(empty.is_empty());
    let mut empty_callback_calls = 0usize;
    let empty_streamed = engine
        .generate_batch_streaming(&[], |_, _| {
            empty_callback_calls += 1;
        })
        .expect("empty streaming batch");
    assert!(empty_streamed.is_empty());
    assert_eq!(empty_callback_calls, 0);

    let overflow_prompt = vec![1u32; MAX_CONTEXT];
    let overflow_error = engine
        .generate(&[overflow_prompt], 1, SamplingParams::greedy())
        .expect_err("context overflow must fail");
    assert!(matches!(overflow_error, EngineError::InvalidArgument(_)));
    let short_request = greedy_request(&RAW_PROMPT, 1);
    let too_many_error = engine
        .generate_batch(&[short_request.clone(), short_request.clone(), short_request])
        .expect_err("request count above max_sequences must fail");
    assert!(matches!(too_many_error, EngineError::InvalidArgument(_)));

    let raw_again = engine
        .generate(
            &[RAW_PROMPT.to_vec()],
            MAX_NEW_TOKENS,
            SamplingParams::greedy(),
        )
        .expect("generate raw prompt after stop");
    assert_eq!(raw_again, raw_outputs, "raw output after slot reuse");
    println!("qwen4 engine e2e passed");
}

struct StreamBatch {
    outputs: Vec<GenerateOutput>,
    traces: Vec<Vec<u32>>,
    events: Vec<(usize, u32)>,
}

fn stream_batch(engine: &mut Qwen4Engine, requests: &[GenerateRequest]) -> StreamBatch {
    let mut events = Vec::new();
    let mut traces = vec![Vec::new(); requests.len()];
    let outputs = engine
        .generate_batch_streaming(requests, |index, token| {
            events.push((index, token));
            traces[index].push(token);
        })
        .expect("streaming generate");
    StreamBatch {
        outputs,
        traces,
        events,
    }
}

fn assert_chunked_matches(
    label: &str,
    baseline: &mut Qwen4Engine,
    chunked: &mut Qwen4Engine,
    requests: &[GenerateRequest],
) -> Vec<GenerateOutput> {
    let base_outputs = baseline.generate_batch(requests).expect("baseline batch");
    let chunked_outputs = chunked.generate_batch(requests).expect("chunked batch");
    assert_eq!(
        chunked_outputs, base_outputs,
        "{label}: chunked outputs must match baseline"
    );
    let base_stream = stream_batch(baseline, requests);
    let chunked_stream = stream_batch(chunked, requests);
    assert_eq!(
        chunked_stream.outputs, base_stream.outputs,
        "{label}: chunked streaming outputs must match baseline"
    );
    assert_eq!(
        chunked_stream.traces, base_stream.traces,
        "{label}: chunked streaming traces must match baseline"
    );
    assert_eq!(
        chunked_stream.events, base_stream.events,
        "{label}: chunked streaming callback order must match baseline"
    );
    chunked_outputs
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and KESTREL_TEST_MODEL_DIR mini checkpoint"]
fn qwen4_engine_chunked_prefill_matches_baseline() {
    let Some((plugin_path, model_dir)) = resolve_fixture() else {
        return;
    };
    let mut baseline = load_qwen4_engine_with_config(&plugin_path, &model_dir, engine_config());
    let mut chunked = load_qwen4_engine_with_config(
        &plugin_path,
        &model_dir,
        engine_config_with_prefill_chunk(3),
    );

    let raw_requests = [greedy_request(&RAW_PROMPT, MAX_NEW_TOKENS)];
    let raw = assert_chunked_matches("raw", &mut baseline, &mut chunked, &raw_requests);
    assert_greedy_length("chunked raw", &raw, &RAW_EXPECTED);

    let zh_requests = [greedy_request(&CHAT_ZH_PROMPT, MAX_NEW_TOKENS)];
    let zh = assert_chunked_matches("chat_zh", &mut baseline, &mut chunked, &zh_requests);
    assert_greedy_length("chunked chat_zh", &zh, &CHAT_ZH_EXPECTED);

    let mixed_batch = [
        greedy_request(&RAW_PROMPT, BATCH_MAX_NEW_TOKENS),
        greedy_request(&CHAT_ZH_PROMPT, BATCH_MAX_NEW_TOKENS),
    ];
    let mixed = assert_chunked_matches("mixed batch", &mut baseline, &mut chunked, &mixed_batch);
    assert_eq!(
        mixed[0].tokens.as_slice(),
        &RAW_EXPECTED[..BATCH_MAX_NEW_TOKENS],
        "chunked mixed raw tokens"
    );
    assert_eq!(
        mixed[1].tokens.as_slice(),
        &CHAT_ZH_EXPECTED[..BATCH_MAX_NEW_TOKENS],
        "chunked mixed chat_zh tokens"
    );

    let stop_first = request_with_stops(&RAW_PROMPT, MAX_NEW_TOKENS, &[RAW_EXPECTED[0]]);
    let survivor = greedy_request(&CHAT_ZH_PROMPT, BATCH_MAX_NEW_TOKENS);
    let stop_batch = [stop_first, survivor];
    let stopped = assert_chunked_matches(
        "stop and survivor",
        &mut baseline,
        &mut chunked,
        &stop_batch,
    );
    assert_eq!(stopped[0].tokens, vec![RAW_EXPECTED[0]]);
    assert_eq!(stopped[0].finish_reason, FinishReason::StopToken);
    assert_eq!(
        stopped[1].tokens.as_slice(),
        &CHAT_ZH_EXPECTED[..BATCH_MAX_NEW_TOKENS]
    );
    assert_eq!(stopped[1].finish_reason, FinishReason::Length);

    let zero_and_one = [
        greedy_request(&RAW_PROMPT, 0),
        greedy_request(&RAW_PROMPT, 1),
    ];
    let finished =
        assert_chunked_matches("zero and one", &mut baseline, &mut chunked, &zero_and_one);
    assert!(finished[0].tokens.is_empty());
    assert_eq!(finished[0].finish_reason, FinishReason::Length);
    assert_eq!(finished[1].tokens, vec![RAW_EXPECTED[0]]);
    assert_eq!(finished[1].finish_reason, FinishReason::Length);
    println!("qwen4 chunked prefill e2e passed");
}
