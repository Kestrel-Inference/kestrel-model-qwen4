// SPDX-License-Identifier: Apache-2.0

//! Env-gated e2e test for the Qwen4 Model Package ABI adapter: loads the
//! staged `kestrel-model-qwen4` cdylib through the host loader and compares
//! greedy generation against the direct `kestrel_model_qwen4::Qwen4Engine` path.

use std::path::{Path, PathBuf};

use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_engine::{
    EngineConfig, FinishReason, GenerateRequest, LoadedEngine, SamplingParams, StageBackend,
    ThinkingBudget,
};
use kestrel_model_qwen4::{Qwen4Engine, Qwen4EngineConfig};

const MAX_CONTEXT: usize = 128;
const MAX_SEQUENCES: usize = 2;
const BLOCK_SIZE: usize = 16;
const KV_BLOCKS: usize = 64;
const RAW_PROMPT: [u32; 4] = [1, 100, 200, 300];
const CHAT_ZH_PROMPT: [u32; 18] = [
    1, 832, 311, 234, 1968, 2, 234, 1, 1388, 570, 811, 234, 25, 234, 234, 26, 234, 234,
];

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

fn resolve_fixture() -> Option<(PathBuf, PathBuf, PathBuf)> {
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
    let Some(package_path) = std::env::var_os("KESTREL_MODEL_PACKAGE_PATH") else {
        println!("skip: KESTREL_MODEL_PACKAGE_PATH is not set");
        return None;
    };
    Some((plugin_path, model_dir, PathBuf::from(package_path)))
}

fn qwen4_engine_config() -> Qwen4EngineConfig {
    Qwen4EngineConfig {
        prefix_state_slots: 4,
        radix_eviction_policy: Default::default(),
        hybrid_checkpoints_level: Default::default(),
        post_load_vram_reserve_bytes: 0,
        max_context: MAX_CONTEXT,
        max_sequences: MAX_SEQUENCES,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(KV_BLOCKS),
        dflash2_model_dir: None,
        prefill_chunk_tokens: 0,
        runtime: Default::default(),
    }
}

fn package_engine_config() -> EngineConfig {
    let mut options = serde_json::Map::new();
    options.insert("prefixStateSlots".to_string(), 4.into());
    options.insert("prefillChunkTokens".to_string(), 0.into());
    options.insert("vramReserveBytes".to_string(), 0.into());
    options.insert("disableDflash2".to_string(), true.into());
    EngineConfig {
        max_context: MAX_CONTEXT,
        max_sequences: MAX_SEQUENCES,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(KV_BLOCKS),
        post_load_vram_reserve_bytes: 0,
        model_options: options,
    }
}

fn model_vocab_size(model_dir: &Path) -> u32 {
    let text = std::fs::read_to_string(model_dir.join("config.json")).expect("read target config");
    let value: serde_json::Value = serde_json::from_str(&text).expect("parse target config");
    let text_config = value.get("text_config").unwrap_or(&value);
    let vocab = text_config["vocab_size"]
        .as_u64()
        .expect("config vocab_size");
    u32::try_from(vocab).expect("vocab_size fits u32")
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

#[test]
#[ignore]
fn qwen4_model_package_matches_static_engine() {
    let Some((plugin_path, model_dir, package_path)) = resolve_fixture() else {
        return;
    };
    let backend = StageBackend {
        plugin_path: plugin_path.clone(),
        device_index: 0,
    };
    let mut static_engine = Qwen4Engine::load(&plugin_path, &model_dir, qwen4_engine_config())
        .expect("load static Qwen4 engine");
    let mut package_engine =
        LoadedEngine::load_package(&package_path, &backend, &model_dir, package_engine_config())
            .expect("load Qwen4 model package");
    assert!(
        matches!(package_engine, LoadedEngine::Package(_)),
        "expected Package variant"
    );

    let out_of_range_backend = StageBackend {
        plugin_path: plugin_path.clone(),
        device_index: 1,
    };
    let device_error = LoadedEngine::load_package(
        &package_path,
        &out_of_range_backend,
        &model_dir,
        package_engine_config(),
    )
    .err()
    .expect("out-of-range device index must reach package engine_create");
    assert!(
        device_error.to_string().contains("INVALID_ARG"),
        "unexpected error: {device_error:#}"
    );

    let requests = vec![greedy(&RAW_PROMPT, 10), greedy(&CHAT_ZH_PROMPT, 10)];
    let static_outputs = static_engine
        .generate_batch(&requests)
        .expect("static generate");
    let package_outputs = package_engine
        .generate_batch(&requests)
        .expect("package generate");
    assert_eq!(package_outputs, static_outputs);
    assert!(
        package_outputs
            .iter()
            .all(|output| output.finish_reason == FinishReason::Length)
    );

    let mut streamed = Vec::new();
    let package_stream = package_engine
        .generate_batch_streaming(&requests, |index, token| streamed.push((index, token)))
        .expect("package streaming");
    assert_eq!(package_stream, static_outputs);
    let static_streamed = {
        let mut events = Vec::new();
        let outputs = static_engine
            .generate_batch_streaming(&requests, |index, token| events.push((index, token)))
            .expect("static streaming");
        assert_eq!(outputs, static_outputs);
        events
    };
    assert_eq!(streamed, static_streamed);

    // Batch/package path also honours stop tokens.
    let stop_request = GenerateRequest {
        session_id: 0,
        thinking_budget: None,
        prompt: RAW_PROMPT.to_vec(),
        max_new_tokens: 10,
        sampling: SamplingParams::greedy(),
        stop_tokens: vec![47],
        media: Vec::new(),
    };
    let static_stop = static_engine
        .generate_batch(std::slice::from_ref(&stop_request))
        .expect("static stop");
    let package_stop = package_engine
        .generate_batch(std::slice::from_ref(&stop_request))
        .expect("package stop");
    assert_eq!(package_stop, static_stop);
    if let Some(output) = package_stop.first() {
        assert_eq!(output.finish_reason, FinishReason::StopToken);
    }

    assert!(
        package_engine.prefix_cache_stats().is_some(),
        "Qwen4 package adapter reports prefix-cache stats through ABI v1.0"
    );
    assert_eq!(package_engine.spec_stats(), static_engine.spec_stats());
    assert_eq!(package_engine.spec_stats().draft_rounds, 0);
    assert_eq!(
        package_engine.prefix_cache_stats(),
        static_engine.prefix_cache_stats()
    );
    assert_eq!(
        package_engine.prefix_cache_tier_metrics(),
        static_engine.prefix_cache_tier_metrics()
    );

    let mut close_token = model_vocab_size(&model_dir) - 1;
    while static_outputs[0].tokens.contains(&close_token) {
        close_token -= 1;
    }
    let budget_request = GenerateRequest {
        session_id: 77,
        thinking_budget: Some(ThinkingBudget {
            max_tokens: 1,
            close_token,
        }),
        ..greedy(&RAW_PROMPT, 6)
    };
    let static_budget = static_engine
        .generate_batch(std::slice::from_ref(&budget_request))
        .expect("static thinking budget");
    let package_budget = package_engine
        .generate_batch(std::slice::from_ref(&budget_request))
        .expect("package thinking budget");
    assert_eq!(package_budget, static_budget);
    assert_eq!(package_budget[0].tokens[1], close_token);
    assert_eq!(package_budget[0].finish_reason, FinishReason::Length);
    let _ = Path::new(&plugin_path);
}
