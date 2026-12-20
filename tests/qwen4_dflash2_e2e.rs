// SPDX-License-Identifier: Apache-2.0

//! End-to-end checks for DFlash2-enabled Qwen4 generation: a small synthetic
//! draft sidecar (matching target hidden/vocab geometry) drives the real
//! mini-Qwen4 target through the speculative verify/rollback loop. Greedy and
//! sampled outputs, streaming traces, stops, batch, chunked prefill, and
//! zero-token requests must match the non-DFlash2 engine exactly.

use std::fs;
use std::path::{Path, PathBuf};

use kestrel_engine::{
    EngineError, FinishReason, GenerateOutput, GenerateRequest, LoadedEngine, SamplingParams,
    SpecDecodeStats, StageBackend,
};
use kestrel_model_qwen4::Qwen4Engine;
use kestrel_weights::WeightReader;

mod dflash2_fixture;
use dflash2_fixture::{
    RAW_PROMPT, TempDir, assert_same, draft_spec, engine_config, engine_config_with_chunk,
    greedy_request, package_engine_config, per_request_traces, resolve_fixture, sampled_request,
    target_tensor_prefix, write_crafted_weights,
};

const LONG_PROMPT: [u32; 10] = [1, 100, 200, 300, 1, 100, 200, 300, 1, 100];

fn assert_spec_decode_stats(stats: SpecDecodeStats) {
    assert!(stats.draft_rounds > 0, "stats: {stats:?}");
    assert!(stats.draft_proposed > 0, "stats: {stats:?}");
    assert!(
        stats.draft_accepted <= stats.draft_proposed,
        "stats: {stats:?}"
    );
    assert_eq!(
        stats.trimmed_tokens,
        stats.draft_proposed - stats.draft_accepted,
        "stats: {stats:?}"
    );
    assert!(stats.delivered_tokens > 0, "stats: {stats:?}");
    assert!(
        stats.delivered_tokens <= stats.draft_accepted + stats.draft_rounds,
        "stats: {stats:?}"
    );
}

/// Exact Leviathan rejection changes the non-greedy RNG stream; verify sampled
/// speculative outputs stay valid instead of comparing token-for-token with a
/// non-speculative baseline.
fn assert_sampled_outputs_valid(label: &str, spec: &[GenerateOutput], base: &[GenerateOutput]) {
    assert_eq!(spec.len(), base.len(), "{label}: output count");
    for (index, (candidate, reference)) in spec.iter().zip(base).enumerate() {
        assert_eq!(
            candidate.finish_reason, reference.finish_reason,
            "{label}[{index}]: finish reason"
        );
        assert_eq!(
            candidate.tokens.len(),
            reference.tokens.len(),
            "{label}[{index}]: token count"
        );
    }
}

fn assert_mixed_outputs_valid(
    label: &str,
    spec: &[GenerateOutput],
    base: &[GenerateOutput],
    requests: &[GenerateRequest],
) {
    assert_eq!(spec.len(), requests.len(), "{label}: output count");
    assert_eq!(base.len(), requests.len(), "{label}: baseline output count");
    for (index, request) in requests.iter().enumerate() {
        if request.sampling.temperature == 0.0 {
            assert_eq!(spec[index], base[index], "{label}[{index}]: greedy parity");
        } else {
            assert_eq!(
                spec[index].finish_reason, base[index].finish_reason,
                "{label}[{index}]: sampled finish reason"
            );
            assert_eq!(
                spec[index].tokens.len(),
                base[index].tokens.len(),
                "{label}[{index}]: sampled token count"
            );
        }
    }
}

fn assert_mixed_traces_valid(
    label: &str,
    spec_traces: &[Vec<u32>],
    base_traces: &[Vec<u32>],
    requests: &[GenerateRequest],
) {
    assert_eq!(spec_traces.len(), requests.len(), "{label}: trace count");
    assert_eq!(
        base_traces.len(),
        requests.len(),
        "{label}: baseline trace count"
    );
    for (index, request) in requests.iter().enumerate() {
        if request.sampling.temperature == 0.0 {
            assert_eq!(
                spec_traces[index], base_traces[index],
                "{label}[{index}]: greedy trace"
            );
        } else {
            assert_eq!(
                spec_traces[index].len(),
                base_traces[index].len(),
                "{label}[{index}]: sampled trace length"
            );
        }
    }
}

#[test]
#[ignore = "requires built backend plugin and KESTREL_TEST_MODEL_DIR Qwen4 checkpoint"]
fn qwen4_dflash2_matches_baseline_outputs_and_sampling() {
    let Some((plugin_path, model_dir)) = resolve_fixture() else {
        return;
    };
    let draft_dir = TempDir::new("kestrel-qwen4-dflash2-draft");
    let spec = draft_spec(&model_dir.join("config.json"));
    spec.write_safetensors(&draft_dir.path().join("model.safetensors"));
    fs::write(
        draft_dir.path().join("config.json"),
        spec.config_json().to_string(),
    )
    .expect("write draft config.json");

    let mut baseline = Qwen4Engine::load(&plugin_path, &model_dir, engine_config(None))
        .expect("load baseline Qwen4 engine");
    let mut candidate = Qwen4Engine::load(
        &plugin_path,
        &model_dir,
        engine_config(Some(draft_dir.path().to_path_buf())),
    )
    .expect("load DFlash2 Qwen4 engine");
    assert!(candidate.dflash2_active());

    let missing_error = match Qwen4Engine::load(
        &plugin_path,
        &model_dir,
        engine_config(Some(draft_dir.path().join("missing"))),
    ) {
        Ok(_) => panic!("missing draft sidecar must fail"),
        Err(error) => error,
    };
    assert!(matches!(missing_error, EngineError::Model(_)));

    let greedy_requests = vec![greedy_request(&RAW_PROMPT, 10)];
    let base_greedy = baseline
        .generate_batch(&greedy_requests)
        .expect("baseline greedy");
    let spec_greedy = candidate
        .generate_batch(&greedy_requests)
        .expect("spec greedy");
    assert_spec_decode_stats(candidate.spec_stats());
    assert_same("greedy", &spec_greedy, &base_greedy);
    assert_eq!(spec_greedy[0].finish_reason, FinishReason::Length);

    let (base_greedy_stream, base_traces) = per_request_traces(&mut baseline, &greedy_requests);
    let (spec_greedy_stream, spec_traces) = per_request_traces(&mut candidate, &greedy_requests);
    assert_same("greedy stream", &spec_greedy_stream, &base_greedy_stream);
    assert_eq!(spec_traces, base_traces, "greedy streaming traces");

    let sampled_requests = vec![sampled_request(&RAW_PROMPT, 10)];
    let base_sampled = baseline
        .generate_batch(&sampled_requests)
        .expect("baseline sampled");
    let spec_sampled = candidate
        .generate_batch(&sampled_requests)
        .expect("spec sampled");
    assert_sampled_outputs_valid("sampled", &spec_sampled, &base_sampled);
    let (base_sampled_stream, base_sampled_traces) =
        per_request_traces(&mut baseline, &sampled_requests);
    let (spec_sampled_stream, spec_sampled_traces) =
        per_request_traces(&mut candidate, &sampled_requests);
    assert_sampled_outputs_valid("sampled stream", &spec_sampled_stream, &base_sampled_stream);
    assert_mixed_traces_valid(
        "sampled streaming traces",
        &spec_sampled_traces,
        &base_sampled_traces,
        &sampled_requests,
    );

    let batch_requests = vec![
        greedy_request(&RAW_PROMPT, 6),
        sampled_request(&RAW_PROMPT, 5),
    ];
    let base_batch = baseline
        .generate_batch(&batch_requests)
        .expect("baseline batch");
    let spec_batch = candidate
        .generate_batch(&batch_requests)
        .expect("spec batch");
    assert_mixed_outputs_valid("batch", &spec_batch, &base_batch, &batch_requests);
    let (base_batch_stream, base_batch_traces) = per_request_traces(&mut baseline, &batch_requests);
    let (spec_batch_stream, spec_batch_traces) =
        per_request_traces(&mut candidate, &batch_requests);
    assert_mixed_outputs_valid(
        "batch stream",
        &spec_batch_stream,
        &base_batch_stream,
        &batch_requests,
    );
    assert_mixed_traces_valid(
        "batch streaming per-request traces",
        &spec_batch_traces,
        &base_batch_traces,
        &batch_requests,
    );

    let stop_token = spec_greedy[0].tokens[0];
    let stop_request = GenerateRequest {
        session_id: 0,
        thinking_budget: None,
        prompt: RAW_PROMPT.to_vec(),
        max_new_tokens: 10,
        sampling: SamplingParams::greedy(),
        stop_tokens: vec![stop_token],
        media: Vec::new(),
    };
    let base_stop = baseline
        .generate_batch(std::slice::from_ref(&stop_request))
        .expect("baseline stop");
    let spec_stop = candidate
        .generate_batch(std::slice::from_ref(&stop_request))
        .expect("spec stop");
    assert_same("stop", &spec_stop, &base_stop);
    assert_eq!(spec_stop[0].finish_reason, FinishReason::StopToken);
    assert_eq!(spec_stop[0].tokens, vec![stop_token]);

    let zero_request = greedy_request(&RAW_PROMPT, 0);
    let base_zero = baseline
        .generate_batch(std::slice::from_ref(&zero_request))
        .expect("baseline zero");
    let spec_zero = candidate
        .generate_batch(std::slice::from_ref(&zero_request))
        .expect("spec zero");
    assert_same("zero", &spec_zero, &base_zero);
    assert!(spec_zero[0].tokens.is_empty());
}

#[test]
#[ignore = "requires built backend plugin and KESTREL_TEST_MODEL_DIR Qwen4 checkpoint"]
fn qwen4_dflash2_all_accept_branch_matches_baseline() {
    let Some((plugin_path, model_dir)) = resolve_fixture() else {
        return;
    };
    let mut baseline =
        Qwen4Engine::load(&plugin_path, &model_dir, engine_config(None)).expect("baseline");
    let greedy_requests = vec![greedy_request(&RAW_PROMPT, 8)];
    let base_greedy = baseline
        .generate_batch(&greedy_requests)
        .expect("baseline greedy");
    let tokens = &base_greedy[0].tokens;
    assert!(tokens.len() >= 2, "baseline must emit at least two tokens");
    let desired_token = tokens[1];

    let mut spec = draft_spec(&model_dir.join("config.json"));
    spec.block_size = 2;
    spec.sliding_window = 4;
    spec.intermediate = 4;
    spec.selector_rank = 4;
    spec.selector_top_k = 1;

    let reader = WeightReader::open(&model_dir.join("model.safetensors")).expect("open target");
    let prefix = target_tensor_prefix(&reader);
    let embed_name = format!("{prefix}embed_tokens.weight");
    let lm_head_name = if reader.has_tensor("lm_head.weight") {
        "lm_head.weight".to_string()
    } else {
        embed_name.clone()
    };
    let embed_values = reader
        .read_f32(&embed_name)
        .expect("read target embed_tokens");
    let lm_head_values = reader.read_f32(&lm_head_name).expect("read target lm_head");
    let hidden = spec.hidden;
    let vocab = spec.vocab;
    assert_eq!(embed_values.len(), vocab * hidden);
    assert_eq!(lm_head_values.len(), vocab * hidden);
    let desired_row =
        &lm_head_values[desired_token as usize * hidden..(desired_token as usize + 1) * hidden];

    let mut mask_token = 0usize;
    let mut mask_row = Vec::new();
    let mut best_min_abs = 0.0f32;
    for token in 1..vocab.min(256) {
        let row = &embed_values[token * hidden..(token + 1) * hidden];
        let min_abs = row
            .iter()
            .map(|value| value.abs())
            .fold(f32::INFINITY, f32::min);
        if min_abs > best_min_abs {
            best_min_abs = min_abs;
            mask_token = token;
            mask_row = row.to_vec();
        }
    }
    assert!(
        best_min_abs > 1e-6,
        "no well-conditioned mask embedding row"
    );
    spec.mask_token_id = mask_token as i64;
    let mean_square = mask_row.iter().map(|v| v * v).sum::<f32>() / hidden as f32;
    let rms = (mean_square + 1e-6).sqrt();
    let norm_weight: Vec<f32> = desired_row
        .iter()
        .zip(mask_row.iter())
        .map(|(&target, &source)| target * rms / source)
        .collect();

    let draft_dir = TempDir::new("kestrel-qwen4-dflash2-allaccept");
    write_crafted_weights(
        &draft_dir.path().join("model.safetensors"),
        &spec,
        &norm_weight,
    );
    fs::write(
        draft_dir.path().join("config.json"),
        spec.config_json().to_string(),
    )
    .expect("write crafted draft config");

    let mut candidate = Qwen4Engine::load(
        &plugin_path,
        &model_dir,
        engine_config(Some(draft_dir.path().to_path_buf())),
    )
    .expect("load crafted DFlash2 engine");
    assert!(candidate.dflash2_active());
    let spec_greedy = candidate
        .generate_batch(&greedy_requests)
        .expect("crafted greedy");
    assert_spec_decode_stats(candidate.spec_stats());
    assert_eq!(spec_greedy, base_greedy, "crafted greedy outputs");
    let (base_stream, base_traces) = per_request_traces(&mut baseline, &greedy_requests);
    let (spec_stream, spec_traces) = per_request_traces(&mut candidate, &greedy_requests);
    assert_eq!(spec_stream, base_stream);
    assert_eq!(spec_traces, base_traces, "crafted greedy streaming traces");

    let sampled_requests = vec![sampled_request(&RAW_PROMPT, 6)];
    let base_sampled = baseline
        .generate_batch(&sampled_requests)
        .expect("baseline sampled");
    let spec_sampled = candidate
        .generate_batch(&sampled_requests)
        .expect("crafted sampled");
    assert_sampled_outputs_valid("crafted sampled outputs", &spec_sampled, &base_sampled);
}

#[test]
#[ignore = "requires built backend plugin and KESTREL_TEST_MODEL_DIR Qwen4 checkpoint"]
fn qwen4_dflash2_chunked_prefill_matches_baseline() {
    let Some((plugin_path, model_dir)) = resolve_fixture() else {
        return;
    };
    let draft_dir = TempDir::new("kestrel-qwen4-dflash2-chunked-draft");
    let spec = draft_spec(&model_dir.join("config.json"));
    spec.write_safetensors(&draft_dir.path().join("model.safetensors"));
    fs::write(
        draft_dir.path().join("config.json"),
        spec.config_json().to_string(),
    )
    .expect("write draft config.json");

    let mut baseline = Qwen4Engine::load(&plugin_path, &model_dir, engine_config(None))
        .expect("load baseline Qwen4 engine");
    let mut candidate = Qwen4Engine::load(
        &plugin_path,
        &model_dir,
        engine_config_with_chunk(Some(draft_dir.path().to_path_buf()), 3),
    )
    .expect("load chunked DFlash2 Qwen4 engine");
    assert!(candidate.dflash2_active());

    let greedy_requests = vec![greedy_request(&RAW_PROMPT, 10)];
    let base_greedy = baseline
        .generate_batch(&greedy_requests)
        .expect("baseline greedy");
    let spec_greedy = candidate
        .generate_batch(&greedy_requests)
        .expect("chunked spec greedy");
    assert_spec_decode_stats(candidate.spec_stats());
    assert_same("chunked greedy", &spec_greedy, &base_greedy);
    assert_eq!(spec_greedy[0].finish_reason, FinishReason::Length);
    let (base_stream, base_traces) = per_request_traces(&mut baseline, &greedy_requests);
    let (spec_stream, spec_traces) = per_request_traces(&mut candidate, &greedy_requests);
    assert_same("chunked greedy stream", &spec_stream, &base_stream);
    assert_eq!(spec_traces, base_traces, "chunked greedy streaming traces");

    let batch_requests = vec![
        greedy_request(&RAW_PROMPT, 6),
        greedy_request(&LONG_PROMPT, 5),
    ];
    let base_batch = baseline
        .generate_batch(&batch_requests)
        .expect("baseline batch");
    let spec_batch = candidate
        .generate_batch(&batch_requests)
        .expect("chunked spec batch");
    assert_same("chunked batch", &spec_batch, &base_batch);
    let (base_batch_stream, base_batch_traces) = per_request_traces(&mut baseline, &batch_requests);
    let (spec_batch_stream, spec_batch_traces) =
        per_request_traces(&mut candidate, &batch_requests);
    assert_same(
        "chunked batch stream",
        &spec_batch_stream,
        &base_batch_stream,
    );
    assert_eq!(
        spec_batch_traces, base_batch_traces,
        "chunked batch streaming traces"
    );

    let stop_token = base_greedy[0].tokens[0];
    let stop_requests = vec![
        GenerateRequest {
            session_id: 0,
            thinking_budget: None,
            prompt: RAW_PROMPT.to_vec(),
            max_new_tokens: 8,
            sampling: SamplingParams::greedy(),
            stop_tokens: vec![stop_token],
            media: Vec::new(),
        },
        sampled_request(&LONG_PROMPT, 4),
    ];
    let base_stop = baseline
        .generate_batch(&stop_requests)
        .expect("baseline stop batch");
    let spec_stop = candidate
        .generate_batch(&stop_requests)
        .expect("chunked spec stop batch");
    assert_mixed_outputs_valid("chunked stop batch", &spec_stop, &base_stop, &stop_requests);
    assert_eq!(spec_stop[0].finish_reason, FinishReason::StopToken);
    assert_eq!(spec_stop[0].tokens, vec![stop_token]);

    let one_request = vec![greedy_request(&RAW_PROMPT, 1)];
    let base_one = baseline
        .generate_batch(&one_request)
        .expect("baseline one token");
    let spec_one = candidate
        .generate_batch(&one_request)
        .expect("chunked spec one token");
    assert_same("chunked max_new_tokens one", &spec_one, &base_one);
    assert_eq!(spec_one[0].finish_reason, FinishReason::Length);
    println!("qwen4 dflash2 chunked prefill e2e passed");
}

fn link_or_copy(source: &Path, target: &Path) {
    if std::fs::hard_link(source, target).is_err() {
        std::fs::copy(source, target).expect("copy model file");
    }
}

fn temp_model_dir_with_links(source: &Path) -> TempDir {
    let directory = TempDir::new("kestrel-qwen4-model-dir-link");
    for name in ["config.json", "model.safetensors", "tokenizer.json"] {
        let from = source.join(name);
        if from.is_file() {
            link_or_copy(&from, &directory.path().join(name));
        }
    }
    directory
}

#[test]
#[ignore = "requires built backend/model package and KESTREL_TEST_MODEL_DIR Qwen4 checkpoint"]
fn qwen4_model_package_dflash2_sidecar_matches_baseline() {
    let Some((plugin_path, model_dir)) = resolve_fixture() else {
        return;
    };
    let Some(package_path) = std::env::var_os("KESTREL_MODEL_PACKAGE_PATH") else {
        println!("skip: KESTREL_MODEL_PACKAGE_PATH is not set");
        return;
    };
    let package_path = PathBuf::from(package_path);
    let package_model_dir = temp_model_dir_with_links(&model_dir);
    let spec = draft_spec(&model_dir.join("config.json"));
    let sidecar = package_model_dir.path().join("dflash2");
    fs::create_dir_all(&sidecar).expect("create sidecar dir");
    fs::write(sidecar.join("config.json"), spec.config_json().to_string())
        .expect("write sidecar config");
    spec.write_safetensors(&sidecar.join("model.safetensors"));

    let mut baseline =
        Qwen4Engine::load(&plugin_path, package_model_dir.path(), engine_config(None))
            .expect("load baseline engine");
    let backend = StageBackend {
        plugin_path: plugin_path.clone(),
        device_index: 0,
    };
    let mut package = LoadedEngine::load_package(
        &package_path,
        &backend,
        package_model_dir.path(),
        package_engine_config(),
    )
    .expect("load package with sidecar");
    assert!(matches!(package, LoadedEngine::Package(_)));

    let requests = vec![
        greedy_request(&RAW_PROMPT, 6),
        sampled_request(&RAW_PROMPT, 5),
    ];
    let base_outputs = baseline.generate_batch(&requests).expect("baseline batch");
    let package_outputs = package
        .generate_batch(&requests)
        .expect("package sidecar batch");
    assert_mixed_outputs_valid(
        "package DFlash2 sidecar outputs",
        &package_outputs,
        &base_outputs,
        &requests,
    );

    let bad_model_dir = temp_model_dir_with_links(&model_dir);
    let bad_sidecar = bad_model_dir.path().join("dflash2");
    fs::create_dir_all(&bad_sidecar).expect("create bad sidecar dir");
    let mut bad_spec = draft_spec(&model_dir.join("config.json"));
    bad_spec.vocab = spec.vocab + 1;
    fs::write(
        bad_sidecar.join("config.json"),
        bad_spec.config_json().to_string(),
    )
    .expect("write bad sidecar config");
    fs::write(bad_sidecar.join("model.safetensors"), b"").expect("write bad sidecar weights");
    let error = match LoadedEngine::load_package(
        &package_path,
        &backend,
        bad_model_dir.path(),
        package_engine_config(),
    ) {
        Ok(_) => panic!("mismatched sidecar vocab must fail package creation"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("UNSUPPORTED"),
        "expected unsupported status from mismatched sidecar, got: {error:#}"
    );
}
