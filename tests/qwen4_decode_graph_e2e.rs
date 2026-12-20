// SPDX-License-Identifier: Apache-2.0

//! End-to-end decode-graph checks on the mini Qwen4 checkpoint: graph-enabled
//! greedy/sampled/streaming/batch/prefix/QSA decode must match graph-disabled
//! eager decode exactly, capture/replay counters must advance only when the
//! backend exposes graph capture (UNSUPPORTED backends stay eager), and
//! excluded DFlash2 speculative verify must keep counters untouched.

use std::fs;
use std::path::{Path, PathBuf};

use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_engine::{GenerateOutput, GenerateRequest, SamplingParams};
use kestrel_model_qwen4::{Qwen4Engine, Qwen4EngineConfig};

#[allow(
    dead_code,
    reason = "Each integration binary uses a subset of the shared fixture"
)]
mod dflash2_fixture;

use dflash2_fixture::{RAW_PROMPT, TempDir, draft_spec, greedy_request, resolve_fixture};

const RAW_EXPECTED: [u32; 10] = [823, 47, 299, 47, 299, 47, 299, 47, 299, 47];
const PROMPT_BASE: [u32; 14] = [
    1, 100, 200, 300, 832, 311, 234, 1968, 2, 1388, 570, 811, 25, 26,
];

fn expected_graph_support() -> Option<bool> {
    match std::env::var("KESTREL_DECODE_GRAPH_EXPECT").ok().as_deref() {
        Some("capture") => Some(true),
        Some("eager") => Some(false),
        _ => None,
    }
}

fn engine_config(
    max_context: usize,
    max_sequences: usize,
    block_size: usize,
    kv_blocks: usize,
    prefix_state_slots: usize,
    dflash2_model_dir: Option<PathBuf>,
) -> Qwen4EngineConfig {
    Qwen4EngineConfig {
        max_context,
        max_sequences,
        block_size,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(kv_blocks),
        dflash2_model_dir,
        prefill_chunk_tokens: 0,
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

fn sampled_request(prompt: &[u32], max_new_tokens: usize) -> GenerateRequest {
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

fn prompt_pattern(len: usize, salt: usize) -> Vec<u32> {
    (0..len)
        .map(|index| PROMPT_BASE[(index + salt) % PROMPT_BASE.len()])
        .collect()
}

fn extension_tokens(len: usize) -> Vec<u32> {
    (0..len)
        .map(|index| 20 + (index as u32 * 37) % 900)
        .collect()
}

fn second_turn_prompt(first_prompt: &[u32], generated: &[u32], suffix_len: usize) -> Vec<u32> {
    let mut prompt = first_prompt.to_vec();
    prompt.extend_from_slice(&generated[..generated.len().min(8)]);
    prompt.extend_from_slice(&extension_tokens(suffix_len));
    prompt
}

struct StreamRun {
    outputs: Vec<GenerateOutput>,
    traces: Vec<Vec<u32>>,
    events: Vec<(usize, u32)>,
}

fn stream_run(engine: &mut Qwen4Engine, requests: &[GenerateRequest]) -> StreamRun {
    let mut events = Vec::new();
    let mut traces = vec![Vec::new(); requests.len()];
    let outputs = engine
        .generate_batch_streaming(requests, |index, token| {
            events.push((index, token));
            traces[index].push(token);
        })
        .expect("streaming generate");
    StreamRun {
        outputs,
        traces,
        events,
    }
}

fn assert_stream_runs_equal(label: &str, graph: &StreamRun, baseline: &StreamRun) {
    assert_eq!(graph.outputs, baseline.outputs, "{label}: outputs");
    assert_eq!(graph.traces, baseline.traces, "{label}: traces");
    assert_eq!(graph.events, baseline.events, "{label}: events");
}

fn counters(engine: &Qwen4Engine) -> (u64, u64) {
    (
        engine.decode_graph_captures(),
        engine.decode_graph_replays(),
    )
}

fn assert_graph_progress(
    label: &str,
    engine: &Qwen4Engine,
    before: (u64, u64),
    expected: Option<bool>,
) {
    let after = counters(engine);
    println!(
        "{label}: captures {} -> {} replays {} -> {}",
        before.0, after.0, before.1, after.1
    );
    match expected {
        Some(true) => {
            assert!(
                after.0 > before.0,
                "{label}: expected capture counter to advance ({before:?} -> {after:?})"
            );
            assert!(
                after.1 > before.1,
                "{label}: expected replay counter to advance ({before:?} -> {after:?})"
            );
        }
        Some(false) => {
            assert_eq!(
                after, before,
                "{label}: backend without graph support must stay eager"
            );
        }
        None => {
            if after != before {
                assert!(after.0 >= before.0 && after.1 >= before.1);
            }
        }
    }
}

#[test]
#[ignore = "requires built backend plugin and KESTREL_TEST_MODEL_DIR Qwen4 checkpoint"]
fn qwen4_decode_graph_matches_baseline_on_resident_decode_paths() {
    let Some((plugin_path, model_dir)) = resolve_fixture() else {
        return;
    };
    let expected = expected_graph_support();
    println!("plugin={} graph_expect={expected:?}", plugin_path.display());

    let raw_request = greedy_request(&RAW_PROMPT, 10);
    {
        let mut engine = load_engine(
            &plugin_path,
            &model_dir,
            engine_config(128, 2, 16, 64, 0, None),
        );
        assert!(engine.decode_graph_enabled(), "decode graph starts enabled");
        assert_eq!(counters(&engine), (0, 0));

        let graph_greedy = engine
            .generate_batch(std::slice::from_ref(&raw_request))
            .expect("graph-enabled greedy");
        assert_eq!(graph_greedy[0].tokens, RAW_EXPECTED);
        let greedy_counters = counters(&engine);
        println!(
            "greedy: captures={} replays={}",
            greedy_counters.0, greedy_counters.1
        );
        match expected {
            Some(true) => {
                assert!(greedy_counters.0 >= 1);
                assert!(greedy_counters.1 >= 1);
            }
            Some(false) => assert_eq!(greedy_counters, (0, 0)),
            None => {
                if greedy_counters != (0, 0) {
                    assert!(greedy_counters.0 >= 1 && greedy_counters.1 >= 1);
                }
            }
        }

        engine.set_decode_graph_enabled(false);
        assert!(!engine.decode_graph_enabled());
        let disabled_before = counters(&engine);
        let baseline_greedy = engine
            .generate_batch(std::slice::from_ref(&raw_request))
            .expect("disabled greedy");
        assert_eq!(baseline_greedy, graph_greedy);
        assert_eq!(
            counters(&engine),
            disabled_before,
            "disabled graph must not capture or replay"
        );

        let sampled = sampled_request(&RAW_PROMPT, 10);
        let baseline_sampled = engine
            .generate_batch(std::slice::from_ref(&sampled))
            .expect("disabled sampled");
        engine.set_decode_graph_enabled(true);
        let sampled_before = counters(&engine);
        let graph_sampled = engine
            .generate_batch(std::slice::from_ref(&sampled))
            .expect("graph-enabled sampled");
        assert_eq!(graph_sampled, baseline_sampled);
        assert_graph_progress("sampled", &engine, sampled_before, expected);

        let batch_requests = [
            greedy_request(&RAW_PROMPT, 8),
            sampled_request(&RAW_PROMPT, 5),
        ];
        engine.set_decode_graph_enabled(false);
        let baseline_batch = stream_run(&mut engine, &batch_requests);
        engine.set_decode_graph_enabled(true);
        let batch_before = counters(&engine);
        let graph_batch = stream_run(&mut engine, &batch_requests);
        assert_stream_runs_equal("streaming batch", &graph_batch, &baseline_batch);
        assert_graph_progress("streaming batch", &engine, batch_before, expected);
        println!("dense decode graph parity passed");
    }

    if expected == Some(true) {
        {
            let mut prefix_engine = load_engine(
                &plugin_path,
                &model_dir,
                engine_config(128, 2, 16, 64, 4, None),
            );
            prefix_engine.set_decode_graph_enabled(false);
            let first_prompt = prompt_pattern(28, 0);
            let first_request = greedy_request(&first_prompt, 10);
            let baseline_first = prefix_engine
                .generate_batch(std::slice::from_ref(&first_request))
                .expect("disabled prefix first turn");
            let second_prompt = second_turn_prompt(&first_prompt, &baseline_first[0].tokens, 8);
            let second_request = greedy_request(&second_prompt, 10);
            let baseline_second = prefix_engine
                .generate_batch(std::slice::from_ref(&second_request))
                .expect("disabled prefix second turn");
            assert_eq!(counters(&prefix_engine), (0, 0));

            prefix_engine.set_decode_graph_enabled(true);
            let graph_first = prefix_engine
                .generate_batch(std::slice::from_ref(&first_request))
                .expect("graph prefix first turn");
            assert_eq!(graph_first, baseline_first);
            let graph_second = prefix_engine
                .generate_batch(std::slice::from_ref(&second_request))
                .expect("graph prefix second turn");
            assert_eq!(graph_second, baseline_second);
            let prefix_counters = counters(&prefix_engine);
            println!("prefix graph counters={prefix_counters:?}");
            assert!(prefix_counters.0 >= 1);
            assert!(prefix_counters.1 >= 1);
            println!("prefix cache decode graph parity passed");
        }
        {
            let mut qsa_engine = load_engine(
                &plugin_path,
                &model_dir,
                engine_config(1024, 1, 16, 128, 0, None),
            );
            qsa_engine.set_decode_graph_enabled(false);
            let baseline_qsa = qsa_engine
                .generate_batch(std::slice::from_ref(&raw_request))
                .expect("disabled QSA decode");
            assert_eq!(baseline_qsa[0].tokens, RAW_EXPECTED);
            assert_eq!(counters(&qsa_engine), (0, 0));
            qsa_engine.set_decode_graph_enabled(true);
            let qsa_before = counters(&qsa_engine);
            let graph_qsa = qsa_engine
                .generate_batch(std::slice::from_ref(&raw_request))
                .expect("graph QSA decode");
            assert_eq!(graph_qsa, baseline_qsa);
            assert_graph_progress("qsa", &qsa_engine, qsa_before, Some(true));
            println!("QSA decode graph parity passed");
        }
        {
            let draft_dir = TempDir::new("kestrel-qwen4-decode-graph-draft");
            let spec = draft_spec(&model_dir.join("config.json"));
            spec.write_safetensors(&draft_dir.path().join("model.safetensors"));
            fs::write(
                draft_dir.path().join("config.json"),
                spec.config_json().to_string(),
            )
            .expect("write draft config.json");
            let mut dflash_engine = load_engine(
                &plugin_path,
                &model_dir,
                engine_config(128, 2, 16, 64, 0, Some(draft_dir.path().to_path_buf())),
            );
            assert!(dflash_engine.dflash2_active());
            assert!(dflash_engine.decode_graph_enabled());
            let outputs = dflash_engine
                .generate_batch(&[greedy_request(&RAW_PROMPT, 8)])
                .expect("dflash2 decode");
            assert_eq!(outputs[0].tokens.as_slice(), &RAW_EXPECTED[..8]);
            assert_eq!(counters(&dflash_engine), (0, 0));
            assert!(dflash_engine.spec_stats().draft_rounds > 0);
            println!(
                "excluded DFlash2 verify stayed eager: stats={:?}",
                dflash_engine.spec_stats()
            );
        }
    }
    println!("qwen4 decode graph e2e passed (graph_expect={expected:?})");
}
