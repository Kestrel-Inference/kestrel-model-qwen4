// SPDX-License-Identifier: Apache-2.0

//! End-to-end validation of the backend-op DFlash2 draft forward against the
//! pure-Rust `kestrel-dflash2` CPU reference on a small synthetic checkpoint.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use kestrel_backend::{Plugin, PreparedWeight, WeightView};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_dflash2::{
    AttentionWeights, ConvWeights, DraftBlockInput, DraftConfig, DraftContextInput, DraftModel,
    DraftWeights, LayerWeights, MlpWeights, SamplingParams, SelectorInput,
};
use kestrel_model_qwen4::{DFlash2Draft, DFlash2LoadOptions, Qwen4Taps, Qwen4WeightQuant};
use kestrel_weights::{WeightReader, decode_to_f32, encode_f32_values};
#[allow(dead_code)]
mod dflash2_fixture;
const HIDDEN: usize = 32;
const VOCAB: usize = 32;
const NUM_LAYERS: usize = 2;
const NUM_HEADS: usize = 4;
const NUM_KV_HEADS: usize = 2;
const HEAD_DIM: usize = 8;
const INTERMEDIATE: usize = 64;
const SLIDING_WINDOW: usize = 8;
const BLOCK_SIZE: usize = 4;
const MASK_TOKEN_ID: i64 = 7;
const CONV_KERNEL: usize = 2;
const CONV_GROUP: usize = 16;
const SELECTOR_RANK: usize = 8;
const SELECTOR_TOP_K: usize = 4;
const ANCHOR_TOKEN_ID: u32 = 3;

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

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

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kestrel-dflash2-draft-{}-{nanos}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn tiny_config() -> DraftConfig {
    DraftConfig {
        hidden_size: HIDDEN,
        vocab_size: VOCAB,
        num_hidden_layers: NUM_LAYERS,
        num_attention_heads: NUM_HEADS,
        num_key_value_heads: NUM_KV_HEADS,
        head_dim: HEAD_DIM,
        intermediate_size: INTERMEDIATE,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        sliding_window: SLIDING_WINDOW,
        block_size: BLOCK_SIZE,
        target_layer_ids: vec![1, 3],
        mask_token_id: MASK_TOKEN_ID,
        conv_kernel_size: CONV_KERNEL,
        conv_group_size: CONV_GROUP,
        selector_rank: SELECTOR_RANK,
        selector_top_k: SELECTOR_TOP_K,
        output_multiplier: 1.0,
    }
}

fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let raw = ((index * 13 + seed * 7) % 17) as f32 / 17.0;
            (raw - 0.4) * 0.1
        })
        .collect()
}

fn build_weights(config: &DraftConfig) -> DraftWeights {
    let hidden = config.hidden_size;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let intermediate = config.intermediate_size;
    let rank = config.selector_rank;
    let vocab = config.vocab_size;
    let conv_width = 2 * config.conv_kernel_size * config.num_conv_groups();
    let conv_kernel_len = 2 * config.conv_kernel_size * hidden;
    let conv = |seed: usize| ConvWeights {
        kernel_projection: values(conv_width * hidden, seed),
        base_kernel: values(conv_kernel_len, seed + 1),
    };
    let mut layers = Vec::new();
    for layer_index in 0..config.num_hidden_layers {
        let seed = 2 + layer_index * 16;
        layers.push(LayerWeights {
            input_layernorm: vec![1.0; hidden],
            post_attention_layernorm: vec![1.0; hidden],
            attention: AttentionWeights {
                q_proj: values(q_dim * hidden, seed + 1),
                k_proj: values(kv_dim * hidden, seed + 2),
                v_proj: values(kv_dim * hidden, seed + 3),
                o_proj: values(hidden * q_dim, seed + 4),
                q_norm: vec![1.0; config.head_dim],
                k_norm: vec![1.0; config.head_dim],
            },
            attention_conv: conv(seed + 5),
            mlp: MlpWeights {
                gate_proj: values(intermediate * hidden, seed + 7),
                up_proj: values(intermediate * hidden, seed + 8),
                down_proj: values(hidden * intermediate, seed + 9),
            },
            mlp_conv: conv(seed + 10),
        });
    }
    DraftWeights {
        fc: values(hidden * config.num_taps() * hidden, 41),
        hidden_norm: vec![1.0; hidden],
        norm: vec![1.0; hidden],
        selector_hidden_projection: values(rank * hidden, 42),
        predecessor_codebook: values(vocab * rank, 43),
        successor_codebook: values(vocab * rank, 44),
        layers,
    }
}

struct TensorSpec {
    name: String,
    shape: Vec<u64>,
    values: Vec<f32>,
}

fn collect_tensors(config: &DraftConfig, weights: &DraftWeights) -> Vec<TensorSpec> {
    let hidden = config.hidden_size as u64;
    let q_dim = config.q_dim() as u64;
    let kv_dim = config.kv_dim() as u64;
    let head_dim = config.head_dim as u64;
    let intermediate = config.intermediate_size as u64;
    let rank = config.selector_rank as u64;
    let vocab = config.vocab_size as u64;
    let conv_width = (2 * config.conv_kernel_size * config.num_conv_groups()) as u64;
    let mut tensors = Vec::new();
    let mut push = |name: String, shape: Vec<u64>, values: Vec<f32>| {
        tensors.push(TensorSpec {
            name,
            shape,
            values,
        });
    };
    push(
        "fc.weight".to_string(),
        vec![hidden, config.num_taps() as u64 * hidden],
        weights.fc.clone(),
    );
    push(
        "hidden_norm.weight".to_string(),
        vec![hidden],
        weights.hidden_norm.clone(),
    );
    push(
        "norm.weight".to_string(),
        vec![hidden],
        weights.norm.clone(),
    );
    push(
        "candidate_selector.hidden_projection.weight".to_string(),
        vec![rank, hidden],
        weights.selector_hidden_projection.clone(),
    );
    push(
        "candidate_selector.predecessor_codebook".to_string(),
        vec![vocab, rank],
        weights.predecessor_codebook.clone(),
    );
    push(
        "candidate_selector.successor_codebook".to_string(),
        vec![vocab, rank],
        weights.successor_codebook.clone(),
    );
    for (index, layer) in weights.layers.iter().enumerate() {
        let prefix = format!("layers.{index}");
        push(
            format!("{prefix}.input_layernorm.weight"),
            vec![hidden],
            layer.input_layernorm.clone(),
        );
        push(
            format!("{prefix}.post_attention_layernorm.weight"),
            vec![hidden],
            layer.post_attention_layernorm.clone(),
        );
        push(
            format!("{prefix}.self_attn.q_proj.weight"),
            vec![q_dim, hidden],
            layer.attention.q_proj.clone(),
        );
        push(
            format!("{prefix}.self_attn.k_proj.weight"),
            vec![kv_dim, hidden],
            layer.attention.k_proj.clone(),
        );
        push(
            format!("{prefix}.self_attn.v_proj.weight"),
            vec![kv_dim, hidden],
            layer.attention.v_proj.clone(),
        );
        push(
            format!("{prefix}.self_attn.o_proj.weight"),
            vec![hidden, q_dim],
            layer.attention.o_proj.clone(),
        );
        push(
            format!("{prefix}.self_attn.q_norm.weight"),
            vec![head_dim],
            layer.attention.q_norm.clone(),
        );
        push(
            format!("{prefix}.self_attn.k_norm.weight"),
            vec![head_dim],
            layer.attention.k_norm.clone(),
        );
        push(
            format!("{prefix}.attention_conv.kernel_projection.weight"),
            vec![conv_width, hidden],
            layer.attention_conv.kernel_projection.clone(),
        );
        push(
            format!("{prefix}.attention_conv.base_kernel"),
            vec![2, CONV_KERNEL as u64, hidden],
            layer.attention_conv.base_kernel.clone(),
        );
        push(
            format!("{prefix}.mlp.gate_proj.weight"),
            vec![intermediate, hidden],
            layer.mlp.gate_proj.clone(),
        );
        push(
            format!("{prefix}.mlp.up_proj.weight"),
            vec![intermediate, hidden],
            layer.mlp.up_proj.clone(),
        );
        push(
            format!("{prefix}.mlp.down_proj.weight"),
            vec![hidden, intermediate],
            layer.mlp.down_proj.clone(),
        );
        push(
            format!("{prefix}.mlp_conv.kernel_projection.weight"),
            vec![conv_width, hidden],
            layer.mlp_conv.kernel_projection.clone(),
        );
        push(
            format!("{prefix}.mlp_conv.base_kernel"),
            vec![2, CONV_KERNEL as u64, hidden],
            layer.mlp_conv.base_kernel.clone(),
        );
    }
    tensors
}

fn write_safetensors(path: &Path, config: &DraftConfig, weights: &DraftWeights) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for tensor in collect_tensors(config, weights) {
        let start = data.len() as u64;
        let encoded = encode_f32_values(&tensor.values, KESTREL_DTYPE_F32).expect("encode tensor");
        data.extend_from_slice(&encoded);
        let end = data.len() as u64;
        header.insert(
            tensor.name,
            serde_json::json!({
                "dtype": "F32",
                "shape": tensor.shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_text = serde_json::Value::Object(header).to_string();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header_text.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header_text.as_bytes());
    bytes.extend_from_slice(&data);
    fs::write(path, bytes).expect("write model.safetensors");
}

fn upload_f32(
    plugin_context: &kestrel_backend::Context,
    stream: &kestrel_backend::Stream,
    values: &[f32],
) -> kestrel_backend::Buffer {
    let bytes = encode_f32_values(values, KESTREL_DTYPE_F32).expect("encode upload");
    let buffer = plugin_context
        .alloc_buffer(bytes.len() as u64)
        .expect("allocate buffer");
    plugin_context
        .copy_h2d(stream, &bytes, &buffer, 0)
        .expect("upload buffer");
    buffer
}

fn prepare_matrix(
    context: &kestrel_backend::Context,
    shape: &[u64],
    values: &[f32],
) -> PreparedWeight {
    let bytes = encode_f32_values(values, KESTREL_DTYPE_F32).expect("encode matrix");
    let view = WeightView::host(KESTREL_DTYPE_F32, shape, &bytes).expect("weight view");
    context.prepare_weight(&view).expect("prepare weight")
}

fn cpu_topk(
    hidden_rows: &[f32],
    lm_head: &[f32],
    rows: usize,
    hidden: usize,
    vocab: usize,
    k: usize,
) -> (Vec<i64>, Vec<f32>) {
    let mut ids = Vec::with_capacity(rows * k);
    let mut logits = Vec::with_capacity(rows * k);
    for row in 0..rows {
        let hidden_row = &hidden_rows[row * hidden..(row + 1) * hidden];
        let mut scores = Vec::with_capacity(vocab);
        for token in 0..vocab {
            let weight = &lm_head[token * hidden..(token + 1) * hidden];
            let score: f32 = hidden_row
                .iter()
                .zip(weight.iter())
                .map(|(a, b)| a * b)
                .sum();
            scores.push((score, token));
        }
        scores.sort_by(|left, right| {
            right
                .0
                .partial_cmp(&left.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.1.cmp(&right.1))
        });
        for &(score, token) in scores.iter().take(k) {
            ids.push(token as i64);
            logits.push(score);
        }
    }
    (ids, logits)
}

fn run_scenario(plugin_path: &Path, context_len: usize) {
    run_scenario_with_options(
        plugin_path,
        context_len,
        DFlash2LoadOptions::new(Qwen4WeightQuant::Dense),
        true,
        2e-3,
    );
}

fn run_scenario_with_options(
    plugin_path: &Path,
    context_len: usize,
    options: DFlash2LoadOptions,
    exact_reference: bool,
    hidden_tolerance: f32,
) {
    let config = tiny_config();
    let weights = build_weights(&config);
    let directory = TempDir::new();
    let weights_path = directory.path().join("model.safetensors");
    write_safetensors(&weights_path, &config, &weights);
    let reader = WeightReader::open(&weights_path).expect("open synthetic weights");

    let cpu_weights = DraftWeights::from_reader(&reader, &config).expect("load cpu weights");
    let cpu_model = DraftModel::new(config.clone(), cpu_weights).expect("cpu draft model");

    let plugin = Plugin::load(plugin_path).expect("load reference plugin");
    let context = plugin.open_context(0).expect("open context");
    let stream = context.create_stream().expect("create stream");
    let mut draft = DFlash2Draft::load_with_options(
        &context,
        &stream,
        config.clone(),
        &reader,
        KESTREL_DTYPE_F32,
        1,
        context_len + BLOCK_SIZE + 8,
        options,
    )
    .expect("load backend draft");
    assert_eq!(draft.tap_layers().expect("tap layers"), vec![2, 4]);
    assert!(draft.ring_size() >= SLIDING_WINDOW + BLOCK_SIZE);

    let embed_values = values(VOCAB * HIDDEN, 11);
    let lm_head_values = values(VOCAB * HIDDEN, 29);
    let embed_prepared = prepare_matrix(&context, &[VOCAB as u64, HIDDEN as u64], &embed_values);
    let lm_head_prepared =
        prepare_matrix(&context, &[VOCAB as u64, HIDDEN as u64], &lm_head_values);

    let num_taps = config.num_taps();
    let cpu_taps = values(context_len * num_taps * HIDDEN, 71);
    let mut gpu_taps = vec![0.0f32; num_taps * context_len * HIDDEN];
    for token in 0..context_len {
        for tap in 0..num_taps {
            let cpu_start = (token * num_taps + tap) * HIDDEN;
            let gpu_start = (tap * context_len + token) * HIDDEN;
            gpu_taps[gpu_start..gpu_start + HIDDEN]
                .copy_from_slice(&cpu_taps[cpu_start..cpu_start + HIDDEN]);
        }
    }
    let tap_buffer = upload_f32(&context, &stream, &gpu_taps);
    let layers = Vec::new();
    let taps_view = Qwen4Taps {
        buffer: &tap_buffer,
        dtype: KESTREL_DTYPE_F32,
        num_taps,
        rows: context_len,
        hidden: HIDDEN,
        layers: &layers,
    };
    draft
        .append_context_taps(&context, &stream, 0, &taps_view, 0, context_len, 0)
        .expect("append context taps");

    let anchor_position = context_len;
    let mut input_ids = vec![ANCHOR_TOKEN_ID as i64];
    input_ids.resize(BLOCK_SIZE, MASK_TOKEN_ID);
    let mut block_embeddings = vec![0.0f32; BLOCK_SIZE * HIDDEN];
    for (row, &token_id) in input_ids.iter().enumerate() {
        let token = token_id as usize;
        block_embeddings[row * HIDDEN..(row + 1) * HIDDEN]
            .copy_from_slice(&embed_values[token * HIDDEN..(token + 1) * HIDDEN]);
    }
    let context_positions: Vec<i64> = (0..context_len as i64).collect();
    let block_positions: Vec<i64> =
        (anchor_position as i64..(anchor_position + BLOCK_SIZE) as i64).collect();
    let cpu_output = cpu_model
        .forward(&DraftBlockInput {
            context: DraftContextInput::Taps(&cpu_taps),
            context_positions: &context_positions,
            block_embeddings: &block_embeddings,
            block_positions: &block_positions,
        })
        .expect("cpu forward");

    let uniforms: Vec<f32> = (0..BLOCK_SIZE - 1)
        .map(|index| 0.17 + index as f32 * 0.21)
        .collect();
    let rows = BLOCK_SIZE - 1;
    let gpu_greedy = draft
        .propose_block(
            &context,
            &stream,
            0,
            ANCHOR_TOKEN_ID,
            anchor_position,
            &embed_prepared,
            &lm_head_prepared,
            0.0,
            None,
        )
        .expect("gpu greedy propose");
    dflash2_fixture::check_q("greedy", &gpu_greedy, rows, SELECTOR_TOP_K, true);
    let hidden_bytes_len = BLOCK_SIZE * HIDDEN * 4;
    let mut hidden_bytes = vec![0u8; hidden_bytes_len];
    context
        .copy_d2h(&stream, draft.block_hidden(), 0, &mut hidden_bytes)
        .expect("copy draft hidden");
    let gpu_hidden = decode_to_f32(&hidden_bytes, KESTREL_DTYPE_F32).expect("decode hidden");
    let max_diff = gpu_hidden
        .iter()
        .zip(cpu_output.hidden.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "context_len={context_len} mode={:?} draft hidden max abs diff={max_diff:.6e}",
        options.dense
    );
    assert!(
        max_diff < hidden_tolerance,
        "draft hidden mismatch for context_len {context_len} mode {:?}: max_diff {max_diff} exceeds {hidden_tolerance}",
        options.dense
    );

    let (topk_ids, topk_logits) = cpu_topk(
        &cpu_output.hidden[HIDDEN..],
        &lm_head_values,
        rows,
        HIDDEN,
        VOCAB,
        SELECTOR_TOP_K,
    );
    let selector = cpu_model
        .select_candidates(
            &SelectorInput {
                hidden_rows: &cpu_output.hidden[HIDDEN..],
                topk_ids: &topk_ids,
                topk_logits: &topk_logits,
                anchor_token_id: ANCHOR_TOKEN_ID as i64,
            },
            &SamplingParams {
                temperature: 1.0,
                uniforms: &uniforms,
            },
        )
        .expect("cpu selector");
    let expected_greedy: Vec<u32> = selector
        .proposals_greedy
        .iter()
        .map(|&value| value as u32)
        .collect();
    let expected_sampled: Vec<u32> = selector
        .proposals_sampled
        .iter()
        .map(|&value| value as u32)
        .collect();
    if exact_reference {
        assert_eq!(gpu_greedy.proposals, expected_greedy, "greedy proposals");
    } else {
        assert_eq!(
            gpu_greedy.proposals, expected_greedy,
            "default W8 greedy proposals must stay coherent with the f32 reference"
        );
    }
    let gpu_sampled = draft
        .propose_block(
            &context,
            &stream,
            0,
            ANCHOR_TOKEN_ID,
            anchor_position,
            &embed_prepared,
            &lm_head_prepared,
            1.0,
            Some(&uniforms),
        )
        .expect("gpu sampled propose");
    if exact_reference {
        assert_eq!(gpu_sampled.proposals, expected_sampled, "sampled proposals");
    } else {
        assert_eq!(
            gpu_sampled.proposals, expected_sampled,
            "default W8 sampled proposals must stay coherent with the f32 reference"
        );
    }
    dflash2_fixture::check_q("sampled", &gpu_sampled, rows, SELECTOR_TOP_K, false);
    eprintln!(
        "context_len={context_len} mode={:?} proposals greedy={:?} sampled={:?}",
        options.dense, gpu_greedy.proposals, gpu_sampled.proposals
    );
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib"]
fn dflash2_backend_draft_matches_cpu_reference() {
    let plugin_path = resolve_plugin_path();
    if !plugin_path.is_file() {
        eprintln!(
            "skip: built kestrel-backend-cpu cdylib not found at {}",
            plugin_path.display()
        );
        return;
    }
    run_scenario(&plugin_path, 6);
    run_scenario(&plugin_path, 14);
    let _ = fs::metadata(&plugin_path);
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib"]
fn dflash2_default_w8_draft_matches_reference_within_tolerance() {
    let plugin_path = resolve_plugin_path();
    if !plugin_path.is_file() {
        eprintln!(
            "skip: built kestrel-backend-cpu cdylib not found at {}",
            plugin_path.display()
        );
        return;
    }
    // Measured default-W8 max_abs_diff vs f32 CPU reference: context_len=6
    // -> 9.767056e-3, context_len=14 -> 9.100676e-3; greedy/sampled proposals
    // remain identical. Tolerance 2.5e-2 leaves margin while catching regressions.
    for context_len in [6, 14] {
        run_scenario_with_options(
            &plugin_path,
            context_len,
            DFlash2LoadOptions::default(),
            false,
            2.5e-2,
        );
    }
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib"]
fn dflash2_prefix_slots_and_copy_slot() {
    let plugin_path = resolve_plugin_path();
    if !plugin_path.is_file() {
        eprintln!(
            "skip: built kestrel-backend-cpu cdylib not found at {}",
            plugin_path.display()
        );
        return;
    }
    let context_len = 6;
    let config = tiny_config();
    let weights = build_weights(&config);
    let directory = TempDir::new();
    let weights_path = directory.path().join("model.safetensors");
    write_safetensors(&weights_path, &config, &weights);
    let reader = WeightReader::open(&weights_path).expect("open synthetic weights");

    let plugin = Plugin::load(&plugin_path).expect("load reference plugin");
    let context = plugin.open_context(0).expect("open context");
    let stream = context.create_stream().expect("create stream");
    let mut draft = DFlash2Draft::load_with_prefix_slots(
        &context,
        &stream,
        config.clone(),
        &reader,
        KESTREL_DTYPE_F32,
        2,
        1,
        context_len + BLOCK_SIZE + 8,
    )
    .expect("load backend draft with prefix slot");
    assert_eq!(draft.active_slots(), 2);
    assert_eq!(draft.prefix_slots(), 1);
    assert_eq!(draft.total_slots(), 3);
    assert_eq!(draft.slot_count(), 3);
    assert!(draft.reset_slot(2).is_err(), "prefix slot reset must fail");
    assert!(
        draft.copy_slot(&context, &stream, 0, 3).is_err(),
        "copy destination out of range must fail"
    );
    assert!(
        draft.copy_slot(&context, &stream, 3, 0).is_err(),
        "copy source out of range must fail"
    );

    let num_taps = config.num_taps();
    let cpu_taps = values(context_len * num_taps * HIDDEN, 71);
    let mut gpu_taps = vec![0.0_f32; num_taps * context_len * HIDDEN];
    for token in 0..context_len {
        for tap in 0..num_taps {
            let cpu_start = (token * num_taps + tap) * HIDDEN;
            let gpu_start = (tap * context_len + token) * HIDDEN;
            gpu_taps[gpu_start..gpu_start + HIDDEN]
                .copy_from_slice(&cpu_taps[cpu_start..cpu_start + HIDDEN]);
        }
    }
    let tap_buffer = upload_f32(&context, &stream, &gpu_taps);
    let layers = Vec::new();
    let taps_view = Qwen4Taps {
        buffer: &tap_buffer,
        dtype: KESTREL_DTYPE_F32,
        num_taps,
        rows: context_len,
        hidden: HIDDEN,
        layers: &layers,
    };
    draft
        .append_context_taps(&context, &stream, 0, &taps_view, 0, context_len, 0)
        .expect("append context to active slot");
    assert_eq!(draft.context_end(0), Some(context_len));
    assert_eq!(draft.context_end(1), Some(0));
    assert_eq!(draft.context_end(2), Some(0));
    assert!(
        draft
            .append_context_taps(&context, &stream, 2, &taps_view, 0, 0, 0)
            .is_err(),
        "context append must reject a prefix slot"
    );

    draft
        .copy_slot(&context, &stream, 0, 1)
        .expect("copy active slot to second active slot");
    draft
        .copy_slot(&context, &stream, 0, 2)
        .expect("copy active slot to prefix slot");
    assert_eq!(draft.context_end(0), Some(context_len));
    assert_eq!(draft.context_end(1), Some(context_len));
    assert_eq!(draft.context_end(2), Some(context_len));

    let embed_values = values(VOCAB * HIDDEN, 11);
    let lm_head_values = values(VOCAB * HIDDEN, 29);
    let embed_prepared = prepare_matrix(&context, &[VOCAB as u64, HIDDEN as u64], &embed_values);
    let lm_head_prepared =
        prepare_matrix(&context, &[VOCAB as u64, HIDDEN as u64], &lm_head_values);
    assert!(
        draft
            .propose_block(
                &context,
                &stream,
                2,
                ANCHOR_TOKEN_ID,
                context_len,
                &embed_prepared,
                &lm_head_prepared,
                0.0,
                None,
            )
            .is_err(),
        "proposal must reject a prefix slot"
    );
    let first = draft
        .propose_block(
            &context,
            &stream,
            0,
            ANCHOR_TOKEN_ID,
            context_len,
            &embed_prepared,
            &lm_head_prepared,
            0.0,
            None,
        )
        .expect("propose from first active slot");
    let second_slot = draft
        .propose_block(
            &context,
            &stream,
            1,
            ANCHOR_TOKEN_ID,
            context_len,
            &embed_prepared,
            &lm_head_prepared,
            0.0,
            None,
        )
        .expect("propose from second active slot");
    assert_eq!(
        first, second_slot,
        "second active slot copy must preserve draft ring state"
    );
    draft.reset_slot(0).expect("reset active slot");
    assert_eq!(draft.context_end(0), Some(0));
    draft
        .copy_slot(&context, &stream, 2, 0)
        .expect("restore active slot from prefix slot");
    assert_eq!(draft.context_end(0), Some(context_len));
    let second = draft
        .propose_block(
            &context,
            &stream,
            0,
            ANCHOR_TOKEN_ID,
            context_len,
            &embed_prepared,
            &lm_head_prepared,
            0.0,
            None,
        )
        .expect("propose after prefix restore");
    assert_eq!(
        first, second,
        "prefix slot copy must preserve draft ring state"
    );
    let _ = fs::metadata(&plugin_path);
}
