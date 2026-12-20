// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_engine::{GenerateOutput, GenerateRequest, SamplingParams};
use kestrel_model_qwen4::{Qwen4Engine, Qwen4EngineConfig};
use kestrel_weights::{WeightReader, encode_f32_values};
use serde_json::Value;

const MAX_CONTEXT: usize = 128;
const MAX_SEQUENCES: usize = 2;
const BLOCK_SIZE: usize = 16;
const KV_BLOCKS: usize = 64;
pub(super) const RAW_PROMPT: [u32; 4] = [1, 100, 200, 300];
const DRAFT_BLOCK_SIZE: usize = 8;
const DRAFT_LAYERS: usize = 1;
const DRAFT_KV_HEADS: usize = 2;
const DRAFT_INTERMEDIATE: usize = 128;
const DRAFT_SLIDING_WINDOW: usize = 32;
const DRAFT_MASK_TOKEN_ID: i64 = 7;
const DRAFT_CONV_KERNEL: usize = 2;
const DRAFT_CONV_GROUP: usize = 16;
const DRAFT_SELECTOR_RANK: usize = 8;
const DRAFT_SELECTOR_TOP_K: usize = 4;

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

pub(super) struct TempDir {
    path: PathBuf,
}

impl TempDir {
    pub(super) fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("{prefix}-{}-{nanos}-{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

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

pub(super) fn resolve_fixture() -> Option<(PathBuf, PathBuf)> {
    let plugin_path = resolve_plugin_path();
    if !plugin_path.is_file() {
        println!(
            "skip: backend plugin not found at {}",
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

fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let raw = ((index * 13 + seed * 7) % 17) as f32 / 17.0;
            (raw - 0.4) * 0.08
        })
        .collect()
}

pub(super) struct DraftSpec {
    pub(super) hidden: usize,
    pub(super) vocab: usize,
    num_heads: usize,
    head_dim: usize,
    pub(super) intermediate: usize,
    pub(super) block_size: usize,
    pub(super) sliding_window: usize,
    pub(super) selector_rank: usize,
    pub(super) selector_top_k: usize,
    pub(super) mask_token_id: i64,
    target_layer_ids: Vec<usize>,
}

impl DraftSpec {
    fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    fn kv_dim(&self) -> usize {
        DRAFT_KV_HEADS * self.head_dim
    }

    fn num_groups(&self) -> usize {
        self.hidden / DRAFT_CONV_GROUP
    }

    fn conv_width(&self) -> usize {
        2 * DRAFT_CONV_KERNEL * self.num_groups()
    }

    pub(super) fn config_json(&self) -> Value {
        serde_json::json!({
            "hidden_size": self.hidden,
            "vocab_size": self.vocab,
            "num_hidden_layers": DRAFT_LAYERS,
            "num_attention_heads": self.num_heads,
            "num_key_value_heads": DRAFT_KV_HEADS,
            "head_dim": self.head_dim,
            "intermediate_size": self.intermediate,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "sliding_window": self.sliding_window,
            "block_size": self.block_size,
            "is_causal": true,
            "use_gemma_norm": false,
            "is_neox_style": true,
            "rope_is_neox_style": true,
            "partial_rotary_factor": 1.0,
            "attention_bias": false,
            "hidden_act": "silu",
            "rope_scaling": {
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "rope_type": "default",
                "use_fope": false
            },
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": self.block_size,
                "target_layer_ids": self.target_layer_ids,
                "num_target_layers": null,
                "mask_token_id": self.mask_token_id,
                "attention_mode": "gqa",
                "conv_kernel_size": DRAFT_CONV_KERNEL,
                "conv_group_size": DRAFT_CONV_GROUP,
                "selector_rank": self.selector_rank,
                "selector_top_k": self.selector_top_k,
                "output_multiplier": 1.0,
                "final_logit_softcapping": null,
                "projector_type": null,
                "attention_sink_bias": false,
                "attention_value_scale": null
            }
        })
    }

    pub(super) fn write_safetensors(&self, path: &Path) {
        let hidden = self.hidden;
        let q_dim = self.q_dim();
        let kv_dim = self.kv_dim();
        let intermediate = self.intermediate;
        let rank = self.selector_rank;
        let vocab = self.vocab;
        let conv_width = self.conv_width();
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut push = |name: &str, shape: &[u64], values: &[f32]| {
            let start = data.len() as u64;
            let encoded = encode_f32_values(values, KESTREL_DTYPE_F32).expect("encode f32 tensor");
            data.extend_from_slice(&encoded);
            let end = data.len() as u64;
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        };
        push(
            "fc.weight",
            &[hidden as u64, (self.target_layer_ids.len() * hidden) as u64],
            &values(hidden * self.target_layer_ids.len() * hidden, 1),
        );
        push("hidden_norm.weight", &[hidden as u64], &vec![1.0; hidden]);
        push("norm.weight", &[hidden as u64], &vec![1.0; hidden]);
        push(
            "candidate_selector.hidden_projection.weight",
            &[rank as u64, hidden as u64],
            &values(rank * hidden, 2),
        );
        push(
            "candidate_selector.predecessor_codebook",
            &[vocab as u64, rank as u64],
            &values(vocab * rank, 3),
        );
        push(
            "candidate_selector.successor_codebook",
            &[vocab as u64, rank as u64],
            &values(vocab * rank, 4),
        );
        for layer in 0..DRAFT_LAYERS {
            let prefix = format!("layers.{layer}");
            let seed = 10 + layer * 20;
            push(
                &format!("{prefix}.input_layernorm.weight"),
                &[hidden as u64],
                &vec![1.0; hidden],
            );
            push(
                &format!("{prefix}.post_attention_layernorm.weight"),
                &[hidden as u64],
                &vec![1.0; hidden],
            );
            push(
                &format!("{prefix}.self_attn.q_proj.weight"),
                &[q_dim as u64, hidden as u64],
                &values(q_dim * hidden, seed),
            );
            push(
                &format!("{prefix}.self_attn.k_proj.weight"),
                &[kv_dim as u64, hidden as u64],
                &values(kv_dim * hidden, seed + 1),
            );
            push(
                &format!("{prefix}.self_attn.v_proj.weight"),
                &[kv_dim as u64, hidden as u64],
                &values(kv_dim * hidden, seed + 2),
            );
            push(
                &format!("{prefix}.self_attn.o_proj.weight"),
                &[hidden as u64, q_dim as u64],
                &values(hidden * q_dim, seed + 3),
            );
            push(
                &format!("{prefix}.self_attn.q_norm.weight"),
                &[self.head_dim as u64],
                &vec![1.0; self.head_dim],
            );
            push(
                &format!("{prefix}.self_attn.k_norm.weight"),
                &[self.head_dim as u64],
                &vec![1.0; self.head_dim],
            );
            push(
                &format!("{prefix}.attention_conv.kernel_projection.weight"),
                &[conv_width as u64, hidden as u64],
                &values(conv_width * hidden, seed + 4),
            );
            push(
                &format!("{prefix}.attention_conv.base_kernel"),
                &[2, DRAFT_CONV_KERNEL as u64, hidden as u64],
                &values(2 * DRAFT_CONV_KERNEL * hidden, seed + 5),
            );
            push(
                &format!("{prefix}.mlp.gate_proj.weight"),
                &[intermediate as u64, hidden as u64],
                &values(intermediate * hidden, seed + 6),
            );
            push(
                &format!("{prefix}.mlp.up_proj.weight"),
                &[intermediate as u64, hidden as u64],
                &values(intermediate * hidden, seed + 7),
            );
            push(
                &format!("{prefix}.mlp.down_proj.weight"),
                &[hidden as u64, intermediate as u64],
                &values(hidden * intermediate, seed + 8),
            );
            push(
                &format!("{prefix}.mlp_conv.kernel_projection.weight"),
                &[conv_width as u64, hidden as u64],
                &values(conv_width * hidden, seed + 9),
            );
            push(
                &format!("{prefix}.mlp_conv.base_kernel"),
                &[2, DRAFT_CONV_KERNEL as u64, hidden as u64],
                &values(2 * DRAFT_CONV_KERNEL * hidden, seed + 10),
            );
        }
        let header_text = Value::Object(header).to_string();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header_text.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header_text.as_bytes());
        bytes.extend_from_slice(&data);
        fs::write(path, bytes).expect("write draft model.safetensors");
    }
}

pub(super) fn draft_spec(target_config: &Path) -> DraftSpec {
    let text = fs::read_to_string(target_config).expect("read target config.json");
    let value: Value = serde_json::from_str(&text).expect("parse target config.json");
    let text_config = value.get("text_config").unwrap_or(&value);
    let hidden = text_config["hidden_size"].as_u64().expect("hidden_size") as usize;
    let vocab = text_config["vocab_size"].as_u64().expect("vocab_size") as usize;
    let num_heads = text_config["num_attention_heads"]
        .as_u64()
        .expect("num_attention_heads") as usize;
    let head_dim = text_config["head_dim"].as_u64().expect("head_dim") as usize;
    let num_layers = text_config["num_hidden_layers"]
        .as_u64()
        .expect("num_hidden_layers") as usize;
    assert_eq!(num_heads * head_dim, hidden);
    let target_layer_ids = if num_layers > 7 {
        vec![2, 5]
    } else if num_layers > 4 {
        vec![1, 2]
    } else {
        vec![0]
    };
    DraftSpec {
        hidden,
        vocab,
        num_heads,
        head_dim,
        intermediate: DRAFT_INTERMEDIATE,
        block_size: DRAFT_BLOCK_SIZE,
        sliding_window: DRAFT_SLIDING_WINDOW,
        selector_rank: DRAFT_SELECTOR_RANK,
        selector_top_k: DRAFT_SELECTOR_TOP_K,
        mask_token_id: DRAFT_MASK_TOKEN_ID,
        target_layer_ids,
    }
}

pub(super) fn engine_config(draft_dir: Option<PathBuf>) -> Qwen4EngineConfig {
    engine_config_with_chunk(draft_dir, 0)
}

pub(super) fn engine_config_with_chunk(
    draft_dir: Option<PathBuf>,
    prefill_chunk_tokens: usize,
) -> Qwen4EngineConfig {
    Qwen4EngineConfig {
        prefix_state_slots: 0,
        radix_eviction_policy: Default::default(),
        hybrid_checkpoints_level: Default::default(),
        post_load_vram_reserve_bytes: 0,
        runtime: Default::default(),
        max_context: MAX_CONTEXT,
        max_sequences: MAX_SEQUENCES,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(KV_BLOCKS),
        dflash2_model_dir: draft_dir,
        prefill_chunk_tokens,
    }
}

pub(super) fn package_engine_config() -> kestrel_engine::EngineConfig {
    let mut options = serde_json::Map::new();
    options.insert("prefixStateSlots".to_string(), 0.into());
    options.insert("prefillChunkTokens".to_string(), 0.into());
    options.insert("vramReserveBytes".to_string(), 0.into());
    kestrel_engine::EngineConfig {
        max_context: MAX_CONTEXT,
        max_sequences: MAX_SEQUENCES,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(KV_BLOCKS),
        post_load_vram_reserve_bytes: 0,
        model_options: options,
    }
}

pub(super) fn greedy_request(prompt: &[u32], max_new_tokens: usize) -> GenerateRequest {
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

pub(super) fn sampled_request(prompt: &[u32], max_new_tokens: usize) -> GenerateRequest {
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

pub(super) fn per_request_traces(
    engine: &mut Qwen4Engine,
    requests: &[GenerateRequest],
) -> (Vec<GenerateOutput>, Vec<Vec<u32>>) {
    let mut traces = vec![Vec::new(); requests.len()];
    let outputs = engine
        .generate_batch_streaming(requests, |index, token| traces[index].push(token))
        .expect("streaming generate");
    (outputs, traces)
}

pub(super) fn assert_same(label: &str, spec: &[GenerateOutput], base: &[GenerateOutput]) {
    assert_eq!(spec, base, "{label}: DFlash2 output must match baseline");
}

#[allow(
    dead_code,
    reason = "Each integration binary uses a subset of the shared fixture"
)]
pub(super) fn check_q(
    label: &str,
    block: &kestrel_dflash2::DraftBlockProposal,
    rows: usize,
    top_k: usize,
    greedy: bool,
) {
    assert_eq!(block.top_k, top_k, "{label}: top_k");
    assert_eq!(block.proposals.len(), rows, "{label}: proposals");
    assert_eq!(
        block.candidate_ids.len(),
        rows * top_k,
        "{label}: candidate ids"
    );
    assert_eq!(block.q_probs.len(), rows * top_k, "{label}: q probs");
    for row in 0..rows {
        let (ids, qs) = block.row_candidates(row).expect("selector row");
        let sum: f32 = qs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "{label} q row {row} sum {sum}");
        let proposal = block.proposals[row];
        let pos = ids
            .iter()
            .position(|&id| id == proposal)
            .expect("proposal must be in candidate support");
        if greedy {
            assert!((qs[pos] - 1.0).abs() < 1e-6, "{label}: greedy one-hot q");
        } else {
            assert!(qs[pos] > 0.0, "{label}: sampled q must be positive");
        }
    }
}

pub(super) fn target_tensor_prefix(reader: &WeightReader) -> &'static str {
    if reader.has_tensor("model.embed_tokens.weight") {
        "model."
    } else {
        "model.language_model."
    }
}

pub(super) fn write_crafted_weights(path: &Path, spec: &DraftSpec, norm_weight: &[f32]) {
    let hidden = spec.hidden;
    let q_dim = spec.q_dim();
    let kv_dim = spec.kv_dim();
    let intermediate = spec.intermediate;
    let rank = spec.selector_rank;
    let vocab = spec.vocab;
    let conv_width = spec.conv_width();
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let mut push = |name: &str, shape: &[u64], values: &[f32]| {
        let start = data.len() as u64;
        let encoded = encode_f32_values(values, KESTREL_DTYPE_F32).expect("encode crafted tensor");
        data.extend_from_slice(&encoded);
        let end = data.len() as u64;
        header.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    };
    let zeros = |len: usize| vec![0.0f32; len];
    let ones = |len: usize| vec![1.0f32; len];
    push(
        "fc.weight",
        &[hidden as u64, (spec.target_layer_ids.len() * hidden) as u64],
        &zeros(hidden * spec.target_layer_ids.len() * hidden),
    );
    push("hidden_norm.weight", &[hidden as u64], &ones(hidden));
    push("norm.weight", &[hidden as u64], norm_weight);
    push(
        "candidate_selector.hidden_projection.weight",
        &[rank as u64, hidden as u64],
        &zeros(rank * hidden),
    );
    push(
        "candidate_selector.predecessor_codebook",
        &[vocab as u64, rank as u64],
        &zeros(vocab * rank),
    );
    push(
        "candidate_selector.successor_codebook",
        &[vocab as u64, rank as u64],
        &zeros(vocab * rank),
    );
    for layer in 0..DRAFT_LAYERS {
        let prefix = format!("layers.{layer}");
        push(
            &format!("{prefix}.input_layernorm.weight"),
            &[hidden as u64],
            &ones(hidden),
        );
        push(
            &format!("{prefix}.post_attention_layernorm.weight"),
            &[hidden as u64],
            &ones(hidden),
        );
        push(
            &format!("{prefix}.self_attn.q_proj.weight"),
            &[q_dim as u64, hidden as u64],
            &zeros(q_dim * hidden),
        );
        push(
            &format!("{prefix}.self_attn.k_proj.weight"),
            &[kv_dim as u64, hidden as u64],
            &zeros(kv_dim * hidden),
        );
        push(
            &format!("{prefix}.self_attn.v_proj.weight"),
            &[kv_dim as u64, hidden as u64],
            &zeros(kv_dim * hidden),
        );
        push(
            &format!("{prefix}.self_attn.o_proj.weight"),
            &[hidden as u64, q_dim as u64],
            &zeros(hidden * q_dim),
        );
        push(
            &format!("{prefix}.self_attn.q_norm.weight"),
            &[spec.head_dim as u64],
            &ones(spec.head_dim),
        );
        push(
            &format!("{prefix}.self_attn.k_norm.weight"),
            &[spec.head_dim as u64],
            &ones(spec.head_dim),
        );
        push(
            &format!("{prefix}.attention_conv.kernel_projection.weight"),
            &[conv_width as u64, hidden as u64],
            &zeros(conv_width * hidden),
        );
        push(
            &format!("{prefix}.attention_conv.base_kernel"),
            &[2, DRAFT_CONV_KERNEL as u64, hidden as u64],
            &zeros(2 * DRAFT_CONV_KERNEL * hidden),
        );
        push(
            &format!("{prefix}.mlp.gate_proj.weight"),
            &[intermediate as u64, hidden as u64],
            &zeros(intermediate * hidden),
        );
        push(
            &format!("{prefix}.mlp.up_proj.weight"),
            &[intermediate as u64, hidden as u64],
            &zeros(intermediate * hidden),
        );
        push(
            &format!("{prefix}.mlp.down_proj.weight"),
            &[hidden as u64, intermediate as u64],
            &zeros(hidden * intermediate),
        );
        push(
            &format!("{prefix}.mlp_conv.kernel_projection.weight"),
            &[conv_width as u64, hidden as u64],
            &zeros(conv_width * hidden),
        );
        push(
            &format!("{prefix}.mlp_conv.base_kernel"),
            &[2, DRAFT_CONV_KERNEL as u64, hidden as u64],
            &zeros(2 * DRAFT_CONV_KERNEL * hidden),
        );
    }
    let header_text = Value::Object(header).to_string();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header_text.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header_text.as_bytes());
    bytes.extend_from_slice(&data);
    fs::write(path, bytes).expect("write crafted draft model.safetensors");
}
