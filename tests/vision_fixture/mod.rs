// SPDX-License-Identifier: Apache-2.0

//! Synthetic tiny Qwen4 text+vision checkpoint fixture for vision/media tests.

mod reference;

#[allow(
    unused_imports,
    reason = "Integration tests consume different fixture exports"
)]
pub use reference::naive_vision_forward;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use kestrel_model_qwen4::qwen4::{Qwen4TextConfig, Qwen4VisionConfig, expected_tensors};
use kestrel_vision::RgbImage;
use serde_json::Value;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

pub const VISION_START_ID: u32 = 20;
pub const VISION_END_ID: u32 = 21;
pub const IMAGE_PAD_ID: u32 = 22;
pub const VIDEO_PAD_ID: u32 = 23;

pub const CONFIG_JSON: &str = r#"{
  "model_type": "qwen4_moe_text",
  "architectures": ["Qwen4MoeForCausalLM"],
  "vocab_size": 64,
  "hidden_size": 32,
  "num_hidden_layers": 2,
  "num_attention_heads": 2,
  "num_key_value_heads": 1,
  "head_dim": 16,
  "max_position_embeddings": 256,
  "num_experts": 4,
  "num_experts_per_tok": 1,
  "moe_intermediate_size": 32,
  "shared_expert_intermediate_size": 32,
  "hc_count": 2,
  "hc_lowrank": 32,
  "linear_conv_kernel_dim": 4,
  "linear_key_head_dim": 8,
  "linear_value_head_dim": 8,
  "linear_num_key_heads": 2,
  "linear_num_value_heads": 4,
  "indexer_n_heads": 2,
  "indexer_kv_heads": 1,
  "indexer_head_dim": 16,
  "indexer_budget": 8,
  "indexer_compress_ratio": 4,
  "layer_types": ["linear_attention", "indexed_attention"],
  "ple_layer_ids": [],
  "ple_embed_dim": 32,
  "ple_conv_kernel_size": 4,
  "ngram_size": 2,
  "heads_per_ngram": 1,
  "ngram_vocab_size_base": 8,
  "make_ngram_vocab_size_divisible_by": 4,
  "split_ngram_parts": 1,
  "tie_word_embeddings": true,
  "eos_token_id": 2,
  "rms_norm_eps": 1e-6,
  "hidden_act": "silu",
  "output_gate_type": "sigmoid",
  "rope_theta": 1000000.0,
  "partial_rotary_factor": 1.0,
  "rope_parameters": {
    "rope_theta": 1000000.0,
    "partial_rotary_factor": 1.0,
    "rope_type": "default",
    "mrope_section": [3, 3, 2],
    "mrope_interleaved": true
  },
  "vision_start_token_id": 20,
  "vision_end_token_id": 21,
  "image_token_id": 22,
  "video_token_id": 23,
  "vision_config": {
    "depth": 2,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_heads": 2,
    "hidden_act": "gelu_pytorch_tanh",
    "in_channels": 3,
    "num_position_embeddings": 16,
    "out_hidden_size": 32,
    "patch_size": 2,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "deepstack_visual_indexes": []
  }
}"#;

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    pub fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|value| value.as_nanos())
            .unwrap_or(0);
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kestrel-qwen4-vision-{prefix}-{}-{nanos}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub fn tiny_config() -> Qwen4TextConfig {
    Qwen4TextConfig::from_json_str(CONFIG_JSON).expect("parse tiny vision config")
}

pub fn plugin_path() -> PathBuf {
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

pub fn available_plugin_path() -> Option<PathBuf> {
    let path = plugin_path();
    path.is_file().then_some(path)
}

fn fnv1a(text: &str) -> u64 {
    let mut hash = FNV_OFFSET;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn xorshift64(mut state: u64) -> u64 {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    state
}

/// Deterministic synthetic F32 tensor values keyed by tensor name/shape.
pub fn generated_tensor(name: &str, shape: &[u64]) -> Vec<f32> {
    let len = shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim as usize))
        .expect("tensor element count");
    let vision_norm_weight = (name.starts_with("model.visual.") || name.starts_with("visual."))
        && name.contains(".norm")
        && name.ends_with(".weight");
    let mut state = fnv1a(name).wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut values = Vec::with_capacity(len);
    for _ in 0..len {
        state = xorshift64(state);
        let unit = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        let centered = (unit - 0.5) * 0.08;
        values.push(if vision_norm_weight {
            1.0 + centered
        } else {
            centered
        } as f32);
    }
    values
}

pub fn vision_tensor_specs(config: &Qwen4VisionConfig) -> Vec<(String, Vec<u64>)> {
    let prefix = "model.visual";
    let h = config.hidden_size as u64;
    let inter = config.intermediate_size as u64;
    let merged_dim = config.merged_dim() as u64;
    let projector = 32u64;
    let mut specs = vec![
        (
            format!("{prefix}.patch_embed.proj.weight"),
            vec![
                h,
                config.in_channels as u64,
                config.temporal_patch_size as u64,
                config.patch_size as u64,
                config.patch_size as u64,
            ],
        ),
        (format!("{prefix}.patch_embed.proj.bias"), vec![h]),
        (
            format!("{prefix}.pos_embed.weight"),
            vec![config.num_position_embeddings as u64, h],
        ),
    ];
    for layer in 0..config.depth {
        let base = format!("{prefix}.blocks.{layer}");
        specs.extend([
            (format!("{base}.norm1.weight"), vec![h]),
            (format!("{base}.norm1.bias"), vec![h]),
            (format!("{base}.norm2.weight"), vec![h]),
            (format!("{base}.norm2.bias"), vec![h]),
            (format!("{base}.attn.qkv.weight"), vec![3 * h, h]),
            (format!("{base}.attn.qkv.bias"), vec![3 * h]),
            (format!("{base}.attn.proj.weight"), vec![h, h]),
            (format!("{base}.attn.proj.bias"), vec![h]),
            (format!("{base}.mlp.linear_fc1.weight"), vec![inter, h]),
            (format!("{base}.mlp.linear_fc1.bias"), vec![inter]),
            (format!("{base}.mlp.linear_fc2.weight"), vec![h, inter]),
            (format!("{base}.mlp.linear_fc2.bias"), vec![h]),
        ]);
    }
    specs.extend([
        (format!("{prefix}.merger.norm.weight"), vec![h]),
        (format!("{prefix}.merger.norm.bias"), vec![h]),
        (
            format!("{prefix}.merger.linear_fc1.weight"),
            vec![projector, merged_dim],
        ),
        (format!("{prefix}.merger.linear_fc1.bias"), vec![projector]),
        (
            format!("{prefix}.merger.linear_fc2.weight"),
            vec![config.out_hidden_size as u64, projector],
        ),
        (
            format!("{prefix}.merger.linear_fc2.bias"),
            vec![config.out_hidden_size as u64],
        ),
    ]);
    specs
}

fn encode_f32(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

pub fn write_model_safetensors(
    model_dir: &Path,
    config: &Qwen4TextConfig,
    with_vision: bool,
    vision_prefix: &str,
) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let mut entries: Vec<(String, Vec<u64>)> = expected_tensors(config)
        .into_iter()
        .map(|spec| (spec.name, spec.shape))
        .collect();
    if with_vision && let Some(vision) = config.vision.as_ref() {
        for (name, shape) in vision_tensor_specs(vision) {
            entries.push((name.replace("model.visual", vision_prefix), shape));
        }
    }
    for (name, shape) in entries {
        let values = generated_tensor(&name, &shape);
        let start = data.len() as u64;
        let bytes = encode_f32(&values);
        data.extend_from_slice(&bytes);
        let end = data.len() as u64;
        header.insert(
            name,
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header)).expect("serialize header");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&header_bytes);
    bytes.extend_from_slice(&data);
    fs::write(model_dir.join("model.safetensors"), bytes).expect("write model.safetensors");
}

pub fn write_model_dir(dir: &Path, with_vision: bool) -> Qwen4TextConfig {
    write_model_dir_with_vision_prefix(dir, with_vision, "model.visual")
}

pub fn write_model_dir_with_vision_prefix(
    dir: &Path,
    with_vision: bool,
    vision_prefix: &str,
) -> Qwen4TextConfig {
    fs::create_dir_all(dir).expect("create model dir");
    fs::write(dir.join("config.json"), CONFIG_JSON).expect("write config.json");
    let config = tiny_config();
    write_model_safetensors(dir, &config, with_vision, vision_prefix);
    config
}

pub fn test_image(width: usize, height: usize, seed: u8) -> RgbImage {
    let mut data = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            data.push(((x * 37 + y * 19 + seed as usize * 11) % 251) as u8);
            data.push(((x * 13 + y * 41 + seed as usize * 7) % 241) as u8);
            data.push(((x * 29 + y * 17 + seed as usize * 23) % 239) as u8);
        }
    }
    RgbImage::new(width, height, data).expect("test image")
}
