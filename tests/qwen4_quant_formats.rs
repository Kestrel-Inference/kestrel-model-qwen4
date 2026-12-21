// SPDX-License-Identifier: Apache-2.0

//! Synthetic Qwen4 checkpoint checks for NVFP4 and FP8-block weight loading:
//! logits from a quantized checkpoint must match a dense F32 checkpoint built
//! from the exact dequantized source values.

use kestrel_model_qwen4::Qwen4LoadConfig;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use kestrel_backend::{Context, Plugin, Stream};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_model_qwen4::qwen4::expected_tensors;
use kestrel_model_qwen4::{
    Qwen4ForwardInput, Qwen4LoadOptions, Qwen4Model, Qwen4OffloadConfig, Qwen4TextConfig,
    Qwen4WeightQuant,
};
use kestrel_weights::{
    WeightReader, decode_to_f32, dequantize_nvfp4_canonical_f32, dtype_size_bytes, f32_to_fp8_e4m3,
    fp8_e4m3_to_f32, quantize_nvfp4_canonical, split_nvfp4_scales_with_global,
};

const CONFIG_JSON: &str = r#"{
  "model_type": "qwen4_moe_text",
  "architectures": ["Qwen4MoeForCausalLM"],
  "vocab_size": 64,
  "hidden_size": 32,
  "num_hidden_layers": 2,
  "num_attention_heads": 2,
  "num_key_value_heads": 1,
  "head_dim": 16,
  "max_position_embeddings": 128,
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
  "output_gate_type": "sigmoid"
}"#;

const MAX_CONTEXT: usize = 64;
const BLOCK_SIZE: usize = 16;
const NUM_KV_BLOCKS: usize = 32;
const MAX_BLOCKS_PER_SEQ: usize = 4;
const PROMPT: [u32; 4] = [1, 2, 3, 4];
const LOGIT_TOLERANCE: f64 = 5e-3;

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|value| value.as_nanos())
            .unwrap_or(0);
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kestrel-qwen4-quant-{tag}-{}-{nanos}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn plugin_path() -> PathBuf {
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

fn synth_values(shape: &[u64], seed: usize) -> Vec<f32> {
    let len = shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim as usize))
        .expect("shape fits usize");
    (0..len)
        .map(|index| {
            let raw = ((index * 17 + seed * 13 + 5) % 31) as f32 / 31.0;
            (raw - 0.5) * 0.2
        })
        .collect()
}

#[derive(Clone, Copy)]
enum Format {
    Nvfp4,
    Fp8,
}

struct Entry {
    name: String,
    dtype: &'static str,
    shape: Vec<u64>,
    bytes: Vec<u8>,
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

fn write_safetensors(path: &Path, entries: &[Entry]) {
    use std::io::Write;
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for entry in entries {
        let start = data.len();
        data.extend_from_slice(&entry.bytes);
        let end = data.len();
        header.insert(
            entry.name.clone(),
            serde_json::json!({
                "dtype": entry.dtype,
                "shape": entry.shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::Value::Object(header).to_string().into_bytes();
    let mut file = fs::File::create(path).expect("create safetensors");
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .expect("write header length");
    file.write_all(&header_bytes).expect("write header");
    file.write_all(&data).expect("write data");
}

fn quantize_nvfp4_entries(
    prefix: &str,
    shape: &[u64],
    values: &[f32],
    modelopt: bool,
    entries: &mut Vec<Entry>,
    dequant: &mut Vec<f32>,
) {
    let [rows, cols] = shape else {
        panic!("NVFP4 test shape must be rank 2");
    };
    let global = 0.5_f32;
    let (codes, scales) =
        quantize_nvfp4_canonical(values, *rows as usize, *cols as usize, global, prefix)
            .expect("quantize NVFP4");
    let (scales_e4m3, parsed_global) =
        split_nvfp4_scales_with_global(&scales).expect("split NVFP4 scales");
    *dequant = dequantize_nvfp4_canonical_f32(&codes, &scales, *rows as usize, *cols as usize)
        .expect("dequantize NVFP4");
    if modelopt {
        entries.push(Entry {
            name: format!("{prefix}.weight"),
            dtype: "U8",
            shape: vec![*rows, *cols / 2],
            bytes: codes,
        });
        entries.push(Entry {
            name: format!("{prefix}.weight_scale"),
            dtype: "F8_E4M3",
            shape: vec![*rows, *cols / 16],
            bytes: scales_e4m3.to_vec(),
        });
        entries.push(Entry {
            name: format!("{prefix}.weight_scale_2"),
            dtype: "F32",
            shape: vec![1],
            bytes: f32_bytes(&[parsed_global]),
        });
    } else {
        entries.push(Entry {
            name: format!("{prefix}.weight_packed"),
            dtype: "U8",
            shape: vec![*rows, *cols / 2],
            bytes: codes,
        });
        entries.push(Entry {
            name: format!("{prefix}.weight_scale"),
            dtype: "U8",
            shape: vec![*rows, *cols / 16],
            bytes: scales_e4m3.to_vec(),
        });
        entries.push(Entry {
            name: format!("{prefix}.weight_global_scale"),
            dtype: "F32",
            shape: vec![1],
            bytes: f32_bytes(&[1.0 / parsed_global]),
        });
    }
}

fn quantize_fp8_entries(
    name: &str,
    shape: &[u64],
    values: &[f32],
    scale_inv_name: bool,
    entries: &mut Vec<Entry>,
    dequant: &mut Vec<f32>,
) {
    let prefix = name.strip_suffix(".weight").expect("weight suffix");
    let codes: Vec<u8> = values.iter().map(|value| f32_to_fp8_e4m3(*value)).collect();
    *dequant = codes.iter().map(|code| fp8_e4m3_to_f32(*code)).collect();
    entries.push(Entry {
        name: name.to_string(),
        dtype: "F8_E4M3",
        shape: shape.to_vec(),
        bytes: codes,
    });
    let scale_name = if scale_inv_name {
        format!("{prefix}.weight_scale_inv")
    } else {
        format!("{prefix}.weight_scale")
    };
    entries.push(Entry {
        name: scale_name,
        dtype: "F32",
        shape: vec![1, 1],
        bytes: f32_bytes(&[1.0]),
    });
}

fn build_checkpoints(format: Format, tag: &str, nested: bool) -> (TempDir, TempDir) {
    let config_json = if nested {
        let text: serde_json::Value = serde_json::from_str(CONFIG_JSON).expect("config JSON");
        let mut text = text.as_object().expect("object").clone();
        text.insert(
            "model_type".to_string(),
            serde_json::Value::String("qwen4_moe_text".to_string()),
        );
        text.remove("architectures");
        serde_json::json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": serde_json::Value::Object(text),
        })
        .to_string()
    } else {
        CONFIG_JSON.to_string()
    };
    let config = Qwen4TextConfig::from_json_str(&config_json).expect("parse config");
    let dense_dir = TempDir::new(&format!("{tag}-dense"));
    let quant_dir = TempDir::new(&format!("{tag}-quant"));
    fs::write(dense_dir.path.join("config.json"), &config_json).expect("write dense config");
    fs::write(quant_dir.path.join("config.json"), &config_json).expect("write quant config");
    let mut dense_entries = Vec::new();
    let mut quant_entries = Vec::new();
    for (index, spec) in expected_tensors(&config).into_iter().enumerate() {
        let values = synth_values(&spec.shape, index + 1);
        let mut reference = values.clone();
        let packed_expert = spec.shape.len() == 3
            && (spec.name.ends_with(".experts.gate_up_proj")
                || spec.name.ends_with(".experts.down_proj"));
        let quantizable = spec.shape.len() == 2
            && spec.name.ends_with(".weight")
            && !spec.name.contains(".ple.")
            && !spec.name.contains("ngram_embedding");
        if packed_expert {
            match format {
                Format::Nvfp4 => quantize_packed_nvfp4_entries(
                    &spec.name,
                    &spec.shape,
                    &values,
                    index % 2 == 1,
                    &mut quant_entries,
                    &mut reference,
                ),
                Format::Fp8 => quantize_packed_fp8_entries(
                    &spec.name,
                    &spec.shape,
                    &values,
                    &mut quant_entries,
                    &mut reference,
                ),
            }
        } else if quantizable {
            let prefix = spec.name.strip_suffix(".weight").expect("weight suffix");
            match format {
                Format::Nvfp4 => quantize_nvfp4_entries(
                    prefix,
                    &spec.shape,
                    &values,
                    index % 2 == 1,
                    &mut quant_entries,
                    &mut reference,
                ),
                Format::Fp8 => quantize_fp8_entries(
                    &spec.name,
                    &spec.shape,
                    &values,
                    index % 2 == 0,
                    &mut quant_entries,
                    &mut reference,
                ),
            }
        } else {
            quant_entries.push(Entry {
                name: spec.name.clone(),
                dtype: "F32",
                shape: spec.shape.clone(),
                bytes: f32_bytes(&values),
            });
        }
        dense_entries.push(Entry {
            name: spec.name,
            dtype: "F32",
            shape: spec.shape,
            bytes: f32_bytes(&reference),
        });
    }
    write_safetensors(&dense_dir.path.join("model.safetensors"), &dense_entries);
    write_safetensors(&quant_dir.path.join("model.safetensors"), &quant_entries);
    (dense_dir, quant_dir)
}

fn quantize_packed_nvfp4_entries(
    prefix: &str,
    shape: &[u64],
    values: &[f32],
    modelopt: bool,
    entries: &mut Vec<Entry>,
    reference: &mut Vec<f32>,
) {
    let [experts, rows, cols] = shape else {
        panic!("packed NVFP4 shape must be rank 3");
    };
    let (experts, rows, cols) = (*experts as usize, *rows as usize, *cols as usize);
    assert_eq!(values.len(), experts * rows * cols);
    let block = rows * cols;
    let mut codes = Vec::new();
    let mut scales = Vec::new();
    let mut globals = Vec::with_capacity(experts);
    *reference = Vec::with_capacity(values.len());
    for expert in 0..experts {
        let global = 0.5 + expert as f32 * 0.125;
        let expert_values = &values[expert * block..(expert + 1) * block];
        let (expert_codes, expert_scales) =
            quantize_nvfp4_canonical(expert_values, rows, cols, global, "packed-expert")
                .expect("quantize packed expert");
        let (e4m3, parsed) = split_nvfp4_scales_with_global(&expert_scales).expect("split scales");
        assert!((parsed - global).abs() < 1e-9);
        codes.extend_from_slice(&expert_codes);
        scales.extend_from_slice(e4m3);
        globals.push(parsed);
        reference.extend_from_slice(
            &dequantize_nvfp4_canonical_f32(&expert_codes, &expert_scales, rows, cols)
                .expect("dequantize packed expert"),
        );
    }
    if modelopt {
        entries.push(Entry {
            name: format!("{prefix}.weight"),
            dtype: "U8",
            shape: vec![experts as u64, rows as u64, cols as u64 / 2],
            bytes: codes,
        });
        entries.push(Entry {
            name: format!("{prefix}.weight_scale"),
            dtype: "F8_E4M3",
            shape: vec![experts as u64, rows as u64, cols as u64 / 16],
            bytes: scales,
        });
        entries.push(Entry {
            name: format!("{prefix}.weight_scale_2"),
            dtype: "F32",
            shape: vec![experts as u64],
            bytes: f32_bytes(&globals),
        });
    } else {
        let reciprocals: Vec<f32> = globals.iter().map(|global| 1.0 / global).collect();
        entries.push(Entry {
            name: format!("{prefix}.weight_packed"),
            dtype: "U8",
            shape: vec![experts as u64, rows as u64, cols as u64 / 2],
            bytes: codes,
        });
        entries.push(Entry {
            name: format!("{prefix}.weight_scale"),
            dtype: "U8",
            shape: vec![experts as u64, rows as u64, cols as u64 / 16],
            bytes: scales,
        });
        entries.push(Entry {
            name: format!("{prefix}.weight_global_scale"),
            dtype: "F32",
            shape: vec![experts as u64],
            bytes: f32_bytes(&reciprocals),
        });
    }
}

fn quantize_packed_fp8_entries(
    prefix: &str,
    shape: &[u64],
    values: &[f32],
    entries: &mut Vec<Entry>,
    reference: &mut Vec<f32>,
) {
    let [experts, rows, cols] = shape else {
        panic!("packed FP8 shape must be rank 3");
    };
    let (experts, rows, cols) = (*experts as usize, *rows as usize, *cols as usize);
    assert_eq!(values.len(), experts * rows * cols);
    let codes: Vec<u8> = values.iter().map(|value| f32_to_fp8_e4m3(*value)).collect();
    *reference = codes.iter().map(|code| fp8_e4m3_to_f32(*code)).collect();
    entries.push(Entry {
        name: format!("{prefix}.weight"),
        dtype: "F8_E4M3",
        shape: shape.to_vec(),
        bytes: codes,
    });
    let scales: Vec<f32> = vec![1.0; experts];
    entries.push(Entry {
        name: format!("{prefix}.weight_scale_inv"),
        dtype: "F32",
        shape: vec![experts as u64, 1, 1],
        bytes: f32_bytes(&scales),
    });
}

fn read_logits(
    ctx: &Context,
    stream: &Stream,
    output: &kestrel_model_qwen4::Qwen4ForwardOutput,
) -> Vec<f32> {
    let elem = dtype_size_bytes(output.logits_dtype).expect("dtype size");
    let count = output.rows * output.vocab_size;
    let mut bytes = vec![0u8; count * elem];
    ctx.copy_d2h(stream, &output.logits, 0, &mut bytes)
        .expect("copy logits");
    decode_to_f32(&bytes, output.logits_dtype).expect("decode logits")
}

fn prefill_model(
    ctx: &Context,
    stream: &Stream,
    model: &mut Qwen4Model,
) -> Result<Vec<f32>, kestrel_model_qwen4::ModelError> {
    let len = PROMPT.len();
    let positions: Vec<u32> = (0..len as u32).collect();
    let slot_mapping: Vec<i32> = (0..len as i32).collect();
    let seq_lens = [len as u32];
    let query_lens = [len as u32];
    let seq_slots = [0u32];
    let block_table = [0i32, 1, 2, 3];
    let output = model.forward(
        ctx,
        stream,
        &Qwen4ForwardInput {
            token_ids: &PROMPT,
            positions: &positions,
            slot_mapping: &slot_mapping,
            block_table: &block_table,
            max_blocks_per_seq: MAX_BLOCKS_PER_SEQ,
            seq_lens: &seq_lens,
            query_lens: &query_lens,
            seq_slots: &seq_slots,
        },
    )?;
    Ok(read_logits(ctx, stream, &output))
}

fn run_prefill(
    ctx: &Context,
    stream: &Stream,
    model_dir: &Path,
) -> Result<Vec<f32>, kestrel_model_qwen4::ModelError> {
    run_prefill_with_offload(ctx, stream, model_dir, None)
}

fn run_prefill_with_offload(
    ctx: &Context,
    stream: &Stream,
    model_dir: &Path,
    offload: Option<Qwen4OffloadConfig>,
) -> Result<Vec<f32>, kestrel_model_qwen4::ModelError> {
    let reader = WeightReader::open(&model_dir.join("model.safetensors")).expect("reader");
    let config = Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("config");
    let options = Qwen4LoadOptions {
        dense: Qwen4WeightQuant::Dense,
        experts: Qwen4WeightQuant::Dense,
    };
    let mut model = Qwen4Model::load(
        ctx,
        stream,
        config,
        &reader,
        Qwen4LoadConfig {
            compute_dtype: KESTREL_DTYPE_F32,
            max_context: MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: NUM_KV_BLOCKS,
            active_state_slots: 1,
            prefix_state_slots: 0,
            options,
            offload,
            kv_tier: None,
        },
    )?;
    prefill_model(ctx, stream, &mut model)
}

fn max_abs_diff(actual: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
        .fold(0.0_f64, f64::max)
}

#[test]
fn synthetic_nvfp4_and_fp8_checkpoints_match_dequantized_dense_logits() {
    let plugin_path = plugin_path();
    if !plugin_path.is_file() {
        println!(
            "skip: built kestrel-backend-cpu cdylib not found at {}",
            plugin_path.display()
        );
        return;
    }
    let plugin = Plugin::load(&plugin_path).expect("load ref plugin");
    let ctx = plugin.open_context(0).expect("context");
    let stream = ctx.create_stream().expect("stream");
    for (format, tag) in [(Format::Nvfp4, "nvfp4"), (Format::Fp8, "fp8")] {
        for (nested, layout) in [(false, "per-expert"), (true, "packed")] {
            let (dense_dir, quant_dir) =
                build_checkpoints(format, &format!("{tag}-{layout}"), nested);
            let reference = run_prefill(&ctx, &stream, &dense_dir.path).expect("dense reference");
            let quantized =
                run_prefill(&ctx, &stream, &quant_dir.path).expect("quantized checkpoint");
            let diff = max_abs_diff(&quantized, &reference);
            println!("{tag}/{layout} synthetic logits max_abs_diff={diff:.9e}");
            assert!(
                diff <= LOGIT_TOLERANCE,
                "{tag}/{layout} logits diff {diff} exceeds {LOGIT_TOLERANCE}"
            );
        }
    }
}
#[test]
fn synthetic_nvfp4_offload_matches_resident_logits() {
    let plugin_path = plugin_path();
    if !plugin_path.is_file() {
        println!(
            "skip: built kestrel-backend-cpu cdylib not found at {}",
            plugin_path.display()
        );
        return;
    }
    let plugin = Plugin::load(&plugin_path).expect("load ref plugin");
    let ctx = plugin.open_context(0).expect("context");
    let stream = ctx.create_stream().expect("stream");
    let (_dense_dir, quant_dir) = build_checkpoints(Format::Nvfp4, "nvfp4-offload", true);
    let resident = run_prefill(&ctx, &stream, &quant_dir.path).expect("resident NVFP4");
    for (vram_bytes, store_dir) in [(0_u64, None), (1024 * 1024_u64, Some(()))] {
        let temp = TempDir::new("nvfp4-offload-store");
        let offload = Qwen4OffloadConfig {
            vram_cache_bytes: vram_bytes,
            store_dir: store_dir.map(|_| temp.path.clone()),
        };
        let offloaded = run_prefill_with_offload(&ctx, &stream, &quant_dir.path, Some(offload))
            .expect("offloaded NVFP4");
        let diff = max_abs_diff(&offloaded, &resident);
        println!("nvfp4 offload vram={vram_bytes} max_abs_diff={diff:.9e}");
        assert!(
            diff <= LOGIT_TOLERANCE,
            "offloaded NVFP4 logits diff {diff} exceeds {LOGIT_TOLERANCE}"
        );
    }
}
