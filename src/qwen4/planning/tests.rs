// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use kestrel_backend_abi::{KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use kestrel_dflash2::DraftConfig;
use kestrel_weights::{WeightReader, quantize_w4_group32, quantize_w8_per_channel};

use crate::ModelError;
use crate::qwen4::{
    DFlash2LoadOptions, Qwen4LoadOptions, Qwen4TextConfig, Qwen4WeightQuant, expected_tensors,
};

use super::super::state::SlotStateLayout;
use super::weights::prepared_matrix_bytes;
use super::{
    estimate_dflash2_state_bytes, estimate_dflash2_state_slot_bytes, estimate_dflash2_weight_bytes,
    estimate_dflash2_weight_bytes_with_options, estimate_qwen4_device_breakdown,
    estimate_qwen4_device_bytes, estimate_qwen4_state_bytes, estimate_qwen4_state_slot_bytes,
    estimate_qwen4_weight_bytes,
};

mod breakdown;

const MAX_CONTEXT: usize = 64;

const TINY_CONFIG_JSON: &str = r#"{
  "model_type": "qwen4_moe_text",
  "architectures": ["Qwen4MoeForCausalLM"],
  "vocab_size": 64,
  "hidden_size": 32,
  "num_hidden_layers": 4,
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
  "layer_types": [
    "linear_attention",
    "indexed_attention",
    "linear_attention",
    "indexed_attention"
  ],
  "ple_layer_ids": [1],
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

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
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
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn tiny_config() -> Qwen4TextConfig {
    Qwen4TextConfig::from_json_str(TINY_CONFIG_JSON).expect("parse tiny Qwen4 config")
}

#[test]
fn config_accepts_1m_max_position_embeddings() {
    let json = TINY_CONFIG_JSON.replace(
        "\"max_position_embeddings\": 128",
        "\"max_position_embeddings\": 1048576",
    );
    let config = Qwen4TextConfig::from_json_str(&json).expect("parse 1M-context Qwen4 config");
    assert_eq!(config.max_position_embeddings, 1_048_576);
    let slot = estimate_qwen4_state_slot_bytes(&config, KESTREL_DTYPE_F16, 1_048_576)
        .expect("estimate state slot at 1M context");
    assert!(slot > 0);
}

fn tiny_untied_config() -> Qwen4TextConfig {
    Qwen4TextConfig::from_json_str(&TINY_CONFIG_JSON.replace(
        "\"tie_word_embeddings\": true",
        "\"tie_word_embeddings\": false",
    ))
    .expect("parse untied tiny Qwen4 config")
}

fn write_safetensors(path: &Path, specs: &[(String, Vec<u64>)]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0u64;
    for (name, shape) in specs {
        let len = shape.iter().product::<u64>() * 2;
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F16",
                "shape": shape,
                "data_offsets": [offset, offset + len],
            }),
        );
        offset += len;
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))
        .expect("serialize safetensors header");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&header_bytes);
    bytes.resize(bytes.len() + offset as usize, 0);
    fs::write(path, bytes).expect("write synthetic safetensors");
}

fn expected_specs(config: &Qwen4TextConfig) -> Vec<(String, Vec<u64>)> {
    expected_tensors(config)
        .into_iter()
        .map(|spec| (spec.name, spec.shape))
        .collect()
}

fn synthetic_reader(config: &Qwen4TextConfig, temp: &TempDir) -> WeightReader {
    let path = temp.path.join("model.safetensors");
    write_safetensors(&path, &expected_specs(config));
    WeightReader::open(&path).expect("open synthetic reader")
}

fn is_host_ple_tensor(name: &str) -> bool {
    name.contains(".ple.ple_embedding.")
}

fn device_numel(config: &Qwen4TextConfig) -> u64 {
    expected_tensors(config)
        .iter()
        .filter(|spec| {
            !is_host_ple_tensor(&spec.name)
                && !(config.tie_word_embeddings && spec.name == "lm_head.weight")
        })
        .map(|spec| spec.shape.iter().product::<u64>())
        .sum()
}

fn tiny_draft_config() -> DraftConfig {
    DraftConfig {
        hidden_size: 32,
        vocab_size: 64,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 8,
        intermediate_size: 32,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        sliding_window: 32,
        block_size: 8,
        target_layer_ids: vec![0],
        mask_token_id: 0,
        conv_kernel_size: 2,
        conv_group_size: 16,
        selector_rank: 4,
        selector_top_k: 4,
        output_multiplier: 1.0,
    }
}

#[test]
fn prepared_matrix_formulas_match_quantizer_outputs() {
    let rows = 3u64;
    let cols = 64u64;
    let values = vec![0.25f32; (rows * cols) as usize];

    assert_eq!(
        prepared_matrix_bytes(rows, cols, Qwen4WeightQuant::Dense, 4).expect("dense bytes"),
        rows * cols * 4
    );
    assert_eq!(
        prepared_matrix_bytes(rows, cols, Qwen4WeightQuant::Dense, 2).expect("dense f16 input"),
        rows * cols * 4,
        "device plugins prepare dense matrices as F32"
    );
    let (data, scales) = quantize_w8_per_channel(&values, rows, cols, "w8 test").expect("w8");
    assert_eq!(
        prepared_matrix_bytes(rows, cols, Qwen4WeightQuant::W8PerChannel, 4).expect("w8 bytes"),
        (data.len() + scales.len()) as u64
    );
    let (data, scales) = quantize_w4_group32(&values, rows, cols, "w4 test").expect("w4");
    assert_eq!(
        prepared_matrix_bytes(rows, cols, Qwen4WeightQuant::W4Group32, 4).expect("w4 bytes"),
        (data.len() + scales.len()) as u64
    );
    assert!(matches!(
        prepared_matrix_bytes(rows, 30, Qwen4WeightQuant::W4Group32, 4),
        Err(ModelError::Unsupported(_))
    ));
}

#[test]
fn dense_f32_estimate_covers_all_device_tensors_and_excludes_host_ple_and_tied_head() {
    let config = tiny_config();
    let temp = TempDir::new("kestrel-planning-dense");
    let reader = synthetic_reader(&config, &temp);
    let expected = (device_numel(&config) + MAX_CONTEXT as u64 * config.rotary_dim as u64) * 4;
    let estimate = estimate_qwen4_weight_bytes(
        &config,
        &reader,
        Qwen4LoadOptions::default(),
        KESTREL_DTYPE_F32,
        MAX_CONTEXT,
    )
    .expect("dense estimate");
    assert_eq!(estimate, expected);

    let huge_host = TempDir::new("kestrel-planning-huge-ple");
    let specs: Vec<(String, Vec<u64>)> = expected_specs(&config)
        .into_iter()
        .map(|(name, shape)| {
            if is_host_ple_tensor(&name) {
                (name, vec![4096, 32])
            } else {
                (name, shape)
            }
        })
        .collect();
    let huge_path = huge_host.path.join("model.safetensors");
    write_safetensors(&huge_path, &specs);
    let huge_reader = WeightReader::open(&huge_path).expect("open huge host PLE reader");
    assert_eq!(
        estimate_qwen4_weight_bytes(
            &config,
            &huge_reader,
            Qwen4LoadOptions::default(),
            KESTREL_DTYPE_F32,
            MAX_CONTEXT,
        )
        .expect("huge host PLE ignored"),
        estimate,
        "host-only PLE table must not affect device estimate"
    );

    let untied = tiny_untied_config();
    let untied_estimate = estimate_qwen4_weight_bytes(
        &untied,
        &reader,
        Qwen4LoadOptions::default(),
        KESTREL_DTYPE_F32,
        MAX_CONTEXT,
    )
    .expect("untied estimate");
    assert_eq!(
        untied_estimate - estimate,
        config.vocab_size as u64 * config.hidden_size as u64 * 4,
        "untied lm_head weight must be counted"
    );
}

#[test]
fn weight_estimate_rejects_missing_or_mismatched_device_tensors() {
    let config = tiny_config();
    let temp = TempDir::new("kestrel-planning-missing");
    let specs: Vec<(String, Vec<u64>)> = expected_specs(&config)
        .into_iter()
        .filter(|(name, _)| !name.ends_with(".linear_attn.in_proj_qkv.weight"))
        .collect();
    let path = temp.path.join("model.safetensors");
    write_safetensors(&path, &specs);
    let reader = WeightReader::open(&path).expect("open missing reader");
    assert!(matches!(
        estimate_qwen4_weight_bytes(
            &config,
            &reader,
            Qwen4LoadOptions::default(),
            KESTREL_DTYPE_F32,
            MAX_CONTEXT,
        ),
        Err(ModelError::Weights(_))
    ));

    let mismatch = TempDir::new("kestrel-planning-mismatch");
    let specs: Vec<(String, Vec<u64>)> = expected_specs(&config)
        .into_iter()
        .map(|(name, shape)| {
            if name == "model.layers.0.linear_attn.in_proj_qkv.weight" {
                (name, vec![shape[0], shape[1] / 2])
            } else {
                (name, shape)
            }
        })
        .collect();
    let mismatch_path = mismatch.path.join("model.safetensors");
    write_safetensors(&mismatch_path, &specs);
    let mismatch_reader = WeightReader::open(&mismatch_path).expect("open mismatch reader");
    assert!(matches!(
        estimate_qwen4_weight_bytes(
            &config,
            &mismatch_reader,
            Qwen4LoadOptions::default(),
            KESTREL_DTYPE_F32,
            MAX_CONTEXT,
        ),
        Err(ModelError::Weights(_))
    ));
}

#[test]
fn quantization_options_shrink_estimator_in_expected_order() {
    let config = tiny_config();
    let temp = TempDir::new("kestrel-planning-quant");
    let reader = synthetic_reader(&config, &temp);
    let dense_f32 = estimate_qwen4_weight_bytes(
        &config,
        &reader,
        Qwen4LoadOptions::default(),
        KESTREL_DTYPE_F32,
        MAX_CONTEXT,
    )
    .expect("dense f32");
    let dense_f16 = estimate_qwen4_weight_bytes(
        &config,
        &reader,
        Qwen4LoadOptions::default(),
        KESTREL_DTYPE_F16,
        MAX_CONTEXT,
    )
    .expect("dense f16");
    let w8 = estimate_qwen4_weight_bytes(
        &config,
        &reader,
        Qwen4LoadOptions {
            dense: Qwen4WeightQuant::W8PerChannel,
            experts: Qwen4WeightQuant::W8PerChannel,
        },
        KESTREL_DTYPE_F32,
        MAX_CONTEXT,
    )
    .expect("w8 estimate");
    let w4 = estimate_qwen4_weight_bytes(
        &config,
        &reader,
        Qwen4LoadOptions {
            dense: Qwen4WeightQuant::W4Group32,
            experts: Qwen4WeightQuant::W4Group32,
        },
        KESTREL_DTYPE_F32,
        MAX_CONTEXT,
    )
    .expect("w4 estimate");
    assert!(dense_f16 < dense_f32, "F16 dense must be smaller than F32");
    assert!(w8 < dense_f32, "W8 must be smaller than F32 dense");
    assert!(w4 < w8, "W4 group-32 must be smaller than W8 per-channel");
}

#[test]
fn state_slot_estimate_matches_layout_and_config_formulas() {
    let config = tiny_config();
    let max_context = MAX_CONTEXT;
    let elem = 4u64;
    let layout = SlotStateLayout::new(&config, elem, max_context).expect("slot layout");
    let linear_layers = 2u64;
    let indexed_layers = 2u64;
    let ple_layers = 1u64;
    let conv_dim = config.conv_dim() as u64;
    let kernel = config.linear_conv_kernel_dim as u64;
    let gdn_conv = conv_dim * (kernel - 1) * elem;
    let gdn_ssm = config.linear_num_value_heads as u64
        * config.linear_key_head_dim as u64
        * config.linear_value_head_dim as u64
        * 4;
    let max_groups = config.indexer_max_groups(max_context) as u64;
    let indexer_head_dim = config.indexer_head_dim as u64;
    let ratio = config.indexer_compress_ratio as u64;
    let pooled = max_groups * indexer_head_dim * elem;
    let tail = ratio * indexer_head_dim * elem;
    let tail_pos = 4;
    let ple_conv = config.hc_hidden() as u64
        * (config.ple_conv_kernel_size - 1) as u64
        * config.ngram_size as u64
        * elem;
    assert_eq!(layout.gdn_conv, gdn_conv);
    assert_eq!(layout.gdn_ssm, gdn_ssm);
    assert_eq!(layout.index_pooled, pooled);
    assert_eq!(layout.index_tail, tail);
    assert_eq!(layout.index_tail_pos, tail_pos);
    assert_eq!(layout.ple_conv, ple_conv);
    let expected = linear_layers * (gdn_conv + gdn_ssm)
        + indexed_layers * (pooled + tail + tail_pos)
        + ple_layers * ple_conv;
    assert_eq!(
        estimate_qwen4_state_slot_bytes(&config, KESTREL_DTYPE_F32, max_context)
            .expect("state slot bytes"),
        expected
    );

    let elem_f16 = 2u64;
    let expected_f16 = linear_layers
        * (conv_dim * (kernel - 1) * elem_f16
            + config.linear_num_value_heads as u64
                * config.linear_key_head_dim as u64
                * config.linear_value_head_dim as u64
                * 4)
        + indexed_layers
            * (max_groups * indexer_head_dim * elem_f16 + ratio * indexer_head_dim * elem_f16 + 4)
        + ple_layers
            * (config.hc_hidden() as u64
                * (config.ple_conv_kernel_size - 1) as u64
                * config.ngram_size as u64
                * elem_f16);
    assert_eq!(
        estimate_qwen4_state_slot_bytes(&config, KESTREL_DTYPE_F16, max_context)
            .expect("state slot bytes f16"),
        expected_f16
    );
    assert_eq!(
        estimate_qwen4_state_bytes(&config, KESTREL_DTYPE_F32, max_context, 5).expect("5 slots"),
        expected * 5
    );
}

#[test]
fn dflash2_weight_and_ring_slot_estimates_match_known_values() {
    let config = tiny_draft_config();
    let dense = DFlash2LoadOptions::new(Qwen4WeightQuant::Dense);
    let w8 = DFlash2LoadOptions::new(Qwen4WeightQuant::W8PerChannel);
    let w4 = DFlash2LoadOptions::new(Qwen4WeightQuant::W4Group32);
    let dense_f32 = estimate_dflash2_weight_bytes_with_options(&config, KESTREL_DTYPE_F32, dense)
        .expect("draft dense f32 weights");
    assert_eq!(dense_f32, 8_720 * 4);
    assert_eq!(
        estimate_dflash2_weight_bytes_with_options(&config, KESTREL_DTYPE_F16, dense)
            .expect("draft dense f16 weights"),
        8_320 * 4 + 400 * 2,
        "dense draft matrices stay F32 while norm/kernel buffers use compute dtype"
    );
    let w8_f32 = estimate_dflash2_weight_bytes_with_options(&config, KESTREL_DTYPE_F32, w8)
        .expect("draft w8 f32 weights");
    assert_eq!(w8_f32, 10_344 + 400 * 4);
    assert_eq!(
        estimate_dflash2_weight_bytes_with_options(&config, KESTREL_DTYPE_F16, w8)
            .expect("draft w8 f16 weights"),
        10_344 + 400 * 2,
        "W8 matrices keep compact storage while buffers use compute dtype"
    );
    let w4_f32 = estimate_dflash2_weight_bytes_with_options(&config, KESTREL_DTYPE_F32, w4)
        .expect("draft w4 f32 weights");
    assert_eq!(w4_f32, 6_440 + 400 * 4);
    assert!(
        w4_f32 < w8_f32 && w8_f32 < dense_f32,
        "quantized draft storage must reduce the estimated device weight bytes: w4={w4_f32} w8={w8_f32} dense={dense_f32}"
    );
    let mut incompatible_w4 = tiny_draft_config();
    incompatible_w4.intermediate_size = 30;
    assert!(matches!(
        estimate_dflash2_weight_bytes_with_options(&incompatible_w4, KESTREL_DTYPE_F32, w4),
        Err(ModelError::Unsupported(_))
    ));
    if std::env::var_os("KESTREL_DFLASH2_DENSE_QUANT").is_none() {
        assert_eq!(
            estimate_dflash2_weight_bytes(&config, KESTREL_DTYPE_F32)
                .expect("default draft weights"),
            w8_f32,
            "default planner policy matches the loader's W8 default"
        );
    }
    assert_eq!(
        estimate_dflash2_state_slot_bytes(&config, KESTREL_DTYPE_F32).expect("draft f32 slot"),
        2 * 48 * 2 * 8 * 4
    );
    assert_eq!(
        estimate_dflash2_state_bytes(&config, KESTREL_DTYPE_F16, 5).expect("draft f16 slots"),
        2 * 48 * 2 * 8 * 2 * 5
    );
}

#[test]
fn aggregate_device_bytes_breakdown_sums_target_and_draft_parts() {
    let config = tiny_config();
    let temp = TempDir::new("kestrel-planning-aggregate");
    let reader = synthetic_reader(&config, &temp);
    let options = Qwen4LoadOptions::default();
    let breakdown = estimate_qwen4_device_breakdown(
        &config,
        &reader,
        options,
        KESTREL_DTYPE_F32,
        MAX_CONTEXT,
        2,
        3,
        None,
    )
    .expect("target breakdown");
    assert_eq!(
        breakdown.target_weight_bytes,
        estimate_qwen4_weight_bytes(&config, &reader, options, KESTREL_DTYPE_F32, MAX_CONTEXT)
            .expect("target weights")
    );
    assert_eq!(
        breakdown.target_state_bytes,
        estimate_qwen4_state_bytes(&config, KESTREL_DTYPE_F32, MAX_CONTEXT, 5)
            .expect("target state")
    );
    assert_eq!(
        breakdown.total_device_bytes(),
        breakdown.target_weight_bytes + breakdown.target_state_bytes
    );
    assert_eq!(
        estimate_qwen4_device_bytes(
            &config,
            &reader,
            options,
            KESTREL_DTYPE_F32,
            MAX_CONTEXT,
            2,
            3,
            None,
        )
        .expect("aggregate target"),
        breakdown.total_device_bytes()
    );

    let draft = tiny_draft_config();
    let with_draft = estimate_qwen4_device_breakdown(
        &config,
        &reader,
        options,
        KESTREL_DTYPE_F32,
        MAX_CONTEXT,
        2,
        3,
        Some(&draft),
    )
    .expect("draft breakdown");
    assert_eq!(
        with_draft.draft_weight_bytes,
        estimate_dflash2_weight_bytes(&draft, KESTREL_DTYPE_F32).expect("draft weights")
    );
    assert_eq!(
        with_draft.draft_state_bytes,
        estimate_dflash2_state_bytes(&draft, KESTREL_DTYPE_F32, 5).expect("draft state")
    );
    assert_eq!(
        with_draft.total_device_bytes(),
        with_draft.target_weight_bytes
            + with_draft.target_state_bytes
            + with_draft.draft_weight_bytes
            + with_draft.draft_state_bytes
    );
}

#[test]
fn mini_checkpoint_estimate_is_sane_when_env_is_set() {
    let Ok(model_dir) = std::env::var("KESTREL_TEST_MODEL_DIR") else {
        println!("skip: KESTREL_TEST_MODEL_DIR is not set");
        return;
    };
    let model_dir = Path::new(&model_dir);
    let config = Qwen4TextConfig::from_dir(model_dir).expect("mini config");
    let reader = WeightReader::open(model_dir).expect("mini reader");
    let options = Qwen4LoadOptions::for_reader(&reader);
    let weights =
        estimate_qwen4_weight_bytes(&config, &reader, options, KESTREL_DTYPE_F32, MAX_CONTEXT)
            .expect("mini weight estimate");
    let slot = estimate_qwen4_state_slot_bytes(&config, KESTREL_DTYPE_F32, MAX_CONTEXT)
        .expect("mini state slot estimate");
    let total = estimate_qwen4_device_bytes(
        &config,
        &reader,
        options,
        KESTREL_DTYPE_F32,
        MAX_CONTEXT,
        2,
        4,
        None,
    )
    .expect("mini total estimate");
    println!("mini estimates: weights={weights} slot={slot} total(2+4 slots)={total}");
    assert!(
        weights > 300_000_000,
        "mini F32 dense weights too small: {weights}"
    );
    assert!(slot > 0, "mini state slot must be positive");
    assert_eq!(
        total,
        weights + slot * 6,
        "mini aggregate must equal weights + 6 state slots"
    );
}
