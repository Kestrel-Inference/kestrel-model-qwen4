// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::io::Write;
use std::path::Path;

use kestrel_quant::QuantFormat;
use kestrel_weights::{
    WeightReader, dequantize_nvfp4_canonical_f32, quantize_nvfp4_canonical,
    split_nvfp4_scales_with_global,
};

use super::super::OffloadLoad;
use super::super::format::{LayerFormats, MatrixFormat};
use super::super::load_experts::{
    load_offloaded_hf_experts_packed, load_offloaded_hf_experts_per_expert,
};
use super::TempDir;
use super::sample_values;
use crate::qwen4::{Qwen4LayerKind, Qwen4TextConfig};

const MINI_CONFIG: &str = include_str!("../../../../tests/fixtures/qwen4_mini_config.json");
const U8: &str = "U8";
const F32: &str = "F32";
const F8: &str = "F8_E4M3";

fn config_for(hidden: usize, intermediate: usize, experts: usize) -> Qwen4TextConfig {
    let mut config = Qwen4TextConfig::from_json_str(MINI_CONFIG).expect("parse mini config");
    config.hidden_size = hidden;
    config.moe_intermediate_size = intermediate;
    config.shared_expert_intermediate_size = intermediate;
    config.num_hidden_layers = 1;
    config.num_experts = experts;
    config.num_experts_per_tok = 1;
    config.layer_types = vec![Qwen4LayerKind::LinearAttention];
    config.ple_layer_ids.clear();
    config
}

type Entry = (String, &'static str, Vec<u64>, Vec<u8>);

fn write_safetensors(path: &Path, entries: &[Entry]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in entries {
        let start = data.len();
        data.extend_from_slice(bytes);
        let end = data.len();
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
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

fn push_nvfp4_linear(
    entries: &mut Vec<Entry>,
    prefix: &str,
    rows: u64,
    cols: u64,
    values: &[f32],
    global: f32,
    modelopt: bool,
) {
    let (codes, scales) =
        quantize_nvfp4_canonical(values, rows as usize, cols as usize, global, prefix)
            .expect("quantize NVFP4");
    let (scales_e4m3, parsed_global) =
        split_nvfp4_scales_with_global(&scales).expect("split scales");
    if modelopt {
        entries.push((format!("{prefix}.weight"), U8, vec![rows, cols / 2], codes));
        entries.push((
            format!("{prefix}.weight_scale"),
            U8,
            vec![rows, cols / 16],
            scales_e4m3.to_vec(),
        ));
        entries.push((
            format!("{prefix}.weight_scale_2"),
            F32,
            vec![1],
            parsed_global.to_le_bytes().to_vec(),
        ));
    } else {
        entries.push((
            format!("{prefix}.weight_packed"),
            U8,
            vec![rows, cols / 2],
            codes,
        ));
        entries.push((
            format!("{prefix}.weight_scale"),
            U8,
            vec![rows, cols / 16],
            scales_e4m3.to_vec(),
        ));
        let raw_global = if parsed_global != 0.0 {
            1.0 / parsed_global
        } else {
            1.0
        };
        entries.push((
            format!("{prefix}.weight_global_scale"),
            F32,
            vec![1],
            raw_global.to_le_bytes().to_vec(),
        ));
    }
}

#[test]
fn per_expert_nvfp4_offload_preserves_payload_and_reuses_pack() {
    let hidden = 64_u64;
    let intermediate = 32_u64;
    let experts = 2_usize;
    let config = config_for(hidden as usize, intermediate as usize, experts);
    let gate_values: Vec<Vec<f32>> = (0..experts)
        .map(|expert| {
            sample_values(intermediate, hidden)
                .iter()
                .map(|v| v + expert as f32 * 0.01)
                .collect()
        })
        .collect();
    let up_values: Vec<Vec<f32>> = (0..experts)
        .map(|expert| {
            sample_values(intermediate, hidden)
                .iter()
                .map(|v| -v - expert as f32 * 0.02)
                .collect()
        })
        .collect();
    let down_values: Vec<Vec<f32>> = (0..experts)
        .map(|expert| {
            sample_values(hidden, intermediate)
                .iter()
                .map(|v| v * 0.75 + expert as f32 * 0.01)
                .collect()
        })
        .collect();
    let global = 0.25_f32;
    let mut entries = Vec::new();
    for expert in 0..experts {
        let base = format!("model.layers.0.mlp.experts.{expert}");
        push_nvfp4_linear(
            &mut entries,
            &format!("{base}.gate_proj"),
            intermediate,
            hidden,
            &gate_values[expert],
            global,
            false,
        );
        push_nvfp4_linear(
            &mut entries,
            &format!("{base}.up_proj"),
            intermediate,
            hidden,
            &up_values[expert],
            global,
            false,
        );
        push_nvfp4_linear(
            &mut entries,
            &format!("{base}.down_proj"),
            hidden,
            intermediate,
            &down_values[expert],
            global,
            false,
        );
    }
    let temp = TempDir::new("nvfp4-per-expert");
    let path = temp.path.join("model.safetensors");
    write_safetensors(&path, &entries);
    let reader = WeightReader::open(&path).expect("reader");
    let store_dir = temp.path.join("store");
    let target = OffloadLoad::open(
        QuantFormat::W4Group32,
        &config,
        &reader,
        Some(store_dir.as_path()),
    )
    .expect("open offload target");
    assert_eq!(
        target.formats_for_layer(0).expect("layer formats"),
        LayerFormats {
            gate_up: MatrixFormat::Nvfp4,
            down: MatrixFormat::Nvfp4,
        }
    );
    let descriptors = load_offloaded_hf_experts_per_expert(
        &config,
        &reader,
        &target,
        "model.layers.0.mlp",
        0,
        experts,
        intermediate,
        hidden,
    )
    .expect("load NVFP4 per-expert offload");
    let store = target.into_store().expect("seal store");
    let two_intermediate = intermediate * 2;
    for (expert, descriptor) in descriptors.iter().enumerate() {
        assert_eq!(descriptor.gate_up.format, MatrixFormat::Nvfp4);
        assert_eq!(descriptor.down.format, MatrixFormat::Nvfp4);
        assert_eq!(
            descriptor.gate_up.scales.len,
            two_intermediate * (hidden / 16) + 4
        );
        assert_eq!(descriptor.down.scales.len, hidden * (intermediate / 16) + 4);
        let fetched = store.fetch_expert(descriptor).expect("fetch expert");
        let mut gate_up_values = gate_values[expert].clone();
        gate_up_values.extend_from_slice(&up_values[expert]);
        let (expected_gu_codes, expected_gu_scales) = quantize_nvfp4_canonical(
            &gate_up_values,
            two_intermediate as usize,
            hidden as usize,
            global,
            "expected-gu",
        )
        .expect("expected gate_up");
        assert_eq!(fetched.gate_up_data, expected_gu_codes);
        assert_eq!(fetched.gate_up_scales, expected_gu_scales);
        let (expected_down_codes, expected_down_scales) = quantize_nvfp4_canonical(
            &down_values[expert],
            hidden as usize,
            intermediate as usize,
            global,
            "expected-down",
        )
        .expect("expected down");
        assert_eq!(fetched.down_data, expected_down_codes);
        assert_eq!(fetched.down_scales, expected_down_scales);
        let decoded = dequantize_nvfp4_canonical_f32(
            &fetched.gate_up_data,
            &fetched.gate_up_scales,
            two_intermediate as usize,
            hidden as usize,
        )
        .expect("decode gate_up");
        assert_eq!(decoded.len(), gate_up_values.len());
        assert!(decoded.iter().all(|value| value.is_finite()));
    }

    let reopened = OffloadLoad::open(
        QuantFormat::W4Group32,
        &config,
        &reader,
        Some(store_dir.as_path()),
    )
    .expect("reopen offload target");
    assert!(reopened.reused());
    let reused_descriptors = load_offloaded_hf_experts_per_expert(
        &config,
        &reader,
        &reopened,
        "model.layers.0.mlp",
        0,
        experts,
        intermediate,
        hidden,
    )
    .expect("reuse NVFP4 descriptors");
    assert_eq!(reused_descriptors, descriptors);
}

#[test]
fn packed_modelopt_nvfp4_offload_uses_per_expert_globals() {
    let hidden = 64_u64;
    let intermediate = 32_u64;
    let experts = 2_usize;
    let two_intermediate = intermediate * 2;
    let mut config = config_for(hidden as usize, intermediate as usize, experts);
    config.nested = true;
    let base = "model.language_model.layers.0.mlp.experts";
    let globals = [0.4_f32, 0.6_f32];
    let mut gate_codes = Vec::new();
    let mut gate_scales = Vec::new();
    let mut down_codes = Vec::new();
    let mut down_scales = Vec::new();
    let mut gate_expected = Vec::new();
    let mut down_expected = Vec::new();
    for &global in globals.iter().take(experts) {
        let gate_vals = sample_values(two_intermediate, hidden);
        let (codes, scales) = quantize_nvfp4_canonical(
            &gate_vals,
            two_intermediate as usize,
            hidden as usize,
            global,
            "packed-gu",
        )
        .expect("quantize packed gate_up");
        let (e4m3, parsed) = split_nvfp4_scales_with_global(&scales).expect("split");
        assert!((parsed - global).abs() < 1e-9);
        gate_codes.extend_from_slice(&codes);
        gate_scales.extend_from_slice(e4m3);
        gate_expected.push((codes, scales));

        let down_vals = sample_values(hidden, intermediate);
        let (codes, scales) = quantize_nvfp4_canonical(
            &down_vals,
            hidden as usize,
            intermediate as usize,
            global,
            "packed-down",
        )
        .expect("quantize packed down");
        let (e4m3, parsed) = split_nvfp4_scales_with_global(&scales).expect("split");
        assert!((parsed - global).abs() < 1e-9);
        down_codes.extend_from_slice(&codes);
        down_scales.extend_from_slice(e4m3);
        down_expected.push((codes, scales));
    }
    let mut entries = vec![
        (
            format!("{base}.gate_up_proj.weight"),
            U8,
            vec![experts as u64, two_intermediate, hidden / 2],
            gate_codes,
        ),
        (
            format!("{base}.gate_up_proj.weight_scale"),
            F8,
            vec![experts as u64, two_intermediate, hidden / 16],
            gate_scales,
        ),
        (
            format!("{base}.gate_up_proj.weight_scale_2"),
            F32,
            vec![experts as u64],
            globals
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        ),
        (
            format!("{base}.down_proj.weight"),
            U8,
            vec![experts as u64, hidden, intermediate / 2],
            down_codes,
        ),
        (
            format!("{base}.down_proj.weight_scale"),
            F8,
            vec![experts as u64, hidden, intermediate / 16],
            down_scales,
        ),
        (
            format!("{base}.down_proj.weight_scale_2"),
            F32,
            vec![experts as u64],
            globals
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        ),
    ];
    // Keys must stay sorted for the safetensors parser test determinism is not required.
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let temp = TempDir::new("nvfp4-packed");
    let path = temp.path.join("model.safetensors");
    write_safetensors(&path, &entries);
    let reader = WeightReader::open(&path).expect("reader");
    let target = OffloadLoad::open(QuantFormat::W4Group32, &config, &reader, None)
        .expect("open packed offload target");
    assert_eq!(
        target.formats_for_layer(0).expect("formats"),
        LayerFormats {
            gate_up: MatrixFormat::Nvfp4,
            down: MatrixFormat::Nvfp4,
        }
    );
    let descriptors = load_offloaded_hf_experts_packed(
        &reader,
        &target,
        "model.language_model.layers.0.mlp",
        0,
        experts,
        intermediate,
        hidden,
    )
    .expect("load packed NVFP4");
    let store = target.into_store().expect("seal store");
    for (expert, descriptor) in descriptors.iter().enumerate() {
        assert_eq!(descriptor.gate_up.format, MatrixFormat::Nvfp4);
        assert_eq!(descriptor.down.format, MatrixFormat::Nvfp4);
        let fetched = store.fetch_expert(descriptor).expect("fetch packed");
        assert_eq!(fetched.gate_up_data, gate_expected[expert].0);
        assert_eq!(fetched.gate_up_scales, gate_expected[expert].1);
        assert_eq!(fetched.down_data, down_expected[expert].0);
        assert_eq!(fetched.down_scales, down_expected[expert].1);
    }
}
