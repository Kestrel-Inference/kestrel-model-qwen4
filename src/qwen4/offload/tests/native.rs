// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::Path;

use kestrel_quant::{NativeQuantFormat, QuantFormat};
use kestrel_weights::{GgufQuantType, WeightReader};

use super::super::OffloadLoad;
use super::super::format::MatrixFormat;
use super::super::load_experts::load_offloaded_gguf_experts;
use super::super::pack::{PACK_FILE_NAME, PackIdentity};
use super::super::store::quantize_for_format;
use super::TempDir;
use crate::qwen4::{Qwen4LayerKind, Qwen4TextConfig};

const MINI_CONFIG: &str = include_str!("../../../../tests/fixtures/qwen4_mini_config.json");
const ALIGNMENT: u64 = 32;
const GGML_TYPE_Q4_K: u32 = 12;
const GGML_TYPE_Q6_K: u32 = 14;

fn synthetic_config(
    num_layers: usize,
    hidden: usize,
    intermediate: usize,
    experts: usize,
) -> Qwen4TextConfig {
    let mut config = Qwen4TextConfig::from_json_str(MINI_CONFIG).expect("parse mini config");
    config.hidden_size = hidden;
    config.moe_intermediate_size = intermediate;
    config.shared_expert_intermediate_size = intermediate;
    config.num_hidden_layers = num_layers;
    config.num_experts = experts;
    config.num_experts_per_tok = 1;
    config.layer_types = vec![Qwen4LayerKind::LinearAttention; num_layers];
    config.ple_layer_ids.clear();
    config
}

fn q4_k_blocks(blocks: usize, seed: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks * GgufQuantType::Q4_K.block_bytes());
    for block in 0..blocks {
        let mut raw = [0u8; 144];
        raw[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        raw[2..4].fill(0);
        raw[4..16].copy_from_slice(&[1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]);
        for (index, slot) in raw[16..].iter_mut().enumerate() {
            *slot = (block.wrapping_mul(17) + index.wrapping_mul(31) + usize::from(seed)) as u8;
        }
        out.extend_from_slice(&raw);
    }
    out
}

fn q6_k_blocks(blocks: usize, seed: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks * GgufQuantType::Q6_K.block_bytes());
    for block in 0..blocks {
        let mut raw = [0u8; 210];
        for (index, slot) in raw[..192].iter_mut().enumerate() {
            *slot = (block.wrapping_mul(29) + index.wrapping_mul(13) + usize::from(seed)) as u8;
        }
        raw[192..208].fill(1);
        raw[208..210].copy_from_slice(&0x3800_u16.to_le_bytes());
        out.extend_from_slice(&raw);
    }
    out
}

fn decode_blocks(quant: GgufQuantType, raw: &[u8]) -> Vec<f32> {
    assert!(raw.len().is_multiple_of(quant.block_bytes()));
    let mut decoded_block = vec![0.0f32; quant.block_elements()];
    let mut values = Vec::with_capacity(raw.len() / quant.block_bytes() * quant.block_elements());
    for block in raw.chunks_exact(quant.block_bytes()) {
        quant
            .decode_block(block, &mut decoded_block)
            .expect("decode synthetic block");
        values.extend_from_slice(&decoded_block);
    }
    values
}

fn push_string(out: &mut Vec<u8>, text: &str) {
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
}

struct NativeTensor<'a> {
    name: &'a str,
    shape: [u64; 3],
    ggml_type: u32,
    data: &'a [u8],
}

fn write_native_gguf(path: &Path, tensors: &[NativeTensor<'_>]) {
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut next_offset = 0u64;
    for tensor in tensors {
        let aligned = (next_offset + ALIGNMENT - 1) & !(ALIGNMENT - 1);
        offsets.push(aligned);
        next_offset = aligned + tensor.data.len() as u64;
    }
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&0u64.to_le_bytes());
    for (tensor, &offset) in tensors.iter().zip(&offsets) {
        push_string(&mut header, tensor.name);
        header.extend_from_slice(&3u32.to_le_bytes());
        for dim in [tensor.shape[2], tensor.shape[1], tensor.shape[0]] {
            header.extend_from_slice(&dim.to_le_bytes());
        }
        header.extend_from_slice(&tensor.ggml_type.to_le_bytes());
        header.extend_from_slice(&offset.to_le_bytes());
    }
    let data_start = (header.len() as u64 + ALIGNMENT - 1) & !(ALIGNMENT - 1);
    let mut file = header;
    file.resize(data_start as usize, 0);
    for (tensor, &offset) in tensors.iter().zip(&offsets) {
        let absolute = data_start as usize + offset as usize;
        if file.len() < absolute {
            file.resize(absolute, 0);
        }
        file.extend_from_slice(tensor.data);
    }
    fs::write(path, file).expect("write synthetic GGUF");
}

fn native_q4k_slice_len(bytes_per_expert: usize, expert: usize) -> std::ops::Range<usize> {
    let start = expert * bytes_per_expert;
    start..start + bytes_per_expert
}

#[test]
fn native_merged_pack_matches_source_blocks_and_reuses_without_rewrite() {
    let hidden = 256_usize;
    let intermediate = 256_usize;
    let experts = 2_usize;
    let config = synthetic_config(1, hidden, intermediate, experts);
    let gate_up_per_expert = (2 * intermediate * hidden / 256) * GgufQuantType::Q4_K.block_bytes();
    let down_per_expert = (hidden * intermediate / 256) * GgufQuantType::Q6_K.block_bytes();
    let gate_up_source = q4_k_blocks(experts * (2 * intermediate * hidden / 256), 3);
    let down_source = q6_k_blocks(experts * (hidden * intermediate / 256), 9);

    let temp = TempDir::new("native-merged");
    let model_path = temp.path.join("model.gguf");
    write_native_gguf(
        &model_path,
        &[
            NativeTensor {
                name: "blk.0.ffn_gate_up_exps.weight",
                shape: [experts as u64, 2 * intermediate as u64, hidden as u64],
                ggml_type: GGML_TYPE_Q4_K,
                data: &gate_up_source,
            },
            NativeTensor {
                name: "blk.0.ffn_down_exps.weight",
                shape: [experts as u64, hidden as u64, intermediate as u64],
                ggml_type: GGML_TYPE_Q6_K,
                data: &down_source,
            },
        ],
    );
    let reader = WeightReader::open(&model_path).expect("open gguf");
    let store_dir = temp.path.join("store");
    let target = OffloadLoad::open(
        QuantFormat::W8PerChannel,
        &config,
        &reader,
        Some(store_dir.as_path()),
    )
    .expect("open offload target");
    assert!(!target.reused());
    let descriptors = load_offloaded_gguf_experts(
        &reader,
        "blk.0",
        &target,
        0,
        experts,
        experts as u64,
        intermediate as u64,
        hidden as u64,
    )
    .expect("load native gguf experts");
    assert_eq!(descriptors.len(), experts);
    for descriptor in &descriptors {
        assert_eq!(
            descriptor.gate_up.format,
            MatrixFormat::Native(NativeQuantFormat::Gguf(GgufQuantType::Q4_K))
        );
        assert_eq!(
            descriptor.down.format,
            MatrixFormat::Native(NativeQuantFormat::Gguf(GgufQuantType::Q6_K))
        );
        assert_eq!(descriptor.gate_up.scales.len, 0);
        assert_eq!(descriptor.down.scales.len, 0);
        assert_eq!(descriptor.gate_up.data.len as usize, gate_up_per_expert);
        assert_eq!(descriptor.down.data.len as usize, down_per_expert);
        assert_eq!(descriptor.gate_up.data.offset % 4096, 0);
        assert_eq!(descriptor.down.data.offset % 4096, 0);
        assert_eq!(
            descriptor.gate_up.scales.offset,
            descriptor.gate_up.data.offset + descriptor.gate_up.data.len
        );
    }
    let target_identity =
        PackIdentity::for_model(QuantFormat::W8PerChannel, &config, &reader).expect("identity");
    let plan = target_identity.plan().expect("plan");
    for (expert, descriptor) in descriptors.iter().enumerate() {
        assert_eq!(descriptor.gate_up, plan.layers[0][expert].gate_up);
        assert_eq!(descriptor.down, plan.layers[0][expert].down);
    }
    let store = target.into_store().expect("seal store");
    let pack_path = store_dir.join(PACK_FILE_NAME);
    let pack_bytes = fs::read(&pack_path).expect("read pack");
    assert_eq!(pack_bytes.len() as u64, plan.total_bytes);
    for (expert, descriptor) in descriptors.iter().enumerate() {
        let fetched = store.fetch_expert(descriptor).expect("fetch native expert");
        let gate_up_slice = &gate_up_source[native_q4k_slice_len(gate_up_per_expert, expert)];
        let down_slice = &down_source[native_q4k_slice_len(down_per_expert, expert)];
        assert_eq!(fetched.gate_up_data, gate_up_slice);
        assert_eq!(fetched.down_data, down_slice);
        assert!(fetched.gate_up_scales.is_empty());
        assert!(fetched.down_scales.is_empty());
        let gate_data = descriptor.gate_up.data;
        assert_eq!(
            &pack_bytes[gate_data.offset as usize..(gate_data.offset + gate_data.len) as usize],
            gate_up_slice
        );
        let down_data = descriptor.down.data;
        assert_eq!(
            &pack_bytes[down_data.offset as usize..(down_data.offset + down_data.len) as usize],
            down_slice
        );
    }
    let modified_first = fs::metadata(&pack_path)
        .expect("pack metadata")
        .modified()
        .expect("pack mtime");

    let reused_target = OffloadLoad::open(
        QuantFormat::W8PerChannel,
        &config,
        &reader,
        Some(store_dir.as_path()),
    )
    .expect("reopen target");
    assert!(reused_target.reused());
    let reused_descriptors = load_offloaded_gguf_experts(
        &reader,
        "blk.0",
        &reused_target,
        0,
        experts,
        experts as u64,
        intermediate as u64,
        hidden as u64,
    )
    .expect("reused descriptors");
    assert_eq!(reused_descriptors, descriptors);
    let _reused_store = reused_target.into_store().expect("seal reused store");
    assert_eq!(fs::read(&pack_path).expect("read reused pack"), pack_bytes);
    assert_eq!(
        fs::metadata(&pack_path)
            .expect("pack metadata")
            .modified()
            .expect("pack mtime after reuse"),
        modified_first,
        "reused native pack must not be rewritten"
    );
}

#[test]
fn native_separate_gate_up_same_kind_concatenates_raw_blocks_in_memory() {
    let hidden = 256_usize;
    let intermediate = 256_usize;
    let experts = 2_usize;
    let config = synthetic_config(1, hidden, intermediate, experts);
    let per_expert_blocks = intermediate * hidden / 256;
    let per_expert_bytes = per_expert_blocks * GgufQuantType::Q4_K.block_bytes();
    let gate_source = q4_k_blocks(experts * per_expert_blocks, 4);
    let up_source = q4_k_blocks(experts * per_expert_blocks, 5);
    let down_source = q6_k_blocks(experts * (hidden * intermediate / 256), 6);

    let temp = TempDir::new("native-separate");
    let model_path = temp.path.join("model.gguf");
    write_native_gguf(
        &model_path,
        &[
            NativeTensor {
                name: "blk.0.ffn_gate_exps.weight",
                shape: [experts as u64, intermediate as u64, hidden as u64],
                ggml_type: GGML_TYPE_Q4_K,
                data: &gate_source,
            },
            NativeTensor {
                name: "blk.0.ffn_up_exps.weight",
                shape: [experts as u64, intermediate as u64, hidden as u64],
                ggml_type: GGML_TYPE_Q4_K,
                data: &up_source,
            },
            NativeTensor {
                name: "blk.0.ffn_down_exps.weight",
                shape: [experts as u64, hidden as u64, intermediate as u64],
                ggml_type: GGML_TYPE_Q6_K,
                data: &down_source,
            },
        ],
    );
    let reader = WeightReader::open(&model_path).expect("open gguf");
    let target = OffloadLoad::open(QuantFormat::W4Group32, &config, &reader, None)
        .expect("open memory target");
    let descriptors = load_offloaded_gguf_experts(
        &reader,
        "blk.0",
        &target,
        0,
        experts,
        experts as u64,
        intermediate as u64,
        hidden as u64,
    )
    .expect("load separate native experts");
    let store = target.into_store().expect("memory store");
    for (expert, descriptor) in descriptors.iter().enumerate() {
        assert_eq!(
            descriptor.gate_up.format,
            MatrixFormat::Native(NativeQuantFormat::Gguf(GgufQuantType::Q4_K))
        );
        let fetched = store.fetch_expert(descriptor).expect("fetch expert");
        let gate_slice = &gate_source[native_q4k_slice_len(per_expert_bytes, expert)];
        let up_slice = &up_source[native_q4k_slice_len(per_expert_bytes, expert)];
        let mut expected = gate_slice.to_vec();
        expected.extend_from_slice(up_slice);
        assert_eq!(fetched.gate_up_data, expected);
        assert!(fetched.gate_up_scales.is_empty());
        let down_slice =
            &down_source[native_q4k_slice_len(hidden * intermediate / 256 * 210, expert)];
        assert_eq!(fetched.down_data, down_slice);
    }
}

#[test]
fn native_separate_gate_up_quant_mismatch_falls_back_to_canonical() {
    let hidden = 256_usize;
    let intermediate = 256_usize;
    let experts = 1_usize;
    let config = synthetic_config(1, hidden, intermediate, experts);
    let per_expert_blocks = intermediate * hidden / 256;
    let gate_source = q4_k_blocks(experts * per_expert_blocks, 1);
    let up_source = q6_k_blocks(experts * per_expert_blocks, 2);
    let down_source = q6_k_blocks(experts * per_expert_blocks, 3);
    let temp = TempDir::new("native-gate-up-mixed");
    let model_path = temp.path.join("model.gguf");
    write_native_gguf(
        &model_path,
        &[
            NativeTensor {
                name: "blk.0.ffn_gate_exps.weight",
                shape: [experts as u64, intermediate as u64, hidden as u64],
                ggml_type: GGML_TYPE_Q4_K,
                data: &gate_source,
            },
            NativeTensor {
                name: "blk.0.ffn_up_exps.weight",
                shape: [experts as u64, intermediate as u64, hidden as u64],
                ggml_type: GGML_TYPE_Q6_K,
                data: &up_source,
            },
            NativeTensor {
                name: "blk.0.ffn_down_exps.weight",
                shape: [experts as u64, hidden as u64, intermediate as u64],
                ggml_type: GGML_TYPE_Q6_K,
                data: &down_source,
            },
        ],
    );
    let reader = WeightReader::open(&model_path).expect("open gguf");
    let target =
        OffloadLoad::open(QuantFormat::W4Group32, &config, &reader, None).expect("open target");
    let descriptors = load_offloaded_gguf_experts(
        &reader,
        "blk.0",
        &target,
        0,
        experts,
        experts as u64,
        intermediate as u64,
        hidden as u64,
    )
    .expect("load mixed gate/up experts");
    let descriptor = &descriptors[0];
    assert_eq!(
        descriptor.gate_up.format,
        MatrixFormat::Canonical(QuantFormat::W4Group32)
    );
    assert_eq!(
        descriptor.down.format,
        MatrixFormat::Native(NativeQuantFormat::Gguf(GgufQuantType::Q6_K))
    );
    let store = target.into_store().expect("memory store");
    let fetched = store.fetch_expert(descriptor).expect("fetch mixed expert");
    let mut expected_values = decode_blocks(GgufQuantType::Q4_K, &gate_source);
    expected_values.extend(decode_blocks(GgufQuantType::Q6_K, &up_source));
    assert_eq!(
        expected_values.len(),
        2 * intermediate * hidden,
        "decoded gate+up element count"
    );
    let (expected_data, expected_scales) = quantize_for_format(
        &expected_values,
        2 * intermediate as u64,
        hidden as u64,
        QuantFormat::W4Group32,
        "expected-gate-up",
    )
    .expect("quantize expected gate_up");
    assert_eq!(fetched.gate_up_data, expected_data);
    assert_eq!(fetched.gate_up_scales, expected_scales);
    assert_eq!(fetched.down_data, down_source);
    assert!(fetched.down_scales.is_empty());
}

#[test]
fn native_identity_rejects_unknown_or_mismatched_pack_layout() {
    let hidden = 256_usize;
    let intermediate = 256_usize;
    let config = synthetic_config(1, hidden, intermediate, 1);
    let source = q4_k_blocks(2 * intermediate * hidden / 256, 8);
    let down = q6_k_blocks(hidden * intermediate / 256, 9);
    let temp = TempDir::new("native-identity");
    let model_path = temp.path.join("model.gguf");
    write_native_gguf(
        &model_path,
        &[
            NativeTensor {
                name: "blk.0.ffn_gate_up_exps.weight",
                shape: [1, 2 * intermediate as u64, hidden as u64],
                ggml_type: GGML_TYPE_Q4_K,
                data: &source,
            },
            NativeTensor {
                name: "blk.0.ffn_down_exps.weight",
                shape: [1, hidden as u64, intermediate as u64],
                ggml_type: GGML_TYPE_Q6_K,
                data: &down,
            },
        ],
    );
    let reader = WeightReader::open(&model_path).expect("open gguf");
    let identity =
        PackIdentity::for_model(QuantFormat::W4Group32, &config, &reader).expect("identity");
    assert_eq!(identity.layer_formats.len(), 1);
    assert_eq!(
        identity.layer_formats[0].gate_up,
        MatrixFormat::Native(NativeQuantFormat::Gguf(GgufQuantType::Q4_K))
    );
    assert_eq!(
        identity.layer_formats[0].down,
        MatrixFormat::Native(NativeQuantFormat::Gguf(GgufQuantType::Q6_K))
    );
    let mut other = identity.clone();
    other.layer_formats[0].down =
        MatrixFormat::Native(NativeQuantFormat::Gguf(GgufQuantType::Q4_K));
    let plan = identity.plan().expect("plan");
    let other_plan = other.plan().expect("other plan");
    assert_ne!(plan.total_bytes, other_plan.total_bytes);
    let store_dir = temp.path.join("store");
    let target = OffloadLoad::open(
        QuantFormat::W4Group32,
        &config,
        &reader,
        Some(store_dir.as_path()),
    )
    .expect("open store");
    let _descriptors = load_offloaded_gguf_experts(
        &reader,
        "blk.0",
        &target,
        0,
        1,
        1,
        intermediate as u64,
        hidden as u64,
    )
    .expect("load");
    let _store = target.into_store().expect("seal");
    let pack_path = store_dir.join(PACK_FILE_NAME);
    let mut bytes = fs::read(&pack_path).expect("read pack");
    bytes[8..12].copy_from_slice(&2_u32.to_le_bytes());
    fs::write(&pack_path, &bytes).expect("write old version pack");
    let rebuilt = OffloadLoad::open(
        QuantFormat::W4Group32,
        &config,
        &reader,
        Some(store_dir.as_path()),
    )
    .expect("reopen old pack");
    assert!(!rebuilt.reused(), "old v2 pack must be rebuilt");
}

#[test]
fn synthetic_blocks_decode_to_finite_values() {
    let q4 = decode_blocks(GgufQuantType::Q4_K, &q4_k_blocks(2, 1));
    let q6 = decode_blocks(GgufQuantType::Q6_K, &q6_k_blocks(2, 2));
    assert!(q4.iter().all(|value| value.is_finite()));
    assert!(q6.iter().all(|value| value.is_finite()));
    assert!(q4.iter().any(|value| *value != 0.0));
    assert!(q6.iter().any(|value| *value != 0.0));
}
