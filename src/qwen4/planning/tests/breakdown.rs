// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::Path;

use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_weights::{GgufQuantType, WeightReader};

use crate::qwen4::{Qwen4LoadOptions, Qwen4TextConfig, Qwen4WeightQuant};

use super::super::weights_helpers::prepared_matrix_bytes;
use super::super::{
    estimate_qwen4_weight_breakdown, estimate_qwen4_weight_bytes, full_attention_layer_count,
};
use super::{MAX_CONTEXT, TempDir, synthetic_reader, tiny_config};

const ALL_QUANTS: [Qwen4WeightQuant; 3] = [
    Qwen4WeightQuant::Dense,
    Qwen4WeightQuant::W8PerChannel,
    Qwen4WeightQuant::W4Group32,
];

#[derive(Clone, Copy)]
enum GgufVariant {
    Merged,
    Separate,
}

fn expected_expert_bytes(config: &Qwen4TextConfig, experts: Qwen4WeightQuant) -> u64 {
    let hidden = config.hidden_size as u64;
    let intermediate = config.moe_intermediate_size as u64;
    let gate_up =
        prepared_matrix_bytes(intermediate * 2, hidden, experts, 4).expect("expert gate_up bytes");
    let down = prepared_matrix_bytes(hidden, intermediate, experts, 4).expect("expert down bytes");
    let per_expert = gate_up + down;
    per_expert * config.num_experts as u64 * config.num_hidden_layers as u64
}

fn push(specs: &mut Vec<(String, Vec<u64>)>, name: String, shape: &[u64]) {
    specs.push((name, shape.to_vec()));
}

fn push_hc(
    specs: &mut Vec<(String, Vec<u64>)>,
    prefix: &str,
    with_inject: bool,
    variant: GgufVariant,
    hc_hidden: u64,
    lowrank: u64,
    hc_count: u64,
) {
    push(specs, format!("{prefix}_norm.weight"), &[hc_hidden]);
    push(specs, format!("{prefix}_up.weight"), &[hc_hidden, lowrank]);
    if !with_inject {
        push(
            specs,
            format!("{prefix}_down.weight"),
            &[lowrank, hc_hidden],
        );
        return;
    }
    match variant {
        GgufVariant::Merged => push(
            specs,
            format!("{prefix}_down_inject.weight"),
            &[lowrank + hc_count, hc_hidden],
        ),
        GgufVariant::Separate => {
            push(
                specs,
                format!("{prefix}_down.weight"),
                &[lowrank, hc_hidden],
            );
            push(
                specs,
                format!("{prefix}_inject.weight"),
                &[hc_count, hc_hidden],
            );
        }
    }
}

fn gguf_specs(config: &Qwen4TextConfig, variant: GgufVariant) -> Vec<(String, Vec<u64>)> {
    let hidden = config.hidden_size as u64;
    let vocab = config.vocab_size as u64;
    let hc_hidden = config.hc_hidden() as u64;
    let lowrank = config.hc_lowrank as u64;
    let hc_count = config.hc_count as u64;
    let conv_dim = config.conv_dim() as u64;
    let value_dim = config.value_dim() as u64;
    let num_value_heads = config.linear_num_value_heads as u64;
    let value_head_dim = config.linear_value_head_dim as u64;
    let conv_kernel = config.linear_conv_kernel_dim as u64;
    let head_dim = config.head_dim as u64;
    let q_rows = config.q_proj_rows() as u64;
    let kv_rows = config.kv_proj_rows() as u64;
    let o_shape = config.o_proj_shape();
    let o_rows = o_shape[0] as u64;
    let o_cols = o_shape[1] as u64;
    let indexer_q_rows = config.indexer_n_heads as u64 * config.indexer_head_dim as u64;
    let indexer_k_rows = config.indexer_kv_heads as u64 * config.indexer_head_dim as u64;
    let indexer_head_dim = config.indexer_head_dim as u64;
    let num_experts = config.num_experts as u64;
    let intermediate = config.moe_intermediate_size as u64;
    let shared = config.shared_expert_intermediate_size as u64;
    let ple_embed_dim = config.ple_embed_dim as u64;
    let ple_kernel = config.ple_conv_kernel_size as u64;

    let mut specs = Vec::new();
    push(
        &mut specs,
        "token_embd.weight".to_string(),
        &[vocab, hidden],
    );
    if !config.tie_word_embeddings {
        push(&mut specs, "output.weight".to_string(), &[vocab, hidden]);
    }
    push_hc(
        &mut specs,
        "output_hc",
        false,
        variant,
        hc_hidden,
        lowrank,
        hc_count,
    );
    for layer_idx in 0..config.num_hidden_layers {
        let base = format!("blk.{layer_idx}");
        push_hc(
            &mut specs,
            &format!("{base}.hc_attn"),
            true,
            variant,
            hc_hidden,
            lowrank,
            hc_count,
        );
        push_hc(
            &mut specs,
            &format!("{base}.hc_ffn"),
            true,
            variant,
            hc_hidden,
            lowrank,
            hc_count,
        );
        match config.layer_kind(layer_idx).expect("layer kind") {
            crate::qwen4::Qwen4LayerKind::LinearAttention => {
                match variant {
                    GgufVariant::Merged => push(
                        &mut specs,
                        format!("{base}.attn_qkv_gate.weight"),
                        &[conv_dim + value_dim, hidden],
                    ),
                    GgufVariant::Separate => {
                        push(
                            &mut specs,
                            format!("{base}.attn_qkv.weight"),
                            &[conv_dim, hidden],
                        );
                        push(
                            &mut specs,
                            format!("{base}.attn_gate.weight"),
                            &[value_dim, hidden],
                        );
                    }
                }
                match variant {
                    GgufVariant::Merged => push(
                        &mut specs,
                        format!("{base}.ssm_beta_alpha.weight"),
                        &[num_value_heads * 2, hidden],
                    ),
                    GgufVariant::Separate => {
                        push(
                            &mut specs,
                            format!("{base}.ssm_beta.weight"),
                            &[num_value_heads, hidden],
                        );
                        push(
                            &mut specs,
                            format!("{base}.ssm_alpha.weight"),
                            &[num_value_heads, hidden],
                        );
                    }
                }
                push(&mut specs, format!("{base}.ssm_a"), &[num_value_heads]);
                push(
                    &mut specs,
                    format!("{base}.ssm_dt.bias"),
                    &[num_value_heads],
                );
                push(
                    &mut specs,
                    format!("{base}.ssm_conv1d.weight"),
                    &[conv_dim, conv_kernel],
                );
                push(
                    &mut specs,
                    format!("{base}.ssm_norm.weight"),
                    &[value_head_dim],
                );
                push(
                    &mut specs,
                    format!("{base}.ssm_out.weight"),
                    &[hidden, value_dim],
                );
            }
            crate::qwen4::Qwen4LayerKind::IndexedAttention => {
                push(
                    &mut specs,
                    format!("{base}.attn_q.weight"),
                    &[q_rows, hidden],
                );
                push(
                    &mut specs,
                    format!("{base}.attn_k.weight"),
                    &[kv_rows, hidden],
                );
                push(
                    &mut specs,
                    format!("{base}.attn_v.weight"),
                    &[kv_rows, hidden],
                );
                push(
                    &mut specs,
                    format!("{base}.attn_output.weight"),
                    &[o_rows, o_cols],
                );
                push(
                    &mut specs,
                    format!("{base}.attn_q_norm.weight"),
                    &[head_dim],
                );
                push(
                    &mut specs,
                    format!("{base}.attn_k_norm.weight"),
                    &[head_dim],
                );
                push(
                    &mut specs,
                    format!("{base}.indexer.q_proj.weight"),
                    &[indexer_q_rows, hidden],
                );
                push(
                    &mut specs,
                    format!("{base}.indexer.k_proj.weight"),
                    &[indexer_k_rows, hidden],
                );
                push(
                    &mut specs,
                    format!("{base}.indexer.q_norm.weight"),
                    &[indexer_head_dim],
                );
                push(
                    &mut specs,
                    format!("{base}.indexer.k_norm.weight"),
                    &[indexer_head_dim],
                );
            }
        }
        push(
            &mut specs,
            format!("{base}.ffn_gate_inp.weight"),
            &[num_experts, hidden],
        );
        push(
            &mut specs,
            format!("{base}.ffn_gate_shexp.weight"),
            &[shared, hidden],
        );
        push(
            &mut specs,
            format!("{base}.ffn_up_shexp.weight"),
            &[shared, hidden],
        );
        push(
            &mut specs,
            format!("{base}.ffn_down_shexp.weight"),
            &[hidden, shared],
        );
        push(
            &mut specs,
            format!("{base}.ffn_gate_inp_shexp.weight"),
            &[1, hidden],
        );
        push(
            &mut specs,
            format!("{base}.ffn_down_exps.weight"),
            &[num_experts, hidden, intermediate],
        );
        match variant {
            GgufVariant::Merged => push(
                &mut specs,
                format!("{base}.ffn_gate_up_exps.weight"),
                &[num_experts, intermediate * 2, hidden],
            ),
            GgufVariant::Separate => {
                push(
                    &mut specs,
                    format!("{base}.ffn_gate_exps.weight"),
                    &[num_experts, intermediate, hidden],
                );
                push(
                    &mut specs,
                    format!("{base}.ffn_up_exps.weight"),
                    &[num_experts, intermediate, hidden],
                );
            }
        }
        if config.is_ple_layer(layer_idx) {
            push(
                &mut specs,
                format!("{base}.ple_key.weight"),
                &[hc_hidden, ple_embed_dim],
            );
            push(
                &mut specs,
                format!("{base}.ple_value.weight"),
                &[hidden, ple_embed_dim],
            );
            for suffix in ["norm_key", "norm_query", "norm_conv"] {
                push(
                    &mut specs,
                    format!("{base}.ple_{suffix}.weight"),
                    &[hc_hidden],
                );
            }
            push(
                &mut specs,
                format!("{base}.ple_conv1d.weight"),
                &[hc_hidden, ple_kernel],
            );
        }
    }
    specs
}

fn write_gguf(path: &Path, specs: &[(String, Vec<u64>)]) {
    write_gguf_typed(path, specs, |_, _| None);
}

fn write_gguf_typed<F>(path: &Path, specs: &[(String, Vec<u64>)], quant_for: F)
where
    F: Fn(&str, &[u64]) -> Option<GgufQuantType>,
{
    const ALIGNMENT: u64 = 32;
    fn align_up(value: u64, alignment: u64) -> u64 {
        (value + alignment - 1) & !(alignment - 1)
    }

    let mut offsets = Vec::with_capacity(specs.len());
    let mut types = Vec::with_capacity(specs.len());
    let mut next_offset = 0u64;
    for (name, shape) in specs {
        let numel = shape.iter().product::<u64>();
        let (ggml_type, data_len) = match quant_for(name, shape) {
            Some(quant) => {
                let [rows, cols] = shape.as_slice() else {
                    panic!("quantized planning tensor {name} must be rank 2");
                };
                let block_elements = quant.block_elements() as u64;
                assert!(
                    cols.is_multiple_of(block_elements),
                    "quantized planning tensor {name} columns {cols} unaligned"
                );
                let blocks = rows * cols / block_elements;
                (quant.ggml_type(), blocks * quant.block_bytes() as u64)
            }
            None => (0u32, numel.checked_mul(4).expect("GGUF tensor byte length")),
        };
        let offset = align_up(next_offset, ALIGNMENT);
        offsets.push(offset);
        types.push(ggml_type);
        next_offset = offset + data_len;
    }

    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(specs.len() as u64).to_le_bytes());
    header.extend_from_slice(&0u64.to_le_bytes());
    for (((name, shape), &offset), &ggml_type) in specs.iter().zip(&offsets).zip(&types) {
        let name_bytes = name.as_bytes();
        header.extend_from_slice(&(name_bytes.len() as u64).to_le_bytes());
        header.extend_from_slice(name_bytes);
        header.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &dim in shape.iter().rev() {
            header.extend_from_slice(&dim.to_le_bytes());
        }
        header.extend_from_slice(&ggml_type.to_le_bytes());
        header.extend_from_slice(&offset.to_le_bytes());
    }
    let data_start = align_up(header.len() as u64, ALIGNMENT);
    let file_len = usize::try_from(data_start + next_offset).expect("GGUF fixture fits usize");
    let mut bytes = vec![0u8; file_len];
    bytes[..header.len()].copy_from_slice(&header);
    fs::write(path, bytes).expect("write synthetic GGUF");
}

fn graph_check_for_reader(reader: &WeightReader, config: &Qwen4TextConfig, label: &str) {
    for dense in ALL_QUANTS {
        for experts in ALL_QUANTS {
            let options = Qwen4LoadOptions { dense, experts };
            let breakdown = estimate_qwen4_weight_breakdown(
                config,
                reader,
                options,
                KESTREL_DTYPE_F32,
                MAX_CONTEXT,
            )
            .unwrap_or_else(|error| panic!("{label} breakdown {dense:?}/{experts:?}: {error}"));
            let total = estimate_qwen4_weight_bytes(
                config,
                reader,
                options,
                KESTREL_DTYPE_F32,
                MAX_CONTEXT,
            )
            .unwrap_or_else(|error| panic!("{label} total {dense:?}/{experts:?}: {error}"));
            assert_eq!(
                breakdown.dense_weight_bytes + breakdown.expert_weight_bytes,
                total,
                "{label} breakdown must sum to the total for {dense:?}/{experts:?}"
            );
            assert!(breakdown.dense_weight_bytes > 0, "{label} dense bytes");
            assert!(breakdown.expert_weight_bytes > 0, "{label} expert bytes");
            assert_eq!(
                breakdown.expert_weight_bytes,
                expected_expert_bytes(config, experts),
                "{label} expert bytes must contain only routed experts for {dense:?}/{experts:?}"
            );
        }
    }
}

#[test]
fn weight_breakdown_partitions_hf_and_gguf_paths_for_all_quant_options() {
    let config = tiny_config();
    let hf_temp = TempDir::new("kestrel-planning-breakdown-hf");
    let hf_reader = synthetic_reader(&config, &hf_temp);
    graph_check_for_reader(&hf_reader, &config, "hf");

    let merged_temp = TempDir::new("kestrel-planning-breakdown-gguf-merged");
    let merged_path = merged_temp.path.join("model.gguf");
    write_gguf(&merged_path, &gguf_specs(&config, GgufVariant::Merged));
    let merged_reader = WeightReader::open(&merged_path).expect("open merged GGUF");
    assert!(merged_reader.is_gguf());
    graph_check_for_reader(&merged_reader, &config, "gguf-merged");

    let separate_temp = TempDir::new("kestrel-planning-breakdown-gguf-separate");
    let separate_path = separate_temp.path.join("model.gguf");
    write_gguf(&separate_path, &gguf_specs(&config, GgufVariant::Separate));
    let separate_reader = WeightReader::open(&separate_path).expect("open separate GGUF");
    graph_check_for_reader(&separate_reader, &config, "gguf-separate");
}

#[test]
fn full_attention_layer_count_matches_official_qwen4_config() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("qwen4_official_config.json");
    let config = Qwen4TextConfig::from_file(&path).expect("official Qwen4 config");
    assert_eq!(config.num_hidden_layers, 40);
    assert_eq!(full_attention_layer_count(&config), 10);

    let tiny = tiny_config();
    assert_eq!(full_attention_layer_count(&tiny), 2);
}

#[test]
fn weight_breakdown_dense_and_expert_quant_affect_only_their_partition() {
    let config = tiny_config();
    let temp = TempDir::new("kestrel-planning-breakdown-partitions");
    let reader = synthetic_reader(&config, &temp);

    let dense_base = estimate_qwen4_weight_breakdown(
        &config,
        &reader,
        Qwen4LoadOptions {
            dense: Qwen4WeightQuant::Dense,
            experts: Qwen4WeightQuant::Dense,
        },
        KESTREL_DTYPE_F32,
        MAX_CONTEXT,
    )
    .expect("dense/dense");
    let dense_changed = estimate_qwen4_weight_breakdown(
        &config,
        &reader,
        Qwen4LoadOptions {
            dense: Qwen4WeightQuant::W8PerChannel,
            experts: Qwen4WeightQuant::Dense,
        },
        KESTREL_DTYPE_F32,
        MAX_CONTEXT,
    )
    .expect("w8/dense");
    let expert_changed = estimate_qwen4_weight_breakdown(
        &config,
        &reader,
        Qwen4LoadOptions {
            dense: Qwen4WeightQuant::Dense,
            experts: Qwen4WeightQuant::W8PerChannel,
        },
        KESTREL_DTYPE_F32,
        MAX_CONTEXT,
    )
    .expect("dense/w8");

    assert_ne!(
        dense_changed.dense_weight_bytes,
        dense_base.dense_weight_bytes
    );
    assert_eq!(
        dense_changed.expert_weight_bytes,
        dense_base.expert_weight_bytes
    );
    assert_eq!(
        expert_changed.dense_weight_bytes,
        dense_base.dense_weight_bytes
    );
    assert_ne!(
        expert_changed.expert_weight_bytes,
        dense_base.expert_weight_bytes
    );
}

fn native_dense_gguf_eligible(name: &str, shape: &[u64]) -> bool {
    let [rows, cols] = shape else {
        return false;
    };
    if *rows == 0 || *cols == 0 || !cols.is_multiple_of(32) {
        return false;
    }
    if name.contains("_exps.") {
        return false;
    }
    !name.ends_with(".ssm_out.weight") && !name.ends_with(".ffn_gate_inp_shexp.weight")
}

fn q8_0_native_bytes(shape: &[u64]) -> u64 {
    let [rows, cols] = shape else {
        panic!("native dense tensor must be rank 2");
    };
    rows * (cols / 32) * 34
}

#[test]
fn native_gguf_dense_estimate_uses_raw_blocks_and_keeps_fallbacks() {
    let config = tiny_config();
    for (variant, tag) in [
        (GgufVariant::Merged, "merged"),
        (GgufVariant::Separate, "separate"),
    ] {
        let specs = gguf_specs(&config, variant);
        let direct_temp = TempDir::new(&format!("kestrel-planning-native-direct-{tag}"));
        let direct_path = direct_temp.path.join("model.gguf");
        write_gguf(&direct_path, &specs);
        let quant_temp = TempDir::new(&format!("kestrel-planning-native-quant-{tag}"));
        let quant_path = quant_temp.path.join("model.gguf");
        write_gguf_typed(&quant_path, &specs, |name, shape| {
            native_dense_gguf_eligible(name, shape).then_some(GgufQuantType::Q8_0)
        });
        let direct_reader = WeightReader::open(&direct_path).expect("open direct gguf");
        let quant_reader = WeightReader::open(&quant_path).expect("open quant gguf");
        for dense_mode in ALL_QUANTS {
            for experts_mode in ALL_QUANTS {
                let options = Qwen4LoadOptions {
                    dense: dense_mode,
                    experts: experts_mode,
                };
                let direct = estimate_qwen4_weight_bytes(
                    &config,
                    &direct_reader,
                    options,
                    KESTREL_DTYPE_F32,
                    MAX_CONTEXT,
                )
                .expect("direct estimate");
                let quant = estimate_qwen4_weight_bytes(
                    &config,
                    &quant_reader,
                    options,
                    KESTREL_DTYPE_F32,
                    MAX_CONTEXT,
                )
                .expect("native dense estimate");
                let delta: i64 = specs
                    .iter()
                    .filter(|(name, shape)| native_dense_gguf_eligible(name, shape))
                    .map(|(name, shape)| {
                        let [rows, cols] = shape.as_slice() else {
                            panic!("native dense tensor must be rank 2");
                        };
                        let prepared_mode = if name.ends_with(".indexer.q_proj.weight")
                            || name.ends_with(".indexer.k_proj.weight")
                        {
                            Qwen4WeightQuant::Dense
                        } else {
                            dense_mode
                        };
                        let direct_bytes = prepared_matrix_bytes(*rows, *cols, prepared_mode, 4)
                            .expect("direct prepared bytes");
                        q8_0_native_bytes(shape) as i64 - direct_bytes as i64
                    })
                    .sum();
                assert_eq!(
                    quant as i64 - direct as i64,
                    delta,
                    "{tag} {dense_mode:?}/{experts_mode:?} native dense delta"
                );
                let breakdown = estimate_qwen4_weight_breakdown(
                    &config,
                    &quant_reader,
                    options,
                    KESTREL_DTYPE_F32,
                    MAX_CONTEXT,
                )
                .expect("native breakdown");
                let direct_breakdown = estimate_qwen4_weight_breakdown(
                    &config,
                    &direct_reader,
                    options,
                    KESTREL_DTYPE_F32,
                    MAX_CONTEXT,
                )
                .expect("direct breakdown");
                assert_eq!(
                    breakdown.dense_weight_bytes + breakdown.expert_weight_bytes,
                    quant
                );
                assert_eq!(
                    breakdown.expert_weight_bytes, direct_breakdown.expert_weight_bytes,
                    "{tag} expert partition must ignore dense native layout"
                );
                if dense_mode == Qwen4WeightQuant::Dense {
                    assert!(
                        breakdown.dense_weight_bytes < direct_breakdown.dense_weight_bytes,
                        "{tag} native dense must shrink dense bytes for Dense"
                    );
                }
            }
        }
    }
}
