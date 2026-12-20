// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_model_qwen4::{DFlash2Config, Qwen4TextConfig};
use kestrel_weights::encode_f32_values;
use serde_json::Value;

fn draft_values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let raw = ((index * 13 + seed * 7) % 17) as f32 / 17.0;
            (raw - 0.4) * 0.08
        })
        .collect()
}

pub(crate) fn write_draft_fixture(dir: &Path, target: &Qwen4TextConfig) -> DFlash2Config {
    std::fs::create_dir_all(dir).expect("create draft fixture dir");
    let target_layer_ids = if target.num_hidden_layers > 7 {
        vec![2, 5]
    } else if target.num_hidden_layers > 4 {
        vec![1, 2]
    } else {
        vec![0]
    };
    let config = DFlash2Config {
        hidden_size: target.hidden_size,
        vocab_size: target.vocab_size,
        num_hidden_layers: 1,
        num_attention_heads: target.num_attention_heads,
        num_key_value_heads: 2,
        head_dim: target.head_dim,
        intermediate_size: 128,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        sliding_window: 32,
        block_size: 8,
        target_layer_ids,
        mask_token_id: 7,
        conv_kernel_size: 2,
        conv_group_size: 16,
        selector_rank: 8,
        selector_top_k: 4,
        output_multiplier: 1.0,
    };
    let hidden = config.hidden_size;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let intermediate = config.intermediate_size;
    let rank = config.selector_rank;
    let vocab = config.vocab_size;
    let conv_width = 2 * config.conv_kernel_size * config.num_conv_groups();
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    let mut push = |name: &str, shape: &[u64], values: &[f32]| {
        let start = data.len() as u64;
        let encoded = encode_f32_values(values, KESTREL_DTYPE_F32).expect("encode draft tensor");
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
        &[hidden as u64, (config.num_taps() * hidden) as u64],
        &draft_values(hidden * config.num_taps() * hidden, 1),
    );
    push("hidden_norm.weight", &[hidden as u64], &vec![1.0; hidden]);
    push("norm.weight", &[hidden as u64], &vec![1.0; hidden]);
    push(
        "candidate_selector.hidden_projection.weight",
        &[rank as u64, hidden as u64],
        &draft_values(rank * hidden, 2),
    );
    push(
        "candidate_selector.predecessor_codebook",
        &[vocab as u64, rank as u64],
        &draft_values(vocab * rank, 3),
    );
    push(
        "candidate_selector.successor_codebook",
        &[vocab as u64, rank as u64],
        &draft_values(vocab * rank, 4),
    );
    for layer in 0..config.num_hidden_layers {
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
            &draft_values(q_dim * hidden, seed),
        );
        push(
            &format!("{prefix}.self_attn.k_proj.weight"),
            &[kv_dim as u64, hidden as u64],
            &draft_values(kv_dim * hidden, seed + 1),
        );
        push(
            &format!("{prefix}.self_attn.v_proj.weight"),
            &[kv_dim as u64, hidden as u64],
            &draft_values(kv_dim * hidden, seed + 2),
        );
        push(
            &format!("{prefix}.self_attn.o_proj.weight"),
            &[hidden as u64, q_dim as u64],
            &draft_values(hidden * q_dim, seed + 3),
        );
        push(
            &format!("{prefix}.self_attn.q_norm.weight"),
            &[config.head_dim as u64],
            &vec![1.0; config.head_dim],
        );
        push(
            &format!("{prefix}.self_attn.k_norm.weight"),
            &[config.head_dim as u64],
            &vec![1.0; config.head_dim],
        );
        push(
            &format!("{prefix}.attention_conv.kernel_projection.weight"),
            &[conv_width as u64, hidden as u64],
            &draft_values(conv_width * hidden, seed + 4),
        );
        push(
            &format!("{prefix}.attention_conv.base_kernel"),
            &[2, config.conv_kernel_size as u64, hidden as u64],
            &draft_values(2 * config.conv_kernel_size * hidden, seed + 5),
        );
        push(
            &format!("{prefix}.mlp.gate_proj.weight"),
            &[intermediate as u64, hidden as u64],
            &draft_values(intermediate * hidden, seed + 6),
        );
        push(
            &format!("{prefix}.mlp.up_proj.weight"),
            &[intermediate as u64, hidden as u64],
            &draft_values(intermediate * hidden, seed + 7),
        );
        push(
            &format!("{prefix}.mlp.down_proj.weight"),
            &[hidden as u64, intermediate as u64],
            &draft_values(hidden * intermediate, seed + 8),
        );
        push(
            &format!("{prefix}.mlp_conv.kernel_projection.weight"),
            &[conv_width as u64, hidden as u64],
            &draft_values(conv_width * hidden, seed + 9),
        );
        push(
            &format!("{prefix}.mlp_conv.base_kernel"),
            &[2, config.conv_kernel_size as u64, hidden as u64],
            &draft_values(2 * config.conv_kernel_size * hidden, seed + 10),
        );
    }
    let header_text = Value::Object(header).to_string();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header_text.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header_text.as_bytes());
    bytes.extend_from_slice(&data);
    std::fs::write(dir.join("model.safetensors"), bytes).expect("write draft safetensors");
    config
}
