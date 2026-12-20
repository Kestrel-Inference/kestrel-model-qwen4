// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use kestrel_model_qwen4::qwen4::{
    ExpertLayout, Qwen4LayerKind, Qwen4TextConfig, TensorSpec, default_expert_layout,
    effective_gamma, expected_core_tensors, expected_layout, expected_layout_default,
    expected_tensors, expected_tensors_with, merge_gate_up_names, ple_tensor_layout,
    q_proj_row_indices,
};

const MINI_CONFIG: &str = include_str!("fixtures/qwen4_mini_config.json");
const OFFICIAL_CONFIG: &str = include_str!("fixtures/qwen4_official_config.json");

fn mini() -> Qwen4TextConfig {
    Qwen4TextConfig::from_json_str(MINI_CONFIG).expect("parse mini config")
}

fn official() -> Qwen4TextConfig {
    Qwen4TextConfig::from_json_str(OFFICIAL_CONFIG).expect("parse official config")
}

fn find<'a>(tensors: &'a [TensorSpec], name: &str) -> &'a TensorSpec {
    tensors
        .iter()
        .find(|spec| spec.name == name)
        .unwrap_or_else(|| panic!("missing tensor {name}"))
}

fn assert_spec(tensors: &[TensorSpec], name: &str, shape: &[u64]) {
    let spec = find(tensors, name);
    assert_eq!(spec.shape, shape, "shape mismatch for {name}");
}

#[test]
fn mini_layout_matches_checkpoint_inventory() {
    let cfg = mini();
    assert_eq!(default_expert_layout(&cfg), ExpertLayout::PerExpert);
    let layout = expected_layout_default(&cfg);
    assert_eq!(layout, expected_layout(&cfg, ExpertLayout::PerExpert));
    let tensors = layout.tensors();
    assert_eq!(tensors, expected_tensors(&cfg));
    assert_eq!(tensors, expected_core_tensors(&cfg));
    assert_eq!(
        tensors,
        expected_tensors_with(&cfg, ExpertLayout::PerExpert)
    );
    assert_eq!(tensors.len(), 870);

    let unique_names: BTreeSet<&str> = tensors.iter().map(|spec| spec.name.as_str()).collect();
    assert_eq!(unique_names.len(), 870);

    assert_spec(&tensors, "model.embed_tokens.weight", &[6400, 640]);
    assert_spec(&tensors, "lm_head.weight", &[6400, 640]);
    assert_spec(
        &tensors,
        "model.hyper_connection_mixer.hc_norm.weight",
        &[2560],
    );
    assert_spec(
        &tensors,
        "model.hyper_connection_mixer.input_mix_weight_down.weight",
        &[80, 2560],
    );
    assert_spec(
        &tensors,
        "model.hyper_connection_mixer.input_mix_weight_up.weight",
        &[2560, 80],
    );
    assert!(
        tensors
            .iter()
            .all(|spec| spec.name == "lm_head.weight" || spec.name.starts_with("model."))
    );

    assert_eq!(layout.layers.len(), 12);
    let layer0 = &layout.layers[0];
    assert_eq!(layer0.kind, Qwen4LayerKind::LinearAttention);
    assert_eq!(layer0.attn_hyper_connection.len(), 4);
    assert_eq!(layer0.mlp_hyper_connection.len(), 4);
    assert_eq!(layer0.linear_attn.len(), 9);
    assert!(layer0.self_attn.is_empty());
    assert_eq!(layer0.mlp_shared.len(), 5);
    assert_eq!(layer0.mlp_experts.len(), 48);
    assert_eq!(layer0.mlp_tensors().len(), 53);
    assert!(layer0.ple.is_none());

    assert_spec(
        &tensors,
        "model.layers.0.attn_hyper_connection.hc_norm.weight",
        &[2560],
    );
    assert_spec(
        &tensors,
        "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        &[80, 2560],
    );
    assert_spec(
        &tensors,
        "model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        &[2560, 80],
    );
    assert_spec(
        &tensors,
        "model.layers.0.attn_hyper_connection.block_inject_weight.weight",
        &[4, 2560],
    );
    assert_spec(
        &tensors,
        "model.layers.0.mlp_hyper_connection.block_inject_weight.weight",
        &[4, 2560],
    );

    assert_spec(
        &tensors,
        "model.layers.0.linear_attn.in_proj_qkv.weight",
        &[1024, 640],
    );
    assert_spec(
        &tensors,
        "model.layers.0.linear_attn.in_proj_z.weight",
        &[512, 640],
    );
    assert_spec(
        &tensors,
        "model.layers.0.linear_attn.in_proj_b.weight",
        &[8, 640],
    );
    assert_spec(
        &tensors,
        "model.layers.0.linear_attn.in_proj_a.weight",
        &[8, 640],
    );
    assert_spec(
        &tensors,
        "model.layers.0.linear_attn.conv1d.weight",
        &[1024, 1, 4],
    );
    assert_spec(&tensors, "model.layers.0.linear_attn.dt_bias", &[8]);
    assert_spec(&tensors, "model.layers.0.linear_attn.A_log", &[8]);
    assert_spec(&tensors, "model.layers.0.linear_attn.norm.weight", &[64]);
    assert_spec(
        &tensors,
        "model.layers.0.linear_attn.out_proj.weight",
        &[640, 512],
    );

    assert_spec(&tensors, "model.layers.0.mlp.gate.weight", &[16, 640]);
    assert_spec(
        &tensors,
        "model.layers.0.mlp.shared_expert.gate_proj.weight",
        &[320, 640],
    );
    assert_spec(
        &tensors,
        "model.layers.0.mlp.shared_expert.up_proj.weight",
        &[320, 640],
    );
    assert_spec(
        &tensors,
        "model.layers.0.mlp.shared_expert.down_proj.weight",
        &[640, 320],
    );
    assert_spec(
        &tensors,
        "model.layers.0.mlp.shared_expert_gate.weight",
        &[1, 640],
    );
    assert_spec(
        &tensors,
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        &[320, 640],
    );
    assert_spec(
        &tensors,
        "model.layers.0.mlp.experts.0.up_proj.weight",
        &[320, 640],
    );
    assert_spec(
        &tensors,
        "model.layers.0.mlp.experts.15.down_proj.weight",
        &[640, 320],
    );

    let layer3 = &layout.layers[3];
    assert_eq!(layer3.kind, Qwen4LayerKind::IndexedAttention);
    assert!(layer3.linear_attn.is_empty());
    assert_eq!(layer3.self_attn.len(), 9);
    assert_spec(
        &tensors,
        "model.layers.3.self_attn.q_proj.weight",
        &[1280, 640],
    );
    assert_spec(
        &tensors,
        "model.layers.3.self_attn.k_proj.weight",
        &[128, 640],
    );
    assert_spec(
        &tensors,
        "model.layers.3.self_attn.v_proj.weight",
        &[128, 640],
    );
    assert_spec(
        &tensors,
        "model.layers.3.self_attn.o_proj.weight",
        &[640, 640],
    );
    assert_spec(&tensors, "model.layers.3.self_attn.q_norm.weight", &[64]);
    assert_spec(&tensors, "model.layers.3.self_attn.k_norm.weight", &[64]);
    assert_spec(
        &tensors,
        "model.layers.3.self_attn.indexer.index_qk_proj.weight",
        &[320, 640],
    );
    assert_spec(
        &tensors,
        "model.layers.3.self_attn.indexer.q_layernorm.weight",
        &[64],
    );
    assert_spec(
        &tensors,
        "model.layers.3.self_attn.indexer.k_layernorm.weight",
        &[64],
    );

    let ple = layer1_ple(&layout);
    assert_eq!(ple.layer_idx, 1);
    assert_eq!(ple.tensors().len(), 25);
    assert_spec(&tensors, "model.layers.1.ple.key_proj.weight", &[2560, 640]);
    assert_spec(
        &tensors,
        "model.layers.1.ple.value_proj.weight",
        &[640, 640],
    );
    assert_spec(&tensors, "model.layers.1.ple.norm_key.weight", &[2560]);
    assert_spec(&tensors, "model.layers.1.ple.norm_query.weight", &[2560]);
    assert_spec(&tensors, "model.layers.1.ple.norm_conv.weight", &[2560]);
    assert_spec(&tensors, "model.layers.1.ple.conv1d.weight", &[2560, 1, 4]);
    assert_spec(
        &tensors,
        "model.layers.1.ple.ple_embedding.layer_multipliers",
        &[3],
    );
    assert_spec(
        &tensors,
        "model.layers.1.ple.ple_embedding.ngram_heads_offsets",
        &[8],
    );
    assert_spec(
        &tensors,
        "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
        &[8],
    );
    assert_spec(
        &tensors,
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        &[16400, 80],
    );
    assert_spec(
        &tensors,
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_15.weight",
        &[16400, 80],
    );
    assert_eq!(ple.ngram_embedding.len(), 16);

    let packed_mini = expected_tensors_with(&cfg, ExpertLayout::Packed);
    assert_eq!(packed_mini.len(), 870 - 12 * 48 + 12 * 2);
    assert_spec(
        &packed_mini,
        "model.layers.0.mlp.experts.gate_up_proj",
        &[16, 640, 640],
    );
    assert_spec(
        &packed_mini,
        "model.layers.0.mlp.experts.down_proj",
        &[16, 640, 320],
    );
}

fn layer1_ple(
    layout: &kestrel_model_qwen4::qwen4::ModelTensorLayout,
) -> kestrel_model_qwen4::qwen4::PleTensorLayout {
    layout.layers[1]
        .ple
        .as_ref()
        .expect("layer 1 has PLE")
        .clone()
}

#[test]
fn official_layout_matches_packed_spec() {
    let cfg = official();
    assert_eq!(default_expert_layout(&cfg), ExpertLayout::Packed);
    let layout = expected_layout_default(&cfg);
    let tensors = layout.tensors();
    assert_eq!(tensors.len(), 1102);
    let unique_names: BTreeSet<&str> = tensors.iter().map(|spec| spec.name.as_str()).collect();
    assert_eq!(unique_names.len(), 1102);

    assert_spec(
        &tensors,
        "model.language_model.embed_tokens.weight",
        &[248320, 2048],
    );
    assert_spec(&tensors, "lm_head.weight", &[248320, 2048]);
    assert_spec(
        &tensors,
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        &[8192],
    );
    assert_spec(
        &tensors,
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        &[256, 8192],
    );
    assert_spec(
        &tensors,
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        &[8192, 256],
    );

    assert_spec(
        &tensors,
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        &[8192, 2048],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.0.linear_attn.in_proj_z.weight",
        &[4096, 2048],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.0.linear_attn.in_proj_b.weight",
        &[32, 2048],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.0.linear_attn.conv1d.weight",
        &[8192, 1, 4],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.0.linear_attn.dt_bias",
        &[32],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.0.linear_attn.norm.weight",
        &[128],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        &[2048, 4096],
    );

    assert_spec(
        &tensors,
        "model.language_model.layers.3.self_attn.q_proj.weight",
        &[8192, 2048],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.3.self_attn.k_proj.weight",
        &[512, 2048],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.3.self_attn.v_proj.weight",
        &[512, 2048],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.3.self_attn.o_proj.weight",
        &[2048, 4096],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.3.self_attn.q_norm.weight",
        &[256],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
        &[640, 2048],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.3.self_attn.indexer.q_layernorm.weight",
        &[128],
    );

    assert_spec(
        &tensors,
        "model.language_model.layers.0.mlp.gate.weight",
        &[256, 2048],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
        &[512, 2048],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
        &[2048, 512],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.0.mlp.shared_expert_gate.weight",
        &[1, 2048],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        &[256, 1024, 2048],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.0.mlp.experts.down_proj",
        &[256, 2048, 512],
    );
    assert!(
        tensors
            .iter()
            .all(|spec| !spec.name.contains(".mlp.experts.0."))
    );

    assert_spec(
        &tensors,
        "model.language_model.layers.1.ple.key_proj.weight",
        &[8192, 2048],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.1.ple.value_proj.weight",
        &[2048, 2048],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.1.ple.norm_key.weight",
        &[8192],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.1.ple.norm_query.weight",
        &[8192],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.1.ple.norm_conv.weight",
        &[8192],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.1.ple.conv1d.weight",
        &[8192, 1, 4],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
        &[3],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
        &[16],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
        &[16],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        &[1250028, 128],
    );
    assert_spec(
        &tensors,
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight",
        &[1250028, 128],
    );
    assert!(
        tensors
            .iter()
            .all(|spec| { !spec.name.ends_with("ple_embedding.ngram_embedding.weight") })
    );

    let per_expert = expected_tensors_with(&cfg, ExpertLayout::PerExpert);
    assert_eq!(per_expert.len(), 40 * 790 + 137 + 5);
    assert_spec(
        &per_expert,
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
        &[512, 2048],
    );
    assert_spec(
        &per_expert,
        "model.language_model.layers.0.mlp.experts.255.down_proj.weight",
        &[2048, 512],
    );
}

#[test]
fn single_shard_uses_unsharded_weight_name() {
    let mut value: serde_json::Value = serde_json::from_str(MINI_CONFIG).expect("mini JSON");
    value["split_ngram_parts"] = serde_json::json!(1);
    let cfg = Qwen4TextConfig::from_json_str(&value.to_string()).expect("single shard config");
    let layout = expected_layout_default(&cfg);
    let ple = layout.layers[1].ple.as_ref().expect("layer 1 PLE");
    assert_eq!(ple.ngram_embedding.len(), 1);
    assert_eq!(
        ple.ngram_embedding[0].name,
        "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    );
    assert_eq!(ple.ngram_embedding[0].shape, vec![262400, 80]);
    assert!(ple_tensor_layout(&cfg, 0).is_none());
    assert!(ple_tensor_layout(&cfg, 1).is_some());
    assert!(ple_tensor_layout(&cfg, 12).is_none());
}

#[test]
fn q_proj_row_indices_match_interleaved_mapping() {
    let (q, gate) = q_proj_row_indices(10, 64);
    assert_eq!(q.len(), 640);
    assert_eq!(gate.len(), 640);
    assert_eq!(&q[0..64], (0..64).collect::<Vec<u64>>().as_slice());
    assert_eq!(&gate[0..64], (64..128).collect::<Vec<u64>>().as_slice());
    assert_eq!(&q[64..128], (128..192).collect::<Vec<u64>>().as_slice());
    assert_eq!(&gate[64..128], (192..256).collect::<Vec<u64>>().as_slice());
    assert_eq!(&q[576..640], (1152..1216).collect::<Vec<u64>>().as_slice());
    assert_eq!(
        &gate[576..640],
        (1216..1280).collect::<Vec<u64>>().as_slice()
    );
    let mut union: Vec<u64> = q.iter().chain(gate.iter()).copied().collect();
    union.sort_unstable();
    assert_eq!(union, (0..1280).collect::<Vec<u64>>());

    let (q, gate) = q_proj_row_indices(16, 256);
    assert_eq!(q.len(), 4096);
    assert_eq!(gate.len(), 4096);
    assert_eq!(q[0], 0);
    assert_eq!(q[255], 255);
    assert_eq!(gate[0], 256);
    assert_eq!(gate[255], 511);
    assert_eq!(q[256], 512);
    assert_eq!(gate[256], 768);
    assert_eq!(q.last().copied(), Some(7935));
    assert_eq!(gate.last().copied(), Some(8191));
    let mut union: Vec<u64> = q.iter().chain(gate.iter()).copied().collect();
    union.sort_unstable();
    assert_eq!(union, (0..8192).collect::<Vec<u64>>());
}

#[test]
fn merge_names_and_effective_gamma_match_modeling() {
    assert_eq!(
        merge_gate_up_names(&mini(), 2, 15),
        (
            "model.layers.2.mlp.experts.15.gate_proj.weight".to_string(),
            "model.layers.2.mlp.experts.15.up_proj.weight".to_string(),
        )
    );
    assert_eq!(
        merge_gate_up_names(&official(), 3, 255),
        (
            "model.language_model.layers.3.mlp.experts.255.gate_proj.weight".to_string(),
            "model.language_model.layers.3.mlp.experts.255.up_proj.weight".to_string(),
        )
    );

    let mut gamma = [0.0_f32, -1.0, 2.5];
    effective_gamma(&mut gamma);
    assert_eq!(gamma, [1.0, 0.0, 3.5]);
}

#[test]
#[ignore = "requires local mini-qwen4-moe-160m checkpoint (KESTREL_TEST_MODEL_DIR)"]
fn real_mini_checkpoint_matches_layout() {
    let Ok(model_dir) = std::env::var("KESTREL_TEST_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipping: KESTREL_TEST_MODEL_DIR is not set");
        return;
    };
    let tensors_json_path = model_dir.join("tensors.json");
    if !tensors_json_path.exists() {
        eprintln!(
            "skipping: {} not found; set KESTREL_TEST_MODEL_DIR",
            tensors_json_path.display()
        );
        return;
    }
    let cfg = Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("mini config");
    let expected = expected_tensors(&cfg);
    let expected_map: BTreeMap<&str, &[u64]> = expected
        .iter()
        .map(|spec| (spec.name.as_str(), spec.shape.as_slice()))
        .collect();
    assert_eq!(expected_map.len(), expected.len());

    let document: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&tensors_json_path).expect("read tensors.json"),
    )
    .expect("parse tensors.json");
    let actual = document["tensors"].as_object().expect("tensors map");
    assert_eq!(actual.len(), expected.len());
    for spec in &expected {
        let entry = actual
            .get(&spec.name)
            .unwrap_or_else(|| panic!("tensors.json missing {}", spec.name));
        let shape: Vec<u64> = entry["shape"]
            .as_array()
            .expect("shape array")
            .iter()
            .map(|dim| dim.as_u64().expect("shape dimension"))
            .collect();
        assert_eq!(
            shape, spec.shape,
            "tensors.json shape mismatch {}",
            spec.name
        );
    }

    let safetensors_path = model_dir.join("model.safetensors");
    if safetensors_path.exists() {
        use std::io::Read;
        let mut file = std::fs::File::open(&safetensors_path).expect("open model.safetensors");
        let mut length_bytes = [0u8; 8];
        file.read_exact(&mut length_bytes)
            .expect("read header length");
        let header_len = u64::from_le_bytes(length_bytes);
        assert!(header_len > 0 && header_len < 64 * 1024 * 1024);
        let mut header_bytes = vec![0u8; header_len as usize];
        file.read_exact(&mut header_bytes).expect("read header");
        let header: serde_json::Value =
            serde_json::from_slice(&header_bytes).expect("parse safetensors header");
        let header_map = header.as_object().expect("header object");
        let header_tensors: BTreeMap<&str, &serde_json::Value> = header_map
            .iter()
            .filter(|(name, _)| name.as_str() != "__metadata__")
            .map(|(name, value)| (name.as_str(), value))
            .collect();
        assert_eq!(header_tensors.len(), expected.len());
        for spec in &expected {
            let entry = header_tensors
                .get(spec.name.as_str())
                .unwrap_or_else(|| panic!("model.safetensors header missing {}", spec.name));
            let shape: Vec<u64> = entry["shape"]
                .as_array()
                .expect("header shape array")
                .iter()
                .map(|dim| dim.as_u64().expect("header shape dimension"))
                .collect();
            assert_eq!(shape, spec.shape, "header shape mismatch {}", spec.name);
        }
    }
}
