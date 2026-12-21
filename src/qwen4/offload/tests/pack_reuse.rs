// SPDX-License-Identifier: Apache-2.0

use crate::qwen4::Qwen4LoadConfig;
use std::fs;
use std::path::{Path, PathBuf};

use kestrel_backend::Plugin;
use kestrel_quant::QuantFormat;
use kestrel_weights::WeightReader;

use super::super::format::{LayerFormats, MatrixFormat};
use super::super::pack::{
    PACK_FILE_NAME, PACK_HEADER_BYTES, PACK_LAYOUT_VERSION, PACK_TEMP_FILE_NAME, PACK_VERSION,
    PackHeader, PackIdentity,
};
use super::super::store::{HostExpertStore, OffloadedExpert, quantize_for_format};
use super::{
    TempDir, format_code, max_abs_diff, qwen4_mini_model_dir, qwen4_ref_plugin_path, run_prefill,
    sample_values,
};
use crate::ModelError;
use crate::qwen4::{
    Qwen4LoadOptions, Qwen4Model, Qwen4OffloadConfig, Qwen4TextConfig, Qwen4WeightQuant,
};

fn test_identity(
    format: QuantFormat,
    num_layers: u32,
    num_experts: u32,
    hidden: u64,
    intermediate: u64,
    fingerprint: [u8; 16],
) -> PackIdentity {
    let canonical = MatrixFormat::Canonical(format);
    PackIdentity {
        canonical_format: format,
        layout_version: PACK_LAYOUT_VERSION,
        num_layers,
        num_experts,
        hidden,
        intermediate,
        layer_formats: vec![
            LayerFormats {
                gate_up: canonical,
                down: canonical,
            };
            usize::try_from(num_layers).expect("layer count")
        ],
        source_fingerprint: fingerprint,
    }
}

fn append_planned(
    identity: &PackIdentity,
    store: &mut HostExpertStore,
) -> Result<Vec<Vec<OffloadedExpert>>, ModelError> {
    let plan = identity.plan()?;
    let two_intermediate = identity.intermediate * 2;
    let mut layers = Vec::new();
    for layer in 0..identity.num_layers {
        let mut experts = Vec::new();
        for expert in 0..identity.num_experts {
            let gate_up_values = sample_values(two_intermediate, identity.hidden);
            let (gate_data, gate_scales) = quantize_for_format(
                &gate_up_values,
                two_intermediate,
                identity.hidden,
                identity.canonical_format,
                &format!("layer-{layer}-expert-{expert}-gate_up"),
            )?;
            let stored_format = MatrixFormat::Canonical(identity.canonical_format);
            let gate_up = store.append_matrix(
                stored_format,
                two_intermediate,
                identity.hidden,
                &gate_data,
                &gate_scales,
            )?;
            assert_eq!(
                gate_up, plan.layers[layer as usize][expert as usize].gate_up,
                "fresh append descriptors must match the deterministic layout plan"
            );
            let down_values = sample_values(identity.hidden, identity.intermediate);
            let (down_data, down_scales) = quantize_for_format(
                &down_values,
                identity.hidden,
                identity.intermediate,
                identity.canonical_format,
                &format!("layer-{layer}-expert-{expert}-down"),
            )?;
            let down = store.append_matrix(
                stored_format,
                identity.hidden,
                identity.intermediate,
                &down_data,
                &down_scales,
            )?;
            assert_eq!(
                down, plan.layers[layer as usize][expert as usize].down,
                "fresh append descriptors must match the deterministic layout plan"
            );
            experts.push(OffloadedExpert { gate_up, down });
        }
        layers.push(experts);
    }
    assert_eq!(layers, plan.layers);
    assert_eq!(store.len_bytes(), plan.total_bytes);
    Ok(layers)
}

fn build_into_existing(identity: &PackIdentity, dir: &Path) -> HostExpertStore {
    let mut store = HostExpertStore::open_for_identity(identity, Some(dir)).expect("open store");
    assert!(!store.reused(), "unexpected pack reuse");
    append_planned(identity, &mut store).expect("append planned experts");
    store.seal().expect("seal pack");
    store
}

fn assert_pack_header_matches(path: &Path, identity: &PackIdentity, total_bytes: u64) {
    let bytes = fs::read(path).expect("read sealed pack");
    assert_eq!(bytes.len() as u64, total_bytes);
    let header = PackHeader::decode(&bytes[..PACK_HEADER_BYTES as usize]).expect("decode header");
    assert_eq!(header.identity, *identity);
    assert_eq!(header.expected_total_bytes, total_bytes);
}

#[test]
fn fresh_pack_descriptors_match_plan_and_reuse_skips_rebuild() {
    for format in [QuantFormat::W4Group32, QuantFormat::W8PerChannel] {
        let identity = test_identity(format, 2, 2, 64, 32, [9_u8; 16]);
        let plan = identity.plan().expect("plan");
        assert!(plan.total_bytes > PACK_HEADER_BYTES);

        let temp = TempDir::new(&format!("reuse-{}", format_code(format)));
        let final_path = temp.path.join(PACK_FILE_NAME);
        fs::write(&final_path, b"old-unrelated-pack").expect("write existing destination");
        assert!(final_path.exists());

        let mut store = HostExpertStore::open_for_identity(&identity, Some(&temp.path))
            .expect("open fresh store");
        assert!(!store.reused());
        assert_eq!(store.path(), Some(final_path.as_path()));
        assert!(store.is_file_backed());
        assert_eq!(
            fs::read(&final_path).expect("destination unchanged before seal"),
            b"old-unrelated-pack".to_vec()
        );
        let temp_path = temp.path.join(PACK_TEMP_FILE_NAME);
        assert!(temp_path.is_file(), "fresh build must write into temp pack");

        let descriptors = append_planned(&identity, &mut store).expect("append planned");
        assert_eq!(descriptors, plan.layers);
        let fresh_bytes = store
            .fetch_expert(&descriptors[0][0])
            .expect("fetch fresh expert");
        store.seal().expect("seal replaces existing destination");
        assert!(!temp_path.exists(), "seal must remove temp pack");
        assert_eq!(store.len_bytes(), plan.total_bytes);
        assert_pack_header_matches(&final_path, &identity, plan.total_bytes);
        assert_eq!(
            fs::metadata(&final_path).expect("pack metadata").len(),
            plan.total_bytes
        );

        let mut reused = HostExpertStore::open_for_identity(&identity, Some(&temp.path))
            .expect("open reused store");
        assert!(reused.reused(), "matching pack must be reused");
        assert_eq!(reused.len_bytes(), plan.total_bytes);
        assert_eq!(reused.path(), Some(final_path.as_path()));
        assert!(!temp_path.exists());
        let reused_bytes = reused
            .fetch_expert(&plan.layers[0][0])
            .expect("fetch reused expert");
        assert_eq!(reused_bytes, fresh_bytes);

        // A reused store is read-only for loading purposes.
        let gate_up_values = sample_values(identity.intermediate * 2, identity.hidden);
        let (data, scales) = quantize_for_format(
            &gate_up_values,
            identity.intermediate * 2,
            identity.hidden,
            format,
            "rejected",
        )
        .expect("quantize");
        assert!(matches!(
            reused.append_matrix(
                MatrixFormat::Canonical(format),
                identity.intermediate * 2,
                identity.hidden,
                &data,
                &scales
            ),
            Err(ModelError::Weights(_))
        ));
    }
}

#[test]
fn reuse_rebuilds_on_mismatched_fingerprint_geometry_truncation_corruption_and_mismatched_versions()
{
    let format = QuantFormat::W4Group32;
    let identity = test_identity(format, 2, 2, 64, 32, [1_u8; 16]);

    // Mismatched source fingerprint: same geometry, different weights.
    {
        let temp = TempDir::new("reuse-fp");
        let dir = &temp.path;
        let first = build_into_existing(&identity, dir);
        assert!(!first.reused());
        let first_plan = identity.plan().expect("plan");
        assert_pack_header_matches(&dir.join(PACK_FILE_NAME), &identity, first_plan.total_bytes);
        drop(first);

        let other = test_identity(format, 2, 2, 64, 32, [2_u8; 16]);
        let rebuilt = build_into_existing(&other, dir);
        assert!(!rebuilt.reused());
        let other_plan = other.plan().expect("other plan");
        assert_eq!(other_plan.total_bytes, first_plan.total_bytes);
        assert_pack_header_matches(&dir.join(PACK_FILE_NAME), &other, other_plan.total_bytes);
        // Descriptors only depend on geometry/layout, so offsets stay identical.
        assert_eq!(other_plan.layers, first_plan.layers);
    }

    // Mismatched geometry: total pack length changes.
    {
        let temp = TempDir::new("reuse-geometry");
        let dir = &temp.path;
        let _ = build_into_existing(&identity, dir);
        let larger = test_identity(format, 2, 2, 128, 32, [1_u8; 16]);
        let rebuilt = build_into_existing(&larger, dir);
        assert!(!rebuilt.reused());
        let plan = larger.plan().expect("larger plan");
        assert_pack_header_matches(&dir.join(PACK_FILE_NAME), &larger, plan.total_bytes);
    }

    // Truncated pack.
    {
        let temp = TempDir::new("reuse-truncated");
        let dir = &temp.path;
        let _ = build_into_existing(&identity, dir);
        let path = dir.join(PACK_FILE_NAME);
        let len = fs::metadata(&path).expect("metadata").len();
        let file = fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("open for truncate");
        file.set_len(len - 1).expect("truncate pack");
        drop(file);
        let rebuilt = build_into_existing(&identity, dir);
        assert!(!rebuilt.reused(), "truncated pack must rebuild");
        let plan = identity.plan().expect("plan");
        assert_pack_header_matches(&path, &identity, plan.total_bytes);
    }

    // Corrupt header (non-zero padding).
    {
        let temp = TempDir::new("reuse-corrupt");
        let dir = &temp.path;
        let _ = build_into_existing(&identity, dir);
        let path = dir.join(PACK_FILE_NAME);
        let mut bytes = fs::read(&path).expect("read pack");
        bytes[100] = 7;
        fs::write(&path, &bytes).expect("write corrupt pack");
        let rebuilt = build_into_existing(&identity, dir);
        assert!(!rebuilt.reused(), "corrupt header must rebuild");
        let plan = identity.plan().expect("plan");
        assert_pack_header_matches(&path, &identity, plan.total_bytes);
    }

    // Non-current pack header with matching magic/format code.
    {
        let temp = TempDir::new("reuse-mismatched-version");
        let dir = &temp.path;
        let _ = build_into_existing(&identity, dir);
        let path = dir.join(PACK_FILE_NAME);
        let mut bytes = fs::read(&path).expect("read pack");
        bytes[8..12].copy_from_slice(&2_u32.to_le_bytes());
        fs::write(&path, &bytes).expect("write mismatched-version pack");
        let rebuilt = build_into_existing(&identity, dir);
        assert!(!rebuilt.reused(), "mismatched-version pack must rebuild");
        let plan = identity.plan().expect("plan");
        assert_pack_header_matches(&path, &identity, plan.total_bytes);
    }

    // Non-current pack header with matching magic/format code.
    {
        let temp = TempDir::new("reuse-mismatched-layout");
        let dir = &temp.path;
        let _ = build_into_existing(&identity, dir);
        let path = dir.join(PACK_FILE_NAME);
        let mut bytes = fs::read(&path).expect("read pack");
        bytes[8..12].copy_from_slice(&2_u32.to_le_bytes());
        fs::write(&path, &bytes).expect("write mismatched-version pack");
        let rebuilt = build_into_existing(&identity, dir);
        assert!(!rebuilt.reused(), "mismatched-version pack must rebuild");
        let plan = identity.plan().expect("plan");
        assert_pack_header_matches(&path, &identity, plan.total_bytes);
    }

    // Corrupted magic.
    {
        let temp = TempDir::new("reuse-magic");
        let dir = &temp.path;
        let _ = build_into_existing(&identity, dir);
        let path = dir.join(PACK_FILE_NAME);
        let mut bytes = fs::read(&path).expect("read pack");
        bytes[0] = b'X';
        fs::write(&path, &bytes).expect("write bad magic pack");
        let rebuilt = build_into_existing(&identity, dir);
        assert!(!rebuilt.reused(), "corrupt magic must rebuild");
        let plan = identity.plan().expect("plan");
        assert_pack_header_matches(&path, &identity, plan.total_bytes);
    }
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and mini-qwen4-moe-160m model/checkpoint"]
fn qwen4_mini_offload_pack_reuse_matches_first_load_and_skips_rewrite() {
    const MAX_CONTEXT: usize = 128;
    const BLOCK_SIZE: usize = 16;
    const NUM_KV_BLOCKS: usize = 32;
    const PROMPT: [u32; 4] = [1, 100, 200, 300];

    let plugin_path = qwen4_ref_plugin_path();
    assert!(
        plugin_path.is_file(),
        "built kestrel-backend-cpu cdylib not found at {}",
        plugin_path.display()
    );
    let model_dir = qwen4_mini_model_dir();
    let reader = WeightReader::open(&model_dir.join("model.safetensors")).expect("reader");
    let config = Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("config");
    let plugin = Plugin::load(&plugin_path).expect("load ref plugin");
    let ctx = plugin.open_context(0).expect("context");
    let stream = ctx.create_stream().expect("stream");
    let options = Qwen4LoadOptions {
        dense: Qwen4WeightQuant::W8PerChannel,
        experts: Qwen4WeightQuant::W4Group32,
    };
    let temp = TempDir::new("reuse-e2e");
    let offload = Qwen4OffloadConfig {
        vram_cache_bytes: 0,
        store_dir: Some(temp.path.clone()),
    };
    let pack_path: PathBuf = temp.path.join(PACK_FILE_NAME);

    let mut first = Qwen4Model::load(
        &ctx,
        &stream,
        config.clone(),
        &reader,
        Qwen4LoadConfig {
            compute_dtype: kestrel_backend_abi::KESTREL_DTYPE_F32,
            max_context: MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: NUM_KV_BLOCKS,
            active_state_slots: 1,
            prefix_state_slots: 0,
            options,
            offload: Some(offload.clone()),
            kv_tier: None,
        },
    )
    .expect("load first offload model");
    assert!(!first.expert_store_reused());
    let first_logits = run_prefill(&ctx, &stream, &mut first, &PROMPT);
    drop(first);

    let metadata_first = fs::metadata(&pack_path).expect("pack metadata");
    let len_first = metadata_first.len();
    let modified_first = metadata_first.modified().expect("pack modified time");
    let mut header_first = vec![0_u8; PACK_HEADER_BYTES as usize];
    {
        use std::io::Read;
        let mut file = fs::File::open(&pack_path).expect("open pack");
        file.read_exact(&mut header_first)
            .expect("read pack header");
    }
    assert_eq!(&header_first[..8], b"KSTRPLK1");
    assert_eq!(
        u32::from_le_bytes(header_first[8..12].try_into().expect("version")),
        PACK_VERSION
    );
    assert_eq!(
        u32::from_le_bytes(header_first[12..16].try_into().expect("layout version")),
        PACK_LAYOUT_VERSION
    );
    assert!(
        header_first[44..60].iter().any(|&byte| byte != 0),
        "source fingerprint must be persisted in the header"
    );

    let mut second = Qwen4Model::load(
        &ctx,
        &stream,
        config,
        &reader,
        Qwen4LoadConfig {
            compute_dtype: kestrel_backend_abi::KESTREL_DTYPE_F32,
            max_context: MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: NUM_KV_BLOCKS,
            active_state_slots: 1,
            prefix_state_slots: 0,
            options,
            offload: Some(offload),
            kv_tier: None,
        },
    )
    .expect("load reused offload model");
    assert!(
        second.expert_store_reused(),
        "second load must reuse the sealed pack"
    );
    let second_logits = run_prefill(&ctx, &stream, &mut second, &PROMPT);
    let diff = max_abs_diff(&second_logits, &first_logits);
    assert_eq!(
        diff, 0.0,
        "reused pack logits must exactly match fresh build"
    );
    drop(second);

    let metadata_second = fs::metadata(&pack_path).expect("pack metadata after reuse");
    assert_eq!(metadata_second.len(), len_first);
    assert_eq!(
        metadata_second.modified().expect("modified after reuse"),
        modified_first,
        "reused pack must not be rewritten"
    );
    let mut header_second = vec![0_u8; PACK_HEADER_BYTES as usize];
    {
        use std::io::Read;
        let mut file = fs::File::open(&pack_path).expect("open pack");
        file.read_exact(&mut header_second)
            .expect("read pack header");
    }
    assert_eq!(header_second, header_first);
}
