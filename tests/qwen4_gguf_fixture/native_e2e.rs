// SPDX-License-Identifier: Apache-2.0

use std::fs;

use kestrel_backend::Plugin;
use kestrel_model_qwen4::{
    Qwen4LoadOptions, Qwen4OffloadConfig, Qwen4TextConfig, Qwen4WeightQuant,
};
use kestrel_weights::GgufQuantType;

use super::qpack::{expected_native_qpack_len, native_matrix_bytes, verify_qpack_file};
use super::{
    OFFLOAD_LOGIT_TOLERANCE, TempDir, VOCAB_SIZE, argmax_row, json_u32_list,
    load_gguf_offload_model, max_abs_diff, prefill, read_json, require_plugin_path,
    resolve_model_dir,
};
use crate::qwen4_gguf_fixture::{FixtureLayout, FixtureQuant, write_qwen4_gguf_with_quant};

const CROSS_FORMAT_LOGIT_TOLERANCE: f64 = 5e-2;

#[test]
#[ignore = "requires built backend cdylib and mini-qwen4-moe-160m checkpoint"]
fn qwen4_mini_gguf_native_expert_offload_matches_resident_and_reuses_pack() {
    let plugin_path = require_plugin_path();
    let model_dir = resolve_model_dir();
    let config =
        Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("parse mini config");
    let reference = read_json(&model_dir.join("reference.json"));
    let plugin = Plugin::load(&plugin_path).expect("load backend plugin");
    let ctx = plugin.open_context(0).expect("open backend context");
    let stream = ctx.create_stream().expect("create stream");
    let resident_options = Qwen4LoadOptions {
        dense: Qwen4WeightQuant::W8PerChannel,
        experts: Qwen4WeightQuant::Dense,
    };
    let options = Qwen4LoadOptions {
        dense: Qwen4WeightQuant::W8PerChannel,
        experts: Qwen4WeightQuant::W8PerChannel,
    };
    let raw_prompt = json_u32_list(&reference["prompts"]["raw_tokens"]["input_ids"]);
    let hidden = u64::try_from(config.hidden_size).expect("hidden_size u64");
    let intermediate =
        u64::try_from(config.moe_intermediate_size).expect("moe_intermediate_size u64");
    let canonical_slot_bytes = {
        let gate_up = 2 * intermediate * hidden + (2 * intermediate) * 2;
        let down = hidden * intermediate + hidden * 2;
        gate_up + down
    };
    let cases = [
        (
            FixtureLayout::Merged,
            FixtureQuant::Native {
                gate_up: GgufQuantType::Q8_0,
                down: GgufQuantType::Q8_0,
            },
            "native-q8",
        ),
        (
            FixtureLayout::Separate,
            FixtureQuant::Native {
                gate_up: GgufQuantType::Q8_0,
                down: GgufQuantType::Q8_0,
            },
            "native-separate-q8",
        ),
        (
            FixtureLayout::Merged,
            FixtureQuant::Native {
                gate_up: GgufQuantType::Q8_0,
                down: GgufQuantType::Q4_0,
            },
            "mixed-q8-q4",
        ),
    ];
    for (layout, quant, label) in cases {
        let temp = TempDir::new(label);
        let fixture_stats =
            write_qwen4_gguf_with_quant(&model_dir, &temp.path.join("model.gguf"), layout, quant)
                .expect("write native GGUF fixture");
        assert!(fixture_stats.tensor_count > 0);
        fs::copy(model_dir.join("config.json"), temp.path.join("config.json"))
            .expect("copy config.json");
        let mut resident = load_gguf_offload_model(
            &ctx,
            &stream,
            config.clone(),
            &temp.path,
            resident_options,
            None,
        );
        let resident_logits = prefill(&ctx, &stream, &mut resident, &raw_prompt);
        let resident_argmax = argmax_row(&resident_logits[3 * VOCAB_SIZE..4 * VOCAB_SIZE]).0;
        drop(resident);

        let mut cpu_only = load_gguf_offload_model(
            &ctx,
            &stream,
            config.clone(),
            &temp.path,
            options,
            Some(Qwen4OffloadConfig {
                vram_cache_bytes: 0,
                store_dir: None,
            }),
        );
        let cpu_logits = prefill(&ctx, &stream, &mut cpu_only, &raw_prompt);
        let cpu_diff = max_abs_diff(
            &cpu_logits,
            &resident_logits,
            &format!("{label} CPU-only logits"),
        );
        assert!(
            cpu_diff <= OFFLOAD_LOGIT_TOLERANCE,
            "{label} CPU-only diff {cpu_diff:.9e} exceeds {OFFLOAD_LOGIT_TOLERANCE}"
        );
        assert_eq!(
            argmax_row(&cpu_logits[3 * VOCAB_SIZE..4 * VOCAB_SIZE]).0,
            resident_argmax,
            "{label} CPU-only argmax"
        );
        let stats = cpu_only.expert_offload_stats().expect("CPU-only stats");
        assert_eq!(stats.max_slots, 0);
        assert_eq!(stats.uploads, 0);
        assert!(stats.cpu_fallbacks > 0, "{label}: expected CPU fallbacks");
        drop(cpu_only);

        let slot_bytes = match quant {
            FixtureQuant::Native { gate_up, down } if gate_up == down => {
                native_matrix_bytes(gate_up, 2 * intermediate, hidden)
                    + native_matrix_bytes(down, hidden, intermediate)
            }
            _ => canonical_slot_bytes,
        };
        let store_dir = temp.path.join("native-expert-store");
        let offload = || Qwen4OffloadConfig {
            vram_cache_bytes: slot_bytes * 2,
            store_dir: Some(store_dir.clone()),
        };
        let mut cached = load_gguf_offload_model(
            &ctx,
            &stream,
            config.clone(),
            &temp.path,
            options,
            Some(offload()),
        );
        assert!(cached.offload_enabled());
        let cached_logits = prefill(&ctx, &stream, &mut cached, &raw_prompt);
        let cached_diff = max_abs_diff(
            &cached_logits,
            &resident_logits,
            &format!("{label} file-cache logits"),
        );
        let native_cached = matches!(
            quant,
            FixtureQuant::Native { gate_up, down } if gate_up == down
        );
        let cached_tolerance = if native_cached {
            OFFLOAD_LOGIT_TOLERANCE
        } else {
            CROSS_FORMAT_LOGIT_TOLERANCE
        };
        assert!(
            cached_diff <= cached_tolerance,
            "{label} file-cache diff {cached_diff:.9e} exceeds {cached_tolerance}"
        );
        assert_eq!(
            argmax_row(&cached_logits[3 * VOCAB_SIZE..4 * VOCAB_SIZE]).0,
            resident_argmax,
            "{label} file-cache argmax"
        );
        let stats = cached.expert_offload_stats().expect("file-cache stats");
        assert_eq!(stats.max_slots, 2);
        assert!(stats.uploads > 0, "{label}: expected uploads: {stats:?}");
        assert!(stats.upload_bytes > 0, "{label}: expected upload bytes");
        assert!(stats.cpu_fallbacks > 0, "{label}: expected CPU fallbacks");
        assert!(!cached.expert_store_reused(), "{label}: fresh pack");
        let pack_path = store_dir.join("experts.qpack");
        assert_eq!(stats.store_path.as_deref(), Some(pack_path.as_path()));
        let qpack_len = expected_native_qpack_len(&config, quant);
        let fingerprint = verify_qpack_file(&pack_path, qpack_len, &config, quant, 2, None);
        let modified_first = fs::metadata(&pack_path)
            .expect("meta")
            .modified()
            .expect("mtime");
        drop(cached);

        let mut reused = load_gguf_offload_model(
            &ctx,
            &stream,
            config.clone(),
            &temp.path,
            options,
            Some(offload()),
        );
        assert!(
            reused.expert_store_reused(),
            "{label}: second load must reuse sealed native pack"
        );
        let reused_logits = prefill(&ctx, &stream, &mut reused, &raw_prompt);
        assert!(
            max_abs_diff(&reused_logits, &cached_logits, &format!("{label} reused"))
                <= OFFLOAD_LOGIT_TOLERANCE,
            "{label}: reused logits diverge"
        );
        assert_eq!(
            fs::metadata(&pack_path)
                .expect("meta")
                .modified()
                .expect("mtime"),
            modified_first,
            "{label}: reused pack must not be rewritten"
        );
        verify_qpack_file(&pack_path, qpack_len, &config, quant, 2, Some(&fingerprint));
        drop(reused);
    }
}
