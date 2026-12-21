// SPDX-License-Identifier: Apache-2.0

use super::super::install::LayerResident;
use super::{max_abs_diff, qwen4_mini_model_dir, qwen4_ref_plugin_path, run_prefill};
use crate::qwen4::Qwen4LoadConfig;
use crate::qwen4::{
    Qwen4KvTierConfig, Qwen4LoadOptions, Qwen4Model, Qwen4OffloadConfig, Qwen4TextConfig,
    Qwen4WeightQuant, tier_workspace_bytes,
};
use kestrel_backend::Plugin;
use kestrel_weights::WeightReader;

#[test]
#[ignore = "requires a QSA backend and mini-qwen4-moe-160m"]
fn mini_rebalances_actual_pool_and_replays_prefill() {
    let dir = qwen4_mini_model_dir();
    let reader = WeightReader::open(&dir).unwrap();
    let config = Qwen4TextConfig::from_dir(&dir).unwrap();
    let plugin = Plugin::load(&qwen4_ref_plugin_path()).unwrap();
    let ctx = plugin.open_context(0).unwrap();
    let stream = ctx.create_stream().unwrap();
    let options = Qwen4LoadOptions {
        dense: Qwen4WeightQuant::W8PerChannel,
        experts: Qwen4WeightQuant::W4Group32,
    };
    let prompt = [1, 100, 200, 300];
    let combined = tier_workspace_bytes(&config, 4, prompt.len()).unwrap();
    let mut model = Qwen4Model::load(
        &ctx,
        &stream,
        config,
        &reader,
        Qwen4LoadConfig {
            compute_dtype: kestrel_backend_abi::KESTREL_DTYPE_F32,
            max_context: 1024,
            block_size: 16,
            num_kv_blocks: 64,
            active_state_slots: 1,
            prefix_state_slots: 0,
            options,
            offload: Some(Qwen4OffloadConfig {
                vram_cache_bytes: 0,
                store_dir: None,
            }),
            kv_tier: Some(Qwen4KvTierConfig::default()),
        },
    )
    .unwrap();
    model.share_staging_budget(combined, combined);
    let before = run_prefill(&ctx, &stream, &mut model, &prompt);
    assert_eq!(model.expert_offload_stats().unwrap().max_slots, 0);
    model.reset_state_slot(&ctx, &stream, 0).unwrap();
    run_prefill(&ctx, &stream, &mut model, &prompt[..1]);
    let smaller = model.expert_offload_stats().unwrap();
    assert!(smaller.max_slots > 0 && smaller.uploads > 0, "{smaller:?}");
    model.reset_state_slot(&ctx, &stream, 0).unwrap();
    let after = run_prefill(&ctx, &stream, &mut model, &prompt);
    let restored = model.expert_offload_stats().unwrap();
    assert_eq!((restored.max_slots, restored.resident_slots), (0, 0));
    let diff = max_abs_diff(&before, &after);
    assert!(diff < 1e-4, "prefill logits changed by {diff}");
    println!(
        "pool slots 0 -> {} -> 0, max_abs_diff={diff}",
        smaller.max_slots
    );
}

#[test]
fn layer_resident_tracks_full_and_eviction() {
    let mut layer = LayerResident::new(3);
    assert_eq!(layer.count(), 0);
    assert!(!layer.is_full(3));
    for expert in 0..3 {
        layer.mark_installed(expert);
    }
    assert_eq!(layer.count(), 3);
    assert!(!layer.is_full(3), "slots must be uploaded before fast path");
    layer.mark_slots_ready();
    assert!(layer.is_full(3));
    layer.mark_installed(1);
    assert_eq!(layer.count(), 3, "reinstall is idempotent");

    layer.mark_evicted(1);
    assert_eq!(layer.count(), 2);
    assert!(!layer.is_full(3));
    layer.mark_evicted(1);
    assert_eq!(layer.count(), 2, "stale eviction is ignored");
    layer.mark_evicted(99);
    assert_eq!(layer.count(), 2);

    layer.mark_installed(1);
    assert_eq!(layer.count(), 3);
    assert!(!layer.is_full(3), "eviction invalidated cached slots");
    layer.mark_slots_ready();
    assert!(layer.is_full(3));
}
