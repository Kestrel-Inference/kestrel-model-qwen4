// SPDX-License-Identifier: Apache-2.0

use super::Placement;
use kestrel_backend::DeviceCaps;
use kestrel_backend_abi::{KESTREL_DTYPE_F16, dtype_bit};
use kestrel_plan::{DeviceCandidate, PlanError, PlanModel, PlanRequest};

const GIB: u64 = 1 << 30;

fn device(free: u64) -> DeviceCandidate {
    DeviceCandidate {
        plugin_id: "reference".into(),
        device_index: 0,
        caps: DeviceCaps {
            vendor: String::new(),
            device_name: String::new(),
            arch: String::new(),
            compute_major: 0,
            compute_minor: 0,
            vram_total_bytes: 24 * GIB,
            vram_free_bytes: free,
            memory_bandwidth_bytes_per_sec: 0,
            compute_units: 0,
            max_shared_mem_per_block: 0,
            warp_size: 0,
            concurrency_flags: 0,
            dtype_mask: dtype_bit(KESTREL_DTYPE_F16),
            quant_mask: 0,
            feature_mask: 0,
            max_concurrency_hint: 0,
        },
    }
}

fn request(context: usize) -> PlanRequest {
    PlanRequest {
        model: PlanModel {
            num_layers: 40,
            num_kv_layers: 10,
            num_kv_heads: 2,
            head_dim: 256,
            weight_bytes: 18 * GIB,
        },
        pipeline_stages: 1,
        block_size: 16,
        max_context: context,
        max_sequences: 1,
        preferred_dtype: Some(KESTREL_DTYPE_F16),
        kv_blocks_per_stage: None,
        kv_cache_resident: true,
    }
}

fn resolve(free: u64, req: PlanRequest, experts: u64, qsa: bool) -> Result<Placement, PlanError> {
    Placement::resolve(&device(free), req, GIB, experts, qsa.then_some(0))
}

#[test]
fn eight_gib_preserves_one_million_tokens_by_tiering_experts_and_kv() {
    let mut gpu = device(7 * GIB);
    gpu.caps.vram_total_bytes = 8 * GIB;
    let staging = GIB / 4;
    let placement =
        Placement::resolve(&gpu, request(1 << 20), GIB, 16 * GIB, Some(staging)).unwrap();
    assert!(placement.tier_kv);
    assert_eq!(placement.plan.stages[0].num_kv_blocks, 65_536);
    assert_eq!(placement.plan.max_context, 1 << 20);
    assert_eq!(
        placement.expert_bytes,
        7 * GIB * 9 / 10 - 3 * GIB - staging - 1
    );
}

#[test]
fn short_context_keeps_kv_resident_and_only_reduces_the_expert_cache() {
    let placement = resolve(8 * GIB, request(4096), 16 * GIB, true).unwrap();
    assert!(!placement.tier_kv);
    assert_eq!(placement.plan.stages[0].num_kv_blocks, 256);
    assert!(placement.expert_bytes > 4 * GIB && placement.expert_bytes < 5 * GIB);
}

#[test]
fn large_device_keeps_all_weights_but_does_not_allocate_spare_kv_blocks() {
    let placement = resolve(24 * GIB, request(4096), 16 * GIB, true).unwrap();
    assert_eq!(placement.expert_bytes, 16 * GIB);
    assert!(!placement.tier_kv);
    assert_eq!(placement.plan.stages[0].num_kv_blocks, 256);
}

#[test]
fn unsupported_tiers_and_oversized_fixed_weights_fail_before_load() {
    for (experts, qsa) in [(16 * GIB, false), (0, true), (GIB, true)] {
        assert!(matches!(
            resolve(8 * GIB, request(1 << 20), experts, qsa),
            Err(PlanError::InsufficientMemory(_))
        ));
    }
}

#[test]
fn staged_kv_reserves_device_buffers_before_sizing_experts() {
    let mut req = request(1 << 20);
    req.kv_cache_resident = false;
    let placement =
        Placement::resolve(&device(8 * GIB), req.clone(), GIB, 16 * GIB, Some(GIB)).unwrap();
    assert_eq!(placement.expert_bytes, 8 * GIB * 9 / 10 - 4 * GIB - 1);
    assert!(matches!(
        Placement::resolve(&device(8 * GIB), req, GIB, 16 * GIB, Some(u64::MAX)),
        Err(PlanError::InsufficientMemory(_))
    ));
}

#[test]
fn explicit_blocks_and_expert_caps_survive_planning() {
    let mut req = request(4096);
    req.model.weight_bytes = 3 * GIB;
    req.kv_blocks_per_stage = Some(512);
    let placement = resolve(8 * GIB, req.clone(), GIB, false).unwrap();
    assert_eq!(placement.expert_bytes, GIB);
    assert_eq!(placement.plan.stages[0].num_kv_blocks, 512);
    req.kv_blocks_per_stage = Some(65_536);
    assert!(matches!(
        resolve(8 * GIB, req, GIB, false),
        Err(PlanError::InsufficientMemory(_))
    ));
}
