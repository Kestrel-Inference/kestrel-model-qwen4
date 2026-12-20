// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::path::Path;

use kestrel_quant::QuantFormat;
use rayon::ThreadPoolBuilder;

use super::super::ExpertOffloadStats;
use super::super::cache::{ExpertCache, ExpertKey, slot_u32};
use super::super::format::MatrixFormat;
use super::super::install::{LayerResident, populate_expert_slots};
use super::super::prefetch::PrefetchScratch;
use super::super::store::{
    HostExpertStore, OffloadedExpert, OwnedExpertMatrices, Segment, quantize_for_format,
};
use super::{TempDir, format_code, sample_values};
use crate::ModelError;

type UploadLog = Vec<(u32, usize, OwnedExpertMatrices)>;

fn build_store(
    format: QuantFormat,
    dir: Option<&Path>,
    experts: usize,
) -> (HostExpertStore, Vec<OffloadedExpert>) {
    let hidden = 64_u64;
    let intermediate = 32_u64;
    let two_intermediate = intermediate * 2;
    let mut store = HostExpertStore::new(format, dir).expect("create store");
    let mut descriptors = Vec::with_capacity(experts);
    for expert in 0..experts {
        let gate_up_values: Vec<f32> = sample_values(two_intermediate, hidden)
            .into_iter()
            .map(|value| value + expert as f32 * 0.25)
            .collect();
        let (gate_data, gate_scales) = quantize_for_format(
            &gate_up_values,
            two_intermediate,
            hidden,
            format,
            &format!("prefetch-test-gate-{expert}"),
        )
        .expect("quantize gate_up");
        let stored_format = MatrixFormat::Canonical(format);
        let gate_up = store
            .append_matrix(
                stored_format,
                two_intermediate,
                hidden,
                &gate_data,
                &gate_scales,
            )
            .expect("append gate_up");
        let down_values: Vec<f32> = sample_values(hidden, intermediate)
            .into_iter()
            .map(|value| value - expert as f32 * 0.125)
            .collect();
        let (down_data, down_scales) = quantize_for_format(
            &down_values,
            hidden,
            intermediate,
            format,
            &format!("prefetch-test-down-{expert}"),
        )
        .expect("quantize down");
        let down = store
            .append_matrix(
                stored_format,
                hidden,
                intermediate,
                &down_data,
                &down_scales,
            )
            .expect("append down");
        descriptors.push(OffloadedExpert { gate_up, down });
    }
    store.seal().expect("seal store");
    (store, descriptors)
}

#[test]
fn prefetch_matches_sequential_reads_for_memory_and_file_stores_and_reuses_buffers() {
    const EXPERTS: usize = 5;
    const BATCH: usize = 3;
    for format in [QuantFormat::W4Group32, QuantFormat::W8PerChannel] {
        for use_file in [false, true] {
            let temp = TempDir::new(&format!("prefetch-read-{}-{use_file}", format_code(format)));
            let dir = use_file.then_some(temp.path.as_path());
            let (store, descriptors) = build_store(format, dir, EXPERTS);
            let mut prefetch = PrefetchScratch::default();
            prefetch.begin();
            for expert in 0..EXPERTS {
                prefetch.push_target(expert);
            }
            prefetch.ensure_position(0, BATCH, &store, &descriptors);
            for (position, descriptor) in descriptors.iter().enumerate().take(BATCH) {
                let staged = prefetch.buffer(position).expect("staged buffer");
                let expected = store.fetch_expert(descriptor).expect("sequential fetch");
                assert_eq!(staged, &expected);
                assert!(prefetch.take_error(position).is_none());
            }
            let capacities = prefetch.buffer_capacities();
            assert!(
                capacities
                    .iter()
                    .all(|&(gate, gate_scales, down, down_scales)| gate > 0
                        && gate_scales > 0
                        && down > 0
                        && down_scales > 0)
            );
            prefetch.finish();
            assert!(
                prefetch.buffer(0).is_none(),
                "finish must release staged data"
            );
            assert_eq!(
                prefetch.buffer_capacities(),
                capacities,
                "staged buffers must retain capacity"
            );

            prefetch.begin();
            for expert in 0..EXPERTS {
                prefetch.push_target(expert);
            }
            prefetch.ensure_position(BATCH, BATCH, &store, &descriptors);
            for (position, descriptor) in descriptors.iter().enumerate().skip(BATCH) {
                let staged = prefetch.buffer(position).expect("second batch buffer");
                let expected = store.fetch_expert(descriptor).expect("sequential fetch");
                assert_eq!(staged, &expected);
            }
            assert_eq!(
                prefetch.buffer_capacities(),
                capacities,
                "reused batches must not reallocate staged buffers"
            );
            prefetch.finish();
        }
    }
}

#[test]
fn file_store_parallel_reads_match_sequential_inside_two_thread_pool() {
    const EXPERTS: usize = 6;
    let temp = TempDir::new("prefetch-pool");
    let (store, descriptors) = build_store(QuantFormat::W4Group32, Some(&temp.path), EXPERTS);
    let executor = ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .expect("build two-thread pool");
    let mut prefetch = PrefetchScratch::default();
    executor.install(|| {
        assert!(rayon::current_num_threads() >= 2);
        prefetch.begin();
        for expert in 0..EXPERTS {
            prefetch.push_target(expert);
        }
        prefetch.ensure_position(0, EXPERTS, &store, &descriptors);
    });
    for (position, descriptor) in descriptors.iter().enumerate() {
        let staged = prefetch.buffer(position).expect("staged buffer");
        let expected = store.fetch_expert(descriptor).expect("sequential fetch");
        assert_eq!(staged, &expected);
        assert!(prefetch.take_error(position).is_none());
    }
    prefetch.finish();
}

#[test]
fn prefetch_records_errors_per_target_and_keeps_other_reads_available() {
    let (store, descriptors) = build_store(QuantFormat::W4Group32, None, 2);
    let mut bad = descriptors[1];
    bad.down.scales = Segment {
        offset: u64::MAX - 8,
        len: 16,
    };
    let bad_descriptors = [descriptors[0], bad];
    let mut prefetch = PrefetchScratch::default();
    prefetch.begin();
    for expert in [0, 1, 0] {
        prefetch.push_target(expert);
    }
    prefetch.ensure_position(0, 3, &store, &bad_descriptors);
    assert!(prefetch.take_error(0).is_none());
    assert_eq!(
        prefetch.buffer(0).expect("first target buffer"),
        &store.fetch_expert(&descriptors[0]).expect("fetch first")
    );
    assert!(matches!(
        prefetch.take_error(1),
        Some(ModelError::Weights(_))
    ));
    assert!(prefetch.take_error(2).is_none());
    assert_eq!(
        prefetch.buffer(2).expect("third target buffer"),
        &store.fetch_expert(&descriptors[0]).expect("fetch third")
    );
    prefetch.finish();
}

fn seed_cache(cache: &mut ExpertCache) {
    let empty = HashSet::new();
    for (layer, expert) in [(0, 0), (0, 1), (1, 0), (1, 4)] {
        let plan = cache.plan_insert(&empty).expect("seed slot");
        cache.apply_eviction(&plan);
        cache.install(&plan, ExpertKey::new(layer, expert));
    }
}

fn seed_layers(experts: usize) -> Vec<LayerResident> {
    let mut layers = vec![LayerResident::new(experts), LayerResident::new(experts)];
    for expert in [0, 1] {
        layers[0].mark_installed(expert);
    }
    for expert in [0, 4] {
        layers[1].mark_installed(expert);
    }
    layers
}

#[allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
fn populate_sequential(
    layer_idx: usize,
    descriptors: &[OffloadedExpert],
    selected_flags: &[bool],
    pinned: &HashSet<ExpertKey>,
    cache: &mut ExpertCache,
    layers: &mut [LayerResident],
    stats: &mut ExpertOffloadStats,
    store: &HostExpertStore,
    expert_slots_host: &mut [u32],
    upload: &mut impl FnMut(u32, usize, &OwnedExpertMatrices) -> Result<u64, ModelError>,
) -> Result<(), ModelError> {
    expert_slots_host.fill(u32::MAX);
    for (expert, &selected) in selected_flags.iter().enumerate() {
        if !selected {
            continue;
        }
        let key = ExpertKey::new(layer_idx, expert);
        if let Some(slot) = cache.lookup(key) {
            cache.touch(key);
            stats.hits = stats.hits.saturating_add(1);
            expert_slots_host[expert] = slot_u32(slot)?;
            continue;
        }
        stats.misses = stats.misses.saturating_add(1);
        let Some(plan) = cache.plan_insert(pinned) else {
            continue;
        };
        let descriptor = &descriptors[expert];
        let fetched = store.fetch_expert(descriptor)?;
        cache.apply_eviction(&plan);
        if let Some(evicted) = plan.evicted {
            stats.evictions = stats.evictions.saturating_add(1);
            if let Some(evicted_layer) = layers.get_mut(evicted.layer) {
                evicted_layer.mark_evicted(evicted.expert);
            }
        }
        let slot = slot_u32(plan.slot)?;
        let uploaded_bytes = upload(slot, expert, &fetched)?;
        cache.install(&plan, key);
        if let Some(layer) = layers.get_mut(layer_idx) {
            layer.mark_installed(expert);
        }
        stats.uploads = stats.uploads.saturating_add(1);
        stats.upload_bytes = stats.upload_bytes.saturating_add(uploaded_bytes);
        expert_slots_host[expert] = slot;
    }
    Ok(())
}

#[test]
fn parallel_prefetch_matches_sequential_output_stats_and_eviction_order() {
    const EXPERTS: usize = 6;
    const LAYER: usize = 1;
    const MAX_SLOTS: usize = 4;
    const BATCH_LIMIT: usize = 2;
    let selected_flags = [true, true, true, true, true, false];
    let mut pinned = HashSet::new();
    for (expert, &selected) in selected_flags.iter().enumerate() {
        if selected {
            pinned.insert(ExpertKey::new(LAYER, expert));
        }
    }
    for format in [QuantFormat::W4Group32, QuantFormat::W8PerChannel] {
        let temp = TempDir::new(&format!("prefetch-stats-{}", format_code(format)));
        let (store, descriptors) = build_store(format, Some(&temp.path), EXPERTS);

        let mut sequential_cache = ExpertCache::new(MAX_SLOTS);
        seed_cache(&mut sequential_cache);
        let mut sequential_layers = seed_layers(EXPERTS);
        let mut sequential_stats = ExpertOffloadStats {
            max_slots: MAX_SLOTS,
            ..ExpertOffloadStats::default()
        };
        let mut sequential_slots = vec![0_u32; EXPERTS];
        let mut sequential_uploads = UploadLog::new();
        populate_sequential(
            LAYER,
            &descriptors,
            &selected_flags,
            &pinned,
            &mut sequential_cache,
            &mut sequential_layers,
            &mut sequential_stats,
            &store,
            &mut sequential_slots,
            &mut |slot, expert, matrices| {
                sequential_uploads.push((slot, expert, matrices.clone()));
                Ok(matrices.total_bytes())
            },
        )
        .expect("sequential population");

        let mut parallel_cache = ExpertCache::new(MAX_SLOTS);
        seed_cache(&mut parallel_cache);
        let mut parallel_layers = seed_layers(EXPERTS);
        let mut parallel_stats = ExpertOffloadStats {
            max_slots: MAX_SLOTS,
            ..ExpertOffloadStats::default()
        };
        let mut parallel_slots = vec![0_u32; EXPERTS];
        let mut parallel_uploads = UploadLog::new();
        let mut prefetch = PrefetchScratch::default();
        populate_expert_slots(
            LAYER,
            &descriptors,
            &selected_flags,
            &pinned,
            &mut parallel_cache,
            &mut parallel_layers,
            &mut parallel_stats,
            &store,
            &mut prefetch,
            BATCH_LIMIT,
            &mut parallel_slots,
            |requests| {
                let mut uploaded_bytes = 0u64;
                for request in requests {
                    parallel_uploads.push((request.slot, request.expert, request.matrices.clone()));
                    uploaded_bytes = uploaded_bytes.saturating_add(request.matrices.total_bytes());
                }
                Ok(uploaded_bytes)
            },
        )
        .expect("prefetch population");

        assert_eq!(parallel_stats, sequential_stats);
        assert_eq!(parallel_slots, sequential_slots);
        assert_eq!(parallel_uploads, sequential_uploads);
        assert_eq!(parallel_slots, vec![2, 0, 1, u32::MAX, 3, u32::MAX]);
        assert_eq!(
            parallel_uploads
                .iter()
                .map(|(slot, expert, _)| (*slot, *expert))
                .collect::<Vec<_>>(),
            vec![(0, 1), (1, 2)]
        );
        assert_eq!(parallel_stats.hits, 2);
        assert_eq!(parallel_stats.misses, 3);
        assert_eq!(parallel_stats.uploads, 2);
        assert_eq!(parallel_stats.evictions, 2);
        assert_eq!(
            parallel_stats.upload_bytes,
            descriptors[1].total_bytes() + descriptors[2].total_bytes()
        );
        assert_eq!(parallel_cache.occupied(), sequential_cache.occupied());
        for layer in 0..2 {
            assert_eq!(
                parallel_cache.keys_for_layer(layer),
                sequential_cache.keys_for_layer(layer)
            );
        }
        for expert in 0..EXPERTS {
            let key = ExpertKey::new(LAYER, expert);
            assert_eq!(parallel_cache.lookup(key), sequential_cache.lookup(key));
        }
        for layer in 0..2 {
            assert_eq!(
                parallel_layers[layer].count(),
                sequential_layers[layer].count()
            );
            assert_eq!(
                parallel_layers[layer].is_full(EXPERTS),
                sequential_layers[layer].is_full(EXPERTS)
            );
        }
        assert_eq!(parallel_layers[0].count(), 0);
        assert_eq!(parallel_layers[1].count(), 4);
    }
}

#[test]
fn cache_capacity_bounds_prefetch_reads_to_cacheable_prefix() {
    const EXPERTS: usize = 3;
    let (store, descriptors) = build_store(QuantFormat::W4Group32, None, EXPERTS);
    let mut bad = descriptors[2];
    bad.down.scales = Segment {
        offset: u64::MAX - 8,
        len: 16,
    };
    let descriptors = [descriptors[0], descriptors[1], bad];
    let selected_flags = [true; EXPERTS];
    let pinned: HashSet<ExpertKey> = (0..EXPERTS)
        .map(|expert| ExpertKey::new(0, expert))
        .collect();
    let mut cache = ExpertCache::new(1);
    let mut layers = vec![LayerResident::new(EXPERTS)];
    let mut stats = ExpertOffloadStats {
        max_slots: 1,
        ..ExpertOffloadStats::default()
    };
    let mut slots = vec![0_u32; EXPERTS];
    let mut prefetch = PrefetchScratch::default();
    let mut uploads = Vec::new();
    populate_expert_slots(
        0,
        &descriptors,
        &selected_flags,
        &pinned,
        &mut cache,
        &mut layers,
        &mut stats,
        &store,
        &mut prefetch,
        2,
        &mut slots,
        |requests| {
            for request in requests {
                uploads.push((request.slot, request.expert));
            }
            let uploaded_bytes = requests
                .iter()
                .try_fold(0u64, |acc, request| {
                    acc.checked_add(request.matrices.total_bytes())
                })
                .unwrap_or(u64::MAX);
            Ok(uploaded_bytes)
        },
    )
    .expect("bounded prefetch");
    assert_eq!(uploads, vec![(0, 0)]);
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.misses, EXPERTS as u64);
    assert_eq!(stats.uploads, 1);
    assert_eq!(stats.upload_bytes, descriptors[0].total_bytes());
    assert_eq!(slots, vec![0, u32::MAX, u32::MAX]);
    assert_eq!(prefetch.target_count(), 0);
    assert!(prefetch.buffer(0).is_none());
}

#[test]
fn populate_releases_prefetched_data_when_fetch_error_aborts() {
    const EXPERTS: usize = 2;
    let (store, descriptors) = build_store(QuantFormat::W4Group32, None, EXPERTS);
    let mut bad = descriptors[1];
    bad.down.scales = Segment {
        offset: u64::MAX - 8,
        len: 16,
    };
    let descriptors = [descriptors[0], bad];
    let selected_flags = [true; EXPERTS];
    let pinned: HashSet<ExpertKey> = (0..EXPERTS)
        .map(|expert| ExpertKey::new(0, expert))
        .collect();
    let mut cache = ExpertCache::new(EXPERTS);
    let mut layers = vec![LayerResident::new(EXPERTS)];
    let mut stats = ExpertOffloadStats {
        max_slots: EXPERTS,
        ..ExpertOffloadStats::default()
    };
    let mut slots = vec![0_u32; EXPERTS];
    let mut prefetch = PrefetchScratch::default();
    let mut uploads = 0usize;
    let result = populate_expert_slots(
        0,
        &descriptors,
        &selected_flags,
        &pinned,
        &mut cache,
        &mut layers,
        &mut stats,
        &store,
        &mut prefetch,
        2,
        &mut slots,
        |requests| {
            uploads += requests.len();
            Ok(0)
        },
    );
    assert!(matches!(result, Err(ModelError::Weights(_))));
    assert_eq!(uploads, 1);
    assert_eq!(stats.misses, 2);
    assert_eq!(stats.uploads, 1);
    assert_eq!(
        cache.lookup(ExpertKey::new(0, 0)),
        Some(0),
        "earlier prefetched experts must stay installed"
    );
    assert_eq!(cache.lookup(ExpertKey::new(0, 1)), None);
    assert_eq!(slots, vec![0, u32::MAX]);
    assert_eq!(prefetch.target_count(), 0);
    assert!(prefetch.buffer(0).is_none());
}

#[test]
fn populate_batches_uploads_per_prefetch_window_and_rolls_back_failed_batch() {
    const EXPERTS: usize = 5;
    const BATCH_LIMIT: usize = 2;
    let (store, descriptors) = build_store(QuantFormat::W4Group32, None, EXPERTS);
    let selected_flags = [true; EXPERTS];
    let pinned: HashSet<ExpertKey> = (0..EXPERTS)
        .map(|expert| ExpertKey::new(0, expert))
        .collect();
    let mut cache = ExpertCache::new(EXPERTS);
    let mut layers = vec![LayerResident::new(EXPERTS)];
    let mut stats = ExpertOffloadStats {
        max_slots: EXPERTS,
        ..ExpertOffloadStats::default()
    };
    let mut slots = vec![0_u32; EXPERTS];
    let mut prefetch = PrefetchScratch::default();
    let mut batch_sizes = Vec::new();
    populate_expert_slots(
        0,
        &descriptors,
        &selected_flags,
        &pinned,
        &mut cache,
        &mut layers,
        &mut stats,
        &store,
        &mut prefetch,
        BATCH_LIMIT,
        &mut slots,
        |requests| {
            batch_sizes.push(requests.len());
            let bytes = requests
                .iter()
                .try_fold(0u64, |acc, request| {
                    acc.checked_add(request.matrices.total_bytes())
                })
                .unwrap_or(u64::MAX);
            Ok(bytes)
        },
    )
    .expect("batched population");
    assert_eq!(batch_sizes, vec![2, 2, 1]);
    assert_eq!(slots, vec![0, 1, 2, 3, 4]);
    assert_eq!(stats.uploads, EXPERTS as u64);
    assert_eq!(stats.misses, EXPERTS as u64);
    assert_eq!(stats.evictions, 0);
    let expected_bytes: u64 = descriptors.iter().map(|d| d.total_bytes()).sum();
    assert_eq!(stats.upload_bytes, expected_bytes);
    assert!(prefetch.buffer(0).is_none());

    let mut cache = ExpertCache::new(EXPERTS);
    let mut layers = vec![LayerResident::new(EXPERTS)];
    let mut stats = ExpertOffloadStats {
        max_slots: EXPERTS,
        ..ExpertOffloadStats::default()
    };
    let mut slots = vec![0_u32; EXPERTS];
    let mut prefetch = PrefetchScratch::default();
    let mut calls = 0usize;
    let result = populate_expert_slots(
        0,
        &descriptors,
        &selected_flags,
        &pinned,
        &mut cache,
        &mut layers,
        &mut stats,
        &store,
        &mut prefetch,
        BATCH_LIMIT,
        &mut slots,
        |requests| {
            calls += 1;
            if calls == 2 {
                return Err(ModelError::Backend(
                    "simulated batch upload failure".to_string(),
                ));
            }
            let bytes = requests
                .iter()
                .try_fold(0u64, |acc, request| {
                    acc.checked_add(request.matrices.total_bytes())
                })
                .unwrap_or(u64::MAX);
            Ok(bytes)
        },
    );
    assert!(matches!(result, Err(ModelError::Backend(_))));
    assert_eq!(calls, 2);
    assert_eq!(
        cache.keys_for_layer(0),
        vec![ExpertKey::new(0, 0), ExpertKey::new(0, 1)]
    );
    assert_eq!(layers[0].count(), 2);
    assert_eq!(slots, vec![0, 1, u32::MAX, u32::MAX, u32::MAX]);
    assert_eq!(stats.uploads, 2);
    assert_eq!(
        stats.upload_bytes,
        descriptors[0].total_bytes() + descriptors[1].total_bytes()
    );
    assert_eq!(prefetch.target_count(), 0);
    assert!(prefetch.buffer(0).is_none());
}

#[test]
fn zero_slot_cache_counts_misses_without_prefetch_or_upload() {
    const EXPERTS: usize = 3;
    let (store, descriptors) = build_store(QuantFormat::W4Group32, None, EXPERTS);
    let selected_flags = [true; EXPERTS];
    let pinned: HashSet<ExpertKey> = (0..EXPERTS)
        .map(|expert| ExpertKey::new(0, expert))
        .collect();
    let mut cache = ExpertCache::new(0);
    let mut layers = vec![LayerResident::new(EXPERTS)];
    let mut stats = ExpertOffloadStats::default();
    let mut slots = vec![0_u32; EXPERTS];
    let mut prefetch = PrefetchScratch::default();
    let mut uploads = 0usize;
    populate_expert_slots(
        0,
        &descriptors,
        &selected_flags,
        &pinned,
        &mut cache,
        &mut layers,
        &mut stats,
        &store,
        &mut prefetch,
        2,
        &mut slots,
        |_| {
            uploads += 1;
            Ok(0)
        },
    )
    .expect("zero-slot population");
    assert_eq!(uploads, 0);
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.misses, EXPERTS as u64);
    assert_eq!(stats.uploads, 0);
    assert_eq!(stats.evictions, 0);
    assert_eq!(stats.upload_bytes, 0);
    assert_eq!(slots, vec![u32::MAX; EXPERTS]);
}
