// SPDX-License-Identifier: Apache-2.0

//! Selected-expert slot installation for the device cache, including bounded
//! prefetched uploads batched into one device pool upload per prefetch window.

use std::collections::HashSet;

use kestrel_backend::Buffer;

use super::ExpertOffloadStats;
use super::cache::{ExpertCache, ExpertKey, slot_u32};
use super::prefetch::PrefetchScratch;
use super::store::{HostExpertStore, OffloadedExpert, OwnedExpertMatrices};
use super::upload::ExpertUploadRequest;
use crate::ModelError;

/// Per-layer residency tracking and the cached full-layer `expert_slots`
/// device buffer used once every expert of a layer is resident.
pub(super) struct LayerResident {
    resident: Vec<bool>,
    count: usize,
    slots_buf: Option<Buffer>,
    slots_ready: bool,
}

impl LayerResident {
    pub(super) fn new(experts: usize) -> Self {
        Self {
            resident: vec![false; experts],
            count: 0,
            slots_buf: None,
            slots_ready: false,
        }
    }

    pub(super) fn count(&self) -> usize {
        self.count
    }

    pub(super) fn is_full(&self, experts: usize) -> bool {
        self.slots_ready && self.count == experts
    }

    pub(super) fn needs_slots_upload(&self, experts: usize) -> bool {
        self.count() == experts && !self.slots_ready
    }

    pub(super) fn mark_slots_ready(&mut self) {
        self.slots_ready = true;
    }

    pub(super) fn mark_evicted(&mut self, expert: usize) {
        if let Some(flag) = self.resident.get_mut(expert)
            && *flag
        {
            *flag = false;
            self.count = self.count.saturating_sub(1);
        }
        self.slots_ready = false;
    }

    pub(super) fn mark_installed(&mut self, expert: usize) {
        if let Some(flag) = self.resident.get_mut(expert)
            && !*flag
        {
            *flag = true;
            self.count += 1;
        }
    }

    pub(super) fn slots_buf(&self) -> Option<&Buffer> {
        self.slots_buf.as_ref()
    }

    pub(super) fn set_slots_buf(&mut self, buffer: Buffer) {
        self.slots_buf = Some(buffer);
    }
}

struct LayerResidentSnapshot {
    resident: Vec<bool>,
    count: usize,
    slots_ready: bool,
}

struct BatchSnapshot {
    cache: ExpertCache,
    layers: Vec<LayerResidentSnapshot>,
    expert_slots_host: Vec<u32>,
}

impl BatchSnapshot {
    fn capture(cache: &ExpertCache, layers: &[LayerResident], expert_slots_host: &[u32]) -> Self {
        Self {
            cache: cache.clone(),
            layers: layers
                .iter()
                .map(|layer| LayerResidentSnapshot {
                    resident: layer.resident.clone(),
                    count: layer.count,
                    slots_ready: layer.slots_ready,
                })
                .collect(),
            expert_slots_host: expert_slots_host.to_vec(),
        }
    }

    fn restore(
        self,
        cache: &mut ExpertCache,
        layers: &mut [LayerResident],
        expert_slots_host: &mut [u32],
    ) {
        *cache = self.cache;
        for (layer, snapshot) in layers.iter_mut().zip(self.layers) {
            layer.resident = snapshot.resident;
            layer.count = snapshot.count;
            layer.slots_ready = snapshot.slots_ready;
        }
        expert_slots_host.copy_from_slice(&self.expert_slots_host);
    }
}

enum PendingSource {
    Prefetched(usize),
    Owned(OwnedExpertMatrices),
}

struct PendingExpert {
    slot: u32,
    expert: usize,
    source: PendingSource,
}

#[derive(Default)]
struct PendingBatch {
    entries: Vec<PendingExpert>,
}

impl PendingBatch {
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
pub(super) fn populate_expert_slots<F>(
    layer_idx: usize,
    offloaded_experts: &[OffloadedExpert],
    selected_flags: &[bool],
    pinned: &HashSet<ExpertKey>,
    cache: &mut ExpertCache,
    layers: &mut [LayerResident],
    stats: &mut ExpertOffloadStats,
    store: &HostExpertStore,
    prefetch: &mut PrefetchScratch,
    batch_limit: usize,
    expert_slots_host: &mut [u32],
    upload: F,
) -> Result<(), ModelError>
where
    F: FnMut(&[ExpertUploadRequest<'_>]) -> Result<u64, ModelError>,
{
    prefetch.begin();
    let result = populate_inner(
        layer_idx,
        offloaded_experts,
        selected_flags,
        pinned,
        cache,
        layers,
        stats,
        store,
        prefetch,
        batch_limit,
        expert_slots_host,
        upload,
    );
    prefetch.finish();
    result
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
fn populate_inner<F>(
    layer_idx: usize,
    offloaded_experts: &[OffloadedExpert],
    selected_flags: &[bool],
    pinned: &HashSet<ExpertKey>,
    cache: &mut ExpertCache,
    layers: &mut [LayerResident],
    stats: &mut ExpertOffloadStats,
    store: &HostExpertStore,
    prefetch: &mut PrefetchScratch,
    batch_limit: usize,
    expert_slots_host: &mut [u32],
    mut upload: F,
) -> Result<(), ModelError>
where
    F: FnMut(&[ExpertUploadRequest<'_>]) -> Result<u64, ModelError>,
{
    let mut hits_count = 0usize;
    for (expert, &selected) in selected_flags.iter().enumerate() {
        if !selected {
            continue;
        }
        let key = ExpertKey::new(layer_idx, expert);
        if cache.lookup(key).is_some() {
            hits_count += 1;
        } else {
            prefetch.push_target(expert);
        }
    }
    // Every selected key is pinned, so at most max_slots - hits_count misses fit.
    let cacheable = cache.max_slots().saturating_sub(hits_count);
    prefetch.truncate_targets(cacheable);
    let prefetch_len = prefetch.target_count();
    expert_slots_host.fill(u32::MAX);
    let mut missing_position = 0usize;
    let mut pending = PendingBatch::default();
    let mut snapshot: Option<BatchSnapshot> = None;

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
        let position = missing_position;
        missing_position += 1;
        let Some(plan) = cache.plan_insert(pinned) else {
            prefetch.clear_position(position);
            continue;
        };
        let descriptor = &offloaded_experts[expert];
        let uses_prefetch = position < prefetch_len && prefetch.target_at(position) == Some(expert);
        if uses_prefetch && !pending.is_empty() && !prefetch.is_position_loaded(position) {
            flush_pending(
                &mut pending,
                &mut snapshot,
                prefetch,
                offloaded_experts,
                cache,
                layers,
                stats,
                expert_slots_host,
                &mut upload,
            )?;
        }
        let source = if uses_prefetch {
            prefetch.ensure_position(position, batch_limit, store, offloaded_experts);
            if let Some(error) = prefetch.take_error(position) {
                flush_pending(
                    &mut pending,
                    &mut snapshot,
                    prefetch,
                    offloaded_experts,
                    cache,
                    layers,
                    stats,
                    expert_slots_host,
                    &mut upload,
                )?;
                prefetch.clear_position(position);
                return Err(error);
            }
            if prefetch.buffer(position).is_none() {
                flush_pending(
                    &mut pending,
                    &mut snapshot,
                    prefetch,
                    offloaded_experts,
                    cache,
                    layers,
                    stats,
                    expert_slots_host,
                    &mut upload,
                )?;
                return Err(ModelError::Backend(
                    "prefetched expert buffer missing".to_string(),
                ));
            }
            PendingSource::Prefetched(position)
        } else {
            let matrices = match store.fetch_expert(descriptor) {
                Ok(matrices) => matrices,
                Err(error) => {
                    flush_pending(
                        &mut pending,
                        &mut snapshot,
                        prefetch,
                        offloaded_experts,
                        cache,
                        layers,
                        stats,
                        expert_slots_host,
                        &mut upload,
                    )?;
                    return Err(error);
                }
            };
            PendingSource::Owned(matrices)
        };
        let slot = slot_u32(plan.slot)?;
        if pending.is_empty() {
            snapshot = Some(BatchSnapshot::capture(cache, layers, expert_slots_host));
        }
        cache.apply_eviction(&plan);
        if let Some(evicted) = plan.evicted {
            stats.evictions = stats.evictions.saturating_add(1);
            if let Some(evicted_layer) = layers.get_mut(evicted.layer) {
                evicted_layer.mark_evicted(evicted.expert);
            }
        }
        cache.install(&plan, key);
        if let Some(layer) = layers.get_mut(layer_idx) {
            layer.mark_installed(expert);
        }
        expert_slots_host[expert] = slot;
        pending.entries.push(PendingExpert {
            slot,
            expert,
            source,
        });
    }
    flush_pending(
        &mut pending,
        &mut snapshot,
        prefetch,
        offloaded_experts,
        cache,
        layers,
        stats,
        expert_slots_host,
        &mut upload,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep tensor geometry and allocation policy explicit during loading"
)]
fn flush_pending<F>(
    pending: &mut PendingBatch,
    snapshot: &mut Option<BatchSnapshot>,
    prefetch: &mut PrefetchScratch,
    offloaded_experts: &[OffloadedExpert],
    cache: &mut ExpertCache,
    layers: &mut [LayerResident],
    stats: &mut ExpertOffloadStats,
    expert_slots_host: &mut [u32],
    upload: &mut F,
) -> Result<(), ModelError>
where
    F: FnMut(&[ExpertUploadRequest<'_>]) -> Result<u64, ModelError>,
{
    if pending.is_empty() {
        return Ok(());
    }
    let uploaded_count = u64::try_from(pending.entries.len())
        .map_err(|_| ModelError::Backend("pending expert upload count exceeds u64".to_string()))?;
    let outcome = {
        let mut requests = Vec::with_capacity(pending.entries.len());
        for entry in &pending.entries {
            let matrices = match &entry.source {
                PendingSource::Prefetched(position) => {
                    prefetch.buffer(*position).ok_or_else(|| {
                        ModelError::Backend("prefetched expert buffer missing".to_string())
                    })?
                }
                PendingSource::Owned(matrices) => matrices,
            };
            let descriptor = offloaded_experts
                .get(entry.expert)
                .ok_or_else(|| ModelError::Backend("pending expert out of range".to_string()))?;
            requests.push(ExpertUploadRequest {
                slot: entry.slot,
                expert: entry.expert,
                descriptor,
                matrices,
            });
        }
        upload(&requests)
    };
    match outcome {
        Ok(uploaded_bytes) => {
            for entry in &pending.entries {
                if let PendingSource::Prefetched(position) = entry.source {
                    prefetch.clear_position(position);
                }
            }
            pending.entries.clear();
            stats.uploads = stats.uploads.saturating_add(uploaded_count);
            stats.upload_bytes = stats.upload_bytes.saturating_add(uploaded_bytes);
            *snapshot = None;
            Ok(())
        }
        Err(error) => {
            if let Some(snapshot) = snapshot.take() {
                snapshot.restore(cache, layers, expert_slots_host);
            }
            pending.entries.clear();
            Err(error)
        }
    }
}
