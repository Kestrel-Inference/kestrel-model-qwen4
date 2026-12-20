// SPDX-License-Identifier: Apache-2.0

//! Bounded parallel host-store prefetch staging with reusable per-target
//! buffers for offloaded routed experts.

use rayon::prelude::*;

use super::store::{HostExpertStore, OffloadedExpert, OwnedExpertMatrices};
use crate::ModelError;

pub(super) const PREFETCH_MAX_EXPERTS: usize = 64;
pub(super) const PREFETCH_MEMORY_BUDGET_BYTES: u64 = 64 * 1024 * 1024;

pub(super) fn prefetch_batch_limit(slot_bytes: u64) -> usize {
    let budgeted = PREFETCH_MEMORY_BUDGET_BYTES
        .checked_div(slot_bytes)
        .map(|value| usize::try_from(value).unwrap_or(usize::MAX))
        .unwrap_or(usize::MAX);
    budgeted.clamp(1, PREFETCH_MAX_EXPERTS)
}

#[derive(Default)]
pub(super) struct PrefetchScratch {
    targets: Vec<usize>,
    buffers: Vec<OwnedExpertMatrices>,
    errors: Vec<Option<ModelError>>,
    loaded_start: usize,
    loaded_end: usize,
}

impl PrefetchScratch {
    pub(super) fn begin(&mut self) {
        self.release_data();
        self.targets.clear();
    }

    pub(super) fn finish(&mut self) {
        self.begin();
    }

    pub(super) fn push_target(&mut self, expert: usize) {
        self.targets.push(expert);
    }

    pub(super) fn truncate_targets(&mut self, len: usize) {
        self.targets.truncate(len);
    }

    pub(super) fn target_count(&self) -> usize {
        self.targets.len()
    }

    pub(super) fn target_at(&self, position: usize) -> Option<usize> {
        self.targets.get(position).copied()
    }

    pub(super) fn ensure_position(
        &mut self,
        position: usize,
        batch_limit: usize,
        store: &HostExpertStore,
        descriptors: &[OffloadedExpert],
    ) {
        if position >= self.loaded_start && position < self.loaded_end {
            return;
        }
        self.release_data();
        let end = position.saturating_add(batch_limit).min(self.targets.len());
        if position >= end {
            return;
        }
        self.loaded_start = position;
        self.loaded_end = end;
        self.fetch_range(position, end, store, descriptors);
    }

    fn fetch_range(
        &mut self,
        start: usize,
        end: usize,
        store: &HostExpertStore,
        descriptors: &[OffloadedExpert],
    ) {
        let len = end - start;
        self.ensure_buffers(len);
        let targets = &self.targets[start..end];
        let buffers = &mut self.buffers[..len];
        let errors = &mut self.errors[..len];
        for (buffer, error) in buffers.iter_mut().zip(errors.iter_mut()) {
            buffer.clear();
            *error = None;
        }
        if len <= 1 {
            for (position, buffer) in buffers.iter_mut().enumerate() {
                let descriptor = &descriptors[targets[position]];
                if let Err(error) = store.fetch_expert_into(descriptor, buffer) {
                    errors[position] = Some(error);
                }
            }
            return;
        }
        // HostExpertStore reads share immutable memory or positioned file I/O.
        buffers
            .par_iter_mut()
            .zip(errors.par_iter_mut())
            .enumerate()
            .for_each(|(position, (buffer, error))| {
                let descriptor = &descriptors[targets[position]];
                if let Err(fetch_error) = store.fetch_expert_into(descriptor, buffer) {
                    *error = Some(fetch_error);
                }
            });
    }

    fn ensure_buffers(&mut self, len: usize) {
        if self.buffers.len() < len {
            self.buffers.resize_with(len, OwnedExpertMatrices::default);
        }
        if self.errors.len() < len {
            self.errors.resize_with(len, Option::default);
        }
    }

    pub(super) fn buffer(&self, position: usize) -> Option<&OwnedExpertMatrices> {
        let offset = self.loaded_offset(position)?;
        self.buffers.get(offset)
    }

    pub(super) fn take_error(&mut self, position: usize) -> Option<ModelError> {
        let offset = self.loaded_offset(position)?;
        self.errors.get_mut(offset).and_then(Option::take)
    }

    pub(super) fn clear_position(&mut self, position: usize) {
        let Some(offset) = self.loaded_offset(position) else {
            return;
        };
        if let Some(buffer) = self.buffers.get_mut(offset) {
            buffer.clear();
        }
        if let Some(error) = self.errors.get_mut(offset) {
            *error = None;
        }
    }

    pub(super) fn is_position_loaded(&self, position: usize) -> bool {
        position >= self.loaded_start && position < self.loaded_end
    }

    #[cfg(test)]
    pub(super) fn buffer_capacities(&self) -> Vec<(usize, usize, usize, usize)> {
        self.buffers
            .iter()
            .map(|buffer| {
                (
                    buffer.gate_up_data.capacity(),
                    buffer.gate_up_scales.capacity(),
                    buffer.down_data.capacity(),
                    buffer.down_scales.capacity(),
                )
            })
            .collect()
    }

    fn loaded_offset(&self, position: usize) -> Option<usize> {
        (position >= self.loaded_start && position < self.loaded_end)
            .then_some(position - self.loaded_start)
    }

    fn release_data(&mut self) {
        for buffer in &mut self.buffers {
            buffer.clear();
        }
        for error in &mut self.errors {
            *error = None;
        }
        self.loaded_start = 0;
        self.loaded_end = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_limit_respects_memory_budget_and_expert_cap() {
        assert_eq!(prefetch_batch_limit(0), PREFETCH_MAX_EXPERTS);
        assert_eq!(prefetch_batch_limit(PREFETCH_MEMORY_BUDGET_BYTES / 4), 4);
        assert_eq!(prefetch_batch_limit(PREFETCH_MEMORY_BUDGET_BYTES), 1);
        assert_eq!(prefetch_batch_limit(PREFETCH_MEMORY_BUDGET_BYTES * 2), 1);
        assert_eq!(prefetch_batch_limit(1), PREFETCH_MAX_EXPERTS);
    }
}
