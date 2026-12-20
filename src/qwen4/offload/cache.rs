// SPDX-License-Identifier: Apache-2.0

//! Host-side slot allocator and LRU eviction bookkeeping for the device
//! routed-expert cache.

use std::collections::{HashMap, HashSet};

use crate::ModelError;

pub(super) fn slot_u32(slot: usize) -> Result<u32, ModelError> {
    u32::try_from(slot).map_err(|_| ModelError::Backend("expert cache slot > u32".to_string()))
}

/// Cache key identifying one routed expert of one decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    pub layer: usize,
    pub expert: usize,
}

impl ExpertKey {
    pub const fn new(layer: usize, expert: usize) -> Self {
        Self { layer, expert }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SlotEntry {
    key: ExpertKey,
    last_used: u64,
}

/// Insertion plan chosen before fetching/uploading host bytes. The plan does
/// not mutate cache state; [`ExpertCache::apply_eviction`] and
/// [`ExpertCache::install`] commit it after the upload succeeds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotPlan {
    pub slot: usize,
    pub evicted: Option<ExpertKey>,
}

/// Fixed-capacity LRU map from expert keys to device pool slots.
#[derive(Clone)]
pub struct ExpertCache {
    max_slots: usize,
    key_to_slot: HashMap<ExpertKey, usize>,
    slots: Vec<Option<SlotEntry>>,
    tick: u64,
}

impl ExpertCache {
    pub fn new(max_slots: usize) -> Self {
        Self {
            max_slots,
            key_to_slot: HashMap::new(),
            slots: vec![None; max_slots],
            tick: 0,
        }
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn occupied(&self) -> usize {
        self.key_to_slot.len()
    }

    pub fn lookup(&self, key: ExpertKey) -> Option<usize> {
        self.key_to_slot.get(&key).copied()
    }

    /// Returns the slot for `key` if cached and updates its LRU timestamp.
    pub fn touch(&mut self, key: ExpertKey) -> Option<usize> {
        let slot = self.lookup(key)?;
        self.tick = self.tick.saturating_add(1);
        if let Some(entry) = self.slots.get_mut(slot).and_then(Option::as_mut) {
            entry.last_used = self.tick;
        }
        Some(slot)
    }

    /// Chooses a free slot or the least-recently-used slot whose key is not in
    /// `pinned`. Returns `None` when the cache has no capacity or every slot
    /// is pinned.
    pub fn plan_insert(&self, pinned: &HashSet<ExpertKey>) -> Option<SlotPlan> {
        if self.max_slots == 0 {
            return None;
        }
        if let Some(slot) = self.slots.iter().position(Option::is_none) {
            return Some(SlotPlan {
                slot,
                evicted: None,
            });
        }
        let mut best: Option<(usize, SlotEntry)> = None;
        for (slot, entry) in self.slots.iter().enumerate() {
            let Some(entry) = entry else {
                continue;
            };
            if pinned.contains(&entry.key) {
                continue;
            }
            let replace = match best {
                None => true,
                Some((_, best_entry)) => entry.last_used < best_entry.last_used,
            };
            if replace {
                best = Some((slot, *entry));
            }
        }
        best.map(|(slot, entry)| SlotPlan {
            slot,
            evicted: Some(entry.key),
        })
    }

    /// Removes the entry planned for eviction (if any) before uploading a new
    /// expert into the planned slot.
    pub fn apply_eviction(&mut self, plan: &SlotPlan) {
        if let Some(evicted) = plan.evicted {
            self.key_to_slot.remove(&evicted);
            if let Some(slot) = self.slots.get_mut(plan.slot) {
                *slot = None;
            }
        }
    }

    /// Installs `key` into the planned slot after a successful upload.
    pub fn install(&mut self, plan: &SlotPlan, key: ExpertKey) {
        if let Some(slot) = self.slots.get_mut(plan.slot) {
            self.tick = self.tick.saturating_add(1);
            *slot = Some(SlotEntry {
                key,
                last_used: self.tick,
            });
            self.key_to_slot.insert(key, plan.slot);
        }
    }

    /// Removes `key` if present and frees its slot.
    #[cfg(test)]
    pub fn remove(&mut self, key: ExpertKey) -> Option<usize> {
        let slot = self.key_to_slot.remove(&key)?;
        if let Some(entry) = self.slots.get_mut(slot) {
            *entry = None;
        }
        Some(slot)
    }

    /// Returns all cached keys for `layer`.
    #[cfg(test)]
    pub fn keys_for_layer(&self, layer: usize) -> Vec<ExpertKey> {
        let mut keys: Vec<ExpertKey> = self
            .slots
            .iter()
            .filter_map(|entry| entry.map(|entry| entry.key))
            .filter(|key| key.layer == layer)
            .collect();
        keys.sort_by_key(|key| key.expert);
        keys
    }
}
