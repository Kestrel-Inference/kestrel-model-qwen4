// SPDX-License-Identifier: Apache-2.0

//! Prefix checkpoint runtime state, block-boundary snapshotting, and
//! publish/discard lifecycle for Qwen4 hybrid prefix caching.

use std::collections::HashMap;

use super::engine::Qwen4Engine;
use kestrel_kv::{
    CheckpointTier, HybridPrefixCache, HybridStateKind, PagedKvPool, hash_text_block,
};

use super::config::Qwen4EngineConfig;
use kestrel_engine::batch::ActiveSequence;
use kestrel_engine::types::EngineError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PrefixStaging {
    pub(super) slot: i32,
    pub(super) boundary_tokens: usize,
    pub(super) boundary_hash: u64,
}

#[derive(Debug)]
pub(super) struct PrefixSequenceState {
    pub(super) matched_tokens: usize,
    pub(super) session_id: u64,
    pub(super) parent_hash: Option<u64>,
    pub(super) next_hash_blocks: usize,
    pub(super) last_hash: u64,
    pub(super) staging: Option<PrefixStaging>,
}

pub(super) struct PrefixPrefillTask {
    pub(super) active_slot: usize,
    pub(super) suffix_slots: Vec<i32>,
}

pub(super) fn validate_prefix_state_config(config: &Qwen4EngineConfig) -> Result<(), EngineError> {
    let total = config
        .max_sequences
        .checked_add(config.prefix_state_slots)
        .ok_or_else(|| {
            EngineError::InvalidArgument(
                "Qwen4 active and prefix state slot counts overflow usize".to_string(),
            )
        })?;
    if total > i32::MAX as usize {
        return Err(EngineError::InvalidArgument(format!(
            "Qwen4 total state slots {total} exceed i32::MAX"
        )));
    }
    Ok(())
}

pub(super) fn prefix_blocks_hash(
    kv_tokens: &[i32],
    block_size: usize,
    next_hash_blocks: &mut usize,
    last_hash: &mut u64,
    boundary_tokens: usize,
) -> Result<u64, EngineError> {
    if block_size == 0 || !boundary_tokens.is_multiple_of(block_size) {
        return Err(EngineError::Backend(format!(
            "prefix checkpoint boundary {boundary_tokens} is not aligned to block size {block_size}"
        )));
    }
    let target_blocks = boundary_tokens / block_size;
    if *next_hash_blocks > target_blocks {
        return Err(EngineError::Backend(format!(
            "prefix checkpoint boundary {boundary_tokens} regresses hash chain from {} hashed blocks",
            *next_hash_blocks
        )));
    }
    if kv_tokens.len() < boundary_tokens {
        return Err(EngineError::Backend(format!(
            "prefix checkpoint boundary {boundary_tokens} exceeds {} tracked tokens",
            kv_tokens.len()
        )));
    }
    while *next_hash_blocks < target_blocks {
        let block = *next_hash_blocks;
        let start = block * block_size;
        let end = start + block_size;
        let slice = kv_tokens.get(start..end).ok_or_else(|| {
            EngineError::Backend(format!(
                "prefix checkpoint block {block} range {start}..{end} exceeds tracked tokens"
            ))
        })?;
        *last_hash = hash_text_block(*last_hash, slice);
        *next_hash_blocks = block + 1;
    }
    Ok(*last_hash)
}

impl Qwen4Engine {
    pub(super) fn snapshot_prefix_boundary(
        &mut self,
        active_slot: usize,
        boundary_tokens: usize,
        kv_tokens: &[i32],
    ) -> Result<(), EngineError> {
        let Self {
            context,
            stream,
            model,
            draft,
            pool,
            prefix_cache,
            prefix_sequences: sequences,
            ..
        } = self;
        let cache = prefix_cache
            .as_mut()
            .ok_or_else(|| EngineError::Backend("prefix cache is not initialized".into()))?;
        let block_size = pool.block_size();
        if block_size == 0 || !boundary_tokens.is_multiple_of(block_size) {
            return Err(EngineError::Backend(format!(
                "prefix snapshot boundary {boundary_tokens} is not aligned to block size {block_size}"
            )));
        }
        let (boundary_hash, existing_slot) = {
            let runtime = sequences.get_mut(&active_slot).ok_or_else(|| {
                EngineError::Backend(format!(
                    "prefix runtime for active slot {active_slot} is missing"
                ))
            })?;
            if boundary_tokens <= runtime.matched_tokens {
                return Ok(());
            }
            let hash = prefix_blocks_hash(
                kv_tokens,
                block_size,
                &mut runtime.next_hash_blocks,
                &mut runtime.last_hash,
                boundary_tokens,
            )?;
            (hash, runtime.staging.map(|staging| staging.slot))
        };
        let slot = match existing_slot {
            Some(slot) => slot,
            None => match cache.alloc_checkpoint_slot_with_tier(CheckpointTier::Endpoint) {
                Some(slot) => {
                    let _ = cache.detach_evicted_units(pool);
                    let _ = cache.sync_evictions(pool);
                    slot
                }
                None => return Ok(()),
            },
        };
        let active_slots = model.active_state_slots();
        let total_slots = model.total_state_slots();
        let slot_index = usize::try_from(slot).unwrap_or(usize::MAX);
        if slot_index < active_slots || slot_index >= total_slots {
            if existing_slot.is_none() {
                cache.recycle_state_slot(slot);
            }
            return Err(EngineError::Backend(format!(
                "prefix staging slot {slot} is outside prefix slot range {active_slots}..{total_slots}"
            )));
        }
        let copy_result = model
        .copy_state_slot(context, stream, active_slot, slot_index)
        .map_err(EngineError::Model)
        .and_then(|()| {
            if let Some(draft) = draft {
                draft
                    .copy_slot(context, stream, active_slot, slot_index)
                    .map_err(super::draft::runtime_error)?;
                let context_end = draft.context_end(slot_index);
                if context_end != Some(boundary_tokens) {
                    return Err(EngineError::Backend(format!(
                        "dflash2 staging slot {slot} context end {context_end:?} does not match boundary {boundary_tokens}"
                    )));
                }
            }
            Ok(())
        });
        if let Err(error) = copy_result {
            if existing_slot.is_none() {
                cache.recycle_state_slot(slot);
            }
            return Err(error);
        }
        let runtime = sequences.get_mut(&active_slot).ok_or_else(|| {
            EngineError::Backend(format!(
                "prefix runtime for active slot {active_slot} is missing"
            ))
        })?;
        runtime.staging = Some(PrefixStaging {
            slot,
            boundary_tokens,
            boundary_hash,
        });
        Ok(())
    }
}

pub(super) fn publish_prefix_sequence(
    pool: &mut PagedKvPool,
    cache: &mut HybridPrefixCache,
    sequences: &mut HashMap<usize, PrefixSequenceState>,
    sequence: &ActiveSequence,
    active_slot: usize,
) {
    pool.commit_prefix_blocks(sequence.seq_id, &sequence.kv_tokens);
    let runtime = sequences.remove(&active_slot);
    let block_size = pool.block_size();
    if let Some(runtime) = runtime
        && let Some(staging) = runtime.staging
    {
        let boundary = staging.boundary_tokens;
        let hash = staging.boundary_hash;
        let publishable = boundary > runtime.matched_tokens
            && boundary.is_multiple_of(block_size)
            && runtime.parent_hash.is_none_or(|parent| parent != hash)
            && pool.contains_prefix_hash(hash);
        let anchored = if publishable {
            pool.has_state_anchor(hash) || pool.attach_state_anchor(hash)
        } else {
            false
        };
        if anchored {
            cache.insert_checkpoint_with_meta(
                hash,
                boundary,
                HybridStateKind::StateSlot(staging.slot),
                CheckpointTier::Endpoint,
                false,
                boundary,
            );
            let owned = matches!(
                cache.get(hash).map(|entry| &entry.state),
                Some(HybridStateKind::StateSlot(slot)) if *slot == staging.slot
            );
            if owned {
                if runtime.session_id != 0 {
                    cache.record_session_checkpoint(runtime.session_id, hash);
                }
                if let Some(parent) = runtime.parent_hash
                    && parent != hash
                {
                    cache.mark_parent_extended(parent, hash);
                }
            } else {
                if !cache.contains(hash) {
                    let _ = pool.forget_state_anchor(hash);
                }
                cache.recycle_state_slot(staging.slot);
            }
        } else {
            cache.recycle_state_slot(staging.slot);
        }
    }
    let _ = cache.detach_evicted_units(pool);
    let _ = cache.sync_evictions(pool);
    pool.free_sequence(sequence.seq_id);
}

pub(super) fn discard_prefix_runtime(
    cache: &mut HybridPrefixCache,
    sequences: &mut HashMap<usize, PrefixSequenceState>,
    active_slot: usize,
) {
    if let Some(runtime) = sequences.remove(&active_slot)
        && let Some(staging) = runtime.staging
    {
        cache.recycle_state_slot(staging.slot);
    }
}
