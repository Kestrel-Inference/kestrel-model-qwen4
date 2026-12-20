// SPDX-License-Identifier: Apache-2.0

//! Hybrid prefix caching runtime for Qwen4: state-checkpoint lookup and
//! restoration at admission, checkpoint staging/publishing, telemetry, and the
//! prefix-aware non-speculative decode path.

use crate::qwen4::Qwen4ForwardInput;
use kestrel_kv::{
    HybridCacheTierMetrics, HybridPrefixCache, HybridStateKind, PrefixCacheStats, root_prefix_seed,
};

use super::engine::Qwen4Engine;
use super::generate::{build_block_table_into, fill_state_slots_u32};
pub(super) use super::prefix_state::{
    PrefixPrefillTask, PrefixSequenceState, discard_prefix_runtime, publish_prefix_sequence,
    snapshot_sequence_boundary, validate_prefix_state_config,
};
use kestrel_engine::batch::{
    ActiveSequence, BatchState, assemble_outputs, checked_u32, checked_u64, kv_error, prompt_to_i32,
};
use kestrel_engine::sampling::SampleScratch;
use kestrel_engine::thinking::ThinkingState;
use kestrel_engine::types::{EngineError, FinishReason, GenerateOutput, GenerateRequest};
use kestrel_engine::{KvCapacity, pool_kv_capacity, pool_resident_prefix_tokens};

impl Qwen4Engine {
    pub(super) fn prefix_active(&self) -> bool {
        self.prefix_cache.is_some()
    }

    pub fn prefix_cache_stats(&self) -> Option<PrefixCacheStats> {
        self.prefix_cache.as_ref().map(HybridPrefixCache::stats)
    }

    pub fn prefix_cache_tier_metrics(&self) -> Option<HybridCacheTierMetrics> {
        self.prefix_cache
            .as_ref()
            .map(HybridPrefixCache::tier_metrics)
    }

    /// Current KV pool capacity for the single Qwen4 stage.
    pub fn kv_capacity(&self) -> KvCapacity {
        pool_kv_capacity(&self.pool)
    }

    /// Resident RadixCache prefix estimate for `prompt` (rounded down to full
    /// blocks, leaving at least one uncached token). Does not require a hybrid
    /// state snapshot to be available.
    pub fn resident_prefix_tokens(&self, prompt: &[u32]) -> usize {
        pool_resident_prefix_tokens(&self.pool, prompt)
    }

    pub(super) fn sync_prefix_evictions(&mut self) {
        let Self {
            prefix_cache, pool, ..
        } = self;
        if let Some(cache) = prefix_cache.as_mut() {
            let _ = cache.detach_evicted_units(pool);
            let _ = cache.sync_evictions(pool);
        }
    }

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
            prefix_sequences,
            ..
        } = self;
        let cache = prefix_cache
            .as_mut()
            .ok_or_else(|| EngineError::Backend("prefix cache is not initialized".to_string()))?;
        let block_size = pool.block_size();
        snapshot_sequence_boundary(
            context,
            stream,
            model,
            draft.as_mut(),
            block_size,
            cache,
            pool,
            prefix_sequences,
            active_slot,
            boundary_tokens,
            kv_tokens,
        )
    }

    pub(super) fn publish_prefix_sequence(
        &mut self,
        sequence: &ActiveSequence,
        active_slot: usize,
    ) {
        let Self {
            pool,
            prefix_cache,
            prefix_sequences,
            ..
        } = self;
        if let Some(cache) = prefix_cache.as_mut() {
            publish_prefix_sequence(pool, cache, prefix_sequences, sequence, active_slot);
        } else {
            pool.free_sequence(sequence.seq_id);
        }
    }

    pub(super) fn discard_prefix_sequence(&mut self, active_slot: usize) {
        let Self {
            prefix_cache,
            prefix_sequences,
            ..
        } = self;
        if let Some(cache) = prefix_cache.as_mut() {
            discard_prefix_runtime(cache, prefix_sequences, active_slot);
        } else {
            prefix_sequences.remove(&active_slot);
        }
    }

    pub(super) fn generate_batch_prefix<F>(
        &mut self,
        requests: &[GenerateRequest],
        mut on_token: F,
    ) -> Result<Vec<GenerateOutput>, EngineError>
    where
        F: FnMut(usize, u32),
    {
        let max_blocks_per_seq = self.plan.max_context.div_ceil(self.plan.block_size);
        let compute_dtype = self.model.compute_dtype();
        let mut state = BatchState::new(compute_dtype, max_blocks_per_seq, requests.len());
        let mut active_slots = Vec::with_capacity(requests.len());
        let mut tasks = Vec::with_capacity(requests.len());
        let mut sample_scratch = SampleScratch::default();
        if let Err(error) =
            self.register_prefix_requests(requests, &mut state, &mut active_slots, &mut tasks)
        {
            self.free_active_pools(&state.active);
            return Err(error);
        }
        if state.active.is_empty() {
            return assemble_outputs(state.finish_reasons, state.generated);
        }
        let result = self
            .run_prefix_prefill(
                &mut state,
                &mut active_slots,
                &tasks,
                requests,
                &mut sample_scratch,
                &mut on_token,
            )
            .and_then(|()| {
                if self.draft.is_some() {
                    self.run_prefix_speculative_decode(
                        &mut state,
                        &mut active_slots,
                        &mut sample_scratch,
                        &mut on_token,
                    )
                } else {
                    self.run_prefix_decode(
                        &mut state,
                        &mut active_slots,
                        &mut sample_scratch,
                        &mut on_token,
                    )
                }
            });
        if let Err(error) = result {
            self.free_active_pools(&state.active);
            return Err(error);
        }
        assemble_outputs(state.finish_reasons, state.generated)
    }

    fn register_prefix_requests(
        &mut self,
        requests: &[GenerateRequest],
        state: &mut BatchState,
        active_slots: &mut Vec<usize>,
        tasks: &mut Vec<PrefixPrefillTask>,
    ) -> Result<(), EngineError> {
        for (request_index, request) in requests.iter().enumerate() {
            if request.max_new_tokens == 0 {
                state.finish_reasons[request_index] = Some(FinishReason::Length);
                continue;
            }
            let state_slot = active_slots.len();
            if state_slot >= self.state_slots {
                return Err(EngineError::InvalidArgument(format!(
                    "request count exceeds state slots {}",
                    self.state_slots
                )));
            }
            let (sequence, task) =
                self.register_prefix_request(request_index, request, state_slot)?;
            state.active.push(sequence);
            active_slots.push(state_slot);
            tasks.push(task);
        }
        Ok(())
    }

    fn register_prefix_request(
        &mut self,
        request_index: usize,
        request: &GenerateRequest,
        state_slot: usize,
    ) -> Result<(ActiveSequence, PrefixPrefillTask), EngineError> {
        let prompt_len = request.prompt.len();
        let prompt_i32 = prompt_to_i32(&request.prompt)?;
        let seq_id = checked_u64(request_index + 1, "sequence id")?;
        let block_size = self.pool.block_size();
        let active_slots = self.model.active_state_slots();
        let total_slots = self.model.total_state_slots();
        let resident = self.pool.peek_prefix_hashes(&prompt_i32);
        let hit = {
            let Self {
                prefix_cache, pool, ..
            } = self;
            let cache = prefix_cache.as_mut().ok_or_else(|| {
                EngineError::Backend("prefix cache is not initialized".to_string())
            })?;
            let found = cache.lookup_longest_prefix_mut(pool, &resident).and_then(
                |(matched_blocks, entry)| {
                    let HybridStateKind::StateSlot(slot) = &entry.state else {
                        return None;
                    };
                    if *slot < 0 || matched_blocks == 0 {
                        return None;
                    }
                    let slot_index = usize::try_from(*slot).ok()?;
                    if slot_index < active_slots || slot_index >= total_slots {
                        return None;
                    }
                    if entry.token_count != matched_blocks.checked_mul(block_size)? {
                        return None;
                    }
                    Some((matched_blocks, *slot))
                },
            );
            if let Some((matched_blocks, _)) = found {
                cache.touch_resident_ancestors_fast(&resident, matched_blocks, block_size);
            }
            found
        };
        let mut restored_prefix = None;
        if let Some((matched_blocks, src_slot)) = hit {
            match self
                .pool
                .register_sequence_with_limit(seq_id, &prompt_i32, matched_blocks)
            {
                Ok(matched)
                    if matched.cached_blocks == matched_blocks
                        && matched.cached_tokens == matched_blocks * block_size =>
                {
                    restored_prefix = Some((matched_blocks, src_slot));
                }
                Ok(_) => {
                    self.pool.free_sequence(seq_id);
                }
                Err(error) => return Err(kv_error(error)),
            }
        }
        let mut matched_tokens = 0usize;
        let mut parent_hash = None;
        let mut next_hash_blocks = 0usize;
        let mut last_hash = root_prefix_seed(0);
        if let Some((matched_blocks, src_slot)) = restored_prefix {
            let matched_len = matched_blocks * block_size;
            let copy_result = self
                .model
                .copy_state_slot(
                    &self.context,
                    &self.stream,
                    src_slot as usize,
                    state_slot,
                )
                .map_err(EngineError::Model)
                .and_then(|()| {
                    if let Some(draft) = self.draft.as_mut() {
                        draft
                            .copy_slot(
                                &self.context,
                                &self.stream,
                                src_slot as usize,
                                state_slot,
                            )
                            .map_err(EngineError::Model)?;
                        let context_end = draft.context_end(state_slot);
                        if context_end != Some(matched_len) {
                            return Err(EngineError::Backend(format!(
                                "dflash2 restored slot {state_slot} context end {context_end:?} does not match matched prefix {matched_len}"
                            )));
                        }
                    }
                    Ok(())
                });
            if let Err(error) = copy_result {
                self.pool.free_sequence(seq_id);
                return Err(error);
            }
            let Some(&parent) = resident.get(matched_blocks - 1) else {
                self.pool.free_sequence(seq_id);
                return Err(EngineError::Backend(format!(
                    "prefix cache matched {matched_blocks} blocks without a resident parent hash"
                )));
            };
            matched_tokens = matched_len;
            parent_hash = Some(parent);
            let (hashed_blocks, pool_last_hash) = self
                .pool
                .sequence_last_block_hash(seq_id)
                .unwrap_or((matched_blocks, parent));
            next_hash_blocks = hashed_blocks;
            last_hash = pool_last_hash;
        } else {
            self.pool
                .register_sequence_with_limit(seq_id, &prompt_i32, 0)
                .map_err(kv_error)?;
            if let Err(error) = self
                .model
                .reset_state_slot(&self.context, &self.stream, state_slot)
            {
                self.pool.free_sequence(seq_id);
                return Err(EngineError::Model(error));
            }
            if let Some(draft) = self.draft.as_mut()
                && let Err(error) = draft.reset_slot(state_slot)
            {
                self.pool.free_sequence(seq_id);
                return Err(EngineError::Model(error));
            }
        }
        let suffix_len = match prompt_len.checked_sub(matched_tokens) {
            Some(0) | None => {
                self.pool.free_sequence(seq_id);
                return Err(EngineError::Kv(format!(
                    "prefix cache matched {matched_tokens} tokens for prompt length {prompt_len}"
                )));
            }
            Some(len) => len,
        };
        let slots = match self.pool.append_slots(seq_id, suffix_len) {
            Ok(slots) => slots,
            Err(error) => {
                self.pool.free_sequence(seq_id);
                self.sync_prefix_evictions();
                return Err(kv_error(error));
            }
        };
        if slots.len() != suffix_len {
            let allocated = slots.len();
            self.pool.free_sequence(seq_id);
            self.sync_prefix_evictions();
            return Err(EngineError::Kv(format!(
                "sequence {seq_id} allocated {allocated} slots for {suffix_len} uncached prompt tokens"
            )));
        }
        self.sync_prefix_evictions();
        self.prefix_sequences.insert(
            state_slot,
            PrefixSequenceState {
                matched_tokens,
                session_id: request.session_id,
                parent_hash,
                next_hash_blocks,
                last_hash,
                staging: None,
            },
        );
        let sequence = ActiveSequence {
            request_index,
            seq_id,
            kv_len: prompt_len,
            kv_tokens: prompt_i32,
            pending_token: None,
            output: Vec::new(),
            max_new_tokens: request.max_new_tokens,
            sampling: request.sampling.clone(),
            stop_tokens: request.stop_tokens.clone(),
            thinking_budget: request.thinking_budget,
            thinking_state: ThinkingState::new(request.thinking_budget),
        };
        Ok((
            sequence,
            PrefixPrefillTask {
                active_slot: state_slot,
                suffix_slots: slots,
            },
        ))
    }

    pub(super) fn run_prefix_decode<F>(
        &mut self,
        state: &mut BatchState,
        active_slots: &mut Vec<usize>,
        sample_scratch: &mut SampleScratch,
        on_token: &mut F,
    ) -> Result<(), EngineError>
    where
        F: FnMut(usize, u32),
    {
        let block_size = self.pool.block_size();
        let vocab = self.model.config().vocab_size;
        let mut token_ids = Vec::new();
        let mut token_i32s = Vec::new();
        let mut positions = Vec::new();
        let mut slot_mapping = Vec::new();
        let mut seq_lens = Vec::new();
        let mut query_lens = Vec::new();
        let mut seq_ids = Vec::new();
        let mut seq_slots = Vec::new();
        let mut block_table = Vec::new();
        while !state.active.is_empty() {
            let rows = state.active.len();
            if active_slots.len() != rows {
                return Err(EngineError::Backend(format!(
                    "Qwen4 prefix decode has {rows} active sequences but {} state slots",
                    active_slots.len()
                )));
            }
            token_ids.clear();
            token_i32s.clear();
            positions.clear();
            slot_mapping.clear();
            seq_lens.clear();
            query_lens.clear();
            for seq in state.active.iter_mut() {
                let token = seq.pending_token.ok_or_else(|| {
                    EngineError::Backend(format!(
                        "active sequence {} has no pending token",
                        seq.seq_id
                    ))
                })?;
                let token_i32 = token_to_i32(token)?;
                let slots = self.pool.append_slots(seq.seq_id, 1).map_err(kv_error)?;
                let slot = match slots.as_slice() {
                    [slot] => *slot,
                    other => {
                        return Err(EngineError::Kv(format!(
                            "sequence {} allocated {} slots for 1 decode token",
                            seq.seq_id,
                            other.len()
                        )));
                    }
                };
                let position = checked_u32(seq.kv_len, "decode position")?;
                seq.kv_len += 1;
                let seq_len = checked_u32(seq.kv_len, "decode sequence length")?;
                token_ids.push(token);
                token_i32s.push(token_i32);
                positions.push(position);
                slot_mapping.push(slot);
                seq_lens.push(seq_len);
                query_lens.push(1);
            }
            self.sync_prefix_evictions();
            seq_ids.clear();
            seq_ids.extend(state.active.iter().map(|seq| seq.seq_id));
            fill_state_slots_u32(active_slots, &mut seq_slots)?;
            build_block_table_into(
                &self.pool,
                &seq_ids,
                state.max_blocks_per_seq,
                &mut block_table,
            )?;
            let output = self.forward_decode_last_logits(&Qwen4ForwardInput {
                token_ids: &token_ids,
                positions: &positions,
                slot_mapping: &slot_mapping,
                block_table: &block_table,
                max_blocks_per_seq: state.max_blocks_per_seq,
                seq_lens: &seq_lens,
                query_lens: &query_lens,
                seq_slots: &seq_slots,
            })?;
            if output.rows != rows {
                return Err(EngineError::Backend(format!(
                    "Qwen4 prefix decode returned {} logit rows for {rows} active sequences",
                    output.rows
                )));
            }
            if output.logits_dtype != state.compute_dtype {
                return Err(EngineError::Backend(format!(
                    "Qwen4 logits dtype {} does not match planned compute dtype {}",
                    output.logits_dtype, state.compute_dtype
                )));
            }
            if output.vocab_size != vocab {
                return Err(EngineError::Backend(format!(
                    "Qwen4 prefix decode returned vocab {} but model vocab is {vocab}",
                    output.vocab_size
                )));
            }
            for (seq, token_i32) in state.active.iter_mut().zip(token_i32s.iter().copied()) {
                seq.kv_tokens.push(token_i32);
                if seq.kv_tokens.len() != seq.kv_len {
                    return Err(EngineError::Backend(format!(
                        "sequence {} tracked {} tokens for kv_len {}",
                        seq.seq_id,
                        seq.kv_tokens.len(),
                        seq.kv_len
                    )));
                }
            }
            if block_size > 0 {
                for (index, seq) in state.active.iter().enumerate() {
                    if seq.kv_len.is_multiple_of(block_size) {
                        let slot = active_slots[index];
                        let boundary = seq.kv_len;
                        self.snapshot_prefix_boundary(slot, boundary, &seq.kv_tokens)?;
                    }
                }
            }
            let tokens = {
                let logits = self.model.logits_buffer().ok_or_else(|| {
                    EngineError::Backend("Qwen4 logits buffer is missing".to_string())
                })?;
                sample_scratch.sample_active(
                    &self.context,
                    &self.stream,
                    state.compute_dtype,
                    logits,
                    &state.active,
                    vocab,
                )?
            };
            let BatchState {
                active,
                generated,
                finish_reasons,
                ..
            } = state;
            let mut kept = 0usize;
            for index in 0..active.len() {
                let request_index = active[index].request_index;
                let token = active[index].constrain_token(tokens[index]);
                on_token(request_index, token);
                if let Some(reason) = active[index].record_token(token) {
                    finish_reasons[request_index] = Some(reason);
                    generated[request_index] = std::mem::take(&mut active[index].output);
                    let slot = active_slots[index];
                    self.publish_prefix_sequence(&active[index], slot);
                } else {
                    if kept != index {
                        active.swap(kept, index);
                        active_slots.swap(kept, index);
                    }
                    kept += 1;
                }
            }
            active.truncate(kept);
            active_slots.truncate(kept);
        }
        Ok(())
    }
}

pub(super) fn token_to_i32(token: u32) -> Result<i32, EngineError> {
    i32::try_from(token).map_err(|_| {
        EngineError::InvalidArgument(format!(
            "generated token {token} exceeds i32 range for KV bookkeeping"
        ))
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use crate::engine::Qwen4EngineConfig;
    use crate::engine::prefix_state::{
        PrefixSequenceState, PrefixStaging, discard_prefix_runtime, prefix_blocks_hash,
        publish_prefix_sequence, validate_prefix_state_config,
    };
    use kestrel_engine::batch::ActiveSequence;
    use kestrel_engine::types::{EngineError, SamplingParams};
    use kestrel_kv::{
        CheckpointTier, HybridPrefixCache, HybridStateKind, PagedKvPool, root_prefix_seed,
    };

    fn config_with_slots(max_sequences: usize, prefix_state_slots: usize) -> Qwen4EngineConfig {
        Qwen4EngineConfig {
            max_context: 64,
            max_sequences,
            block_size: 4,
            compute_dtype: None,
            kv_blocks_override: None,
            dflash2_model_dir: None,
            prefill_chunk_tokens: 0,
            prefix_state_slots,
            radix_eviction_policy: Default::default(),
            hybrid_checkpoints_level: Default::default(),
            post_load_vram_reserve_bytes: 0,
            runtime: Default::default(),
        }
    }

    fn active_sequence(seq_id: u64, tokens: Vec<i32>) -> ActiveSequence {
        ActiveSequence {
            request_index: 0,
            seq_id,
            kv_len: tokens.len(),
            kv_tokens: tokens,
            pending_token: None,
            output: Vec::new(),
            max_new_tokens: 1,
            sampling: SamplingParams::greedy(),
            stop_tokens: Vec::new(),
            thinking_budget: None,
            thinking_state: kestrel_engine::thinking::ThinkingState::default(),
        }
    }

    #[test]
    fn validate_prefix_slots_rejects_overflow_and_i32_excess() {
        assert!(validate_prefix_state_config(&config_with_slots(2, 0)).is_ok());
        assert!(validate_prefix_state_config(&config_with_slots(2, 4)).is_ok());
        let overflow = validate_prefix_state_config(&config_with_slots(usize::MAX, 1))
            .expect_err("slot overflow must fail");
        assert!(matches!(overflow, EngineError::InvalidArgument(_)));
        let huge = validate_prefix_state_config(&config_with_slots(2, i32::MAX as usize))
            .expect_err("slots beyond i32 must fail");
        assert!(matches!(huge, EngineError::InvalidArgument(_)));
    }

    #[test]
    fn incremental_block_hash_chain_matches_pool_hashes() {
        let pool = PagedKvPool::new(8, 4, true);
        let tokens: Vec<i32> = (0..20).collect();
        let expected = pool.compute_block_hashes(&tokens);
        let mut next = 0usize;
        let mut last = root_prefix_seed(0);
        let hash4 = prefix_blocks_hash(&tokens, 4, &mut next, &mut last, 4).expect("block 1");
        assert_eq!(next, 1);
        assert_eq!(hash4, expected[0]);
        let hash12 = prefix_blocks_hash(&tokens, 4, &mut next, &mut last, 12).expect("block 3");
        assert_eq!(next, 3);
        assert_eq!(hash12, expected[2]);
        let hash20 = prefix_blocks_hash(&tokens, 4, &mut next, &mut last, 20).expect("block 5");
        assert_eq!(next, 5);
        assert_eq!(hash20, expected[4]);
        assert!(prefix_blocks_hash(&tokens, 4, &mut next, &mut last, 8).is_err());
        assert!(prefix_blocks_hash(&tokens, 4, &mut next, &mut last, 22).is_err());
    }

    #[test]
    fn publish_stages_checkpoint_owns_slot_and_recycles_runtime() {
        let tokens: Vec<i32> = (0..12).collect();
        let mut pool = PagedKvPool::new(8, 4, true);
        pool.register_sequence_with_limit(1, &tokens, 0)
            .expect("register sequence");
        pool.append_slots(1, tokens.len()).expect("append slots");
        let hashes = pool.compute_block_hashes(&tokens);
        let mut cache = HybridPrefixCache::new_state_slots(2, 2);
        let slot = cache
            .alloc_checkpoint_slot_with_tier(CheckpointTier::Endpoint)
            .expect("staging slot");
        assert_eq!(slot, 2);
        let mut sequences = HashMap::new();
        sequences.insert(
            0,
            PrefixSequenceState {
                matched_tokens: 0,
                session_id: 42,
                parent_hash: None,
                next_hash_blocks: 0,
                last_hash: root_prefix_seed(0),
                staging: Some(PrefixStaging {
                    slot,
                    boundary_tokens: 12,
                    boundary_hash: hashes[2],
                }),
            },
        );
        let sequence = active_sequence(1, tokens);
        publish_prefix_sequence(&mut pool, &mut cache, &mut sequences, &sequence, 0);
        assert!(sequences.is_empty());
        assert_eq!(pool.used_blocks(), 0);
        assert!(cache.contains(hashes[2]));
        assert!(pool.has_state_anchor(hashes[2]));
        let entry = cache.get(hashes[2]).expect("published entry");
        assert_eq!(entry.state, HybridStateKind::StateSlot(slot));
        assert_eq!(entry.token_count, 12);
        assert_eq!(entry.session_id, Some(42));
        assert_eq!(cache.free_state_slots(), 1);
    }

    #[test]
    fn publish_recycles_staging_slot_when_hash_is_not_resident() {
        let tokens: Vec<i32> = (0..8).collect();
        let mut pool = PagedKvPool::new(8, 4, true);
        pool.register_sequence_with_limit(1, &tokens, 0)
            .expect("register sequence");
        pool.append_slots(1, tokens.len()).expect("append slots");
        let mut cache = HybridPrefixCache::new_state_slots(2, 2);
        let slot = cache
            .alloc_checkpoint_slot_with_tier(CheckpointTier::Endpoint)
            .expect("staging slot");
        let mut sequences = HashMap::new();
        sequences.insert(
            0,
            PrefixSequenceState {
                matched_tokens: 0,
                session_id: 0,
                parent_hash: None,
                next_hash_blocks: 0,
                last_hash: root_prefix_seed(0),
                staging: Some(PrefixStaging {
                    slot,
                    boundary_tokens: 8,
                    boundary_hash: 0xDEAD_BEEF,
                }),
            },
        );
        let sequence = active_sequence(1, tokens);
        publish_prefix_sequence(&mut pool, &mut cache, &mut sequences, &sequence, 0);
        assert!(sequences.is_empty());
        assert!(cache.is_empty());
        assert_eq!(cache.free_state_slots(), 2);
        assert_eq!(pool.used_blocks(), 0);
    }

    #[test]
    fn discard_recycles_staging_slot() {
        let mut cache = HybridPrefixCache::new_state_slots(2, 1);
        let slot = cache
            .alloc_checkpoint_slot_with_tier(CheckpointTier::Endpoint)
            .expect("staging slot");
        let mut sequences = HashMap::new();
        sequences.insert(
            3,
            PrefixSequenceState {
                matched_tokens: 0,
                session_id: 0,
                parent_hash: None,
                next_hash_blocks: 0,
                last_hash: root_prefix_seed(0),
                staging: Some(PrefixStaging {
                    slot,
                    boundary_tokens: 4,
                    boundary_hash: 7,
                }),
            },
        );
        discard_prefix_runtime(&mut cache, &mut sequences, 3);
        assert!(sequences.is_empty());
        assert_eq!(cache.free_state_slots(), 1);
    }
}
