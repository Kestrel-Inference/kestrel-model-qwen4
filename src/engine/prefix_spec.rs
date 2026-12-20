// SPDX-License-Identifier: Apache-2.0

//! Prefix-cache-aware DFlash2 speculative verify loop for Qwen4. Verify rounds
//! are capped at the next target KV block boundary so every full block can
//! stage an exact target+draft state snapshot; tracked KV tokens and staging
//! slots follow the same publish lifecycle as the non-speculative path.

use std::collections::HashMap;

use crate::qwen4::{DFlash2Draft, DraftBlockProposal, Qwen4ForwardInput, Qwen4Model};
use kestrel_backend::{Buffer, Context, Stream};
use kestrel_kv::{HybridPrefixCache, PagedKvPool};
use kestrel_plan::ExecutionPlan;

use super::engine::Qwen4Engine;
use super::generate::build_block_table_into;
use super::prefix::{PrefixSequenceState, snapshot_sequence_boundary, token_to_i32};
use super::speculative::{append_taps, constrain_verify_tokens, record_emitted};
use kestrel_engine::batch::{ActiveSequence, BatchState, checked_u32, kv_error};
use kestrel_engine::sampling::SampleScratch;
use kestrel_engine::spec_sampling::{
    SpeculativeVerifyOutcome, fill_proposal_uniforms, read_logits_rows, verify_speculative_rows,
};
use kestrel_engine::types::{EngineError, FinishReason, SpecDecodeStats};

impl Qwen4Engine {
    pub(super) fn run_prefix_speculative_decode<F>(
        &mut self,
        state: &mut BatchState,
        active_slots: &mut Vec<usize>,
        sample_scratch: &mut SampleScratch,
        on_token: &mut F,
    ) -> Result<(), EngineError>
    where
        F: FnMut(usize, u32),
    {
        while !state.active.is_empty() {
            if active_slots.len() != state.active.len() {
                return Err(EngineError::Backend(format!(
                    "Qwen4 prefix speculative decode has {} sequences but {} state slots",
                    state.active.len(),
                    active_slots.len()
                )));
            }
            let mut sequence = state.active.remove(0);
            let slot = active_slots.remove(0);
            let result = {
                let Self {
                    context,
                    stream,
                    model,
                    pool,
                    plan,
                    draft,
                    spec_stats,
                    prefix_cache,
                    prefix_sequences,
                    ..
                } = self;
                let draft = draft.as_mut().ok_or_else(|| {
                    EngineError::Backend("dflash2 draft is not loaded".to_string())
                })?;
                let cache = prefix_cache.as_mut().ok_or_else(|| {
                    EngineError::Backend("prefix cache is not initialized".to_string())
                })?;
                let block_size = pool.block_size();
                let mut runner = PrefixSpecRunner {
                    context,
                    stream,
                    model,
                    pool,
                    plan,
                    draft,
                    stats: spec_stats,
                    max_blocks_per_seq: state.max_blocks_per_seq,
                    cache,
                    sequences: prefix_sequences,
                    block_size,
                    sample_scratch: &mut *sample_scratch,
                };
                runner.run_sequence(&mut sequence, slot, on_token)
            };
            match result {
                Ok(reason) => {
                    let request_index = sequence.request_index;
                    state.finish_reasons[request_index] = Some(reason);
                    state.generated[request_index] = std::mem::take(&mut sequence.output);
                    self.publish_prefix_sequence(&sequence, slot);
                }
                Err(error) => {
                    self.discard_prefix_sequence(slot);
                    self.pool.free_sequence(sequence.seq_id);
                    return Err(error);
                }
            }
        }
        Ok(())
    }
}

struct PrefixSpecRunner<'a> {
    context: &'a Context,
    stream: &'a Stream,
    model: &'a mut Qwen4Model,
    pool: &'a mut PagedKvPool,
    plan: &'a ExecutionPlan,
    draft: &'a mut DFlash2Draft,
    stats: &'a mut SpecDecodeStats,
    max_blocks_per_seq: usize,
    cache: &'a mut HybridPrefixCache,
    sequences: &'a mut HashMap<usize, PrefixSequenceState>,
    block_size: usize,
    sample_scratch: &'a mut SampleScratch,
}

impl PrefixSpecRunner<'_> {
    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    fn forward_sequence(
        &mut self,
        sequence: &mut ActiveSequence,
        slot: usize,
        token_ids: &[u32],
        old_kv_len: usize,
        slots: &[i32],
        query_len: usize,
        positions: &mut Vec<u32>,
        block_table: &mut Vec<i32>,
    ) -> Result<crate::qwen4::Qwen4ForwardOutput, EngineError> {
        let new_len = old_kv_len + query_len;
        positions.clear();
        for position in old_kv_len..new_len {
            positions.push(checked_u32(position, "Qwen4 verify position")?);
        }
        if slots.len() != query_len {
            return Err(EngineError::Kv(format!(
                "sequence {} allocated {} slots for {query_len} verify tokens",
                sequence.seq_id,
                slots.len()
            )));
        }
        let seq_len = checked_u32(new_len, "Qwen4 verify sequence length")?;
        let query_len_u32 = checked_u32(query_len, "Qwen4 verify query length")?;
        let slot_u32 = checked_u32(slot, "Qwen4 state slot")?;
        build_block_table_into(
            self.pool,
            &[sequence.seq_id],
            self.max_blocks_per_seq,
            block_table,
        )?;
        let input = Qwen4ForwardInput {
            token_ids,
            positions: positions.as_slice(),
            slot_mapping: slots,
            block_table: block_table.as_slice(),
            max_blocks_per_seq: self.max_blocks_per_seq,
            seq_lens: std::slice::from_ref(&seq_len),
            query_lens: std::slice::from_ref(&query_len_u32),
            seq_slots: std::slice::from_ref(&slot_u32),
        };
        let output = self.model.forward(self.context, self.stream, &input)?;
        Ok(output)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    fn sample_target(
        &mut self,
        sequence: &ActiveSequence,
        logits: &Buffer,
        logits_dtype: u32,
        rows: usize,
        vocab: usize,
        output_len: usize,
        tokens: &mut Vec<u32>,
    ) -> Result<(), EngineError> {
        let seed = sequence.sampling.seed.wrapping_add(output_len as u64);
        let sampled = self.sample_scratch.sample_repeated(
            self.context,
            self.stream,
            logits,
            logits_dtype,
            rows,
            vocab,
            sequence.sampling.temperature,
            sequence.sampling.top_p,
            sequence.sampling.top_k,
            sequence.sampling.min_p,
            seed,
        )?;
        if sampled.len() != rows {
            return Err(EngineError::Backend(format!(
                "sample returned {} tokens for {rows} verify rows",
                sampled.len()
            )));
        }
        tokens.clear();
        tokens.extend_from_slice(sampled);
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    fn verify_exact(
        &self,
        sequence: &ActiveSequence,
        logits: &Buffer,
        logits_dtype: u32,
        vocab: usize,
        verify_len: usize,
        output_len: usize,
        proposal: &DraftBlockProposal,
    ) -> Result<SpeculativeVerifyOutcome, EngineError> {
        let rows = read_logits_rows(
            self.context,
            self.stream,
            logits,
            logits_dtype,
            verify_len,
            vocab,
        )?;
        verify_speculative_rows(
            &rows,
            verify_len,
            vocab,
            &sequence.sampling,
            &sequence.thinking_state,
            sequence.thinking_budget,
            sequence.sampling.seed,
            output_len,
            &proposal.proposals,
            &proposal.candidate_ids,
            &proposal.q_probs,
            proposal.top_k,
        )
    }

    fn apply_taps(
        &mut self,
        slot: usize,
        rows: usize,
        start_position: usize,
    ) -> Result<(), EngineError> {
        append_taps(
            self.context,
            self.stream,
            &*self.model,
            &mut *self.draft,
            slot,
            rows,
            start_position,
        )
    }

    fn snapshot_if_boundary(
        &mut self,
        sequence: &ActiveSequence,
        slot: usize,
        boundary_tokens: usize,
    ) -> Result<(), EngineError> {
        if self.block_size == 0 || !boundary_tokens.is_multiple_of(self.block_size) {
            return Ok(());
        }
        snapshot_sequence_boundary(
            self.context,
            self.stream,
            &mut *self.model,
            Some(&mut *self.draft),
            self.block_size,
            &mut *self.cache,
            &mut *self.pool,
            &mut *self.sequences,
            slot,
            boundary_tokens,
            &sequence.kv_tokens,
        )
    }

    fn run_sequence<F>(
        &mut self,
        sequence: &mut ActiveSequence,
        slot: usize,
        on_token: &mut F,
    ) -> Result<FinishReason, EngineError>
    where
        F: FnMut(usize, u32),
    {
        let request_index = sequence.request_index;
        let mut target_tokens = Vec::new();
        let mut positions = Vec::new();
        let mut block_table = Vec::new();
        let mut verify_tokens = Vec::new();
        let mut uniforms = Vec::new();
        loop {
            let anchor = sequence.pending_token.ok_or_else(|| {
                EngineError::Backend(format!(
                    "active sequence {} has no pending token",
                    sequence.seq_id
                ))
            })?;
            let old_kv_len = sequence.kv_len;
            if sequence.kv_tokens.len() != old_kv_len {
                return Err(EngineError::Backend(format!(
                    "sequence {} tracked {} tokens for kv_len {old_kv_len}",
                    sequence.seq_id,
                    sequence.kv_tokens.len()
                )));
            }
            if old_kv_len >= self.plan.max_context {
                return Err(EngineError::Backend(format!(
                    "sequence {} position {old_kv_len} exceeds max_context {}",
                    sequence.seq_id, self.plan.max_context
                )));
            }
            if self.block_size == 0 {
                return Err(EngineError::Backend(
                    "Qwen4 prefix cache requires a positive block size".to_string(),
                ));
            }
            let draft_block = self.draft.config().block_size;
            let boundary = old_kv_len
                .checked_div(self.block_size)
                .and_then(|blocks| blocks.checked_add(1))
                .and_then(|blocks| blocks.checked_mul(self.block_size))
                .ok_or_else(|| {
                    EngineError::Backend("Qwen4 next block boundary overflows".to_string())
                })?;
            let boundary_room = boundary.checked_sub(old_kv_len).ok_or_else(|| {
                EngineError::Backend("Qwen4 block boundary room underflows".to_string())
            })?;
            let verify_len = draft_block
                .min(self.plan.max_context - old_kv_len)
                .min(boundary_room);
            if verify_len == 0 {
                return Err(EngineError::Backend(
                    "Qwen4 verify length must be positive".to_string(),
                ));
            }
            let proposal_rows = draft_block.checked_sub(1).ok_or_else(|| {
                EngineError::Backend("dflash2 block_size must be at least 2".to_string())
            })?;
            let temperature = sequence.sampling.temperature;
            if temperature > 0.0 {
                fill_proposal_uniforms(
                    sequence.sampling.seed,
                    sequence.output.len(),
                    proposal_rows,
                    &mut uniforms,
                );
            } else {
                uniforms.clear();
            }
            let proposal_block = {
                let embed = self.model.embedding_weight();
                let lm_head = self.model.lm_head_weight();
                let uniforms = (temperature > 0.0).then_some(uniforms.as_slice());
                self.draft
                    .propose_block(
                        self.context,
                        self.stream,
                        slot,
                        anchor,
                        old_kv_len,
                        embed,
                        lm_head,
                        temperature.max(0.0),
                        uniforms,
                    )
                    .map_err(EngineError::Model)?
            };
            if proposal_block.proposals.len() != proposal_rows {
                return Err(EngineError::Backend(format!(
                    "dflash2 returned {} proposals for {proposal_rows} block rows",
                    proposal_block.proposals.len()
                )));
            }
            let proposals = proposal_block.proposals.as_slice();
            verify_tokens.clear();
            verify_tokens.push(anchor);
            verify_tokens.extend_from_slice(&proposals[..verify_len - 1]);
            self.stats.draft_rounds += 1;
            self.stats.draft_proposed += (verify_len - 1) as u64;
            self.stats.verified_tokens += verify_len as u64;

            self.model
                .snapshot_state_slot(self.context, self.stream, slot)?;
            let slots = self
                .pool
                .append_slots(sequence.seq_id, verify_len)
                .map_err(kv_error)?;
            if slots.len() != verify_len {
                return Err(EngineError::Kv(format!(
                    "sequence {} allocated {} slots for {verify_len} verify tokens",
                    sequence.seq_id,
                    slots.len()
                )));
            }
            let _ = self.cache.sync_evictions(self.pool);
            let output = self.forward_sequence(
                sequence,
                slot,
                &verify_tokens,
                old_kv_len,
                &slots,
                verify_len,
                &mut positions,
                &mut block_table,
            )?;
            if output.rows != verify_len {
                return Err(EngineError::Backend(format!(
                    "Qwen4 verify returned {} logit rows for {verify_len} tokens",
                    output.rows
                )));
            }
            if output.vocab_size != self.model.config().vocab_size {
                return Err(EngineError::Backend(format!(
                    "Qwen4 verify returned vocab {} but model vocab is {}",
                    output.vocab_size,
                    self.model.config().vocab_size
                )));
            }
            if output.logits_dtype != self.model.compute_dtype() {
                return Err(EngineError::Backend(format!(
                    "Qwen4 verify returned logits dtype {} but model compute dtype is {}",
                    output.logits_dtype,
                    self.model.compute_dtype()
                )));
            }
            let output_len = sequence.output.len();
            let (accepted, final_token) = if temperature > 0.0 {
                let outcome = self.verify_exact(
                    sequence,
                    &output.logits,
                    output.logits_dtype,
                    output.vocab_size,
                    verify_len,
                    output_len,
                    &proposal_block,
                )?;
                (outcome.accepted, outcome.output_token)
            } else {
                self.sample_target(
                    sequence,
                    &output.logits,
                    output.logits_dtype,
                    verify_len,
                    output.vocab_size,
                    output_len,
                    &mut target_tokens,
                )?;
                constrain_verify_tokens(sequence, &mut target_tokens);
                let mut accepted = 0usize;
                while accepted < verify_len - 1 && target_tokens[accepted] == proposals[accepted] {
                    accepted += 1;
                }
                let final_token = if accepted == verify_len - 1 {
                    target_tokens[verify_len - 1]
                } else {
                    target_tokens[accepted]
                };
                (accepted, final_token)
            };
            self.stats.draft_accepted += accepted as u64;
            self.stats.trimmed_tokens += ((verify_len - 1) - accepted) as u64;
            if accepted == verify_len - 1 {
                self.apply_taps(slot, verify_len, old_kv_len)?;
                let new_kv_len = old_kv_len + verify_len;
                sequence.kv_len = new_kv_len;
                append_kv_tokens(sequence, &verify_tokens)?;
                self.snapshot_if_boundary(sequence, slot, new_kv_len)?;
                for &proposal in proposals.iter().take(accepted) {
                    if let Some(reason) =
                        record_emitted(sequence, request_index, proposal, on_token, self.stats)
                    {
                        return Ok(reason);
                    }
                }
                let bonus = final_token;
                if let Some(reason) =
                    record_emitted(sequence, request_index, bonus, on_token, self.stats)
                {
                    return Ok(reason);
                }
            } else {
                let correction = final_token;
                let prefix_len = accepted + 1;
                let prefix_tokens = &verify_tokens[..prefix_len];
                self.model
                    .restore_state_slot(self.context, self.stream, slot)?;
                self.pool.rollback_seq_len(sequence.seq_id, old_kv_len);
                let slots = self
                    .pool
                    .append_slots(sequence.seq_id, prefix_len)
                    .map_err(kv_error)?;
                if slots.len() != prefix_len {
                    return Err(EngineError::Kv(format!(
                        "sequence {} allocated {} slots for {prefix_len} rollback verify tokens",
                        sequence.seq_id,
                        slots.len()
                    )));
                }
                let _ = self.cache.sync_evictions(self.pool);
                let redone = self.forward_sequence(
                    sequence,
                    slot,
                    prefix_tokens,
                    old_kv_len,
                    &slots,
                    prefix_len,
                    &mut positions,
                    &mut block_table,
                )?;
                if redone.rows != prefix_len {
                    return Err(EngineError::Backend(format!(
                        "Qwen4 rollback verify returned {} logit rows for {prefix_len} tokens",
                        redone.rows
                    )));
                }
                self.apply_taps(slot, prefix_len, old_kv_len)?;
                let new_kv_len = old_kv_len + prefix_len;
                sequence.kv_len = new_kv_len;
                append_kv_tokens(sequence, prefix_tokens)?;
                self.snapshot_if_boundary(sequence, slot, new_kv_len)?;
                for &proposal in proposals.iter().take(accepted) {
                    if let Some(reason) =
                        record_emitted(sequence, request_index, proposal, on_token, self.stats)
                    {
                        return Ok(reason);
                    }
                }
                if let Some(reason) =
                    record_emitted(sequence, request_index, correction, on_token, self.stats)
                {
                    return Ok(reason);
                }
            }
        }
    }
}

fn append_kv_tokens(sequence: &mut ActiveSequence, tokens: &[u32]) -> Result<(), EngineError> {
    for &token in tokens {
        sequence.kv_tokens.push(token_to_i32(token)?);
    }
    if sequence.kv_tokens.len() != sequence.kv_len {
        return Err(EngineError::Backend(format!(
            "sequence {} tracked {} tokens for kv_len {}",
            sequence.seq_id,
            sequence.kv_tokens.len(),
            sequence.kv_len
        )));
    }
    Ok(())
}
