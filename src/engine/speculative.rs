// SPDX-License-Identifier: Apache-2.0

//! DFlash2 speculative verify loop for Qwen4: 8-token block drafting,
//! target multi-token verification, greedy/sampling acceptance, and
//! KV/recurrent-state rollback on rejected proposals.

use crate::qwen4::{DFlash2Draft, DraftBlockProposal, Qwen4ForwardInput, Qwen4Model};
use kestrel_backend::{Context, Stream};
use kestrel_kv::PagedKvPool;
use kestrel_plan::ExecutionPlan;

use super::engine::Qwen4Engine;
use super::generate::build_block_table_into;
use kestrel_engine::batch::{ActiveSequence, BatchState, checked_u32, kv_error};
use kestrel_engine::sampling::SampleScratch;
use kestrel_engine::spec_sampling::{
    SpeculativeVerifyOutcome, fill_proposal_uniforms, read_logits_rows, verify_speculative_rows,
};
use kestrel_engine::thinking::ThinkingState;
use kestrel_engine::types::{EngineError, FinishReason, SpecDecodeStats};

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn record_emitted<F>(
    sequence: &mut ActiveSequence,
    request_index: usize,
    token: u32,
    on_token: &mut F,
    stats: &mut SpecDecodeStats,
) -> Option<FinishReason>
where
    F: FnMut(usize, u32),
{
    on_token(request_index, token);
    stats.delivered_tokens += 1;
    sequence.record_token(token)
}

pub(super) fn constrain_verify_tokens(sequence: &ActiveSequence, tokens: &mut [u32]) {
    let mut thinking = sequence.thinking_state;
    for token in tokens.iter_mut() {
        *token = ThinkingState::constrain_step(sequence.thinking_budget, &mut thinking, *token);
    }
}

pub(super) fn append_taps(
    context: &Context,
    stream: &Stream,
    model: &Qwen4Model,
    draft: &mut DFlash2Draft,
    slot: usize,
    rows: usize,
    start_position: usize,
) -> Result<(), EngineError> {
    let taps = model
        .last_taps()
        .ok_or_else(|| EngineError::Backend("Qwen4 tap capture is not active".to_string()))?;
    if taps.rows != rows {
        return Err(EngineError::Backend(format!(
            "Qwen4 taps contain {} rows for {rows} tokens",
            taps.rows
        )));
    }
    draft
        .append_context_taps(context, stream, slot, &taps, 0, rows, start_position)
        .map_err(EngineError::Model)
}

impl Qwen4Engine {
    pub(super) fn ingest_prefill_taps(
        &mut self,
        active: &[ActiveSequence],
        active_slots: &[usize],
        query_lens: &[u32],
    ) -> Result<(), EngineError> {
        if active.len() != query_lens.len() || active.len() != active_slots.len() {
            return Err(EngineError::Backend(format!(
                "Qwen4 prefill tap ingestion has {} active sequences, {} state slots and {} query lengths",
                active.len(),
                active_slots.len(),
                query_lens.len()
            )));
        }
        let Self {
            context,
            stream,
            model,
            draft,
            ..
        } = self;
        let draft = draft
            .as_mut()
            .ok_or_else(|| EngineError::Backend("dflash2 draft is not loaded".to_string()))?;
        let taps = model
            .last_taps()
            .ok_or_else(|| EngineError::Backend("Qwen4 tap capture is not active".to_string()))?;
        let mut offset = 0usize;
        for (index, sequence) in active.iter().enumerate() {
            let len = usize::try_from(query_lens[index]).map_err(|_| {
                EngineError::InvalidArgument("prefill query length exceeds usize".to_string())
            })?;
            if sequence.kv_len != len {
                return Err(EngineError::Backend(format!(
                    "Qwen4 prefill sequence {} has kv_len {} for query length {len}",
                    sequence.seq_id, sequence.kv_len
                )));
            }
            draft
                .append_context_taps(context, stream, active_slots[index], &taps, offset, len, 0)
                .map_err(EngineError::Model)?;
            offset += len;
        }
        if offset != taps.rows {
            return Err(EngineError::Backend(format!(
                "Qwen4 prefill tap ingestion covered {offset} rows but taps contain {} rows",
                taps.rows
            )));
        }
        Ok(())
    }

    pub(super) fn run_speculative_decode<F>(
        &mut self,
        state: &mut BatchState,
        active_slots: &mut Vec<usize>,
        sample_scratch: &mut SampleScratch,
        on_token: &mut F,
    ) -> Result<(), EngineError>
    where
        F: FnMut(usize, u32),
    {
        let Self {
            context,
            stream,
            model,
            pool,
            plan,
            draft,
            spec_stats,
            ..
        } = self;
        let draft = draft
            .as_mut()
            .ok_or_else(|| EngineError::Backend("dflash2 draft is not loaded".to_string()))?;
        while !state.active.is_empty() {
            let mut sequence = state.active.remove(0);
            let slot = active_slots.remove(0);
            let mut runner = SpecRunner {
                context,
                stream,
                model,
                pool,
                plan,
                draft,
                stats: spec_stats,
                max_blocks_per_seq: state.max_blocks_per_seq,
                sample_scratch: &mut *sample_scratch,
            };
            let result = runner.run_sequence(&mut sequence, slot, on_token);
            match result {
                Ok(reason) => {
                    let request_index = sequence.request_index;
                    state.finish_reasons[request_index] = Some(reason);
                    state.generated[request_index] = std::mem::take(&mut sequence.output);
                    pool.free_sequence(sequence.seq_id);
                }
                Err(error) => {
                    pool.free_sequence(sequence.seq_id);
                    return Err(error);
                }
            }
        }
        Ok(())
    }
}

struct SpecRunner<'a> {
    context: &'a Context,
    stream: &'a Stream,
    model: &'a mut Qwen4Model,
    pool: &'a mut PagedKvPool,
    plan: &'a ExecutionPlan,
    draft: &'a mut DFlash2Draft,
    stats: &'a mut SpecDecodeStats,
    max_blocks_per_seq: usize,
    sample_scratch: &'a mut SampleScratch,
}

impl SpecRunner<'_> {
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
        logits: &kestrel_backend::Buffer,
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
        logits: &kestrel_backend::Buffer,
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
            if old_kv_len >= self.plan.max_context {
                return Err(EngineError::Backend(format!(
                    "sequence {} position {old_kv_len} exceeds max_context {}",
                    sequence.seq_id, self.plan.max_context
                )));
            }
            let block_size = self.draft.config().block_size;
            let verify_len = block_size.min(self.plan.max_context - old_kv_len);
            let proposal_rows = block_size.checked_sub(1).ok_or_else(|| {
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
                append_taps(
                    self.context,
                    self.stream,
                    self.model,
                    self.draft,
                    slot,
                    verify_len,
                    old_kv_len,
                )?;
                sequence.kv_len = old_kv_len + verify_len;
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
                let _discarded = self.forward_sequence(
                    sequence,
                    slot,
                    prefix_tokens,
                    old_kv_len,
                    &slots,
                    prefix_len,
                    &mut positions,
                    &mut block_table,
                )?;
                append_taps(
                    self.context,
                    self.stream,
                    self.model,
                    self.draft,
                    slot,
                    prefix_len,
                    old_kv_len,
                )?;
                sequence.kv_len = old_kv_len + prefix_len;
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

#[cfg(test)]
mod tests {
    use super::fill_proposal_uniforms;

    #[test]
    fn fill_proposal_uniforms_is_deterministic_and_reuses_storage() {
        let seed = 0x1234_5678_9ABC_DEF0u64;
        let output_len = 5usize;
        let mut uniforms = vec![-1.0; 4];
        fill_proposal_uniforms(seed, output_len, 3, &mut uniforms);
        assert_eq!(uniforms.len(), 3);
        for (row, value) in uniforms.iter().enumerate() {
            assert_eq!(
                *value,
                kestrel_engine::spec_sampling::proposal_uniform(seed, output_len, row)
            );
            assert!((0.0..1.0).contains(value));
        }
        fill_proposal_uniforms(seed, output_len, 1, &mut uniforms);
        assert_eq!(uniforms.len(), 1);
    }
}
