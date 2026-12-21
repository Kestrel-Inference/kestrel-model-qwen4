// SPDX-License-Identifier: Apache-2.0

//! Speculative verification, rollback and optional prefix snapshots.

use super::engine::Qwen4Engine;
use super::generate::build_block_table_into;
use super::prefix::token_to_i32;
use crate::qwen4::{DraftBlockProposal, Qwen4ForwardInput, Qwen4ForwardOutput};
use kestrel_engine::batch::{ActiveSequence, BatchState, checked_u32, kv_error};
use kestrel_engine::sampling::SampleScratch;
use kestrel_engine::spec_sampling::{
    fill_proposal_uniforms, read_logits_rows, verify_speculative_rows,
};
use kestrel_engine::thinking::ThinkingState;
use kestrel_engine::types::{EngineError, FinishReason};

fn constrain_verify_tokens(sequence: &ActiveSequence, tokens: &mut [u32]) {
    let mut thinking = sequence.thinking_state;
    for token in tokens.iter_mut() {
        *token = ThinkingState::constrain_step(sequence.thinking_budget, &mut thinking, *token);
    }
}

impl Qwen4Engine {
    pub(super) fn append_taps(
        &mut self,
        slot: usize,
        rows: usize,
        start_position: usize,
    ) -> Result<(), EngineError> {
        let draft = self
            .draft
            .as_mut()
            .ok_or_else(|| EngineError::Backend("dflash2 draft is not loaded".into()))?;
        let taps = self
            .model
            .last_taps()
            .ok_or_else(|| EngineError::Backend("Qwen4 tap capture is not active".to_string()))?;
        if taps.rows != rows {
            return Err(EngineError::Backend(format!(
                "Qwen4 taps contain {} rows for {rows} tokens",
                taps.rows
            )));
        }
        draft
            .append_context_taps(
                &self.context,
                &self.stream,
                slot,
                &taps,
                0,
                rows,
                start_position,
            )
            .map_err(super::draft::runtime_error)
    }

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
                .map_err(super::draft::runtime_error)?;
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
        if active_slots.len() != state.active.len() {
            return Err(EngineError::Backend(format!(
                "Qwen4 speculative decode has {} sequences but {} state slots",
                state.active.len(),
                active_slots.len()
            )));
        }
        let mut work = VerifyScratch::default();
        for (index, (sequence, &slot)) in
            state.active.iter_mut().zip(active_slots.iter()).enumerate()
        {
            let mut runner = SpecRunner {
                engine: self,
                slot,
                max_blocks_per_seq: state.max_blocks_per_seq,
                sample_scratch,
                work: &mut work,
            };
            match runner.run_sequence(sequence, on_token) {
                Ok(reason) => {
                    let request = sequence.request_index;
                    state.finish_reasons[request] = Some(reason);
                    state.generated[request] = std::mem::take(&mut sequence.output);
                    self.publish_prefix_sequence(sequence, slot);
                }
                Err(error) => {
                    self.discard_prefix_sequence(slot);
                    self.pool.free_sequence(sequence.seq_id);
                    state.active.drain(..=index);
                    active_slots.drain(..=index);
                    return Err(error);
                }
            }
        }
        state.active.clear();
        active_slots.clear();
        Ok(())
    }
}

#[derive(Default)]
struct VerifyScratch {
    uniforms: Vec<f32>,
    tokens: Vec<u32>,
    positions: Vec<u32>,
    block_table: Vec<i32>,
    target: Vec<u32>,
}

struct SpecRunner<'a> {
    engine: &'a mut Qwen4Engine,
    slot: usize,
    max_blocks_per_seq: usize,
    sample_scratch: &'a mut SampleScratch,
    work: &'a mut VerifyScratch,
}

fn verification_len(
    position: usize,
    max_context: usize,
    draft_block: usize,
    prefix_block: Option<usize>,
) -> Result<usize, EngineError> {
    if position >= max_context || draft_block < 2 {
        return Err(EngineError::Backend(format!(
            "invalid verification at position {position} with max_context {max_context} and draft block {draft_block}"
        )));
    }
    let rows = draft_block.min(max_context - position);
    match prefix_block {
        None => Ok(rows),
        Some(0) => Err(EngineError::Backend(
            "prefix block size must be positive".into(),
        )),
        Some(block) => Ok(rows.min(block - position % block)),
    }
}

impl SpecRunner<'_> {
    fn prepare(&mut self, sequence: &ActiveSequence) -> Result<DraftBlockProposal, EngineError> {
        let anchor = sequence.pending_token.ok_or_else(|| {
            EngineError::Backend(format!(
                "active sequence {} has no pending token",
                sequence.seq_id
            ))
        })?;
        let prefix_block = self
            .engine
            .prefix_active()
            .then(|| self.engine.pool.block_size());
        if prefix_block.is_some() && sequence.kv_tokens.len() != sequence.kv_len {
            return Err(EngineError::Backend(format!(
                "sequence {} tracked {} tokens for kv_len {}",
                sequence.seq_id,
                sequence.kv_tokens.len(),
                sequence.kv_len
            )));
        }
        let draft = self
            .engine
            .draft
            .as_mut()
            .ok_or_else(|| EngineError::Backend("dflash2 draft is not loaded".into()))?;
        let block = draft.config().block_size;
        let len = verification_len(
            sequence.kv_len,
            self.engine.plan.max_context,
            block,
            prefix_block,
        )?;
        let temperature = sequence.sampling.temperature;
        let uniforms = if temperature > 0.0 {
            fill_proposal_uniforms(
                sequence.sampling.seed,
                sequence.output.len(),
                block - 1,
                &mut self.work.uniforms,
            );
            Some(self.work.uniforms.as_slice())
        } else {
            None
        };
        let proposal = draft
            .propose_block(
                &self.engine.context,
                &self.engine.stream,
                self.slot,
                anchor,
                sequence.kv_len,
                self.engine.model.embedding_weight(),
                self.engine.model.lm_head_weight(),
                temperature.max(0.0),
                uniforms,
            )
            .map_err(super::draft::runtime_error)?;
        if proposal.proposals.len() != block - 1 {
            return Err(EngineError::Backend(format!(
                "dflash2 returned {} proposals for {} block rows",
                proposal.proposals.len(),
                block - 1
            )));
        }
        self.work.tokens.clear();
        self.work.tokens.push(anchor);
        self.work
            .tokens
            .extend_from_slice(&proposal.proposals[..len - 1]);
        let stats = &mut self.engine.spec_stats;
        stats.draft_rounds += 1;
        stats.draft_proposed += (len - 1) as u64;
        stats.verified_tokens += len as u64;
        Ok(proposal)
    }

    fn forward_sequence(
        &mut self,
        sequence: &ActiveSequence,
    ) -> Result<Qwen4ForwardOutput, EngineError> {
        let engine = &mut *self.engine;
        let work = &mut *self.work;
        let len = work.tokens.len();
        let end = sequence
            .kv_len
            .checked_add(len)
            .ok_or_else(|| EngineError::Kv("verification length overflows".into()))?;
        let slots = engine
            .pool
            .append_slots(sequence.seq_id, len)
            .map_err(kv_error)?;
        if slots.len() != len {
            return Err(EngineError::Kv(format!(
                "sequence {} allocated {} slots for {len} tokens",
                sequence.seq_id,
                slots.len()
            )));
        }
        if let Some(cache) = &mut engine.prefix_cache {
            let _ = cache.sync_evictions(&mut engine.pool);
        }
        work.positions.clear();
        for position in sequence.kv_len..end {
            work.positions
                .push(checked_u32(position, "Qwen4 verify position")?);
        }
        build_block_table_into(
            &engine.pool,
            &[sequence.seq_id],
            self.max_blocks_per_seq,
            &mut work.block_table,
        )?;
        let input = Qwen4ForwardInput {
            token_ids: &work.tokens,
            positions: &work.positions,
            slot_mapping: &slots,
            block_table: &work.block_table,
            max_blocks_per_seq: self.max_blocks_per_seq,
            seq_lens: &[checked_u32(end, "Qwen4 verify sequence length")?],
            query_lens: &[checked_u32(len, "Qwen4 verify query length")?],
            seq_slots: &[checked_u32(self.slot, "Qwen4 state slot")?],
        };
        let output = engine
            .model
            .forward(&engine.context, &engine.stream, &input)?;
        if output.rows != len
            || output.vocab_size != engine.model.config().vocab_size
            || output.logits_dtype != engine.model.compute_dtype()
        {
            return Err(EngineError::Backend(format!(
                "Qwen4 verify logits {:?} do not match expected {:?}",
                (output.rows, output.vocab_size, output.logits_dtype),
                (
                    len,
                    engine.model.config().vocab_size,
                    engine.model.compute_dtype()
                )
            )));
        }
        Ok(output)
    }

    fn verify(
        &mut self,
        sequence: &ActiveSequence,
        output: Qwen4ForwardOutput,
        proposal: &DraftBlockProposal,
    ) -> Result<(usize, u32), EngineError> {
        let Qwen4ForwardOutput {
            logits,
            logits_dtype,
            rows,
            vocab_size,
        } = output;
        let sampling = &sequence.sampling;
        let output_len = sequence.output.len();
        if sampling.temperature > 0.0 {
            let values = read_logits_rows(
                &self.engine.context,
                &self.engine.stream,
                &logits,
                logits_dtype,
                rows,
                vocab_size,
            )?;
            let outcome = verify_speculative_rows(
                &values,
                rows,
                vocab_size,
                sampling,
                &sequence.thinking_state,
                sequence.thinking_budget,
                sampling.seed,
                output_len,
                &proposal.proposals,
                &proposal.candidate_ids,
                &proposal.q_probs,
                proposal.top_k,
            )?;
            return Ok((outcome.accepted, outcome.output_token));
        }
        let sampled = self.sample_scratch.sample_repeated(
            &self.engine.context,
            &self.engine.stream,
            &logits,
            logits_dtype,
            rows,
            vocab_size,
            sampling.temperature,
            sampling.top_p,
            sampling.top_k,
            sampling.min_p,
            sampling.seed.wrapping_add(output_len as u64),
        )?;
        if sampled.len() != rows {
            return Err(EngineError::Backend(format!(
                "sample returned {} tokens for {rows} verify rows",
                sampled.len()
            )));
        }
        self.work.target.clear();
        self.work.target.extend_from_slice(sampled);
        constrain_verify_tokens(sequence, &mut self.work.target);
        let accepted = self
            .work
            .target
            .iter()
            .zip(&proposal.proposals)
            .take(rows - 1)
            .take_while(|(actual, proposed)| actual == proposed)
            .count();
        Ok((accepted, self.work.target[accepted]))
    }

    fn commit_rows(
        &mut self,
        sequence: &mut ActiveSequence,
        kept: usize,
    ) -> Result<(), EngineError> {
        if kept < self.work.tokens.len() {
            self.engine.model.restore_state_slot(
                &self.engine.context,
                &self.engine.stream,
                self.slot,
            )?;
            self.engine
                .pool
                .rollback_seq_len(sequence.seq_id, sequence.kv_len);
            self.work.tokens.truncate(kept);
            self.forward_sequence(sequence)?;
        }
        self.engine.append_taps(self.slot, kept, sequence.kv_len)?;
        sequence.kv_len += kept;
        if self.engine.prefix_active() {
            for &token in &self.work.tokens {
                sequence.kv_tokens.push(token_to_i32(token)?);
            }
            if sequence
                .kv_len
                .is_multiple_of(self.engine.pool.block_size())
            {
                self.engine.snapshot_prefix_boundary(
                    self.slot,
                    sequence.kv_len,
                    &sequence.kv_tokens,
                )?;
            }
        }
        Ok(())
    }

    fn run_sequence<F>(
        &mut self,
        sequence: &mut ActiveSequence,
        on_token: &mut F,
    ) -> Result<FinishReason, EngineError>
    where
        F: FnMut(usize, u32),
    {
        loop {
            let proposal = self.prepare(sequence)?;
            self.engine.model.snapshot_state_slot(
                &self.engine.context,
                &self.engine.stream,
                self.slot,
            )?;
            let output = self.forward_sequence(sequence)?;
            let (accepted, final_token) = self.verify(sequence, output, &proposal)?;
            let proposed = self.work.tokens.len() - 1;
            if accepted > proposed {
                return Err(EngineError::Backend(
                    "accepted more proposals than verified".into(),
                ));
            }
            self.engine.spec_stats.draft_accepted += accepted as u64;
            self.engine.spec_stats.trimmed_tokens += (proposed - accepted) as u64;
            self.commit_rows(sequence, accepted + 1)?;
            for token in proposal
                .proposals
                .into_iter()
                .take(accepted)
                .chain(std::iter::once(final_token))
            {
                on_token(sequence.request_index, token);
                self.engine.spec_stats.delivered_tokens += 1;
                if let Some(reason) = sequence.record_token(token) {
                    return Ok(reason);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{fill_proposal_uniforms, verification_len};

    #[test]
    fn verify_stops_at_the_next_snapshot_only_with_prefix_caching() {
        assert_eq!(
            verification_len(15, 64, 8, None).expect("valid verify window"),
            8
        );
        assert_eq!(
            verification_len(15, 64, 8, Some(16)).expect("valid verify window"),
            1
        );
        assert_eq!(
            verification_len(16, 64, 8, Some(16)).expect("valid verify window"),
            8
        );
        assert_eq!(
            verification_len(61, 64, 8, Some(16)).expect("valid verify window"),
            3
        );
        assert_eq!(
            verification_len(usize::MAX - 1, usize::MAX, 8, Some(16)).expect("valid verify window"),
            1
        );
        assert!(verification_len(64, 64, 8, None).is_err());
        assert!(verification_len(0, 64, 8, Some(0)).is_err());
        assert!(verification_len(0, 64, 1, None).is_err());
    }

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
