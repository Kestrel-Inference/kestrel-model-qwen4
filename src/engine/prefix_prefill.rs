// SPDX-License-Identifier: Apache-2.0

//! Prefix-aware Qwen4 prefill: processes only the uncached suffix from
//! `matched_tokens`, snapshots state at the prompt's full-block boundary, keeps
//! DFlash2 context taps aligned to absolute positions, and defers first-token
//! emission/commit until every active sequence has prefilled successfully.

use crate::qwen4::Qwen4ForwardInput;

use super::engine::Qwen4Engine;
use super::generate::build_block_table_into;
use super::prefix::PrefixPrefillTask;
use kestrel_engine::batch::{BatchState, checked_u32};
use kestrel_engine::sampling::SampleScratch;
use kestrel_engine::types::{EngineError, GenerateRequest};

impl Qwen4Engine {
    pub(super) fn run_prefix_prefill<F>(
        &mut self,
        state: &mut BatchState,
        active_slots: &mut Vec<usize>,
        tasks: &[PrefixPrefillTask],
        requests: &[GenerateRequest],
        sample_scratch: &mut SampleScratch,
        on_token: &mut F,
    ) -> Result<(), EngineError>
    where
        F: FnMut(usize, u32),
    {
        let rows = state.active.len();
        if active_slots.len() != rows || tasks.len() != rows {
            return Err(EngineError::Backend(format!(
                "Qwen4 prefix prefill has {rows} active sequences, {} state slots and {} tasks",
                active_slots.len(),
                tasks.len()
            )));
        }
        let block_size = self.pool.block_size();
        if block_size == 0 {
            return Err(EngineError::Backend(
                "Qwen4 prefix prefill requires a positive block size".to_string(),
            ));
        }
        let vocab = self.model.config().vocab_size;
        let chunk_limit = self.prefill_chunk_tokens;
        let mut first_tokens: Vec<Option<u32>> = vec![None; rows];
        let mut positions = Vec::new();
        let mut block_table = Vec::new();
        for index in 0..rows {
            let seq_id = state.active[index].seq_id;
            let request_index = state.active[index].request_index;
            let request = requests.get(request_index).ok_or_else(|| {
                EngineError::Backend(format!(
                    "Qwen4 prefix prefill request index {request_index} is out of range"
                ))
            })?;
            let prompt = request.prompt.as_slice();
            let prompt_len = prompt.len();
            let active_slot = active_slots[index];
            let task = tasks.get(index).ok_or_else(|| {
                EngineError::Backend(format!("Qwen4 prefix prefill task {index} is missing"))
            })?;
            if task.active_slot != active_slot {
                return Err(EngineError::Backend(format!(
                    "Qwen4 prefix prefill task {index} targets slot {} but active slot is {active_slot}",
                    task.active_slot
                )));
            }
            let matched_tokens = self
                .prefix_sequences
                .get(&active_slot)
                .map(|runtime| runtime.matched_tokens)
                .ok_or_else(|| {
                    EngineError::Backend(format!(
                        "Qwen4 prefix runtime for active slot {active_slot} is missing"
                    ))
                })?;
            if matched_tokens >= prompt_len {
                return Err(EngineError::Backend(format!(
                    "Qwen4 prefix prefill matched {matched_tokens} tokens for prompt length {prompt_len}"
                )));
            }
            if state.active[index].kv_len != prompt_len
                || state.active[index].kv_tokens.len() != prompt_len
            {
                return Err(EngineError::Backend(format!(
                    "Qwen4 prefix prefill sequence {seq_id} has kv_len {} and {} tracked tokens for prompt length {prompt_len}",
                    state.active[index].kv_len,
                    state.active[index].kv_tokens.len()
                )));
            }
            let suffix_len = prompt_len - matched_tokens;
            if task.suffix_slots.len() != suffix_len {
                return Err(EngineError::Backend(format!(
                    "Qwen4 prefix prefill sequence {seq_id} has {} suffix slots for {suffix_len} uncached tokens",
                    task.suffix_slots.len()
                )));
            }
            let boundary = (prompt_len / block_size) * block_size;
            let snapshot_boundary = (boundary > matched_tokens).then_some(boundary);
            let mut segments = Vec::with_capacity(2);
            match snapshot_boundary {
                Some(boundary) => {
                    segments.push((matched_tokens, boundary));
                    if boundary < prompt_len {
                        segments.push((boundary, prompt_len));
                    }
                }
                None => segments.push((matched_tokens, prompt_len)),
            }
            build_block_table_into(
                &self.pool,
                &[seq_id],
                state.max_blocks_per_seq,
                &mut block_table,
            )?;
            let state_slot_u32 = checked_u32(active_slot, "state slot")?;
            for (segment_start, segment_end) in segments {
                if segment_start >= segment_end {
                    continue;
                }
                let segment_len = segment_end - segment_start;
                let step = if chunk_limit == 0 {
                    segment_len
                } else {
                    chunk_limit
                };
                let mut chunk_start = segment_start;
                while chunk_start < segment_end {
                    let chunk_end = chunk_start
                        .checked_add(step)
                        .map(|end| end.min(segment_end))
                        .ok_or_else(|| {
                            EngineError::InvalidArgument(
                                "Qwen4 prefix prefill chunk offset overflows".to_string(),
                            )
                        })?;
                    let chunk_len = chunk_end - chunk_start;
                    let chunk_query_len = checked_u32(chunk_len, "Qwen4 prefill chunk length")?;
                    let seq_len = checked_u32(chunk_end, "Qwen4 prefill sequence length")?;
                    positions.clear();
                    for position in chunk_start..chunk_end {
                        positions.push(checked_u32(position, "Qwen4 prefill position")?);
                    }
                    let token_ids = prompt.get(chunk_start..chunk_end).ok_or_else(|| {
                        EngineError::Backend(format!(
                            "Qwen4 prefix prefill token range {chunk_start}..{chunk_end} exceeds prompt length {prompt_len}"
                        ))
                    })?;
                    let slot_start = chunk_start - matched_tokens;
                    let slot_end = chunk_end - matched_tokens;
                    let slot_mapping =
                        task.suffix_slots.get(slot_start..slot_end).ok_or_else(|| {
                            EngineError::Backend(format!(
                                "Qwen4 prefix prefill slot range {slot_start}..{slot_end} exceeds {} suffix slots",
                                task.suffix_slots.len()
                            ))
                        })?;
                    let output = self.model.forward_last_logits(
                        &self.context,
                        &self.stream,
                        &Qwen4ForwardInput {
                            token_ids,
                            positions: positions.as_slice(),
                            slot_mapping,
                            block_table: block_table.as_slice(),
                            max_blocks_per_seq: state.max_blocks_per_seq,
                            seq_lens: std::slice::from_ref(&seq_len),
                            query_lens: std::slice::from_ref(&chunk_query_len),
                            seq_slots: std::slice::from_ref(&state_slot_u32),
                        },
                    )?;
                    if output.logits_dtype != state.compute_dtype {
                        return Err(EngineError::Backend(format!(
                            "Qwen4 logits dtype {} does not match planned compute dtype {}",
                            output.logits_dtype, state.compute_dtype
                        )));
                    }
                    if output.rows != 1 {
                        return Err(EngineError::Backend(format!(
                            "Qwen4 prefix prefill chunk returned {} logit rows for one sequence",
                            output.rows
                        )));
                    }
                    if output.vocab_size != vocab {
                        return Err(EngineError::Backend(format!(
                            "Qwen4 prefix prefill chunk returned vocab {} but model vocab is {vocab}",
                            output.vocab_size
                        )));
                    }
                    if self.draft.is_some() {
                        let Self {
                            context,
                            stream,
                            model,
                            draft,
                            ..
                        } = self;
                        let draft = draft.as_mut().ok_or_else(|| {
                            EngineError::Backend("dflash2 draft is not loaded".to_string())
                        })?;
                        super::speculative::append_taps(
                            context,
                            stream,
                            model,
                            draft,
                            active_slot,
                            chunk_len,
                            chunk_start,
                        )?;
                    }
                    if snapshot_boundary == Some(chunk_end) {
                        let kv_tokens = &state.active[index].kv_tokens;
                        self.snapshot_prefix_boundary(active_slot, chunk_end, kv_tokens)?;
                    }
                    chunk_start = chunk_end;
                }
            }
            let (sampling, output_len) = {
                let sequence = &state.active[index];
                (sequence.sampling.clone(), sequence.output.len())
            };
            let tokens = {
                let logits = self.model.logits_buffer().ok_or_else(|| {
                    EngineError::Backend("Qwen4 logits buffer is missing".to_string())
                })?;
                let temperatures = [sampling.temperature];
                let top_p = [sampling.top_p];
                let top_k = [sampling.top_k];
                let seeds = [sampling.seed.wrapping_add(output_len as u64)];
                let min_p = [sampling.min_p];
                sample_scratch.sample_rows(
                    &self.context,
                    &self.stream,
                    logits,
                    state.compute_dtype,
                    1,
                    vocab,
                    &temperatures,
                    &top_p,
                    &top_k,
                    &seeds,
                    &min_p,
                )?
            };
            if tokens.len() != 1 {
                return Err(EngineError::Backend(format!(
                    "sample returned {} tokens for 1 prefill row",
                    tokens.len()
                )));
            }
            first_tokens[index] = Some(state.active[index].constrain_token(tokens[0]));
        }
        let tokens: Vec<u32> = first_tokens
            .into_iter()
            .enumerate()
            .map(|(index, token)| {
                token.ok_or_else(|| {
                    EngineError::Backend(format!(
                        "Qwen4 prefix prefill sampled no token for active sequence {index}"
                    ))
                })
            })
            .collect::<Result<_, _>>()?;
        let active = std::mem::take(&mut state.active);
        let slots = std::mem::take(active_slots);
        let mut kept = Vec::with_capacity(active.len());
        let mut kept_slots = Vec::with_capacity(slots.len());
        for ((mut sequence, slot), token) in active.into_iter().zip(slots).zip(tokens) {
            let request_index = sequence.request_index;
            on_token(request_index, token);
            if let Some(reason) = sequence.record_token(token) {
                state.finish_reasons[request_index] = Some(reason);
                state.generated[request_index] = std::mem::take(&mut sequence.output);
                self.publish_prefix_sequence(&sequence, slot);
            } else {
                kept.push(sequence);
                kept_slots.push(slot);
            }
        }
        state.active = kept;
        *active_slots = kept_slots;
        Ok(())
    }
}
