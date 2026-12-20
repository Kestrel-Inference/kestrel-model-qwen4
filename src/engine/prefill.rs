// SPDX-License-Identifier: Apache-2.0

//! Chunked Qwen4 prefill: bounds each forward pass to `chunk_tokens` prompt
//! tokens so long-context prompts do not allocate prompt-scale workspaces.

use crate::qwen4::{Qwen4ForwardExtras, Qwen4ForwardInput, Qwen4MediaScatter, Qwen4MropeInput};

use super::engine::Qwen4Engine;
use super::generate::build_block_table_into;
use super::media;
use kestrel_engine::batch::{BatchState, PrefillInputs, checked_u32};
use kestrel_engine::sampling::SampleScratch;
use kestrel_engine::types::{EngineError, FinishReason};

impl Qwen4Engine {
    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub(super) fn run_chunked_prefill<F>(
        &mut self,
        state: &mut BatchState,
        active_slots: &mut Vec<usize>,
        prefill: &PrefillInputs,
        chunk_tokens: usize,
        sample_scratch: &mut SampleScratch,
        on_token: &mut F,
    ) -> Result<(), EngineError>
    where
        F: FnMut(usize, u32),
    {
        if chunk_tokens == 0 {
            return Err(EngineError::Backend(
                "chunked prefill requires a positive token chunk size".to_string(),
            ));
        }
        let rows = state.active.len();
        if active_slots.len() != rows || prefill.query_lens.len() != rows {
            return Err(EngineError::Backend(format!(
                "Qwen4 chunked prefill has {rows} active sequences, {} state slots and {} query lengths",
                active_slots.len(),
                prefill.query_lens.len()
            )));
        }
        if prefill.positions.len() != prefill.token_ids.len()
            || prefill.slot_mapping.len() != prefill.token_ids.len()
        {
            return Err(EngineError::Backend(format!(
                "Qwen4 chunked prefill has {} tokens, {} positions and {} slot mappings",
                prefill.token_ids.len(),
                prefill.positions.len(),
                prefill.slot_mapping.len()
            )));
        }
        let vocab = self.model.config().vocab_size;
        let mut outcomes: Vec<Option<FinishReason>> = vec![None; rows];
        let mut block_table = Vec::new();
        let mut token_offset = 0usize;
        for (sequence_index, &query_len_u32) in prefill.query_lens.iter().enumerate() {
            let query_len = usize::try_from(query_len_u32).map_err(|_| {
                EngineError::InvalidArgument("prefill query length exceeds usize".to_string())
            })?;
            let token_end = token_offset.checked_add(query_len).ok_or_else(|| {
                EngineError::InvalidArgument("prefill token offset overflows".to_string())
            })?;
            let token_ids = prefill
                .token_ids
                .get(token_offset..token_end)
                .ok_or_else(|| {
                    EngineError::Backend(format!(
                        "Qwen4 chunked prefill query length {query_len} at offset {token_offset} exceeds {} tokens",
                        prefill.token_ids.len()
                    ))
                })?;
            let positions = prefill
                .positions
                .get(token_offset..token_end)
                .ok_or_else(|| {
                    EngineError::Backend(format!(
                        "Qwen4 chunked prefill positions do not cover tokens {token_offset}..{token_end}"
                    ))
                })?;
            let slots = prefill
                .slot_mapping
                .get(token_offset..token_end)
                .ok_or_else(|| {
                    EngineError::Backend(format!(
                        "Qwen4 chunked prefill slot mapping does not cover tokens {token_offset}..{token_end}"
                    ))
                })?;
            let sequence = &state.active[sequence_index];
            if sequence.kv_len != query_len {
                return Err(EngineError::Backend(format!(
                    "Qwen4 prefill sequence {} has kv_len {} for query length {query_len}",
                    sequence.seq_id, sequence.kv_len
                )));
            }
            let seq_id = sequence.seq_id;
            let state_slot = checked_u32(active_slots[sequence_index], "state slot")?;
            build_block_table_into(
                &self.pool,
                &[seq_id],
                state.max_blocks_per_seq,
                &mut block_table,
            )?;
            let mut chunk_offset = 0usize;
            while chunk_offset < query_len {
                let chunk_len = (query_len - chunk_offset).min(chunk_tokens);
                let chunk_end = chunk_offset.checked_add(chunk_len).ok_or_else(|| {
                    EngineError::InvalidArgument("prefill chunk offset overflows".to_string())
                })?;
                let seq_len = checked_u32(chunk_end, "prefill sequence length")?;
                let chunk_query_len = checked_u32(chunk_len, "prefill chunk length")?;
                let output = {
                    let Qwen4Engine {
                        context,
                        stream,
                        model,
                        batch_media,
                        ..
                    } = self;
                    let entry = media::media_entry(batch_media, sequence.request_index);
                    let positions_buffer = match entry {
                        Some(entry) => {
                            let chunk_positions = media::build_scatter_positions(
                                &entry.projection,
                                0,
                                chunk_offset,
                                chunk_len,
                            )?;
                            Some(media::upload_scatter_positions(
                                context,
                                stream,
                                &chunk_positions,
                            )?)
                        }
                        None => None,
                    };
                    let mrope_coords = match entry {
                        Some(entry) => Some(entry.mrope.coords.get(chunk_offset..chunk_end).ok_or_else(
                            || {
                                EngineError::Backend(format!(
                                    "media sequence {} M-RoPE coords do not cover chunk {chunk_offset}..{chunk_end}",
                                    sequence.seq_id
                                ))
                            },
                        )?),
                        None => None,
                    };
                    let scatters = match (entry, positions_buffer.as_ref()) {
                        (Some(entry), Some(buffer)) => vec![Qwen4MediaScatter {
                            source: &entry.projection.buffer,
                            positions: buffer,
                            rows: entry.projection.positions.len(),
                        }],
                        _ => Vec::new(),
                    };
                    let extras = Qwen4ForwardExtras {
                        mrope: mrope_coords.map(|coords| Qwen4MropeInput { coords }),
                        media: &scatters,
                    };
                    model.forward_last_logits_with_extras(
                        context,
                        stream,
                        &Qwen4ForwardInput {
                            token_ids: &token_ids[chunk_offset..chunk_end],
                            positions: &positions[chunk_offset..chunk_end],
                            slot_mapping: &slots[chunk_offset..chunk_end],
                            block_table: &block_table,
                            max_blocks_per_seq: state.max_blocks_per_seq,
                            seq_lens: std::slice::from_ref(&seq_len),
                            query_lens: std::slice::from_ref(&chunk_query_len),
                            seq_slots: std::slice::from_ref(&state_slot),
                        },
                        &extras,
                    )?
                };
                if output.logits_dtype != state.compute_dtype {
                    return Err(EngineError::Backend(format!(
                        "Qwen4 logits dtype {} does not match planned compute dtype {}",
                        output.logits_dtype, state.compute_dtype
                    )));
                }
                if output.rows != 1 {
                    return Err(EngineError::Backend(format!(
                        "Qwen4 prefill chunk returned {} logit rows for one sequence",
                        output.rows
                    )));
                }
                if output.vocab_size != vocab {
                    return Err(EngineError::Backend(format!(
                        "Qwen4 prefill chunk returned vocab {} but model vocab is {vocab}",
                        output.vocab_size
                    )));
                }
                if self.draft.is_some() && !self.batch_has_media {
                    self.append_prefill_chunk_taps(
                        active_slots[sequence_index],
                        chunk_len,
                        chunk_offset,
                    )?;
                }
                chunk_offset = chunk_end;
            }
            let (sampling, output_len, request_index) = {
                let sequence = &state.active[sequence_index];
                (
                    sequence.sampling.clone(),
                    sequence.output.len(),
                    sequence.request_index,
                )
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
            let token = state.active[sequence_index].constrain_token(tokens[0]);
            on_token(request_index, token);
            outcomes[sequence_index] = state.active[sequence_index].record_token(token);
            token_offset = token_end;
        }
        if token_offset != prefill.token_ids.len() {
            return Err(EngineError::Backend(format!(
                "Qwen4 chunked prefill covered {token_offset} tokens but {} were supplied",
                prefill.token_ids.len()
            )));
        }
        let active = std::mem::take(&mut state.active);
        let slots = std::mem::take(active_slots);
        let mut kept = Vec::with_capacity(active.len());
        let mut kept_slots = Vec::with_capacity(slots.len());
        for ((mut sequence, slot), outcome) in active.into_iter().zip(slots).zip(outcomes) {
            if let Some(reason) = outcome {
                let request_index = sequence.request_index;
                state.finish_reasons[request_index] = Some(reason);
                state.generated[request_index] = std::mem::take(&mut sequence.output);
                self.pool.free_sequence(sequence.seq_id);
            } else {
                kept.push(sequence);
                kept_slots.push(slot);
            }
        }
        state.active = kept;
        *active_slots = kept_slots;
        Ok(())
    }

    fn append_prefill_chunk_taps(
        &mut self,
        slot: usize,
        rows: usize,
        start_position: usize,
    ) -> Result<(), EngineError> {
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
        super::speculative::append_taps(context, stream, model, draft, slot, rows, start_position)
    }
}
