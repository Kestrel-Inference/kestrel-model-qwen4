// SPDX-License-Identifier: Apache-2.0

use crate::qwen4::{Qwen4ForwardExtras, Qwen4ForwardInput, Qwen4MediaScatter, Qwen4MropeInput};
use kestrel_backend::{Buffer, Context, Stream};
use kestrel_kv::PagedKvPool;

use super::engine::Qwen4Engine;
use super::media;
use kestrel_engine::batch::{
    ActiveSequence, BatchState, PrefillInputs, assemble_outputs, checked_u32, checked_u64,
    kv_error, prompt_to_i32, validate_requests,
};
use kestrel_engine::sampling::SampleScratch;
use kestrel_engine::thinking::ThinkingState;
use kestrel_engine::types::{
    EngineError, FinishReason, GenerateOutput, GenerateRequest, SamplingParams,
};

impl Qwen4Engine {
    pub fn generate(
        &mut self,
        prompts: &[Vec<u32>],
        max_new_tokens: usize,
        sampling: SamplingParams,
    ) -> Result<Vec<GenerateOutput>, EngineError> {
        let requests: Vec<GenerateRequest> = prompts
            .iter()
            .map(|prompt| GenerateRequest {
                session_id: 0,
                thinking_budget: None,
                prompt: prompt.clone(),
                max_new_tokens,
                sampling: sampling.clone(),
                stop_tokens: Vec::new(),
                media: Vec::new(),
            })
            .collect();
        self.generate_batch(&requests)
    }

    pub fn generate_batch(
        &mut self,
        requests: &[GenerateRequest],
    ) -> Result<Vec<GenerateOutput>, EngineError> {
        self.generate_batch_with_callback(requests, |_, _| {})
    }

    pub fn generate_batch_streaming<F>(
        &mut self,
        requests: &[GenerateRequest],
        on_token: F,
    ) -> Result<Vec<GenerateOutput>, EngineError>
    where
        F: FnMut(usize, u32),
    {
        self.generate_batch_with_callback(requests, on_token)
    }

    fn generate_batch_with_callback<F>(
        &mut self,
        requests: &[GenerateRequest],
        mut on_token: F,
    ) -> Result<Vec<GenerateOutput>, EngineError>
    where
        F: FnMut(usize, u32),
    {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        validate_requests(requests, &self.plan)?;
        let has_media = requests.iter().any(|request| !request.media.is_empty());
        let batch_media = if has_media {
            media::prepare_batch_media(
                &self.context,
                &self.stream,
                &self.model,
                &self.config,
                requests,
            )?
        } else {
            Vec::new()
        };
        if !has_media && self.prefix_active() {
            return self.generate_batch_prefix(requests, on_token);
        }
        self.batch_media = batch_media;
        self.batch_has_media = has_media;
        let result = self.generate_eager_batch(requests, &mut on_token);
        self.batch_media.clear();
        self.batch_has_media = false;
        result
    }

    fn generate_eager_batch<F>(
        &mut self,
        requests: &[GenerateRequest],
        on_token: &mut F,
    ) -> Result<Vec<GenerateOutput>, EngineError>
    where
        F: FnMut(usize, u32),
    {
        let max_blocks_per_seq = self.plan.max_context.div_ceil(self.plan.block_size);
        let compute_dtype = self.model.compute_dtype();
        let mut state = BatchState::new(compute_dtype, max_blocks_per_seq, requests.len());
        let mut active_slots = Vec::with_capacity(requests.len());
        let mut sample_scratch = SampleScratch::default();
        let prefill = match self.register_active_requests(requests, &mut state, &mut active_slots) {
            Ok(prefill) => prefill,
            Err(error) => {
                self.free_active_pools(&state.active);
                return Err(error);
            }
        };
        if state.active.is_empty() {
            return assemble_outputs(state.finish_reasons, state.generated);
        }
        let result = self
            .run_prefill(
                &mut state,
                &mut active_slots,
                prefill,
                &mut sample_scratch,
                on_token,
            )
            .and_then(|()| {
                if self.draft.is_some() && !self.batch_has_media {
                    self.run_speculative_decode(
                        &mut state,
                        &mut active_slots,
                        &mut sample_scratch,
                        on_token,
                    )
                } else {
                    self.run_decode(&mut state, &mut active_slots, &mut sample_scratch, on_token)
                }
            });
        if let Err(error) = result {
            self.free_active_pools(&state.active);
            return Err(error);
        }
        assemble_outputs(state.finish_reasons, state.generated)
    }

    fn register_active_requests(
        &mut self,
        requests: &[GenerateRequest],
        state: &mut BatchState,
        active_slots: &mut Vec<usize>,
    ) -> Result<PrefillInputs, EngineError> {
        let mut prefill = PrefillInputs::default();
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
            let sequence =
                self.register_active_request(request_index, request, &mut prefill, state_slot)?;
            state.active.push(sequence);
            active_slots.push(state_slot);
        }
        Ok(prefill)
    }

    fn register_active_request(
        &mut self,
        request_index: usize,
        request: &GenerateRequest,
        prefill: &mut PrefillInputs,
        state_slot: usize,
    ) -> Result<ActiveSequence, EngineError> {
        let prompt_len = request.prompt.len();
        let prompt_len_u32 = checked_u32(prompt_len, "prompt length")?;
        let prompt_i32 = prompt_to_i32(&request.prompt)?;
        let seq_id = checked_u64(request_index + 1, "sequence id")?;
        self.pool
            .register_sequence(seq_id, &prompt_i32, false)
            .map_err(kv_error)?;
        let slots = match self.pool.append_slots(seq_id, prompt_len) {
            Ok(slots) => slots,
            Err(error) => {
                self.pool.free_sequence(seq_id);
                return Err(kv_error(error));
            }
        };
        if slots.len() != prompt_len {
            let allocated = slots.len();
            self.pool.free_sequence(seq_id);
            return Err(EngineError::Kv(format!(
                "sequence {seq_id} allocated {allocated} slots for {prompt_len} prompt tokens"
            )));
        }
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
            return Err(super::draft::runtime_error(error));
        }
        prefill.token_ids.extend_from_slice(&request.prompt);
        prefill.positions.extend(0..prompt_len_u32);
        prefill.slot_mapping.extend_from_slice(&slots);
        prefill.seq_lens.push(prompt_len_u32);
        prefill.query_lens.push(prompt_len_u32);
        Ok(ActiveSequence {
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
        })
    }

    fn run_prefill<F>(
        &mut self,
        state: &mut BatchState,
        active_slots: &mut Vec<usize>,
        prefill: PrefillInputs,
        sample_scratch: &mut SampleScratch,
        on_token: &mut F,
    ) -> Result<(), EngineError>
    where
        F: FnMut(usize, u32),
    {
        if self.prefill_chunk_tokens > 0 && prefill.token_ids.len() > self.prefill_chunk_tokens {
            return self.run_chunked_prefill(
                state,
                active_slots,
                &prefill,
                self.prefill_chunk_tokens,
                sample_scratch,
                on_token,
            );
        }
        let seq_ids: Vec<u64> = state.active.iter().map(|seq| seq.seq_id).collect();
        let mut seq_slots = Vec::with_capacity(active_slots.len());
        fill_state_slots_u32(active_slots, &mut seq_slots)?;
        if seq_slots.len() != seq_ids.len() {
            return Err(EngineError::Backend(format!(
                "Qwen4 prefill has {} sequences but {} state slots",
                seq_ids.len(),
                seq_slots.len()
            )));
        }
        let mut block_table = Vec::new();
        build_block_table_into(
            &self.pool,
            &seq_ids,
            state.max_blocks_per_seq,
            &mut block_table,
        )?;
        let (positions_buffers, scatter_refs, mrope_coords) = media::build_prefill_extras(
            &self.context,
            &self.stream,
            &self.batch_media,
            &state.active,
            &prefill.query_lens,
            &prefill.positions,
        )?;
        let output = {
            let Qwen4Engine {
                context,
                stream,
                model,
                batch_media,
                ..
            } = self;
            let mut scatters = Vec::with_capacity(positions_buffers.len());
            for (buffer, scatter_ref) in positions_buffers.iter().zip(scatter_refs.iter()) {
                let entry = batch_media
                    .get(scatter_ref.request_index)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| {
                        EngineError::Backend(format!(
                            "media projection for request {} is missing",
                            scatter_ref.request_index
                        ))
                    })?;
                scatters.push(Qwen4MediaScatter {
                    source: &entry.projection.buffer,
                    positions: buffer,
                    rows: scatter_ref.rows,
                });
            }
            let extras = Qwen4ForwardExtras {
                mrope: mrope_coords
                    .as_ref()
                    .map(|coords| Qwen4MropeInput { coords }),
                media: &scatters,
            };
            model.forward_last_logits_with_extras(
                context,
                stream,
                &Qwen4ForwardInput {
                    token_ids: &prefill.token_ids,
                    positions: &prefill.positions,
                    slot_mapping: &prefill.slot_mapping,
                    block_table: &block_table,
                    max_blocks_per_seq: state.max_blocks_per_seq,
                    seq_lens: &prefill.seq_lens,
                    query_lens: &prefill.query_lens,
                    seq_slots: &seq_slots,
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
        if output.rows != state.active.len() {
            return Err(EngineError::Backend(format!(
                "Qwen4 prefill returned {} logit rows for {} active sequences",
                output.rows,
                state.active.len()
            )));
        }
        if self.draft.is_some() && !self.batch_has_media {
            self.ingest_prefill_taps(&state.active, active_slots, &prefill.query_lens)?;
        }
        let logits = self
            .model
            .logits_buffer()
            .ok_or_else(|| EngineError::Backend("Qwen4 logits buffer is missing".to_string()))?;
        Self::sample_and_advance(
            &mut self.pool,
            &self.context,
            &self.stream,
            sample_scratch,
            state,
            active_slots,
            logits,
            output.vocab_size,
            on_token,
        )
    }

    fn run_decode<F>(
        &mut self,
        state: &mut BatchState,
        active_slots: &mut Vec<usize>,
        sample_scratch: &mut SampleScratch,
        on_token: &mut F,
    ) -> Result<(), EngineError>
    where
        F: FnMut(usize, u32),
    {
        let mut token_ids = Vec::new();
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
                    "Qwen4 decode has {rows} active sequences but {} state slots",
                    active_slots.len()
                )));
            }
            token_ids.clear();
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
                positions.push(position);
                slot_mapping.push(slot);
                seq_lens.push(seq_len);
                query_lens.push(1);
            }
            seq_ids.clear();
            seq_ids.extend(state.active.iter().map(|seq| seq.seq_id));
            fill_state_slots_u32(active_slots, &mut seq_slots)?;
            build_block_table_into(
                &self.pool,
                &seq_ids,
                state.max_blocks_per_seq,
                &mut block_table,
            )?;
            let decode_mrope = media::build_decode_mrope(
                &state.active,
                &positions,
                &self.batch_media,
                self.model.max_context(),
            )?;
            let mrope_coords = decode_mrope.coords;
            let extras = Qwen4ForwardExtras {
                mrope: mrope_coords
                    .as_ref()
                    .map(|coords| Qwen4MropeInput { coords }),
                media: &[],
            };
            let output = self.forward_decode_last_logits_with_extras(
                &Qwen4ForwardInput {
                    token_ids: &token_ids,
                    positions: &positions,
                    slot_mapping: &slot_mapping,
                    block_table: &block_table,
                    max_blocks_per_seq: state.max_blocks_per_seq,
                    seq_lens: &seq_lens,
                    query_lens: &query_lens,
                    seq_slots: &seq_slots,
                },
                &extras,
                decode_mrope.suppress_graph,
            )?;
            if output.rows != rows {
                return Err(EngineError::Backend(format!(
                    "Qwen4 decode returned {} logit rows for {rows} active sequences",
                    output.rows
                )));
            }
            if output.logits_dtype != state.compute_dtype {
                return Err(EngineError::Backend(format!(
                    "Qwen4 logits dtype {} does not match planned compute dtype {}",
                    output.logits_dtype, state.compute_dtype
                )));
            }
            let logits = self.model.logits_buffer().ok_or_else(|| {
                EngineError::Backend("Qwen4 logits buffer is missing".to_string())
            })?;
            Self::sample_and_advance(
                &mut self.pool,
                &self.context,
                &self.stream,
                sample_scratch,
                state,
                active_slots,
                logits,
                output.vocab_size,
                on_token,
            )?;
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    fn sample_and_advance<F>(
        pool: &mut PagedKvPool,
        context: &Context,
        stream: &Stream,
        sample_scratch: &mut SampleScratch,
        state: &mut BatchState,
        active_slots: &mut Vec<usize>,
        logits: &Buffer,
        vocab: usize,
        on_token: &mut F,
    ) -> Result<(), EngineError>
    where
        F: FnMut(usize, u32),
    {
        let rows = state.active.len();
        if active_slots.len() != rows {
            return Err(EngineError::Backend(format!(
                "Qwen4 sampling has {rows} active sequences but {} state slots",
                active_slots.len()
            )));
        }
        let tokens = sample_scratch.sample_active(
            context,
            stream,
            state.compute_dtype,
            logits,
            &state.active,
            vocab,
        )?;
        if tokens.len() != rows {
            return Err(EngineError::Backend(format!(
                "sample returned {} tokens for {rows} rows",
                tokens.len()
            )));
        }
        let BatchState {
            active,
            generated,
            finish_reasons,
            ..
        } = state;
        let mut kept = 0usize;
        for index in 0..active.len() {
            let request_index = active[index].request_index;
            let seq_id = active[index].seq_id;
            let token = active[index].constrain_token(tokens[index]);
            on_token(request_index, token);
            if let Some(reason) = active[index].record_token(token) {
                finish_reasons[request_index] = Some(reason);
                pool.free_sequence(seq_id);
                generated[request_index] = std::mem::take(&mut active[index].output);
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
        Ok(())
    }

    pub(super) fn free_active_pools(&mut self, active: &[ActiveSequence]) {
        let Self {
            prefix_cache,
            prefix_sequences,
            pool,
            ..
        } = self;
        if let Some(cache) = prefix_cache.as_mut() {
            for (_, runtime) in prefix_sequences.drain() {
                if let Some(staging) = runtime.staging {
                    cache.recycle_state_slot(staging.slot);
                }
            }
            let _ = cache.sync_evictions(pool);
        } else {
            prefix_sequences.clear();
        }
        for sequence in active {
            pool.free_sequence(sequence.seq_id);
        }
    }
}

/// Fills `table` with the same row-major padded layout as
/// `kestrel_engine::batch::build_block_table`, reusing the allocation across decode
/// steps.
pub(super) fn build_block_table_into(
    pool: &PagedKvPool,
    seq_ids: &[u64],
    max_blocks_per_seq: usize,
    table: &mut Vec<i32>,
) -> Result<(), EngineError> {
    let total = seq_ids
        .len()
        .checked_mul(max_blocks_per_seq)
        .ok_or_else(|| {
            EngineError::InvalidArgument("block table element count overflows usize".to_string())
        })?;
    table.clear();
    table.resize(total, 0);
    for (row, &seq_id) in seq_ids.iter().enumerate() {
        let blocks = pool.block_table(seq_id).ok_or_else(|| {
            EngineError::Kv(format!("sequence {seq_id} is not registered in KV pool"))
        })?;
        if blocks.len() > max_blocks_per_seq {
            return Err(EngineError::Kv(format!(
                "sequence {seq_id} block table length {} exceeds capacity {max_blocks_per_seq}",
                blocks.len()
            )));
        }
        let start = row.checked_mul(max_blocks_per_seq).ok_or_else(|| {
            EngineError::InvalidArgument("block table row offset overflows usize".to_string())
        })?;
        let end = start.checked_add(blocks.len()).ok_or_else(|| {
            EngineError::InvalidArgument("block table row end overflows usize".to_string())
        })?;
        let destination = table.get_mut(start..end).ok_or_else(|| {
            EngineError::Kv(format!(
                "block table row {row} range {start}..{end} exceeds table length {total}"
            ))
        })?;
        destination.copy_from_slice(blocks);
    }
    Ok(())
}

pub(super) fn fill_state_slots_u32(
    active_slots: &[usize],
    out: &mut Vec<u32>,
) -> Result<(), EngineError> {
    out.clear();
    out.reserve(active_slots.len());
    for &slot in active_slots {
        out.push(checked_u32(slot, "state slot")?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{build_block_table_into, fill_state_slots_u32};
    use kestrel_engine::batch::build_block_table;
    use kestrel_engine::types::EngineError;
    use kestrel_kv::PagedKvPool;

    #[test]
    fn build_block_table_into_matches_batch_layout_and_reuses_storage() {
        let mut pool = PagedKvPool::new(8, 4, false);
        pool.register_sequence(1, &[1, 2, 3], false)
            .expect("register first sequence");
        pool.append_slots(1, 3).expect("allocate first sequence");
        pool.register_sequence(2, &[4, 5, 6, 7, 8], false)
            .expect("register second sequence");
        pool.append_slots(2, 5).expect("allocate second sequence");

        let expected = build_block_table(&pool, &[1, 2], 3).expect("batch table");
        let mut table = vec![99; 4];
        build_block_table_into(&pool, &[1, 2], 3, &mut table).expect("into table");
        assert_eq!(table, expected);
        assert!(table.capacity() >= 6);

        let expected_single = build_block_table(&pool, &[2], 2).expect("single table");
        let capacity = table.capacity();
        build_block_table_into(&pool, &[2], 2, &mut table).expect("reused table");
        assert_eq!(table, expected_single);
        assert_eq!(table.capacity(), capacity);

        assert!(matches!(
            build_block_table_into(&pool, &[99], 3, &mut table),
            Err(EngineError::Kv(_))
        ));
        assert!(matches!(
            build_block_table_into(&pool, &[2], 1, &mut table),
            Err(EngineError::Kv(_))
        ));
    }

    #[test]
    fn fill_state_slots_u32_reuses_output_and_rejects_overflow() {
        let mut slots = vec![7];
        fill_state_slots_u32(&[0, 3], &mut slots).expect("fill slots");
        assert_eq!(slots, vec![0, 3]);
        fill_state_slots_u32(&[2], &mut slots).expect("refill slots");
        assert_eq!(slots, vec![2]);
        if usize::BITS > 32 {
            let oversized = (u32::MAX as usize).saturating_add(1);
            assert!(matches!(
                fill_state_slots_u32(&[oversized], &mut slots),
                Err(EngineError::InvalidArgument(_))
            ));
        }
    }
}
