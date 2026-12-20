// SPDX-License-Identifier: Apache-2.0

//! PLE row preparation for Qwen4 forward passes.

use super::helpers::{ValidatedForward, update_ple_history};
use super::model::{Qwen4ForwardInput, Qwen4Model};
use crate::ModelError;

type PleInputs = (Vec<Option<Vec<u32>>>, Vec<(usize, Vec<u32>)>);

pub(super) fn prepare_ple_inputs(
    model: &Qwen4Model,
    input: &Qwen4ForwardInput<'_>,
    validated: &ValidatedForward,
) -> Result<PleInputs, ModelError> {
    let layer_count = model.weights.layers.len();
    let mut rows_by_layer = Vec::new();
    rows_by_layer
        .try_reserve_exact(layer_count)
        .map_err(|_| ModelError::Backend("failed to reserve PLE row table".to_string()))?;
    let has_ple = model.weights.layers.iter().any(|layer| layer.ple.is_some());
    if !has_ple {
        for _ in 0..layer_count {
            rows_by_layer.push(None);
        }
        return Ok((rows_by_layer, Vec::new()));
    }
    if model.ple_history.len() != model.total_state_slots() {
        return Err(ModelError::Backend(
            "PLE history table length does not match state slots".to_string(),
        ));
    }
    let mut pending_histories = Vec::new();
    pending_histories
        .try_reserve_exact(validated.num_seqs)
        .map_err(|_| ModelError::Backend("failed to reserve PLE history updates".to_string()))?;
    let mut offset = 0_usize;
    for seq in 0..validated.num_seqs {
        let len = usize::try_from(input.query_lens[seq])
            .map_err(|_| ModelError::InvalidInput("query_len exceeds usize".to_string()))?;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| ModelError::InvalidInput("token offset overflows".to_string()))?;
        let current = input.token_ids.get(offset..end).ok_or_else(|| {
            ModelError::InvalidInput("query_lens exceed token_ids length".to_string())
        })?;
        let slot = usize::try_from(input.seq_slots[seq])
            .map_err(|_| ModelError::InvalidInput("seq slot exceeds usize".to_string()))?;
        let previous = model.ple_history.get(slot).ok_or_else(|| {
            ModelError::InvalidInput(format!("state slot {slot} is missing PLE history"))
        })?;
        let updated = update_ple_history(previous, current, model.ple_context_len)?;
        pending_histories.push((slot, updated));
        offset = end;
    }
    if offset != validated.tokens {
        return Err(ModelError::InvalidInput(
            "query_lens do not cover token_ids".to_string(),
        ));
    }
    for layer in &model.weights.layers {
        let Some(ple) = &layer.ple else {
            rows_by_layer.push(None);
            continue;
        };
        let capacity = validated
            .tokens
            .checked_mul(ple.ngram.ngram_heads)
            .ok_or_else(|| ModelError::Backend("ngram row count overflows".to_string()))?;
        let mut rows = Vec::new();
        rows.try_reserve_exact(capacity)
            .map_err(|_| ModelError::Backend("failed to allocate ngram rows".to_string()))?;
        let mut seq_offset = 0_usize;
        for seq in 0..validated.num_seqs {
            let len = usize::try_from(input.query_lens[seq])
                .map_err(|_| ModelError::InvalidInput("query_len exceeds usize".to_string()))?;
            let end = seq_offset
                .checked_add(len)
                .ok_or_else(|| ModelError::InvalidInput("token offset overflows".to_string()))?;
            let current = input.token_ids.get(seq_offset..end).ok_or_else(|| {
                ModelError::InvalidInput("query_lens exceed token_ids length".to_string())
            })?;
            let slot = usize::try_from(input.seq_slots[seq])
                .map_err(|_| ModelError::InvalidInput("seq slot exceeds usize".to_string()))?;
            let previous = model.ple_history.get(slot).ok_or_else(|| {
                ModelError::InvalidInput(format!("state slot {slot} is missing PLE history"))
            })?;
            let (seq_rows, _) = ple.ngram.head_rows(current, previous)?;
            rows.extend_from_slice(&seq_rows);
            seq_offset = end;
        }
        rows_by_layer.push(Some(rows));
    }
    Ok((rows_by_layer, pending_histories))
}
