// SPDX-License-Identifier: Apache-2.0

//! Pure host helpers for the Qwen4-MoE text model runtime: rotary cache
//! construction, PLE history updates, and forward-input validation.

use std::collections::BTreeSet;

use crate::ModelError;
use num_traits::ToPrimitive;

use super::model::Qwen4ForwardInput;

/// Validated forward-batch metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ValidatedForward {
    pub(super) num_seqs: usize,
    pub(super) tokens: usize,
    /// True when the batch is single-token decode for every sequence; the
    /// decode attention entry point is used instead of prefill.
    pub(super) use_decode_attention: bool,
}

/// Build the F32 RoPE cache `[max_context, rotary_dim]` with NeoX split-half
/// columns: `[0, rotary_dim/2)` = cos and `[rotary_dim/2, rotary_dim)` = sin.
pub(super) fn rotary_cache_values(
    max_context: usize,
    rotary_dim: usize,
    rope_theta: f64,
) -> Result<Vec<f32>, ModelError> {
    if max_context == 0 {
        return Err(ModelError::Config(
            "max_context must be positive, got 0".to_string(),
        ));
    }
    build_rotary_rows(max_context, rotary_dim, rope_theta, |token, _| token as f64)
}

pub(super) fn attention_scale(head_dim: usize) -> Result<f32, ModelError> {
    (1.0 / (head_dim as f64).sqrt())
        .to_f32()
        .filter(|value| value.is_finite())
        .ok_or_else(|| ModelError::Config("head_dim must be positive".into()))
}

pub(super) fn build_rotary_rows(
    count: usize,
    rotary_dim: usize,
    rope_theta: f64,
    position: impl Fn(usize, usize) -> f64,
) -> Result<Vec<f32>, ModelError> {
    if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
        return Err(ModelError::Config(format!(
            "rotary_dim {rotary_dim} must be a positive even integer"
        )));
    }
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(ModelError::Config(
            "rope_theta must be finite and positive".to_string(),
        ));
    }
    let half = rotary_dim / 2;
    let total = count.checked_mul(rotary_dim).ok_or_else(|| {
        ModelError::Backend("rotary cache element count overflows usize".to_string())
    })?;
    let mut values = Vec::new();
    values.try_reserve_exact(total).map_err(|_| {
        ModelError::Backend("failed to allocate rotary cache host values".to_string())
    })?;
    values.resize(total, 0.0_f32);
    let mut inv_freq = Vec::new();
    inv_freq.try_reserve_exact(half).map_err(|_| {
        ModelError::Backend("failed to allocate rotary inverse frequencies".to_string())
    })?;
    for index in 0..half {
        let exponent = -2.0 * index as f64 / rotary_dim as f64;
        inv_freq.push(rope_theta.powf(exponent));
    }
    for (token, row) in values.chunks_exact_mut(rotary_dim).enumerate() {
        for (index, &frequency) in inv_freq.iter().enumerate() {
            let angle = position(token, index) * frequency;
            if !angle.is_finite() {
                return Err(ModelError::Config(
                    "rotary angle exceeds finite range".into(),
                ));
            }
            let (sin, cos) = angle.sin_cos();
            row[index] = cos
                .to_f32()
                .ok_or_else(|| ModelError::Backend("invalid rotary cosine".into()))?;
            row[half + index] = sin
                .to_f32()
                .ok_or_else(|| ModelError::Backend("invalid rotary sine".into()))?;
        }
    }
    Ok(values)
}

/// Update one state slot's PLE token history: keep the last `context_len`
/// tokens of `previous_context ++ current_tokens`.
pub(super) fn update_ple_history(
    previous_context: &[u32],
    current_tokens: &[u32],
    context_len: usize,
) -> Result<Vec<u32>, ModelError> {
    if context_len == 0 {
        return Ok(Vec::new());
    }
    if previous_context.len() != context_len {
        return Err(ModelError::InvalidInput(format!(
            "PLE previous context length {} does not match context length {context_len}",
            previous_context.len()
        )));
    }
    let total = context_len
        .checked_add(current_tokens.len())
        .ok_or_else(|| {
            ModelError::InvalidInput("PLE token history length overflows".to_string())
        })?;
    let mut history = Vec::new();
    history
        .try_reserve_exact(total)
        .map_err(|_| ModelError::Backend("failed to allocate PLE token history".to_string()))?;
    history.extend_from_slice(previous_context);
    history.extend_from_slice(current_tokens);
    let start = total - context_len;
    Ok(history[start..].to_vec())
}

pub(super) fn validate_forward_input(
    input: &Qwen4ForwardInput<'_>,
    max_context: usize,
    block_size: usize,
    num_kv_blocks: usize,
    state_slots: usize,
    vocab_size: usize,
) -> Result<ValidatedForward, ModelError> {
    let tokens = input.token_ids.len();
    if tokens == 0 {
        return Err(ModelError::InvalidInput(
            "token_ids must not be empty".to_string(),
        ));
    }
    if input.positions.len() != tokens {
        return Err(ModelError::InvalidInput(format!(
            "positions length {} does not match token count {tokens}",
            input.positions.len()
        )));
    }
    if input.slot_mapping.len() != tokens {
        return Err(ModelError::InvalidInput(format!(
            "slot_mapping length {} does not match token count {tokens}",
            input.slot_mapping.len()
        )));
    }
    let num_seqs = input.seq_lens.len();
    if num_seqs == 0 {
        return Err(ModelError::InvalidInput(
            "seq_lens must not be empty".to_string(),
        ));
    }
    if input.query_lens.len() != num_seqs {
        return Err(ModelError::InvalidInput(format!(
            "query_lens length {} does not match num_seqs {num_seqs}",
            input.query_lens.len()
        )));
    }
    if input.seq_slots.len() != num_seqs {
        return Err(ModelError::InvalidInput(format!(
            "seq_slots length {} does not match num_seqs {num_seqs}",
            input.seq_slots.len()
        )));
    }
    if input.max_blocks_per_seq == 0 {
        return Err(ModelError::InvalidInput(
            "max_blocks_per_seq must be positive".to_string(),
        ));
    }
    if block_size == 0 || num_kv_blocks == 0 || state_slots == 0 {
        return Err(ModelError::Backend(
            "model block/state geometry must be positive".to_string(),
        ));
    }
    let block_table_len = num_seqs
        .checked_mul(input.max_blocks_per_seq)
        .ok_or_else(|| {
            ModelError::InvalidInput("block_table length overflows usize".to_string())
        })?;
    if input.block_table.len() != block_table_len {
        return Err(ModelError::InvalidInput(format!(
            "block_table length {} does not match num_seqs * max_blocks_per_seq {block_table_len}",
            input.block_table.len()
        )));
    }
    let max_context_u64 = to_u64_checked(max_context, "max_context")?;
    let block_size_u64 = to_u64_checked(block_size, "block_size")?;
    let num_kv_blocks_u64 = to_u64_checked(num_kv_blocks, "num_kv_blocks")?;
    let state_slots_u64 = to_u64_checked(state_slots, "state_slots")?;
    let vocab_u64 = to_u64_checked(vocab_size, "vocab_size")?;
    let max_blocks_u64 = to_u64_checked(input.max_blocks_per_seq, "max_blocks_per_seq")?;
    let max_kv_tokens = max_blocks_u64
        .checked_mul(block_size_u64)
        .ok_or_else(|| ModelError::InvalidInput("max KV token count overflows".to_string()))?;
    let total_slots = num_kv_blocks_u64
        .checked_mul(block_size_u64)
        .ok_or_else(|| ModelError::InvalidInput("KV slot count overflows".to_string()))?;

    for (index, &token) in input.token_ids.iter().enumerate() {
        if u64::from(token) >= vocab_u64 {
            return Err(ModelError::InvalidInput(format!(
                "token id {token} at token index {index} is outside vocab_size {vocab_size}"
            )));
        }
    }
    for (index, &position) in input.positions.iter().enumerate() {
        if u64::from(position) >= max_context_u64 {
            return Err(ModelError::InvalidInput(format!(
                "position {position} at token {index} is outside max_context {max_context}"
            )));
        }
    }
    for (index, &slot) in input.slot_mapping.iter().enumerate() {
        if slot < 0 || slot as u64 >= total_slots {
            return Err(ModelError::InvalidInput(format!(
                "slot_mapping {slot} at token {index} is outside KV capacity {total_slots}"
            )));
        }
    }

    let mut total_queries = 0_u64;
    let mut seen_slots = BTreeSet::new();
    for seq in 0..num_seqs {
        let seq_len = u64::from(input.seq_lens[seq]);
        let query_len = u64::from(input.query_lens[seq]);
        if query_len > seq_len {
            return Err(ModelError::InvalidInput(format!(
                "seq {seq} query_len {query_len} exceeds seq_len {seq_len}"
            )));
        }
        if seq_len > max_context_u64 {
            return Err(ModelError::InvalidInput(format!(
                "seq {seq} seq_len {seq_len} exceeds max_context {max_context}"
            )));
        }
        if seq_len > max_kv_tokens {
            return Err(ModelError::InvalidInput(format!(
                "seq {seq} seq_len {seq_len} exceeds block table capacity {max_kv_tokens}"
            )));
        }
        total_queries = total_queries
            .checked_add(query_len)
            .ok_or_else(|| ModelError::InvalidInput("total query length overflows".to_string()))?;
        let needed = seq_len.div_ceil(block_size_u64);
        let needed_usize = usize::try_from(needed)
            .map_err(|_| ModelError::InvalidInput("needed KV block count overflows".to_string()))?;
        let row = seq.checked_mul(input.max_blocks_per_seq).ok_or_else(|| {
            ModelError::InvalidInput("block_table row offset overflows".to_string())
        })?;
        for block in 0..needed_usize {
            let block_id = input.block_table[row + block];
            if block_id < 0 || block_id as u64 >= num_kv_blocks_u64 {
                return Err(ModelError::InvalidInput(format!(
                    "seq {seq} block {block} id {block_id} is outside num_kv_blocks {num_kv_blocks}"
                )));
            }
        }
        let slot = input.seq_slots[seq];
        if u64::from(slot) >= state_slots_u64 {
            return Err(ModelError::InvalidInput(format!(
                "seq {seq} state slot {slot} is outside state_slots {state_slots}"
            )));
        }
        if !seen_slots.insert(slot) {
            return Err(ModelError::InvalidInput(format!(
                "seq {seq} reuses state slot {slot}; seq_slots must be distinct"
            )));
        }
    }
    let tokens_u64 = to_u64_checked(tokens, "token count")?;
    if total_queries != tokens_u64 {
        return Err(ModelError::InvalidInput(format!(
            "query_lens sum {total_queries} does not match token count {tokens}"
        )));
    }
    let num_seqs_u64 = to_u64_checked(num_seqs, "num_seqs")?;
    let use_decode_attention =
        tokens_u64 == num_seqs_u64 && input.query_lens.iter().all(|&query_len| query_len == 1);
    Ok(ValidatedForward {
        num_seqs,
        tokens,
        use_decode_attention,
    })
}

pub(super) fn host_dimension(value: u64) -> Result<usize, ModelError> {
    usize::try_from(value).map_err(|_| {
        ModelError::Weights(format!(
            "tensor dimension {value} exceeds host address space"
        ))
    })
}

fn to_u64_checked(value: usize, what: &str) -> Result<u64, ModelError> {
    u64::try_from(value)
        .map_err(|_| ModelError::InvalidInput(format!("{what} {value} exceeds u64")))
}

#[cfg(test)]
mod tests {
    use super::{rotary_cache_values, update_ple_history, validate_forward_input};
    use crate::ModelError;
    use crate::qwen4::model::Qwen4ForwardInput;

    const VALID_TOKENS: [u32; 4] = [1, 100, 200, 300];
    const VALID_POSITIONS: [u32; 4] = [0, 1, 2, 3];
    const VALID_SLOTS: [i32; 4] = [0, 1, 2, 3];
    const VALID_BLOCKS: [i32; 4] = [0, 1, 2, 3];
    const DUAL_BLOCKS: [i32; 8] = [0, 1, 2, 3, 0, 1, 2, 3];

    fn valid_input() -> Qwen4ForwardInput<'static> {
        Qwen4ForwardInput {
            token_ids: &VALID_TOKENS,
            positions: &VALID_POSITIONS,
            slot_mapping: &VALID_SLOTS,
            block_table: &VALID_BLOCKS,
            max_blocks_per_seq: 4,
            seq_lens: &[4],
            query_lens: &[4],
            seq_slots: &[0],
        }
    }

    #[test]
    fn rotary_cache_matches_neox_cos_sin_layout() {
        let values = rotary_cache_values(3, 4, 10_000.0);
        assert!(values.is_ok());
        let values = match values {
            Ok(values) => values,
            Err(_) => return,
        };
        assert_eq!(values.len(), 12);
        // position 0: cos(0)=1, sin(0)=0
        assert!((values[0] - 1.0).abs() < 1e-6);
        assert!((values[1] - 1.0).abs() < 1e-6);
        assert!(values[2].abs() < 1e-6);
        assert!(values[3].abs() < 1e-6);
        // position 1: frequencies 1 and 10_000^-0.5 = 0.01
        let angle0 = 1.0_f64;
        let angle1 = 0.01_f64;
        let expected = [
            angle0.cos() as f32,
            angle1.cos() as f32,
            angle0.sin() as f32,
            angle1.sin() as f32,
        ];
        for (index, &expected_value) in expected.iter().enumerate() {
            let actual = values[4 + index];
            assert!(
                (actual - expected_value).abs() < 1e-6,
                "index {index}: {actual} vs {expected_value}"
            );
        }
        assert!(matches!(
            rotary_cache_values(0, 4, 10_000.0),
            Err(ModelError::Config(_))
        ));
        assert!(matches!(
            rotary_cache_values(2, 3, 10_000.0),
            Err(ModelError::Config(_))
        ));
    }

    #[test]
    fn ple_history_update_keeps_tail_across_steps() {
        let initial = [2_u32, 2];
        let first = match update_ple_history(&initial, &[1, 100, 200, 300], 2) {
            Ok(history) => history,
            Err(_) => return,
        };
        assert_eq!(first, vec![200, 300]);
        let second = match update_ple_history(&first, &[823], 2) {
            Ok(history) => history,
            Err(_) => return,
        };
        assert_eq!(second, vec![300, 823]);
        let short = match update_ple_history(&initial, &[7], 2) {
            Ok(history) => history,
            Err(_) => return,
        };
        assert_eq!(short, vec![2, 7]);
        assert!(matches!(
            update_ple_history(&[2], &[7], 2),
            Err(ModelError::InvalidInput(_))
        ));
    }

    #[test]
    fn forward_validation_accepts_and_rejects_batches() {
        let valid = valid_input();
        let accepted = validate_forward_input(&valid, 128, 16, 32, 1, 6400);
        assert!(
            matches!(accepted, Ok(result) if result.num_seqs == 1 && result.tokens == 4 && !result.use_decode_attention)
        );

        let bad_tokens = Qwen4ForwardInput {
            token_ids: &[1, 100, 200, 6400],
            ..valid_input()
        };
        assert!(matches!(
            validate_forward_input(&bad_tokens, 128, 16, 32, 1, 6400),
            Err(ModelError::InvalidInput(_))
        ));

        let bad_positions = Qwen4ForwardInput {
            positions: &[0, 1, 2, 128],
            ..valid_input()
        };
        assert!(matches!(
            validate_forward_input(&bad_positions, 128, 16, 32, 1, 6400),
            Err(ModelError::InvalidInput(_))
        ));

        let bad_block = Qwen4ForwardInput {
            block_table: &[32, 1, 2, 3],
            ..valid_input()
        };
        assert!(matches!(
            validate_forward_input(&bad_block, 128, 16, 32, 1, 6400),
            Err(ModelError::InvalidInput(_))
        ));

        let bad_slot = Qwen4ForwardInput {
            slot_mapping: &[0, 1, 2, 512],
            ..valid_input()
        };
        assert!(matches!(
            validate_forward_input(&bad_slot, 128, 16, 32, 1, 6400),
            Err(ModelError::InvalidInput(_))
        ));

        let bad_lengths = Qwen4ForwardInput {
            query_lens: &[3],
            ..valid_input()
        };
        assert!(matches!(
            validate_forward_input(&bad_lengths, 128, 16, 32, 1, 6400),
            Err(ModelError::InvalidInput(_))
        ));

        let duplicate_slot = Qwen4ForwardInput {
            seq_lens: &[2, 2],
            query_lens: &[2, 2],
            seq_slots: &[0, 0],
            block_table: &DUAL_BLOCKS,
            ..valid_input()
        };
        assert!(matches!(
            validate_forward_input(&duplicate_slot, 128, 16, 32, 1, 6400),
            Err(ModelError::InvalidInput(_))
        ));

        let prefix_slot = Qwen4ForwardInput {
            seq_lens: &[2, 2],
            query_lens: &[2, 2],
            seq_slots: &[0, 1],
            block_table: &DUAL_BLOCKS,
            ..valid_input()
        };
        assert!(matches!(
            validate_forward_input(&prefix_slot, 128, 16, 32, 1, 6400),
            Err(ModelError::InvalidInput(_))
        ));

        let decode = Qwen4ForwardInput {
            token_ids: &[5],
            positions: &[4],
            slot_mapping: &[4],
            block_table: &VALID_BLOCKS,
            max_blocks_per_seq: 4,
            seq_lens: &[5],
            query_lens: &[1],
            seq_slots: &[0],
        };
        let accepted = validate_forward_input(&decode, 128, 16, 32, 1, 6400);
        assert!(matches!(accepted, Ok(result) if result.use_decode_attention));
    }
}
