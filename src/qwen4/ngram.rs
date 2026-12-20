// SPDX-License-Identifier: Apache-2.0

//! Exact pure-Rust port of `Qwen4MoeTextNGramEmbedding` determinism.
//!
//! The constants and formulas mirror `transformers` 5.27.1
//! `modeling_qwen4_moe.py`: splitmix64 layer multipliers, nth-prime head
//! vocabularies/offsets, coalesced padded table size, and the row-id hash
//! `XOR(tokens * multipliers) mod head_vocab_size + head_offset` computed with
//! PyTorch int64 wrapping arithmetic and signed Euclidean remainder.

use super::config::Qwen4TextConfig;
use crate::ModelError;

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10_007;
const MAX_LONG: u64 = i64::MAX as u64;

/// One mixing step of the 64-bit SplitMix PRNG (`_splitmix64` in modeling).
pub fn splitmix64(value: u64) -> u64 {
    let mut value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

/// Build the per-layer token multipliers (`_build_layer_multipliers`).
///
/// `seed` is interpreted as an arbitrary-width signed integer; arithmetic matches
/// wrapping modulo 2^64 (`& 0xffff_ffff_ffff_ffff`) at the point of use.
pub fn build_layer_multipliers(
    unigram_vocab_size: usize,
    ngram_size: usize,
    ple_layer_index: usize,
    seed: i64,
) -> Vec<u64> {
    let vocab = (unigram_vocab_size as u64).max(1);
    let multiplier_max = MAX_LONG / vocab;
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed =
        (seed as i128).wrapping_add((PRIME_1 as i128).wrapping_mul(ple_layer_index as i128));
    let mut multipliers = Vec::with_capacity(ngram_size);
    for index in 0..ngram_size {
        let gamma_step = (SPLITMIX_GAMMA as i128).wrapping_mul((index as i128).wrapping_add(1));
        let value = base_seed.wrapping_add(gamma_step) as u64;
        let mixed = splitmix64(value);
        let multiplier = 2u64.wrapping_mul(mixed % half_bound).wrapping_add(1);
        multipliers.push(multiplier);
    }
    multipliers
}

/// Deterministic primality test matching `_is_prime` for `u64` inputs.
pub fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value == 2 {
        return true;
    }
    if value.is_multiple_of(2) {
        return false;
    }
    let mut divisor = 3u64;
    while divisor <= value / divisor {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor = divisor.saturating_add(2);
    }
    true
}

/// Return the `count`-th prime strictly after `start` (`_find_nth_prime_after`).
pub fn find_nth_prime_after(start: u64, count: u64) -> Result<u64, ModelError> {
    let mut prime = start;
    for _ in 0..count {
        loop {
            prime = prime
                .checked_add(1)
                .ok_or_else(|| ModelError::Config("nth-prime search overflowed u64".to_string()))?;
            if is_prime(prime) {
                break;
            }
        }
    }
    Ok(prime)
}

/// Derived per-PLE-layer n-gram head metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramHeadLayout {
    pub ngram_heads: usize,
    pub head_vocab_sizes: Vec<u32>,
    pub head_offsets: Vec<u32>,
    pub total_vocab_size: u32,
    pub padded_vocab_size: usize,
    pub head_dim_per_ngram: usize,
}

/// Compute prime head vocabularies/offsets and the padded table size for a
/// PLE hash slot (`ple_layer_index` is the position in sorted `ple_layer_ids`).
pub fn compute_head_layout(
    ngram_size: usize,
    heads_per_ngram: usize,
    ngram_vocab_size_base: usize,
    make_ngram_vocab_size_divisible_by: usize,
    ple_layer_index: usize,
    ple_embed_dim: usize,
) -> Result<NgramHeadLayout, ModelError> {
    let orders = ngram_size
        .checked_sub(1)
        .filter(|&orders| orders >= 1)
        .ok_or_else(|| ModelError::Config(format!("ngram_size {ngram_size} must be at least 2")))?;
    let ngram_heads = orders
        .checked_mul(heads_per_ngram)
        .ok_or_else(|| ModelError::Config("ngram_heads overflows usize".to_string()))?;
    if ngram_heads == 0 {
        return Err(ModelError::Config(
            "ngram_heads must be positive".to_string(),
        ));
    }
    if ple_embed_dim == 0 || !ple_embed_dim.is_multiple_of(ngram_heads) {
        return Err(ModelError::Config(format!(
            "ple_embed_dim {ple_embed_dim} must be positive and divisible by ngram_heads {ngram_heads}"
        )));
    }
    if ngram_vocab_size_base == 0 {
        return Err(ModelError::Config(
            "ngram_vocab_size_base must be positive".to_string(),
        ));
    }
    if make_ngram_vocab_size_divisible_by == 0 {
        return Err(ModelError::Config(
            "make_ngram_vocab_size_divisible_by must be positive".to_string(),
        ));
    }
    let base_start = u64::try_from(ngram_vocab_size_base - 1)
        .map_err(|_| ModelError::Config("ngram_vocab_size_base exceeds u64".to_string()))?;
    let divisor = u64::try_from(make_ngram_vocab_size_divisible_by).map_err(|_| {
        ModelError::Config("make_ngram_vocab_size_divisible_by exceeds u64".to_string())
    })?;
    let mut head_vocab_sizes = Vec::with_capacity(ngram_heads);
    let mut head_offsets = Vec::with_capacity(ngram_heads);
    let mut total_vocab_size = 0u64;
    for head_idx in 0..ngram_heads {
        let global_head_idx = ple_layer_index
            .checked_mul(ngram_heads)
            .and_then(|base| base.checked_add(head_idx))
            .ok_or_else(|| ModelError::Config("PLE global head index overflows".to_string()))?;
        let count_u128 = (global_head_idx as u128)
            .checked_add(1)
            .ok_or_else(|| ModelError::Config("PLE head prime count overflows".to_string()))?;
        let count = u64::try_from(count_u128)
            .map_err(|_| ModelError::Config("PLE head prime count exceeds u64".to_string()))?;
        let size = find_nth_prime_after(base_start, count)?;
        let size_u32 = u32::try_from(size).map_err(|_| {
            ModelError::Config(format!("n-gram head vocab size {size} exceeds u32"))
        })?;
        let offset_u32 = u32::try_from(total_vocab_size).map_err(|_| {
            ModelError::Config(format!("n-gram head offset {total_vocab_size} exceeds u32"))
        })?;
        head_vocab_sizes.push(size_u32);
        head_offsets.push(offset_u32);
        total_vocab_size = total_vocab_size.checked_add(size).ok_or_else(|| {
            ModelError::Config("total n-gram vocab size overflows u64".to_string())
        })?;
    }
    let total_vocab_u32 = u32::try_from(total_vocab_size).map_err(|_| {
        ModelError::Config(format!(
            "total n-gram vocab size {total_vocab_size} exceeds u32"
        ))
    })?;
    let padded_vocab_size = total_vocab_size
        .checked_add(divisor - 1)
        .and_then(|value| value.checked_div(divisor))
        .and_then(|value| value.checked_mul(divisor))
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| ModelError::Config("padded n-gram vocab size overflows".to_string()))?;
    if padded_vocab_size > u32::MAX as usize {
        return Err(ModelError::Config(format!(
            "padded n-gram vocab size {padded_vocab_size} exceeds the u32 row-id range"
        )));
    }
    Ok(NgramHeadLayout {
        ngram_heads,
        head_vocab_sizes,
        head_offsets,
        total_vocab_size: total_vocab_u32,
        padded_vocab_size,
        head_dim_per_ngram: ple_embed_dim / ngram_heads,
    })
}

/// Single-sequence `_shift_right_ignore_eos` semantics: an EOS resets the
/// valid segment so history across the EOS becomes EOS padding.
pub fn shift_right_ignore_eos(token_ids: &[u32], shift: usize, eos_token_id: u32) -> Vec<u32> {
    if shift == 0 {
        return token_ids.to_vec();
    }
    let mut result = Vec::with_capacity(token_ids.len());
    let mut previous_eos: Option<usize> = None;
    for (index, &token) in token_ids.iter().enumerate() {
        let segment_start = match previous_eos {
            Some(position) => position + 1,
            None => 0,
        };
        let valid = index >= shift && index.saturating_sub(segment_start) >= shift;
        if valid {
            result.push(token_ids[index - shift]);
        } else {
            result.push(eos_token_id);
        }
        if token == eos_token_id {
            previous_eos = Some(index);
        }
    }
    result
}

fn shift_with_segment_starts(
    token_ids: &[u32],
    segment_starts: &[usize],
    shift: usize,
    eos_token_id: u32,
) -> Vec<u32> {
    if shift == 0 {
        return token_ids.to_vec();
    }
    let mut result = Vec::with_capacity(token_ids.len());
    for index in 0..token_ids.len() {
        let segment_start = segment_starts.get(index).copied().unwrap_or(0);
        let valid = index >= shift && index.saturating_sub(segment_start) >= shift;
        if valid {
            result.push(token_ids[index - shift]);
        } else {
            result.push(eos_token_id);
        }
    }
    result
}

fn compute_segment_starts(
    token_history: &[u32],
    context_len: usize,
    current_len: usize,
    eos_token_id: u32,
    seq_idx: Option<&[u32]>,
) -> Result<Vec<usize>, ModelError> {
    if let Some(seq_idx) = seq_idx
        && seq_idx.len() != current_len
    {
        return Err(ModelError::InvalidInput(format!(
            "seq_idx length {} must equal current token count {current_len}",
            seq_idx.len()
        )));
    }
    let mut segment_starts = vec![0usize; token_history.len()];
    let mut previous_eos: Option<usize> = None;
    for (index, &token) in token_history.iter().enumerate() {
        if let Some(position) = previous_eos {
            segment_starts[index] = position + 1;
        }
        if token == eos_token_id {
            previous_eos = Some(index);
        }
    }
    if let Some(seq_idx) = seq_idx {
        // Packed sequence starts mirror the padded `seq_idx[t] != seq_idx[t-1]`
        // mask in `_shift_right_ignore_eos`, applied to the current positions
        // of `token_history` (context prefix positions never start a segment).
        let mut packed_start = 0usize;
        for (index, start) in segment_starts.iter_mut().enumerate() {
            if index >= context_len {
                let current_index = index - context_len;
                if current_index >= 1 && seq_idx[current_index] != seq_idx[current_index - 1] {
                    packed_start = index;
                }
            }
            if packed_start > *start {
                *start = packed_start;
            }
        }
    }
    Ok(segment_starts)
}

/// Per-PLE-layer n-gram hashing configuration and row-id generator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramConfig {
    pub vocab_size: usize,
    pub ngram_size: usize,
    pub context_len: usize,
    pub heads_per_ngram: usize,
    pub ngram_heads: usize,
    pub ple_embed_dim: usize,
    pub head_dim_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub make_ngram_vocab_size_divisible_by: usize,
    /// Position in sorted `ple_layer_ids` (the `ple_layer_index` ctor arg).
    pub ple_layer_index: usize,
    pub seed: i64,
    pub eos_token_id: u32,
    pub layer_multipliers: Vec<u64>,
    pub head_vocab_sizes: Vec<u32>,
    pub head_offsets: Vec<u32>,
    pub total_vocab_size: u32,
    pub padded_vocab_size: usize,
}

impl NgramConfig {
    /// Build for the first PLE hash slot (`ple_layer_index = 0`), matching
    /// checkpoints with a single PLE layer.
    pub fn from_text_config(config: &Qwen4TextConfig) -> Result<Self, ModelError> {
        Self::with_ple_slot(config, 0)
    }

    /// Build for a specific 0-based decoder layer that owns PLE.
    pub fn for_layer(config: &Qwen4TextConfig, layer_idx: usize) -> Result<Self, ModelError> {
        let slot = config
            .ple_slot(layer_idx)
            .ok_or_else(|| ModelError::Config(format!("layer {layer_idx} does not have PLE")))?;
        Self::with_ple_slot(config, slot)
    }

    /// Build for an explicit PLE hash slot.
    pub fn with_ple_slot(
        config: &Qwen4TextConfig,
        ple_layer_index: usize,
    ) -> Result<Self, ModelError> {
        let max_slots = config.ple_layer_ids.len().max(1);
        if ple_layer_index >= max_slots {
            return Err(ModelError::Config(format!(
                "PLE slot {ple_layer_index} is out of range for {max_slots} PLE layer(s)"
            )));
        }
        let layout = compute_head_layout(
            config.ngram_size,
            config.heads_per_ngram,
            config.ngram_vocab_size_base,
            config.make_ngram_vocab_size_divisible_by,
            ple_layer_index,
            config.ple_embed_dim,
        )?;
        if config.split_ngram_parts == 0
            || !layout
                .padded_vocab_size
                .is_multiple_of(config.split_ngram_parts)
        {
            return Err(ModelError::Config(format!(
                "padded n-gram vocab size {} must be divisible by split_ngram_parts {}",
                layout.padded_vocab_size, config.split_ngram_parts
            )));
        }
        let layer_multipliers = build_layer_multipliers(
            config.vocab_size,
            config.ngram_size,
            ple_layer_index,
            config.seed,
        );
        let context_len = config.ngram_size.checked_sub(1).ok_or_else(|| {
            ModelError::Config(format!(
                "ngram_size {} must be at least 2",
                config.ngram_size
            ))
        })?;
        Ok(Self {
            vocab_size: config.vocab_size,
            ngram_size: config.ngram_size,
            context_len,
            heads_per_ngram: config.heads_per_ngram,
            ngram_heads: layout.ngram_heads,
            ple_embed_dim: config.ple_embed_dim,
            head_dim_per_ngram: layout.head_dim_per_ngram,
            ngram_vocab_size_base: config.ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by: config.make_ngram_vocab_size_divisible_by,
            ple_layer_index,
            seed: config.seed,
            eos_token_id: config.eos_token_id,
            layer_multipliers,
            head_vocab_sizes: layout.head_vocab_sizes,
            head_offsets: layout.head_offsets,
            total_vocab_size: layout.total_vocab_size,
            padded_vocab_size: layout.padded_vocab_size,
        })
    }

    pub fn initial_context(&self) -> Vec<u32> {
        vec![self.eos_token_id; self.context_len]
    }

    pub fn multipliers(&self) -> &[u64] {
        &self.layer_multipliers
    }

    /// Generate n-gram head row ids from an explicit previous context.
    ///
    /// Returns `(rows, updated_context)`:
    /// - `rows` is row-major `[current_tokens.len(), ngram_heads]` flattened;
    /// - `updated_context` is the last `context_len` token ids of
    ///   `[previous_context..., current_tokens...]`.
    ///
    /// `current_tokens` must already have padding replaced by `eos_token_id`
    /// (matching `Qwen4MoeTextModel`'s `conv_mask` handling).
    pub fn head_rows(
        &self,
        current_tokens: &[u32],
        previous_context: &[u32],
    ) -> Result<(Vec<u32>, Vec<u32>), ModelError> {
        self.head_rows_with_seq_idx(current_tokens, previous_context, None)
    }

    /// Convenience for a fresh prefill whose previous context is all EOS.
    pub fn head_rows_init(
        &self,
        current_tokens: &[u32],
    ) -> Result<(Vec<u32>, Vec<u32>), ModelError> {
        let previous_context = vec![self.eos_token_id; self.context_len];
        self.head_rows(current_tokens, &previous_context)
    }

    /// Same as [`Self::head_rows`] with optional packed `seq_idx` for the
    /// current tokens (shape `[current_tokens.len()]`; boundaries restart the
    /// n-gram segment, matching modeling's `kwargs["seq_idx"]`).
    pub fn head_rows_with_seq_idx(
        &self,
        current_tokens: &[u32],
        previous_context: &[u32],
        seq_idx: Option<&[u32]>,
    ) -> Result<(Vec<u32>, Vec<u32>), ModelError> {
        if self.context_len != self.ngram_size.saturating_sub(1) || self.ngram_size < 2 {
            return Err(ModelError::Config(format!(
                "invalid n-gram context_len {} for ngram_size {}",
                self.context_len, self.ngram_size
            )));
        }
        if previous_context.len() != self.context_len {
            return Err(ModelError::InvalidInput(format!(
                "previous_context length {} must equal context_len {}",
                previous_context.len(),
                self.context_len
            )));
        }
        if self.ngram_heads == 0
            || self.heads_per_ngram == 0
            || !self.ngram_heads.is_multiple_of(self.heads_per_ngram)
            || self.ngram_heads / self.heads_per_ngram != self.ngram_size - 1
        {
            return Err(ModelError::Config(
                "inconsistent ngram_heads/heads_per_ngram metadata".to_string(),
            ));
        }
        if self.layer_multipliers.len() != self.ngram_size {
            return Err(ModelError::Config(format!(
                "layer_multipliers length {} must equal ngram_size {}",
                self.layer_multipliers.len(),
                self.ngram_size
            )));
        }
        if self.head_vocab_sizes.len() != self.ngram_heads
            || self.head_offsets.len() != self.ngram_heads
        {
            return Err(ModelError::Config(
                "n-gram head vocab/offset table length mismatch".to_string(),
            ));
        }
        if self.head_vocab_sizes.contains(&0) {
            return Err(ModelError::Config(
                "n-gram head vocab sizes must be positive".to_string(),
            ));
        }
        if let Some(seq_idx) = seq_idx
            && seq_idx.len() != current_tokens.len()
        {
            return Err(ModelError::InvalidInput(format!(
                "seq_idx length {} must equal current token count {}",
                seq_idx.len(),
                current_tokens.len()
            )));
        }
        let total_len = self
            .context_len
            .checked_add(current_tokens.len())
            .ok_or_else(|| {
                ModelError::InvalidInput("token history length overflows".to_string())
            })?;
        let mut token_history = Vec::with_capacity(total_len);
        token_history.extend_from_slice(previous_context);
        token_history.extend_from_slice(current_tokens);

        let shifted: Vec<Vec<u32>> = if seq_idx.is_some() {
            let segment_starts = compute_segment_starts(
                &token_history,
                self.context_len,
                current_tokens.len(),
                self.eos_token_id,
                seq_idx,
            )?;
            (0..self.ngram_size)
                .map(|shift| {
                    shift_with_segment_starts(
                        &token_history,
                        &segment_starts,
                        shift,
                        self.eos_token_id,
                    )
                })
                .collect()
        } else {
            (0..self.ngram_size)
                .map(|shift| shift_right_ignore_eos(&token_history, shift, self.eos_token_id))
                .collect()
        };

        let rows_len = current_tokens
            .len()
            .checked_mul(self.ngram_heads)
            .ok_or_else(|| ModelError::InvalidInput("n-gram row count overflows".to_string()))?;
        let mut rows = Vec::with_capacity(rows_len);
        let token_columns: Vec<Vec<u32>> = (self.context_len..total_len)
            .map(|position| {
                shifted
                    .iter()
                    .map(|values| values.get(position).copied().unwrap_or(self.eos_token_id))
                    .collect()
            })
            .collect();
        for column in &token_columns {
            for ngram in 2..=self.ngram_size {
                let mut mixed = 0i64;
                for (&token_value, &multiplier) in
                    column[..ngram].iter().zip(&self.layer_multipliers[..ngram])
                {
                    let term = (token_value as i64).wrapping_mul(multiplier as i64);
                    mixed ^= term;
                }
                let head_base = (ngram - 2) * self.heads_per_ngram;
                let head_end = head_base + self.heads_per_ngram;
                let vocab_sizes =
                    self.head_vocab_sizes
                        .get(head_base..head_end)
                        .ok_or_else(|| {
                            ModelError::Config("n-gram head vocab slice out of range".to_string())
                        })?;
                let head_offsets = self.head_offsets.get(head_base..head_end).ok_or_else(|| {
                    ModelError::Config("n-gram head offset slice out of range".to_string())
                })?;
                for (&vocab_u32, &offset_u32) in vocab_sizes.iter().zip(head_offsets) {
                    let vocab = i64::from(vocab_u32);
                    let remainder = mixed.rem_euclid(vocab);
                    let row = u64::from(offset_u32)
                        + u64::try_from(remainder).map_err(|_| {
                            ModelError::Config("negative n-gram remainder".to_string())
                        })?;
                    let row_u32 = u32::try_from(row).map_err(|_| {
                        ModelError::Config(format!("n-gram row id {row} exceeds u32"))
                    })?;
                    rows.push(row_u32);
                }
            }
        }
        let context_start = total_len - self.context_len;
        let updated_context = token_history[context_start..].to_vec();
        Ok((rows, updated_context))
    }
}
