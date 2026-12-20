// SPDX-License-Identifier: Apache-2.0

//! Sub-batch selection planning for tiered QSA staging.
//!
//! Iterates `[seq, query_len]` sub-batches and maps selected query positions to
//! distinct `(block_id, block_offset)` row keys plus per-token remapped indices.
//! Deterministic key order matches the first appearance in the sub-batch.

use std::collections::HashMap;

use super::super::forward::ForwardEnv;
use super::u32_usize;
use crate::ModelError;

pub(super) struct SelectionGeometry {
    pub(super) tokens: usize,
    pub(super) block_size: usize,
    pub(super) num_kv_blocks: usize,
    pub(super) selected_width: usize,
}

pub(super) struct SubBatchDescriptor {
    flat_start: usize,
    sub_count: usize,
    seq_len: usize,
    row_base: usize,
}

pub(super) struct SubBatchCursor {
    seq: usize,
    sub_start: usize,
    seq_flat_start: usize,
    num_seqs: usize,
    tokens: usize,
    max_blocks: usize,
}

impl SubBatchCursor {
    pub(super) fn new(
        env: &ForwardEnv<'_>,
        geometry: &SelectionGeometry,
    ) -> Result<Self, ModelError> {
        let num_seqs = env.host_seq_lens.len();
        if env.host_query_lens.len() != num_seqs {
            return Err(ModelError::InvalidInput(
                "query_lens length does not match seq_lens".to_string(),
            ));
        }
        let max_blocks = env.host_max_blocks_per_seq;
        let expected_table_len = num_seqs
            .checked_mul(max_blocks)
            .ok_or_else(|| ModelError::InvalidInput("block_table length overflows".to_string()))?;
        if env.host_block_table.len() != expected_table_len {
            return Err(ModelError::InvalidInput(
                "block_table length does not match num_seqs * max_blocks_per_seq".to_string(),
            ));
        }
        Ok(Self {
            seq: 0,
            sub_start: 0,
            seq_flat_start: 0,
            num_seqs,
            tokens: geometry.tokens,
            max_blocks,
        })
    }

    pub(super) fn next(
        &mut self,
        env: &ForwardEnv<'_>,
        query_batch: usize,
    ) -> Result<Option<SubBatchDescriptor>, ModelError> {
        while self.seq < self.num_seqs {
            let query_len = u32_usize(env.host_query_lens[self.seq], "query_len")?;
            let seq_len = u32_usize(env.host_seq_lens[self.seq], "seq_len")?;
            if query_len > seq_len {
                return Err(ModelError::InvalidInput(format!(
                    "seq {} query_len {query_len} exceeds seq_len {seq_len}",
                    self.seq
                )));
            }
            let seq_end = self
                .seq_flat_start
                .checked_add(query_len)
                .ok_or_else(|| ModelError::InvalidInput("token offset overflows".to_string()))?;
            if seq_end > self.tokens {
                return Err(ModelError::InvalidInput(
                    "query_lens exceed token_ids length".to_string(),
                ));
            }
            let row_base = self
                .seq
                .checked_mul(self.max_blocks)
                .ok_or_else(|| ModelError::InvalidInput("block_table row overflows".to_string()))?;
            if self.sub_start < query_len {
                let sub_count = (query_len - self.sub_start).min(query_batch);
                let flat_start =
                    self.seq_flat_start
                        .checked_add(self.sub_start)
                        .ok_or_else(|| {
                            ModelError::InvalidInput("token offset overflows".to_string())
                        })?;
                let descriptor = SubBatchDescriptor {
                    flat_start,
                    sub_count,
                    seq_len,
                    row_base,
                };
                self.sub_start = self.sub_start.checked_add(sub_count).ok_or_else(|| {
                    ModelError::InvalidInput("sub-batch offset overflows".to_string())
                })?;
                return Ok(Some(descriptor));
            }
            self.seq += 1;
            self.seq_flat_start = seq_end;
            self.sub_start = 0;
        }
        if self.seq_flat_start != self.tokens {
            return Err(ModelError::InvalidInput(
                "query_lens do not cover token_ids".to_string(),
            ));
        }
        Ok(None)
    }
}

#[derive(Default)]
pub(super) struct SubBatchPlan {
    pub(super) flat_start: usize,
    pub(super) sub_count: usize,
    pub(super) keys: Vec<(usize, usize)>,
    pub(super) remapped: Vec<i32>,
}

impl SubBatchPlan {
    pub(super) fn build(
        &mut self,
        env: &ForwardEnv<'_>,
        selected_words: &[[u8; 4]],
        geometry: &SelectionGeometry,
        descriptor: SubBatchDescriptor,
        key_map: &mut HashMap<(usize, usize), i32>,
    ) -> Result<(), ModelError> {
        self.flat_start = descriptor.flat_start;
        self.sub_count = descriptor.sub_count;
        self.keys.clear();
        self.remapped.clear();
        key_map.clear();
        let max_entries = descriptor
            .sub_count
            .checked_mul(geometry.selected_width)
            .ok_or_else(|| ModelError::Backend("KV tier selected entries overflow".to_string()))?;
        if self.keys.capacity() < max_entries {
            self.keys.try_reserve_exact(max_entries).map_err(|_| {
                ModelError::Backend("failed to reserve KV tier staged keys".to_string())
            })?;
        }
        if self.remapped.capacity() < max_entries {
            self.remapped.try_reserve_exact(max_entries).map_err(|_| {
                ModelError::Backend("failed to reserve KV tier remapped selection".to_string())
            })?;
        }
        if key_map.capacity() < max_entries {
            key_map.try_reserve(max_entries).map_err(|_| {
                ModelError::Backend("failed to reserve KV tier key map".to_string())
            })?;
        }
        for token_offset in 0..descriptor.sub_count {
            let token_index = descriptor
                .flat_start
                .checked_add(token_offset)
                .ok_or_else(|| ModelError::InvalidInput("token index overflows".to_string()))?;
            let base = token_index
                .checked_mul(geometry.selected_width)
                .ok_or_else(|| {
                    ModelError::Backend("KV tier selected row offset overflows".to_string())
                })?;
            let row_end = base.checked_add(geometry.selected_width).ok_or_else(|| {
                ModelError::Backend("KV tier selected row offset overflows".to_string())
            })?;
            let row = selected_words.get(base..row_end).ok_or_else(|| {
                ModelError::Backend("KV tier selected row is out of range".to_string())
            })?;
            for &word in row {
                let entry = i32::from_ne_bytes(word);
                let mapped = if entry < 0 {
                    -1
                } else {
                    let position = usize::try_from(entry).map_err(|_| {
                        ModelError::Backend("KV tier selected position exceeds usize".to_string())
                    })?;
                    if position >= descriptor.seq_len {
                        -1
                    } else {
                        let block_pos = position / geometry.block_size;
                        let block_offset = position % geometry.block_size;
                        let table_index =
                            descriptor.row_base.checked_add(block_pos).ok_or_else(|| {
                                ModelError::InvalidInput("block_table index overflows".to_string())
                            })?;
                        let block_id = *env.host_block_table.get(table_index).ok_or_else(|| {
                            ModelError::InvalidInput(
                                "block_table index is out of range".to_string(),
                            )
                        })?;
                        if block_id < 0 || block_id as usize >= geometry.num_kv_blocks {
                            return Err(ModelError::InvalidInput(format!(
                                "block id {block_id} is outside num_kv_blocks {}",
                                geometry.num_kv_blocks
                            )));
                        }
                        let key = (block_id as usize, block_offset);
                        if let Some(&staged_index) = key_map.get(&key) {
                            staged_index
                        } else {
                            let staged_index = i32::try_from(self.keys.len()).map_err(|_| {
                                ModelError::Backend(
                                    "KV tier staged row index exceeds i32".to_string(),
                                )
                            })?;
                            key_map.insert(key, staged_index);
                            self.keys.push(key);
                            staged_index
                        }
                    }
                };
                self.remapped.push(mapped);
            }
        }
        Ok(())
    }
}
