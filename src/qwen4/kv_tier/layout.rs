// SPDX-License-Identifier: Apache-2.0

//! Deterministic 4KiB page geometry for the tiered Qwen4 KV store.
//!
//! All full-attention K/V matrices are concatenated into one fixed byte
//! stream with no per-matrix padding:
//!
//! `matrix_index = (layer_slot * num_kv_blocks + block_id) * 2 + is_v`
//! `byte_offset  = matrix_index * matrix_bytes + block_offset * storage_row_bytes`
//! `page_id      = byte_offset / 4096`
//! `total_pages  = ceil(num_matrices * matrix_bytes / 4096)`
//!
//! `matrix_bytes = block_size * storage_row_bytes`, where `storage_row_bytes`
//! depends on the quantization mode (see [`Qwen4KvQuant`]). Rows and matrices
//! may share pages and cross page boundaries; every valid row range lies inside
//! `total_bytes`.

use kestrel_storage::PAGE_SIZE;

use super::quant::Qwen4KvQuant;
use crate::ModelError;

const PAGE_SIZE_U64: u64 = PAGE_SIZE as u64;

#[derive(Debug, Clone, Copy)]
pub(super) struct TierLayout {
    pub(super) num_kv_layers: usize,
    pub(super) num_kv_blocks: usize,
    pub(super) block_size: usize,
    pub(super) row_elements: usize,
    pub(super) compute_row_bytes: usize,
    pub(super) storage_row_bytes: usize,
    pub(super) quant: Qwen4KvQuant,
    pub(super) matrix_bytes: u64,
    pub(super) total_bytes: u64,
    pub(super) total_pages: u64,
}

impl TierLayout {
    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub(super) fn new(
        num_kv_layers: usize,
        num_kv_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
        elem_size: u64,
        quant: Qwen4KvQuant,
    ) -> Result<Self, ModelError> {
        if num_kv_blocks == 0
            || block_size == 0
            || num_kv_heads == 0
            || head_dim == 0
            || elem_size == 0
        {
            return Err(ModelError::Config(
                "KV tier requires positive block, block size, head, and element sizes".to_string(),
            ));
        }
        let kv_heads_u64 = to_u64(num_kv_heads, "num_kv_heads")?;
        let head_dim_u64 = to_u64(head_dim, "head_dim")?;
        let row_elements_u64 = kv_heads_u64.checked_mul(head_dim_u64).ok_or_else(|| {
            ModelError::Config("KV tier row element count overflows u64".to_string())
        })?;
        let row_elements = usize::try_from(row_elements_u64).map_err(|_| {
            ModelError::Config("KV tier row element count exceeds addressable usize".to_string())
        })?;
        let compute_row_bytes_u64 = row_elements_u64
            .checked_mul(elem_size)
            .ok_or_else(|| ModelError::Config("KV tier row byte size overflows u64".to_string()))?;
        let compute_row_bytes = usize::try_from(compute_row_bytes_u64).map_err(|_| {
            ModelError::Config("KV tier row byte size exceeds addressable usize".to_string())
        })?;
        let storage_row_bytes = quant.storage_row_bytes(row_elements, elem_size)?;
        let storage_row_bytes_u64 = to_u64(storage_row_bytes, "storage_row_bytes")?;
        let block_size_u64 = to_u64(block_size, "block_size")?;
        let matrix_bytes = block_size_u64
            .checked_mul(storage_row_bytes_u64)
            .ok_or_else(|| {
                ModelError::Config("KV tier matrix byte size overflows u64".to_string())
            })?;
        let layers_u64 = to_u64(num_kv_layers, "num_kv_layers")?;
        let blocks_u64 = to_u64(num_kv_blocks, "num_kv_blocks")?;
        let num_matrices = layers_u64
            .checked_mul(blocks_u64)
            .and_then(|value| value.checked_mul(2))
            .ok_or_else(|| ModelError::Config("KV tier matrix count overflows u64".to_string()))?;
        let total_bytes = num_matrices.checked_mul(matrix_bytes).ok_or_else(|| {
            ModelError::Config("KV tier total byte size overflows u64".to_string())
        })?;
        let total_pages = total_bytes.div_ceil(PAGE_SIZE_U64);
        total_pages.checked_mul(PAGE_SIZE_U64).ok_or_else(|| {
            ModelError::Config("KV tier total page byte size overflows u64".to_string())
        })?;
        Ok(Self {
            num_kv_layers,
            num_kv_blocks,
            block_size,
            row_elements,
            compute_row_bytes,
            storage_row_bytes,
            quant,
            matrix_bytes,
            total_bytes,
            total_pages,
        })
    }

    pub(super) fn check_layer_slot(&self, layer_slot: usize) -> Result<(), ModelError> {
        if layer_slot >= self.num_kv_layers {
            return Err(ModelError::Backend(format!(
                "KV tier layer slot {layer_slot} is outside {} full-attention layers",
                self.num_kv_layers
            )));
        }
        Ok(())
    }

    pub(super) fn check_block_row(
        &self,
        block_id: usize,
        block_offset: usize,
    ) -> Result<(), ModelError> {
        if block_id >= self.num_kv_blocks {
            return Err(ModelError::Backend(format!(
                "KV tier block id {block_id} is outside num_kv_blocks {}",
                self.num_kv_blocks
            )));
        }
        if block_offset >= self.block_size {
            return Err(ModelError::Backend(format!(
                "KV tier block offset {block_offset} is outside block_size {}",
                self.block_size
            )));
        }
        Ok(())
    }

    pub(super) fn matrix_byte_base(
        &self,
        layer_slot: usize,
        block_id: usize,
        is_v: bool,
    ) -> Result<u64, ModelError> {
        self.check_layer_slot(layer_slot)?;
        self.check_block_row(block_id, 0)?;
        let layer_u64 = to_u64(layer_slot, "layer_slot")?;
        let block_u64 = to_u64(block_id, "block_id")?;
        let blocks_u64 = to_u64(self.num_kv_blocks, "num_kv_blocks")?;
        let is_v_u64 = u64::from(is_v);
        let matrix_index = layer_u64
            .checked_mul(blocks_u64)
            .and_then(|value| value.checked_add(block_u64))
            .and_then(|value| value.checked_mul(2))
            .and_then(|value| value.checked_add(is_v_u64))
            .ok_or_else(|| ModelError::Backend("KV tier matrix index overflows u64".to_string()))?;
        matrix_index.checked_mul(self.matrix_bytes).ok_or_else(|| {
            ModelError::Backend("KV tier matrix byte base overflows u64".to_string())
        })
    }

    /// Global byte offset of the first stored byte of one K or V row.
    pub(super) fn row_byte_offset(
        &self,
        layer_slot: usize,
        block_id: usize,
        block_offset: usize,
        is_v: bool,
    ) -> Result<u64, ModelError> {
        self.check_block_row(block_id, block_offset)?;
        let base = self.matrix_byte_base(layer_slot, block_id, is_v)?;
        let offset_in_matrix = to_u64(block_offset, "block_offset")?
            .checked_mul(to_u64(self.storage_row_bytes, "storage_row_bytes")?)
            .ok_or_else(|| ModelError::Backend("KV tier row offset overflows u64".to_string()))?;
        let start = base
            .checked_add(offset_in_matrix)
            .ok_or_else(|| ModelError::Backend("KV tier row offset overflows u64".to_string()))?;
        let end = start
            .checked_add(to_u64(self.storage_row_bytes, "storage_row_bytes")?)
            .ok_or_else(|| ModelError::Backend("KV tier row range overflows u64".to_string()))?;
        if end > self.total_bytes {
            return Err(ModelError::Backend(format!(
                "KV tier row range {start}..{end} exceeds total bytes {}",
                self.total_bytes
            )));
        }
        Ok(start)
    }

    /// Resolves a valid global byte offset to its 4KiB page id.
    pub(super) fn page_for_offset(&self, offset: u64) -> Result<u64, ModelError> {
        if offset >= self.total_bytes {
            return Err(ModelError::Backend(format!(
                "KV tier byte offset {offset} is outside total bytes {}",
                self.total_bytes
            )));
        }
        let page = offset / PAGE_SIZE_U64;
        self.validate_page(page)?;
        Ok(page)
    }

    pub(super) fn validate_page(&self, id: u64) -> Result<(), ModelError> {
        if id >= self.total_pages {
            return Err(ModelError::Backend(format!(
                "KV tier page {id} is outside total page count {}",
                self.total_pages
            )));
        }
        Ok(())
    }
}

fn to_u64(value: usize, what: &str) -> Result<u64, ModelError> {
    u64::try_from(value).map_err(|_| ModelError::Config(format!("KV tier {what} exceeds u64")))
}
