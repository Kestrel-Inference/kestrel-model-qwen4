// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{Buffer, Context, Stream, TensorView};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT32};
use kestrel_dflash2::DraftConfig;

use super::super::helpers::rotary_cache_values;
use super::ModelError;
use crate::device;
use crate::error::backend_error;

pub(super) const CONTEXT_CHUNK: usize = 64;
const METADATA_ALIGN: u64 = 256;
const METADATA_WORD_SIZE: usize = 4;
const METADATA_WORD_BYTES: u64 = METADATA_WORD_SIZE as u64;
const SELECTOR_WORD_BYTES: u64 = 4;

pub(super) struct RingKv {
    pub(super) k: Buffer,
    pub(super) v: Buffer,
}

pub(super) fn ring_slot_bytes(
    config: &DraftConfig,
    elem_size: u64,
    ring_size: usize,
) -> Result<u64, ModelError> {
    device::shape_bytes(
        &[
            device::to_u64(ring_size, "dflash2 ring_size")?,
            device::to_u64(config.num_key_value_heads, "num_key_value_heads")?,
            device::to_u64(config.head_dim, "head_dim")?,
        ],
        elem_size,
    )
}

pub(super) fn allocate_rings(
    ctx: &Context,
    config: &DraftConfig,
    elem_size: u64,
    ring_size: usize,
    total_slots: usize,
) -> Result<Vec<RingKv>, ModelError> {
    let shape = [
        device::to_u64(total_slots, "dflash2 total slots")?,
        device::to_u64(ring_size, "dflash2 ring_size")?,
        device::to_u64(config.num_key_value_heads, "num_key_value_heads")?,
        device::to_u64(config.head_dim, "head_dim")?,
    ];
    let mut rings = Vec::new();
    rings
        .try_reserve_exact(config.num_hidden_layers)
        .map_err(|_| ModelError::Backend("failed to reserve dflash2 rings".to_string()))?;
    for _ in 0..config.num_hidden_layers {
        let k = device::alloc_shape(ctx, &shape, elem_size)?;
        let v = device::alloc_shape(ctx, &shape, elem_size)?;
        rings.push(RingKv { k, v });
    }
    Ok(rings)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DraftMetadataLayout {
    pub(super) positions_offset: u64,
    pub(super) slot_mapping_offset: u64,
    pub(super) token_ids_offset: u64,
    pub(super) uniforms_offset: u64,
    pub(super) meta_bytes: u64,
    pub(super) uniform_bytes: u64,
    pub(super) total_bytes: u64,
}

impl DraftMetadataLayout {
    pub(super) fn new(meta_capacity: usize, uniform_capacity: usize) -> Result<Self, ModelError> {
        let meta = device::to_u64(meta_capacity, "dflash2 metadata capacity")?;
        let uniforms = device::to_u64(uniform_capacity, "dflash2 uniform capacity")?;
        let meta_bytes = meta.checked_mul(METADATA_WORD_BYTES).ok_or_else(|| {
            ModelError::Backend("dflash2 metadata capacity overflows u64".to_string())
        })?;
        let uniform_bytes = uniforms.checked_mul(METADATA_WORD_BYTES).ok_or_else(|| {
            ModelError::Backend("dflash2 uniform capacity overflows u64".to_string())
        })?;
        let positions_offset = 0;
        let slot_mapping_offset = section_end(positions_offset, meta_bytes, "dflash2 positions")?;
        let token_ids_offset =
            section_end(slot_mapping_offset, meta_bytes, "dflash2 slot mapping")?;
        let uniforms_offset = section_end(token_ids_offset, meta_bytes, "dflash2 token ids")?;
        let total_bytes = section_end(uniforms_offset, uniform_bytes, "dflash2 uniforms")?;
        Ok(Self {
            positions_offset,
            slot_mapping_offset,
            token_ids_offset,
            uniforms_offset,
            meta_bytes,
            uniform_bytes,
            total_bytes,
        })
    }
}

fn section_end(offset: u64, bytes: u64, what: &str) -> Result<u64, ModelError> {
    let end = offset
        .checked_add(bytes)
        .ok_or_else(|| ModelError::Backend(format!("{what} metadata offset overflows u64")))?;
    let aligned = end
        .checked_add(METADATA_ALIGN - 1)
        .map(|value| value & !(METADATA_ALIGN - 1))
        .ok_or_else(|| ModelError::Backend(format!("{what} metadata alignment overflows u64")))?;
    Ok(aligned)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SelectorOutputLayout {
    pub(super) proposals_offset: u64,
    pub(super) candidate_ids_offset: u64,
    pub(super) q_offset: u64,
    pub(super) proposals_bytes: u64,
    pub(super) row_matrix_bytes: u64,
    pub(super) total_bytes: u64,
}

impl SelectorOutputLayout {
    pub(super) fn new(rows: usize, top_k: usize) -> Result<Self, ModelError> {
        let rows_u64 = device::to_u64(rows, "dflash2 selector rows")?;
        let top_k_u64 = device::to_u64(top_k, "dflash2 selector top_k")?;
        let proposals_bytes = rows_u64
            .checked_mul(SELECTOR_WORD_BYTES)
            .ok_or_else(|| ModelError::Backend("dflash2 selector proposals overflow u64".into()))?;
        let elements = rows_u64
            .checked_mul(top_k_u64)
            .ok_or_else(|| ModelError::Backend("dflash2 selector elements overflow u64".into()))?;
        let row_matrix_bytes = elements
            .checked_mul(SELECTOR_WORD_BYTES)
            .ok_or_else(|| ModelError::Backend("dflash2 selector q overflow u64".into()))?;
        let proposals_offset = 0;
        let candidate_ids_offset = section_end(
            proposals_offset,
            proposals_bytes,
            "dflash2 selector proposals",
        )?;
        let q_offset = section_end(
            candidate_ids_offset,
            row_matrix_bytes,
            "dflash2 selector candidate ids",
        )?;
        let total_bytes = section_end(q_offset, row_matrix_bytes, "dflash2 selector q")?;
        Ok(Self {
            proposals_offset,
            candidate_ids_offset,
            q_offset,
            proposals_bytes,
            row_matrix_bytes,
            total_bytes,
        })
    }
}

pub(super) struct DraftWorkspace {
    pub(super) chunk_capacity: usize,
    pub(super) metadata: Buffer,
    pub(super) metadata_layout: DraftMetadataLayout,
    pub(super) metadata_host: Vec<u8>,
    pub(super) rope_cache: Buffer,

    pub(super) hidden_a: Buffer,
    pub(super) hidden_b: Buffer,
    pub(super) norm: Buffer,
    pub(super) conv_in: Buffer,
    pub(super) conv_finish: Buffer,
    pub(super) linear_out: Buffer,
    pub(super) delta: Buffer,
    pub(super) q_raw: Buffer,
    pub(super) q: Buffer,
    pub(super) k_raw: Buffer,
    pub(super) k: Buffer,
    pub(super) v: Buffer,
    pub(super) attn_out: Buffer,
    pub(super) gate_up: Buffer,
    pub(super) mlp_hidden: Buffer,
    pub(super) final_hidden: Buffer,
    pub(super) hidden_proj: Buffer,
    pub(super) logits: Buffer,
    pub(super) topk_logits: Buffer,
    pub(super) selector_out: Buffer,
    pub(super) selector_layout: SelectorOutputLayout,

    pub(super) ctx_proj: Buffer,
    pub(super) ctx_norm: Buffer,
    pub(super) ctx_dummy_q: Buffer,
    pub(super) ctx_k_raw: Buffer,
    pub(super) ctx_k: Buffer,
    pub(super) ctx_v: Buffer,
}

pub(super) fn allocate(
    ctx: &Context,
    stream: &Stream,
    config: &DraftConfig,
    elem_size: u64,
    rope_max_positions: usize,
) -> Result<DraftWorkspace, ModelError> {
    let block = config.block_size;
    let rows = block - 1;
    let hidden = config.hidden_size;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let intermediate = config.intermediate_size;
    let rank = config.selector_rank;
    let top_k = config.selector_top_k;
    let vocab = config.vocab_size;
    let conv_width = 2 * config.conv_kernel_size * config.num_conv_groups();
    let chunk = CONTEXT_CHUNK.max(block);
    let meta = chunk.max(block);
    let metadata_layout = DraftMetadataLayout::new(meta, rows)?;
    let metadata = ctx
        .alloc_buffer(metadata_layout.total_bytes)
        .map_err(backend_error)?;
    let selector_layout = SelectorOutputLayout::new(rows, top_k)?;
    let selector_out = ctx
        .alloc_buffer(selector_layout.total_bytes)
        .map_err(backend_error)?;

    let alloc = |shape: &[u64], elem: u64| device::alloc_shape(ctx, shape, elem);
    let b = block as u64;
    let r = rows as u64;
    let h = hidden as u64;
    let qd = q_dim as u64;
    let kvd = kv_dim as u64;
    let inter = intermediate as u64;
    let chunk_u64 = chunk as u64;

    let rope_values = rotary_cache_values(
        rope_max_positions,
        config.head_dim,
        f64::from(config.rope_theta),
    )?;
    let rope_bytes = device::f32s_to_ne_bytes(&rope_values);
    let rope_cache = device::upload_bytes(ctx, stream, &rope_bytes)
        .map_err(|_| ModelError::Backend("failed to upload dflash2 rope cache".to_string()))?;
    let ctx_dummy_q = alloc(&[chunk_u64, qd], elem_size)?;
    ctx.memset_bytes(stream, &ctx_dummy_q, 0, 0, ctx_dummy_q.len())
        .map_err(backend_error)?;

    Ok(DraftWorkspace {
        chunk_capacity: chunk,
        metadata,
        metadata_layout,
        metadata_host: Vec::new(),
        rope_cache,
        hidden_a: alloc(&[b, h], elem_size)?,
        hidden_b: alloc(&[b, h], elem_size)?,
        norm: alloc(&[b, h], elem_size)?,
        conv_in: alloc(&[b, h], elem_size)?,
        conv_finish: alloc(&[b, h], elem_size)?,
        linear_out: alloc(&[b, h], elem_size)?,
        delta: alloc(&[b, conv_width as u64], elem_size)?,
        q_raw: alloc(&[b, qd], elem_size)?,
        q: alloc(&[b, qd], elem_size)?,
        k_raw: alloc(&[b, kvd], elem_size)?,
        k: alloc(&[b, kvd], elem_size)?,
        v: alloc(&[b, kvd], elem_size)?,
        attn_out: alloc(&[b, qd], elem_size)?,
        gate_up: alloc(&[b, 2 * inter], elem_size)?,
        mlp_hidden: alloc(&[b, inter], elem_size)?,
        final_hidden: alloc(&[b, h], elem_size)?,
        hidden_proj: alloc(&[r, rank as u64], elem_size)?,
        logits: alloc(&[r, vocab as u64], elem_size)?,
        topk_logits: alloc(&[r, top_k as u64], 4)?,
        selector_out,
        selector_layout,
        ctx_proj: alloc(&[chunk_u64, h], elem_size)?,
        ctx_norm: alloc(&[chunk_u64, h], elem_size)?,
        ctx_dummy_q,
        ctx_k_raw: alloc(&[chunk_u64, kvd], elem_size)?,
        ctx_k: alloc(&[chunk_u64, kvd], elem_size)?,
        ctx_v: alloc(&[chunk_u64, kvd], elem_size)?,
    })
}

impl DraftWorkspace {
    fn metadata_view(
        &self,
        offset: u64,
        dtype: u32,
        shape: &[u64],
    ) -> Result<TensorView<'_>, ModelError> {
        TensorView::dense_at(&self.metadata, dtype, shape, offset).map_err(backend_error)
    }

    pub(super) fn token_ids_view(&self, tokens: u64) -> Result<TensorView<'_>, ModelError> {
        self.metadata_view(
            self.metadata_layout.token_ids_offset,
            KESTREL_DTYPE_UINT32,
            &[tokens],
        )
    }

    pub(super) fn positions_view(&self, tokens: u64) -> Result<TensorView<'_>, ModelError> {
        self.metadata_view(
            self.metadata_layout.positions_offset,
            KESTREL_DTYPE_UINT32,
            &[tokens],
        )
    }

    pub(super) fn slot_mapping_view(&self, tokens: u64) -> Result<TensorView<'_>, ModelError> {
        self.metadata_view(
            self.metadata_layout.slot_mapping_offset,
            KESTREL_DTYPE_INT32,
            &[tokens],
        )
    }

    pub(super) fn uniforms_view(&self, rows: u64) -> Result<TensorView<'_>, ModelError> {
        self.metadata_view(
            self.metadata_layout.uniforms_offset,
            KESTREL_DTYPE_F32,
            &[rows],
        )
    }

    pub(super) fn proposals_view(&self, rows: u64) -> Result<TensorView<'_>, ModelError> {
        TensorView::dense_at(
            &self.selector_out,
            KESTREL_DTYPE_UINT32,
            &[rows],
            self.selector_layout.proposals_offset,
        )
        .map_err(backend_error)
    }

    pub(super) fn candidate_ids_view(
        &self,
        rows: u64,
        top_k: u64,
    ) -> Result<TensorView<'_>, ModelError> {
        TensorView::dense_at(
            &self.selector_out,
            KESTREL_DTYPE_UINT32,
            &[rows, top_k],
            self.selector_layout.candidate_ids_offset,
        )
        .map_err(backend_error)
    }

    pub(super) fn selector_q_view(
        &self,
        rows: u64,
        top_k: u64,
    ) -> Result<TensorView<'_>, ModelError> {
        TensorView::dense_at(
            &self.selector_out,
            KESTREL_DTYPE_F32,
            &[rows, top_k],
            self.selector_layout.q_offset,
        )
        .map_err(backend_error)
    }

    pub(super) fn upload_context_metadata(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        start_position: usize,
        count: usize,
        ring_size: usize,
    ) -> Result<(), ModelError> {
        if count == 0 {
            return Ok(());
        }
        let layout = self.metadata_layout;
        let bytes = metadata_bytes(count, layout.meta_bytes, "dflash2 context metadata")?;
        let positions_end = layout.positions_offset.checked_add(bytes).ok_or_else(|| {
            ModelError::Backend("dflash2 metadata span overflows u64".to_string())
        })?;
        let slots_end = layout
            .slot_mapping_offset
            .checked_add(bytes)
            .ok_or_else(|| {
                ModelError::Backend("dflash2 metadata span overflows u64".to_string())
            })?;
        let used_len = usize::try_from(positions_end.max(slots_end))
            .map_err(|_| ModelError::Backend("dflash2 metadata span exceeds usize".to_string()))?;
        reserve_metadata_scratch(&mut self.metadata_host, used_len)?;
        let positions_start = offset_usize(layout.positions_offset, "dflash2 positions metadata")?;
        let slots_start =
            offset_usize(layout.slot_mapping_offset, "dflash2 slot mapping metadata")?;
        {
            let scratch = &mut self.metadata_host[..used_len];
            for index in 0..count {
                let position = start_position.checked_add(index).ok_or_else(|| {
                    ModelError::InvalidInput("dflash2 context position overflows".to_string())
                })?;
                let position_u32 = device::to_u32(
                    device::to_u64(position, "dflash2 context position")?,
                    "dflash2 context position",
                )?;
                let slot = ring_slot(position, ring_size)?;
                let index_offset = index.checked_mul(METADATA_WORD_SIZE).ok_or_else(|| {
                    ModelError::Backend("dflash2 metadata offset overflows".to_string())
                })?;
                write_word(
                    scratch,
                    positions_start + index_offset,
                    position_u32.to_ne_bytes(),
                )?;
                write_word(scratch, slots_start + index_offset, slot.to_ne_bytes())?;
            }
        }
        ctx.copy_h2d(stream, &self.metadata_host[..used_len], &self.metadata, 0)
            .map_err(backend_error)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub(super) fn upload_block_metadata(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        anchor_token_id: u32,
        mask_token_id: u32,
        anchor_position: usize,
        rows_total: usize,
        ring_size: usize,
        uniforms: Option<&[f32]>,
    ) -> Result<(), ModelError> {
        let layout = self.metadata_layout;
        let meta_bytes = metadata_bytes(rows_total, layout.meta_bytes, "dflash2 block metadata")?;
        let uniform_bytes = match uniforms {
            Some(values) => metadata_bytes(
                values.len(),
                layout.uniform_bytes,
                "dflash2 uniform metadata",
            )?,
            None => 0,
        };
        let mut used_end = 0_u64;
        for (offset, bytes) in [
            (layout.positions_offset, meta_bytes),
            (layout.slot_mapping_offset, meta_bytes),
            (layout.token_ids_offset, meta_bytes),
        ] {
            let end = offset.checked_add(bytes).ok_or_else(|| {
                ModelError::Backend("dflash2 metadata span overflows u64".to_string())
            })?;
            used_end = used_end.max(end);
        }
        if uniforms.is_some() {
            used_end = used_end.max(
                layout
                    .uniforms_offset
                    .checked_add(uniform_bytes)
                    .ok_or_else(|| {
                        ModelError::Backend("dflash2 metadata span overflows u64".to_string())
                    })?,
            );
        }
        let used_len = usize::try_from(used_end)
            .map_err(|_| ModelError::Backend("dflash2 metadata span exceeds usize".to_string()))?;
        reserve_metadata_scratch(&mut self.metadata_host, used_len)?;
        let positions_start = offset_usize(layout.positions_offset, "dflash2 positions metadata")?;
        let slots_start =
            offset_usize(layout.slot_mapping_offset, "dflash2 slot mapping metadata")?;
        let tokens_start = offset_usize(layout.token_ids_offset, "dflash2 token ids metadata")?;
        let uniforms_start = offset_usize(layout.uniforms_offset, "dflash2 uniform metadata")?;
        {
            let scratch = &mut self.metadata_host[..used_len];
            for index in 0..rows_total {
                let position = anchor_position.checked_add(index).ok_or_else(|| {
                    ModelError::InvalidInput("dflash2 block position overflows".to_string())
                })?;
                let position_u32 = device::to_u32(
                    device::to_u64(position, "dflash2 block position")?,
                    "dflash2 block position",
                )?;
                let slot = ring_slot(position, ring_size)?;
                let token = if index == 0 {
                    anchor_token_id
                } else {
                    mask_token_id
                };
                let index_offset = index.checked_mul(METADATA_WORD_SIZE).ok_or_else(|| {
                    ModelError::Backend("dflash2 metadata offset overflows".to_string())
                })?;
                write_word(
                    scratch,
                    positions_start + index_offset,
                    position_u32.to_ne_bytes(),
                )?;
                write_word(scratch, slots_start + index_offset, slot.to_ne_bytes())?;
                write_word(scratch, tokens_start + index_offset, token.to_ne_bytes())?;
            }
            if let Some(values) = uniforms {
                for (index, &value) in values.iter().enumerate() {
                    let index_offset = index.checked_mul(METADATA_WORD_SIZE).ok_or_else(|| {
                        ModelError::Backend("dflash2 metadata offset overflows".to_string())
                    })?;
                    write_word(scratch, uniforms_start + index_offset, value.to_ne_bytes())?;
                }
            }
        }
        ctx.copy_h2d(stream, &self.metadata_host[..used_len], &self.metadata, 0)
            .map_err(backend_error)
    }
}

fn metadata_bytes(len: usize, capacity: u64, what: &str) -> Result<u64, ModelError> {
    let bytes = u64::try_from(len)
        .map_err(|_| ModelError::Backend(format!("{what} length exceeds u64")))?
        .checked_mul(METADATA_WORD_BYTES)
        .ok_or_else(|| ModelError::Backend(format!("{what} size overflows u64")))?;
    if bytes > capacity {
        return Err(ModelError::Backend(format!(
            "{what} {bytes} bytes exceeds capacity {capacity}"
        )));
    }
    Ok(bytes)
}

fn offset_usize(offset: u64, what: &str) -> Result<usize, ModelError> {
    usize::try_from(offset).map_err(|_| ModelError::Backend(format!("{what} offset exceeds usize")))
}

fn ring_slot(position: usize, ring_size: usize) -> Result<i32, ModelError> {
    if ring_size == 0 {
        return Err(ModelError::Backend(
            "dflash2 ring size must be positive".to_string(),
        ));
    }
    let slot = position % ring_size;
    i32::try_from(slot)
        .map_err(|_| ModelError::Backend("dflash2 ring slot exceeds i32".to_string()))
}

fn reserve_metadata_scratch(scratch: &mut Vec<u8>, used_len: usize) -> Result<(), ModelError> {
    if scratch.len() < used_len {
        let missing = used_len - scratch.len();
        scratch.try_reserve_exact(missing).map_err(|_| {
            ModelError::Backend("failed to allocate dflash2 metadata host scratch".to_string())
        })?;
        scratch.resize(used_len, 0);
    }
    Ok(())
}

fn write_word(
    scratch: &mut [u8],
    offset: usize,
    word: [u8; METADATA_WORD_SIZE],
) -> Result<(), ModelError> {
    let end = offset.checked_add(METADATA_WORD_SIZE).ok_or_else(|| {
        ModelError::Backend("dflash2 metadata word offset overflows usize".to_string())
    })?;
    let dst = scratch.get_mut(offset..end).ok_or_else(|| {
        ModelError::Backend("dflash2 metadata host scratch range is out of bounds".to_string())
    })?;
    dst.copy_from_slice(&word);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        DraftMetadataLayout, METADATA_ALIGN, METADATA_WORD_BYTES, metadata_bytes, ring_slot,
    };
    use crate::ModelError;

    #[test]
    fn draft_metadata_layout_aligns_sections_from_capacities() {
        let layout = DraftMetadataLayout::new(64, 3).expect("layout");
        assert_eq!(layout.meta_bytes, 64 * METADATA_WORD_BYTES);
        assert_eq!(layout.uniform_bytes, 3 * METADATA_WORD_BYTES);
        assert_eq!(layout.positions_offset, 0);
        assert_eq!(layout.slot_mapping_offset, METADATA_ALIGN);
        assert_eq!(layout.token_ids_offset, 2 * METADATA_ALIGN);
        assert_eq!(layout.uniforms_offset, 3 * METADATA_ALIGN);
        assert_eq!(layout.total_bytes, 4 * METADATA_ALIGN);
        for offset in [
            layout.positions_offset,
            layout.slot_mapping_offset,
            layout.token_ids_offset,
            layout.uniforms_offset,
        ] {
            assert_eq!(offset % METADATA_ALIGN, 0);
        }
    }

    #[test]
    fn draft_metadata_bytes_and_ring_slot_validate_boundaries() {
        assert_eq!(
            metadata_bytes(3, 16, "test").expect("fits"),
            3 * METADATA_WORD_BYTES
        );
        assert_eq!(metadata_bytes(0, 0, "test").expect("empty"), 0);
        assert!(matches!(
            metadata_bytes(5, 16, "test"),
            Err(ModelError::Backend(_))
        ));
        assert_eq!(ring_slot(7, 4).expect("slot"), 3);
        assert_eq!(ring_slot(0, 1).expect("slot"), 0);
        assert!(matches!(ring_slot(1, 0), Err(ModelError::Backend(_))));
    }
}
