// SPDX-License-Identifier: Apache-2.0

//! Persistent device workspace and metadata buffers for Qwen4 forward passes.
//! Buffers are allocated once and reused across decode steps; they only grow
//! when a call needs more tokens, sequences, or block-table columns.

use kestrel_backend::{Buffer, Context, Stream, TensorView};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT32};
use kestrel_weights::encode_f32_values;

use super::config::Qwen4TextConfig;
use super::model::Qwen4ForwardInput;
use super::mrope::build_mrope_cache_values;
use super::state::Qwen4Weights;
use super::taps::{TapCapture, TapWorkspace};
use crate::ModelError;
use crate::device;
use crate::error::{backend_error, weight_error};

pub(super) const METADATA_ALIGN: u64 = 256;
const METADATA_WORD_SIZE: usize = 4;
const METADATA_WORD_BYTES: u64 = METADATA_WORD_SIZE as u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MetadataLayout {
    pub(super) token_ids_offset: u64,
    pub(super) positions_offset: u64,
    pub(super) slot_mapping_offset: u64,
    pub(super) seq_lens_offset: u64,
    pub(super) query_lens_offset: u64,
    pub(super) seq_slots_offset: u64,
    pub(super) block_table_offset: u64,
    pub(super) token_bytes: u64,
    pub(super) seq_bytes: u64,
    pub(super) block_table_bytes: u64,
    pub(super) total_bytes: u64,
}

impl MetadataLayout {
    pub(super) fn new(
        token_capacity: usize,
        seq_capacity: usize,
        block_table_capacity: usize,
    ) -> Result<Self, ModelError> {
        let tokens = device::to_u64(token_capacity, "token capacity")?;
        let seqs = device::to_u64(seq_capacity, "sequence capacity")?;
        let block_columns = device::to_u64(block_table_capacity, "block table capacity")?;
        let token_bytes = tokens
            .checked_mul(METADATA_WORD_BYTES)
            .ok_or_else(|| ModelError::Backend("token metadata size overflows u64".to_string()))?;
        let seq_bytes = seqs.checked_mul(METADATA_WORD_BYTES).ok_or_else(|| {
            ModelError::Backend("sequence metadata size overflows u64".to_string())
        })?;
        let block_table_bytes = seqs
            .checked_mul(block_columns)
            .and_then(|count| count.checked_mul(METADATA_WORD_BYTES))
            .ok_or_else(|| {
                ModelError::Backend("block table metadata size overflows u64".to_string())
            })?;
        let token_ids_offset = 0;
        let positions_offset = section_end(token_ids_offset, token_bytes, "token ids")?;
        let slot_mapping_offset = section_end(positions_offset, token_bytes, "positions")?;
        let seq_lens_offset = section_end(slot_mapping_offset, token_bytes, "slot mapping")?;
        let query_lens_offset = section_end(seq_lens_offset, seq_bytes, "seq lens")?;
        let seq_slots_offset = section_end(query_lens_offset, seq_bytes, "query lens")?;
        let block_table_offset = section_end(seq_slots_offset, seq_bytes, "seq slots")?;
        let total_bytes = section_end(block_table_offset, block_table_bytes, "block table")?;
        Ok(Self {
            token_ids_offset,
            positions_offset,
            slot_mapping_offset,
            seq_lens_offset,
            query_lens_offset,
            seq_slots_offset,
            block_table_offset,
            token_bytes,
            seq_bytes,
            block_table_bytes,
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

#[derive(Debug, Clone, Copy)]
pub(super) struct MetadataViews<'a> {
    buffer: &'a Buffer,
    layout: MetadataLayout,
}

impl<'a> MetadataViews<'a> {
    pub(super) fn new(buffer: &'a Buffer, layout: MetadataLayout) -> Self {
        Self { buffer, layout }
    }

    fn view(&self, offset: u64, dtype: u32, shape: &[u64]) -> Result<TensorView<'a>, ModelError> {
        TensorView::dense_at(self.buffer, dtype, shape, offset).map_err(backend_error)
    }

    pub(super) fn token_ids(&self, tokens: u64) -> Result<TensorView<'a>, ModelError> {
        self.view(
            self.layout.token_ids_offset,
            KESTREL_DTYPE_UINT32,
            &[tokens],
        )
    }

    pub(super) fn positions(&self, tokens: u64) -> Result<TensorView<'a>, ModelError> {
        self.view(
            self.layout.positions_offset,
            KESTREL_DTYPE_UINT32,
            &[tokens],
        )
    }

    pub(super) fn slot_mapping(&self, tokens: u64) -> Result<TensorView<'a>, ModelError> {
        self.view(
            self.layout.slot_mapping_offset,
            KESTREL_DTYPE_INT32,
            &[tokens],
        )
    }

    pub(super) fn block_table(
        &self,
        num_seqs: u64,
        max_blocks_per_seq: u64,
    ) -> Result<TensorView<'a>, ModelError> {
        self.view(
            self.layout.block_table_offset,
            KESTREL_DTYPE_INT32,
            &[num_seqs, max_blocks_per_seq],
        )
    }

    pub(super) fn seq_lens(&self, num_seqs: u64) -> Result<TensorView<'a>, ModelError> {
        self.view(
            self.layout.seq_lens_offset,
            KESTREL_DTYPE_UINT32,
            &[num_seqs],
        )
    }

    pub(super) fn query_lens(&self, num_seqs: u64) -> Result<TensorView<'a>, ModelError> {
        self.view(
            self.layout.query_lens_offset,
            KESTREL_DTYPE_UINT32,
            &[num_seqs],
        )
    }

    pub(super) fn seq_slots(&self, num_seqs: u64) -> Result<TensorView<'a>, ModelError> {
        self.view(
            self.layout.seq_slots_offset,
            KESTREL_DTYPE_UINT32,
            &[num_seqs],
        )
    }
}

pub(super) struct Workspace {
    pub(super) token_capacity: usize,
    pub(super) seq_capacity: usize,
    pub(super) block_table_capacity: usize,
    pub(super) embed_hidden: Buffer,
    pub(super) hyper_a: Buffer,
    pub(super) hyper_b: Buffer,
    pub(super) mixed: Buffer,
    pub(super) inject: Buffer,
    pub(super) block_out: Buffer,
    pub(super) hidden_final: Buffer,
    pub(super) qkv: Buffer,
    pub(super) z: Buffer,
    pub(super) b: Buffer,
    pub(super) a: Buffer,
    pub(super) gdn_out: Buffer,
    pub(super) q: Buffer,
    pub(super) gate: Buffer,
    pub(super) k: Buffer,
    pub(super) v: Buffer,
    pub(super) attn_out: Buffer,
    pub(super) attn_gated: Buffer,
    pub(super) idx_q: Buffer,
    pub(super) idx_k: Buffer,
    pub(super) idx_selected: Buffer,
    pub(super) metadata: Buffer,
    pub(super) metadata_layout: MetadataLayout,
    pub(super) metadata_host: Vec<u8>,
    pub(super) ones: Buffer,
    pub(super) ple_embeddings: Vec<Buffer>,
    pub(super) last_hidden: Buffer,
    pub(super) logits: Buffer,
    pub(super) mrope_cache: Option<Buffer>,
    pub(super) mrope_positions: Option<Buffer>,
    pub(super) mrope_capacity_tokens: usize,
    pub(super) taps: Option<TapWorkspace>,
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn ensure_workspace<'a>(
    slot: &'a mut Option<Workspace>,
    ctx: &Context,
    stream: &Stream,
    config: &Qwen4TextConfig,
    elem_size: u64,
    tokens: usize,
    num_seqs: usize,
    max_blocks_per_seq: usize,
    max_context: usize,
    block_size: usize,
    state_slots: usize,
    compute_dtype: u32,
    ple_layers: usize,
    tap_capture: Option<&TapCapture>,
) -> Result<&'a mut Workspace, ModelError> {
    if workspace_needs_growth(
        slot.as_ref(),
        tokens,
        num_seqs,
        max_blocks_per_seq,
        max_context,
        block_size,
    ) {
        let required_block_columns = max_context.div_ceil(block_size).max(1);
        let required_blocks = max_blocks_per_seq.max(required_block_columns);
        let (old_tokens, old_seqs, old_blocks) = match slot {
            Some(ws) => (ws.token_capacity, ws.seq_capacity, ws.block_table_capacity),
            None => (0, 0, 0),
        };
        let token_capacity = tokens.max(old_tokens).max(1);
        let seq_capacity = num_seqs.max(state_slots).max(old_seqs).max(1);
        let block_table_capacity = required_blocks.max(old_blocks);
        let mut workspace = Workspace::allocate(
            ctx,
            stream,
            config,
            elem_size,
            compute_dtype,
            token_capacity,
            seq_capacity,
            block_table_capacity,
            ple_layers,
        )?;
        workspace.ensure_taps(ctx, config, elem_size, tap_capture)?;
        *slot = Some(workspace);
    } else if let Some(workspace) = slot.as_mut() {
        workspace.ensure_taps(ctx, config, elem_size, tap_capture)?;
    }
    slot.as_mut()
        .ok_or_else(|| ModelError::Backend("forward workspace unavailable".into()))
}

pub(super) fn workspace_needs_growth(
    workspace: Option<&Workspace>,
    tokens: usize,
    num_seqs: usize,
    max_blocks_per_seq: usize,
    max_context: usize,
    block_size: usize,
) -> bool {
    let required_block_columns = max_context.div_ceil(block_size).max(1);
    let required_blocks = max_blocks_per_seq.max(required_block_columns);
    match workspace {
        None => true,
        Some(ws) => {
            tokens > ws.token_capacity
                || num_seqs > ws.seq_capacity
                || required_blocks > ws.block_table_capacity
        }
    }
}

impl Workspace {
    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    fn allocate(
        ctx: &Context,
        stream: &Stream,
        config: &Qwen4TextConfig,
        elem_size: u64,
        compute_dtype: u32,
        token_capacity: usize,
        seq_capacity: usize,
        block_table_capacity: usize,
        ple_layers: usize,
    ) -> Result<Self, ModelError> {
        let tokens = device::to_u64(token_capacity, "token capacity")?;
        let seqs = device::to_u64(seq_capacity, "sequence capacity")?;
        let hidden = device::to_u64(config.hidden_size, "hidden_size")?;
        let vocab = device::to_u64(config.vocab_size, "vocab_size")?;
        let hc_hidden = device::to_u64(config.hc_hidden(), "hc_hidden")?;
        let hc_count = device::to_u64(config.hc_count, "hc_count")?;
        let conv_dim = device::to_u64(config.conv_dim(), "conv_dim")?;
        let value_dim = device::to_u64(config.value_dim(), "value_dim")?;
        let num_v_heads = device::to_u64(config.linear_num_value_heads, "linear_num_value_heads")?;
        let q_width = device::to_u64(config.o_proj_cols(), "q width")?;
        let kv_width = device::to_u64(config.kv_proj_rows(), "kv width")?;
        let ple_embed_dim = device::to_u64(config.ple_embed_dim, "ple_embed_dim")?;
        let indexer_q_width = device::to_u64(
            config.indexer_n_heads * config.indexer_head_dim,
            "indexer q width",
        )?;
        let indexer_k_width = device::to_u64(
            config.indexer_kv_heads * config.indexer_head_dim,
            "indexer k width",
        )?;
        let selected_width =
            device::to_u64(config.indexer_selected_width(), "indexer selected width")?;
        let alloc = |shape: &[u64]| device::alloc_shape(ctx, shape, elem_size);

        let ones_count = tokens
            .checked_mul(hc_count)
            .ok_or_else(|| ModelError::Backend("ones element count overflows".to_string()))?;
        let ones_values_len = usize::try_from(ones_count)
            .map_err(|_| ModelError::Backend("ones element count exceeds usize".to_string()))?;
        let mut ones_values = Vec::new();
        ones_values
            .try_reserve_exact(ones_values_len)
            .map_err(|_| ModelError::Backend("failed to allocate ones values".to_string()))?;
        ones_values.resize(ones_values_len, 1.0f32);
        let ones_bytes = encode_f32_values(&ones_values, compute_dtype).map_err(weight_error)?;
        let ones = device::upload_bytes(ctx, stream, &ones_bytes)?;
        let metadata_layout =
            MetadataLayout::new(token_capacity, seq_capacity, block_table_capacity)?;
        let metadata = ctx
            .alloc_buffer(metadata_layout.total_bytes)
            .map_err(backend_error)?;
        let mut ple_embeddings = Vec::new();
        ple_embeddings
            .try_reserve_exact(ple_layers)
            .map_err(|_| ModelError::Backend("failed to reserve PLE buffers".to_string()))?;
        for _ in 0..ple_layers {
            ple_embeddings.push(alloc(&[tokens, ple_embed_dim])?);
        }

        Ok(Self {
            token_capacity,
            seq_capacity,
            block_table_capacity,
            embed_hidden: alloc(&[tokens, hidden])?,
            hyper_a: alloc(&[tokens, hc_hidden])?,
            hyper_b: alloc(&[tokens, hc_hidden])?,
            mixed: alloc(&[tokens, hidden])?,
            inject: alloc(&[tokens, hc_count])?,
            block_out: alloc(&[tokens, hidden])?,
            hidden_final: alloc(&[tokens, hidden])?,
            qkv: alloc(&[tokens, conv_dim])?,
            z: alloc(&[tokens, value_dim])?,
            b: alloc(&[tokens, num_v_heads])?,
            a: alloc(&[tokens, num_v_heads])?,
            gdn_out: alloc(&[tokens, value_dim])?,
            q: alloc(&[tokens, q_width])?,
            gate: alloc(&[tokens, q_width])?,
            k: alloc(&[tokens, kv_width])?,
            v: alloc(&[tokens, kv_width])?,
            attn_out: alloc(&[tokens, q_width])?,
            attn_gated: alloc(&[tokens, q_width])?,
            idx_q: alloc(&[tokens, indexer_q_width])?,
            idx_k: alloc(&[tokens, indexer_k_width])?,
            idx_selected: ctx
                .alloc_buffer(
                    tokens
                        .checked_mul(selected_width)
                        .and_then(|count| count.checked_mul(4))
                        .ok_or_else(|| {
                            ModelError::Backend(
                                "indexer selected buffer size overflows".to_string(),
                            )
                        })?,
                )
                .map_err(backend_error)?,
            metadata,
            metadata_layout,
            metadata_host: Vec::new(),
            ones,
            ple_embeddings,
            last_hidden: alloc(&[seqs, hidden])?,
            logits: alloc(&[seqs, vocab])?,
            mrope_cache: None,
            mrope_positions: None,
            mrope_capacity_tokens: 0,
            taps: None,
        })
    }

    pub(super) fn ensure_taps(
        &mut self,
        ctx: &Context,
        config: &Qwen4TextConfig,
        elem_size: u64,
        capture: Option<&TapCapture>,
    ) -> Result<(), ModelError> {
        let Some(capture) = capture else {
            self.taps = None;
            return Ok(());
        };
        let matches = self.taps.as_ref().is_some_and(|taps| {
            taps.layers == capture.layers && taps.token_capacity == self.token_capacity
        });
        if matches {
            return Ok(());
        }
        let num_taps = device::to_u64(capture.layers.len(), "num_taps")?;
        let tokens = device::to_u64(self.token_capacity, "token capacity")?;
        let hidden = device::to_u64(config.hidden_size, "hidden_size")?;
        let buffer = device::alloc_shape(ctx, &[num_taps, tokens, hidden], elem_size)?;
        self.taps = Some(TapWorkspace {
            layers: capture.layers.clone(),
            buffer,
            token_capacity: self.token_capacity,
            rows: 0,
        });
        Ok(())
    }

    pub(super) fn metadata_views(&self) -> MetadataViews<'_> {
        MetadataViews::new(&self.metadata, self.metadata_layout)
    }

    fn ensure_mrope_buffers(
        &mut self,
        ctx: &Context,
        tokens: usize,
        rotary_dim: usize,
    ) -> Result<(), ModelError> {
        if self.mrope_cache.is_some() && self.mrope_capacity_tokens >= tokens.max(1) {
            return Ok(());
        }
        let capacity = tokens.max(1);
        let tokens_u64 = device::to_u64(capacity, "mrope token capacity")?;
        let rotary_u64 = device::to_u64(rotary_dim, "rotary_dim")?;
        let cache = device::alloc_shape(ctx, &[tokens_u64, rotary_u64], 4)?;
        let positions = device::alloc_shape(ctx, &[tokens_u64], 4)?;
        self.mrope_cache = Some(cache);
        self.mrope_positions = Some(positions);
        self.mrope_capacity_tokens = capacity;
        Ok(())
    }

    /// Builds per-token custom M-RoPE cos/sin rows and uploads them plus local
    /// rope positions `0..tokens` into the reusable workspace buffers.
    pub(super) fn upload_mrope(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        config: &Qwen4TextConfig,
        coords: &[[i32; 3]],
    ) -> Result<(), ModelError> {
        let values = build_mrope_cache_values(
            coords,
            config.rotary_dim,
            config.rope_theta,
            config.mrope_section,
            config.mrope_interleaved,
        )?;
        let cache_bytes = device::f32s_to_ne_bytes(&values);
        let tokens_u32 = u32::try_from(coords.len())
            .map_err(|_| ModelError::InvalidInput("mrope token count exceeds u32".to_string()))?;
        let position_bytes: Vec<u8> = (0..tokens_u32)
            .flat_map(|position| position.to_ne_bytes())
            .collect();
        self.ensure_mrope_buffers(ctx, coords.len(), config.rotary_dim)?;
        let cache = self
            .mrope_cache
            .as_ref()
            .ok_or_else(|| ModelError::Backend("mrope cache buffer is missing".to_string()))?;
        let positions = self
            .mrope_positions
            .as_ref()
            .ok_or_else(|| ModelError::Backend("mrope positions buffer is missing".to_string()))?;
        ctx.copy_h2d(stream, &cache_bytes, cache, 0)
            .map_err(backend_error)?;
        ctx.copy_h2d(stream, &position_bytes, positions, 0)
            .map_err(backend_error)?;
        Ok(())
    }

    pub(super) fn mrope_views(
        &self,
        tokens: u64,
        rotary_dim: u64,
    ) -> Result<Option<(TensorView<'_>, TensorView<'_>)>, ModelError> {
        let Some(cache) = self.mrope_cache.as_ref() else {
            return Ok(None);
        };
        let Some(positions) = self.mrope_positions.as_ref() else {
            return Ok(None);
        };
        let cache_view = TensorView::dense(cache, KESTREL_DTYPE_F32, &[tokens, rotary_dim])
            .map_err(backend_error)?;
        let positions_view =
            TensorView::dense(positions, KESTREL_DTYPE_UINT32, &[tokens]).map_err(backend_error)?;
        Ok(Some((cache_view, positions_view)))
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub(super) fn upload_ple_embeddings(
        &self,
        weights: &Qwen4Weights,
        config: &Qwen4TextConfig,
        dtype: u32,
        elem_size: u64,
        ctx: &Context,
        stream: &Stream,
        tokens: usize,
        rows_by_layer: &[Option<Vec<u32>>],
    ) -> Result<(), ModelError> {
        let mut ple_slot = 0_usize;
        for (layer_idx, layer) in weights.layers.iter().enumerate() {
            let Some(ple) = &layer.ple else {
                continue;
            };
            let rows = rows_by_layer
                .get(layer_idx)
                .and_then(Option::as_deref)
                .ok_or_else(|| {
                    ModelError::Backend(format!("missing PLE rows for layer {layer_idx}"))
                })?;
            let table = weights.ple_table.as_ref().ok_or_else(|| {
                ModelError::Backend(format!("missing host PLE table for layer {layer_idx}"))
            })?;
            let embeddings = table.gather(rows, tokens, ple.ngram.ngram_heads, dtype)?;
            let embed_dim = device::to_u64(config.ple_embed_dim, "ple_embed_dim")?;
            let expected = device::to_u64(tokens, "token count")?
                .checked_mul(embed_dim)
                .and_then(|count| count.checked_mul(elem_size))
                .ok_or_else(|| ModelError::Backend("PLE embeddings size overflows".to_string()))?;
            let buffer = self.ple_embeddings.get(ple_slot).ok_or_else(|| {
                ModelError::Backend(format!(
                    "missing PLE embedding buffer for layer {layer_idx}"
                ))
            })?;
            let embedded = u64::try_from(embeddings.len()).map_err(|_| {
                ModelError::Backend("PLE embeddings length exceeds u64".to_string())
            })?;
            if embedded != expected || expected > buffer.len() {
                return Err(ModelError::Backend(format!(
                    "PLE embeddings {embedded} bytes do not fit layer {layer_idx} buffer {} (expected {expected})",
                    buffer.len()
                )));
            }
            ctx.copy_h2d(stream, &embeddings, buffer, 0)
                .map_err(backend_error)?;
            ple_slot = ple_slot.checked_add(1).ok_or_else(|| {
                ModelError::Backend("PLE layer count overflows usize".to_string())
            })?;
        }
        if ple_slot != self.ple_embeddings.len() {
            return Err(ModelError::Backend(format!(
                "PLE embedding buffers {} do not match PLE layer count {ple_slot}",
                self.ple_embeddings.len()
            )));
        }
        Ok(())
    }
}

pub(super) fn pack_forward_metadata(
    layout: &MetadataLayout,
    scratch: &mut Vec<u8>,
    input: &Qwen4ForwardInput<'_>,
) -> Result<usize, ModelError> {
    let token_ids_bytes = section_bytes(input.token_ids.len(), layout.token_bytes, "token ids")?;
    let positions_bytes = section_bytes(input.positions.len(), layout.token_bytes, "positions")?;
    let slot_mapping_bytes =
        section_bytes(input.slot_mapping.len(), layout.token_bytes, "slot mapping")?;
    let seq_lens_bytes = section_bytes(input.seq_lens.len(), layout.seq_bytes, "seq lens")?;
    let query_lens_bytes = section_bytes(input.query_lens.len(), layout.seq_bytes, "query lens")?;
    let seq_slots_bytes = section_bytes(input.seq_slots.len(), layout.seq_bytes, "seq slots")?;
    let block_table_bytes = section_bytes(
        input.block_table.len(),
        layout.block_table_bytes,
        "block table",
    )?;
    let sections = [
        (layout.token_ids_offset, token_ids_bytes),
        (layout.positions_offset, positions_bytes),
        (layout.slot_mapping_offset, slot_mapping_bytes),
        (layout.seq_lens_offset, seq_lens_bytes),
        (layout.query_lens_offset, query_lens_bytes),
        (layout.seq_slots_offset, seq_slots_bytes),
        (layout.block_table_offset, block_table_bytes),
    ];
    let mut used_end = 0_u64;
    for (offset, bytes) in sections {
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| ModelError::Backend("metadata span overflows u64".to_string()))?;
        used_end = used_end.max(end);
    }
    let used_len = usize::try_from(used_end)
        .map_err(|_| ModelError::Backend("metadata span exceeds usize".to_string()))?;
    reserve_metadata_scratch(scratch, used_len)?;
    write_words(
        scratch,
        layout.token_ids_offset,
        input.token_ids,
        u32::to_ne_bytes,
    )?;
    write_words(
        scratch,
        layout.positions_offset,
        input.positions,
        u32::to_ne_bytes,
    )?;
    write_words(
        scratch,
        layout.slot_mapping_offset,
        input.slot_mapping,
        i32::to_ne_bytes,
    )?;
    write_words(
        scratch,
        layout.seq_lens_offset,
        input.seq_lens,
        u32::to_ne_bytes,
    )?;
    write_words(
        scratch,
        layout.query_lens_offset,
        input.query_lens,
        u32::to_ne_bytes,
    )?;
    write_words(
        scratch,
        layout.seq_slots_offset,
        input.seq_slots,
        u32::to_ne_bytes,
    )?;
    write_words(
        scratch,
        layout.block_table_offset,
        input.block_table,
        i32::to_ne_bytes,
    )?;
    Ok(used_len)
}

fn section_bytes(len: usize, capacity: u64, what: &str) -> Result<u64, ModelError> {
    let bytes = u64::try_from(len)
        .map_err(|_| ModelError::Backend(format!("{what} metadata length exceeds u64")))?
        .checked_mul(METADATA_WORD_BYTES)
        .ok_or_else(|| ModelError::Backend(format!("{what} metadata size overflows u64")))?;
    if bytes > capacity {
        return Err(ModelError::Backend(format!(
            "{what} metadata {bytes} bytes exceeds capacity {capacity}"
        )));
    }
    Ok(bytes)
}

fn reserve_metadata_scratch(scratch: &mut Vec<u8>, used_len: usize) -> Result<(), ModelError> {
    if scratch.len() < used_len {
        let missing = used_len - scratch.len();
        scratch.try_reserve_exact(missing).map_err(|_| {
            ModelError::Backend("failed to allocate metadata host scratch".to_string())
        })?;
        scratch.resize(used_len, 0);
    }
    Ok(())
}

fn write_words<T: Copy>(
    scratch: &mut [u8],
    offset: u64,
    values: &[T],
    encode: fn(T) -> [u8; METADATA_WORD_SIZE],
) -> Result<(), ModelError> {
    let start = usize::try_from(offset)
        .map_err(|_| ModelError::Backend("metadata offset exceeds usize".to_string()))?;
    let len = values
        .len()
        .checked_mul(METADATA_WORD_SIZE)
        .ok_or_else(|| ModelError::Backend("metadata slice length overflows".to_string()))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| ModelError::Backend("metadata slice range overflows".to_string()))?;
    let dst = scratch.get_mut(start..end).ok_or_else(|| {
        ModelError::Backend("metadata host scratch range is out of bounds".to_string())
    })?;
    let (chunks, _) = dst.as_chunks_mut::<METADATA_WORD_SIZE>();
    for (chunk, &value) in chunks.iter_mut().zip(values) {
        *chunk = encode(value);
    }
    Ok(())
}

#[cfg(test)]
#[path = "workspace_tests.rs"]
mod tests;
