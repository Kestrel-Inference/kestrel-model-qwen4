// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::Buffer;

/// Per packed token 3D M-RoPE coordinates for one forward call.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4MropeInput<'a> {
    pub coords: &'a [[i32; 3]],
}

/// One vision scatter application for a forward call: source rows
/// `[rows, hidden]` and `INT32 [rows]` destination positions in the packed
/// forward token buffer (`< 0` rows are skipped).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4MediaScatter<'a> {
    pub source: &'a Buffer,
    pub positions: &'a Buffer,
    pub rows: usize,
}

/// Optional per-forward multimodal extras (default empty: text-only path).
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4ForwardExtras<'a> {
    pub mrope: Option<Qwen4MropeInput<'a>>,
    pub media: &'a [Qwen4MediaScatter<'a>],
}

impl<'a> Qwen4ForwardExtras<'a> {
    pub const EMPTY: Self = Self {
        mrope: None,
        media: &[],
    };
}

/// Packed forward input for one Qwen4-MoE text model call.
///
/// Tokens are packed in sequence order; `query_lens` gives the token count per
/// sequence (summing to `token_ids.len()`), and `seq_lens` gives the total KV
/// length (cached + new) per sequence.
#[derive(Debug)]
pub struct Qwen4ForwardInput<'a> {
    pub token_ids: &'a [u32],
    pub positions: &'a [u32],
    pub slot_mapping: &'a [i32],
    /// Row-major `[num_seqs, max_blocks_per_seq]` block ids.
    pub block_table: &'a [i32],
    pub max_blocks_per_seq: usize,
    pub seq_lens: &'a [u32],
    pub query_lens: &'a [u32],
    /// State slot per sequence (distinct, `< active_state_slots`).
    pub seq_slots: &'a [u32],
}
