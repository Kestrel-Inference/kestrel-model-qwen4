// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{
    Buffer, Context, EmbeddingArgs, GemmArgs, KvCacheWriteArgs, PreparedWeight, RopeArgs, Stream,
    TensorView,
};
use kestrel_backend_abi::KESTREL_DTYPE_F32;

use super::ModelError;
use super::workspace::RingKv;
use crate::device;
use crate::error::backend_error;

pub(super) fn view<'a>(
    buffer: &'a Buffer,
    dtype: u32,
    shape: &[u64],
) -> Result<TensorView<'a>, ModelError> {
    TensorView::dense(buffer, dtype, shape).map_err(backend_error)
}

pub(super) fn view_at<'a>(
    buffer: &'a Buffer,
    dtype: u32,
    shape: &[u64],
    byte_offset: u64,
) -> Result<TensorView<'a>, ModelError> {
    TensorView::dense_at(buffer, dtype, shape, byte_offset).map_err(backend_error)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn embedding_lookup(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    weight: &PreparedWeight,
    token_ids: TensorView<'_>,
    out: &Buffer,
    rows: u64,
    hidden: u64,
) -> Result<(), ModelError> {
    let out = view(out, dtype, &[rows, hidden])?;
    ctx.embedding_lookup(
        stream,
        &EmbeddingArgs {
            weight,
            token_ids,
            out,
        },
    )
    .map_err(backend_error)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn gemm_view(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    input: TensorView<'_>,
    weight: &PreparedWeight,
    out: &Buffer,
    rows: u64,
    _input_width: u64,
    output_width: u64,
    beta: f32,
) -> Result<(), ModelError> {
    let c = view(out, dtype, &[rows, output_width])?;
    let args = GemmArgs {
        a: input,
        weight,
        c,
        bias: None,
        alpha: 1.0,
        beta,
    };
    ctx.gemm(stream, &args).map_err(backend_error)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn gemm_buffer(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    input: &Buffer,
    weight: &PreparedWeight,
    out: &Buffer,
    rows: u64,
    input_width: u64,
    output_width: u64,
    beta: f32,
) -> Result<(), ModelError> {
    let input_view = view(input, dtype, &[rows, input_width])?;
    gemm_view(
        ctx,
        stream,
        dtype,
        input_view,
        weight,
        out,
        rows,
        input_width,
        output_width,
        beta,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn rms_norm_buffers(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    input: &Buffer,
    weight: &Buffer,
    out: &Buffer,
    rows: u64,
    hidden: u64,
    eps: f32,
) -> Result<(), ModelError> {
    device::rms_norm(
        ctx,
        stream,
        dtype,
        &device::RmsNormOp {
            input,
            weight,
            out,
            rows,
            hidden,
            eps,
        },
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn rope_in_place(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    q: &Buffer,
    k: Option<&Buffer>,
    positions: TensorView<'_>,
    rope_cache: &Buffer,
    rope_max_positions: usize,
    tokens: u64,
    num_q_heads: u64,
    num_kv_heads: u64,
    head_dim: u64,
) -> Result<(), ModelError> {
    let q_view = view(q, dtype, &[tokens, num_q_heads, head_dim])?;
    let k_view = match k {
        Some(k) => Some(view(k, dtype, &[tokens, num_kv_heads, head_dim])?),
        None => None,
    };
    let rope_args = RopeArgs {
        q: q_view,
        k: k_view,
        positions,
        cos_sin_cache: view(
            rope_cache,
            KESTREL_DTYPE_F32,
            &[rope_max_positions as u64, head_dim],
        )?,
        rotary_dim: device::to_u32(head_dim, "rotary_dim")?,
        interleaved: false,
    };
    ctx.rope(stream, &rope_args).map_err(backend_error)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn write_ring(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    ring: &RingKv,
    ring_offset: u64,
    k: &Buffer,
    v: &Buffer,
    slot_mapping: TensorView<'_>,
    tokens: u64,
    ring_size: u64,
    kv_heads: u64,
    head_dim: u64,
) -> Result<(), ModelError> {
    let args = KvCacheWriteArgs {
        k_cache: view_at(
            &ring.k,
            dtype,
            &[1, ring_size, kv_heads, head_dim],
            ring_offset,
        )?,
        v_cache: view_at(
            &ring.v,
            dtype,
            &[1, ring_size, kv_heads, head_dim],
            ring_offset,
        )?,
        k: view(k, dtype, &[tokens, kv_heads, head_dim])?,
        v: view(v, dtype, &[tokens, kv_heads, head_dim])?,
        slot_mapping,
    };
    ctx.kv_cache_write(stream, &args).map_err(backend_error)
}
