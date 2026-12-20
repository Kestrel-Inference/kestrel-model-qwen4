// SPDX-License-Identifier: Apache-2.0

//! Reusable scratch buffers and generic op helpers for the Qwen-VL ViT.

use kestrel_backend::{Buffer, Context, Stream, TensorView};
use kestrel_backend_abi::KESTREL_DTYPE_UINT8;
use kestrel_models::device;
use kestrel_vision_ext::{GeluArgs, KESTREL_VISION_GELU_FLAG_TANH, LayernormArgs, VisionOps};

use super::config::Qwen4VisionConfig;
use super::weights::{VisionLayerNormWeights, VisionLinear};
use crate::ModelError;
use crate::device as crate_device;
use crate::error::backend_error;

pub(super) struct Scratch {
    pub(super) max_patches: usize,
    pub(super) raw: Buffer,
    pub(super) patches_norm: Buffer,
    pub(super) pos_embed: Buffer,
    pub(super) hidden: Buffer,
    pub(super) hidden_alt: Buffer,
    pub(super) normed: Buffer,
    pub(super) q: Buffer,
    pub(super) k: Buffer,
    pub(super) v: Buffer,
    pub(super) attn: Buffer,
    pub(super) mlp_mid: Buffer,
    pub(super) cos: Buffer,
    pub(super) sin: Buffer,
    pub(super) cu_seqlens: Buffer,
    pub(super) grid_hw: Buffer,
    pub(super) merge_input: Buffer,
    pub(super) merge_indices: Buffer,
    pub(super) merged: Buffer,
    pub(super) proj_mid: Buffer,
    pub(super) proj_out: Buffer,
}

impl Scratch {
    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub(super) fn allocate(
        ctx: &Context,
        config: &Qwen4VisionConfig,
        projector_hidden: usize,
        elem_size: u64,
        max_patches: usize,
        max_merged: usize,
        max_images: usize,
    ) -> Result<Self, ModelError> {
        let patches = max_patches.max(1) as u64;
        let merged = max_merged.max(1) as u64;
        let images = max_images.max(1) as u64;
        let hidden = config.hidden_size as u64;
        let inter = config.intermediate_size as u64;
        let patch_dim = config.patch_dim() as u64;
        let text_hidden = config.out_hidden_size as u64;
        let projector = projector_hidden as u64;
        let half_dim = (config.head_dim / 2) as u64;
        let merged_dim = config.merged_dim() as u64;
        let alloc = |shape: &[u64], elem: u64| crate_device::alloc_shape(ctx, shape, elem);
        Ok(Self {
            max_patches,
            raw: alloc(&[patches, patch_dim], 1)?,
            patches_norm: alloc(&[patches, patch_dim], elem_size)?,
            pos_embed: alloc(&[patches, hidden], elem_size)?,
            hidden: alloc(&[patches, hidden], elem_size)?,
            hidden_alt: alloc(&[patches, hidden], elem_size)?,
            normed: alloc(&[patches, hidden], elem_size)?,
            q: alloc(&[patches, hidden], elem_size)?,
            k: alloc(&[patches, hidden], elem_size)?,
            v: alloc(&[patches, hidden], elem_size)?,
            attn: alloc(&[patches, hidden], elem_size)?,
            mlp_mid: alloc(&[patches, inter], elem_size)?,
            cos: alloc(&[patches, half_dim], 4)?,
            sin: alloc(&[patches, half_dim], 4)?,
            cu_seqlens: alloc(&[images + 1], 4)?,
            grid_hw: alloc(&[images, 2], 4)?,
            merge_input: alloc(&[patches, hidden], elem_size)?,
            merge_indices: alloc(&[patches], 4)?,
            merged: alloc(&[merged, merged_dim], elem_size)?,
            proj_mid: alloc(&[merged, projector], elem_size)?,
            proj_out: alloc(&[merged, text_hidden], elem_size)?,
        })
    }
}

pub(super) fn bytes_i32(values: &[i32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn linear_to(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    input: &Buffer,
    linear: &VisionLinear,
    out: &Buffer,
    rows: u64,
    input_width: u64,
    output_width: u64,
) -> Result<(), ModelError> {
    device::gemm(
        ctx,
        stream,
        dtype,
        &device::LinearOp {
            input,
            weight: &linear.weight,
            bias: linear.bias.as_ref(),
            out,
            rows,
            input_width,
            output_width,
        },
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn layer_norm(
    ctx: &Context,
    stream: &Stream,
    ops: VisionOps,
    dtype: u32,
    input: &Buffer,
    norm: &VisionLayerNormWeights,
    out: &Buffer,
    rows: u64,
    cols: u64,
    eps: f32,
) -> Result<(), ModelError> {
    let rows_u32 = u32::try_from(rows)
        .map_err(|_| ModelError::Backend("vision layernorm rows exceed u32".to_string()))?;
    let cols_u32 = u32::try_from(cols)
        .map_err(|_| ModelError::Backend("vision layernorm cols exceed u32".to_string()))?;
    let input_view = TensorView::dense(input, dtype, &[rows, cols]).map_err(backend_error)?;
    let weight_view = TensorView::dense(&norm.weight, dtype, &[cols]).map_err(backend_error)?;
    let bias_view = TensorView::dense(&norm.bias, dtype, &[cols]).map_err(backend_error)?;
    let out_view = TensorView::dense(out, dtype, &[rows, cols]).map_err(backend_error)?;
    ops.layernorm(
        ctx,
        stream,
        &LayernormArgs {
            input: input_view,
            weight: weight_view,
            bias: Some(bias_view),
            out: out_view,
            rows: rows_u32,
            cols: cols_u32,
            eps,
        },
    )
    .map_err(backend_error)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn add_to(
    ctx: &Context,
    stream: &Stream,
    dtype: u32,
    a: &Buffer,
    b: &Buffer,
    out: &Buffer,
    rows: u64,
    cols: u64,
) -> Result<(), ModelError> {
    device::add(
        ctx,
        stream,
        dtype,
        &device::AddOp {
            a,
            b,
            out,
            rows,
            cols,
        },
    )
}

pub(super) fn gelu_in_place(
    ctx: &Context,
    stream: &Stream,
    ops: VisionOps,
    dtype: u32,
    buf: &Buffer,
    rows: u64,
    cols: u64,
) -> Result<(), ModelError> {
    let count = rows
        .checked_mul(cols)
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| ModelError::Backend("vision GELU count exceeds u32".to_string()))?;
    let input = TensorView::dense(buf, dtype, &[rows, cols]).map_err(backend_error)?;
    let out = TensorView::dense(buf, dtype, &[rows, cols]).map_err(backend_error)?;
    ops.gelu(
        ctx,
        stream,
        &GeluArgs {
            input,
            out,
            count,
            flags: KESTREL_VISION_GELU_FLAG_TANH,
        },
    )
    .map_err(backend_error)
}

pub(super) fn rgb_u8_view(
    scratch: &Scratch,
    patches: u64,
    patch_dim: u64,
) -> Result<TensorView<'_>, ModelError> {
    TensorView::dense(&scratch.raw, KESTREL_DTYPE_UINT8, &[patches, patch_dim])
        .map_err(backend_error)
}
