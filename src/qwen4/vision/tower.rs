// SPDX-License-Identifier: Apache-2.0

//! Qwen-VL vision tower forward execution over `kestrel.vision.ops` v1.

use kestrel_backend::{Buffer, Context, Stream, TensorView};
use kestrel_backend_abi::{KESTREL_DTYPE_F32, KESTREL_DTYPE_INT32};
use kestrel_vision::{RgbImage, prepare_vision_batch};
use kestrel_vision_ext::{
    KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST, KESTREL_VISION_ROPE_FLAG_NEOX,
    NormalizePatchifyArgs, Rope2dArgs, RowGatherArgs, SpatialMergeArgs, VarlenSdpaArgs, VisionOps,
};
use kestrel_weights::encode_f32_values;

use super::config::Qwen4VisionConfig;
use super::pos_embed::interpolate_pos_embed_f32;
use super::scratch::{
    Scratch, add_to, bytes_i32, gelu_in_place, layer_norm, linear_to, rgb_u8_view,
};
use super::weights::VisionTowerWeights;
use crate::ModelError;
use crate::device as crate_device;
use crate::error::{backend_error, weight_error};

/// Maximum merged visual tokens per ViT sub-batch. A single image exceeding
/// this limit fails closed with `Unsupported`; images are never split.
pub const MAX_VIT_SUBBATCH_MERGED_TOKENS: usize = 4096;

/// Projected visual embeddings `[rows, text_hidden_size]` in compute dtype.
#[derive(Debug)]
pub struct VisionEncodeOutput {
    pub buffer: Buffer,
    pub rows: usize,
    pub text_hidden: usize,
}

/// Loaded vision tower plus its optional backend extension table.
pub struct VisionRuntime {
    pub config: Qwen4VisionConfig,
    pub weights: VisionTowerWeights,
    pub ops: Option<VisionOps>,
    pub compute_dtype: u32,
    pub elem_size: u64,
}

impl VisionRuntime {
    pub fn new(
        config: Qwen4VisionConfig,
        weights: VisionTowerWeights,
        ops: Option<VisionOps>,
        compute_dtype: u32,
        elem_size: u64,
    ) -> Result<Self, ModelError> {
        validate_weights(&config, &weights)?;
        Ok(Self {
            config,
            weights,
            ops,
            compute_dtype,
            elem_size,
        })
    }

    pub fn extension_available(&self) -> bool {
        self.ops.is_some()
    }

    pub fn text_hidden_size(&self) -> usize {
        self.config.out_hidden_size
    }

    pub fn require_ops(&self) -> Result<VisionOps, ModelError> {
        self.ops.ok_or_else(|| {
            ModelError::Unsupported(
                "kestrel.vision.ops extension is unavailable for Qwen4 vision media".to_string(),
            )
        })
    }

    /// Resizes, packs and encodes images in order, returning projected rows.
    pub fn encode_images(
        &self,
        ctx: &Context,
        stream: &Stream,
        images: &[RgbImage],
    ) -> Result<VisionEncodeOutput, ModelError> {
        let ops = self.require_ops()?;
        if images.is_empty() {
            return Err(ModelError::InvalidInput(
                "vision tower requires at least one image".to_string(),
            ));
        }
        let mut grids = Vec::with_capacity(images.len());
        let mut merged_rows = Vec::with_capacity(images.len());
        let mut total_merged = 0usize;
        for (index, image) in images.iter().enumerate() {
            let width = u32::try_from(image.width).map_err(|_| {
                ModelError::InvalidInput("vision image width exceeds u32".to_string())
            })?;
            let height = u32::try_from(image.height).map_err(|_| {
                ModelError::InvalidInput("vision image height exceeds u32".to_string())
            })?;
            let grid = self.config.plan_grid(width, height)?;
            let rows = grid.merged_h.checked_mul(grid.merged_w).ok_or_else(|| {
                ModelError::InvalidInput("vision merged tokens overflow".to_string())
            })?;
            if rows > MAX_VIT_SUBBATCH_MERGED_TOKENS {
                return Err(ModelError::Unsupported(format!(
                    "vision image {index} requires {rows} merged tokens, exceeding ViT sub-batch limit {MAX_VIT_SUBBATCH_MERGED_TOKENS}"
                )));
            }
            total_merged = total_merged.checked_add(rows).ok_or_else(|| {
                ModelError::InvalidInput("vision token total overflows".to_string())
            })?;
            grids.push((grid.grid_h, grid.grid_w));
            merged_rows.push(rows);
        }
        // Partition whole images into bounded sub-batches.
        let mut subbatches: Vec<(usize, usize, usize)> = Vec::new();
        let mut max_patches = 0usize;
        let mut max_merged = 0usize;
        let mut max_images = 0usize;
        let mut start = 0usize;
        while start < images.len() {
            let mut end = start;
            let mut merged = 0usize;
            while end < images.len() {
                let next = merged_rows[end];
                if end > start && merged + next > MAX_VIT_SUBBATCH_MERGED_TOKENS {
                    break;
                }
                merged += next;
                end += 1;
            }
            let patches = merged
                .checked_mul(self.config.merge_size)
                .and_then(|count| count.checked_mul(self.config.merge_size))
                .ok_or_else(|| {
                    ModelError::InvalidInput("vision patch total overflows".to_string())
                })?;
            max_patches = max_patches.max(patches);
            max_merged = max_merged.max(merged);
            max_images = max_images.max(end - start);
            subbatches.push((start, end, merged));
            start = end;
        }
        let text_hidden = self.config.out_hidden_size;
        let output = crate_device::alloc_shape(
            ctx,
            &[total_merged as u64, text_hidden as u64],
            self.elem_size,
        )?;
        let mut scratch = Scratch::allocate(
            ctx,
            &self.config,
            self.weights.merger_fc1.out_features,
            self.elem_size,
            max_patches,
            max_merged,
            max_images,
        )?;
        let mut output_row = 0usize;
        for (start, end, sub_merged) in subbatches {
            self.encode_subbatch(
                ctx,
                stream,
                ops,
                &mut scratch,
                &images[start..end],
                &grids[start..end],
                sub_merged,
                &output,
                output_row,
            )?;
            output_row = output_row.checked_add(sub_merged).ok_or_else(|| {
                ModelError::Backend("vision output row offset overflows".to_string())
            })?;
        }
        if output_row != total_merged {
            return Err(ModelError::Backend(format!(
                "vision tower produced {output_row} rows, expected {total_merged}"
            )));
        }
        stream.sync().map_err(backend_error)?;
        Ok(VisionEncodeOutput {
            buffer: output,
            rows: total_merged,
            text_hidden,
        })
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    fn encode_subbatch(
        &self,
        ctx: &Context,
        stream: &Stream,
        ops: VisionOps,
        scratch: &mut Scratch,
        images: &[RgbImage],
        grids: &[(usize, usize)],
        sub_merged: usize,
        output: &Buffer,
        output_row: usize,
    ) -> Result<(), ModelError> {
        let config = &self.config;
        let dtype = self.compute_dtype;
        let pre = config.preprocess_config();
        let batch = prepare_vision_batch(images, &pre).map_err(|error| {
            ModelError::InvalidInput(format!("vision preprocessing failed: {error}"))
        })?;
        if batch.grid_hw.len() != grids.len() * 2
            || grids.iter().enumerate().any(|(index, &(gh, gw))| {
                batch.grid_hw[index * 2] as usize != gh
                    || batch.grid_hw[index * 2 + 1] as usize != gw
            })
        {
            return Err(ModelError::InvalidInput(
                "vision batch grids do not match planned grids".to_string(),
            ));
        }
        if batch.total_merged_tokens != sub_merged {
            return Err(ModelError::InvalidInput(
                "vision batch merged token count mismatch".to_string(),
            ));
        }
        if batch.total_patches > scratch.max_patches {
            return Err(ModelError::Backend(
                "vision sub-batch exceeds scratch patch capacity".to_string(),
            ));
        }
        let patches = batch.total_patches;
        let patches_u64 = u64::try_from(patches)
            .map_err(|_| ModelError::InvalidInput("vision patch count exceeds u64".to_string()))?;
        let merged_u64 = u64::try_from(sub_merged)
            .map_err(|_| ModelError::InvalidInput("vision merged count exceeds u64".to_string()))?;
        let hidden_u64 = u64::try_from(config.hidden_size)
            .map_err(|_| ModelError::InvalidInput("vision hidden size exceeds u64".to_string()))?;
        let patch_dim_u64 = u64::try_from(config.patch_dim())
            .map_err(|_| ModelError::InvalidInput("vision patch dim exceeds u64".to_string()))?;
        let inter_u64 = u64::try_from(config.intermediate_size).map_err(|_| {
            ModelError::InvalidInput("vision intermediate size exceeds u64".to_string())
        })?;
        let text_hidden = config.out_hidden_size;
        let text_hidden_u64 = u64::try_from(text_hidden)
            .map_err(|_| ModelError::InvalidInput("vision text hidden exceeds u64".to_string()))?;
        let merged_dim_u64 = u64::try_from(config.merged_dim())
            .map_err(|_| ModelError::InvalidInput("vision merged width exceeds u64".to_string()))?;
        let projector_u64 = u64::try_from(self.weights.merger_fc1.out_features).map_err(|_| {
            ModelError::InvalidInput("vision projector width exceeds u64".to_string())
        })?;
        let half_dim_u64 = u64::try_from(config.head_dim / 2)
            .map_err(|_| ModelError::InvalidInput("vision rope width exceeds u64".to_string()))?;
        let num_images = images.len();
        let num_images_u32 = u32::try_from(num_images)
            .map_err(|_| ModelError::InvalidInput("vision image count exceeds u32".to_string()))?;
        let patches_u32 = u32::try_from(patches)
            .map_err(|_| ModelError::InvalidInput("vision patch count exceeds u32".to_string()))?;
        let patch_dim_u32 = u32::try_from(config.patch_dim())
            .map_err(|_| ModelError::InvalidInput("vision patch dim exceeds u32".to_string()))?;
        let patch_size_u32 = u32::try_from(config.patch_size)
            .map_err(|_| ModelError::InvalidInput("vision patch size exceeds u32".to_string()))?;
        let temporal_u32 = u32::try_from(config.temporal_patch_size).map_err(|_| {
            ModelError::InvalidInput("vision temporal patch size exceeds u32".to_string())
        })?;
        let heads_u32 = u32::try_from(config.num_heads)
            .map_err(|_| ModelError::InvalidInput("vision head count exceeds u32".to_string()))?;
        let head_dim_u32 = u32::try_from(config.head_dim)
            .map_err(|_| ModelError::InvalidInput("vision head dim exceeds u32".to_string()))?;
        let hidden_u32 = u32::try_from(config.hidden_size)
            .map_err(|_| ModelError::InvalidInput("vision hidden size exceeds u32".to_string()))?;
        let merged_u32 = u32::try_from(config.merge_size)
            .map_err(|_| ModelError::InvalidInput("vision merge size exceeds u32".to_string()))?;

        // Upload packed RGB, metadata and RoPE tables.
        if batch.packed_rgb_u8.len() as u64 > scratch.raw.len() {
            return Err(ModelError::Backend(
                "vision packed RGB exceeds scratch buffer".to_string(),
            ));
        }
        ctx.copy_h2d(stream, &batch.packed_rgb_u8, &scratch.raw, 0)
            .map_err(backend_error)?;
        let cr = bytes_i32(&batch.cu_seqlens);
        let gr = bytes_i32(&batch.grid_hw);
        ctx.copy_h2d(stream, &cr, &scratch.cu_seqlens, 0)
            .map_err(backend_error)?;
        ctx.copy_h2d(stream, &gr, &scratch.grid_hw, 0)
            .map_err(backend_error)?;
        let cos_bytes = crate_device::f32s_to_ne_bytes(&batch.rope_cos);
        let sin_bytes = crate_device::f32s_to_ne_bytes(&batch.rope_sin);
        ctx.copy_h2d(stream, &cos_bytes, &scratch.cos, 0)
            .map_err(backend_error)?;
        ctx.copy_h2d(stream, &sin_bytes, &scratch.sin, 0)
            .map_err(backend_error)?;

        // Learned positional embedding interpolation in packed patch order.
        let grid_pairs: Vec<(usize, usize)> = batch
            .grid_hw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| (pair[0] as usize, pair[1] as usize))
            .collect();
        let pos_values = interpolate_pos_embed_f32(
            &self.weights.pos_embed,
            &grid_pairs,
            config.merge_size,
            config.merge_grouped_patches,
        )?;
        if pos_values.len() != patches * config.hidden_size {
            return Err(ModelError::Backend(
                "vision pos_embed row count mismatch".to_string(),
            ));
        }
        let pos_bytes = encode_f32_values(&pos_values, dtype).map_err(weight_error)?;
        if pos_bytes.len() as u64 > scratch.pos_embed.len() {
            return Err(ModelError::Backend(
                "vision pos_embed exceeds scratch buffer".to_string(),
            ));
        }
        ctx.copy_h2d(stream, &pos_bytes, &scratch.pos_embed, 0)
            .map_err(backend_error)?;

        // Normalize + patchify + patch embedding + positional residual add.
        let raw_view = rgb_u8_view(scratch, patches_u64, patch_dim_u64)?;
        let patch_view =
            TensorView::dense(&scratch.patches_norm, dtype, &[patches_u64, patch_dim_u64])
                .map_err(backend_error)?;
        ops.normalize_patchify(
            ctx,
            stream,
            &NormalizePatchifyArgs {
                src: raw_view,
                dst: patch_view,
                mean: config.image_mean,
                std: config.image_std,
                num_patches: patches_u32,
                patch_size: patch_size_u32,
                temporal_patch_size: temporal_u32,
                patch_dim: patch_dim_u32,
                flags: KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST,
            },
        )
        .map_err(backend_error)?;
        linear_to(
            ctx,
            stream,
            dtype,
            &scratch.patches_norm,
            &self.weights.patch_embed,
            &scratch.hidden,
            patches_u64,
            patch_dim_u64,
            hidden_u64,
        )?;
        add_to(
            ctx,
            stream,
            dtype,
            &scratch.hidden,
            &scratch.pos_embed,
            &scratch.hidden_alt,
            patches_u64,
            hidden_u64,
        )?;
        std::mem::swap(&mut scratch.hidden, &mut scratch.hidden_alt);

        for layer in &self.weights.layers {
            layer_norm(
                ctx,
                stream,
                ops,
                dtype,
                &scratch.hidden,
                &layer.norm1,
                &scratch.normed,
                patches_u64,
                hidden_u64,
                config.layer_norm_eps,
            )?;
            linear_to(
                ctx,
                stream,
                dtype,
                &scratch.normed,
                &layer.q,
                &scratch.q,
                patches_u64,
                hidden_u64,
                hidden_u64,
            )?;
            linear_to(
                ctx,
                stream,
                dtype,
                &scratch.normed,
                &layer.k,
                &scratch.k,
                patches_u64,
                hidden_u64,
                hidden_u64,
            )?;
            linear_to(
                ctx,
                stream,
                dtype,
                &scratch.normed,
                &layer.v,
                &scratch.v,
                patches_u64,
                hidden_u64,
                hidden_u64,
            )?;
            let q_view = TensorView::dense(&scratch.q, dtype, &[patches_u64, hidden_u64])
                .map_err(backend_error)?;
            let k_view = TensorView::dense(&scratch.k, dtype, &[patches_u64, hidden_u64])
                .map_err(backend_error)?;
            let cos_view = TensorView::dense(
                &scratch.cos,
                KESTREL_DTYPE_F32,
                &[patches_u64, half_dim_u64],
            )
            .map_err(backend_error)?;
            let sin_view = TensorView::dense(
                &scratch.sin,
                KESTREL_DTYPE_F32,
                &[patches_u64, half_dim_u64],
            )
            .map_err(backend_error)?;
            ops.rope_2d(
                ctx,
                stream,
                &Rope2dArgs {
                    q: q_view,
                    k: k_view,
                    cos: cos_view,
                    sin: sin_view,
                    tokens: patches_u32,
                    num_q_heads: heads_u32,
                    num_kv_heads: heads_u32,
                    head_dim: head_dim_u32,
                    flags: KESTREL_VISION_ROPE_FLAG_NEOX,
                },
            )
            .map_err(backend_error)?;
            let q_sdpa = TensorView::dense(&scratch.q, dtype, &[patches_u64, hidden_u64])
                .map_err(backend_error)?;
            let k_sdpa = TensorView::dense(&scratch.k, dtype, &[patches_u64, hidden_u64])
                .map_err(backend_error)?;
            let v_sdpa = TensorView::dense(&scratch.v, dtype, &[patches_u64, hidden_u64])
                .map_err(backend_error)?;
            let attn_view = TensorView::dense(&scratch.attn, dtype, &[patches_u64, hidden_u64])
                .map_err(backend_error)?;
            let cu_view = TensorView::dense(
                &scratch.cu_seqlens,
                KESTREL_DTYPE_INT32,
                &[u64::from(num_images_u32) + 1],
            )
            .map_err(backend_error)?;
            ops.varlen_sdpa(
                ctx,
                stream,
                &VarlenSdpaArgs {
                    q: q_sdpa,
                    k: k_sdpa,
                    v: v_sdpa,
                    out: attn_view,
                    cu_seqlens: cu_view,
                    softmax_scale: 1.0f32 / (config.head_dim as f32).sqrt(),
                    num_seqs: num_images_u32,
                    num_q_heads: heads_u32,
                    num_kv_heads: heads_u32,
                    head_dim: head_dim_u32,
                    flags: 0,
                },
            )
            .map_err(backend_error)?;
            linear_to(
                ctx,
                stream,
                dtype,
                &scratch.attn,
                &layer.out_proj,
                &scratch.normed,
                patches_u64,
                hidden_u64,
                hidden_u64,
            )?;
            add_to(
                ctx,
                stream,
                dtype,
                &scratch.hidden,
                &scratch.normed,
                &scratch.hidden_alt,
                patches_u64,
                hidden_u64,
            )?;
            std::mem::swap(&mut scratch.hidden, &mut scratch.hidden_alt);
            layer_norm(
                ctx,
                stream,
                ops,
                dtype,
                &scratch.hidden,
                &layer.norm2,
                &scratch.normed,
                patches_u64,
                hidden_u64,
                config.layer_norm_eps,
            )?;
            linear_to(
                ctx,
                stream,
                dtype,
                &scratch.normed,
                &layer.fc1,
                &scratch.mlp_mid,
                patches_u64,
                hidden_u64,
                inter_u64,
            )?;
            gelu_in_place(
                ctx,
                stream,
                ops,
                dtype,
                &scratch.mlp_mid,
                patches_u64,
                inter_u64,
            )?;
            linear_to(
                ctx,
                stream,
                dtype,
                &scratch.mlp_mid,
                &layer.fc2,
                &scratch.normed,
                patches_u64,
                inter_u64,
                hidden_u64,
            )?;
            add_to(
                ctx,
                stream,
                dtype,
                &scratch.hidden,
                &scratch.normed,
                &scratch.hidden_alt,
                patches_u64,
                hidden_u64,
            )?;
            std::mem::swap(&mut scratch.hidden, &mut scratch.hidden_alt);
        }

        // Pre-merge LayerNorm, spatial patch merge and 2-layer GELU projector.
        layer_norm(
            ctx,
            stream,
            ops,
            dtype,
            &scratch.hidden,
            &self.weights.merger_norm,
            &scratch.normed,
            patches_u64,
            hidden_u64,
            config.layer_norm_eps,
        )?;
        let merge_indices = build_merge_raster_indices(
            &batch.grid_hw,
            &batch.cu_seqlens,
            patches,
            config.merge_size,
        )?;
        let index_bytes = bytes_i32(&merge_indices);
        ctx.copy_h2d(stream, &index_bytes, &scratch.merge_indices, 0)
            .map_err(backend_error)?;
        let gather_src = TensorView::dense(&scratch.normed, dtype, &[patches_u64, hidden_u64])
            .map_err(backend_error)?;
        let gather_indices =
            TensorView::dense(&scratch.merge_indices, KESTREL_DTYPE_INT32, &[patches_u64])
                .map_err(backend_error)?;
        let gather_dst = TensorView::dense(&scratch.merge_input, dtype, &[patches_u64, hidden_u64])
            .map_err(backend_error)?;
        ops.row_gather(
            ctx,
            stream,
            &RowGatherArgs {
                src: gather_src,
                indices: gather_indices,
                dst: gather_dst,
                flags: 0,
            },
        )
        .map_err(backend_error)?;
        let merge_in = TensorView::dense(&scratch.merge_input, dtype, &[patches_u64, hidden_u64])
            .map_err(backend_error)?;
        let merge_out = TensorView::dense(&scratch.merged, dtype, &[merged_u64, merged_dim_u64])
            .map_err(backend_error)?;
        let grid_view = TensorView::dense(
            &scratch.grid_hw,
            KESTREL_DTYPE_INT32,
            &[u64::from(num_images_u32), 2],
        )
        .map_err(backend_error)?;
        let cu_view = TensorView::dense(
            &scratch.cu_seqlens,
            KESTREL_DTYPE_INT32,
            &[u64::from(num_images_u32) + 1],
        )
        .map_err(backend_error)?;
        ops.spatial_merge(
            ctx,
            stream,
            &SpatialMergeArgs {
                input: merge_in,
                output: merge_out,
                grid_hw: grid_view,
                cu_seqlens: cu_view,
                num_images: num_images_u32,
                num_patches: patches_u32,
                hidden_size: hidden_u32,
                merge_size: merged_u32,
                flags: 0,
            },
        )
        .map_err(backend_error)?;
        linear_to(
            ctx,
            stream,
            dtype,
            &scratch.merged,
            &self.weights.merger_fc1,
            &scratch.proj_mid,
            merged_u64,
            merged_dim_u64,
            projector_u64,
        )?;
        gelu_in_place(
            ctx,
            stream,
            ops,
            dtype,
            &scratch.proj_mid,
            merged_u64,
            projector_u64,
        )?;
        linear_to(
            ctx,
            stream,
            dtype,
            &scratch.proj_mid,
            &self.weights.merger_fc2,
            &scratch.proj_out,
            merged_u64,
            projector_u64,
            text_hidden_u64,
        )?;
        let row_bytes = text_hidden_u64
            .checked_mul(self.elem_size)
            .ok_or_else(|| ModelError::Backend("vision output row bytes overflow".to_string()))?;
        let bytes = merged_u64
            .checked_mul(row_bytes)
            .ok_or_else(|| ModelError::Backend("vision output bytes overflow".to_string()))?;
        let dst_offset = u64::try_from(output_row)
            .ok()
            .and_then(|row| row.checked_mul(row_bytes))
            .ok_or_else(|| ModelError::Backend("vision output offset overflows".to_string()))?;
        ctx.copy_d2d(stream, output, dst_offset, &scratch.proj_out, 0, bytes)
            .map_err(backend_error)?;
        Ok(())
    }
}

fn build_merge_raster_indices(
    grid_hw: &[i32],
    cu_seqlens: &[i32],
    total_patches: usize,
    merge_size: usize,
) -> Result<Vec<i32>, ModelError> {
    let num_images = grid_hw.len() / 2;
    if merge_size == 0 || cu_seqlens.len() != num_images + 1 {
        return Err(ModelError::Backend(
            "invalid vision merge raster metadata".to_string(),
        ));
    }
    let mut indices = Vec::with_capacity(total_patches);
    for image in 0..num_images {
        let gh = usize::try_from(grid_hw[image * 2])
            .map_err(|_| ModelError::Backend("negative vision grid_h".to_string()))?;
        let gw = usize::try_from(grid_hw[image * 2 + 1])
            .map_err(|_| ModelError::Backend("negative vision grid_w".to_string()))?;
        let start = usize::try_from(cu_seqlens[image])
            .map_err(|_| ModelError::Backend("negative vision cu_seqlens start".to_string()))?;
        let end = usize::try_from(cu_seqlens[image + 1])
            .map_err(|_| ModelError::Backend("negative vision cu_seqlens end".to_string()))?;
        if end.checked_sub(start) != Some(gh.saturating_mul(gw))
            || gh % merge_size != 0
            || gw % merge_size != 0
        {
            return Err(ModelError::Backend(
                "vision image grid does not match patch span".to_string(),
            ));
        }
        let blocks_w = gw / merge_size;
        for h in 0..gh {
            for w in 0..gw {
                let bh = h / merge_size;
                let mh = h % merge_size;
                let bw = w / merge_size;
                let mw = w % merge_size;
                let packed = ((bh * blocks_w + bw) * merge_size + mh) * merge_size + mw;
                let source = start + packed;
                if source >= end {
                    return Err(ModelError::Backend(
                        "vision merge gather index out of range".to_string(),
                    ));
                }
                indices.push(i32::try_from(source).map_err(|_| {
                    ModelError::Backend("vision merge gather index exceeds i32".to_string())
                })?);
            }
        }
    }
    if indices.len() != total_patches {
        return Err(ModelError::Backend(
            "vision merge gather index count mismatch".to_string(),
        ));
    }
    Ok(indices)
}

fn validate_weights(
    config: &Qwen4VisionConfig,
    weights: &VisionTowerWeights,
) -> Result<(), ModelError> {
    if weights.layers.len() != config.depth {
        return Err(ModelError::Weights(format!(
            "vision tower has {} layers, expected {}",
            weights.layers.len(),
            config.depth
        )));
    }
    if weights.patch_embed.out_features != config.hidden_size
        || weights.patch_embed.in_features != config.patch_dim()
    {
        return Err(ModelError::Weights(format!(
            "vision patch_embed dimensions {}x{} do not match config {}x{}",
            weights.patch_embed.out_features,
            weights.patch_embed.in_features,
            config.hidden_size,
            config.patch_dim()
        )));
    }
    let merged_dim = config.merged_dim();
    if weights.merger_fc1.in_features != merged_dim
        || weights.merger_fc1.out_features == 0
        || weights.merger_fc2.in_features != weights.merger_fc1.out_features
        || weights.merger_fc2.out_features != config.out_hidden_size
    {
        return Err(ModelError::Weights(
            "vision merger dimensions do not match config".to_string(),
        ));
    }
    if weights.pos_embed.hidden_size != config.hidden_size
        || weights.pos_embed.position_side != config.position_side
    {
        return Err(ModelError::Weights(
            "vision pos_embed dimensions do not match config".to_string(),
        ));
    }
    Ok(())
}
