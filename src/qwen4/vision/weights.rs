// SPDX-License-Identifier: Apache-2.0

//! Vision tower device weight loading and checkpoint vision-weight detection.

use std::fs;
use std::path::Path;

use kestrel_backend::{Buffer, Context, PreparedWeight, Stream};
use kestrel_backend_abi::{KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use kestrel_weights::WeightReader;
use serde_json::Value;

use super::config::Qwen4VisionConfig;
use super::pos_embed::VisionPosEmbed;
use crate::ModelError;
use crate::device;
use crate::error::weight_error;

use super::super::load::select_rows;
use super::super::options::Qwen4WeightQuant;
use super::super::weight_prep::WeightPreparer;

const VISION_WEIGHT_NAMES: [&str; 2] = [
    "model.visual.patch_embed.proj.weight",
    "visual.patch_embed.proj.weight",
];
const INDEX_FILE_NAME: &str = "model.safetensors.index.json";

/// LayerNorm weights (`weight` gamma + `bias` beta) in compute dtype.
pub struct VisionLayerNormWeights {
    pub weight: Buffer,
    pub bias: Buffer,
}

/// One dense linear projection in compute dtype with optional compute-dtype bias.
pub struct VisionLinear {
    pub weight: PreparedWeight,
    pub bias: Option<Buffer>,
    pub out_features: usize,
    pub in_features: usize,
}

pub struct VisionLayerWeights {
    pub norm1: VisionLayerNormWeights,
    pub norm2: VisionLayerNormWeights,
    pub q: VisionLinear,
    pub k: VisionLinear,
    pub v: VisionLinear,
    pub out_proj: VisionLinear,
    pub fc1: VisionLinear,
    pub fc2: VisionLinear,
}

/// Loaded vision tower weights. The F32 positional embedding table stays on host.
pub struct VisionTowerWeights {
    pub patch_embed: VisionLinear,
    pub pos_embed: VisionPosEmbed,
    pub layers: Vec<VisionLayerWeights>,
    pub merger_norm: VisionLayerNormWeights,
    pub merger_fc1: VisionLinear,
    pub merger_fc2: VisionLinear,
}

/// Returns the tensor prefix (`model.visual` or `visual`) when the checkpoint
/// contains a vision tower.
pub fn detect_vision_prefix(reader: &WeightReader) -> Option<&'static str> {
    if reader.has_tensor("model.visual.patch_embed.proj.weight") {
        Some("model.visual")
    } else if reader.has_tensor("visual.patch_embed.proj.weight") {
        Some("visual")
    } else {
        None
    }
}

/// Detects vision tower weights in a model directory without loading tensor
/// payloads. Prefers a valid `WeightReader`; falls back to the safetensors
/// index `weight_map` when the shard files are not locally present.
pub fn checkpoint_has_vision_weights(model_dir: &Path) -> bool {
    if let Ok(reader) = WeightReader::open(model_dir) {
        return detect_vision_prefix(&reader).is_some();
    }
    let index_path = model_dir.join(INDEX_FILE_NAME);
    let Ok(text) = fs::read_to_string(&index_path) else {
        return false;
    };
    let Ok(value) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    let Some(weight_map) = value.get("weight_map").and_then(Value::as_object) else {
        return false;
    };
    VISION_WEIGHT_NAMES
        .iter()
        .any(|name| weight_map.contains_key(*name))
}

/// Loads the vision tower when both the config and checkpoint contain one.
pub fn load_vision_weights(
    ctx: &Context,
    stream: &Stream,
    reader: &WeightReader,
    config: &Qwen4VisionConfig,
    compute_dtype: u32,
    elem_size: u64,
) -> Result<Option<VisionTowerWeights>, ModelError> {
    let Some(prefix) = detect_vision_prefix(reader) else {
        return Ok(None);
    };
    let loader = VisionLoader {
        ctx,
        stream,
        reader,
        config,
        compute_dtype,
        elem_size,
        prep: WeightPreparer::new(ctx, reader, compute_dtype),
        prefix,
    };
    loader.load().map(Some)
}

struct VisionLoader<'a> {
    ctx: &'a Context,
    stream: &'a Stream,
    reader: &'a WeightReader,
    config: &'a Qwen4VisionConfig,
    compute_dtype: u32,
    elem_size: u64,
    prep: WeightPreparer<'a>,
    prefix: &'static str,
}

impl VisionLoader<'_> {
    fn key(&self, suffix: &str) -> String {
        format!("{}.{suffix}", self.prefix)
    }

    fn load(&self) -> Result<VisionTowerWeights, ModelError> {
        let config = self.config;
        let hidden = config.hidden_size;
        let patch_dim = config.patch_dim();
        let patch_embed = self.load_patch_embed(hidden, patch_dim)?;
        let pos_embed = VisionPosEmbed::from_reader(
            self.reader,
            &self.key("pos_embed.weight"),
            config.num_position_embeddings,
            config.position_side,
            hidden,
        )?;
        let mut layers = Vec::with_capacity(config.depth);
        for layer_idx in 0..config.depth {
            layers.push(self.load_layer(layer_idx)?);
        }
        let merger_norm = self.load_norm(&self.key("merger.norm"), hidden)?;
        let fc1_prefix = self.key("merger.linear_fc1");
        let fc1_shape = self.shape(&format!("{fc1_prefix}.weight"))?;
        let merged_dim = config.merged_dim();
        let [projector_hidden, fc1_cols] = fc1_shape.as_slice() else {
            return Err(ModelError::Weights(format!(
                "tensor '{}.weight' must be rank 2, got {fc1_shape:?}",
                fc1_prefix
            )));
        };
        if *fc1_cols != merged_dim as u64 || *projector_hidden == 0 {
            return Err(ModelError::Weights(format!(
                "vision merger fc1 shape {fc1_shape:?} does not match [N, {merged_dim}]"
            )));
        }
        let projector_hidden = crate::qwen4::helpers::host_dimension(*projector_hidden)?;
        let merger_fc1 = self.load_linear(&fc1_prefix, projector_hidden, merged_dim)?;
        let fc2_prefix = self.key("merger.linear_fc2");
        let merger_fc2 = self.load_linear(&fc2_prefix, config.out_hidden_size, projector_hidden)?;
        Ok(VisionTowerWeights {
            patch_embed,
            pos_embed,
            layers,
            merger_norm,
            merger_fc1,
            merger_fc2,
        })
    }

    fn load_layer(&self, layer_idx: usize) -> Result<VisionLayerWeights, ModelError> {
        let config = self.config;
        let base = self.key(&format!("blocks.{layer_idx}"));
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let norm1 = self.load_norm(&format!("{base}.norm1"), hidden)?;
        let norm2 = self.load_norm(&format!("{base}.norm2"), hidden)?;
        let (q, k, v) = self.load_qkv(&format!("{base}.attn.qkv"), hidden)?;
        let out_proj = self.load_linear(&format!("{base}.attn.proj"), hidden, hidden)?;
        let fc1 = self.load_linear(&format!("{base}.mlp.linear_fc1"), intermediate, hidden)?;
        let fc2 = self.load_linear(&format!("{base}.mlp.linear_fc2"), hidden, intermediate)?;
        Ok(VisionLayerWeights {
            norm1,
            norm2,
            q,
            k,
            v,
            out_proj,
            fc1,
            fc2,
        })
    }

    fn load_patch_embed(
        &self,
        hidden: usize,
        patch_dim: usize,
    ) -> Result<VisionLinear, ModelError> {
        let config = self.config;
        let prefix = self.key("patch_embed.proj");
        let weight_key = format!("{prefix}.weight");
        let shape = self.shape(&weight_key)?;
        let expected_rank5 = [
            hidden as u64,
            config.in_channels as u64,
            config.temporal_patch_size as u64,
            config.patch_size as u64,
            config.patch_size as u64,
        ];
        let weight = if shape == expected_rank5 {
            let dtype = self.reader.dtype(&weight_key).map_err(weight_error)?;
            if !is_dense_float_dtype(dtype) {
                return Err(ModelError::Unsupported(format!(
                    "vision patch_embed.proj.weight with rank-5 shape has unsupported source dtype {dtype}; expected F32/F16/BF16"
                )));
            }
            let bytes = self
                .reader
                .read_converted(&weight_key, self.compute_dtype)
                .map_err(weight_error)?;
            let expected_shape = [hidden as u64, patch_dim as u64];
            self.check_bytes(&weight_key, &bytes, &expected_shape)?;
            self.prep
                .prepare_dense_bytes(&format!("{prefix}.weight"), &expected_shape, &bytes)?
        } else if shape == [hidden as u64, patch_dim as u64] {
            self.prep.load_prepared(
                &weight_key,
                &[hidden as u64, patch_dim as u64],
                Qwen4WeightQuant::Dense,
            )?
        } else {
            return Err(ModelError::Weights(format!(
                "tensor '{weight_key}' has shape {shape:?}, expected {expected_rank5:?} or [{hidden}, {patch_dim}]"
            )));
        };
        let bias = self.load_bias(&prefix, hidden)?;
        Ok(VisionLinear {
            weight,
            bias,
            out_features: hidden,
            in_features: patch_dim,
        })
    }

    fn load_qkv(
        &self,
        prefix: &str,
        hidden: usize,
    ) -> Result<(VisionLinear, VisionLinear, VisionLinear), ModelError> {
        let weight_key = format!("{prefix}.weight");
        let source_shape = [3 * hidden as u64, hidden as u64];
        let actual = self.shape(&weight_key)?;
        if actual != source_shape {
            return Err(ModelError::Weights(format!(
                "tensor '{weight_key}' has shape {actual:?}, expected {source_shape:?}"
            )));
        }
        let out_shape = [hidden as u64, hidden as u64];
        let ranges: [(u64, u64); 3] = [
            (0, hidden as u64),
            (hidden as u64, (2 * hidden) as u64),
            ((2 * hidden) as u64, (3 * hidden) as u64),
        ];
        let mut weights = Vec::with_capacity(3);
        for (start, end) in ranges {
            let rows: Vec<u64> = (start..end).collect();
            if let Some(prepared) = self.prep.load_quantized_selected_rows(
                &weight_key,
                &source_shape,
                &rows,
                &out_shape,
                Qwen4WeightQuant::Dense,
            )? {
                weights.push(prepared);
            } else {
                weights.clear();
                break;
            }
        }
        if weights.is_empty() {
            let bytes = self
                .reader
                .read_converted(&weight_key, self.compute_dtype)
                .map_err(weight_error)?;
            let expected = 3usize
                .checked_mul(hidden)
                .and_then(|n| n.checked_mul(hidden))
                .and_then(|n| n.checked_mul(usize::try_from(self.elem_size).ok()?));
            if expected != Some(bytes.len()) {
                return Err(ModelError::Weights(format!(
                    "tensor '{weight_key}' converted length {} does not match 3*hidden*hidden",
                    bytes.len()
                )));
            }
            let row_bytes = hidden
                .checked_mul(crate::qwen4::helpers::host_dimension(self.elem_size)?)
                .ok_or_else(|| ModelError::Weights("qkv row bytes overflow".to_string()))?;
            for (part, (start, end)) in ranges.into_iter().enumerate() {
                let rows: Vec<u64> = (start..end).collect();
                let selected = select_rows(
                    &bytes,
                    &rows,
                    3 * hidden as u64,
                    row_bytes as u64,
                    &format!("{weight_key}[part {part}]"),
                )?;
                weights.push(self.prep.prepare_dense_bytes(
                    &format!("{prefix}[{}]", ["q", "k", "v"][part]),
                    &out_shape,
                    &selected,
                )?);
            }
        } else if weights.len() != 3 {
            return Err(ModelError::Backend(
                "vision qkv quantized row split returned an incomplete part".to_string(),
            ));
        }
        let biases = self.load_qkv_biases(prefix, hidden)?;
        let [q_bias, k_bias, v_bias] = biases;
        let [q_weight, k_weight, v_weight] = weights
            .try_into()
            .map_err(|_| ModelError::Backend("vision qkv split count mismatch".to_string()))?;
        Ok((
            VisionLinear {
                weight: q_weight,
                bias: q_bias,
                out_features: hidden,
                in_features: hidden,
            },
            VisionLinear {
                weight: k_weight,
                bias: k_bias,
                out_features: hidden,
                in_features: hidden,
            },
            VisionLinear {
                weight: v_weight,
                bias: v_bias,
                out_features: hidden,
                in_features: hidden,
            },
        ))
    }

    fn load_qkv_biases(
        &self,
        prefix: &str,
        hidden: usize,
    ) -> Result<[Option<Buffer>; 3], ModelError> {
        let bias_key = format!("{prefix}.bias");
        if !self.reader.has_tensor(&bias_key) {
            return Ok([None, None, None]);
        }
        let shape = self.shape(&bias_key)?;
        let expected = [3 * hidden as u64];
        if shape != expected {
            return Err(ModelError::Weights(format!(
                "tensor '{bias_key}' has shape {shape:?}, expected {expected:?}"
            )));
        }
        let bytes = self
            .reader
            .read_converted(&bias_key, self.compute_dtype)
            .map_err(weight_error)?;
        let part_bytes = hidden
            .checked_mul(crate::qwen4::helpers::host_dimension(self.elem_size)?)
            .ok_or_else(|| ModelError::Weights("qkv bias part bytes overflow".to_string()))?;
        if bytes.len() != 3 * part_bytes {
            return Err(ModelError::Weights(format!(
                "tensor '{bias_key}' converted length {} does not match 3*hidden",
                bytes.len()
            )));
        }
        let mut out = [None, None, None];
        for (part, slot) in out.iter_mut().enumerate() {
            let chunk = &bytes[part * part_bytes..(part + 1) * part_bytes];
            *slot = Some(device::upload_bytes(self.ctx, self.stream, chunk)?);
        }
        Ok(out)
    }

    fn load_linear(
        &self,
        prefix: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<VisionLinear, ModelError> {
        let weight_key = format!("{prefix}.weight");
        let shape = [out_features as u64, in_features as u64];
        let weight = self
            .prep
            .load_prepared(&weight_key, &shape, Qwen4WeightQuant::Dense)?;
        let bias = self.load_bias(prefix, out_features)?;
        Ok(VisionLinear {
            weight,
            bias,
            out_features,
            in_features,
        })
    }

    fn load_norm(&self, prefix: &str, hidden: usize) -> Result<VisionLayerNormWeights, ModelError> {
        let shape = [hidden as u64];
        let weight = self.load_converted_buffer(&format!("{prefix}.weight"), &shape)?;
        let bias = self.load_converted_buffer(&format!("{prefix}.bias"), &shape)?;
        Ok(VisionLayerNormWeights { weight, bias })
    }

    fn load_bias(&self, prefix: &str, out_features: usize) -> Result<Option<Buffer>, ModelError> {
        let key = format!("{prefix}.bias");
        if !self.reader.has_tensor(&key) {
            return Ok(None);
        }
        let shape = [out_features as u64];
        self.load_converted_buffer(&key, &shape).map(Some)
    }

    fn load_converted_buffer(&self, key: &str, shape: &[u64]) -> Result<Buffer, ModelError> {
        let shape_ref = self.shape(key)?;
        if shape_ref != shape {
            return Err(ModelError::Weights(format!(
                "tensor '{key}' has shape {shape_ref:?}, expected {shape:?}"
            )));
        }
        let bytes = self
            .reader
            .read_converted(key, self.compute_dtype)
            .map_err(weight_error)?;
        self.check_bytes(key, &bytes, shape)?;
        device::upload_bytes(self.ctx, self.stream, &bytes)
    }

    fn shape(&self, key: &str) -> Result<Vec<u64>, ModelError> {
        self.reader
            .shape(key)
            .map(|shape| shape.to_vec())
            .map_err(|error| {
                ModelError::Weights(format!("missing or invalid tensor '{key}': {error}"))
            })
    }

    fn check_bytes(&self, label: &str, bytes: &[u8], shape: &[u64]) -> Result<(), ModelError> {
        let expected = shape
            .iter()
            .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
            .and_then(|numel| numel.checked_mul(self.elem_size))
            .ok_or_else(|| ModelError::Weights(format!("weight '{label}' size overflows")))?;
        if bytes.len() as u64 != expected {
            return Err(ModelError::Weights(format!(
                "tensor '{label}' converted length {} does not match expected {expected}",
                bytes.len()
            )));
        }
        Ok(())
    }
}

fn is_dense_float_dtype(dtype: u32) -> bool {
    matches!(
        dtype,
        KESTREL_DTYPE_F32 | KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16
    )
}
