// SPDX-License-Identifier: Apache-2.0

//! Qwen-VL vision tower configuration parsed from a checkpoint `config.json`.

use serde_json::Value;

use crate::ModelError;

pub const DEFAULT_VISION_START_TOKEN_ID: u32 = 248_053;
pub const DEFAULT_VISION_END_TOKEN_ID: u32 = 248_054;
pub const DEFAULT_IMAGE_TOKEN_ID: u32 = 248_056;
pub const DEFAULT_VIDEO_TOKEN_ID: u32 = 248_057;
pub const VISION_START_TOKEN: &str = "<|vision_start|>";
pub const VISION_END_TOKEN: &str = "<|vision_end|>";
pub const IMAGE_PAD_TOKEN: &str = "<|image_pad|>";
pub const VISION_MEDIA_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

const SUPPORTED_VISION_ACT: &str = "gelu_pytorch_tanh";
const VISION_LAYER_NORM_EPS: f32 = 1e-6;
const VISION_ROPE_THETA: f64 = 10_000.0;
const VISION_IMAGE_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
const VISION_IMAGE_STD: [f32; 3] = [0.5, 0.5, 0.5];
const MIN_MERGED_TOKENS: usize = 64;
const MAX_MERGED_TOKENS: usize = 1280;

/// Special token ids used by the multimodal chat/renderer contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4VisionSpecialTokens {
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    pub image_token_id: u32,
    pub video_token_id: u32,
}

impl Default for Qwen4VisionSpecialTokens {
    fn default() -> Self {
        Self {
            vision_start_token_id: DEFAULT_VISION_START_TOKEN_ID,
            vision_end_token_id: DEFAULT_VISION_END_TOKEN_ID,
            image_token_id: DEFAULT_IMAGE_TOKEN_ID,
            video_token_id: DEFAULT_VIDEO_TOKEN_ID,
        }
    }
}

impl Qwen4VisionSpecialTokens {
    /// Reads root-level vision special token ids (missing entries use the
    /// documented Qwen-VL defaults).
    pub fn from_config_value(root: &Value) -> Result<Self, ModelError> {
        let mut tokens = Self::default();
        let Some(object) = root.as_object() else {
            return Ok(tokens);
        };
        tokens.vision_start_token_id =
            optional_token_id(object.get("vision_start_token_id"), "vision_start_token_id")?
                .unwrap_or(tokens.vision_start_token_id);
        tokens.vision_end_token_id =
            optional_token_id(object.get("vision_end_token_id"), "vision_end_token_id")?
                .unwrap_or(tokens.vision_end_token_id);
        tokens.image_token_id = optional_token_id(object.get("image_token_id"), "image_token_id")?
            .unwrap_or(tokens.image_token_id);
        tokens.video_token_id = optional_token_id(object.get("video_token_id"), "video_token_id")?
            .unwrap_or(tokens.video_token_id);
        Ok(tokens)
    }
}

fn optional_token_id(value: Option<&Value>, name: &str) -> Result<Option<u32>, ModelError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let raw = value
        .as_i64()
        .ok_or_else(|| ModelError::Config(format!("{name} must be an integer token id")))?;
    u32::try_from(raw)
        .map(Some)
        .map_err(|_| ModelError::Config(format!("{name} {raw} is outside the u32 token range")))
}

/// Validated Qwen-VL vision tower configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub num_position_embeddings: usize,
    pub position_side: usize,
    pub out_hidden_size: usize,
    pub in_channels: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub layer_norm_eps: f32,
    pub rope_theta: f64,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub merge_grouped_patches: bool,
    pub dst_channel_first_patches: bool,
    pub gelu_tanh: bool,
}

const RECOGNIZED_VISION_KEYS: &[&str] = &[
    "depth",
    "hidden_size",
    "intermediate_size",
    "num_heads",
    "patch_size",
    "temporal_patch_size",
    "spatial_merge_size",
    "merge_size",
    "num_position_embeddings",
    "out_hidden_size",
    "hidden_act",
    "in_channels",
    "deepstack_visual_indexes",
];

impl Qwen4VisionConfig {
    /// Parses the top-level `vision_config` object. Returns `Ok(None)` when
    /// absent, null, or containing none of the recognized vision fields (so
    /// unrelated metadata objects on text-only configs are ignored).
    pub fn parse(root: &Value) -> Result<Option<Self>, ModelError> {
        let Some(value) = root.get("vision_config") else {
            return Ok(None);
        };
        if value.is_null() {
            return Ok(None);
        }
        let object = value.as_object().ok_or_else(|| {
            ModelError::Config("vision_config must be an object or null".to_string())
        })?;
        if !RECOGNIZED_VISION_KEYS
            .iter()
            .any(|key| object.contains_key(*key))
        {
            return Ok(None);
        }
        let depth = required_positive_usize(object, "depth", "vision_config.depth")?;
        let hidden_size =
            required_positive_usize(object, "hidden_size", "vision_config.hidden_size")?;
        let intermediate_size = required_positive_usize(
            object,
            "intermediate_size",
            "vision_config.intermediate_size",
        )?;
        let num_heads = required_positive_usize(object, "num_heads", "vision_config.num_heads")?;
        let patch_size = required_positive_usize(object, "patch_size", "vision_config.patch_size")?;
        let temporal_patch_size = required_positive_usize(
            object,
            "temporal_patch_size",
            "vision_config.temporal_patch_size",
        )?;
        let merge_size = if object.contains_key("spatial_merge_size") {
            required_positive_usize(
                object,
                "spatial_merge_size",
                "vision_config.spatial_merge_size",
            )?
        } else {
            required_positive_usize(object, "merge_size", "vision_config.merge_size")?
        };
        let num_position_embeddings = required_positive_usize(
            object,
            "num_position_embeddings",
            "vision_config.num_position_embeddings",
        )?;
        let out_hidden_size =
            required_positive_usize(object, "out_hidden_size", "vision_config.out_hidden_size")?;
        let in_channels = match object.get("in_channels") {
            None | Some(Value::Null) => 3usize,
            Some(value) => positive_usize_value(value).ok_or_else(|| {
                ModelError::Config("vision_config.in_channels must be positive".to_string())
            })?,
        };
        if in_channels != 3 {
            return Err(ModelError::Unsupported(format!(
                "vision config in_channels={in_channels} is not supported; expected 3"
            )));
        }
        let hidden_act = match object.get("hidden_act") {
            None | Some(Value::Null) => SUPPORTED_VISION_ACT.to_string(),
            Some(value) => value
                .as_str()
                .ok_or_else(|| {
                    ModelError::Config("vision_config.hidden_act must be a string".to_string())
                })?
                .to_string(),
        };
        if hidden_act != SUPPORTED_VISION_ACT {
            return Err(ModelError::Unsupported(format!(
                "unsupported vision hidden_act '{hidden_act}'; expected '{SUPPORTED_VISION_ACT}'"
            )));
        }
        match object.get("deepstack_visual_indexes") {
            None | Some(Value::Null) => {}
            Some(Value::Array(items)) if items.is_empty() => {}
            Some(Value::Array(items)) => {
                return Err(ModelError::Unsupported(format!(
                    "vision deepstack_visual_indexes must be empty; got {} index(es)",
                    items.len()
                )));
            }
            Some(_) => {
                return Err(ModelError::Config(
                    "vision_config.deepstack_visual_indexes must be an array".to_string(),
                ));
            }
        }

        if !hidden_size.is_multiple_of(num_heads) {
            return Err(ModelError::Config(format!(
                "vision hidden_size {hidden_size} must be divisible by num_heads {num_heads}"
            )));
        }
        let head_dim = hidden_size / num_heads;
        if head_dim < 4 || !head_dim.is_multiple_of(4) {
            return Err(ModelError::Config(format!(
                "vision head_dim {head_dim} must be >= 4 and divisible by 4"
            )));
        }
        let position_side = exact_sqrt(num_position_embeddings).ok_or_else(|| {
            ModelError::Config(format!(
                "vision num_position_embeddings {num_position_embeddings} is not a perfect square"
            ))
        })?;
        let factor = patch_size.checked_mul(merge_size).ok_or_else(|| {
            ModelError::Config("vision patch_size * merge_size overflows".to_string())
        })?;
        let cell_area = factor
            .checked_mul(factor)
            .ok_or_else(|| ModelError::Config("vision patch cell area overflows".to_string()))?;
        let min_pixels = MIN_MERGED_TOKENS
            .checked_mul(cell_area)
            .ok_or_else(|| ModelError::Config("vision min_pixels overflows".to_string()))?;
        let max_pixels = MAX_MERGED_TOKENS
            .checked_mul(cell_area)
            .ok_or_else(|| ModelError::Config("vision max_pixels overflows".to_string()))?;
        Ok(Some(Self {
            depth,
            hidden_size,
            intermediate_size,
            num_heads,
            head_dim,
            patch_size,
            temporal_patch_size,
            merge_size,
            num_position_embeddings,
            position_side,
            out_hidden_size,
            in_channels,
            min_pixels,
            max_pixels,
            layer_norm_eps: VISION_LAYER_NORM_EPS,
            rope_theta: VISION_ROPE_THETA,
            image_mean: VISION_IMAGE_MEAN,
            image_std: VISION_IMAGE_STD,
            merge_grouped_patches: true,
            dst_channel_first_patches: true,
            gelu_tanh: true,
        }))
    }

    pub fn validate_text_hidden(&self, text_hidden: usize) -> Result<(), ModelError> {
        if self.out_hidden_size != text_hidden {
            return Err(ModelError::Config(format!(
                "vision out_hidden_size {} must equal text hidden_size {text_hidden}",
                self.out_hidden_size
            )));
        }
        Ok(())
    }

    pub fn patch_dim(&self) -> usize {
        self.in_channels
            .saturating_mul(self.temporal_patch_size)
            .saturating_mul(self.patch_size)
            .saturating_mul(self.patch_size)
    }

    pub fn merged_dim(&self) -> usize {
        self.hidden_size
            .saturating_mul(self.merge_size)
            .saturating_mul(self.merge_size)
    }

    pub fn preprocess_config(&self) -> kestrel_vision::PreprocessConfig {
        kestrel_vision::PreprocessConfig {
            patch_size: self.patch_size,
            temporal_patch_size: self.temporal_patch_size,
            merge_size: self.merge_size,
            min_pixels: self.min_pixels,
            max_pixels: self.max_pixels,
            head_dim: self.head_dim,
            rope_theta: self.rope_theta,
            merge_grouped: self.merge_grouped_patches,
        }
    }

    /// Plans the smart-resized patch grid for an input image.
    pub fn plan_grid(
        &self,
        width: u32,
        height: u32,
    ) -> Result<kestrel_vision::ResizedGrid, ModelError> {
        let width = usize::try_from(width)
            .map_err(|_| ModelError::InvalidInput("image width exceeds usize".to_string()))?;
        let height = usize::try_from(height)
            .map_err(|_| ModelError::InvalidInput("image height exceeds usize".to_string()))?;
        if width == 0 || height == 0 {
            return Err(ModelError::InvalidInput(
                "image width and height must be positive".to_string(),
            ));
        }
        kestrel_vision::smart_resize_grid(
            height,
            width,
            self.patch_size,
            self.merge_size,
            self.min_pixels,
            self.max_pixels,
        )
        .map_err(|error| ModelError::InvalidInput(format!("vision grid plan failed: {error}")))
    }
}

fn required_positive_usize(
    object: &serde_json::Map<String, Value>,
    key: &str,
    name: &str,
) -> Result<usize, ModelError> {
    let value = object
        .get(key)
        .ok_or_else(|| ModelError::Config(format!("{name} is required")))?;
    positive_usize_value(value)
        .ok_or_else(|| ModelError::Config(format!("{name} must be a positive integer")))
}

fn positive_usize_value(value: &Value) -> Option<usize> {
    if let Some(raw) = value.as_u64() {
        return usize::try_from(raw).ok().filter(|&raw| raw > 0);
    }
    let raw = value.as_f64()?;
    if raw.is_finite() && raw >= 1.0 && raw.fract() == 0.0 && raw <= usize::MAX as f64 {
        Some(raw as usize)
    } else {
        None
    }
}

fn exact_sqrt(value: usize) -> Option<usize> {
    let side = (value as f64).sqrt().round() as usize;
    (side.checked_mul(side) == Some(value)).then_some(side)
}
