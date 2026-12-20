// SPDX-License-Identifier: Apache-2.0

//! Qwen-VL vision tower configuration, weight loading, positional embedding
//! interpolation and forward execution.

mod config;
mod pos_embed;
mod scratch;
mod tower;
mod weights;

pub use config::{
    DEFAULT_IMAGE_TOKEN_ID, DEFAULT_VIDEO_TOKEN_ID, DEFAULT_VISION_END_TOKEN_ID,
    DEFAULT_VISION_START_TOKEN_ID, IMAGE_PAD_TOKEN, Qwen4VisionConfig, Qwen4VisionSpecialTokens,
    VISION_END_TOKEN, VISION_MEDIA_PLACEHOLDER, VISION_START_TOKEN,
};
pub use pos_embed::{VisionPosEmbed, interpolate_pos_embed_f32};
pub use tower::{MAX_VIT_SUBBATCH_MERGED_TOKENS, VisionEncodeOutput, VisionRuntime};
pub use weights::{
    VisionLayerNormWeights, VisionLayerWeights, VisionLinear, VisionTowerWeights,
    checkpoint_has_vision_weights, detect_vision_prefix, load_vision_weights,
};
