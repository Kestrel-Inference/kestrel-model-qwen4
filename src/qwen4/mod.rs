// SPDX-License-Identifier: Apache-2.0
//! Qwen4 model configuration, placement, weight loading and execution.

mod draft;

mod config;
mod config_raw;
mod forward;
mod forward_ops;
mod forward_ple;
mod forward_support;
mod gguf_load;
mod gguf_ple;
mod gguf_tensor;
mod helpers;
mod indexer;
mod kv_tier;
mod load;
mod model;
mod mrope;
mod ngram;
mod offload;
mod options;
mod packed_quant;
mod planning;
mod ple_table;
mod quant_source;
mod rollback;
mod state;
mod state_copy;
mod taps;
mod vision;
mod weight_prep;
mod weights;
mod workspace;

pub use config::{
    Qwen4LayerKind, Qwen4OutputGateType, Qwen4TextConfig, SUPPORTED_QWEN4_ARCHITECTURES,
};
pub(crate) use draft::draft_error;
pub use draft::{DraftPlan, draft_tap_layers};
pub use kestrel_dflash2::{
    DraftBlockProposal, DraftConfig, DraftDenseQuant, DraftLoadOptions, DraftRuntime, DraftTaps,
};
pub use kestrel_models::ModelError;
pub use kv_tier::{KvTierStats, Qwen4KvQuant, Qwen4KvTierConfig};
pub(crate) use kv_tier::{backing_pages, tier_workspace_bytes};
pub use model::{
    Qwen4ForwardExtras, Qwen4ForwardInput, Qwen4ForwardOutput, Qwen4LastLogits, Qwen4LoadConfig,
    Qwen4MediaScatter, Qwen4Model, Qwen4MropeInput,
};
pub use mrope::{build_mrope_cache_values, mrope_axis_for, validate_mrope_section};
pub use ngram::{
    NgramConfig, NgramHeadLayout, build_layer_multipliers, compute_head_layout,
    find_nth_prime_after, is_prime, shift_right_ignore_eos, splitmix64,
};
pub(crate) use offload::backing_sizes;
pub(crate) use offload::has_nvfp4_routed_experts;
pub use offload::{ExpertOffloadStats, Qwen4OffloadConfig};
pub use options::{Qwen4LoadOptions, Qwen4WeightQuant};
pub use planning::{
    Qwen4DeviceEstimate, Qwen4WeightBreakdown, estimate_qwen4_state_bytes,
    estimate_qwen4_state_slot_bytes, estimate_qwen4_weight_breakdown, estimate_qwen4_weight_bytes,
    estimate_residency, full_attention_layer_count,
};
pub use taps::TapCapture;
pub use vision::{
    DEFAULT_IMAGE_TOKEN_ID, DEFAULT_VIDEO_TOKEN_ID, DEFAULT_VISION_END_TOKEN_ID,
    DEFAULT_VISION_START_TOKEN_ID, IMAGE_PAD_TOKEN, MAX_VIT_SUBBATCH_MERGED_TOKENS,
    Qwen4VisionConfig, Qwen4VisionSpecialTokens, VISION_END_TOKEN, VISION_MEDIA_PLACEHOLDER,
    VISION_START_TOKEN, VisionEncodeOutput, VisionLayerNormWeights, VisionLayerWeights,
    VisionLinear, VisionPosEmbed, VisionRuntime, VisionTowerWeights, checkpoint_has_vision_weights,
    detect_vision_prefix, interpolate_pos_embed_f32, load_vision_weights,
};
pub use weights::{
    ExpertLayout, LayerTensorLayout, ModelTensorLayout, PleTensorLayout, TensorSpec,
    default_expert_layout, effective_gamma, expected_core_tensors, expected_layout,
    expected_layout_default, expected_tensors, expected_tensors_with, merge_gate_up_names,
    ple_tensor_layout, q_proj_row_indices,
};
