// SPDX-License-Identifier: Apache-2.0
//! Pure-host Rust foundations for the Qwen4-MoE text model.
//!
//! This module intentionally has no backend/device dependencies. It provides:
//! - [`Qwen4TextConfig`]: normalized config parsing for both the flat
//!   `qwen4_moe_text` (mini checkpoint) and nested `qwen4_moe`
//!   (`Qwen4MoeForConditionalGeneration`, official checkpoint) layouts;
//! - [`NgramConfig`]: exact deterministic n-gram hashing used by the
//!   Per-Layer Embedding (PLE) table;
//! - [`weights`]: expected tensor names/shapes plus small row/name helpers
//!   used by a future host weight mapper.
//!
//! Formulas are verified against `transformers` 5.27.1
//! `modeling_qwen4_moe.py` with oracle vectors stored in the tests.

mod config;
mod config_raw;
mod dflash2;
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
pub use dflash2::{DFlash2Draft, DFlash2LoadOptions};
pub use kestrel_dflash2::DraftBlockProposal;
pub use kestrel_dflash2::DraftConfig as DFlash2Config;
pub use kestrel_models::ModelError;
pub use kv_tier::{KvTierStats, Qwen4KvQuant, Qwen4KvTierConfig};
pub(crate) use kv_tier::{backing_pages, tier_workspace_bytes};
pub use model::{
    Qwen4ForwardExtras, Qwen4ForwardInput, Qwen4ForwardOutput, Qwen4LastLogits, Qwen4MediaScatter,
    Qwen4Model, Qwen4MropeInput,
};
pub use mrope::{
    build_mrope_3d_positions, build_mrope_cache_values, mrope_axis_for, validate_mrope_section,
};
pub use ngram::{
    NgramConfig, NgramHeadLayout, build_layer_multipliers, compute_head_layout,
    find_nth_prime_after, is_prime, shift_right_ignore_eos, splitmix64,
};
pub(crate) use offload::backing_sizes;
pub(crate) use offload::has_nvfp4_routed_experts;
pub use offload::{ExpertOffloadStats, Qwen4OffloadConfig};
pub use options::{Qwen4LoadOptions, Qwen4WeightQuant};
pub(crate) use planning::estimate_residency;
pub use planning::{
    Qwen4DeviceEstimate, Qwen4WeightBreakdown, estimate_dflash2_state_bytes,
    estimate_dflash2_state_slot_bytes, estimate_dflash2_weight_bytes,
    estimate_dflash2_weight_bytes_with_options, estimate_qwen4_device_breakdown,
    estimate_qwen4_device_bytes, estimate_qwen4_state_bytes, estimate_qwen4_state_slot_bytes,
    estimate_qwen4_weight_breakdown, estimate_qwen4_weight_bytes, full_attention_layer_count,
};
pub use taps::{Qwen4Taps, TapCapture};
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
