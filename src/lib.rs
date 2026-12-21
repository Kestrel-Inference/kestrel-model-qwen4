// SPDX-License-Identifier: Apache-2.0

//! Qwen4-MoE model package.
//!
//! Contains the host-side Qwen4 model implementation ([`qwen4`]), the Qwen4
//! engine loop ([`engine`]), and the Model Package ABI v1.0 adapter
//! (`abi`), exposed as both an rlib (for tests and direct use) and a cdylib
//! loadable by the pure-Rust host loader.

#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(feature = "plugin-abi")]
mod abi;
pub mod engine;
pub mod protocol;
pub mod qwen4;

pub use engine::{
    Qwen4Engine, Qwen4EngineConfig, Qwen4RuntimeOptions, default_dflash2_sidecar_dir,
};
pub use kestrel_models::ModelError;
pub use qwen4::{
    DraftBlockProposal, DraftConfig, DraftDenseQuant, DraftLoadOptions, DraftRuntime, DraftTaps,
    ExpertLayout, ExpertOffloadStats, KvTierStats, LayerTensorLayout, ModelTensorLayout,
    NgramConfig, NgramHeadLayout, PleTensorLayout, Qwen4ForwardInput, Qwen4ForwardOutput,
    Qwen4KvQuant, Qwen4KvTierConfig, Qwen4LastLogits, Qwen4LayerKind, Qwen4LoadConfig,
    Qwen4LoadOptions, Qwen4Model, Qwen4OffloadConfig, Qwen4OutputGateType, Qwen4TextConfig,
    Qwen4WeightBreakdown, Qwen4WeightQuant, TapCapture, TensorSpec, draft_tap_layers, splitmix64,
};

pub(crate) use kestrel_models::{device, error, validate};
