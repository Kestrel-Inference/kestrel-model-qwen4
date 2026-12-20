// SPDX-License-Identifier: Apache-2.0

mod backing;
mod config;
pub(crate) use backing::BackingBudget;
mod decode_graph;
#[allow(
    clippy::module_inception,
    reason = "The public module groups a private implementation and its adapters"
)]
mod engine;
mod generate;
mod load_plan;
mod media;
mod placement;
mod prefill;
mod prefix;
mod prefix_prefill;
mod prefix_spec;
mod prefix_state;
mod speculative;

pub use config::{Qwen4EngineConfig, Qwen4RuntimeOptions, default_dflash2_sidecar_dir};
pub use engine::Qwen4Engine;
