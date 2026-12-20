// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Qwen4 model package protocol: tokenizer, chat render/template selection,
//! XML tool-call parsing and streaming output events.
//!
//! The protocol is model-specific and lives in the Qwen4 model package; the
//! generic host only sees the versioned Model Package ABI v1.0 callbacks and
//! the shared `kestrel_model_protocol` DTOs.

mod encoder;
mod media;
mod parser;
#[allow(
    clippy::module_inception,
    reason = "The public module groups a private implementation and its adapters"
)]
mod protocol;
mod response;
mod templates;

#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod tests;

pub use protocol::Qwen4Protocol;
pub use templates::{Qwen4Template, uses_qwen4_protocol};
