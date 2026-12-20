// SPDX-License-Identifier: Apache-2.0

//! Optional hidden-state tap capture for Qwen4 speculative drafting.
//!
//! Taps capture the post-hyper-connection-mix attention input (`ws.mixed`)
//! produced by each selected decoder layer's `run_hc_pre`, tightly packed as
//! `[num_taps, tokens, hidden]` in the model compute dtype. Storage is
//! allocated in the forward workspace only when capture is enabled.

use std::collections::BTreeSet;

use kestrel_backend::{Buffer, Context, Stream};

use crate::ModelError;
use crate::device;
use crate::error::backend_error;

/// Validated set of 0-based decoder layer indices whose attention input
/// (`ws.mixed` after `run_hc_pre`) should be captured, in tap slot order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TapCapture {
    pub layers: Vec<usize>,
}

impl TapCapture {
    /// Validates that capture covers at least one layer, every layer index is
    /// within `num_hidden_layers`, and no layer is repeated.
    pub fn validate(&self, num_hidden_layers: usize) -> Result<(), ModelError> {
        if self.layers.is_empty() {
            return Err(ModelError::Config(
                "tap capture requires at least one layer".to_string(),
            ));
        }
        let mut seen = BTreeSet::new();
        for &layer in &self.layers {
            if layer >= num_hidden_layers {
                return Err(ModelError::Config(format!(
                    "tap layer {layer} is outside num_hidden_layers {num_hidden_layers}"
                )));
            }
            if !seen.insert(layer) {
                return Err(ModelError::Config(format!(
                    "tap layer {layer} is duplicated"
                )));
            }
        }
        Ok(())
    }

    pub fn layers(&self) -> &[usize] {
        &self.layers
    }

    pub fn num_taps(&self) -> usize {
        self.layers.len()
    }
}

/// Borrowed view of the tap buffer populated by the most recent forward pass.
///
/// The valid prefix is `[num_taps, rows, hidden]` contiguous in `dtype`, with
/// tap slot `i` corresponding to `layers[i]`. The underlying workspace buffer
/// may be larger (sized for the workspace token capacity) and is overwritten
/// by the next forward pass.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4Taps<'a> {
    pub buffer: &'a Buffer,
    pub dtype: u32,
    pub num_taps: usize,
    pub rows: usize,
    pub hidden: usize,
    pub layers: &'a [usize],
}

pub(super) struct TapWorkspace {
    pub(super) layers: Vec<usize>,
    pub(super) buffer: Buffer,
    pub(super) token_capacity: usize,
    pub(super) rows: usize,
}

impl TapWorkspace {
    pub(super) fn slot_for_layer(&self, layer_idx: usize) -> Option<usize> {
        self.layers.iter().position(|&layer| layer == layer_idx)
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn capture_layer_tap(
    ctx: &Context,
    stream: &Stream,
    elem_size: u64,
    hidden: u64,
    token_count: u64,
    layer_idx: usize,
    mixed: &Buffer,
    taps: &TapWorkspace,
) -> Result<(), ModelError> {
    let Some(slot) = taps.slot_for_layer(layer_idx) else {
        return Ok(());
    };
    let row_bytes = device::checked_mul(hidden, elem_size, "tap row bytes")?;
    let slot_bytes = device::checked_mul(token_count, row_bytes, "tap slot bytes")?;
    if slot_bytes == 0 {
        return Ok(());
    }
    let num_taps = device::to_u64(taps.layers.len(), "num_taps")?;
    let slot_u64 = device::to_u64(slot, "tap slot")?;
    let required = device::checked_mul(num_taps, slot_bytes, "tap buffer bytes")?;
    if required > taps.buffer.len() {
        return Err(ModelError::Backend(format!(
            "tap buffer {} bytes is smaller than required {required}",
            taps.buffer.len()
        )));
    }
    let dst_offset = device::checked_mul(slot_u64, slot_bytes, "tap offset")?;
    ctx.copy_d2d(stream, &taps.buffer, dst_offset, mixed, 0, slot_bytes)
        .map_err(backend_error)
}

#[cfg(test)]
mod tests {
    use super::TapCapture;
    use crate::ModelError;

    #[test]
    fn tap_capture_validation_accepts_ordered_subset_and_rejects_bad_layers() {
        let capture = TapCapture {
            layers: vec![1, 5, 11],
        };
        assert!(capture.validate(12).is_ok());
        assert_eq!(capture.num_taps(), 3);
        assert_eq!(capture.layers(), &[1, 5, 11]);

        let empty = TapCapture { layers: Vec::new() };
        assert!(matches!(empty.validate(12), Err(ModelError::Config(_))));

        let out_of_range = TapCapture { layers: vec![12] };
        assert!(matches!(
            out_of_range.validate(12),
            Err(ModelError::Config(_))
        ));

        let duplicate = TapCapture {
            layers: vec![1, 5, 1],
        };
        assert!(matches!(duplicate.validate(12), Err(ModelError::Config(_))));
    }
}
