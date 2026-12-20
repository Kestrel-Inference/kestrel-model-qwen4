// SPDX-License-Identifier: Apache-2.0

//! Mixed expert CPU fallback kernel shared across canonical/native/NVFP4 pairs.

use rayon::prelude::*;

use super::super::store::ExpertMatrixRef;
use super::{MIXED_EXPERT_ROW_CHUNK, ModelError, backend_msg, row_dot};

pub(super) fn run_mixed_expert_kernel(
    parallel: bool,
    x: &[f32],
    out: &mut [f32],
    prob: f32,
    gate_up: ExpertMatrixRef<'_>,
    down: ExpertMatrixRef<'_>,
    scratch: &mut [f32],
) -> Result<(), ModelError> {
    let intermediate = down.cols();
    if scratch.len() < intermediate {
        return Err(backend_msg(format!(
            "mixed expert scratch length {} is smaller than intermediate {intermediate}",
            scratch.len()
        )));
    }
    if prob == 0.0 {
        return Ok(());
    }
    let mid = &mut scratch[..intermediate];
    if parallel {
        mid.par_chunks_mut(MIXED_EXPERT_ROW_CHUNK)
            .enumerate()
            .try_for_each(|(chunk_index, chunk)| -> Result<(), ModelError> {
                let base = chunk_index * MIXED_EXPERT_ROW_CHUNK;
                for (offset, slot) in chunk.iter_mut().enumerate() {
                    let d = base + offset;
                    let gate = row_dot(gate_up, d, x)?;
                    let up = row_dot(gate_up, intermediate + d, x)?;
                    *slot = kestrel_quant::silu_f32(gate) * up;
                }
                Ok(())
            })?;
        let mid_ref: &[f32] = mid;
        out.par_chunks_mut(MIXED_EXPERT_ROW_CHUNK)
            .enumerate()
            .try_for_each(|(chunk_index, chunk)| -> Result<(), ModelError> {
                let base = chunk_index * MIXED_EXPERT_ROW_CHUNK;
                for (offset, out_value) in chunk.iter_mut().enumerate() {
                    let h = base + offset;
                    let acc = row_dot(down, h, mid_ref)?;
                    *out_value += prob * acc;
                }
                Ok(())
            })
    } else {
        for (d, slot) in mid.iter_mut().enumerate() {
            let gate = row_dot(gate_up, d, x)?;
            let up = row_dot(gate_up, intermediate + d, x)?;
            *slot = kestrel_quant::silu_f32(gate) * up;
        }
        let mid_ref: &[f32] = mid;
        for (h, out_value) in out.iter_mut().enumerate() {
            let acc = row_dot(down, h, mid_ref)?;
            *out_value += prob * acc;
        }
        Ok(())
    }
}
