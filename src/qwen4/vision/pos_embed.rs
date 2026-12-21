// SPDX-License-Identifier: Apache-2.0

//! Learned 2D vision positional embedding table and exact bilinear
//! interpolation matching the upstream `fast_pos_embed_interpolate` layout.

use kestrel_weights::{WeightReader, decode_to_f32};
use num_traits::ToPrimitive;

use crate::ModelError;

/// Decoded F32 positional embedding table `[num_positions, hidden_size]`.
#[derive(Debug, Clone)]
pub struct VisionPosEmbed {
    pub table_f32: Vec<f32>,
    pub num_positions: usize,
    pub position_side: usize,
    pub hidden_size: usize,
}

impl VisionPosEmbed {
    pub fn new(
        values: Vec<f32>,
        num_positions: usize,
        position_side: usize,
        hidden_size: usize,
    ) -> Result<Self, ModelError> {
        if position_side == 0 || position_side * position_side != num_positions {
            return Err(ModelError::Config(format!(
                "pos_embed num_positions {num_positions} is not a square of position_side {position_side}"
            )));
        }
        let expected = num_positions
            .checked_mul(hidden_size)
            .ok_or_else(|| ModelError::Weights("pos_embed element count overflows".to_string()))?;
        if values.len() != expected {
            return Err(ModelError::Weights(format!(
                "pos_embed has {} values, expected {expected}",
                values.len()
            )));
        }
        Ok(Self {
            table_f32: values,
            num_positions,
            position_side,
            hidden_size,
        })
    }

    pub fn from_reader(
        reader: &WeightReader,
        name: &str,
        num_positions: usize,
        position_side: usize,
        hidden_size: usize,
    ) -> Result<Self, ModelError> {
        let expected_shape = [num_positions as u64, hidden_size as u64];
        let shape = reader.shape(name).map_err(|error| {
            ModelError::Weights(format!("missing pos_embed tensor '{name}': {error}"))
        })?;
        if shape != expected_shape {
            return Err(ModelError::Weights(format!(
                "tensor '{name}' has shape {shape:?}, expected {expected_shape:?}"
            )));
        }
        let raw = reader
            .read_raw(name)
            .map_err(|error| ModelError::Weights(format!("failed to read '{name}': {error}")))?;
        let dtype = reader
            .dtype(name)
            .map_err(|error| ModelError::Weights(format!("failed to inspect '{name}': {error}")))?;
        let values = decode_to_f32(&raw, dtype).map_err(|error| {
            ModelError::Weights(format!("failed to decode pos_embed '{name}': {error}"))
        })?;
        Self::new(values, num_positions, position_side, hidden_size)
    }
}

/// Linearly spaced coordinates in `[0, max_val]` with `count` samples.
fn linspace_f32(max_val: usize, count: usize) -> Vec<f32> {
    if count == 0 {
        return Vec::new();
    }
    if count == 1 {
        return vec![0.0f32];
    }
    let scale = (max_val as f32) / ((count - 1) as f32);
    (0..count).map(|index| (index as f32) * scale).collect()
}

/// Interpolates `pos_embed` for packed images whose grids are `grid_hw` in the
/// same image order and merge-grouped patch order as `kestrel_vision` packing.
///
/// Returns `[total_patches, hidden_size]` F32 values.
pub fn interpolate_pos_embed_f32(
    pos_embed: &VisionPosEmbed,
    grid_hw: &[(usize, usize)],
    merge_size: usize,
    merge_grouped: bool,
) -> Result<Vec<f32>, ModelError> {
    if merge_size == 0 || pos_embed.position_side == 0 {
        return Err(ModelError::InvalidInput(
            "invalid vision pos_embed or merge_size".to_string(),
        ));
    }
    let side = pos_embed.position_side;
    let hidden = pos_embed.hidden_size;
    let total_patches = grid_hw.iter().try_fold(0usize, |total, &(gh, gw)| {
        gh.checked_mul(gw)
            .and_then(|count| total.checked_add(count))
            .ok_or_else(|| ModelError::InvalidInput("vision patch count overflows".to_string()))
    })?;
    let capacity = total_patches.checked_mul(hidden).ok_or_else(|| {
        ModelError::InvalidInput("vision pos_embed output size overflows".to_string())
    })?;
    let mut out = Vec::new();
    out.try_reserve_exact(capacity).map_err(|_| {
        ModelError::Backend("failed to allocate vision pos_embed output".to_string())
    })?;

    let index = |value: f32| {
        value.to_usize().map(|n| n.min(side - 1)).ok_or_else(|| {
            ModelError::InvalidInput("invalid vision interpolation coordinate".to_string())
        })
    };
    let emit = |hi: f32, wi: f32, out: &mut Vec<f32>| -> Result<(), ModelError> {
        let hf = index(hi)?;
        let wf = index(wi)?;
        let hc = (hf + 1).min(side - 1);
        let wc = (wf + 1).min(side - 1);
        let dh = hi - (hf as f32);
        let dw = wi - (wf as f32);
        let w11 = dh * dw;
        let w10 = dh - w11;
        let w01 = dw - w11;
        let w00 = 1.0f32 - dh - w01;
        let row = |h: usize, w: usize| &pos_embed.table_f32[(h * side + w) * hidden..][..hidden];
        let r00 = row(hf, wf);
        let r01 = row(hf, wc);
        let r10 = row(hc, wf);
        let r11 = row(hc, wc);
        for k in 0..hidden {
            out.push(w00 * r00[k] + w01 * r01[k] + w10 * r10[k] + w11 * r11[k]);
        }
        Ok(())
    };

    for &(gh, gw) in grid_hw {
        if merge_grouped && (!gh.is_multiple_of(merge_size) || !gw.is_multiple_of(merge_size)) {
            return Err(ModelError::InvalidInput(format!(
                "vision grid {gh}x{gw} is not divisible by merge_size {merge_size}"
            )));
        }
        let h_idxs = linspace_f32(side - 1, gh);
        let w_idxs = linspace_f32(side - 1, gw);
        if merge_grouped {
            for bh in 0..(gh / merge_size) {
                for bw in 0..(gw / merge_size) {
                    for mh in 0..merge_size {
                        for mw in 0..merge_size {
                            let y = bh * merge_size + mh;
                            let x = bw * merge_size + mw;
                            emit(h_idxs[y], w_idxs[x], &mut out)?;
                        }
                    }
                }
            }
        } else {
            for &hi in &h_idxs {
                for &wi in &w_idxs {
                    emit(hi, wi, &mut out)?;
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
#[path = "pos_embed_tests.rs"]
mod tests;
