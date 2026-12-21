// SPDX-License-Identifier: Apache-2.0

//! 3D M-RoPE helpers: per-token custom cos/sin cache construction from 3D
//! coordinates using the interleaved or contiguous axis-section layout.

use crate::ModelError;

/// Returns which axis (0=T, 1=H, 2=W) supplies the rotary frequency index `i`.
///
/// Interleaved layout assigns H to `i % 3 == 1 && i < 3 * sec_h` and W to
/// `i % 3 == 2 && i < 3 * sec_w`; all remaining indices use T. Non-interleaved
/// layout uses contiguous ranges `[0, sec_t)`, `[sec_t, sec_t + sec_h)`, and
/// `[sec_t + sec_h, half)`.
pub fn mrope_axis_for(index: usize, section: [i32; 3], interleaved: bool) -> usize {
    let sec_t = section[0].max(0) as usize;
    let sec_h = section[1].max(0) as usize;
    let sec_w = section[2].max(0) as usize;
    if interleaved {
        if index % 3 == 1 && index < 3 * sec_h {
            1
        } else if index % 3 == 2 && index < 3 * sec_w {
            2
        } else {
            0
        }
    } else if index < sec_t {
        0
    } else if index < sec_t + sec_h {
        1
    } else if index < sec_t + sec_h + sec_w {
        2
    } else {
        0
    }
}

/// Validates M-RoPE sections sum to `rotary_dim / 2` and are non-negative.
pub fn validate_mrope_section(rotary_dim: usize, section: [i32; 3]) -> Result<(), ModelError> {
    if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
        return Err(ModelError::Config(format!(
            "rotary_dim {rotary_dim} must be a positive even integer"
        )));
    }
    if section.iter().any(|&value| value < 0) {
        return Err(ModelError::Config(format!(
            "mrope_section {section:?} must be non-negative"
        )));
    }
    let sum = section
        .iter()
        .try_fold(0i32, |total, &value| total.checked_add(value))
        .ok_or_else(|| ModelError::Config("mrope_section sum overflows i32".to_string()))?;
    if sum as usize != rotary_dim / 2 {
        return Err(ModelError::Config(format!(
            "mrope_section {section:?} sum {sum} must equal rotary_dim/2 {}",
            rotary_dim / 2
        )));
    }
    Ok(())
}

/// Builds a `[tokens, rotary_dim]` F32 rotary cache in the layout expected by
/// the generic `rope` op: columns `[0, half)` are cos, `[half, rotary_dim)`
/// are sin, with NeoX pair order.
///
/// For each packed token coordinate `[t, h, w]` and each rotary pair index
/// `i`, the selected axis coordinate is clamped to `>= 0` and evaluated with
/// the same FP64 frequency formula as the global 1D rotary cache.
pub fn build_mrope_cache_values(
    coords: &[[i32; 3]],
    rotary_dim: usize,
    rope_theta: f64,
    section: [i32; 3],
    interleaved: bool,
) -> Result<Vec<f32>, ModelError> {
    validate_mrope_section(rotary_dim, section)?;
    super::helpers::build_rotary_rows(coords.len(), rotary_dim, rope_theta, |token, index| {
        let axis = mrope_axis_for(index, section, interleaved);
        f64::from(coords[token][axis].max(0))
    })
}

#[cfg(test)]
#[path = "mrope_tests.rs"]
mod tests;
