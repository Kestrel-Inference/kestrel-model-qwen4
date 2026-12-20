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
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(ModelError::Config(
            "rope_theta must be finite and positive".to_string(),
        ));
    }
    let half = rotary_dim / 2;
    let total = coords
        .len()
        .checked_mul(rotary_dim)
        .ok_or_else(|| ModelError::Backend("M-RoPE cache size overflows".to_string()))?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(total)
        .map_err(|_| ModelError::Backend("failed to allocate M-RoPE cache".to_string()))?;
    values.resize(total, 0.0_f32);
    let mut inv_freq = Vec::new();
    inv_freq
        .try_reserve_exact(half)
        .map_err(|_| ModelError::Backend("failed to allocate M-RoPE frequencies".to_string()))?;
    for index in 0..half {
        let exponent = -2.0 * index as f64 / rotary_dim as f64;
        inv_freq.push(rope_theta.powf(exponent));
    }
    for (token, coord) in coords.iter().enumerate() {
        let start = token * rotary_dim;
        let row = &mut values[start..start + rotary_dim];
        for (index, &frequency) in inv_freq.iter().enumerate() {
            let axis = mrope_axis_for(index, section, interleaved);
            let position = coord[axis].max(0) as f64;
            let angle = position * frequency;
            row[index] = angle.cos() as f32;
            row[half + index] = angle.sin() as f32;
        }
    }
    Ok(values)
}

/// Builds 3D M-RoPE positions for a prompt with media spans using the exact
/// upstream Kestrel algorithm: text tokens get `[p, p, p]`, each media span at
/// `token_offset` with post-merge grid `[gt, gh, gw]` consumes `gt*gh*gw`
/// tokens receiving `[base+t, base+h, base+w]`, and the next text position
/// advances by `max(gt, gh, gw)`. Returns `(positions, delta)`.
pub fn build_mrope_3d_positions(
    total_len: usize,
    media_spans: &[(usize, [i32; 3])],
) -> (Vec<[i32; 3]>, i32) {
    let mut positions = Vec::with_capacity(total_len);
    if total_len == 0 {
        return (positions, 0);
    }
    let mut spans: Vec<(usize, [i32; 3])> = media_spans.to_vec();
    spans.sort_by_key(|&(offset, _)| offset);
    let mut cursor = 0usize;
    let mut next_pos = 0i32;
    for (offset, [gt, gh, gw]) in spans {
        let clamped_off = offset.min(total_len);
        while cursor < clamped_off {
            positions.push([next_pos, next_pos, next_pos]);
            next_pos += 1;
            cursor += 1;
        }
        if cursor >= total_len {
            break;
        }
        let (t_dim, h_dim, w_dim) = (gt.max(0), gh.max(0), gw.max(0));
        let base = next_pos;
        'span: for t in 0..t_dim {
            for h in 0..h_dim {
                for w in 0..w_dim {
                    if cursor >= total_len {
                        break 'span;
                    }
                    positions.push([base + t, base + h, base + w]);
                    cursor += 1;
                }
            }
        }
        next_pos = base + t_dim.max(h_dim).max(w_dim);
    }
    while cursor < total_len {
        positions.push([next_pos, next_pos, next_pos]);
        next_pos += 1;
        cursor += 1;
    }
    let delta = next_pos - total_len as i32;
    (positions, delta)
}

#[cfg(test)]
#[path = "mrope_tests.rs"]
mod tests;
