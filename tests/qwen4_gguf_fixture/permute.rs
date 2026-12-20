// SPDX-License-Identifier: Apache-2.0

//! Linear-attention V-head permutation helpers for the GGUF fixture builder.

/// HF grouped V-head order -> GGUF tiled V-head order permutation: element `i`
/// in HF order moves to index `perm[i]` in GGUF order.
pub(super) fn v_head_permutation(
    num_k_heads: usize,
    num_v_heads: usize,
    head_dim: usize,
) -> Result<Vec<usize>, String> {
    if num_k_heads == 0
        || head_dim == 0
        || num_v_heads == 0
        || !num_v_heads.is_multiple_of(num_k_heads)
    {
        return Err(format!(
            "invalid linear attention head geometry k={num_k_heads} v={num_v_heads} dim={head_dim}"
        ));
    }
    let v_per_k = num_v_heads / num_k_heads;
    let total = num_v_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "V-head permutation size overflows".to_string())?;
    let mut perm = Vec::with_capacity(total);
    for hf in 0..total {
        let k = hf / (v_per_k * head_dim);
        let rem = hf % (v_per_k * head_dim);
        let vp = rem / head_dim;
        let d = rem % head_dim;
        perm.push((vp * num_k_heads + k) * head_dim + d);
    }
    Ok(perm)
}

pub(super) fn tile_rows(values: &mut [f32], cols: usize, row_offset: usize, perm: &[usize]) {
    let segment = perm.len() * cols;
    let start = row_offset * cols;
    let source = values[start..start + segment].to_vec();
    for (index, &destination) in perm.iter().enumerate() {
        let dst = start + destination * cols;
        let src = index * cols;
        values[dst..dst + cols].copy_from_slice(&source[src..src + cols]);
    }
}

pub(super) fn tile_columns(values: &mut [f32], rows: usize, cols: usize, perm: &[usize]) {
    let source = values.to_vec();
    for row in 0..rows {
        let base = row * cols;
        for (index, &destination) in perm.iter().enumerate() {
            values[base + destination] = source[base + index];
        }
    }
}
