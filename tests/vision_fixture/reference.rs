// SPDX-License-Identifier: Apache-2.0

//! Naive host FP64 reference for the tiny Qwen-VL vision tower.

use kestrel_model_qwen4::qwen4::Qwen4VisionConfig;
use kestrel_vision::{RgbImage, resize_rgb_bilinear, smart_resize_grid};

use super::generated_tensor;

fn tensor(name: &str, shape: &[u64]) -> Vec<f64> {
    generated_tensor(name, shape)
        .into_iter()
        .map(f64::from)
        .collect()
}

fn linear(
    x: &[f64],
    rows: usize,
    in_w: usize,
    weight: &[f64],
    out_w: usize,
    bias: Option<&[f64]>,
) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * out_w];
    for row in 0..rows {
        for o in 0..out_w {
            let mut value = bias.map_or(0.0, |b| b[o]);
            for k in 0..in_w {
                value += x[row * in_w + k] * weight[o * in_w + k];
            }
            out[row * out_w + o] = value;
        }
    }
    out
}

fn layer_norm(
    x: &[f64],
    rows: usize,
    cols: usize,
    weight: &[f64],
    bias: &[f64],
    eps: f64,
) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * cols];
    for row in 0..rows {
        let start = row * cols;
        let mean = x[start..start + cols].iter().sum::<f64>() / cols as f64;
        let var = x[start..start + cols]
            .iter()
            .map(|&value| {
                let diff = value - mean;
                diff * diff
            })
            .sum::<f64>()
            / cols as f64;
        let inv = 1.0 / (var + eps).sqrt();
        for col in 0..cols {
            out[start + col] = (x[start + col] - mean) * inv * weight[col] + bias[col];
        }
    }
    out
}

fn gelu_tanh(x: &mut [f64]) {
    let constant = (2.0f64 / std::f64::consts::PI).sqrt();
    for value in x {
        let v = *value;
        *value = 0.5 * v * (1.0 + (constant * (v + 0.044715 * v * v * v)).tanh());
    }
}

fn rope_coord_tables(
    coords: &[(usize, usize)],
    head_dim: usize,
    theta: f64,
) -> (Vec<f64>, Vec<f64>) {
    let half_dim = head_dim / 2;
    let quarter_dim = half_dim / 2;
    let inv_freq: Vec<f64> = (0..quarter_dim)
        .map(|j| 1.0 / theta.powf((2 * j) as f64 / half_dim as f64))
        .collect();
    let mut cos = Vec::with_capacity(coords.len() * half_dim);
    let mut sin = Vec::with_capacity(coords.len() * half_dim);
    for &(h_idx, w_idx) in coords {
        for &freq in &inv_freq {
            let (s, c) = ((h_idx as f64) * freq).sin_cos();
            cos.push(c);
            sin.push(s);
        }
        for &freq in &inv_freq {
            let (s, c) = ((w_idx as f64) * freq).sin_cos();
            cos.push(c);
            sin.push(s);
        }
    }
    (cos, sin)
}

fn apply_rope_2d(
    values: &mut [f64],
    coords: &[(usize, usize)],
    heads: usize,
    head_dim: usize,
    cos_table: &[f64],
    sin_table: &[f64],
) {
    let half = head_dim / 2;
    let tokens = coords.len();
    for token in 0..tokens {
        let cos_row = &cos_table[token * half..(token + 1) * half];
        let sin_row = &sin_table[token * half..(token + 1) * half];
        for head in 0..heads {
            let base = (token * heads + head) * head_dim;
            for pair in 0..half {
                let c = cos_row[pair];
                let s = sin_row[pair];
                let x0 = values[base + pair];
                let x1 = values[base + pair + half];
                values[base + pair] = x0 * c - x1 * s;
                values[base + pair + half] = x1 * c + x0 * s;
            }
        }
    }
}

fn split_heads(values: &[f64], tokens: usize, heads: usize, head_dim: usize) -> Vec<f64> {
    values[..tokens * heads * head_dim].to_vec()
}

fn vision_attention(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    tokens: usize,
    heads: usize,
    head_dim: usize,
) -> Vec<f64> {
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0f64; tokens * heads * head_dim];
    for head in 0..heads {
        for query in 0..tokens {
            let q_base = (query * heads + head) * head_dim;
            let mut scores = Vec::with_capacity(tokens);
            let mut max_score = f64::NEG_INFINITY;
            for key in 0..tokens {
                let k_base = (key * heads + head) * head_dim;
                let mut dot = 0.0;
                for d in 0..head_dim {
                    dot += q[q_base + d] * k[k_base + d];
                }
                let score = dot * scale;
                max_score = max_score.max(score);
                scores.push(score);
            }
            let mut denom = 0.0;
            for score in scores.iter_mut() {
                *score = (*score - max_score).exp();
                denom += *score;
            }
            let out_base = (query * heads + head) * head_dim;
            for (key, &normalized) in scores.iter().enumerate() {
                let weight = normalized / denom;
                let v_base = (key * heads + head) * head_dim;
                for d in 0..head_dim {
                    out[out_base + d] += weight * v[v_base + d];
                }
            }
        }
    }
    out
}

fn linspace(max_val: usize, count: usize) -> Vec<f64> {
    if count == 0 {
        return Vec::new();
    }
    if count == 1 {
        return vec![0.0];
    }
    let scale = max_val as f64 / (count - 1) as f64;
    (0..count).map(|index| index as f64 * scale).collect()
}

fn interpolate_pos_embed_f64(
    table: &[f64],
    side: usize,
    hidden: usize,
    coords: &[(usize, usize)],
    gh: usize,
    gw: usize,
) -> Vec<f64> {
    let h_idxs = linspace(side - 1, gh);
    let w_idxs = linspace(side - 1, gw);
    let mut out = Vec::with_capacity(coords.len() * hidden);
    for &(py, px) in coords {
        let hi = h_idxs[py];
        let wi = w_idxs[px];
        let hf = (hi.floor() as usize).min(side - 1);
        let wf = (wi.floor() as usize).min(side - 1);
        let hc = (hf + 1).min(side - 1);
        let wc = (wf + 1).min(side - 1);
        let dh = hi - hf as f64;
        let dw = wi - wf as f64;
        let w11 = dh * dw;
        let w10 = dh - w11;
        let w01 = dw - w11;
        let w00 = 1.0 - dh - w01;
        for k in 0..hidden {
            let r00 = table[(hf * side + wf) * hidden + k];
            let r01 = table[(hf * side + wc) * hidden + k];
            let r10 = table[(hc * side + wf) * hidden + k];
            let r11 = table[(hc * side + wc) * hidden + k];
            out.push(w00 * r00 + w01 * r01 + w10 * r10 + w11 * r11);
        }
    }
    out
}

/// Runs the vision tower naively in FP64 for one image, returning
/// `[merged_tokens, out_hidden_size]` row-major values.
pub fn naive_vision_forward(config: &Qwen4VisionConfig, image: &RgbImage) -> Vec<f64> {
    let grid = smart_resize_grid(
        image.height,
        image.width,
        config.patch_size,
        config.merge_size,
        config.min_pixels,
        config.max_pixels,
    )
    .expect("smart resize");
    let resized = resize_rgb_bilinear(image, grid.height, grid.width).expect("resize");
    let gh = grid.grid_h;
    let gw = grid.grid_w;
    let m = config.merge_size;
    let patch_dim = config.patch_dim();
    let hidden = config.hidden_size;
    let heads = config.num_heads;
    let head_dim = config.head_dim;
    let intermediate = config.intermediate_size;
    let mut coords = Vec::with_capacity(gh * gw);
    for bh in 0..gh / m {
        for bw in 0..gw / m {
            for mh in 0..m {
                for mw in 0..m {
                    coords.push((bh * m + mh, bw * m + mw));
                }
            }
        }
    }
    let patches = coords.len();
    let mut patch_values = Vec::with_capacity(patches * patch_dim);
    for &(py, px) in &coords {
        for channel in 0..3 {
            for _temporal in 0..config.temporal_patch_size {
                for dy in 0..config.patch_size {
                    for dx in 0..config.patch_size {
                        let y = py * config.patch_size + dy;
                        let x = px * config.patch_size + dx;
                        let byte = resized.data[(y * resized.width + x) * 3 + channel];
                        let normalized = (byte as f64 / 255.0 - config.image_mean[channel] as f64)
                            / config.image_std[channel] as f64;
                        patch_values.push(normalized);
                    }
                }
            }
        }
    }
    let patch_weight = tensor(
        "model.visual.patch_embed.proj.weight",
        &[
            hidden as u64,
            3,
            config.temporal_patch_size as u64,
            config.patch_size as u64,
            config.patch_size as u64,
        ],
    );
    let patch_bias = tensor("model.visual.patch_embed.proj.bias", &[hidden as u64]);
    let mut x = linear(
        &patch_values,
        patches,
        patch_dim,
        &patch_weight,
        hidden,
        Some(&patch_bias),
    );
    let pos_table = tensor(
        "model.visual.pos_embed.weight",
        &[config.num_position_embeddings as u64, hidden as u64],
    );
    let pos = interpolate_pos_embed_f64(&pos_table, config.position_side, hidden, &coords, gh, gw);
    for index in 0..x.len() {
        x[index] += pos[index];
    }
    let (cos_table, sin_table) = rope_coord_tables(&coords, head_dim, config.rope_theta);

    for layer in 0..config.depth {
        let base = format!("model.visual.blocks.{layer}");
        let norm1_w = tensor(&format!("{base}.norm1.weight"), &[hidden as u64]);
        let norm1_b = tensor(&format!("{base}.norm1.bias"), &[hidden as u64]);
        let normed = layer_norm(
            &x,
            patches,
            hidden,
            &norm1_w,
            &norm1_b,
            config.layer_norm_eps as f64,
        );
        let qkv_w = tensor(
            &format!("{base}.attn.qkv.weight"),
            &[(3 * hidden) as u64, hidden as u64],
        );
        let qkv_b = tensor(&format!("{base}.attn.qkv.bias"), &[(3 * hidden) as u64]);
        let qkv = linear(&normed, patches, hidden, &qkv_w, 3 * hidden, Some(&qkv_b));
        let mut q = Vec::with_capacity(patches * hidden);
        let mut k = Vec::with_capacity(patches * hidden);
        let mut v = Vec::with_capacity(patches * hidden);
        for token in 0..patches {
            let row = &qkv[token * 3 * hidden..(token + 1) * 3 * hidden];
            q.extend_from_slice(&row[..hidden]);
            k.extend_from_slice(&row[hidden..2 * hidden]);
            v.extend_from_slice(&row[2 * hidden..]);
        }
        apply_rope_2d(&mut q, &coords, heads, head_dim, &cos_table, &sin_table);
        apply_rope_2d(&mut k, &coords, heads, head_dim, &cos_table, &sin_table);
        let q = split_heads(&q, patches, heads, head_dim);
        let k = split_heads(&k, patches, heads, head_dim);
        let v = split_heads(&v, patches, heads, head_dim);
        let attn = vision_attention(&q, &k, &v, patches, heads, head_dim);
        let proj_w = tensor(
            &format!("{base}.attn.proj.weight"),
            &[hidden as u64, hidden as u64],
        );
        let proj_b = tensor(&format!("{base}.attn.proj.bias"), &[hidden as u64]);
        let projected = linear(&attn, patches, hidden, &proj_w, hidden, Some(&proj_b));
        for index in 0..x.len() {
            x[index] += projected[index];
        }
        let norm2_w = tensor(&format!("{base}.norm2.weight"), &[hidden as u64]);
        let norm2_b = tensor(&format!("{base}.norm2.bias"), &[hidden as u64]);
        let normed2 = layer_norm(
            &x,
            patches,
            hidden,
            &norm2_w,
            &norm2_b,
            config.layer_norm_eps as f64,
        );
        let fc1_w = tensor(
            &format!("{base}.mlp.linear_fc1.weight"),
            &[intermediate as u64, hidden as u64],
        );
        let fc1_b = tensor(
            &format!("{base}.mlp.linear_fc1.bias"),
            &[intermediate as u64],
        );
        let mut mid = linear(
            &normed2,
            patches,
            hidden,
            &fc1_w,
            intermediate,
            Some(&fc1_b),
        );
        gelu_tanh(&mut mid);
        let fc2_w = tensor(
            &format!("{base}.mlp.linear_fc2.weight"),
            &[hidden as u64, intermediate as u64],
        );
        let fc2_b = tensor(&format!("{base}.mlp.linear_fc2.bias"), &[hidden as u64]);
        let down = linear(&mid, patches, intermediate, &fc2_w, hidden, Some(&fc2_b));
        for index in 0..x.len() {
            x[index] += down[index];
        }
    }
    let merger_norm_w = tensor("model.visual.merger.norm.weight", &[hidden as u64]);
    let merger_norm_b = tensor("model.visual.merger.norm.bias", &[hidden as u64]);
    let merged_norm = layer_norm(
        &x,
        patches,
        hidden,
        &merger_norm_w,
        &merger_norm_b,
        config.layer_norm_eps as f64,
    );
    let blocks_h = gh / m;
    let blocks_w = gw / m;
    let merged_dim = hidden * m * m;
    let mut merged = Vec::with_capacity(blocks_h * blocks_w * merged_dim);
    for bh in 0..blocks_h {
        for bw in 0..blocks_w {
            let mut row = vec![0.0f64; merged_dim];
            for mh in 0..m {
                for mw in 0..m {
                    let sub = mh * m + mw;
                    let packed = ((bh * blocks_w + bw) * m + mh) * m + mw;
                    for channel in 0..hidden {
                        row[sub * hidden + channel] = merged_norm[packed * hidden + channel];
                    }
                }
            }
            merged.extend_from_slice(&row);
        }
    }
    let merged_rows = blocks_h * blocks_w;
    let projector_hidden = 32usize;
    let fc1_w = tensor(
        "model.visual.merger.linear_fc1.weight",
        &[projector_hidden as u64, merged_dim as u64],
    );
    let fc1_b = tensor(
        "model.visual.merger.linear_fc1.bias",
        &[projector_hidden as u64],
    );
    let mut mid = linear(
        &merged,
        merged_rows,
        merged_dim,
        &fc1_w,
        projector_hidden,
        Some(&fc1_b),
    );
    gelu_tanh(&mut mid);
    let fc2_w = tensor(
        "model.visual.merger.linear_fc2.weight",
        &[config.out_hidden_size as u64, projector_hidden as u64],
    );
    let fc2_b = tensor(
        "model.visual.merger.linear_fc2.bias",
        &[config.out_hidden_size as u64],
    );
    linear(
        &mid,
        merged_rows,
        projector_hidden,
        &fc2_w,
        config.out_hidden_size,
        Some(&fc2_b),
    )
}
