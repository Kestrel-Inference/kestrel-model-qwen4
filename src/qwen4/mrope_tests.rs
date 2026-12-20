// SPDX-License-Identifier: Apache-2.0

use super::{
    build_mrope_3d_positions, build_mrope_cache_values, mrope_axis_for, validate_mrope_section,
};
use crate::ModelError;

#[test]
fn mrope_pure_text_identity_and_delta_zero() {
    let (pos, delta) = build_mrope_3d_positions(5, &[]);
    assert_eq!(
        pos,
        vec![[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]]
    );
    assert_eq!(delta, 0);
    assert_eq!(build_mrope_3d_positions(0, &[]), (Vec::new(), 0));
}

#[test]
fn mrope_single_image_2x2_matches_upstream() {
    let (pos, delta) = build_mrope_3d_positions(10, &[(3, [1, 2, 2])]);
    assert_eq!(
        pos,
        vec![
            [0, 0, 0],
            [1, 1, 1],
            [2, 2, 2],
            [3, 3, 3],
            [3, 3, 4],
            [3, 4, 3],
            [3, 4, 4],
            [5, 5, 5],
            [6, 6, 6],
            [7, 7, 7],
        ]
    );
    assert_eq!(delta, -2);
}

#[test]
fn mrope_multi_image_unsorted_spans_match_upstream() {
    let (pos, delta) = build_mrope_3d_positions(16, &[(10, [1, 2, 2]), (2, [1, 2, 3])]);
    assert_eq!(pos.len(), 16);
    assert_eq!(pos[0], [0, 0, 0]);
    assert_eq!(pos[1], [1, 1, 1]);
    assert_eq!(pos[2], [2, 2, 2]);
    assert_eq!(pos[4], [2, 2, 4]);
    assert_eq!(pos[7], [2, 3, 4]);
    assert_eq!(pos[8], [5, 5, 5]);
    assert_eq!(pos[9], [6, 6, 6]);
    assert_eq!(pos[10], [7, 7, 7]);
    assert_eq!(pos[13], [7, 8, 8]);
    assert_eq!(pos[14], [9, 9, 9]);
    assert_eq!(pos[15], [10, 10, 10]);
    assert_eq!(delta, 11 - 16);
}

#[test]
fn mrope_multi_frame_video_grid_matches_upstream() {
    let (pos, delta) = build_mrope_3d_positions(16, &[(2, [3, 2, 2])]);
    assert_eq!(pos[2], [2, 2, 2]);
    assert_eq!(pos[5], [2, 3, 3]);
    assert_eq!(pos[6], [3, 2, 2]);
    assert_eq!(pos[10], [4, 2, 2]);
    assert_eq!(pos[13], [4, 3, 3]);
    assert_eq!(pos[14], [5, 5, 5]);
    assert_eq!(pos[15], [6, 6, 6]);
    assert_eq!(delta, 7 - 16);
}

#[test]
fn mrope_matches_kestrel_vision_reference_function() {
    let spans = [(2, [1, 2, 2]), (12, [1, 3, 2])];
    let ours = build_mrope_3d_positions(20, &spans);
    let theirs = kestrel_vision::build_mrope_3d_positions(20, &spans);
    assert_eq!(ours, theirs);
}

#[test]
fn interleaved_axis_assignment_matches_qwen4_section() {
    // Qwen4 official rotary_dim=64 -> half=32, mrope_section=[11,11,10].
    let section = [11, 11, 10];
    let axes: Vec<usize> = (0..32)
        .map(|index| mrope_axis_for(index, section, true))
        .collect();
    assert_eq!(axes.iter().filter(|&&a| a == 0).count(), 11);
    assert_eq!(axes.iter().filter(|&&a| a == 1).count(), 11);
    assert_eq!(axes.iter().filter(|&&a| a == 2).count(), 10);
    assert_eq!(axes[0], 0);
    assert_eq!(axes[1], 1);
    assert_eq!(axes[2], 2);
    assert_eq!(axes[3], 0);
    assert_eq!(axes[28], 1);
    assert_eq!(axes[29], 2);
    assert_eq!(axes[30], 0);
    assert_eq!(axes[31], 1);
}

#[test]
fn contiguous_axis_assignment_uses_three_ranges() {
    let section = [11, 11, 10];
    for index in 0..32 {
        let axis = mrope_axis_for(index, section, false);
        let expected = if index < 11 {
            0
        } else if index < 22 {
            1
        } else {
            2
        };
        assert_eq!(axis, expected, "index {index}");
    }
}

#[test]
fn cache_rows_equal_global_1d_cache_when_all_axes_are_equal() {
    let rotary_dim = 64;
    let section = [11, 11, 10];
    let theta = 10_000_000.0_f64;
    let coords: Vec<[i32; 3]> = (0..5).map(|p| [p, p, p]).collect();
    for interleaved in [true, false] {
        let cache = build_mrope_cache_values(&coords, rotary_dim, theta, section, interleaved)
            .expect("cache");
        assert_eq!(cache.len(), 5 * rotary_dim);
        let half = rotary_dim / 2;
        let global = kestrel_model_qwen4_test_cache(5, rotary_dim, theta);
        assert_eq!(cache, global, "interleaved={interleaved}");
        assert_eq!(half, 32);
    }
}

fn kestrel_model_qwen4_test_cache(
    positions: usize,
    rotary_dim: usize,
    rope_theta: f64,
) -> Vec<f32> {
    let half = rotary_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|index| rope_theta.powf(-2.0 * index as f64 / rotary_dim as f64))
        .collect();
    let mut out = Vec::with_capacity(positions * rotary_dim);
    for position in 0..positions {
        let mut row = vec![0.0f32; rotary_dim];
        for (index, &frequency) in inv_freq.iter().enumerate() {
            let angle = (position as f64) * frequency;
            row[index] = angle.cos() as f32;
            row[half + index] = angle.sin() as f32;
        }
        out.extend_from_slice(&row);
    }
    out
}

#[test]
fn interleaved_cache_selects_axis_coordinates_and_chunk_slices() {
    let rotary_dim = 16;
    let section = [3, 3, 2];
    let theta = 10_000.0_f64;
    let coords = vec![[1, 2, 3], [4, 5, 6]];
    let rows =
        build_mrope_cache_values(&coords, rotary_dim, theta, section, true).expect("mrope rows");
    let axes = [0usize, 1, 2, 0, 1, 2, 0, 1];
    let half = rotary_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|index| theta.powf(-2.0 * index as f64 / rotary_dim as f64))
        .collect();
    for (token, coord) in coords.iter().enumerate() {
        let row = &rows[token * rotary_dim..(token + 1) * rotary_dim];
        for (index, &axis) in axes.iter().enumerate() {
            let angle = (coord[axis].max(0) as f64) * inv_freq[index];
            assert!((row[index] - angle.cos() as f32).abs() < 1e-7);
            assert!((row[half + index] - angle.sin() as f32).abs() < 1e-7);
        }
    }
    // Slicing coords for a chunk reproduces the exact corresponding cache rows.
    let chunk = build_mrope_cache_values(&coords[1..], rotary_dim, theta, section, true)
        .expect("chunk cache");
    assert_eq!(chunk, rows[rotary_dim..]);
}

#[test]
fn decode_physical_position_uses_clamped_delta_offset() {
    // Prompt length 10 with image span 1x2x2 at offset 3 -> delta = -2.
    let (_, delta) = build_mrope_3d_positions(10, &[(3, [1, 2, 2])]);
    let next_pos = 10 + delta;
    assert_eq!(next_pos, 8);
    let coords = vec![
        [next_pos.max(0), next_pos.max(0), next_pos.max(0)],
        [
            (11 + delta).max(0),
            (11 + delta).max(0),
            (11 + delta).max(0),
        ],
    ];
    assert_eq!(coords, vec![[8, 8, 8], [9, 9, 9]]);
    // Clamping guards positions earlier than the offset (never expected in normal decode).
    assert_eq!(((-5i32) + delta).max(0), 0);
}

#[test]
fn mrope_section_validation_rejects_bad_sum_or_negative() {
    assert!(validate_mrope_section(64, [11, 11, 10]).is_ok());
    assert!(matches!(
        validate_mrope_section(64, [10, 10, 10]),
        Err(ModelError::Config(_))
    ));
    assert!(matches!(
        validate_mrope_section(64, [-1, 16, 17]),
        Err(ModelError::Config(_))
    ));
    let coords = [[0, 0, 0]];
    assert!(build_mrope_cache_values(&coords, 64, 10_000.0, [11, 11, 10], true).is_ok());
    assert!(matches!(
        build_mrope_cache_values(&coords, 64, 0.0, [11, 11, 10], true),
        Err(ModelError::Config(_))
    ));
}
