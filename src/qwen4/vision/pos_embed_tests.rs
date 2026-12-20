// SPDX-License-Identifier: Apache-2.0

use super::{VisionPosEmbed, interpolate_pos_embed_f32};

fn linear_pos_embed(side: usize) -> VisionPosEmbed {
    let mut values = Vec::with_capacity(side * side * 2);
    for y in 0..side {
        for x in 0..side {
            values.push(y as f32);
            values.push(x as f32);
        }
    }
    VisionPosEmbed::new(values, side * side, side, 2).expect("valid pos_embed")
}

#[test]
fn bilinear_interpolation_is_exact_for_linear_field_in_merge_order() {
    let pe = linear_pos_embed(2);
    let out = interpolate_pos_embed_f32(&pe, &[(4, 4)], 2, true).expect("interpolate");
    assert_eq!(out.len(), 16 * 2);
    let mut index = 0usize;
    for bh in 0..2 {
        for bw in 0..2 {
            for mh in 0..2 {
                for mw in 0..2 {
                    let expected_y = ((bh * 2 + mh) as f32) / 3.0;
                    let expected_x = ((bw * 2 + mw) as f32) / 3.0;
                    assert!(
                        (out[index * 2] - expected_y).abs() < 1e-5,
                        "patch {index} y {} != {expected_y}",
                        out[index * 2]
                    );
                    assert!(
                        (out[index * 2 + 1] - expected_x).abs() < 1e-5,
                        "patch {index} x {} != {expected_x}",
                        out[index * 2 + 1]
                    );
                    index += 1;
                }
            }
        }
    }
}

#[test]
fn count_one_grid_uses_zero_index_and_clamping_edge_cases() {
    // linspace_f32(1, 1) returns [0.0], so a 1x1 grid uses table (0, 0).
    let pe = linear_pos_embed(2);
    let out = interpolate_pos_embed_f32(&pe, &[(1, 1)], 2, false).expect("1x1 interp");
    assert_eq!(out, vec![0.0, 0.0]);

    // A grid larger than the source table clamps floor/ceil to side-1.
    let out = interpolate_pos_embed_f32(&pe, &[(3, 1)], 1, false).expect("clamped interp");
    assert_eq!(out.len(), 3 * 2);
    // h coords are 0, 0.5, 1.0; x index count 1 -> x=0.0
    assert_eq!(out[0], 0.0);
    assert_eq!(out[1], 0.0);
    assert!((out[2] - 0.5).abs() < 1e-6);
    assert_eq!(out[3], 0.0);
    assert!((out[4] - 1.0).abs() < 1e-6);
    assert_eq!(out[5], 0.0);
}

#[test]
fn multiple_images_preserve_image_order_and_patch_count() {
    let pe = linear_pos_embed(2);
    let out = interpolate_pos_embed_f32(&pe, &[(2, 2), (2, 4)], 2, true).expect("multi image");
    assert_eq!(out.len(), (4 + 8) * 2);
    // First patch of image 0 is table (0, 0), first patch of image 1 is also (0, 0).
    assert_eq!(out[0], 0.0);
    assert_eq!(out[8 * 2], 0.0);
    // Last patch of image 1 uses x index 3/3 = 1.0 and y index 1/1 = 1.0.
    assert!((out[11 * 2] - 1.0).abs() < 1e-6);
    assert!((out[11 * 2 + 1] - 1.0).abs() < 1e-6);
}

#[test]
fn invalid_pos_embed_geometry_is_rejected() {
    assert!(VisionPosEmbed::new(vec![0.0; 6], 4, 2, 2).is_err());
    assert!(VisionPosEmbed::new(vec![0.0; 8], 4, 3, 2).is_err());
    let pe = linear_pos_embed(2);
    assert!(interpolate_pos_embed_f32(&pe, &[(3, 3)], 2, true).is_err());
    assert!(interpolate_pos_embed_f32(&pe, &[(2, 2)], 0, true).is_err());
}
