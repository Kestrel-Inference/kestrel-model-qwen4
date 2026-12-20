// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::Path;

use crate::qwen4_gguf_fixture::FixtureQuant;
use kestrel_model_qwen4::Qwen4TextConfig;
use kestrel_weights::GgufQuantType;

const QPACK_PAGE_BYTES: u64 = 4096;

pub(super) fn aligned_page_cursor(cursor: u64, len: u64) -> u64 {
    let start = cursor.div_ceil(QPACK_PAGE_BYTES) * QPACK_PAGE_BYTES;
    start + len
}

pub(super) fn w4_matrix_bytes(rows: u64, cols: u64) -> (u64, u64) {
    assert_eq!(cols % 32, 0, "W4 group-32 columns must be 32-aligned");
    (rows * cols / 2, rows * (cols / 32) * 2)
}

pub(super) fn native_matrix_bytes(quant: GgufQuantType, rows: u64, cols: u64) -> u64 {
    let block_elements = quant.block_elements() as u64;
    assert_eq!(
        cols % block_elements,
        0,
        "{quant:?} columns {cols} must be {block_elements}-aligned"
    );
    (rows * cols / block_elements) * quant.block_bytes() as u64
}

pub(super) fn expected_qpack_len(config: &Qwen4TextConfig) -> u64 {
    let hidden = u64::try_from(config.hidden_size).expect("hidden_size u64");
    let intermediate = u64::try_from(config.moe_intermediate_size).expect("intermediate u64");
    let mut cursor = QPACK_PAGE_BYTES;
    for _ in 0..config.num_hidden_layers {
        for _ in 0..config.num_experts {
            for (rows, cols) in [(2 * intermediate, hidden), (hidden, intermediate)] {
                let (data, scales) = w4_matrix_bytes(rows, cols);
                for len in [data, scales] {
                    cursor = aligned_page_cursor(cursor, len);
                }
            }
        }
    }
    cursor
}

pub(super) fn expected_native_qpack_len(config: &Qwen4TextConfig, quant: FixtureQuant) -> u64 {
    let FixtureQuant::Native { gate_up, down } = quant else {
        return expected_qpack_len(config);
    };
    let hidden = u64::try_from(config.hidden_size).expect("hidden_size u64");
    let intermediate = u64::try_from(config.moe_intermediate_size).expect("intermediate u64");
    let mut cursor = QPACK_PAGE_BYTES;
    for _ in 0..config.num_hidden_layers {
        for _ in 0..config.num_experts {
            let gate_up_len = native_matrix_bytes(gate_up, 2 * intermediate, hidden);
            cursor = aligned_page_cursor(cursor, gate_up_len);
            let down_len = native_matrix_bytes(down, hidden, intermediate);
            cursor = aligned_page_cursor(cursor, down_len);
        }
    }
    cursor
}

pub(super) fn verify_qpack_file(
    path: &Path,
    expected_len: u64,
    config: &Qwen4TextConfig,
    expected_quant: FixtureQuant,
    expected_canonical_code: u16,
    expected_fingerprint: Option<&[u8]>,
) -> [u8; 16] {
    let actual_len = fs::metadata(path).expect("qpack metadata").len();
    assert_eq!(actual_len, expected_len, "qpack file length/alignment");
    let mut header = vec![0_u8; QPACK_PAGE_BYTES as usize];
    std::io::Read::read_exact(&mut fs::File::open(path).expect("open qpack"), &mut header)
        .expect("read qpack header page");
    let u16_at = |range: std::ops::Range<usize>| {
        u16::from_le_bytes(header[range].try_into().expect("u16 field"))
    };
    let u32_at = |range: std::ops::Range<usize>| {
        u32::from_le_bytes(header[range].try_into().expect("u32 field"))
    };
    let u64_at = |range: std::ops::Range<usize>| {
        u64::from_le_bytes(header[range].try_into().expect("u64 field"))
    };
    assert_eq!(&header[..8], b"KSTRPLK1");
    assert_eq!(u32_at(8..12), 1, "pack version");
    assert_eq!(u32_at(12..16), 1, "pack layout version");
    assert_eq!(u32_at(16..20), config.num_hidden_layers as u32);
    assert_eq!(u32_at(20..24), config.num_experts as u32);
    assert_eq!(u64_at(24..32), config.hidden_size as u64);
    assert_eq!(u64_at(32..40), config.moe_intermediate_size as u64);
    assert_eq!(
        u16_at(40..42),
        expected_canonical_code,
        "canonical fallback format code"
    );
    assert!(header[42..44].iter().all(|&byte| byte == 0));
    let mut fingerprint = [0_u8; 16];
    fingerprint.copy_from_slice(&header[44..60]);
    assert!(
        fingerprint.iter().any(|&byte| byte != 0),
        "source fingerprint"
    );
    assert!(header[60..64].iter().all(|&byte| byte == 0));
    assert_eq!(u64_at(64..72), expected_len);
    let (expected_gate_up, expected_down) = match expected_quant {
        FixtureQuant::Dense => (1_u16, 1_u16),
        FixtureQuant::Native { gate_up, down } => (
            1000 + gate_up.ggml_type() as u16,
            1000 + down.ggml_type() as u16,
        ),
    };
    let table_end = 72 + 4 * config.num_hidden_layers;
    for layer in 0..config.num_hidden_layers {
        let offset = 72 + 4 * layer;
        assert_eq!(u16_at(offset..offset + 2), expected_gate_up);
        assert_eq!(u16_at(offset + 2..offset + 4), expected_down);
    }
    assert!(header[table_end..].iter().all(|&byte| byte == 0));
    if let Some(expected) = expected_fingerprint {
        assert_eq!(&fingerprint[..], expected, "source fingerprint");
    }
    fingerprint
}
