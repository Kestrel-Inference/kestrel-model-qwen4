// SPDX-License-Identifier: Apache-2.0

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use kestrel_backend_abi::{KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use kestrel_storage::PAGE_SIZE;
use kestrel_weights::{decode_to_f32, encode_f32_values};

use super::layout::TierLayout;
use super::quant::Qwen4KvQuant;
use super::store::KvTierStore;
use super::{
    QUANT_ENV, QUERY_BATCH_ENV, Qwen4KvTierConfig, RAM_MB_ENV, STORE_DIR_ENV, parse_query_batch,
    parse_ram_mb, query_batch_from_env_entry,
};
use crate::ModelError;

const MIB: u64 = 1024 * 1024;

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

pub(super) struct TempDir {
    path: PathBuf,
}

impl TempDir {
    pub(super) fn new(label: &str) -> Self {
        let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kestrel-kv-tier-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

pub(super) fn pattern(seed: u8, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    for index in 0..len {
        let mixed = seed
            .wrapping_mul(31)
            .wrapping_add((index % 251) as u8)
            .wrapping_add((index / 251) as u8);
        out.push(mixed);
    }
    out
}

fn f32_row(seed: f32, elements: usize) -> (Vec<f32>, Vec<u8>) {
    let values: Vec<f32> = (0..elements)
        .map(|index| {
            let x = index as f32 + seed;
            let amplitude = 0.25 + (index % 7) as f32 * 0.35;
            amplitude * ((x * 0.37).sin() + 0.5 * (x * 0.11).cos())
        })
        .collect();
    let bytes = encode_f32_values(&values, KESTREL_DTYPE_F32).expect("encode f32 row");
    (values, bytes)
}

fn values_max_abs(values: &[f32]) -> f32 {
    values
        .iter()
        .fold(0.0f32, |acc, &value| acc.max(value.abs()))
}

fn max_abs_err(want: &[f32], got: &[f32]) -> f32 {
    want.iter()
        .zip(got)
        .fold(0.0f32, |acc, (&want, &got)| acc.max((want - got).abs()))
}

#[test]
fn parses_query_batch_values_and_rejects_invalid() {
    assert_eq!(parse_query_batch("1").expect("minimum"), 1);
    assert_eq!(parse_query_batch(" 16 ").expect("default"), 16);
    assert_eq!(parse_query_batch("64").expect("maximum"), 64);
    for bad in ["0", "65", "-1", "abc", "", "16.0"] {
        assert!(
            matches!(parse_query_batch(bad), Err(ModelError::Config(_))),
            "query batch {bad:?} must be rejected"
        );
    }
}

#[test]
fn parses_ram_mb_values_and_rejects_invalid() {
    assert_eq!(parse_ram_mb("0").expect("zero MiB"), 0);
    assert_eq!(parse_ram_mb(" 64 ").expect("64 MiB"), 64 * MIB);
    assert_eq!(parse_ram_mb("1").expect("1 MiB"), MIB);
    assert!(matches!(parse_ram_mb("abc"), Err(ModelError::Config(_))));
    assert!(matches!(parse_ram_mb("-1"), Err(ModelError::Config(_))));
    assert!(matches!(
        parse_ram_mb("18446744073709551615"),
        Err(ModelError::Config(_))
    ));
}

#[test]
fn config_from_text_validates_store_dir_quant_and_path() {
    let none = Qwen4KvTierConfig::from_text("0", None, None).expect("memory-backed config");
    assert_eq!(none.ram_cache_bytes, 0);
    assert_eq!(none.store_dir, None);
    assert_eq!(none.quant, Qwen4KvQuant::None);
    assert_eq!(none.store_file_path(), None);
    assert_eq!(Qwen4KvTierConfig::default(), none);

    let with_dir =
        Qwen4KvTierConfig::from_text("16", Some(OsString::from("kv-store")), Some(" W4 "))
            .expect("file-backed config");
    assert_eq!(with_dir.ram_cache_bytes, 16 * MIB);
    assert_eq!(with_dir.store_dir, Some(PathBuf::from("kv-store")));
    assert_eq!(with_dir.quant, Qwen4KvQuant::W4);
    assert_eq!(
        with_dir.store_file_path(),
        Some(PathBuf::from("kv-store").join("kv-pages.bin"))
    );

    for (text, mode) in [
        ("none", Qwen4KvQuant::None),
        ("INT8", Qwen4KvQuant::Int8),
        (" fp8 ", Qwen4KvQuant::Fp8),
        ("w4", Qwen4KvQuant::W4),
    ] {
        let config = Qwen4KvTierConfig::from_text("1", None, Some(text)).expect("quant mode");
        assert_eq!(config.quant, mode);
    }
    let empty = Qwen4KvTierConfig::from_text("1", Some(OsString::new()), None);
    assert!(matches!(empty, Err(ModelError::Config(_))));
    let invalid = Qwen4KvTierConfig::from_text("1", None, Some("int4"));
    assert!(matches!(invalid, Err(ModelError::Config(_))));
}

#[test]
fn config_from_env_entries_accepts_model_neutral_names() {
    let temp = TempDir::new("env-names");
    let dir = temp.path().join("kv-store");
    let config = Qwen4KvTierConfig::from_env_entries(
        Some((RAM_MB_ENV, OsString::from("16"))),
        Some((STORE_DIR_ENV, dir.as_os_str().to_os_string())),
        Some((QUANT_ENV, OsString::from("w4"))),
    )
    .expect("generic env")
    .expect("enabled");
    assert_eq!(config.ram_cache_bytes, 16 * MIB);
    assert_eq!(config.store_dir.as_deref(), Some(dir.as_path()));
    assert_eq!(config.quant, Qwen4KvQuant::W4);
    assert!(dir.is_dir());

    let error =
        Qwen4KvTierConfig::from_env_entries(Some((RAM_MB_ENV, OsString::from("abc"))), None, None)
            .expect_err("invalid value must fail")
            .to_string();
    assert!(error.contains(RAM_MB_ENV), "unexpected error: {error}");

    let error = Qwen4KvTierConfig::from_env_entries(
        Some((RAM_MB_ENV, OsString::from("1"))),
        Some((STORE_DIR_ENV, OsString::new())),
        None,
    )
    .expect_err("empty store dir must fail")
    .to_string();
    assert!(error.contains(STORE_DIR_ENV), "unexpected error: {error}");
}

#[test]
fn query_batch_from_env_entry_uses_source_name_and_default() {
    assert_eq!(query_batch_from_env_entry(None).expect("default"), 16);
    assert_eq!(
        query_batch_from_env_entry(Some((QUERY_BATCH_ENV, OsString::from("8"))))
            .expect("valid value"),
        8
    );
    let error = query_batch_from_env_entry(Some((QUERY_BATCH_ENV, OsString::from("0"))))
        .expect_err("out-of-range value must fail")
        .to_string();
    assert!(error.contains(QUERY_BATCH_ENV), "unexpected error: {error}");
    let error = query_batch_from_env_entry(Some((QUERY_BATCH_ENV, OsString::from("nope"))))
        .expect_err("invalid value must fail")
        .to_string();
    assert!(error.contains(QUERY_BATCH_ENV), "unexpected error: {error}");
}

#[test]
fn layout_page_index_matches_continuous_formula() {
    let layout = TierLayout::new(2, 3, 4, 2, 4, 4, Qwen4KvQuant::None).expect("layout");
    assert_eq!(layout.row_elements, 8);
    assert_eq!(layout.compute_row_bytes, 32);
    assert_eq!(layout.storage_row_bytes, 32);
    assert_eq!(layout.matrix_bytes, 4 * 32);
    assert_eq!(layout.total_bytes, 2 * 3 * 2 * 4 * 32);
    assert_eq!(layout.total_pages, 1);
    assert_eq!(layout.matrix_byte_base(0, 0, false).expect("K0"), 0);
    assert_eq!(layout.matrix_byte_base(0, 0, true).expect("V0"), 128);
    assert_eq!(layout.matrix_byte_base(0, 1, false).expect("K1"), 256);
    assert_eq!(
        layout.matrix_byte_base(1, 2, true).expect("last V"),
        11 * 128
    );
    assert_eq!(layout.row_byte_offset(0, 0, 1, false).expect("row"), 32);
    assert_eq!(
        layout.row_byte_offset(0, 0, 3, true).expect("V last row"),
        128 + 3 * 32
    );
    assert_eq!(
        layout.row_byte_offset(1, 2, 3, true).expect("final row"),
        11 * 128 + 3 * 32
    );
    assert_eq!(layout.page_for_offset(0).expect("first page"), 0);
    assert_eq!(layout.page_for_offset(1535).expect("last byte page"), 0);
    assert!(layout.page_for_offset(1536).is_err());
    assert!(layout.matrix_byte_base(2, 0, false).is_err());
    assert!(layout.matrix_byte_base(0, 3, false).is_err());
    assert!(layout.row_byte_offset(0, 0, 4, false).is_err());
}

#[test]
fn layout_multi_page_continuous_and_overflow_validation() {
    let spanning = TierLayout::new(2, 2, 3, 17, 64, 4, Qwen4KvQuant::None).expect("spanning");
    assert_eq!(spanning.compute_row_bytes, 4352);
    assert_eq!(spanning.storage_row_bytes, 4352);
    assert_eq!(spanning.matrix_bytes, 3 * 4352);
    assert_eq!(spanning.total_bytes, 2 * 2 * 2 * 3 * 4352);
    assert_eq!(spanning.total_bytes, 104_448);
    assert_eq!(spanning.total_pages, 104_448u64.div_ceil(PAGE_SIZE as u64));
    assert_eq!(spanning.total_pages, 26);
    let start = spanning.row_byte_offset(0, 0, 1, false).expect("K row");
    assert_eq!(start, 4352);
    assert_eq!(spanning.page_for_offset(start).expect("start page"), 1);
    assert_eq!(
        spanning
            .page_for_offset(start + 4352 - 1)
            .expect("end page"),
        2
    );
    let v_start = spanning.row_byte_offset(0, 0, 1, true).expect("V row");
    assert_eq!(v_start, 3 * 4352 + 4352);
    assert_eq!(spanning.page_for_offset(v_start).expect("V page"), 4);
    assert_eq!(
        spanning
            .page_for_offset(spanning.total_bytes - 1)
            .expect("last"),
        25
    );
    assert!(spanning.page_for_offset(spanning.total_bytes).is_err());

    let w4 = TierLayout::new(1, 1, 16, 8, 64, 4, Qwen4KvQuant::W4).expect("w4 layout");
    assert_eq!(w4.compute_row_bytes, 2048);
    assert_eq!(w4.storage_row_bytes, 288);
    assert_eq!(w4.matrix_bytes, 16 * 288);
    assert_eq!(w4.total_bytes, 2 * 16 * 288);
    assert_eq!(w4.total_pages, 3);
    let row = w4.row_byte_offset(0, 0, 14, false).expect("w4 row");
    assert_eq!(row, 14 * 288);
    assert_eq!(w4.page_for_offset(row).expect("page 0"), 0);
    assert_eq!(w4.page_for_offset(row + 288 - 1).expect("page 1"), 1);

    let int8 = TierLayout::new(1, 1, 16, 8, 64, 4, Qwen4KvQuant::Int8).expect("int8 layout");
    assert_eq!(int8.storage_row_bytes, 514);
    assert_eq!(int8.matrix_bytes, 16 * 514);
    assert_eq!(int8.total_bytes, 2 * 16 * 514);
    assert_eq!(int8.total_pages, 5);

    let fp8 = TierLayout::new(1, 1, 16, 8, 64, 4, Qwen4KvQuant::Fp8).expect("fp8 layout");
    assert_eq!(fp8.storage_row_bytes, 514);

    let bad_w4 = TierLayout::new(1, 1, 2, 3, 16, 4, Qwen4KvQuant::W4);
    assert!(matches!(bad_w4, Err(ModelError::Config(_))));

    let overflow = TierLayout::new(
        usize::MAX,
        usize::MAX,
        usize::MAX,
        usize::MAX,
        usize::MAX,
        u64::MAX,
        Qwen4KvQuant::None,
    );
    assert!(matches!(overflow, Err(ModelError::Config(_))));
    let zero = TierLayout::new(1, 0, 1, 1, 1, 4, Qwen4KvQuant::None);
    assert!(matches!(zero, Err(ModelError::Config(_))));
}

#[test]
fn row_spanning_pages_roundtrips_with_memory_and_file_backing() {
    let layout = TierLayout::new(2, 2, 3, 17, 64, 4, Qwen4KvQuant::None).expect("spanning");
    let row_bytes = layout.compute_row_bytes;
    let k_row0 = pattern(1, row_bytes);
    let v_row0 = pattern(2, row_bytes);
    let k_row0b = pattern(3, row_bytes);
    let v_row0b = pattern(4, row_bytes);
    let k_last = pattern(5, row_bytes);
    let v_last = pattern(6, row_bytes);

    let temp = TempDir::new("span");
    let dirs: [Option<PathBuf>; 2] = [None, Some(temp.path().to_path_buf())];
    for dir in dirs {
        let store_dir = dir.as_deref();
        let mut store =
            KvTierStore::new(layout, PAGE_SIZE as u64 * 16, store_dir).expect("create store");
        store
            .write_rows(0, &[(0, 1, &k_row0, &v_row0)], KESTREL_DTYPE_F32)
            .expect("write spanning row");
        assert_eq!(store.stats().page_writes, 4);
        store
            .write_rows(0, &[(0, 2, &k_row0b, &v_row0b)], KESTREL_DTYPE_F32)
            .expect("write second row");
        assert_eq!(store.stats().page_writes, 8);
        store
            .write_rows(1, &[(1, 0, &k_last, &v_last)], KESTREL_DTYPE_F32)
            .expect("write last layer/block row");
        assert_eq!(store.stats().page_writes, 12);

        let keys = [(0, 1), (0, 2), (1, 0)];
        let rows = store
            .read_rows(0, &keys[..2], KESTREL_DTYPE_F32)
            .expect("read layer 0 rows");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0], (k_row0.clone(), v_row0.clone()));
        assert_eq!(rows[1], (k_row0b.clone(), v_row0b.clone()));
        let last = store
            .read_rows(1, &keys[2..], KESTREL_DTYPE_F32)
            .expect("read layer 1 row");
        assert_eq!(last, vec![(k_last.clone(), v_last.clone())]);

        let mut k_out = vec![0u8; 2 * row_bytes];
        let mut v_out = vec![0u8; 2 * row_bytes];
        store
            .read_rows_into(0, &keys[..2], &mut k_out, &mut v_out, KESTREL_DTYPE_F32)
            .expect("read layer 0 into buffers");
        assert_eq!(&k_out[..row_bytes], k_row0.as_slice());
        assert_eq!(&k_out[row_bytes..], k_row0b.as_slice());
        assert_eq!(&v_out[..row_bytes], v_row0.as_slice());
        assert_eq!(&v_out[row_bytes..], v_row0b.as_slice());

        let stats = store.stats();
        assert!(stats.page_reads > 0);
        assert!(stats.page_writes > 0);
        assert_eq!(stats.quant, Qwen4KvQuant::None);
        if let Some(dir) = store_dir {
            let file = dir.join("kv-pages.bin");
            assert!(file.is_file());
            let len = std::fs::metadata(&file).expect("metadata").len();
            assert_eq!(len, layout.total_pages * PAGE_SIZE as u64);
        }
    }
}

#[test]
fn grouped_reads_load_each_touched_page_once_and_write_groups_pages() {
    let layout = TierLayout::new(1, 2, 8, 2, 64, 4, Qwen4KvQuant::None).expect("layout");
    assert_eq!(layout.compute_row_bytes, 512);
    assert_eq!(layout.matrix_bytes, 8 * 512);
    assert_eq!(layout.total_pages, 4);
    let row_bytes = layout.compute_row_bytes;
    let mut store = KvTierStore::new(layout, PAGE_SIZE as u64 * 16, None).expect("store");
    let k_rows: Vec<Vec<u8>> = (0..4).map(|index| pattern(20 + index, row_bytes)).collect();
    let v_rows: Vec<Vec<u8>> = (0..4).map(|index| pattern(40 + index, row_bytes)).collect();
    let entries: Vec<(usize, usize, &[u8], &[u8])> = (0..4)
        .map(|offset| {
            (
                0,
                offset,
                k_rows[offset].as_slice(),
                v_rows[offset].as_slice(),
            )
        })
        .collect();
    store
        .write_rows(0, &entries, KESTREL_DTYPE_F32)
        .expect("write grouped rows");
    let after_write = store.stats();
    assert_eq!(after_write.page_writes, 2, "one K page and one V page");
    assert_eq!(after_write.page_reads, 2);
    assert_eq!(after_write.cache_misses, 2);
    assert_eq!(after_write.cache_hits, 0);

    let keys: Vec<(usize, usize)> = (0..4).map(|offset| (0, offset)).collect();
    let rows = store
        .read_rows(0, &keys, KESTREL_DTYPE_F32)
        .expect("read grouped rows");
    for offset in 0..4 {
        assert_eq!(
            rows[offset],
            (k_rows[offset].clone(), v_rows[offset].clone())
        );
    }
    let after_read = store.stats();
    assert_eq!(
        after_read.cache_hits, 2,
        "four K rows and four V rows touch only two pages, loaded once each"
    );
    assert_eq!(after_read.page_reads, after_write.page_reads);
    assert_eq!(after_read.cache_misses, after_write.cache_misses);
}

#[test]
fn write_rows_groups_pages_and_small_cache_evicts_without_data_loss() {
    let layout = TierLayout::new(1, 3, 8, 2, 64, 4, Qwen4KvQuant::None).expect("small layout");
    assert_eq!(layout.compute_row_bytes, 512);
    assert_eq!(layout.matrix_bytes, 4096);
    assert_eq!(layout.total_pages, 6);
    let row_bytes = layout.compute_row_bytes;
    let temp = TempDir::new("evict");
    let dirs: [Option<PathBuf>; 2] = [None, Some(temp.path().to_path_buf())];
    for dir in dirs {
        let store_dir = dir.as_deref();
        let mut store = KvTierStore::new(layout, PAGE_SIZE as u64 * 2, store_dir)
            .expect("create two-page store");
        let k0 = pattern(10, row_bytes);
        let v0 = pattern(11, row_bytes);
        let k1 = pattern(12, row_bytes);
        let v1 = pattern(13, row_bytes);
        let k2 = pattern(14, row_bytes);
        let v2 = pattern(15, row_bytes);
        store
            .write_rows(0, &[(0, 0, &k0, &v0), (0, 1, &k1, &v1)], KESTREL_DTYPE_F32)
            .expect("write two rows sharing a page");
        assert_eq!(
            store.stats().page_writes,
            2,
            "two rows in one block touch one K page and one V page"
        );
        store
            .write_rows(0, &[(1, 2, &k2, &v2)], KESTREL_DTYPE_F32)
            .expect("write third block row");
        assert_eq!(store.stats().page_writes, 4);
        assert!(store.stats().evictions > 0);

        let rows = store
            .read_rows(0, &[(0, 0), (0, 1), (1, 2)], KESTREL_DTYPE_F32)
            .expect("read churned rows");
        assert_eq!(rows[0], (k0.clone(), v0.clone()));
        assert_eq!(rows[1], (k1.clone(), v1.clone()));
        assert_eq!(rows[2], (k2.clone(), v2.clone()));
        let stats = store.stats();
        assert!(stats.evictions > 0);
        assert!(stats.page_reads > 0);
        assert!(stats.cache_misses > 0);
    }
}

#[test]
fn quant_modes_roundtrip_across_page_boundaries_and_backings() {
    let temp = TempDir::new("quant");
    let dirs: [Option<PathBuf>; 2] = [None, Some(temp.path().to_path_buf())];
    for quant in [
        Qwen4KvQuant::None,
        Qwen4KvQuant::Int8,
        Qwen4KvQuant::Fp8,
        Qwen4KvQuant::W4,
    ] {
        let layout = TierLayout::new(1, 8, 3, 17, 64, 4, quant).expect("quant layout");
        let mut crossing = None;
        for block_id in 0..layout.num_kv_blocks {
            for block_offset in 0..layout.block_size {
                let start = layout
                    .row_byte_offset(0, block_id, block_offset, false)
                    .expect("row offset");
                let end = start + layout.storage_row_bytes as u64;
                let first_page = layout.page_for_offset(start).expect("start page");
                let last_page = layout.page_for_offset(end - 1).expect("end page");
                if first_page != last_page {
                    crossing = Some((block_id, block_offset, start, end));
                    break;
                }
            }
            if crossing.is_some() {
                break;
            }
        }
        let (block_id, block_offset, start, end) = crossing.expect("row crossing a page boundary");
        assert!(end <= layout.total_bytes);
        assert_ne!(start / PAGE_SIZE as u64, (end - 1) / PAGE_SIZE as u64);

        let elements = layout.row_elements;
        let (k_values, k_bytes) = f32_row(1.0, elements);
        let (v_values, v_bytes) = f32_row(7.5, elements);
        let k_bound = match quant {
            Qwen4KvQuant::None => 0.0,
            Qwen4KvQuant::Int8 => values_max_abs(&k_values) * 0.005,
            Qwen4KvQuant::Fp8 => values_max_abs(&k_values) * 0.07,
            Qwen4KvQuant::W4 => values_max_abs(&k_values) * 0.073 + 1e-7,
        };
        let v_bound = match quant {
            Qwen4KvQuant::None => 0.0,
            Qwen4KvQuant::Int8 => values_max_abs(&v_values) * 0.005,
            Qwen4KvQuant::Fp8 => values_max_abs(&v_values) * 0.07,
            Qwen4KvQuant::W4 => values_max_abs(&v_values) * 0.073 + 1e-7,
        };

        for dir in &dirs {
            let store_dir = dir.as_deref();
            let mut store =
                KvTierStore::new(layout, PAGE_SIZE as u64 * 8, store_dir).expect("quant store");
            assert_eq!(store.stats().quant, quant);
            store
                .write_rows(
                    0,
                    &[(block_id, block_offset, &k_bytes, &v_bytes)],
                    KESTREL_DTYPE_F32,
                )
                .expect("write crossing row");
            let rows = store
                .read_rows(0, &[(block_id, block_offset)], KESTREL_DTYPE_F32)
                .expect("read crossing row");
            assert_eq!(rows.len(), 1);
            if quant == Qwen4KvQuant::None {
                assert_eq!(rows[0].0, k_bytes);
                assert_eq!(rows[0].1, v_bytes);
            } else {
                let k_got = decode_to_f32(&rows[0].0, KESTREL_DTYPE_F32).expect("decode K");
                let v_got = decode_to_f32(&rows[0].1, KESTREL_DTYPE_F32).expect("decode V");
                let k_err = max_abs_err(&k_values, &k_got);
                let v_err = max_abs_err(&v_values, &v_got);
                assert!(k_err <= k_bound, "{quant:?} K err {k_err} > {k_bound}");
                assert!(v_err <= v_bound, "{quant:?} V err {v_err} > {v_bound}");
            }
            if let Some(dir) = store_dir {
                let len = std::fs::metadata(dir.join("kv-pages.bin"))
                    .expect("metadata")
                    .len();
                assert_eq!(len, layout.total_pages * PAGE_SIZE as u64);
            }
        }
    }
}

#[test]
fn memory_backing_is_sparse_for_huge_logical_kv_layouts() {
    let layout = TierLayout::new(1, 1 << 18, 16, 8, 64, 4, Qwen4KvQuant::None).expect("huge");
    assert_eq!(layout.total_bytes, 16 * 1024 * 1024 * 1024);
    assert_eq!(layout.total_pages, 4 * 1024 * 1024);
    let row_bytes = layout.compute_row_bytes;
    let block_id = layout.num_kv_blocks - 1;
    let k_row = pattern(1, row_bytes);
    let v_row = pattern(2, row_bytes);
    let mut store = KvTierStore::new(layout, PAGE_SIZE as u64 * 4, None)
        .expect("sparse memory store must not preallocate 16 GiB");
    store
        .write_rows(0, &[(block_id, 15, &k_row, &v_row)], KESTREL_DTYPE_F32)
        .expect("write high block row");
    let rows = store
        .read_rows(0, &[(block_id, 15)], KESTREL_DTYPE_F32)
        .expect("read high block row");
    assert_eq!(rows[0], (k_row, v_row));
    let stats = store.stats();
    assert!(stats.page_writes > 0 && stats.page_writes <= 8, "{stats:?}");
    assert!(stats.page_reads <= 16, "{stats:?}");
}

#[test]
fn store_rejects_bad_rows_shapes_and_dtypes() {
    let layout = TierLayout::new(1, 1, 2, 2, 32, 4, Qwen4KvQuant::None).expect("layout");
    let row_bytes = layout.compute_row_bytes;
    let mut store = KvTierStore::new(layout, PAGE_SIZE as u64, None).expect("memory store");
    let row = vec![0u8; row_bytes];
    assert!(
        store
            .write_rows(0, &[(1, 0, &row, &row)], KESTREL_DTYPE_F32)
            .is_err()
    );
    assert!(
        store
            .write_rows(0, &[(0, 2, &row, &row)], KESTREL_DTYPE_F32)
            .is_err()
    );
    assert!(
        store
            .write_rows(0, &[(0, 0, &row[..1], &row)], KESTREL_DTYPE_F32)
            .is_err()
    );
    assert!(
        store
            .write_rows(1, &[(0, 0, &row, &row)], KESTREL_DTYPE_F32)
            .is_err()
    );
    let mut short = vec![0u8; row_bytes - 1];
    let mut other = vec![0u8; row_bytes];
    let mut other_v = vec![0u8; row_bytes];
    assert!(
        store
            .read_rows_into(0, &[(0, 0)], &mut short, &mut other, KESTREL_DTYPE_F32)
            .is_err()
    );
    assert!(
        store
            .read_rows_into(0, &[(0, 0)], &mut other, &mut other_v, KESTREL_DTYPE_F32)
            .is_ok()
    );

    let quant_layout = TierLayout::new(1, 1, 2, 8, 64, 4, Qwen4KvQuant::Int8).expect("layout");
    let compute_row_bytes = quant_layout.compute_row_bytes;
    let mut quant_store = KvTierStore::new(quant_layout, PAGE_SIZE as u64, None).expect("store");
    let quant_row = f32_row(0.0, 512).1;
    assert_eq!(quant_row.len(), compute_row_bytes);
    let quant_short = &quant_row[..quant_row.len() - 4];
    assert!(
        quant_store
            .write_rows(0, &[(0, 0, &quant_row, &quant_row)], KESTREL_DTYPE_F32)
            .is_ok()
    );
    assert!(
        quant_store
            .write_rows(0, &[(0, 1, quant_short, &quant_row)], KESTREL_DTYPE_F32)
            .is_err()
    );
    assert!(
        quant_store
            .write_rows(0, &[(0, 1, &quant_row, &quant_row)], KESTREL_DTYPE_F16)
            .is_err()
    );
    let mut k_out = vec![0u8; compute_row_bytes];
    let mut v_out = vec![0u8; compute_row_bytes];
    assert!(
        quant_store
            .read_rows_into(0, &[(0, 0)], &mut k_out, &mut v_out, KESTREL_DTYPE_F32)
            .is_ok()
    );
    assert!(
        quant_store
            .read_rows_into(0, &[(0, 0)], &mut k_out, &mut v_out, KESTREL_DTYPE_F16)
            .is_err()
    );
    let mut bad_out = vec![0u8; compute_row_bytes - 4];
    assert!(
        quant_store
            .read_rows_into(0, &[(0, 0)], &mut bad_out, &mut v_out, KESTREL_DTYPE_F32)
            .is_err()
    );
}

#[test]
fn write_rows_skips_rmw_for_fully_covered_pages_and_batches_pages() {
    let layout = TierLayout::new(1, 1, 8, 2, 64, 4, Qwen4KvQuant::None).expect("layout");
    assert_eq!(layout.compute_row_bytes, 512);
    assert_eq!(layout.matrix_bytes, PAGE_SIZE as u64);
    assert_eq!(layout.total_pages, 2);
    let row_bytes = layout.compute_row_bytes;
    let k_rows: Vec<Vec<u8>> = (0..8).map(|index| pattern(70 + index, row_bytes)).collect();
    let v_rows: Vec<Vec<u8>> = (0..8).map(|index| pattern(90 + index, row_bytes)).collect();

    let temp = TempDir::new("full-cover");
    let dirs: [Option<PathBuf>; 2] = [None, Some(temp.path().to_path_buf())];
    for dir in dirs {
        let mut store =
            KvTierStore::new(layout, PAGE_SIZE as u64 * 8, dir.as_deref()).expect("create store");
        let entries: Vec<(usize, usize, &[u8], &[u8])> = (0..8)
            .rev()
            .map(|offset| {
                (
                    0usize,
                    offset,
                    k_rows[offset].as_slice(),
                    v_rows[offset].as_slice(),
                )
            })
            .collect();
        store
            .write_rows(0, &entries, KESTREL_DTYPE_F32)
            .expect("write full block out of order");
        let stats = store.stats();
        assert_eq!(stats.page_writes, 2, "one K page and one V page");
        assert_eq!(stats.page_reads, 0, "fully covered pages skip RMW loads");
        assert_eq!(stats.cache_misses, 0);
        assert_eq!(stats.cache_hits, 0);

        let keys: Vec<(usize, usize)> = (0..8).map(|offset| (0, offset)).collect();
        let rows = store
            .read_rows(0, &keys, KESTREL_DTYPE_F32)
            .expect("read full block rows");
        for offset in 0..8 {
            assert_eq!(
                rows[offset],
                (k_rows[offset].clone(), v_rows[offset].clone()),
                "row {offset}"
            );
        }
        if let Some(dir) = dir {
            let len = std::fs::metadata(dir.join("kv-pages.bin"))
                .expect("metadata")
                .len();
            assert_eq!(len, layout.total_pages * PAGE_SIZE as u64);
        }
    }
}
