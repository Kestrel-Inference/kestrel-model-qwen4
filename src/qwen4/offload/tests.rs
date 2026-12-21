// SPDX-License-Identifier: Apache-2.0

use crate::qwen4::Qwen4LoadConfig;
use std::collections::HashSet;
use std::ffi::OsString;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use kestrel_backend::{Context, Plugin, Stream};
use kestrel_quant::QuantFormat;
use kestrel_weights::{
    WeightReader, decode_to_f32, dtype_size_bytes, quantize_w4_group32, quantize_w8_per_channel,
};

use super::cache::{ExpertCache, ExpertKey};
use super::format::MatrixFormat;
use super::pack::{PACK_FILE_NAME, PACK_LAYOUT_VERSION, PACK_VERSION};
use super::store::{
    HostExpertStore, MatrixLocation, OffloadedExpert, Segment, matrix_byte_lengths,
    quantize_for_format,
};
use super::{
    Qwen4OffloadConfig, STORE_DIR_ENV, VRAM_MB_ENV, expert_format_for_quant, parse_vram_mb,
};
use crate::ModelError;
use crate::qwen4::{
    Qwen4ForwardInput, Qwen4LoadOptions, Qwen4Model, Qwen4TextConfig, Qwen4WeightQuant,
};

mod native;
mod nvfp4_offload;
mod pack_reuse;
mod prefetch;
mod runtime_state;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|value| value.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "kestrel-qwen4-offload-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn sample_values(rows: u64, cols: u64) -> Vec<f32> {
    let len = usize::try_from(rows * cols).expect("sample length");
    (0..len)
        .map(|index| {
            let phase = (index % 97) as f32 * 0.11 - 5.0;
            phase.sin() * 1.75 + (index % 7) as f32 * 0.031
        })
        .collect()
}

#[test]
fn parse_vram_mb_accepts_zero_and_rejects_invalid_values() {
    assert_eq!(parse_vram_mb("0").expect("zero"), 0);
    assert_eq!(parse_vram_mb(" 16 ").expect("trimmed"), 16 * 1024 * 1024);
    assert!(matches!(parse_vram_mb("abc"), Err(ModelError::Config(_))));
    assert!(matches!(parse_vram_mb("-1"), Err(ModelError::Config(_))));
    assert!(matches!(parse_vram_mb(""), Err(ModelError::Config(_))));
    assert!(matches!(
        parse_vram_mb("18446744073709551615"),
        Err(ModelError::Config(_))
    ));
}

#[test]
fn offload_rejects_dense_routed_experts() {
    let error = expert_format_for_quant(Qwen4WeightQuant::Dense)
        .expect_err("dense routed experts must be rejected");
    match error {
        ModelError::Unsupported(message) => {
            assert!(
                message.contains("KESTREL_EXPERT_QUANT"),
                "unexpected message: {message}"
            );
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
    assert_eq!(
        expert_format_for_quant(Qwen4WeightQuant::W4Group32).expect("w4"),
        QuantFormat::W4Group32
    );
    assert_eq!(
        expert_format_for_quant(Qwen4WeightQuant::W8PerChannel).expect("w8"),
        QuantFormat::W8PerChannel
    );
}

#[test]
fn from_env_entries_accepts_model_neutral_names() {
    let temp = TempDir::new("env-names");
    let dir = temp.path.join("experts");
    let primary = Qwen4OffloadConfig::from_env_entries(
        Some((VRAM_MB_ENV, OsString::from("512"))),
        Some((STORE_DIR_ENV, dir.as_os_str().to_os_string())),
    )
    .expect("generic env")
    .expect("enabled");
    assert_eq!(primary.vram_cache_bytes, 512 * 1024 * 1024);
    assert_eq!(primary.store_dir.as_deref(), Some(dir.as_path()));
    assert!(dir.is_dir());

    assert!(
        Qwen4OffloadConfig::from_env_entries(None, None)
            .expect("unset env")
            .is_none()
    );

    let error =
        Qwen4OffloadConfig::from_env_entries(Some((VRAM_MB_ENV, OsString::from("nope"))), None)
            .expect_err("invalid value must fail")
            .to_string();
    assert!(error.contains(VRAM_MB_ENV), "unexpected error: {error}");

    let error = Qwen4OffloadConfig::from_env_entries(
        Some((VRAM_MB_ENV, OsString::from("16"))),
        Some((STORE_DIR_ENV, OsString::new())),
    )
    .expect_err("empty store dir must fail")
    .to_string();
    assert!(error.contains(STORE_DIR_ENV), "unexpected error: {error}");
}

#[test]
fn prepare_store_dir_creates_nested_directory() {
    let temp = TempDir::new("prepare-dir");
    let nested = temp.path.join("a").join("b");
    let config = Qwen4OffloadConfig {
        vram_cache_bytes: 0,
        store_dir: Some(nested.clone()),
    };
    let prepared = config.prepare_store_dir().expect("prepare dir");
    assert_eq!(prepared, Some(nested.as_path()));
    assert!(nested.is_dir());
}

fn assert_store_pair(format: QuantFormat, label: &str) {
    let gate_up_shape = (64_u64, 64_u64);
    let down_shape = (64_u64, 32_u64);
    let gate_up_values = sample_values(gate_up_shape.0, gate_up_shape.1);
    let down_values = sample_values(down_shape.0, down_shape.1);
    let (expected_gu_data, expected_gu_scales) = match format {
        QuantFormat::W4Group32 => {
            quantize_w4_group32(&gate_up_values, gate_up_shape.0, gate_up_shape.1, label)
                .expect("w4 gate_up")
        }
        QuantFormat::W8PerChannel => {
            quantize_w8_per_channel(&gate_up_values, gate_up_shape.0, gate_up_shape.1, label)
                .expect("w8 gate_up")
        }
    };
    let (expected_down_data, expected_down_scales) = match format {
        QuantFormat::W4Group32 => {
            quantize_w4_group32(&down_values, down_shape.0, down_shape.1, label).expect("w4 down")
        }
        QuantFormat::W8PerChannel => {
            quantize_w8_per_channel(&down_values, down_shape.0, down_shape.1, label)
                .expect("w8 down")
        }
    };
    let (gu_data, gu_scales) = quantize_for_format(
        &gate_up_values,
        gate_up_shape.0,
        gate_up_shape.1,
        format,
        label,
    )
    .expect("store quantize gate_up");
    assert_eq!(gu_data, expected_gu_data);
    assert_eq!(gu_scales, expected_gu_scales);
    let (down_data, down_scales) =
        quantize_for_format(&down_values, down_shape.0, down_shape.1, format, label)
            .expect("store quantize down");
    assert_eq!(down_data, expected_down_data);
    assert_eq!(down_scales, expected_down_scales);

    let stored_format = MatrixFormat::Canonical(format);
    let mut memory = HostExpertStore::new(format, None).expect("memory store");
    assert!(!memory.is_file_backed());
    assert!(memory.path().is_none());
    let memory_gu = memory
        .append_matrix(
            stored_format,
            gate_up_shape.0,
            gate_up_shape.1,
            &gu_data,
            &gu_scales,
        )
        .expect("append memory gate_up");
    let memory_down = memory
        .append_matrix(
            stored_format,
            down_shape.0,
            down_shape.1,
            &down_data,
            &down_scales,
        )
        .expect("append memory down");
    let memory_expert = OffloadedExpert {
        gate_up: memory_gu,
        down: memory_down,
    };
    let memory_bytes = memory
        .fetch_expert(&memory_expert)
        .expect("fetch memory expert");
    assert_eq!(memory_bytes.gate_up_data, gu_data);
    assert_eq!(memory_bytes.gate_up_scales, gu_scales);
    assert_eq!(memory_bytes.down_data, down_data);
    assert_eq!(memory_bytes.down_scales, down_scales);
    assert_eq!(
        memory_bytes.total_bytes(),
        gu_data.len() as u64
            + gu_scales.len() as u64
            + down_data.len() as u64
            + down_scales.len() as u64
    );
    assert_eq!(memory_expert.total_bytes(), memory_bytes.total_bytes());
    assert_eq!(
        memory_gu.total_bytes(),
        matrix_byte_lengths(format, gate_up_shape.0, gate_up_shape.1)
            .map(|(data, scales)| data + scales)
            .expect("matrix bytes")
    );

    let temp = TempDir::new(&format!("{label}-{}", format_code(format)));
    let mut file_store = HostExpertStore::new(format, Some(&temp.path)).expect("file store");
    assert!(file_store.is_file_backed());
    assert!(!file_store.reused());
    let path = file_store.path().expect("pack path").to_path_buf();
    assert_eq!(path, temp.path.join(PACK_FILE_NAME));
    let file_gu = file_store
        .append_matrix(
            stored_format,
            gate_up_shape.0,
            gate_up_shape.1,
            &gu_data,
            &gu_scales,
        )
        .expect("append file gate_up");
    let file_down = file_store
        .append_matrix(
            stored_format,
            down_shape.0,
            down_shape.1,
            &down_data,
            &down_scales,
        )
        .expect("append file down");
    for location in [file_gu, file_down] {
        assert!(
            location.data.offset % 4096 == 0,
            "{label}: data offset {} is not page aligned",
            location.data.offset
        );
        assert!(
            location.scales.offset % 4096 == 0,
            "{label}: scales offset {} is not page aligned",
            location.scales.offset
        );
    }
    assert!(file_gu.data.offset >= 4096);
    assert!(file_gu.scales.offset >= file_gu.data.end().expect("end"));
    let file_expert = OffloadedExpert {
        gate_up: file_gu,
        down: file_down,
    };
    let file_bytes = file_store
        .fetch_expert(&file_expert)
        .expect("fetch file expert");
    assert_eq!(file_bytes.gate_up_data, memory_bytes.gate_up_data);
    assert_eq!(file_bytes.gate_up_scales, memory_bytes.gate_up_scales);
    assert_eq!(file_bytes.down_data, memory_bytes.down_data);
    assert_eq!(file_bytes.down_scales, memory_bytes.down_scales);
    assert!(
        !path.exists(),
        "fresh temp pack must not replace destination before seal"
    );
    file_store.seal().expect("seal file pack");
    assert!(!temp.path.join("experts.qpack.tmp").exists());
    let on_disk = std::fs::read(&path).expect("read pack");
    assert_eq!(&on_disk[..8], b"KSTRPLK1");
    assert_eq!(
        u32::from_le_bytes(on_disk[8..12].try_into().expect("version")),
        PACK_VERSION
    );
    assert_eq!(
        u32::from_le_bytes(on_disk[12..16].try_into().expect("layout version")),
        PACK_LAYOUT_VERSION
    );
    assert!(on_disk.len() as u64 >= file_store.len_bytes());
    assert_eq!(on_disk.len() as u64, file_store.len_bytes());
    assert_eq!(
        &on_disk[file_gu.data.offset as usize
            ..file_gu.data.offset as usize + file_gu.data.len as usize],
        gu_data.as_slice()
    );
}

fn format_code(format: QuantFormat) -> &'static str {
    match format {
        QuantFormat::W4Group32 => "w4",
        QuantFormat::W8PerChannel => "w8",
    }
}

#[test]
fn host_store_memory_and_file_backing_match_quantizers() {
    assert_store_pair(QuantFormat::W4Group32, "w4-pair");
    assert_store_pair(QuantFormat::W8PerChannel, "w8-pair");
}

#[test]
fn host_store_rejects_bad_shapes_lengths_and_reads() {
    let mut store = HostExpertStore::new(QuantFormat::W4Group32, None).expect("store");
    let w4 = MatrixFormat::Canonical(QuantFormat::W4Group32);
    let w8 = MatrixFormat::Canonical(QuantFormat::W8PerChannel);
    // Columns not divisible by 32 are rejected by the canonical layout.
    assert!(matches!(
        store.append_matrix(w4, 4, 48, &[0_u8; 96], &[0_u8; 12]),
        Err(ModelError::Weights(_)) | Err(ModelError::Unsupported(_))
    ));
    let (data, scales) = quantize_w4_group32(&sample_values(4, 32), 4, 32, "bad").expect("quant");
    // Wrong data length.
    assert!(matches!(
        store.append_matrix(w4, 4, 32, &data[..data.len() - 1], &scales),
        Err(ModelError::Weights(_))
    ));
    // Wrong scale length.
    assert!(matches!(
        store.append_matrix(w4, 4, 32, &data, &scales[..scales.len() - 1]),
        Err(ModelError::Weights(_))
    ));
    // Format mismatch.
    assert!(matches!(
        store.append_matrix(w8, 4, 32, &data, &scales),
        Err(ModelError::Weights(_))
    ));
    let location = store
        .append_matrix(w4, 4, 32, &data, &scales)
        .expect("valid append");
    // Out-of-range segment fetch must fail cleanly.
    let bad = OffloadedExpert {
        gate_up: MatrixLocation {
            format: w4,
            rows: 4,
            cols: 32,
            data: Segment {
                offset: location.data.offset,
                len: location.data.len,
            },
            scales: Segment {
                offset: u64::MAX - 8,
                len: 16,
            },
        },
        down: location,
    };
    assert!(matches!(
        store.fetch_expert(&bad),
        Err(ModelError::Weights(_))
    ));
}

#[test]
fn expert_cache_manages_lru_eviction_and_pinned_keys() {
    let mut cache = ExpertCache::new(2);
    assert_eq!(cache.max_slots(), 2);
    assert_eq!(cache.occupied(), 0);
    let empty_pinned = HashSet::new();
    let plan = cache.plan_insert(&empty_pinned).expect("free slot 0");
    assert_eq!(plan.slot, 0);
    assert!(plan.evicted.is_none());
    cache.apply_eviction(&plan);
    cache.install(&plan, ExpertKey::new(0, 0));

    let plan = cache.plan_insert(&empty_pinned).expect("free slot 1");
    assert_eq!(plan.slot, 1);
    cache.apply_eviction(&plan);
    cache.install(&plan, ExpertKey::new(0, 1));
    assert_eq!(cache.occupied(), 2);

    // Touch (0,0) so (0,1) becomes the LRU candidate.
    assert_eq!(cache.touch(ExpertKey::new(0, 0)), Some(0));
    let mut pinned = HashSet::new();
    pinned.insert(ExpertKey::new(0, 1));
    let plan = cache.plan_insert(&pinned).expect("evict unpinned LRU");
    assert_eq!(plan.evicted, Some(ExpertKey::new(0, 0)));
    assert_eq!(plan.slot, 0);

    // Pinning the only evictable candidate prevents eviction.
    let mut all_pinned = HashSet::new();
    all_pinned.insert(ExpertKey::new(0, 0));
    all_pinned.insert(ExpertKey::new(0, 1));
    assert!(cache.plan_insert(&all_pinned).is_none());

    let plan = cache.plan_insert(&empty_pinned).expect("evict LRU");
    assert_eq!(plan.evicted, Some(ExpertKey::new(0, 1)));
    cache.apply_eviction(&plan);
    assert!(cache.lookup(ExpertKey::new(0, 1)).is_none());
    assert_eq!(cache.occupied(), 1);
    cache.install(&plan, ExpertKey::new(1, 3));
    assert_eq!(cache.lookup(ExpertKey::new(1, 3)), Some(1));
    assert_eq!(cache.occupied(), 2);
    assert_eq!(cache.keys_for_layer(0), vec![ExpertKey::new(0, 0)]);
    assert_eq!(cache.keys_for_layer(1), vec![ExpertKey::new(1, 3)]);

    let zero = ExpertCache::new(0);
    assert!(zero.plan_insert(&empty_pinned).is_none());
    assert_eq!(zero.max_slots(), 0);

    // Removing an entry frees its slot for the next insert.
    let mut cache = ExpertCache::new(1);
    let plan = cache.plan_insert(&empty_pinned).expect("slot");
    cache.install(&plan, ExpertKey::new(0, 0));
    assert_eq!(cache.remove(ExpertKey::new(0, 0)), Some(0));
    assert_eq!(cache.occupied(), 0);
    let plan = cache.plan_insert(&empty_pinned).expect("reused slot");
    assert!(plan.evicted.is_none());
    assert_eq!(plan.slot, 0);
}

fn qwen4_ref_plugin_path() -> PathBuf {
    if let Some(path) = std::env::var_os("KESTREL_REF_PLUGIN_PATH") {
        return PathBuf::from(path);
    }
    let debug_dir = match std::env::var_os("CARGO_TARGET_DIR") {
        Some(target_dir) => PathBuf::from(target_dir).join("debug"),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("target")
            .join("debug"),
    };
    let library = if cfg!(target_os = "windows") {
        "kestrel_backend_cpu.dll"
    } else if cfg!(target_os = "macos") {
        "libkestrel_backend_cpu.dylib"
    } else {
        "libkestrel_backend_cpu.so"
    };
    debug_dir.join(library)
}

fn qwen4_mini_model_dir() -> PathBuf {
    std::env::var_os("KESTREL_TEST_MODEL_DIR")
        .map(PathBuf::from)
        .expect("set KESTREL_TEST_MODEL_DIR to the mini-qwen4-moe-160m model directory")
}

fn read_output_logits(
    ctx: &Context,
    stream: &Stream,
    output: &crate::qwen4::Qwen4ForwardOutput,
) -> Vec<f32> {
    let elem_size = dtype_size_bytes(output.logits_dtype).expect("dtype element size");
    let count = output
        .rows
        .checked_mul(output.vocab_size)
        .expect("logits element count");
    let mut bytes = vec![0_u8; count * elem_size];
    ctx.copy_d2h(stream, &output.logits, 0, &mut bytes)
        .expect("copy logits device to host");
    decode_to_f32(&bytes, output.logits_dtype).expect("decode logits")
}

fn run_prefill(ctx: &Context, stream: &Stream, model: &mut Qwen4Model, prompt: &[u32]) -> Vec<f32> {
    let len = prompt.len();
    let positions: Vec<u32> = (0..len as u32).collect();
    let slot_mapping: Vec<i32> = (0..len as i32).collect();
    let seq_lens = [len as u32];
    let query_lens = [len as u32];
    let seq_slots = [0_u32];
    let block_table = [0_i32, 1, 2, 3];
    let output = model
        .forward(
            ctx,
            stream,
            &Qwen4ForwardInput {
                token_ids: prompt,
                positions: &positions,
                slot_mapping: &slot_mapping,
                block_table: &block_table,
                max_blocks_per_seq: 4,
                seq_lens: &seq_lens,
                query_lens: &query_lens,
                seq_slots: &seq_slots,
            },
        )
        .expect("Qwen4 offload prefill forward");
    read_output_logits(ctx, stream, &output)
}

fn max_abs_diff(actual: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "logits length mismatch");
    actual
        .iter()
        .zip(expected)
        .map(|(&left, &right)| (f64::from(left) - f64::from(right)).abs())
        .fold(0.0_f64, f64::max)
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and mini-qwen4-moe-160m model/checkpoint"]
fn qwen4_mini_offload_matches_resident_with_cpu_fallback_and_file_cache() {
    const MAX_CONTEXT: usize = 128;
    const BLOCK_SIZE: usize = 16;
    const NUM_KV_BLOCKS: usize = 32;
    const PROMPT: [u32; 4] = [1, 100, 200, 300];
    const LOGIT_TOLERANCE: f64 = 2e-2;

    let plugin_path = qwen4_ref_plugin_path();
    assert!(
        plugin_path.is_file(),
        "built kestrel-backend-cpu cdylib not found at {}; build it with `cargo build --manifest-path crates/Cargo.toml -p kestrel-backend-cpu`",
        plugin_path.display()
    );
    let model_dir = qwen4_mini_model_dir();
    let reader = WeightReader::open(&model_dir.join("model.safetensors")).expect("reader");
    let config = Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("config");
    let plugin = Plugin::load(&plugin_path).expect("load ref plugin");
    let ctx = plugin.open_context(0).expect("context");
    let stream = ctx.create_stream().expect("stream");
    let options = Qwen4LoadOptions {
        dense: Qwen4WeightQuant::W8PerChannel,
        experts: Qwen4WeightQuant::W4Group32,
    };

    let mut resident = Qwen4Model::load(
        &ctx,
        &stream,
        config.clone(),
        &reader,
        Qwen4LoadConfig {
            compute_dtype: kestrel_backend_abi::KESTREL_DTYPE_F32,
            max_context: MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: NUM_KV_BLOCKS,
            active_state_slots: 1,
            prefix_state_slots: 0,
            options,
            offload: None,
            kv_tier: None,
        },
    )
    .expect("load resident model");
    assert!(!resident.offload_enabled());
    assert!(resident.expert_offload_stats().is_none());
    let resident_logits = run_prefill(&ctx, &stream, &mut resident, &PROMPT);
    drop(resident);

    // CPU-only offload (zero device cache slots): every selected routed expert
    // goes through the host quantized kernels.
    let cpu_only = Qwen4OffloadConfig {
        vram_cache_bytes: 0,
        store_dir: None,
    };
    let mut offloaded = Qwen4Model::load(
        &ctx,
        &stream,
        config.clone(),
        &reader,
        Qwen4LoadConfig {
            compute_dtype: kestrel_backend_abi::KESTREL_DTYPE_F32,
            max_context: MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: NUM_KV_BLOCKS,
            active_state_slots: 1,
            prefix_state_slots: 0,
            options,
            offload: Some(cpu_only),
            kv_tier: None,
        },
    )
    .expect("load CPU-only offload model");
    assert!(offloaded.offload_enabled());
    let offloaded_logits = run_prefill(&ctx, &stream, &mut offloaded, &PROMPT);
    let diff = max_abs_diff(&offloaded_logits, &resident_logits);
    println!("offload CPU-only max_abs_diff={diff:.9e}");
    assert!(
        diff <= LOGIT_TOLERANCE,
        "CPU-only offload max diff {diff} exceeds {LOGIT_TOLERANCE}"
    );
    let stats = offloaded.expert_offload_stats().expect("offload stats");
    assert_eq!(stats.max_slots, 0);
    assert_eq!(stats.resident_slots, 0);
    assert_eq!(stats.hits, 0);
    assert!(stats.misses > 0, "expected cache misses: {stats:?}");
    assert_eq!(stats.uploads, 0);
    assert_eq!(stats.evictions, 0);
    assert_eq!(stats.upload_bytes, 0);
    assert!(stats.cpu_fallbacks > 0, "expected CPU fallbacks: {stats:?}");
    assert!(stats.store_path.is_none());
    drop(offloaded);

    // Small file-backed cache: slot bytes for W4 gate_up [640, 640] + down
    // [640, 320] = 230400 + 115200 = 345600; two slots force churn/eviction.
    let hidden = config.hidden_size as u64;
    let intermediate = config.moe_intermediate_size as u64;
    let (gu_data, gu_scales) =
        matrix_byte_lengths(QuantFormat::W4Group32, 2 * intermediate, hidden).expect("gu bytes");
    let (down_data, down_scales) =
        matrix_byte_lengths(QuantFormat::W4Group32, hidden, intermediate).expect("down bytes");
    let slot_bytes = gu_data + gu_scales + down_data + down_scales;
    let temp = TempDir::new("e2e-file-cache");
    let file_cache = Qwen4OffloadConfig {
        vram_cache_bytes: slot_bytes * 2,
        store_dir: Some(temp.path.clone()),
    };
    let mut cached = Qwen4Model::load(
        &ctx,
        &stream,
        config,
        &reader,
        Qwen4LoadConfig {
            compute_dtype: kestrel_backend_abi::KESTREL_DTYPE_F32,
            max_context: MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: NUM_KV_BLOCKS,
            active_state_slots: 1,
            prefix_state_slots: 0,
            options,
            offload: Some(file_cache),
            kv_tier: None,
        },
    )
    .expect("load file-cached offload model");
    let cached_logits = run_prefill(&ctx, &stream, &mut cached, &PROMPT);
    let cached_diff = max_abs_diff(&cached_logits, &resident_logits);
    println!("offload file-cache max_abs_diff={cached_diff:.9e}");
    assert!(
        cached_diff <= LOGIT_TOLERANCE,
        "file-cached offload max diff {cached_diff} exceeds {LOGIT_TOLERANCE}"
    );
    let stats = cached.expert_offload_stats().expect("file cache stats");
    assert_eq!(stats.max_slots, 2);
    assert!(stats.resident_slots <= 2);
    assert!(stats.misses > 0, "expected misses: {stats:?}");
    assert!(stats.uploads > 0, "expected uploads: {stats:?}");
    assert!(stats.upload_bytes > 0, "expected upload bytes: {stats:?}");
    assert!(stats.cpu_fallbacks > 0, "expected CPU fallbacks: {stats:?}");
    let expected_path = temp.path.join("experts.qpack");
    assert_eq!(stats.store_path.as_deref(), Some(expected_path.as_path()));
    let pack_len = std::fs::metadata(&expected_path)
        .expect("pack metadata")
        .len();
    assert!(pack_len >= 4096, "pack header missing/short: {pack_len}");
}

fn write_packed_safetensors(path: &std::path::Path, tensors: &[(&str, &[u64], &[f32])]) {
    use std::io::Write;

    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for &(name, shape, values) in tensors {
        let start = data.len();
        for &value in values {
            data.extend_from_slice(&value.to_ne_bytes());
        }
        let end = data.len();
        header.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::Value::Object(header).to_string().into_bytes();
    let mut file = std::fs::File::create(path).expect("create safetensors");
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .expect("write header length");
    file.write_all(&header_bytes).expect("write header");
    file.write_all(&data).expect("write data");
}

fn quantize_expected(
    values: &[f32],
    rows: u64,
    cols: u64,
    format: QuantFormat,
    label: &str,
) -> (Vec<u8>, Vec<u8>) {
    match format {
        QuantFormat::W4Group32 => quantize_w4_group32(values, rows, cols, label).expect("w4"),
        QuantFormat::W8PerChannel => {
            quantize_w8_per_channel(values, rows, cols, label).expect("w8")
        }
    }
}

#[test]
fn packed_safetensors_offload_helper_streams_per_expert_canonical_bytes() {
    let experts = 2_u64;
    let intermediate = 32_u64;
    let hidden = 64_u64;
    let two_intermediate = intermediate * 2;
    for format in [QuantFormat::W4Group32, QuantFormat::W8PerChannel] {
        let temp = TempDir::new(&format!("packed-{}", format_code(format)));
        let path = temp.path.join("model.safetensors");
        let gate_up_values = sample_values(experts * two_intermediate, hidden);
        let down_values = sample_values(experts * hidden, intermediate);
        write_packed_safetensors(
            &path,
            &[
                (
                    "model.layers.0.mlp.experts.gate_up_proj",
                    &[experts, two_intermediate, hidden],
                    &gate_up_values,
                ),
                (
                    "model.layers.0.mlp.experts.down_proj",
                    &[experts, hidden, intermediate],
                    &down_values,
                ),
            ],
        );
        let reader = WeightReader::open(&path).expect("reader");
        let target = super::OffloadLoad::new(format, None).expect("offload load target");
        let descriptors = super::load_experts::load_offloaded_hf_experts_packed(
            &reader,
            &target,
            "model.layers.0.mlp",
            0,
            usize::try_from(experts).expect("experts"),
            intermediate,
            hidden,
        )
        .expect("packed offload load");
        assert_eq!(
            descriptors.len(),
            usize::try_from(experts).expect("experts")
        );
        let store = target.into_store().expect("seal store");
        let gate_up_block = usize::try_from(two_intermediate * hidden).expect("block");
        let down_block = usize::try_from(hidden * intermediate).expect("block");
        for (expert, descriptor) in descriptors.iter().enumerate() {
            let fetched = store.fetch_expert(descriptor).expect("fetch packed expert");
            let gate_slice = &gate_up_values[expert * gate_up_block..(expert + 1) * gate_up_block];
            let down_slice = &down_values[expert * down_block..(expert + 1) * down_block];
            let (expected_gu_data, expected_gu_scales) =
                quantize_expected(gate_slice, two_intermediate, hidden, format, "packed-gu");
            let (expected_down_data, expected_down_scales) =
                quantize_expected(down_slice, hidden, intermediate, format, "packed-down");
            assert_eq!(fetched.gate_up_data, expected_gu_data);
            assert_eq!(fetched.gate_up_scales, expected_gu_scales);
            assert_eq!(fetched.down_data, expected_down_data);
            assert_eq!(fetched.down_scales, expected_down_scales);
            assert_eq!(descriptor.gate_up.format, MatrixFormat::Canonical(format));
            assert_eq!(descriptor.gate_up.rows as u64, two_intermediate);
            assert_eq!(descriptor.gate_up.cols as u64, hidden);
            assert_eq!(descriptor.down.rows as u64, hidden);
            assert_eq!(descriptor.down.cols as u64, intermediate);
        }
    }
}
