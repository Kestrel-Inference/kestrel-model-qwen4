// SPDX-License-Identifier: Apache-2.0

//! End-to-end checks for host-tiered Qwen4 full-attention KV storage with
//! 4KiB page backing and staged QSA attention on the mini checkpoint.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use kestrel_backend::{Context, Plugin, Stream};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_model_qwen4::{
    KvTierStats, ModelError, Qwen4ForwardInput, Qwen4ForwardOutput, Qwen4KvQuant,
    Qwen4KvTierConfig, Qwen4LoadOptions, Qwen4Model, Qwen4OffloadConfig, Qwen4TextConfig,
    Qwen4WeightQuant,
};
use kestrel_weights::{WeightReader, decode_to_f32, dtype_size_bytes};

const BLOCK_SIZE: usize = 16;
const MAX_CONTEXT: usize = 1024;
const NUM_KV_BLOCKS: usize = 64;
const MAX_BLOCKS_PER_SEQ: usize = 64;
const STATE_SLOTS: usize = 1;
const VOCAB_SIZE: usize = 6400;
const PROMPT_LEN: usize = 18;
const LOGIT_TOLERANCE: f64 = 1e-4;
const LARGE_RAM_CACHE_BYTES: u64 = 8 * 1024 * 1024;
const PAGE_SIZE: u64 = 4096;
/// Logit tolerances for tiered KV quantization vs resident f32 attention on the
/// mini checkpoint (none stays <=1e-4). Measured max_abs_diff: int8 <=0.101,
/// fp8 <=1.082, w4 <=1.497 across prefill/decode, backings and offload combos.
const INT8_LOGIT_TOLERANCE: f64 = 0.25;
const FP8_LOGIT_TOLERANCE: f64 = 2.0;
const W4_LOGIT_TOLERANCE: f64 = 2.5;

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kestrel-kv-tier-e2e-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn resolve_plugin_path() -> PathBuf {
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

fn require_plugin_path() -> PathBuf {
    let plugin_path = resolve_plugin_path();
    assert!(
        plugin_path.is_file(),
        "built backend plugin not found at {}; build it or set KESTREL_REF_PLUGIN_PATH",
        plugin_path.display()
    );
    plugin_path
}

fn resolve_model_dir() -> PathBuf {
    std::env::var_os("KESTREL_TEST_MODEL_DIR")
        .map(PathBuf::from)
        .expect("set KESTREL_TEST_MODEL_DIR to the mini-qwen4-moe-160m model directory")
}

fn read_logits(ctx: &Context, stream: &Stream, output: &Qwen4ForwardOutput) -> Vec<f32> {
    let elem_size = dtype_size_bytes(output.logits_dtype).expect("dtype element size");
    let count = output
        .rows
        .checked_mul(output.vocab_size)
        .expect("logits element count");
    let bytes_len = count.checked_mul(elem_size).expect("logits byte count");
    let mut bytes = vec![0_u8; bytes_len];
    ctx.copy_d2h(stream, &output.logits, 0, &mut bytes)
        .expect("copy logits device to host");
    decode_to_f32(&bytes, output.logits_dtype).expect("decode logits")
}

fn max_abs_diff(actual: &[f32], expected: &[f32], label: &str) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{label} length mismatch");
    let mut maximum = 0.0_f64;
    for (&got, &want) in actual.iter().zip(expected.iter()) {
        let diff = (f64::from(got) - f64::from(want)).abs();
        if diff > maximum {
            maximum = diff;
        }
    }
    println!("{label}: max_abs_diff={maximum:.9e}");
    maximum
}

#[allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
fn run_forward(
    ctx: &Context,
    stream: &Stream,
    model: &mut Qwen4Model,
    token_ids: &[u32],
    start_position: u32,
    seq_len: u32,
    query_len: u32,
    block_table: &[i32],
) -> Vec<f32> {
    let len = u32::try_from(token_ids.len()).expect("token batch length");
    let positions: Vec<u32> = (start_position..start_position + len).collect();
    let slot_mapping: Vec<i32> = positions
        .iter()
        .map(|&position| i32::try_from(position).expect("slot mapping"))
        .collect();
    let output = model
        .forward(
            ctx,
            stream,
            &Qwen4ForwardInput {
                token_ids,
                positions: &positions,
                slot_mapping: &slot_mapping,
                block_table,
                max_blocks_per_seq: MAX_BLOCKS_PER_SEQ,
                seq_lens: &[seq_len],
                query_lens: &[query_len],
                seq_slots: &[0],
            },
        )
        .expect("Qwen4 forward");
    assert_eq!(output.rows, token_ids.len());
    assert_eq!(output.vocab_size, VOCAB_SIZE);
    read_logits(ctx, stream, &output)
}

fn load_resident(
    ctx: &Context,
    stream: &Stream,
    config: Qwen4TextConfig,
    reader: &WeightReader,
) -> Qwen4Model {
    Qwen4Model::load(
        ctx,
        stream,
        config,
        reader,
        KESTREL_DTYPE_F32,
        MAX_CONTEXT,
        BLOCK_SIZE,
        NUM_KV_BLOCKS,
        STATE_SLOTS,
    )
    .expect("load resident Qwen4 model")
}

fn load_tiered(
    ctx: &Context,
    stream: &Stream,
    config: Qwen4TextConfig,
    reader: &WeightReader,
    tier: Qwen4KvTierConfig,
) -> Qwen4Model {
    Qwen4Model::load_with_prefix_slots_offload_and_kv_tier(
        ctx,
        stream,
        config,
        reader,
        KESTREL_DTYPE_F32,
        MAX_CONTEXT,
        BLOCK_SIZE,
        NUM_KV_BLOCKS,
        STATE_SLOTS,
        0,
        Qwen4LoadOptions::for_reader(reader),
        None,
        Some(tier),
    )
    .expect("load tiered Qwen4 model")
}

fn expected_store_bytes(config: &Qwen4TextConfig, quant: Qwen4KvQuant) -> u64 {
    let kv_layers = (0..config.num_hidden_layers)
        .filter(|&layer| {
            config.layer_kind(layer) == Some(kestrel_model_qwen4::Qwen4LayerKind::IndexedAttention)
        })
        .count() as u64;
    let elements = config.num_key_value_heads as u64 * config.head_dim as u64;
    let storage_row_bytes = match quant {
        Qwen4KvQuant::None => elements * std::mem::size_of::<f32>() as u64,
        Qwen4KvQuant::Int8 | Qwen4KvQuant::Fp8 => elements + 2,
        Qwen4KvQuant::W4 => elements / 2 + (elements / 32) * 2,
    };
    let matrix_bytes = BLOCK_SIZE as u64 * storage_row_bytes;
    let total_bytes = kv_layers * NUM_KV_BLOCKS as u64 * 2 * matrix_bytes;
    total_bytes.div_ceil(PAGE_SIZE) * PAGE_SIZE
}

fn quant_logit_tolerance(quant: Qwen4KvQuant) -> f64 {
    match quant {
        Qwen4KvQuant::None => LOGIT_TOLERANCE,
        Qwen4KvQuant::Int8 => INT8_LOGIT_TOLERANCE,
        Qwen4KvQuant::Fp8 => FP8_LOGIT_TOLERANCE,
        Qwen4KvQuant::W4 => W4_LOGIT_TOLERANCE,
    }
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and mini-qwen4-moe-160m model/checkpoint"]
fn qwen4_kv_tier_e2e() {
    let plugin_path = require_plugin_path();
    let model_dir = resolve_model_dir();
    let config =
        Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("parse mini config");
    assert!(
        config.qsa_enabled(MAX_CONTEXT),
        "mini config must enable QSA at max_context {MAX_CONTEXT}"
    );
    let reader = WeightReader::open(&model_dir.join("model.safetensors"))
        .expect("open mini model.safetensors");
    let plugin = Plugin::load(&plugin_path).expect("load backend plugin");
    let ctx = plugin.open_context(0).expect("open backend context");
    let stream = ctx.create_stream().expect("create stream");
    let block_table: Vec<i32> = (0..MAX_BLOCKS_PER_SEQ as i32).collect();
    let prompt: Vec<u32> = (0..PROMPT_LEN)
        .map(|index| u32::try_from(1 + (index * 37) % 6399).expect("prompt token"))
        .collect();
    let prompt_len = u32::try_from(PROMPT_LEN).expect("prompt length");
    let decode_token = [42_u32];

    let dense_only_context = config.indexer_selected_width();
    assert!(!config.qsa_enabled(dense_only_context));
    let rejected = Qwen4Model::load_with_prefix_slots_offload_and_kv_tier(
        &ctx,
        &stream,
        config.clone(),
        &reader,
        KESTREL_DTYPE_F32,
        dense_only_context,
        BLOCK_SIZE,
        NUM_KV_BLOCKS,
        STATE_SLOTS,
        0,
        Qwen4LoadOptions::for_reader(&reader),
        None,
        Some(Qwen4KvTierConfig {
            ram_cache_bytes: LARGE_RAM_CACHE_BYTES,
            store_dir: None,
            ..Default::default()
        }),
    );
    assert!(matches!(rejected, Err(ModelError::Unsupported(_))));

    let resident_logits = {
        let mut resident = load_resident(&ctx, &stream, config.clone(), &reader);
        assert!(!resident.kv_tier_enabled());
        assert_eq!(resident.kv_tier_stats(), None);
        let prefill = run_forward(
            &ctx,
            &stream,
            &mut resident,
            &prompt,
            0,
            prompt_len,
            prompt_len,
            &block_table,
        );
        let decode = run_forward(
            &ctx,
            &stream,
            &mut resident,
            &decode_token,
            prompt_len,
            prompt_len + 1,
            1,
            &block_table,
        );
        (prefill, decode)
    };

    let cases: [(&str, u64, bool); 3] = [
        ("file-large", LARGE_RAM_CACHE_BYTES, false),
        ("file-tiny", 0, true),
        ("memory", LARGE_RAM_CACHE_BYTES, false),
    ];
    for (label, ram_cache_bytes, expect_churn) in cases {
        let temp = TempDir::new(label);
        let file_backed = label != "memory";
        let tier = Qwen4KvTierConfig {
            ram_cache_bytes,
            store_dir: file_backed.then(|| temp.path().to_path_buf()),
            ..Default::default()
        };
        let mut model = load_tiered(&ctx, &stream, config.clone(), &reader, tier);
        assert!(model.kv_tier_enabled());
        assert_eq!(model.kv_tier_stats(), Some(KvTierStats::default()));
        let prefill = run_forward(
            &ctx,
            &stream,
            &mut model,
            &prompt,
            0,
            prompt_len,
            prompt_len,
            &block_table,
        );
        let prefill_stats = model.kv_tier_stats().expect("tier stats after prefill");
        assert!(prefill_stats.page_writes > 0, "{label} page writes");
        assert!(prefill_stats.page_reads > 0, "{label} page reads");
        assert!(prefill_stats.cache_misses > 0, "{label} cache misses");
        assert!(prefill_stats.attention_calls > 0, "{label} attention calls");
        assert!(prefill_stats.staged_tokens > 0, "{label} staged tokens");
        if expect_churn {
            assert!(prefill_stats.evictions > 0, "{label} evictions");
        } else {
            assert!(prefill_stats.cache_hits > 0, "{label} cache hits");
        }
        let prefill_diff = max_abs_diff(&prefill, &resident_logits.0, &format!("{label} prefill"));
        assert!(
            prefill_diff <= LOGIT_TOLERANCE,
            "{label} prefill diff {prefill_diff:.6e} exceeds {LOGIT_TOLERANCE}"
        );

        let decode = run_forward(
            &ctx,
            &stream,
            &mut model,
            &decode_token,
            prompt_len,
            prompt_len + 1,
            1,
            &block_table,
        );
        let decode_stats = model.kv_tier_stats().expect("tier stats after decode");
        assert!(decode_stats.page_writes > prefill_stats.page_writes);
        assert!(decode_stats.attention_calls > prefill_stats.attention_calls);
        assert!(decode_stats.staged_tokens > prefill_stats.staged_tokens);
        let decode_diff = max_abs_diff(&decode, &resident_logits.1, &format!("{label} decode"));
        assert!(
            decode_diff <= LOGIT_TOLERANCE,
            "{label} decode diff {decode_diff:.6e} exceeds {LOGIT_TOLERANCE}"
        );
        if file_backed {
            let path = temp.path().join("kv-pages.bin");
            let bytes = std::fs::metadata(&path)
                .expect("kv-pages.bin metadata")
                .len();
            assert_eq!(
                bytes,
                expected_store_bytes(&config, Qwen4KvQuant::None),
                "{label} page file size"
            );
        }
        println!("{label} stats: {decode_stats:?}");
    }
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and mini-qwen4-moe-160m model/checkpoint"]
fn qwen4_kv_tier_with_expert_offload_e2e() {
    const PROMPT: [u32; 4] = [1, 100, 200, 300];
    const LOGIT_TOLERANCE: f64 = 1e-4;

    let plugin_path = require_plugin_path();
    let model_dir = resolve_model_dir();
    let config =
        Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("parse mini config");
    assert!(config.qsa_enabled(MAX_CONTEXT));
    let reader = WeightReader::open(&model_dir.join("model.safetensors"))
        .expect("open mini model.safetensors");
    let plugin = Plugin::load(&plugin_path).expect("load backend plugin");
    let ctx = plugin.open_context(0).expect("open backend context");
    let stream = ctx.create_stream().expect("create stream");
    let block_table: Vec<i32> = (0..MAX_BLOCKS_PER_SEQ as i32).collect();
    let prompt_len = u32::try_from(PROMPT.len()).expect("prompt length");
    let options = Qwen4LoadOptions {
        dense: Qwen4WeightQuant::W8PerChannel,
        experts: Qwen4WeightQuant::W4Group32,
    };

    let resident_logits = {
        let mut resident = Qwen4Model::load_with_prefix_slots_offload_and_kv_tier(
            &ctx,
            &stream,
            config.clone(),
            &reader,
            KESTREL_DTYPE_F32,
            MAX_CONTEXT,
            BLOCK_SIZE,
            NUM_KV_BLOCKS,
            STATE_SLOTS,
            0,
            options,
            None,
            None,
        )
        .expect("load quantized resident model");
        run_forward(
            &ctx,
            &stream,
            &mut resident,
            &PROMPT,
            0,
            prompt_len,
            prompt_len,
            &block_table,
        )
    };

    let temp = TempDir::new("offload-combined");
    let mut combined = Qwen4Model::load_with_prefix_slots_offload_and_kv_tier(
        &ctx,
        &stream,
        config,
        &reader,
        KESTREL_DTYPE_F32,
        MAX_CONTEXT,
        BLOCK_SIZE,
        NUM_KV_BLOCKS,
        STATE_SLOTS,
        0,
        options,
        Some(Qwen4OffloadConfig {
            vram_cache_bytes: 0,
            store_dir: None,
        }),
        Some(Qwen4KvTierConfig {
            ram_cache_bytes: 1024 * 1024,
            store_dir: Some(temp.path().to_path_buf()),
            ..Default::default()
        }),
    )
    .expect("load combined expert-offload and KV-tier model");
    assert!(combined.offload_enabled());
    assert!(combined.kv_tier_enabled());
    let logits = run_forward(
        &ctx,
        &stream,
        &mut combined,
        &PROMPT,
        0,
        prompt_len,
        prompt_len,
        &block_table,
    );
    let diff = max_abs_diff(&logits, &resident_logits, "offload+kv-tier prefill");
    assert!(
        diff <= LOGIT_TOLERANCE,
        "offload+kv-tier diff {diff:.6e} exceeds {LOGIT_TOLERANCE}"
    );
    let offload_stats = combined
        .expert_offload_stats()
        .expect("expert offload stats");
    assert!(offload_stats.cpu_fallbacks > 0, "{offload_stats:?}");
    let tier_stats = combined.kv_tier_stats().expect("tier stats");
    assert!(tier_stats.page_writes > 0, "{tier_stats:?}");
    assert!(tier_stats.page_reads > 0, "{tier_stats:?}");
    assert!(tier_stats.attention_calls > 0, "{tier_stats:?}");
    assert!(tier_stats.staged_tokens > 0, "{tier_stats:?}");
    println!("offload+kv-tier stats: offload={offload_stats:?} tier={tier_stats:?}");
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and mini-qwen4-moe-160m model/checkpoint"]
fn qwen4_kv_tier_quant_e2e() {
    let plugin_path = require_plugin_path();
    let model_dir = resolve_model_dir();
    let config =
        Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("parse mini config");
    assert!(config.qsa_enabled(MAX_CONTEXT));
    assert_eq!(
        (config.num_key_value_heads * config.head_dim) % 32,
        0,
        "mini config row width must be divisible by 32 for w4"
    );
    let reader = WeightReader::open(&model_dir.join("model.safetensors"))
        .expect("open mini model.safetensors");
    let plugin = Plugin::load(&plugin_path).expect("load backend plugin");
    let ctx = plugin.open_context(0).expect("open backend context");
    let stream = ctx.create_stream().expect("create stream");
    let block_table: Vec<i32> = (0..MAX_BLOCKS_PER_SEQ as i32).collect();
    let prompt: Vec<u32> = (0..PROMPT_LEN)
        .map(|index| u32::try_from(1 + (index * 37) % 6399).expect("prompt token"))
        .collect();
    let prompt_len = u32::try_from(PROMPT_LEN).expect("prompt length");
    let decode_token = [42_u32];

    let mut bad_config = config.clone();
    bad_config.head_dim += 1;
    let rejected = Qwen4Model::load_with_prefix_slots_offload_and_kv_tier(
        &ctx,
        &stream,
        bad_config,
        &reader,
        KESTREL_DTYPE_F32,
        MAX_CONTEXT,
        BLOCK_SIZE,
        NUM_KV_BLOCKS,
        STATE_SLOTS,
        0,
        Qwen4LoadOptions::for_reader(&reader),
        None,
        Some(Qwen4KvTierConfig {
            ram_cache_bytes: LARGE_RAM_CACHE_BYTES,
            store_dir: None,
            quant: Qwen4KvQuant::W4,
        }),
    );
    match rejected {
        Err(ModelError::Config(message)) => {
            assert!(
                message.contains("divisible by 32"),
                "unexpected config error: {message}"
            );
        }
        _ => panic!("w4 with row width not divisible by 32 must fail at tier init"),
    }

    let resident_logits = {
        let mut resident = load_resident(&ctx, &stream, config.clone(), &reader);
        let prefill = run_forward(
            &ctx,
            &stream,
            &mut resident,
            &prompt,
            0,
            prompt_len,
            prompt_len,
            &block_table,
        );
        let decode = run_forward(
            &ctx,
            &stream,
            &mut resident,
            &decode_token,
            prompt_len,
            prompt_len + 1,
            1,
            &block_table,
        );
        (prefill, decode)
    };
    let resident_scale = resident_logits
        .0
        .iter()
        .fold(0.0f32, |acc, &value| acc.max(value.abs()));
    println!("resident logit max_abs={resident_scale:.6}");

    for quant in [Qwen4KvQuant::Int8, Qwen4KvQuant::Fp8, Qwen4KvQuant::W4] {
        let tolerance = quant_logit_tolerance(quant);
        let cases: [(&str, u64, bool); 2] = [
            ("memory-large", LARGE_RAM_CACHE_BYTES, false),
            ("file-tiny", 0, true),
        ];
        for (case, ram_cache_bytes, expect_churn) in cases {
            let label = format!("{quant:?}-{case}").to_ascii_lowercase();
            let temp = TempDir::new(&label);
            let file_backed = expect_churn;
            let tier = Qwen4KvTierConfig {
                ram_cache_bytes,
                store_dir: file_backed.then(|| temp.path().to_path_buf()),
                quant,
            };
            let mut model = load_tiered(&ctx, &stream, config.clone(), &reader, tier);
            assert_eq!(model.kv_tier_stats().map(|stats| stats.quant), Some(quant));
            let prefill = run_forward(
                &ctx,
                &stream,
                &mut model,
                &prompt,
                0,
                prompt_len,
                prompt_len,
                &block_table,
            );
            let prefill_stats = model.kv_tier_stats().expect("stats after prefill");
            assert_eq!(prefill_stats.quant, quant, "{label}");
            assert!(prefill_stats.page_writes > 0, "{label} page writes");
            assert!(prefill_stats.page_reads > 0, "{label} page reads");
            assert!(prefill_stats.cache_misses > 0, "{label} cache misses");
            assert!(prefill_stats.attention_calls > 0, "{label} attention calls");
            assert!(prefill_stats.staged_tokens > 0, "{label} staged tokens");
            if expect_churn {
                assert!(prefill_stats.evictions > 0, "{label} evictions");
            } else {
                assert!(prefill_stats.cache_hits > 0, "{label} cache hits");
            }
            let prefill_diff =
                max_abs_diff(&prefill, &resident_logits.0, &format!("{label} prefill"));
            assert!(
                prefill_diff <= tolerance,
                "{label} prefill diff {prefill_diff:.6e} exceeds {tolerance}"
            );

            let decode = run_forward(
                &ctx,
                &stream,
                &mut model,
                &decode_token,
                prompt_len,
                prompt_len + 1,
                1,
                &block_table,
            );
            let decode_stats = model.kv_tier_stats().expect("stats after decode");
            assert!(
                decode_stats.page_writes > prefill_stats.page_writes,
                "{label}"
            );
            assert!(
                decode_stats.attention_calls > prefill_stats.attention_calls,
                "{label}"
            );
            assert!(
                decode_stats.staged_tokens > prefill_stats.staged_tokens,
                "{label}"
            );
            let decode_diff = max_abs_diff(&decode, &resident_logits.1, &format!("{label} decode"));
            assert!(
                decode_diff <= tolerance,
                "{label} decode diff {decode_diff:.6e} exceeds {tolerance}"
            );
            if file_backed {
                let bytes = std::fs::metadata(temp.path().join("kv-pages.bin"))
                    .expect("kv-pages.bin metadata")
                    .len();
                assert_eq!(
                    bytes,
                    expected_store_bytes(&config, quant),
                    "{label} page file size"
                );
            }
            println!("{label} stats: {decode_stats:?}");
        }
    }
}

#[test]
#[ignore = "requires built kestrel-backend-cpu cdylib and mini-qwen4-moe-160m model/checkpoint"]
fn qwen4_kv_tier_quant_with_expert_offload_e2e() {
    const PROMPT: [u32; 4] = [1, 100, 200, 300];

    let plugin_path = require_plugin_path();
    let model_dir = resolve_model_dir();
    let config =
        Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("parse mini config");
    assert!(config.qsa_enabled(MAX_CONTEXT));
    let reader = WeightReader::open(&model_dir.join("model.safetensors"))
        .expect("open mini model.safetensors");
    let plugin = Plugin::load(&plugin_path).expect("load backend plugin");
    let ctx = plugin.open_context(0).expect("open backend context");
    let stream = ctx.create_stream().expect("create stream");
    let block_table: Vec<i32> = (0..MAX_BLOCKS_PER_SEQ as i32).collect();
    let prompt_len = u32::try_from(PROMPT.len()).expect("prompt length");
    let options = Qwen4LoadOptions {
        dense: Qwen4WeightQuant::W8PerChannel,
        experts: Qwen4WeightQuant::W4Group32,
    };
    let resident_logits = {
        let mut resident = Qwen4Model::load_with_prefix_slots_offload_and_kv_tier(
            &ctx,
            &stream,
            config.clone(),
            &reader,
            KESTREL_DTYPE_F32,
            MAX_CONTEXT,
            BLOCK_SIZE,
            NUM_KV_BLOCKS,
            STATE_SLOTS,
            0,
            options,
            None,
            None,
        )
        .expect("load quantized resident model");
        run_forward(
            &ctx,
            &stream,
            &mut resident,
            &PROMPT,
            0,
            prompt_len,
            prompt_len,
            &block_table,
        )
    };

    for quant in [Qwen4KvQuant::Int8, Qwen4KvQuant::Fp8, Qwen4KvQuant::W4] {
        let label = format!("offload+quant-{quant:?}").to_ascii_lowercase();
        let temp = TempDir::new(&label);
        let mut combined = Qwen4Model::load_with_prefix_slots_offload_and_kv_tier(
            &ctx,
            &stream,
            config.clone(),
            &reader,
            KESTREL_DTYPE_F32,
            MAX_CONTEXT,
            BLOCK_SIZE,
            NUM_KV_BLOCKS,
            STATE_SLOTS,
            0,
            options,
            Some(Qwen4OffloadConfig {
                vram_cache_bytes: 0,
                store_dir: None,
            }),
            Some(Qwen4KvTierConfig {
                ram_cache_bytes: 1024 * 1024,
                store_dir: Some(temp.path().to_path_buf()),
                quant,
            }),
        )
        .expect("load combined expert-offload and quantized KV-tier model");
        assert!(combined.offload_enabled());
        assert!(combined.kv_tier_enabled());
        let logits = run_forward(
            &ctx,
            &stream,
            &mut combined,
            &PROMPT,
            0,
            prompt_len,
            prompt_len,
            &block_table,
        );
        let tolerance = quant_logit_tolerance(quant);
        let diff = max_abs_diff(&logits, &resident_logits, &format!("{label} prefill"));
        assert!(
            diff <= tolerance,
            "{label} diff {diff:.6e} exceeds {tolerance}"
        );
        let offload_stats = combined
            .expert_offload_stats()
            .expect("expert offload stats");
        assert!(offload_stats.cpu_fallbacks > 0, "{label} {offload_stats:?}");
        let tier_stats = combined.kv_tier_stats().expect("tier stats");
        assert_eq!(tier_stats.quant, quant);
        assert!(tier_stats.page_writes > 0, "{label} {tier_stats:?}");
        assert!(tier_stats.page_reads > 0, "{label} {tier_stats:?}");
        assert!(tier_stats.attention_calls > 0, "{label} {tier_stats:?}");
        assert!(tier_stats.staged_tokens > 0, "{label} {tier_stats:?}");
        println!("{label} stats: offload={offload_stats:?} tier={tier_stats:?}");
    }
}
