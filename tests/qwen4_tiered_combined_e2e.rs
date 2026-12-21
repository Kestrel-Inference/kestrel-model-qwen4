// SPDX-License-Identifier: Apache-2.0

//! Combined tiered Qwen4 end-to-end check: multi-turn chunked prefill with
//! prefix state reuse (block-boundary snapshot/restore), host-tiered QSA KV
//! (4KiB page store), tiered routed-expert offload (file-backed `.qpack` with
//! zero device cache slots), and DFlash2 draft context/proposal together on
//! the mini-Qwen4 checkpoint, compared against a resident cold baseline.
//!
//! Offload and KV-tier configurations come from `KESTREL_EXPERT_VRAM_MB`
//! (`KESTREL_EXPERT_STORE_DIR`) and `KESTREL_KV_TIER_RAM_MB`
//! (`KESTREL_KV_STORE_DIR`) when set; otherwise equivalent file-backed configs
//! are used so the test is deterministic standalone.

use kestrel_model_qwen4::Qwen4LoadConfig;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use kestrel_backend::{Context, Plugin, Stream};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_model_qwen4::{
    DraftRuntime, Qwen4ForwardInput, Qwen4ForwardOutput, Qwen4KvTierConfig, Qwen4LoadOptions,
    Qwen4Model, Qwen4OffloadConfig, Qwen4TextConfig, Qwen4WeightQuant,
};
use kestrel_weights::{WeightReader, decode_to_f32, dtype_size_bytes};

mod qwen4_tiered_combined_fixture;
use qwen4_tiered_combined_fixture::write_draft_fixture;

const BLOCK_SIZE: usize = 6;
const MAX_CONTEXT: usize = 1024;
const NUM_KV_BLOCKS: usize = 64;
const MAX_BLOCKS_PER_SEQ: usize = 64;
const ACTIVE_SLOTS: usize = 1;
const PREFIX_SLOTS: usize = 1;
const PREFILL_CHUNK: usize = 8;
const PROMPT_LEN: usize = 18;
const TURN2_EXTENSION: usize = 8;
const VOCAB_SIZE: usize = 6400;
const LOGIT_TOLERANCE: f64 = 1e-4;

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kestrel-combined-e2e-{label}-{}-{id}",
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

fn prompt_pattern(len: usize, salt: usize) -> Vec<u32> {
    let base = [
        1u32, 100, 200, 300, 832, 311, 234, 1968, 2, 1388, 570, 811, 25, 26,
    ];
    (0..len)
        .map(|index| base[(index + salt) % base.len()])
        .collect()
}

fn extension_tokens(len: usize) -> Vec<u32> {
    (0..len)
        .map(|index| 20 + (index as u32 * 37) % 900)
        .collect()
}

fn read_row_logits(
    ctx: &Context,
    stream: &Stream,
    output: &Qwen4ForwardOutput,
    row: usize,
) -> Result<Vec<f32>, String> {
    let elem_size = dtype_size_bytes(output.logits_dtype)
        .ok_or_else(|| format!("dtype size unavailable for {}", output.logits_dtype))?;
    let row_bytes = output
        .vocab_size
        .checked_mul(elem_size)
        .ok_or_else(|| String::from("logits row bytes overflow"))?;
    let offset = row
        .checked_mul(row_bytes)
        .ok_or_else(|| String::from("logits row offset overflow"))?;
    let mut bytes = vec![0_u8; row_bytes];
    ctx.copy_d2h(stream, &output.logits, offset as u64, &mut bytes)
        .map_err(|error| format!("copy logits row failed: {error}"))?;
    stream
        .sync()
        .map_err(|error| format!("sync logits row failed: {error}"))?;
    decode_to_f32(&bytes, output.logits_dtype).map_err(|error| format!("decode logits: {error}"))
}

fn argmax_row(row: &[f32]) -> u32 {
    let mut best_index = 0usize;
    let mut best_value = row[0];
    for (index, &value) in row.iter().enumerate().skip(1) {
        if value > best_value {
            best_index = index;
            best_value = value;
        }
    }
    u32::try_from(best_index).expect("argmax token id")
}

struct ChunkedPrefill {
    last_logits: Vec<f32>,
    chunks: usize,
    tokens: usize,
}

#[allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
fn run_prefill_segment(
    ctx: &Context,
    stream: &Stream,
    model: &mut Qwen4Model,
    draft: &mut DraftRuntime,
    tokens: &[u32],
    start_position: usize,
    block_table: &[i32],
) -> Result<ChunkedPrefill, String> {
    let mut last_logits = Vec::new();
    let mut chunks = 0usize;
    offset_loop(tokens.len(), |start, end| {
        let chunk = &tokens[start..end];
        let chunk_len = chunk.len();
        let start_abs = start_position + start;
        let positions: Vec<u32> = (start_abs..start_abs + chunk_len)
            .map(|position| u32::try_from(position).expect("position u32"))
            .collect();
        let slot_mapping: Vec<i32> = positions
            .iter()
            .map(|&position| i32::try_from(position).expect("slot mapping i32"))
            .collect();
        let end_abs = u32::try_from(start_abs + chunk_len).expect("seq len u32");
        let query_len = u32::try_from(chunk_len).expect("query len u32");
        let output = model
            .forward(
                ctx,
                stream,
                &Qwen4ForwardInput {
                    token_ids: chunk,
                    positions: &positions,
                    slot_mapping: &slot_mapping,
                    block_table,
                    max_blocks_per_seq: MAX_BLOCKS_PER_SEQ,
                    seq_lens: &[end_abs],
                    query_lens: &[query_len],
                    seq_slots: &[0],
                },
            )
            .map_err(|error| format!("prefill chunk {start_abs} failed: {error}"))?;
        assert_eq!(output.rows, chunk_len);
        assert_eq!(output.vocab_size, VOCAB_SIZE);
        last_logits = read_row_logits(ctx, stream, &output, chunk_len - 1)?;
        let taps = model
            .last_taps()
            .ok_or_else(|| String::from("tap capture was enabled but taps are missing"))?;
        draft
            .append_context_taps(ctx, stream, 0, &taps, 0, chunk_len, start_abs)
            .map_err(|error| format!("append draft context chunk {start_abs} failed: {error}"))?;
        chunks += 1;
        Ok(())
    })?;
    Ok(ChunkedPrefill {
        last_logits,
        chunks,
        tokens: tokens.len(),
    })
}

fn offset_loop(
    len: usize,
    mut body: impl FnMut(usize, usize) -> Result<(), String>,
) -> Result<(), String> {
    let mut start = 0usize;
    while start < len {
        let end = (start + PREFILL_CHUNK).min(len);
        body(start, end)?;
        start = end;
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
fn run_decode_step(
    ctx: &Context,
    stream: &Stream,
    model: &mut Qwen4Model,
    draft: &mut DraftRuntime,
    token: u32,
    position: usize,
    block_table: &[i32],
) -> Result<Vec<f32>, String> {
    let position_u32 = u32::try_from(position).expect("decode position u32");
    let slot_mapping = i32::try_from(position).expect("decode slot mapping");
    let output = model
        .forward(
            ctx,
            stream,
            &Qwen4ForwardInput {
                token_ids: &[token],
                positions: &[position_u32],
                slot_mapping: &[slot_mapping],
                block_table,
                max_blocks_per_seq: MAX_BLOCKS_PER_SEQ,
                seq_lens: &[position_u32 + 1],
                query_lens: &[1],
                seq_slots: &[0],
            },
        )
        .map_err(|error| format!("decode at {position} failed: {error}"))?;
    assert_eq!(output.rows, 1);
    let logits = read_row_logits(ctx, stream, &output, 0)?;
    let taps = model
        .last_taps()
        .ok_or_else(|| String::from("tap capture was enabled but taps are missing"))?;
    draft
        .append_context_taps(ctx, stream, 0, &taps, 0, 1, position)
        .map_err(|error| format!("append draft decode tap failed: {error}"))?;
    Ok(logits)
}

fn compare_logits(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: logits length mismatch {} vs {}",
        actual.len(),
        expected.len()
    );
    let mut maximum = 0.0_f64;
    for (index, (&got, &want)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (f64::from(got) - f64::from(want)).abs();
        if diff > maximum {
            maximum = diff;
        }
        assert!(
            diff <= LOGIT_TOLERANCE,
            "{label}: logit {index} diff {diff:.6e} exceeds {LOGIT_TOLERANCE} (got {got}, want {want})"
        );
    }
    println!("{label}: max_abs_diff={maximum:.9e}");
}

#[allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
fn load_model(
    ctx: &Context,
    stream: &Stream,
    config: Qwen4TextConfig,
    reader: &WeightReader,
    options: Qwen4LoadOptions,
    prefix_slots: usize,
    offload: Option<Qwen4OffloadConfig>,
    kv_tier: Option<Qwen4KvTierConfig>,
) -> Qwen4Model {
    Qwen4Model::load(
        ctx,
        stream,
        config,
        reader,
        Qwen4LoadConfig {
            compute_dtype: KESTREL_DTYPE_F32,
            max_context: MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: NUM_KV_BLOCKS,
            active_state_slots: ACTIVE_SLOTS,
            prefix_state_slots: prefix_slots,
            options,
            offload,
            kv_tier,
        },
    )
    .expect("load Qwen4 model")
}

#[test]
#[ignore = "requires built backend plugin, KESTREL_TEST_MODEL_DIR mini checkpoint, and ~1GB host memory"]
fn qwen4_tiered_combined_e2e() {
    let plugin_path = require_plugin_path();
    let model_dir = resolve_model_dir();
    let config =
        Qwen4TextConfig::from_file(&model_dir.join("config.json")).expect("parse mini config");
    assert!(
        config.qsa_enabled(MAX_CONTEXT),
        "mini config must enable QSA at max_context {MAX_CONTEXT}"
    );
    assert_eq!(config.vocab_size, VOCAB_SIZE);
    let reader = WeightReader::open(&model_dir.join("model.safetensors"))
        .expect("open mini model.safetensors");
    let plugin = Plugin::load(&plugin_path).expect("load backend plugin");
    let ctx = plugin.open_context(0).expect("open backend context");
    let stream = ctx.create_stream().expect("create stream");
    let block_table: Vec<i32> = (0..MAX_BLOCKS_PER_SEQ as i32).collect();

    let temp = TempDir::new("combined");
    let draft_dir = temp.path().join("dflash2-draft");
    let draft_config = write_draft_fixture(&draft_dir, &config);
    let draft_reader = WeightReader::open(&draft_dir.join("model.safetensors"))
        .expect("open draft fixture safetensors");
    let options = Qwen4LoadOptions {
        dense: Qwen4WeightQuant::W8PerChannel,
        experts: Qwen4WeightQuant::W4Group32,
    };

    let offload_config = if std::env::var_os("KESTREL_EXPERT_VRAM_MB").is_some() {
        Qwen4OffloadConfig::from_env()
            .expect("parse KESTREL_EXPERT_VRAM_MB")
            .expect("offload env present")
    } else {
        Qwen4OffloadConfig {
            vram_cache_bytes: 0,
            store_dir: Some(temp.path().join("expert-store")),
        }
    };
    let kv_tier_config = if std::env::var_os("KESTREL_KV_TIER_RAM_MB").is_some() {
        Qwen4KvTierConfig::from_env()
            .expect("parse KESTREL_KV_TIER_RAM_MB")
            .expect("kv tier env present")
    } else {
        Qwen4KvTierConfig {
            ram_cache_bytes: 1024 * 1024,
            store_dir: Some(temp.path().join("kv-store")),
            ..Default::default()
        }
    };
    println!("combined configs: offload={offload_config:?} kv_tier={kv_tier_config:?}");

    let p1 = prompt_pattern(PROMPT_LEN, 0);
    assert_eq!(p1.len(), PROMPT_LEN);
    assert_eq!(
        p1.len() % BLOCK_SIZE,
        0,
        "turn 1 prompt must be block aligned"
    );
    assert_ne!(
        p1.len() % config.indexer_compress_ratio,
        0,
        "block-boundary snapshot must carry non-empty QSA tail state"
    );

    // ---- Resident cold baseline ----
    let (
        baseline_p1_prefill,
        g1,
        baseline_decode1,
        p2,
        baseline_p2_prefill,
        g2,
        baseline_decode2,
        baseline_proposals,
    ) = {
        let mut model = load_model(
            &ctx,
            &stream,
            config.clone(),
            &reader,
            options,
            0,
            None,
            None,
        );
        assert!(!model.offload_enabled());
        assert!(!model.kv_tier_enabled());
        let mut draft = DraftRuntime::load(
            &ctx,
            &stream,
            draft_config.clone(),
            &draft_reader,
            KESTREL_DTYPE_F32,
            ACTIVE_SLOTS,
            MAX_CONTEXT,
        )
        .expect("load baseline DFlash2 draft");
        let tap_layers =
            kestrel_model_qwen4::draft_tap_layers(draft.config()).expect("draft tap layers");
        model
            .enable_tap_capture(&tap_layers)
            .expect("enable baseline tap capture");
        model
            .reset_state_slot(&ctx, &stream, 0)
            .expect("reset baseline state");
        draft.reset_slot(0).expect("reset baseline draft");

        let prefill1 =
            run_prefill_segment(&ctx, &stream, &mut model, &mut draft, &p1, 0, &block_table)
                .expect("baseline turn 1 prefill");
        assert!(prefill1.chunks > 1, "turn 1 baseline must be chunked");
        let g1 = argmax_row(&prefill1.last_logits);
        let decode1 = run_decode_step(
            &ctx,
            &stream,
            &mut model,
            &mut draft,
            g1,
            p1.len(),
            &block_table,
        )
        .expect("baseline turn 1 decode");
        assert_eq!(draft.context_end(0), Some(p1.len() + 1));

        let mut p2 = p1.clone();
        p2.push(g1);
        p2.extend(extension_tokens(TURN2_EXTENSION));
        assert_eq!(p2.len(), p1.len() + 1 + TURN2_EXTENSION);
        model
            .reset_state_slot(&ctx, &stream, 0)
            .expect("reset baseline state turn 2");
        draft.reset_slot(0).expect("reset baseline draft turn 2");
        let prefill2 =
            run_prefill_segment(&ctx, &stream, &mut model, &mut draft, &p2, 0, &block_table)
                .expect("baseline turn 2 prefill");
        assert!(prefill2.chunks > 1, "turn 2 cold baseline must be chunked");
        let g2 = argmax_row(&prefill2.last_logits);
        let decode2 = run_decode_step(
            &ctx,
            &stream,
            &mut model,
            &mut draft,
            g2,
            p2.len(),
            &block_table,
        )
        .expect("baseline turn 2 decode");
        assert_eq!(draft.context_end(0), Some(p2.len() + 1));
        let proposals = draft
            .propose_block(
                &ctx,
                &stream,
                0,
                g2,
                p2.len() + 1,
                model.embedding_weight(),
                model.lm_head_weight(),
                0.0,
                None,
            )
            .expect("baseline DFlash2 proposal");
        assert_eq!(
            proposals.proposals.len(),
            draft_config.block_size - 1,
            "DFlash2 proposes block_size - 1 tokens after the anchor"
        );
        (
            prefill1.last_logits,
            g1,
            decode1,
            p2,
            prefill2.last_logits,
            g2,
            decode2,
            proposals,
        )
    };

    // ---- Combined tiered + prefix-cached model ----
    let mut model = load_model(
        &ctx,
        &stream,
        config.clone(),
        &reader,
        options,
        PREFIX_SLOTS,
        Some(offload_config.clone()),
        Some(kv_tier_config.clone()),
    );
    assert!(model.offload_enabled());
    assert!(model.kv_tier_enabled());
    assert_eq!(model.active_state_slots(), ACTIVE_SLOTS);
    assert_eq!(model.prefix_state_slots(), PREFIX_SLOTS);
    let mut draft = DraftRuntime::load_with_prefix_slots(
        &ctx,
        &stream,
        draft_config.clone(),
        &draft_reader,
        KESTREL_DTYPE_F32,
        ACTIVE_SLOTS,
        PREFIX_SLOTS,
        MAX_CONTEXT,
    )
    .expect("load combined DFlash2 draft with prefix slot");
    let tap_layers =
        kestrel_model_qwen4::draft_tap_layers(draft.config()).expect("draft tap layers");
    model
        .enable_tap_capture(&tap_layers)
        .expect("enable combined tap capture");
    model
        .reset_state_slot(&ctx, &stream, 0)
        .expect("reset combined state");
    draft.reset_slot(0).expect("reset combined draft");

    let prefill1 = run_prefill_segment(&ctx, &stream, &mut model, &mut draft, &p1, 0, &block_table)
        .expect("combined turn 1 prefill");
    assert!(
        prefill1.chunks > 1,
        "turn 1 combined prefill must be chunked"
    );
    assert_eq!(draft.context_end(0), Some(p1.len()));
    // Snapshot target recurrent state and draft ring state at the block
    // boundary so turn 2 reuses the cached prefix.
    model
        .copy_state_slot(&ctx, &stream, 0, PREFIX_SLOTS)
        .expect("snapshot target state to prefix slot");
    draft
        .copy_slot(&ctx, &stream, 0, PREFIX_SLOTS)
        .expect("snapshot draft state to prefix slot");
    let decode1 = run_decode_step(
        &ctx,
        &stream,
        &mut model,
        &mut draft,
        g1,
        p1.len(),
        &block_table,
    )
    .expect("combined turn 1 decode");
    assert_eq!(draft.context_end(0), Some(p1.len() + 1));
    compare_logits(
        &prefill1.last_logits,
        &baseline_p1_prefill,
        "turn 1 prefill logits",
    );
    compare_logits(&decode1, &baseline_decode1, "turn 1 decode logits");
    assert_eq!(argmax_row(&decode1), argmax_row(&baseline_decode1));
    assert_eq!(argmax_row(&prefill1.last_logits), g1);

    // Turn 2: restore prefix state and prefill only the uncached suffix.
    model
        .copy_state_slot(&ctx, &stream, PREFIX_SLOTS, 0)
        .expect("restore target state from prefix slot");
    draft
        .copy_slot(&ctx, &stream, PREFIX_SLOTS, 0)
        .expect("restore draft state from prefix slot");
    assert_eq!(draft.context_end(0), Some(p1.len()));
    let prefix_len = p1.len();
    let suffix = &p2[prefix_len..];
    let prefill2 = run_prefill_segment(
        &ctx,
        &stream,
        &mut model,
        &mut draft,
        suffix,
        prefix_len,
        &block_table,
    )
    .expect("combined turn 2 suffix prefill");
    assert!(prefill2.chunks > 1, "turn 2 suffix prefill must be chunked");
    assert_eq!(
        prefill2.tokens,
        p2.len() - prefix_len,
        "prefix reuse must prefill only the uncached suffix"
    );
    assert!(
        prefill1.tokens + prefill2.tokens < p1.len() + p2.len(),
        "multi-turn token work must avoid recomputing the cached prefix"
    );
    assert_eq!(draft.context_end(0), Some(p2.len()));
    compare_logits(
        &prefill2.last_logits,
        &baseline_p2_prefill,
        "turn 2 prefill logits",
    );
    assert_eq!(argmax_row(&prefill2.last_logits), g2);
    println!(
        "prefix reuse: turn 1 processed {} tokens, turn 2 processed {}/{} tokens (saved {} cached prefix tokens)",
        prefill1.tokens,
        prefill2.tokens,
        p2.len(),
        p2.len() - prefill2.tokens
    );

    let decode2 = run_decode_step(
        &ctx,
        &stream,
        &mut model,
        &mut draft,
        g2,
        p2.len(),
        &block_table,
    )
    .expect("combined turn 2 decode");
    assert_eq!(draft.context_end(0), Some(p2.len() + 1));
    compare_logits(&decode2, &baseline_decode2, "turn 2 decode logits");
    assert_eq!(argmax_row(&decode2), argmax_row(&baseline_decode2));

    let proposals = draft
        .propose_block(
            &ctx,
            &stream,
            0,
            g2,
            p2.len() + 1,
            model.embedding_weight(),
            model.lm_head_weight(),
            0.0,
            None,
        )
        .expect("combined DFlash2 proposal");
    assert_eq!(proposals.proposals.len(), draft_config.block_size - 1);
    assert_eq!(
        proposals.proposals, baseline_proposals.proposals,
        "DFlash2 proposals must match resident cold baseline"
    );
    println!(
        "combined DFlash2 proposals={:?} match baseline",
        proposals.proposals
    );

    // ---- Stats assertions ----
    let offload_stats = model.expert_offload_stats().expect("expert offload stats");
    let kv_stats = model.kv_tier_stats().expect("KV tier stats");
    println!("combined offload stats: {offload_stats:?}");
    println!("combined kv tier stats: {kv_stats:?}");
    assert!(
        offload_stats.misses > 0,
        "expected offload misses: {offload_stats:?}"
    );
    assert!(
        offload_stats.resident_slots <= offload_stats.max_slots,
        "resident slots exceed max slots: {offload_stats:?}"
    );
    if offload_stats.max_slots == 0 {
        assert!(
            offload_stats.cpu_fallbacks > 0,
            "zero-slot offload must use CPU fallbacks: {offload_stats:?}"
        );
        assert_eq!(offload_stats.uploads, 0, "{offload_stats:?}");
    } else {
        assert!(
            offload_stats.cpu_fallbacks > 0 || offload_stats.uploads > 0,
            "offload must upload or fall back: {offload_stats:?}"
        );
    }
    assert!(offload_stats.store_path.is_some() == offload_config.store_dir.is_some());
    if let Some(dir) = &offload_config.store_dir {
        let expected_path = dir.join("experts.qpack");
        assert_eq!(
            offload_stats.store_path.as_deref(),
            Some(expected_path.as_path())
        );
        let len = std::fs::metadata(&expected_path)
            .expect("experts.qpack metadata")
            .len();
        assert!(len > 0, "experts.qpack must not be empty");
    }

    assert!(
        kv_stats.page_writes > 0,
        "expected KV page writes: {kv_stats:?}"
    );
    assert!(
        kv_stats.page_reads > 0,
        "expected KV page reads: {kv_stats:?}"
    );
    assert!(
        kv_stats.staged_tokens > 0,
        "expected staged KV tokens: {kv_stats:?}"
    );
    assert!(
        kv_stats.attention_calls > 0,
        "expected tiered QSA attention calls: {kv_stats:?}"
    );
    if let Some(path) = kv_tier_config.store_file_path() {
        let len = std::fs::metadata(&path)
            .expect("kv-pages.bin metadata")
            .len();
        assert!(len > 0, "kv-pages.bin must not be empty");
    }
    println!("qwen4 tiered combined e2e passed");
}
