// SPDX-License-Identifier: Apache-2.0

//! Builds a `qwen4exp` GGUF fixture from the mini Qwen4-MoE safetensors
//! checkpoint so the host GGUF loader can be validated end-to-end.
//!
//! The conversion mirrors the official `qwen4exp` export conventions:
//! pre-offset (`1 + w`) RMSNorm weights, `ssm_a = -exp(A_log)`, tiled
//! linear-attention V-head ordering, and a concatenated per-layer token
//! embedding table. `Merged` uses the fused projection tensor names; `Separate`
//! splits the same matrices into the alternatives accepted by the loader.

mod common;
mod dense;
mod moe;
mod permute;
mod quant;
mod writer;

use std::path::Path;

pub use dense::FixtureDenseQuant;
pub use quant::FixtureQuant;

use common::add_one;
pub(crate) use common::read_hf;
use dense::dense_tensor;
use kestrel_model_qwen4::{Qwen4LayerKind, Qwen4TextConfig};
use kestrel_weights::WeightReader;

use permute::{tile_columns, tile_rows, v_head_permutation};
use writer::{
    GGML_TYPE_BF16, GGML_TYPE_F32, GgufTensor, direct, encode_values, raw_tensor, write_gguf,
};

pub struct FixtureStats {
    pub tensor_count: usize,
    pub payload_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixtureLayout {
    /// Fused `attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`, fused
    /// `ffn_gate_up_exps`.
    Merged,
    /// Separate `attn_qkv`+`attn_gate`, `ssm_beta`+`ssm_alpha`,
    /// `hc_*_down`+`hc_*_inject`, `ffn_gate_exps`+`ffn_up_exps`.
    Separate,
}

/// Writes a `qwen4exp` GGUF file for `model_dir`'s config/weights to `out_path`.
pub fn write_qwen4_gguf(
    model_dir: &Path,
    out_path: &Path,
    layout: FixtureLayout,
) -> Result<FixtureStats, String> {
    write_qwen4_gguf_with_quant(model_dir, out_path, layout, FixtureQuant::Dense)
}

/// Writes a `qwen4exp` GGUF file with routed expert tensors stored in the
/// requested native GGUF block format (or directly as BF16 when `Dense`).
pub fn write_qwen4_gguf_with_quant(
    model_dir: &Path,
    out_path: &Path,
    layout: FixtureLayout,
    quant: FixtureQuant,
) -> Result<FixtureStats, String> {
    write_qwen4_gguf_internal(
        model_dir,
        out_path,
        layout,
        quant,
        FixtureDenseQuant::Direct,
        false,
    )
}

/// Writes a `qwen4exp` GGUF file with dense matrices encoded in native GGUF
/// blocks according to `dense`.
pub fn write_qwen4_gguf_with_dense_quant(
    model_dir: &Path,
    out_path: &Path,
    layout: FixtureLayout,
    quant: FixtureQuant,
    dense: FixtureDenseQuant,
) -> Result<FixtureStats, String> {
    write_qwen4_gguf_internal(model_dir, out_path, layout, quant, dense, false)
}

/// Writes the direct-F32 reference twin of a native dense fixture: dense
/// tensors selected for native quantization are decoded from their exact
/// blocks and stored as direct F32 so loader outputs can be compared tightly.
pub fn write_qwen4_gguf_with_dense_reference(
    model_dir: &Path,
    out_path: &Path,
    layout: FixtureLayout,
    quant: FixtureQuant,
    dense: FixtureDenseQuant,
) -> Result<FixtureStats, String> {
    write_qwen4_gguf_internal(model_dir, out_path, layout, quant, dense, true)
}

fn write_qwen4_gguf_internal(
    model_dir: &Path,
    out_path: &Path,
    layout: FixtureLayout,
    quant: FixtureQuant,
    dense: FixtureDenseQuant,
    reference: bool,
) -> Result<FixtureStats, String> {
    let config = Qwen4TextConfig::from_file(&model_dir.join("config.json"))
        .map_err(|error| error.to_string())?;
    let reader = WeightReader::open(&model_dir.join("model.safetensors"))
        .map_err(|error| error.to_string())?;
    if config.nested {
        return Err("mini fixture expects a flat qwen4_moe_text config".to_string());
    }
    let tensors = build_tensors(&config, &reader, layout, quant, dense, reference)?;
    write_gguf(out_path, &tensors)?;
    let payload_bytes = tensors.iter().map(GgufTensor::data_len).sum();
    Ok(FixtureStats {
        tensor_count: tensors.len(),
        payload_bytes,
    })
}

struct Geometry {
    hidden: u64,
    vocab: u64,
    hc_hidden: u64,
    lowrank: u64,
    hc_count: u64,
    conv_dim: u64,
    value_dim: u64,
    key_dim: u64,
    num_v_heads: u64,
    value_head_dim: u64,
    kernel: u64,
}

impl Geometry {
    fn from_config(config: &Qwen4TextConfig) -> Self {
        Self {
            hidden: config.hidden_size as u64,
            vocab: config.vocab_size as u64,
            hc_hidden: config.hc_hidden() as u64,
            lowrank: config.hc_lowrank as u64,
            hc_count: config.hc_count as u64,
            conv_dim: config.conv_dim() as u64,
            value_dim: config.value_dim() as u64,
            key_dim: config.key_dim() as u64,
            num_v_heads: config.linear_num_value_heads as u64,
            value_head_dim: config.linear_value_head_dim as u64,
            kernel: config.linear_conv_kernel_dim as u64,
        }
    }
}

fn build_tensors(
    config: &Qwen4TextConfig,
    reader: &WeightReader,
    layout: FixtureLayout,
    quant: FixtureQuant,
    dense: FixtureDenseQuant,
    reference: bool,
) -> Result<Vec<GgufTensor>, String> {
    let geo = Geometry::from_config(config);
    let prefix = config.tensor_prefix();
    let perm_value = v_head_permutation(
        config.linear_num_key_heads,
        config.linear_num_value_heads,
        config.linear_value_head_dim,
    )?;
    let perm_scalar = v_head_permutation(
        config.linear_num_key_heads,
        config.linear_num_value_heads,
        1,
    )?;
    let mut tensors = Vec::new();

    let embed = read_hf(
        reader,
        &format!("{prefix}embed_tokens.weight"),
        &[geo.vocab, geo.hidden],
    )?;
    tensors.push(dense_tensor(
        dense,
        "token_embd.weight",
        &[geo.vocab, geo.hidden],
        &embed,
        reference,
    )?);
    if !config.tie_word_embeddings {
        let lm_head = read_hf(reader, "lm_head.weight", &[geo.vocab, geo.hidden])?;
        tensors.push(dense_tensor(
            dense,
            "output.weight",
            &[geo.vocab, geo.hidden],
            &lm_head,
            reference,
        )?);
    }

    let mixer = format!("{prefix}hyper_connection_mixer");
    push_hc(
        &mut tensors,
        reader,
        &mixer,
        "output_hc",
        &geo,
        false,
        layout,
        dense,
        reference,
    )?;

    for layer_idx in 0..config.num_hidden_layers {
        let hf_base = format!("{prefix}layers.{layer_idx}");
        let gguf_base = format!("blk.{layer_idx}");
        push_hc(
            &mut tensors,
            reader,
            &format!("{hf_base}.attn_hyper_connection"),
            &format!("{gguf_base}.hc_attn"),
            &geo,
            true,
            layout,
            dense,
            reference,
        )?;
        push_hc(
            &mut tensors,
            reader,
            &format!("{hf_base}.mlp_hyper_connection"),
            &format!("{gguf_base}.hc_ffn"),
            &geo,
            true,
            layout,
            dense,
            reference,
        )?;
        match config.layer_kind(layer_idx) {
            Some(Qwen4LayerKind::IndexedAttention) => push_attention(
                &mut tensors,
                reader,
                config,
                &hf_base,
                &gguf_base,
                &geo,
                dense,
                reference,
            )?,
            _ => push_linear(
                &mut tensors,
                reader,
                &hf_base,
                &gguf_base,
                &geo,
                &perm_value,
                &perm_scalar,
                layout,
                dense,
                reference,
            )?,
        }
        moe::push_moe(
            &mut tensors,
            reader,
            config,
            &hf_base,
            &gguf_base,
            &geo,
            layout,
            quant,
            dense,
            reference,
        )?;
        if config.is_ple_layer(layer_idx) {
            push_ple(
                &mut tensors,
                reader,
                config,
                &hf_base,
                &gguf_base,
                &geo,
                dense,
                reference,
            )?;
        }
    }

    if !config.ple_layer_ids.is_empty() {
        push_ple_table(&mut tensors, reader, config)?;
    }
    Ok(tensors)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
fn push_hc(
    tensors: &mut Vec<GgufTensor>,
    reader: &WeightReader,
    hf_base: &str,
    gguf_base: &str,
    geo: &Geometry,
    with_inject: bool,
    layout: FixtureLayout,
    dense: FixtureDenseQuant,
    reference: bool,
) -> Result<(), String> {
    let mut norm = read_hf(
        reader,
        &format!("{hf_base}.hc_norm.weight"),
        &[geo.hc_hidden],
    )?;
    add_one(&mut norm);
    tensors.push(direct(
        &format!("{gguf_base}_norm.weight"),
        &[geo.hc_hidden],
        GGML_TYPE_F32,
        &norm,
    )?);
    let down = read_hf(
        reader,
        &format!("{hf_base}.input_mix_weight_down.weight"),
        &[geo.lowrank, geo.hc_hidden],
    )?;
    match (with_inject, layout) {
        (true, FixtureLayout::Merged) => {
            let inject = read_hf(
                reader,
                &format!("{hf_base}.block_inject_weight.weight"),
                &[geo.hc_count, geo.hc_hidden],
            )?;
            let mut merged = down;
            merged.extend_from_slice(&inject);
            tensors.push(dense_tensor(
                dense,
                &format!("{gguf_base}_down_inject.weight"),
                &[geo.lowrank + geo.hc_count, geo.hc_hidden],
                &merged,
                reference,
            )?);
        }
        (true, FixtureLayout::Separate) => {
            tensors.push(dense_tensor(
                dense,
                &format!("{gguf_base}_down.weight"),
                &[geo.lowrank, geo.hc_hidden],
                &down,
                reference,
            )?);
            let inject = read_hf(
                reader,
                &format!("{hf_base}.block_inject_weight.weight"),
                &[geo.hc_count, geo.hc_hidden],
            )?;
            tensors.push(dense_tensor(
                dense,
                &format!("{gguf_base}_inject.weight"),
                &[geo.hc_count, geo.hc_hidden],
                &inject,
                reference,
            )?);
        }
        (false, _) => tensors.push(dense_tensor(
            dense,
            &format!("{gguf_base}_down.weight"),
            &[geo.lowrank, geo.hc_hidden],
            &down,
            reference,
        )?),
    }
    let up = read_hf(
        reader,
        &format!("{hf_base}.input_mix_weight_up.weight"),
        &[geo.hc_hidden, geo.lowrank],
    )?;
    tensors.push(dense_tensor(
        dense,
        &format!("{gguf_base}_up.weight"),
        &[geo.hc_hidden, geo.lowrank],
        &up,
        reference,
    )?);
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
fn push_linear(
    tensors: &mut Vec<GgufTensor>,
    reader: &WeightReader,
    hf_base: &str,
    gguf_base: &str,
    geo: &Geometry,
    perm_value: &[usize],
    perm_scalar: &[usize],
    layout: FixtureLayout,
    dense: FixtureDenseQuant,
    reference: bool,
) -> Result<(), String> {
    let attn = format!("{hf_base}.linear_attn");
    let hidden = usize::try_from(geo.hidden).map_err(|_| "hidden exceeds usize".to_string())?;
    let kernel = usize::try_from(geo.kernel).map_err(|_| "kernel exceeds usize".to_string())?;
    let v_offset =
        usize::try_from(2 * geo.key_dim).map_err(|_| "2*key_dim exceeds usize".to_string())?;

    let mut qkv = read_hf(
        reader,
        &format!("{attn}.in_proj_qkv.weight"),
        &[geo.conv_dim, geo.hidden],
    )?;
    tile_rows(&mut qkv, hidden, v_offset, perm_value);
    let mut z = read_hf(
        reader,
        &format!("{attn}.in_proj_z.weight"),
        &[geo.value_dim, geo.hidden],
    )?;
    tile_rows(&mut z, hidden, 0, perm_value);
    match layout {
        FixtureLayout::Merged => {
            let mut merged = qkv;
            merged.extend_from_slice(&z);
            tensors.push(dense_tensor(
                dense,
                &format!("{gguf_base}.attn_qkv_gate.weight"),
                &[geo.conv_dim + geo.value_dim, geo.hidden],
                &merged,
                reference,
            )?);
        }
        FixtureLayout::Separate => {
            tensors.push(dense_tensor(
                dense,
                &format!("{gguf_base}.attn_qkv.weight"),
                &[geo.conv_dim, geo.hidden],
                &qkv,
                reference,
            )?);
            tensors.push(dense_tensor(
                dense,
                &format!("{gguf_base}.attn_gate.weight"),
                &[geo.value_dim, geo.hidden],
                &z,
                reference,
            )?);
        }
    }

    let mut beta = read_hf(
        reader,
        &format!("{attn}.in_proj_b.weight"),
        &[geo.num_v_heads, geo.hidden],
    )?;
    tile_rows(&mut beta, hidden, 0, perm_scalar);
    let mut alpha = read_hf(
        reader,
        &format!("{attn}.in_proj_a.weight"),
        &[geo.num_v_heads, geo.hidden],
    )?;
    tile_rows(&mut alpha, hidden, 0, perm_scalar);
    match layout {
        FixtureLayout::Merged => {
            let mut merged = beta;
            merged.extend_from_slice(&alpha);
            tensors.push(dense_tensor(
                dense,
                &format!("{gguf_base}.ssm_beta_alpha.weight"),
                &[2 * geo.num_v_heads, geo.hidden],
                &merged,
                reference,
            )?);
        }
        FixtureLayout::Separate => {
            tensors.push(dense_tensor(
                dense,
                &format!("{gguf_base}.ssm_beta.weight"),
                &[geo.num_v_heads, geo.hidden],
                &beta,
                reference,
            )?);
            tensors.push(dense_tensor(
                dense,
                &format!("{gguf_base}.ssm_alpha.weight"),
                &[geo.num_v_heads, geo.hidden],
                &alpha,
                reference,
            )?);
        }
    }

    let a_log = read_hf(reader, &format!("{attn}.A_log"), &[geo.num_v_heads])?;
    let mut a_stored: Vec<f32> = a_log.into_iter().map(|value| -value.exp()).collect();
    tile_rows(&mut a_stored, 1, 0, perm_scalar);
    tensors.push(direct(
        &format!("{gguf_base}.ssm_a"),
        &[geo.num_v_heads],
        GGML_TYPE_F32,
        &a_stored,
    )?);

    let mut dt_bias = read_hf(reader, &format!("{attn}.dt_bias"), &[geo.num_v_heads])?;
    tile_rows(&mut dt_bias, 1, 0, perm_scalar);
    tensors.push(direct(
        &format!("{gguf_base}.ssm_dt.bias"),
        &[geo.num_v_heads],
        GGML_TYPE_F32,
        &dt_bias,
    )?);

    let mut conv = read_hf(
        reader,
        &format!("{attn}.conv1d.weight"),
        &[geo.conv_dim, 1, geo.kernel],
    )?;
    tile_rows(&mut conv, kernel, v_offset, perm_value);
    tensors.push(direct(
        &format!("{gguf_base}.ssm_conv1d.weight"),
        &[geo.conv_dim, geo.kernel],
        GGML_TYPE_BF16,
        &conv,
    )?);

    let norm = read_hf(
        reader,
        &format!("{attn}.norm.weight"),
        &[geo.value_head_dim],
    )?;
    tensors.push(direct(
        &format!("{gguf_base}.ssm_norm.weight"),
        &[geo.value_head_dim],
        GGML_TYPE_F32,
        &norm,
    )?);

    let value_dim =
        usize::try_from(geo.value_dim).map_err(|_| "value_dim exceeds usize".to_string())?;
    let mut out = read_hf(
        reader,
        &format!("{attn}.out_proj.weight"),
        &[geo.hidden, geo.value_dim],
    )?;
    tile_columns(&mut out, hidden, value_dim, perm_value);
    tensors.push(dense_tensor(
        dense,
        &format!("{gguf_base}.ssm_out.weight"),
        &[geo.hidden, geo.value_dim],
        &out,
        reference,
    )?);
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
fn push_attention(
    tensors: &mut Vec<GgufTensor>,
    reader: &WeightReader,
    config: &Qwen4TextConfig,
    hf_base: &str,
    gguf_base: &str,
    geo: &Geometry,
    dense: FixtureDenseQuant,
    reference: bool,
) -> Result<(), String> {
    let attn = format!("{hf_base}.self_attn");
    let q_rows = config.q_proj_rows() as u64;
    let kv_rows = config.kv_proj_rows() as u64;
    let o_shape = config.o_proj_shape();
    let o_shape = [o_shape[0] as u64, o_shape[1] as u64];
    let head_dim = config.head_dim as u64;

    for (hf_name, gguf_name, shape) in [
        ("q_proj.weight", "attn_q.weight", [q_rows, geo.hidden]),
        ("k_proj.weight", "attn_k.weight", [kv_rows, geo.hidden]),
        ("v_proj.weight", "attn_v.weight", [kv_rows, geo.hidden]),
        ("o_proj.weight", "attn_output.weight", o_shape),
    ] {
        let values = read_hf(reader, &format!("{attn}.{hf_name}"), &shape)?;
        tensors.push(dense_tensor(
            dense,
            &format!("{gguf_base}.{gguf_name}"),
            &shape,
            &values,
            reference,
        )?);
    }
    for (hf_name, gguf_name) in [
        ("q_norm.weight", "attn_q_norm.weight"),
        ("k_norm.weight", "attn_k_norm.weight"),
    ] {
        let mut norm = read_hf(reader, &format!("{attn}.{hf_name}"), &[head_dim])?;
        add_one(&mut norm);
        tensors.push(direct(
            &format!("{gguf_base}.{gguf_name}"),
            &[head_dim],
            GGML_TYPE_F32,
            &norm,
        )?);
    }

    let indexer_n_heads = config.indexer_n_heads as u64;
    let indexer_kv_heads = config.indexer_kv_heads as u64;
    let indexer_head_dim = config.indexer_head_dim as u64;
    let q_indexer_rows = indexer_n_heads * indexer_head_dim;
    let k_indexer_rows = indexer_kv_heads * indexer_head_dim;
    let combined = read_hf(
        reader,
        &format!("{attn}.indexer.index_qk_proj.weight"),
        &[q_indexer_rows + k_indexer_rows, geo.hidden],
    )?;
    let split = usize::try_from(q_indexer_rows * geo.hidden)
        .map_err(|_| "indexer q split exceeds usize".to_string())?;
    tensors.push(dense_tensor(
        dense,
        &format!("{gguf_base}.indexer.q_proj.weight"),
        &[q_indexer_rows, geo.hidden],
        &combined[..split],
        reference,
    )?);
    tensors.push(dense_tensor(
        dense,
        &format!("{gguf_base}.indexer.k_proj.weight"),
        &[k_indexer_rows, geo.hidden],
        &combined[split..],
        reference,
    )?);
    for (hf_name, gguf_name) in [
        ("q_layernorm.weight", "q_norm.weight"),
        ("k_layernorm.weight", "k_norm.weight"),
    ] {
        let mut norm = read_hf(
            reader,
            &format!("{attn}.indexer.{hf_name}"),
            &[indexer_head_dim],
        )?;
        add_one(&mut norm);
        tensors.push(direct(
            &format!("{gguf_base}.indexer.{gguf_name}"),
            &[indexer_head_dim],
            GGML_TYPE_F32,
            &norm,
        )?);
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
fn push_ple(
    tensors: &mut Vec<GgufTensor>,
    reader: &WeightReader,
    config: &Qwen4TextConfig,
    hf_base: &str,
    gguf_base: &str,
    geo: &Geometry,
    dense: FixtureDenseQuant,
    reference: bool,
) -> Result<(), String> {
    let ple = format!("{hf_base}.ple");
    let ple_embed_dim = config.ple_embed_dim as u64;
    let key = read_hf(
        reader,
        &format!("{ple}.key_proj.weight"),
        &[geo.hc_hidden, ple_embed_dim],
    )?;
    tensors.push(dense_tensor(
        dense,
        &format!("{gguf_base}.ple_key.weight"),
        &[geo.hc_hidden, ple_embed_dim],
        &key,
        reference,
    )?);
    let value = read_hf(
        reader,
        &format!("{ple}.value_proj.weight"),
        &[geo.hidden, ple_embed_dim],
    )?;
    tensors.push(dense_tensor(
        dense,
        &format!("{gguf_base}.ple_value.weight"),
        &[geo.hidden, ple_embed_dim],
        &value,
        reference,
    )?);
    for norm_name in ["norm_key", "norm_query", "norm_conv"] {
        let mut norm = read_hf(
            reader,
            &format!("{ple}.{norm_name}.weight"),
            &[geo.hc_hidden],
        )?;
        add_one(&mut norm);
        tensors.push(direct(
            &format!("{gguf_base}.ple_{norm_name}.weight"),
            &[geo.hc_hidden],
            GGML_TYPE_F32,
            &norm,
        )?);
    }
    let conv = read_hf(
        reader,
        &format!("{ple}.conv1d.weight"),
        &[geo.hc_hidden, 1, geo.kernel],
    )?;
    tensors.push(direct(
        &format!("{gguf_base}.ple_conv1d.weight"),
        &[geo.hc_hidden, geo.kernel],
        GGML_TYPE_BF16,
        &conv,
    )?);
    Ok(())
}

fn push_ple_table(
    tensors: &mut Vec<GgufTensor>,
    reader: &WeightReader,
    config: &Qwen4TextConfig,
) -> Result<(), String> {
    let layer_idx = config
        .ple_layer_index()
        .ok_or_else(|| "PLE layer index is missing".to_string())?;
    let prefix = config.tensor_prefix();
    let base = format!("{prefix}layers.{layer_idx}.ple.ple_embedding.ngram_embedding");
    let rows = config.padded_vocab_size() as u64;
    let cols = config.head_dim_per_ngram() as u64;
    let shards = config.shard_count();
    let mut data = Vec::new();
    if shards <= 1 {
        let values = read_hf(reader, &format!("{base}.weight"), &[rows, cols])?;
        data = encode_values(&values, GGML_TYPE_BF16)?;
    } else {
        if !rows.is_multiple_of(shards as u64) {
            return Err(format!(
                "PLE table rows {rows} not divisible by {shards} shards"
            ));
        }
        let shard_rows = rows / shards as u64;
        let expected_bytes = usize::try_from(rows * cols * 2)
            .map_err(|_| "PLE table size exceeds usize".to_string())?;
        data.try_reserve_exact(expected_bytes)
            .map_err(|_| "failed to reserve PLE table".to_string())?;
        for shard in 0..shards {
            let values = read_hf(
                reader,
                &format!("{base}.shard_{shard}.weight"),
                &[shard_rows, cols],
            )?;
            let encoded = encode_values(&values, GGML_TYPE_BF16)?;
            data.extend_from_slice(&encoded);
        }
    }
    tensors.push(raw_tensor(
        "per_layer_token_embd.weight",
        &[rows, cols],
        GGML_TYPE_BF16,
        data,
    )?);
    Ok(())
}
