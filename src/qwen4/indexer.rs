// SPDX-License-Identifier: Apache-2.0

//! Qwen4 QSA indexer weight/state loading shared by HF and GGUF loaders.

use kestrel_backend::{Buffer, Context, PreparedWeight, Stream};
use kestrel_weights::{WeightReader, encode_f32_values};

use super::config::Qwen4TextConfig;
use super::options::Qwen4WeightQuant;
use super::state::LoadSettings;
use super::weight_prep::WeightPreparer;
use super::weights::effective_gamma;
use crate::ModelError;
use crate::device;
use crate::error::{backend_error, weight_error};

pub(super) struct IndexerWeights {
    pub(super) q_weight: PreparedWeight,
    pub(super) k_weight: PreparedWeight,
    pub(super) q_norm: Buffer,
    pub(super) k_norm: Buffer,
    pub(super) pooled_keys: Buffer,
    pub(super) tail_keys: Buffer,
    pub(super) tail_group_start_pos: Buffer,
}

fn require_shape(reader: &WeightReader, name: &str, expected: &[u64]) -> Result<(), ModelError> {
    let shape = reader.shape(name).map_err(weight_error)?;
    if shape != expected {
        return Err(ModelError::Weights(format!(
            "tensor '{name}' has shape {shape:?}, expected {expected:?}"
        )));
    }
    Ok(())
}

fn zero_buffer(ctx: &Context, stream: &Stream, buffer: &Buffer) -> Result<(), ModelError> {
    if !buffer.is_empty() {
        ctx.memset_bytes(stream, buffer, 0, 0, buffer.len())
            .map_err(backend_error)?;
    }
    Ok(())
}

fn alloc_state(
    ctx: &Context,
    stream: &Stream,
    config: &Qwen4TextConfig,
    settings: &LoadSettings<'_>,
) -> Result<(Buffer, Buffer, Buffer), ModelError> {
    let state_slots = device::to_u64(settings.total_state_slots, "state_slots")?;
    let head_dim = device::to_u64(config.indexer_head_dim, "indexer_head_dim")?;
    let kv_heads = device::to_u64(config.indexer_kv_heads, "indexer_kv_heads")?;
    let ratio = device::to_u64(config.indexer_compress_ratio, "indexer_compress_ratio")?;
    let max_groups = device::to_u64(
        config.indexer_max_groups(settings.max_context),
        "indexer_max_groups",
    )?;
    let pooled_keys = device::alloc_shape(
        ctx,
        &[state_slots, max_groups, kv_heads, head_dim],
        settings.elem_size,
    )?;
    zero_buffer(ctx, stream, &pooled_keys)?;
    let tail_keys = device::alloc_shape(
        ctx,
        &[state_slots, ratio, kv_heads, head_dim],
        settings.elem_size,
    )?;
    zero_buffer(ctx, stream, &tail_keys)?;
    let tail_group_start_pos = ctx
        .alloc_buffer(
            state_slots.checked_mul(4).ok_or_else(|| {
                ModelError::Backend("indexer tail pos size overflows".to_string())
            })?,
        )
        .map_err(backend_error)?;
    zero_buffer(ctx, stream, &tail_group_start_pos)?;
    Ok((pooled_keys, tail_keys, tail_group_start_pos))
}

fn load_effective_gamma(
    ctx: &Context,
    stream: &Stream,
    reader: &WeightReader,
    settings: &LoadSettings<'_>,
    name: &str,
    expected_shape: &[u64],
) -> Result<Buffer, ModelError> {
    require_shape(reader, name, expected_shape)?;
    let mut values = reader.read_f32(name).map_err(weight_error)?;
    let expected = device::shape_bytes(expected_shape, 1)?;
    let actual = u64::try_from(values.len())
        .map_err(|_| ModelError::Weights(format!("tensor '{name}' length exceeds u64")))?;
    if actual != expected {
        return Err(ModelError::Weights(format!(
            "tensor '{name}' has {actual} values, expected {expected}"
        )));
    }
    effective_gamma(&mut values);
    let bytes = encode_f32_values(&values, settings.compute_dtype).map_err(weight_error)?;
    device::upload_bytes(ctx, stream, &bytes)
}

pub(super) fn load_hf(
    ctx: &Context,
    stream: &Stream,
    reader: &WeightReader,
    settings: &LoadSettings<'_>,
    prep: &WeightPreparer<'_>,
    attn: &str,
    hidden: u64,
) -> Result<IndexerWeights, ModelError> {
    let config = settings.config;
    let head_dim = device::to_u64(config.indexer_head_dim, "indexer_head_dim")?;
    let q_rows = device::to_u64(
        config.indexer_n_heads * config.indexer_head_dim,
        "indexer_q_rows",
    )?;
    let k_rows = device::to_u64(
        config.indexer_kv_heads * config.indexer_head_dim,
        "indexer_k_rows",
    )?;
    let total_rows = device::to_u64(config.indexer_qk_rows(), "indexer_qk_rows")?;
    let full_name = format!("{attn}.indexer.index_qk_proj.weight");
    let q_indices: Vec<u64> = (0..q_rows).collect();
    let k_indices: Vec<u64> = (q_rows..total_rows).collect();
    let (q_weight, k_weight) = if let Some(q_weight) = prep.load_quantized_selected_rows(
        &full_name,
        &[total_rows, hidden],
        &q_indices,
        &[q_rows, hidden],
        settings.options.dense,
    )? {
        let k_weight = prep
            .load_quantized_selected_rows(
                &full_name,
                &[total_rows, hidden],
                &k_indices,
                &[k_rows, hidden],
                settings.options.dense,
            )?
            .ok_or_else(|| {
                ModelError::Weights(format!(
                    "quantized indexer tensor '{full_name}' could not be split"
                ))
            })?;
        (q_weight, k_weight)
    } else {
        require_shape(reader, &full_name, &[total_rows, hidden])?;
        let full = reader
            .read_converted(&full_name, settings.compute_dtype)
            .map_err(weight_error)?;
        let expected_bytes = device::shape_bytes(&[total_rows, hidden], settings.elem_size)?;
        if full.len() as u64 != expected_bytes {
            return Err(ModelError::Weights(format!(
                "tensor '{full_name}' converted length {} does not match expected {expected_bytes}",
                full.len()
            )));
        }
        let row_bytes = device::checked_mul(hidden, settings.elem_size, "indexer row bytes")?;
        let q_bytes =
            super::load::select_rows(&full, &q_indices, total_rows, row_bytes, &full_name)?;
        let k_bytes =
            super::load::select_rows(&full, &k_indices, total_rows, row_bytes, &full_name)?;
        let q_weight =
            prep.prepare_dense_bytes(&format!("{full_name}[q]"), &[q_rows, hidden], &q_bytes)?;
        let k_weight =
            prep.prepare_dense_bytes(&format!("{full_name}[k]"), &[k_rows, hidden], &k_bytes)?;
        (q_weight, k_weight)
    };
    let q_norm = load_effective_gamma(
        ctx,
        stream,
        reader,
        settings,
        &format!("{attn}.indexer.q_layernorm.weight"),
        &[head_dim],
    )?;
    let k_norm = load_effective_gamma(
        ctx,
        stream,
        reader,
        settings,
        &format!("{attn}.indexer.k_layernorm.weight"),
        &[head_dim],
    )?;
    let (pooled_keys, tail_keys, tail_group_start_pos) =
        alloc_state(ctx, stream, config, settings)?;
    Ok(IndexerWeights {
        q_weight,
        k_weight,
        q_norm,
        k_norm,
        pooled_keys,
        tail_keys,
        tail_group_start_pos,
    })
}

pub(super) fn load_gguf(
    ctx: &Context,
    stream: &Stream,
    reader: &WeightReader,
    settings: &LoadSettings<'_>,
    prep: &WeightPreparer<'_>,
    base: &str,
    hidden: u64,
) -> Result<IndexerWeights, ModelError> {
    let config = settings.config;
    let head_dim = device::to_u64(config.indexer_head_dim, "indexer_head_dim")?;
    let q_rows = device::to_u64(
        config.indexer_n_heads * config.indexer_head_dim,
        "indexer_q_rows",
    )?;
    let k_rows = device::to_u64(
        config.indexer_kv_heads * config.indexer_head_dim,
        "indexer_k_rows",
    )?;
    let q_weight = prep.load_prepared(
        &format!("{base}.indexer.q_proj.weight"),
        &[q_rows, hidden],
        Qwen4WeightQuant::Dense,
    )?;
    let k_weight = prep.load_prepared(
        &format!("{base}.indexer.k_proj.weight"),
        &[k_rows, hidden],
        Qwen4WeightQuant::Dense,
    )?;
    let q_norm = {
        let name = format!("{base}.indexer.q_norm.weight");
        require_shape(reader, &name, &[head_dim])?;
        let values = reader.read_f32(&name).map_err(weight_error)?;
        let bytes = encode_f32_values(&values, settings.compute_dtype).map_err(weight_error)?;
        device::upload_bytes(ctx, stream, &bytes)?
    };
    let k_norm = {
        let name = format!("{base}.indexer.k_norm.weight");
        require_shape(reader, &name, &[head_dim])?;
        let values = reader.read_f32(&name).map_err(weight_error)?;
        let bytes = encode_f32_values(&values, settings.compute_dtype).map_err(weight_error)?;
        device::upload_bytes(ctx, stream, &bytes)?
    };
    let (pooled_keys, tail_keys, tail_group_start_pos) =
        alloc_state(ctx, stream, config, settings)?;
    Ok(IndexerWeights {
        q_weight,
        k_weight,
        q_norm,
        k_norm,
        pooled_keys,
        tail_keys,
        tail_group_start_pos,
    })
}
