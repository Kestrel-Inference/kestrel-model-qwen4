// SPDX-License-Identifier: Apache-2.0

//! Prepared vision tower weight estimation for planning.

use kestrel_weights::WeightReader;

use super::super::options::Qwen4WeightQuant;
use super::super::vision::Qwen4VisionConfig;
use super::super::vision::detect_vision_prefix;
use crate::ModelError;

use super::weights_helpers::{
    checked_add, prepared_matrix_bytes, quant_linear_bytes, quant_selected_bytes,
};

pub(super) fn estimate_vision_weight_bytes(
    config: &Qwen4VisionConfig,
    reader: &WeightReader,
    elem_size: u64,
) -> Result<Option<u64>, ModelError> {
    let Some(prefix) = detect_vision_prefix(reader) else {
        return Ok(None);
    };
    let hidden = config.hidden_size;
    let patch_dim = config.patch_dim();
    let merged_dim = config.merged_dim();
    let mut total = 0u64;
    let mut add = |bytes: u64, what: &str| -> Result<(), ModelError> {
        total = checked_add(total, bytes, what)?;
        Ok(())
    };
    let dense_linear =
        |prefix: &str, name: &str, rows: usize, cols: usize| -> Result<u64, ModelError> {
            let key = format!("{prefix}.{name}.weight");
            if let Some(bytes) = quant_linear_bytes(
                reader,
                &key,
                rows as u64,
                cols as u64,
                Qwen4WeightQuant::Dense,
                elem_size,
            )? {
                return Ok(bytes);
            }
            let expected = [rows as u64, cols as u64];
            let shape = reader
                .shape(&key)
                .map_err(|error| ModelError::Weights(format!("vision tensor '{key}': {error}")))?;
            if shape != expected {
                return Err(ModelError::Weights(format!(
                    "vision tensor '{key}' has shape {shape:?}, expected {expected:?}"
                )));
            }
            prepared_matrix_bytes(rows as u64, cols as u64, Qwen4WeightQuant::Dense, elem_size)
        };
    let buffer_compute = |key: &str, shape: &[u64]| -> Result<u64, ModelError> {
        let actual = reader
            .shape(key)
            .map_err(|error| ModelError::Weights(format!("vision tensor '{key}': {error}")))?;
        if actual != shape {
            return Err(ModelError::Weights(format!(
                "vision tensor '{key}' has shape {actual:?}, expected {shape:?}"
            )));
        }
        shape
            .iter()
            .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
            .and_then(|numel| numel.checked_mul(elem_size))
            .ok_or_else(|| ModelError::Weights(format!("vision buffer '{key}' size overflows")))
    };

    // patch_embed.proj (rank-5 conv or flattened rank-2)
    let patch_key = format!("{prefix}.patch_embed.proj.weight");
    let patch_shape = reader
        .shape(&patch_key)
        .map_err(|error| ModelError::Weights(format!("vision tensor '{patch_key}': {error}")))?
        .to_vec();
    let rank5 = [
        hidden as u64,
        config.in_channels as u64,
        config.temporal_patch_size as u64,
        config.patch_size as u64,
        config.patch_size as u64,
    ];
    let patch_bytes = if patch_shape == rank5 {
        prepared_matrix_bytes(
            hidden as u64,
            patch_dim as u64,
            Qwen4WeightQuant::Dense,
            elem_size,
        )?
    } else if patch_shape == [hidden as u64, patch_dim as u64] {
        if let Some(bytes) = quant_linear_bytes(
            reader,
            &patch_key,
            hidden as u64,
            patch_dim as u64,
            Qwen4WeightQuant::Dense,
            elem_size,
        )? {
            bytes
        } else {
            prepared_matrix_bytes(
                hidden as u64,
                patch_dim as u64,
                Qwen4WeightQuant::Dense,
                elem_size,
            )?
        }
    } else {
        return Err(ModelError::Weights(format!(
            "vision tensor '{patch_key}' has shape {patch_shape:?}, expected {rank5:?} or [{hidden}, {patch_dim}]"
        )));
    };
    add(patch_bytes, "vision patch_embed bytes")?;
    if reader.has_tensor(&format!("{prefix}.patch_embed.proj.bias")) {
        add(
            buffer_compute(&format!("{prefix}.patch_embed.proj.bias"), &[hidden as u64])?,
            "vision patch_embed bias bytes",
        )?;
    }

    // pos_embed stays host-side (F32 table interpolated per batch).
    let pos_shape = reader
        .shape(&format!("{prefix}.pos_embed.weight"))
        .map_err(|error| ModelError::Weights(format!("vision pos_embed: {error}")))?
        .to_vec();
    if pos_shape != [config.num_position_embeddings as u64, hidden as u64] {
        return Err(ModelError::Weights(format!(
            "vision pos_embed shape {pos_shape:?} does not match config"
        )));
    }

    for layer in 0..config.depth {
        let base = format!("{prefix}.blocks.{layer}");
        for norm in ["norm1", "norm2"] {
            for suffix in ["weight", "bias"] {
                let key = format!("{base}.{norm}.{suffix}");
                add(buffer_compute(&key, &[hidden as u64])?, "vision norm bytes")?;
            }
        }
        let qkv_key = format!("{base}.attn.qkv.weight");
        let qkv_shape = reader
            .shape(&qkv_key)
            .map_err(|error| ModelError::Weights(format!("vision tensor '{qkv_key}': {error}")))?
            .to_vec();
        if qkv_shape != [3 * hidden as u64, hidden as u64] {
            return Err(ModelError::Weights(format!(
                "vision tensor '{qkv_key}' has shape {qkv_shape:?}, expected [{}, {hidden}]",
                3 * hidden
            )));
        }
        let split_bytes = match quant_selected_bytes(
            reader,
            &qkv_key,
            hidden as u64,
            hidden as u64,
            Qwen4WeightQuant::Dense,
            elem_size,
        )? {
            Some(bytes) => bytes,
            None => prepared_matrix_bytes(
                hidden as u64,
                hidden as u64,
                Qwen4WeightQuant::Dense,
                elem_size,
            )?,
        };
        let split_total = split_bytes
            .checked_mul(3)
            .ok_or_else(|| ModelError::Weights("vision qkv estimate overflows".to_string()))?;
        add(split_total, "vision qkv split bytes")?;
        if reader.has_tensor(&format!("{base}.attn.qkv.bias")) {
            add(
                buffer_compute(&format!("{base}.attn.qkv.bias"), &[3 * hidden as u64])?,
                "vision qkv bias bytes",
            )?;
        }
        add(
            dense_linear(&base, "attn.proj", hidden, hidden)?,
            "vision out_proj bytes",
        )?;
        if reader.has_tensor(&format!("{base}.attn.proj.bias")) {
            add(
                buffer_compute(&format!("{base}.attn.proj.bias"), &[hidden as u64])?,
                "vision out_proj bias bytes",
            )?;
        }
        for (name, rows, cols) in [
            ("mlp.linear_fc1", config.intermediate_size, hidden),
            ("mlp.linear_fc2", hidden, config.intermediate_size),
        ] {
            add(dense_linear(&base, name, rows, cols)?, "vision mlp bytes")?;
            let bias_key = format!("{base}.{name}.bias");
            if reader.has_tensor(&bias_key) {
                add(
                    buffer_compute(&bias_key, &[rows as u64])?,
                    "vision mlp bias bytes",
                )?;
            }
        }
    }

    for suffix in ["weight", "bias"] {
        let key = format!("{prefix}.merger.norm.{suffix}");
        add(
            buffer_compute(&key, &[hidden as u64])?,
            "vision merger norm bytes",
        )?;
    }
    let fc1_prefix = format!("{prefix}.merger.linear_fc1");
    let fc1_key = format!("{fc1_prefix}.weight");
    let fc1_shape = reader
        .shape(&fc1_key)
        .map_err(|error| ModelError::Weights(format!("vision tensor '{fc1_key}': {error}")))?
        .to_vec();
    let [projector_hidden, fc1_cols] = fc1_shape.as_slice() else {
        return Err(ModelError::Weights(format!(
            "vision tensor '{fc1_key}' must be rank 2"
        )));
    };
    if *fc1_cols != merged_dim as u64 || *projector_hidden == 0 {
        return Err(ModelError::Weights(format!(
            "vision merger fc1 shape {fc1_shape:?} does not match [N, {merged_dim}]"
        )));
    }
    let projector_hidden = crate::qwen4::helpers::host_dimension(*projector_hidden)?;
    add(
        dense_linear(
            &format!("{prefix}.merger"),
            "linear_fc1",
            projector_hidden,
            merged_dim,
        )?,
        "vision merger fc1 bytes",
    )?;
    if reader.has_tensor(&format!("{fc1_prefix}.bias")) {
        add(
            buffer_compute(&format!("{fc1_prefix}.bias"), &[projector_hidden as u64])?,
            "vision merger fc1 bias bytes",
        )?;
    }
    let fc2_prefix = format!("{prefix}.merger.linear_fc2");
    add(
        dense_linear(
            &format!("{prefix}.merger"),
            "linear_fc2",
            config.out_hidden_size,
            projector_hidden,
        )?,
        "vision merger fc2 bytes",
    )?;
    if reader.has_tensor(&format!("{fc2_prefix}.bias")) {
        add(
            buffer_compute(
                &format!("{fc2_prefix}.bias"),
                &[config.out_hidden_size as u64],
            )?,
            "vision merger fc2 bias bytes",
        )?;
    }
    Ok(Some(total))
}
