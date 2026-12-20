// SPDX-License-Identifier: Apache-2.0

//! Qwen4 `qwen4exp` GGUF per-layer token embedding table loading.

use kestrel_weights::WeightReader;

use super::config::Qwen4TextConfig;
use super::ple_table::PleHostTable;
use crate::ModelError;
use crate::device;

pub(super) fn load_ple_table(
    reader: &WeightReader,
    config: &Qwen4TextConfig,
) -> Result<PleHostTable, ModelError> {
    let name = "per_layer_token_embd.weight";
    let shape = reader
        .shape(name)
        .map_err(|error| ModelError::Weights(error.to_string()))?;
    if shape.len() != 2 {
        return Err(ModelError::Weights(format!(
            "tensor '{name}' has shape {shape:?}, expected rank 2"
        )));
    }
    let rows = shape[0];
    let cols = shape[1];
    let expected_cols = device::to_u64(config.head_dim_per_ngram(), "head_dim_per_ngram")?;
    if cols != expected_cols {
        return Err(ModelError::Weights(format!(
            "PLE table has {cols} columns, expected {expected_cols}"
        )));
    }
    let max_index = config
        .head_offsets()
        .last()
        .zip(config.head_vocab_sizes().last())
        .and_then(|(&offset, &vocab)| u64::from(offset).checked_add(u64::from(vocab)))
        .ok_or_else(|| ModelError::Config("PLE head layout is empty".to_string()))?;
    if rows < max_index {
        return Err(ModelError::Weights(format!(
            "PLE table has {rows} rows, need at least {max_index}"
        )));
    }
    let info = reader
        .storage_info(name)
        .map_err(|error| ModelError::Weights(error.to_string()))?;
    match info.ggml_quant_type {
        Some(quant_type) => {
            PleHostTable::from_gguf_quantized(info.path, info.data_offset, quant_type, rows, cols)
        }
        None => {
            let dtype = reader
                .dtype(name)
                .map_err(|error| ModelError::Weights(error.to_string()))?;
            PleHostTable::from_gguf_stored(info.path, info.data_offset, dtype, rows, cols)
        }
    }
}
