// SPDX-License-Identifier: Apache-2.0

//! Shared HF/value helpers for the Qwen4 GGUF fixture builder.

use kestrel_weights::WeightReader;

pub(crate) fn read_hf(
    reader: &WeightReader,
    name: &str,
    shape: &[u64],
) -> Result<Vec<f32>, String> {
    let actual = reader.shape(name).map_err(|error| error.to_string())?;
    if actual != shape {
        return Err(format!(
            "HF tensor '{name}' has shape {actual:?}, expected {shape:?}"
        ));
    }
    let values = reader.read_f32(name).map_err(|error| error.to_string())?;
    let expected = shape
        .iter()
        .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(|| format!("HF tensor '{name}' element count overflows"))?;
    if values.len() != expected {
        return Err(format!(
            "HF tensor '{name}' has {} values, expected {expected}",
            values.len()
        ));
    }
    Ok(values)
}

pub(super) fn add_one(values: &mut [f32]) {
    for value in values {
        *value += 1.0;
    }
}
