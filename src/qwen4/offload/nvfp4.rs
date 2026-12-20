// SPDX-License-Identifier: Apache-2.0

//! NVFP4 source readers for HuggingFace linear and packed-3D expert tensors
//! used by the Qwen4 routed-expert offload store.

use kestrel_backend_abi::{KESTREL_DTYPE_FP8_E4M3, KESTREL_DTYPE_UINT8};
use kestrel_weights::{
    LinearQuantFormat, LinearQuantKeys, Nvfp4Part, WeightReader, decode_to_f32,
    dequantize_nvfp4_canonical_f32, detect_linear_quant, linear_effective_global_scale,
    nvfp4_concat_rows, nvfp4_scales_with_global,
};

use super::super::config::Qwen4TextConfig;
use crate::ModelError;
use crate::error::weight_error;

pub(super) struct Nvfp4Parts {
    pub(super) codes: Vec<u8>,
    pub(super) scales_e4m3: Vec<u8>,
    pub(super) global: f32,
}

pub(super) struct PackedNvfp4Spec {
    pub(super) experts: usize,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) codes_key: String,
    pub(super) scales_key: String,
    pub(super) global_key: Option<String>,
    pub(super) reciprocal: bool,
}

fn linear_detect(reader: &WeightReader, name: &str) -> Result<Option<LinearQuantKeys>, ModelError> {
    if reader.is_gguf() {
        return Ok(None);
    }
    let prefix = name.strip_suffix(".weight").unwrap_or(name);
    detect_linear_quant(
        prefix,
        |key| reader.has_tensor(key),
        |key| reader.dtype(key).ok(),
    )
    .map_err(|error| ModelError::Weights(format!("quant detection for '{name}': {error}")))
}

/// Returns true when the HF linear tensor `name` is stored as NVFP4
/// (compressed-tensors or ModelOpt).
pub(super) fn linear_is_nvfp4(reader: &WeightReader, name: &str) -> Result<bool, ModelError> {
    Ok(linear_detect(reader, name)?.is_some_and(|keys| keys.is_nvfp4()))
}

/// Returns true when packed-3D tensor prefix (e.g.
/// `model.layers.0.mlp.experts.gate_up_proj`) is stored as NVFP4.
pub(super) fn packed_is_nvfp4(reader: &WeightReader, prefix: &str) -> Result<bool, ModelError> {
    if reader.is_gguf() {
        return Ok(false);
    }
    let candidates = [
        (
            format!("{prefix}.weight_packed"),
            format!("{prefix}.weight_scale"),
        ),
        (format!("{prefix}_packed"), format!("{prefix}_scale")),
        (format!("{prefix}.weight"), format!("{prefix}.weight_scale")),
    ];
    for (codes_key, scales_key) in candidates {
        if !reader.has_tensor(&codes_key) || !reader.has_tensor(&scales_key) {
            continue;
        }
        let codes_dtype = reader.dtype(&codes_key).map_err(weight_error)?;
        if codes_dtype == KESTREL_DTYPE_UINT8 {
            return Ok(true);
        }
    }
    Ok(false)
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

fn read_global_scale(reader: &WeightReader, keys: &LinearQuantKeys) -> Result<f32, ModelError> {
    let Some(key) = keys.global_key.as_deref() else {
        return match keys.format {
            LinearQuantFormat::Nvfp4Ct => Ok(1.0),
            _ => Err(ModelError::Weights(format!(
                "NVFP4 ModelOpt weight '{}' is missing its global scale tensor",
                keys.codes_key
            ))),
        };
    };
    let raw = reader.read_raw(key).map_err(weight_error)?;
    let dtype = reader.dtype(key).map_err(weight_error)?;
    linear_effective_global_scale(&raw, dtype, keys.format)
        .map_err(|error| ModelError::Weights(format!("scale '{key}': {error}")))
}

pub(super) fn read_nvfp4_linear_parts(
    reader: &WeightReader,
    name: &str,
    shape: &[u64],
) -> Result<Nvfp4Parts, ModelError> {
    let keys = linear_detect(reader, name)?.ok_or_else(|| {
        ModelError::Weights(format!("linear '{name}' is not an NVFP4 quantized tensor"))
    })?;
    if !keys.is_nvfp4() {
        return Err(ModelError::Weights(format!(
            "linear '{name}' has format {:?}, expected NVFP4",
            keys.format
        )));
    }
    let [rows, cols] = shape else {
        return Err(ModelError::Weights(format!(
            "NVFP4 weight '{name}' must be rank 2, got {shape:?}"
        )));
    };
    if *rows == 0 || *cols == 0 || !cols.is_multiple_of(16) {
        return Err(ModelError::Weights(format!(
            "NVFP4 weight '{name}' shape {shape:?} requires positive rows and cols divisible by 16"
        )));
    }
    require_shape(reader, &keys.codes_key, &[*rows, cols / 2])?;
    require_shape(reader, &keys.scales_key, &[*rows, cols / 16])?;
    if reader.dtype(&keys.codes_key).map_err(weight_error)? != KESTREL_DTYPE_UINT8 {
        return Err(ModelError::Weights(format!(
            "NVFP4 codes '{}' must be UINT8",
            keys.codes_key
        )));
    }
    if reader.dtype(&keys.scales_key).map_err(weight_error)? != KESTREL_DTYPE_UINT8
        && reader.dtype(&keys.scales_key).map_err(weight_error)? != KESTREL_DTYPE_FP8_E4M3
    {
        return Err(ModelError::Weights(format!(
            "NVFP4 scales '{}' must be UINT8/F8_E4M3",
            keys.scales_key
        )));
    }
    let global = read_global_scale(reader, &keys)?;
    let codes = reader.read_raw(&keys.codes_key).map_err(weight_error)?;
    let scales_e4m3 = reader.read_raw(&keys.scales_key).map_err(weight_error)?;
    Ok(Nvfp4Parts {
        codes,
        scales_e4m3,
        global,
    })
}

pub(super) fn read_nvfp4_linear_payload(
    reader: &WeightReader,
    name: &str,
    shape: &[u64],
) -> Result<(Vec<u8>, Vec<u8>), ModelError> {
    let parts = read_nvfp4_linear_parts(reader, name, shape)?;
    let scales_with_global = nvfp4_scales_with_global(&parts.scales_e4m3, parts.global)
        .map_err(|error| ModelError::Weights(format!("{name}: {error}")))?;
    Ok((parts.codes, scales_with_global))
}

pub(super) fn concat_nvfp4_payload(
    label: &str,
    parts: &[Nvfp4Parts],
    rows_per_part: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u8>), ModelError> {
    let refs: Vec<Nvfp4Part<'_>> = parts
        .iter()
        .map(|part| Nvfp4Part {
            codes: &part.codes,
            scales_e4m3: &part.scales_e4m3,
            effective_global_scale: part.global,
        })
        .collect();
    nvfp4_concat_rows(&refs, rows_per_part, cols)
        .map_err(|error| ModelError::Weights(format!("{label}: {error}")))
}

pub(super) fn detect_packed_nvfp4(
    reader: &WeightReader,
    prefix: &str,
    experts: usize,
    rows: usize,
    cols: usize,
) -> Result<Option<PackedNvfp4Spec>, ModelError> {
    if experts == 0 || rows == 0 || cols == 0 || !cols.is_multiple_of(16) {
        return Ok(None);
    }
    let codes_shape = [experts as u64, rows as u64, (cols / 2) as u64];
    let scales_shape = [experts as u64, rows as u64, (cols / 16) as u64];
    let candidates = [
        (
            format!("{prefix}.weight_packed"),
            format!("{prefix}.weight_scale"),
        ),
        (format!("{prefix}_packed"), format!("{prefix}_scale")),
        (format!("{prefix}.weight"), format!("{prefix}.weight_scale")),
    ];
    for (index, (codes_key, scales_key)) in candidates.into_iter().enumerate() {
        if !reader.has_tensor(&codes_key) || !reader.has_tensor(&scales_key) {
            continue;
        }
        if reader.dtype(&codes_key).map_err(weight_error)? != KESTREL_DTYPE_UINT8 {
            continue;
        }
        if reader.dtype(&scales_key).map_err(weight_error)? != KESTREL_DTYPE_UINT8
            && reader.dtype(&scales_key).map_err(weight_error)? != KESTREL_DTYPE_FP8_E4M3
        {
            return Err(ModelError::Weights(format!(
                "NVFP4 packed scales '{scales_key}' must be UINT8/F8_E4M3"
            )));
        }
        require_shape(reader, &codes_key, &codes_shape)?;
        require_shape(reader, &scales_key, &scales_shape)?;
        let global_keys = [
            format!("{prefix}.weight_scale_2"),
            format!("{prefix}.weight_global_scale"),
            format!("{prefix}_scale_2"),
            format!("{prefix}_global_scale"),
        ];
        let mut global_key = None;
        for candidate in &global_keys {
            if reader.has_tensor(candidate) {
                global_key = Some(candidate.clone());
                break;
            }
        }
        let reciprocal = match global_key.as_deref() {
            Some(key) => !key.ends_with("_scale_2"),
            None => index < 2,
        };
        return Ok(Some(PackedNvfp4Spec {
            experts,
            rows,
            cols,
            codes_key,
            scales_key,
            global_key,
            reciprocal,
        }));
    }
    Ok(None)
}

pub(super) fn read_packed_nvfp4_payload(
    reader: &WeightReader,
    spec: &PackedNvfp4Spec,
    expert: usize,
) -> Result<(Vec<u8>, Vec<u8>), ModelError> {
    if expert >= spec.experts {
        return Err(ModelError::Weights(format!(
            "expert {expert} is outside {} packed experts",
            spec.experts
        )));
    }
    let code_bytes = spec
        .rows
        .checked_mul(spec.cols / 2)
        .ok_or_else(|| ModelError::Weights("NVFP4 packed code size overflows".to_string()))?;
    let scale_bytes = spec
        .rows
        .checked_mul(spec.cols / 16)
        .ok_or_else(|| ModelError::Weights("NVFP4 packed scale size overflows".to_string()))?;
    let code_off = (expert as u64)
        .checked_mul(code_bytes as u64)
        .ok_or_else(|| ModelError::Weights("NVFP4 packed code offset overflows".to_string()))?;
    let scale_off = (expert as u64)
        .checked_mul(scale_bytes as u64)
        .ok_or_else(|| ModelError::Weights("NVFP4 packed scale offset overflows".to_string()))?;
    let codes = reader
        .read_stored_range(&spec.codes_key, code_off, code_bytes as u64)
        .map_err(weight_error)?;
    let scales_e4m3 = reader
        .read_stored_range(&spec.scales_key, scale_off, scale_bytes as u64)
        .map_err(weight_error)?;
    let effective = if let Some(key) = spec.global_key.as_deref() {
        let raw = reader.read_raw(key).map_err(weight_error)?;
        let dtype = reader.dtype(key).map_err(weight_error)?;
        let values = decode_to_f32(&raw, dtype).map_err(|error| {
            ModelError::Weights(format!("packed global scale '{key}': {error}"))
        })?;
        let value = if values.len() == 1 {
            values[0]
        } else if values.len() == spec.experts {
            values[expert]
        } else {
            return Err(ModelError::Weights(format!(
                "packed global scale '{key}' has {} values, expected 1 or {}",
                values.len(),
                spec.experts
            )));
        };
        if spec.reciprocal {
            if value != 0.0 { 1.0 / value } else { 1.0 }
        } else {
            value
        }
    } else {
        1.0
    };
    if !effective.is_finite() || effective <= 0.0 {
        return Err(ModelError::Weights(format!(
            "packed expert {expert} effective global scale {effective} must be finite and positive"
        )));
    }
    let scales_with_global = nvfp4_scales_with_global(&scales_e4m3, effective)
        .map_err(|error| ModelError::Weights(format!("packed NVFP4 expert {expert}: {error}")))?;
    Ok((codes, scales_with_global))
}

/// Validates and returns the canonical NVFP4 payload for an offload-store
/// matrix whose codes/scales were already read.
pub(super) fn canonical_entry_f32(
    data: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    label: &str,
) -> Result<Vec<f32>, ModelError> {
    dequantize_nvfp4_canonical_f32(data, scales, rows, cols)
        .map_err(|error| ModelError::Weights(format!("{label}: {error}")))
}

/// Selects the per-layer NVFP4 formats for a HuggingFace Qwen4 model based on
/// the configured routed-expert layout and source tensor metadata.
pub(super) fn hf_layer_formats(
    config: &Qwen4TextConfig,
    reader: &WeightReader,
    canonical_format: kestrel_quant::QuantFormat,
) -> Result<Vec<super::format::LayerFormats>, ModelError> {
    use super::format::LayerFormats;
    use super::format::MatrixFormat;
    use crate::qwen4::weights::{ExpertLayout, default_expert_layout};

    let canonical = LayerFormats {
        gate_up: MatrixFormat::Canonical(canonical_format),
        down: MatrixFormat::Canonical(canonical_format),
    };
    let mut formats = Vec::with_capacity(config.num_hidden_layers);
    let prefix = config.tensor_prefix();
    for layer_idx in 0..config.num_hidden_layers {
        let base = format!("{prefix}layers.{layer_idx}.mlp");
        let mut gate_up_nvfp4 = true;
        let mut down_nvfp4 = true;
        match default_expert_layout(config) {
            ExpertLayout::PerExpert => {
                for expert in 0..config.num_experts {
                    let expert_base = format!("{base}.experts.{expert}");
                    let gate = format!("{expert_base}.gate_proj.weight");
                    let up = format!("{expert_base}.up_proj.weight");
                    let down = format!("{expert_base}.down_proj.weight");
                    if !(linear_is_nvfp4(reader, &gate)? && linear_is_nvfp4(reader, &up)?) {
                        gate_up_nvfp4 = false;
                    }
                    if !linear_is_nvfp4(reader, &down)? {
                        down_nvfp4 = false;
                    }
                }
            }
            ExpertLayout::Packed => {
                let gate = format!("{base}.experts.gate_up_proj");
                let down = format!("{base}.experts.down_proj");
                gate_up_nvfp4 = packed_is_nvfp4(reader, &gate)?;
                down_nvfp4 = packed_is_nvfp4(reader, &down)?;
            }
        }
        let gate_up = if gate_up_nvfp4 {
            MatrixFormat::Nvfp4
        } else {
            canonical.gate_up
        };
        let down = if down_nvfp4 {
            MatrixFormat::Nvfp4
        } else {
            canonical.down
        };
        formats.push(LayerFormats { gate_up, down });
    }
    Ok(formats)
}
