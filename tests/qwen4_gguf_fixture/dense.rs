// SPDX-License-Identifier: Apache-2.0

//! Native dense-weight quantization policy for the synthetic Qwen4 GGUF
//! fixture builder.

use kestrel_weights::GgufQuantType;

use super::quant::encode_tensor;
use super::writer::{GGML_TYPE_BF16, GGML_TYPE_F32, GgufTensor, direct, raw_tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixtureDenseQuant {
    /// Existing BF16 direct dense tensors.
    Direct,
    /// Block-aligned native Q8_0 dense tensors where eligible.
    Q8_0,
    /// Mixed Q8_0/Q4_0/Q4_K/Q6_K dense tensors plus direct fallbacks.
    Mixed,
}

impl FixtureDenseQuant {
    pub(super) fn select(self, name: &str, cols: u64) -> Option<GgufQuantType> {
        if self == Self::Direct {
            return None;
        }
        let allowed = |quant: GgufQuantType| -> Option<GgufQuantType> {
            (cols > 0 && cols.is_multiple_of(quant.block_elements() as u64)).then_some(quant)
        };
        if self == Self::Q8_0 {
            return allowed(GgufQuantType::Q8_0);
        }
        let preferred = if is_hc_down_or_inject(name) {
            GgufQuantType::Q4_K
        } else if name.ends_with(".ssm_out.weight") {
            GgufQuantType::Q6_K
        } else if name.ends_with("ffn_up_shexp.weight")
            || name.ends_with("ffn_gate_inp.weight")
            || name.ends_with("attn_qkv_gate.weight")
            || name.ends_with("attn_qkv.weight")
            || name.ends_with("attn_gate.weight")
        {
            GgufQuantType::Q4_0
        } else {
            GgufQuantType::Q8_0
        };
        allowed(preferred).or_else(|| allowed(GgufQuantType::Q8_0))
    }
}

fn is_hc_down_or_inject(name: &str) -> bool {
    name.contains("hc_attn_down")
        || name.contains("hc_ffn_down")
        || name.starts_with("output_hc_down")
        || name.contains("hc_attn_inject")
        || name.contains("hc_ffn_inject")
}

pub(super) fn dense_tensor(
    policy: FixtureDenseQuant,
    name: &str,
    shape: &[u64],
    values: &[f32],
    reference: bool,
) -> Result<GgufTensor, String> {
    let cols = shape.last().copied().unwrap_or(0);
    let quant = policy.select(name, cols);
    tensor_from_values(name, shape, values, quant, reference)
}

pub(super) fn tensor_from_values(
    name: &str,
    shape: &[u64],
    values: &[f32],
    quant: Option<GgufQuantType>,
    reference: bool,
) -> Result<GgufTensor, String> {
    let Some(quant) = quant else {
        return direct(name, shape, GGML_TYPE_BF16, values);
    };
    let data = encode_tensor(values, quant)?;
    if reference {
        let decoded = decode_tensor(quant, &data)?;
        if decoded.len() != values.len() {
            return Err(format!(
                "fixture reference decode length {} does not match {} values for '{name}'",
                decoded.len(),
                values.len()
            ));
        }
        return direct(name, shape, GGML_TYPE_F32, &decoded);
    }
    raw_tensor(name, shape, quant.ggml_type(), data)
}

fn decode_tensor(quant: GgufQuantType, data: &[u8]) -> Result<Vec<f32>, String> {
    let block_bytes = quant.block_bytes();
    let block_elements = quant.block_elements();
    if !data.len().is_multiple_of(block_bytes) {
        return Err(format!(
            "fixture raw bytes {} are not divisible by block bytes {block_bytes}",
            data.len()
        ));
    }
    let mut out = Vec::with_capacity(data.len() / block_bytes * block_elements);
    let mut block = vec![0.0_f32; block_elements];
    for raw in data.chunks_exact(block_bytes) {
        quant
            .decode_block(raw, &mut block)
            .map_err(|error| format!("fixture reference decode failed: {error}"))?;
        out.extend_from_slice(&block);
    }
    Ok(out)
}
