// SPDX-License-Identifier: Apache-2.0

//! Minimal GGUF v3 writer for the Qwen4 fixture builder.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use kestrel_backend_abi::{KESTREL_DTYPE_BF16, KESTREL_DTYPE_F32};

pub(super) const GGML_TYPE_F32: u32 = 0;
pub(super) const GGML_TYPE_BF16: u32 = 30;
const ALIGNMENT: u64 = 32;
const GGUF_VERSION: u32 = 3;

pub(super) struct GgufTensor {
    pub(super) name: String,
    pub(super) logical_shape: Vec<u64>,
    pub(super) ggml_type: u32,
    pub(super) data: Vec<u8>,
}

impl GgufTensor {
    pub(super) fn data_len(&self) -> u64 {
        self.data.len() as u64
    }
}

pub(super) fn direct(
    name: &str,
    logical_shape: &[u64],
    ggml_type: u32,
    values: &[f32],
) -> Result<GgufTensor, String> {
    let data = encode_values(values, ggml_type)?;
    raw_tensor(name, logical_shape, ggml_type, data)
}

pub(super) fn raw_tensor(
    name: &str,
    logical_shape: &[u64],
    ggml_type: u32,
    data: Vec<u8>,
) -> Result<GgufTensor, String> {
    let numel = logical_shape
        .iter()
        .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| format!("GGUF tensor '{name}' element count overflows"))?;
    let expected = if let Some((block_elements, block_bytes)) =
        kestrel_weights::gguf_quant_block_info(ggml_type)
    {
        let cols = logical_shape
            .last()
            .copied()
            .ok_or_else(|| format!("GGUF tensor '{name}' has no columns"))?;
        if !cols.is_multiple_of(block_elements) {
            return Err(format!(
                "GGUF tensor '{name}' columns {cols} are not divisible by block size {block_elements}"
            ));
        }
        if !numel.is_multiple_of(block_elements) {
            return Err(format!(
                "GGUF tensor '{name}' element count {numel} is not divisible by block size {block_elements}"
            ));
        }
        let blocks = numel / block_elements;
        blocks
            .checked_mul(block_bytes)
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or_else(|| format!("GGUF tensor '{name}' byte length overflows"))?
    } else {
        let element_size = match ggml_type {
            GGML_TYPE_F32 => 4u64,
            GGML_TYPE_BF16 => 2u64,
            other => return Err(format!("unsupported fixture dtype {other}")),
        };
        numel
            .checked_mul(element_size)
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or_else(|| format!("GGUF tensor '{name}' byte length overflows"))?
    };
    if data.len() != expected {
        return Err(format!(
            "GGUF tensor '{name}' has {} bytes, expected {expected}",
            data.len()
        ));
    }
    Ok(GgufTensor {
        name: name.to_string(),
        logical_shape: logical_shape.to_vec(),
        ggml_type,
        data,
    })
}

pub(super) fn encode_values(values: &[f32], ggml_type: u32) -> Result<Vec<u8>, String> {
    let dtype = match ggml_type {
        GGML_TYPE_F32 => KESTREL_DTYPE_F32,
        GGML_TYPE_BF16 => KESTREL_DTYPE_BF16,
        other => return Err(format!("unsupported fixture dtype {other}")),
    };
    kestrel_weights::encode_f32_values(values, dtype).map_err(|error| error.to_string())
}

pub(super) fn write_gguf(path: &Path, tensors: &[GgufTensor]) -> Result<(), String> {
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut next_offset = 0u64;
    for tensor in tensors {
        let offset = align_up(next_offset, ALIGNMENT);
        offsets.push(offset);
        next_offset = offset
            .checked_add(tensor.data_len())
            .ok_or_else(|| "GGUF data offset overflows".to_string())?;
    }
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&0u64.to_le_bytes());
    for (tensor, &offset) in tensors.iter().zip(&offsets) {
        push_string(&mut header, &tensor.name);
        header.extend_from_slice(&(tensor.logical_shape.len() as u32).to_le_bytes());
        for dim in tensor.logical_shape.iter().rev() {
            header.extend_from_slice(&dim.to_le_bytes());
        }
        header.extend_from_slice(&tensor.ggml_type.to_le_bytes());
        header.extend_from_slice(&offset.to_le_bytes());
    }
    let data_start = align_up(header.len() as u64, ALIGNMENT);
    let padding = usize::try_from(data_start - header.len() as u64)
        .map_err(|_| "GGUF header padding exceeds usize".to_string())?;
    let file = File::create(path).map_err(|error| format!("create {}: {error}", path.display()))?;
    let mut writer = BufWriter::new(file);
    let zeros = [0u8; 32];
    writer
        .write_all(&header)
        .map_err(|error| format!("write {} header: {error}", path.display()))?;
    if padding > zeros.len() {
        return Err("GGUF header padding exceeds 31 bytes".to_string());
    }
    writer
        .write_all(&zeros[..padding])
        .map_err(|error| format!("write {} padding: {error}", path.display()))?;
    let mut position = 0u64;
    for (tensor, &offset) in tensors.iter().zip(&offsets) {
        if offset > position {
            let gap = usize::try_from(offset - position)
                .map_err(|_| "GGUF alignment gap exceeds usize".to_string())?;
            if gap > zeros.len() {
                return Err("GGUF alignment gap exceeds 31 bytes".to_string());
            }
            writer
                .write_all(&zeros[..gap])
                .map_err(|error| format!("write {} gap: {error}", path.display()))?;
            position = offset;
        }
        writer
            .write_all(&tensor.data)
            .map_err(|error| format!("write {} tensor {}: {error}", path.display(), tensor.name))?;
        position += tensor.data_len();
    }
    writer
        .flush()
        .map_err(|error| format!("flush {}: {error}", path.display()))?;
    Ok(())
}

fn push_string(out: &mut Vec<u8>, text: &str) {
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
}

fn align_up(value: u64, alignment: u64) -> u64 {
    (value + alignment - 1) & !(alignment - 1)
}
