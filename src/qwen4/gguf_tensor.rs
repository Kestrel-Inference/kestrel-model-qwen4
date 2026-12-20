// SPDX-License-Identifier: Apache-2.0

//! Low-level helpers for reading Qwen4 `qwen4exp` GGUF tensors: positioned raw
//! reads (optionally dequantizing GGML blocks) and linear-attention V-head row
//! order conversion from GGUF's tiled layout to the host's grouped layout.

use std::fs::File;

use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_weights::{
    GgufQuantType, StorageInfo, WeightReader, decode_to_f32, dequantize_gguf_quant_f32,
    dtype_size_bytes, gguf_quant_block_info,
};

use super::ple_table::read_exact_at;
use crate::ModelError;

/// Raw row-major GGML block payload of one quantized rank-2 tensor.
pub(super) struct RawQuantizedMatrix {
    pub(super) quant: GgufQuantType,
    pub(super) rows: u64,
    pub(super) cols: u64,
    pub(super) data: Vec<u8>,
}

pub(super) struct RawTensorReader<'a> {
    pub(super) reader: &'a WeightReader,
    pub(super) name: String,
    pub(super) data_offset: u64,
    pub(super) dtype: u32,
    pub(super) quant: Option<u32>,
    pub(super) block_elements: u64,
    pub(super) block_bytes: u64,
    pub(super) element_bytes: u64,
    pub(super) file: File,
}

impl<'a> RawTensorReader<'a> {
    pub(super) fn open(reader: &'a WeightReader, name: &str) -> Result<Self, ModelError> {
        let dtype = reader
            .dtype(name)
            .map_err(|error| ModelError::Weights(error.to_string()))?;
        let info = reader
            .storage_info(name)
            .map_err(|error| ModelError::Weights(error.to_string()))?;
        Self::from_storage_info(reader, name, dtype, info)
    }

    pub(super) fn open_if_quantized(
        reader: &'a WeightReader,
        name: &str,
    ) -> Result<Option<Self>, ModelError> {
        let info = reader
            .storage_info(name)
            .map_err(|error| ModelError::Weights(error.to_string()))?;
        if info.ggml_quant_type.is_none() {
            return Ok(None);
        }
        let dtype = reader
            .dtype(name)
            .map_err(|error| ModelError::Weights(error.to_string()))?;
        Self::from_storage_info(reader, name, dtype, info).map(Some)
    }

    fn from_storage_info(
        reader: &'a WeightReader,
        name: &str,
        dtype: u32,
        info: StorageInfo,
    ) -> Result<Self, ModelError> {
        let file = File::open(&info.path).map_err(|error| {
            ModelError::Weights(format!("GGUF tensor '{name}' file open failed: {error}"))
        })?;
        let (quant, block_elements, block_bytes) = match info.ggml_quant_type {
            Some(quant_type) => {
                let (elements, bytes) = gguf_quant_block_info(quant_type).ok_or_else(|| {
                    ModelError::Unsupported(format!(
                        "GGUF tensor '{name}' uses unsupported GGML quantization type {quant_type}"
                    ))
                })?;
                (Some(quant_type), elements, bytes)
            }
            None => (None, 1, 0),
        };
        let element_bytes = if quant.is_some() {
            0
        } else {
            dtype_size_bytes(dtype).ok_or_else(|| {
                ModelError::Unsupported(format!(
                    "GGUF tensor '{name}' has unsupported direct dtype {dtype}"
                ))
            })? as u64
        };
        Ok(Self {
            reader,
            name: name.to_string(),
            data_offset: info.data_offset,
            dtype,
            quant,
            block_elements,
            block_bytes,
            element_bytes,
            file,
        })
    }

    pub(super) fn shape(&self) -> Result<&[u64], ModelError> {
        self.reader
            .shape(&self.name)
            .map_err(|error| ModelError::Weights(error.to_string()))
    }

    pub(super) fn require_shape(&self, expected: &[u64]) -> Result<(), ModelError> {
        let shape = self.shape()?;
        if shape != expected {
            return Err(ModelError::Weights(format!(
                "GGUF tensor '{}' has shape {shape:?}, expected {expected:?}",
                self.name
            )));
        }
        Ok(())
    }

    pub(super) fn gguf_quant_type(&self) -> Option<GgufQuantType> {
        self.quant.and_then(GgufQuantType::from_ggml_type)
    }

    /// Reads a block-aligned rank-2 quantized tensor as raw row-major blocks.
    /// Returns `None` for direct tensors or non-block-aligned shapes.
    pub(super) fn read_quantized_matrix(
        &self,
        expected_shape: &[u64],
        label: &str,
    ) -> Result<Option<RawQuantizedMatrix>, ModelError> {
        self.require_shape(expected_shape)?;
        let Some(quant) = self.gguf_quant_type() else {
            return Ok(None);
        };
        let [rows, cols] = expected_shape else {
            return Ok(None);
        };
        let (rows, cols) = (*rows, *cols);
        if rows == 0 || cols == 0 {
            return Ok(None);
        }
        let block_elements = quant.block_elements() as u64;
        if !cols.is_multiple_of(block_elements) {
            return Ok(None);
        }
        let numel = rows.checked_mul(cols).ok_or_else(|| {
            ModelError::Weights(format!("{label}: raw matrix element count overflows u64"))
        })?;
        let expected_len = raw_matrix_byte_len(quant, rows, cols, label)?;
        let data = self.read_raw_range(0, numel, label)?;
        if data.len() as u64 != expected_len {
            return Err(ModelError::Weights(format!(
                "{label}: native raw payload has {} bytes, expected {expected_len}",
                data.len()
            )));
        }
        Ok(Some(RawQuantizedMatrix {
            quant,
            rows,
            cols,
            data,
        }))
    }

    /// Reads raw stored bytes covering `element_count` logical elements
    /// starting at `element_offset`. For quantized tensors, offsets must be
    /// block-aligned and the result is the packed GGML block payload.
    pub(super) fn read_raw_range(
        &self,
        element_offset: u64,
        element_count: u64,
        label: &str,
    ) -> Result<Vec<u8>, ModelError> {
        self.read_stored_range(element_offset, element_count, label)
    }

    /// Reads `element_count` logical elements starting at `element_offset` and
    /// returns them as f32 values. For quantized tensors, offsets must be
    /// block-aligned.
    pub(super) fn read_f32_range(
        &self,
        element_offset: u64,
        element_count: u64,
        label: &str,
    ) -> Result<Vec<f32>, ModelError> {
        if element_count == 0 {
            return Ok(Vec::new());
        }
        let count_usize = usize::try_from(element_count)
            .map_err(|_| ModelError::Weights(format!("{label}: element count exceeds usize")))?;
        let raw = self.read_stored_range(element_offset, element_count, label)?;
        if let Some(quant) = self.quant {
            let f32_bytes = dequantize_gguf_quant_f32(quant, &raw, element_count, label)
                .map_err(|error| ModelError::Weights(error.to_string()))?;
            parse_f32_le(&f32_bytes, count_usize, label)
        } else {
            decode_to_f32(&raw, self.dtype).map_err(|error| ModelError::Weights(error.to_string()))
        }
    }

    fn read_stored_range(
        &self,
        element_offset: u64,
        element_count: u64,
        label: &str,
    ) -> Result<Vec<u8>, ModelError> {
        if element_count == 0 {
            return Ok(Vec::new());
        }
        let (raw_bytes, relative_offset) = if self.quant.is_some() {
            if !element_offset.is_multiple_of(self.block_elements)
                || !element_count.is_multiple_of(self.block_elements)
            {
                return Err(ModelError::Unsupported(format!(
                    "{label}: quantized slice offset {element_offset}/{element_count} is not aligned to GGML block size {}",
                    self.block_elements
                )));
            }
            let blocks = element_count / self.block_elements;
            let raw_bytes = blocks
                .checked_mul(self.block_bytes)
                .and_then(|bytes| usize::try_from(bytes).ok())
                .ok_or_else(|| {
                    ModelError::Weights(format!("{label}: raw byte length overflows"))
                })?;
            let relative_offset = (element_offset / self.block_elements)
                .checked_mul(self.block_bytes)
                .ok_or_else(|| ModelError::Weights(format!("{label}: file offset overflows")))?;
            (raw_bytes, relative_offset)
        } else {
            let raw_bytes = element_count
                .checked_mul(self.element_bytes)
                .and_then(|bytes| usize::try_from(bytes).ok())
                .ok_or_else(|| {
                    ModelError::Weights(format!("{label}: raw byte length overflows"))
                })?;
            let relative_offset = element_offset
                .checked_mul(self.element_bytes)
                .ok_or_else(|| ModelError::Weights(format!("{label}: file offset overflows")))?;
            (raw_bytes, relative_offset)
        };
        let file_offset = self
            .data_offset
            .checked_add(relative_offset)
            .ok_or_else(|| ModelError::Weights(format!("{label}: file offset overflows")))?;
        let mut raw = Vec::new();
        raw.try_reserve_exact(raw_bytes)
            .map_err(|_| ModelError::Backend(format!("failed to allocate {label} raw bytes")))?;
        raw.resize(raw_bytes, 0);
        read_exact_at(&self.file, &mut raw, file_offset)
            .map_err(|error| ModelError::Weights(format!("{label}: read failed: {error}")))?;
        Ok(raw)
    }
}

/// Raw byte size of one block-aligned row for `quant`.
pub(super) fn raw_row_bytes(
    quant: GgufQuantType,
    cols: u64,
    label: &str,
) -> Result<u64, ModelError> {
    let block_elements = quant.block_elements() as u64;
    if cols == 0 || !cols.is_multiple_of(block_elements) {
        return Err(ModelError::Unsupported(format!(
            "{label}: columns {cols} are not divisible by GGML block size {block_elements} for {quant:?}"
        )));
    }
    let blocks = cols / block_elements;
    blocks
        .checked_mul(quant.block_bytes() as u64)
        .ok_or_else(|| ModelError::Weights(format!("{label}: raw row byte length overflows")))
}

pub(super) fn raw_matrix_byte_len(
    quant: GgufQuantType,
    rows: u64,
    cols: u64,
    label: &str,
) -> Result<u64, ModelError> {
    let row_bytes = raw_row_bytes(quant, cols, label)?;
    rows.checked_mul(row_bytes)
        .ok_or_else(|| ModelError::Weights(format!("{label}: raw matrix byte length overflows")))
}

pub(super) fn parse_f32_le(
    bytes: &[u8],
    expected: usize,
    label: &str,
) -> Result<Vec<f32>, ModelError> {
    if !bytes.len().is_multiple_of(4) || bytes.len() / 4 != expected {
        return Err(ModelError::Weights(format!(
            "{label}: f32 byte length {} does not match expected {expected} values",
            bytes.len()
        )));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(expected)
        .map_err(|_| ModelError::Backend(format!("failed to allocate {label} f32 values")))?;
    for chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(out)
}

/// Maps each HF grouped-order linear-attention V row (or column) to its source
/// index in GGUF's tiled V-head order. `num_v_heads` must be a multiple of
/// `num_k_heads`; `head_dim` is the per-head slice width (1 for scalar head
/// parameters, 128 for value heads).
pub(super) fn v_head_permutation(
    num_k_heads: usize,
    num_v_heads: usize,
    head_dim: usize,
) -> Result<Vec<usize>, ModelError> {
    if num_k_heads == 0
        || head_dim == 0
        || num_v_heads == 0
        || !num_v_heads.is_multiple_of(num_k_heads)
    {
        return Err(ModelError::Config(format!(
            "invalid linear attention head geometry k={num_k_heads} v={num_v_heads} dim={head_dim}"
        )));
    }
    let v_per_k = num_v_heads / num_k_heads;
    let total = num_v_heads
        .checked_mul(head_dim)
        .ok_or_else(|| ModelError::Config("V-head row count overflows".to_string()))?;
    let mut perm = Vec::new();
    perm.try_reserve_exact(total)
        .map_err(|_| ModelError::Backend("failed to allocate V-head permutation".to_string()))?;
    for hf in 0..total {
        let k = hf / (v_per_k * head_dim);
        let rem = hf % (v_per_k * head_dim);
        let vp = rem / head_dim;
        let d = rem % head_dim;
        perm.push((vp * num_k_heads + k) * head_dim + d);
    }
    Ok(perm)
}

/// Builds destination row indices mirroring [`reorder_rows`] over `total_rows`.
pub(super) fn vhead_row_map(
    total_rows: u64,
    row_offset: usize,
    perm: &[usize],
    label: &str,
) -> Result<Vec<u64>, ModelError> {
    let total = usize::try_from(total_rows)
        .map_err(|_| ModelError::Weights(format!("{label}: row count exceeds usize")))?;
    let end = row_offset
        .checked_add(perm.len())
        .ok_or_else(|| ModelError::Weights(format!("{label}: reorder range overflows")))?;
    if end > total {
        return Err(ModelError::Weights(format!(
            "{label}: reorder range {row_offset}..{end} exceeds {total} rows"
        )));
    }
    for &source in perm {
        if source >= perm.len() {
            return Err(ModelError::Weights(format!(
                "{label}: permutation source {source} out of range {}",
                perm.len()
            )));
        }
    }
    let mut rows = Vec::new();
    rows.try_reserve_exact(total)
        .map_err(|_| ModelError::Backend(format!("failed to allocate {label} row map")))?;
    for row in 0..total {
        let source = if (row_offset..end).contains(&row) {
            row_offset + perm[row - row_offset]
        } else {
            row
        };
        rows.push(u64::try_from(source).map_err(|_| {
            ModelError::Weights(format!("{label}: reordered row index exceeds u64"))
        })?);
    }
    Ok(rows)
}

pub(super) fn offset_row_indices(
    rows: &mut [u64],
    offset: u64,
    label: &str,
) -> Result<(), ModelError> {
    for row in rows {
        *row = row
            .checked_add(offset)
            .ok_or_else(|| ModelError::Weights(format!("{label}: row offset overflows")))?;
    }
    Ok(())
}

/// Reorders a contiguous row segment in-place so destination row `i` receives
/// source row `perm[i]` from the segment starting at `row_offset`.
pub(super) fn reorder_rows(
    values: &mut [f32],
    cols: usize,
    row_offset: usize,
    perm: &[usize],
    label: &str,
) -> Result<(), ModelError> {
    let count = perm.len();
    let segment = count
        .checked_mul(cols)
        .ok_or_else(|| ModelError::Weights(format!("{label}: reorder segment overflows")))?;
    let start = row_offset
        .checked_mul(cols)
        .ok_or_else(|| ModelError::Weights(format!("{label}: reorder offset overflows")))?;
    let end = start
        .checked_add(segment)
        .ok_or_else(|| ModelError::Weights(format!("{label}: reorder range overflows")))?;
    if end > values.len() {
        return Err(ModelError::Weights(format!(
            "{label}: reorder range {start}..{end} exceeds values length {}",
            values.len()
        )));
    }
    let mut temp = Vec::new();
    temp.try_reserve_exact(segment)
        .map_err(|_| ModelError::Backend(format!("failed to allocate {label} reorder buffer")))?;
    for &source in perm {
        if source >= count {
            return Err(ModelError::Weights(format!(
                "{label}: permutation source {source} out of range {count}"
            )));
        }
        let src_start = start + source * cols;
        temp.extend_from_slice(&values[src_start..src_start + cols]);
    }
    values[start..end].copy_from_slice(&temp);
    Ok(())
}

/// Reorders logical columns of a row-major matrix: destination column `i`
/// receives source column `perm[i]`.
pub(super) fn reorder_columns(
    values: &[f32],
    rows: usize,
    cols: usize,
    perm: &[usize],
    label: &str,
) -> Result<Vec<f32>, ModelError> {
    if perm.len() != cols {
        return Err(ModelError::Weights(format!(
            "{label}: column permutation length {} does not match columns {cols}",
            perm.len()
        )));
    }
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| ModelError::Weights(format!("{label}: matrix size overflows")))?;
    if values.len() != total {
        return Err(ModelError::Weights(format!(
            "{label}: matrix has {} values, expected {total}",
            values.len()
        )));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| ModelError::Backend(format!("failed to allocate {label} reordered matrix")))?;
    for row in 0..rows {
        let base = row * cols;
        for &source in perm {
            if source >= cols {
                return Err(ModelError::Weights(format!(
                    "{label}: permutation source {source} out of range {cols}"
                )));
            }
            out.push(values[base + source]);
        }
    }
    Ok(out)
}

#[allow(dead_code)]
pub(super) fn logical_f32_dtype() -> u32 {
    KESTREL_DTYPE_F32
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;
    use crate::qwen4::ple_table::PleHostTable;

    fn temp_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|value| value.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "kestrel-qwen4-gguf-test-{tag}-{}-{nanos}.gguf",
            std::process::id()
        ))
    }

    fn push_string(out: &mut Vec<u8>, text: &str) {
        out.extend_from_slice(&(text.len() as u64).to_le_bytes());
        out.extend_from_slice(text.as_bytes());
    }

    fn pad_to(out: &mut Vec<u8>, alignment: usize) {
        while !out.len().is_multiple_of(alignment) {
            out.push(0);
        }
    }

    fn q8_0_block(scale_bits: u16, values: &[i8; 32]) -> Vec<u8> {
        let mut block = Vec::with_capacity(34);
        block.extend_from_slice(&scale_bits.to_le_bytes());
        for &value in values {
            block.push(value as u8);
        }
        block
    }

    fn write_test_gguf() -> (PathBuf, Vec<u8>) {
        // Tensor A: q8.weight, logical [4, 32], 4 Q8_0 blocks (scale 0.5).
        let mut q8_data = Vec::new();
        let mut values = [0i8; 32];
        for row in 0..4 {
            for (index, slot) in values.iter_mut().enumerate() {
                *slot = (row * 32 + index) as i8;
            }
            q8_data.extend_from_slice(&q8_0_block(0x3800, &values)); // f16(0.5)
        }
        // Tensor B: q4.weight, logical [2, 64], 4 Q4_0 blocks (scale 1.0).
        let mut q4_data = Vec::new();
        for _row in 0..2 {
            for _block in 0..2 {
                q4_data.extend_from_slice(&0x3c00u16.to_le_bytes()); // f16(1.0)
                q4_data.extend_from_slice(&[0x79u8; 16]);
            }
        }
        // Tensor C: ple.weight, logical [4, 32], 4 Q8_0 blocks (scale 0.25).
        let mut ple_data = Vec::new();
        for row in 0..4 {
            for (index, slot) in values.iter_mut().enumerate() {
                *slot = ((row + 1) * 10 + (index / 8) as i32) as i8;
            }
            ple_data.extend_from_slice(&q8_0_block(0x3400, &values)); // f16(0.25)
        }
        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&3u64.to_le_bytes());
        header.extend_from_slice(&0u64.to_le_bytes());
        let mut offsets = [0u64; 3];
        let blobs = [&q8_data, &q4_data, &ple_data];
        let dims_list: [[u64; 2]; 3] = [[32, 4], [64, 2], [32, 4]];
        let types = [8u32, 2u32, 8u32];
        let names = ["q8.weight", "q4.weight", "ple.weight"];
        let mut data_offset = 0u64;
        for index in 0..3 {
            let aligned = (data_offset + 31) & !31;
            offsets[index] = aligned;
            data_offset = aligned + blobs[index].len() as u64;
        }
        for index in 0..3 {
            push_string(&mut header, names[index]);
            header.extend_from_slice(&2u32.to_le_bytes());
            for dim in dims_list[index] {
                header.extend_from_slice(&dim.to_le_bytes());
            }
            header.extend_from_slice(&types[index].to_le_bytes());
            header.extend_from_slice(&offsets[index].to_le_bytes());
        }
        let data_start = (header.len() + 31) & !31;
        let mut file = header;
        pad_to(&mut file, 32);
        for index in 0..3 {
            let absolute = offsets[index] as usize;
            if file.len() < data_start + absolute {
                file.resize(data_start + absolute, 0);
            }
            file.extend_from_slice(blobs[index]);
        }
        let path = temp_path("raw");
        fs::write(&path, &file).expect("write gguf fixture");
        (path, file)
    }

    #[test]
    fn v_head_permutation_and_reorders_match_tiled_layout() {
        let perm = v_head_permutation(2, 4, 2).expect("permutation");
        assert_eq!(perm, vec![0, 1, 4, 5, 2, 3, 6, 7]);
        let mut rows: Vec<f32> = (0..8).map(|index| index as f32).collect();
        reorder_rows(&mut rows, 1, 0, &perm, "rows").expect("reorder rows");
        assert_eq!(rows, vec![0.0, 1.0, 4.0, 5.0, 2.0, 3.0, 6.0, 7.0]);
        let matrix: Vec<f32> = (0..16).map(|index| index as f32).collect();
        let permuted = reorder_columns(&matrix, 2, 8, &perm, "cols").expect("reorder cols");
        assert_eq!(
            permuted,
            vec![
                0.0, 1.0, 4.0, 5.0, 2.0, 3.0, 6.0, 7.0, 8.0, 9.0, 12.0, 13.0, 10.0, 11.0, 14.0,
                15.0
            ]
        );
        assert!(v_head_permutation(3, 4, 1).is_err());
    }

    #[test]
    fn native_raw_matrix_reads_exact_stored_blocks() {
        let (path, _) = write_test_gguf();
        let reader = WeightReader::open(&path).expect("open gguf");
        let raw = RawTensorReader::open_if_quantized(&reader, "q8.weight")
            .expect("open quantized")
            .expect("quantized tensor");
        let matrix = raw
            .read_quantized_matrix(&[4, 32], "q8")
            .expect("raw matrix")
            .expect("quantized matrix");
        assert_eq!(matrix.quant, GgufQuantType::Q8_0);
        assert_eq!(matrix.rows, 4);
        assert_eq!(matrix.cols, 32);
        assert_eq!(
            matrix.data,
            reader.read_stored("q8.weight").expect("stored")
        );
        assert_eq!(
            raw_matrix_byte_len(GgufQuantType::Q4_K, 3, 256, "q4k").expect("q4k len"),
            3 * 144
        );
        assert_eq!(
            raw_matrix_byte_len(GgufQuantType::Q6_K, 3, 256, "q6k").expect("q6k len"),
            3 * 210
        );
        assert!(raw_row_bytes(GgufQuantType::Q8_0, 33, "unaligned").is_err());
        drop(reader);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn raw_reader_reads_quantized_blocks_by_range() {
        let (path, _) = write_test_gguf();
        let reader = WeightReader::open(&path).expect("open gguf");
        let raw = RawTensorReader::open(&reader, "q8.weight").expect("raw reader");
        raw.require_shape(&[4, 32]).expect("shape");
        let row0 = raw.read_f32_range(0, 32, "row0").expect("row0");
        let expected0: Vec<f32> = (0..32).map(|index| index as f32 * 0.5).collect();
        assert_eq!(row0, expected0);
        let row2 = raw.read_f32_range(64, 32, "row2").expect("row2");
        let expected2: Vec<f32> = (0..32).map(|index| (64 + index) as f32 * 0.5).collect();
        assert_eq!(row2, expected2);
        assert!(raw.read_f32_range(1, 32, "unaligned").is_err());

        let q4 = RawTensorReader::open(&reader, "q4.weight").expect("q4 reader");
        q4.require_shape(&[2, 64]).expect("q4 shape");
        let all = q4.read_f32_range(0, 128, "q4").expect("q4 values");
        assert_eq!(all.len(), 128);
        for block in 0..4 {
            let base = block * 32;
            for index in 0..16 {
                assert_eq!(all[base + index], 1.0);
                assert_eq!(all[base + 16 + index], -1.0);
            }
        }
        drop(reader);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn gguf_ple_table_gathers_dequantized_rows() {
        let (path, _) = write_test_gguf();
        let reader = WeightReader::open(&path).expect("open gguf");
        let info = reader.storage_info("ple.weight").expect("storage info");
        let table = PleHostTable::from_gguf_quantized(
            info.path.clone(),
            info.data_offset,
            info.ggml_quant_type.expect("quant type"),
            4,
            32,
        )
        .expect("gguf ple table");
        let out = table
            .gather(&[3, 0], 1, 2, KESTREL_DTYPE_F32)
            .expect("gather");
        let decoded = parse_f32_le(&out, 64, "gather").expect("decode");
        // Row 3: q = 40 + group(0..3); scale 0.25. Row 0: q = 10 + group.
        for group in 0..4 {
            let expected_row3 = (40 + group as i32) as f32 * 0.25;
            let expected_row0 = (10 + group as i32) as f32 * 0.25;
            for offset in 0..8 {
                assert_eq!(decoded[group * 8 + offset], expected_row3);
                assert_eq!(decoded[32 + group * 8 + offset], expected_row0);
            }
        }
        drop(reader);
        let _ = fs::remove_file(path);
    }
}
