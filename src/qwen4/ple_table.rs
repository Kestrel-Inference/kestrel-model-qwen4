// SPDX-License-Identifier: Apache-2.0

//! Host-resident PLE n-gram embedding table with random row gather. The table
//! is never copied wholesale to the device: forward gathers the small set of
//! rows per token and sends only the resulting embeddings.

use std::fs::File;
use std::io;
use std::path::PathBuf;

use kestrel_weights::{
    append_f32_le_bytes_to_dtype, decode_to_f32, dequantize_gguf_quant_f32, dtype_size_bytes,
    encode_f32_values, gguf_quant_block_info,
};

use crate::ModelError;
use crate::error::weight_error;

const PARALLEL_GATHER_THRESHOLD: usize = 1024;
const MAX_GATHER_THREADS: usize = 16;

pub(super) enum PleHostTable {
    Memory {
        data: Vec<u8>,
        dtype: u32,
        rows: u64,
        cols: u64,
    },
    GgufQuantized {
        path: PathBuf,
        data_offset: u64,
        ggml_type: u32,
        rows: u64,
        cols: u64,
        row_bytes: u64,
    },
    GgufStored {
        path: PathBuf,
        data_offset: u64,
        dtype: u32,
        rows: u64,
        cols: u64,
        row_bytes: u64,
    },
}

#[derive(Default)]
struct GatherScratch {
    raw: Vec<u8>,
    f32_le: Vec<u8>,
    converted: Vec<u8>,
}

impl PleHostTable {
    pub(super) fn from_memory(
        data: Vec<u8>,
        dtype: u32,
        rows: u64,
        cols: u64,
    ) -> Result<Self, ModelError> {
        let elem = dtype_size_bytes(dtype)
            .ok_or_else(|| ModelError::Weights(format!("unsupported PLE table dtype {dtype}")))?;
        let expected = rows
            .checked_mul(cols)
            .and_then(|numel| numel.checked_mul(elem as u64))
            .ok_or_else(|| ModelError::Weights("PLE table byte length overflows".to_string()))?;
        if expected != data.len() as u64 {
            return Err(ModelError::Weights(format!(
                "PLE table memory data has {} bytes, expected {expected}",
                data.len()
            )));
        }
        Ok(Self::Memory {
            data,
            dtype,
            rows,
            cols,
        })
    }

    pub(super) fn from_gguf_quantized(
        path: PathBuf,
        data_offset: u64,
        ggml_type: u32,
        rows: u64,
        cols: u64,
    ) -> Result<Self, ModelError> {
        let (block_elements, block_bytes) = gguf_quant_block_info(ggml_type).ok_or_else(|| {
            ModelError::Unsupported(format!(
                "PLE table GGML quantization type {ggml_type} is not supported"
            ))
        })?;
        if cols == 0 || !cols.is_multiple_of(block_elements) {
            return Err(ModelError::Weights(format!(
                "PLE table columns {cols} are not divisible by GGML block size {block_elements}"
            )));
        }
        let row_bytes = (cols / block_elements)
            .checked_mul(block_bytes)
            .ok_or_else(|| ModelError::Weights("PLE table row bytes overflow".to_string()))?;
        let total = rows
            .checked_mul(row_bytes)
            .and_then(|bytes| data_offset.checked_add(bytes))
            .ok_or_else(|| ModelError::Weights("PLE table byte range overflows".to_string()))?;
        let file_len = std::fs::metadata(&path)
            .map_err(|error| ModelError::Weights(format!("PLE table {}: {error}", path.display())))?
            .len();
        if total > file_len {
            return Err(ModelError::Weights(format!(
                "PLE table range ends at {total}, beyond file length {file_len}"
            )));
        }
        Ok(Self::GgufQuantized {
            path,
            data_offset,
            ggml_type,
            rows,
            cols,
            row_bytes,
        })
    }

    pub(super) fn from_gguf_stored(
        path: PathBuf,
        data_offset: u64,
        dtype: u32,
        rows: u64,
        cols: u64,
    ) -> Result<Self, ModelError> {
        let elem = dtype_size_bytes(dtype)
            .ok_or_else(|| ModelError::Weights(format!("unsupported PLE table dtype {dtype}")))?;
        if cols == 0 || rows == 0 {
            return Err(ModelError::Weights(
                "PLE table dimensions must be positive".to_string(),
            ));
        }
        let row_bytes = cols
            .checked_mul(elem as u64)
            .ok_or_else(|| ModelError::Weights("PLE table row bytes overflow".to_string()))?;
        let total = rows
            .checked_mul(row_bytes)
            .and_then(|bytes| data_offset.checked_add(bytes))
            .ok_or_else(|| ModelError::Weights("PLE table byte range overflows".to_string()))?;
        let file_len = std::fs::metadata(&path)
            .map_err(|error| ModelError::Weights(format!("PLE table {}: {error}", path.display())))?
            .len();
        if total > file_len {
            return Err(ModelError::Weights(format!(
                "PLE table range ends at {total}, beyond file length {file_len}"
            )));
        }
        Ok(Self::GgufStored {
            path,
            data_offset,
            dtype,
            rows,
            cols,
            row_bytes,
        })
    }

    pub(super) fn rows(&self) -> u64 {
        match self {
            Self::Memory { rows, .. }
            | Self::GgufQuantized { rows, .. }
            | Self::GgufStored { rows, .. } => *rows,
        }
    }

    pub(super) fn cols(&self) -> u64 {
        match self {
            Self::Memory { cols, .. }
            | Self::GgufQuantized { cols, .. }
            | Self::GgufStored { cols, .. } => *cols,
        }
    }

    /// Gathers `[tokens, heads]` row indices into a contiguous `[tokens,
    /// heads * cols]` tensor encoded in `dtype`.
    pub(super) fn gather(
        &self,
        ngram_rows: &[u32],
        tokens: usize,
        heads: usize,
        dtype: u32,
    ) -> Result<Vec<u8>, ModelError> {
        let elem = dtype_size_bytes(dtype)
            .ok_or_else(|| ModelError::Weights(format!("unsupported PLE gather dtype {dtype}")))?;
        let expected_indices = tokens
            .checked_mul(heads)
            .ok_or_else(|| ModelError::Weights("PLE gather index count overflows".to_string()))?;
        if ngram_rows.len() != expected_indices {
            return Err(ModelError::Weights(format!(
                "PLE gather has {} row indices, expected {expected_indices}",
                ngram_rows.len()
            )));
        }
        let cols = usize::try_from(self.cols())
            .map_err(|_| ModelError::Weights("PLE table columns exceed usize".to_string()))?;
        let row_bytes = cols
            .checked_mul(elem)
            .ok_or_else(|| ModelError::Weights("PLE gathered row bytes overflow".to_string()))?;
        let out_bytes = expected_indices
            .checked_mul(row_bytes)
            .ok_or_else(|| ModelError::Weights("PLE gathered output overflows".to_string()))?;
        let rows = self.rows();
        for &row in ngram_rows {
            if u64::from(row) >= rows {
                return Err(ModelError::InvalidInput(format!(
                    "PLE n-gram row {row} is outside table with {rows} rows"
                )));
            }
        }
        let mut out = Vec::new();
        out.try_reserve_exact(out_bytes)
            .map_err(|_| ModelError::Backend("failed to allocate PLE embeddings".to_string()))?;
        out.resize(out_bytes, 0);
        if tokens == 0 {
            return Ok(out);
        }
        let threads = if expected_indices >= PARALLEL_GATHER_THRESHOLD {
            std::thread::available_parallelism()
                .map(|value| value.get())
                .unwrap_or(1)
                .min(MAX_GATHER_THREADS)
                .min(tokens)
        } else {
            1
        };
        if threads <= 1 {
            let mut scratch = GatherScratch::default();
            let file = self.open_file()?;
            self.gather_into(
                ngram_rows,
                &mut out,
                dtype,
                elem,
                row_bytes,
                file.as_ref(),
                &mut scratch,
            )?;
            return Ok(out);
        }
        let chunk_tokens = tokens.div_ceil(threads);
        let chunk_index_len = chunk_tokens
            .checked_mul(heads)
            .ok_or_else(|| ModelError::Weights("PLE gather chunk overflows".to_string()))?;
        let chunk_out_len = chunk_tokens
            .checked_mul(row_bytes)
            .ok_or_else(|| ModelError::Weights("PLE gather output chunk overflows".to_string()))?;
        let mut result: Result<(), ModelError> = Ok(());
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            let mut failed = None;
            for (indices, out_chunk) in ngram_rows
                .chunks(chunk_index_len)
                .zip(out.chunks_mut(chunk_out_len))
            {
                let file = match self.open_file() {
                    Ok(file) => file,
                    Err(error) => {
                        failed = Some(error);
                        break;
                    }
                };
                handles.push(scope.spawn(move || -> Result<(), ModelError> {
                    let mut scratch = GatherScratch::default();
                    self.gather_into(
                        indices,
                        out_chunk,
                        dtype,
                        elem,
                        row_bytes,
                        file.as_ref(),
                        &mut scratch,
                    )
                }));
            }
            if let Some(error) = failed {
                result = Err(error);
            }
            for handle in handles {
                match handle.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => {
                        if result.is_ok() {
                            result = Err(error);
                        }
                    }
                    Err(_) => {
                        if result.is_ok() {
                            result = Err(ModelError::Backend(
                                "PLE gather worker thread panicked".to_string(),
                            ));
                        }
                    }
                }
            }
        });
        result?;
        Ok(out)
    }

    fn open_file(&self) -> Result<Option<File>, ModelError> {
        match self {
            Self::Memory { .. } => Ok(None),
            Self::GgufQuantized { path, .. } | Self::GgufStored { path, .. } => {
                File::open(path).map(Some).map_err(|error| {
                    ModelError::Weights(format!("PLE table {}: {error}", path.display()))
                })
            }
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    fn gather_into(
        &self,
        ngram_rows: &[u32],
        out: &mut [u8],
        dtype: u32,
        _elem: usize,
        row_bytes: usize,
        file: Option<&File>,
        scratch: &mut GatherScratch,
    ) -> Result<(), ModelError> {
        match self {
            Self::Memory {
                data,
                dtype: stored,
                rows,
                cols,
            } => {
                let stored_elem = dtype_size_bytes(*stored).ok_or_else(|| {
                    ModelError::Weights(format!("unsupported PLE table dtype {stored}"))
                })?;
                let stored_row_bytes = usize::try_from(*cols)
                    .ok()
                    .and_then(|cols| cols.checked_mul(stored_elem))
                    .ok_or_else(|| ModelError::Weights("PLE row bytes overflow".to_string()))?;
                let cols_usize = usize::try_from(*cols)
                    .map_err(|_| ModelError::Weights("PLE columns exceed usize".to_string()))?;
                for (slot, &row) in ngram_rows.iter().enumerate() {
                    if u64::from(row) >= *rows {
                        return Err(ModelError::InvalidInput(format!(
                            "PLE n-gram row {row} is outside table with {rows} rows"
                        )));
                    }
                    let src = usize::try_from(row)
                        .ok()
                        .and_then(|row| row.checked_mul(stored_row_bytes))
                        .ok_or_else(|| {
                            ModelError::Weights("PLE row offset overflows".to_string())
                        })?;
                    let src_row = data.get(src..src + stored_row_bytes).ok_or_else(|| {
                        ModelError::Weights("PLE row outside table data".to_string())
                    })?;
                    let dst_start = slot * row_bytes;
                    let dst = &mut out[dst_start..dst_start + row_bytes];
                    if *stored == dtype {
                        dst.copy_from_slice(src_row);
                    } else {
                        let values = decode_to_f32(src_row, *stored).map_err(weight_error)?;
                        if values.len() != cols_usize {
                            return Err(ModelError::Weights("PLE row width mismatch".to_string()));
                        }
                        scratch.converted.clear();
                        scratch.converted.extend_from_slice(
                            &encode_f32_values(&values, dtype).map_err(weight_error)?,
                        );
                        dst.copy_from_slice(&scratch.converted);
                    }
                }
                Ok(())
            }
            Self::GgufQuantized {
                data_offset,
                ggml_type,
                rows,
                cols,
                row_bytes: table_row_bytes,
                ..
            } => {
                let file = file.ok_or_else(|| {
                    ModelError::Backend("PLE table file handle is missing".to_string())
                })?;
                let cols_u64 = *cols;
                let raw_row_bytes = usize::try_from(*table_row_bytes).map_err(|_| {
                    ModelError::Weights("PLE raw row bytes exceed usize".to_string())
                })?;
                for (slot, &row) in ngram_rows.iter().enumerate() {
                    if u64::from(row) >= *rows {
                        return Err(ModelError::InvalidInput(format!(
                            "PLE n-gram row {row} is outside table with {rows} rows"
                        )));
                    }
                    let row_offset = data_offset
                        .checked_add(u64::from(row) * *table_row_bytes)
                        .ok_or_else(|| {
                            ModelError::Weights("PLE file offset overflows".to_string())
                        })?;
                    scratch.raw.resize(raw_row_bytes, 0);
                    read_exact_at(file, &mut scratch.raw, row_offset).map_err(|error| {
                        ModelError::Weights(format!("PLE table read failed: {error}"))
                    })?;
                    scratch.f32_le =
                        dequantize_gguf_quant_f32(*ggml_type, &scratch.raw, cols_u64, "PLE table")
                            .map_err(weight_error)?;
                    scratch.converted.clear();
                    append_f32_le_bytes_to_dtype(&scratch.f32_le, dtype, &mut scratch.converted)
                        .map_err(weight_error)?;
                    let dst_start = slot * row_bytes;
                    let dst = &mut out[dst_start..dst_start + row_bytes];
                    if scratch.converted.len() != row_bytes {
                        return Err(ModelError::Weights(
                            "PLE dequantized row width mismatch".to_string(),
                        ));
                    }
                    dst.copy_from_slice(&scratch.converted);
                }
                Ok(())
            }
            Self::GgufStored {
                data_offset,
                dtype: stored_dtype,
                rows,
                cols,
                row_bytes: table_row_bytes,
                ..
            } => {
                let file = file.ok_or_else(|| {
                    ModelError::Backend("PLE table file handle is missing".to_string())
                })?;
                let raw_row_bytes = usize::try_from(*table_row_bytes).map_err(|_| {
                    ModelError::Weights("PLE raw row bytes exceed usize".to_string())
                })?;
                let cols_usize = usize::try_from(*cols)
                    .map_err(|_| ModelError::Weights("PLE columns exceed usize".to_string()))?;
                for (slot, &row) in ngram_rows.iter().enumerate() {
                    if u64::from(row) >= *rows {
                        return Err(ModelError::InvalidInput(format!(
                            "PLE n-gram row {row} is outside table with {rows} rows"
                        )));
                    }
                    let row_offset = data_offset
                        .checked_add(u64::from(row) * *table_row_bytes)
                        .ok_or_else(|| {
                            ModelError::Weights("PLE file offset overflows".to_string())
                        })?;
                    scratch.raw.resize(raw_row_bytes, 0);
                    read_exact_at(file, &mut scratch.raw, row_offset).map_err(|error| {
                        ModelError::Weights(format!("PLE table read failed: {error}"))
                    })?;
                    let dst_start = slot * row_bytes;
                    let dst = &mut out[dst_start..dst_start + row_bytes];
                    if *stored_dtype == dtype {
                        if raw_row_bytes != row_bytes {
                            return Err(ModelError::Weights(
                                "PLE stored row width mismatch".to_string(),
                            ));
                        }
                        dst.copy_from_slice(&scratch.raw);
                    } else {
                        let values =
                            decode_to_f32(&scratch.raw, *stored_dtype).map_err(weight_error)?;
                        if values.len() != cols_usize {
                            return Err(ModelError::Weights("PLE row width mismatch".to_string()));
                        }
                        scratch.converted.clear();
                        scratch.converted.extend_from_slice(
                            &encode_f32_values(&values, dtype).map_err(weight_error)?,
                        );
                        if scratch.converted.len() != row_bytes {
                            return Err(ModelError::Weights(
                                "PLE converted row width mismatch".to_string(),
                            ));
                        }
                        dst.copy_from_slice(&scratch.converted);
                    }
                }
                Ok(())
            }
        }
    }
}

pub(super) fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        let read = platform_read_at(file, buf, offset)?;
        if read == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short read at PLE table offset",
            ));
        }
        offset += read as u64;
        buf = &mut buf[read..];
    }
    Ok(())
}

#[cfg(windows)]
fn platform_read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(buf, offset)
}

#[cfg(unix)]
fn platform_read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buf, offset)
}

#[cfg(not(any(windows, unix)))]
fn platform_read_at(_file: &File, _buf: &mut [u8], _offset: u64) -> io::Result<usize> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "positioned file reads are unsupported on this platform",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        for value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    #[test]
    fn memory_table_gathers_rows_in_head_major_order() {
        let values: Vec<f32> = (0..12).map(|index| index as f32).collect();
        let table = PleHostTable::from_memory(f32_bytes(&values), 1, 3, 4).expect("table");
        let out = table.gather(&[2, 0], 1, 2, 1).expect("gather");
        let decoded: Vec<f32> = out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(decoded, vec![8.0, 9.0, 10.0, 11.0, 0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn memory_table_rejects_out_of_range_rows_and_bad_lengths() {
        let table = PleHostTable::from_memory(f32_bytes(&[0.0; 8]), 1, 2, 4).expect("table");
        assert!(table.gather(&[2], 1, 1, 1).is_err());
        assert!(table.gather(&[0, 1], 1, 1, 1).is_err());
        assert!(PleHostTable::from_memory(vec![0u8; 7], 1, 2, 4).is_err());
    }
}
