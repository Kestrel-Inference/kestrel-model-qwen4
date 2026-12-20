// SPDX-License-Identifier: Apache-2.0

//! Host-side quantized expert storage for Qwen4-MoE offload.
//!
//! Matrices are stored as either canonical quantized bytes (W4
//! group-32 or W8 per-channel data + f16 scales) or native GGUF/MX raw block
//! bytes (no separate scales). Memory backing keeps the concatenated payload
//! in a `Vec<u8>`; file backing writes page-aligned segments into a temporary
//! `experts.qpack.tmp` after a one-page v3 header, then atomically renames it
//! over `<store_dir>/experts.qpack` on [`HostExpertStore::seal`]. Existing
//! packs whose header identity/geometry/fingerprint/formats and total file
//! length match a deterministic layout plan are reopened for reuse.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use kestrel_quant::{NativeQuantMatrixRef, QuantFormat, QuantMatrixRef};
use kestrel_weights::{W4_GROUP_SIZE, quantize_w4_group32, quantize_w8_per_channel};

use super::format::{LayerFormats, MatrixFormat};
use super::pack::{
    PACK_FILE_NAME, PACK_HEADER_BYTES, PACK_TEMP_FILE_NAME, PAGE_BYTES, PackHeader, PackIdentity,
};
use crate::ModelError;
use crate::error::weight_error;

#[cfg(test)]
pub(crate) use super::format::canonical_byte_lengths as matrix_byte_lengths;

/// A byte segment inside a [`HostExpertStore`] backing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Segment {
    pub offset: u64,
    pub len: u64,
}

impl Segment {
    pub fn end(&self) -> Option<u64> {
        self.offset.checked_add(self.len)
    }
}

/// Location and storage layout of one routed-expert matrix in the host store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MatrixLocation {
    pub format: MatrixFormat,
    pub rows: u32,
    pub cols: u32,
    pub data: Segment,
    pub scales: Segment,
}

impl MatrixLocation {
    #[cfg(test)]
    pub fn total_bytes(&self) -> u64 {
        self.data.len.saturating_add(self.scales.len)
    }
}

/// Store descriptors for one routed expert (gate/up merged rows plus down).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OffloadedExpert {
    pub gate_up: MatrixLocation,
    pub down: MatrixLocation,
}

impl OffloadedExpert {
    #[cfg(test)]
    pub fn total_bytes(&self) -> u64 {
        self.gate_up
            .total_bytes()
            .saturating_add(self.down.total_bytes())
    }
}

/// Borrowed canonical NVFP4 matrix storage (raw codes + scales with trailing
/// effective global scale).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Nvfp4MatrixRef<'a> {
    pub rows: usize,
    pub cols: usize,
    pub data: &'a [u8],
    pub scales: &'a [u8],
}

/// Borrowed expert matrix storage in either canonical, native, or NVFP4 layout.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ExpertMatrixRef<'a> {
    Canonical(QuantMatrixRef<'a>),
    Native(NativeQuantMatrixRef<'a>),
    Nvfp4(Nvfp4MatrixRef<'a>),
}

impl ExpertMatrixRef<'_> {
    pub(crate) fn cols(&self) -> usize {
        match self {
            Self::Canonical(matrix) => matrix.cols,
            Self::Native(matrix) => matrix.cols,
            Self::Nvfp4(matrix) => matrix.cols,
        }
    }
}

/// Owned matrices fetched for one routed expert from the host store.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct OwnedExpertMatrices {
    pub gate_up_data: Vec<u8>,
    pub gate_up_scales: Vec<u8>,
    pub down_data: Vec<u8>,
    pub down_scales: Vec<u8>,
}

impl OwnedExpertMatrices {
    pub fn clear(&mut self) {
        self.gate_up_data.clear();
        self.gate_up_scales.clear();
        self.down_data.clear();
        self.down_scales.clear();
    }

    #[cfg(test)]
    pub fn total_bytes(&self) -> u64 {
        let parts = [
            self.gate_up_data.len(),
            self.gate_up_scales.len(),
            self.down_data.len(),
            self.down_scales.len(),
        ];
        parts
            .into_iter()
            .try_fold(0_u64, |acc, len| acc.checked_add(len as u64))
            .unwrap_or(u64::MAX)
    }

    pub fn gate_up_ref<'a>(&'a self, location: &MatrixLocation) -> ExpertMatrixRef<'a> {
        matrix_ref(location, &self.gate_up_data, &self.gate_up_scales)
    }

    pub fn down_ref<'a>(&'a self, location: &MatrixLocation) -> ExpertMatrixRef<'a> {
        matrix_ref(location, &self.down_data, &self.down_scales)
    }
}

fn matrix_ref<'a>(
    location: &MatrixLocation,
    data: &'a [u8],
    scales: &'a [u8],
) -> ExpertMatrixRef<'a> {
    match location.format {
        MatrixFormat::Canonical(format) => ExpertMatrixRef::Canonical(QuantMatrixRef {
            format,
            rows: location.rows as usize,
            cols: location.cols as usize,
            data,
            scales,
        }),
        MatrixFormat::Native(format) => ExpertMatrixRef::Native(NativeQuantMatrixRef {
            format,
            rows: location.rows as usize,
            cols: location.cols as usize,
            data,
        }),
        MatrixFormat::Nvfp4 => ExpertMatrixRef::Nvfp4(Nvfp4MatrixRef {
            rows: location.rows as usize,
            cols: location.cols as usize,
            data,
            scales,
        }),
    }
}

enum StoreBacking {
    Memory(Vec<u8>),
    File {
        file: Option<File>,
        path: PathBuf,
        write_path: Option<PathBuf>,
    },
}

/// Host-side store of quantized routed-expert matrices.
pub(crate) struct HostExpertStore {
    canonical_format: QuantFormat,
    layer_formats: Vec<LayerFormats>,
    observed_formats: Vec<MatrixFormat>,
    backing: StoreBacking,
    /// Logical backing length (also the next append cursor).
    cursor: u64,
    /// True when an existing validated pack was opened without rebuilding.
    reused: bool,
    /// Planned final byte length for identity-built fresh stores.
    expected_total: Option<u64>,
}

impl Drop for HostExpertStore {
    fn drop(&mut self) {
        if let StoreBacking::File {
            file,
            write_path: Some(temp_path),
            ..
        } = &mut self.backing
        {
            // Close the handle before removing the temporary pack on Windows.
            file.take();
            let _ = fs::remove_file(temp_path);
        }
    }
}

impl HostExpertStore {
    /// Creates a new store, truncating/replacing any existing pack when
    /// `store_dir` is provided. File-backed fresh stores write into
    /// `experts.qpack.tmp` and replace `experts.qpack` on [`Self::seal`]. With
    /// `None`, the store is memory-backed.
    #[cfg(test)]
    pub(crate) fn new(
        canonical_format: QuantFormat,
        store_dir: Option<&Path>,
    ) -> Result<Self, ModelError> {
        if store_dir.is_none() {
            return Ok(Self::memory(canonical_format));
        }
        let identity = PackIdentity::placeholder(canonical_format);
        let header = PackHeader::new(identity, 0).encode()?;
        Self::create_file_store(
            store_dir.expect("checked Some"),
            canonical_format,
            &header,
            None,
            Vec::new(),
            Vec::new(),
        )
    }

    /// Opens an existing validated pack for reuse when it matches `identity`
    /// and the deterministic layout plan; otherwise creates a fresh temporary
    /// pack that will atomically replace the destination on [`Self::seal`].
    /// With `None`, returns a fresh memory-backed store.
    pub(crate) fn open_for_identity(
        identity: &PackIdentity,
        store_dir: Option<&Path>,
    ) -> Result<Self, ModelError> {
        let Some(dir) = store_dir else {
            return Ok(Self::memory_with_identity(identity));
        };
        fs::create_dir_all(dir).map_err(|error| {
            ModelError::Weights(format!(
                "failed to create expert store directory '{}': {error}",
                dir.display()
            ))
        })?;
        if let Some(store) = Self::try_reuse(identity, dir)? {
            return Ok(store);
        }
        let plan = identity.plan()?;
        let header = PackHeader::new(identity.clone(), plan.total_bytes).encode()?;
        let formats = collect_formats(&identity.layer_formats);
        Self::create_file_store(
            dir,
            identity.canonical_format,
            &header,
            Some(plan.total_bytes),
            identity.layer_formats.clone(),
            formats,
        )
    }

    #[cfg(test)]
    fn memory(canonical_format: QuantFormat) -> Self {
        Self::memory_with_layer_formats(canonical_format, Vec::new())
    }

    fn memory_with_identity(identity: &PackIdentity) -> Self {
        Self::memory_with_layer_formats(identity.canonical_format, identity.layer_formats.clone())
    }

    fn memory_with_layer_formats(
        canonical_format: QuantFormat,
        layer_formats: Vec<LayerFormats>,
    ) -> Self {
        let observed_formats = collect_formats(&layer_formats);
        Self {
            canonical_format,
            layer_formats,
            observed_formats,
            backing: StoreBacking::Memory(Vec::new()),
            cursor: 0,
            reused: false,
            expected_total: None,
        }
    }

    fn create_file_store(
        dir: &Path,
        canonical_format: QuantFormat,
        header: &[u8],
        expected_total: Option<u64>,
        layer_formats: Vec<LayerFormats>,
        observed_formats: Vec<MatrixFormat>,
    ) -> Result<Self, ModelError> {
        fs::create_dir_all(dir).map_err(|error| {
            ModelError::Weights(format!(
                "failed to create expert store directory '{}': {error}",
                dir.display()
            ))
        })?;
        let path = dir.join(PACK_FILE_NAME);
        let temp_path = dir.join(PACK_TEMP_FILE_NAME);
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&temp_path)
            .map_err(|error| {
                ModelError::Weights(format!(
                    "failed to create expert pack '{}': {error}",
                    temp_path.display()
                ))
            })?;
        file.seek(SeekFrom::Start(0))
            .and_then(|_| file.write_all(header))
            .map_err(|error| {
                ModelError::Weights(format!(
                    "failed to write expert pack header '{}': {error}",
                    temp_path.display()
                ))
            })?;
        Ok(Self {
            canonical_format,
            layer_formats,
            observed_formats,
            backing: StoreBacking::File {
                file: Some(file),
                path,
                write_path: Some(temp_path),
            },
            cursor: PACK_HEADER_BYTES,
            reused: false,
            expected_total,
        })
    }

    fn try_reuse(identity: &PackIdentity, dir: &Path) -> Result<Option<Self>, ModelError> {
        let path = dir.join(PACK_FILE_NAME);
        let metadata = match fs::metadata(&path) {
            Ok(metadata) => metadata,
            Err(_) => return Ok(None),
        };
        if !metadata.is_file() {
            return Ok(None);
        }
        let plan = identity.plan()?;
        if metadata.len() != plan.total_bytes {
            return Ok(None);
        }
        let mut file = match OpenOptions::new().read(true).write(true).open(&path) {
            Ok(file) => file,
            Err(_) => return Ok(None),
        };
        let mut header_bytes = vec![0_u8; usize::try_from(PACK_HEADER_BYTES).expect("header fits")];
        if file.read_exact(&mut header_bytes).is_err() {
            return Ok(None);
        }
        let header = match PackHeader::decode(&header_bytes) {
            Ok(header) => header,
            Err(_) => return Ok(None),
        };
        if header.identity != *identity || header.expected_total_bytes != plan.total_bytes {
            return Ok(None);
        }
        let formats = collect_formats(&identity.layer_formats);
        Ok(Some(Self {
            canonical_format: identity.canonical_format,
            layer_formats: identity.layer_formats.clone(),
            observed_formats: formats,
            backing: StoreBacking::File {
                file: Some(file),
                path,
                write_path: None,
            },
            cursor: plan.total_bytes,
            reused: true,
            expected_total: None,
        }))
    }

    /// Flushes and atomically replaces `<store_dir>/experts.qpack` with the
    /// completed temporary pack. Memory-backed and already-sealed stores are
    /// unchanged.
    pub(crate) fn seal(&mut self) -> Result<(), ModelError> {
        let (final_path, temp_path, mut file) = match &mut self.backing {
            StoreBacking::Memory(_) => return Ok(()),
            StoreBacking::File {
                file,
                path,
                write_path,
            } => {
                let Some(temp_path) = write_path.clone() else {
                    return Ok(());
                };
                (path.clone(), temp_path, file.take())
            }
        };
        let discard_temp = |temp: &Path| {
            let _ = fs::remove_file(temp);
        };
        if let Some(expected) = self.expected_total
            && self.cursor != expected
        {
            discard_temp(&temp_path);
            return Err(ModelError::Weights(format!(
                "expert pack '{}' wrote {} bytes, layout plan expected {expected}",
                final_path.display(),
                self.cursor
            )));
        }
        let flush_result = match file.as_mut() {
            Some(handle) => handle.flush(),
            None => Ok(()),
        };
        // Close our temporary handle before renaming (required on Windows).
        drop(file);
        if let Err(error) = flush_result {
            discard_temp(&temp_path);
            return Err(ModelError::Weights(format!(
                "failed to flush expert pack '{}': {error}",
                temp_path.display()
            )));
        }
        if let Err(error) = fs::rename(&temp_path, &final_path) {
            discard_temp(&temp_path);
            if let StoreBacking::File { write_path, .. } = &mut self.backing {
                *write_path = None;
            }
            return Err(ModelError::Weights(format!(
                "failed to seal expert pack '{}': {error}",
                final_path.display()
            )));
        }
        let reopened = match OpenOptions::new().read(true).write(true).open(&final_path) {
            Ok(file) => file,
            Err(error) => {
                if let StoreBacking::File {
                    file, write_path, ..
                } = &mut self.backing
                {
                    *file = None;
                    *write_path = None;
                }
                return Err(ModelError::Weights(format!(
                    "failed to reopen sealed expert pack '{}': {error}",
                    final_path.display()
                )));
            }
        };
        self.backing = StoreBacking::File {
            file: Some(reopened),
            path: final_path,
            write_path: None,
        };
        self.expected_total = None;
        Ok(())
    }

    pub(crate) fn reused(&self) -> bool {
        self.reused
    }

    pub(crate) fn path(&self) -> Option<&Path> {
        match &self.backing {
            StoreBacking::Memory(_) => None,
            StoreBacking::File { path, .. } => Some(path.as_path()),
        }
    }

    pub(crate) fn canonical_format(&self) -> QuantFormat {
        self.canonical_format
    }

    pub(crate) fn layer_formats(&self) -> &[LayerFormats] {
        &self.layer_formats
    }

    pub(crate) fn formats(&self) -> &[MatrixFormat] {
        &self.observed_formats
    }

    pub(crate) fn is_file_backed(&self) -> bool {
        matches!(self.backing, StoreBacking::File { .. })
    }

    /// Current total backing bytes (including pack header for file backing).
    pub(crate) fn len_bytes(&self) -> u64 {
        self.cursor
    }

    fn aligned_file_offset(&self, offset: u64) -> u64 {
        let remainder = offset % PAGE_BYTES;
        if remainder == 0 {
            offset
        } else {
            offset + (PAGE_BYTES - remainder)
        }
    }

    fn append_segment(&mut self, bytes: &[u8], align_page: bool) -> Result<Segment, ModelError> {
        let len = bytes.len() as u64;
        if align_page && self.is_file_backed() {
            let aligned = self.aligned_file_offset(self.cursor);
            if aligned > self.cursor {
                let pad_len = usize::try_from(aligned - self.cursor).map_err(|_| {
                    ModelError::Weights("expert pack padding exceeds usize".to_string())
                })?;
                let zeros = vec![0_u8; pad_len];
                if let StoreBacking::File { file, path, .. } = &mut self.backing {
                    let handle = file.as_mut().ok_or_else(|| {
                        ModelError::Weights(format!(
                            "expert pack '{}' is not open for writing",
                            path.display()
                        ))
                    })?;
                    handle
                        .seek(SeekFrom::Start(self.cursor))
                        .and_then(|_| handle.write_all(&zeros))
                        .map_err(|error| {
                            ModelError::Weights(format!(
                                "failed to pad expert pack '{}': {error}",
                                path.display()
                            ))
                        })?;
                }
                self.cursor = aligned;
            }
        }
        let offset = self.cursor;
        match &mut self.backing {
            StoreBacking::Memory(buffer) => {
                buffer.extend_from_slice(bytes);
            }
            StoreBacking::File { file, path, .. } => {
                let handle = file.as_mut().ok_or_else(|| {
                    ModelError::Weights(format!(
                        "expert pack '{}' is not open for writing",
                        path.display()
                    ))
                })?;
                handle
                    .seek(SeekFrom::Start(offset))
                    .and_then(|_| handle.write_all(bytes))
                    .map_err(|error| {
                        ModelError::Weights(format!(
                            "failed to write expert pack '{}': {error}",
                            path.display()
                        ))
                    })?;
            }
        }
        self.cursor = self
            .cursor
            .checked_add(len)
            .ok_or_else(|| ModelError::Weights("expert store offset overflows u64".to_string()))?;
        Ok(Segment { offset, len })
    }

    fn read_segment_into(
        &self,
        segment: &Segment,
        label: &str,
        out: &mut Vec<u8>,
    ) -> Result<(), ModelError> {
        let len = usize::try_from(segment.len).map_err(|_| {
            ModelError::Weights(format!(
                "expert store segment length {} for {label} exceeds usize",
                segment.len
            ))
        })?;
        let end = segment.end().ok_or_else(|| {
            ModelError::Weights(format!("expert store segment for {label} overflows"))
        })?;
        if end > self.cursor {
            return Err(ModelError::Weights(format!(
                "expert store segment {}..{} for {label} exceeds backing length {}",
                segment.offset, end, self.cursor
            )));
        }
        if out.len() < len {
            out.try_reserve_exact(len - out.len())
                .map_err(|_| ModelError::Backend(format!("failed to allocate {label} bytes")))?;
            out.resize(len, 0);
        } else {
            out.truncate(len);
        }
        if len == 0 {
            return Ok(());
        }
        match &self.backing {
            StoreBacking::Memory(buffer) => {
                let start = usize::try_from(segment.offset).map_err(|_| {
                    ModelError::Weights(format!("expert store offset for {label} exceeds usize"))
                })?;
                let slice_end = start.checked_add(len).ok_or_else(|| {
                    ModelError::Weights(format!("expert store range for {label} overflows"))
                })?;
                let slice = buffer.get(start..slice_end).ok_or_else(|| {
                    ModelError::Weights(format!(
                        "expert store range {}..{} for {label} is out of bounds",
                        start, slice_end
                    ))
                })?;
                out.copy_from_slice(slice);
            }
            StoreBacking::File { file, path, .. } => {
                let handle = file.as_ref().ok_or_else(|| {
                    ModelError::Weights(format!(
                        "expert pack '{}' is not open for reading",
                        path.display()
                    ))
                })?;
                super::super::ple_table::read_exact_at(handle, out, segment.offset).map_err(
                    |error| {
                        ModelError::Weights(format!(
                            "failed to read {label} from expert pack '{}': {error}",
                            path.display()
                        ))
                    },
                )?;
            }
        }
        Ok(())
    }

    /// Appends one quantized matrix and returns its location. Data and scales
    /// are validated against the format byte lengths; native formats store raw
    /// blocks and no scales.
    pub(crate) fn append_matrix(
        &mut self,
        format: MatrixFormat,
        rows: u64,
        cols: u64,
        data: &[u8],
        scales: &[u8],
    ) -> Result<MatrixLocation, ModelError> {
        if self.reused {
            return Err(ModelError::Weights(
                "reused expert pack store must not be appended to".to_string(),
            ));
        }
        if let MatrixFormat::Canonical(matrix_format) = format
            && matrix_format != self.canonical_format
        {
            return Err(ModelError::Weights(format!(
                "expert store canonical format mismatch: store is {:?}, matrix is {:?}",
                self.canonical_format, matrix_format
            )));
        }
        let (expected_data, expected_scales) = format.byte_lengths(rows, cols)?;
        if data.len() as u64 != expected_data {
            return Err(ModelError::Weights(format!(
                "expert matrix [{rows}, {cols}] data has {} bytes, expected {expected_data}",
                data.len()
            )));
        }
        if scales.len() as u64 != expected_scales {
            return Err(ModelError::Weights(format!(
                "expert matrix [{rows}, {cols}] scales have {} bytes, expected {expected_scales}",
                scales.len()
            )));
        }
        let rows_u32 = u32::try_from(rows)
            .map_err(|_| ModelError::Weights(format!("expert matrix rows {rows} exceed u32")))?;
        let cols_u32 = u32::try_from(cols)
            .map_err(|_| ModelError::Weights(format!("expert matrix cols {cols} exceed u32")))?;
        let data_segment = self.append_segment(data, true)?;
        let scales_segment = if scales.is_empty() {
            Segment {
                offset: data_segment.offset + data_segment.len,
                len: 0,
            }
        } else {
            self.append_segment(scales, true)?
        };
        if !self.observed_formats.contains(&format) {
            self.observed_formats.push(format);
        }
        Ok(MatrixLocation {
            format,
            rows: rows_u32,
            cols: cols_u32,
            data: data_segment,
            scales: scales_segment,
        })
    }

    /// Fetches all stored bytes for one routed expert, reusing any spare
    /// capacity in `out`'s vectors across calls.
    pub(crate) fn fetch_expert_into(
        &self,
        expert: &OffloadedExpert,
        out: &mut OwnedExpertMatrices,
    ) -> Result<(), ModelError> {
        self.read_segment_into(&expert.gate_up.data, "gate_up data", &mut out.gate_up_data)?;
        self.read_segment_into(
            &expert.gate_up.scales,
            "gate_up scales",
            &mut out.gate_up_scales,
        )?;
        self.read_segment_into(&expert.down.data, "down data", &mut out.down_data)?;
        self.read_segment_into(&expert.down.scales, "down scales", &mut out.down_scales)?;
        Ok(())
    }

    /// Fetches all stored bytes for one routed expert.
    pub(crate) fn fetch_expert(
        &self,
        expert: &OffloadedExpert,
    ) -> Result<OwnedExpertMatrices, ModelError> {
        let mut out = OwnedExpertMatrices::default();
        self.fetch_expert_into(expert, &mut out)?;
        Ok(out)
    }
}

fn collect_formats(layer_formats: &[LayerFormats]) -> Vec<MatrixFormat> {
    let mut formats = Vec::new();
    for layer in layer_formats {
        for format in [layer.gate_up, layer.down] {
            if !formats.contains(&format) {
                formats.push(format);
            }
        }
    }
    formats
}

/// Quantizes f32 values into canonical bytes for `format`.
pub(crate) fn quantize_for_format(
    values: &[f32],
    rows: u64,
    cols: u64,
    format: QuantFormat,
    label: &str,
) -> Result<(Vec<u8>, Vec<u8>), ModelError> {
    match format {
        QuantFormat::W4Group32 => {
            if !cols.is_multiple_of(W4_GROUP_SIZE) {
                return Err(ModelError::Unsupported(format!(
                    "weight '{label}' columns {cols} are not divisible by {W4_GROUP_SIZE} for INT4 quantization"
                )));
            }
            quantize_w4_group32(values, rows, cols, label).map_err(weight_error)
        }
        QuantFormat::W8PerChannel => {
            quantize_w8_per_channel(values, rows, cols, label).map_err(weight_error)
        }
    }
}
