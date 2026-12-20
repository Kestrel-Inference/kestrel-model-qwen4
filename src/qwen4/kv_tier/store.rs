// SPDX-License-Identifier: Apache-2.0

//! Host-side 4KiB paged KV store for Qwen4 full-attention layers.
//!
//! Each full-attention layer slot owns two K/V matrices per physical KV block
//! of shape `[block_size, row_elements]` stored in the configured quantization
//! layout (see [`Qwen4KvQuant`]). All matrices are concatenated in one fixed
//! byte stream with deterministic page addressing:
//!
//! `matrix_index = ((layer_slot * num_kv_blocks + block_id) * 2 + is_v)`
//! `byte_offset  = matrix_index * matrix_bytes + block_offset * storage_row_bytes`
//! `page_id      = byte_offset / 4096`
//!
//! Rows may span page boundaries and share pages with neighboring rows or
//! matrices. Backing is either a sparse in-memory page map (pages allocate only
//! on write) or a `kestrel_storage::PageFile` + `PageCache` pair with a bounded
//! RAM page cache.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use kestrel_storage::{PAGE_SIZE, PageId};

use super::KvTierStats;
use super::file_backing::FileBacking;
use super::layout::TierLayout;
use super::memory_cache::MemoryPageCache;
use super::quant::Qwen4KvQuant;
use crate::ModelError;

const PAGE_SIZE_U64: u64 = PAGE_SIZE as u64;

#[cfg(test)]
pub(super) type KvRowPair = (Vec<u8>, Vec<u8>);

struct RowSegment {
    page_id: u64,
    in_page: usize,
    chunk_len: usize,
    is_v: bool,
    row_index: usize,
    row_offset: usize,
}

#[derive(Clone, Copy)]
struct WriteChunk {
    page_id: u64,
    in_page: usize,
    chunk_len: usize,
}

#[derive(Default)]
struct StoreScratch {
    touched_map: HashMap<u64, usize>,
    touched_pages: Vec<[u8; PAGE_SIZE]>,
    touched_ids: Vec<PageId>,
    write_chunks: Vec<WriteChunk>,
    write_full: Vec<bool>,
    encode_buf: Vec<u8>,
    segments: Vec<RowSegment>,
    page_ids: Vec<PageId>,
    prefetch_page_ids: Vec<PageId>,
    loaded_pages: Vec<Arc<[u8; PAGE_SIZE]>>,
    k_storage: Vec<u8>,
    v_storage: Vec<u8>,
    decode_values: Vec<f32>,
}

pub(super) struct KvTierStore {
    layout: TierLayout,
    backing: Backing,
    stats: KvTierStats,
    scratch: StoreScratch,
}

impl KvTierStore {
    pub(super) fn new(
        layout: TierLayout,
        ram_cache_bytes: u64,
        store_dir: Option<&Path>,
    ) -> Result<Self, ModelError> {
        let capacity_bytes = cache_capacity_bytes(ram_cache_bytes)?;
        let backing = match store_dir {
            Some(dir) => {
                if dir.as_os_str().is_empty() {
                    return Err(ModelError::Config(
                        "KV tier store_dir must not be empty".to_string(),
                    ));
                }
                std::fs::create_dir_all(dir).map_err(|error| {
                    ModelError::Config(format!(
                        "failed to create KV tier store directory '{}': {error}",
                        dir.display()
                    ))
                })?;
                Backing::File(Box::new(FileBacking::create(
                    dir,
                    layout.total_pages,
                    capacity_bytes,
                )?))
            }
            None => Backing::Memory(MemoryPageCache::new(layout.total_pages, capacity_bytes)?),
        };
        let stats = KvTierStats {
            quant: layout.quant,
            ..Default::default()
        };
        Ok(Self {
            layout,
            backing,
            stats,
            scratch: StoreScratch::default(),
        })
    }

    pub(super) fn layout(&self) -> &TierLayout {
        &self.layout
    }

    pub(super) fn stats(&self) -> KvTierStats {
        self.stats
    }

    /// Abandons pending file prefetches so a later backing write cannot ingest
    /// stale prefetched bytes.
    pub(super) fn discard_prefetches(&mut self) {
        self.backing.discard_prefetches();
    }

    /// Schedules background page prefetches for selected row keys.
    ///
    /// File backing reads non-resident pages asynchronously and consumes them
    /// before the matching read; memory backing remains synchronous and returns
    /// without planning or validation work.
    pub(super) fn prefetch_rows(
        &mut self,
        layer_slot: usize,
        keys: &[(usize, usize)],
    ) -> Result<(), ModelError> {
        if !self.backing.supports_prefetch() {
            return Ok(());
        }
        let Self {
            layout,
            backing,
            stats,
            scratch,
        } = self;
        layout.check_layer_slot(layer_slot)?;
        if keys.is_empty() {
            return Ok(());
        }
        let StoreScratch {
            segments,
            prefetch_page_ids,
            ..
        } = scratch;
        build_segments_into(layout, layer_slot, keys, segments)?;
        collect_segment_page_ids(segments, prefetch_page_ids)?;
        backing.prefetch_pages(layout, prefetch_page_ids, stats)
    }

    /// Writes K/V rows grouped by touched 4KiB page: page ids are planned once,
    /// partially covered pages are loaded in a single batched backing read,
    /// rows are staged, and all dirty pages are written back in one coalesced
    /// backing batch in ascending page order. Pages whose full 4KiB range is
    /// overwritten by this call skip the read-modify-write load.
    ///
    /// Incoming rows are compute-dtype bytes (`compute_row_bytes` per row);
    /// quantized modes encode each row into its storage layout before staging.
    pub(super) fn write_rows(
        &mut self,
        layer_slot: usize,
        entries: &[(usize, usize, &[u8], &[u8])],
        dtype: u32,
    ) -> Result<(), ModelError> {
        if entries.is_empty() {
            return Ok(());
        }
        let Self {
            layout,
            backing,
            stats,
            scratch,
        } = self;
        layout.check_layer_slot(layer_slot)?;
        let compute_row_bytes = layout.compute_row_bytes;
        let storage_row_bytes = layout.storage_row_bytes;
        for &(block_id, block_offset, k_row, v_row) in entries {
            layout.check_block_row(block_id, block_offset)?;
            if k_row.len() != compute_row_bytes || v_row.len() != compute_row_bytes {
                return Err(ModelError::Backend(format!(
                    "KV tier row length mismatch: got {} / {} bytes, expected compute row {compute_row_bytes} bytes",
                    k_row.len(),
                    v_row.len()
                )));
            }
        }
        let quant = layout.quant;
        let row_elements = layout.row_elements;
        quant.validate_compute_row(dtype, row_elements, compute_row_bytes)?;
        let StoreScratch {
            touched_map,
            touched_pages,
            touched_ids,
            write_chunks,
            write_full,
            encode_buf,
            page_ids,
            loaded_pages,
            ..
        } = scratch;
        write_chunks.clear();
        for &(block_id, block_offset, _, _) in entries {
            for is_v in [false, true] {
                let start = layout.row_byte_offset(layer_slot, block_id, block_offset, is_v)?;
                let mut row_offset = 0usize;
                let mut global_offset = start;
                while row_offset < storage_row_bytes {
                    let page_id = layout.page_for_offset(global_offset)?;
                    let in_page = usize::try_from(global_offset % PAGE_SIZE_U64).map_err(|_| {
                        ModelError::Backend("KV tier page offset exceeds usize".to_string())
                    })?;
                    let chunk_len = (PAGE_SIZE - in_page).min(storage_row_bytes - row_offset);
                    write_chunks.push(WriteChunk {
                        page_id,
                        in_page,
                        chunk_len,
                    });
                    row_offset += chunk_len;
                    global_offset = global_offset
                        .checked_add(to_u64(chunk_len, "chunk")?)
                        .ok_or_else(|| {
                            ModelError::Backend("KV tier row offset overflows u64".to_string())
                        })?;
                }
            }
        }
        write_chunks.sort_unstable_by_key(|chunk| (chunk.page_id, chunk.in_page));
        touched_ids.clear();
        write_full.clear();
        touched_map.clear();
        let mut scan = 0usize;
        while scan < write_chunks.len() {
            let page_id = write_chunks[scan].page_id;
            let mut next = scan + 1;
            while next < write_chunks.len() && write_chunks[next].page_id == page_id {
                next += 1;
            }
            let mut covered_end = 0usize;
            let mut full = true;
            for chunk in &write_chunks[scan..next] {
                if chunk.in_page > covered_end {
                    full = false;
                    break;
                }
                let end = chunk.in_page + chunk.chunk_len;
                if end > covered_end {
                    covered_end = end;
                }
            }
            if covered_end != PAGE_SIZE {
                full = false;
            }
            touched_ids.push(PageId(page_id));
            write_full.push(full);
            scan = next;
        }
        touched_pages.clear();
        if touched_pages.capacity() < touched_ids.len() {
            touched_pages
                .try_reserve_exact(touched_ids.len())
                .map_err(|_| {
                    ModelError::Backend("failed to allocate KV tier page buffers".to_string())
                })?;
        }
        touched_map.try_reserve(touched_ids.len()).map_err(|_| {
            ModelError::Backend("failed to allocate KV tier page index".to_string())
        })?;
        page_ids.clear();
        for (index, &page_id) in touched_ids.iter().enumerate() {
            if !write_full[index] {
                page_ids.push(page_id);
            }
        }
        backing.discard_prefetches();
        backing.load_pages(layout, page_ids, stats, loaded_pages)?;
        let mut loaded_index = 0usize;
        for (index, &page_id) in touched_ids.iter().enumerate() {
            let mut bytes = [0u8; PAGE_SIZE];
            if !write_full[index] {
                let page = loaded_pages.get(loaded_index).ok_or_else(|| {
                    ModelError::Backend("KV tier loaded page group is missing".to_string())
                })?;
                bytes.copy_from_slice(page.as_ref());
                loaded_index += 1;
            }
            touched_pages.push(bytes);
            touched_map.insert(page_id.0, index);
        }
        if quant == Qwen4KvQuant::None {
            if storage_row_bytes != compute_row_bytes {
                return Err(ModelError::Backend(format!(
                    "KV tier none-mode storage row {storage_row_bytes} differs from compute row {compute_row_bytes}"
                )));
            }
            for &(block_id, block_offset, k_row, v_row) in entries {
                stage_row_into(
                    layout,
                    touched_map,
                    touched_pages,
                    layer_slot,
                    block_id,
                    block_offset,
                    false,
                    k_row,
                    storage_row_bytes,
                )?;
                stage_row_into(
                    layout,
                    touched_map,
                    touched_pages,
                    layer_slot,
                    block_id,
                    block_offset,
                    true,
                    v_row,
                    storage_row_bytes,
                )?;
            }
        } else {
            for &(block_id, block_offset, k_row, v_row) in entries {
                quant.encode_row(k_row, dtype, row_elements, encode_buf)?;
                stage_row_into(
                    layout,
                    touched_map,
                    touched_pages,
                    layer_slot,
                    block_id,
                    block_offset,
                    false,
                    encode_buf.as_slice(),
                    storage_row_bytes,
                )?;
                quant.encode_row(v_row, dtype, row_elements, encode_buf)?;
                stage_row_into(
                    layout,
                    touched_map,
                    touched_pages,
                    layer_slot,
                    block_id,
                    block_offset,
                    true,
                    encode_buf.as_slice(),
                    storage_row_bytes,
                )?;
            }
        }
        backing.put_pages(layout, touched_ids, touched_pages, stats)
    }

    /// Reads selected rows into compute-dtype output buffers.
    ///
    /// Segments are grouped by 4KiB page so each touched page is loaded once
    /// per call; all distinct pages are fetched in one batched backing read,
    /// then every requested row is copied/decoded from them.
    pub(super) fn read_rows_into(
        &mut self,
        layer_slot: usize,
        keys: &[(usize, usize)],
        k_out: &mut [u8],
        v_out: &mut [u8],
        dtype: u32,
    ) -> Result<(), ModelError> {
        let Self {
            layout,
            backing,
            stats,
            scratch,
        } = self;
        layout.check_layer_slot(layer_slot)?;
        let compute_row_bytes = layout.compute_row_bytes;
        let expected = keys
            .len()
            .checked_mul(compute_row_bytes)
            .ok_or_else(|| ModelError::Backend("KV tier row output size overflows".to_string()))?;
        if k_out.len() != expected || v_out.len() != expected {
            return Err(ModelError::Backend(format!(
                "KV tier output lengths {} / {} do not match {} rows * {compute_row_bytes} bytes = {expected}",
                k_out.len(),
                v_out.len(),
                keys.len()
            )));
        }
        if keys.is_empty() {
            return Ok(());
        }
        let quant = layout.quant;
        let row_elements = layout.row_elements;
        quant.validate_compute_row(dtype, row_elements, compute_row_bytes)?;
        let StoreScratch {
            segments,
            page_ids,
            loaded_pages,
            k_storage,
            v_storage,
            decode_values,
            ..
        } = scratch;
        build_segments_into(layout, layer_slot, keys, segments)?;
        if quant == Qwen4KvQuant::None {
            if layout.storage_row_bytes != compute_row_bytes {
                return Err(ModelError::Backend(format!(
                    "KV tier none-mode storage row {} differs from compute row {compute_row_bytes}",
                    layout.storage_row_bytes
                )));
            }
            load_segments(
                backing,
                layout,
                stats,
                page_ids,
                loaded_pages,
                segments,
                k_out,
                v_out,
                compute_row_bytes,
            )?;
            return Ok(());
        }
        let storage_row_bytes = layout.storage_row_bytes;
        let storage_len = keys.len().checked_mul(storage_row_bytes).ok_or_else(|| {
            ModelError::Backend("KV tier staged storage size overflows".to_string())
        })?;
        if k_storage.capacity() < storage_len {
            k_storage
                .try_reserve_exact(storage_len - k_storage.len())
                .map_err(|_| {
                    ModelError::Backend("failed to allocate KV tier K storage rows".to_string())
                })?;
        }
        if k_storage.len() < storage_len {
            k_storage.resize(storage_len, 0);
        }
        if v_storage.capacity() < storage_len {
            v_storage
                .try_reserve_exact(storage_len - v_storage.len())
                .map_err(|_| {
                    ModelError::Backend("failed to allocate KV tier V storage rows".to_string())
                })?;
        }
        if v_storage.len() < storage_len {
            v_storage.resize(storage_len, 0);
        }
        load_segments(
            backing,
            layout,
            stats,
            page_ids,
            loaded_pages,
            segments,
            &mut k_storage[..storage_len],
            &mut v_storage[..storage_len],
            storage_row_bytes,
        )?;
        for index in 0..keys.len() {
            let storage_start = index * storage_row_bytes;
            let storage_end = storage_start + storage_row_bytes;
            let out_start = index * compute_row_bytes;
            let out_end = out_start + compute_row_bytes;
            quant.decode_row_scratch(
                &k_storage[storage_start..storage_end],
                dtype,
                row_elements,
                &mut k_out[out_start..out_end],
                decode_values,
            )?;
            quant.decode_row_scratch(
                &v_storage[storage_start..storage_end],
                dtype,
                row_elements,
                &mut v_out[out_start..out_end],
                decode_values,
            )?;
        }
        Ok(())
    }

    /// Owned-row convenience wrapper around [`Self::read_rows_into`].
    #[cfg(test)]
    pub(super) fn read_rows(
        &mut self,
        layer_slot: usize,
        keys: &[(usize, usize)],
        dtype: u32,
    ) -> Result<Vec<KvRowPair>, ModelError> {
        self.layout.check_layer_slot(layer_slot)?;
        let compute_row_bytes = self.layout.compute_row_bytes;
        let mut rows = Vec::new();
        rows.try_reserve_exact(keys.len()).map_err(|_| {
            ModelError::Backend("failed to allocate KV tier row result".to_string())
        })?;
        if keys.is_empty() {
            return Ok(rows);
        }
        let total = keys
            .len()
            .checked_mul(compute_row_bytes)
            .ok_or_else(|| ModelError::Backend("KV tier row output size overflows".to_string()))?;
        let mut k_all = vec![0u8; total];
        let mut v_all = vec![0u8; total];
        self.read_rows_into(layer_slot, keys, &mut k_all, &mut v_all, dtype)?;
        for index in 0..keys.len() {
            let start = index * compute_row_bytes;
            let end = start + compute_row_bytes;
            rows.push((k_all[start..end].to_vec(), v_all[start..end].to_vec()));
        }
        Ok(rows)
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
fn stage_row_into(
    layout: &TierLayout,
    touched_map: &HashMap<u64, usize>,
    touched_pages: &mut [[u8; PAGE_SIZE]],
    layer_slot: usize,
    block_id: usize,
    block_offset: usize,
    is_v: bool,
    row: &[u8],
    storage_row_bytes: usize,
) -> Result<(), ModelError> {
    if row.len() != storage_row_bytes {
        return Err(ModelError::Backend(format!(
            "KV tier storage row length {} does not match storage row bytes {storage_row_bytes}",
            row.len()
        )));
    }
    let row_start = layout.row_byte_offset(layer_slot, block_id, block_offset, is_v)?;
    let mut consumed = 0usize;
    let mut global_offset = row_start;
    while consumed < storage_row_bytes {
        let page_id = layout.page_for_offset(global_offset)?;
        let in_page = usize::try_from(global_offset % PAGE_SIZE_U64)
            .map_err(|_| ModelError::Backend("KV tier page offset exceeds usize".to_string()))?;
        let chunk = (PAGE_SIZE - in_page).min(storage_row_bytes - consumed);
        let page_index = *touched_map.get(&page_id).ok_or_else(|| {
            ModelError::Backend("KV tier write page plan is missing a touched page".to_string())
        })?;
        let page = touched_pages
            .get_mut(page_index)
            .ok_or_else(|| ModelError::Backend("KV tier page buffer is missing".to_string()))?;
        page[in_page..in_page + chunk].copy_from_slice(&row[consumed..consumed + chunk]);
        consumed += chunk;
        global_offset = global_offset
            .checked_add(to_u64(chunk, "chunk")?)
            .ok_or_else(|| ModelError::Backend("KV tier row offset overflows u64".to_string()))?;
    }
    Ok(())
}

fn build_segments_into(
    layout: &TierLayout,
    layer_slot: usize,
    keys: &[(usize, usize)],
    segments: &mut Vec<RowSegment>,
) -> Result<(), ModelError> {
    segments.clear();
    let storage_row_bytes = layout.storage_row_bytes;
    let initial = keys.len().saturating_mul(2);
    if segments.capacity() < initial {
        segments.try_reserve_exact(initial).map_err(|_| {
            ModelError::Backend("failed to allocate KV tier page segments".to_string())
        })?;
    }
    for (row_index, &(block_id, block_offset)) in keys.iter().enumerate() {
        for is_v in [false, true] {
            let start = layout.row_byte_offset(layer_slot, block_id, block_offset, is_v)?;
            let mut row_offset = 0usize;
            let mut global_offset = start;
            while row_offset < storage_row_bytes {
                let page_id = layout.page_for_offset(global_offset)?;
                let in_page = usize::try_from(global_offset % PAGE_SIZE_U64).map_err(|_| {
                    ModelError::Backend("KV tier page offset exceeds usize".to_string())
                })?;
                let chunk = (PAGE_SIZE - in_page).min(storage_row_bytes - row_offset);
                segments.push(RowSegment {
                    page_id,
                    in_page,
                    chunk_len: chunk,
                    is_v,
                    row_index,
                    row_offset,
                });
                row_offset += chunk;
                global_offset = global_offset
                    .checked_add(to_u64(chunk, "chunk")?)
                    .ok_or_else(|| {
                        ModelError::Backend("KV tier row offset overflows u64".to_string())
                    })?;
            }
        }
    }
    // Deterministic ascending page order; each page group loads once and rows
    // within a shared page write disjoint destinations.
    segments.sort_unstable_by_key(|segment| segment.page_id);
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
fn load_segments(
    backing: &mut Backing,
    layout: &TierLayout,
    stats: &mut KvTierStats,
    page_ids: &mut Vec<PageId>,
    loaded_pages: &mut Vec<Arc<[u8; PAGE_SIZE]>>,
    segments: &[RowSegment],
    k_dst: &mut [u8],
    v_dst: &mut [u8],
    dst_row_bytes: usize,
) -> Result<(), ModelError> {
    page_ids.clear();
    let mut last: Option<u64> = None;
    for segment in segments {
        if last != Some(segment.page_id) {
            page_ids.push(PageId(segment.page_id));
            last = Some(segment.page_id);
        }
    }
    backing.load_pages(layout, page_ids, stats, loaded_pages)?;
    let mut index = 0usize;
    let mut group = 0usize;
    while index < segments.len() {
        let page_id = segments[index].page_id;
        let page = loaded_pages.get(group).ok_or_else(|| {
            ModelError::Backend("KV tier loaded page group is missing".to_string())
        })?;
        let mut next = index;
        while next < segments.len() && segments[next].page_id == page_id {
            let segment = &segments[next];
            let row_start = segment
                .row_index
                .checked_mul(dst_row_bytes)
                .ok_or_else(|| {
                    ModelError::Backend("KV tier row output offset overflows".to_string())
                })?;
            let row_end = row_start.checked_add(dst_row_bytes).ok_or_else(|| {
                ModelError::Backend("KV tier row output range overflows".to_string())
            })?;
            let row = if segment.is_v {
                v_dst.get_mut(row_start..row_end)
            } else {
                k_dst.get_mut(row_start..row_end)
            }
            .ok_or_else(|| {
                ModelError::Backend("KV tier row output slice is out of range".to_string())
            })?;
            let dst_end = segment
                .row_offset
                .checked_add(segment.chunk_len)
                .ok_or_else(|| {
                    ModelError::Backend("KV tier segment destination overflows".to_string())
                })?;
            let src_end = segment
                .in_page
                .checked_add(segment.chunk_len)
                .ok_or_else(|| {
                    ModelError::Backend("KV tier segment source overflows".to_string())
                })?;
            let src = page.get(segment.in_page..src_end).ok_or_else(|| {
                ModelError::Backend("KV tier page slice is out of range".to_string())
            })?;
            let dst = row.get_mut(segment.row_offset..dst_end).ok_or_else(|| {
                ModelError::Backend("KV tier destination slice is out of range".to_string())
            })?;
            dst.copy_from_slice(src);
            next += 1;
        }
        index = next;
        group += 1;
    }
    Ok(())
}

fn collect_segment_page_ids(
    segments: &[RowSegment],
    page_ids: &mut Vec<PageId>,
) -> Result<(), ModelError> {
    page_ids.clear();
    if page_ids.capacity() < segments.len() {
        page_ids.try_reserve_exact(segments.len()).map_err(|_| {
            ModelError::Backend("failed to allocate KV tier prefetch page list".to_string())
        })?;
    }
    for segment in segments {
        let page = PageId(segment.page_id);
        if page_ids.last() != Some(&page) {
            page_ids.push(page);
        }
    }
    Ok(())
}

enum Backing {
    File(Box<FileBacking>),
    Memory(MemoryPageCache),
}

impl Backing {
    fn supports_prefetch(&self) -> bool {
        matches!(self, Self::File(_))
    }

    fn prefetch_pages(
        &mut self,
        layout: &TierLayout,
        page_ids: &[PageId],
        stats: &mut KvTierStats,
    ) -> Result<(), ModelError> {
        for &page_id in page_ids {
            layout.validate_page(page_id.0)?;
        }
        match self {
            Self::File(file) => file.prefetch_pages(page_ids, stats),
            Self::Memory(_) => Ok(()),
        }
    }

    fn discard_prefetches(&mut self) {
        if let Self::File(file) = self {
            file.discard_prefetches();
        }
    }

    fn load_pages(
        &mut self,
        layout: &TierLayout,
        page_ids: &[PageId],
        stats: &mut KvTierStats,
        out: &mut Vec<Arc<[u8; PAGE_SIZE]>>,
    ) -> Result<(), ModelError> {
        for &page_id in page_ids {
            layout.validate_page(page_id.0)?;
        }
        match self {
            Self::File(file) => file.load_pages(page_ids, stats, out),
            Self::Memory(memory) => {
                out.clear();
                for &page_id in page_ids {
                    let page = memory.load_page(page_id.0, stats)?;
                    out.push(page);
                }
                Ok(())
            }
        }
    }

    fn put_pages(
        &mut self,
        layout: &TierLayout,
        page_ids: &[PageId],
        pages: &[[u8; PAGE_SIZE]],
        stats: &mut KvTierStats,
    ) -> Result<(), ModelError> {
        for &page_id in page_ids {
            layout.validate_page(page_id.0)?;
        }
        match self {
            Self::File(file) => file.put_pages(page_ids, pages, stats),
            Self::Memory(memory) => memory.put_pages(page_ids, pages, stats),
        }
    }
}

fn cache_capacity_bytes(ram_cache_bytes: u64) -> Result<usize, ModelError> {
    let pages = ram_cache_bytes.max(1).div_ceil(PAGE_SIZE_U64);
    let bytes = pages.checked_mul(PAGE_SIZE_U64).ok_or_else(|| {
        ModelError::Config("KV tier RAM cache capacity overflows u64".to_string())
    })?;
    usize::try_from(bytes).map_err(|_| {
        ModelError::Config("KV tier RAM cache capacity exceeds addressable usize".to_string())
    })
}

pub(super) fn to_u64(value: usize, what: &str) -> Result<u64, ModelError> {
    u64::try_from(value).map_err(|_| ModelError::Config(format!("KV tier {what} exceeds u64")))
}

pub(super) fn storage_error(error: kestrel_storage::StorageError) -> ModelError {
    ModelError::Backend(format!("KV tier storage error: {error}"))
}
