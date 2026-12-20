// SPDX-License-Identifier: Apache-2.0

//! File-backed 4KiB KV page cache with a bounded background prefetch worker.
//!
//! Prefetch requests schedule reads for non-resident pages on an
//! `AsyncPageIoEngine`; completed pages are ingested into the LRU cache just
//! before the synchronous load path consumes them, so the load becomes a cache
//! hit. Pages already resident or already scheduled are never prefetched twice.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use kestrel_storage::{
    AsyncPageIoEngine, PAGE_SIZE, PageCache, PageFile, PageId, PageIoCompletion, PageIoHandle,
    StorageError,
};

use super::KvTierStats;
use super::STORE_FILE_NAME;
use super::store::{storage_error, to_u64};
use crate::ModelError;

const ASYNC_PAGE_IO_QUEUE_CAPACITY: usize = 4;

struct PendingPrefetch {
    handle: PageIoHandle,
    pages: Vec<PageId>,
}

pub(super) struct FileBacking {
    cache: PageCache,
    io: AsyncPageIoEngine,
    pending: Vec<PendingPrefetch>,
    scheduled: HashSet<PageId>,
}

impl FileBacking {
    pub(super) fn create(
        dir: &Path,
        total_pages: u64,
        capacity_bytes: usize,
    ) -> Result<Self, ModelError> {
        let path = dir.join(STORE_FILE_NAME);
        let file = PageFile::create(&path, total_pages).map_err(storage_error)?;
        let cache = PageCache::new(file, capacity_bytes).map_err(storage_error)?;
        let io = AsyncPageIoEngine::new(cache.shared_file(), ASYNC_PAGE_IO_QUEUE_CAPACITY)
            .map_err(storage_error)?;
        Ok(Self {
            cache,
            io,
            pending: Vec::new(),
            scheduled: HashSet::new(),
        })
    }

    /// Schedules background reads for non-resident pages not already pending.
    ///
    /// At most `capacity_pages` distinct pages are prefetched per request so
    /// the prefetched pages stay resident until their matching load; the
    /// remaining planned pages are loaded synchronously as cache misses.
    /// Pending batches are bounded by the worker queue capacity; excess
    /// requests and a full bounded queue silently skip the prefetch so the next
    /// load falls back to synchronous reads. Every prefetched page is counted
    /// once in `page_reads` when scheduled; the worker drains accepted batches on
    /// shutdown, including prefetches that are later discarded or unused.
    pub(super) fn prefetch_pages(
        &mut self,
        page_ids: &[PageId],
        stats: &mut KvTierStats,
    ) -> Result<(), ModelError> {
        if page_ids.is_empty() {
            return Ok(());
        }
        if self.pending.len() >= ASYNC_PAGE_IO_QUEUE_CAPACITY {
            self.retire_completed_submissions();
            return Ok(());
        }
        let mut new_pages = Vec::with_capacity(page_ids.len());
        for &page in page_ids {
            if self.cache.is_resident(page) {
                continue;
            }
            if self.scheduled.insert(page) {
                new_pages.push(page);
            }
        }
        if new_pages.is_empty() {
            return Ok(());
        }
        new_pages.sort_unstable();
        let capacity_pages = self.cache.stats().capacity_pages;
        let request_len = new_pages.len().min(capacity_pages);
        if request_len == 0 {
            self.rollback_scheduled(&new_pages);
            return Ok(());
        }
        let scheduled_count = match to_u64(request_len, "prefetch page count") {
            Ok(count) => count,
            Err(error) => {
                self.rollback_scheduled(&new_pages);
                return Err(error);
            }
        };
        match self.io.prefetch(&new_pages[..request_len]) {
            Ok(handle) => {
                stats.page_reads = stats.page_reads.saturating_add(scheduled_count);
                self.pending.push(PendingPrefetch {
                    handle,
                    pages: new_pages,
                });
                self.retire_completed_submissions();
                Ok(())
            }
            Err(StorageError::QueueFull { .. }) => {
                self.rollback_scheduled(&new_pages);
                Ok(())
            }
            Err(error) => {
                self.rollback_scheduled(&new_pages);
                Err(storage_error(error))
            }
        }
    }

    pub(super) fn load_pages(
        &mut self,
        page_ids: &[PageId],
        stats: &mut KvTierStats,
        out: &mut Vec<Arc<[u8; PAGE_SIZE]>>,
    ) -> Result<(), ModelError> {
        let before = self.cache.stats();
        self.ingest_for(page_ids)?;
        self.retire_completed_submissions();
        self.cache
            .load_many_into(page_ids, out)
            .map_err(storage_error)?;
        self.retire_completed_submissions();
        let after = self.cache.stats();
        let misses = after.misses.saturating_sub(before.misses);
        stats.cache_hits = stats
            .cache_hits
            .saturating_add(after.hits.saturating_sub(before.hits));
        stats.cache_misses = stats.cache_misses.saturating_add(misses);
        stats.evictions = stats
            .evictions
            .saturating_add(after.evictions.saturating_sub(before.evictions));
        stats.page_reads = stats.page_reads.saturating_add(misses);
        Ok(())
    }

    pub(super) fn put_pages(
        &mut self,
        page_ids: &[PageId],
        pages: &[[u8; PAGE_SIZE]],
        stats: &mut KvTierStats,
    ) -> Result<(), ModelError> {
        let before = self.cache.stats();
        self.cache
            .put_many(page_ids, pages)
            .map_err(storage_error)?;
        let after = self.cache.stats();
        stats.page_writes = stats
            .page_writes
            .saturating_add(to_u64(page_ids.len(), "page count")?);
        stats.evictions = stats
            .evictions
            .saturating_add(after.evictions.saturating_sub(before.evictions));
        Ok(())
    }

    /// Abandons pending prefetches and waits for the worker to drain them so no
    /// stale snapshot can be ingested after a backing write.
    pub(super) fn discard_prefetches(&mut self) {
        self.pending.clear();
        self.scheduled.clear();
        let _ = self.io.wait_all();
    }

    fn ingest_for(&mut self, wanted: &[PageId]) -> Result<(), ModelError> {
        if wanted.is_empty() || self.pending.is_empty() {
            return Ok(());
        }
        let mut pairs: Vec<(PageId, Arc<[u8; PAGE_SIZE]>)> = Vec::new();
        let mut index = 0usize;
        while index < self.pending.len() {
            if !prefetch_overlaps(&self.pending[index].pages, wanted) {
                index += 1;
                continue;
            }
            let pending = self.pending.remove(index);
            for page in &pending.pages {
                self.scheduled.remove(page);
            }
            let pending_len = pending.pages.len();
            let completions = pending.handle.wait().map_err(storage_error)?;
            pairs.clear();
            if pairs.capacity() < pending_len {
                pairs.try_reserve_exact(pending_len).map_err(|_| {
                    ModelError::Backend(
                        "failed to allocate KV tier prefetched page batch".to_string(),
                    )
                })?;
            }
            for completion in completions {
                match completion {
                    PageIoCompletion::Read { page, data } => pairs.push((page, data)),
                    PageIoCompletion::Write { .. } => {
                        return Err(ModelError::Backend(
                            "KV tier prefetch completed with a non-read operation".to_string(),
                        ));
                    }
                }
            }
            self.cache
                .ingest_prefetched(&pairs)
                .map_err(storage_error)?;
        }
        Ok(())
    }

    fn retire_completed_submissions(&self) {
        let _ = self.io.poll_completed();
    }

    fn rollback_scheduled(&mut self, pages: &[PageId]) {
        for page in pages {
            self.scheduled.remove(page);
        }
    }
}

fn prefetch_overlaps(scheduled: &[PageId], wanted: &[PageId]) -> bool {
    wanted
        .iter()
        .any(|page| scheduled.binary_search(page).is_ok())
}
