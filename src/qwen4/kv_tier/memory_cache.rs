// SPDX-License-Identifier: Apache-2.0

//! Sparse in-memory 4KiB page backing with a bounded LRU cache.
//!
//! Unlike a dense `Vec` sized to `total_pages`, page storage is allocated only
//! when a page is written, so a multi-GiB logical KV address space with a tiny
//! RAM cache starts at zero pages. The LRU cache remains bounded by
//! `ram_cache_bytes`; evicted pages stay readable from the sparse backing.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use kestrel_storage::{PAGE_SIZE, PageId};

use super::KvTierStats;
use crate::ModelError;

const PAGE_SIZE_U64: u64 = PAGE_SIZE as u64;

struct MemPage {
    tick: u64,
    data: Arc<[u8; PAGE_SIZE]>,
}

pub(super) struct MemoryPageCache {
    backing: HashMap<u64, Arc<[u8; PAGE_SIZE]>>,
    entries: HashMap<u64, MemPage>,
    lru: BTreeMap<u64, u64>,
    next_tick: u64,
    capacity_pages: usize,
    page_count: u64,
}

impl MemoryPageCache {
    pub(super) fn new(page_count: u64, capacity_bytes: usize) -> Result<Self, ModelError> {
        page_count.checked_mul(PAGE_SIZE_U64).ok_or_else(|| {
            ModelError::Config("KV tier memory store size overflows u64".to_string())
        })?;
        let capacity_pages = capacity_bytes / PAGE_SIZE;
        if capacity_pages == 0 {
            return Err(ModelError::Config(
                "KV tier RAM cache capacity must be at least one page".to_string(),
            ));
        }
        Ok(Self {
            backing: HashMap::new(),
            entries: HashMap::new(),
            lru: BTreeMap::new(),
            next_tick: 0,
            capacity_pages,
            page_count,
        })
    }

    pub(super) fn load_page(
        &mut self,
        page_id: u64,
        stats: &mut KvTierStats,
    ) -> Result<Arc<[u8; PAGE_SIZE]>, ModelError> {
        self.check_page(page_id)?;
        if let Some(entry) = self.entries.get_mut(&page_id) {
            let old_tick = entry.tick;
            self.lru.remove(&old_tick);
            self.next_tick = self.next_tick.wrapping_add(1);
            let tick = self.next_tick;
            entry.tick = tick;
            let data = Arc::clone(&entry.data);
            self.lru.insert(tick, page_id);
            stats.cache_hits = stats.cache_hits.saturating_add(1);
            return Ok(data);
        }
        stats.cache_misses = stats.cache_misses.saturating_add(1);
        stats.page_reads = stats.page_reads.saturating_add(1);
        if self.entries.len() >= self.capacity_pages {
            self.evict_lru(stats)?;
        }
        let data = match self.backing.get(&page_id) {
            Some(page) => Arc::clone(page),
            None => Arc::new([0u8; PAGE_SIZE]),
        };
        self.next_tick = self.next_tick.wrapping_add(1);
        let tick = self.next_tick;
        self.entries.insert(
            page_id,
            MemPage {
                tick,
                data: Arc::clone(&data),
            },
        );
        self.lru.insert(tick, page_id);
        Ok(data)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn put_page(
        &mut self,
        page_id: u64,
        data: [u8; PAGE_SIZE],
        stats: &mut KvTierStats,
    ) -> Result<(), ModelError> {
        self.check_page(page_id)?;
        self.put_validated(page_id, data, stats)
    }

    /// Writes a batch of pages into sparse backing and the LRU cache.
    ///
    /// Every id is validated before any mutation; cache/eviction order and
    /// stats match repeated [`Self::put_page`] calls in input order.
    pub(super) fn put_pages(
        &mut self,
        page_ids: &[PageId],
        pages: &[[u8; PAGE_SIZE]],
        stats: &mut KvTierStats,
    ) -> Result<(), ModelError> {
        if page_ids.len() != pages.len() {
            return Err(ModelError::Backend(format!(
                "KV tier memory write batch has {} page ids for {} pages",
                page_ids.len(),
                pages.len()
            )));
        }
        for &page_id in page_ids {
            self.check_page(page_id.0)?;
        }
        if page_ids.is_empty() {
            return Ok(());
        }
        self.backing.try_reserve(page_ids.len()).map_err(|_| {
            ModelError::Backend("failed to reserve KV tier memory page backing".to_string())
        })?;
        let entries_room = page_ids
            .len()
            .min(self.capacity_pages.saturating_sub(self.entries.len()));
        if entries_room > 0 {
            self.entries.try_reserve(entries_room).map_err(|_| {
                ModelError::Backend("failed to reserve KV tier memory page cache".to_string())
            })?;
        }
        for (&page_id, page) in page_ids.iter().zip(pages) {
            self.put_validated(page_id.0, *page, stats)?;
        }
        Ok(())
    }

    fn put_validated(
        &mut self,
        page_id: u64,
        data: [u8; PAGE_SIZE],
        stats: &mut KvTierStats,
    ) -> Result<(), ModelError> {
        let stored: Arc<[u8; PAGE_SIZE]> = Arc::new(data);
        self.backing.insert(page_id, Arc::clone(&stored));
        stats.page_writes = stats.page_writes.saturating_add(1);
        if let Some(entry) = self.entries.get_mut(&page_id) {
            let old_tick = entry.tick;
            self.lru.remove(&old_tick);
            self.next_tick = self.next_tick.wrapping_add(1);
            let tick = self.next_tick;
            entry.tick = tick;
            entry.data = stored;
            self.lru.insert(tick, page_id);
            return Ok(());
        }
        if self.entries.len() >= self.capacity_pages {
            self.evict_lru(stats)?;
        }
        self.next_tick = self.next_tick.wrapping_add(1);
        let tick = self.next_tick;
        self.entries.insert(page_id, MemPage { tick, data: stored });
        self.lru.insert(tick, page_id);
        Ok(())
    }

    fn evict_lru(&mut self, stats: &mut KvTierStats) -> Result<(), ModelError> {
        let Some((&tick, &victim)) = self.lru.iter().next() else {
            return Err(ModelError::Backend(
                "KV tier memory page cache has no evictable page".to_string(),
            ));
        };
        self.lru.remove(&tick);
        self.entries.remove(&victim);
        stats.evictions = stats.evictions.saturating_add(1);
        Ok(())
    }

    fn check_page(&self, page_id: u64) -> Result<(), ModelError> {
        if page_id >= self.page_count {
            return Err(ModelError::Backend(format!(
                "KV tier page {page_id} is outside total page count {}",
                self.page_count
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use kestrel_storage::PAGE_SIZE;

    use super::MemoryPageCache;
    use crate::ModelError;
    use crate::qwen4::kv_tier::KvTierStats;

    fn page(seed: u8) -> [u8; PAGE_SIZE] {
        let mut data = [0u8; PAGE_SIZE];
        for (index, byte) in data.iter_mut().enumerate() {
            *byte = seed.wrapping_add((index % 251) as u8);
        }
        data
    }

    #[test]
    fn sparse_new_does_not_allocate_full_backing_and_allocates_only_written_pages() {
        let page_count = 1u64 << 30;
        let mut cache = MemoryPageCache::new(page_count, PAGE_SIZE).expect("huge sparse cache");
        assert_eq!(cache.backing.len(), 0);
        let mut stats = KvTierStats::default();

        let high = page_count - 1;
        let data_low = page(3);
        let data_high = page(99);
        cache.put_page(0, data_low, &mut stats).expect("put low");
        cache
            .put_page(high, data_high, &mut stats)
            .expect("put high");
        assert_eq!(
            cache.backing.len(),
            2,
            "only written pages allocate storage"
        );
        assert_eq!(cache.entries.len(), 1, "cache capacity is one page");
        assert_eq!(stats.page_writes, 2);

        let loaded_high = cache.load_page(high, &mut stats).expect("load high");
        assert_eq!(loaded_high.as_ref(), &data_high);
        assert_eq!(cache.backing.len(), 2);

        let unwritten = cache.load_page(7, &mut stats).expect("load unwritten");
        assert!(unwritten.iter().all(|&byte| byte == 0));
        assert_eq!(
            cache.backing.len(),
            2,
            "reading an unwritten page must not allocate backing storage"
        );
    }

    #[test]
    fn small_cache_evicts_lru_and_evicted_pages_remain_readable_from_backing() {
        let mut cache = MemoryPageCache::new(64, 2 * PAGE_SIZE).expect("two-page cache");
        let mut stats = KvTierStats::default();
        let mut expected = Vec::new();
        for id in 0..10u64 {
            let data = page(id as u8 + 7);
            cache.put_page(id, data, &mut stats).expect("put page");
            expected.push(data);
            assert!(cache.entries.len() <= 2, "cache stays bounded");
        }
        assert_eq!(cache.backing.len(), 10);
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(stats.page_writes, 10);
        assert!(stats.evictions >= 8, "stats: {stats:?}");

        let writes = stats.page_writes;
        for (id, want) in expected.iter().enumerate() {
            let got = cache.load_page(id as u64, &mut stats).expect("reload");
            assert_eq!(got.as_ref(), want, "page {id} lost after eviction");
            assert!(cache.entries.len() <= 2);
        }
        assert!(stats.cache_misses > 0);
        assert!(stats.page_reads > 0);
        assert_eq!(stats.page_writes, writes);
        assert_eq!(
            cache.backing.len(),
            10,
            "reads do not duplicate backing pages"
        );
    }

    #[test]
    fn rejects_out_of_range_pages_and_invalid_capacity() {
        assert!(matches!(
            MemoryPageCache::new(4, PAGE_SIZE - 1),
            Err(ModelError::Config(_))
        ));
        let mut cache = MemoryPageCache::new(2, PAGE_SIZE).expect("cache");
        let mut stats = KvTierStats::default();
        assert!(cache.put_page(2, page(0), &mut stats).is_err());
        assert!(cache.load_page(2, &mut stats).is_err());
        assert_eq!(cache.backing.len(), 0);
        assert_eq!(stats.page_writes, 0);
        assert_eq!(stats.page_reads, 0);
    }
}
