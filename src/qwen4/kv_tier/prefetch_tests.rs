// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_storage::PAGE_SIZE;

use super::layout::TierLayout;
use super::quant::Qwen4KvQuant;
use super::store::KvTierStore;
use super::tests::{TempDir, pattern};

struct BlockRows {
    k: Vec<u8>,
    v: Vec<u8>,
}

fn simple_layout() -> TierLayout {
    TierLayout::new(1, 2, 16, 2, 32, 4, Qwen4KvQuant::None).expect("simple layout")
}

fn write_two_blocks(store: &mut KvTierStore, layout: &TierLayout) -> (BlockRows, BlockRows) {
    let row_bytes = layout.compute_row_bytes;
    let first = BlockRows {
        k: pattern(1, row_bytes),
        v: pattern(2, row_bytes),
    };
    let second = BlockRows {
        k: pattern(3, row_bytes),
        v: pattern(4, row_bytes),
    };
    store
        .write_rows(
            0,
            &[
                (0, 0, first.k.as_slice(), first.v.as_slice()),
                (1, 0, second.k.as_slice(), second.v.as_slice()),
            ],
            KESTREL_DTYPE_F32,
        )
        .expect("write two blocks");
    (first, second)
}

#[test]
fn async_prefetch_matches_sync_data_and_turns_reads_into_cache_hits() {
    let layout = simple_layout();
    let capacity = 2 * PAGE_SIZE as u64;
    let temp_sync = TempDir::new("prefetch-sync");
    let temp_async = TempDir::new("prefetch-async");
    let mut sync_store =
        KvTierStore::new(layout, capacity, Some(temp_sync.path())).expect("sync store");
    let (sync_first, _) = write_two_blocks(&mut sync_store, &layout);
    let mut async_store =
        KvTierStore::new(layout, capacity, Some(temp_async.path())).expect("async store");
    let (async_first, _) = write_two_blocks(&mut async_store, &layout);
    assert_eq!(sync_first.k, async_first.k);
    assert_eq!(sync_first.v, async_first.v);

    let baseline_sync = sync_store.stats();
    let baseline_async = async_store.stats();
    let sync_rows = sync_store
        .read_rows(0, &[(0, 0)], KESTREL_DTYPE_F32)
        .expect("synchronous read");
    async_store
        .prefetch_rows(0, &[(0, 0)])
        .expect("schedule prefetch");
    let after_prefetch = async_store.stats();
    assert_eq!(after_prefetch.page_reads - baseline_async.page_reads, 2);
    assert_eq!(after_prefetch.cache_hits, baseline_async.cache_hits);
    assert_eq!(after_prefetch.cache_misses, baseline_async.cache_misses);
    let async_rows = async_store
        .read_rows(0, &[(0, 0)], KESTREL_DTYPE_F32)
        .expect("asynchronous read");
    assert_eq!(async_rows, sync_rows);
    assert_eq!(
        async_rows,
        vec![(async_first.k.clone(), async_first.v.clone())]
    );

    let final_sync = sync_store.stats();
    let final_async = async_store.stats();
    assert_eq!(final_sync.cache_hits - baseline_sync.cache_hits, 0);
    assert_eq!(final_async.cache_hits - baseline_async.cache_hits, 2);
    assert_eq!(final_sync.cache_misses - baseline_sync.cache_misses, 2);
    assert_eq!(final_async.cache_misses - baseline_async.cache_misses, 0);
    assert_eq!(final_sync.page_reads - baseline_sync.page_reads, 2);
    assert_eq!(final_async.page_reads - baseline_async.page_reads, 2);
    assert_eq!(final_async.page_reads, final_sync.page_reads);
    assert_eq!(final_sync.evictions - baseline_sync.evictions, 2);
    assert_eq!(final_async.evictions - baseline_async.evictions, 2);
    assert_eq!(final_async.page_writes, final_sync.page_writes);
}

#[test]
fn async_prefetch_matches_sync_for_rows_spanning_pages() {
    let layout = TierLayout::new(2, 2, 3, 17, 64, 4, Qwen4KvQuant::None).expect("spanning layout");
    let row_bytes = layout.compute_row_bytes;
    assert_eq!(row_bytes, 4352);
    let k_layer0 = pattern(11, row_bytes);
    let v_layer0 = pattern(12, row_bytes);
    let k_layer1 = pattern(21, row_bytes);
    let v_layer1 = pattern(22, row_bytes);
    let capacity = 4 * PAGE_SIZE as u64;

    let temp_sync = TempDir::new("span-prefetch-sync");
    let temp_async = TempDir::new("span-prefetch-async");
    let mut sync_store =
        KvTierStore::new(layout, capacity, Some(temp_sync.path())).expect("span sync store");
    sync_store
        .write_rows(0, &[(0, 1, &k_layer0, &v_layer0)], KESTREL_DTYPE_F32)
        .expect("write layer zero row");
    sync_store
        .write_rows(1, &[(0, 0, &k_layer1, &v_layer1)], KESTREL_DTYPE_F32)
        .expect("write layer one row");
    let mut async_store =
        KvTierStore::new(layout, capacity, Some(temp_async.path())).expect("span async store");
    async_store
        .write_rows(0, &[(0, 1, &k_layer0, &v_layer0)], KESTREL_DTYPE_F32)
        .expect("write layer zero row");
    async_store
        .write_rows(1, &[(0, 0, &k_layer1, &v_layer1)], KESTREL_DTYPE_F32)
        .expect("write layer one row");

    let baseline_sync = sync_store.stats();
    let baseline_async = async_store.stats();
    let sync_rows = sync_store
        .read_rows(0, &[(0, 1)], KESTREL_DTYPE_F32)
        .expect("sync spanning read");
    async_store
        .prefetch_rows(0, &[(0, 1)])
        .expect("prefetch spanning row");
    assert_eq!(
        async_store.stats().page_reads - baseline_async.page_reads,
        4
    );
    let async_rows = async_store
        .read_rows(0, &[(0, 1)], KESTREL_DTYPE_F32)
        .expect("async spanning read");
    assert_eq!(async_rows, sync_rows);
    assert_eq!(async_rows, vec![(k_layer0, v_layer0)]);

    let final_sync = sync_store.stats();
    let final_async = async_store.stats();
    assert_eq!(final_sync.cache_hits - baseline_sync.cache_hits, 0);
    assert_eq!(final_async.cache_hits - baseline_async.cache_hits, 4);
    assert_eq!(final_sync.cache_misses - baseline_sync.cache_misses, 4);
    assert_eq!(final_async.cache_misses - baseline_async.cache_misses, 0);
    assert_eq!(final_sync.page_reads - baseline_sync.page_reads, 4);
    assert_eq!(final_async.page_reads - baseline_async.page_reads, 4);
    assert_eq!(final_sync.evictions - baseline_sync.evictions, 4);
    assert_eq!(final_async.evictions - baseline_async.evictions, 4);
}

#[test]
fn capacity_one_prefetch_serves_only_resident_subset_without_double_reads() {
    let layout = simple_layout();
    let temp = TempDir::new("prefetch-capacity-one");
    let mut store =
        KvTierStore::new(layout, PAGE_SIZE as u64, Some(temp.path())).expect("tiny store");
    let (first, _) = write_two_blocks(&mut store, &layout);
    let baseline = store.stats();

    store.prefetch_rows(0, &[(0, 0)]).expect("prefetch row");
    let after_prefetch = store.stats();
    assert_eq!(
        after_prefetch.page_reads - baseline.page_reads,
        1,
        "capacity one schedules only one distinct page"
    );
    assert_eq!(after_prefetch.cache_hits, baseline.cache_hits);
    assert_eq!(after_prefetch.cache_misses, baseline.cache_misses);

    let rows = store
        .read_rows(0, &[(0, 0)], KESTREL_DTYPE_F32)
        .expect("read row with tiny cache");
    assert_eq!(rows, vec![(first.k, first.v)]);
    let after_read = store.stats();
    assert_eq!(
        after_read.page_reads - baseline.page_reads,
        2,
        "each of the two distinct pages is read once"
    );
    assert_eq!(after_read.cache_hits - baseline.cache_hits, 1);
    assert_eq!(after_read.cache_misses - baseline.cache_misses, 1);
    assert_eq!(after_read.evictions - baseline.evictions, 2);
}

#[test]
fn prefetch_dedups_pending_pages_and_counts_unused_pages_once() {
    let layout = simple_layout();
    let temp = TempDir::new("prefetch-unused");
    let capacity = 2 * PAGE_SIZE as u64;
    let mut store = KvTierStore::new(layout, capacity, Some(temp.path())).expect("store");
    let (first, second) = write_two_blocks(&mut store, &layout);
    let baseline = store.stats();

    store.prefetch_rows(0, &[(0, 0)]).expect("first prefetch");
    let after_first = store.stats();
    assert_eq!(after_first.page_reads - baseline.page_reads, 2);
    store
        .prefetch_rows(0, &[(0, 0)])
        .expect("repeat prefetch while pending");
    assert_eq!(
        store.stats().page_reads,
        after_first.page_reads,
        "pending pages are not prefetched twice"
    );
    store.discard_prefetches();
    let after_discard = store.stats();
    assert_eq!(
        after_discard.page_reads, after_first.page_reads,
        "unused prefetched pages stay counted once"
    );
    assert_eq!(after_discard.cache_hits, baseline.cache_hits);
    assert_eq!(after_discard.cache_misses, baseline.cache_misses);
    assert_eq!(after_discard.evictions, baseline.evictions);

    let rows = store
        .read_rows(0, &[(0, 0)], KESTREL_DTYPE_F32)
        .expect("read after discard");
    assert_eq!(rows, vec![(first.k, first.v)]);
    let after_read = store.stats();
    assert_eq!(after_read.page_reads - baseline.page_reads, 4);
    assert_eq!(after_read.cache_misses - baseline.cache_misses, 2);
    assert_eq!(after_read.cache_hits - baseline.cache_hits, 0);

    let resident_baseline = store.stats();
    store
        .prefetch_rows(0, &[(0, 0)])
        .expect("prefetch resident pages");
    assert_eq!(
        store.stats().page_reads,
        resident_baseline.page_reads,
        "resident pages are never prefetched"
    );
    let second_rows = store
        .read_rows(0, &[(1, 0)], KESTREL_DTYPE_F32)
        .expect("read second block");
    assert_eq!(second_rows, vec![(second.k, second.v)]);
}

#[test]
fn write_rows_discards_stale_prefetch_before_rewriting_pages() {
    let layout = simple_layout();
    let temp = TempDir::new("prefetch-stale");
    let capacity = 2 * PAGE_SIZE as u64;
    let mut store = KvTierStore::new(layout, capacity, Some(temp.path())).expect("store");
    let (old_first, _) = write_two_blocks(&mut store, &layout);
    let baseline = store.stats();

    store.prefetch_rows(0, &[(0, 0)]).expect("prefetch old row");
    let after_prefetch = store.stats();
    assert_eq!(after_prefetch.page_reads - baseline.page_reads, 2);

    let new_k = pattern(91, layout.compute_row_bytes);
    let new_v = pattern(92, layout.compute_row_bytes);
    assert_ne!(new_k, old_first.k);
    store
        .write_rows(0, &[(0, 0, &new_k, &new_v)], KESTREL_DTYPE_F32)
        .expect("rewrite row");
    let after_write = store.stats();
    assert_eq!(
        after_write.page_reads - baseline.page_reads,
        4,
        "two stale prefetch reads plus two read-modify-write pages"
    );
    assert_eq!(after_write.cache_misses - baseline.cache_misses, 2);
    let rows = store
        .read_rows(0, &[(0, 0)], KESTREL_DTYPE_F32)
        .expect("read rewritten row");
    assert_eq!(rows, vec![(new_k, new_v)]);
    assert_eq!(
        store.stats().page_reads,
        after_write.page_reads,
        "rewritten resident pages need no further reads"
    );
    assert_eq!(store.stats().cache_hits - after_write.cache_hits, 2);
}

#[test]
fn drop_joins_prefetch_worker_and_releases_backing_file() {
    let layout =
        TierLayout::new(1, 256, 16, 2, 32, 4, Qwen4KvQuant::None).expect("prefetch layout");
    assert_eq!(layout.total_pages, 512);
    let temp = TempDir::new("prefetch-drop");
    let mut store = KvTierStore::new(
        layout,
        PAGE_SIZE as u64 * layout.total_pages,
        Some(temp.path()),
    )
    .expect("store");
    let keys: Vec<(usize, usize)> = (0..layout.num_kv_blocks)
        .map(|block_id| (block_id, 0))
        .collect();
    store
        .prefetch_rows(0, &keys)
        .expect("schedule large prefetch");
    assert_eq!(store.stats().page_reads, layout.total_pages);
    drop(store);
    let file_path = temp.path().join("kv-pages.bin");
    std::fs::remove_file(&file_path).expect("backing file released after worker shutdown");
}

#[test]
fn memory_backing_prefetch_is_a_synchronous_no_op() {
    let layout = simple_layout();
    let mut store = KvTierStore::new(layout, 4 * PAGE_SIZE as u64, None).expect("memory store");
    let (first, second) = write_two_blocks(&mut store, &layout);
    let before = store.stats();
    store
        .prefetch_rows(0, &[(0, 0), (1, 0)])
        .expect("memory prefetch");
    assert_eq!(store.stats(), before);

    let rows = store
        .read_rows(0, &[(0, 0), (1, 0)], KESTREL_DTYPE_F32)
        .expect("memory read");
    assert_eq!(rows, vec![(first.k, first.v), (second.k, second.v)]);
    let after = store.stats();
    assert_eq!(after.cache_hits - before.cache_hits, 4);
    assert_eq!(after.cache_misses, before.cache_misses);
    assert_eq!(after.page_reads, before.page_reads);
}
