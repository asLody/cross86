use alloc::alloc::{Layout, alloc_zeroed, handle_alloc_error};
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ptr;
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use crate::sync::SpinMutex;

use super::{
    AtomicRetCacheBucket, RET_CACHE_BUCKET_SHIFT, RET_CACHE_GUEST_SHIFT, RET_CACHE_INDEX_BITS,
    RetCacheBucket,
};
#[cfg(test)]
use super::{AtomicRetCacheEntry, RetCacheEntry};

// Initial buckets per cache. Every guest thread owns one, and most game
// threads rarely run translated returns: start small and let conflict
// sampling grow the caches of the threads that need more.
pub const RET_CACHE_SIZE: usize = 8_192;
const RET_CACHE_MAX_SIZE: usize = 1_048_576;
const SAMPLE_MISSES: u32 = 4_096;
const CONFLICT_RATIO: u32 = 4;

// Zeroed cache storage would otherwise make an indirect call through address
// zero look like a cache hit. Reserve its slot with a tag no usable guest RIP
// can have; a real translation at zero overwrites this entry normally.
const RET_CACHE_ZERO_MISS_TAG: u64 = u64::MAX;

#[repr(C, align(64))]
pub struct ReturnTargetCache {
    active: AtomicPtr<CacheTable>,
    growth: SpinMutex<()>,
    retired: SpinMutex<Vec<Box<CacheTable>>>,
    sampled_misses: AtomicU32,
    sampled_conflicts: AtomicU32,
}

struct CacheTable {
    buckets: Box<[AtomicRetCacheBucket]>,
}

impl CacheTable {
    fn new(size: usize) -> Box<Self> {
        Box::new(Self {
            buckets: Self::new_buckets(size),
        })
    }

    fn new_buckets(size: usize) -> Box<[AtomicRetCacheBucket]> {
        let layout = match Layout::array::<AtomicRetCacheBucket>(size) {
            Ok(layout) => layout,
            Err(_) => panic!("return cache allocation size overflow"),
        };
        unsafe {
            // SAFETY: AtomicU64 accepts the all-zero bit pattern. The allocation
            // uses the exact slice layout and transfers ownership to Box.
            let buckets = alloc_zeroed(layout).cast::<AtomicRetCacheBucket>();
            if buckets.is_null() {
                handle_alloc_error(layout);
            }
            Box::from_raw(ptr::slice_from_raw_parts_mut(buckets, size))
        }
    }

    #[inline]
    fn mask(&self) -> usize {
        self.buckets.len() - 1
    }

    #[inline]
    fn update(&self, guest_rip: u64, host_chained_entry: u64) {
        let index = index_with_mask(guest_rip, self.mask());
        let ways = self.buckets[index].ways();
        if guest_rip == 0 {
            ways[0].publish(0, host_chained_entry);
            return;
        }
        let empty_tag = if index == 0 {
            RET_CACHE_ZERO_MISS_TAG
        } else {
            0
        };
        let prev0 = ways[0].read();
        if prev0.guest_rip == guest_rip {
            ways[0].publish(guest_rip, host_chained_entry);
            return;
        }
        if prev0.guest_rip != 0 && prev0.guest_rip != RET_CACHE_ZERO_MISS_TAG {
            ways[1].retag(empty_tag);
            ways[1].publish(prev0.guest_rip, prev0.host_chained_entry);
        } else if ways[1].tag() == guest_rip {
            ways[1].retag(empty_tag);
        }
        ways[0].retag(empty_tag);
        ways[0].publish(guest_rip, host_chained_entry);
    }

    fn copy_entries_to(&self, next: &Self) {
        for bucket in &self.buckets {
            for way in bucket.ways().iter().rev() {
                let entry = way.read();
                if entry.guest_rip != 0 && entry.guest_rip != RET_CACHE_ZERO_MISS_TAG {
                    next.update(entry.guest_rip, entry.host_chained_entry);
                }
            }
        }
    }
}

impl ReturnTargetCache {
    fn new() -> Self {
        let active = Box::into_raw(CacheTable::new(RET_CACHE_SIZE));
        Self {
            active: AtomicPtr::new(active),
            growth: SpinMutex::new(()),
            retired: SpinMutex::new(Vec::new()),
            sampled_misses: AtomicU32::new(0),
            sampled_conflicts: AtomicU32::new(0),
        }
    }

    #[must_use]
    pub fn new_boxed() -> Box<Self> {
        let cache = Box::new(Self::new());
        cache.mark_zero_miss();
        cache
    }

    pub(crate) fn new_shared() -> Arc<Self> {
        let cache = Arc::new(Self::new());
        cache.mark_zero_miss();
        cache
    }

    #[inline]
    fn index(&self, guest_rip: u64) -> usize {
        index_with_mask(guest_rip, self.active().mask())
    }

    #[inline]
    pub fn update(&self, guest_rip: u64, host_chained_entry: u64) {
        let _growth = self.growth.lock();
        self.active().update(guest_rip, host_chained_entry);
    }

    #[inline]
    pub fn invalidate(&self, guest_rip: u64) {
        let _growth = self.growth.lock();
        let active = self.active();
        let index = index_with_mask(guest_rip, active.mask());
        let empty_tag = if index == 0 {
            RET_CACHE_ZERO_MISS_TAG
        } else {
            0
        };
        for way in active.buckets[index].ways() {
            way.invalidate_with_tag(guest_rip, empty_tag);
        }
    }

    #[inline]
    pub fn clear(&self) {
        let _growth = self.growth.lock();
        let active = self.active();
        for way in active.buckets[0].ways() {
            way.retag(RET_CACHE_ZERO_MISS_TAG);
            way.publish(RET_CACHE_ZERO_MISS_TAG, 0);
        }
        for bucket in &active.buckets[1..] {
            for way in bucket.ways() {
                way.clear();
            }
        }
    }

    #[must_use]
    #[inline]
    pub fn as_ptr(&self) -> *const RetCacheBucket {
        self.active().buckets.as_ptr().cast()
    }

    #[must_use]
    #[inline]
    pub fn scaled_mask(&self) -> u64 {
        (self.active().mask() as u64) << RET_CACHE_BUCKET_SHIFT
    }

    /// Observe one generated-cache miss and grow when conflicts dominate a sample.
    #[inline]
    pub(crate) fn note_miss(&self, guest_rip: u64) {
        let index = self.index(guest_rip);
        let active = self.active();
        let conflict = active.buckets[index].ways().iter().all(|way| {
            let tag = way.tag();
            tag != 0 && tag != guest_rip
        });
        if conflict {
            self.sampled_conflicts.fetch_add(1, Ordering::Relaxed);
        }
        let misses = self.sampled_misses.fetch_add(1, Ordering::Relaxed) + 1;
        if misses < SAMPLE_MISSES {
            return;
        }

        let conflicts = self.sampled_conflicts.swap(0, Ordering::Relaxed);
        self.sampled_misses.store(0, Ordering::Relaxed);
        if conflicts.saturating_mul(CONFLICT_RATIO) >= misses {
            self.grow(self.active().buckets.len());
        }
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn entry_at(&self, guest_rip: u64) -> RetCacheEntry {
        let active = self.active();
        let ways = active.buckets[index_with_mask(guest_rip, active.mask())].ways();
        ways.iter()
            .map(AtomicRetCacheEntry::read)
            .find(|entry| entry.guest_rip == guest_rip)
            .unwrap_or_else(|| ways[0].read())
    }

    #[inline]
    fn mark_zero_miss(&self) {
        let active = self.active();
        let index = index_with_mask(0, active.mask());
        for way in active.buckets[index].ways() {
            way.publish(RET_CACHE_ZERO_MISS_TAG, 0);
        }
    }

    fn grow(&self, expected_size: usize) {
        let _growth = self.growth.lock();
        let active = self.active();
        let current_size = active.buckets.len();
        if current_size != expected_size || current_size >= RET_CACHE_MAX_SIZE {
            return;
        }
        let next = CacheTable::new(current_size * 2);
        active.copy_entries_to(&next);
        let next = Box::into_raw(next);
        let previous = self.active.swap(next, Ordering::AcqRel);
        let previous = unsafe {
            // SAFETY: the pointer came from Box::into_raw and is no longer active.
            Box::from_raw(previous)
        };
        // Every thread keeps the entries pointer in its guest context until it
        // next passes through the runtime, which may be much later. Keep the
        // old table allocated until the cache is dropped (the tables double,
        // so all retired ones together are smaller than the active one) and
        // make every lookup in it miss, so such a thread falls back to the
        // runtime and picks up the new pointer instead of using stale targets.
        for bucket in previous.buckets.iter() {
            for way in bucket.ways() {
                way.retag(RET_CACHE_ZERO_MISS_TAG);
            }
        }
        self.retired.lock().push(previous);
        self.mark_zero_miss();
    }

    #[inline]
    fn active(&self) -> &CacheTable {
        let active = self.active.load(Ordering::Acquire);
        debug_assert!(!active.is_null());
        unsafe {
            // SAFETY: active is initialized in new_boxed and active/retired
            // tables remain allocated until this cache is dropped.
            &*active
        }
    }
}

impl Drop for ReturnTargetCache {
    fn drop(&mut self) {
        let active = self.active.swap(ptr::null_mut(), Ordering::AcqRel);
        if !active.is_null() {
            drop(unsafe {
                // SAFETY: Drop has exclusive access and removed the active pointer.
                Box::from_raw(active)
            });
        }
    }
}

#[must_use]
#[inline]
pub const fn target_cache_index(guest_rip: u64) -> usize {
    index_with_mask(guest_rip, (1_usize << RET_CACHE_INDEX_BITS) - 1)
}

#[inline]
const fn index_with_mask(guest_rip: u64, mask: usize) -> usize {
    ((guest_rip >> RET_CACHE_GUEST_SHIFT) as usize) & mask
}

impl core::fmt::Debug for ReturnTargetCache {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ReturnTargetCache").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use alloc::sync::Arc;
    use alloc::vec::Vec;
    use std::sync::Barrier;
    use std::thread;

    #[test]
    fn empty_return_cache_misses_zero_target() {
        let cache = ReturnTargetCache::new_boxed();
        let entry = cache.entry_at(0);

        assert_eq!(entry.host_chained_entry, 0);
        assert_ne!(entry.guest_rip, 0);
    }

    #[test]
    fn clearing_return_cache_restores_zero_target_miss() {
        let cache = ReturnTargetCache::new_boxed();
        cache.update(0, 0x1234);
        assert_eq!(cache.entry_at(0).guest_rip, 0);

        cache.clear();
        let entry = cache.entry_at(0);
        assert_eq!(entry.host_chained_entry, 0);
        assert_ne!(entry.guest_rip, 0);
    }

    #[test]
    fn invalidation_clears_only_the_matching_tag() {
        let cache = ReturnTargetCache::new_boxed();
        let guest_rip = 0x0000_7fff_1234_5678;
        let conflict = guest_rip + (1_u64 << (RET_CACHE_INDEX_BITS + RET_CACHE_GUEST_SHIFT));
        cache.update(guest_rip, 0x5550);
        cache.update(conflict, 0x7770);
        let index = cache.index(guest_rip);
        assert_eq!(cache.active().buckets[index].ways()[0].tag(), conflict);
        assert_eq!(cache.active().buckets[index].ways()[1].tag(), guest_rip);
        cache.invalidate(guest_rip.wrapping_add(2));
        assert_eq!(cache.active().buckets[index].ways()[1].tag(), guest_rip);
        cache.invalidate(conflict);
        assert_eq!(cache.active().buckets[index].ways()[0].tag(), 0);
        assert_eq!(cache.active().buckets[index].ways()[1].tag(), guest_rip);
        cache.invalidate(guest_rip);
        assert_eq!(cache.active().buckets[index].ways()[1].tag(), 0);
    }

    #[test]
    fn conflict_pressure_grows_the_active_cache() {
        let cache = ReturnTargetCache::new_boxed();
        let first = 0x0000_7fff_0000_1000;
        let stride = 1_u64 << (RET_CACHE_INDEX_BITS + RET_CACHE_GUEST_SHIFT);
        let second = first + stride;
        let conflict = second + stride;
        let initial_mask = cache.scaled_mask();
        assert_eq!(cache.active().buckets.len(), RET_CACHE_SIZE);
        assert!(cache.retired.lock().is_empty());

        cache.update(first, 0x1234);
        cache.update(second, 0x5678);
        for _ in 0..SAMPLE_MISSES {
            cache.note_miss(conflict);
        }

        assert_eq!(
            cache.scaled_mask(),
            ((RET_CACHE_SIZE * 2 - 1) as u64) << RET_CACHE_BUCKET_SHIFT
        );
        assert_ne!(cache.scaled_mask(), initial_mask);
        assert_eq!(cache.active().buckets.len(), RET_CACHE_SIZE * 2);
        assert_eq!(cache.retired.lock().len(), 1);
        let retired = cache.retired.lock();
        assert!(retired[0].buckets.iter().all(|bucket| {
            bucket
                .ways()
                .iter()
                .all(|way| way.tag() == RET_CACHE_ZERO_MISS_TAG)
        }));
        drop(retired);
        assert_eq!(cache.entry_at(first).host_chained_entry, 0x1234);
        assert_eq!(cache.entry_at(second).host_chained_entry, 0x5678);
        cache.update(conflict, 0x5678);
        assert_eq!(cache.entry_at(conflict).host_chained_entry, 0x5678);
    }

    #[test]
    fn concurrent_growth_requests_expand_once() {
        let cache = ReturnTargetCache::new_shared();
        let workers = 8;
        let barrier = Arc::new(Barrier::new(workers));
        let mut joins = Vec::new();
        for _ in 0..workers {
            let cache = Arc::clone(&cache);
            let barrier = Arc::clone(&barrier);
            joins.push(thread::spawn(move || {
                barrier.wait();
                cache.grow(RET_CACHE_SIZE);
            }));
        }
        for join in joins {
            join.join()
                .unwrap_or_else(|error| panic!("growth worker failed: {error:?}"));
        }

        assert_eq!(cache.active().buckets.len(), RET_CACHE_SIZE * 2);
        assert_eq!(cache.retired.lock().len(), 1);
    }

    #[test]
    fn indexing_distinguishes_nearby_instruction_regions() {
        let first = 0x0000_7fff_0000_1000;
        let nearby = first + (1 << RET_CACHE_GUEST_SHIFT);

        assert_ne!(
            target_cache_index(first),
            target_cache_index(nearby),
            "nearby x86 instruction regions must occupy distinct entries"
        );
    }

    #[test]
    fn scaled_mask_index_matches_arm64ec_cached_candidate() {
        let cache = ReturnTargetCache::new_boxed();
        let mask = cache.scaled_mask();
        let guest_rip = 0x0000_7fff_1234_5678;
        let offset = (guest_rip << (RET_CACHE_BUCKET_SHIFT - RET_CACHE_GUEST_SHIFT)) & mask;
        assert_eq!(
            offset as usize,
            cache.index(guest_rip) * core::mem::size_of::<RetCacheBucket>()
        );
        cache.update(guest_rip, 0x2000);
        assert_eq!(cache.entry_at(guest_rip).guest_rip, guest_rip);
        assert_eq!(cache.entry_at(guest_rip).host_chained_entry, 0x2000);
    }

    #[test]
    fn bucket_zero_invalidation_preserves_zero_miss_sentinel() {
        let cache = ReturnTargetCache::new_boxed();
        let stride = 1_u64 << (RET_CACHE_INDEX_BITS + RET_CACHE_GUEST_SHIFT);
        assert_eq!(cache.index(stride), 0);
        cache.update(stride, 0x9990);
        cache.invalidate(stride);
        let entry = cache.entry_at(0);
        assert_ne!(entry.guest_rip, 0);
        for way in cache.active().buckets[0].ways() {
            assert_ne!(way.tag(), 0);
        }
    }
}
