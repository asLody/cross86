use alloc::alloc::{Layout, alloc_zeroed, handle_alloc_error};
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ptr;
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use crate::sync::SpinMutex;

use super::{
    AtomicRetCacheEntry, RET_CACHE_ENTRY_SHIFT, RET_CACHE_GUEST_SHIFT, RET_CACHE_INDEX_BITS,
    RetCacheEntry,
};

pub const RET_CACHE_SIZE: usize = 65_536;
const RET_CACHE_MAX_SIZE: usize = 524_288;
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
    entries: Box<[AtomicRetCacheEntry]>,
    second: Box<[AtomicRetCacheEntry]>,
}

impl CacheTable {
    fn new(size: usize) -> Box<Self> {
        Box::new(Self {
            entries: Self::new_entries(size),
            second: Self::new_entries(size),
        })
    }

    fn new_entries(size: usize) -> Box<[AtomicRetCacheEntry]> {
        let layout = match Layout::array::<AtomicRetCacheEntry>(size) {
            Ok(layout) => layout,
            Err(_) => panic!("return cache allocation size overflow"),
        };
        let entries = unsafe {
            // SAFETY: AtomicU64 accepts the all-zero bit pattern. The allocation
            // uses the exact slice layout and transfers ownership to Box.
            let entries = alloc_zeroed(layout).cast::<AtomicRetCacheEntry>();
            if entries.is_null() {
                handle_alloc_error(layout);
            }
            Box::from_raw(ptr::slice_from_raw_parts_mut(entries, size))
        };
        entries
    }

    #[inline]
    fn mask(&self) -> usize {
        self.entries.len() - 1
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
        let active = self.active();
        let index = index_with_mask(guest_rip, active.mask());
        let first = &active.entries[index];
        let first_tag = first.tag();
        if guest_rip == 0 || first_tag == 0 || first_tag == guest_rip {
            first.publish(guest_rip, host_chained_entry);
            return;
        }
        active.second[index].publish(guest_rip, host_chained_entry);
    }

    #[inline]
    pub fn invalidate(&self, guest_rip: u64) {
        let active = self.active();
        let index = index_with_mask(guest_rip, active.mask());
        active.entries[index].invalidate(guest_rip);
        active.second[index].invalidate(guest_rip);
        if guest_rip == 0 {
            self.mark_zero_miss();
        }
    }

    #[inline]
    pub fn clear(&self) {
        for entry in &self.active().entries {
            entry.clear();
        }
        for entry in &self.active().second {
            entry.clear();
        }
        self.mark_zero_miss();
    }

    #[must_use]
    #[inline]
    pub fn as_ptr(&self) -> *const RetCacheEntry {
        self.active().entries.as_ptr().cast()
    }

    #[must_use]
    #[inline]
    pub fn second_ptr(&self) -> *const RetCacheEntry {
        self.active().second.as_ptr().cast()
    }

    #[must_use]
    #[inline]
    pub fn scaled_mask(&self) -> u64 {
        (self.active().mask() as u64) << RET_CACHE_ENTRY_SHIFT
    }

    /// Observe one generated-cache miss and grow when conflicts dominate a sample.
    #[inline]
    pub(crate) fn note_miss(&self, guest_rip: u64) {
        let index = self.index(guest_rip);
        let active = self.active();
        let first = active.entries[index].tag();
        let second = active.second[index].tag();
        let conflict = first != 0 && first != guest_rip && second != 0 && second != guest_rip;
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
            self.grow(self.active().entries.len());
        }
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn snapshot(&self, guest_rip: u64) -> RetCacheEntry {
        let active = self.active();
        active.entries[index_with_mask(guest_rip, active.mask())].snapshot()
    }

    #[inline]
    fn mark_zero_miss(&self) {
        let active = self.active();
        let index = index_with_mask(0, active.mask());
        active.entries[index].publish(RET_CACHE_ZERO_MISS_TAG, 0);
        active.second[index].publish(RET_CACHE_ZERO_MISS_TAG, 0);
    }

    fn grow(&self, expected_size: usize) {
        let _growth = self.growth.lock();
        let active = self.active();
        let current_size = active.entries.len();
        if current_size != expected_size || current_size >= RET_CACHE_MAX_SIZE {
            return;
        }
        let next = Box::into_raw(CacheTable::new(current_size * 2));
        let previous = self.active.swap(next, Ordering::AcqRel);
        let previous = unsafe {
            // SAFETY: the pointer came from Box::into_raw and is no longer active.
            Box::from_raw(previous)
        };
        // Generated code can retain the old entries pointer until the miss
        // resolver resumes it with the new pointer. Keep old tables alive for
        // the owning EngineThread lifetime instead of adding a hot-path epoch.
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
        let entry = cache.snapshot(0);

        assert_eq!(entry.host_chained_entry, 0);
        assert_ne!(entry.guest_rip, 0);
    }

    #[test]
    fn clearing_return_cache_restores_zero_target_miss() {
        let cache = ReturnTargetCache::new_boxed();
        cache.update(0, 0x1234);
        assert_eq!(cache.snapshot(0).guest_rip, 0);

        cache.clear();
        let entry = cache.snapshot(0);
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
        assert_eq!(cache.active().second[index].tag(), conflict);
        cache.invalidate(guest_rip.wrapping_add(2));
        assert_eq!(cache.active().entries[index].tag(), guest_rip);
        cache.invalidate(conflict);
        assert_eq!(cache.active().second[index].tag(), 0);
        assert_eq!(cache.active().entries[index].tag(), guest_rip);
        cache.invalidate(guest_rip);
        assert_eq!(cache.active().entries[index].tag(), 0);
    }

    #[test]
    fn conflict_pressure_grows_the_active_cache() {
        let cache = ReturnTargetCache::new_boxed();
        let first = 0x0000_7fff_0000_1000;
        let stride = 1_u64 << (RET_CACHE_INDEX_BITS + RET_CACHE_GUEST_SHIFT);
        let second = first + stride;
        let conflict = second + stride;
        let initial_mask = cache.scaled_mask();
        assert_eq!(cache.active().entries.len(), RET_CACHE_SIZE);
        assert!(cache.retired.lock().is_empty());

        cache.update(first, 0x1234);
        cache.update(second, 0x5678);
        for _ in 0..SAMPLE_MISSES {
            cache.note_miss(conflict);
        }

        assert_eq!(cache.scaled_mask(), (initial_mask << 1) | 0x10);
        assert_eq!(cache.active().entries.len(), RET_CACHE_SIZE * 2);
        assert_eq!(cache.retired.lock().len(), 1);
        cache.update(conflict, 0x5678);
        assert_eq!(cache.snapshot(conflict).host_chained_entry, 0x5678);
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

        assert_eq!(cache.active().entries.len(), RET_CACHE_SIZE * 2);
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
        let offset = (guest_rip << (RET_CACHE_ENTRY_SHIFT - RET_CACHE_GUEST_SHIFT)) & mask;
        assert_eq!(
            offset as usize,
            cache.index(guest_rip) * core::mem::size_of::<RetCacheEntry>()
        );
        cache.update(guest_rip, 0x2000);
        assert_eq!(cache.snapshot(guest_rip).guest_rip, guest_rip);
        assert_eq!(cache.snapshot(guest_rip).host_chained_entry, 0x2000);
    }
}
