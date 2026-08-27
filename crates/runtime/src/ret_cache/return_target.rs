use alloc::alloc::{Layout, alloc_zeroed, handle_alloc_error};
use alloc::boxed::Box;
use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use super::{
    AtomicRetCacheEntry, RET_CACHE_ENTRY_SHIFT, RET_CACHE_GUEST_SHIFT, RET_CACHE_INDEX_BITS,
    RetCacheEntry,
};

pub const RET_CACHE_SIZE: usize = 65_536;
const RET_CACHE_MAX_SIZE: usize = 1_048_576;
const SAMPLE_MISSES: u32 = 4_096;
const CONFLICT_RATIO: u32 = 4;

// Zeroed cache storage would otherwise make an indirect call through address
// zero look like a cache hit. Reserve its slot with a tag no usable guest RIP
// can have; a real translation at zero overwrites this entry normally.
const RET_CACHE_ZERO_MISS_TAG: u64 = u64::MAX;

#[repr(C, align(64))]
pub struct ReturnTargetCache {
    entries: [AtomicRetCacheEntry; RET_CACHE_MAX_SIZE],
    active_mask: AtomicUsize,
    sampled_misses: AtomicU32,
    sampled_conflicts: AtomicU32,
}

impl ReturnTargetCache {
    #[must_use]
    pub fn new_boxed() -> Box<Self> {
        let layout = Layout::new::<Self>();
        let raw = unsafe { alloc_zeroed(layout) }.cast::<Self>();
        if raw.is_null() {
            handle_alloc_error(layout);
        }
        let cache = unsafe { Box::from_raw(raw) };
        cache
            .active_mask
            .store(RET_CACHE_SIZE - 1, Ordering::Relaxed);
        cache.mark_zero_miss();
        cache
    }

    #[inline]
    fn index(&self, guest_rip: u64) -> usize {
        index_with_mask(guest_rip, self.active_mask.load(Ordering::Acquire))
    }

    #[inline]
    pub fn update(&self, guest_rip: u64, host_chained_entry: u64) {
        self.entries[self.index(guest_rip)].publish(guest_rip, host_chained_entry);
    }

    #[inline]
    pub fn invalidate(&self, guest_rip: u64) {
        self.entries[self.index(guest_rip)].invalidate(guest_rip);
        if guest_rip == 0 {
            self.mark_zero_miss();
        }
    }

    #[inline]
    pub fn clear(&self) {
        let active = self.active_mask.load(Ordering::Acquire) + 1;
        for entry in &self.entries[..active] {
            entry.clear();
        }
        self.mark_zero_miss();
    }

    #[must_use]
    #[inline]
    pub fn as_ptr(&self) -> *const RetCacheEntry {
        self.entries.as_ptr().cast()
    }

    #[must_use]
    #[inline]
    pub fn scaled_mask(&self) -> u64 {
        (self.active_mask.load(Ordering::Acquire) as u64) << RET_CACHE_ENTRY_SHIFT
    }

    /// Observe one generated-cache miss and grow when conflicts dominate a sample.
    #[inline]
    pub(crate) fn note_miss(&self, guest_rip: u64) {
        let index = self.index(guest_rip);
        let current = self.entries[index].tag();
        let conflict = current != 0 && current != guest_rip;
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
            self.grow();
        }
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn snapshot(&self, guest_rip: u64) -> RetCacheEntry {
        self.entries[self.index(guest_rip)].snapshot()
    }

    #[inline]
    fn mark_zero_miss(&self) {
        self.entries[self.index(0)].publish(RET_CACHE_ZERO_MISS_TAG, 0);
    }

    fn grow(&self) {
        let mask = self.active_mask.load(Ordering::Acquire);
        let active = mask + 1;
        if active >= RET_CACHE_MAX_SIZE {
            return;
        }
        let next = active * 2;
        for entry in &self.entries[..next] {
            entry.clear();
        }
        self.active_mask.store(next - 1, Ordering::Release);
        self.mark_zero_miss();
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
    use super::*;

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
        cache.update(guest_rip, 0x5550);
        cache.invalidate(guest_rip.wrapping_add(2));
        assert_eq!(cache.snapshot(guest_rip).guest_rip, guest_rip);
        cache.invalidate(guest_rip);
        assert_eq!(cache.snapshot(guest_rip).guest_rip, 0);
    }

    #[test]
    fn conflict_pressure_grows_the_active_cache() {
        let cache = ReturnTargetCache::new_boxed();
        let first = 0x0000_7fff_0000_1000;
        let conflict = first + (1_u64 << (RET_CACHE_INDEX_BITS + RET_CACHE_GUEST_SHIFT));
        let initial_mask = cache.scaled_mask();

        for _ in 0..SAMPLE_MISSES {
            cache.update(first, 0x1234);
            cache.note_miss(conflict);
        }

        assert_eq!(cache.scaled_mask(), (initial_mask << 1) | 0x10);
        cache.update(conflict, 0x5678);
        assert_eq!(cache.snapshot(conflict).host_chained_entry, 0x5678);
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
