mod return_target;

use core::sync::atomic::{AtomicU64, Ordering};
pub use return_target::{RET_CACHE_SIZE, ReturnTargetCache, target_cache_index};

pub const RET_CACHE_INDEX_BITS: u32 = RET_CACHE_SIZE.trailing_zeros();
pub const RET_CACHE_WAYS: usize = 2;
pub const RET_CACHE_BUCKET_SHIFT: u32 = core::mem::size_of::<RetCacheBucket>().trailing_zeros();
pub const RET_CACHE_GUEST_SHIFT: u32 = 4;
pub const RET_CACHE_NATIVE_TARGET_TAG: u64 = 1;
/// Set with `RET_CACHE_NATIVE_TARGET_TAG` when the native target is not a pure
/// integer leaf, so a call to it must leave through the full native exit.
pub const RET_CACHE_NATIVE_EXIT_TAG: u64 = 2;

const _: () = {
    assert!(RET_CACHE_SIZE.is_power_of_two());
    assert!(core::mem::size_of::<RetCacheBucket>().is_power_of_two());
    assert!(RET_CACHE_GUEST_SHIFT <= RET_CACHE_BUCKET_SHIFT);
    // Native entries carry their tags in the low bits of a 4-byte aligned
    // ARM64EC address.
    assert!(RET_CACHE_NATIVE_TARGET_TAG < 4 && RET_CACHE_NATIVE_EXIT_TAG < 4);
};

#[derive(Copy, Clone, Default)]
#[repr(C, align(16))]
pub struct RetCacheEntry {
    pub guest_rip: u64,
    pub host_chained_entry: u64,
}

#[derive(Copy, Clone, Default)]
#[repr(C, align(32))]
pub struct RetCacheBucket {
    pub ways: [RetCacheEntry; RET_CACHE_WAYS],
}

#[repr(C, align(16))]
pub(crate) struct AtomicRetCacheEntry {
    guest_rip: AtomicU64,
    host_chained_entry: AtomicU64,
}

#[repr(C, align(32))]
pub(crate) struct AtomicRetCacheBucket {
    ways: [AtomicRetCacheEntry; RET_CACHE_WAYS],
}

impl AtomicRetCacheBucket {
    #[inline]
    pub(crate) const fn ways(&self) -> &[AtomicRetCacheEntry; RET_CACHE_WAYS] {
        &self.ways
    }
}

impl Default for AtomicRetCacheEntry {
    fn default() -> Self {
        Self {
            guest_rip: AtomicU64::new(0),
            host_chained_entry: AtomicU64::new(0),
        }
    }
}

impl AtomicRetCacheEntry {
    #[inline]
    pub(crate) fn publish(&self, guest_rip: u64, host_chained_entry: u64) {
        if self.guest_rip.load(Ordering::Acquire) == guest_rip
            && self.host_chained_entry.load(Ordering::Relaxed) == host_chained_entry
        {
            return;
        }
        self.host_chained_entry
            .store(host_chained_entry, Ordering::Relaxed);
        self.guest_rip.store(guest_rip, Ordering::Release);
    }

    #[inline]
    pub(crate) fn tag(&self) -> u64 {
        self.guest_rip.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn invalidate_with_tag(&self, guest_rip: u64, empty_tag: u64) {
        if self.guest_rip.load(Ordering::Acquire) == guest_rip {
            self.guest_rip.store(empty_tag, Ordering::Release);
        }
    }

    #[inline]
    pub(crate) fn clear(&self) {
        self.guest_rip.store(0, Ordering::Release);
    }

    /// Replaces the tag only, so a concurrent reader sees either the old tag
    /// with its target or `tag`, never the old tag with a changed target.
    #[inline]
    pub(crate) fn retag(&self, tag: u64) {
        self.guest_rip.store(tag, Ordering::Release);
    }

    #[inline]
    pub(crate) fn read(&self) -> RetCacheEntry {
        RetCacheEntry {
            guest_rip: self.guest_rip.load(Ordering::Acquire),
            host_chained_entry: self.host_chained_entry.load(Ordering::Relaxed),
        }
    }
}

const _: () =
    assert!(core::mem::size_of::<AtomicRetCacheEntry>() == core::mem::size_of::<RetCacheEntry>());
const _: () =
    assert!(core::mem::size_of::<AtomicRetCacheBucket>() == core::mem::size_of::<RetCacheBucket>());
const _: () = assert!(core::mem::offset_of!(RetCacheEntry, guest_rip) == 0);
const _: () = assert!(core::mem::offset_of!(RetCacheEntry, host_chained_entry) == 8);

impl RetCacheEntry {
    #[must_use]
    #[inline]
    pub const fn new(guest_rip: u64, host_chained_entry: u64) -> Self {
        Self {
            guest_rip,
            host_chained_entry,
        }
    }
}
