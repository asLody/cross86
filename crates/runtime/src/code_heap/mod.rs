extern crate alloc;

#[cfg(test)]
use crate::code_pos::HostAddr;
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::mem::size_of;
use core::num::NonZeroU64;
use core::ptr;
use core::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

use spin::RwLock;

mod patch;
mod region;

use patch::with_write_window;
pub use patch::{
    CodePatchWord, patch_code_pair, patch_code_u64, patch_code_word, patch_code_words,
};
use region::Region;

pub const DEFAULT_INITIAL_CAPACITY_BYTES: usize = 4 * 1024 * 1024;
pub const DEFAULT_MAX_CAPACITY_BYTES: usize = 128 * 1024 * 1024;
pub const DEFAULT_ENTRY_ALIGN_BYTES: usize = 16;

/// Platform-specific operations for code heap memory management.
///
/// Runtime is `no_std` and delegates all OS-level operations through this
/// function-pointer table. Frontends or backends provide concrete implementations.
#[derive(Copy, Clone)]
pub struct CodeHeapPlatform {
    /// Return the system page size in bytes (e.g. 4096 or 16384).
    pub page_size: fn() -> usize,
    /// Map or reserve a region of executable memory. Returns base address.
    pub map_exec_region: fn(size_bytes: usize) -> Option<usize>,
    /// Ensure `[addr, addr+len_bytes)` is writable/executable before code is copied.
    pub commit_exec_range: fn(addr: usize, len_bytes: usize) -> bool,
    /// Unmap a previously mapped region. Returns true on success.
    pub unmap_exec_region: fn(base_addr: usize, size_bytes: usize) -> bool,
    /// Set a page range to inaccessible (guard page).
    pub protect_guard_page: fn(addr: usize, len: usize),
    /// Begin a write window for JIT code (e.g. disable W^X on macOS).
    pub begin_write_window: fn(),
    /// End a write window for JIT code.
    pub end_write_window: fn(),
    /// Synchronize instruction cache for `[addr, addr+len_bytes)`.
    /// Implementations must include any required visibility ordering/barriers.
    pub sync_instruction_visibility: fn(addr: usize, len_bytes: usize),
}

// fn pointers are PartialEq + Eq, but not Debug. Provide a manual impl.
impl core::fmt::Debug for CodeHeapPlatform {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CodeHeapPlatform").finish_non_exhaustive()
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CodeHeapConfig {
    pub initial_capacity_bytes: usize,
    pub max_capacity_bytes: usize,
    pub entry_align_bytes: usize,
}

impl Default for CodeHeapConfig {
    #[inline]
    fn default() -> Self {
        Self {
            initial_capacity_bytes: DEFAULT_INITIAL_CAPACITY_BYTES,
            max_capacity_bytes: DEFAULT_MAX_CAPACITY_BYTES,
            entry_align_bytes: DEFAULT_ENTRY_ALIGN_BYTES,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CodeHeapEntry {
    pub entry: NonZeroU64,
    pub len_bytes: u32,
    pub generation: u64,
    pub region_base: NonZeroU64,
    pub region_offset: u32,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CodeHeapError {
    EmptyCode,
    BlockTooLarge {
        capacity_bytes: usize,
        required_bytes: usize,
    },
    RegionAllocFailed {
        requested_bytes: usize,
    },
    EntryAddressNull,
}

#[derive(Debug)]
pub struct CodeHeap {
    platform: CodeHeapPlatform,
    active: AtomicPtr<Region>,
    rotation_lock: RwLock<()>,
    retired: RwLock<Vec<Region>>,
    config: CodeHeapConfig,
    generation: AtomicU64,
}

impl CodeHeap {
    #[must_use]
    #[inline]
    pub fn new(config: CodeHeapConfig, platform: CodeHeapPlatform) -> Self {
        let config = clamp_config(config);
        let active_region = match Region::new(&platform, config.initial_capacity_bytes, 1) {
            Ok(region) => Box::new(region),
            Err(error) => panic!("CodeHeap::new failed: {error:?}"),
        };
        let active_ptr = Box::into_raw(active_region);

        Self {
            platform,
            active: AtomicPtr::new(active_ptr),
            rotation_lock: RwLock::new(()),
            retired: RwLock::new(Vec::new()),
            config,
            generation: AtomicU64::new(1),
        }
    }

    #[inline]
    fn block_too_large(&self, required_bytes: usize) -> CodeHeapError {
        CodeHeapError::BlockTooLarge {
            capacity_bytes: self.config.max_capacity_bytes,
            required_bytes,
        }
    }

    /// Load the active region pointer, returning an error if null.
    #[inline]
    fn active_region(&self) -> Result<&Region, CodeHeapError> {
        let ptr = self.active.load(Ordering::Acquire);
        if ptr.is_null() {
            return Err(CodeHeapError::EntryAddressNull);
        }
        // SAFETY: active pointer is initialized in `new()` and only replaced
        // atomically in `ensure_space()`. Retired regions are not freed until
        // explicit reclaim.
        Ok(unsafe { &*ptr })
    }

    pub fn publish(&self, code: &[u32]) -> Result<CodeHeapEntry, CodeHeapError> {
        if code.is_empty() {
            return Err(CodeHeapError::EmptyCode);
        }

        let code_bytes = code
            .len()
            .checked_mul(size_of::<u32>())
            .ok_or_else(|| self.block_too_large(usize::MAX))?;

        if code_bytes > self.config.max_capacity_bytes {
            return Err(self.block_too_large(code_bytes));
        }

        let aligned_bytes = align_up(code_bytes, self.config.entry_align_bytes)
            .ok_or_else(|| self.block_too_large(code_bytes))?;

        loop {
            // Rotation moves the active Region out of its Box. Keep that
            // allocation stable until a reservation has been published.
            let active_guard = self.rotation_lock.read();
            let region = self.active_region()?;

            let mut watermark = region.watermark.load(Ordering::Relaxed);
            loop {
                let Some(new_watermark) = watermark.checked_add(aligned_bytes) else {
                    return Err(CodeHeapError::BlockTooLarge {
                        capacity_bytes: region.usable_bytes,
                        required_bytes: aligned_bytes,
                    });
                };

                if new_watermark > region.usable_bytes {
                    break;
                }

                match region.watermark.compare_exchange_weak(
                    watermark,
                    new_watermark,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        return self.publish_reserved(
                            region,
                            watermark,
                            new_watermark,
                            code,
                            code_bytes,
                        );
                    }
                    Err(updated) => {
                        watermark = updated;
                    }
                }
            }

            drop(active_guard);
            self.ensure_space(aligned_bytes)?;
        }
    }

    #[must_use]
    #[inline]
    pub fn platform(&self) -> &CodeHeapPlatform {
        &self.platform
    }

    #[must_use]
    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }

    #[must_use]
    #[inline]
    pub fn retired_count(&self) -> usize {
        self.retired.read().len()
    }

    #[inline]
    pub fn reclaim_retired_before(&self, keep_from: u64) -> usize {
        let mut retired = self.retired.write();
        let before = retired.len();
        retired.retain(|region| region.generation >= keep_from);
        before.saturating_sub(retired.len())
    }

    #[inline]
    pub fn reclaim_all_retired(&self) -> usize {
        let mut retired = self.retired.write();
        let count = retired.len();
        retired.clear();
        count
    }

    fn publish_reserved(
        &self,
        region: &Region,
        offset_bytes: usize,
        reserved_end: usize,
        code: &[u32],
        code_bytes: usize,
    ) -> Result<CodeHeapEntry, CodeHeapError> {
        let dest = region.base_addr.saturating_add(offset_bytes);
        let page = (self.platform.page_size)().max(1);
        let Some(commit_end_unaligned) = dest.checked_add(code_bytes) else {
            return Err(self.block_too_large(code_bytes));
        };
        let Some(commit_end) = align_up(commit_end_unaligned, page) else {
            return Err(self.block_too_large(code_bytes));
        };
        if let Err(commit_bytes) = self.commit_through(region, commit_end) {
            let _ = region.watermark.compare_exchange(
                reserved_end,
                offset_bytes,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
            return Err(CodeHeapError::RegionAllocFailed {
                requested_bytes: commit_bytes,
            });
        }

        with_write_window(&self.platform, || unsafe {
            // SAFETY: caller reserved a unique [offset, offset+len) range via CAS.
            core::ptr::copy_nonoverlapping(code.as_ptr(), dest as *mut u32, code.len());
        });
        (self.platform.sync_instruction_visibility)(dest, code_bytes);

        let Some(entry) = NonZeroU64::new(dest as u64) else {
            return Err(CodeHeapError::EntryAddressNull);
        };

        let Some(region_base) = NonZeroU64::new(region.base_addr as u64) else {
            return Err(CodeHeapError::EntryAddressNull);
        };

        Ok(CodeHeapEntry {
            entry,
            len_bytes: code_bytes as u32,
            generation: region.generation,
            region_base,
            region_offset: offset_bytes as u32,
        })
    }

    /// Extend the region's committed prefix to `commit_end`, committing only
    /// pages that are not committed yet. Returns the requested byte count on
    /// failure.
    fn commit_through(&self, region: &Region, commit_end: usize) -> Result<(), usize> {
        if commit_end <= region.committed_end.load(Ordering::Acquire) {
            return Ok(());
        }
        let _commit = region.commit_lock.write();
        let committed_end = region.committed_end.load(Ordering::Acquire);
        if commit_end <= committed_end {
            return Ok(());
        }
        let commit_bytes = commit_end - committed_end;
        if !(self.platform.commit_exec_range)(committed_end, commit_bytes) {
            return Err(commit_bytes);
        }
        region.committed_end.store(commit_end, Ordering::Release);
        Ok(())
    }

    fn ensure_space(&self, min_bytes: usize) -> Result<(), CodeHeapError> {
        let _rotation = self.rotation_lock.write();

        let current = self.active_region()?;
        let used = current.watermark.load(Ordering::Relaxed);
        let remaining = current.usable_bytes.saturating_sub(used);
        if remaining >= min_bytes {
            return Ok(());
        }

        let old_capacity = current.usable_bytes;
        let new_capacity = old_capacity
            .saturating_mul(2)
            .min(self.config.max_capacity_bytes)
            .max(min_bytes);
        if new_capacity > self.config.max_capacity_bytes {
            return Err(self.block_too_large(min_bytes));
        }

        let next_generation = next_non_zero_generation(&self.generation);
        let next_region = Box::new(Region::new(&self.platform, new_capacity, next_generation)?);
        let next_ptr = Box::into_raw(next_region);
        let old_ptr = self.active.swap(next_ptr, Ordering::Release);

        if old_ptr.is_null() {
            return Err(CodeHeapError::EntryAddressNull);
        }

        let old_region = unsafe {
            // SAFETY: old active pointer came from Box::into_raw and is no longer active.
            Box::from_raw(old_ptr)
        };
        self.retired.write().push(*old_region);

        Ok(())
    }
}

impl Drop for CodeHeap {
    fn drop(&mut self) {
        let active_ptr = self.active.swap(ptr::null_mut(), Ordering::AcqRel);
        if !active_ptr.is_null() {
            let active = unsafe {
                // SAFETY: pointer came from Box::into_raw and was removed from active slot.
                Box::from_raw(active_ptr)
            };
            drop(active);
        }

        self.retired.write().clear();
    }
}

#[inline]
fn next_non_zero_generation(counter: &AtomicU64) -> u64 {
    loop {
        let current = counter.load(Ordering::Relaxed);
        let mut next = current.wrapping_add(1);
        if next == 0 {
            next = 1;
        }

        if counter
            .compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return next;
        }
    }
}

#[inline]
fn clamp_config(config: CodeHeapConfig) -> CodeHeapConfig {
    let entry_align = if config.entry_align_bytes >= 4 && config.entry_align_bytes.is_power_of_two()
    {
        config.entry_align_bytes
    } else {
        DEFAULT_ENTRY_ALIGN_BYTES
    };

    let initial_raw = if config.initial_capacity_bytes == 0 {
        DEFAULT_INITIAL_CAPACITY_BYTES
    } else {
        config.initial_capacity_bytes
    };
    let max_raw = if config.max_capacity_bytes == 0 {
        DEFAULT_MAX_CAPACITY_BYTES
    } else {
        config.max_capacity_bytes
    };

    let initial = align_up(initial_raw, entry_align).unwrap_or(DEFAULT_INITIAL_CAPACITY_BYTES);
    let max = align_up(max_raw, entry_align)
        .unwrap_or(DEFAULT_MAX_CAPACITY_BYTES)
        .max(initial);

    CodeHeapConfig {
        initial_capacity_bytes: initial,
        max_capacity_bytes: max,
        entry_align_bytes: entry_align,
    }
}

#[inline]
pub(super) fn align_up(value: usize, align: usize) -> Option<usize> {
    if align == 0 {
        return None;
    }
    let mask = align.saturating_sub(1);
    value.checked_add(mask).map(|v| v & !mask)
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use alloc::vec;
    use std::collections::BTreeSet;
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;
    use std::thread;

    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    enum PlatformEvent {
        Commit { addr: usize, len: usize },
        Guard { addr: usize, len: usize },
        BeginWrite,
        EndWrite,
        Sync { addr: usize, len: usize },
    }

    static PLATFORM_EVENT_TEST_LOCK: Mutex<()> = Mutex::new(());
    static PLATFORM_EVENTS: Mutex<Vec<PlatformEvent>> = Mutex::new(Vec::new());
    static COMMIT_SUCCEEDS: AtomicBool = AtomicBool::new(false);

    fn lock_platform_events() -> std::sync::MutexGuard<'static, ()> {
        PLATFORM_EVENT_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn push_platform_event(event: PlatformEvent) {
        PLATFORM_EVENTS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(event);
    }

    fn take_platform_events() -> Vec<PlatformEvent> {
        core::mem::take(
            &mut *PLATFORM_EVENTS
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        )
    }

    fn recording_platform() -> CodeHeapPlatform {
        CodeHeapPlatform {
            commit_exec_range: |addr, len| {
                push_platform_event(PlatformEvent::Commit { addr, len });
                true
            },
            begin_write_window: || push_platform_event(PlatformEvent::BeginWrite),
            end_write_window: || push_platform_event(PlatformEvent::EndWrite),
            sync_instruction_visibility: |addr, len| {
                push_platform_event(PlatformEvent::Sync { addr, len });
            },
            protect_guard_page: |addr, len| {
                push_platform_event(PlatformEvent::Guard { addr, len });
            },
            ..test_platform()
        }
    }

    fn fail_first_commit_platform() -> CodeHeapPlatform {
        CodeHeapPlatform {
            commit_exec_range: |_, _| COMMIT_SUCCEEDS.swap(true, Ordering::SeqCst),
            ..test_platform()
        }
    }

    /// Test platform that uses the global allocator.
    /// Memory is not executable, but sufficient for data-correctness tests.
    /// Uses page_size=16 so small-capacity tests can trigger rotation.
    fn test_platform() -> CodeHeapPlatform {
        CodeHeapPlatform {
            page_size: || 16,
            map_exec_region: |size_bytes| {
                use alloc::alloc::{Layout, alloc_zeroed};
                let Some(layout) = Layout::from_size_align(size_bytes, 16).ok() else {
                    return None;
                };
                let ptr = unsafe {
                    // SAFETY: layout has non-zero size (guard page ensures > 0).
                    alloc_zeroed(layout)
                };
                if ptr.is_null() {
                    None
                } else {
                    Some(ptr as usize)
                }
            },
            commit_exec_range: |_, _| true,
            unmap_exec_region: |base_addr, size_bytes| {
                use alloc::alloc::{Layout, dealloc};
                let Some(layout) = Layout::from_size_align(size_bytes, 16).ok() else {
                    return false;
                };
                unsafe {
                    // SAFETY: pointer came from alloc with the same layout.
                    dealloc(base_addr as *mut u8, layout);
                }
                true
            },
            protect_guard_page: |_addr, _len| {},
            begin_write_window: || {},
            end_write_window: || {},
            sync_instruction_visibility: |_addr, _len| {},
        }
    }

    #[test]
    fn publish_returns_non_zero_entry_and_metadata() {
        let heap = CodeHeap::new(
            CodeHeapConfig {
                initial_capacity_bytes: 4096,
                max_capacity_bytes: 4096,
                entry_align_bytes: 16,
            },
            test_platform(),
        );

        let entry = match heap.publish(&[0xD503_201F, 0xD65F_03C0]) {
            Ok(value) => value,
            Err(err) => panic!("publish failed: {err:?}"),
        };

        assert_ne!(entry.entry.get(), 0);
        assert_eq!(entry.len_bytes, 8);
        assert_eq!(entry.generation, 1);
    }

    #[test]
    fn region_mapping_ends_at_guard_page() {
        let _test_lock = lock_platform_events();
        let platform = recording_platform();
        let _ = take_platform_events();
        let region = Region::new(&platform, 4096, 1)
            .unwrap_or_else(|error| panic!("region allocation failed: {error:?}"));

        let page = (platform.page_size)();
        assert_eq!(region.mapped_bytes, region.usable_bytes + page);
        assert_eq!(
            take_platform_events(),
            vec![PlatformEvent::Guard {
                addr: region.base_addr + region.usable_bytes,
                len: page,
            }]
        );
    }

    #[test]
    fn failed_commit_releases_the_latest_reservation() {
        COMMIT_SUCCEEDS.store(false, Ordering::SeqCst);
        let heap = CodeHeap::new(
            CodeHeapConfig {
                initial_capacity_bytes: 4096,
                max_capacity_bytes: 4096,
                entry_align_bytes: 16,
            },
            fail_first_commit_platform(),
        );

        assert!(matches!(
            heap.publish(&[0xD503_201F, 0xD65F_03C0]),
            Err(CodeHeapError::RegionAllocFailed { .. })
        ));
        let entry = heap
            .publish(&[0xD503_201F, 0xD65F_03C0])
            .unwrap_or_else(|error| panic!("second publish must succeed: {error:?}"));
        assert_eq!(entry.region_offset, 0);
    }

    #[test]
    fn publish_closes_write_window_before_sync() {
        let _test_lock = lock_platform_events();
        let heap = CodeHeap::new(
            CodeHeapConfig {
                initial_capacity_bytes: 4096,
                max_capacity_bytes: 4096,
                entry_align_bytes: 16,
            },
            recording_platform(),
        );
        let _ = take_platform_events();

        let entry = heap
            .publish(&[0xD503_201F, 0xD65F_03C0])
            .unwrap_or_else(|err| panic!("publish failed: {err:?}"));

        assert_eq!(
            take_platform_events(),
            vec![
                PlatformEvent::Commit {
                    addr: entry.entry.get() as usize,
                    len: 16,
                },
                PlatformEvent::BeginWrite,
                PlatformEvent::EndWrite,
                PlatformEvent::Sync {
                    addr: entry.entry.get() as usize,
                    len: 8,
                },
            ]
        );
    }

    #[test]
    fn publish_commits_each_page_once() {
        let _test_lock = lock_platform_events();
        let heap = CodeHeap::new(
            CodeHeapConfig {
                initial_capacity_bytes: 4096,
                max_capacity_bytes: 4096,
                entry_align_bytes: 8,
            },
            recording_platform(),
        );
        let _ = take_platform_events();
        let commits = |events: Vec<PlatformEvent>| {
            events
                .into_iter()
                .filter(|event| matches!(event, PlatformEvent::Commit { .. }))
                .collect::<Vec<_>>()
        };

        let first = heap
            .publish(&[0xD503_201F, 0xD65F_03C0])
            .unwrap_or_else(|err| panic!("publish failed: {err:?}"));
        let base = first.entry.get() as usize;
        assert_eq!(
            commits(take_platform_events()),
            vec![PlatformEvent::Commit {
                addr: base,
                len: 16
            }]
        );

        // The second block ends inside the already committed page.
        heap.publish(&[0xD65F_03C0])
            .unwrap_or_else(|err| panic!("publish failed: {err:?}"));
        assert!(commits(take_platform_events()).is_empty());

        // The third block crosses into the next page; only that page commits.
        heap.publish(&[0xD503_201F, 0xD65F_03C0])
            .unwrap_or_else(|err| panic!("publish failed: {err:?}"));
        assert_eq!(
            commits(take_platform_events()),
            vec![PlatformEvent::Commit {
                addr: base + 16,
                len: 16
            }]
        );
    }

    #[test]
    fn write_window_closes_during_unwind() {
        let _test_lock = lock_platform_events();
        let platform = recording_platform();
        let _ = take_platform_events();

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_write_window(&platform, || panic!("test write failure"));
        }));

        assert!(result.is_err());
        assert_eq!(
            take_platform_events(),
            vec![PlatformEvent::BeginWrite, PlatformEvent::EndWrite]
        );
    }

    #[test]
    fn patch_closes_write_window_before_sync() {
        let _test_lock = lock_platform_events();
        let platform = recording_platform();
        let Some(base_addr) = (platform.map_exec_region)(64) else {
            return;
        };
        let _ = take_platform_events();

        patch_code_pair(
            &platform,
            HostAddr::new(base_addr as u64),
            0xAAAA_AAAA,
            HostAddr::new((base_addr + 4) as u64),
            0xBBBB_BBBB,
        );

        assert_eq!(
            take_platform_events(),
            vec![
                PlatformEvent::BeginWrite,
                PlatformEvent::EndWrite,
                PlatformEvent::Sync {
                    addr: base_addr,
                    len: 8,
                },
            ]
        );
        assert!((platform.unmap_exec_region)(base_addr, 64));
    }

    #[test]
    fn publish_rotates_generation_when_region_is_full() {
        let heap = CodeHeap::new(
            CodeHeapConfig {
                initial_capacity_bytes: 48,
                max_capacity_bytes: 256,
                entry_align_bytes: 16,
            },
            test_platform(),
        );

        let first = match heap.publish(&[1, 2, 3, 4]) {
            Ok(value) => value,
            Err(err) => panic!("first publish failed: {err:?}"),
        };
        let second = match heap.publish(&[5, 6, 7, 8]) {
            Ok(value) => value,
            Err(err) => panic!("second publish failed: {err:?}"),
        };
        let third = match heap.publish(&[9, 10, 11, 12, 13, 14, 15, 16]) {
            Ok(value) => value,
            Err(err) => panic!("third publish failed: {err:?}"),
        };

        assert_eq!(first.generation, 1);
        assert_eq!(second.generation, 1);
        assert!(third.generation >= 2);
        assert!(heap.retired_count() >= 1);
    }

    #[test]
    fn concurrent_publish_preserves_all_entries() {
        let heap = Arc::new(CodeHeap::new(
            CodeHeapConfig {
                initial_capacity_bytes: 256,
                max_capacity_bytes: 1024 * 1024,
                entry_align_bytes: 16,
            },
            test_platform(),
        ));

        let threads = 8usize;
        let per_thread = 128usize;
        let entries = Arc::new(Mutex::new(Vec::new()));
        let mut joins = Vec::new();

        for _ in 0..threads {
            let heap = Arc::clone(&heap);
            let entries = Arc::clone(&entries);
            joins.push(thread::spawn(move || {
                for _ in 0..per_thread {
                    let published = match heap.publish(&[0xD503_201F, 0xD65F_03C0]) {
                        Ok(value) => value,
                        Err(err) => panic!("publish failed: {err:?}"),
                    };
                    let mut guard = match entries.lock() {
                        Ok(value) => value,
                        Err(err) => panic!("entries lock poisoned: {err}"),
                    };
                    guard.push(published.entry.get());
                }
            }));
        }

        for join in joins {
            if let Err(payload) = join.join() {
                panic!("worker panicked: {payload:?}");
            }
        }

        let guard = match entries.lock() {
            Ok(value) => value,
            Err(err) => panic!("entries lock poisoned: {err}"),
        };
        assert_eq!(guard.len(), threads * per_thread);

        let mut unique = BTreeSet::new();
        for &addr in guard.as_slice() {
            unique.insert(addr);
        }
        assert_eq!(unique.len(), guard.len());
    }

    #[test]
    fn reclaim_retired_removes_old_generations() {
        let heap = CodeHeap::new(
            CodeHeapConfig {
                initial_capacity_bytes: 48,
                max_capacity_bytes: 256,
                entry_align_bytes: 16,
            },
            test_platform(),
        );

        let _ = match heap.publish(&[1, 2, 3, 4]) {
            Ok(value) => value,
            Err(err) => panic!("publish failed: {err:?}"),
        };
        let _ = match heap.publish(&[5, 6, 7, 8]) {
            Ok(value) => value,
            Err(err) => panic!("publish failed: {err:?}"),
        };
        let _ = match heap.publish(&[9, 10, 11, 12, 13, 14, 15, 16]) {
            Ok(value) => value,
            Err(err) => panic!("publish failed: {err:?}"),
        };

        let retired_before = heap.retired_count();
        assert!(retired_before >= 1);

        let active_generation = heap.generation();
        let reclaimed = heap.reclaim_retired_before(active_generation);
        assert!(reclaimed >= 1);
        assert_eq!(heap.retired_count(), 0);
    }

    #[test]
    fn patch_code_helpers_update_words() {
        let platform = test_platform();
        let Some(base_addr) = (platform.map_exec_region)(64) else {
            return;
        };

        unsafe {
            // SAFETY: test mapping is writable and big enough for these stores.
            ptr::write_volatile(base_addr as *mut u32, 0x1111_1111);
            ptr::write_volatile((base_addr + 4) as *mut u32, 0x2222_2222);
        }

        patch_code_word(&platform, HostAddr::new(base_addr as u64), 0xAAAA_AAAA);
        patch_code_pair(
            &platform,
            HostAddr::new(base_addr as u64),
            0xBBBB_BBBB,
            HostAddr::new((base_addr + 4) as u64),
            0xCCCC_CCCC,
        );

        let first = unsafe {
            // SAFETY: reading from mapping initialized above.
            ptr::read_volatile(base_addr as *const u32)
        };
        let second = unsafe {
            // SAFETY: reading from mapping initialized above.
            ptr::read_volatile((base_addr + 4) as *const u32)
        };

        assert_eq!(first, 0xBBBB_BBBB);
        assert_eq!(second, 0xCCCC_CCCC);

        let ok = (platform.unmap_exec_region)(base_addr, 64);
        assert!(ok);
    }
}
