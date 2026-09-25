use core::sync::atomic::AtomicUsize;

use spin::RwLock;

use super::CodeHeapError;

/// Unmap callback stored per region so Drop can release OS memory
/// without needing access to the full CodeHeapPlatform.
type UnmapFn = fn(base_addr: usize, size_bytes: usize) -> bool;

#[derive(Debug)]
pub(super) struct Region {
    pub(super) base_addr: usize,
    pub(super) mapped_bytes: usize,
    pub(super) usable_bytes: usize,
    pub(super) watermark: AtomicUsize,
    /// End address of the committed prefix `[base_addr, committed_end)`.
    /// Pages are committed once; recommitting a live code page is redundant
    /// and fails on Wine's Darwin MAP_JIT views.
    pub(super) committed_end: AtomicUsize,
    /// Serializes growth of the committed prefix.
    pub(super) commit_lock: RwLock<()>,
    pub(super) generation: u64,
    unmap_fn: UnmapFn,
}

impl Region {
    pub(super) fn new(
        platform: &super::CodeHeapPlatform,
        usable_bytes: usize,
        generation: u64,
    ) -> Result<Self, CodeHeapError> {
        let page = (platform.page_size)();
        if page == 0 || !page.is_power_of_two() {
            return Err(CodeHeapError::RegionAllocFailed {
                requested_bytes: usable_bytes,
            });
        }

        let Some(usable_aligned) = align_up(usable_bytes, page) else {
            return Err(CodeHeapError::RegionAllocFailed {
                requested_bytes: usable_bytes,
            });
        };
        let Some(mapped_bytes) = usable_aligned.checked_add(page) else {
            return Err(CodeHeapError::RegionAllocFailed {
                requested_bytes: usable_aligned,
            });
        };
        let Some(base_addr) = (platform.map_exec_region)(mapped_bytes) else {
            return Err(CodeHeapError::RegionAllocFailed {
                requested_bytes: mapped_bytes,
            });
        };

        let guard_addr = base_addr.saturating_add(usable_aligned);
        (platform.protect_guard_page)(guard_addr, page);

        Ok(Self {
            base_addr,
            mapped_bytes,
            usable_bytes: usable_aligned,
            watermark: AtomicUsize::new(0),
            committed_end: AtomicUsize::new(base_addr),
            commit_lock: RwLock::new(()),
            generation,
            unmap_fn: platform.unmap_exec_region,
        })
    }
}

impl Drop for Region {
    #[inline]
    fn drop(&mut self) {
        let ok = (self.unmap_fn)(self.base_addr, self.mapped_bytes);
        debug_assert!(ok);
    }
}

use super::align_up;
