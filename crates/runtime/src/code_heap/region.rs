use alloc::boxed::Box;
use alloc::vec::Vec;
use core::ptr;
use core::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};

use spin::RwLock;

use super::CodeHeapError;

type UnmapFn = fn(base_addr: usize, size_bytes: usize) -> bool;

#[derive(Debug)]
pub(super) struct SplitSlab {
    pub(super) base_addr: usize,
    pub(super) cursors: AtomicU64,
}

impl SplitSlab {
    pub(super) fn new(base_addr: usize, len_bytes: usize) -> Self {
        Self {
            base_addr,
            cursors: AtomicU64::new((len_bytes as u64) << 32),
        }
    }
}

#[derive(Debug)]
pub(super) struct Region {
    pub(super) base_addr: usize,
    pub(super) mapped_bytes: usize,
    pub(super) usable_bytes: usize,
    pub(super) watermark: AtomicUsize,
    pub(super) committed_end: AtomicUsize,
    pub(super) commit_lock: RwLock<()>,
    pub(super) active_slab: AtomicPtr<SplitSlab>,
    pub(super) slab_lock: RwLock<()>,
    pub(super) retired_slabs: RwLock<Vec<Box<SplitSlab>>>,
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
            active_slab: AtomicPtr::new(ptr::null_mut()),
            slab_lock: RwLock::new(()),
            retired_slabs: RwLock::new(Vec::new()),
            generation,
            unmap_fn: platform.unmap_exec_region,
        })
    }
}

impl Drop for Region {
    #[inline]
    fn drop(&mut self) {
        let active_slab = self.active_slab.swap(ptr::null_mut(), Ordering::AcqRel);
        if !active_slab.is_null() {
            let slab = unsafe { Box::from_raw(active_slab) };
            drop(slab);
        }
        self.retired_slabs.write().clear();
        let ok = (self.unmap_fn)(self.base_addr, self.mapped_bytes);
        debug_assert!(ok);
    }
}

use super::align_up;
