use alloc::boxed::Box;
use alloc::vec::Vec;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};

use spin::RwLock;

use super::{CodeHeapError, CodeRegionStubPool};

type UnmapFn = fn(base_addr: usize, size_bytes: usize) -> bool;

const STUB_POOL_MIN_BYTES: usize = 16 * 1024;
const STUB_POOL_DIVISOR: usize = 16;

pub(super) fn stub_pool_bytes_for(
    page: usize,
    usable_aligned: usize,
    min_code_bytes: usize,
    entry_align: usize,
) -> (usize, usize) {
    if page < 4096 || usable_aligned < page.saturating_mul(16) {
        return (0, 0);
    }
    let target = (usable_aligned / STUB_POOL_DIVISOR).max(STUB_POOL_MIN_BYTES);
    let Some(aligned) = align_up(target, page) else {
        return (0, 0);
    };
    let Some(watermark) = align_up(aligned, entry_align.max(1)) else {
        return (0, 0);
    };
    if aligned == 0
        || watermark > usable_aligned / 4
        || usable_aligned.saturating_sub(watermark) < min_code_bytes
    {
        return (0, 0);
    }
    (aligned, watermark)
}

pub(super) fn capacity_for_code_with_stub_pool(
    page: usize,
    min_code_bytes: usize,
    entry_align: usize,
) -> usize {
    if page < 4096 {
        return min_code_bytes;
    }
    let Some(code_aligned) = align_up(min_code_bytes, page) else {
        return min_code_bytes;
    };
    let est_stub = (code_aligned / (STUB_POOL_DIVISOR - 1)).max(STUB_POOL_MIN_BYTES);
    let Some(stub_aligned) = align_up(est_stub, page) else {
        return min_code_bytes;
    };
    let Some(base) = code_aligned.checked_add(stub_aligned) else {
        return min_code_bytes;
    };
    let candidate = base.max(page.saturating_mul(16));
    if stub_pool_bytes_for(page, candidate, min_code_bytes, entry_align).0 > 0 {
        return candidate;
    }
    if let Some(bumped) = candidate.checked_add(page)
        && stub_pool_bytes_for(page, bumped, min_code_bytes, entry_align).0 > 0
    {
        return bumped;
    }
    min_code_bytes
}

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
    pub(super) stub_pool_bytes: usize,
    pub(super) stub_pool_registered: AtomicBool,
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
        min_code_bytes: usize,
        entry_align: usize,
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

        let (stub_pool_bytes, initial_watermark) =
            stub_pool_bytes_for(page, usable_aligned, min_code_bytes, entry_align);
        if stub_pool_bytes > 0 && !(platform.commit_exec_range)(base_addr, stub_pool_bytes) {
            let _ = (platform.unmap_exec_region)(base_addr, mapped_bytes);
            return Err(CodeHeapError::RegionAllocFailed {
                requested_bytes: stub_pool_bytes,
            });
        }

        Ok(Self {
            base_addr,
            mapped_bytes,
            usable_bytes: usable_aligned,
            stub_pool_bytes,
            stub_pool_registered: AtomicBool::new(false),
            watermark: AtomicUsize::new(initial_watermark),
            committed_end: AtomicUsize::new(base_addr.saturating_add(stub_pool_bytes)),
            commit_lock: RwLock::new(()),
            active_slab: AtomicPtr::new(ptr::null_mut()),
            slab_lock: RwLock::new(()),
            retired_slabs: RwLock::new(Vec::new()),
            generation,
            unmap_fn: platform.unmap_exec_region,
        })
    }

    pub(super) fn stub_pool(&self) -> Option<CodeRegionStubPool> {
        let stub_len = u32::try_from(self.stub_pool_bytes).ok()?;
        if stub_len == 0 {
            return None;
        }
        Some(CodeRegionStubPool {
            region_start: self.base_addr as u64,
            region_end: self.base_addr.saturating_add(self.usable_bytes) as u64,
            stub_base: self.base_addr as u64,
            stub_len,
            generation: self.generation,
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
