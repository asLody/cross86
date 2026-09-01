use core::sync::atomic::{AtomicUsize, Ordering};

use super::CodeHeapError;

/// Unmap callback stored per region so Drop can release OS memory
/// without needing access to the full CodeHeapPlatform.
type UnmapFn = fn(base_addr: usize, size_bytes: usize) -> bool;

const LINK_SIDE_DIVISOR: usize = 64;

#[derive(Debug)]
pub(super) struct Region {
    pub(super) base_addr: usize,
    pub(super) mapped_bytes: usize,
    pub(super) usable_bytes: usize,
    pub(super) watermark: AtomicUsize,
    side_base_addr: usize,
    side_bytes: usize,
    side_watermark: AtomicUsize,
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
        let side_bytes = align_up(usable_aligned.div_ceil(LINK_SIDE_DIVISOR).max(page), page)
            .ok_or(CodeHeapError::RegionAllocFailed {
                requested_bytes: usable_aligned,
            })?;
        let Some(mapped_bytes) = usable_aligned
            .checked_add(side_bytes)
            .and_then(|bytes| bytes.checked_add(page))
        else {
            return Err(CodeHeapError::RegionAllocFailed {
                requested_bytes: usable_aligned,
            });
        };
        let Some(base_addr) = (platform.map_exec_region)(mapped_bytes) else {
            return Err(CodeHeapError::RegionAllocFailed {
                requested_bytes: mapped_bytes,
            });
        };

        // Preserve the faulting boundary immediately after generated code.
        let guard_addr = base_addr.saturating_add(usable_aligned);
        let side_base_addr = guard_addr.saturating_add(page);
        (platform.protect_guard_page)(guard_addr, page);

        Ok(Self {
            base_addr,
            mapped_bytes,
            usable_bytes: usable_aligned,
            watermark: AtomicUsize::new(0),
            side_base_addr,
            side_bytes,
            side_watermark: AtomicUsize::new(0),
            generation,
            unmap_fn: platform.unmap_exec_region,
        })
    }

    pub(super) fn contains_code(&self, address: usize) -> bool {
        (self.base_addr..self.base_addr.saturating_add(self.usable_bytes)).contains(&address)
    }

    pub(super) fn reserve_link_slot(
        &self,
        source: usize,
        bytes: usize,
        alignment: usize,
        max_distance: usize,
    ) -> Option<usize> {
        let mut used = self.side_watermark.load(Ordering::Relaxed);
        loop {
            let start = align_up(used, alignment)?;
            let end = start.checked_add(bytes)?;
            if end > self.side_bytes {
                return None;
            }
            let address = self.side_base_addr.checked_add(start)?;
            if address.abs_diff(source) > max_distance {
                return None;
            }
            match self.side_watermark.compare_exchange_weak(
                used,
                end,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(address),
                Err(updated) => used = updated,
            }
        }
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
