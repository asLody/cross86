use core::arch::asm;
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicU32, Ordering};

use runtime::code::CodeHeapPlatform;

use runtime::memory::{MemoryPerms, SmcPageProtection, SmcPlatform};

use crate::{abi, hostcalls};

#[must_use]
pub fn linux_code_heap_platform() -> CodeHeapPlatform {
    CodeHeapPlatform {
        page_size,
        map_exec_region,
        commit_exec_range: |_, _| true,
        unmap_exec_region,
        protect_guard_page,
        begin_write_window,
        end_write_window,
        sync_instruction_visibility,
    }
}

#[must_use]
pub fn linux_smc_platform() -> SmcPlatform {
    SmcPlatform {
        page_size,
        protect_page: protect_smc_page,
        restore_page: restore_smc_page,
    }
}

fn page_size() -> usize {
    hostcalls::page_size() as usize
}

const HUGE_PAGE_BYTES: usize = 2 * 1024 * 1024;

fn map_exec_region(size_bytes: usize) -> Option<usize> {
    let prot = abi::PROT_READ | abi::PROT_WRITE | abi::PROT_EXEC;
    let flags = abi::MAP_PRIVATE | abi::MAP_ANON;
    let page = page_size();
    if page.is_power_of_two()
        && size_bytes >= HUGE_PAGE_BYTES
        && size_bytes & (page - 1) == 0
        && let Some(reserve_bytes) = size_bytes.checked_add(HUGE_PAGE_BYTES)
        && let Ok(raw_ptr) = hostcalls::mmap(ptr::null_mut(), reserve_bytes, prot, flags, -1, 0)
    {
        let raw = raw_ptr as usize;
        let aligned = (raw + (HUGE_PAGE_BYTES - 1)) & !(HUGE_PAGE_BYTES - 1);
        let prefix = aligned - raw;
        if prefix != 0 && hostcalls::munmap(raw as *mut c_void, prefix).is_err() {
            let _ = hostcalls::munmap(raw as *mut c_void, reserve_bytes);
        } else {
            let end = aligned + size_bytes;
            let raw_end = raw + reserve_bytes;
            if raw_end > end && hostcalls::munmap(end as *mut c_void, raw_end - end).is_err() {
                let _ = hostcalls::munmap(aligned as *mut c_void, raw_end - aligned);
            } else {
                let huge_len = size_bytes & !(HUGE_PAGE_BYTES - 1);
                if huge_len != 0 {
                    let _ =
                        hostcalls::madvise(aligned as *mut c_void, huge_len, abi::MADV_HUGEPAGE);
                }
                return Some(aligned);
            }
        }
    }
    hostcalls::mmap(ptr::null_mut(), size_bytes, prot, flags, -1, 0)
        .ok()
        .map(|ptr| ptr as usize)
}

fn unmap_exec_region(base_addr: usize, size_bytes: usize) -> bool {
    hostcalls::munmap(base_addr as *mut c_void, size_bytes).is_ok()
}

fn protect_guard_page(addr: usize, len: usize) {
    let _ = hostcalls::mprotect(addr as *mut c_void, len, abi::PROT_NONE);
}

fn protect_smc_page(addr: usize, len: usize, perms: MemoryPerms) -> Option<SmcPageProtection> {
    let guarded = smc_mprotect_bits(perms, false);
    hostcalls::mprotect(addr as *mut c_void, len, guarded).ok()?;
    Some(SmcPageProtection {
        original: smc_mprotect_bits(perms, true) as u32,
        guarded: guarded as u32,
    })
}

fn restore_smc_page(addr: usize, len: usize, protection: SmcPageProtection) -> bool {
    hostcalls::mprotect(addr as *mut c_void, len, protection.original as i32).is_ok()
}

fn smc_mprotect_bits(perms: MemoryPerms, include_write: bool) -> i32 {
    let mut prot = 0;
    if perms.contains(MemoryPerms::READ) {
        prot |= abi::PROT_READ;
    }
    if include_write && perms.contains(MemoryPerms::WRITE) {
        prot |= abi::PROT_WRITE;
    }
    if perms.contains(MemoryPerms::EXEC) {
        prot |= abi::PROT_EXEC;
    }
    prot
}

fn begin_write_window() {}

fn end_write_window() {}

pub(crate) fn sync_instruction_visibility(addr: usize, len_bytes: usize) {
    if len_bytes == 0 {
        return;
    }

    sync_icache_range(addr, addr.saturating_add(len_bytes));
}

fn sync_icache_range(start_addr: usize, end_addr: usize) {
    if end_addr <= start_addr {
        return;
    }

    let geometry = cache_geometry();

    // Some virtualized hosts report IDC even though executable mappings still
    // require an explicit clean after self-modification. Always clean the
    // written range before invalidating instructions.
    let mut daddr = align_down(start_addr, geometry.dcache_line);
    while daddr < end_addr {
        unsafe {
            // SAFETY: cache maintenance targets the freshly written executable range.
            asm!("dc cvau, {addr}", addr = in(reg) daddr, options(nostack, preserves_flags));
        }
        daddr = daddr.saturating_add(geometry.dcache_line);
    }
    unsafe {
        asm!("dsb ish", options(nostack, preserves_flags));
    }

    if !geometry.dic {
        let mut iaddr = align_down(start_addr, geometry.icache_line);
        while iaddr < end_addr {
            unsafe {
                asm!("ic ivau, {addr}", addr = in(reg) iaddr, options(nostack, preserves_flags));
            }
            iaddr = iaddr.saturating_add(geometry.icache_line);
        }
        unsafe {
            asm!("dsb ish", options(nostack, preserves_flags));
        }
    }
    unsafe {
        asm!("isb", options(nostack, preserves_flags));
    }
}

#[derive(Copy, Clone)]
struct CacheGeometry {
    dcache_line: usize,
    icache_line: usize,
    dic: bool,
}

fn cache_geometry() -> CacheGeometry {
    const DIC_FLAG: u32 = 1 << 14;
    static CACHE_GEOMETRY: AtomicU32 = AtomicU32::new(0);

    let unpack = |packed: u32| CacheGeometry {
        dcache_line: (packed >> 16) as usize,
        icache_line: (packed & 0x3FFF) as usize,
        dic: packed & DIC_FLAG != 0,
    };

    let packed = CACHE_GEOMETRY.load(Ordering::Relaxed);
    if packed != 0 {
        return unpack(packed);
    }

    let ctr_el0: u64;
    unsafe {
        // SAFETY: read-only access to CTR_EL0.
        asm!("mrs {out}, ctr_el0", out = out(reg) ctr_el0, options(nostack, preserves_flags));
    }

    let dcache_shift = ((ctr_el0 >> 16) & 0xF) as usize;
    let icache_shift = (ctr_el0 & 0xF) as usize;
    let mut packed = (((4u32) << dcache_shift) << 16) | ((4u32) << icache_shift);
    if (ctr_el0 >> 29) & 1 != 0 {
        packed |= DIC_FLAG;
    }
    CACHE_GEOMETRY.store(packed, Ordering::Relaxed);
    unpack(packed)
}

fn align_down(addr: usize, line: usize) -> usize {
    addr & !(line.saturating_sub(1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use runtime::code::{CodeHeap, CodeHeapConfig};
    #[cfg(target_arch = "aarch64")]
    use runtime::code::{HostAddr, patch_code_word};

    #[test]
    fn page_size_is_non_zero() {
        let platform = linux_code_heap_platform();
        assert!((platform.page_size)() >= 4096);
    }

    #[test]
    fn exec_region_maps_and_unmaps() {
        let platform = linux_code_heap_platform();
        let size = (platform.page_size)() * 2;
        let base = (platform.map_exec_region)(size)
            .unwrap_or_else(|| panic!("exec region mapping failed"));

        unsafe {
            // SAFETY: base/size comes from a successful executable mapping above.
            let bytes = core::slice::from_raw_parts_mut(base as *mut u8, size);
            bytes[0] = 0xAA;
            bytes[size - 1] = 0x55;
        }

        assert!((platform.unmap_exec_region)(base, size));
    }

    #[test]
    fn code_heap_publishes_with_linux_platform() {
        let heap = CodeHeap::new(CodeHeapConfig::default(), linux_code_heap_platform());
        let entry = heap
            .publish(&[0xD65F03C0])
            .unwrap_or_else(|err| panic!("publish failed: {err:?}"));
        assert_ne!(entry.entry.get(), 0);
        assert_eq!(entry.len_bytes, 4);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn patched_code_is_immediately_executable() {
        const MOV_W0_1: u32 = 0x5280_0020;
        const MOV_W0_2: u32 = 0x5280_0040;
        const RET: u32 = 0xD65F_03C0;

        let platform = linux_code_heap_platform();
        let heap = CodeHeap::new(CodeHeapConfig::default(), platform);
        let entry = heap
            .publish(&[MOV_W0_1, RET])
            .unwrap_or_else(|err| panic!("publish failed: {err:?}"));
        let function: extern "C" fn() -> u32 =
            unsafe { core::mem::transmute(entry.entry.get() as usize) };

        assert_eq!(function(), 1);
        patch_code_word(&platform, HostAddr::new(entry.entry.get()), MOV_W0_2);
        assert_eq!(function(), 2);
    }
}
