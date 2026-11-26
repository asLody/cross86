#[cfg(all(
    target_arch = "aarch64",
    not(any(target_os = "macos", target_os = "ios"))
))]
use core::arch::asm;
use core::ptr;
use core::sync::atomic::AtomicUsize;
#[cfg(any(target_os = "macos", target_os = "ios"))]
use core::sync::atomic::{AtomicU8, Ordering};
#[cfg(all(
    target_arch = "aarch64",
    not(any(target_os = "macos", target_os = "ios"))
))]
use core::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};

#[cfg(windows)]
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, VirtualAlloc,
    VirtualFree, VirtualProtect,
};
#[cfg(windows)]
use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

use crate::code_heap::CodeHeapPlatform;

#[cfg(not(any(unix, windows)))]
compile_error!("backend-aarch64 native platform is only implemented for unix/windows targets");

/// Build a `CodeHeapPlatform` vtable using the host OS primitives
/// (mmap/VirtualAlloc, icache sync, write-window toggling).
#[must_use]
pub fn native_platform() -> CodeHeapPlatform {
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

// ---------------------------------------------------------------------------
// map / unmap
// ---------------------------------------------------------------------------

#[cfg(all(unix, not(any(target_os = "macos", target_os = "ios"))))]
fn map_exec_region(size_bytes: usize) -> Option<usize> {
    unsafe {
        // SAFETY: mmap with validated size, anonymous private RWX mapping.
        let ptr = libc::mmap(
            ptr::null_mut(),
            size_bytes,
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        );
        if ptr == libc::MAP_FAILED {
            None
        } else {
            Some(ptr as usize)
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn map_exec_region(size_bytes: usize) -> Option<usize> {
    unsafe {
        // SAFETY: MAP_JIT mapping on Apple platforms for JIT code pages.
        let ptr = libc::mmap(
            ptr::null_mut(),
            size_bytes,
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
            -1,
            0,
        );
        if ptr == libc::MAP_FAILED {
            None
        } else {
            Some(ptr as usize)
        }
    }
}

#[cfg(windows)]
fn map_exec_region(size_bytes: usize) -> Option<usize> {
    unsafe {
        // SAFETY: VirtualAlloc with commit+reserve for one private RWX region.
        let ptr = VirtualAlloc(
            ptr::null_mut(),
            size_bytes,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_EXECUTE_READWRITE,
        );
        if ptr.is_null() {
            None
        } else {
            Some(ptr as usize)
        }
    }
}

#[cfg(not(any(unix, windows)))]
fn map_exec_region(_size_bytes: usize) -> Option<usize> {
    None
}

#[cfg(unix)]
fn unmap_exec_region(base_addr: usize, size_bytes: usize) -> bool {
    unsafe {
        // SAFETY: pointer/size comes from successful mmap.
        libc::munmap(base_addr as *mut _, size_bytes) == 0
    }
}

#[cfg(windows)]
fn unmap_exec_region(base_addr: usize, _size_bytes: usize) -> bool {
    unsafe {
        // SAFETY: pointer comes from successful VirtualAlloc.
        VirtualFree(base_addr as *mut _, 0, MEM_RELEASE) != 0
    }
}

#[cfg(not(any(unix, windows)))]
fn unmap_exec_region(_base_addr: usize, _size_bytes: usize) -> bool {
    true
}

// ---------------------------------------------------------------------------
// guard page
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn protect_guard_page(addr: usize, len: usize) {
    unsafe {
        // SAFETY: caller provides a valid mapped page range.
        let result = libc::mprotect(addr as *mut _, len, libc::PROT_NONE);
        debug_assert_eq!(result, 0);
    }
}

#[cfg(windows)]
fn protect_guard_page(addr: usize, len: usize) {
    unsafe {
        // SAFETY: caller provides a valid mapped page range.
        let mut old: u32 = 0;
        let result = VirtualProtect(addr as *mut _, len, PAGE_NOACCESS, &mut old);
        debug_assert_ne!(result, 0);
    }
}

#[cfg(not(any(unix, windows)))]
fn protect_guard_page(_addr: usize, _len: usize) {}

// ---------------------------------------------------------------------------
// page size
// ---------------------------------------------------------------------------

fn page_size() -> usize {
    static CACHED: AtomicUsize = AtomicUsize::new(0);
    let cached = CACHED.load(core::sync::atomic::Ordering::Relaxed);
    if cached != 0 {
        return cached;
    }
    let detected = detect_page_size();
    CACHED.store(detected, core::sync::atomic::Ordering::Relaxed);
    detected
}

fn detect_page_size() -> usize {
    #[cfg(unix)]
    {
        let size = unsafe {
            // SAFETY: querying process page size.
            libc::sysconf(libc::_SC_PAGESIZE)
        };
        if size > 0 {
            return size as usize;
        }
    }

    #[cfg(windows)]
    {
        let mut info = unsafe {
            // SAFETY: zeroed POD struct initialization.
            core::mem::zeroed::<SYSTEM_INFO>()
        };
        unsafe {
            // SAFETY: writes system information into provided struct.
            GetSystemInfo(&mut info);
        }
        if info.dwPageSize != 0 {
            return info.dwPageSize as usize;
        }
    }

    4096
}

// ---------------------------------------------------------------------------
// write window (macOS W^X toggling)
// ---------------------------------------------------------------------------

#[cfg(any(target_os = "macos", target_os = "ios"))]
unsafe extern "C" {
    fn pthread_jit_write_protect_supported_np() -> libc::c_int;
    fn pthread_jit_write_protect_np(enabled: libc::c_int);
    fn sys_icache_invalidate(start: *const core::ffi::c_void, len: usize);
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn jit_write_protect_supported() -> bool {
    // 0 = unknown, 1 = unsupported, 2 = supported
    static CACHED: AtomicU8 = AtomicU8::new(0);

    match CACHED.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let supported = unsafe {
                // SAFETY: readonly capability query.
                pthread_jit_write_protect_supported_np() != 0
            };
            CACHED.store(if supported { 2 } else { 1 }, Ordering::Relaxed);
            supported
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn begin_write_window() {
    if jit_write_protect_supported() {
        unsafe {
            // SAFETY: Apple JIT API toggles per-thread write protection.
            pthread_jit_write_protect_np(0);
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn end_write_window() {
    if jit_write_protect_supported() {
        unsafe {
            // SAFETY: Re-enable write protection after writing JIT words.
            pthread_jit_write_protect_np(1);
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn begin_write_window() {}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn end_write_window() {}

// ---------------------------------------------------------------------------
// icache sync
// ---------------------------------------------------------------------------

fn sync_instruction_visibility(addr: usize, len_bytes: usize) {
    if len_bytes == 0 {
        return;
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        unsafe {
            // SAFETY: range belongs to a mapped executable region.
            sys_icache_invalidate(addr as *const core::ffi::c_void, len_bytes);
        }
    }

    #[cfg(all(
        target_arch = "aarch64",
        not(any(target_os = "macos", target_os = "ios"))
    ))]
    {
        let end = addr.saturating_add(len_bytes);
        sync_icache_range(addr, end);
    }

    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        all(
            target_arch = "aarch64",
            not(any(target_os = "macos", target_os = "ios"))
        )
    )))]
    {
        let _ = addr;
    }
}

#[cfg(all(
    target_arch = "aarch64",
    not(any(target_os = "macos", target_os = "ios"))
))]
fn sync_icache_range(start_addr: usize, end_addr: usize) {
    if end_addr <= start_addr {
        return;
    }

    let (dcache_line, icache_line, idc, dic) = cache_line_info();
    if !idc {
        let mut daddr = align_down(start_addr, dcache_line);
        while daddr < end_addr {
            unsafe {
                asm!("dc cvau, {addr}", addr = in(reg) daddr, options(nostack, preserves_flags));
            }
            daddr = daddr.saturating_add(dcache_line);
        }
    }
    unsafe {
        asm!("dsb ish", options(nostack, preserves_flags));
    }

    if !dic {
        let mut iaddr = align_down(start_addr, icache_line);
        while iaddr < end_addr {
            unsafe {
                asm!("ic ivau, {addr}", addr = in(reg) iaddr, options(nostack, preserves_flags));
            }
            iaddr = iaddr.saturating_add(icache_line);
        }
        unsafe {
            asm!("dsb ish", options(nostack, preserves_flags));
        }
    }
    unsafe {
        asm!("isb", options(nostack, preserves_flags));
    }
}

#[cfg(all(
    target_arch = "aarch64",
    not(any(target_os = "macos", target_os = "ios"))
))]
fn cache_line_info() -> (usize, usize, bool, bool) {
    static CACHE_LINE_INFO: AtomicU32 = AtomicU32::new(0);

    let packed = CACHE_LINE_INFO.load(AtomicOrdering::Relaxed);
    if packed != 0 {
        let dcache = ((packed >> 16) & 0x3FFF) as usize;
        let icache = (packed & 0xFFFF) as usize;
        let idc = (packed & (1 << 30)) != 0;
        let dic = (packed & (1 << 31)) != 0;
        return (dcache, icache, idc, dic);
    }

    let ctr_el0: u64;
    unsafe {
        asm!("mrs {out}, ctr_el0", out = out(reg) ctr_el0, options(nostack, preserves_flags));
    }

    let dcache_shift = ((ctr_el0 >> 16) & 0xF) as usize;
    let icache_shift = (ctr_el0 & 0xF) as usize;
    let dcache = 4usize << dcache_shift;
    let icache = 4usize << icache_shift;
    let idc = ((ctr_el0 >> 28) & 1) != 0;
    let dic = ((ctr_el0 >> 29) & 1) != 0;
    let packed = ((dcache as u32 & 0x3FFF) << 16)
        | (icache as u32 & 0xFFFF)
        | (u32::from(idc) << 30)
        | (u32::from(dic) << 31);
    CACHE_LINE_INFO.store(packed.max(1), AtomicOrdering::Relaxed);
    (dcache, icache, idc, dic)
}

#[cfg(all(
    target_arch = "aarch64",
    not(any(target_os = "macos", target_os = "ios"))
))]
fn align_down(addr: usize, line: usize) -> usize {
    addr & !(line.saturating_sub(1))
}
