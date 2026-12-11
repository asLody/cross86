use core::arch::asm;
use core::ffi::{c_char, c_void};
use core::ptr;
#[cfg(not(test))]
use core::sync::atomic::{AtomicPtr, Ordering};

use runtime::code::CodeHeapPlatform;
use runtime::memory::{MemoryPerms, SmcPageProtection, SmcPlatform};

use crate::abi::{Handle, MemoryBasicInformation, NativeContext, NtStatus, Wow64Context};

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_RELEASE: u32 = 0x8000;
const MEM_TOP_DOWN: u32 = 0x10_0000;
pub const PAGE_NOACCESS: u32 = 0x01;
pub const PAGE_READONLY: u32 = 0x02;
pub const PAGE_READWRITE: u32 = 0x04;
pub const PAGE_WRITECOPY: u32 = 0x08;
pub const PAGE_EXECUTE: u32 = 0x10;
pub const PAGE_EXECUTE_READ: u32 = 0x20;
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;
pub const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
pub const PAGE_GUARD: u32 = 0x100;

const CURRENT_PROCESS: Handle = usize::MAX as Handle;
const CURRENT_THREAD: Handle = (usize::MAX - 1) as Handle;
const MEMORY_BASIC_INFORMATION: u32 = 0;
const PROCESS_FEX_HARDWARE_TSO: u32 = 2000;

type UnixCallDispatcher = unsafe extern "C" fn(u64, u32, *mut c_void) -> u64;

#[cfg(not(test))]
static PROCESS_HEAP: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());

#[repr(C)]
struct ListEntry {
    next: *mut ListEntry,
    previous: *mut ListEntry,
}

#[repr(C)]
struct UnicodeString {
    length: u16,
    maximum_length: u16,
    buffer: *const u16,
}

#[repr(C)]
struct ClientId {
    process: Handle,
    thread: Handle,
}

#[repr(C)]
struct ThreadBasicInformation {
    exit_status: NtStatus,
    teb_base: *mut c_void,
    client_id: ClientId,
    affinity_mask: usize,
    priority: i32,
    base_priority: i32,
}

#[inline]
pub fn current_teb() -> *mut u8 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let teb: *mut u8;
        asm!("mov {teb}, x18", teb = out(reg) teb, options(nomem, nostack, preserves_flags));
        teb
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        ptr::null_mut()
    }
}

pub fn wow_teb() -> u64 {
    let teb = current_teb();
    if teb.is_null() {
        return 0;
    }
    let offset = unsafe { teb.add(0x180c).cast::<i32>().read_unaligned() };
    teb.wrapping_offset(offset as isize) as u64
}

#[cfg(not(test))]
pub fn heap_alloc(size: usize) -> *mut u8 {
    let heap = process_heap();
    unsafe { RtlAllocateHeap(heap, 0, size.max(1)).cast() }
}

#[cfg(not(test))]
pub unsafe fn heap_free(address: *mut u8) {
    if !address.is_null() {
        unsafe {
            RtlFreeHeap(process_heap(), 0, address.cast());
        }
    }
}

pub fn terminate_process(status: u32) -> ! {
    unsafe {
        NtTerminateProcess(CURRENT_PROCESS, status as i32);
    }
    loop {
        core::hint::spin_loop();
    }
}

pub fn debug_print(message: &str) {
    let module = ntdll_module();
    let output = if module.is_null() {
        ptr::null_mut()
    } else {
        unsafe { RtlFindExportedRoutineByName(module, c"__wine_dbg_output".as_ptr()) }
    };
    if !output.is_null() {
        let output: unsafe extern "C" fn(*const u8) -> i32 =
            unsafe { core::mem::transmute(output) };
        let mut line = alloc::format!("cross86: {message}\n").into_bytes();
        // Keep the native output call terminated even if an error contains NUL.
        for byte in &mut line {
            if *byte == 0 {
                *byte = b'?';
            }
        }
        line.push(0);
        unsafe {
            output(line.as_ptr());
        }
    } else {
        let length = message.len().min(i32::MAX as usize) as i32;
        unsafe {
            DbgPrint(c"cross86: %.*s\n".as_ptr(), length, message.as_ptr());
        }
    }
}

pub fn set_unix_env_if_unset(name: &core::ffi::CStr, value: &core::ffi::CStr) {
    const STATUS_VARIABLE_NOT_FOUND: i32 = 0xc000_0100_u32 as i32;
    let module = ntdll_module();
    if module.is_null() {
        return;
    }
    let set_addr = unsafe { RtlFindExportedRoutineByName(module, c"__wine_set_unix_env".as_ptr()) };
    if set_addr.is_null() {
        return;
    }
    let get_addr = unsafe { RtlFindExportedRoutineByName(module, c"__wine_get_unix_env".as_ptr()) };
    if !get_addr.is_null() {
        let get_env: unsafe extern "C" fn(*const core::ffi::c_char, *mut u8, u32) -> i32 =
            unsafe { core::mem::transmute(get_addr) };
        let mut buffer = [0_u8; 64];
        let status = unsafe { get_env(name.as_ptr(), buffer.as_mut_ptr(), buffer.len() as u32) };
        if status != STATUS_VARIABLE_NOT_FOUND {
            return;
        }
    }
    let set_env: unsafe extern "C" fn(*const core::ffi::c_char, *const core::ffi::c_char) -> i32 =
        unsafe { core::mem::transmute(set_addr) };
    unsafe {
        set_env(name.as_ptr(), value.as_ptr());
    }
}

pub fn allocate(size: usize, protection: u32) -> Option<usize> {
    let mut address = ptr::null_mut();
    let mut region_size = size;
    let status = unsafe {
        NtAllocateVirtualMemory(
            CURRENT_PROCESS,
            &mut address,
            0,
            &mut region_size,
            MEM_RESERVE | MEM_COMMIT | MEM_TOP_DOWN,
            protection,
        )
    };
    if status < 0 {
        return None;
    }
    // Native translation memory must not consume the guest's 32-bit address space.
    if address as usize <= u32::MAX as usize {
        free(address as usize);
        return None;
    }
    Some(address as usize)
}

pub fn reserve(size: usize) -> Result<*mut c_void, NtStatus> {
    let mut address = ptr::null_mut();
    let mut region_size = size;
    let status = unsafe {
        NtAllocateVirtualMemory(
            CURRENT_PROCESS,
            &mut address,
            0,
            &mut region_size,
            MEM_RESERVE | MEM_TOP_DOWN,
            PAGE_NOACCESS,
        )
    };
    if status < 0 {
        return Err(status);
    }
    if address as usize <= u32::MAX as usize {
        free(address as usize);
        return Err(crate::abi::STATUS_UNSUCCESSFUL);
    }
    Ok(address)
}

pub fn commit(address: *mut c_void, size: usize, protection: u32) -> Result<(), NtStatus> {
    let mut base = address;
    let mut region_size = size;
    let status = unsafe {
        NtAllocateVirtualMemory(
            CURRENT_PROCESS,
            &mut base,
            0,
            &mut region_size,
            MEM_COMMIT,
            protection,
        )
    };
    if status < 0 { Err(status) } else { Ok(()) }
}

pub fn allocate_bop() -> Option<usize> {
    let mut address = ptr::null_mut();
    let mut region_size = 4;
    let status = unsafe {
        NtAllocateVirtualMemory(
            CURRENT_PROCESS,
            &mut address,
            (1_u64 << 31) - 1,
            &mut region_size,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_EXECUTE_READWRITE,
        )
    };
    (status >= 0 && address as usize <= u32::MAX as usize).then_some(address as usize)
}

pub fn free(address: usize) -> bool {
    let mut address = address as *mut c_void;
    let mut size = 0;
    unsafe { NtFreeVirtualMemory(CURRENT_PROCESS, &mut address, &mut size, MEM_RELEASE) >= 0 }
}

pub fn protect(address: usize, size: usize, protection: u32) -> Result<u32, NtStatus> {
    let mut address = address as *mut c_void;
    let mut size = size;
    let mut old = 0;
    let status = unsafe {
        NtProtectVirtualMemory(
            CURRENT_PROCESS,
            &mut address,
            &mut size,
            protection,
            &mut old,
        )
    };
    if status < 0 {
        Err(status)
    } else {
        let start = address as u64;
        let end = start.saturating_add(size as u64);
        if start < end {
            crate::memory::invalidate_permission_cache(Some((start, end)));
        }
        Ok(old)
    }
}

pub fn query(address: u64) -> Result<MemoryBasicInformation, NtStatus> {
    let mut info = unsafe { core::mem::zeroed() };
    let mut returned = 0;
    let status = unsafe {
        NtQueryVirtualMemory(
            CURRENT_PROCESS,
            address as *const c_void,
            MEMORY_BASIC_INFORMATION,
            (&mut info as *mut MemoryBasicInformation).cast(),
            core::mem::size_of::<MemoryBasicInformation>(),
            &mut returned,
        )
    };
    if status < 0 { Err(status) } else { Ok(info) }
}

pub fn is_writable_memory(address: u64) -> bool {
    crate::memory::cached_memory_perms(address)
        .is_ok_and(|perms| perms.contains(MemoryPerms::WRITE))
}

pub fn delay(milliseconds: u32) {
    let interval = -i64::from(milliseconds).saturating_mul(10_000);
    unsafe {
        NtDelayExecution(0, &interval);
    }
}

pub fn read_memory(address: u64, bytes: &mut [u8]) -> Result<(), NtStatus> {
    let mut read = 0;
    let status = unsafe {
        NtReadVirtualMemory(
            CURRENT_PROCESS,
            address as *const c_void,
            bytes.as_mut_ptr().cast(),
            bytes.len(),
            &mut read,
        )
    };
    if status < 0 || read != bytes.len() {
        Err(if status < 0 { status } else { -1 })
    } else {
        Ok(())
    }
}

pub fn write_memory(address: u64, bytes: &[u8]) -> Result<(), NtStatus> {
    let mut written = 0;
    let status = unsafe {
        NtWriteVirtualMemory(
            CURRENT_PROCESS,
            address as *mut c_void,
            bytes.as_ptr().cast(),
            bytes.len(),
            &mut written,
        )
    };
    if status < 0 || written != bytes.len() {
        Err(if status < 0 { status } else { -1 })
    } else {
        Ok(())
    }
}

pub fn flush_instruction_cache(address: usize, size: usize) {
    unsafe {
        NtFlushInstructionCache(CURRENT_PROCESS, address as *const c_void, size);
    }
}

pub fn enable_hardware_tso() -> bool {
    let enabled = 1_u32;
    unsafe {
        NtSetInformationProcess(
            CURRENT_PROCESS,
            PROCESS_FEX_HARDWARE_TSO,
            (&enabled as *const u32).cast(),
            core::mem::size_of::<u32>() as u32,
        ) >= 0
    }
}

pub unsafe fn continue_execution(context: *mut NativeContext) -> ! {
    unsafe {
        NtContinue(context, 0);
    }
    loop {
        core::hint::spin_loop();
    }
}

pub fn current_cpu_area() -> Option<&'static mut Wow64Context> {
    let mut area = ptr::null_mut();
    let status = unsafe { RtlWow64GetCurrentCpuArea(ptr::null_mut(), &mut area, ptr::null_mut()) };
    (status >= 0).then(|| unsafe { &mut *area.cast::<Wow64Context>() })
}

pub fn get_thread_context(thread: Handle, context: &mut Wow64Context) -> NtStatus {
    unsafe { RtlWow64GetThreadContext(thread, context) }
}

pub fn set_thread_context(thread: Handle, context: &Wow64Context) -> NtStatus {
    unsafe { RtlWow64SetThreadContext(thread, context) }
}

pub fn current_thread_id() -> usize {
    const TEB_CLIENT_ID_THREAD_OFFSET: usize = 0x48;
    let teb = current_teb();
    if teb.is_null() {
        return 0;
    }
    unsafe { teb.add(TEB_CLIENT_ID_THREAD_OFFSET).cast::<usize>().read() }
}

pub fn is_current_thread(thread: Handle) -> bool {
    thread_id(thread).is_ok_and(|id| id == current_thread_id())
}

pub(crate) fn is_current_process(handle: u32) -> bool {
    let handle = handle as i32 as isize as Handle;
    handle == CURRENT_PROCESS || unsafe { RtlIsCurrentProcess(handle) != 0 }
}

pub fn thread_id(thread: Handle) -> Result<usize, NtStatus> {
    let mut info: ThreadBasicInformation = unsafe { core::mem::zeroed() };
    let status = unsafe {
        NtQueryInformationThread(
            thread,
            0,
            (&mut info as *mut ThreadBasicInformation).cast(),
            core::mem::size_of::<ThreadBasicInformation>() as u32,
            ptr::null_mut(),
        )
    };
    if status < 0 {
        Err(status)
    } else {
        Ok(info.client_id.thread as usize)
    }
}

pub(crate) struct ThreadHandle(usize);

impl ThreadHandle {
    pub(crate) fn current() -> Option<Self> {
        const SYNCHRONIZE: u32 = 0x0010_0000;
        let mut handle = ptr::null_mut();
        let status = unsafe {
            NtDuplicateObject(
                CURRENT_PROCESS,
                CURRENT_THREAD,
                CURRENT_PROCESS,
                &mut handle,
                SYNCHRONIZE,
                0,
                0,
            )
        };
        (status >= 0 && !handle.is_null()).then_some(Self(handle as usize))
    }

    pub(crate) fn has_exited(&self, timeout: i64) -> bool {
        unsafe { NtWaitForSingleObject(self.0 as Handle, 0, &timeout) == 0 }
    }
}

impl Drop for ThreadHandle {
    fn drop(&mut self) {
        unsafe { NtClose(self.0 as Handle) };
    }
}

pub fn suspend_thread(thread: Handle, count: *mut u32) -> NtStatus {
    unsafe { NtSuspendThread(thread, count) }
}

pub fn pending_cross_process_items() {
    unsafe {
        Wow64ProcessPendingCrossProcessItems();
    }
}

pub fn system_service(number: u32, args: *const u32) -> u32 {
    unsafe { Wow64SystemServiceEx(number, args) }
}

pub fn ntdll_x86_module() -> *mut c_void {
    #[repr(C)]
    struct SystemDllInitBlock {
        version: u32,
        unknown1: [u32; 3],
        unknown2: u64,
        p_ldr_initialize_thunk: u64,
        p_ki_user_exception_dispatcher: u64,
        p_ki_user_apc_dispatcher: u64,
        p_ki_user_callback_dispatcher: u64,
        p_rtl_user_thread_start: u64,
        p_rtl_p_query_process_debug_information_remote: u64,
        ntdll_handle: u64,
    }

    let module = ntdll_module();
    if module.is_null() {
        return ptr::null_mut();
    }
    let block = find_export(module, c"LdrSystemDllInitBlock");
    if block.is_null() {
        return ptr::null_mut();
    }
    let handle = unsafe { (*block.cast::<SystemDllInitBlock>()).ntdll_handle };
    handle as usize as *mut c_void
}

pub fn find_export(module: *mut c_void, name: &core::ffi::CStr) -> *mut c_void {
    if module.is_null() {
        return ptr::null_mut();
    }
    unsafe { RtlFindExportedRoutineByName(module, name.as_ptr()) }
}

pub fn unix_call_dispatcher() -> Option<UnixCallDispatcher> {
    let module = ntdll_module();
    if module.is_null() {
        return None;
    }
    let symbol = unsafe {
        RtlFindExportedRoutineByName(module, b"__wine_unix_call_dispatcher\0".as_ptr().cast())
    };
    if symbol.is_null() {
        return None;
    }
    let dispatcher = unsafe { symbol.cast::<UnixCallDispatcher>().read() };
    Some(dispatcher)
}

#[must_use]
pub fn code_heap_platform() -> CodeHeapPlatform {
    CodeHeapPlatform {
        page_size: || 4096,
        map_exec_region: |size| allocate(size, PAGE_EXECUTE_READWRITE),
        commit_exec_range: |_, _| true,
        unmap_exec_region: |address, _| free(address),
        protect_guard_page: |address, size| {
            let _ = protect(address, size, PAGE_NOACCESS);
        },
        begin_write_window: || {},
        end_write_window: || {},
        sync_instruction_visibility: flush_instruction_cache,
    }
}

#[must_use]
pub fn smc_platform() -> SmcPlatform {
    SmcPlatform {
        page_size: || 4096,
        protect_page: |address, size, _| {
            let info = query(address as u64).ok()?;
            let guarded = windows_aarch64::memory::write_guard(info.protect)?;
            let original = protect(address, size, guarded).ok()?;
            Some(SmcPageProtection { original, guarded })
        },
        restore_page: |address, size, protection| {
            query(address as u64)
                .is_ok_and(|info| info.state == MEM_COMMIT && info.protect == protection.guarded)
                && protect(address, size, protection.original).is_ok()
        },
    }
}

#[cfg(not(test))]
fn process_heap() -> *mut c_void {
    const HEAP_GROWABLE: u32 = 0x0000_0002;

    let cached = PROCESS_HEAP.load(Ordering::Acquire);
    if !cached.is_null() {
        return cached;
    }
    let created = unsafe {
        RtlCreateHeap(
            HEAP_GROWABLE,
            ptr::null_mut(),
            0,
            0,
            ptr::null_mut(),
            ptr::null(),
        )
    };
    let heap = if !created.is_null() {
        created
    } else {
        let teb = current_teb();
        let peb = unsafe { teb.add(0x60).cast::<*mut u8>().read() };
        unsafe { peb.add(0x30).cast::<*mut c_void>().read() }
    };
    match PROCESS_HEAP.compare_exchange(
        ptr::null_mut(),
        heap,
        Ordering::Release,
        Ordering::Acquire,
    ) {
        Ok(_) => heap,
        Err(existing) => {
            if !created.is_null() {
                unsafe {
                    RtlDestroyHeap(created);
                }
            }
            existing
        }
    }
}

fn ntdll_module() -> *mut c_void {
    find_module(b"ntdll.dll")
}

pub(crate) fn find_module(module_name: &[u8]) -> *mut c_void {
    let teb = current_teb();
    if teb.is_null() {
        return ptr::null_mut();
    }
    let peb = unsafe { teb.add(0x60).cast::<*mut u8>().read() };
    if peb.is_null() {
        return ptr::null_mut();
    }
    let loader = unsafe { peb.add(0x18).cast::<*mut u8>().read() };
    if loader.is_null() {
        return ptr::null_mut();
    }
    let head = unsafe { loader.add(0x10).cast::<ListEntry>() };
    let mut link = unsafe { (*head).next };
    for _ in 0..64 {
        if link.is_null() || core::ptr::eq(link, head) {
            break;
        }
        let entry = link.cast::<u8>();
        let name = unsafe { &*entry.add(0x58).cast::<UnicodeString>() };
        if unicode_name_eq(name, module_name) {
            return unsafe { entry.add(0x30).cast::<*mut c_void>().read() };
        }
        link = unsafe { (*link).next };
    }
    ptr::null_mut()
}

fn unicode_name_eq(name: &UnicodeString, expected: &[u8]) -> bool {
    if name.buffer.is_null() || name.length as usize != expected.len() * 2 {
        return false;
    }
    expected.iter().enumerate().all(|(index, expected)| {
        let actual = unsafe { name.buffer.add(index).read() };
        actual <= u8::MAX as u16
            && (actual as u8).to_ascii_lowercase() == expected.to_ascii_lowercase()
    })
}

unsafe extern "system" {
    fn DbgPrint(format: *const c_char, ...) -> i32;
    #[cfg(not(test))]
    fn RtlCreateHeap(
        flags: u32,
        heap_base: *mut c_void,
        reserve_size: usize,
        commit_size: usize,
        lock: *mut c_void,
        parameters: *const c_void,
    ) -> *mut c_void;
    #[cfg(not(test))]
    fn RtlDestroyHeap(heap: *mut c_void) -> *mut c_void;
    #[cfg(not(test))]
    fn RtlAllocateHeap(heap: *mut c_void, flags: u32, size: usize) -> *mut c_void;
    #[cfg(not(test))]
    fn RtlFreeHeap(heap: *mut c_void, flags: u32, address: *mut c_void) -> u8;
    fn NtTerminateProcess(process: Handle, status: NtStatus) -> NtStatus;
    fn NtAllocateVirtualMemory(
        process: Handle,
        address: *mut *mut c_void,
        zero_bits: u64,
        size: *mut usize,
        allocation_type: u32,
        protection: u32,
    ) -> NtStatus;
    fn NtFreeVirtualMemory(
        process: Handle,
        address: *mut *mut c_void,
        size: *mut usize,
        free_type: u32,
    ) -> NtStatus;
    fn NtProtectVirtualMemory(
        process: Handle,
        address: *mut *mut c_void,
        size: *mut usize,
        new_protection: u32,
        old_protection: *mut u32,
    ) -> NtStatus;
    fn NtQueryVirtualMemory(
        process: Handle,
        address: *const c_void,
        information_class: u32,
        information: *mut c_void,
        information_length: usize,
        return_length: *mut usize,
    ) -> NtStatus;
    fn NtReadVirtualMemory(
        process: Handle,
        address: *const c_void,
        buffer: *mut c_void,
        size: usize,
        bytes_read: *mut usize,
    ) -> NtStatus;
    fn NtWriteVirtualMemory(
        process: Handle,
        address: *mut c_void,
        buffer: *const c_void,
        size: usize,
        bytes_written: *mut usize,
    ) -> NtStatus;
    fn NtFlushInstructionCache(process: Handle, address: *const c_void, size: usize) -> NtStatus;
    fn NtSetInformationProcess(
        process: Handle,
        information_class: u32,
        information: *const c_void,
        information_length: u32,
    ) -> NtStatus;
    fn NtContinue(context: *mut NativeContext, alertable: u8) -> NtStatus;
    fn NtQueryInformationThread(
        thread: Handle,
        information_class: u32,
        information: *mut c_void,
        information_length: u32,
        return_length: *mut u32,
    ) -> NtStatus;
    fn NtSuspendThread(thread: Handle, previous_count: *mut u32) -> NtStatus;
    fn NtDuplicateObject(
        source_process: Handle,
        source: Handle,
        target_process: Handle,
        target: *mut Handle,
        access: u32,
        attributes: u32,
        options: u32,
    ) -> NtStatus;
    fn NtWaitForSingleObject(handle: Handle, alertable: u8, timeout: *const i64) -> NtStatus;
    fn NtClose(handle: Handle) -> NtStatus;
    fn RtlWow64GetCurrentCpuArea(
        machine: *mut u16,
        context: *mut *mut c_void,
        context_ex: *mut *mut c_void,
    ) -> NtStatus;
    fn RtlWow64GetThreadContext(thread: Handle, context: *mut Wow64Context) -> NtStatus;
    fn RtlWow64SetThreadContext(thread: Handle, context: *const Wow64Context) -> NtStatus;
    fn RtlIsCurrentProcess(process: Handle) -> u8;
    fn RtlFindExportedRoutineByName(module: *mut c_void, name: *const c_char) -> *mut c_void;

    fn NtDelayExecution(alertable: u8, delay_interval: *const i64) -> NtStatus;
    fn Wow64SystemServiceEx(number: u32, args: *const u32) -> u32;
    fn Wow64ProcessPendingCrossProcessItems();
}
