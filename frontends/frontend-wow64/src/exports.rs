use core::ffi::c_void;

use crate::abi::{
    ExceptionPointers, Handle, NativeContext, NtStatus, STATUS_SUCCESS, STATUS_UNSUCCESSFUL,
    SystemCpuInformation, Wow64Context,
};
use crate::{exception, ntdll, process, thread};

const WOW64_TLS_WOW64INFO: usize = 10;
const WOW64_CPUFLAGS_SOFTWARE: u32 = 0x02;

#[unsafe(no_mangle)]
pub extern "C" fn BTCpuProcessInit() {
    let _ = process::initialize();
    let teb = ntdll::current_teb();
    if !teb.is_null() {
        let info = unsafe {
            teb.add(0x1480 + WOW64_TLS_WOW64INFO * core::mem::size_of::<usize>())
                .cast::<*mut u8>()
                .read()
        };
        if !info.is_null() {
            unsafe {
                let flags = info.add(4).cast::<u32>();
                flags.write(flags.read() | WOW64_CPUFLAGS_SOFTWARE);
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn BTCpuProcessTerm(_process: Handle, after: i32, _status: u32) {
    let Some(process) = process::get() else {
        return;
    };
    if after == 0 {
        process.begin_termination();
    } else {
        process.finish_termination();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn BTCpuThreadInit() {
    if thread::current().is_none() {
        let _ = thread::initialize_current();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn BTCpuThreadTerm(_thread: Handle, _exit_code: i32) {
    thread::terminate_current();
}

#[unsafe(no_mangle)]
pub extern "C" fn BTCpuGetBopCode() -> *mut c_void {
    process::initialize().syscall_bop as usize as *mut c_void
}

#[unsafe(no_mangle)]
pub extern "C" fn __wine_get_unix_opcode() -> *mut c_void {
    process::initialize().unix_bop as usize as *mut c_void
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_wow64_simulate(entry_context: *mut NativeContext) {
    let _entry_context = thread::enter_context(entry_context);
    let Some(state) = thread::current() else {
        return;
    };
    let Some(cpu_area) = ntdll::current_cpu_area() else {
        return;
    };
    state.simulate(cpu_area, entry_context);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn BTCpuGetContext(
    target: Handle,
    _process: Handle,
    _unknown: *mut c_void,
    context: *mut Wow64Context,
) -> NtStatus {
    let Some(context) = (unsafe { context.as_mut() }) else {
        return STATUS_UNSUCCESSFUL;
    };
    if ntdll::is_current_thread(target) {
        if let Some(state) = thread::current() {
            state.store(context);
            return STATUS_SUCCESS;
        }
    }
    ntdll::get_thread_context(target, context)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn BTCpuSetContext(
    target: Handle,
    _process: Handle,
    _unknown: *mut c_void,
    context: *const Wow64Context,
) -> NtStatus {
    let Some(context) = (unsafe { context.as_ref() }) else {
        return STATUS_UNSUCCESSFUL;
    };
    // The input may alias the target CPU area. Preserve it before the native
    // setter merges partial state into that area. ThreadState::load applies
    // ContextFlags as a partial update, so the JIT state remains authoritative
    // for fields omitted by the caller.
    let input = *context;
    let status = ntdll::set_thread_context(target, &input);
    if status < 0 {
        return status;
    }
    if ntdll::is_current_thread(target)
        && let Some(state) = thread::current()
    {
        state.restore_callret();
        state.load(&input);
    }
    status
}

#[unsafe(no_mangle)]
pub extern "C" fn BTCpuSuspendLocalThread(thread: Handle, count: *mut u32) -> NtStatus {
    thread::suspend(thread, count)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn BTCpuResetToConsistentState(pointers: *mut ExceptionPointers) -> NtStatus {
    let Some(pointers) = (unsafe { pointers.as_ref() }) else {
        return STATUS_SUCCESS;
    };
    let Some(exception_record) = (unsafe { pointers.exception_record.as_mut() }) else {
        return STATUS_SUCCESS;
    };
    let Some(native_context) = (unsafe { pointers.context_record.as_mut() }) else {
        return STATUS_SUCCESS;
    };
    if exception::reset(exception_record, native_context) {
        unsafe {
            ntdll::continue_execution(native_context);
        }
    }
    STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn BTCpuFlushInstructionCache2(address: *const c_void, size: usize) {
    invalidate(address, size);
}

#[unsafe(no_mangle)]
pub extern "C" fn BTCpuFlushInstructionCacheHeavy(address: *const c_void, size: usize) {
    invalidate(address, size);
}

#[unsafe(no_mangle)]
pub extern "C" fn BTCpuNotifyMemoryDirty(address: *mut c_void, size: usize) {
    invalidate(address, size);
}

#[unsafe(no_mangle)]
pub extern "C" fn BTCpuNotifyMemoryAlloc(
    address: *mut c_void,
    size: usize,
    _allocation_type: u32,
    _protection: u32,
    after: i32,
    status: u32,
) {
    if after != 0 && status == 0 {
        let start = address as u64;
        let end = start.saturating_add(size as u64);
        if start < end {
            crate::memory::invalidate_code_range_cache(Some((start, end)));
        }
        invalidate(address, size);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn BTCpuNotifyMemoryProtect(
    address: *mut c_void,
    size: usize,
    _protection: u32,
    after: i32,
    status: u32,
) {
    if after != 0 && status == 0 {
        let start = address as u64;
        let end = start.saturating_add(size as u64);
        if start < end {
            crate::memory::invalidate_code_range_cache(Some((start, end)));
            let affected = crate::memory::poison_read_only(start, end);
            if let Some(process) = process::get() {
                for (m_start, m_end) in affected {
                    process.engine.invalidate_guest_range(m_start, m_end);
                }
            }
        }
        invalidate(address, size);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn BTCpuNotifyMemoryFree(
    address: *mut c_void,
    size: usize,
    _free_type: u32,
    after: i32,
    status: u32,
) {
    if after != 0 && status == 0 {
        let start = address as u64;
        let end = start.saturating_add(size as u64);
        if start < end {
            crate::memory::invalidate_code_range_cache(Some((start, end)));
            crate::memory::remove_read_only(start, end);
        }
        invalidate(address, size);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn BTCpuNotifyMapViewOfSection(
    _unknown0: *mut c_void,
    address: *mut c_void,
    _unknown1: *mut c_void,
    size: usize,
    _allocation_type: u32,
    _protection: u32,
) -> NtStatus {
    let start = address as u64;
    let end = start.saturating_add(size as u64);
    if start < end {
        crate::memory::invalidate_code_range_cache(Some((start, end)));
        crate::memory::remove_read_only(start, end);
    }
    invalidate(address, size);
    STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn BTCpuNotifyUnmapViewOfSection(address: *mut c_void, after: i32, status: u32) {
    if after == 0 || status == 0 {
        if let Some((start, end)) = crate::memory::allocation_range(address as u64) {
            crate::memory::invalidate_code_range_cache(Some((start, end)));
            crate::memory::remove_read_only(start, end);
            if let Some(process) = process::get() {
                process.engine.invalidate_guest_range(start, end);
            }
            return;
        }
        if let Ok(info) = ntdll::query(address as u64) {
            let start = info.allocation_base as u64;
            let end = start.saturating_add(info.region_size as u64);
            if start < end {
                crate::memory::invalidate_code_range_cache(Some((start, end)));
                crate::memory::remove_read_only(start, end);
            }
        }
        invalidate_containing(address);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn BTCpuNotifyReadFile(
    _handle: Handle,
    _address: *mut c_void,
    _size: usize,
    _after: i32,
    _status: NtStatus,
) {
    // Wine emits this around ordinary file reads; memory-dirty and instruction-
    // cache notifications are the code-invalidation authority.
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuIsProcessorFeaturePresent(feature: u32) -> u8 {
    u8::from(process::initialize().processor_info.is_present(feature))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn BTCpuUpdateProcessorInformation(info: *mut SystemCpuInformation) {
    let Some(info) = (unsafe { info.as_mut() }) else {
        return;
    };
    process::initialize().processor_info.update(info);
}

fn invalidate(address: *const c_void, size: usize) {
    let Some(process) = process::get() else {
        return;
    };
    let start = address as u64;
    let end = start.saturating_add(size as u64);
    if start < end {
        process.engine.invalidate_guest_range(start, end);
    }
}

fn invalidate_containing(address: *const c_void) {
    let Ok(info) = ntdll::query(address as u64) else {
        return;
    };
    invalidate(info.allocation_base, info.region_size);
}
