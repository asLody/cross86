use alloc::vec::Vec;
use core::ffi::c_void;

use spin::Mutex;

use crate::abi::{
    ExceptionPointers, Handle, NativeContext, NtStatus, STATUS_SUCCESS, STATUS_UNSUCCESSFUL,
    SystemCpuInformation, Wow64Context,
};
use crate::{exception, ntdll, process, thread};

const WOW64_TLS_WOW64INFO: usize = 10;
const WOW64_CPUFLAGS_SOFTWARE: u32 = 0x02;
const MEM_DECOMMIT: u32 = 0x4000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_EXECUTE_MASK: u32 = 0xf0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum MemoryEvent {
    Protect,
    Free,
    Unmap,
}

struct PendingMemoryEvent {
    thread: usize,
    kind: MemoryEvent,
    range: Option<(u64, u64)>,
}

static MEMORY_EVENTS: Mutex<Vec<PendingMemoryEvent>> = Mutex::new(Vec::new());

fn begin_memory_event(kind: MemoryEvent, range: Option<(u64, u64)>) {
    MEMORY_EVENTS.lock().push(PendingMemoryEvent {
        thread: ntdll::current_teb() as usize,
        kind,
        range,
    });
}

fn finish_memory_event(kind: MemoryEvent) -> Option<(u64, u64)> {
    let thread = ntdll::current_teb() as usize;
    let mut events = MEMORY_EVENTS.lock();
    let index = events
        .iter()
        .rposition(|event| event.thread == thread && event.kind == kind)?;
    events.remove(index).range
}

fn memory_range(address: *const c_void, size: usize) -> Option<(u64, u64)> {
    let start = address as u64;
    let end = start.checked_add(size as u64)?;
    (start != 0 && start < end).then_some((start, end))
}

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
    if let Some(process) = process::get() {
        process.reap_threads();
    }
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
    state.simulate(entry_context);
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
    flush_instruction_cache(address, size);
}

#[unsafe(no_mangle)]
pub extern "C" fn BTCpuFlushInstructionCacheHeavy(address: *const c_void, size: usize) {
    flush_instruction_cache(address, size);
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
    protection: u32,
    after: i32,
    status: u32,
) {
    let requested = memory_range(address, size);
    let Some(process) = process::get() else {
        return;
    };
    let cross_process = process
        .thread_control(ntdll::current_thread_id())
        .is_some_and(|control| control.is_cross_process_work());
    if after == 0 {
        if !cross_process {
            let pending = requested
                .filter(|&(start, end)| process.engine.begin_memory_protect(start, end).pinned);
            begin_memory_event(MemoryEvent::Protect, pending);
        }
        return;
    }
    let pending = if cross_process {
        if status == 0
            && let Some((start, end)) = requested
        {
            process.engine.memory_protection_changed(start, end);
        }
        None
    } else {
        let pending = finish_memory_event(MemoryEvent::Protect);
        if let Some((start, end)) = pending {
            process.engine.end_memory_protect(start, end, status == 0);
        }
        pending
    };
    if status == 0
        && let Some((start, end)) = requested.or(pending)
    {
        crate::memory::invalidate_code_range_cache(Some((start, end)));
        for (mapping_start, mapping_end) in crate::memory::poison_read_only(start, end) {
            process
                .engine
                .invalidate_guest_range(mapping_start, mapping_end);
        }
        if !cross_process
            && protection & PAGE_EXECUTE_MASK != 0
            && protection & ntdll::PAGE_GUARD == 0
        {
            process.engine.invalidate_guest_range_reusable(start, end);
        } else {
            process.engine.invalidate_guest_range(start, end);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn BTCpuNotifyMemoryFree(
    address: *mut c_void,
    size: usize,
    free_type: u32,
    after: i32,
    status: u32,
) {
    if after == 0 {
        let whole_allocation = size == 0 && free_type & (MEM_DECOMMIT | MEM_RELEASE) != 0;
        let range = if whole_allocation {
            crate::memory::allocation_range(address as u64)
        } else {
            None
        };
        begin_memory_event(MemoryEvent::Free, range);
        return;
    }
    let pending = finish_memory_event(MemoryEvent::Free);
    if status == 0
        && let Some((start, end)) = memory_range(address, size).or(pending).or_else(|| {
            (size == 0 && free_type & MEM_DECOMMIT != 0)
                .then(|| crate::memory::allocation_range(address as u64))
                .flatten()
        })
    {
        retire_mapping(start, end);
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
    if after == 0 {
        let range = crate::memory::allocation_range(address as u64);
        begin_memory_event(MemoryEvent::Unmap, range);
        if let Some((start, end)) = range {
            crate::memory::invalidate_code_range_cache(Some((start, end)));
            if let Some(process) = process::get() {
                process.engine.invalidate_guest_range(start, end);
            }
        }
        return;
    }
    let pending = finish_memory_event(MemoryEvent::Unmap);
    if status == 0
        && let Some((start, end)) = pending
    {
        retire_mapping(start, end);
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

fn retire_mapping(start: u64, end: u64) {
    crate::memory::invalidate_code_range_cache(Some((start, end)));
    crate::memory::remove_read_only(start, end);
    if let Some(process) = process::get() {
        process.engine.invalidate_guest_range(start, end);
    }
}

fn flush_instruction_cache(address: *const c_void, size: usize) {
    if !address.is_null() {
        invalidate(address, size);
        return;
    }
    crate::memory::invalidate_code_range_cache(None);
    crate::memory::clear_module_metadata();
    if let Some(process) = process::get() {
        process.engine.invalidate_all();
    }
}
