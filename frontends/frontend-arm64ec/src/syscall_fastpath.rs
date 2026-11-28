use core::mem::{MaybeUninit, size_of};
use core::ptr;
use core::sync::atomic::{AtomicU32, Ordering};

use runtime::context::{Gpr, GuestContext};
use spin::RwLock;

use crate::ntdll::{self, MemoryBasicInformation};

const QUERY_CACHE_SIZE: usize = 64;
const MEMORY_BASIC_INFORMATION_SIZE: usize = size_of::<MemoryBasicInformation>();
const STATUS_SUCCESS: i32 = 0;
static QUERY_LOG_BUDGET: AtomicU32 = AtomicU32::new(512);
static OTHER_SYSCALL_LOG_BUDGET: AtomicU32 = AtomicU32::new(32);

#[derive(Copy, Clone)]
struct QueryCacheEntry {
    process: u64,
    base: u64,
    end: u64,
    info: [u8; MEMORY_BASIC_INFORMATION_SIZE],
}

struct QueryCache {
    entries: [Option<QueryCacheEntry>; QUERY_CACHE_SIZE],
    next_victim: usize,
}

impl QueryCache {
    const fn new() -> Self {
        Self {
            entries: [None; QUERY_CACHE_SIZE],
            next_victim: 0,
        }
    }

    fn find(&self, process: u64, address: u64) -> Option<[u8; MEMORY_BASIC_INFORMATION_SIZE]> {
        for entry in self.entries.iter().flatten() {
            if entry.process == process && address >= entry.base && address < entry.end {
                return Some(entry.info);
            }
        }
        None
    }

    fn insert(
        &mut self,
        process: u64,
        address: u64,
        info: &MemoryBasicInformation,
        bytes: [u8; MEMORY_BASIC_INFORMATION_SIZE],
    ) {
        let base = info.base_address as usize as u64;
        let Some(end) = base.checked_add(info.region_size as u64) else {
            return;
        };
        if address < base || address >= end {
            return;
        }

        let new_entry = QueryCacheEntry {
            process,
            base,
            end,
            info: bytes,
        };
        if let Some(slot) = self.entries.iter_mut().find(|slot| {
            slot.is_some_and(|entry| {
                entry.process == process && entry.base == base && entry.end == end
            })
        }) {
            *slot = Some(new_entry);
            return;
        }

        if let Some(slot) = self.entries.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some(new_entry);
            return;
        }

        let victim = self.next_victim % QUERY_CACHE_SIZE;
        self.next_victim = (victim + 1) % QUERY_CACHE_SIZE;
        self.entries[victim] = Some(new_entry);
    }

    fn clear(&mut self) {
        self.entries = [None; QUERY_CACHE_SIZE];
        self.next_victim = 0;
    }
}

static QUERY_CACHE: RwLock<QueryCache> = RwLock::new(QueryCache::new());

pub(crate) fn invalidate() {
    QUERY_CACHE.write().clear();
}

pub(crate) fn query_current(address: usize) -> Result<MemoryBasicInformation, i32> {
    let process = ntdll::current_process_handle();
    let address = address as u64;
    if let Some(bytes) = QUERY_CACHE.read().find(process, address) {
        return Ok(decode_info(&bytes));
    }

    let mut info = MaybeUninit::<MemoryBasicInformation>::uninit();
    let status = ntdll::query_virtual_memory_raw(
        process,
        address,
        ntdll::memory_basic_information_class(),
        info.as_mut_ptr() as usize as u64,
        MEMORY_BASIC_INFORMATION_SIZE,
        0,
    );
    if status < 0 {
        return Err(status);
    }

    let info = unsafe { info.assume_init() };
    let bytes = bytes_for_info(&info);
    QUERY_CACHE.write().insert(process, address, &info, bytes);
    Ok(info)
}

pub(crate) fn try_handle_nt_query_virtual_memory(context: &mut GuestContext) -> bool {
    let syscall_id = ntdll::query_virtual_memory_syscall_id();
    let number = context.gpr[Gpr::Rax.index()];
    if syscall_id == 0 {
        log_query_event(b"vq_no_id", context, &[number]);
        return false;
    }
    if number != syscall_id {
        if crate::perf_map::transfer_log_enabled()
            && OTHER_SYSCALL_LOG_BUDGET
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |budget| {
                    budget.checked_sub(1)
                })
                .is_ok()
        {
            log_query_event(b"vq_other", context, &[syscall_id, number]);
        }
        return false;
    }

    let process = context.gpr[Gpr::R10.index()];
    let address = context.gpr[Gpr::Rdx.index()];
    let information_class = context.gpr[Gpr::R8.index()];
    let information = context.gpr[Gpr::R9.index()];
    log_query_event(
        b"vq_match",
        context,
        &[process, address, information_class, information],
    );
    if process != ntdll::current_process_handle()
        || information_class != u64::from(ntdll::memory_basic_information_class())
        || information == 0
    {
        log_query_event(
            b"vq_bad_args",
            context,
            &[
                process,
                ntdll::current_process_handle(),
                information_class,
                u64::from(ntdll::memory_basic_information_class()),
                information,
            ],
        );
        return false;
    }

    let Some((information_size, return_size)) = read_stack_tail(context) else {
        log_query_event(b"vq_stack_fail", context, &[]);
        return false;
    };
    if information_size != MEMORY_BASIC_INFORMATION_SIZE as u64 || return_size != 0 {
        log_query_event(
            b"vq_bad_stack",
            context,
            &[
                information_size,
                MEMORY_BASIC_INFORMATION_SIZE as u64,
                return_size,
            ],
        );
        return false;
    }

    if let Some(info) = QUERY_CACHE.read().find(process, address) {
        if write_guest_stack_or_memory(context, information, &info) {
            log_query_event(b"vq_hit", context, &[address, information]);
            finish_syscall(context, STATUS_SUCCESS);
            return true;
        }
        log_query_event(b"vq_write_fail", context, &[address, information]);
        return false;
    }

    let status = ntdll::query_virtual_memory_raw(
        process,
        address,
        information_class as u32,
        information,
        information_size as usize,
        return_size,
    );
    if status >= 0 {
        if let Some((info, bytes)) = read_info(context, information) {
            QUERY_CACHE.write().insert(process, address, &info, bytes);
            log_query_event(
                b"vq_insert",
                context,
                &[
                    address,
                    info.base_address as usize as u64,
                    info.region_size as u64,
                ],
            );
        }
    }
    log_query_event(b"vq_slow", context, &[address, status as u32 as u64]);
    finish_syscall(context, status);
    true
}

fn thread_stack_range_contains(
    rsp: u64,
    stack_limit: u64,
    stack_base: u64,
    address: u64,
    len: usize,
) -> bool {
    let Some(end) = address.checked_add(len as u64) else {
        return false;
    };
    stack_limit != 0
        && stack_limit < stack_base
        && rsp >= stack_limit
        && address >= rsp
        && end <= stack_base
}

fn in_current_thread_stack(context: &GuestContext, address: u64, len: usize) -> bool {
    #[cfg(all(
        target_os = "windows",
        any(target_arch = "aarch64", target_arch = "arm64ec")
    ))]
    {
        let rsp = context.gpr[Gpr::Rsp.index()];
        let teb = crate::abi::current_teb();
        if teb.is_null() {
            return false;
        }
        let stack_base = unsafe { teb.cast::<u8>().add(0x08).cast::<u64>().read_unaligned() };
        let stack_limit = unsafe { teb.cast::<u8>().add(0x10).cast::<u64>().read_unaligned() };
        thread_stack_range_contains(rsp, stack_limit, stack_base, address, len)
    }
    #[cfg(not(all(
        target_os = "windows",
        any(target_arch = "aarch64", target_arch = "arm64ec")
    )))]
    {
        let _ = (context, address, len);
        false
    }
}

fn read_guest_stack_or_memory(context: &GuestContext, address: u64, dst: &mut [u8]) -> bool {
    if in_current_thread_stack(context, address, dst.len()) {
        unsafe {
            ptr::copy_nonoverlapping(address as usize as *const u8, dst.as_mut_ptr(), dst.len());
        }
        return true;
    }
    ntdll::read_memory(address, dst).is_ok()
}

fn write_guest_stack_or_memory(context: &GuestContext, address: u64, src: &[u8]) -> bool {
    if in_current_thread_stack(context, address, src.len()) {
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), address as usize as *mut u8, src.len());
        }
        return true;
    }
    ntdll::write_memory_raw(address, src).is_ok()
}

fn read_stack_tail(context: &GuestContext) -> Option<(u64, u64)> {
    let address = context.gpr[Gpr::Rsp.index()].checked_add(0x28)?;
    let mut bytes = [0_u8; 16];
    if !read_guest_stack_or_memory(context, address, &mut bytes) {
        return None;
    }
    let information_size = u64::from_le_bytes(bytes[..8].try_into().ok()?);
    let return_size = u64::from_le_bytes(bytes[8..].try_into().ok()?);
    Some((information_size, return_size))
}

fn read_info(
    context: &GuestContext,
    address: u64,
) -> Option<(MemoryBasicInformation, [u8; MEMORY_BASIC_INFORMATION_SIZE])> {
    let mut bytes = [0_u8; MEMORY_BASIC_INFORMATION_SIZE];
    if !read_guest_stack_or_memory(context, address, &mut bytes) {
        return None;
    }
    let info = unsafe { ptr::read_unaligned(bytes.as_ptr().cast::<MemoryBasicInformation>()) };
    Some((info, bytes))
}

fn decode_info(bytes: &[u8; MEMORY_BASIC_INFORMATION_SIZE]) -> MemoryBasicInformation {
    unsafe { ptr::read_unaligned(bytes.as_ptr().cast::<MemoryBasicInformation>()) }
}

fn bytes_for_info(info: &MemoryBasicInformation) -> [u8; MEMORY_BASIC_INFORMATION_SIZE] {
    let mut bytes = [0_u8; MEMORY_BASIC_INFORMATION_SIZE];
    unsafe {
        ptr::copy_nonoverlapping(
            ptr::from_ref(info).cast::<u8>(),
            bytes.as_mut_ptr(),
            bytes.len(),
        );
    }
    bytes
}

fn finish_syscall(context: &mut GuestContext, status: i32) {
    let next_rip = context.rip.wrapping_add(2);
    context.gpr[Gpr::Rax.index()] = u64::from(status as u32);
    context.gpr[Gpr::Rcx.index()] = next_rip;
    context.gpr[Gpr::R11.index()] = context.reconstruct_rflags();
    context.rip = next_rip;
}

fn log_query_event(event: &[u8], context: &GuestContext, extra: &[u64]) {
    if !crate::perf_map::transfer_log_enabled() {
        return;
    }
    if QUERY_LOG_BUDGET
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |budget| {
            budget.checked_sub(1)
        })
        .is_err()
    {
        return;
    }
    let mut values = [
        context.rip,
        context.gpr[Gpr::Rax.index()],
        context.gpr[Gpr::Rcx.index()],
        context.gpr[Gpr::Rdx.index()],
        context.gpr[Gpr::R8.index()],
        context.gpr[Gpr::R9.index()],
        context.gpr[Gpr::R10.index()],
        context.gpr[Gpr::Rsp.index()],
        0,
        0,
        0,
        0,
    ];
    for (slot, value) in values[8..].iter_mut().zip(extra.iter().copied()) {
        *slot = value;
    }
    crate::perf_map::log_transfer_event(event, &values);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finish_syscall_advances_rip_past_syscall_instead_of_jumping_to_rcx() {
        let mut context = GuestContext::default();
        context.rip = 0x0000_0000_61cd_a624;
        context.gpr[Gpr::Rcx.index()] = u64::MAX; // NtCurrentProcess()
        context.gpr[Gpr::R10.index()] = u64::MAX;
        context.set_rflags(0x246);

        finish_syscall(&mut context, STATUS_SUCCESS);

        assert_eq!(context.rip, 0x0000_0000_61cd_a626);
        assert_eq!(context.gpr[Gpr::Rax.index()], 0);
        assert_eq!(context.gpr[Gpr::Rcx.index()], 0x0000_0000_61cd_a626);
        assert_eq!(context.gpr[Gpr::R11.index()], 0x246);
    }

    #[test]
    fn thread_stack_bounds_and_query_cache_behave_correctly() {
        assert!(thread_stack_range_contains(
            0x2000,
            0x1000,
            0x4000,
            0x2028,
            16
        ));
        assert!(!thread_stack_range_contains(
            0x2000,
            0x1000,
            0x4000,
            0x1ff0,
            16
        ));
        assert!(!thread_stack_range_contains(
            0x2000,
            0x1000,
            0x4000,
            0x3ff8,
            16
        ));
        assert!(!thread_stack_range_contains(
            0x0800,
            0x1000,
            0x4000,
            0x2000,
            16
        ));

        let mut cache = QueryCache::new();
        let mut info = unsafe { MaybeUninit::<MemoryBasicInformation>::zeroed().assume_init() };
        info.base_address = 0x10000 as *mut core::ffi::c_void;
        info.region_size = 0x2000;
        let bytes = bytes_for_info(&info);
        cache.insert(1, 0x10000, &info, bytes);
        assert_eq!(cache.find(1, 0x11000), Some(bytes));
        assert_eq!(cache.find(1, 0x12000), None);
        assert_eq!(cache.find(2, 0x11000), None);
        cache.clear();
        assert_eq!(cache.find(1, 0x11000), None);
    }
}
