use core::mem::{MaybeUninit, size_of};
use core::ptr;
use core::sync::atomic::{AtomicU32, Ordering};

use runtime::context::{Gpr, GuestContext};
use spin::RwLock;

use crate::ntdll::{self, MemoryBasicInformation};

const QUERY_CACHE_SIZE: usize = 64;
const QUERY_PAGE_SIZE: u64 = 4096;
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
    generation: u64,
}

impl QueryCache {
    const fn new() -> Self {
        Self {
            entries: [None; QUERY_CACHE_SIZE],
            next_victim: 0,
            generation: 1,
        }
    }

    fn find(
        &self,
        process: u64,
        address: u64,
    ) -> (Option<[u8; MEMORY_BASIC_INFORMATION_SIZE]>, u64) {
        let generation = self.generation;
        for entry in self.entries.iter().flatten() {
            if entry.process == process && address >= entry.base && address < entry.end {
                let page_base = address & !(QUERY_PAGE_SIZE - 1);
                if page_base < entry.base || page_base >= entry.end {
                    return (None, generation);
                }
                if page_base == entry.base {
                    return (Some(entry.info), generation);
                }
                let mut adjusted = decode_info(&entry.info);
                adjusted.base_address = page_base as usize as *mut core::ffi::c_void;
                adjusted.region_size = (entry.end - page_base) as usize;
                return (Some(bytes_for_info(&adjusted)), generation);
            }
        }
        (None, generation)
    }

    fn insert_if_generation(
        &mut self,
        expected_generation: u64,
        process: u64,
        address: u64,
        info: &MemoryBasicInformation,
        bytes: [u8; MEMORY_BASIC_INFORMATION_SIZE],
    ) {
        if self.generation != expected_generation {
            return;
        }
        let base = info.base_address as usize as u64;
        let Some(end) = base.checked_add(info.region_size as u64) else {
            return;
        };
        if address < base
            || address >= end
            || (base & (QUERY_PAGE_SIZE - 1)) != 0
            || (end & (QUERY_PAGE_SIZE - 1)) != 0
        {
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
        self.generation = self.generation.wrapping_add(1).max(1);
    }
}

static QUERY_CACHE: RwLock<QueryCache> = RwLock::new(QueryCache::new());

pub(crate) fn invalidate() {
    QUERY_CACHE.write().clear();
}

pub(crate) fn query_current(address: usize) -> Result<MemoryBasicInformation, i32> {
    let process = ntdll::current_process_handle();
    let address = address as u64;
    let (cached, generation) = QUERY_CACHE.read().find(process, address);
    if let Some(bytes) = cached {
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
    QUERY_CACHE
        .write()
        .insert_if_generation(generation, process, address, &info, bytes);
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

    let (cached, generation) = QUERY_CACHE.read().find(process, address);
    if let Some(info) = cached {
        if ntdll::write_memory_raw(information, &info).is_ok() {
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
        if let Some((info, bytes)) = read_info(information) {
            QUERY_CACHE
                .write()
                .insert_if_generation(generation, process, address, &info, bytes);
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

fn read_stack_tail(context: &GuestContext) -> Option<(u64, u64)> {
    let address = context.gpr[Gpr::Rsp.index()].checked_add(0x28)?;
    let mut bytes = [0_u8; 16];
    ntdll::read_memory(address, &mut bytes).ok()?;
    let information_size = u64::from_le_bytes(bytes[..8].try_into().ok()?);
    let return_size = u64::from_le_bytes(bytes[8..].try_into().ok()?);
    Some((information_size, return_size))
}

fn read_info(
    address: u64,
) -> Option<(MemoryBasicInformation, [u8; MEMORY_BASIC_INFORMATION_SIZE])> {
    let mut bytes = [0_u8; MEMORY_BASIC_INFORMATION_SIZE];
    ntdll::read_memory(address, &mut bytes).ok()?;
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
    fn query_cache_recomputes_page_base_and_rejects_stale_generation() {
        let mut cache = QueryCache::new();
        let mut info = unsafe { MaybeUninit::<MemoryBasicInformation>::zeroed().assume_init() };
        info.base_address = 0x10000 as *mut core::ffi::c_void;
        info.allocation_base = 0x10000 as *mut core::ffi::c_void;
        info.region_size = 0x2000;
        let bytes = bytes_for_info(&info);

        let (hit, generation) = cache.find(1, 0x10000);
        assert_eq!(hit, None);
        cache.insert_if_generation(generation, 1, 0x10000, &info, bytes);

        let (same_page, _) = cache.find(1, 0x10123);
        let same_page = decode_info(&same_page.unwrap_or_else(|| panic!("expected cache hit")));
        assert_eq!(same_page.base_address as usize, 0x10000);
        assert_eq!(same_page.allocation_base as usize, 0x10000);
        assert_eq!(same_page.region_size, 0x2000);

        let (second_page, _) = cache.find(1, 0x11456);
        let second_page = decode_info(&second_page.unwrap_or_else(|| panic!("expected cache hit")));
        assert_eq!(second_page.base_address as usize, 0x11000);
        assert_eq!(second_page.allocation_base as usize, 0x10000);
        assert_eq!(second_page.region_size, 0x1000);

        assert_eq!(cache.find(1, 0x12000).0, None);
        assert_eq!(cache.find(2, 0x11000).0, None);

        cache.clear();
        assert_eq!(cache.find(1, 0x10000).0, None);
        cache.insert_if_generation(generation, 1, 0x10000, &info, bytes);
        assert_eq!(cache.find(1, 0x10000).0, None);
    }
}
