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

pub(crate) fn try_handle_syscall(context: &mut GuestContext) -> bool {
    let number = context.gpr[Gpr::Rax.index()];
    let query_id = ntdll::query_virtual_memory_syscall_id();
    if query_id != 0 && number == query_id {
        return handle_nt_query_virtual_memory(context);
    }
    if ntdll::query_performance_counter_syscall_id() == Some(number) {
        return handle_nt_query_performance_counter(context);
    }
    if ntdll::yield_execution_syscall_id() == Some(number) {
        return handle_nt_yield_execution(context);
    }
    if query_id == 0 {
        log_query_event(b"vq_no_id", context, &[number]);
    } else if crate::perf_map::transfer_log_enabled()
        && OTHER_SYSCALL_LOG_BUDGET
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |budget| {
                budget.checked_sub(1)
            })
            .is_ok()
    {
        log_query_event(b"vq_other", context, &[query_id, number]);
    }
    false
}

fn handle_nt_query_virtual_memory(context: &mut GuestContext) -> bool {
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
    if !accepts_query_information_size(information_size) {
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

    let Some(next_rip) = decode_syscall_next_rip(context.rip) else {
        return false;
    };

    let (cached, generation) = QUERY_CACHE.read().find(process, address);
    if let Some(info) = cached {
        if write_query_result_with(information, return_size, &info, ntdll::write_memory_raw) {
            log_query_event(b"vq_hit", context, &[address, information]);
            finish_syscall(context, STATUS_SUCCESS, next_rip);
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
    if status >= 0 && let Some((info, bytes)) = read_info(information) {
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
    log_query_event(b"vq_slow", context, &[address, status as u32 as u64]);
    finish_syscall(context, status, next_rip);
    true
}

fn handle_nt_query_performance_counter(context: &mut GuestContext) -> bool {
    let counter_ptr = context.gpr[Gpr::R10.index()];
    let frequency_ptr = context.gpr[Gpr::Rdx.index()];
    if counter_ptr == 0 {
        return false;
    }
    let Some(next_rip) = decode_syscall_next_rip(context.rip) else {
        return false;
    };
    let mut counter = 0_i64;
    let mut frequency = 0_i64;
    let frequency_out = if frequency_ptr != 0 {
        ptr::addr_of_mut!(frequency)
    } else {
        ptr::null_mut()
    };
    let status = ntdll::query_performance_counter_raw(ptr::addr_of_mut!(counter), frequency_out);
    if !write_qpc_result_with(
        status,
        counter_ptr,
        frequency_ptr,
        counter,
        frequency,
        ntdll::write_memory_raw,
    ) {
        return false;
    }
    finish_syscall(context, status, next_rip);
    true
}

fn handle_nt_yield_execution(context: &mut GuestContext) -> bool {
    let Some(next_rip) = decode_syscall_next_rip(context.rip) else {
        return false;
    };
    let status = ntdll::yield_execution_raw();
    finish_syscall(context, status, next_rip);
    true
}

#[inline]
const fn accepts_query_information_size(information_size: u64) -> bool {
    information_size >= MEMORY_BASIC_INFORMATION_SIZE as u64
        && information_size <= usize::MAX as u64
}

fn write_query_result_with<E>(
    information: u64,
    return_size: u64,
    info: &[u8; MEMORY_BASIC_INFORMATION_SIZE],
    mut write: impl FnMut(u64, &[u8]) -> Result<(), E>,
) -> bool {
    if write(information, info).is_err() {
        return false;
    }
    if return_size != 0 {
        let written = (MEMORY_BASIC_INFORMATION_SIZE as u64).to_le_bytes();
        if write(return_size, &written).is_err() {
            return false;
        }
    }
    true
}

fn write_qpc_result_with<E>(
    status: i32,
    counter_ptr: u64,
    frequency_ptr: u64,
    counter: i64,
    frequency: i64,
    mut write: impl FnMut(u64, &[u8]) -> Result<(), E>,
) -> bool {
    if status < 0 {
        return true;
    }
    if write(counter_ptr, &counter.to_le_bytes()).is_err() {
        return false;
    }
    if frequency_ptr != 0 && write(frequency_ptr, &frequency.to_le_bytes()).is_err() {
        return false;
    }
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

fn decode_syscall_next_rip(rip: u64) -> Option<u64> {
    let mut bytes = [0_u8; 15];
    let page_rem = (0x1000 - (rip & 0xfff)) as usize;
    let first_len = page_rem.min(bytes.len());
    let len = if ntdll::read_memory(rip, &mut bytes).is_ok() {
        bytes.len()
    } else if first_len >= 2 && ntdll::read_memory(rip, &mut bytes[..first_len]).is_ok() {
        first_len
    } else {
        return None;
    };
    let insn_len = decode_syscall_instruction_len(&bytes[..len])?;
    Some(rip.wrapping_add(insn_len as u64))
}

fn decode_syscall_instruction_len(bytes: &[u8]) -> Option<usize> {
    let mut index = 0;
    while index < bytes.len()
        && matches!(
            bytes[index],
            0x26 | 0x2e
                | 0x36
                | 0x3e
                | 0x40..=0x4f
                | 0x64
                | 0x65
                | 0x66
                | 0x67
                | 0xf0
                | 0xf2
                | 0xf3
        )
    {
        index += 1;
    }
    let tail = bytes.get(index..)?;
    if tail.starts_with(&[0x0f, 0x05]) || tail.starts_with(&[0xcd, 0x2e]) {
        let len = index + 2;
        (len <= 15).then_some(len)
    } else {
        None
    }
}

fn finish_syscall(context: &mut GuestContext, status: i32, next_rip: u64) {
    // For `SYSCALL`, x86-lifter's `prepare_syscall` already wrote `next_ip` to
    // RCX and RFLAGS to R11 before exiting the block. For `INT 2Eh`, neither
    // RCX nor R11 is modified by the instruction itself.
    context.gpr[Gpr::Rax.index()] = u64::from(status as u32);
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
    fn decodes_syscall_and_int2e_lengths_including_prefixes() {
        assert_eq!(decode_syscall_instruction_len(&[0x0f, 0x05]), Some(2));
        assert_eq!(decode_syscall_instruction_len(&[0x48, 0x0f, 0x05]), Some(3));
        assert_eq!(
            decode_syscall_instruction_len(&[0x66, 0x48, 0x0f, 0x05]),
            Some(4)
        );
        assert_eq!(decode_syscall_instruction_len(&[0xcd, 0x2e]), Some(2));
        assert_eq!(decode_syscall_instruction_len(&[0xcd, 0x2c]), None);
        assert_eq!(decode_syscall_instruction_len(&[0x90, 0x90]), None);
    }

    #[test]
    fn finish_syscall_uses_decoded_next_rip_and_preserves_int2e_rcx() {
        let mut context = GuestContext::default();
        context.gpr[Gpr::Rcx.index()] = u64::MAX; // NtCurrentProcess() on INT 2Eh
        context.gpr[Gpr::R10.index()] = u64::MAX;
        context.gpr[Gpr::R11.index()] = 0x1234;
        context.rip = 0x0000_0000_61cd_a624;

        let Some(int2e_len) = decode_syscall_instruction_len(&[0xcd, 0x2e]) else {
            panic!("expected valid INT 2Eh encoding");
        };
        let next_rip = context.rip.wrapping_add(int2e_len as u64);
        finish_syscall(&mut context, STATUS_SUCCESS, next_rip);

        assert_eq!(context.rip, 0x0000_0000_61cd_a626);
        assert_eq!(context.gpr[Gpr::Rax.index()], 0);
        assert_eq!(context.gpr[Gpr::Rcx.index()], u64::MAX);
        assert_eq!(context.gpr[Gpr::R11.index()], 0x1234);

        // Prefixed `48 0f 05` SYSCALL advances by 3 bytes without clobbering
        // the next_ip/RFLAGS already written by x86-lifter.
        context.rip = 0x0000_0000_61cd_b000;
        context.gpr[Gpr::Rcx.index()] = 0x0000_0000_61cd_b003;
        context.gpr[Gpr::R11.index()] = 0x246;
        let Some(prefixed_len) = decode_syscall_instruction_len(&[0x48, 0x0f, 0x05]) else {
            panic!("expected valid prefixed SYSCALL encoding");
        };
        let prefixed_next = context.rip.wrapping_add(prefixed_len as u64);
        finish_syscall(&mut context, STATUS_SUCCESS, prefixed_next);

        assert_eq!(context.rip, 0x0000_0000_61cd_b003);
        assert_eq!(context.gpr[Gpr::Rcx.index()], 0x0000_0000_61cd_b003);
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

    #[test]
    fn query_virtual_memory_writeback_supports_non_null_return_size_and_larger_buffers() {
        assert!(!accepts_query_information_size(
            (MEMORY_BASIC_INFORMATION_SIZE - 1) as u64
        ));
        assert!(accepts_query_information_size(
            MEMORY_BASIC_INFORMATION_SIZE as u64
        ));
        assert!(accepts_query_information_size(
            (MEMORY_BASIC_INFORMATION_SIZE + 16) as u64
        ));

        let payload = [0x5a_u8; MEMORY_BASIC_INFORMATION_SIZE];
        let mut writes = alloc::vec::Vec::new();
        assert!(write_query_result_with(0x1000, 0x2000, &payload, |addr, data| {
            writes.push((addr, data.to_vec()));
            Ok::<(), i32>(())
        }));
        assert_eq!(writes.len(), 2);
        assert_eq!(writes[0].0, 0x1000);
        assert_eq!(writes[0].1.as_slice(), &payload);
        assert_eq!(writes[1].0, 0x2000);
        assert_eq!(
            writes[1].1.as_slice(),
            &(MEMORY_BASIC_INFORMATION_SIZE as u64).to_le_bytes()
        );

        let mut null_ret_writes = 0_usize;
        assert!(write_query_result_with(0x1000, 0, &payload, |_, _| {
            null_ret_writes += 1;
            Ok::<(), i32>(())
        }));
        assert_eq!(null_ret_writes, 1);

        assert!(!write_query_result_with(0x1000, 0x2000, &payload, |addr, _| {
            if addr == 0x2000 { Err(-1) } else { Ok(()) }
        }));
    }

    #[test]
    fn qpc_writeback_handles_optional_frequency_and_error_status() {
        let mut writes = alloc::vec::Vec::new();
        assert!(write_qpc_result_with(
            STATUS_SUCCESS,
            0x3000,
            0x3008,
            0x1122_3344_5566_7788,
            10_000_000,
            |addr, data| {
                writes.push((addr, data.to_vec()));
                Ok::<(), i32>(())
            }
        ));
        assert_eq!(writes.len(), 2);
        assert_eq!(writes[0], (0x3000, 0x1122_3344_5566_7788_i64.to_le_bytes().to_vec()));
        assert_eq!(writes[1], (0x3008, 10_000_000_i64.to_le_bytes().to_vec()));

        let mut error_writes = 0_usize;
        assert!(write_qpc_result_with(-1, 0x3000, 0x3008, 1, 2, |_, _| {
            error_writes += 1;
            Ok::<(), i32>(())
        }));
        assert_eq!(error_writes, 0);

        assert!(!write_qpc_result_with(
            STATUS_SUCCESS,
            0x3000,
            0x3008,
            1,
            2,
            |addr, _| if addr == 0x3008 { Err(-1) } else { Ok(()) }
        ));
    }
}
