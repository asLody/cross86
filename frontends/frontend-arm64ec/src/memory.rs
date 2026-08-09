use runtime::compile::CodeSource;
use runtime::frontend::Frontend;
use runtime::memory::{ExecutableRange, FrontendMemoryError, MemoryPerms};

use crate::abi::x64_code_range;
use crate::ntdll::{self, MemoryBasicInformation};

const MEM_COMMIT: u32 = 0x1000;
const PAGE_NOACCESS: u32 = 0x01;
const PAGE_READONLY: u32 = 0x02;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_WRITECOPY: u32 = 0x08;
const PAGE_EXECUTE: u32 = 0x10;
const PAGE_EXECUTE_READ: u32 = 0x20;
const PAGE_EXECUTE_READWRITE: u32 = 0x40;
const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
const PAGE_GUARD: u32 = 0x100;

#[derive(Copy, Clone, Debug, Default)]
pub struct Arm64EcFrontend;

impl CodeSource for Arm64EcFrontend {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        let info = query(guest_rip)?;
        if !is_executable(info.protection) {
            return Err(FrontendMemoryError::NotExecutable);
        }
        // SMC write windows can split one allocation into adjacent regions
        // whose protection differs even though an x86 instruction spans them.
        let (start, end) = executable_allocation_range(info);
        let (start, end) =
            x64_code_range(guest_rip, start, end).ok_or(FrontendMemoryError::NotExecutable)?;
        Ok(ExecutableRange { start, end })
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        read_process_memory(guest_rip, dst)
    }
}

impl Frontend for Arm64EcFrontend {
    fn read_memory(&self, guest_addr: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        read_process_memory(guest_addr, dst)
    }

    fn query_memory_perms(&self, guest_addr: u64) -> Result<MemoryPerms, FrontendMemoryError> {
        let info = query(guest_addr)?;
        Ok(protection(info.protection))
    }
}

fn executable_allocation_range(first: MemoryBasicInformation) -> (u64, u64) {
    let allocation = first.allocation_base as u64;
    let mut start = first.base_address as u64;
    let mut end = start.saturating_add(first.region_size as u64);

    for _ in 0..65_536 {
        let Some(address) = start.checked_sub(1) else {
            break;
        };
        let Ok(previous) = query(address) else {
            break;
        };
        let previous_start = previous.base_address as u64;
        let previous_end = previous_start.saturating_add(previous.region_size as u64);
        if previous.allocation_base as u64 != allocation
            || !is_executable(previous.protection)
            || previous_end != start
            || previous_start >= start
        {
            break;
        }
        start = previous_start;
    }

    for _ in 0..65_536 {
        let Ok(next) = query(end) else {
            break;
        };
        let next_start = next.base_address as u64;
        let next_end = next_start.saturating_add(next.region_size as u64);
        if next.allocation_base as u64 != allocation
            || !is_executable(next.protection)
            || next_start != end
            || next_end <= end
        {
            break;
        }
        end = next_end;
    }

    (start, end)
}

fn read_process_memory(mut address: u64, mut dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
    while !dst.is_empty() {
        let info = query(address)?;
        let perms = protection(info.protection);
        if !perms.contains(MemoryPerms::READ) {
            return Err(FrontendMemoryError::Fault);
        }
        let region_end = (info.base_address as u64).saturating_add(info.region_size as u64);
        let available = usize::try_from(region_end.saturating_sub(address))
            .unwrap_or(usize::MAX)
            .min(dst.len());
        if available == 0 {
            return Err(FrontendMemoryError::Fault);
        }
        unsafe {
            core::ptr::copy_nonoverlapping(address as *const u8, dst.as_mut_ptr(), available);
        }
        address = address.saturating_add(available as u64);
        dst = &mut dst[available..];
    }
    Ok(())
}

fn query(address: u64) -> Result<MemoryBasicInformation, FrontendMemoryError> {
    let info = ntdll::query(address as usize).map_err(|_| FrontendMemoryError::Unmapped)?;
    if info.state != MEM_COMMIT || info.protection & (PAGE_GUARD | PAGE_NOACCESS) != 0 {
        return Err(FrontendMemoryError::Unmapped);
    }
    Ok(info)
}

fn protection(value: u32) -> MemoryPerms {
    let base = value & 0xff;
    let mut perms = MemoryPerms::empty();
    if matches!(
        base,
        PAGE_READONLY
            | PAGE_READWRITE
            | PAGE_WRITECOPY
            | PAGE_EXECUTE_READ
            | PAGE_EXECUTE_READWRITE
            | PAGE_EXECUTE_WRITECOPY
    ) {
        perms |= MemoryPerms::READ;
    }
    if matches!(
        base,
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
    ) {
        perms |= MemoryPerms::WRITE;
    }
    if is_executable(base) {
        perms |= MemoryPerms::EXEC;
    }
    perms
}

fn is_executable(value: u32) -> bool {
    matches!(
        value & 0xff,
        PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
    )
}
