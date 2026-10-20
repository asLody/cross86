use alloc::vec::Vec;

use runtime::compile::CodeSource;
use runtime::frontend::Frontend;
use runtime::memory::{
    ExecutableRange, FrontendMemoryError, GuestRange, MemoryPerms, SmcWriteAlias,
};

use crate::ntdll;

const MEM_COMMIT: u32 = 0x1000;
const PAGE_NOCACHE: u32 = 0x200;
const PAGE_WRITECOMBINE: u32 = 0x400;

#[derive(Copy, Clone, Debug, Default)]
pub struct Wow64Frontend;

impl CodeSource for Wow64Frontend {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        if guest_rip > u32::MAX as u64 {
            return Err(FrontendMemoryError::Unmapped);
        }
        let first = ntdll::query(guest_rip).map_err(|_| FrontendMemoryError::Unmapped)?;
        if first.state != MEM_COMMIT {
            return Err(FrontendMemoryError::Unmapped);
        }
        if !memory_perms(first.protect).contains(MemoryPerms::EXEC) {
            return Err(FrontendMemoryError::NotExecutable);
        }

        let start = first.base_address as u64;
        let mut end = start
            .checked_add(first.region_size as u64)
            .ok_or(FrontendMemoryError::Fault)?
            .min(1_u64 << 32);
        let allocation = first.allocation_base;

        while end < 1_u64 << 32 {
            let Ok(next) = ntdll::query(end) else {
                break;
            };
            if next.base_address as u64 != end
                || next.allocation_base != allocation
                || next.state != MEM_COMMIT
                || !memory_perms(next.protect).contains(MemoryPerms::EXEC)
            {
                break;
            }
            let Some(next_end) = end.checked_add(next.region_size as u64) else {
                break;
            };
            end = next_end.min(1_u64 << 32);
        }

        Ok(ExecutableRange { start, end })
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        ntdll::read_memory(guest_rip, dst).map_err(|_| FrontendMemoryError::Fault)
    }
}

impl Frontend for Wow64Frontend {
    fn read_memory(&self, guest_addr: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        ntdll::read_memory(guest_addr, dst).map_err(|_| FrontendMemoryError::Fault)
    }

    fn query_memory_perms(&self, guest_addr: u64) -> Result<MemoryPerms, FrontendMemoryError> {
        let info = ntdll::query(guest_addr).map_err(|_| FrontendMemoryError::Unmapped)?;
        if info.state != MEM_COMMIT {
            return Err(FrontendMemoryError::Unmapped);
        }
        if info.protect & ntdll::PAGE_GUARD != 0 {
            return Ok(MemoryPerms::empty());
        }
        Ok(memory_perms(info.protect))
    }

    fn smc_write_aliases(&self, range: GuestRange) -> Vec<SmcWriteAlias> {
        let Ok(info) = ntdll::query(range.start) else {
            return Vec::new();
        };
        let perms = memory_perms(info.protect);
        if !perms.contains(MemoryPerms::WRITE) || !perms.contains(MemoryPerms::EXEC) {
            return Vec::new();
        }
        let start = range.start.max(info.base_address as u64);
        let end = range
            .end
            .min(info.base_address as u64 + info.region_size as u64);
        if start >= end {
            return Vec::new();
        }
        alloc::vec![SmcWriteAlias {
            write_start: start,
            write_end: end,
            exec_start: start,
            exec_end: end,
            write_perms: perms,
        }]
    }
}

pub fn memory_perms(protection: u32) -> MemoryPerms {
    let protection = protection & !(ntdll::PAGE_GUARD | PAGE_NOCACHE | PAGE_WRITECOMBINE);
    match protection {
        ntdll::PAGE_READONLY => MemoryPerms::READ,
        ntdll::PAGE_READWRITE | ntdll::PAGE_WRITECOPY => MemoryPerms::READ | MemoryPerms::WRITE,
        ntdll::PAGE_EXECUTE => MemoryPerms::EXEC,
        ntdll::PAGE_EXECUTE_READ => MemoryPerms::READ | MemoryPerms::EXEC,
        ntdll::PAGE_EXECUTE_READWRITE | ntdll::PAGE_EXECUTE_WRITECOPY => {
            MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC
        }
        _ => MemoryPerms::default(),
    }
}
