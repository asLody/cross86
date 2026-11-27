use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use spin::Mutex;

use runtime::compile::CodeSource;
use runtime::frontend::Frontend;
use runtime::memory::{
    ExecutableRange, FrontendMemoryError, GuestRange, MemoryPerms, SmcWriteAlias,
};

use crate::ntdll;

const MEM_COMMIT: u32 = 0x1000;
const MEM_IMAGE: u32 = 0x0100_0000;
const PAGE_NOCACHE: u32 = 0x200;
const PAGE_WRITECOMBINE: u32 = 0x400;
const PE32_OPTIONAL_HEADER_MAGIC: u16 = 0x10b;
const PE32_DATA_DIRECTORY_OFFSET: usize = 96;
const IMAGE_DIRECTORY_ENTRY_IAT: usize = 12;
const IMAGE_SECTION_HEADER_SIZE: usize = 40;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;
const MAX_PE_SECTIONS: usize = 96;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct RoRange {
    start: u64,
    end: u64,
}

impl RoRange {
    fn contains(self, address: u64) -> bool {
        address >= self.start && address < self.end
    }

    fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

struct RoModule {
    mapping: RoRange,
    ranges: Box<[RoRange]>,
}

impl RoModule {
    fn is_read_only(&self, address: u64) -> bool {
        let index = self.ranges.partition_point(|range| range.start <= address);
        index
            .checked_sub(1)
            .and_then(|i| self.ranges.get(i))
            .is_some_and(|range| range.contains(address))
    }
}

struct RoCache {
    modules: Vec<RoModule>,
    poisoned: Vec<RoRange>,
}

impl RoCache {
    const fn new() -> Self {
        Self {
            modules: Vec::new(),
            poisoned: Vec::new(),
        }
    }

    fn module(&self, address: u64) -> Option<&RoModule> {
        let index = self
            .modules
            .partition_point(|module| module.mapping.start <= address)
            .checked_sub(1)?;
        self.modules[index]
            .mapping
            .contains(address)
            .then_some(&self.modules[index])
    }

    fn is_poisoned(&self, address: u64) -> bool {
        self.poisoned
            .partition_point(|range| range.start <= address)
            .checked_sub(1)
            .and_then(|i| self.poisoned.get(i))
            .is_some_and(|range| range.contains(address))
    }

    fn insert(&mut self, module: RoModule) {
        self.modules
            .retain(|cached| !cached.mapping.overlaps(module.mapping));
        let index = self
            .modules
            .partition_point(|cached| cached.mapping.start < module.mapping.start);
        self.modules.insert(index, module);
    }

    fn poison(&mut self, range: RoRange) -> Vec<(u64, u64)> {
        if range.start >= range.end {
            return Vec::new();
        }
        let mut affected = Vec::new();
        for module in &self.modules {
            if !module.mapping.overlaps(range) || module.ranges.is_empty() {
                continue;
            }
            if module.ranges.iter().any(|ro| {
                ro.overlaps(range) && !self.is_poisoned(ro.start.max(range.start))
            }) {
                affected.push((module.mapping.start, module.mapping.end));
            }
        }
        let mut merged = range;
        self.poisoned.retain(|cached| {
            if cached.overlaps(merged) || cached.end == merged.start || merged.end == cached.start {
                merged.start = merged.start.min(cached.start);
                merged.end = merged.end.max(cached.end);
                false
            } else {
                true
            }
        });
        let index = self
            .poisoned
            .partition_point(|cached| cached.start < merged.start);
        self.poisoned.insert(index, merged);
        affected
    }

    fn remove(&mut self, range: RoRange) {
        if range.start >= range.end {
            return;
        }
        self.modules
            .retain(|module| !module.mapping.overlaps(range));
        let old = core::mem::take(&mut self.poisoned);
        for poisoned in old {
            if !poisoned.overlaps(range) {
                self.poisoned.push(poisoned);
                continue;
            }
            if poisoned.start < range.start {
                self.poisoned.push(RoRange {
                    start: poisoned.start,
                    end: range.start.min(poisoned.end),
                });
            }
            if poisoned.end > range.end {
                self.poisoned.push(RoRange {
                    start: range.end.max(poisoned.start),
                    end: poisoned.end,
                });
            }
        }
    }
}

static RO_CACHE: Mutex<RoCache> = Mutex::new(RoCache::new());

pub(crate) fn poison_read_only(start: u64, end: u64) -> Vec<(u64, u64)> {
    RO_CACHE.lock().poison(RoRange { start, end })
}

pub(crate) fn remove_read_only(start: u64, end: u64) {
    RO_CACHE.lock().remove(RoRange { start, end });
}

fn read_bytes<const N: usize>(address: u64) -> Option<[u8; N]> {
    let mut bytes = [0_u8; N];
    ntdll::read_memory(address, &mut bytes).ok()?;
    Some(bytes)
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .unwrap_or([0; 4]),
    )
}

fn allocation_range_wow64(address: u64) -> Option<RoRange> {
    let info = ntdll::query(address).ok()?;
    if info.memory_type != MEM_IMAGE || info.allocation_base.is_null() {
        return None;
    }
    let start = info.allocation_base as u64;
    let mut end = start;
    while end < (1_u64 << 32) {
        let Ok(region) = ntdll::query(end) else {
            break;
        };
        if region.allocation_base != info.allocation_base || region.region_size == 0 {
            break;
        }
        let Some(next) = (region.base_address as u64).checked_add(region.region_size as u64) else {
            break;
        };
        if next <= end {
            break;
        }
        end = next.min(1_u64 << 32);
    }
    (start < end && address >= start && address < end).then_some(RoRange { start, end })
}

fn exclude_writable_wow64(ranges: &[RoRange]) -> Vec<RoRange> {
    let mut result: Vec<RoRange> = Vec::with_capacity(ranges.len());
    for &range in ranges {
        let mut cursor = range.start;
        while cursor < range.end {
            let Ok(info) = ntdll::query(cursor) else {
                break;
            };
            let region_start = info.base_address as u64;
            let Some(region_end) = region_start.checked_add(info.region_size as u64) else {
                break;
            };
            if region_end <= cursor {
                break;
            }
            let seg_end = region_end.min(range.end);
            let perms = memory_perms(info.protect);
            if info.state == MEM_COMMIT
                && (info.protect & ntdll::PAGE_GUARD) == 0
                && perms.contains(MemoryPerms::READ)
                && !perms.contains(MemoryPerms::WRITE)
            {
                if let Some(last) = result.last_mut()
                    && last.end == cursor
                {
                    last.end = seg_end;
                } else {
                    result.push(RoRange {
                        start: cursor,
                        end: seg_end,
                    });
                }
            }
            cursor = seg_end;
        }
    }
    result
}

fn parse_pe32_read_only(mapping: RoRange) -> Box<[RoRange]> {
    let Some(dos) = read_bytes::<64>(mapping.start) else {
        return Box::default();
    };
    if dos[..2] != *b"MZ" {
        return Box::default();
    }
    let Some(nt_address) = mapping.start.checked_add(u32_at(&dos, 0x3c) as u64) else {
        return Box::default();
    };
    if nt_address.saturating_add(24) > mapping.end {
        return Box::default();
    }
    let Some(nt) = read_bytes::<24>(nt_address) else {
        return Box::default();
    };
    if nt[..4] != *b"PE\0\0" {
        return Box::default();
    }
    let section_count = u16::from_le_bytes([nt[6], nt[7]]) as usize;
    let optional_size = u16::from_le_bytes([nt[20], nt[21]]) as usize;
    if section_count == 0 || section_count > MAX_PE_SECTIONS || optional_size < PE32_DATA_DIRECTORY_OFFSET {
        return Box::default();
    }
    let Some(optional_address) = nt_address.checked_add(24) else {
        return Box::default();
    };
    if optional_address.saturating_add(optional_size as u64) > mapping.end {
        return Box::default();
    }
    let mut optional = vec![0_u8; optional_size];
    if ntdll::read_memory(optional_address, &mut optional).is_err() {
        return Box::default();
    }
    if u16::from_le_bytes([optional[0], optional[1]]) != PE32_OPTIONAL_HEADER_MAGIC {
        return Box::default();
    }
    let image_size = u32_at(&optional, 56) as u64;
    if image_size == 0 || image_size > mapping.end - mapping.start {
        return Box::default();
    }
    let dir_count = u32_at(&optional, PE32_DATA_DIRECTORY_OFFSET - 4) as usize;
    let iat_offset = PE32_DATA_DIRECTORY_OFFSET + IMAGE_DIRECTORY_ENTRY_IAT * 8;
    let iat_range = if dir_count > IMAGE_DIRECTORY_ENTRY_IAT && iat_offset + 8 <= optional.len() {
        let rva = u32_at(&optional, iat_offset) as u64;
        let size = u32_at(&optional, iat_offset + 4) as u64;
        if rva != 0 && size != 0 && rva.saturating_add(size) <= image_size {
            Some(RoRange {
                start: mapping.start + rva,
                end: mapping.start + rva + size,
            })
        } else {
            None
        }
    } else {
        None
    };
    let Some(section_table) = optional_address.checked_add(optional_size as u64) else {
        return Box::default();
    };
    let Some(section_bytes) = section_count.checked_mul(IMAGE_SECTION_HEADER_SIZE) else {
        return Box::default();
    };
    if section_table.saturating_add(section_bytes as u64) > mapping.end {
        return Box::default();
    }
    let mut ranges = Vec::new();
    for index in 0..section_count {
        let Some(addr) = section_table.checked_add((index * IMAGE_SECTION_HEADER_SIZE) as u64) else {
            return Box::default();
        };
        let Some(section) = read_bytes::<IMAGE_SECTION_HEADER_SIZE>(addr) else {
            return Box::default();
        };
        if u32_at(&section, 36) & IMAGE_SCN_MEM_WRITE != 0 {
            continue;
        }
        let virtual_size = u32_at(&section, 8) as u64;
        let raw_size = u32_at(&section, 16) as u64;
        let size = if virtual_size == 0 { raw_size } else { virtual_size };
        let start_rva = u32_at(&section, 12) as u64;
        let Some(end_rva) = start_rva.checked_add(size) else {
            return Box::default();
        };
        if size == 0 || end_rva > image_size {
            continue;
        }
        let start = mapping.start + start_rva;
        let end = mapping.start + end_rva;
        if let Some(iat) = iat_range
            && start < iat.end
            && iat.start < end
        {
            if start < iat.start {
                ranges.push(RoRange { start, end: iat.start });
            }
            if iat.end < end {
                ranges.push(RoRange { start: iat.end, end });
            }
        } else {
            ranges.push(RoRange { start, end });
        }
    }
    ranges.sort_unstable_by_key(|range| range.start);
    exclude_writable_wow64(&ranges).into_boxed_slice()
}

fn is_read_only_data_wow64(address: u64) -> bool {
    if address > u32::MAX as u64 {
        return false;
    }
    {
        let cache = RO_CACHE.lock();
        if cache.is_poisoned(address) {
            return false;
        }
        if let Some(module) = cache.module(address) {
            return module.is_read_only(address);
        }
    }
    let Some(mapping) = allocation_range_wow64(address) else {
        return false;
    };
    let ranges = parse_pe32_read_only(mapping);
    let mut cache = RO_CACHE.lock();
    if cache.is_poisoned(address) {
        return false;
    }
    if let Some(existing) = cache.module(address) {
        return existing.is_read_only(address);
    }
    let module = RoModule { mapping, ranges };
    let result = module.is_read_only(address);
    cache.insert(module);
    result
}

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

    fn has_read_only_data(&self) -> bool {
        true
    }

    fn is_read_only_data(&self, guest_address: u64) -> bool {
        is_read_only_data_wow64(guest_address)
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
