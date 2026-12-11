use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};
use spin::RwLock;

use runtime::compile::{CodeSource, MemoryOrderOverride};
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
const IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG: usize = 10;
const IMAGE_DIRECTORY_ENTRY_IAT: usize = 12;
const LOAD_CONFIG32_VOLATILE_METADATA_OFFSET: usize = 0xa0;
const LOAD_CONFIG32_MIN_SIZE: usize = 0xa4;
const VOLATILE_METADATA_HEADER_SIZE: usize = 0x18;
const MAX_METADATA_TABLE_BYTES: usize = 64 * 1024 * 1024;
const IMAGE_SECTION_HEADER_SIZE: usize = 40;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;
const MAX_PE_SECTIONS: usize = 96;
const CODE_RANGE_CACHE_SIZE: usize = 256;
const PERMISSION_CACHE_SIZE: usize = 256;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct AddressRange {
    start: u64,
    end: u64,
}

impl AddressRange {
    const fn contains(self, address: u64) -> bool {
        address >= self.start && address < self.end
    }

    const fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

#[derive(Copy, Clone)]
struct CodeRangeCacheEntry {
    mapping_start: u64,
    mapping_end: u64,
    code_start: u64,
    code_end: u64,
    image_mapping: bool,
    stamp: u64,
}

impl CodeRangeCacheEntry {
    const EMPTY: Self = Self {
        mapping_start: 0,
        mapping_end: 0,
        code_start: 0,
        code_end: 0,
        image_mapping: false,
        stamp: 0,
    };
}

struct CodeRangeCache {
    entries: [CodeRangeCacheEntry; CODE_RANGE_CACHE_SIZE],
    len: usize,
    clock: u64,
}

impl CodeRangeCache {
    const fn new() -> Self {
        Self {
            entries: [CodeRangeCacheEntry::EMPTY; CODE_RANGE_CACHE_SIZE],
            len: 0,
            clock: 0,
        }
    }

    fn find(&self, address: u64) -> Option<CodeRangeCacheEntry> {
        let index = self.entries[..self.len].partition_point(|entry| entry.code_start <= address);
        let index = index.checked_sub(1)?;
        let entry = self.entries[index];
        (address < entry.code_end).then_some(entry)
    }

    fn insert(&mut self, mut entry: CodeRangeCacheEntry) {
        self.invalidate(Some((entry.code_start, entry.code_end)));
        if self.len == CODE_RANGE_CACHE_SIZE {
            let victim = self.entries[..self.len]
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.stamp)
                .map_or(0, |(index, _)| index);
            self.entries.copy_within(victim + 1..self.len, victim);
            self.len -= 1;
        }
        let index =
            self.entries[..self.len].partition_point(|cached| cached.code_start < entry.code_start);
        self.entries.copy_within(index..self.len, index + 1);
        self.clock = self.clock.wrapping_add(1).max(1);
        entry.stamp = self.clock;
        self.entries[index] = entry;
        self.len += 1;
    }

    fn invalidate(&mut self, range: Option<(u64, u64)>) {
        let mut retained = 0;
        for index in 0..self.len {
            let entry = self.entries[index];
            let evict = range.is_none_or(|(start, end)| {
                ranges_overlap(start, end, entry.mapping_start, entry.mapping_end)
                    || ranges_overlap(start, end, entry.code_start, entry.code_end)
            });
            if !evict {
                self.entries[retained] = entry;
                retained += 1;
            }
        }
        self.len = retained;
    }
}

#[derive(Copy, Clone)]
struct PermissionCacheEntry {
    start: u64,
    end: u64,
    perms: MemoryPerms,
    stamp: u64,
}

impl PermissionCacheEntry {
    const EMPTY: Self = Self {
        start: 0,
        end: 0,
        perms: MemoryPerms::empty(),
        stamp: 0,
    };
}

struct PermissionCache {
    entries: [PermissionCacheEntry; PERMISSION_CACHE_SIZE],
    len: usize,
    clock: u64,
}

impl PermissionCache {
    const fn new() -> Self {
        Self {
            entries: [PermissionCacheEntry::EMPTY; PERMISSION_CACHE_SIZE],
            len: 0,
            clock: 0,
        }
    }

    fn find(&self, address: u64) -> Option<MemoryPerms> {
        let index = self.entries[..self.len].partition_point(|entry| entry.start <= address);
        let entry = self.entries.get(index.checked_sub(1)?)?;
        (address < entry.end).then_some(entry.perms)
    }

    fn insert(&mut self, mut entry: PermissionCacheEntry) {
        self.invalidate(Some((entry.start, entry.end)));
        if self.len == PERMISSION_CACHE_SIZE {
            let victim = self.entries[..self.len]
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.stamp)
                .map_or(0, |(index, _)| index);
            self.entries.copy_within(victim + 1..self.len, victim);
            self.len -= 1;
        }
        let index = self.entries[..self.len].partition_point(|cached| cached.start < entry.start);
        self.entries.copy_within(index..self.len, index + 1);
        self.clock = self.clock.wrapping_add(1).max(1);
        entry.stamp = self.clock;
        self.entries[index] = entry;
        self.len += 1;
    }

    fn invalidate(&mut self, range: Option<(u64, u64)>) {
        let mut retained = 0;
        for index in 0..self.len {
            let entry = self.entries[index];
            let evict = range
                .is_none_or(|(start, end)| ranges_overlap(start, end, entry.start, entry.end));
            if !evict {
                self.entries[retained] = entry;
                retained += 1;
            }
        }
        self.len = retained;
    }
}

struct ModuleMetadata {
    mapping: AddressRange,
    read_only_ranges: Box<[AddressRange]>,
    volatile_accesses: Box<[u64]>,
    volatile_valid_ranges: Box<[AddressRange]>,
}

impl ModuleMetadata {
    fn is_read_only(&self, address: u64) -> bool {
        let index = self
            .read_only_ranges
            .partition_point(|range| range.start <= address);
        index
            .checked_sub(1)
            .and_then(|i| self.read_only_ranges.get(i))
            .is_some_and(|range| range.contains(address))
    }

    fn order(&self, address: u64) -> MemoryOrderOverride {
        if self.volatile_valid_ranges.is_empty() {
            return MemoryOrderOverride::Inherit;
        }
        let index = self
            .volatile_valid_ranges
            .partition_point(|range| range.start <= address);
        let Some(range) = index
            .checked_sub(1)
            .and_then(|i| self.volatile_valid_ranges.get(i))
        else {
            return MemoryOrderOverride::Inherit;
        };
        if !range.contains(address) {
            return MemoryOrderOverride::Inherit;
        }
        if self.volatile_accesses.binary_search(&address).is_ok() {
            MemoryOrderOverride::Ordered
        } else {
            MemoryOrderOverride::Relaxed
        }
    }

    fn fill_orders(&self, addresses: &[u64], out: &mut [MemoryOrderOverride]) {
        let len = addresses.len().min(out.len());
        if self.volatile_valid_ranges.is_empty() {
            out[..len].fill(MemoryOrderOverride::Inherit);
            return;
        }
        let mut cached_range: Option<AddressRange> = None;
        let mut cursor = 0_usize;
        let mut prev = 0_u64;
        let mut has_cursor = false;
        for (&address, slot) in addresses[..len].iter().zip(&mut out[..len]) {
            let in_range = if cached_range.is_some_and(|range| range.contains(address)) {
                true
            } else if let Some(found) = self
                .volatile_valid_ranges
                .partition_point(|item| item.start <= address)
                .checked_sub(1)
                .and_then(|i| self.volatile_valid_ranges.get(i).copied())
                .filter(|item| item.contains(address))
            {
                cached_range = Some(found);
                true
            } else {
                false
            };
            if !in_range {
                *slot = MemoryOrderOverride::Inherit;
                continue;
            }
            if self.volatile_accesses.is_empty() {
                *slot = MemoryOrderOverride::Relaxed;
                continue;
            }
            if has_cursor && address >= prev {
                cursor = advance_access_cursor(&self.volatile_accesses, cursor, address);
            } else {
                cursor = self
                    .volatile_accesses
                    .partition_point(|&value| value < address);
                has_cursor = true;
            }
            prev = address;
            *slot = if self.volatile_accesses.get(cursor).copied() == Some(address) {
                MemoryOrderOverride::Ordered
            } else {
                MemoryOrderOverride::Relaxed
            };
        }
    }
}

struct ModuleCache {
    modules: Vec<ModuleMetadata>,
    poisoned: Vec<AddressRange>,
}

impl ModuleCache {
    const fn new() -> Self {
        Self {
            modules: Vec::new(),
            poisoned: Vec::new(),
        }
    }

    fn module(&self, address: u64) -> Option<&ModuleMetadata> {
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

    fn has_poisoned_overlap(&self, min_address: u64, max_address: u64) -> bool {
        if self.poisoned.is_empty() {
            return false;
        }
        let index = self
            .poisoned
            .partition_point(|range| range.end <= min_address);
        self.poisoned
            .get(index)
            .is_some_and(|range| range.start <= max_address)
    }

    fn insert(&mut self, module: ModuleMetadata) {
        self.modules
            .retain(|cached| !cached.mapping.overlaps(module.mapping));
        let index = self
            .modules
            .partition_point(|cached| cached.mapping.start < module.mapping.start);
        self.modules.insert(index, module);
    }

    fn fill_orders_cached(
        &self,
        addresses: &[u64],
        out: &mut [MemoryOrderOverride],
        offset: usize,
        min_address: u64,
        max_address: u64,
    ) -> Option<usize> {
        let len = addresses.len().min(out.len());
        if offset == 0
            && !self.has_poisoned_overlap(min_address, max_address)
            && let Some(module) = self.module(min_address)
            && max_address < module.mapping.end
        {
            module.fill_orders(&addresses[..len], &mut out[..len]);
            return None;
        }
        for index in offset..len {
            let address = addresses[index];
            if address > u32::MAX as u64 || self.is_poisoned(address) {
                out[index] = MemoryOrderOverride::Inherit;
            } else if let Some(module) = self.module(address) {
                out[index] = module.order(address);
            } else {
                return Some(index);
            }
        }
        None
    }

    fn poison(&mut self, range: AddressRange) -> Vec<(u64, u64)> {
        if range.start >= range.end {
            return Vec::new();
        }
        let mut affected = Vec::new();
        for module in &self.modules {
            if !module.mapping.overlaps(range) {
                continue;
            }
            let touches_ro = module
                .read_only_ranges
                .iter()
                .any(|ro| ro.overlaps(range) && !self.is_poisoned(ro.start.max(range.start)));
            let touches_volatile = module.volatile_valid_ranges.iter().any(|valid| {
                valid.overlaps(range) && !self.is_poisoned(valid.start.max(range.start))
            });
            if touches_ro || touches_volatile {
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

    fn remove(&mut self, range: AddressRange) {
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
                self.poisoned.push(AddressRange {
                    start: poisoned.start,
                    end: range.start.min(poisoned.end),
                });
            }
            if poisoned.end > range.end {
                self.poisoned.push(AddressRange {
                    start: range.end.max(poisoned.start),
                    end: poisoned.end,
                });
            }
        }
    }
}

static CODE_RANGE_SEQUENCE: AtomicU64 = AtomicU64::new(1);
static CODE_RANGE_CACHE: RwLock<CodeRangeCache> = RwLock::new(CodeRangeCache::new());
static PERMISSION_CACHE: RwLock<PermissionCache> = RwLock::new(PermissionCache::new());
static MODULE_CACHE: RwLock<ModuleCache> = RwLock::new(ModuleCache::new());

const fn ranges_overlap(a_start: u64, a_end: u64, b_start: u64, b_end: u64) -> bool {
    a_start < b_end && b_start < a_end
}

#[inline]
fn advance_access_cursor(accesses: &[u64], mut cursor: usize, target: u64) -> usize {
    let len = accesses.len();
    if cursor >= len || accesses[cursor] >= target {
        return cursor;
    }
    let mut step = 1_usize;
    loop {
        let next = cursor.saturating_add(step);
        if next >= len {
            return cursor + 1 + accesses[cursor + 1..].partition_point(|&value| value < target);
        }
        if accesses[next] >= target {
            return cursor
                + 1
                + accesses[cursor + 1..=next].partition_point(|&value| value < target);
        }
        cursor = next;
        step = step.saturating_mul(2);
    }
}

pub(crate) fn invalidate_code_range_cache(range: Option<(u64, u64)>) {
    let mut code_ranges = CODE_RANGE_CACHE.write();
    let mut permissions = PERMISSION_CACHE.write();
    CODE_RANGE_SEQUENCE.fetch_add(1, Ordering::Release);
    code_ranges.invalidate(range);
    permissions.invalidate(range);
}

pub(crate) fn invalidate_permission_cache(range: Option<(u64, u64)>) {
    let mut permissions = PERMISSION_CACHE.write();
    CODE_RANGE_SEQUENCE.fetch_add(1, Ordering::Release);
    permissions.invalidate(range);
}

pub(crate) fn poison_read_only(start: u64, end: u64) -> Vec<(u64, u64)> {
    MODULE_CACHE.write().poison(AddressRange { start, end })
}

pub(crate) fn remove_read_only(start: u64, end: u64) {
    MODULE_CACHE.write().remove(AddressRange { start, end });
}

pub(crate) fn clear_module_metadata() {
    *MODULE_CACHE.write() = ModuleCache::new();
}

pub(crate) fn allocation_range(address: u64) -> Option<(u64, u64)> {
    let range = queried_allocation_range(address, ntdll::query(address).ok()?)?;
    Some((range.start, range.end))
}

pub(crate) fn unmask_query(engine: &crate::process::ProcessEngine, address: u32, output: u32) {
    use windows_aarch64::memory::{MemoryRegion, RegionAttributes, guest_protection_region};

    let region = |info: crate::abi::MemoryBasicInformation| {
        let start = info.base_address as u64;
        MemoryRegion {
            start,
            end: start
                .saturating_add(info.region_size as u64)
                .min(1_u64 << 32),
            protection: info.protect,
            attributes: RegionAttributes {
                allocation: info.allocation_base as u64,
                allocation_protection: info.allocation_protect,
                state: info.state,
                kind: info.memory_type,
                partition: info.partition_id,
            },
        }
    };
    let adjusted = engine
        .with_smc_tracker(|tracker| {
            let first = region(ntdll::query(u64::from(address)).ok()?);
            let (protection, size) = guest_protection_region(tracker, first, |start| {
                ntdll::query(start).ok().map(region)
            })?;
            Some((first, protection, size))
        })
        .flatten();
    let Some((first, protection, size)) = adjusted else {
        return;
    };
    let mut info = [0_u8; 28];
    if ntdll::read_memory(u64::from(output), &mut info).is_err() {
        return;
    }
    let field = |offset: usize| {
        u32::from_le_bytes(
            info[offset..offset + 4]
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
        )
    };
    if u64::from(field(0)) != first.start
        || u64::from(field(4)) != first.attributes.allocation
        || field(12) as u64 != first.end - first.start
        || field(16) != first.attributes.state
        || field(20) != first.protection
        || field(24) != first.attributes.kind
    {
        return;
    }
    if let Ok(size) = u32::try_from(size) {
        info[12..16].copy_from_slice(&size.to_le_bytes());
        info[20..24].copy_from_slice(&protection.to_le_bytes());
        let _ = ntdll::write_memory(u64::from(output) + 12, &info[12..24]);
    }
}

pub(crate) fn cached_memory_perms(guest_addr: u64) -> Result<MemoryPerms, FrontendMemoryError> {
    if guest_addr > u32::MAX as u64 {
        return Err(FrontendMemoryError::Unmapped);
    }
    loop {
        let sequence = CODE_RANGE_SEQUENCE.load(Ordering::Acquire);
        let cache = PERMISSION_CACHE.read();
        let entry = cache.find(guest_addr);
        if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) != sequence {
            drop(cache);
            continue;
        }
        if let Some(perms) = entry {
            return Ok(perms);
        }
        drop(cache);

        let info = ntdll::query(guest_addr).map_err(|_| FrontendMemoryError::Unmapped)?;
        if info.state != MEM_COMMIT {
            return Err(FrontendMemoryError::Unmapped);
        }
        if info.protect & ntdll::PAGE_GUARD != 0 {
            return Ok(MemoryPerms::empty());
        }
        let perms = memory_perms(info.protect);
        let start = info.base_address as u64;
        let end = start
            .saturating_add(info.region_size as u64)
            .min(1_u64 << 32);
        if start < end {
            let mut cache = PERMISSION_CACHE.write();
            if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) != sequence {
                continue;
            }
            cache.insert(PermissionCacheEntry {
                start,
                end,
                perms,
                stamp: 0,
            });
        }
        return Ok(perms);
    }
}

fn cached_executable_range(guest_rip: u64) -> Result<ExecutableRange, FrontendMemoryError> {
    if guest_rip > u32::MAX as u64 {
        return Err(FrontendMemoryError::Unmapped);
    }
    loop {
        let sequence = CODE_RANGE_SEQUENCE.load(Ordering::Acquire);
        let cache = CODE_RANGE_CACHE.read();
        let entry = cache.find(guest_rip);
        if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) != sequence {
            drop(cache);
            continue;
        }
        if let Some(entry) = entry {
            return Ok(ExecutableRange {
                start: entry.code_start,
                end: entry.code_end,
            });
        }
        drop(cache);

        let first = ntdll::query(guest_rip).map_err(|_| FrontendMemoryError::Unmapped)?;
        if first.state != MEM_COMMIT {
            return Err(FrontendMemoryError::Unmapped);
        }
        if first.protect & ntdll::PAGE_GUARD != 0
            || !memory_perms(first.protect).contains(MemoryPerms::EXEC)
        {
            return Err(FrontendMemoryError::NotExecutable);
        }

        use windows_aarch64::memory::{Region, executable_extent};
        let region = |info: crate::abi::MemoryBasicInformation| {
            let start = info.base_address as u64;
            Region {
                start,
                end: start
                    .saturating_add(info.region_size as u64)
                    .min(1_u64 << 32),
                allocation: info.allocation_base as u64,
                executable: info.state == MEM_COMMIT
                    && info.protect & ntdll::PAGE_GUARD == 0
                    && memory_perms(info.protect).contains(MemoryPerms::EXEC),
            }
        };
        let allocation = first.allocation_base as u64;
        let image_mapping = first.memory_type == MEM_IMAGE;
        let (start, end) = executable_extent(region(first), 4_096, |address| {
            if address >= 1_u64 << 32 {
                return None;
            }
            ntdll::query(address).ok().map(region)
        });
        let mapping_start = allocation.min(start);
        let mapping_end = end;
        {
            let mut cache = CODE_RANGE_CACHE.write();
            if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) != sequence {
                continue;
            }
            cache.insert(CodeRangeCacheEntry {
                mapping_start,
                mapping_end,
                code_start: start,
                code_end: end,
                image_mapping,
                stamp: 0,
            });
        }
        return Ok(ExecutableRange { start, end });
    }
}

fn cached_static_executable_range(guest_address: u64) -> Option<ExecutableRange> {
    if guest_address > u32::MAX as u64 {
        return None;
    }
    loop {
        let sequence = CODE_RANGE_SEQUENCE.load(Ordering::Acquire);
        let cache = CODE_RANGE_CACHE.read();
        let entry = cache.find(guest_address);
        if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) != sequence {
            drop(cache);
            continue;
        }
        return entry
            .filter(|entry| entry.image_mapping)
            .map(|entry| ExecutableRange {
                start: entry.code_start,
                end: entry.code_end,
            });
    }
}

fn copy_cached_code(guest_rip: u64, dst: &mut [u8]) -> bool {
    #[cfg(all(target_os = "windows", target_arch = "aarch64"))]
    {
        if guest_rip > u32::MAX as u64 {
            return false;
        }
        let Some(end) = guest_rip.checked_add(dst.len() as u64) else {
            return false;
        };
        let cache = CODE_RANGE_CACHE.read();
        let Some(entry) = cache.find(guest_rip) else {
            return false;
        };
        if end > entry.code_end {
            return false;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(guest_rip as usize as *const u8, dst.as_mut_ptr(), dst.len());
        }
        true
    }
    #[cfg(not(all(target_os = "windows", target_arch = "aarch64")))]
    {
        let _ = (guest_rip, dst);
        false
    }
}

fn read_bytes<const N: usize>(address: u64) -> Option<[u8; N]> {
    let mut bytes = [0_u8; N];
    ntdll::read_memory(address, &mut bytes).ok()?;
    Some(bytes)
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap_or([0; 4]))
}

fn contains_bytes(mapping: AddressRange, address: u64, size: usize) -> bool {
    let Some(end) = address.checked_add(size as u64) else {
        return false;
    };
    address >= mapping.start && end <= mapping.end
}

fn table_address(mapping: AddressRange, rva: u64, size: usize) -> Option<u64> {
    if size == 0 {
        return Some(mapping.start);
    }
    let address = mapping.start.checked_add(rva)?;
    contains_bytes(mapping, address, size).then_some(address)
}

fn accesses_are_covered(accesses: &[u64], valid_ranges: &[AddressRange]) -> bool {
    let mut range_index = 0_usize;
    for &address in accesses {
        while range_index < valid_ranges.len() && valid_ranges[range_index].end <= address {
            range_index += 1;
        }
        let Some(range) = valid_ranges.get(range_index) else {
            return false;
        };
        if !range.contains(address) {
            return false;
        }
    }
    true
}

fn parse_pe32_volatile_tables(
    mapping_start: u64,
    image_size: u64,
    access_bytes: &[u8],
    range_bytes: &[u8],
) -> Option<(Box<[u64]>, Vec<AddressRange>)> {
    if access_bytes.len() % 4 != 0
        || access_bytes.len() > MAX_METADATA_TABLE_BYTES
        || range_bytes.is_empty()
        || range_bytes.len() % 8 != 0
        || range_bytes.len() > MAX_METADATA_TABLE_BYTES
    {
        return None;
    }
    let mut accesses = Vec::with_capacity(access_bytes.len() / 4);
    for chunk in access_bytes.chunks_exact(4) {
        let rva = u64::from(u32_at(chunk, 0));
        if rva >= image_size
            || accesses
                .last()
                .is_some_and(|previous| *previous >= mapping_start + rva)
        {
            return None;
        }
        accesses.push(mapping_start + rva);
    }
    let mut valid_ranges = Vec::with_capacity(range_bytes.len() / 8);
    for chunk in range_bytes.chunks_exact(8) {
        let start_rva = u64::from(u32_at(chunk, 0));
        let size = u64::from(u32_at(chunk, 4));
        let end_rva = start_rva.checked_add(size)?;
        if size == 0
            || end_rva > image_size
            || valid_ranges
                .last()
                .is_some_and(|previous: &AddressRange| previous.end > mapping_start + start_rva)
        {
            return None;
        }
        valid_ranges.push(AddressRange {
            start: mapping_start + start_rva,
            end: mapping_start + end_rva,
        });
    }
    if !accesses_are_covered(&accesses, &valid_ranges) {
        return None;
    }
    Some((accesses.into_boxed_slice(), valid_ranges))
}

fn queried_allocation_range(
    address: u64,
    info: crate::abi::MemoryBasicInformation,
) -> Option<AddressRange> {
    if info.allocation_base.is_null() {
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
    (start < end && address >= start && address < end).then_some(AddressRange { start, end })
}

fn exclude_writable_wow64(ranges: &[AddressRange]) -> Vec<AddressRange> {
    let mut result: Vec<AddressRange> = Vec::with_capacity(ranges.len());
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
                    result.push(AddressRange {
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

struct VolatileMetadata {
    accesses: Box<[u64]>,
    valid_ranges: Box<[AddressRange]>,
}

fn parse_pe32_volatile(
    mapping: AddressRange,
    image_size: u64,
    optional: &[u8],
    dir_count: usize,
) -> Option<VolatileMetadata> {
    let lc_offset = PE32_DATA_DIRECTORY_OFFSET + IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG * 8;
    if dir_count <= IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG || lc_offset + 8 > optional.len() {
        return None;
    }
    let lc_rva = u64::from(u32_at(optional, lc_offset));
    let directory_size = u32_at(optional, lc_offset + 4) as usize;
    if lc_rva == 0 || directory_size < LOAD_CONFIG32_MIN_SIZE {
        return None;
    }
    let load_config = mapping.start.checked_add(lc_rva)?;
    if !contains_bytes(mapping, load_config, directory_size) {
        return None;
    }
    let reported_size = u32::from_le_bytes(read_bytes::<4>(load_config)?) as usize;
    if reported_size != directory_size || reported_size < LOAD_CONFIG32_MIN_SIZE {
        return None;
    }
    let meta_ptr_addr = load_config.checked_add(LOAD_CONFIG32_VOLATILE_METADATA_OFFSET as u64)?;
    let metadata_address = u64::from(u32::from_le_bytes(read_bytes::<4>(meta_ptr_addr)?));
    if metadata_address == 0
        || !contains_bytes(mapping, metadata_address, VOLATILE_METADATA_HEADER_SIZE)
    {
        return None;
    }
    let header = read_bytes::<VOLATILE_METADATA_HEADER_SIZE>(metadata_address)?;
    let header_size = u32_at(&header, 0) as usize;
    let version = u32_at(&header, 4);
    let access_rva = u64::from(u32_at(&header, 8));
    let access_size = u32_at(&header, 12) as usize;
    let ranges_rva = u64::from(u32_at(&header, 16));
    let ranges_size = u32_at(&header, 20) as usize;
    if header_size < VOLATILE_METADATA_HEADER_SIZE
        || version == 0
        || access_size % 4 != 0
        || access_size > MAX_METADATA_TABLE_BYTES
        || ranges_size == 0
        || ranges_size % 8 != 0
        || ranges_size > MAX_METADATA_TABLE_BYTES
    {
        return None;
    }
    let access_address = table_address(mapping, access_rva, access_size)?;
    let ranges_address = table_address(mapping, ranges_rva, ranges_size)?;
    let mut access_bytes = vec![0_u8; access_size];
    if access_size > 0 && ntdll::read_memory(access_address, &mut access_bytes).is_err() {
        return None;
    }
    let mut range_bytes = vec![0_u8; ranges_size];
    if ntdll::read_memory(ranges_address, &mut range_bytes).is_err() {
        return None;
    }
    let (accesses, valid_ranges) =
        parse_pe32_volatile_tables(mapping.start, image_size, &access_bytes, &range_bytes)?;
    let valid_ranges = exclude_writable_wow64(&valid_ranges);
    Some(VolatileMetadata {
        accesses,
        valid_ranges: valid_ranges.into_boxed_slice(),
    })
}

fn parse_pe32_module(mapping: AddressRange) -> ModuleMetadata {
    let empty = || ModuleMetadata {
        mapping,
        read_only_ranges: Box::default(),
        volatile_accesses: Box::default(),
        volatile_valid_ranges: Box::default(),
    };
    let Some(dos) = read_bytes::<64>(mapping.start) else {
        return empty();
    };
    if dos[..2] != *b"MZ" {
        return empty();
    }
    let Some(nt_address) = mapping.start.checked_add(u64::from(u32_at(&dos, 0x3c))) else {
        return empty();
    };
    if nt_address.saturating_add(24) > mapping.end {
        return empty();
    }
    let Some(nt) = read_bytes::<24>(nt_address) else {
        return empty();
    };
    if nt[..4] != *b"PE\0\0" {
        return empty();
    }
    let section_count = u16::from_le_bytes([nt[6], nt[7]]) as usize;
    let optional_size = u16::from_le_bytes([nt[20], nt[21]]) as usize;
    if section_count == 0
        || section_count > MAX_PE_SECTIONS
        || optional_size < PE32_DATA_DIRECTORY_OFFSET
    {
        return empty();
    }
    let Some(optional_address) = nt_address.checked_add(24) else {
        return empty();
    };
    if optional_address.saturating_add(optional_size as u64) > mapping.end {
        return empty();
    }
    let mut optional = vec![0_u8; optional_size];
    if ntdll::read_memory(optional_address, &mut optional).is_err() {
        return empty();
    }
    if u16::from_le_bytes([optional[0], optional[1]]) != PE32_OPTIONAL_HEADER_MAGIC {
        return empty();
    }
    let image_size = u64::from(u32_at(&optional, 56));
    if image_size == 0 || image_size > mapping.end - mapping.start {
        return empty();
    }
    let dir_count = u32_at(&optional, PE32_DATA_DIRECTORY_OFFSET - 4) as usize;
    let iat_offset = PE32_DATA_DIRECTORY_OFFSET + IMAGE_DIRECTORY_ENTRY_IAT * 8;
    let iat_range = if dir_count > IMAGE_DIRECTORY_ENTRY_IAT && iat_offset + 8 <= optional.len() {
        let rva = u64::from(u32_at(&optional, iat_offset));
        let size = u64::from(u32_at(&optional, iat_offset + 4));
        if rva != 0 && size != 0 && rva.saturating_add(size) <= image_size {
            Some(AddressRange {
                start: mapping.start + rva,
                end: mapping.start + rva + size,
            })
        } else {
            None
        }
    } else {
        None
    };

    let (volatile_accesses, volatile_valid_ranges) =
        match parse_pe32_volatile(mapping, image_size, &optional, dir_count) {
            Some(meta) => (meta.accesses, meta.valid_ranges),
            None => (Box::default(), Box::default()),
        };

    let Some(section_table) = optional_address.checked_add(optional_size as u64) else {
        return ModuleMetadata {
            mapping,
            read_only_ranges: Box::default(),
            volatile_accesses,
            volatile_valid_ranges,
        };
    };
    let Some(section_bytes) = section_count.checked_mul(IMAGE_SECTION_HEADER_SIZE) else {
        return ModuleMetadata {
            mapping,
            read_only_ranges: Box::default(),
            volatile_accesses,
            volatile_valid_ranges,
        };
    };
    if section_table.saturating_add(section_bytes as u64) > mapping.end {
        return ModuleMetadata {
            mapping,
            read_only_ranges: Box::default(),
            volatile_accesses,
            volatile_valid_ranges,
        };
    }
    let mut raw_sections = vec![0_u8; section_bytes];
    if ntdll::read_memory(section_table, &mut raw_sections).is_err() {
        return ModuleMetadata {
            mapping,
            read_only_ranges: Box::default(),
            volatile_accesses,
            volatile_valid_ranges,
        };
    }
    let mut ranges = Vec::new();
    for section in raw_sections.chunks_exact(IMAGE_SECTION_HEADER_SIZE) {
        if u32_at(section, 36) & IMAGE_SCN_MEM_WRITE != 0 {
            continue;
        }
        let virtual_size = u64::from(u32_at(section, 8));
        let raw_size = u64::from(u32_at(section, 16));
        let size = if virtual_size == 0 {
            raw_size
        } else {
            virtual_size
        };
        let start_rva = u64::from(u32_at(section, 12));
        let Some(end_rva) = start_rva.checked_add(size) else {
            return ModuleMetadata {
                mapping,
                read_only_ranges: Box::default(),
                volatile_accesses,
                volatile_valid_ranges,
            };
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
                ranges.push(AddressRange {
                    start,
                    end: iat.start,
                });
            }
            if iat.end < end {
                ranges.push(AddressRange { start: iat.end, end });
            }
        } else {
            ranges.push(AddressRange { start, end });
        }
    }
    ranges.sort_unstable_by_key(|range| range.start);
    let read_only_ranges = exclude_writable_wow64(&ranges).into_boxed_slice();
    ModuleMetadata {
        mapping,
        read_only_ranges,
        volatile_accesses,
        volatile_valid_ranges,
    }
}

fn load_module_wow64(address: u64) -> bool {
    if address > u32::MAX as u64 {
        return false;
    }
    for _ in 0..2 {
        let sequence = CODE_RANGE_SEQUENCE.load(Ordering::Acquire);
        let Ok(info) = ntdll::query(address) else {
            return false;
        };
        let module = if info.memory_type == MEM_IMAGE {
            let Some(mapping) = queried_allocation_range(address, info) else {
                return false;
            };
            parse_pe32_module(mapping)
        } else if info.state == MEM_COMMIT {
            let start = info.base_address as u64;
            let end = start
                .saturating_add(info.region_size as u64)
                .min(1_u64 << 32);
            if !(start..end).contains(&address) {
                return false;
            }
            ModuleMetadata {
                mapping: AddressRange { start, end },
                read_only_ranges: Default::default(),
                volatile_accesses: Default::default(),
                volatile_valid_ranges: Default::default(),
            }
        } else {
            return false;
        };
        if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) != sequence {
            continue;
        }
        let mut cache = MODULE_CACHE.write();
        if cache.is_poisoned(address) {
            return false;
        }
        if cache.module(address).is_none() {
            cache.insert(module);
        }
        return true;
    }
    false
}

fn is_read_only_data_wow64(address: u64) -> bool {
    if address > u32::MAX as u64 {
        return false;
    }
    {
        let cache = MODULE_CACHE.read();
        if cache.is_poisoned(address) {
            return false;
        }
        if let Some(module) = cache.module(address) {
            return module.is_read_only(address);
        }
    }
    if !load_module_wow64(address) {
        return false;
    }
    let cache = MODULE_CACHE.read();
    if cache.is_poisoned(address) {
        return false;
    }
    cache
        .module(address)
        .is_some_and(|module| module.is_read_only(address))
}

fn memory_order_override_wow64(address: u64) -> MemoryOrderOverride {
    if address > u32::MAX as u64 {
        return MemoryOrderOverride::Inherit;
    }
    {
        let cache = MODULE_CACHE.read();
        if cache.is_poisoned(address) {
            return MemoryOrderOverride::Inherit;
        }
        if let Some(module) = cache.module(address) {
            return module.order(address);
        }
    }
    if !load_module_wow64(address) {
        return MemoryOrderOverride::Inherit;
    }
    let cache = MODULE_CACHE.read();
    if cache.is_poisoned(address) {
        return MemoryOrderOverride::Inherit;
    }
    cache
        .module(address)
        .map_or(MemoryOrderOverride::Inherit, |module| module.order(address))
}

fn fill_memory_order_overrides_wow64(addresses: &[u64], out: &mut [MemoryOrderOverride]) {
    let len = addresses.len().min(out.len());
    if len == 0 {
        return;
    }
    let mut min_address = addresses[0];
    let mut max_address = min_address;
    for &address in &addresses[1..len] {
        min_address = min_address.min(address);
        max_address = max_address.max(address);
    }
    let mut offset = 0;
    while offset < len {
        let miss_index = {
            let cache = MODULE_CACHE.read();
            cache.fill_orders_cached(addresses, out, offset, min_address, max_address)
        };
        let Some(index) = miss_index else {
            return;
        };
        out[index] = memory_order_override_wow64(addresses[index]);
        offset = index + 1;
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct Wow64Frontend;

impl CodeSource for Wow64Frontend {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        cached_executable_range(guest_rip)
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        if copy_cached_code(guest_rip, dst) {
            return Ok(());
        }
        ntdll::read_memory(guest_rip, dst).map_err(|_| FrontendMemoryError::Fault)
    }

    fn supplies_static_executable_ranges(&self) -> bool {
        true
    }

    fn static_executable_range(&self, guest_address: u64) -> Option<ExecutableRange> {
        cached_static_executable_range(guest_address)
    }

    fn has_memory_order_overrides(&self) -> bool {
        true
    }

    fn memory_order_override(&self, guest_rip: u64) -> MemoryOrderOverride {
        memory_order_override_wow64(guest_rip)
    }

    fn fill_memory_order_overrides(&self, guest_rips: &[u64], out: &mut [MemoryOrderOverride]) {
        fill_memory_order_overrides_wow64(guest_rips, out);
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
        cached_memory_perms(guest_addr)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_range_and_permission_caches_lookup_and_invalidate() {
        let mut ranges = CodeRangeCache::new();
        ranges.insert(CodeRangeCacheEntry {
            mapping_start: 0x1000_0000,
            mapping_end: 0x1002_0000,
            code_start: 0x1000_1000,
            code_end: 0x1001_0000,
            image_mapping: true,
            stamp: 0,
        });
        assert!(ranges.find(0x1000_1000).is_some());
        assert!(ranges.find(0x1000_ffff).is_some());
        assert!(ranges.find(0x1001_0000).is_none());
        ranges.invalidate(Some((0x1001_8000, 0x1001_9000)));
        assert!(ranges.find(0x1000_1000).is_none());

        let mut perms = PermissionCache::new();
        perms.insert(PermissionCacheEntry {
            start: 0x2000_0000,
            end: 0x2000_2000,
            perms: MemoryPerms::READ | MemoryPerms::EXEC,
            stamp: 0,
        });
        assert_eq!(
            perms.find(0x2000_1000),
            Some(MemoryPerms::READ | MemoryPerms::EXEC)
        );
        perms.invalidate(Some((0x2000_1000, 0x2000_2000)));
        assert_eq!(perms.find(0x2000_1000), None);
    }

    #[test]
    fn pe32_volatile_tables_parse_and_classify_memory_orders() {
        let mut access_bytes = Vec::new();
        access_bytes.extend_from_slice(&0x1010_u32.to_le_bytes());
        access_bytes.extend_from_slice(&0x1040_u32.to_le_bytes());
        let mut range_bytes = Vec::new();
        range_bytes.extend_from_slice(&0x1000_u32.to_le_bytes());
        range_bytes.extend_from_slice(&0x0100_u32.to_le_bytes());

        let Some((accesses, valid_ranges)) =
            parse_pe32_volatile_tables(0x0040_0000, 0x10000, &access_bytes, &range_bytes)
        else {
            panic!("valid PE32 volatile metadata tables must parse");
        };
        let module = ModuleMetadata {
            mapping: AddressRange {
                start: 0x0040_0000,
                end: 0x0041_0000,
            },
            read_only_ranges: Box::default(),
            volatile_accesses: accesses,
            volatile_valid_ranges: valid_ranges.into_boxed_slice(),
        };

        let addresses = [
            0x0040_0fff,
            0x0040_1000,
            0x0040_1010,
            0x0040_1020,
            0x0040_1040,
            0x0040_1100,
        ];
        let mut out = [MemoryOrderOverride::Inherit; 6];
        module.fill_orders(&addresses, &mut out);
        assert_eq!(
            out,
            [
                MemoryOrderOverride::Inherit,
                MemoryOrderOverride::Relaxed,
                MemoryOrderOverride::Ordered,
                MemoryOrderOverride::Relaxed,
                MemoryOrderOverride::Ordered,
                MemoryOrderOverride::Inherit,
            ]
        );
    }

    #[test]
    fn pe32_volatile_tables_reject_unsorted_or_uncovered_entries() {
        let mut bad_order = Vec::new();
        bad_order.extend_from_slice(&0x1020_u32.to_le_bytes());
        bad_order.extend_from_slice(&0x1010_u32.to_le_bytes());
        let mut ranges = Vec::new();
        ranges.extend_from_slice(&0x1000_u32.to_le_bytes());
        ranges.extend_from_slice(&0x0100_u32.to_le_bytes());
        assert!(parse_pe32_volatile_tables(0x0040_0000, 0x10000, &bad_order, &ranges).is_none());

        let uncovered = 0x2000_u32.to_le_bytes();
        assert!(parse_pe32_volatile_tables(0x0040_0000, 0x10000, &uncovered, &ranges).is_none());
    }

    #[test]
    fn module_cache_poison_reports_volatile_code_modifications() {
        let mut cache = ModuleCache::new();
        cache.insert(ModuleMetadata {
            mapping: AddressRange {
                start: 0x1000_0000,
                end: 0x1001_0000,
            },
            read_only_ranges: Box::default(),
            volatile_accesses: Box::default(),
            volatile_valid_ranges: vec![AddressRange {
                start: 0x1000_1000,
                end: 0x1000_2000,
            }]
            .into_boxed_slice(),
        });
        let affected = cache.poison(AddressRange {
            start: 0x1000_1500,
            end: 0x1000_1600,
        });
        assert_eq!(affected, vec![(0x1000_0000, 0x1001_0000)]);
        assert!(cache.is_poisoned(0x1000_1550));
        assert!(!cache.is_poisoned(0x1000_1000));
    }
}
