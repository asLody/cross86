//! PE volatile-metadata lookup for per-instruction x86 memory ordering.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use iced_x86::{Code, Decoder, DecoderOptions, Instruction};
use runtime::compile::{CodeImage, MemoryOrderOverride};
use spin::{Once, RwLock};

use crate::{memory, ntdll};

const IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG: usize = 10;
const IMAGE_DIRECTORY_ENTRY_IAT: usize = 12;
const PE32_PLUS_OPTIONAL_HEADER_MAGIC: u16 = 0x20b;
const PE32_PLUS_DATA_DIRECTORY_OFFSET: usize = 112;
const IMAGE_EXPORT_DIRECTORY_SIZE: usize = 40;
const LOAD_CONFIG_VOLATILE_METADATA_OFFSET: usize = 0x100;
const LOAD_CONFIG_MIN_SIZE: usize = 0x108;
const VOLATILE_METADATA_HEADER_SIZE: usize = 0x18;
const MAX_METADATA_TABLE_BYTES: usize = 64 * 1024 * 1024;
const IMAGE_SECTION_HEADER_SIZE: usize = 40;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;
const MAX_PE_SECTIONS: usize = 96;
const MAX_UNITY_EXECUTABLE_BYTES: usize = 256 * 1024 * 1024;
const UNITY_SCAN_CHUNK_BYTES: usize = 1024 * 1024;
const X86_MAX_INSTRUCTION_BYTES: usize = 15;
const MEM_IMAGE: u32 = 0x0100_0000;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct AddressRange {
    pub(crate) start: u64,
    pub(crate) end: u64,
}

impl AddressRange {
    fn contains(self, address: u64) -> bool {
        address >= self.start && address < self.end
    }

    fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

struct PeImage {
    section_table: u64,
    section_count: usize,
    image_size: u64,
    export_directory: Option<u64>,
    iat_range: Option<AddressRange>,
}

enum PeMetadata {
    Absent,
    Present(ModuleMetadata),
    Invalid,
}

struct ModuleMetadata {
    mapping: AddressRange,
    accesses: Box<[u64]>,
    coverage: MetadataCoverage,
    read_only_ranges: Box<[AddressRange]>,
    guest_profile: Once<u64>,
}

enum MetadataCoverage {
    ValidRanges(Box<[AddressRange]>),
    Sparse,
}

impl ModuleMetadata {
    fn new(mapping: AddressRange, accesses: Box<[u64]>, coverage: MetadataCoverage) -> Self {
        Self {
            mapping,
            accesses,
            coverage,
            read_only_ranges: Box::default(),
            guest_profile: Once::new(),
        }
    }

    fn with_read_only_ranges(mut self, read_only_ranges: Box<[AddressRange]>) -> Self {
        self.read_only_ranges = read_only_ranges;
        self
    }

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
        let MetadataCoverage::ValidRanges(valid_ranges) = &self.coverage else {
            return if self.accesses.binary_search(&address).is_ok() {
                MemoryOrderOverride::Ordered
            } else {
                MemoryOrderOverride::Inherit
            };
        };
        let range_index = valid_ranges.partition_point(|range| range.start <= address);
        let Some(range) = range_index
            .checked_sub(1)
            .and_then(|index| valid_ranges.get(index))
        else {
            return MemoryOrderOverride::Inherit;
        };
        if !range.contains(address) {
            return MemoryOrderOverride::Inherit;
        }
        if self.accesses.binary_search(&address).is_ok() {
            MemoryOrderOverride::Ordered
        } else {
            MemoryOrderOverride::Relaxed
        }
    }

    fn fill_orders(&self, addresses: &[u64], out: &mut [MemoryOrderOverride]) {
        let len = addresses.len().min(out.len());
        match &self.coverage {
            MetadataCoverage::Sparse => {
                if self.accesses.is_empty() {
                    out[..len].fill(MemoryOrderOverride::Inherit);
                    return;
                }
                let mut cursor = 0_usize;
                let mut prev = 0_u64;
                let mut has_cursor = false;
                for (&address, slot) in addresses[..len].iter().zip(&mut out[..len]) {
                    if has_cursor && address >= prev {
                        cursor = advance_access_cursor(&self.accesses, cursor, address);
                    } else {
                        cursor = self.accesses.partition_point(|&value| value < address);
                        has_cursor = true;
                    }
                    prev = address;
                    *slot = if self.accesses.get(cursor).copied() == Some(address) {
                        MemoryOrderOverride::Ordered
                    } else {
                        MemoryOrderOverride::Inherit
                    };
                }
            }
            MetadataCoverage::ValidRanges(valid_ranges) => {
                if valid_ranges.is_empty() {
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
                    } else if let Some(found) = valid_ranges
                        .partition_point(|item| item.start <= address)
                        .checked_sub(1)
                        .and_then(|index| valid_ranges.get(index).copied())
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
                    if self.accesses.is_empty() {
                        *slot = MemoryOrderOverride::Relaxed;
                        continue;
                    }
                    if has_cursor && address >= prev {
                        cursor = advance_access_cursor(&self.accesses, cursor, address);
                    } else {
                        cursor = self.accesses.partition_point(|&value| value < address);
                        has_cursor = true;
                    }
                    prev = address;
                    *slot = if self.accesses.get(cursor).copied() == Some(address) {
                        MemoryOrderOverride::Ordered
                    } else {
                        MemoryOrderOverride::Relaxed
                    };
                }
            }
        }
    }

    fn retry_without_cache(&self, image_memory: bool, registered: bool) -> bool {
        image_memory
            && !registered
            && self.accesses.is_empty()
            && match &self.coverage {
                MetadataCoverage::Sparse => true,
                MetadataCoverage::ValidRanges(ranges) => ranges.is_empty(),
            }
    }

    /// The artifact cache asks for this several times per translation in the
    /// module, so the digest is computed once.
    fn cache_guest_profile(&self) -> u64 {
        *self.guest_profile.call_once(|| self.hash_guest_profile())
    }

    fn hash_guest_profile(&self) -> u64 {
        const CHUNK_ACCESSES: usize = 512;

        let mut hasher = blake3::Hasher::new();
        hasher.update(b"cross86-arm64ec-memory-order-v1\0");
        hasher.update(&(self.mapping.end - self.mapping.start).to_le_bytes());
        hasher.update(&(self.accesses.len() as u64).to_le_bytes());
        // The same bytes as one update per offset, in fewer calls.
        let mut offsets = [0_u8; CHUNK_ACCESSES * 8];
        for chunk in self.accesses.chunks(CHUNK_ACCESSES) {
            for (bytes, &address) in offsets.chunks_exact_mut(8).zip(chunk) {
                bytes.copy_from_slice(&(address - self.mapping.start).to_le_bytes());
            }
            hasher.update(&offsets[..chunk.len() * 8]);
        }
        match &self.coverage {
            MetadataCoverage::Sparse => {
                hasher.update(&[0]);
            }
            MetadataCoverage::ValidRanges(ranges) => {
                hasher.update(&[1]);
                hasher.update(&(ranges.len() as u64).to_le_bytes());
                for range in ranges {
                    hasher.update(&(range.start - self.mapping.start).to_le_bytes());
                    hasher.update(&(range.end - range.start).to_le_bytes());
                }
            }
        }
        if !self.read_only_ranges.is_empty() {
            hasher.update(b"ro-v1\0");
            hasher.update(&(self.read_only_ranges.len() as u64).to_le_bytes());
            for range in &self.read_only_ranges {
                hasher.update(&(range.start - self.mapping.start).to_le_bytes());
                hasher.update(&(range.end - range.start).to_le_bytes());
            }
        }
        let mut bytes = [0; 8];
        bytes.copy_from_slice(&hasher.finalize().as_bytes()[..8]);
        u64::from_le_bytes(bytes).max(1)
    }
}

struct MetadataCache {
    modules: Vec<ModuleMetadata>,
    poisoned: Vec<AddressRange>,
}

impl MetadataCache {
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

    fn insert(&mut self, module: ModuleMetadata) {
        self.modules
            .retain(|cached| !cached.mapping.overlaps(module.mapping));
        let index = self
            .modules
            .partition_point(|cached| cached.mapping.start < module.mapping.start);
        self.modules.insert(index, module);
    }

    fn is_poisoned(&self, address: u64) -> bool {
        self.poisoned
            .partition_point(|range| range.start <= address)
            .checked_sub(1)
            .and_then(|index| self.poisoned.get(index))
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

    fn fill_orders_cached(
        &self,
        addresses: &[u64],
        out: &mut [MemoryOrderOverride],
        offset: usize,
        min_address: u64,
        max_address: u64,
    ) -> Option<usize> {
        let len = addresses.len().min(out.len());
        if offset == 0 && !self.has_poisoned_overlap(min_address, max_address) {
            if let Some(module) = self.module(min_address) {
                if max_address < module.mapping.end {
                    module.fill_orders(&addresses[..len], &mut out[..len]);
                    return None;
                }
            }
        }
        for index in offset..len {
            let address = addresses[index];
            if self.is_poisoned(address) {
                out[index] = MemoryOrderOverride::Inherit;
            } else if let Some(module) = self.module(address) {
                out[index] = module.order(address);
            } else {
                return Some(index);
            }
        }
        None
    }

    fn poison(&mut self, range: AddressRange) -> Vec<AddressRange> {
        if range.start >= range.end {
            return Vec::new();
        }
        let mut affected = Vec::new();
        for module in &self.modules {
            if !module.mapping.overlaps(range) || module.read_only_ranges.is_empty() {
                continue;
            }
            if module
                .read_only_ranges
                .iter()
                .any(|ro| ro.overlaps(range) && !self.is_poisoned(ro.start.max(range.start)))
            {
                affected.push(module.mapping);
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

    fn remove_mapping(&mut self, range: Option<AddressRange>) {
        let Some(range) = range else {
            self.modules.clear();
            self.poisoned.clear();
            return;
        };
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

    fn poison_all_modules(&mut self) -> Vec<AddressRange> {
        let mut affected = Vec::new();
        let mappings: Vec<_> = self
            .modules
            .iter()
            .map(|module| {
                if !module.read_only_ranges.is_empty() {
                    affected.push(module.mapping);
                }
                module.mapping
            })
            .collect();
        self.modules.clear();
        for mapping in mappings {
            let _ = self.poison(mapping);
        }
        affected
    }
}

static CACHE: RwLock<MetadataCache> = RwLock::new(MetadataCache::new());

pub(crate) fn memory_order_override(address: u64) -> MemoryOrderOverride {
    {
        let cache = CACHE.read();
        if cache.is_poisoned(address) {
            return MemoryOrderOverride::Inherit;
        }
        if let Some(module) = cache.module(address) {
            return module.order(address);
        }
    }

    load_module(address)
}

pub(crate) fn fill_memory_order_overrides(addresses: &[u64], out: &mut [MemoryOrderOverride]) {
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
            let cache = CACHE.read();
            cache.fill_orders_cached(addresses, out, offset, min_address, max_address)
        };
        let Some(index) = miss_index else {
            return;
        };
        out[index] = load_module(addresses[index]);
        offset = index + 1;
    }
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

pub(crate) fn is_read_only_data(address: u64) -> bool {
    {
        let cache = CACHE.read();
        if cache.is_poisoned(address) {
            return false;
        }
        if let Some(module) = cache.module(address) {
            return module.is_read_only(address);
        }
    }
    let _ = load_module(address);
    let cache = CACHE.read();
    if cache.is_poisoned(address) {
        return false;
    }
    cache
        .module(address)
        .is_some_and(|module| module.is_read_only(address))
}

pub(crate) fn cache_guest_profile(image: CodeImage) -> Option<u64> {
    let _ = memory_order_override(image.base);
    let cache = CACHE.read();
    if cache.has_poisoned_overlap(image.base, image.end.saturating_sub(1)) {
        return None;
    }
    let module = cache.module(image.base)?;
    (module.mapping.start == image.base && module.mapping.end == image.end)
        .then(|| module.cache_guest_profile())
}

pub(crate) fn poison(range: Option<AddressRange>) -> Vec<AddressRange> {
    let mut cache = CACHE.write();
    match range {
        Some(range) => cache.poison(range),
        None => cache.poison_all_modules(),
    }
}

pub(crate) fn remove_mapping(range: Option<AddressRange>) {
    CACHE.write().remove_mapping(range);
}

fn load_module(address: u64) -> MemoryOrderOverride {
    for _ in 0..2 {
        let sequence = memory::mapping_sequence();
        let Ok(info) = ntdll::query(address as usize) else {
            return MemoryOrderOverride::Inherit;
        };
        let base = info.allocation_base as u64;
        let Some((mapping_start, mapping_end)) = ntdll::allocation_range(address as usize) else {
            return MemoryOrderOverride::Inherit;
        };
        if base == 0 || base != mapping_start || address >= mapping_end {
            return MemoryOrderOverride::Inherit;
        }
        let mapping = AddressRange {
            start: mapping_start,
            end: mapping_end,
        };
        let module = parse_module(mapping);
        if memory::mapping_sequence() != sequence {
            continue;
        }
        if module.retry_without_cache(
            info.kind == MEM_IMAGE,
            ntdll::module_registered(address as usize),
        ) {
            return MemoryOrderOverride::Inherit;
        }

        let mut cache = CACHE.write();
        if cache.is_poisoned(address) {
            return MemoryOrderOverride::Inherit;
        }
        if let Some(existing) = cache.module(address) {
            return existing.order(address);
        }
        let order = module.order(address);
        cache.insert(module);
        return order;
    }
    MemoryOrderOverride::Inherit
}

fn parse_module(mapping: AddressRange) -> ModuleMetadata {
    let ro = read_only_data_ranges(mapping);
    match pe_volatile_metadata(mapping) {
        PeMetadata::Present(metadata) => return metadata.with_read_only_ranges(ro),
        PeMetadata::Invalid => return empty_metadata(mapping).with_read_only_ranges(ro),
        PeMetadata::Absent => {}
    }
    if ntdll::module_basename_eq(mapping.start as usize, b"UnityPlayer.dll")
        || image_export_name_eq(mapping, b"UnityPlayer.dll")
    {
        return synthetic_unity_metadata(mapping).with_read_only_ranges(ro);
    }
    empty_metadata(mapping).with_read_only_ranges(ro)
}

fn empty_metadata(mapping: AddressRange) -> ModuleMetadata {
    ModuleMetadata::new(
        mapping,
        Box::default(),
        MetadataCoverage::ValidRanges(Box::default()),
    )
}

fn pe_volatile_metadata(mapping: AddressRange) -> PeMetadata {
    let Some((load_config, directory_size)) = load_config_directory(mapping) else {
        return PeMetadata::Absent;
    };
    let Some(reported_size) = read_u32(load_config).map(|size| size as usize) else {
        return PeMetadata::Invalid;
    };
    if directory_size != reported_size {
        return PeMetadata::Invalid;
    }
    if reported_size < LOAD_CONFIG_MIN_SIZE {
        return PeMetadata::Absent;
    }
    let Some(metadata_address) = load_config
        .checked_add(LOAD_CONFIG_VOLATILE_METADATA_OFFSET as u64)
        .and_then(read_u64)
    else {
        return PeMetadata::Invalid;
    };
    if metadata_address == 0 {
        return PeMetadata::Absent;
    }
    if !contains_bytes(mapping, metadata_address, VOLATILE_METADATA_HEADER_SIZE) {
        return PeMetadata::Invalid;
    }
    let Some(header) = read_bytes::<VOLATILE_METADATA_HEADER_SIZE>(metadata_address) else {
        return PeMetadata::Invalid;
    };
    let header_size = u32_at(&header, 0) as usize;
    let version = u32_at(&header, 4);
    let access_rva = u32_at(&header, 8) as u64;
    let access_size = u32_at(&header, 12) as usize;
    let ranges_rva = u32_at(&header, 16) as u64;
    let ranges_size = u32_at(&header, 20) as usize;
    if header_size < VOLATILE_METADATA_HEADER_SIZE
        || version == 0
        || access_size % 4 != 0
        || access_size > MAX_METADATA_TABLE_BYTES
        || ranges_size == 0
        || ranges_size % 8 != 0
        || ranges_size > MAX_METADATA_TABLE_BYTES
    {
        return PeMetadata::Invalid;
    }
    let Some(access_address) = table_address(mapping, access_rva, access_size) else {
        return PeMetadata::Invalid;
    };
    let Some(ranges_address) = table_address(mapping, ranges_rva, ranges_size) else {
        return PeMetadata::Invalid;
    };
    let mut access_bytes = Vec::new();
    access_bytes.resize(access_size, 0);
    if memory::read_process_memory(access_address, &mut access_bytes).is_err() {
        return PeMetadata::Invalid;
    }
    let mut range_bytes = Vec::new();
    range_bytes.resize(ranges_size, 0);
    if memory::read_process_memory(ranges_address, &mut range_bytes).is_err() {
        return PeMetadata::Invalid;
    }

    let image_size = mapping.end - mapping.start;
    let mut accesses = Vec::with_capacity(access_size / 4);
    for chunk in access_bytes.chunks_exact(4) {
        let rva = u32::from_le_bytes(chunk.try_into().unwrap_or_else(|_| unreachable!())) as u64;
        if rva >= image_size
            || accesses
                .last()
                .is_some_and(|previous| *previous >= mapping.start + rva)
        {
            return PeMetadata::Invalid;
        }
        accesses.push(mapping.start + rva);
    }

    let mut valid_ranges = Vec::with_capacity(ranges_size / 8);
    for chunk in range_bytes.chunks_exact(8) {
        let start_rva =
            u32::from_le_bytes(chunk[..4].try_into().unwrap_or_else(|_| unreachable!())) as u64;
        let size =
            u32::from_le_bytes(chunk[4..].try_into().unwrap_or_else(|_| unreachable!())) as u64;
        let Some(end_rva) = start_rva.checked_add(size) else {
            return PeMetadata::Invalid;
        };
        if size == 0
            || end_rva > image_size
            || valid_ranges
                .last()
                .is_some_and(|previous: &AddressRange| previous.end > mapping.start + start_rva)
        {
            return PeMetadata::Invalid;
        }
        valid_ranges.push(AddressRange {
            start: mapping.start + start_rva,
            end: mapping.start + end_rva,
        });
    }
    if !accesses_are_covered(&accesses, &valid_ranges) {
        return PeMetadata::Invalid;
    }
    let valid_ranges = exclude_writable_ranges(&valid_ranges);

    PeMetadata::Present(ModuleMetadata::new(
        mapping,
        accesses.into_boxed_slice(),
        MetadataCoverage::ValidRanges(valid_ranges.into_boxed_slice()),
    ))
}

fn synthetic_unity_metadata(mapping: AddressRange) -> ModuleMetadata {
    let accesses = unity_ordered_accesses(mapping).unwrap_or_default();
    sparse_ordered_metadata(mapping, accesses)
}

fn sparse_ordered_metadata(mapping: AddressRange, accesses: Vec<u64>) -> ModuleMetadata {
    ModuleMetadata::new(
        mapping,
        accesses.into_boxed_slice(),
        MetadataCoverage::Sparse,
    )
}

fn unity_ordered_accesses(mapping: AddressRange) -> Option<Vec<u64>> {
    let ranges = executable_ranges(mapping)?;
    let total_bytes = ranges.iter().try_fold(0_usize, |total, range| {
        let size = usize::try_from(range.end - range.start).ok()?;
        total.checked_add(size)
    })?;
    if total_bytes > MAX_UNITY_EXECUTABLE_BYTES {
        return None;
    }

    let mut accesses = Vec::new();
    let mut code = vec![0; UNITY_SCAN_CHUNK_BYTES + X86_MAX_INSTRUCTION_BYTES];
    for range in ranges {
        collect_unity_ordered_range(range, &mut code, &mut accesses);
    }
    accesses.sort_unstable();
    accesses.dedup();
    Some(accesses)
}

fn collect_unity_ordered_range(range: AddressRange, code: &mut [u8], accesses: &mut Vec<u64>) {
    let mut cursor = range.start;
    while cursor < range.end {
        let remaining = usize::try_from(range.end - cursor).unwrap_or(usize::MAX);
        let read_len = remaining.min(code.len());
        if memory::read_process_memory(cursor, &mut code[..read_len]).is_err() {
            return;
        }
        let core_len = remaining.min(UNITY_SCAN_CHUNK_BYTES);
        let consumed = collect_unity_ordered_chunk(cursor, &code[..read_len], core_len, accesses);
        if consumed == 0 {
            return;
        }
        let Some(next) = cursor.checked_add(consumed as u64) else {
            return;
        };
        cursor = next.min(range.end);
    }
}

fn collect_unity_ordered_chunk(
    start: u64,
    code: &[u8],
    core_len: usize,
    accesses: &mut Vec<u64>,
) -> usize {
    let mut decoder = Decoder::with_ip(64, code, start, DecoderOptions::AMD);
    while decoder.can_decode() && decoder.position() < core_len {
        let instruction = decoder.decode();
        if unity_threaded_stream_access(&instruction) {
            accesses.push(instruction.ip());
        }
    }
    decoder.position()
}

fn unity_threaded_stream_access(instruction: &Instruction) -> bool {
    matches!(
        instruction.code(),
        Code::Mov_r16_rm16
            | Code::Mov_rm16_r16
            | Code::Mov_r32_rm32
            | Code::Mov_rm32_r32
            | Code::Mov_r64_rm64
            | Code::Mov_rm64_r64
    ) && matches!(
        instruction.memory_displacement64(),
        0x80 | 0x84 | 0xc0 | 0xc4
    )
}

fn executable_ranges(mapping: AddressRange) -> Option<Vec<AddressRange>> {
    let image = pe_image(mapping)?;
    let mut ranges = Vec::new();
    for index in 0..image.section_count {
        let address = image
            .section_table
            .checked_add((index * IMAGE_SECTION_HEADER_SIZE) as u64)?;
        let section = read_bytes::<IMAGE_SECTION_HEADER_SIZE>(address)?;
        if u32_at(&section, 36) & IMAGE_SCN_MEM_EXECUTE == 0 {
            continue;
        }
        let virtual_size = u32_at(&section, 8) as u64;
        let raw_size = u32_at(&section, 16) as u64;
        let size = if virtual_size == 0 {
            raw_size
        } else {
            virtual_size
        };
        let start_rva = u32_at(&section, 12) as u64;
        let end_rva = start_rva.checked_add(size)?;
        if size == 0 || end_rva > image.image_size {
            return None;
        }
        let range = AddressRange {
            start: mapping.start.checked_add(start_rva)?,
            end: mapping.start.checked_add(end_rva)?,
        };
        if ranges
            .last()
            .is_some_and(|previous: &AddressRange| previous.end > range.start)
        {
            return None;
        }
        ranges.push(range);
    }
    Some(ranges)
}

fn read_only_data_ranges(mapping: AddressRange) -> Box<[AddressRange]> {
    let Some(image) = pe_image(mapping) else {
        return Box::default();
    };
    let mut ranges = Vec::new();
    for index in 0..image.section_count {
        let Some(address) = image
            .section_table
            .checked_add((index * IMAGE_SECTION_HEADER_SIZE) as u64)
        else {
            return Box::default();
        };
        let Some(section) = read_bytes::<IMAGE_SECTION_HEADER_SIZE>(address) else {
            return Box::default();
        };
        let chars = u32_at(&section, 36);
        if chars & IMAGE_SCN_MEM_WRITE != 0 {
            continue;
        }
        let virtual_size = u32_at(&section, 8) as u64;
        let raw_size = u32_at(&section, 16) as u64;
        let size = if virtual_size == 0 {
            raw_size
        } else {
            virtual_size
        };
        let start_rva = u32_at(&section, 12) as u64;
        let Some(end_rva) = start_rva.checked_add(size) else {
            return Box::default();
        };
        if size == 0 || end_rva > image.image_size {
            continue;
        }
        let (Some(start), Some(end)) = (
            mapping.start.checked_add(start_rva),
            mapping.start.checked_add(end_rva),
        ) else {
            continue;
        };
        if let Some(iat) = image.iat_range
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
                ranges.push(AddressRange {
                    start: iat.end,
                    end,
                });
            }
        } else {
            ranges.push(AddressRange { start, end });
        }
    }
    ranges.sort_unstable_by_key(|range| range.start);
    exclude_writable_ranges(&ranges).into_boxed_slice()
}

fn pe_image(mapping: AddressRange) -> Option<PeImage> {
    if !contains_bytes(mapping, mapping.start, 64) {
        return None;
    }
    let dos = read_bytes::<64>(mapping.start)?;
    if dos[..2] != *b"MZ" {
        return None;
    }
    let nt_address = mapping.start.checked_add(u32_at(&dos, 0x3c) as u64)?;
    if !contains_bytes(mapping, nt_address, 24) {
        return None;
    }
    let nt = read_bytes::<24>(nt_address)?;
    if nt[..4] != *b"PE\0\0" {
        return None;
    }
    let section_count = u16::from_le_bytes(nt[6..8].try_into().ok()?) as usize;
    let optional_size = u16::from_le_bytes(nt[20..22].try_into().ok()?) as usize;
    if section_count == 0 || section_count > MAX_PE_SECTIONS {
        return None;
    }
    let optional_address = nt_address.checked_add(24)?;
    if !contains_bytes(mapping, optional_address, optional_size) {
        return None;
    }
    let mut optional = vec![0; optional_size];
    memory::read_process_memory(optional_address, &mut optional).ok()?;
    if optional_size < PE32_PLUS_DATA_DIRECTORY_OFFSET
        || u16::from_le_bytes(optional[..2].try_into().ok()?) != PE32_PLUS_OPTIONAL_HEADER_MAGIC
    {
        return None;
    }
    let image_size = u32_at(&optional, 56) as u64;
    if image_size == 0 || image_size > mapping.end - mapping.start {
        return None;
    }
    let section_table = optional_address.checked_add(optional_size as u64)?;
    let section_bytes = section_count.checked_mul(IMAGE_SECTION_HEADER_SIZE)?;
    if !contains_bytes(mapping, section_table, section_bytes) {
        return None;
    }
    let directory_count = u32_at(&optional, 108) as usize;
    let export_directory =
        if directory_count != 0 && optional_size >= PE32_PLUS_DATA_DIRECTORY_OFFSET + 8 {
            let rva = u32_at(&optional, PE32_PLUS_DATA_DIRECTORY_OFFSET) as u64;
            let size = u32_at(&optional, PE32_PLUS_DATA_DIRECTORY_OFFSET + 4) as u64;
            let end = rva.checked_add(size)?;
            if rva != 0 && size >= IMAGE_EXPORT_DIRECTORY_SIZE as u64 && end <= image_size {
                mapping.start.checked_add(rva)
            } else {
                None
            }
        } else {
            None
        };
    let iat_offset = PE32_PLUS_DATA_DIRECTORY_OFFSET + IMAGE_DIRECTORY_ENTRY_IAT * 8;
    let iat_range = if directory_count > IMAGE_DIRECTORY_ENTRY_IAT && optional_size >= iat_offset + 8
    {
        let rva = u32_at(&optional, iat_offset) as u64;
        let size = u32_at(&optional, iat_offset + 4) as u64;
        let end_rva = rva.checked_add(size)?;
        if rva != 0 && size != 0 && end_rva <= image_size {
            Some(AddressRange {
                start: mapping.start.checked_add(rva)?,
                end: mapping.start.checked_add(end_rva)?,
            })
        } else {
            None
        }
    } else {
        None
    };
    Some(PeImage {
        section_table,
        section_count,
        image_size,
        export_directory,
        iat_range,
    })
}

fn image_export_name_eq(mapping: AddressRange, expected: &[u8]) -> bool {
    let Some(directory) = pe_image(mapping).and_then(|image| image.export_directory) else {
        return false;
    };
    let Some(export) = read_bytes::<IMAGE_EXPORT_DIRECTORY_SIZE>(directory) else {
        return false;
    };
    let Some(address) = mapping.start.checked_add(u32_at(&export, 12) as u64) else {
        return false;
    };
    let Some(length) = expected.len().checked_add(1) else {
        return false;
    };
    if !contains_bytes(mapping, address, length) {
        return false;
    }
    let mut name = vec![0; length];
    if memory::read_process_memory(address, &mut name).is_err() {
        return false;
    }
    name.last() == Some(&0) && name[..expected.len()].eq_ignore_ascii_case(expected)
}

fn table_address(mapping: AddressRange, rva: u64, size: usize) -> Option<u64> {
    let start = mapping.start.checked_add(rva)?;
    let end = start.checked_add(size as u64)?;
    (start >= mapping.start && end <= mapping.end).then_some(start)
}

fn load_config_directory(mapping: AddressRange) -> Option<(u64, usize)> {
    if !contains_bytes(mapping, mapping.start, 64) {
        return None;
    }
    let dos = read_bytes::<64>(mapping.start)?;
    if dos[..2] != *b"MZ" {
        return None;
    }
    let nt_offset = u32_at(&dos, 0x3c) as u64;
    let nt_address = mapping.start.checked_add(nt_offset)?;
    if !contains_bytes(mapping, nt_address, 24) {
        return None;
    }
    let nt = read_bytes::<24>(nt_address)?;
    if nt[..4] != *b"PE\0\0" {
        return None;
    }
    let optional_size = u16::from_le_bytes(nt[20..22].try_into().ok()?) as usize;
    let load_config_offset = PE32_PLUS_DATA_DIRECTORY_OFFSET
        .checked_add(IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG.checked_mul(8)?)?;
    if optional_size < load_config_offset + 8 {
        return None;
    }
    let optional_address = nt_address.checked_add(24)?;
    if !contains_bytes(mapping, optional_address, optional_size) {
        return None;
    }
    let mut optional = Vec::new();
    optional.resize(optional_size, 0);
    memory::read_process_memory(optional_address, &mut optional).ok()?;
    if u16::from_le_bytes(optional[..2].try_into().ok()?) != PE32_PLUS_OPTIONAL_HEADER_MAGIC {
        return None;
    }
    let image_size = u32_at(&optional, 56) as u64;
    let directory_count = u32_at(&optional, 108) as usize;
    if directory_count <= IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG
        || image_size == 0
        || image_size > mapping.end - mapping.start
    {
        return None;
    }
    let rva = u32_at(&optional, load_config_offset) as u64;
    let size = u32_at(&optional, load_config_offset + 4) as usize;
    let address = mapping.start.checked_add(rva)?;
    let inside_image = rva
        .checked_add(size as u64)
        .is_some_and(|end| end <= image_size);
    (size != 0 && inside_image && contains_bytes(mapping, address, size)).then_some((address, size))
}

fn contains_bytes(mapping: AddressRange, start: u64, size: usize) -> bool {
    start >= mapping.start
        && start
            .checked_add(size as u64)
            .is_some_and(|end| end <= mapping.end)
}

fn accesses_are_covered(accesses: &[u64], ranges: &[AddressRange]) -> bool {
    let mut access_index = 0;
    for range in ranges {
        if accesses
            .get(access_index)
            .is_some_and(|address| *address < range.start)
        {
            return false;
        }
        while accesses
            .get(access_index)
            .is_some_and(|address| *address < range.end)
        {
            access_index += 1;
        }
    }
    access_index == accesses.len()
}

fn exclude_writable_ranges(ranges: &[AddressRange]) -> Vec<AddressRange> {
    let mut result: Vec<AddressRange> = Vec::new();
    for range in ranges {
        let mut cursor = range.start;
        while cursor < range.end {
            let Ok(info) = ntdll::query(cursor as usize) else {
                break;
            };
            let region_start = (info.base_address as u64).max(cursor);
            let region_end = (info.base_address as u64)
                .saturating_add(info.region_size as u64)
                .min(range.end);
            if region_end <= cursor {
                break;
            }
            if !memory::protection(info.protection).contains(runtime::memory::MemoryPerms::WRITE) {
                if let Some(last) = result.last_mut()
                    && last.end == region_start
                {
                    last.end = region_end;
                } else {
                    result.push(AddressRange {
                        start: region_start,
                        end: region_end,
                    });
                }
            }
            cursor = region_end;
        }
    }
    result
}

fn read_u32(address: u64) -> Option<u32> {
    read_bytes::<4>(address).map(u32::from_le_bytes)
}

fn read_u64(address: u64) -> Option<u64> {
    read_bytes::<8>(address).map(u64::from_le_bytes)
}

fn read_bytes<const N: usize>(address: u64) -> Option<[u8; N]> {
    let mut bytes = [0; N];
    memory::read_process_memory(address, &mut bytes).ok()?;
    Some(bytes)
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .unwrap_or_else(|_| unreachable!()),
    )
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use iced_x86::{Decoder, DecoderOptions};

    use super::{
        AddressRange, MemoryOrderOverride, MetadataCache, MetadataCoverage, ModuleMetadata,
        collect_unity_ordered_chunk, sparse_ordered_metadata, unity_threaded_stream_access,
    };

    #[test]
    fn valid_ranges_relax_only_unlisted_instructions() {
        let module = ModuleMetadata::new(
            AddressRange {
                start: 0x1000,
                end: 0x3000,
            },
            [0x1810, 0x1900].into(),
            MetadataCoverage::ValidRanges(
                [AddressRange {
                    start: 0x1800,
                    end: 0x1a00,
                }]
                .into(),
            ),
        );
        assert_eq!(module.order(0x17ff), MemoryOrderOverride::Inherit);
        assert_eq!(module.order(0x1800), MemoryOrderOverride::Relaxed);
        assert_eq!(module.order(0x1810), MemoryOrderOverride::Ordered);
        assert_eq!(module.order(0x1900), MemoryOrderOverride::Ordered);
        assert_eq!(module.order(0x19ff), MemoryOrderOverride::Relaxed);
        assert_eq!(module.order(0x1a00), MemoryOrderOverride::Inherit);
    }

    #[test]
    fn unity_synthetic_metadata_orders_only_selected_addresses() {
        let mapping = AddressRange {
            start: 0x1000,
            end: 0x3000,
        };
        let module = sparse_ordered_metadata(mapping, vec![0x1810, 0x1900]);
        assert_eq!(module.order(0x180f), MemoryOrderOverride::Inherit);
        assert_eq!(module.order(0x1810), MemoryOrderOverride::Ordered);
        assert_eq!(module.order(0x1811), MemoryOrderOverride::Inherit);
        assert_eq!(module.order(0x1900), MemoryOrderOverride::Ordered);
    }

    #[test]
    fn incomplete_image_metadata_is_retried_without_caching() {
        let mapping = AddressRange {
            start: 0x1000,
            end: 0x3000,
        };
        let empty =
            ModuleMetadata::new(mapping, [].into(), MetadataCoverage::ValidRanges([].into()));
        assert!(empty.retry_without_cache(true, false));
        assert!(!empty.retry_without_cache(true, true));
        assert!(!empty.retry_without_cache(false, false));

        let sparse = sparse_ordered_metadata(mapping, vec![]);
        assert!(sparse.retry_without_cache(true, false));
        assert!(!sparse.retry_without_cache(true, true));
        assert!(!sparse.retry_without_cache(false, false));
        let sparse = sparse_ordered_metadata(mapping, vec![0x1810]);
        assert!(!sparse.retry_without_cache(true, false));
    }

    #[test]
    fn cache_guest_profile_uses_relative_policy_addresses() {
        let first = sparse_ordered_metadata(
            AddressRange {
                start: 0x1000,
                end: 0x3000,
            },
            vec![0x1810, 0x1900],
        );
        let rebased = sparse_ordered_metadata(
            AddressRange {
                start: 0x5000,
                end: 0x7000,
            },
            vec![0x5810, 0x5900],
        );
        let changed = sparse_ordered_metadata(
            AddressRange {
                start: 0x5000,
                end: 0x7000,
            },
            vec![0x5810, 0x5904],
        );

        assert_eq!(first.cache_guest_profile(), rebased.cache_guest_profile());
        assert_ne!(first.cache_guest_profile(), changed.cache_guest_profile());
    }

    #[test]
    fn cache_guest_profile_keeps_the_per_offset_digest() {
        let mapping = AddressRange {
            start: 0x10_0000,
            end: 0x90_0000,
        };
        let accesses = (0..1500)
            .map(|index| 0x10_1000 + index * 12)
            .collect::<Vec<u64>>();
        let module = ModuleMetadata::new(
            mapping,
            accesses.clone().into(),
            MetadataCoverage::ValidRanges([mapping].into()),
        );

        let mut hasher = blake3::Hasher::new();
        hasher.update(b"cross86-arm64ec-memory-order-v1\0");
        hasher.update(&(mapping.end - mapping.start).to_le_bytes());
        hasher.update(&(accesses.len() as u64).to_le_bytes());
        for address in accesses {
            hasher.update(&(address - mapping.start).to_le_bytes());
        }
        hasher.update(&[1]);
        hasher.update(&1_u64.to_le_bytes());
        hasher.update(&0_u64.to_le_bytes());
        hasher.update(&(mapping.end - mapping.start).to_le_bytes());
        let mut bytes = [0; 8];
        bytes.copy_from_slice(&hasher.finalize().as_bytes()[..8]);

        assert_eq!(
            module.cache_guest_profile(),
            u64::from_le_bytes(bytes).max(1)
        );
        assert_eq!(module.cache_guest_profile(), module.hash_guest_profile());
    }

    #[test]
    fn unity_pattern_matches_fex_scalar_mov_rule() {
        for bytes in [
            &[0x48, 0x8b, 0x81, 0xc0, 0x00, 0x00, 0x00][..],
            &[0x89, 0x81, 0x80, 0x00, 0x00, 0x00][..],
            &[0x66, 0x89, 0x81, 0x84, 0x00, 0x00, 0x00][..],
        ] {
            assert!(unity_threaded_stream_access(&decode_one(bytes)));
        }
        for bytes in [
            &[0x8a, 0x81, 0x80, 0x00, 0x00, 0x00][..],
            &[0x8b, 0x81, 0x88, 0x00, 0x00, 0x00][..],
            &[0x48, 0x8b, 0xc1][..],
        ] {
            assert!(!unity_threaded_stream_access(&decode_one(bytes)));
        }
    }

    #[test]
    fn unity_scan_keeps_an_instruction_crossing_a_chunk() {
        let mut code = vec![0x90; 5];
        code.extend_from_slice(&[0x48, 0x8b, 0x81, 0xc0, 0x00, 0x00, 0x00]);
        let mut accesses = Vec::new();
        let consumed = collect_unity_ordered_chunk(0x1000, &code, 8, &mut accesses);
        assert_eq!(consumed, code.len());
        assert_eq!(accesses, [0x1005]);
    }

    fn decode_one(bytes: &[u8]) -> iced_x86::Instruction {
        let mut decoder = Decoder::with_ip(64, bytes, 0x1000, DecoderOptions::AMD);
        decoder.decode()
    }

    #[test]
    fn writable_ranges_remain_poisoned_until_the_mapping_is_replaced() {
        let mapping = AddressRange {
            start: 0x1000,
            end: 0x3000,
        };
        let mut cache = MetadataCache::new();
        cache.insert(ModuleMetadata::new(
            mapping,
            [].into(),
            MetadataCoverage::ValidRanges([mapping].into()),
        ));
        cache.poison(AddressRange {
            start: 0x1800,
            end: 0x1900,
        });
        assert!(cache.is_poisoned(0x1880));
        assert!(!cache.is_poisoned(0x1700));

        cache.remove_mapping(Some(AddressRange {
            start: 0x1840,
            end: 0x18c0,
        }));
        assert!(cache.is_poisoned(0x1820));
        assert!(!cache.is_poisoned(0x1880));
        assert!(cache.is_poisoned(0x18e0));

        cache.remove_mapping(Some(mapping));
        assert!(!cache.is_poisoned(0x1820));
        assert!(!cache.is_poisoned(0x18e0));
        assert!(cache.module(0x1880).is_none());
    }

    #[test]
    fn batched_fill_orders_matches_single_queries() {
        let mapping_a = AddressRange {
            start: 0x1000,
            end: 0x5000,
        };
        let mapping_b = AddressRange {
            start: 0x8000,
            end: 0xa000,
        };
        let mapping_empty = AddressRange {
            start: 0xc000,
            end: 0xd000,
        };
        let mut cache = MetadataCache::new();
        cache.insert(ModuleMetadata::new(
            mapping_a,
            [0x1100, 0x1108, 0x1140, 0x2200, 0x2204, 0x3800].into(),
            MetadataCoverage::ValidRanges(
                [
                    AddressRange {
                        start: 0x1080,
                        end: 0x1800,
                    },
                    AddressRange {
                        start: 0x2000,
                        end: 0x4000,
                    },
                ]
                .into(),
            ),
        ));
        cache.insert(ModuleMetadata::new(
            mapping_b,
            [0x8010, 0x8200, 0x8204].into(),
            MetadataCoverage::Sparse,
        ));
        cache.insert(super::empty_metadata(mapping_empty));

        let seq_a = [
            0x1000, 0x107f, 0x1080, 0x1100, 0x1100, 0x1104, 0x1108, 0x1140, 0x17ff, 0x1800, 0x1fff,
            0x2000, 0x2200, 0x2204, 0x2208, 0x3800, 0x1100, 0x4000, 0x4fff,
        ];
        let mut batched = vec![MemoryOrderOverride::Inherit; seq_a.len()];
        assert_eq!(
            cache.fill_orders_cached(&seq_a, &mut batched, 0, 0x1000, 0x4fff),
            None
        );
        for (&addr, &got) in seq_a.iter().zip(&batched) {
            let expected = cache.module(addr).unwrap().order(addr);
            assert_eq!(got, expected, "address={addr:#x}");
        }

        let seq_b = [0x8000, 0x8010, 0x8014, 0x8200, 0x8204, 0x8010, 0x9fff];
        let mut batched_b = vec![MemoryOrderOverride::Ordered; seq_b.len()];
        assert_eq!(
            cache.fill_orders_cached(&seq_b, &mut batched_b, 0, 0x8000, 0x9fff),
            None
        );
        for (&addr, &got) in seq_b.iter().zip(&batched_b) {
            assert_eq!(got, cache.module(addr).unwrap().order(addr));
        }

        let seq_empty = [0xc000, 0xc100, 0xcfff];
        let mut batched_empty = vec![MemoryOrderOverride::Ordered; seq_empty.len()];
        assert_eq!(
            cache.fill_orders_cached(&seq_empty, &mut batched_empty, 0, 0xc000, 0xcfff),
            None
        );
        assert!(
            batched_empty
                .iter()
                .all(|&order| order == MemoryOrderOverride::Inherit)
        );

        cache.poison(AddressRange {
            start: 0x2200,
            end: 0x2210,
        });
        let mixed = [0x1100, 0x2200, 0x2204, 0x2210, 0x8200, 0x6000, 0x3800];
        let mut batched_mixed = vec![MemoryOrderOverride::Inherit; mixed.len()];
        let miss = cache.fill_orders_cached(&mixed, &mut batched_mixed, 0, 0x1100, 0x8200);
        assert_eq!(miss, Some(5));
        for index in 0..5 {
            let addr = mixed[index];
            let expected = if cache.is_poisoned(addr) {
                MemoryOrderOverride::Inherit
            } else {
                cache.module(addr).unwrap().order(addr)
            };
            assert_eq!(batched_mixed[index], expected, "index={index}");
        }
    }
}
