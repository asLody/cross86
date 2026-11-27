use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use runtime::compile::{CodeImage, CodeImageId, GuestRange};
use runtime::telemetry::Cross86Telemetry;
use spin::{Mutex, RwLock};

use crate::memory::read_process_memory;
use crate::ntdll;

const MEM_IMAGE: u32 = 0x0100_0000;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_CACHE_CAPACITY: usize = 128;
const IMAGE_SCAN_GATE_COUNT: usize = 128;
const INVALIDATION_LOG_LEN: usize = 2048;
const GLOBAL_INVALIDATION: (u64, u64) = (0, u64::MAX);
const STICKY_UNAVAILABLE_CHURN: u8 = 2;
const STICKY_IMAGE_CHURN: u8 = 4;
const HASH_CHUNK_BYTES: usize = 1024 * 1024;
const MAX_PE_HEADER_BYTES: usize = 64 * 1024;
const MAX_SECTION_COUNT: usize = 128;
const MAX_RELOCATION_BYTES: usize = 64 * 1024 * 1024;
const MAX_RELOCATION_COUNT: usize = 1_048_576;
const IMAGE_DIRECTORY_ENTRY_BASERELOC: usize = 5;
const IMAGE_REL_BASED_ABSOLUTE: u16 = 0;
const IMAGE_REL_BASED_HIGHLOW: u16 = 3;
const IMAGE_REL_BASED_DIR64: u16 = 10;

struct CacheEntry {
    image: CodeImage,
    executable_relocations: Vec<RelocationSite>,
    stable_ranges: Vec<(u64, u64)>,
    identity_ranges: Vec<(u64, u64)>,
    stamp: AtomicU64,
}

struct ScannedImage {
    image: CodeImage,
    executable_relocations: Vec<RelocationSite>,
    stable_ranges: Vec<(u64, u64)>,
    identity_ranges: Vec<(u64, u64)>,
}

struct ImageCache {
    entries: Vec<CacheEntry>,
    unavailable: Vec<(u64, u64, bool)>,
    churn: Vec<(u64, u64, u8)>,
    clock: AtomicU64,
    invalidation_seq: u64,
    invalidation_log: [(u64, u64); INVALIDATION_LOG_LEN],
}

impl ImageCache {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            unavailable: Vec::new(),
            churn: Vec::new(),
            clock: AtomicU64::new(0),
            invalidation_seq: 0,
            invalidation_log: [(0, 0); INVALIDATION_LOG_LEN],
        }
    }

    fn is_unavailable(&self, address: u64) -> bool {
        self.unavailable
            .iter()
            .any(|&(start, end, _)| start <= address && address < end)
    }

    fn mark_unavailable(&mut self, start: u64, end: u64) {
        let sticky = self
            .churn
            .iter()
            .find(|&&(cs, ce, _)| cs == start && ce == end)
            .is_some_and(|&(_, _, count)| count >= STICKY_UNAVAILABLE_CHURN);
        if let Some(existing) = self
            .unavailable
            .iter_mut()
            .find(|(us, ue, _)| *us == start && *ue == end)
        {
            existing.2 |= sticky;
            return;
        }
        if self.unavailable.len() == IMAGE_CACHE_CAPACITY {
            self.unavailable.remove(0);
        }
        self.unavailable.push((start, end, sticky));
    }

    fn bump_churn(&mut self, start: u64, end: u64) -> u8 {
        if let Some(entry) = self
            .churn
            .iter_mut()
            .find(|(cs, ce, _)| *cs == start && *ce == end)
        {
            entry.2 = entry.2.saturating_add(1);
            return entry.2;
        }
        if self.churn.len() == IMAGE_CACHE_CAPACITY {
            self.churn.remove(0);
        }
        self.churn.push((start, end, 1));
        1
    }

    fn find_entry(&self, address: u64) -> Option<&CacheEntry> {
        let entry = self
            .entries
            .iter()
            .find(|entry| entry.image.contains(address))?;
        entry.stamp.store(self.next_stamp(), Ordering::Relaxed);
        Some(entry)
    }

    #[cfg(test)]
    fn find(&self, address: u64) -> Option<CodeImage> {
        self.find_entry(address).map(|entry| entry.image)
    }

    fn insert(&mut self, scanned: ScannedImage) {
        self.entries
            .retain(|entry| entry.image.base != scanned.image.base);
        if self.entries.len() == IMAGE_CACHE_CAPACITY {
            let victim = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.stamp.load(Ordering::Relaxed))
                .map_or(0, |(index, _)| index);
            self.entries.swap_remove(victim);
        }
        let stamp = self.next_stamp();
        self.entries.push(CacheEntry {
            image: scanned.image,
            executable_relocations: scanned.executable_relocations,
            stable_ranges: scanned.stable_ranges,
            identity_ranges: scanned.identity_ranges,
            stamp: AtomicU64::new(stamp),
        });
    }

    fn ranges_are_portable(&self, image: CodeImage, ranges: &[GuestRange]) -> bool {
        let Some(entry) = self.entries.iter().find(|entry| entry.image == image) else {
            return false;
        };
        entry_ranges_are_portable(entry, ranges)
    }

    fn invalidate(&mut self, range: Option<(u64, u64)>) {
        let slot = (self.invalidation_seq as usize) & (INVALIDATION_LOG_LEN - 1);
        self.invalidation_log[slot] = range.unwrap_or(GLOBAL_INVALIDATION);
        self.invalidation_seq = self.invalidation_seq.wrapping_add(1);
        let Some((start, end)) = range else {
            self.entries.clear();
            self.unavailable.clear();
            self.churn.clear();
            return;
        };
        let mut promoted = Vec::new();
        let mut entry_index = 0;
        while entry_index < self.entries.len() {
            let overlapped = self.entries[entry_index]
                .identity_ranges
                .iter()
                .any(|&(lo, hi)| ranges_overlap(start, end, lo, hi));
            if overlapped {
                let removed = self.entries.swap_remove(entry_index);
                let img_start = removed.image.base;
                let img_end = removed.image.end;
                if start <= img_start && img_end <= end {
                    self.churn
                        .retain(|&(cs, ce, _)| !(cs == img_start && ce == img_end));
                } else if self.bump_churn(img_start, img_end) >= STICKY_IMAGE_CHURN {
                    promoted.push((img_start, img_end));
                }
            } else {
                entry_index += 1;
            }
        }
        let mut unavailable_index = 0;
        while unavailable_index < self.unavailable.len() {
            let (us, ue, sticky) = self.unavailable[unavailable_index];
            if !ranges_overlap(start, end, us, ue) {
                unavailable_index += 1;
                continue;
            }
            if start <= us && ue <= end {
                self.unavailable.swap_remove(unavailable_index);
                self.churn.retain(|&(cs, ce, _)| !(cs == us && ce == ue));
                continue;
            }
            if sticky {
                unavailable_index += 1;
                continue;
            }
            if self.bump_churn(us, ue) >= STICKY_UNAVAILABLE_CHURN {
                self.unavailable[unavailable_index].2 = true;
                unavailable_index += 1;
            } else {
                self.unavailable.swap_remove(unavailable_index);
            }
        }
        for (ps, pe) in promoted {
            if !self
                .unavailable
                .iter()
                .any(|&(us, ue, _)| us == ps && ue == pe)
            {
                if self.unavailable.len() == IMAGE_CACHE_CAPACITY {
                    self.unavailable.remove(0);
                }
                self.unavailable.push((ps, pe, true));
            }
        }
    }

    fn overlapped_since(&self, since_seq: u64, ranges: &[(u64, u64)]) -> bool {
        let delta = self.invalidation_seq.wrapping_sub(since_seq);
        if delta == 0 {
            return false;
        }
        if delta > INVALIDATION_LOG_LEN as u64 {
            return true;
        }
        for offset in 0..delta {
            let slot = (since_seq.wrapping_add(offset) as usize) & (INVALIDATION_LOG_LEN - 1);
            let (start, end) = self.invalidation_log[slot];
            if ranges
                .iter()
                .any(|&(lo, hi)| ranges_overlap(start, end, lo, hi))
            {
                return true;
            }
        }
        false
    }

    fn next_stamp(&self) -> u64 {
        self.clock
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1)
            .max(1)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct Section {
    virtual_address: u32,
    mapped_size: u32,
    characteristics: u32,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct RelocationDirectory {
    virtual_address: u32,
    size: u32,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct RelocationSite {
    virtual_address: u32,
    width: u8,
}

struct PeLayout {
    image_size: u32,
    #[cfg(test)]
    preferred_base: u64,
    image_base_offset: usize,
    image_base_len: usize,
    relocations: Option<RelocationDirectory>,
    header: Vec<u8>,
    sections: Vec<Section>,
}

static CACHE: RwLock<ImageCache> = RwLock::new(ImageCache::new());
static SCAN_GATES: [Mutex<()>; IMAGE_SCAN_GATE_COUNT] =
    [const { Mutex::new(()) }; IMAGE_SCAN_GATE_COUNT];

fn entry_ranges_are_portable(entry: &CacheEntry, ranges: &[GuestRange]) -> bool {
    let image = entry.image;
    let Some(image_len) = image.end.checked_sub(image.base) else {
        return false;
    };
    ranges.iter().all(|range| {
        let Some(start) = range.start.checked_sub(image.base) else {
            return false;
        };
        let Some(end) = range.end.checked_sub(image.base) else {
            return false;
        };
        if start >= end
            || end > image_len
            || !entry
                .stable_ranges
                .iter()
                .any(|&(lo, hi)| lo <= range.start && range.end <= hi)
        {
            return false;
        }
        let first = entry.executable_relocations.partition_point(|site| {
            u64::from(site.virtual_address).saturating_add(u64::from(site.width)) <= start
        });
        !entry
            .executable_relocations
            .get(first)
            .is_some_and(|site| relocation_overlaps_range(*site, start, end))
    })
}

pub fn query(address: u64) -> Option<CodeImage> {
    let end = address.checked_add(1)?;
    let single = [GuestRange {
        start: address,
        end,
    }];
    {
        let cache = CACHE.read();
        if let Some(entry) = cache.find_entry(address) {
            Cross86Telemetry.increment(&Cross86Telemetry.artifact_image_cache_hits);
            return entry_ranges_are_portable(entry, &single).then_some(entry.image);
        }
        if cache.is_unavailable(address) {
            return None;
        }
    }
    query_image(address, &single)
}

fn query_image(address: u64, single: &[GuestRange; 1]) -> Option<CodeImage> {
    for _ in 0..2 {
        let since_seq = {
            let cache = CACHE.read();
            if let Some(entry) = cache.find_entry(address) {
                Cross86Telemetry.increment(&Cross86Telemetry.artifact_image_cache_hits);
                return entry_ranges_are_portable(entry, single).then_some(entry.image);
            }
            if cache.is_unavailable(address) {
                return None;
            }
            cache.invalidation_seq
        };

        let base = mapped_image_base(address)?;
        let allocation = ntdll::allocation_range(usize::try_from(base).ok()?)?;
        let Some(_scan_guard) = SCAN_GATES[image_scan_gate(base)].try_lock() else {
            return None;
        };
        {
            let cache = CACHE.read();
            if let Some(entry) = cache.find_entry(address) {
                Cross86Telemetry.increment(&Cross86Telemetry.artifact_image_cache_hits);
                return entry_ranges_are_portable(entry, single).then_some(entry.image);
            }
            if cache.is_unavailable(address) {
                return None;
            }
            if cache.overlapped_since(since_seq, &[allocation]) {
                continue;
            }
        }
        Cross86Telemetry.increment(&Cross86Telemetry.artifact_image_scans);
        let Some((scanned, hashed_bytes)) = scan_image(base) else {
            Cross86Telemetry.increment(&Cross86Telemetry.artifact_image_unavailable);
            let mut cache = CACHE.write();
            if !cache.overlapped_since(since_seq, &[allocation]) {
                cache.mark_unavailable(allocation.0, allocation.1);
            }
            return None;
        };
        Cross86Telemetry.add(&Cross86Telemetry.artifact_image_bytes_hashed, hashed_bytes);
        let mut cache = CACHE.write();
        if cache.overlapped_since(since_seq, &scanned.identity_ranges) {
            continue;
        }
        if let Some(entry) = cache.find_entry(address) {
            Cross86Telemetry.increment(&Cross86Telemetry.artifact_image_cache_hits);
            return entry_ranges_are_portable(entry, single).then_some(entry.image);
        }
        cache.insert(scanned);
        let entry = cache.find_entry(address)?;
        return entry_ranges_are_portable(entry, single).then_some(entry.image);
    }
    None
}

pub fn invalidate_under_lock(range: Option<(u64, u64)>, publish: impl FnOnce()) {
    let mut cache = CACHE.write();
    publish();
    cache.invalidate(range);
}

pub fn ranges_are_portable(image: CodeImage, ranges: &[GuestRange]) -> bool {
    CACHE.read().ranges_are_portable(image, ranges)
}

fn mapped_image_base(address: u64) -> Option<u64> {
    let mapping = ntdll::query(usize::try_from(address).ok()?).ok()?;
    if mapping.kind != MEM_IMAGE || mapping.allocation_base.is_null() {
        return None;
    }
    Some(mapping.allocation_base as u64)
}

fn image_scan_gate(base: u64) -> usize {
    ((base >> 16) as usize) & (IMAGE_SCAN_GATE_COUNT - 1)
}

fn scan_image(base: u64) -> Option<(ScannedImage, usize)> {
    let layout = read_pe_layout(base)?;
    let end = base.checked_add(u64::from(layout.image_size))?;
    if !ntdll::allocation_range(usize::try_from(base).ok()?).is_some_and(
        |(allocation_base, allocation_end)| allocation_base == base && allocation_end >= end,
    ) {
        return None;
    }
    // Only immutable executable sections contribute to the image identity.
    // Other sections must never be used by a portable artifact.
    let mut executable = Vec::new();
    for section in layout
        .sections
        .iter()
        .filter(|section| section.characteristics & IMAGE_SCN_MEM_EXECUTE != 0)
    {
        let section_start = base.checked_add(u64::from(section.virtual_address))?;
        let section_end = section_start
            .checked_add(u64::from(section.mapped_size))?
            .min(end);
        if section_start >= section_end {
            return None;
        }
        if executable_range_is_writable(section_start, section_end) {
            continue;
        }
        executable.push((section, section_end));
    }
    if executable.is_empty() {
        return None;
    }
    let relocations = read_base_relocations(base, &layout)?;
    let relocation_delta = base;

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"cross86-pe-image-v5-sha256-sections\0");
    let base_end = layout.image_base_offset + layout.image_base_len;
    hasher.update(&layout.header[..layout.image_base_offset]);
    hasher.update(&[0_u8; 8][..layout.image_base_len]);
    hasher.update(&layout.header[base_end..]);
    for relocation in &relocations {
        hasher.update(&relocation.virtual_address.to_le_bytes());
        hasher.update(&[relocation.width]);
    }
    let mut buffer = vec![0; HASH_CHUNK_BYTES];
    let mut executable_relocations = Vec::new();
    let mut stable_ranges = Vec::new();
    let mut hashed_bytes = 0_usize;
    for (section, section_end) in executable {
        stable_ranges.push((
            base.checked_add(u64::from(section.virtual_address))?,
            section_end,
        ));
        let section_rva_end = section_end.checked_sub(base)?;
        executable_relocations.extend(relocations.iter().copied().filter(|site| {
            relocation_overlaps_range(*site, u64::from(section.virtual_address), section_rva_end)
        }));
        hasher.update(&section.virtual_address.to_le_bytes());
        hasher.update(&section.mapped_size.to_le_bytes());
        let mut section_hasher = crate::sha256::Sha256::new();
        hashed_bytes = hashed_bytes.checked_add(hash_executable_section(
            &mut section_hasher,
            &mut buffer,
            base,
            section,
            section_end,
            &relocations,
            relocation_delta,
        )?)?;
        hasher.update(&section_hasher.finalize());
    }
    // Changes outside these inputs cannot change the image digest. In particular,
    // writes to an excluded executable section must not force a full rehash.
    let mut identity_ranges = stable_ranges.clone();
    identity_ranges.push((base, base.checked_add(layout.header.len() as u64)?));
    if let Some(directory) = layout.relocations {
        let start = base.checked_add(u64::from(directory.virtual_address))?;
        identity_ranges.push((start, start.checked_add(u64::from(directory.size))?));
    }
    let image = CodeImage::new(CodeImageId::new(*hasher.finalize().as_bytes()), base, end)?;
    executable_relocations.sort_unstable_by_key(|site| site.virtual_address);
    Some((
        ScannedImage {
            image,
            executable_relocations,
            stable_ranges,
            identity_ranges,
        },
        hashed_bytes,
    ))
}

fn relocation_overlaps_range(site: RelocationSite, start: u64, end: u64) -> bool {
    let site_start = u64::from(site.virtual_address);
    let site_end = site_start.saturating_add(u64::from(site.width));
    site_start < end && start < site_end
}

fn hash_executable_section(
    hasher: &mut crate::sha256::Sha256,
    buffer: &mut [u8],
    base: u64,
    section: &Section,
    section_end: u64,
    relocations: &[RelocationSite],
    relocation_delta: u64,
) -> Option<usize> {
    let section_rva_start = u64::from(section.virtual_address);
    let section_rva_end = section_end.checked_sub(base)?;
    let first =
        relocations.partition_point(|site| u64::from(site.virtual_address) < section_rva_start);
    if first > 0 {
        let previous = relocations[first - 1];
        if u64::from(previous.virtual_address).checked_add(u64::from(previous.width))?
            > section_rva_start
        {
            return None;
        }
    }
    let last =
        relocations.partition_point(|site| u64::from(site.virtual_address) < section_rva_end);
    let sites = &relocations[first..last];
    let mut site_index = 0;
    let mut cursor = section_rva_start;
    let mut hashed_bytes = 0_usize;
    while cursor < section_rva_end {
        let mut len = usize::try_from((section_rva_end - cursor).min(buffer.len() as u64)).ok()?;
        let mut chunk_end = cursor.checked_add(len as u64)?;
        for site in &sites[site_index..] {
            let site_start = u64::from(site.virtual_address);
            let site_end = site_start.checked_add(u64::from(site.width))?;
            if site_start >= chunk_end {
                break;
            }
            if site_end > chunk_end {
                len = usize::try_from(site_start.checked_sub(cursor)?).ok()?;
                chunk_end = site_start;
                break;
            }
        }
        if len == 0 {
            return None;
        }
        read_process_memory(base.checked_add(cursor)?, &mut buffer[..len]).ok()?;
        while let Some(site) = sites.get(site_index) {
            let site_start = u64::from(site.virtual_address);
            let site_end = site_start.checked_add(u64::from(site.width))?;
            if site_start < cursor || site_end > chunk_end {
                break;
            }
            let offset = usize::try_from(site_start - cursor).ok()?;
            normalize_relocation(
                &mut buffer[offset..offset + usize::from(site.width)],
                relocation_delta,
            )?;
            site_index += 1;
        }
        hasher.update(&buffer[..len]);
        hashed_bytes = hashed_bytes.checked_add(len)?;
        cursor = chunk_end;
    }
    (site_index == sites.len()).then_some(hashed_bytes)
}

fn normalize_relocation(bytes: &mut [u8], delta: u64) -> Option<()> {
    match bytes.len() {
        4 => {
            let value = u32::from_le_bytes(bytes.try_into().ok()?);
            bytes.copy_from_slice(&value.wrapping_sub(delta as u32).to_le_bytes());
        }
        8 => {
            let value = u64::from_le_bytes(bytes.try_into().ok()?);
            bytes.copy_from_slice(&value.wrapping_sub(delta).to_le_bytes());
        }
        _ => return None,
    }
    Some(())
}

fn executable_range_is_writable(mut start: u64, end: u64) -> bool {
    while start < end {
        let Ok(info) = ntdll::query(match usize::try_from(start) {
            Ok(address) => address,
            Err(_) => return true,
        }) else {
            return true;
        };
        let region_end = (info.base_address as u64).saturating_add(info.region_size as u64);
        if region_end <= start || info.protection & 0xff == 0x40 || info.protection & 0xff == 0x80 {
            return true;
        }
        start = region_end.min(end);
    }
    false
}

fn read_pe_layout(base: u64) -> Option<PeLayout> {
    let mut dos = [0_u8; 64];
    read_process_memory(base, &mut dos).ok()?;
    if &dos[..2] != b"MZ" {
        return None;
    }
    let pe_offset = read_u32(&dos, 0x3c)? as usize;
    if pe_offset > MAX_PE_HEADER_BYTES - 24 {
        return None;
    }
    let mut coff = [0_u8; 24];
    read_process_memory(base.checked_add(pe_offset as u64)?, &mut coff).ok()?;
    if &coff[..4] != b"PE\0\0" {
        return None;
    }
    let section_count = read_u16(&coff, 6)? as usize;
    let optional_size = read_u16(&coff, 20)? as usize;
    if section_count == 0 || section_count > MAX_SECTION_COUNT || optional_size < 60 {
        return None;
    }
    let header_len = pe_offset
        .checked_add(24)?
        .checked_add(optional_size)?
        .checked_add(section_count.checked_mul(40)?)?;
    if header_len > MAX_PE_HEADER_BYTES {
        return None;
    }
    let mut header = vec![0; header_len];
    read_process_memory(base, &mut header).ok()?;
    parse_pe_layout(header)
}

fn parse_pe_layout(header: Vec<u8>) -> Option<PeLayout> {
    if header.len() < 64 || &header[..2] != b"MZ" {
        return None;
    }
    let pe_offset = read_u32(&header, 0x3c)? as usize;
    if pe_offset > MAX_PE_HEADER_BYTES - 24
        || header.get(pe_offset..pe_offset.checked_add(4)?)? != b"PE\0\0"
    {
        return None;
    }
    let section_count = read_u16(&header, pe_offset.checked_add(6)?)? as usize;
    let optional_size = read_u16(&header, pe_offset.checked_add(20)?)? as usize;
    if section_count == 0 || section_count > MAX_SECTION_COUNT || optional_size < 60 {
        return None;
    }
    let optional = pe_offset + 24;
    let magic = read_u16(&header, optional)?;
    let (_preferred_base, image_base_offset, image_base_len, directory_count_offset, directory_table_offset) =
        match magic {
            0x10b => (
                u64::from(read_u32(&header, optional + 28)?),
                optional + 28,
                4,
                optional + 92,
                optional + 96,
            ),
            0x20b => (
                read_u64(&header, optional + 24)?,
                optional + 24,
                8,
                optional + 108,
                optional + 112,
            ),
            _ => return None,
        };
    let image_size = read_u32(&header, optional + 56)?;
    if image_size == 0 {
        return None;
    }
    let section_table = optional.checked_add(optional_size)?;
    let directory_count = read_u32(&header, directory_count_offset)? as usize;
    let relocations = if directory_count > IMAGE_DIRECTORY_ENTRY_BASERELOC {
        let offset =
            directory_table_offset.checked_add(IMAGE_DIRECTORY_ENTRY_BASERELOC.checked_mul(8)?)?;
        if offset.checked_add(8)? > section_table {
            return None;
        }
        let virtual_address = read_u32(&header, offset)?;
        let size = read_u32(&header, offset + 4)?;
        match (virtual_address, size) {
            (0, 0) => None,
            (0, _) | (_, 0) => return None,
            _ => Some(RelocationDirectory {
                virtual_address,
                size,
            }),
        }
    } else {
        None
    };
    let mut sections = Vec::with_capacity(section_count);
    for index in 0..section_count {
        let offset = section_table.checked_add(index.checked_mul(40)?)?;
        let virtual_size = read_u32(&header, offset + 8)?;
        let raw_size = read_u32(&header, offset + 16)?;
        sections.push(Section {
            virtual_address: read_u32(&header, offset + 12)?,
            mapped_size: virtual_size.max(raw_size),
            characteristics: read_u32(&header, offset + 36)?,
        });
    }
    Some(PeLayout {
        image_size,
        #[cfg(test)]
        preferred_base: _preferred_base,
        image_base_offset,
        image_base_len,
        relocations,
        header,
        sections,
    })
}

fn read_base_relocations(base: u64, layout: &PeLayout) -> Option<Vec<RelocationSite>> {
    let Some(directory) = layout.relocations else {
        return Some(Vec::new());
    };
    let size = usize::try_from(directory.size).ok()?;
    if size > MAX_RELOCATION_BYTES
        || directory.virtual_address.checked_add(directory.size)? > layout.image_size
    {
        return None;
    }
    let mut bytes = vec![0; size];
    read_process_memory(
        base.checked_add(u64::from(directory.virtual_address))?,
        &mut bytes,
    )
    .ok()?;
    parse_base_relocations(&bytes, layout.image_size)
}

fn parse_base_relocations(bytes: &[u8], image_size: u32) -> Option<Vec<RelocationSite>> {
    let mut sites = Vec::new();
    let mut cursor = 0;
    while cursor < bytes.len() {
        let page = read_u32(&bytes, cursor)?;
        let block_size = usize::try_from(read_u32(&bytes, cursor + 4)?).ok()?;
        if block_size < 8 || block_size % 2 != 0 {
            return None;
        }
        let block_end = cursor.checked_add(block_size)?;
        if block_end > bytes.len() {
            return None;
        }
        let mut entry = cursor + 8;
        while entry < block_end {
            let encoded = read_u16(&bytes, entry)?;
            entry += 2;
            let kind = encoded >> 12;
            let offset = u32::from(encoded & 0x0fff);
            let width = match kind {
                IMAGE_REL_BASED_ABSOLUTE => continue,
                IMAGE_REL_BASED_HIGHLOW => 4,
                IMAGE_REL_BASED_DIR64 => 8,
                _ => return None,
            };
            let virtual_address = page.checked_add(offset)?;
            if virtual_address.checked_add(u32::from(width))? > image_size
                || sites.len() == MAX_RELOCATION_COUNT
            {
                return None;
            }
            sites.push(RelocationSite {
                virtual_address,
                width,
            });
        }
        cursor = block_end;
    }
    sites.sort_unstable_by_key(|site| site.virtual_address);
    let mut previous_end = 0;
    for site in &sites {
        if site.virtual_address < previous_end {
            return None;
        }
        previous_end = site.virtual_address.checked_add(u32::from(site.width))?;
    }
    Some(sites)
}

fn read_u16(bytes: &[u8], offset: usize) -> Option<u16> {
    let end = offset.checked_add(2)?;
    Some(u16::from_le_bytes(bytes.get(offset..end)?.try_into().ok()?))
}

fn read_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    Some(u32::from_le_bytes(bytes.get(offset..end)?.try_into().ok()?))
}

fn read_u64(bytes: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    Some(u64::from_le_bytes(bytes.get(offset..end)?.try_into().ok()?))
}

const fn ranges_overlap(left_start: u64, left_end: u64, right_start: u64, right_end: u64) -> bool {
    left_start < right_end && right_start < left_end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_cache_invalidates_only_overlapping_allocations() {
        let mut cache = ImageCache::new();
        let first = CodeImage::new(CodeImageId::new([1; 32]), 0x1000, 0x3000)
            .unwrap_or_else(|| unreachable!());
        let second = CodeImage::new(CodeImageId::new([2; 32]), 0x4000, 0x5000)
            .unwrap_or_else(|| unreachable!());
        cache.insert(ScannedImage {
            image: first,
            stable_ranges: vec![(first.base, first.end)],
            identity_ranges: vec![(first.base, first.end)],
            executable_relocations: Vec::new(),
        });
        cache.insert(ScannedImage {
            image: second,
            stable_ranges: vec![(second.base, second.end)],
            identity_ranges: vec![(second.base, second.end)],
            executable_relocations: Vec::new(),
        });
        cache.invalidate(Some((0x2000, 0x2800)));
        assert!(cache.find(0x1800).is_none());
        assert_eq!(cache.find(0x4800), Some(second));
        cache.invalidate(None);
        assert!(cache.entries.is_empty());
    }

    #[test]
    fn invalidation_log_tracks_only_overlapping_ranges() {
        let mut cache = ImageCache::new();
        let target = [(0x1000, 0x2000), (0x4000, 0x5000)];
        let seq = cache.invalidation_seq;
        assert!(!cache.overlapped_since(seq, &target));

        cache.invalidate(Some((0x8000, 0x9000)));
        cache.invalidate(Some((0x2000, 0x4000)));
        assert!(!cache.overlapped_since(seq, &target));

        cache.invalidate(Some((0x4800, 0x4900)));
        assert!(cache.overlapped_since(seq, &target));

        let seq_after = cache.invalidation_seq;
        cache.invalidate(None);
        assert!(cache.overlapped_since(seq_after, &target));

        let seq_overflow = cache.invalidation_seq;
        for step in 0..=(INVALIDATION_LOG_LEN as u64) {
            let base = 0x10_0000 + step * 0x1000;
            cache.invalidate(Some((base, base + 0x1000)));
        }
        assert!(cache.overlapped_since(seq_overflow, &target));
    }

    #[test]
    fn repeated_subrange_smc_makes_unavailable_sticky_until_full_unmap() {
        let mut cache = ImageCache::new();
        cache.mark_unavailable(0x1000, 0x9000);
        cache.invalidate(Some((0x2000, 0x3000)));
        assert!(!cache.is_unavailable(0x2000));

        cache.mark_unavailable(0x1000, 0x9000);
        cache.invalidate(Some((0x2000, 0x3000)));
        assert!(cache.is_unavailable(0x2000));

        cache.invalidate(Some((0x4000, 0x5000)));
        assert!(cache.is_unavailable(0x2000));

        cache.invalidate(Some((0x1000, 0x9000)));
        assert!(!cache.is_unavailable(0x2000));
    }

    #[test]
    fn image_identity_survives_changes_outside_its_hash_inputs() {
        let image = CodeImage::new(CodeImageId::new([5; 32]), 0x1000, 0x8000)
            .unwrap_or_else(|| unreachable!());
        let mut cache = ImageCache::new();
        for changed in [(0x1000, 0x1100), (0x2100, 0x2200), (0x7000, 0x7100)] {
            cache.insert(ScannedImage {
                image,
                stable_ranges: vec![(0x2000, 0x3000)],
                identity_ranges: vec![(0x1000, 0x1400), (0x2000, 0x3000), (0x7000, 0x7200)],
                executable_relocations: Vec::new(),
            });
            // Excluded code and writable data do not contribute to the digest.
            cache.invalidate(Some((0x4000, 0x6000)));
            assert_eq!(cache.find(0x2100), Some(image));
            assert!(!cache.ranges_are_portable(
                image,
                &[GuestRange {
                    start: 0x4000,
                    end: 0x4100
                }]
            ));
            cache.invalidate(Some(changed));
            assert!(cache.find(0x2100).is_none());
        }
        cache.insert(ScannedImage {
            image,
            stable_ranges: vec![(0x2000, 0x3000)],
            identity_ranges: vec![(0x1000, 0x1400), (0x2000, 0x3000)],
            executable_relocations: Vec::new(),
        });
        cache.invalidate(Some((image.base, image.end)));
        assert!(cache.find(0x2100).is_none());
    }

    #[test]
    fn unavailable_images_stay_unavailable_until_their_allocation_changes() {
        let mut cache = ImageCache::new();
        cache.mark_unavailable(0x1000, 0x3000);
        cache.mark_unavailable(0x4000, 0x5000);
        assert!(cache.is_unavailable(0x2000));
        cache.invalidate(Some((0x8000, 0x9000)));
        assert!(cache.is_unavailable(0x2000));
        cache.invalidate(Some((0x2800, 0x2900)));
        assert!(!cache.is_unavailable(0x2000));
        assert!(cache.is_unavailable(0x4800));
        cache.invalidate(None);
        assert!(!cache.is_unavailable(0x4800));
    }

    #[test]
    fn mixed_image_only_allows_artifacts_inside_stable_sections() {
        let mut cache = ImageCache::new();
        let image = CodeImage::new(CodeImageId::new([4; 32]), 0x1000, 0x6000)
            .unwrap_or_else(|| unreachable!());
        cache.insert(ScannedImage {
            image,
            stable_ranges: vec![(0x2000, 0x3000), (0x4000, 0x5000)],
            identity_ranges: vec![(0x1000, 0x1100), (0x2000, 0x3000), (0x4000, 0x5000)],
            executable_relocations: Vec::new(),
        });
        assert!(cache.ranges_are_portable(
            image,
            &[GuestRange {
                start: 0x2000,
                end: 0x3000
            }]
        ));
        assert!(!cache.ranges_are_portable(
            image,
            &[GuestRange {
                start: 0x3000,
                end: 0x3100
            }]
        ));
        assert!(!cache.ranges_are_portable(
            image,
            &[GuestRange {
                start: 0x2800,
                end: 0x4100
            }]
        ));
        assert!(!cache.ranges_are_portable(
            image,
            &[
                GuestRange {
                    start: 0x2000,
                    end: 0x2100
                },
                GuestRange {
                    start: 0x5000,
                    end: 0x5100
                },
            ]
        ));
        cache.invalidate(Some((0x2000, 0x2100)));
        assert!(!cache.ranges_are_portable(
            image,
            &[GuestRange {
                start: 0x2000,
                end: 0x2100
            }]
        ));
    }

    #[test]
    fn parses_bounded_pe_section_layout() {
        let mut header = vec![0_u8; 0x200];
        header[..2].copy_from_slice(b"MZ");
        header[0x3c..0x40].copy_from_slice(&0x80_u32.to_le_bytes());
        header[0x80..0x84].copy_from_slice(b"PE\0\0");
        header[0x86..0x88].copy_from_slice(&1_u16.to_le_bytes());
        header[0x94..0x96].copy_from_slice(&0xf0_u16.to_le_bytes());
        header[0x98..0x9a].copy_from_slice(&0x20b_u16.to_le_bytes());
        header[0xb0..0xb8].copy_from_slice(&0x0000_0001_4000_0000_u64.to_le_bytes());
        header[0xd0..0xd4].copy_from_slice(&0x5000_u32.to_le_bytes());
        header[0x104..0x108].copy_from_slice(&16_u32.to_le_bytes());
        header[0x130..0x134].copy_from_slice(&0x4000_u32.to_le_bytes());
        header[0x134..0x138].copy_from_slice(&0x20_u32.to_le_bytes());
        let section = 0x188;
        header[section + 8..section + 12].copy_from_slice(&0x1234_u32.to_le_bytes());
        header[section + 12..section + 16].copy_from_slice(&0x1000_u32.to_le_bytes());
        header[section + 16..section + 20].copy_from_slice(&0x1400_u32.to_le_bytes());
        header[section + 36..section + 40].copy_from_slice(&IMAGE_SCN_MEM_EXECUTE.to_le_bytes());
        let layout = parse_pe_layout(header).unwrap_or_else(|| panic!("PE layout did not parse"));
        assert_eq!(layout.image_size, 0x5000);
        assert_eq!(layout.preferred_base, 0x0000_0001_4000_0000);
        assert_eq!(
            layout.relocations,
            Some(RelocationDirectory {
                virtual_address: 0x4000,
                size: 0x20,
            })
        );
        assert_eq!(
            layout.sections,
            [Section {
                virtual_address: 0x1000,
                mapped_size: 0x1400,
                characteristics: IMAGE_SCN_MEM_EXECUTE,
            }]
        );
    }

    #[test]
    fn relocation_normalization_removes_aslr_delta() {
        let preferred32 = 0x1234_5678_u32;
        let preferred64 = 0x0000_0001_4012_3456_u64;
        let mut relocated32 = preferred32.wrapping_add(0x1000).to_le_bytes();
        let mut relocated64 = preferred64.wrapping_add(0x2000_0000).to_le_bytes();

        normalize_relocation(&mut relocated32, 0x1000)
            .unwrap_or_else(|| panic!("HIGHLOW normalization failed"));
        normalize_relocation(&mut relocated64, 0x2000_0000)
            .unwrap_or_else(|| panic!("DIR64 normalization failed"));

        assert_eq!(u32::from_le_bytes(relocated32), preferred32);
        assert_eq!(u64::from_le_bytes(relocated64), preferred64);
    }

    #[test]
    fn parses_supported_base_relocation_entries() {
        let mut bytes = vec![0_u8; 14];
        bytes[..4].copy_from_slice(&0x1000_u32.to_le_bytes());
        bytes[4..8].copy_from_slice(&14_u32.to_le_bytes());
        bytes[8..10].copy_from_slice(&((IMAGE_REL_BASED_DIR64 << 12) | 0x20).to_le_bytes());
        bytes[10..12].copy_from_slice(&(IMAGE_REL_BASED_ABSOLUTE << 12).to_le_bytes());
        bytes[12..14].copy_from_slice(&((IMAGE_REL_BASED_HIGHLOW << 12) | 0x40).to_le_bytes());

        assert_eq!(
            parse_base_relocations(&bytes, 0x4000),
            Some(vec![
                RelocationSite {
                    virtual_address: 0x1020,
                    width: 8,
                },
                RelocationSite {
                    virtual_address: 0x1040,
                    width: 4,
                },
            ])
        );
    }

    #[test]
    fn rejects_unknown_or_overlapping_base_relocations() {
        let mut unknown = vec![0_u8; 10];
        unknown[..4].copy_from_slice(&0x1000_u32.to_le_bytes());
        unknown[4..8].copy_from_slice(&10_u32.to_le_bytes());
        unknown[8..10].copy_from_slice(&(5_u16 << 12).to_le_bytes());
        assert_eq!(parse_base_relocations(&unknown, 0x4000), None);

        let mut overlap = vec![0_u8; 12];
        overlap[..4].copy_from_slice(&0x1000_u32.to_le_bytes());
        overlap[4..8].copy_from_slice(&12_u32.to_le_bytes());
        overlap[8..10].copy_from_slice(&((IMAGE_REL_BASED_DIR64 << 12) | 0x20).to_le_bytes());
        overlap[10..12].copy_from_slice(&((IMAGE_REL_BASED_DIR64 << 12) | 0x24).to_le_bytes());
        assert_eq!(parse_base_relocations(&overlap, 0x4000), None);
    }

    #[test]
    fn executable_ranges_reject_intersecting_relocations() {
        let before = RelocationSite {
            virtual_address: 0x0ff8,
            width: 8,
        };
        let crossing = RelocationSite {
            virtual_address: 0x0ffc,
            width: 8,
        };
        let inside = RelocationSite {
            virtual_address: 0x1100,
            width: 4,
        };

        assert!(!relocation_overlaps_range(before, 0x1000, 0x2000));
        assert!(relocation_overlaps_range(crossing, 0x1000, 0x2000));
        assert!(relocation_overlaps_range(inside, 0x1000, 0x2000));
    }

    #[test]
    fn image_cache_rejects_only_ranges_covering_executable_relocations() {
        let mut cache = ImageCache::new();
        let image = CodeImage::new(CodeImageId::new([3; 32]), 0x1_0000, 0x1_4000)
            .unwrap_or_else(|| unreachable!());
        cache.insert(ScannedImage {
            image,
            stable_ranges: vec![(image.base, image.end)],
            identity_ranges: vec![(image.base, image.end)],
            executable_relocations: vec![RelocationSite {
                virtual_address: 0x1120,
                width: 8,
            }],
        });

        assert!(cache.ranges_are_portable(
            image,
            &[GuestRange {
                start: image.base + 0x1000,
                end: image.base + 0x1100,
            }]
        ));
        assert!(!cache.ranges_are_portable(
            image,
            &[GuestRange {
                start: image.base + 0x111f,
                end: image.base + 0x1130,
            }]
        ));
        assert!(cache.ranges_are_portable(
            image,
            &[GuestRange {
                start: image.base + 0x1200,
                end: image.base + 0x1300,
            }]
        ));
    }
}
