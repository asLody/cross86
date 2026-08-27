use alloc::vec;
use alloc::vec::Vec;

use runtime::compile::{CodeImage, CodeImageId};
use spin::RwLock;

use crate::memory::{mapping_sequence, read_process_memory};
use crate::ntdll;

const MEM_IMAGE: u32 = 0x0100_0000;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_CACHE_CAPACITY: usize = 128;
const HASH_CHUNK_BYTES: usize = 64 * 1024;
const MAX_PE_HEADER_BYTES: usize = 64 * 1024;
const MAX_SECTION_COUNT: usize = 128;

#[derive(Copy, Clone)]
struct CacheEntry {
    image: CodeImage,
    stamp: u64,
}

struct ImageCache {
    entries: Vec<CacheEntry>,
    clock: u64,
}

impl ImageCache {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            clock: 0,
        }
    }

    fn find(&mut self, address: u64) -> Option<CodeImage> {
        let index = self
            .entries
            .iter()
            .position(|entry| entry.image.contains(address))?;
        let stamp = self.next_stamp();
        self.entries[index].stamp = stamp;
        Some(self.entries[index].image)
    }

    fn insert(&mut self, image: CodeImage) {
        self.entries.retain(|entry| entry.image.base != image.base);
        if self.entries.len() == IMAGE_CACHE_CAPACITY {
            let victim = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.stamp)
                .map_or(0, |(index, _)| index);
            self.entries.swap_remove(victim);
        }
        let stamp = self.next_stamp();
        self.entries.push(CacheEntry { image, stamp });
    }

    fn invalidate(&mut self, range: Option<(u64, u64)>) {
        self.entries.retain(|entry| {
            range.is_some_and(|(start, end)| {
                !ranges_overlap(start, end, entry.image.base, entry.image.end)
            })
        });
    }

    fn next_stamp(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1).max(1);
        self.clock
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct Section {
    virtual_address: u32,
    mapped_size: u32,
    characteristics: u32,
}

struct PeLayout {
    image_size: u32,
    header: Vec<u8>,
    sections: Vec<Section>,
}

static CACHE: RwLock<ImageCache> = RwLock::new(ImageCache::new());

pub fn query(address: u64) -> Option<CodeImage> {
    for _ in 0..2 {
        let sequence = mapping_sequence();
        if let Some(image) = CACHE.write().find(address) {
            if mapping_sequence() == sequence {
                return Some(image);
            }
            continue;
        }

        let image = scan_image(address)?;
        if mapping_sequence() != sequence {
            continue;
        }
        let mut cache = CACHE.write();
        if mapping_sequence() != sequence {
            continue;
        }
        if let Some(cached) = cache.find(address) {
            return Some(cached);
        }
        cache.insert(image);
        return Some(image);
    }
    None
}

pub fn invalidate(range: Option<(u64, u64)>) {
    CACHE.write().invalidate(range);
}

fn scan_image(address: u64) -> Option<CodeImage> {
    let mapping = ntdll::query(usize::try_from(address).ok()?).ok()?;
    if mapping.kind != MEM_IMAGE || mapping.allocation_base.is_null() {
        return None;
    }
    let base = mapping.allocation_base as u64;
    let layout = read_pe_layout(base)?;
    let end = base.checked_add(u64::from(layout.image_size))?;
    if !ntdll::allocation_range(usize::try_from(base).ok()?).is_some_and(
        |(allocation_base, allocation_end)| allocation_base == base && allocation_end >= end,
    ) {
        return None;
    }

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"cross86-pe-image-v1\0");
    hasher.update(&layout.header);
    let mut buffer = vec![0; HASH_CHUNK_BYTES];
    let mut executable_sections = 0_u32;
    for section in layout
        .sections
        .iter()
        .filter(|section| section.characteristics & IMAGE_SCN_MEM_EXECUTE != 0)
    {
        let section_start = base.checked_add(u64::from(section.virtual_address))?;
        let section_end = section_start
            .checked_add(u64::from(section.mapped_size))?
            .min(end);
        if section_start >= section_end || executable_range_is_writable(section_start, section_end)
        {
            return None;
        }
        hasher.update(&section.virtual_address.to_le_bytes());
        hasher.update(&section.mapped_size.to_le_bytes());
        let mut cursor = section_start;
        while cursor < section_end {
            let len = usize::try_from((section_end - cursor).min(buffer.len() as u64)).ok()?;
            read_process_memory(cursor, &mut buffer[..len]).ok()?;
            hasher.update(&buffer[..len]);
            cursor += len as u64;
        }
        executable_sections = executable_sections.checked_add(1)?;
    }
    if executable_sections == 0 {
        return None;
    }
    CodeImage::new(CodeImageId::new(*hasher.finalize().as_bytes()), base, end)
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
    if !matches!(read_u16(&header, optional)?, 0x10b | 0x20b) {
        return None;
    }
    let image_size = read_u32(&header, optional + 56)?;
    if image_size == 0 {
        return None;
    }
    let section_table = optional.checked_add(optional_size)?;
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
        header,
        sections,
    })
}

fn read_u16(bytes: &[u8], offset: usize) -> Option<u16> {
    let end = offset.checked_add(2)?;
    Some(u16::from_le_bytes(bytes.get(offset..end)?.try_into().ok()?))
}

fn read_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    Some(u32::from_le_bytes(bytes.get(offset..end)?.try_into().ok()?))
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
        cache.insert(first);
        cache.insert(second);
        cache.invalidate(Some((0x2000, 0x2800)));
        assert!(cache.find(0x1800).is_none());
        assert_eq!(cache.find(0x4800), Some(second));
        cache.invalidate(None);
        assert!(cache.entries.is_empty());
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
        header[0xd0..0xd4].copy_from_slice(&0x5000_u32.to_le_bytes());
        let section = 0x188;
        header[section + 8..section + 12].copy_from_slice(&0x1234_u32.to_le_bytes());
        header[section + 12..section + 16].copy_from_slice(&0x1000_u32.to_le_bytes());
        header[section + 16..section + 20].copy_from_slice(&0x1400_u32.to_le_bytes());
        header[section + 36..section + 40].copy_from_slice(&IMAGE_SCN_MEM_EXECUTE.to_le_bytes());
        let layout = parse_pe_layout(header).unwrap_or_else(|| panic!("PE layout did not parse"));
        assert_eq!(layout.image_size, 0x5000);
        assert_eq!(
            layout.sections,
            [Section {
                virtual_address: 0x1000,
                mapped_size: 0x1400,
                characteristics: IMAGE_SCN_MEM_EXECUTE,
            }]
        );
    }
}
