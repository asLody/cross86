use alloc::borrow::ToOwned;
use alloc::collections::BTreeMap;
use alloc::ffi::CString;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::error::Error;
use core::fmt;
use core::num::NonZeroUsize;
use core::ptr;
#[cfg(test)]
use core::sync::atomic::AtomicU64;
use core::sync::atomic::{AtomicBool, Ordering};

use bitflags::bitflags;
use code_cache::Digest;
use runtime::compile::{CodeImage, CodeImageId};
use runtime::frontend::GuestMode;
use runtime::memory::FrontendMemoryError;
use runtime::memory::{ExecutableRange, MemoryPerms, SmcWriteAlias};

use crate::{abi, hostcalls};

const PROC_SELF_MAPS_MAX_BYTES: usize = 2 * 1024 * 1024;
const THP_PMD_BYTES: u64 = 2 * 1024 * 1024;

const MM_STAGE_SET_BRK: u64 = 1;
const MM_STAGE_UNMAP_OVERLAPS: u64 = 2;
const MM_STAGE_PROTECT: u64 = 3;
const MM_STAGE_INSERT_REGION: u64 = 4;
const MM_STAGE_REPLACE_MOVED: u64 = 6;

static MM_VALIDATE_HOST_MAPPINGS: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
static TEST_X86_MMAP_SLOT: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static TEST_X64_MMAP_SLOT: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static TEST_ADDRESS_SPACE_IN_USE: AtomicBool = AtomicBool::new(false);

pub(crate) fn configure(environment: &crate::LinuxHostEnvironment) {
    MM_VALIDATE_HOST_MAPPINGS.store(
        env_var_enabled(environment, b"CROSS86_VALIDATE_HOST_MAPPINGS"),
        Ordering::Relaxed,
    );
}

fn env_var_enabled(environment: &crate::LinuxHostEnvironment, key: &[u8]) -> bool {
    environment
        .envp()
        .iter()
        .filter_map(|entry| split_env(entry, key))
        .any(value_is_truthy)
}

fn split_env<'a>(entry: &'a [u8], key: &[u8]) -> Option<&'a [u8]> {
    let rest = entry.strip_prefix(key)?;
    rest.strip_prefix(b"=")
}

fn value_is_truthy(value: &[u8]) -> bool {
    !matches!(
        value,
        b"" | b"0" | b"false" | b"FALSE" | b"no" | b"NO" | b"off" | b"OFF"
    )
}

bitflags! {
    #[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
    pub struct MappingPerms: u8 {
        const READ = 1 << 0;
        const WRITE = 1 << 1;
        const EXEC = 1 << 2;
    }
}

bitflags! {
    #[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
    pub struct MremapFlags: u8 {
        const MAY_MOVE = 1 << 0;
        const FIXED = 1 << 1;
        const DONT_UNMAP = 1 << 2;
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MemoryRegionInfo {
    pub guest_start: u64,
    pub guest_end: u64,
    pub guest_len: u64,
    pub file_backed_len: u64,
    pub file_offset: u64,
    pub fd: Option<i32>,
    pub file_identity: Option<FileIdentity>,
    pub shared: bool,
    pub perms: MappingPerms,
    pub name: Option<String>,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct GuestHostSegment {
    pub guest_start: u64,
    pub host_addr: u64,
    pub len: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MemoryMapError {
    pub guest_start: u64,
    pub guest_end: u64,
    pub conflict_start: u64,
    pub conflict_end: u64,
}

impl fmt::Display for MemoryMapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "guest mapping {:#x}..{:#x} overlaps existing region {:#x}..{:#x}",
            self.guest_start, self.guest_end, self.conflict_start, self.conflict_end
        )
    }
}

impl Error for MemoryMapError {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BrkState {
    pub start: u64,
    pub current: u64,
    pub mapped_end: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct HostError {
    pub errno: i32,
    pub context: &'static str,
}

impl fmt::Display for HostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (errno {})", self.context, self.errno)
    }
}

impl Error for HostError {}

#[derive(Debug)]
pub enum MemoryOpError {
    Overlap(MemoryMapError),
    ZeroLength,
    UnmappedRange { guest_start: u64, guest_end: u64 },
    AddressOverflow,
    AddressNotRepresentable { guest_start: u64, guest_end: u64 },
    InvalidRemap(&'static str),
    Unsupported(&'static str),
    Host(HostError),
}

impl fmt::Display for MemoryOpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Overlap(err) => write!(f, "{err}"),
            Self::ZeroLength => write!(f, "memory operation requires a non-zero length"),
            Self::UnmappedRange {
                guest_start,
                guest_end,
            } => write!(
                f,
                "guest range {guest_start:#x}..{guest_end:#x} is not fully mapped"
            ),
            Self::AddressOverflow => write!(f, "guest address calculation overflowed"),
            Self::AddressNotRepresentable {
                guest_start,
                guest_end,
            } => write!(
                f,
                "guest range {guest_start:#x}..{guest_end:#x} is outside the configured address space"
            ),
            Self::InvalidRemap(reason) => write!(f, "invalid mremap request: {reason}"),
            Self::Unsupported(reason) => write!(f, "unsupported linux memory operation: {reason}"),
            Self::Host(err) => write!(f, "{err}"),
        }
    }
}

impl Error for MemoryOpError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Host(err) => Some(err),
            Self::Overlap(err) => Some(err),
            Self::ZeroLength
            | Self::UnmappedRange { .. }
            | Self::AddressOverflow
            | Self::AddressNotRepresentable { .. }
            | Self::InvalidRemap(_)
            | Self::Unsupported(_) => None,
        }
    }
}

impl From<MemoryMapError> for MemoryOpError {
    fn from(value: MemoryMapError) -> Self {
        Self::Overlap(value)
    }
}

#[derive(Copy, Clone, Debug)]
struct SharedWriteRegion {
    guest_start: u64,
    file_start: u64,
    file_end: u64,
    perms: MappingPerms,
}

#[derive(Debug)]
pub struct GuestMemoryMap {
    guest_mode: GuestMode,
    page_size: u64,
    mmap_cursor: u64,
    brk: Option<BrkState>,
    regions: BTreeMap<u64, MemoryRegion>,
    code_images: BTreeMap<u64, Option<CodeImage>>,
    /// File-space ranges of shared, executable, file-backed regions, keyed by
    /// file identity. Answers "does an exec alias share these file bytes"
    /// without scanning every region. Maintained by the region insert/remove
    /// helpers; entries are `(file_offset, file_end)`.
    shared_exec_ranges: BTreeMap<FileIdentity, Vec<(u64, u64)>>,
    /// Shared, writable, file-backed regions by file identity, sorted by
    /// guest start. Lets SMC write-alias queries iterate only the regions of
    /// one file instead of the whole map.
    shared_write_regions: BTreeMap<FileIdentity, Vec<SharedWriteRegion>>,
    #[cfg(test)]
    test_address_space_lease: AtomicBool,
}

#[derive(Clone, Debug)]
struct MemoryRegion {
    guest_start: u64,
    guest_len: u64,
    file_backed_len: u64,
    file_offset: u64,
    fd: Option<i32>,
    file_identity: Option<FileIdentity>,
    shared: bool,
    perms: MappingPerms,
    name: Option<String>,
    backing: RegionBacking,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct MapSpan {
    start: u64,
    len: u64,
    advance_cursor: bool,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum FixedMapMode {
    NoReplace,
    Replace,
}

#[derive(Clone, Debug)]
enum RegionBacking {
    Owned(Arc<[u8]>),
    HostExternal(NonZeroUsize),
    Managed,
}

#[derive(Copy, Clone, Debug)]
struct HostMapRegion {
    start: u64,
    end: u64,
    perms: HostMapPerms,
}

#[derive(Copy, Clone, Debug)]
struct HostMapPerms {
    read: bool,
    write: bool,
    exec: bool,
}

impl Drop for GuestMemoryMap {
    fn drop(&mut self) {
        for region in self.regions.values() {
            if matches!(region.backing, RegionBacking::Managed) {
                let _ = self.unmap_host_range(region.guest_start, region.guest_len);
            }
        }
        #[cfg(test)]
        if self.test_address_space_lease.load(Ordering::Relaxed) {
            TEST_ADDRESS_SPACE_IN_USE.store(false, Ordering::Release);
        }
    }
}

/// How a loaded file image backs a guest mapping.
pub(crate) struct FileImage {
    pub(crate) file_backed_len: u64,
    pub(crate) file_offset: u64,
    pub(crate) perms: MappingPerms,
    pub(crate) data: Arc<[u8]>,
    pub(crate) name: Option<String>,
}

/// How an open host fd backs a guest mapping.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct FileIdentity {
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub modified_sec: i64,
    pub modified_nsec: i64,
}

#[derive(Clone)]
pub(crate) struct FdMapping {
    pub(crate) file_backed_len: u64,
    pub(crate) perms: MappingPerms,
    pub(crate) shared: bool,
    pub(crate) fd: i32,
    pub(crate) file_identity: FileIdentity,
    pub(crate) file_offset: i64,
    pub(crate) name: Option<String>,
}

fn closest_code_anchor(anchors: &[u64], projected: u64) -> Option<u64> {
    anchors
        .iter()
        .copied()
        .min_by_key(|anchor| (anchor.abs_diff(projected), *anchor))
}

impl GuestMemoryMap {
    fn validate_regions(&self) {
        #[cfg(not(debug_assertions))]
        if !MM_VALIDATE_HOST_MAPPINGS.load(Ordering::Relaxed) {
            return;
        }

        let mut last_end = 0_u64;
        let mut first = true;
        for (guest_start, region) in &self.regions {
            assert_eq!(
                *guest_start, region.guest_start,
                "region key/start mismatch"
            );
            assert!(region.guest_len != 0, "zero-length region");
            let guest_end = region.guest_end();
            assert!(guest_end > region.guest_start, "non-increasing region end");
            if !first {
                assert!(last_end <= *guest_start, "overlapping region metadata");
            }
            first = false;
            last_end = guest_end;
        }
    }

    fn validate_host_mappings(&self, stage: u64) {
        if !MM_VALIDATE_HOST_MAPPINGS.load(Ordering::Relaxed) {
            return;
        }

        let host_maps = match read_proc_self_maps() {
            Ok(maps) => maps,
            Err(errno) => self.abort_host_maps_validation(stage, errno),
        };
        for region in self.regions.values() {
            if !matches!(region.backing, RegionBacking::Managed) || region.guest_len == 0 {
                continue;
            }

            let host = match self.guest_to_host_range(region.guest_start, region.guest_len) {
                Ok(host) => host,
                Err(err) => self.abort_host_mapping_validation(stage, region, Some(err), None),
            };
            let len = match usize::try_from(region.guest_len) {
                Ok(len) => len,
                Err(_) => self.abort_host_mapping_validation(
                    stage,
                    region,
                    Some(MemoryOpError::AddressOverflow),
                    None,
                ),
            };
            let page_count = match usize::try_from(region.guest_len / self.page_size) {
                Ok(page_count) => page_count,
                Err(_) => self.abort_host_mapping_validation(
                    stage,
                    region,
                    Some(MemoryOpError::AddressOverflow),
                    None,
                ),
            };
            let mut residency = Vec::new();
            residency.resize(page_count, 0);
            if let Err(errno) =
                hostcalls::mincore(host as *mut core::ffi::c_void, len, residency.as_mut_ptr())
            {
                self.abort_host_mapping_validation(stage, region, None, Some(errno));
            }
            let Some(host_end) = host.checked_add(region.guest_len) else {
                self.abort_host_mapping_validation(
                    stage,
                    region,
                    Some(MemoryOpError::AddressOverflow),
                    None,
                );
            };
            if !host_maps_cover_region(&host_maps, host, host_end, region.perms) {
                self.abort_host_mapping_validation(stage, region, None, Some(abi::EACCES));
            }
        }
    }

    fn finish_memory_transaction(&self, stage: u64) {
        self.validate_regions();
        self.validate_host_mappings(stage);
    }

    fn abort_host_mapping_validation(
        &self,
        _stage: u64,
        _region: &MemoryRegion,
        _error: Option<MemoryOpError>,
        _errno: Option<i32>,
    ) -> ! {
        hostcalls::exit_group(126)
    }

    fn abort_host_maps_validation(&self, _stage: u64, _errno: i32) -> ! {
        hostcalls::exit_group(126)
    }

    #[must_use]
    pub fn new(guest_mode: GuestMode) -> Self {
        let page_size = host_page_size();
        Self {
            guest_mode,
            page_size,
            mmap_cursor: default_mmap_base(guest_mode, page_size),
            brk: None,
            regions: BTreeMap::new(),
            code_images: BTreeMap::new(),
            shared_exec_ranges: BTreeMap::new(),
            shared_write_regions: BTreeMap::new(),
            #[cfg(test)]
            test_address_space_lease: AtomicBool::new(false),
        }
    }

    #[cfg(test)]
    pub(crate) fn isolate_dynamic_mappings(&mut self) {
        let (slots, stride) = match self.guest_mode {
            GuestMode::X86 => (&TEST_X86_MMAP_SLOT, 0x0080_0000),
            GuestMode::X86_64 => (&TEST_X64_MMAP_SLOT, 0x1_0000_0000),
        };
        let slot = slots.fetch_add(1, Ordering::Relaxed);
        self.mmap_cursor = slot
            .checked_mul(stride)
            .and_then(|offset| self.mmap_cursor.checked_add(offset))
            .unwrap_or(self.mmap_cursor);
    }

    #[cfg(test)]
    #[must_use]
    pub fn guest_mode(&self) -> GuestMode {
        self.guest_mode
    }

    #[cfg(test)]
    #[must_use]
    pub fn page_size(&self) -> u64 {
        self.page_size
    }

    #[must_use]
    pub fn host_page_size(&self) -> u64 {
        self.page_size
    }

    #[must_use]
    pub fn mapped_bytes(&self) -> u64 {
        self.regions.values().fold(0_u64, |total, region| {
            total.saturating_add(region.guest_len)
        })
    }

    fn claim_map_span(
        &mut self,
        guest_start: Option<u64>,
        guest_len: u64,
    ) -> Result<MapSpan, MemoryOpError> {
        if guest_len == 0 {
            return Err(MemoryOpError::ZeroLength);
        }
        let len = align_up(guest_len, self.page_size)?;
        let (start, advance_cursor) = match guest_start {
            Some(start) => {
                ensure_page_aligned(start, self.page_size)?;
                (start, false)
            }
            None => (self.find_free_guest_range(len)?, true),
        };
        Ok(MapSpan {
            start,
            len,
            advance_cursor,
        })
    }

    fn finish_map_span(&mut self, span: MapSpan) -> Result<(), MemoryOpError> {
        if span.advance_cursor {
            self.advance_alloc_cursor(span.start + span.len)?;
        }
        Ok(())
    }

    #[must_use]
    pub fn regions(&self) -> Vec<MemoryRegionInfo> {
        self.regions.values().map(MemoryRegion::info).collect()
    }

    #[must_use]
    pub fn perms_at(&self, guest_addr: u64) -> Option<MappingPerms> {
        self.find_region(guest_addr).map(|region| region.perms)
    }

    #[must_use]
    pub fn range_has_perms(
        &self,
        guest_start: u64,
        guest_len: u64,
        required: MappingPerms,
    ) -> bool {
        if guest_len == 0 {
            return true;
        }
        let Some(guest_end) = guest_start.checked_add(guest_len) else {
            return false;
        };

        let mut cursor = guest_start;
        while cursor < guest_end {
            let Some(region) = self.find_region(cursor) else {
                return false;
            };
            if !region.perms.contains(required) {
                return false;
            }
            cursor = region.guest_end().min(guest_end);
        }
        true
    }

    #[must_use]
    pub fn range_overlap_with_perms(
        &self,
        guest_start: u64,
        guest_end: u64,
        required: MappingPerms,
    ) -> Option<(u64, u64)> {
        if guest_start >= guest_end {
            return None;
        }

        let mut found: Option<(u64, u64)> = None;
        if let Some((_, prev)) = self.regions.range(..=guest_start).next_back()
            && prev.guest_start < guest_end
            && prev.guest_end() > guest_start
            && prev.perms.contains(required)
        {
            let overlap = (
                prev.guest_start.max(guest_start),
                prev.guest_end().min(guest_end),
            );
            found = Some(overlap);
        }
        for (_, region) in self.regions.range(guest_start..guest_end) {
            if region.guest_start >= guest_end {
                break;
            }
            if !region.perms.contains(required) {
                continue;
            }
            let overlap = (
                region.guest_start.max(guest_start),
                region.guest_end().min(guest_end),
            );
            found = Some(match found {
                Some((current_start, current_end)) => {
                    (current_start.min(overlap.0), current_end.max(overlap.1))
                }
                None => overlap,
            });
        }
        found
    }

    #[must_use]
    pub(crate) fn guest_host_segments(
        &self,
        guest_start: u64,
        guest_end: u64,
    ) -> Option<Vec<GuestHostSegment>> {
        if guest_start >= guest_end {
            return Some(Vec::new());
        }

        let mut cursor = guest_start;
        let mut segments = Vec::new();
        while cursor < guest_end {
            let region = self.find_region(cursor)?;
            let segment_end = guest_end.min(region.guest_end());
            let len = segment_end.checked_sub(cursor)?;
            let host_addr = self.host_address_for_guest_range(cursor, len)?;
            segments.push(GuestHostSegment {
                guest_start: cursor,
                host_addr,
                len,
            });
            cursor = segment_end;
        }
        Some(segments)
    }

    #[must_use]
    pub fn shared_executable_mirror_intersects(&self, guest_start: u64, guest_len: u64) -> bool {
        let Some(guest_end) = guest_start.checked_add(guest_len) else {
            return true;
        };

        if let Some((_, source)) = self.regions.range(..=guest_start).next_back()
            && source.guest_start < guest_start
            && source.guest_end() > guest_start
            && self.has_shared_exec_alias(source)
        {
            return true;
        }

        self.regions
            .range(guest_start..guest_end)
            .any(|(_, source)| self.has_shared_exec_alias(source))
    }

    #[inline]
    fn shared_exec_file_range(region: &MemoryRegion) -> Option<(FileIdentity, (u64, u64))> {
        if !region.shared || !region.perms.contains(MappingPerms::EXEC) {
            return None;
        }
        let identity = region.file_identity?;
        if region.file_backed_len == 0 {
            return None;
        }
        Some((
            identity,
            (
                region.file_offset,
                region.file_offset.saturating_add(region.file_backed_len),
            ),
        ))
    }

    #[inline]
    fn shared_write_file_range(region: &MemoryRegion) -> Option<(FileIdentity, SharedWriteRegion)> {
        if !region.shared || !region.perms.contains(MappingPerms::WRITE) {
            return None;
        }
        let identity = region.file_identity?;
        if region.file_backed_len == 0 {
            return None;
        }
        Some((
            identity,
            SharedWriteRegion {
                guest_start: region.guest_start,
                file_start: region.file_offset,
                file_end: region.file_offset.saturating_add(region.file_backed_len),
                perms: region.perms,
            },
        ))
    }

    fn track_shared_exec(&mut self, region: &MemoryRegion) {
        if let Some((identity, range)) = Self::shared_exec_file_range(region) {
            self.shared_exec_ranges
                .entry(identity)
                .or_default()
                .push(range);
        }
        if let Some((identity, entry)) = Self::shared_write_file_range(region) {
            let entries = self.shared_write_regions.entry(identity).or_default();
            let pos = entries
                .binary_search_by_key(&entry.guest_start, |candidate| candidate.guest_start)
                .unwrap_or_else(|pos| pos);
            entries.insert(pos, entry);
        }
    }

    fn untrack_shared_exec(&mut self, region: &MemoryRegion) {
        if let Some((identity, range)) = Self::shared_exec_file_range(region) {
            if let Some(ranges) = self.shared_exec_ranges.get_mut(&identity) {
                if let Some(pos) = ranges.iter().position(|&candidate| candidate == range) {
                    ranges.swap_remove(pos);
                }
                if ranges.is_empty() {
                    self.shared_exec_ranges.remove(&identity);
                }
            }
        }
        if let Some((identity, entry)) = Self::shared_write_file_range(region) {
            if let Some(entries) = self.shared_write_regions.get_mut(&identity) {
                if let Some(pos) = entries
                    .iter()
                    .position(|candidate| candidate.guest_start == entry.guest_start)
                {
                    entries.remove(pos);
                }
                if entries.is_empty() {
                    self.shared_write_regions.remove(&identity);
                }
            }
        }
    }

    fn insert_indexed(&mut self, guest_start: u64, region: MemoryRegion) {
        self.code_images.clear();
        self.track_shared_exec(&region);
        if let Some(old) = self.regions.insert(guest_start, region) {
            self.untrack_shared_exec(&old);
        }
    }

    fn remove_indexed(&mut self, guest_start: u64) {
        self.code_images.clear();
        if let Some(old) = self.regions.remove(&guest_start) {
            self.untrack_shared_exec(&old);
        }
    }

    fn has_shared_exec_alias(&self, source: &MemoryRegion) -> bool {
        if !source.shared {
            return false;
        }
        let Some(identity) = source.file_identity else {
            return false;
        };
        let Some(ranges) = self.shared_exec_ranges.get(&identity) else {
            return false;
        };
        let source_end = source.file_offset.saturating_add(source.file_backed_len);
        ranges
            .iter()
            .any(|&(start, end)| source.file_offset < end && start < source_end)
    }

    #[must_use]
    pub fn smc_write_aliases_for_exec_range(
        &self,
        exec: runtime::memory::GuestRange,
    ) -> Vec<SmcWriteAlias> {
        let mut aliases = Vec::new();
        if exec.end <= exec.start {
            return aliases;
        }
        for source in self.overlapping_regions(exec.start, exec.end) {
            if !source.shared || !source.perms.contains(MappingPerms::EXEC) {
                continue;
            }
            let Some(identity) = source.file_identity else {
                continue;
            };
            let Some(candidates) = self.shared_write_regions.get(&identity) else {
                continue;
            };
            let source_exec_start = exec.start.max(source.guest_start);
            let source_exec_end = exec.end.min(source.guest_end());
            let source_file_start = source.file_offset + (source_exec_start - source.guest_start);
            let source_file_end = source.file_offset + (source_exec_end - source.guest_start);
            for candidate in candidates {
                let file_start = source_file_start.max(candidate.file_start);
                let file_end = source_file_end.min(candidate.file_end);
                if file_start >= file_end {
                    continue;
                }
                let write_start = candidate.guest_start + (file_start - candidate.file_start);
                let write_end = candidate.guest_start + (file_end - candidate.file_start);
                let exec_start = source.guest_start + (file_start - source.file_offset);
                let exec_end = source.guest_start + (file_end - source.file_offset);
                aliases.push(SmcWriteAlias {
                    write_start,
                    write_end,
                    exec_start,
                    exec_end,
                    write_perms: memory_perms(candidate.perms),
                });
            }
        }
        aliases
    }

    #[must_use]
    pub fn brk_state(&self) -> Option<BrkState> {
        self.brk
    }

    pub fn initialize_brk(&mut self, guest_addr: u64) -> Result<(), MemoryOpError> {
        let current = align_up(guest_addr, self.page_size)?;
        self.brk = Some(BrkState {
            start: current,
            current,
            mapped_end: current,
        });
        self.mmap_cursor = self.mmap_cursor.max(current);
        Ok(())
    }

    pub fn set_brk(&mut self, new_end: u64) -> Result<u64, MemoryOpError> {
        let Some(mut brk) = self.brk else {
            return Err(MemoryOpError::Unsupported(
                "brk is unavailable before an image establishes an initial break",
            ));
        };

        if new_end < brk.start {
            return Ok(brk.current);
        }

        let prev_mapped_end = brk.mapped_end;
        let new_mapped_end = align_up(new_end, self.page_size)?;
        if new_mapped_end > brk.mapped_end {
            self.map_fixed_anonymous_range(
                brk.mapped_end,
                new_mapped_end - brk.mapped_end,
                MappingPerms::READ | MappingPerms::WRITE,
                false,
                Some("[brk]".to_owned()),
            )?;
            brk.mapped_end = new_mapped_end;
            self.promote_brk_hugepages(brk.start, prev_mapped_end, new_mapped_end);
        } else if new_mapped_end < brk.mapped_end {
            self.unmap_range(new_mapped_end, brk.mapped_end - new_mapped_end)?;
            brk.mapped_end = new_mapped_end;
        }

        brk.current = new_end;
        self.brk = Some(brk);
        self.finish_memory_transaction(MM_STAGE_SET_BRK);
        Ok(brk.current)
    }

    pub fn register_owned_region(
        &mut self,
        guest_start: u64,
        guest_len: u64,
        perms: MappingPerms,
        data: Arc<[u8]>,
        name: Option<String>,
    ) -> Result<(), MemoryMapError> {
        let file_backed_len = u64::try_from(data.len()).map_err(|_| MemoryMapError {
            guest_start,
            guest_end: guest_start,
            conflict_start: guest_start,
            conflict_end: guest_start,
        })?;
        self.insert_region(MemoryRegion {
            guest_start,
            guest_len,
            file_backed_len,
            file_offset: 0,
            fd: None,
            file_identity: None,
            shared: false,
            perms,
            name,
            backing: RegionBacking::Owned(data),
        })
    }

    pub unsafe fn register_host_region(
        &mut self,
        guest_start: u64,
        guest_len: u64,
        perms: MappingPerms,
        host_base: usize,
        name: Option<String>,
    ) -> Result<(), MemoryMapError> {
        let base = NonZeroUsize::new(host_base).ok_or(MemoryMapError {
            guest_start,
            guest_end: guest_start.saturating_add(guest_len),
            conflict_start: guest_start,
            conflict_end: guest_start,
        })?;
        self.insert_region(MemoryRegion {
            guest_start,
            guest_len,
            file_backed_len: guest_len,
            file_offset: 0,
            fd: None,
            file_identity: None,
            shared: false,
            perms,
            name,
            backing: RegionBacking::HostExternal(base),
        })
    }

    pub fn map_file_backed_region(
        &mut self,
        guest_start: u64,
        guest_len: u64,
        image: FileImage,
    ) -> Result<(), MemoryOpError> {
        let FileImage {
            file_backed_len,
            file_offset,
            perms,
            data,
            name,
        } = image;
        if guest_len == 0 {
            return Err(MemoryOpError::ZeroLength);
        }
        if file_backed_len > guest_len || u64::try_from(data.len()).ok() != Some(file_backed_len) {
            return Err(MemoryOpError::Host(host_error(
                "loaded segment file image does not match its declared file length",
                abi::EINVAL,
            )));
        }
        let host_ptr = self.map_host_range_at_guest(
            guest_start,
            guest_len,
            MappingPerms::READ | MappingPerms::WRITE,
            false,
            FixedMapMode::NoReplace,
        )?;
        unsafe {
            // SAFETY: host_ptr references a newly created anonymous mapping with at least
            // guest_len bytes and `data.len()` is bounded by `file_backed_len <= guest_len`.
            ptr::copy_nonoverlapping(data.as_ptr(), host_ptr, data.len());
        }
        if perms != (MappingPerms::READ | MappingPerms::WRITE) {
            self.protect_host_range(guest_start, guest_len, perms)?;
        }
        let region = MemoryRegion {
            guest_start,
            guest_len,
            file_backed_len,
            file_offset,
            fd: None,
            file_identity: None,
            shared: false,
            perms,
            name,
            backing: RegionBacking::Managed,
        };
        if let Err(err) = self.insert_region(region) {
            let _ = self.unmap_host_range(guest_start, guest_len);
            return Err(err.into());
        }
        Ok(())
    }

    pub fn map_file_backed_fd_region(
        &mut self,
        guest_start: u64,
        guest_len: u64,
        mapping: FdMapping,
    ) -> Result<(), MemoryOpError> {
        self.map_file_fd_at(guest_start, guest_len, mapping, FixedMapMode::NoReplace)
    }

    fn map_file_fd_at(
        &mut self,
        guest_start: u64,
        guest_len: u64,
        mapping: FdMapping,
        mode: FixedMapMode,
    ) -> Result<(), MemoryOpError> {
        let FdMapping {
            file_backed_len,
            perms,
            shared,
            fd,
            file_identity,
            file_offset,
            name,
        } = mapping;
        if guest_len == 0 {
            return Err(MemoryOpError::ZeroLength);
        }
        if file_backed_len > guest_len {
            return Err(MemoryOpError::Host(host_error(
                "file-backed mapping exceeds guest length",
                abi::EINVAL,
            )));
        }
        if file_offset < 0 || (file_offset as u64) & (self.page_size - 1) != 0 {
            return Err(MemoryOpError::Host(host_error(
                "file-backed mapping offset is not page aligned",
                abi::EINVAL,
            )));
        }
        self.map_host_file_range_at_guest(
            guest_start,
            guest_len,
            perms,
            shared,
            fd,
            file_offset,
            mode,
        )?;
        if mode == FixedMapMode::Replace {
            self.remove_range_metadata(guest_start, guest_len)?;
        }

        let region = MemoryRegion {
            guest_start,
            guest_len,
            file_backed_len,
            file_offset: file_offset as u64,
            fd: Some(fd),
            file_identity: Some(file_identity),
            shared,
            perms,
            name,
            backing: RegionBacking::Managed,
        };
        if let Err(err) = self.insert_region(region) {
            let _ = self.unmap_host_range(guest_start, guest_len);
            return Err(err.into());
        }
        Ok(())
    }

    pub fn map_file_backed(
        &mut self,
        guest_start: Option<u64>,
        guest_len: u64,
        file_backed_len: u64,
        perms: MappingPerms,
        data: Arc<[u8]>,
        name: Option<String>,
    ) -> Result<u64, MemoryOpError> {
        let span = self.claim_map_span(guest_start, guest_len)?;

        self.map_file_backed_region(
            span.start,
            span.len,
            FileImage {
                file_backed_len,
                file_offset: 0,
                perms,
                data,
                name,
            },
        )?;
        self.finish_map_span(span)?;
        Ok(span.start)
    }

    #[cfg(test)]
    pub fn map_file_backed_fd(
        &mut self,
        guest_start: Option<u64>,
        guest_len: u64,
        file_backed_len: u64,
        perms: MappingPerms,
        fd: i32,
        file_offset: i64,
        name: Option<String>,
    ) -> Result<u64, MemoryOpError> {
        let stat = hostcalls::fstat(fd)
            .map_err(|errno| MemoryOpError::Host(host_error("fstat", errno)))?;
        let size = u64::try_from(stat.st_size)
            .map_err(|_| MemoryOpError::Host(host_error("file size is negative", abi::EINVAL)))?;
        self.map_file_backed_fd_with_sharing(
            guest_start,
            guest_len,
            FdMapping {
                file_backed_len,
                perms,
                shared: false,
                fd,
                file_identity: FileIdentity {
                    dev: stat.st_dev,
                    ino: stat.st_ino,
                    size,
                    modified_sec: stat.st_mtime,
                    modified_nsec: stat.st_mtime_nsec,
                },
                file_offset,
                name,
            },
        )
    }

    pub fn map_file_backed_fd_with_sharing(
        &mut self,
        guest_start: Option<u64>,
        guest_len: u64,
        mapping: FdMapping,
    ) -> Result<u64, MemoryOpError> {
        let span = self.claim_map_span(guest_start, guest_len)?;

        self.map_file_backed_fd_region(span.start, span.len, mapping)?;
        self.finish_map_span(span)?;
        Ok(span.start)
    }

    pub fn replace_file_fd(
        &mut self,
        guest_start: u64,
        guest_len: u64,
        mapping: FdMapping,
    ) -> Result<u64, MemoryOpError> {
        let span = self.claim_map_span(Some(guest_start), guest_len)?;
        self.map_file_fd_at(span.start, span.len, mapping, FixedMapMode::Replace)?;
        self.finish_map_span(span)?;
        Ok(span.start)
    }

    pub fn map_file_backed_fd_prefer(
        &mut self,
        preferred_start: Option<u64>,
        guest_len: u64,
        mapping: FdMapping,
    ) -> Result<u64, MemoryOpError> {
        match preferred_start {
            Some(start) => {
                ensure_page_aligned(start, self.page_size)?;
                let preferred = mapping.clone();
                match self.map_file_backed_fd_with_sharing(Some(start), guest_len, preferred) {
                    Ok(mapped) => Ok(mapped),
                    Err(MemoryOpError::Host(err))
                        if err.errno == abi::EEXIST || err.errno == abi::EADDRINUSE =>
                    {
                        self.map_file_backed_fd_with_sharing(None, guest_len, mapping)
                    }
                    Err(MemoryOpError::Overlap(_)) => {
                        self.map_file_backed_fd_with_sharing(None, guest_len, mapping)
                    }
                    Err(other) => Err(other),
                }
            }
            None => self.map_file_backed_fd_with_sharing(None, guest_len, mapping),
        }
    }

    #[cfg(test)]
    pub fn map_anonymous(
        &mut self,
        guest_start: Option<u64>,
        guest_len: u64,
        perms: MappingPerms,
        name: Option<String>,
    ) -> Result<u64, MemoryOpError> {
        self.map_anonymous_with_sharing(guest_start, guest_len, perms, false, name)
    }

    pub fn map_anonymous_with_sharing(
        &mut self,
        guest_start: Option<u64>,
        guest_len: u64,
        perms: MappingPerms,
        shared: bool,
        name: Option<String>,
    ) -> Result<u64, MemoryOpError> {
        let span = self.claim_map_span(guest_start, guest_len)?;

        self.map_fixed_anonymous_range(span.start, span.len, perms, shared, name)?;
        self.advise_hugepage_interior(span.start, span.len, perms, shared);
        self.finish_map_span(span)?;
        Ok(span.start)
    }

    pub fn replace_anon(
        &mut self,
        guest_start: u64,
        guest_len: u64,
        perms: MappingPerms,
        shared: bool,
        name: Option<String>,
    ) -> Result<u64, MemoryOpError> {
        let span = self.claim_map_span(Some(guest_start), guest_len)?;
        self.map_host_range_at_guest(span.start, span.len, perms, shared, FixedMapMode::Replace)?;
        self.remove_range_metadata(span.start, span.len)?;
        self.insert_region(MemoryRegion {
            guest_start: span.start,
            guest_len: span.len,
            file_backed_len: 0,
            file_offset: 0,
            fd: None,
            file_identity: None,
            shared,
            perms,
            name,
            backing: RegionBacking::Managed,
        })?;
        self.advise_hugepage_interior(span.start, span.len, perms, shared);
        self.finish_map_span(span)?;
        Ok(span.start)
    }

    pub fn map_anonymous_prefer(
        &mut self,
        preferred_start: Option<u64>,
        guest_len: u64,
        perms: MappingPerms,
        shared: bool,
        name: Option<String>,
    ) -> Result<u64, MemoryOpError> {
        match preferred_start {
            Some(start) => {
                ensure_page_aligned(start, self.page_size)?;
                match self.map_anonymous_with_sharing(
                    Some(start),
                    guest_len,
                    perms,
                    shared,
                    name.clone(),
                ) {
                    Ok(mapped) => Ok(mapped),
                    Err(MemoryOpError::Host(err))
                        if err.errno == abi::EEXIST || err.errno == abi::EADDRINUSE =>
                    {
                        self.map_anonymous_with_sharing(None, guest_len, perms, shared, name)
                    }
                    Err(MemoryOpError::Overlap(_)) => {
                        self.map_anonymous_with_sharing(None, guest_len, perms, shared, name)
                    }
                    Err(other) => Err(other),
                }
            }
            None => self.map_anonymous_with_sharing(None, guest_len, perms, shared, name),
        }
    }

    pub fn choose_dynamic_load_base(
        &self,
        image_start_offset: u64,
        image_span_len: u64,
        preferred_base: Option<u64>,
    ) -> Result<u64, MemoryOpError> {
        if image_span_len == 0 {
            return Err(MemoryOpError::ZeroLength);
        }
        ensure_page_aligned(image_start_offset, self.page_size)?;
        let image_span_len = align_up(image_span_len, self.page_size)?;

        if let Some(preferred_base) = preferred_base {
            ensure_page_aligned(preferred_base, self.page_size)?;
            if self.try_dynamic_load_base(preferred_base, image_start_offset, image_span_len)? {
                return Ok(preferred_base);
            }
        }

        let preferred_start = preferred_base
            .map(|base| {
                base.checked_add(image_start_offset)
                    .ok_or(MemoryOpError::AddressOverflow)
            })
            .transpose()?;
        let guest_start = self.find_free_guest_range_from(
            preferred_start.unwrap_or_else(|| {
                self.mmap_cursor
                    .max(default_mmap_base(self.guest_mode, self.page_size))
            }),
            image_span_len,
        )?;
        guest_start
            .checked_sub(image_start_offset)
            .ok_or(MemoryOpError::AddressOverflow)
    }

    pub fn unmap(&mut self, guest_start: u64, guest_len: u64) -> Result<(), MemoryOpError> {
        self.unmap_range(guest_start, guest_len)
    }

    pub fn unmap_overlaps(
        &mut self,
        guest_start: u64,
        guest_len: u64,
    ) -> Result<(), MemoryOpError> {
        if guest_len == 0 {
            return Err(MemoryOpError::ZeroLength);
        }
        ensure_page_aligned(guest_start, self.page_size)?;
        let guest_len = align_up(guest_len, self.page_size)?;
        let guest_end = guest_start
            .checked_add(guest_len)
            .ok_or(MemoryOpError::AddressOverflow)?;

        let overlaps = self.overlapping_regions(guest_start, guest_end);
        for region in &overlaps {
            if matches!(region.backing, RegionBacking::Managed) {
                let unmap_start = region.guest_start.max(guest_start);
                let unmap_end = region.guest_end().min(guest_end);
                self.unmap_host_range(unmap_start, unmap_end - unmap_start)?;
            }
        }

        for region in overlaps {
            self.remove_indexed(region.guest_start);

            if region.guest_start < guest_start {
                self.insert_indexed(
                    region.guest_start,
                    MemoryRegion {
                        guest_len: guest_start - region.guest_start,
                        ..region.clone()
                    },
                );
            }

            let overlap_end = region.guest_end().min(guest_end);
            if overlap_end < region.guest_end() {
                let removed_prefix = overlap_end - region.guest_start;
                let removed_file_prefix = region.file_backed_len.min(removed_prefix);
                self.insert_indexed(
                    overlap_end,
                    MemoryRegion {
                        guest_start: overlap_end,
                        guest_len: region.guest_end() - overlap_end,
                        file_backed_len: region.file_backed_len.saturating_sub(removed_file_prefix),
                        file_offset: region.file_offset.saturating_add(removed_file_prefix),
                        ..region
                    },
                );
            }
        }

        self.finish_memory_transaction(MM_STAGE_UNMAP_OVERLAPS);
        Ok(())
    }

    pub fn forget_range(&mut self, guest_start: u64, guest_len: u64) -> Result<(), MemoryOpError> {
        self.remove_range_metadata(guest_start, guest_len)
    }

    pub fn protect(
        &mut self,
        guest_start: u64,
        guest_len: u64,
        perms: MappingPerms,
    ) -> Result<(), MemoryOpError> {
        if guest_len == 0 {
            return Err(MemoryOpError::ZeroLength);
        }
        ensure_page_aligned(guest_start, self.page_size)?;
        let guest_len = align_up(guest_len, self.page_size)?;
        let guest_end = guest_start
            .checked_add(guest_len)
            .ok_or(MemoryOpError::AddressOverflow)?;
        self.ensure_range_mapped(guest_start, guest_end)?;

        let overlaps = self.overlapping_regions(guest_start, guest_end);
        for region in &overlaps {
            if matches!(region.backing, RegionBacking::Managed) {
                let protect_start = region.guest_start.max(guest_start);
                let protect_end = region.guest_end().min(guest_end);
                self.protect_host_range(protect_start, protect_end - protect_start, perms)?;
            }
        }

        for region in overlaps {
            self.remove_indexed(region.guest_start);

            if region.guest_start < guest_start {
                self.insert_indexed(
                    region.guest_start,
                    MemoryRegion {
                        guest_len: guest_start - region.guest_start,
                        ..region.clone()
                    },
                );
            }

            let mid_start = region.guest_start.max(guest_start);
            let mid_end = region.guest_end().min(guest_end);
            let mid_removed_prefix = mid_start - region.guest_start;
            let mid_file_prefix = region.file_backed_len.min(mid_removed_prefix);
            self.insert_indexed(
                mid_start,
                MemoryRegion {
                    guest_start: mid_start,
                    guest_len: mid_end - mid_start,
                    file_backed_len: region
                        .file_backed_len
                        .saturating_sub(mid_file_prefix)
                        .min(mid_end - mid_start),
                    file_offset: region.file_offset.saturating_add(mid_file_prefix),
                    perms,
                    ..region.clone()
                },
            );

            if mid_end < region.guest_end() {
                let right_removed_prefix = mid_end - region.guest_start;
                let right_file_prefix = region.file_backed_len.min(right_removed_prefix);
                self.insert_indexed(
                    mid_end,
                    MemoryRegion {
                        guest_start: mid_end,
                        guest_len: region.guest_end() - mid_end,
                        file_backed_len: region.file_backed_len.saturating_sub(right_file_prefix),
                        file_offset: region.file_offset.saturating_add(right_file_prefix),
                        ..region
                    },
                );
            }
        }

        self.finish_memory_transaction(MM_STAGE_PROTECT);
        Ok(())
    }

    pub fn register_managed_region(
        &mut self,
        guest_start: u64,
        guest_len: u64,
        file_backed_len: u64,
        perms: MappingPerms,
        shared: bool,
        name: Option<String>,
    ) -> Result<(), MemoryMapError> {
        self.insert_region(MemoryRegion {
            guest_start,
            guest_len,
            file_backed_len,
            file_offset: 0,
            fd: None,
            file_identity: None,
            shared,
            perms,
            name,
            backing: RegionBacking::Managed,
        })
    }

    pub fn ensure_unmapped_range(
        &self,
        guest_start: u64,
        guest_len: u64,
    ) -> Result<(), MemoryMapError> {
        if guest_len == 0 {
            return Ok(());
        }
        ensure_page_aligned(guest_start, self.page_size).map_err(|_| MemoryMapError {
            guest_start,
            guest_end: guest_start,
            conflict_start: guest_start,
            conflict_end: guest_start,
        })?;
        let guest_len = align_up(guest_len, self.page_size).map_err(|_| MemoryMapError {
            guest_start,
            guest_end: guest_start,
            conflict_start: guest_start,
            conflict_end: guest_start,
        })?;
        let guest_end = guest_start.checked_add(guest_len).ok_or(MemoryMapError {
            guest_start,
            guest_end: guest_start,
            conflict_start: guest_start,
            conflict_end: guest_start,
        })?;
        if let Some(prev) = self
            .regions
            .range(..=guest_start)
            .next_back()
            .map(|(_, region)| region)
            .filter(|region| region.guest_end() > guest_start)
        {
            return Err(MemoryMapError {
                guest_start,
                guest_end,
                conflict_start: prev.guest_start,
                conflict_end: prev.guest_end(),
            });
        }
        if let Some(next) = self
            .regions
            .range(guest_start..guest_end)
            .next()
            .map(|(_, region)| region)
        {
            return Err(MemoryMapError {
                guest_start,
                guest_end,
                conflict_start: next.guest_start,
                conflict_end: next.guest_end(),
            });
        }
        Ok(())
    }

    pub fn remap(
        &mut self,
        old_guest_start: u64,
        old_guest_len: u64,
        new_guest_len: u64,
        flags: MremapFlags,
        new_guest_start: Option<u64>,
    ) -> Result<u64, MemoryOpError> {
        if flags.contains(MremapFlags::DONT_UNMAP) {
            return Err(MemoryOpError::Unsupported("MREMAP_DONTUNMAP"));
        }
        if old_guest_len == 0 {
            return self.remap_copy(old_guest_start, new_guest_len, flags, new_guest_start);
        }
        if new_guest_len == 0 {
            return Err(MemoryOpError::ZeroLength);
        }
        ensure_page_aligned(old_guest_start, self.page_size)?;
        let old_guest_len = align_up(old_guest_len, self.page_size)?;
        let new_guest_len = align_up(new_guest_len, self.page_size)?;
        let old_guest_end = old_guest_start
            .checked_add(old_guest_len)
            .ok_or(MemoryOpError::AddressOverflow)?;
        let fixed_target = new_guest_start.filter(|_| flags.contains(MremapFlags::FIXED));
        let source_check_end = if fixed_target.is_some() && old_guest_len > new_guest_len {
            old_guest_start
                .checked_add(new_guest_len)
                .ok_or(MemoryOpError::AddressOverflow)?
        } else {
            old_guest_end
        };

        if new_guest_start.is_none() && new_guest_len <= old_guest_len {
            self.ensure_range_mapped(old_guest_start, old_guest_end)?;
            if new_guest_len == old_guest_len {
                return Ok(old_guest_start);
            }
            self.unmap_range(
                old_guest_start + new_guest_len,
                old_guest_len - new_guest_len,
            )?;
            return Ok(old_guest_start);
        }

        let Some(region) = self.find_region(old_guest_start).cloned() else {
            return Err(MemoryOpError::UnmappedRange {
                guest_start: old_guest_start,
                guest_end: old_guest_start + old_guest_len,
            });
        };
        if source_check_end > region.guest_end() {
            if fixed_target.is_some() {
                return Err(MemoryOpError::Host(host_error(
                    "fixed mremap source spans multiple regions",
                    abi::EFAULT,
                )));
            }
            return Err(MemoryOpError::InvalidRemap(
                "mremap currently requires the source range to stay within one region",
            ));
        }
        if !matches!(region.backing, RegionBacking::Managed) {
            return Err(MemoryOpError::Unsupported(
                "mremap only supports managed process mappings",
            ));
        }
        let source_offset = old_guest_start - region.guest_start;
        let source_is_full_region = source_offset == 0 && region.guest_len == old_guest_len;
        if new_guest_start.is_none() && new_guest_len > old_guest_len && !source_is_full_region {
            return Err(MemoryOpError::InvalidRemap(
                "mremap growth currently requires the source range to cover the whole region",
            ));
        }

        if new_guest_len == old_guest_len && new_guest_start.is_none() {
            return Ok(old_guest_start);
        }

        if new_guest_len < old_guest_len && new_guest_start.is_none() {
            self.unmap_range(
                old_guest_start + new_guest_len,
                old_guest_len - new_guest_len,
            )?;
            return Ok(old_guest_start);
        }

        let old_host =
            self.host_address_for_guest(old_guest_start)
                .ok_or(MemoryOpError::UnmappedRange {
                    guest_start: old_guest_start,
                    guest_end: old_guest_start + old_guest_len,
                })?;
        let old_len = usize::try_from(old_guest_len).map_err(|_| MemoryOpError::AddressOverflow)?;
        let new_len = usize::try_from(new_guest_len).map_err(|_| MemoryOpError::AddressOverflow)?;
        let moved_source_file_backed_len = region
            .file_backed_len
            .saturating_sub(source_offset)
            .min(old_guest_len);
        let remapped_file_backed_len = if moved_source_file_backed_len == old_guest_len {
            new_guest_len
        } else {
            moved_source_file_backed_len.min(new_guest_len)
        };

        if new_guest_start.is_none() {
            let old_end = old_guest_start + old_guest_len;
            let new_end = old_guest_start + new_guest_len;
            let in_place_growth = self
                .regions
                .range(old_end..)
                .next()
                .is_none_or(|(_, next)| next.guest_start >= new_end);
            if new_guest_len > old_guest_len && in_place_growth {
                match hostcalls::mremap(
                    old_host as *mut core::ffi::c_void,
                    old_len,
                    new_len,
                    0,
                    core::ptr::null_mut(),
                ) {
                    Ok(remapped) if remapped as usize as u64 == old_host => {
                        self.replace_moved_region(
                            old_guest_start,
                            old_guest_len,
                            old_guest_start,
                            new_guest_len,
                            remapped_file_backed_len,
                            region,
                        );
                        return Ok(old_guest_start);
                    }
                    Ok(_) | Err(_) => {}
                }
            }
        }

        if !flags.contains(MremapFlags::MAY_MOVE) && new_guest_start.is_none() {
            return Err(MemoryOpError::Host(host_error(
                "mremap growth without MAY_MOVE ran out of address space",
                abi::ENOMEM,
            )));
        }

        let target_guest = if let Some(target) = new_guest_start {
            if !flags.contains(MremapFlags::FIXED) {
                return Err(MemoryOpError::InvalidRemap(
                    "fixed target requires MREMAP_FIXED",
                ));
            }
            ensure_page_aligned(target, self.page_size)?;
            let old_end = old_guest_start
                .checked_add(old_guest_len)
                .ok_or(MemoryOpError::AddressOverflow)?;
            let target_end = target
                .checked_add(new_guest_len)
                .ok_or(MemoryOpError::AddressOverflow)?;
            if target < old_end && old_guest_start < target_end {
                return Err(MemoryOpError::InvalidRemap(
                    "fixed target must not overlap the source mapping",
                ));
            }
            self.ensure_fixed_replace_target_is_guest_owned(target, new_guest_len)?;
            target
        } else {
            self.find_free_guest_range(new_guest_len)?
        };

        let target_host = self
            .guest_to_host_range(target_guest, new_guest_len)
            .map_err(|_| MemoryOpError::UnmappedRange {
                guest_start: target_guest,
                guest_end: target_guest + new_guest_len,
            })?;
        let remapped = hostcalls::mremap(
            old_host as *mut core::ffi::c_void,
            old_len,
            new_len,
            usize::from((flags | MremapFlags::FIXED | MremapFlags::MAY_MOVE).bits()),
            target_host as *mut core::ffi::c_void,
        )
        .map_err(|errno| MemoryOpError::Host(host_error("mremap guest range", errno)))?;
        if remapped as usize as u64 != target_host {
            return Err(MemoryOpError::Host(host_error(
                "mremap returned an unexpected target address",
                abi::ENOMEM,
            )));
        }
        if new_guest_start.is_some() {
            self.remove_range_metadata(target_guest, new_guest_len)?;
        }
        self.replace_moved_region(
            old_guest_start,
            old_guest_len,
            target_guest,
            new_guest_len,
            remapped_file_backed_len,
            region,
        );
        Ok(target_guest)
    }

    fn remap_copy(
        &mut self,
        old_guest_start: u64,
        new_guest_len: u64,
        flags: MremapFlags,
        new_guest_start: Option<u64>,
    ) -> Result<u64, MemoryOpError> {
        if new_guest_len == 0 {
            return Err(MemoryOpError::ZeroLength);
        }
        ensure_page_aligned(old_guest_start, self.page_size)?;
        let new_guest_len = align_up(new_guest_len, self.page_size)?;

        let region =
            self.find_region(old_guest_start)
                .cloned()
                .ok_or(MemoryOpError::UnmappedRange {
                    guest_start: old_guest_start,
                    guest_end: old_guest_start + new_guest_len,
                })?;
        if !region.shared || !matches!(region.backing, RegionBacking::Managed) {
            return Err(MemoryOpError::Host(host_error(
                "mremap copy source must be a managed shared mapping",
                abi::ENOMEM,
            )));
        }

        let source_end = old_guest_start
            .checked_add(new_guest_len)
            .ok_or(MemoryOpError::AddressOverflow)?;
        if source_end > region.guest_end() {
            return Err(MemoryOpError::UnmappedRange {
                guest_start: old_guest_start,
                guest_end: source_end,
            });
        }
        if !flags.contains(MremapFlags::MAY_MOVE) {
            return Err(MemoryOpError::Host(host_error(
                "mremap copy requires MAY_MOVE",
                abi::ENOMEM,
            )));
        }

        let (target_guest, reserved_target) = if let Some(target) = new_guest_start {
            if !flags.contains(MremapFlags::FIXED) {
                return Err(MemoryOpError::InvalidRemap(
                    "fixed target requires MREMAP_FIXED",
                ));
            }
            ensure_page_aligned(target, self.page_size)?;
            let target_end = target
                .checked_add(new_guest_len)
                .ok_or(MemoryOpError::AddressOverflow)?;
            if target < source_end && old_guest_start < target_end {
                return Err(MemoryOpError::InvalidRemap(
                    "fixed target must not overlap the copied source range",
                ));
            }
            self.ensure_fixed_replace_target_is_guest_owned(target, new_guest_len)?;
            (target, false)
        } else {
            let target = self.map_anonymous_with_sharing(
                None,
                new_guest_len,
                region.perms,
                region.shared,
                region.name.clone(),
            )?;
            (target, true)
        };

        let old_host =
            self.host_address_for_guest(old_guest_start)
                .ok_or(MemoryOpError::UnmappedRange {
                    guest_start: old_guest_start,
                    guest_end: source_end,
                })?;
        let target_host = self.guest_to_host_range(target_guest, new_guest_len)?;
        let remapped = match hostcalls::mremap(
            old_host as *mut core::ffi::c_void,
            0,
            usize::try_from(new_guest_len).map_err(|_| MemoryOpError::AddressOverflow)?,
            usize::from((flags | MremapFlags::FIXED | MremapFlags::MAY_MOVE).bits()),
            target_host as *mut core::ffi::c_void,
        ) {
            Ok(remapped) => remapped,
            Err(errno) => {
                if reserved_target {
                    let _ = self.unmap_range(target_guest, new_guest_len);
                }
                return Err(MemoryOpError::Host(host_error("mremap guest copy", errno)));
            }
        };
        if remapped as usize as u64 != target_host {
            if reserved_target {
                let _ = self.unmap_range(target_guest, new_guest_len);
            }
            return Err(MemoryOpError::Host(host_error(
                "mremap copy returned an unexpected target address",
                abi::ENOMEM,
            )));
        }
        self.remove_range_metadata(target_guest, new_guest_len)?;

        let source_offset = old_guest_start - region.guest_start;
        self.insert_indexed(
            target_guest,
            MemoryRegion {
                guest_start: target_guest,
                guest_len: new_guest_len,
                file_backed_len: region
                    .file_backed_len
                    .saturating_sub(source_offset)
                    .min(new_guest_len),
                file_offset: region
                    .file_offset
                    .saturating_add(region.file_backed_len.min(source_offset)),
                ..region
            },
        );
        self.finish_memory_transaction(MM_STAGE_REPLACE_MOVED);
        Ok(target_guest)
    }

    #[must_use]
    pub fn host_address_for_guest(&self, guest_addr: u64) -> Option<u64> {
        let region = self.find_region(guest_addr)?;
        match &region.backing {
            RegionBacking::Owned(bytes) => {
                let offset = usize::try_from(guest_addr - region.guest_start).ok()?;
                let host = bytes.as_ptr() as usize;
                u64::try_from(host.checked_add(offset)?).ok()
            }
            RegionBacking::HostExternal(base) => {
                let offset = usize::try_from(guest_addr - region.guest_start).ok()?;
                u64::try_from(base.get().checked_add(offset)?).ok()
            }
            RegionBacking::Managed => self.guest_to_host_addr(guest_addr),
        }
    }

    #[must_use]
    pub fn host_address_for_guest_range(&self, guest_addr: u64, guest_len: u64) -> Option<u64> {
        if guest_len == 0 {
            return self.host_address_for_guest(guest_addr);
        }

        let guest_end = guest_addr.checked_add(guest_len)?;
        let region = self.find_region(guest_addr)?;
        if guest_end > region.guest_end() {
            return None;
        }

        match &region.backing {
            RegionBacking::Managed => self.guest_to_host_range(guest_addr, guest_len).ok(),
            RegionBacking::Owned(_) | RegionBacking::HostExternal(_) => {
                self.host_address_for_guest(guest_addr)
            }
        }
    }

    pub fn ensure_mapped_range(
        &self,
        guest_addr: u64,
        guest_len: u64,
    ) -> Result<(), MemoryOpError> {
        let guest_end = guest_addr
            .checked_add(guest_len)
            .ok_or(MemoryOpError::AddressOverflow)?;
        self.ensure_range_mapped(guest_addr, guest_end)
    }

    pub fn read_memory(&self, guest_addr: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        let end = guest_addr
            .checked_add(dst.len() as u64)
            .ok_or(FrontendMemoryError::Fault)?;
        let mut cursor = guest_addr;
        let mut offset = 0_usize;

        while cursor < end {
            let Some(region) = self.find_region(cursor) else {
                return Err(FrontendMemoryError::Unmapped);
            };
            let chunk_end = region.guest_end().min(end);
            let chunk_len =
                usize::try_from(chunk_end - cursor).map_err(|_| FrontendMemoryError::Fault)?;
            region.read(self, cursor, &mut dst[offset..offset + chunk_len])?;
            cursor = chunk_end;
            offset += chunk_len;
        }

        Ok(())
    }

    pub fn write_memory(&self, guest_addr: u64, src: &[u8]) -> Result<(), MemoryOpError> {
        let end = guest_addr
            .checked_add(src.len() as u64)
            .ok_or(MemoryOpError::AddressOverflow)?;
        let mut cursor = guest_addr;
        let mut offset = 0_usize;

        while cursor < end {
            let Some(region) = self.find_region(cursor) else {
                return Err(MemoryOpError::UnmappedRange {
                    guest_start: guest_addr,
                    guest_end: end,
                });
            };
            let chunk_end = region.guest_end().min(end);
            let chunk_len =
                usize::try_from(chunk_end - cursor).map_err(|_| MemoryOpError::AddressOverflow)?;
            region.write(self, cursor, &src[offset..offset + chunk_len])?;
            cursor = chunk_end;
            offset += chunk_len;
        }

        Ok(())
    }

    pub fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        let Some(region) = self.find_region(guest_rip) else {
            return Err(FrontendMemoryError::Unmapped);
        };
        if !region.perms.contains(MappingPerms::EXEC) {
            return Err(FrontendMemoryError::NotExecutable);
        }
        let mut start = region.guest_start;
        let mut end = region.guest_end();

        while let Some((_, prev)) = self.regions.range(..start).next_back() {
            if !prev.perms.contains(MappingPerms::EXEC) || prev.guest_end() != start {
                break;
            }
            start = prev.guest_start;
        }

        while let Some((_, next)) = self.regions.range(end..).next() {
            if !next.perms.contains(MappingPerms::EXEC) || next.guest_start != end {
                break;
            }
            end = next.guest_end();
        }

        Ok(ExecutableRange { start, end })
    }

    pub(crate) fn code_image(&mut self, guest_rip: u64) -> Option<CodeImage> {
        let region_start = self.find_region(guest_rip)?.guest_start;
        if let Some(image) = self.code_images.get(&region_start) {
            return *image;
        }
        let image = self.compute_code_image(guest_rip);
        self.code_images.insert(region_start, image);
        image
    }

    fn compute_code_image(&self, guest_rip: u64) -> Option<CodeImage> {
        let region = self.find_region(guest_rip)?;
        if region.shared
            || !region.perms.contains(MappingPerms::EXEC)
            || region.perms.contains(MappingPerms::WRITE)
        {
            return None;
        }
        let file = region.file_identity?;
        let anchors = self
            .regions
            .values()
            .filter(|candidate| candidate.file_identity == Some(file) && candidate.file_offset == 0)
            .map(|candidate| candidate.guest_start)
            .collect::<Vec<_>>();
        let projected_base = region.guest_start.checked_sub(region.file_offset)?;
        let base = closest_code_anchor(&anchors, projected_base).unwrap_or(projected_base);
        let mut end = region.guest_end();
        for candidate in self.regions.values() {
            if candidate.file_identity != Some(file) {
                continue;
            }
            let Some(candidate_base) = candidate.guest_start.checked_sub(candidate.file_offset)
            else {
                continue;
            };
            if closest_code_anchor(&anchors, candidate_base).unwrap_or(candidate_base) != base {
                continue;
            }
            end = end.max(candidate.guest_end());
            let Some(name) = candidate.name.as_deref() else {
                continue;
            };
            let mut next_start = candidate.guest_end();
            while let Some(next) = self.regions.get(&next_start) {
                if next.file_identity.is_some()
                    || next.shared
                    || next
                        .name
                        .as_deref()
                        .and_then(|value| value.strip_suffix(":bss"))
                        != Some(name)
                {
                    break;
                }
                next_start = next.guest_end();
                end = end.max(next_start);
            }
        }
        if guest_rip < base || guest_rip >= end {
            return None;
        }

        let mut key = [0_u8; 40];
        for (index, value) in [
            file.dev,
            file.ino,
            file.size,
            file.modified_sec as u64,
            file.modified_nsec as u64,
        ]
        .into_iter()
        .enumerate()
        {
            key[index * 8..index * 8 + 8].copy_from_slice(&value.to_le_bytes());
        }
        let digest = Digest::hash(&key);
        CodeImage::new(CodeImageId::new(*digest.as_bytes()), base, end)
    }

    fn map_fixed_anonymous_range(
        &mut self,
        guest_start: u64,
        guest_len: u64,
        perms: MappingPerms,
        shared: bool,
        name: Option<String>,
    ) -> Result<(), MemoryOpError> {
        let _ = self.map_host_range_at_guest(
            guest_start,
            guest_len,
            perms,
            shared,
            FixedMapMode::NoReplace,
        )?;
        let region = MemoryRegion {
            guest_start,
            guest_len,
            file_backed_len: 0,
            file_offset: 0,
            fd: None,
            file_identity: None,
            shared,
            perms,
            name,
            backing: RegionBacking::Managed,
        };
        if let Err(err) = self.insert_region(region) {
            let _ = self.unmap_host_range(guest_start, guest_len);
            return Err(err.into());
        }
        Ok(())
    }

    fn map_host_range_at_guest(
        &self,
        guest_start: u64,
        guest_len: u64,
        perms: MappingPerms,
        shared: bool,
        mode: FixedMapMode,
    ) -> Result<*mut u8, MemoryOpError> {
        #[cfg(test)]
        self.acquire_test_address_space();
        let host_addr = self.guest_to_host_range(guest_start, guest_len)?;
        if matches!(mode, FixedMapMode::Replace) {
            self.ensure_fixed_replace_target_is_guest_owned(guest_start, guest_len)?;
        }
        let prot = mapping_prot(perms);
        let len = usize::try_from(guest_len).map_err(|_| MemoryOpError::AddressOverflow)?;
        let addr = host_addr as *mut core::ffi::c_void;
        let map_kind = if shared {
            abi::MAP_SHARED
        } else {
            abi::MAP_PRIVATE
        };
        let fixed = match mode {
            FixedMapMode::NoReplace => abi::MAP_FIXED_NOREPLACE,
            FixedMapMode::Replace => abi::MAP_FIXED,
        };
        let ptr = hostcalls::mmap(addr, len, prot, map_kind | abi::MAP_ANON | fixed, -1, 0)
            .map_err(|errno| MemoryOpError::Host(host_error("mmap fixed guest range", errno)))?;
        if ptr != addr {
            let _ = hostcalls::munmap(ptr, len);
            return Err(MemoryOpError::Host(host_error(
                "requested guest fixed mapping is already occupied in the host address space",
                abi::EEXIST,
            )));
        }

        Ok(ptr as *mut u8)
    }

    fn map_host_file_range_at_guest(
        &self,
        guest_start: u64,
        guest_len: u64,
        perms: MappingPerms,
        shared: bool,
        fd: i32,
        file_offset: i64,
        mode: FixedMapMode,
    ) -> Result<*mut u8, MemoryOpError> {
        #[cfg(test)]
        self.acquire_test_address_space();
        let host_addr = self.guest_to_host_range(guest_start, guest_len)?;
        if matches!(mode, FixedMapMode::Replace) {
            self.ensure_fixed_replace_target_is_guest_owned(guest_start, guest_len)?;
        }
        let len = usize::try_from(guest_len).map_err(|_| MemoryOpError::AddressOverflow)?;
        let addr = host_addr as *mut core::ffi::c_void;
        let map_kind = if shared {
            abi::MAP_SHARED
        } else {
            abi::MAP_PRIVATE
        };
        let fixed = match mode {
            FixedMapMode::NoReplace => abi::MAP_FIXED_NOREPLACE,
            FixedMapMode::Replace => abi::MAP_FIXED,
        };
        let ptr = hostcalls::mmap(
            addr,
            len,
            mapping_prot(perms),
            map_kind | fixed,
            fd,
            file_offset,
        )
        .map_err(|errno| MemoryOpError::Host(host_error("mmap fixed guest file range", errno)))?;
        if ptr != addr {
            let _ = hostcalls::munmap(ptr, len);
            return Err(MemoryOpError::Host(host_error(
                "requested guest fixed file mapping is already occupied in the host address space",
                abi::EEXIST,
            )));
        }

        Ok(ptr as *mut u8)
    }

    #[cfg(test)]
    fn acquire_test_address_space(&self) {
        if self.test_address_space_lease.load(Ordering::Relaxed) {
            return;
        }
        while TEST_ADDRESS_SPACE_IN_USE
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::thread::yield_now();
        }
        self.test_address_space_lease.store(true, Ordering::Relaxed);
    }

    fn protect_host_range(
        &self,
        guest_start: u64,
        guest_len: u64,
        perms: MappingPerms,
    ) -> Result<(), MemoryOpError> {
        let host_addr = self.guest_to_host_range(guest_start, guest_len)?;
        let len = usize::try_from(guest_len).map_err(|_| MemoryOpError::AddressOverflow)?;
        hostcalls::mprotect(
            host_addr as *mut core::ffi::c_void,
            len,
            mapping_prot(perms),
        )
        .map_err(|errno| MemoryOpError::Host(host_error("mprotect guest range", errno)))
    }

    fn unmap_host_range(&self, guest_start: u64, guest_len: u64) -> Result<(), MemoryOpError> {
        let host_addr = self.guest_to_host_range(guest_start, guest_len)?;
        let len = usize::try_from(guest_len).map_err(|_| MemoryOpError::AddressOverflow)?;
        hostcalls::munmap(host_addr as *mut core::ffi::c_void, len)
            .map_err(|errno| MemoryOpError::Host(host_error("munmap guest range", errno)))
    }

    fn ensure_fixed_replace_target_is_guest_owned(
        &self,
        guest_start: u64,
        guest_len: u64,
    ) -> Result<(), MemoryOpError> {
        let host_start = self.guest_to_host_range(guest_start, guest_len)?;
        let host_end = host_start
            .checked_add(guest_len)
            .ok_or(MemoryOpError::AddressOverflow)?;
        if self.managed_guest_regions_cover_host_range(host_start, host_end) {
            return Ok(());
        }
        let host_maps = read_proc_self_maps().map_err(|errno| {
            MemoryOpError::Host(host_error(
                "read host maps before fixed guest replace",
                errno,
            ))
        })?;
        if self.host_range_has_unowned_mapping(host_start, host_end, &host_maps) {
            return Err(MemoryOpError::Host(host_error(
                "fixed guest mapping overlaps host-owned mapping",
                abi::EEXIST,
            )));
        }
        Ok(())
    }

    fn host_range_has_unowned_mapping(
        &self,
        host_start: u64,
        host_end: u64,
        host_maps: &[HostMapRegion],
    ) -> bool {
        host_maps.iter().any(|map| {
            let overlap_start = map.start.max(host_start);
            let overlap_end = map.end.min(host_end);
            overlap_start < overlap_end
                && !self.managed_guest_regions_cover_host_range(overlap_start, overlap_end)
        })
    }

    fn managed_guest_regions_cover_host_range(&self, host_start: u64, host_end: u64) -> bool {
        let mut cursor = host_start;
        while cursor < host_end {
            let Some(region) = self.find_region(cursor) else {
                return false;
            };
            if !matches!(region.backing, RegionBacking::Managed) {
                return false;
            }
            let Some(region_end) = region.guest_start.checked_add(region.guest_len) else {
                return false;
            };
            if cursor < region.guest_start || cursor >= region_end {
                return false;
            }
            cursor = region_end.min(host_end);
        }
        true
    }

    fn unmap_range(&mut self, guest_start: u64, guest_len: u64) -> Result<(), MemoryOpError> {
        if guest_len == 0 {
            return Err(MemoryOpError::ZeroLength);
        }
        ensure_page_aligned(guest_start, self.page_size)?;
        let guest_len = align_up(guest_len, self.page_size)?;
        self.unmap_overlaps(guest_start, guest_len)
    }

    fn guest_to_host_addr(&self, guest_addr: u64) -> Option<u64> {
        (guest_addr < guest_space_limit(self.guest_mode)).then_some(guest_addr)
    }

    fn guest_to_host_range(&self, guest_start: u64, guest_len: u64) -> Result<u64, MemoryOpError> {
        let guest_end = guest_start
            .checked_add(guest_len)
            .ok_or(MemoryOpError::AddressOverflow)?;
        if guest_end > guest_space_limit(self.guest_mode) {
            return Err(MemoryOpError::AddressNotRepresentable {
                guest_start,
                guest_end,
            });
        }
        Ok(guest_start)
    }

    fn ensure_range_mapped(&self, guest_start: u64, guest_end: u64) -> Result<(), MemoryOpError> {
        let mut cursor = guest_start;
        while cursor < guest_end {
            let Some(region) = self.find_region(cursor) else {
                return Err(MemoryOpError::UnmappedRange {
                    guest_start,
                    guest_end,
                });
            };
            cursor = region.guest_end().min(guest_end);
        }
        Ok(())
    }

    fn overlapping_regions(&self, guest_start: u64, guest_end: u64) -> Vec<MemoryRegion> {
        let mut overlaps = Vec::new();
        if let Some((_, prev)) = self.regions.range(..=guest_start).next_back() {
            if prev.guest_start < guest_start && prev.guest_end() > guest_start {
                overlaps.push(prev.clone());
            }
        }
        for (_, region) in self.regions.range(guest_start..guest_end) {
            if region.guest_start < guest_end {
                overlaps.push(region.clone());
            }
        }
        overlaps
    }

    fn find_region(&self, guest_addr: u64) -> Option<&MemoryRegion> {
        let (_, region) = self.regions.range(..=guest_addr).next_back()?;
        region.contains(guest_addr).then_some(region)
    }

    fn find_free_guest_range(&self, guest_len: u64) -> Result<u64, MemoryOpError> {
        if self.guest_mode == GuestMode::X86 {
            return match self.find_free_guest_range_top_down_fast(guest_len) {
                Err(err) if host_space_collision(&err) => {
                    self.find_free_guest_range_top_down(guest_len)
                }
                result => result,
            };
        }

        let floor = self.mmap_search_floor()?;
        let start = self.mmap_cursor.max(floor);
        match self.find_free_guest_range_from(start, guest_len) {
            Ok(addr) => Ok(addr),
            Err(err) if guest_space_is_exhausted(&err) && start > floor => {
                self.find_free_guest_range_in(floor, guest_len, start)
            }
            Err(err) => Err(err),
        }
    }

    fn find_free_guest_range_top_down_fast(&self, guest_len: u64) -> Result<u64, MemoryOpError> {
        let guest_len = align_up(guest_len, self.page_size)?;
        let high_floor = self.mmap_search_floor()?;
        let ceiling = automatic_mmap_ceiling(self.guest_mode);

        match self.find_free_guest_range_top_down_in_fast(guest_len, high_floor, ceiling) {
            Ok(addr) => Ok(addr),
            Err(err) if guest_space_is_exhausted(&err) => {
                let Some(brk) = self.brk else {
                    return Err(err);
                };
                let low_floor = default_mmap_base(self.guest_mode, self.page_size);
                let low_ceiling = brk.start.min(high_floor).min(ceiling);
                if low_ceiling <= low_floor || low_ceiling - low_floor < guest_len {
                    return Err(err);
                }
                self.find_free_guest_range_top_down_in_fast(guest_len, low_floor, low_ceiling)
            }
            Err(err) => Err(err),
        }
    }

    fn find_free_guest_range_top_down(&self, guest_len: u64) -> Result<u64, MemoryOpError> {
        let guest_len = align_up(guest_len, self.page_size)?;
        let host_maps = read_proc_self_maps().map_err(|errno| {
            MemoryOpError::Host(host_error("read host maps for mmap search", errno))
        })?;
        let high_floor = self.mmap_search_floor()?;
        let ceiling = automatic_mmap_ceiling(self.guest_mode);

        match self.find_free_guest_range_top_down_in(guest_len, high_floor, ceiling, &host_maps) {
            Ok(addr) => Ok(addr),
            Err(err) if guest_space_is_exhausted(&err) => {
                let Some(brk) = self.brk else {
                    return Err(err);
                };
                let low_floor = default_mmap_base(self.guest_mode, self.page_size);
                let low_ceiling = brk.start.min(high_floor).min(ceiling);
                if low_ceiling <= low_floor || low_ceiling - low_floor < guest_len {
                    return Err(err);
                }
                self.find_free_guest_range_top_down_in(
                    guest_len,
                    low_floor,
                    low_ceiling,
                    &host_maps,
                )
            }
            Err(err) => Err(err),
        }
    }

    fn find_free_guest_range_top_down_in_fast(
        &self,
        guest_len: u64,
        floor: u64,
        ceiling: u64,
    ) -> Result<u64, MemoryOpError> {
        let mut high = align_down(ceiling, self.page_size)?;

        loop {
            if high < floor || high - floor < guest_len {
                return Err(MemoryOpError::Host(host_error(
                    "guest address space is exhausted",
                    abi::ENOMEM,
                )));
            }

            let candidate = align_down(high - guest_len, self.page_size)?;
            if candidate < floor {
                return Err(MemoryOpError::Host(host_error(
                    "guest address space is exhausted",
                    abi::ENOMEM,
                )));
            }
            let candidate_end = candidate
                .checked_add(guest_len)
                .ok_or(MemoryOpError::AddressOverflow)?;

            if let Some((_, region)) = self.regions.range(..candidate_end).next_back() {
                if region.guest_end() > candidate {
                    high = region.guest_start;
                    continue;
                }
            }

            if self.host_range_is_free(candidate, guest_len)? {
                return Ok(candidate);
            }
            return Err(MemoryOpError::Host(host_error(
                "guest address space overlaps host mapping",
                abi::EEXIST,
            )));
        }
    }

    fn find_free_guest_range_top_down_in(
        &self,
        guest_len: u64,
        floor: u64,
        ceiling: u64,
        host_maps: &[HostMapRegion],
    ) -> Result<u64, MemoryOpError> {
        let mut high = align_down(ceiling, self.page_size)?;

        loop {
            if high < floor || high - floor < guest_len {
                return Err(MemoryOpError::Host(host_error(
                    "guest address space is exhausted",
                    abi::ENOMEM,
                )));
            }

            let candidate = align_down(high - guest_len, self.page_size)?;
            if candidate < floor {
                return Err(MemoryOpError::Host(host_error(
                    "guest address space is exhausted",
                    abi::ENOMEM,
                )));
            }
            let candidate_end = candidate
                .checked_add(guest_len)
                .ok_or(MemoryOpError::AddressOverflow)?;

            if let Some((_, region)) = self.regions.range(..candidate_end).next_back() {
                if region.guest_end() > candidate {
                    high = region.guest_start;
                    continue;
                }
            }

            if let Some(blocker_start) =
                self.host_blocker_start(candidate, candidate_end, &host_maps)
            {
                high = blocker_start;
                continue;
            }

            if self.host_range_is_free(candidate, guest_len)? {
                return Ok(candidate);
            }
            high = candidate;
        }
    }

    fn host_blocker_start(
        &self,
        guest_start: u64,
        guest_end: u64,
        host_maps: &[HostMapRegion],
    ) -> Option<u64> {
        host_maps
            .iter()
            .rev()
            .find(|map| {
                let overlap_start = map.start.max(guest_start);
                let overlap_end = map.end.min(guest_end);
                overlap_start < overlap_end
                    && !self.managed_guest_regions_cover_host_range(overlap_start, overlap_end)
            })
            .map(|map| map.start)
    }

    fn mmap_search_floor(&self) -> Result<u64, MemoryOpError> {
        let mut start = default_mmap_base(self.guest_mode, self.page_size);
        if let Some(brk) = self.brk {
            start = start.max(align_up(
                brk.mapped_end
                    .saturating_add(brk_mmap_guard_size(self.guest_mode)),
                self.page_size,
            )?);
        }
        Ok(start)
    }

    pub fn find_free_guest_range_below(
        &self,
        upper_bound: u64,
        guest_len: u64,
    ) -> Result<u64, MemoryOpError> {
        let guest_len = align_up(guest_len, self.page_size)?;
        let start = align_up(
            default_mmap32_base(self.guest_mode, self.page_size),
            self.page_size,
        )?;
        self.find_free_guest_range_in(start, guest_len, upper_bound)
    }

    fn find_free_guest_range_from(
        &self,
        search_start: u64,
        guest_len: u64,
    ) -> Result<u64, MemoryOpError> {
        self.find_free_guest_range_in(search_start, guest_len, guest_space_limit(self.guest_mode))
    }

    fn find_free_guest_range_in(
        &self,
        search_start: u64,
        guest_len: u64,
        limit: u64,
    ) -> Result<u64, MemoryOpError> {
        if self.guest_mode == GuestMode::X86_64
            && guest_len >= THP_PMD_BYTES
            && self.page_size < THP_PMD_BYTES
            && THP_PMD_BYTES.is_multiple_of(self.page_size)
        {
            if let Ok(addr) = self.find_free_guest_range_aligned(
                search_start,
                guest_len,
                limit,
                THP_PMD_BYTES,
            ) {
                return Ok(addr);
            }
        }
        self.find_free_guest_range_aligned(search_start, guest_len, limit, self.page_size)
    }

    fn range_is_private_rw_anonymous(&self, start: u64, end: u64) -> bool {
        let mut cursor = start;
        if let Some((_, region)) = self.regions.range(..=cursor).next_back() {
            if region.guest_end() > cursor {
                if region.shared
                    || region.fd.is_some()
                    || !matches!(region.backing, RegionBacking::Managed)
                    || region.perms != (MappingPerms::READ | MappingPerms::WRITE)
                {
                    return false;
                }
                cursor = region.guest_end();
            }
        }
        while cursor < end {
            let Some((_, region)) = self.regions.range(cursor..).next() else {
                return false;
            };
            if region.guest_start != cursor
                || region.shared
                || region.fd.is_some()
                || !matches!(region.backing, RegionBacking::Managed)
                || region.perms != (MappingPerms::READ | MappingPerms::WRITE)
            {
                return false;
            }
            cursor = region.guest_end();
        }
        true
    }

    fn advise_hugepage_interior(
        &self,
        guest_start: u64,
        guest_len: u64,
        perms: MappingPerms,
        shared: bool,
    ) {
        if shared
            || self.guest_mode != GuestMode::X86_64
            || guest_len < THP_PMD_BYTES
            || self.page_size >= THP_PMD_BYTES
            || !THP_PMD_BYTES.is_multiple_of(self.page_size)
            || perms != (MappingPerms::READ | MappingPerms::WRITE)
        {
            return;
        }
        let Ok(aligned_start) = align_up(guest_start, THP_PMD_BYTES) else {
            return;
        };
        let aligned_end = guest_start.saturating_add(guest_len) & !(THP_PMD_BYTES - 1);
        if aligned_end <= aligned_start {
            return;
        }
        let len = aligned_end - aligned_start;
        let Ok(host_addr) = self.guest_to_host_range(aligned_start, len) else {
            return;
        };
        let Ok(host_len) = usize::try_from(len) else {
            return;
        };
        let _ = hostcalls::madvise(
            host_addr as *mut core::ffi::c_void,
            host_len,
            abi::MADV_HUGEPAGE,
        );
    }

    fn promote_brk_hugepages(&self, brk_start: u64, prev_mapped_end: u64, new_mapped_end: u64) {
        if self.guest_mode != GuestMode::X86_64
            || self.page_size >= THP_PMD_BYTES
            || !THP_PMD_BYTES.is_multiple_of(self.page_size)
        {
            return;
        }
        let Ok(min_pmd) = align_up(brk_start, THP_PMD_BYTES) else {
            return;
        };
        let new_pmd_end = new_mapped_end & !(THP_PMD_BYTES - 1);
        if new_pmd_end <= min_pmd {
            return;
        }
        let prev_pmd_end = (prev_mapped_end & !(THP_PMD_BYTES - 1)).max(min_pmd);
        if new_pmd_end <= prev_pmd_end {
            return;
        }
        if !self.range_is_private_rw_anonymous(prev_pmd_end, new_pmd_end) {
            return;
        }
        let len = new_pmd_end - prev_pmd_end;
        let Ok(host_addr) = self.guest_to_host_range(prev_pmd_end, len) else {
            return;
        };
        let Ok(host_len) = usize::try_from(len) else {
            return;
        };
        let _ = hostcalls::madvise(
            host_addr as *mut core::ffi::c_void,
            host_len,
            abi::MADV_HUGEPAGE,
        );
        if prev_mapped_end > prev_pmd_end {
            let _ = hostcalls::madvise(
                host_addr as *mut core::ffi::c_void,
                THP_PMD_BYTES as usize,
                abi::MADV_COLLAPSE,
            );
        }
    }

    fn find_free_guest_range_aligned(
        &self,
        search_start: u64,
        guest_len: u64,
        limit: u64,
        align: u64,
    ) -> Result<u64, MemoryOpError> {
        let mut candidate = align_up(search_start, align)?;

        loop {
            let candidate_end = candidate
                .checked_add(guest_len)
                .ok_or(MemoryOpError::AddressOverflow)?;
            if candidate_end > limit {
                return Err(MemoryOpError::Host(host_error(
                    "guest address space is exhausted",
                    abi::ENOMEM,
                )));
            }

            if let Some((_, prev)) = self.regions.range(..=candidate).next_back() {
                if prev.guest_end() > candidate {
                    candidate = align_up(prev.guest_end(), align)?;
                    continue;
                }
            }

            if let Some((_, next)) = self.regions.range(candidate..).next() {
                if next.guest_start < candidate_end {
                    candidate = align_up(next.guest_end(), align)?;
                    continue;
                }
            }

            if self.host_range_is_free(candidate, guest_len)? {
                return Ok(candidate);
            }
            candidate = align_up(candidate_end, align)?;
        }
    }

    fn host_range_is_free(&self, guest_start: u64, guest_len: u64) -> Result<bool, MemoryOpError> {
        match self.map_host_range_at_guest(
            guest_start,
            guest_len,
            MappingPerms::empty(),
            false,
            FixedMapMode::NoReplace,
        ) {
            Ok(_) => {
                self.unmap_host_range(guest_start, guest_len)?;
                Ok(true)
            }
            Err(MemoryOpError::Host(err))
                if err.errno == abi::EEXIST || err.errno == abi::EADDRINUSE =>
            {
                Ok(false)
            }
            Err(other) => Err(other),
        }
    }

    fn try_dynamic_load_base(
        &self,
        load_bias: u64,
        image_start_offset: u64,
        image_span_len: u64,
    ) -> Result<bool, MemoryOpError> {
        let guest_start = load_bias
            .checked_add(image_start_offset)
            .ok_or(MemoryOpError::AddressOverflow)?;
        let guest_end = guest_start
            .checked_add(image_span_len)
            .ok_or(MemoryOpError::AddressOverflow)?;

        if guest_end > guest_space_limit(self.guest_mode) {
            return Ok(false);
        }

        if let Some((_, prev)) = self.regions.range(..=guest_start).next_back() {
            if prev.guest_end() > guest_start {
                return Ok(false);
            }
        }

        if let Some((_, next)) = self.regions.range(guest_start..guest_end).next() {
            if next.guest_start < guest_end {
                return Ok(false);
            }
        }

        match self.map_host_range_at_guest(
            guest_start,
            image_span_len,
            MappingPerms::empty(),
            false,
            FixedMapMode::NoReplace,
        ) {
            Ok(_) => {
                self.unmap_host_range(guest_start, image_span_len)?;
                Ok(true)
            }
            Err(MemoryOpError::Host(err))
                if err.errno == abi::EEXIST || err.errno == abi::EADDRINUSE =>
            {
                Ok(false)
            }
            Err(other) => Err(other),
        }
    }

    fn advance_alloc_cursor(&mut self, guest_end: u64) -> Result<(), MemoryOpError> {
        self.mmap_cursor = self.mmap_cursor.max(align_up(guest_end, self.page_size)?);
        Ok(())
    }

    fn replace_moved_region(
        &mut self,
        old_guest_start: u64,
        old_guest_len: u64,
        target_guest: u64,
        new_guest_len: u64,
        remapped_file_backed_len: u64,
        source_region: MemoryRegion,
    ) {
        let old_guest_end = old_guest_start + old_guest_len;
        self.remove_indexed(source_region.guest_start);

        if source_region.guest_start < old_guest_start {
            self.insert_indexed(
                source_region.guest_start,
                MemoryRegion {
                    guest_len: old_guest_start - source_region.guest_start,
                    file_backed_len: source_region
                        .file_backed_len
                        .min(old_guest_start - source_region.guest_start),
                    ..source_region.clone()
                },
            );
        }

        if old_guest_end < source_region.guest_end() {
            let removed_prefix = old_guest_end - source_region.guest_start;
            let removed_file_prefix = source_region.file_backed_len.min(removed_prefix);
            self.insert_indexed(
                old_guest_end,
                MemoryRegion {
                    guest_start: old_guest_end,
                    guest_len: source_region.guest_end() - old_guest_end,
                    file_backed_len: source_region
                        .file_backed_len
                        .saturating_sub(removed_file_prefix),
                    file_offset: source_region
                        .file_offset
                        .saturating_add(removed_file_prefix),
                    ..source_region.clone()
                },
            );
        }

        let moved_file_prefix = source_region
            .file_backed_len
            .min(old_guest_start - source_region.guest_start);
        self.insert_indexed(
            target_guest,
            MemoryRegion {
                guest_start: target_guest,
                guest_len: new_guest_len,
                file_backed_len: remapped_file_backed_len,
                file_offset: source_region.file_offset.saturating_add(moved_file_prefix),
                ..source_region
            },
        );
        self.finish_memory_transaction(MM_STAGE_REPLACE_MOVED);
    }

    fn insert_region(&mut self, region: MemoryRegion) -> Result<(), MemoryMapError> {
        let guest_start = region.guest_start;
        let guest_end = region.guest_end();

        if let Some((_, prev)) = self.regions.range(..=guest_start).next_back() {
            if prev.guest_end() > guest_start {
                return Err(MemoryMapError {
                    guest_start,
                    guest_end,
                    conflict_start: prev.guest_start,
                    conflict_end: prev.guest_end(),
                });
            }
        }

        if let Some((_, next)) = self.regions.range(guest_start..).next() {
            if next.guest_start < guest_end {
                return Err(MemoryMapError {
                    guest_start,
                    guest_end,
                    conflict_start: next.guest_start,
                    conflict_end: next.guest_end(),
                });
            }
        }

        self.insert_indexed(guest_start, region);
        self.finish_memory_transaction(MM_STAGE_INSERT_REGION);
        Ok(())
    }

    fn remove_range_metadata(
        &mut self,
        guest_start: u64,
        guest_len: u64,
    ) -> Result<(), MemoryOpError> {
        if guest_len == 0 {
            return Err(MemoryOpError::ZeroLength);
        }
        ensure_page_aligned(guest_start, self.page_size)?;
        let guest_len = align_up(guest_len, self.page_size)?;
        let guest_end = guest_start
            .checked_add(guest_len)
            .ok_or(MemoryOpError::AddressOverflow)?;

        let overlaps = self.overlapping_regions(guest_start, guest_end);
        for region in overlaps {
            self.remove_indexed(region.guest_start);

            if region.guest_start < guest_start {
                self.insert_indexed(
                    region.guest_start,
                    MemoryRegion {
                        guest_len: guest_start - region.guest_start,
                        ..region.clone()
                    },
                );
            }

            let overlap_end = region.guest_end().min(guest_end);
            if overlap_end < region.guest_end() {
                let removed_prefix = overlap_end - region.guest_start;
                let removed_file_prefix = region.file_backed_len.min(removed_prefix);
                self.insert_indexed(
                    overlap_end,
                    MemoryRegion {
                        guest_start: overlap_end,
                        guest_len: region.guest_end() - overlap_end,
                        file_backed_len: region.file_backed_len.saturating_sub(removed_file_prefix),
                        file_offset: region.file_offset.saturating_add(removed_file_prefix),
                        ..region
                    },
                );
            }
        }

        self.validate_regions();
        Ok(())
    }
}

fn read_proc_self_maps() -> Result<Vec<HostMapRegion>, i32> {
    let path = CString::new("/proc/self/maps").map_err(|_| abi::EINVAL)?;
    let fd = hostcalls::open(&path, abi::O_RDONLY | abi::O_CLOEXEC, 0)?;
    let mut data = Vec::new();
    let mut buf = [0_u8; 4096];
    let read_result = loop {
        match hostcalls::read(fd, &mut buf) {
            Ok(0) => break Ok(()),
            Ok(count) => {
                data.extend_from_slice(&buf[..count]);
                if data.len() > PROC_SELF_MAPS_MAX_BYTES {
                    break Err(abi::EOVERFLOW);
                }
            }
            Err(errno) if errno == abi::EINTR => {}
            Err(errno) => break Err(errno),
        }
    };
    let _ = hostcalls::close(fd);
    read_result?;

    let mut maps = Vec::new();
    for line in data.split(|&byte| byte == b'\n') {
        if let Some(region) = parse_host_maps_line(line) {
            maps.push(region);
        }
    }
    (!maps.is_empty()).then_some(maps).ok_or(abi::ENOENT)
}

fn parse_host_maps_line(line: &[u8]) -> Option<HostMapRegion> {
    let dash = line.iter().position(|&byte| byte == b'-')?;
    let start = parse_hex_bytes(&line[..dash])?;
    let mut cursor = dash + 1;
    let end_start = cursor;
    while cursor < line.len() && line[cursor].is_ascii_hexdigit() {
        cursor += 1;
    }
    let end = parse_hex_bytes(&line[end_start..cursor])?;
    cursor = skip_spaces(line, cursor);
    let perms = line.get(cursor..cursor + 4)?;
    Some(HostMapRegion {
        start,
        end,
        perms: HostMapPerms {
            read: perms[0] == b'r',
            write: perms[1] == b'w',
            exec: perms[2] == b'x',
        },
    })
}

fn host_maps_cover_region(
    maps: &[HostMapRegion],
    host_start: u64,
    host_end: u64,
    guest_perms: MappingPerms,
) -> bool {
    let mut cursor = host_start;
    for map in maps {
        if map.end <= cursor {
            continue;
        }
        if map.start > cursor {
            return false;
        }
        if !host_perms_match_guest(map.perms, guest_perms) {
            return false;
        }
        cursor = cursor.max(map.end.min(host_end));
        if cursor >= host_end {
            return true;
        }
    }
    false
}

fn host_perms_match_guest(host: HostMapPerms, guest: MappingPerms) -> bool {
    if guest.contains(MappingPerms::READ) && !host.read {
        return false;
    }
    if guest.contains(MappingPerms::EXEC) && !host.exec {
        return false;
    }
    if !guest.contains(MappingPerms::WRITE) && host.write {
        return false;
    }
    if !guest.contains(MappingPerms::EXEC) && host.exec {
        return false;
    }
    true
}

fn parse_hex_bytes(bytes: &[u8]) -> Option<u64> {
    if bytes.is_empty() {
        return None;
    }
    let mut value = 0_u64;
    for &byte in bytes {
        let digit = match byte {
            b'0'..=b'9' => u64::from(byte - b'0'),
            b'a'..=b'f' => u64::from(byte - b'a' + 10),
            b'A'..=b'F' => u64::from(byte - b'A' + 10),
            _ => return None,
        };
        value = value.checked_mul(16)?.checked_add(digit)?;
    }
    Some(value)
}

fn skip_spaces(line: &[u8], mut cursor: usize) -> usize {
    while cursor < line.len() && line[cursor] == b' ' {
        cursor += 1;
    }
    cursor
}

impl MemoryRegion {
    fn guest_end(&self) -> u64 {
        self.guest_start + self.guest_len
    }

    fn contains(&self, guest_addr: u64) -> bool {
        guest_addr >= self.guest_start && guest_addr < self.guest_end()
    }

    fn contains_range(&self, guest_addr: u64, len: usize) -> bool {
        let Ok(len_u64) = u64::try_from(len) else {
            return false;
        };
        let Some(end) = guest_addr.checked_add(len_u64) else {
            return false;
        };
        guest_addr >= self.guest_start && end <= self.guest_end()
    }

    fn info(&self) -> MemoryRegionInfo {
        MemoryRegionInfo {
            guest_start: self.guest_start,
            guest_end: self.guest_end(),
            guest_len: self.guest_len,
            file_backed_len: self.file_backed_len,
            file_offset: self.file_offset,
            fd: self.fd,
            file_identity: self.file_identity,
            shared: self.shared,
            perms: self.perms,
            name: self.name.clone(),
        }
    }

    fn read(
        &self,
        map: &GuestMemoryMap,
        guest_addr: u64,
        dst: &mut [u8],
    ) -> Result<(), FrontendMemoryError> {
        if !self.contains_range(guest_addr, dst.len()) {
            return Err(FrontendMemoryError::Fault);
        }

        match &self.backing {
            RegionBacking::Owned(bytes) => {
                let offset = usize::try_from(guest_addr - self.guest_start)
                    .map_err(|_| FrontendMemoryError::Fault)?;
                let available = bytes.len().saturating_sub(offset).min(dst.len());
                if available != 0 {
                    dst[..available].copy_from_slice(&bytes[offset..offset + available]);
                }
                if available < dst.len() {
                    dst[available..].fill(0);
                }
            }
            RegionBacking::HostExternal(base) => {
                let offset = usize::try_from(guest_addr - self.guest_start)
                    .map_err(|_| FrontendMemoryError::Fault)?;
                unsafe {
                    // SAFETY: the caller registered this external host mapping for the full
                    // lifetime of the region and we already range-checked the access.
                    ptr::copy_nonoverlapping(
                        base.get().wrapping_add(offset) as *const u8,
                        dst.as_mut_ptr(),
                        dst.len(),
                    );
                }
            }
            RegionBacking::Managed => {
                let host = map
                    .guest_to_host_addr(guest_addr)
                    .ok_or(FrontendMemoryError::Fault)?;
                unsafe {
                    // SAFETY: the process owns the host mapping and the range was checked
                    // against the tracked VMA before copying.
                    ptr::copy_nonoverlapping(host as *const u8, dst.as_mut_ptr(), dst.len());
                }
            }
        }

        Ok(())
    }

    fn write(
        &self,
        map: &GuestMemoryMap,
        guest_addr: u64,
        src: &[u8],
    ) -> Result<(), MemoryOpError> {
        if !self.contains_range(guest_addr, src.len()) {
            return Err(MemoryOpError::UnmappedRange {
                guest_start: guest_addr,
                guest_end: guest_addr + src.len() as u64,
            });
        }

        match &self.backing {
            RegionBacking::Owned(_) => Err(MemoryOpError::Unsupported(
                "cannot write through metadata-only owned regions",
            )),
            RegionBacking::HostExternal(base) => {
                let offset = usize::try_from(guest_addr - self.guest_start)
                    .map_err(|_| MemoryOpError::AddressOverflow)?;
                unsafe {
                    // SAFETY: the caller registered this external mapping as writable host
                    // memory for the entire guest range.
                    ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        base.get().wrapping_add(offset) as *mut u8,
                        src.len(),
                    );
                }
                Ok(())
            }
            RegionBacking::Managed => {
                let host = map.guest_to_host_addr(guest_addr).ok_or(
                    MemoryOpError::AddressNotRepresentable {
                        guest_start: guest_addr,
                        guest_end: guest_addr + src.len() as u64,
                    },
                )?;
                unsafe {
                    // SAFETY: the process owns the translated mapping and the range was
                    // checked against the tracked VMA before copying.
                    ptr::copy_nonoverlapping(src.as_ptr(), host as *mut u8, src.len());
                }
                Ok(())
            }
        }
    }
}

fn default_mmap_base(guest_mode: GuestMode, page_size: u64) -> u64 {
    let base = match guest_mode {
        GuestMode::X86 => 0x4000_0000,
        GuestMode::X86_64 => 0x0000_7000_0000_0000,
    };
    align_up(base, page_size).unwrap_or(base)
}

fn brk_mmap_guard_size(guest_mode: GuestMode) -> u64 {
    match guest_mode {
        GuestMode::X86 => 0x0100_0000,
        GuestMode::X86_64 => 0x1000_0000,
    }
}

fn default_mmap32_base(guest_mode: GuestMode, page_size: u64) -> u64 {
    let base = match guest_mode {
        GuestMode::X86 => 0x4000_0000,
        GuestMode::X86_64 => 0x0000_0000_4000_0000,
    };
    align_up(base, page_size).unwrap_or(base)
}

fn automatic_mmap_ceiling(guest_mode: GuestMode) -> u64 {
    match guest_mode {
        GuestMode::X86 => 0xff00_0000,
        GuestMode::X86_64 => guest_space_limit(guest_mode),
    }
}

pub(crate) fn guest_space_limit(guest_mode: GuestMode) -> u64 {
    match guest_mode {
        GuestMode::X86 => 1_u64 << 32,
        GuestMode::X86_64 => 1_u64 << 47,
    }
}

fn mapping_prot(perms: MappingPerms) -> i32 {
    let mut prot = abi::PROT_NONE;
    // x86 page tables cannot express execute-only user mappings. Keep the
    // AArch64 backing readable both for guest loads and translator code fetches.
    if perms.intersects(MappingPerms::READ | MappingPerms::EXEC) {
        prot |= abi::PROT_READ;
    }
    if perms.contains(MappingPerms::WRITE) {
        prot |= abi::PROT_WRITE;
    }
    if perms.contains(MappingPerms::EXEC) {
        prot |= abi::PROT_EXEC;
    }
    prot
}

fn ensure_page_aligned(value: u64, page_size: u64) -> Result<(), MemoryOpError> {
    if value & (page_size - 1) != 0 {
        return Err(MemoryOpError::Host(host_error(
            "guest address is not page aligned",
            abi::EINVAL,
        )));
    }
    Ok(())
}

fn align_up(value: u64, align: u64) -> Result<u64, MemoryOpError> {
    if align == 0 {
        return Err(MemoryOpError::AddressOverflow);
    }
    let addend = align - 1;
    let rounded = value
        .checked_add(addend)
        .ok_or(MemoryOpError::AddressOverflow)?;
    Ok(rounded & !addend)
}

fn align_down(value: u64, align: u64) -> Result<u64, MemoryOpError> {
    if align == 0 {
        return Err(MemoryOpError::AddressOverflow);
    }
    Ok(value & !(align - 1))
}

fn host_page_size() -> u64 {
    hostcalls::page_size()
}

fn memory_perms(perms: MappingPerms) -> MemoryPerms {
    let mut out = MemoryPerms::empty();
    if perms.contains(MappingPerms::READ) {
        out |= MemoryPerms::READ;
    }
    if perms.contains(MappingPerms::WRITE) {
        out |= MemoryPerms::WRITE;
    }
    if perms.contains(MappingPerms::EXEC) {
        out |= MemoryPerms::EXEC;
    }
    out
}

fn host_error(context: &'static str, errno: i32) -> HostError {
    HostError { errno, context }
}

fn guest_space_is_exhausted(err: &MemoryOpError) -> bool {
    matches!(
        err,
        MemoryOpError::Host(host)
            if host.errno == abi::ENOMEM && host.context == "guest address space is exhausted"
    )
}

fn host_space_collision(err: &MemoryOpError) -> bool {
    matches!(
        err,
        MemoryOpError::Host(host)
            if (host.errno == abi::EEXIST || host.errno == abi::EADDRINUSE)
                && host.context == "guest address space overlaps host mapping"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::ffi::CString;
    use alloc::vec;
    use std::sync::{Mutex, MutexGuard};

    static HOST_LOW_32_MMAP_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn executable_guest_mapping_is_host_readable() {
        assert_eq!(
            mapping_prot(MappingPerms::EXEC),
            abi::PROT_READ | abi::PROT_EXEC
        );
    }

    fn lock_low_32_host_mmap() -> MutexGuard<'static, ()> {
        HOST_LOW_32_MMAP_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn host_map(start: u64, end: u64) -> HostMapRegion {
        HostMapRegion {
            start,
            end,
            perms: HostMapPerms {
                read: true,
                write: true,
                exec: false,
            },
        }
    }

    #[test]
    fn parse_host_maps_line_extracts_range_and_permissions() {
        let parsed =
            parse_host_maps_line(b"700000100000-700000102000 r-xp 00000000 00:00 0 /tmp/code")
                .expect("maps line should parse");

        assert_eq!(parsed.start, 0x7000_0010_0000);
        assert_eq!(parsed.end, 0x7000_0010_2000);
        assert!(parsed.perms.read);
        assert!(!parsed.perms.write);
        assert!(parsed.perms.exec);
    }

    #[test]
    fn host_maps_cover_region_accepts_split_compatible_vmas() {
        let maps = [
            HostMapRegion {
                start: 0x1000,
                end: 0x2000,
                perms: HostMapPerms {
                    read: true,
                    write: false,
                    exec: true,
                },
            },
            HostMapRegion {
                start: 0x2000,
                end: 0x3000,
                perms: HostMapPerms {
                    read: true,
                    write: false,
                    exec: true,
                },
            },
        ];

        assert!(host_maps_cover_region(
            &maps,
            0x1000,
            0x3000,
            MappingPerms::READ | MappingPerms::EXEC,
        ));
    }

    #[test]
    fn host_maps_cover_region_rejects_unexpected_writable_code() {
        let maps = [HostMapRegion {
            start: 0x1000,
            end: 0x2000,
            perms: HostMapPerms {
                read: true,
                write: true,
                exec: true,
            },
        }];

        assert!(!host_maps_cover_region(
            &maps,
            0x1000,
            0x2000,
            MappingPerms::READ | MappingPerms::EXEC,
        ));
    }

    #[test]
    fn host_permission_check_allows_smc_write_protection() {
        assert!(host_perms_match_guest(
            HostMapPerms {
                read: true,
                write: false,
                exec: true,
            },
            MappingPerms::READ | MappingPerms::WRITE | MappingPerms::EXEC,
        ));
    }

    #[test]
    fn host_address_requires_backing_region() {
        let mut map = GuestMemoryMap::new(GuestMode::X86);
        assert_eq!(map.host_address_for_guest(0x1000), None);

        let bytes = Arc::<[u8]>::from([1_u8, 2, 3].as_slice());
        map.register_owned_region(0x2000, 0x1000, MappingPerms::READ, Arc::clone(&bytes), None)
            .unwrap_or_else(|err| panic!("register failed: {err}"));
        assert_eq!(
            map.host_address_for_guest(0x2001),
            Some((bytes.as_ptr() as usize + 1) as u64)
        );
    }

    #[test]
    fn fixed_replace_detects_unowned_host_mapping() {
        let map = GuestMemoryMap::new(GuestMode::X86_64);
        let maps = [host_map(0x4300_0000, 0x4300_1000)];

        assert!(map.host_range_has_unowned_mapping(0x4300_0000, 0x4300_1000, &maps));
    }

    #[test]
    fn fixed_replace_allows_existing_managed_guest_mapping() {
        let mut map = GuestMemoryMap::new(GuestMode::X86_64);
        let page_size = map.page_size();
        const BASE: u64 = 0x4310_0000;
        map.map_anonymous(
            Some(BASE),
            page_size,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("mmap failed: {err}"));
        let maps = [host_map(BASE, BASE + page_size)];

        assert!(!map.host_range_has_unowned_mapping(BASE, BASE + page_size, &maps));
    }

    #[test]
    fn fixed_replace_fast_path_covers_contiguous_managed_regions() {
        let mut map = GuestMemoryMap::new(GuestMode::X86_64);
        let page_size = map.page_size();
        const BASE: u64 = 0x4318_0000;
        map.map_anonymous(
            Some(BASE),
            page_size,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("map first page failed: {err}"));
        map.map_anonymous(
            Some(BASE + page_size),
            page_size,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("map second page failed: {err}"));

        assert!(map.managed_guest_regions_cover_host_range(BASE, BASE + page_size * 2));
        assert!(!map.managed_guest_regions_cover_host_range(BASE, BASE + page_size * 3));
    }

    #[test]
    fn fixed_replace_rejects_partially_managed_host_mapping() {
        let mut map = GuestMemoryMap::new(GuestMode::X86_64);
        let page_size = map.page_size();
        const BASE: u64 = 0x4320_0000;
        map.map_anonymous(
            Some(BASE),
            page_size,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("mmap failed: {err}"));
        let maps = [host_map(BASE, BASE + page_size * 2)];

        assert!(map.host_range_has_unowned_mapping(BASE, BASE + page_size * 2, &maps));
    }

    #[test]
    fn direct_address_space_supports_mmap_and_mprotect() {
        let mut map = GuestMemoryMap::new(GuestMode::X86);
        let page_size = map.page_size();
        let guest_start = map
            .map_anonymous(
                Some(0x4010_0000),
                page_size,
                MappingPerms::READ | MappingPerms::WRITE,
                Some("heap".to_owned()),
            )
            .unwrap_or_else(|err| panic!("mmap failed: {err}"));
        assert_eq!(guest_start, 0x4010_0000);
        assert_eq!(map.host_address_for_guest(0x4010_0100), Some(0x4010_0100));

        map.protect(
            0x4010_0000,
            page_size,
            MappingPerms::READ | MappingPerms::EXEC,
        )
        .unwrap_or_else(|err| panic!("mprotect failed: {err}"));
        let exec = map
            .query_executable_range(0x4010_0000)
            .unwrap_or_else(|err| panic!("exec query failed: {err:?}"));
        assert_eq!(exec.start, 0x4010_0000);
        assert_eq!(exec.end, 0x4010_0000 + page_size);
    }

    #[test]
    fn query_executable_range_coalesces_adjacent_exec_regions() {
        let mut map = GuestMemoryMap::new(GuestMode::X86);
        map.register_owned_region(
            0x5000,
            0x10,
            MappingPerms::READ | MappingPerms::EXEC,
            Arc::<[u8]>::from([0x90_u8; 0x10].as_slice()),
            Some("text.a".to_owned()),
        )
        .unwrap_or_else(|err| panic!("register first exec region failed: {err}"));
        map.register_owned_region(
            0x5010,
            0x20,
            MappingPerms::READ | MappingPerms::EXEC,
            Arc::<[u8]>::from([0x90_u8; 0x20].as_slice()),
            Some("text.b".to_owned()),
        )
        .unwrap_or_else(|err| panic!("register second exec region failed: {err}"));

        let first = map
            .query_executable_range(0x5008)
            .unwrap_or_else(|err| panic!("first exec query failed: {err:?}"));
        assert_eq!(first.start, 0x5000);
        assert_eq!(first.end, 0x5030);

        let second = map
            .query_executable_range(0x5018)
            .unwrap_or_else(|err| panic!("second exec query failed: {err:?}"));
        assert_eq!(second.start, 0x5000);
        assert_eq!(second.end, 0x5030);
    }

    #[test]
    fn munmap_splits_managed_region() {
        let mut map = GuestMemoryMap::new(GuestMode::X86);
        let page_size = map.page_size();
        map.map_anonymous(
            Some(0x4020_0000),
            page_size * 3,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("mmap failed: {err}"));
        map.unmap(0x4020_0000 + page_size, page_size)
            .unwrap_or_else(|err| panic!("munmap failed: {err}"));

        let regions = map.regions();
        assert_eq!(regions.len(), 2);
        assert_eq!(regions[0].guest_start, 0x4020_0000);
        assert_eq!(regions[0].guest_end, 0x4020_0000 + page_size);
        assert_eq!(regions[1].guest_start, 0x4020_0000 + page_size * 2);
        assert_eq!(regions[1].guest_end, 0x4020_0000 + page_size * 3);
    }

    #[test]
    fn munmap_ignores_unmapped_subranges() {
        let mut map = GuestMemoryMap::new(GuestMode::X86);
        let page_size = map.page_size();
        map.map_anonymous(
            Some(0x4028_0000),
            page_size,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("mmap failed: {err}"));

        map.unmap(0x4028_0000, page_size * 3)
            .unwrap_or_else(|err| panic!("munmap with holes failed: {err}"));

        assert!(map.host_address_for_guest(0x4028_0000).is_none());
        assert!(map.regions().is_empty());
    }

    #[test]
    fn unmap_overlaps_ignores_holes_and_removes_conflicts() {
        let mut map = GuestMemoryMap::new(GuestMode::X86);
        let page_size = map.page_size();
        map.map_anonymous(
            Some(0x4030_0000),
            page_size,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("first mmap failed: {err}"));
        map.map_anonymous(
            Some(0x4030_0000 + page_size * 2),
            page_size,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("second mmap failed: {err}"));

        map.unmap_overlaps(0x4030_0000, page_size * 3)
            .unwrap_or_else(|err| panic!("unmap_overlaps failed: {err}"));

        assert!(map.regions().is_empty());
    }

    #[test]
    fn fixed_mremap_replaces_existing_target_mapping() {
        let mut map = GuestMemoryMap::new(GuestMode::X86);
        let page_size = map.page_size();
        let src = map
            .map_anonymous(
                Some(0x4040_0000),
                page_size,
                MappingPerms::READ | MappingPerms::WRITE,
                None,
            )
            .unwrap_or_else(|err| panic!("source mmap failed: {err}"));
        let dst = map
            .map_anonymous(
                Some(0x4041_0000),
                page_size * 3,
                MappingPerms::READ | MappingPerms::WRITE,
                None,
            )
            .unwrap_or_else(|err| panic!("target mmap failed: {err}"));

        let src_host = map
            .host_address_for_guest_range(src, page_size)
            .unwrap_or_else(|| panic!("missing source host mapping"));
        unsafe {
            // SAFETY: the source page is a live writable mapping for the full copied range.
            core::ptr::write_bytes(src_host as *mut u8, 0x5a, page_size as usize);
        }

        let remapped = map
            .remap(
                src,
                page_size,
                page_size * 3,
                MremapFlags::MAY_MOVE | MremapFlags::FIXED,
                Some(dst),
            )
            .unwrap_or_else(|err| panic!("mremap failed: {err}"));
        assert_eq!(remapped, dst);
        assert!(map.host_address_for_guest(src).is_none());

        let mut bytes = [0_u8; 16];
        map.read_memory(dst, &mut bytes)
            .unwrap_or_else(|err| panic!("read remapped bytes failed: {err:?}"));
        assert!(bytes.iter().all(|byte| *byte == 0x5a));
    }

    #[test]
    fn may_move_mremap_handles_prot_none_source_without_copying() {
        let mut map = GuestMemoryMap::new(GuestMode::X86);
        let page_size = map.page_size();
        let source = 0x4048_0000;

        map.map_anonymous(Some(source), page_size * 3, MappingPerms::empty(), None)
            .unwrap_or_else(|err| panic!("source mmap failed: {err}"));
        map.unmap(source + page_size, page_size)
            .unwrap_or_else(|err| panic!("hole munmap failed: {err}"));

        let remapped = map
            .remap(
                source,
                page_size,
                page_size * 3,
                MremapFlags::MAY_MOVE,
                None,
            )
            .unwrap_or_else(|err| panic!("mremap failed: {err}"));

        assert_ne!(remapped, source);
        assert!(map.host_address_for_guest(source).is_none());
        assert!(map.host_address_for_guest(source + page_size).is_none());
        assert!(map.host_address_for_guest(source + page_size * 2).is_some());
        assert!(map.host_address_for_guest(remapped).is_some());
        assert!(map.host_address_for_guest(remapped + page_size).is_some());
        assert!(
            map.host_address_for_guest(remapped + page_size * 2)
                .is_some()
        );
    }

    #[test]
    fn failed_mremap_copy_discards_reserved_target() {
        let mut map = GuestMemoryMap::new(GuestMode::X86);
        let page_size = map.page_size();
        let source = 0x4060_0000;

        map.regions.insert(
            source,
            MemoryRegion {
                guest_start: source,
                guest_len: page_size,
                file_backed_len: page_size,
                file_offset: 0,
                fd: None,
                file_identity: None,
                shared: true,
                perms: MappingPerms::READ | MappingPerms::WRITE,
                name: Some("[test:stale-managed]".to_owned()),
                backing: RegionBacking::Managed,
            },
        );

        let before = map.regions().len();
        let err = map
            .remap(source, 0, page_size, MremapFlags::MAY_MOVE, None)
            .unwrap_err();
        match err {
            MemoryOpError::Host(host) => {
                assert!(host.errno == abi::EINVAL || host.errno == abi::EFAULT)
            }
            other => panic!("unexpected remap error: {other}"),
        }

        assert_eq!(map.regions().len(), before);
        assert!(map.host_address_for_guest(source).is_some());
    }

    #[test]
    fn fixed_shrinking_across_vmas_fault_preserves_source_and_target() {
        let mut map = GuestMemoryMap::new(GuestMode::X86);
        let page_size = map.page_size();
        let source = 0x4050_0000;
        let target = 0x4052_0000;

        map.map_anonymous(Some(source), page_size * 3, MappingPerms::READ, None)
            .unwrap_or_else(|err| panic!("source mmap failed: {err}"));
        map.protect(source, page_size, MappingPerms::empty())
            .unwrap_or_else(|err| panic!("source split mprotect failed: {err}"));
        map.map_anonymous(Some(target), page_size * 2, MappingPerms::empty(), None)
            .unwrap_or_else(|err| panic!("target mmap failed: {err}"));

        let err = map
            .remap(
                source,
                page_size * 3,
                page_size * 2,
                MremapFlags::MAY_MOVE | MremapFlags::FIXED,
                Some(target),
            )
            .unwrap_err();
        match err {
            MemoryOpError::Host(host) => assert_eq!(host.errno, abi::EFAULT),
            other => panic!("unexpected remap error: {other}"),
        }

        assert!(map.host_address_for_guest(source).is_some());
        assert!(map.host_address_for_guest(source + page_size).is_some());
        assert!(map.host_address_for_guest(source + page_size * 2).is_some());
        assert!(map.host_address_for_guest(target).is_some());
        assert!(map.host_address_for_guest(target + page_size).is_some());
    }

    #[test]
    fn brk_grows_and_shrinks_managed_heap() {
        let mut map = GuestMemoryMap::new(GuestMode::X86);
        let page_size = map.page_size();
        map.initialize_brk(0x804A123)
            .unwrap_or_else(|err| panic!("init brk failed: {err}"));
        let grown = map
            .set_brk(0x804C100)
            .unwrap_or_else(|err| panic!("grow brk failed: {err}"));
        assert_eq!(grown, 0x804C100);
        let state = map
            .brk_state()
            .unwrap_or_else(|| panic!("missing brk state"));
        let expected_start =
            align_up(0x804A123, page_size).unwrap_or_else(|err| panic!("align failed: {err}"));
        assert_eq!(state.start, expected_start);
        assert_eq!(
            state.mapped_end,
            align_up(0x804C100, page_size).unwrap_or_else(|err| panic!("align failed: {err}"))
        );

        let shrink_target = expected_start + 0x222;
        let shrunk = map
            .set_brk(shrink_target)
            .unwrap_or_else(|err| panic!("shrink brk failed: {err}"));
        assert_eq!(shrunk, shrink_target);
        let state = map
            .brk_state()
            .unwrap_or_else(|| panic!("missing brk state"));
        assert_eq!(
            state.mapped_end,
            align_up(shrink_target, page_size).unwrap_or_else(|err| panic!("align failed: {err}"))
        );
    }

    #[test]
    fn automatic_mmap_stays_above_brk_guard_region() {
        let mut map = GuestMemoryMap::new(GuestMode::X86_64);
        let page_size = map.page_size();
        let brk_base = 0x7000_0000_4100_u64;
        map.initialize_brk(brk_base)
            .unwrap_or_else(|err| panic!("init brk failed: {err}"));

        let automatic = map
            .map_anonymous(
                None,
                page_size,
                MappingPerms::READ | MappingPerms::WRITE,
                Some("[mmap]".to_owned()),
            )
            .unwrap_or_else(|err| panic!("automatic mmap failed: {err}"));
        let minimum = align_up(
            align_up(brk_base, page_size)
                .unwrap_or_else(|err| panic!("align failed: {err}"))
                .saturating_add(brk_mmap_guard_size(GuestMode::X86_64)),
            page_size,
        )
        .unwrap_or_else(|err| panic!("align failed: {err}"));
        assert!(
            automatic >= minimum,
            "automatic={automatic:#x} minimum={minimum:#x}"
        );
    }

    #[test]
    fn fixed_high_mappings_do_not_exhaust_automatic_mmap_search() {
        let mut map = GuestMemoryMap::new(GuestMode::X86_64);
        let page_size = map.page_size();
        let mapping_len = align_up(8 * 1024 * 1024 + 64 * 1024, page_size)
            .unwrap_or_else(|err| panic!("align failed: {err}"));
        let fixed_start = guest_space_limit(GuestMode::X86_64)
            .checked_sub(mapping_len)
            .unwrap_or_else(|| panic!("fixed mapping underflow"));

        map.map_anonymous(
            Some(fixed_start),
            mapping_len,
            MappingPerms::READ | MappingPerms::WRITE,
            Some("[stack]".to_owned()),
        )
        .unwrap_or_else(|err| panic!("fixed mmap failed: {err}"));

        let automatic = map
            .map_anonymous(
                None,
                page_size,
                MappingPerms::READ | MappingPerms::WRITE,
                None,
            )
            .unwrap_or_else(|err| panic!("automatic mmap failed: {err}"));
        assert!(automatic < fixed_start);
        assert!(automatic >= default_mmap_base(GuestMode::X86_64, page_size));
    }

    #[test]
    fn automatic_mmap_uses_top_down_32_bit_layout() {
        let _guard = lock_low_32_host_mmap();
        let mut map = GuestMemoryMap::new(GuestMode::X86);
        let page_size = map.page_size();
        let top_page = automatic_mmap_ceiling(GuestMode::X86) - page_size;
        let first = map
            .map_anonymous(
                None,
                page_size,
                MappingPerms::READ | MappingPerms::WRITE,
                Some("[mmap]".to_owned()),
            )
            .unwrap_or_else(|err| panic!("first mmap failed: {err}"));
        let second = map
            .map_anonymous(
                None,
                page_size,
                MappingPerms::READ | MappingPerms::WRITE,
                Some("[mmap]".to_owned()),
            )
            .unwrap_or_else(|err| panic!("second mmap failed: {err}"));
        assert!(first <= top_page);
        assert!(first >= default_mmap_base(GuestMode::X86, page_size));
        assert_eq!(second, first - page_size);

        map.unmap(first, page_size)
            .unwrap_or_else(|err| panic!("unmap failed: {err}"));

        let reused = map
            .map_anonymous(
                None,
                page_size,
                MappingPerms::READ | MappingPerms::WRITE,
                Some("[mmap]".to_owned()),
            )
            .unwrap_or_else(|err| panic!("wrapped mmap failed: {err}"));
        assert_eq!(reused, first);
    }

    #[test]
    fn automatic_mmap_tracks_host_blocker_precisely() {
        let _guard = lock_low_32_host_mmap();
        let mut map = GuestMemoryMap::new(GuestMode::X86);
        let page_size = map.page_size();
        let (blocker_start, ptr) = (1..=16)
            .find_map(|page| {
                let blocker_start = automatic_mmap_ceiling(GuestMode::X86) - page_size * page;
                let ptr = hostcalls::mmap(
                    blocker_start as *mut core::ffi::c_void,
                    page_size as usize,
                    abi::PROT_NONE,
                    abi::MAP_PRIVATE | abi::MAP_ANON | abi::MAP_FIXED_NOREPLACE,
                    -1,
                    0,
                )
                .ok()?;
                Some((blocker_start, ptr))
            })
            .unwrap_or_else(|| panic!("failed to reserve host blocker"));
        assert_eq!(ptr as usize as u64, blocker_start);

        let mapping_len = page_size * 2;
        let mapped = map
            .map_anonymous(
                None,
                mapping_len,
                MappingPerms::READ | MappingPerms::WRITE,
                Some("[mmap]".to_owned()),
            )
            .unwrap_or_else(|err| panic!("automatic mmap failed: {err}"));
        assert!(mapped + mapping_len <= blocker_start);

        hostcalls::munmap(ptr, page_size as usize)
            .unwrap_or_else(|errno| panic!("munmap blocker failed: {errno}"));
    }

    #[test]
    fn automatic_mmap_can_fall_below_high_32_bit_brk() {
        let _guard = lock_low_32_host_mmap();
        let mut map = GuestMemoryMap::new(GuestMode::X86);
        let page_size = map.page_size();
        let brk_start = 0xfc00_0000;
        map.initialize_brk(brk_start)
            .unwrap_or_else(|err| panic!("init brk failed: {err}"));

        let mapping_len = 64 * 1024 * 1024;
        let mapped = map
            .map_anonymous(
                None,
                mapping_len,
                MappingPerms::READ | MappingPerms::WRITE,
                Some("[mmap]".to_owned()),
            )
            .unwrap_or_else(|err| panic!("automatic mmap failed: {err}"));

        assert!(
            mapped < brk_start,
            "mapped={mapped:#x} brk_start={brk_start:#x}"
        );
        assert!(mapped >= default_mmap_base(GuestMode::X86, page_size));
    }

    #[test]
    fn range_has_perms_checks_contiguous_regions_without_snapshot() {
        let mut map = GuestMemoryMap::new(GuestMode::X86_64);
        map.map_anonymous(
            Some(0x1000_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            Some("rw-a".to_owned()),
        )
        .unwrap_or_else(|err| panic!("map rw-a failed: {err}"));
        map.map_anonymous(
            Some(0x1000_1000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            Some("rw-b".to_owned()),
        )
        .unwrap_or_else(|err| panic!("map rw-b failed: {err}"));
        map.map_anonymous(
            Some(0x1000_3000),
            0x1000,
            MappingPerms::READ,
            Some("ro".to_owned()),
        )
        .unwrap_or_else(|err| panic!("map ro failed: {err}"));

        assert!(map.range_has_perms(0x1000_0000, 0, MappingPerms::WRITE));
        assert!(map.range_has_perms(0x1000_0800, 0x1000, MappingPerms::WRITE));
        assert!(!map.range_has_perms(0x1000_1800, 0x1000, MappingPerms::WRITE));
        assert!(!map.range_has_perms(0x1000_3000, 0x100, MappingPerms::WRITE));
        assert!(!map.range_has_perms(u64::MAX - 8, 16, MappingPerms::READ));
    }

    #[test]
    fn range_overlap_with_perms_checks_regions_without_snapshot() {
        let mut map = GuestMemoryMap::new(GuestMode::X86_64);
        map.map_anonymous(
            Some(0x2000_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::EXEC,
            Some("rx-a".to_owned()),
        )
        .unwrap_or_else(|err| panic!("map rx-a failed: {err}"));
        map.map_anonymous(
            Some(0x2000_2000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            Some("rw".to_owned()),
        )
        .unwrap_or_else(|err| panic!("map rw failed: {err}"));
        map.map_anonymous(
            Some(0x2000_4000),
            0x2000,
            MappingPerms::READ | MappingPerms::EXEC,
            Some("rx-b".to_owned()),
        )
        .unwrap_or_else(|err| panic!("map rx-b failed: {err}"));

        assert_eq!(
            map.range_overlap_with_perms(0x1fff_f800, 0x2000_0800, MappingPerms::EXEC),
            Some((0x2000_0000, 0x2000_0800))
        );
        assert_eq!(
            map.range_overlap_with_perms(0x2000_0800, 0x2000_4800, MappingPerms::EXEC),
            Some((0x2000_0800, 0x2000_4800))
        );
        assert_eq!(
            map.range_overlap_with_perms(0x2000_1000, 0x2000_4000, MappingPerms::EXEC),
            None
        );
        assert_eq!(
            map.range_overlap_with_perms(0x2000_2000, 0x2000_3000, MappingPerms::EXEC),
            None
        );
        assert_eq!(
            map.range_overlap_with_perms(0x2000_3000, 0x2000_3000, MappingPerms::READ),
            None
        );
    }

    #[test]
    fn guest_host_segments_cover_contiguous_regions_without_snapshot() {
        let mut map = GuestMemoryMap::new(GuestMode::X86_64);
        map.map_anonymous(
            Some(0x3000_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            Some("a".to_owned()),
        )
        .unwrap_or_else(|err| panic!("map a failed: {err}"));
        map.map_anonymous(
            Some(0x3000_1000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            Some("b".to_owned()),
        )
        .unwrap_or_else(|err| panic!("map b failed: {err}"));
        map.map_anonymous(
            Some(0x3000_3000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            Some("c".to_owned()),
        )
        .unwrap_or_else(|err| panic!("map c failed: {err}"));

        let segments = map
            .guest_host_segments(0x3000_0800, 0x3000_1800)
            .unwrap_or_else(|| panic!("segments should cover contiguous range"));
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].guest_start, 0x3000_0800);
        assert_eq!(segments[0].len, 0x800);
        assert_eq!(
            segments[0].host_addr,
            map.host_address_for_guest_range(0x3000_0800, 0x800)
                .unwrap()
        );
        assert_eq!(segments[1].guest_start, 0x3000_1000);
        assert_eq!(segments[1].len, 0x800);
        assert!(map.guest_host_segments(0x3000_1800, 0x3000_3800).is_none());
        assert_eq!(
            map.guest_host_segments(0x3000_1000, 0x3000_1000),
            Some(Vec::new())
        );
    }

    #[test]
    fn file_backed_fd_mapping_uses_direct_file_pages_and_zero_fills_tail() {
        let mut map = GuestMemoryMap::new(GuestMode::X86);
        let page_size = map.page_size();
        const BASE: u64 = 0x4070_0000;
        let file_len = page_size + 37;
        let guest_len = page_size * 2;
        let memfd_name = CString::new("cross86-file-backed")
            .unwrap_or_else(|err| panic!("cstring failed: {err}"));
        let fd = hostcalls::memfd_create(&memfd_name, 0)
            .unwrap_or_else(|errno| panic!("memfd_create failed: {errno}"));
        hostcalls::ftruncate(
            fd,
            i64::try_from(file_len).unwrap_or_else(|_| panic!("file_len overflow")),
        )
        .unwrap_or_else(|errno| panic!("ftruncate failed: {errno}"));

        let mut source =
            vec![0_u8; usize::try_from(file_len).unwrap_or_else(|_| panic!("file_len overflow"))];
        for (index, byte) in source.iter_mut().enumerate() {
            *byte = (index as u8).wrapping_mul(13).wrapping_add(7);
        }
        let written = hostcalls::pwrite(fd, &source, 0)
            .unwrap_or_else(|errno| panic!("pwrite failed: {errno}"));
        assert_eq!(written, source.len());

        map.map_file_backed_fd(
            Some(BASE),
            guest_len,
            file_len,
            MappingPerms::READ,
            fd,
            0,
            Some("file".to_owned()),
        )
        .unwrap_or_else(|err| panic!("map_file_backed_fd failed: {err}"));

        let mut read_back =
            vec![0_u8; usize::try_from(guest_len).unwrap_or_else(|_| panic!("guest_len overflow"))];
        map.read_memory(BASE, &mut read_back)
            .unwrap_or_else(|err| panic!("read_memory failed: {err:?}"));
        assert_eq!(&read_back[..source.len()], source.as_slice());
        assert!(read_back[source.len()..].iter().all(|&byte| byte == 0));

        hostcalls::close(fd).unwrap_or_else(|errno| panic!("close failed: {errno}"));
    }

    #[test]
    fn file_backed_code_image_reuses_key_after_rebase() {
        let mut map = GuestMemoryMap::new(GuestMode::X86_64);
        let page_size = map.page_size();
        let name = CString::new("cross86-code-image")
            .unwrap_or_else(|err| panic!("cstring failed: {err}"));
        let fd = hostcalls::memfd_create(&name, 0)
            .unwrap_or_else(|errno| panic!("memfd_create failed: {errno}"));
        hostcalls::ftruncate(
            fd,
            i64::try_from(page_size * 8).unwrap_or_else(|_| panic!("file size overflow")),
        )
        .unwrap_or_else(|errno| panic!("ftruncate failed: {errno}"));

        for base in [0x4100_0000, 0x5100_0000] {
            map.map_file_backed_fd(
                Some(base),
                page_size,
                page_size,
                MappingPerms::READ,
                fd,
                0,
                Some("headers".to_owned()),
            )
            .unwrap_or_else(|err| panic!("map_file_backed_fd failed: {err}"));
            map.map_file_backed_fd(
                Some(base + page_size * 3),
                page_size,
                page_size,
                MappingPerms::READ | MappingPerms::EXEC,
                fd,
                i64::try_from(page_size * 2).unwrap_or_else(|_| panic!("offset overflow")),
                Some("code".to_owned()),
            )
            .unwrap_or_else(|err| panic!("map code failed: {err}"));
            let early = map
                .code_image(base + page_size * 3 + 0x10)
                .unwrap_or_else(|| panic!("early code image is missing"));
            assert_eq!((early.base, early.end), (base, base + page_size * 4));
            map.map_file_backed_fd(
                Some(base + page_size * 6),
                page_size,
                page_size,
                MappingPerms::READ,
                fd,
                i64::try_from(page_size * 4).unwrap_or_else(|_| panic!("offset overflow")),
                Some("data".to_owned()),
            )
            .unwrap_or_else(|err| panic!("map data failed: {err}"));
            map.map_anonymous(
                Some(base + page_size * 7),
                page_size,
                MappingPerms::READ | MappingPerms::WRITE,
                Some("data:bss".to_owned()),
            )
            .unwrap_or_else(|err| panic!("map bss failed: {err}"));
        }

        let first = map
            .code_image(0x4100_0000 + page_size * 3 + 0x10)
            .unwrap_or_else(|| panic!("first code image is missing"));
        let second = map
            .code_image(0x5100_0000 + page_size * 3 + 0x10)
            .unwrap_or_else(|| panic!("second code image is missing"));
        assert_eq!(first.id, second.id);
        assert_eq!(
            (first.base, first.end),
            (0x4100_0000, 0x4100_0000 + page_size * 8)
        );
        assert_eq!(
            (second.base, second.end),
            (0x5100_0000, 0x5100_0000 + page_size * 8)
        );

        hostcalls::close(fd).unwrap_or_else(|errno| panic!("close failed: {errno}"));
    }
}
