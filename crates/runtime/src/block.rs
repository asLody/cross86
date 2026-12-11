use crate::code_owner::MappedCodeOwnership;
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::num::NonZeroU64;

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct HostBlockId(NonZeroU64);

impl HostBlockId {
    #[must_use]
    #[inline]
    pub const fn new(raw: NonZeroU64) -> Self {
        Self(raw)
    }

    #[must_use]
    #[inline]
    pub const fn get(self) -> NonZeroU64 {
        self.0
    }
}

impl Default for HostBlockId {
    #[inline]
    fn default() -> Self {
        Self(NonZeroU64::MIN)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Default, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum ExitTag {
    #[default]
    Fallthrough = 0,
    WindowEnd = 1,
    InstructionBudget = 2,
    Branch = 3,
    CondBranch = 4,
    Call = 5,
    Ret = 6,
    Trap = 7,
    Indirect = 8,
    /// Frontend debugger stop. This is not a guest exception: translated code
    /// returned only so the frontend can report a host debugger stop at `rip`.
    Debug = 9,
    /// Backend encountered a guest syscall entry instruction. The frontend is
    /// responsible for dispatching the system call. Guest GPRs are fully
    /// flushed to `GuestContext` before this exit; the syscall number is in
    /// `gpr[0]` (RAX). The active guest mode and `EXIT_NEXT_RIP_IN_ARG0`
    /// distinguish the originating x86 syscall instruction form.
    Syscall = 10,
    /// Backend requests frontend CPUID emulation with EAX/ECX as inputs.
    Cpuid = 11,
    /// Backend requests exact integer division by `arg1`, described by `reserved`.
    IntegerDivide = 13,
    /// Backend requests an environment-defined operation. The operation identifier is in
    /// `reserved`; its meaning belongs entirely to the active frontend.
    EnvironmentCall = 14,
    /// Backend requests XSAVE emulation at `arg1`.
    Xsave = 15,
    /// Backend requests XRSTOR emulation at `arg1`.
    Xrstor = 16,
    /// A translated guest store faulted. The frontend must classify it as
    /// either a protected-code write or a guest-visible memory fault.
    WriteFault = 17,
    /// Guest state changed how the next instruction is executed. The frontend
    /// must resample execution policy before resuming at `rip`.
    StateChange = 18,
    /// Guest bytes no longer match the source version compiled into this entry.
    CodeChanged = 19,
    /// Backend requests a legacy x87/SSE state image store at `arg1`.
    StateSave = 20,
    /// Backend requests a legacy x87/SSE state image load from `arg1`.
    StateRestore = 21,
}

impl ExitTag {
    #[must_use]
    #[inline]
    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Fallthrough),
            1 => Some(Self::WindowEnd),
            2 => Some(Self::InstructionBudget),
            3 => Some(Self::Branch),
            4 => Some(Self::CondBranch),
            5 => Some(Self::Call),
            6 => Some(Self::Ret),
            7 => Some(Self::Trap),
            8 => Some(Self::Indirect),
            9 => Some(Self::Debug),
            10 => Some(Self::Syscall),
            11 => Some(Self::Cpuid),
            13 => Some(Self::IntegerDivide),
            14 => Some(Self::EnvironmentCall),
            15 => Some(Self::Xsave),
            16 => Some(Self::Xrstor),
            17 => Some(Self::WriteFault),
            18 => Some(Self::StateChange),
            19 => Some(Self::CodeChanged),
            20 => Some(Self::StateSave),
            21 => Some(Self::StateRestore),
            _ => None,
        }
    }
}

/// Runtime protocol encoding for legacy x87/SSE state image layouts.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum LegacyStateFormat {
    Fx = 0,
    X87Word = 1,
    X87Dword = 2,
}

impl LegacyStateFormat {
    #[must_use]
    pub const fn decode(encoded: u16) -> Option<Self> {
        match encoded {
            0 => Some(Self::Fx),
            1 => Some(Self::X87Word),
            2 => Some(Self::X87Dword),
            _ => None,
        }
    }

    #[must_use]
    pub const fn size(self) -> u64 {
        match self {
            Self::Fx => 512,
            Self::X87Word => 94,
            Self::X87Dword => 108,
        }
    }
}

/// Compact runtime description of one x86 integer division operation.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(transparent)]
pub struct IntegerDivide(u16);

impl IntegerDivide {
    const SIGNED: u16 = 1 << 8;

    #[must_use]
    pub const fn new(bytes: u16, signed: bool) -> Option<Self> {
        if !matches!(bytes, 1 | 2 | 4 | 8) {
            return None;
        }
        Some(Self(bytes | if signed { Self::SIGNED } else { 0 }))
    }

    #[must_use]
    pub const fn decode(encoded: u16) -> Option<Self> {
        let bytes = encoded & 0xff;
        if encoded & !(Self::SIGNED | 0xff) != 0 {
            return None;
        }
        Self::new(bytes, encoded & Self::SIGNED != 0)
    }

    #[must_use]
    pub const fn encode(self) -> u16 {
        self.0
    }

    #[must_use]
    pub const fn bytes(self) -> u16 {
        self.0 & 0xff
    }

    #[must_use]
    pub const fn is_signed(self) -> bool {
        self.0 & Self::SIGNED != 0
    }
}

pub const EXIT_RECORD_VALID: u8 = 1_u8 << 0;
pub const EXIT_NEXT_RIP_IN_ARG0: u8 = 1_u8 << 1;

pub const JIT_LINK_EXIT_PTR_TAG: u64 = 1;
pub const JIT_MISS_INDIRECT_TOKEN: u64 = 2;
pub const JIT_MISS_CALL_TOKEN: u64 = 4;
pub const JIT_MISS_RETURN_TOKEN: u64 = 6;

#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
#[repr(C)]
pub struct ExitRecord {
    pub tag: u8,
    pub flags: u8,
    pub reserved: u16,
    pub rip: u64,
    pub arg0: u64,
    pub arg1: u64,
}

impl ExitRecord {
    #[must_use]
    #[inline]
    pub const fn with_tag_rip(tag: ExitTag, rip: u64) -> Self {
        Self {
            tag: tag as u8,
            flags: EXIT_RECORD_VALID,
            reserved: 0,
            rip,
            arg0: 0,
            arg1: 0,
        }
    }

    #[must_use]
    #[inline]
    pub const fn is_valid(self) -> bool {
        (self.flags & EXIT_RECORD_VALID) != 0
    }

    #[must_use]
    #[inline]
    pub const fn next_rip_in_arg0(self) -> bool {
        (self.flags & EXIT_NEXT_RIP_IN_ARG0) != 0
    }

    #[must_use]
    #[inline]
    pub const fn exit_tag(self) -> Option<ExitTag> {
        ExitTag::from_raw(self.tag)
    }
}

pub const HOST_EXIT_RECORD_WRITTEN: u64 = 1_u64 << 63;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_version_rebase_preserves_bytes_and_rejects_partial_updates() {
        let original = CodeVersion::new(
            alloc::vec![
                CodeRange::new(0x1000, alloc::vec![1, 2].into_boxed_slice()),
                CodeRange::new(0x1020, alloc::vec![3, 4, 5].into_boxed_slice()),
            ]
            .into_boxed_slice(),
        );
        let mut version = original.clone();
        assert!(version.rebase_guest(0x1000, 0x8000));
        for (range, old) in version.ranges().iter().zip(original.ranges()) {
            assert_eq!(range.guest_start(), old.guest_start() + 0x7000);
            assert_eq!(range.bytes(), old.bytes());
        }
        assert!(version.rebase_guest(0x8000, 0x1000));
        assert_eq!(version, original);
        // The first address fits, but the second would overflow.
        assert!(!version.rebase_guest(0x1000, u64::MAX - 0x10));
        assert_eq!(version, original);
        assert!(!version.rebase_guest(0x1001, 0));
        assert_eq!(version, original);
        assert!(version.rebase_guest(0x1000, u64::MAX - 0x20));
        assert_eq!(version.ranges()[1].guest_start(), u64::MAX);
        let mut empty = CodeVersion::new(Box::default());
        assert!(empty.rebase_guest(u64::MAX, 0));
        assert!(empty.ranges().is_empty());
    }

    #[test]
    fn guest_range_intersection_matches_half_open_membership() {
        for a in 0..5 {
            for b in 0..5 {
                let left = GuestRange { start: a, end: b };
                for c in 0..5 {
                    for d in 0..5 {
                        let right = GuestRange { start: c, end: d };
                        let expected =
                            (0..5).any(|address| left.contains(address) && right.contains(address));
                        assert_eq!(left.intersects(c, d), expected, "{left:?} {right:?}");
                        assert_eq!(right.intersects(a, b), expected);
                    }
                }
            }
        }
        let high = GuestRange {
            start: u64::MAX - 2,
            end: u64::MAX,
        };
        assert!(high.intersects(u64::MAX - 1, u64::MAX));
        assert!(!high.intersects(u64::MAX, u64::MAX));
        assert!(!high.intersects(0, u64::MAX - 2));
    }

    #[test]
    fn integer_divide_descriptor_rejects_unknown_bits_and_widths() {
        for bytes in [1, 2, 4, 8] {
            for signed in [false, true] {
                let operation = IntegerDivide::new(bytes, signed)
                    .unwrap_or_else(|| panic!("{bytes}-byte division must encode"));
                assert_eq!(IntegerDivide::decode(operation.encode()), Some(operation));
                assert_eq!(operation.bytes(), bytes);
                assert_eq!(operation.is_signed(), signed);
            }
        }
        assert_eq!(IntegerDivide::new(3, false), None);
        assert_eq!(IntegerDivide::decode(0x0208), None);
    }
}

#[must_use]
#[inline]
pub const fn encode_host_exit() -> u64 {
    HOST_EXIT_RECORD_WRITTEN
}

#[must_use]
#[inline]
pub const fn decode_host_exit(raw: u64) -> bool {
    (raw & HOST_EXIT_RECORD_WRITTEN) != 0
}

/// Maximum decoded shape compiled into one superblock.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct BlockBudget {
    pub instruction_limit: u16,
    pub block_limit: u16,
}

impl BlockBudget {
    pub const DEFAULT: Self = Self {
        instruction_limit: 640,
        block_limit: 96,
    };

    pub const SINGLE: Self = Self {
        instruction_limit: 1,
        block_limit: 1,
    };
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub struct GuestRange {
    pub start: u64,
    pub end: u64,
}

impl GuestRange {
    /// Empty and reversed ranges contain no guest addresses.
    #[must_use]
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.end <= self.start
    }

    #[must_use]
    #[inline]
    pub const fn contains(self, guest_rip: u64) -> bool {
        guest_rip >= self.start && guest_rip < self.end
    }

    #[must_use]
    #[inline]
    pub const fn intersects(self, start: u64, end: u64) -> bool {
        !self.is_empty() && start < end && start < self.end && self.start < end
    }
}

/// Exact guest bytes represented by one cached translation.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CodeRange {
    guest_start: u64,
    bytes: Box<[u8]>,
}

impl CodeRange {
    #[must_use]
    #[inline]
    pub fn new(guest_start: u64, bytes: Box<[u8]>) -> Self {
        Self { guest_start, bytes }
    }

    #[must_use]
    #[inline]
    pub const fn guest_start(&self) -> u64 {
        self.guest_start
    }

    #[must_use]
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// The instruction bytes consumed by the decoder.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CodeVersion {
    ranges: Box<[CodeRange]>,
}

impl CodeVersion {
    #[must_use]
    #[inline]
    pub fn new(ranges: Box<[CodeRange]>) -> Self {
        Self { ranges }
    }

    pub fn rebase_guest(&mut self, old_base: u64, new_base: u64) -> bool {
        if self.ranges.iter().any(|range| {
            range
                .guest_start
                .checked_sub(old_base)
                .and_then(|offset| new_base.checked_add(offset))
                .is_none()
        }) {
            return false;
        }
        // Validate every address before changing any range.
        for range in &mut self.ranges {
            range.guest_start = new_base + (range.guest_start - old_base);
        }
        true
    }

    #[must_use]
    #[inline]
    pub fn ranges(&self) -> &[CodeRange] {
        &self.ranges
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct PublishedCodeLayout {
    pub hot_base: NonZeroU64,
    pub split_offset: u32,
    pub code_len_bytes: u32,
    pub gap_bytes: u32,
}

impl PublishedCodeLayout {
    #[must_use]
    #[inline]
    pub const fn contiguous(base: NonZeroU64, code_len_bytes: u32) -> Self {
        Self {
            hot_base: base,
            split_offset: code_len_bytes,
            code_len_bytes,
            gap_bytes: 0,
        }
    }

    #[must_use]
    #[inline]
    pub const fn split(
        hot_base: NonZeroU64,
        split_offset: u32,
        code_len_bytes: u32,
        gap_bytes: u32,
    ) -> Self {
        Self {
            hot_base,
            split_offset,
            code_len_bytes,
            gap_bytes,
        }
    }

    #[must_use]
    #[inline]
    pub const fn is_split(self) -> bool {
        self.gap_bytes != 0 && self.split_offset < self.code_len_bytes
    }

    #[must_use]
    #[inline]
    pub const fn hot_base_addr(self) -> u64 {
        self.hot_base.get()
    }

    #[must_use]
    #[inline]
    pub const fn hot_len_bytes(self) -> u32 {
        if self.is_split() {
            self.split_offset
        } else {
            self.code_len_bytes
        }
    }

    #[must_use]
    #[inline]
    pub const fn cold_len_bytes(self) -> u32 {
        if self.is_split() {
            self.code_len_bytes - self.split_offset
        } else {
            0
        }
    }

    #[must_use]
    #[inline]
    pub const fn cold_base_addr(self) -> Option<u64> {
        if !self.is_split() {
            return None;
        }
        let Some(offset) = self.split_offset.checked_add(self.gap_bytes) else {
            return None;
        };
        self.hot_base.get().checked_add(offset as u64)
    }

    #[must_use]
    #[inline]
    pub const fn logical_to_host_offset(self, offset: u32) -> Option<u32> {
        if offset >= self.code_len_bytes {
            return None;
        }
        if self.is_split() && offset >= self.split_offset {
            offset.checked_add(self.gap_bytes)
        } else {
            Some(offset)
        }
    }

    #[must_use]
    #[inline]
    pub const fn logical_to_pc(self, offset: u32) -> Option<u64> {
        let Some(host_offset) = self.logical_to_host_offset(offset) else {
            return None;
        };
        self.hot_base.get().checked_add(host_offset as u64)
    }

    #[must_use]
    #[inline]
    pub const fn pc_to_logical(self, host_pc: u64) -> Option<u32> {
        let base = self.hot_base.get();
        let Some(rel) = host_pc.checked_sub(base) else {
            return None;
        };
        if !self.is_split() {
            if rel < self.code_len_bytes as u64 {
                return Some(rel as u32);
            }
            return None;
        }
        if rel < self.split_offset as u64 {
            return Some(rel as u32);
        }
        let cold_start = (self.split_offset as u64) + (self.gap_bytes as u64);
        let cold_len = (self.code_len_bytes - self.split_offset) as u64;
        if rel >= cold_start && rel - cold_start < cold_len {
            return Some(self.split_offset + (rel - cold_start) as u32);
        }
        None
    }

    #[must_use]
    #[inline]
    pub const fn contains_pc(self, host_pc: u64) -> bool {
        self.pc_to_logical(host_pc).is_some()
    }

    #[must_use]
    #[inline]
    pub const fn contains_host_offset(self, offset: u32) -> bool {
        match self.hot_base.get().checked_add(offset as u64) {
            Some(host_pc) => self.contains_pc(host_pc),
            None => false,
        }
    }

    #[must_use]
    #[inline]
    pub const fn occupied_ranges(self) -> [(u64, u64); 2] {
        let base = self.hot_base.get();
        let hot_end = base.saturating_add(self.hot_len_bytes() as u64);
        if let Some(cold_base) = self.cold_base_addr() {
            let cold_end = cold_base.saturating_add(self.cold_len_bytes() as u64);
            [(base, hot_end), (cold_base, cold_end)]
        } else {
            [(base, hot_end), (0, 0)]
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub struct CompiledBlock {
    pub guest_start: u64,
    pub guest_end: u64,
    pub code_start: HostBlockId,
    pub entry: HostBlockId,
    pub code_len_bytes: u32,
    pub split_offset: u32,
    pub gap_bytes: u32,
    pub instruction_count: u16,
    pub chained_entry_offset: u32,
    pub direct_link_valid: bool,
    pub cache_entry_valid: bool,
    pub cache_entry_offset: u32,
    pub cut_at_budget: bool,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct EntryQuality {
    guest_len: u64,
    instruction_count: u16,
    cut_at_budget: bool,
}

impl EntryQuality {
    pub(crate) const fn new(
        guest_start: u64,
        guest_end: u64,
        instruction_count: u16,
        cut_at_budget: bool,
    ) -> Self {
        Self {
            guest_len: guest_end.saturating_sub(guest_start),
            instruction_count,
            cut_at_budget,
        }
    }

    pub(crate) const fn is_preferred_over(self, other: Self) -> bool {
        if self.guest_len != other.guest_len {
            return self.guest_len > other.guest_len;
        }
        if self.instruction_count != other.instruction_count {
            return self.instruction_count > other.instruction_count;
        }
        !self.cut_at_budget && other.cut_at_budget
    }
}

impl CompiledBlock {
    #[must_use]
    #[inline]
    pub const fn guest_len(self) -> u64 {
        self.guest_end.saturating_sub(self.guest_start)
    }

    #[must_use]
    #[inline]
    pub const fn is_preferred_entry_over(self, other: Self) -> bool {
        self.entry_quality()
            .is_preferred_over(other.entry_quality())
    }

    pub(crate) const fn entry_quality(self) -> EntryQuality {
        EntryQuality::new(
            self.guest_start,
            self.guest_end,
            self.instruction_count,
            self.cut_at_budget,
        )
    }

    #[must_use]
    #[inline]
    pub const fn entry_addr(self) -> u64 {
        self.entry.get().get()
    }

    #[must_use]
    #[inline]
    pub const fn layout(self) -> PublishedCodeLayout {
        if self.gap_bytes == 0 || self.split_offset >= self.code_len_bytes {
            PublishedCodeLayout::contiguous(self.code_start.get(), self.code_len_bytes)
        } else {
            PublishedCodeLayout::split(
                self.code_start.get(),
                self.split_offset,
                self.code_len_bytes,
                self.gap_bytes,
            )
        }
    }

    #[must_use]
    #[inline]
    pub const fn contains_host_pc(self, host_pc: u64) -> bool {
        self.layout().contains_pc(host_pc)
    }

    #[must_use]
    #[inline]
    pub const fn contains_host_offset(self, offset: u32) -> bool {
        self.layout().contains_host_offset(offset)
    }

    #[must_use]
    #[inline]
    pub const fn cache_entry_addr(self) -> u64 {
        self.code_start
            .get()
            .get()
            .wrapping_add(self.cache_entry_offset as u64)
    }

    #[must_use]
    #[inline]
    pub const fn chained_entry_addr(self) -> u64 {
        self.code_start
            .get()
            .get()
            .wrapping_add(self.chained_entry_offset as u64)
    }

    #[must_use]
    #[inline]
    pub const fn is_direct_link_target(self) -> bool {
        self.direct_link_valid && self.contains_host_offset(self.chained_entry_offset)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Default)]
struct UnitExtra {
    covered_ranges: Option<Box<[GuestRange]>>,
    code_version: Option<CodeVersion>,
    mapped_code: Option<MappedCodeOwnership>,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CoveredRangeRef<'a> {
    Single([GuestRange; 1]),
    Slice(&'a [GuestRange]),
}

impl core::ops::Deref for CoveredRangeRef<'_> {
    type Target = [GuestRange];

    #[inline]
    fn deref(&self) -> &[GuestRange] {
        match self {
            Self::Single(range) => range,
            Self::Slice(ranges) => ranges,
        }
    }
}

pub enum CoveredRangeIter<'a> {
    Single(core::option::IntoIter<GuestRange>),
    Slice(core::iter::Copied<core::slice::Iter<'a, GuestRange>>),
}

impl Iterator for CoveredRangeIter<'_> {
    type Item = GuestRange;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Single(iter) => iter.next(),
            Self::Slice(iter) => iter.next(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Single(iter) => iter.size_hint(),
            Self::Slice(iter) => iter.size_hint(),
        }
    }
}

impl ExactSizeIterator for CoveredRangeIter<'_> {}

impl<'a> IntoIterator for CoveredRangeRef<'a> {
    type Item = GuestRange;
    type IntoIter = CoveredRangeIter<'a>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        match self {
            Self::Single([range]) => CoveredRangeIter::Single(Some(range).into_iter()),
            Self::Slice(ranges) => CoveredRangeIter::Slice(ranges.iter().copied()),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Default)]
pub struct CompiledUnit {
    pub primary: CompiledBlock,
    entries: UnitEntries,
    extra: Option<Box<UnitExtra>>,
    primary_entry_count: u32,
    pushes_callret: bool,
    entry_validation: bool,
}

const _: () = assert!(core::mem::size_of::<CompiledUnit>() == 96);

impl CompiledUnit {
    #[must_use]
    #[inline]
    pub fn new(primary: CompiledBlock, entries: Box<[CompiledBlock]>) -> Self {
        Self {
            primary,
            entries: UnitEntries::from_box(primary, entries),
            extra: None,
            primary_entry_count: 1,
            pushes_callret: true,
            entry_validation: false,
        }
    }

    #[must_use]
    #[inline]
    pub fn new_with_ranges(
        primary: CompiledBlock,
        entries: Box<[CompiledBlock]>,
        covered_ranges: Box<[GuestRange]>,
    ) -> Self {
        let extra = (!covered_ranges.is_empty()).then(|| {
            Box::new(UnitExtra {
                covered_ranges: Some(covered_ranges),
                code_version: None,
                mapped_code: None,
            })
        });
        Self {
            primary,
            entries: UnitEntries::from_box(primary, entries),
            extra,
            primary_entry_count: 1,
            pushes_callret: true,
            entry_validation: false,
        }
    }

    #[must_use]
    #[inline]
    pub fn from_primary_entries(
        primary: CompiledBlock,
        entries: Vec<CompiledBlock>,
        covered_ranges: &[GuestRange],
        code_version: Option<CodeVersion>,
    ) -> Self {
        let entries = UnitEntries::from_primary_entries(primary, entries);
        let primary_entry_count =
            u32::try_from(entries.as_slice(&primary).len()).unwrap_or(u32::MAX);
        let covered_ranges = normalize_covered_ranges_slice(primary, covered_ranges);
        let extra = if covered_ranges.is_some() || code_version.is_some() {
            Some(Box::new(UnitExtra {
                covered_ranges,
                code_version,
                mapped_code: None,
            }))
        } else {
            None
        };
        Self {
            primary,
            entries,
            extra,
            primary_entry_count,
            pushes_callret: true,
            entry_validation: false,
        }
    }

    pub(crate) fn into_raw_parts(
        self,
    ) -> (
        CompiledBlock,
        Option<Box<[CompiledBlock]>>,
        u32,
        bool,
        Option<Box<[GuestRange]>>,
        Option<CodeVersion>,
        Option<MappedCodeOwnership>,
    ) {
        let entries = match self.entries {
            UnitEntries::PrimaryOnly => None,
            UnitEntries::Multiple(entries) => Some(entries),
        };
        let (covered_ranges, code_version, mapped_code) = match self.extra {
            Some(extra) => {
                let UnitExtra {
                    covered_ranges,
                    code_version,
                    mapped_code,
                } = *extra;
                (covered_ranges, code_version, mapped_code)
            }
            None => (None, None, None),
        };
        (
            self.primary,
            entries,
            self.primary_entry_count,
            self.pushes_callret,
            covered_ranges,
            code_version,
            mapped_code,
        )
    }

    pub(crate) fn from_raw_parts(
        primary: CompiledBlock,
        entries: Option<Box<[CompiledBlock]>>,
        primary_entry_count: u32,
        pushes_callret: bool,
        covered_ranges: Option<Box<[GuestRange]>>,
        code_version: Option<CodeVersion>,
        mapped_code: Option<MappedCodeOwnership>,
    ) -> Self {
        let entries = match entries {
            Some(entries) => UnitEntries::Multiple(entries),
            None => UnitEntries::PrimaryOnly,
        };
        let extra = if covered_ranges.is_some() || code_version.is_some() || mapped_code.is_some() {
            Some(Box::new(UnitExtra {
                covered_ranges,
                code_version,
                mapped_code,
            }))
        } else {
            None
        };
        Self {
            primary,
            entries,
            extra,
            primary_entry_count,
            pushes_callret,
            entry_validation: false,
        }
    }

    pub(crate) fn with_entry_validation(mut self, entry_validation: bool) -> Self {
        self.entry_validation = entry_validation;
        self
    }

    pub(crate) const fn has_entry_validation(&self) -> bool {
        self.entry_validation
    }

    #[must_use]
    #[inline]
    pub const fn with_callret_pushes(mut self, pushes: bool) -> Self {
        self.pushes_callret = pushes;
        self
    }

    #[must_use]
    #[inline]
    pub const fn pushes_callret(&self) -> bool {
        self.pushes_callret
    }

    #[must_use]
    pub fn with_mapped_code(mut self, owner: MappedCodeOwnership) -> Option<Self> {
        if self.entry_blocks().iter().any(|block| {
            block.gap_bytes != 0
                || !owner.contains(block.code_start.get().get(), block.code_len_bytes)
        }) {
            return None;
        }
        let extra = self
            .extra
            .get_or_insert_with(|| Box::new(UnitExtra::default()));
        extra.mapped_code = Some(owner);
        Some(self)
    }

    #[must_use]
    pub fn mapped_code(&self) -> Option<&MappedCodeOwnership> {
        self.extra
            .as_deref()
            .and_then(|extra| extra.mapped_code.as_ref())
    }

    #[must_use]
    #[inline]
    pub fn code_version(&self) -> Option<&CodeVersion> {
        self.extra
            .as_deref()
            .and_then(|extra| extra.code_version.as_ref())
    }

    #[must_use]
    #[inline]
    pub const fn guest_start(&self) -> u64 {
        self.primary.guest_start
    }

    #[must_use]
    #[inline]
    pub const fn guest_end(&self) -> u64 {
        self.primary.guest_end
    }

    #[must_use]
    #[inline]
    pub const fn primary_block(&self) -> CompiledBlock {
        self.primary
    }

    #[must_use]
    #[inline]
    pub fn entry_blocks(&self) -> &[CompiledBlock] {
        self.entries.as_slice(&self.primary)
    }

    #[must_use]
    #[inline]
    pub fn primary_entries(&self) -> &[CompiledBlock] {
        &self.entry_blocks()[..self.primary_entry_count as usize]
    }

    #[must_use]
    #[inline]
    pub fn find_entry(&self, guest_rip: u64) -> Option<CompiledBlock> {
        let entries = self.primary_entries();
        entries
            .binary_search_by_key(&guest_rip, |entry| entry.guest_start)
            .ok()
            .map(|index| entries[index])
    }

    #[inline]
    pub fn primary_guest_rips(&self) -> impl Iterator<Item = u64> + '_ {
        self.primary_entries().iter().map(|entry| entry.guest_start)
    }

    #[must_use]
    #[inline]
    pub fn covered_ranges(&self) -> CoveredRangeRef<'_> {
        if let Some(ranges) = self
            .extra
            .as_deref()
            .and_then(|extra| extra.covered_ranges.as_deref())
        {
            CoveredRangeRef::Slice(ranges)
        } else {
            CoveredRangeRef::Single([GuestRange {
                start: self.primary.guest_start,
                end: self.primary.guest_end,
            }])
        }
    }

    #[must_use]
    #[inline]
    pub fn covers_rip(&self, guest_rip: u64) -> bool {
        self.covered_ranges()
            .iter()
            .copied()
            .any(|range| range.contains(guest_rip))
    }

    #[must_use]
    #[inline]
    pub fn intersects_guest_range(&self, start: u64, end: u64) -> bool {
        self.covered_ranges()
            .iter()
            .copied()
            .any(|range| range.intersects(start, end))
    }

    #[must_use]
    #[inline]
    pub fn is_preferred_over(&self, other: &Self) -> bool {
        if self.entry_blocks().len() != other.entry_blocks().len() {
            return self.entry_blocks().len() > other.entry_blocks().len();
        }
        self.primary.is_preferred_entry_over(other.primary)
    }
}

#[inline]
fn matches_primary_range(primary: CompiledBlock, range: GuestRange) -> bool {
    range.start == primary.guest_start && range.end == primary.guest_end
}

fn normalize_covered_ranges_slice(
    primary: CompiledBlock,
    ranges: &[GuestRange],
) -> Option<Box<[GuestRange]>> {
    match ranges {
        [] => None,
        [range] if matches_primary_range(primary, *range) => None,
        _ => Some(ranges.to_vec().into_boxed_slice()),
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
enum UnitEntries {
    #[default]
    PrimaryOnly,
    Multiple(Box<[CompiledBlock]>),
}

impl UnitEntries {
    fn from_box(primary: CompiledBlock, entries: Box<[CompiledBlock]>) -> Self {
        if entries.is_empty() || (entries.len() == 1 && entries[0] == primary) {
            return Self::PrimaryOnly;
        }
        let mut entries = entries.into_vec();
        if entries.first() != Some(&primary) {
            entries.insert(0, primary);
        }
        Self::Multiple(entries.into_boxed_slice())
    }

    fn from_primary_entries(primary: CompiledBlock, mut entries: Vec<CompiledBlock>) -> Self {
        if entries.is_empty() || (entries.len() == 1 && entries[0] == primary) {
            return Self::PrimaryOnly;
        }
        if entries.iter().all(|entry| *entry != primary) {
            entries.push(primary);
        }
        entries.sort_unstable_by_key(|entry| entry.guest_start);
        Self::Multiple(entries.into_boxed_slice())
    }

    fn as_slice<'a>(&'a self, primary: &'a CompiledBlock) -> &'a [CompiledBlock] {
        match self {
            Self::PrimaryOnly => core::slice::from_ref(primary),
            Self::Multiple(entries) => entries,
        }
    }
}
