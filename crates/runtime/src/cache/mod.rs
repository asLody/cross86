use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::num::NonZeroU64;
use core::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering as AtomicOrdering,
};

#[cfg(test)]
extern crate std;

use hashbrown::HashMap;
use spin::RwLock;

use crate::backend::{CacheDomain, ExecutableRange};
use crate::block::{CompiledBlock, CompiledUnit, EntryQuality, GuestRange, HostBlockId};
use crate::sync::{ParkingMutex, ParkingMutexGuard, SpinMutex};

mod coverage;
mod gate;
mod order;

use coverage::CoverageIndex;

use order::UnitOrder;

use gate::{CacheInvalidationLock, CacheReadGuard};

const DEFAULT_SHARD_COUNT: usize = 64;
const MAX_SHARD_COUNT: usize = 1 << 16;
const COMPILE_GATE_COUNT: usize = 1024;
const DIRECT_LINK_LINE_SHIFT: u32 = 6;
const DIRECT_LINK_LINE_MAX_SPAN: u64 = 8;
const DIRECT_LINK_PAGE_SHIFT: u32 = 12;
const DIRECT_LINK_PAGE_MAX_SPAN: u64 = 4;
const DIRECT_LINK_TIERS: [(usize, usize, usize, usize); 4] = [
    (256, 1024, 2048, 24_576),
    (1024, 16_384, 32_768, 131_072),
    (2048, 131_072, 262_144, 1_048_576),
    (4096, 524_288, 1_048_576, usize::MAX),
];

const _: () = {
    assert!(COMPILE_GATE_COUNT.is_power_of_two());
    let mut i = 0;
    while i < DIRECT_LINK_TIERS.len() {
        assert!(DIRECT_LINK_TIERS[i].0.is_power_of_two());
        assert!(DIRECT_LINK_TIERS[i].1.is_power_of_two());
        assert!(DIRECT_LINK_TIERS[i].2.is_power_of_two());
        i += 1;
    }
};

#[derive(Debug)]
struct DirectLinkTable {
    page_bits: Box<[AtomicU64]>,
    line_bits: Box<[AtomicU64]>,
    key_bits: Box<[AtomicU64]>,
    page_word_mask: usize,
    line_word_mask: usize,
    key_word_mask: usize,
    tier: usize,
}

impl DirectLinkTable {
    fn new(tier: usize) -> Self {
        let (page_words, line_words, key_words, _) = DIRECT_LINK_TIERS[tier];
        Self {
            page_bits: (0..page_words)
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            line_bits: (0..line_words)
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            key_bits: (0..key_words)
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            page_word_mask: page_words - 1,
            line_word_mask: line_words - 1,
            key_word_mask: key_words - 1,
            tier,
        }
    }

    #[inline]
    fn insert_unsync(&mut self, key: CacheKey) {
        let dh = DirectLinkFilter::domain_hash(key.domain);
        let (pw, pm) = DirectLinkFilter::slot(
            dh,
            key.guest_rip >> DIRECT_LINK_PAGE_SHIFT,
            self.page_word_mask,
        );
        let (lw, lm) = DirectLinkFilter::slot(
            dh,
            key.guest_rip >> DIRECT_LINK_LINE_SHIFT,
            self.line_word_mask,
        );
        let (kw, km) = DirectLinkFilter::slot(dh, key.guest_rip, self.key_word_mask);
        *self.page_bits[pw].get_mut() |= pm;
        *self.line_bits[lw].get_mut() |= lm;
        *self.key_bits[kw].get_mut() |= km;
    }

    #[inline]
    fn insert(&self, key: CacheKey) {
        let dh = DirectLinkFilter::domain_hash(key.domain);
        let (pw, pm) = DirectLinkFilter::slot(
            dh,
            key.guest_rip >> DIRECT_LINK_PAGE_SHIFT,
            self.page_word_mask,
        );
        let (lw, lm) = DirectLinkFilter::slot(
            dh,
            key.guest_rip >> DIRECT_LINK_LINE_SHIFT,
            self.line_word_mask,
        );
        let (kw, km) = DirectLinkFilter::slot(dh, key.guest_rip, self.key_word_mask);
        self.page_bits[pw].fetch_or(pm, AtomicOrdering::Relaxed);
        self.line_bits[lw].fetch_or(lm, AtomicOrdering::Relaxed);
        self.key_bits[kw].fetch_or(km, AtomicOrdering::Relaxed);
    }
}

#[derive(Debug)]
struct DirectLinkFilter {
    active: AtomicPtr<DirectLinkTable>,
    entry_count: AtomicUsize,
    grow_threshold: AtomicUsize,
    retired: SpinMutex<Vec<*mut DirectLinkTable>>,
}

unsafe impl Send for DirectLinkFilter {}
unsafe impl Sync for DirectLinkFilter {}

impl Drop for DirectLinkFilter {
    fn drop(&mut self) {
        let active = *self.active.get_mut();
        if !active.is_null() {
            unsafe {
                drop(Box::from_raw(active));
            }
        }
        for ptr in self.retired.lock().drain(..) {
            unsafe {
                drop(Box::from_raw(ptr));
            }
        }
    }
}

impl Default for DirectLinkFilter {
    fn default() -> Self {
        let table = Box::new(DirectLinkTable::new(0));
        Self {
            active: AtomicPtr::new(Box::into_raw(table)),
            entry_count: AtomicUsize::new(0),
            grow_threshold: AtomicUsize::new(DIRECT_LINK_TIERS[0].3),
            retired: SpinMutex::new(Vec::new()),
        }
    }
}

impl DirectLinkFilter {
    #[inline]
    const fn domain_hash(domain: CacheDomain) -> u64 {
        let mut h = domain.backend_profile.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= domain.guest_profile.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= ((domain.environment.value() as u64)
            | ((domain.guest_mode as u64) << 16)
            | ((domain.extent as u64) << 24))
            .wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^ (h >> 30)
    }

    #[inline]
    const fn mix(mut x: u64) -> u64 {
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    #[inline]
    const fn slot(domain_hash: u64, value: u64, word_mask: usize) -> (usize, u64) {
        let mixed = Self::mix(domain_hash ^ value);
        let word = (mixed as usize) & word_mask;
        let b0 = ((mixed >> 32) as u32) & 63;
        let b1 = ((mixed >> 38) as u32) & 63;
        (word, (1_u64 << b0) | (1_u64 << b1))
    }

    #[inline]
    fn active_table(&self) -> &DirectLinkTable {
        unsafe { &*self.active.load(AtomicOrdering::Acquire) }
    }

    #[inline]
    fn insert(&self, key: CacheKey) {
        self.active_table().insert(key);
    }

    fn maybe_grow<I>(&self, added: usize, keys: impl FnOnce() -> I) -> bool
    where
        I: Iterator<Item = CacheKey>,
    {
        if added == 0 {
            return false;
        }
        let next_count = self
            .entry_count
            .load(AtomicOrdering::Relaxed)
            .saturating_add(added);
        self.entry_count.store(next_count, AtomicOrdering::Relaxed);
        if next_count < self.grow_threshold.load(AtomicOrdering::Relaxed) {
            return false;
        }
        self.grow_cold(keys)
    }

    #[cold]
    #[inline(never)]
    fn grow_cold<I>(&self, keys: impl FnOnce() -> I) -> bool
    where
        I: Iterator<Item = CacheKey>,
    {
        let current_ptr = self.active.load(AtomicOrdering::Relaxed);
        let current_tier = unsafe { (*current_ptr).tier };
        let next_tier = current_tier + 1;
        if next_tier >= DIRECT_LINK_TIERS.len() {
            self.grow_threshold
                .store(usize::MAX, AtomicOrdering::Relaxed);
            return false;
        }
        let mut table = Box::new(DirectLinkTable::new(next_tier));
        let mut rebuilt = 0_usize;
        for key in keys() {
            table.insert_unsync(key);
            rebuilt += 1;
        }
        let next_threshold = DIRECT_LINK_TIERS[next_tier].3;
        let new_ptr = Box::into_raw(table);
        let old_ptr = self.active.swap(new_ptr, AtomicOrdering::Release);
        self.retired.lock().push(old_ptr);
        self.entry_count.store(rebuilt, AtomicOrdering::Relaxed);
        self.grow_threshold
            .store(next_threshold, AtomicOrdering::Relaxed);
        true
    }

    fn clear(&self) {
        let table = self.active_table();
        for word in &table.page_bits {
            word.store(0, AtomicOrdering::Relaxed);
        }
        for word in &table.line_bits {
            word.store(0, AtomicOrdering::Relaxed);
        }
        for word in &table.key_bits {
            word.store(0, AtomicOrdering::Relaxed);
        }
        self.entry_count.store(0, AtomicOrdering::Relaxed);
    }

    #[inline]
    fn may_contain_key(&self, key: CacheKey) -> bool {
        let table = self.active_table();
        let dh = Self::domain_hash(key.domain);
        let (pw, pm) = Self::slot(
            dh,
            key.guest_rip >> DIRECT_LINK_PAGE_SHIFT,
            table.page_word_mask,
        );
        if table.page_bits[pw].load(AtomicOrdering::Relaxed) & pm != pm {
            return false;
        }
        let (lw, lm) = Self::slot(
            dh,
            key.guest_rip >> DIRECT_LINK_LINE_SHIFT,
            table.line_word_mask,
        );
        if table.line_bits[lw].load(AtomicOrdering::Relaxed) & lm != lm {
            return false;
        }
        let (kw, km) = Self::slot(dh, key.guest_rip, table.key_word_mask);
        table.key_bits[kw].load(AtomicOrdering::Relaxed) & km == km
    }

    #[inline]
    fn may_contain_range(&self, domain: CacheDomain, start: u64, end: u64) -> bool {
        if start >= end {
            return false;
        }
        let table = self.active_table();
        let dh = Self::domain_hash(domain);
        let first_page = start >> DIRECT_LINK_PAGE_SHIFT;
        let last_page = (end - 1) >> DIRECT_LINK_PAGE_SHIFT;
        if last_page - first_page < DIRECT_LINK_PAGE_MAX_SPAN {
            let mut page = first_page;
            let mut any_page = false;
            loop {
                let (pw, pm) = Self::slot(dh, page, table.page_word_mask);
                if table.page_bits[pw].load(AtomicOrdering::Relaxed) & pm == pm {
                    any_page = true;
                    break;
                }
                if page == last_page {
                    break;
                }
                page += 1;
            }
            if !any_page {
                return false;
            }
        }
        let first_line = start >> DIRECT_LINK_LINE_SHIFT;
        let last_line = (end - 1) >> DIRECT_LINK_LINE_SHIFT;
        if last_line - first_line >= DIRECT_LINK_LINE_MAX_SPAN {
            return true;
        }
        let mut line = first_line;
        loop {
            let (lw, lm) = Self::slot(dh, line, table.line_word_mask);
            if table.line_bits[lw].load(AtomicOrdering::Relaxed) & lm == lm {
                return true;
            }
            if line == last_line {
                return false;
            }
            line += 1;
        }
    }
}

#[derive(Debug)]
#[repr(align(64))]
pub(crate) struct CompileGate {
    lock: ParkingMutex<()>,
    sequence: AtomicUsize,
}

impl CompileGate {
    #[inline]
    const fn new() -> Self {
        Self {
            lock: ParkingMutex::new(()),
            sequence: AtomicUsize::new(0),
        }
    }

    #[must_use]
    #[inline]
    pub(crate) fn sequence(&self) -> usize {
        self.sequence.load(AtomicOrdering::Acquire)
    }

    #[must_use]
    #[inline]
    pub(crate) fn guard(&self) -> CompileGateGuard<'_> {
        CompileGateGuard {
            _guard: self.lock.lock(),
            sequence: &self.sequence,
        }
    }
}

pub(crate) struct CompileGateGuard<'a> {
    _guard: ParkingMutexGuard<'a, ()>,
    sequence: &'a AtomicUsize,
}

impl Drop for CompileGateGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.sequence.fetch_add(1, AtomicOrdering::Release);
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Default)]
pub struct CacheKey {
    pub guest_rip: u64,
    pub domain: CacheDomain,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum EntryCompilePressure {
    None,
    Overlap,
    Fragmented,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct CacheStamp(usize);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CacheConfig {
    pub shard_count: usize,
}

impl Default for CacheConfig {
    #[inline]
    fn default() -> Self {
        Self {
            shard_count: DEFAULT_SHARD_COUNT,
        }
    }
}

impl CacheConfig {
    #[must_use]
    #[inline]
    pub(crate) const fn effective_shard_count(self) -> usize {
        if self.shard_count <= 1 {
            1
        } else if self.shard_count >= MAX_SHARD_COUNT {
            MAX_SHARD_COUNT
        } else {
            self.shard_count.next_power_of_two()
        }
    }
}

impl CacheKey {
    #[must_use]
    #[inline]
    pub(crate) const fn shard_hash(self) -> usize {
        key_hash(self)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CachedEntrypoint {
    pub block: CompiledBlock,
    pub unit_guest_start: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CachedUnit {
    pub domain: CacheDomain,
    pub unit: CompiledUnit,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct CompactUnitEntry {
    guest_start: u64,
    entry_offset: u32,
    chained_entry_offset: u32,
    cache_entry_offset: u32,
    flags: u8,
}

const _: () = assert!(core::mem::size_of::<CompactUnitEntry>() == 24);

impl CompactUnitEntry {
    const DIRECT_LINK_VALID: u8 = 1 << 0;
    const CACHE_ENTRY_VALID: u8 = 1 << 1;

    #[inline]
    fn try_from_block(primary: CompiledBlock, block: CompiledBlock) -> Option<Self> {
        if block.guest_end != primary.guest_end
            || block.code_start != primary.code_start
            || block.code_len_bytes != primary.code_len_bytes
            || block.split_offset != primary.split_offset
            || block.gap_bytes != primary.gap_bytes
            || block.instruction_count != primary.instruction_count
            || block.cut_at_budget != primary.cut_at_budget
        {
            return None;
        }
        let entry_offset = u32::try_from(
            block
                .entry
                .get()
                .get()
                .checked_sub(block.code_start.get().get())?,
        )
        .ok()?;
        let flags = u8::from(block.direct_link_valid) * Self::DIRECT_LINK_VALID
            | u8::from(block.cache_entry_valid) * Self::CACHE_ENTRY_VALID;
        Some(Self {
            guest_start: block.guest_start,
            entry_offset,
            chained_entry_offset: block.chained_entry_offset,
            cache_entry_offset: block.cache_entry_offset,
            flags,
        })
    }

    #[inline]
    fn to_block(self, primary: CompiledBlock) -> CompiledBlock {
        let entry_addr = primary
            .code_start
            .get()
            .get()
            .wrapping_add(u64::from(self.entry_offset));
        let entry = HostBlockId::new(
            NonZeroU64::new(entry_addr)
                .unwrap_or_else(|| unreachable!("compact unit entry address must be non-zero")),
        );
        CompiledBlock {
            guest_start: self.guest_start,
            guest_end: primary.guest_end,
            code_start: primary.code_start,
            entry,
            code_len_bytes: primary.code_len_bytes,
            split_offset: primary.split_offset,
            gap_bytes: primary.gap_bytes,
            instruction_count: primary.instruction_count,
            chained_entry_offset: self.chained_entry_offset,
            direct_link_valid: (self.flags & Self::DIRECT_LINK_VALID) != 0,
            cache_entry_valid: (self.flags & Self::CACHE_ENTRY_VALID) != 0,
            cache_entry_offset: self.cache_entry_offset,
            cut_at_budget: primary.cut_at_budget,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum StoredUnitOverflow {
    Compact {
        entries: Option<Box<[CompactUnitEntry]>>,
        primary_entry_count: u32,
        covered_ranges: Option<Box<[GuestRange]>>,
        code_version: Option<crate::block::CodeVersion>,
        mapped_code: Option<crate::code_owner::MappedCodeOwnership>,
    },
    Full(CompiledUnit),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct StoredUnit {
    code_start: HostBlockId,
    overflow: Option<Box<StoredUnitOverflow>>,
    guest_len: u32,
    code_len_bytes: u32,
    split_offset: u32,
    gap_bytes: u32,
    chained_entry_offset: u32,
    cache_entry_offset: u32,
    instruction_count: u16,
    flags: u8,
}

const _: () = assert!(core::mem::size_of::<StoredUnit>() == 48);

impl StoredUnit {
    const DIRECT_LINK_VALID: u8 = 1 << 0;
    const CACHE_ENTRY_VALID: u8 = 1 << 1;
    const CUT_AT_BUDGET: u8 = 1 << 2;
    const PUSHES_CALLRET: u8 = 1 << 3;
    const ENTRY_VALIDATION: u8 = 1 << 4;

    pub(super) fn from_unit(unit: CompiledUnit) -> Self {
        let primary = unit.primary_block();
        let guest_len = primary
            .guest_end
            .checked_sub(primary.guest_start)
            .and_then(|d| u32::try_from(d).ok());
        let compact_primary = primary.entry == primary.code_start && guest_len.is_some();
        let compact_entries = if compact_primary {
            let entries = unit.entry_blocks();
            if entries.len() <= 1 {
                Some(None)
            } else {
                entries
                    .iter()
                    .copied()
                    .map(|entry| CompactUnitEntry::try_from_block(primary, entry))
                    .collect::<Option<Vec<_>>>()
                    .map(|v| Some(v.into_boxed_slice()))
            }
        } else {
            None
        };
        let Some(compact_entries) = compact_entries else {
            return Self {
                code_start: primary.code_start,
                overflow: Some(Box::new(StoredUnitOverflow::Full(unit))),
                guest_len: 0,
                code_len_bytes: 0,
                split_offset: 0,
                gap_bytes: 0,
                chained_entry_offset: 0,
                cache_entry_offset: 0,
                instruction_count: 0,
                flags: 0,
            };
        };
        let entry_validation = unit.has_entry_validation();
        let (_, _, primary_entry_count, pushes_callret, covered_ranges, code_version, mapped_code) =
            unit.into_raw_parts();
        let needs_overflow = compact_entries.is_some()
            || primary_entry_count != 1
            || covered_ranges.is_some()
            || code_version.is_some()
            || mapped_code.is_some();
        let overflow = needs_overflow.then(|| {
            Box::new(StoredUnitOverflow::Compact {
                entries: compact_entries,
                primary_entry_count,
                covered_ranges,
                code_version,
                mapped_code,
            })
        });
        let flags = u8::from(primary.direct_link_valid) * Self::DIRECT_LINK_VALID
            | u8::from(primary.cache_entry_valid) * Self::CACHE_ENTRY_VALID
            | u8::from(primary.cut_at_budget) * Self::CUT_AT_BUDGET
            | u8::from(pushes_callret) * Self::PUSHES_CALLRET
            | u8::from(entry_validation) * Self::ENTRY_VALIDATION;
        Self {
            code_start: primary.code_start,
            overflow,
            guest_len: guest_len.unwrap_or(0),
            code_len_bytes: primary.code_len_bytes,
            split_offset: primary.split_offset,
            gap_bytes: primary.gap_bytes,
            chained_entry_offset: primary.chained_entry_offset,
            cache_entry_offset: primary.cache_entry_offset,
            instruction_count: primary.instruction_count,
            flags,
        }
    }

    #[inline]
    fn primary_block(&self, guest_start: u64) -> CompiledBlock {
        if let Some(StoredUnitOverflow::Full(unit)) = self.overflow.as_deref() {
            return unit.primary_block();
        }
        CompiledBlock {
            guest_start,
            guest_end: guest_start.wrapping_add(u64::from(self.guest_len)),
            code_start: self.code_start,
            entry: self.code_start,
            code_len_bytes: self.code_len_bytes,
            split_offset: self.split_offset,
            gap_bytes: self.gap_bytes,
            instruction_count: self.instruction_count,
            chained_entry_offset: self.chained_entry_offset,
            direct_link_valid: (self.flags & Self::DIRECT_LINK_VALID) != 0,
            cache_entry_valid: (self.flags & Self::CACHE_ENTRY_VALID) != 0,
            cache_entry_offset: self.cache_entry_offset,
            cut_at_budget: (self.flags & Self::CUT_AT_BUDGET) != 0,
        }
    }

    #[inline]
    fn entry_count(&self) -> usize {
        match self.overflow.as_deref() {
            None => 1,
            Some(StoredUnitOverflow::Compact { entries, .. }) => {
                entries.as_ref().map_or(1, |entries| entries.len())
            }
            Some(StoredUnitOverflow::Full(unit)) => unit.entry_blocks().len(),
        }
    }

    #[inline]
    fn primary_entry_count(&self) -> usize {
        match self.overflow.as_deref() {
            None => 1,
            Some(StoredUnitOverflow::Compact {
                primary_entry_count,
                ..
            }) => *primary_entry_count as usize,
            Some(StoredUnitOverflow::Full(unit)) => unit.primary_entries().len(),
        }
    }

    fn is_unit_preferred_over(&self, guest_start: u64, candidate: &CompiledUnit) -> bool {
        let existing_entries = self.entry_count();
        let candidate_entries = candidate.entry_blocks().len();
        if candidate_entries != existing_entries {
            return candidate_entries > existing_entries;
        }
        candidate
            .primary_block()
            .is_preferred_entry_over(self.primary_block(guest_start))
    }

    fn for_each_direct_link_rip(&self, guest_start: u64, mut f: impl FnMut(u64)) {
        match self.overflow.as_deref() {
            Some(StoredUnitOverflow::Full(unit)) => {
                for entry in unit.primary_entries() {
                    if entry.is_direct_link_target() {
                        f(entry.guest_start);
                    }
                }
            }
            Some(StoredUnitOverflow::Compact {
                entries: Some(entries),
                primary_entry_count,
                ..
            }) => {
                let primary = self.primary_block(guest_start);
                for entry in &entries[..(*primary_entry_count as usize).min(entries.len())] {
                    let block = entry.to_block(primary);
                    if block.is_direct_link_target() {
                        f(block.guest_start);
                    }
                }
            }
            _ => {
                let primary = self.primary_block(guest_start);
                if primary.is_direct_link_target() {
                    f(primary.guest_start);
                }
            }
        }
    }

    fn into_unit(self, guest_start: u64) -> CompiledUnit {
        let primary = self.primary_block(guest_start);
        let pushes_callret = (self.flags & Self::PUSHES_CALLRET) != 0;
        match self.overflow.map(|b| *b) {
            None => {
                CompiledUnit::from_raw_parts(primary, None, 1, pushes_callret, None, None, None)
            }
            Some(StoredUnitOverflow::Full(unit)) => return unit,
            Some(StoredUnitOverflow::Compact {
                entries,
                primary_entry_count,
                covered_ranges,
                code_version,
                mapped_code,
            }) => {
                let entries = entries.map(|compact| {
                    compact
                        .iter()
                        .map(|entry| entry.to_block(primary))
                        .collect::<Vec<_>>()
                        .into_boxed_slice()
                });
                CompiledUnit::from_raw_parts(
                    primary,
                    entries,
                    primary_entry_count,
                    pushes_callret,
                    covered_ranges,
                    code_version,
                    mapped_code,
                )
            }
        }
        .with_entry_validation((self.flags & Self::ENTRY_VALIDATION) != 0)
    }

    #[must_use]
    #[inline]
    fn into_cached(self, domain: CacheDomain, guest_start: u64) -> CachedUnit {
        CachedUnit {
            domain,
            unit: self.into_unit(guest_start),
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Default)]
pub(super) struct CompactCacheKey {
    pub(super) guest_rip: u64,
    pub(super) domain_id: u32,
}

const _: () = assert!(core::mem::size_of::<CompactCacheKey>() == 16);

#[derive(Debug)]
struct DomainTable {
    first_ready: AtomicBool,
    first: UnsafeCell<CacheDomain>,
    all: RwLock<Vec<CacheDomain>>,
}

unsafe impl Send for DomainTable {}
unsafe impl Sync for DomainTable {}

impl Default for DomainTable {
    fn default() -> Self {
        Self {
            first_ready: AtomicBool::new(false),
            first: UnsafeCell::new(CacheDomain::default()),
            all: RwLock::new(Vec::new()),
        }
    }
}

impl DomainTable {
    #[inline]
    fn lookup(&self, domain: CacheDomain) -> Option<u32> {
        if self.first_ready.load(AtomicOrdering::Acquire) {
            if unsafe { *self.first.get() } == domain {
                return Some(0);
            }
        }
        let all = self.all.read();
        all.iter()
            .position(|&candidate| candidate == domain)
            .and_then(|idx| u32::try_from(idx).ok())
    }

    #[inline]
    fn intern(&self, domain: CacheDomain) -> u32 {
        if let Some(id) = self.lookup(domain) {
            return id;
        }
        let mut all = self.all.write();
        if let Some(idx) = all.iter().position(|&candidate| candidate == domain) {
            return idx as u32;
        }
        let id = u32::try_from(all.len()).unwrap_or_else(|_| panic!("too many cache domains"));
        all.push(domain);
        if id == 0 {
            unsafe {
                *self.first.get() = domain;
            }
            self.first_ready.store(true, AtomicOrdering::Release);
        }
        id
    }

    #[inline]
    fn get(&self, domain_id: u32) -> CacheDomain {
        if domain_id == 0 && self.first_ready.load(AtomicOrdering::Acquire) {
            return unsafe { *self.first.get() };
        }
        self.all.read()[domain_id as usize]
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct CompactEntrypoint {
    guest_start: u64,
    code_start: HostBlockId,
    guest_len: u32,
    entry_offset: u32,
    code_len_bytes: u32,
    split_offset: u32,
    gap_bytes: u32,
    chained_entry_offset: u32,
    cache_entry_offset: u32,
    unit_guest_delta: i32,
    instruction_count: u16,
    flags: u8,
}

const _: () = assert!(core::mem::size_of::<CompactEntrypoint>() == 56);

impl CompactEntrypoint {
    const DIRECT_LINK_VALID: u8 = 1 << 0;
    const CACHE_ENTRY_VALID: u8 = 1 << 1;
    const CUT_AT_BUDGET: u8 = 1 << 2;

    #[inline]
    fn try_from_entry(entry: CachedEntrypoint) -> Option<Self> {
        let block = entry.block;
        let guest_len = u32::try_from(block.guest_end.checked_sub(block.guest_start)?).ok()?;
        let entry_offset = u32::try_from(
            block
                .entry
                .get()
                .get()
                .checked_sub(block.code_start.get().get())?,
        )
        .ok()?;
        let unit_guest_delta =
            i32::try_from(entry.unit_guest_start.wrapping_sub(block.guest_start) as i64).ok()?;
        let flags = u8::from(block.direct_link_valid) * Self::DIRECT_LINK_VALID
            | u8::from(block.cache_entry_valid) * Self::CACHE_ENTRY_VALID
            | u8::from(block.cut_at_budget) * Self::CUT_AT_BUDGET;
        Some(Self {
            guest_start: block.guest_start,
            code_start: block.code_start,
            guest_len,
            entry_offset,
            code_len_bytes: block.code_len_bytes,
            split_offset: block.split_offset,
            gap_bytes: block.gap_bytes,
            chained_entry_offset: block.chained_entry_offset,
            cache_entry_offset: block.cache_entry_offset,
            unit_guest_delta,
            instruction_count: block.instruction_count,
            flags,
        })
    }

    #[inline]
    fn to_entry(self) -> CachedEntrypoint {
        let entry_addr = self
            .code_start
            .get()
            .get()
            .wrapping_add(u64::from(self.entry_offset));
        let entry = HostBlockId::new(
            NonZeroU64::new(entry_addr)
                .unwrap_or_else(|| unreachable!("compact entry address must be non-zero")),
        );
        CachedEntrypoint {
            block: CompiledBlock {
                guest_start: self.guest_start,
                guest_end: self.guest_start.wrapping_add(u64::from(self.guest_len)),
                code_start: self.code_start,
                entry,
                code_len_bytes: self.code_len_bytes,
                split_offset: self.split_offset,
                gap_bytes: self.gap_bytes,
                instruction_count: self.instruction_count,
                chained_entry_offset: self.chained_entry_offset,
                direct_link_valid: (self.flags & Self::DIRECT_LINK_VALID) != 0,
                cache_entry_valid: (self.flags & Self::CACHE_ENTRY_VALID) != 0,
                cache_entry_offset: self.cache_entry_offset,
                cut_at_budget: (self.flags & Self::CUT_AT_BUDGET) != 0,
            },
            unit_guest_start: self
                .guest_start
                .wrapping_add(i64::from(self.unit_guest_delta) as u64),
        }
    }

    #[inline]
    fn unit_guest_start(self) -> u64 {
        self.guest_start
            .wrapping_add(i64::from(self.unit_guest_delta) as u64)
    }
}

#[derive(Debug, Default)]
struct CacheShard {
    entries: HashMap<CompactCacheKey, CachedEntries>,
}

impl CacheShard {
    fn insert(&mut self, key: CompactCacheKey, entry: CachedEntrypoint) {
        match self.entries.entry(key) {
            hashbrown::hash_map::Entry::Occupied(mut entries) => entries.get_mut().push(entry),
            hashbrown::hash_map::Entry::Vacant(entries) => {
                entries.insert(CachedEntries::from_one(entry));
            }
        }
    }

    fn remove_unit(&mut self, key: CompactCacheKey, unit_guest_start: u64) {
        if let hashbrown::hash_map::Entry::Occupied(mut entries) = self.entries.entry(key)
            && entries.get_mut().remove_unit(unit_guest_start)
        {
            entries.remove();
        }
    }
}

#[derive(Debug)]
enum CachedEntries {
    One(CompactEntrypoint),
    Multiple(Box<[CachedEntrypoint]>),
}

const _: () = assert!(core::mem::size_of::<CachedEntries>() == 56);

impl CachedEntries {
    #[inline]
    fn from_one(entry: CachedEntrypoint) -> Self {
        match CompactEntrypoint::try_from_entry(entry) {
            Some(compact) => Self::One(compact),
            None => Self::Multiple(alloc::vec![entry].into_boxed_slice()),
        }
    }

    #[inline]
    fn with_slice<R>(&self, f: impl FnOnce(&[CachedEntrypoint]) -> R) -> R {
        match self {
            Self::One(entry) => {
                let expanded = entry.to_entry();
                f(core::slice::from_ref(&expanded))
            }
            Self::Multiple(entries) => f(entries),
        }
    }

    #[cfg(test)]
    fn to_vec(&self) -> Vec<CachedEntrypoint> {
        self.with_slice(|slice| slice.to_vec())
    }

    fn push(&mut self, entry: CachedEntrypoint) {
        match self {
            Self::One(first) => {
                let expanded = first.to_entry();
                *self = Self::Multiple(alloc::vec![expanded, entry].into_boxed_slice());
            }
            Self::Multiple(entries) => {
                let mut next = Vec::with_capacity(entries.len() + 1);
                next.extend_from_slice(entries);
                next.push(entry);
                *entries = next.into_boxed_slice();
            }
        }
    }

    fn remove_unit(&mut self, unit_guest_start: u64) -> bool {
        match self {
            Self::One(entry) => entry.unit_guest_start() == unit_guest_start,
            Self::Multiple(entries) => {
                if !entries
                    .iter()
                    .any(|entry| entry.unit_guest_start == unit_guest_start)
                {
                    return false;
                }
                let remaining: Vec<CachedEntrypoint> = entries
                    .iter()
                    .copied()
                    .filter(|entry| entry.unit_guest_start != unit_guest_start)
                    .collect();
                match remaining.as_slice() {
                    [] => true,
                    [entry] => {
                        *self = Self::from_one(*entry);
                        false
                    }
                    _ => {
                        *entries = remaining.into_boxed_slice();
                        false
                    }
                }
            }
        }
    }
}

#[repr(align(64))]
#[derive(Debug)]
struct CacheShardSlot {
    lock: RwLock<CacheShard>,
    version: AtomicUsize,
}

impl Default for CacheShardSlot {
    fn default() -> Self {
        Self {
            lock: RwLock::new(CacheShard::default()),
            version: AtomicUsize::new(0),
        }
    }
}

impl CacheShardSlot {
    fn lookup_stamped(
        &self,
        key: CacheKey,
        compact: CompactCacheKey,
        select: impl FnOnce(CacheKey, &[CachedEntrypoint]) -> Option<CachedEntrypoint>,
    ) -> (Option<CachedEntrypoint>, CacheStamp) {
        let shard = self.lock.read();
        let entry = shard
            .entries
            .get(&compact)
            .and_then(|entries| entries.with_slice(|slice| select(key, slice)));
        let stamp = CacheStamp(self.version.load(AtomicOrdering::Relaxed));
        (entry, stamp)
    }

    fn update_entries(&self, update: impl FnOnce(&mut CacheShard)) {
        let mut shard = self.lock.write();
        update(&mut shard);
        self.version.fetch_add(1, AtomicOrdering::Release);
    }

    fn insert(&self, key: CompactCacheKey, entry: CachedEntrypoint) {
        self.update_entries(|shard| shard.insert(key, entry));
    }

    fn remove_unit(&self, key: CompactCacheKey, unit_guest_start: u64) {
        self.update_entries(|shard| shard.remove_unit(key, unit_guest_start));
    }

    fn clear(&self) {
        self.update_entries(|shard| shard.entries.clear());
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct PublishUnitResult {
    pub primary: CachedEntrypoint,
    pub inserted: bool,
    pub(crate) stamp: CacheStamp,
}

#[derive(Debug)]
pub struct BlockCache {
    invalidation_lock: CacheInvalidationLock,
    publish_lock: ParkingMutex<()>,
    compile_gates: Box<[CompileGate]>,
    domains: DomainTable,
    shards: Vec<CacheShardSlot>,
    shard_mask: usize,
    direct_link_filter: DirectLinkFilter,
    track_unit_order: bool,
    unit_count: AtomicUsize,
    units: SpinMutex<HashMap<CompactCacheKey, StoredUnit>>,
    unit_order: SpinMutex<UnitOrder>,
    coverage: SpinMutex<CoverageIndex>,
}

pub(crate) struct LinkSnapshot<'a> {
    cache: &'a BlockCache,
    _guard: CacheReadGuard<'a>,
}

impl LinkSnapshot<'_> {
    #[must_use]
    #[inline]
    pub(crate) fn lookup_direct_link_target(&self, key: CacheKey) -> Option<CachedEntrypoint> {
        self.cache.lookup_direct_link_target(key)
    }
}

impl BlockCache {
    #[must_use]
    #[inline]
    pub fn new(config: CacheConfig) -> Self {
        Self::new_with_unit_order(config, true)
    }

    #[must_use]
    pub(crate) fn new_with_unit_order(config: CacheConfig, track_unit_order: bool) -> Self {
        let shard_count = config.effective_shard_count();
        let shards = (0..shard_count)
            .map(|_| CacheShardSlot::default())
            .collect();
        let compile_gates = (0..COMPILE_GATE_COUNT)
            .map(|_| CompileGate::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            invalidation_lock: CacheInvalidationLock::default(),
            publish_lock: ParkingMutex::new(()),
            compile_gates,
            domains: DomainTable::default(),
            shards,
            shard_mask: shard_count - 1,
            direct_link_filter: DirectLinkFilter::default(),
            track_unit_order,
            unit_count: AtomicUsize::new(0),
            units: SpinMutex::new(HashMap::new()),
            unit_order: SpinMutex::new(UnitOrder::default()),
            coverage: SpinMutex::new(CoverageIndex::default()),
        }
    }

    #[must_use]
    #[inline]
    pub(crate) fn read_guard(&self) -> CacheReadGuard<'_> {
        self.invalidation_lock.read()
    }

    #[must_use]
    #[inline]
    pub(crate) fn generation(&self) -> usize {
        self.invalidation_lock.generation()
    }

    #[must_use]
    #[inline]
    pub(crate) fn compile_gate(&self, key: CacheKey) -> &CompileGate {
        &self.compile_gates[key.shard_hash() & (COMPILE_GATE_COUNT - 1)]
    }

    #[must_use]
    #[inline]
    pub(crate) fn unit_count(&self) -> usize {
        self.unit_count.load(AtomicOrdering::Acquire)
    }

    #[must_use]
    pub(crate) fn link_snapshot(&self) -> LinkSnapshot<'_> {
        LinkSnapshot {
            cache: self,
            _guard: self.invalidation_lock.read(),
        }
    }

    #[must_use]
    #[inline]
    pub fn lookup(&self, key: CacheKey) -> Option<CachedEntrypoint> {
        self.lookup_stamped(key).0
    }

    #[must_use]
    pub(crate) fn lookup_stamped(&self, key: CacheKey) -> (Option<CachedEntrypoint>, CacheStamp) {
        let slot = &self.shards[self.shard_index(key)];
        if let Some(domain_id) = self.domains.lookup(key.domain) {
            return slot.lookup_stamped(
                key,
                CompactCacheKey {
                    guest_rip: key.guest_rip,
                    domain_id,
                },
                preferred_lookup_entry,
            );
        }
        let shard = slot.lock.read();
        let entry = self.domains.lookup(key.domain).and_then(|domain_id| {
            shard
                .entries
                .get(&CompactCacheKey {
                    guest_rip: key.guest_rip,
                    domain_id,
                })
                .and_then(|entries| entries.with_slice(|slice| preferred_lookup_entry(key, slice)))
        });
        let stamp = CacheStamp(slot.version.load(AtomicOrdering::Relaxed));
        (entry, stamp)
    }

    #[must_use]
    #[inline]
    pub(crate) fn stamp_is_current(&self, key: CacheKey, stamp: CacheStamp) -> bool {
        self.shards[self.shard_index(key)]
            .version
            .load(AtomicOrdering::Acquire)
            == stamp.0
    }

    #[must_use]
    pub fn lookup_direct_link_target(&self, key: CacheKey) -> Option<CachedEntrypoint> {
        self.lookup_direct_link_target_stamped(key).0
    }

    #[must_use]
    #[inline]
    pub(crate) fn may_have_direct_link_in_range(
        &self,
        domain: CacheDomain,
        start: u64,
        end: u64,
    ) -> bool {
        self.direct_link_filter
            .may_contain_range(domain, start, end)
    }

    #[must_use]
    pub(crate) fn has_direct_link_target_hint(&self, key: CacheKey) -> bool {
        if !self.direct_link_filter.may_contain_key(key) {
            return false;
        }
        let Some(domain_id) = self.domains.lookup(key.domain) else {
            return false;
        };
        let compact = CompactCacheKey {
            guest_rip: key.guest_rip,
            domain_id,
        };
        let shard = self.shards[self.shard_index(key)].lock.read();
        shard.entries.get(&compact).is_some_and(|entries| {
            entries.with_slice(|slice| {
                slice.iter().any(|entry| {
                    entry.block.guest_start == key.guest_rip && entry.block.is_direct_link_target()
                })
            })
        })
    }

    #[must_use]
    pub(crate) fn lookup_direct_link_target_stamped(
        &self,
        key: CacheKey,
    ) -> (Option<CachedEntrypoint>, CacheStamp) {
        let slot = &self.shards[self.shard_index(key)];
        if let Some(domain_id) = self.domains.lookup(key.domain) {
            return slot.lookup_stamped(
                key,
                CompactCacheKey {
                    guest_rip: key.guest_rip,
                    domain_id,
                },
                preferred_direct_link_entry,
            );
        }
        let shard = slot.lock.read();
        let entry = self.domains.lookup(key.domain).and_then(|domain_id| {
            shard
                .entries
                .get(&CompactCacheKey {
                    guest_rip: key.guest_rip,
                    domain_id,
                })
                .and_then(|entries| {
                    entries.with_slice(|slice| preferred_direct_link_entry(key, slice))
                })
        });
        let stamp = CacheStamp(slot.version.load(AtomicOrdering::Relaxed));
        (entry, stamp)
    }

    #[must_use]
    pub(crate) fn lookup_with_direct_link_target(
        &self,
        key: CacheKey,
    ) -> (Option<CachedEntrypoint>, Option<CachedEntrypoint>) {
        let Some(domain_id) = self.domains.lookup(key.domain) else {
            return (None, None);
        };
        let compact = CompactCacheKey {
            guest_rip: key.guest_rip,
            domain_id,
        };
        let shard = self.shards[self.shard_index(key)].lock.read();
        shard.entries.get(&compact).map_or((None, None), |entries| {
            entries.with_slice(|slice| preferred_entries(key, slice))
        })
    }

    pub(crate) fn lookup_preferred_existing_candidate(
        &self,
        domain: CacheDomain,
        guest_start: u64,
        guest_end: u64,
        primary_entry_count: usize,
        instruction_count: u16,
        cut_at_budget: bool,
    ) -> Option<CachedEntrypoint> {
        let key = CacheKey {
            guest_rip: guest_start,
            domain,
        };
        self.lookup(key)?;

        let _publish = self.publish_lock.lock();
        let existing_primary = self.lookup_locked(key)?;
        if existing_primary.unit_guest_start != guest_start {
            return None;
        }
        let domain_id = self.domains.lookup(domain)?;

        let units = self.units.lock();
        let existing_key = CompactCacheKey {
            guest_rip: existing_primary.unit_guest_start,
            domain_id,
        };
        let existing = units.get(&existing_key)?;
        let existing_entry_count = existing.entry_count();
        if primary_entry_count != existing_entry_count {
            return (primary_entry_count <= existing_entry_count).then_some(existing_primary);
        }
        (!EntryQuality::new(guest_start, guest_end, instruction_count, cut_at_budget)
            .is_preferred_over(
                existing
                    .primary_block(existing_key.guest_rip)
                    .entry_quality(),
            ))
        .then_some(existing_primary)
    }

    #[cfg(test)]
    #[must_use]
    pub fn publish_unit(
        &self,
        domain: CacheDomain,
        unit: CompiledUnit,
    ) -> (PublishUnitResult, Vec<CachedUnit>) {
        self.publish_unit_with(domain, unit, |_| {}, |_| {})
    }

    #[cfg(test)]
    pub(crate) fn publish_unit_with(
        &self,
        domain: CacheDomain,
        unit: CompiledUnit,
        on_retire: impl FnMut(&CachedUnit),
        before_visible: impl FnMut(&CompiledUnit),
    ) -> (PublishUnitResult, Vec<CachedUnit>) {
        self.publish_unit_inner(domain, unit, None, on_retire, before_visible)
            .unwrap_or_else(|| unreachable!("unconditional publication cannot be invalidated"))
    }

    pub(crate) fn publish_unit_with_generation(
        &self,
        domain: CacheDomain,
        unit: CompiledUnit,
        generation: usize,
        on_retire: impl FnMut(&CachedUnit),
        before_visible: impl FnMut(&CompiledUnit),
    ) -> Option<(PublishUnitResult, Vec<CachedUnit>)> {
        self.publish_unit_inner(domain, unit, Some(generation), on_retire, before_visible)
    }

    fn publish_unit_inner(
        &self,
        domain: CacheDomain,
        unit: CompiledUnit,
        generation: Option<usize>,
        mut on_retire: impl FnMut(&CachedUnit),
        mut before_visible: impl FnMut(&CompiledUnit),
    ) -> Option<(PublishUnitResult, Vec<CachedUnit>)> {
        let _publish = self.publish_lock.lock();
        if generation.is_some_and(|generation| self.generation() != generation) {
            return None;
        }
        let domain_id = self.domains.intern(domain);
        let primary_key = CacheKey {
            guest_rip: unit.guest_start(),
            domain,
        };
        let primary_compact = CompactCacheKey {
            guest_rip: unit.guest_start(),
            domain_id,
        };

        let mut units = self.units.lock();
        let (existing_primary, existing_stamp) = self.lookup_stamped(primary_key);
        if let Some(existing_primary) = existing_primary
            && existing_primary.unit_guest_start == unit.guest_start()
        {
            let existing_unit_key = CompactCacheKey {
                guest_rip: existing_primary.unit_guest_start,
                domain_id,
            };
            if let Some(existing_unit) = units.get(&existing_unit_key) {
                if !existing_unit.is_unit_preferred_over(existing_unit_key.guest_rip, &unit) {
                    return Some((
                        PublishUnitResult {
                            primary: existing_primary,
                            inserted: false,
                            stamp: existing_stamp,
                        },
                        Vec::new(),
                    ));
                }
            }
        }

        let new_unit_guest_start = unit.guest_start();
        let new_unit_key = primary_compact;
        let unit_entries = unit.primary_entries();
        let first_entry = unit_entries[0];
        let entries = if unit_entries.len() == 1 {
            Cow::Borrowed(core::slice::from_ref(&first_entry))
        } else {
            Cow::Owned(unit_entries.to_vec())
        };
        let mut retired_starts = Vec::<CompactCacheKey>::new();
        if units.contains_key(&new_unit_key) {
            retired_starts.push(new_unit_key);
        }

        let consider_new_entry =
            |new_entry: CompiledBlock, retired_keys: &mut Vec<CompactCacheKey>| {
                let key = CacheKey {
                    guest_rip: new_entry.guest_start,
                    domain,
                };
                let compact = CompactCacheKey {
                    guest_rip: new_entry.guest_start,
                    domain_id,
                };
                let shard = self.shards[self.shard_index(key)].lock.read();
                let Some(entries) = shard.entries.get(&compact) else {
                    return;
                };
                entries.with_slice(|slice| {
                    for existing in slice {
                        let existing_unit_key = CompactCacheKey {
                            guest_rip: existing.unit_guest_start,
                            domain_id,
                        };
                        if existing_unit_key == new_unit_key
                            || retired_keys.contains(&existing_unit_key)
                        {
                            continue;
                        }
                        let existing_is_standalone = units
                            .get(&existing_unit_key)
                            .is_some_and(|record| record.primary_entry_count() == 1);
                        if existing_is_standalone
                            && new_unit_guest_start <= existing.unit_guest_start
                            && new_entry.is_preferred_entry_over(existing.block)
                        {
                            retired_keys.push(existing_unit_key);
                        }
                    }
                });
            };
        for &entry in entries.as_ref() {
            consider_new_entry(entry, &mut retired_starts);
        }

        let mut retired_units = Vec::new();
        for unit_key in retired_starts {
            if let Some(retired) = self.remove_unit_locked(&mut units, unit_key) {
                retired_units.push(retired);
            }
        }
        let primary = CachedEntrypoint {
            block: unit.primary_block(),
            unit_guest_start: unit.guest_start(),
        };
        let unit_guest_start = unit.guest_start();
        let unit_key = primary_compact;
        drop(units);

        before_visible(&unit);

        for retired in &retired_units {
            on_retire(retired);
        }

        let mut order = self.track_unit_order.then(|| self.unit_order.lock());
        let publication = order.as_mut().map_or(0, |order| order.next_publication());
        let mut units = self.units.lock();
        self.insert_cover_records_for_unit(domain, &unit);
        units.insert(unit_key, StoredUnit::from_unit(unit));
        self.unit_count.store(units.len(), AtomicOrdering::Release);
        if let Some(order) = order.as_mut() {
            order.record(unit_key, publication, &units);
        }
        let new_direct_links = entries
            .as_ref()
            .iter()
            .filter(|entry| entry.is_direct_link_target())
            .count();
        let rebuilt_filter = self.direct_link_filter.maybe_grow(new_direct_links, || {
            let mut keys = Vec::new();
            for (&key, record) in units.iter() {
                let d = self.domains.get(key.domain_id);
                record.for_each_direct_link_rip(key.guest_rip, |guest_rip| {
                    keys.push(CacheKey {
                        guest_rip,
                        domain: d,
                    });
                });
            }
            keys.into_iter()
        });
        drop(units);
        drop(order);

        let publish_entry = |entry: CompiledBlock| {
            let key = CacheKey {
                guest_rip: entry.guest_start,
                domain,
            };
            let compact = CompactCacheKey {
                guest_rip: entry.guest_start,
                domain_id,
            };
            if !rebuilt_filter && entry.is_direct_link_target() {
                self.direct_link_filter.insert(key);
            }
            let slot = &self.shards[self.shard_index(key)];
            let cached = CachedEntrypoint {
                block: entry,
                unit_guest_start,
            };
            slot.insert(compact, cached);
        };
        for &entry in entries.as_ref() {
            publish_entry(entry);
        }
        let primary_stamp = CacheStamp(
            self.shards[self.shard_index(primary_key)]
                .version
                .load(AtomicOrdering::Relaxed),
        );

        Some((
            PublishUnitResult {
                primary,
                inserted: true,
                stamp: primary_stamp,
            },
            retired_units,
        ))
    }

    #[cfg(test)]
    #[must_use]
    pub fn remove_unit_for_entry(&self, key: CacheKey) -> Option<CachedUnit> {
        let _publish = self.publish_lock.lock();
        let entry = self.lookup_locked(key)?;
        let domain_id = self.domains.lookup(key.domain)?;
        let mut units = self.units.lock();
        self.remove_unit_locked(
            &mut units,
            CompactCacheKey {
                guest_rip: entry.unit_guest_start,
                domain_id,
            },
        )
    }

    #[cfg(test)]
    pub fn invalidate_all_with(&self, on_removed: impl FnMut(CachedUnit)) -> usize {
        self.invalidate_all_and_then(on_removed, || {})
    }

    pub(crate) fn invalidate_all_and_then(
        &self,
        mut on_removed: impl FnMut(CachedUnit),
        after_removed: impl FnOnce(),
    ) -> usize {
        let _invalidation = self.invalidation_lock.invalidation();
        let _publish = self.publish_lock.lock();

        let retired_units = {
            let mut units = self.units.lock();
            let retired = units
                .drain()
                .map(|(key, record)| {
                    record.into_cached(self.domains.get(key.domain_id), key.guest_rip)
                })
                .collect::<Vec<_>>();
            self.unit_count.store(0, AtomicOrdering::Release);
            retired
        };

        for shard in &self.shards {
            shard.clear();
        }
        self.direct_link_filter.clear();
        self.unit_order.lock().clear();
        self.coverage.lock().clear();
        let removed = retired_units.len();
        for unit in retired_units {
            on_removed(unit);
        }
        after_removed();
        drop(_invalidation);
        removed
    }

    pub(crate) fn evict_oldest_to_with(
        &self,
        target_count: usize,
        mut on_removed: impl FnMut(CachedUnit),
    ) -> usize {
        if !self.track_unit_order {
            return 0;
        }
        let _invalidation = self.invalidation_lock.invalidation();
        let _publish = self.publish_lock.lock();
        let mut order = self.unit_order.lock();
        let mut units = self.units.lock();
        let mut retired_units = Vec::with_capacity(units.len().saturating_sub(target_count));

        while units.len() > target_count {
            let Some(unit_key) = order.pop_current(&units) else {
                break;
            };
            if let Some(unit) = self.remove_unit_locked(&mut units, unit_key) {
                retired_units.push(unit);
            }
        }
        drop(units);
        drop(order);

        let removed = retired_units.len();
        for unit in retired_units {
            on_removed(unit);
        }
        drop(_invalidation);
        removed
    }

    #[cfg(test)]
    pub fn invalidate_guest_range_with(
        &self,
        start: u64,
        end: u64,
        on_removed: impl FnMut(CachedUnit),
    ) -> usize {
        self.invalidate_guest_range_and_then(start, end, on_removed, || {})
    }

    #[cfg(test)]
    fn invalidate_guest_range_and_then(
        &self,
        start: u64,
        end: u64,
        on_removed: impl FnMut(CachedUnit),
        after_removed: impl FnOnce(),
    ) -> usize {
        if start >= end {
            after_removed();
            return 0;
        }
        let range = GuestRange { start, end };
        if self.advance_generation_if_uncovered(range) {
            after_removed();
            return 0;
        }
        self.invalidate_selected_guest_ranges_and_then(
            || alloc::vec![range],
            on_removed,
            after_removed,
        )
    }

    #[cfg(test)]
    fn invalidate_selected_guest_ranges_and_then(
        &self,
        select_ranges: impl FnOnce() -> Vec<GuestRange>,
        mut on_removed: impl FnMut(CachedUnit),
        after_removed: impl FnOnce(),
    ) -> usize {
        let (retired, (), _) =
            self.detach_selected_guest_ranges(select_ranges, |_| {}, |_, _| after_removed());
        let removed = retired.len();
        for unit in retired {
            on_removed(unit);
        }
        removed
    }

    pub(crate) fn detach_selected_guest_ranges<R>(
        &self,
        select_ranges: impl FnOnce() -> Vec<GuestRange>,
        mut on_detached: impl FnMut(&CompiledUnit),
        after_detached: impl FnOnce(&[GuestRange], &[CachedUnit]) -> R,
    ) -> (Vec<CachedUnit>, R, usize) {
        let _invalidation = self.invalidation_lock.invalidation();
        let _publish = self.publish_lock.lock();
        let next_generation = self.generation().wrapping_add(1);
        let ranges = select_ranges();
        if ranges.is_empty() {
            let retired = Vec::new();
            let result = after_detached(&ranges, &retired);
            drop(_invalidation);
            return (retired, result, next_generation);
        }

        let retired_keys = self.unit_keys_intersecting_ranges(&ranges);
        let mut units = self.units.lock();

        let mut retired_units = Vec::new();
        for unit_key in retired_keys {
            let Some(domain_id) = self.domains.lookup(unit_key.domain) else {
                continue;
            };
            let compact = CompactCacheKey {
                guest_rip: unit_key.guest_rip,
                domain_id,
            };
            if let Some(unit) = self.remove_unit_locked(&mut units, compact) {
                retired_units.push(unit);
            }
        }
        drop(units);
        self.remove_interior_records_covered_by(&ranges);

        for unit in &retired_units {
            on_detached(&unit.unit);
        }
        let result = after_detached(&ranges, &retired_units);
        drop(_invalidation);
        (retired_units, result, next_generation)
    }

    #[cfg(test)]
    fn advance_generation_if_uncovered(&self, range: GuestRange) -> bool {
        let _read = self.invalidation_lock.read();
        let _publish = self.publish_lock.lock();
        if self.coverage.lock().intersects_range(range) {
            return false;
        }

        self.remove_interior_records_covered_by(core::slice::from_ref(&range));
        self.invalidation_lock.advance_generation();
        true
    }

    #[must_use]
    #[inline]
    fn shard_index(&self, key: CacheKey) -> usize {
        key.shard_hash() & self.shard_mask
    }

    #[must_use]
    #[inline]
    fn lookup_locked(&self, key: CacheKey) -> Option<CachedEntrypoint> {
        let domain_id = self.domains.lookup(key.domain)?;
        let compact = CompactCacheKey {
            guest_rip: key.guest_rip,
            domain_id,
        };
        let shard = self.shards[self.shard_index(key)].lock.read();
        shard
            .entries
            .get(&compact)
            .and_then(|entries| entries.with_slice(|slice| preferred_lookup_entry(key, slice)))
    }

    #[must_use]
    #[cfg(test)]
    pub fn find_covering_unit_start(&self, domain: CacheDomain, guest_rip: u64) -> Option<u64> {
        self.coverage
            .lock()
            .find_covering_unit_start(domain, guest_rip)
    }

    #[cfg(test)]
    fn covering_primary_for_rip(
        &self,
        domain: CacheDomain,
        guest_rip: u64,
    ) -> Option<CompiledBlock> {
        let unit_guest_start = self.find_covering_unit_start(domain, guest_rip)?;
        let domain_id = self.domains.lookup(domain)?;
        self.units
            .lock()
            .get(&CompactCacheKey {
                guest_rip: unit_guest_start,
                domain_id,
            })
            .map(|record| record.primary_block(unit_guest_start))
    }

    fn remove_unit_locked(
        &self,
        units: &mut HashMap<CompactCacheKey, StoredUnit>,
        unit_key: CompactCacheKey,
    ) -> Option<CachedUnit> {
        let record = units.remove(&unit_key)?;
        self.unit_count.store(units.len(), AtomicOrdering::Release);
        let domain = self.domains.get(unit_key.domain_id);
        let unit = record.into_unit(unit_key.guest_rip);
        self.remove_cover_records_for_unit(domain, &unit);
        for entry in unit.primary_entries() {
            let key = CacheKey {
                guest_rip: entry.guest_start,
                domain,
            };
            let compact = CompactCacheKey {
                guest_rip: entry.guest_start,
                domain_id: unit_key.domain_id,
            };
            let slot = &self.shards[self.shard_index(key)];
            slot.remove_unit(compact, unit_key.guest_rip);
        }
        Some(CachedUnit { domain, unit })
    }

    fn unit_keys_intersecting_ranges(&self, ranges: &[GuestRange]) -> Vec<CacheKey> {
        self.coverage.lock().unit_keys_intersecting_ranges(ranges)
    }

    #[must_use]
    pub(crate) fn entry_compile_profile<const ROOT_LIMIT: usize, const PAGE_LIMIT: usize>(
        &self,
        domain: CacheDomain,
        guest_rip: u64,
        check_interior_region: bool,
    ) -> (EntryCompilePressure, bool) {
        self.coverage
            .lock()
            .entry_compile_profile::<ROOT_LIMIT, PAGE_LIMIT>(
                domain,
                guest_rip,
                check_interior_region,
            )
    }

    pub(crate) fn record_interior_page(
        &self,
        domain: CacheDomain,
        range: ExecutableRange,
        guest_rip: u64,
    ) {
        let range = GuestRange {
            start: range.start,
            end: range.end,
        };
        if !range.contains(guest_rip) {
            return;
        }
        self.coverage
            .lock()
            .record_interior_page(domain, range, guest_rip);
    }

    fn insert_cover_records_for_unit(&self, domain: CacheDomain, unit: &CompiledUnit) {
        self.coverage
            .lock()
            .insert_cover_records_for_unit(domain, unit);
    }

    fn remove_cover_records_for_unit(&self, domain: CacheDomain, unit: &CompiledUnit) {
        self.coverage
            .lock()
            .remove_cover_records_for_unit(domain, unit);
    }

    fn remove_interior_records_covered_by(&self, ranges: &[GuestRange]) {
        self.coverage
            .lock()
            .remove_interior_records_covered_by(ranges);
    }
}

#[must_use]
#[inline]
fn preferred_lookup_entry(key: CacheKey, entries: &[CachedEntrypoint]) -> Option<CachedEntrypoint> {
    preferred_entries(key, entries).0
}

#[must_use]
#[inline]
fn preferred_entries(
    key: CacheKey,
    entries: &[CachedEntrypoint],
) -> (Option<CachedEntrypoint>, Option<CachedEntrypoint>) {
    let mut best = None;
    let mut direct = None;
    for &candidate in entries {
        if candidate.block.guest_start != key.guest_rip {
            continue;
        }
        if best
            .map(|current: CachedEntrypoint| candidate.block.is_preferred_entry_over(current.block))
            .unwrap_or(true)
        {
            best = Some(candidate);
        }
        if candidate.block.is_direct_link_target()
            && direct
                .map(|current: CachedEntrypoint| {
                    candidate.block.is_preferred_entry_over(current.block)
                })
                .unwrap_or(true)
        {
            direct = Some(candidate);
        }
    }
    (best, direct)
}

#[must_use]
#[inline]
fn preferred_direct_link_entry(
    key: CacheKey,
    entries: &[CachedEntrypoint],
) -> Option<CachedEntrypoint> {
    preferred_entries(key, entries).1
}

impl Default for BlockCache {
    #[inline]
    fn default() -> Self {
        Self::new(CacheConfig::default())
    }
}

#[must_use]
#[inline]
const fn key_hash(key: CacheKey) -> usize {
    let mut hash = key.guest_rip
        ^ key.domain.backend_profile.rotate_left(7)
        ^ key.domain.guest_profile.rotate_left(31)
        ^ ((key.domain.environment.value() as u64) << 3)
        ^ ((key.domain.guest_mode as u64) << 11)
        ^ ((key.domain.extent as u64) << 19);
    hash ^= hash >> 17;
    hash ^= hash >> 33;
    hash as usize
}

#[cfg(test)]
mod tests;
