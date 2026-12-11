use alloc::vec::Vec;
use core::num::NonZeroU64;

use hashbrown::{HashMap, HashSet};

use runtime::code::{
    CodeHeapPlatform, CodePatchWord, CompiledBlock, HostAddr, PublishedCodeLayout, patch_code_u64,
    patch_code_word, patch_code_words,
};
use runtime::execution::{ExitTag, LinkExit};
use runtime::sync::ParkingMutex;

const EXIT_OVERFLOW_DELTA: i32 = i32::MIN;
const SITE_WORD_MASK: u32 = 0x00ff_ffff;
const SITE_WORD_OVERFLOW: u32 = 0x00ff_ffff;
const VENEER_WORD_MIN: i32 = -(1 << 23) + 1;
const VENEER_WORD_MAX: i32 = (1 << 23) - 1;
const VENEER_WORD_OVERFLOW: i32 = -(1 << 23);
const SITE_FLAG_LINKED: u8 = 1 << 0;
const SITE_FLAG_VIA_VENEER: u8 = 1 << 1;
const UNIT_RETIRED_BIT: u32 = 1 << 31;
const UNIT_COUNT_MASK: u32 = !UNIT_RETIRED_BIT;
const SITE_PAGE_SHIFT: u32 = 12;
const ARENA_CHUNK_SHIFT: usize = 12;
const ARENA_CHUNK_LEN: usize = 1 << ARENA_CHUNK_SHIFT;
const ARENA_CHUNK_MASK: usize = ARENA_CHUNK_LEN - 1;
const INLINE_EMPTY_U32: u32 = u32::MAX;
const SMALL_SET_MAX: usize = 24;

#[inline]
fn encode_exit_delta(base: u64, value: u64) -> Option<i32> {
    let delta = value.wrapping_sub(base) as i64;
    if delta > i64::from(EXIT_OVERFLOW_DELTA) && delta <= i64::from(i32::MAX) {
        Some(delta as i32)
    } else {
        None
    }
}

#[inline]
fn encode_site_word(block: HostAddr, site_addr: u64) -> Option<u32> {
    let diff = site_addr.checked_sub(block.get())?;
    if diff & 3 != 0 {
        return None;
    }
    let words = diff >> 2;
    if words < u64::from(SITE_WORD_OVERFLOW) {
        Some(words as u32)
    } else {
        None
    }
}

#[inline]
fn encode_veneer_word_delta(site_addr: u64, veneer_addr: u64) -> Option<i32> {
    let diff = i128::from(veneer_addr) - i128::from(site_addr);
    if diff & 3 != 0 {
        return None;
    }
    let words = diff >> 2;
    if (i128::from(VENEER_WORD_MIN)..=i128::from(VENEER_WORD_MAX)).contains(&words) {
        Some(words as i32)
    } else {
        None
    }
}

#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct PendingLink {
    pub(crate) site_offset: u32,
    pub(crate) veneer_offset: u32,
    pub(crate) fallback_word: u32,
    pub(crate) target_rip: u64,
    pub(crate) exit_rip: u64,
    pub(crate) exit_tag: ExitTag,
}

#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct PendingIndirectCallIc {
    pub(crate) specialize_offset: u32,
    pub(crate) specialize_bl_offset: u32,
    pub(crate) demote_bl_offset: u32,
    pub(crate) gate_offset: u32,
    pub(crate) cache_probe_offset: u32,
    pub(crate) exit_rip: u64,
    pub(crate) target_reg: u8,
}

const IC_STATE_UNSPECIALIZED: u8 = 0;
const IC_STATE_SPECIALIZED: u8 = 1;
const IC_STATE_FALLBACK: u8 = 2;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct IndirectCallIcEntry {
    gate_addr: HostAddr,
    cache_probe_addr: HostAddr,
    fallback_word: u32,
    exit_rip: u64,
    target_reg: u8,
    state: u8,
    poly_misses: u8,
    retired: bool,
    linked_target: Option<HostAddr>,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct CompactLinkSite {
    target_rip: u64,
    exit_delta: i32,
    fallback_word: u32,
    packed_lo: u32,
    packed_hi: u16,
    exit_tag: ExitTag,
    flags: u8,
}

const _: () = assert!(core::mem::size_of::<CompactLinkSite>() == 24);

impl CompactLinkSite {
    #[inline]
    fn new(
        target_rip: u64,
        exit_delta: i32,
        fallback_word: u32,
        site_word: u32,
        veneer_word_delta: i32,
        exit_tag: ExitTag,
    ) -> Self {
        let veneer_bits = veneer_word_delta as u32;
        Self {
            target_rip,
            exit_delta,
            fallback_word,
            packed_lo: (site_word & SITE_WORD_MASK) | ((veneer_bits & 0xff) << 24),
            packed_hi: ((veneer_bits >> 8) & 0xffff) as u16,
            exit_tag,
            flags: 0,
        }
    }

    #[inline]
    const fn site_word(self) -> u32 {
        self.packed_lo & SITE_WORD_MASK
    }

    #[inline]
    const fn veneer_word_delta(self) -> i32 {
        let raw24 = (self.packed_lo >> 24) | ((self.packed_hi as u32) << 8);
        ((raw24 << 8) as i32) >> 8
    }

    #[inline]
    const fn is_linked(self) -> bool {
        (self.flags & SITE_FLAG_LINKED) != 0
    }

    #[inline]
    const fn via_veneer(self) -> bool {
        (self.flags & SITE_FLAG_VIA_VENEER) != 0
    }

    #[inline]
    fn site_addr(
        self,
        block: HostAddr,
        site_idx: u32,
        overflow: &HashMap<u32, HostAddr>,
    ) -> HostAddr {
        let word = self.site_word();
        if word == SITE_WORD_OVERFLOW {
            *overflow
                .get(&site_idx)
                .unwrap_or_else(|| unreachable!("missing site address overflow entry"))
        } else {
            HostAddr::new(block.get().wrapping_add(u64::from(word) << 2))
        }
    }

    #[inline]
    fn veneer_addr(
        self,
        site_addr: HostAddr,
        site_idx: u32,
        overflow: &HashMap<u32, HostAddr>,
    ) -> HostAddr {
        let delta = self.veneer_word_delta();
        if delta == VENEER_WORD_OVERFLOW {
            *overflow
                .get(&site_idx)
                .unwrap_or_else(|| unreachable!("missing veneer overflow entry"))
        } else {
            HostAddr::new(site_addr.get().wrapping_add((i64::from(delta) << 2) as u64))
        }
    }

    #[inline]
    fn exit_rip(self, site_idx: u32, overflow: &HashMap<u32, u64>) -> u64 {
        if self.exit_delta == EXIT_OVERFLOW_DELTA {
            *overflow
                .get(&site_idx)
                .unwrap_or_else(|| unreachable!("missing exit overflow entry"))
        } else {
            self.target_rip
                .wrapping_add(i64::from(self.exit_delta) as u64)
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct UnitLinkRecord {
    block: HostAddr,
    site_start: u32,
    count_and_retired: u32,
}

const _: () = assert!(core::mem::size_of::<UnitLinkRecord>() == 16);

impl UnitLinkRecord {
    #[inline]
    const fn new(block: HostAddr, site_start: u32, count: u32) -> Self {
        Self {
            block,
            site_start,
            count_and_retired: count & UNIT_COUNT_MASK,
        }
    }

    #[inline]
    const fn count(self) -> u32 {
        self.count_and_retired & UNIT_COUNT_MASK
    }

    #[inline]
    const fn is_retired(self) -> bool {
        (self.count_and_retired & UNIT_RETIRED_BIT) != 0
    }

    #[inline]
    fn set_retired(&mut self, retired: bool) {
        if retired {
            self.count_and_retired |= UNIT_RETIRED_BIT;
        } else {
            self.count_and_retired &= UNIT_COUNT_MASK;
        }
    }
}

#[derive(Debug)]
struct ChunkedArena<T> {
    chunks: Vec<Vec<T>>,
    len: usize,
}

impl<T> Default for ChunkedArena<T> {
    fn default() -> Self {
        Self {
            chunks: Vec::new(),
            len: 0,
        }
    }
}

impl<T> ChunkedArena<T> {
    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn push(&mut self, value: T) -> u32 {
        let index = self.len;
        assert!(
            index < (INLINE_EMPTY_U32 as usize),
            "link arena index overflow"
        );
        if (index & ARENA_CHUNK_MASK) == 0 {
            self.chunks.push(Vec::with_capacity(ARENA_CHUNK_LEN));
        }
        let chunk = self
            .chunks
            .last_mut()
            .unwrap_or_else(|| unreachable!("chunk was allocated"));
        chunk.push(value);
        self.len = index + 1;
        index as u32
    }

    #[inline]
    fn get(&self, index: u32) -> &T {
        let index = index as usize;
        &self.chunks[index >> ARENA_CHUNK_SHIFT][index & ARENA_CHUNK_MASK]
    }

    #[inline]
    fn get_mut(&mut self, index: u32) -> &mut T {
        let index = index as usize;
        &mut self.chunks[index >> ARENA_CHUNK_SHIFT][index & ARENA_CHUNK_MASK]
    }
}

impl ChunkedArena<UnitLinkRecord> {
    fn find_unit_for_site(&self, site_idx: u32) -> Option<u32> {
        let mut lo = 0_usize;
        let mut hi = self.len;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if self.get(mid as u32).site_start <= site_idx {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let unit_idx = lo.checked_sub(1)? as u32;
        let unit = self.get(unit_idx);
        let end = unit.site_start.checked_add(unit.count())?;
        (site_idx >= unit.site_start && site_idx < end).then_some(unit_idx)
    }
}

#[derive(Debug)]
enum UnitIdSet {
    Inline([u32; 4]),
    Many(Vec<u32>),
}

const _: () = assert!(core::mem::size_of::<UnitIdSet>() == 24);

impl UnitIdSet {
    #[inline]
    fn from_one(unit_idx: u32) -> Self {
        Self::Inline([
            unit_idx,
            INLINE_EMPTY_U32,
            INLINE_EMPTY_U32,
            INLINE_EMPTY_U32,
        ])
    }

    fn insert(&mut self, unit_idx: u32) {
        match self {
            Self::Inline(slots) => {
                for slot in slots.iter_mut() {
                    if *slot == unit_idx {
                        return;
                    }
                    if *slot == INLINE_EMPTY_U32 {
                        *slot = unit_idx;
                        return;
                    }
                }
                let mut many = Vec::with_capacity(8);
                many.extend_from_slice(slots);
                many.push(unit_idx);
                *self = Self::Many(many);
            }
            Self::Many(many) => {
                if !many.contains(&unit_idx) {
                    many.push(unit_idx);
                }
            }
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline(slots) => {
                let len = slots
                    .iter()
                    .position(|&slot| slot == INLINE_EMPTY_U32)
                    .unwrap_or(slots.len());
                &slots[..len]
            }
            Self::Many(many) => many.as_slice(),
        }
    }
}

#[derive(Debug)]
enum IncomingSites {
    Inline([u32; 4]),
    Small(Vec<u32>),
    Large(alloc::boxed::Box<HashSet<u32>>),
}

const _: () = assert!(core::mem::size_of::<IncomingSites>() == 24);

impl IncomingSites {
    #[inline]
    fn from_one(site_idx: u32) -> Self {
        Self::Inline([
            site_idx,
            INLINE_EMPTY_U32,
            INLINE_EMPTY_U32,
            INLINE_EMPTY_U32,
        ])
    }

    fn insert(&mut self, site_idx: u32) {
        match self {
            Self::Inline(slots) => {
                let mut len = 0;
                while len < slots.len() && slots[len] != INLINE_EMPTY_U32 {
                    if slots[len] == site_idx {
                        return;
                    }
                    len += 1;
                }
                if len < slots.len() {
                    slots[len] = site_idx;
                    slots[..=len].sort_unstable();
                    return;
                }
                let mut small = Vec::with_capacity(8);
                small.extend_from_slice(slots);
                if let Err(pos) = small.binary_search(&site_idx) {
                    small.insert(pos, site_idx);
                }
                *self = Self::Small(small);
            }
            Self::Small(small) => {
                if let Err(pos) = small.binary_search(&site_idx) {
                    if small.len() < SMALL_SET_MAX {
                        small.insert(pos, site_idx);
                    } else {
                        let mut large = HashSet::with_capacity(small.len() + 1);
                        large.extend(small.iter().copied());
                        large.insert(site_idx);
                        *self = Self::Large(alloc::boxed::Box::new(large));
                    }
                }
            }
            Self::Large(large) => {
                large.insert(site_idx);
            }
        }
    }

    fn remove(&mut self, site_idx: u32) -> bool {
        match self {
            Self::Inline(slots) => {
                let Some(pos) = slots.iter().position(|&v| v == site_idx) else {
                    return slots[0] == INLINE_EMPTY_U32;
                };
                let mut i = pos;
                while i + 1 < slots.len() {
                    slots[i] = slots[i + 1];
                    i += 1;
                }
                slots[slots.len() - 1] = INLINE_EMPTY_U32;
                slots[0] == INLINE_EMPTY_U32
            }
            Self::Small(small) => {
                if let Ok(pos) = small.binary_search(&site_idx) {
                    small.remove(pos);
                }
                if small.len() <= 4 {
                    let mut slots = [INLINE_EMPTY_U32; 4];
                    for (slot, &val) in slots.iter_mut().zip(small.iter()) {
                        *slot = val;
                    }
                    let empty = small.is_empty();
                    *self = Self::Inline(slots);
                    return empty;
                }
                false
            }
            Self::Large(large) => {
                large.remove(&site_idx);
                if large.len() == 1 {
                    let remaining = *large
                        .iter()
                        .next()
                        .unwrap_or_else(|| unreachable!("one source remains"));
                    *self = Self::from_one(remaining);
                    return false;
                }
                large.is_empty()
            }
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        match self {
            Self::Inline(slots) => slots
                .iter()
                .position(|&v| v == INLINE_EMPTY_U32)
                .unwrap_or(slots.len()),
            Self::Small(small) => small.len(),
            Self::Large(large) => large.len(),
        }
    }

    fn for_each(self, mut apply: impl FnMut(u32)) {
        match self {
            Self::Inline(slots) => {
                for slot in slots {
                    if slot == INLINE_EMPTY_U32 {
                        break;
                    }
                    apply(slot);
                }
            }
            Self::Small(sites) => sites.into_iter().for_each(apply),
            Self::Large(sites) => sites.into_iter().for_each(apply),
        }
    }
}

#[derive(Debug)]
enum LinkSources {
    One(HostAddr),
    Small(Vec<HostAddr>),
    Large(alloc::boxed::Box<HashSet<HostAddr>>),
}

const _: () = assert!(core::mem::size_of::<LinkSources>() == 24);

impl LinkSources {
    fn insert(&mut self, addr: HostAddr) {
        match self {
            Self::One(first) if *first == addr => {}
            Self::One(first) => {
                let first = *first;
                let mut small = Vec::with_capacity(2);
                if first < addr {
                    small.push(first);
                    small.push(addr);
                } else {
                    small.push(addr);
                    small.push(first);
                }
                *self = Self::Small(small);
            }
            Self::Small(small) => {
                if let Err(pos) = small.binary_search(&addr) {
                    if small.len() < SMALL_SET_MAX {
                        small.insert(pos, addr);
                    } else {
                        let mut large = HashSet::with_capacity(small.len() + 1);
                        large.extend(small.iter().copied());
                        large.insert(addr);
                        *self = Self::Large(alloc::boxed::Box::new(large));
                    }
                }
            }
            Self::Large(large) => {
                large.insert(addr);
            }
        }
    }

    fn remove(&mut self, addr: HostAddr) -> bool {
        match self {
            Self::One(first) => *first == addr,
            Self::Small(small) => {
                if let Ok(pos) = small.binary_search(&addr) {
                    small.remove(pos);
                }
                if small.len() == 1 {
                    *self = Self::One(small[0]);
                    return false;
                }
                small.is_empty()
            }
            Self::Large(large) => {
                large.remove(&addr);
                if large.len() == 1 {
                    let remaining = *large
                        .iter()
                        .next()
                        .unwrap_or_else(|| unreachable!("one source remains"));
                    *self = Self::One(remaining);
                    return false;
                }
                large.is_empty()
            }
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        match self {
            Self::One(_) => 1,
            Self::Small(small) => small.len(),
            Self::Large(large) => large.len(),
        }
    }

    #[cfg(test)]
    fn contains(&self, addr: &HostAddr) -> bool {
        match self {
            Self::One(first) => first == addr,
            Self::Small(small) => small.binary_search(addr).is_ok(),
            Self::Large(large) => large.contains(addr),
        }
    }

    fn extend_in_range(&self, start: HostAddr, end: HostAddr, out: &mut Vec<HostAddr>) {
        match self {
            Self::One(addr) => {
                if *addr >= start && *addr < end {
                    out.push(*addr);
                }
            }
            Self::Small(small) => {
                let first = small.partition_point(|addr| *addr < start);
                for &addr in &small[first..] {
                    if addr >= end {
                        break;
                    }
                    out.push(addr);
                }
            }
            Self::Large(large) => {
                out.extend(
                    large
                        .iter()
                        .copied()
                        .filter(|addr| *addr >= start && *addr < end),
                );
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct LinkIndex {
    table: ParkingMutex<LinkTable>,
    platform: CodeHeapPlatform,
}

#[derive(Debug, Default)]
struct LinkTable {
    sites: ChunkedArena<CompactLinkSite>,
    units: ChunkedArena<UnitLinkRecord>,
    block_to_unit: HashMap<HostAddr, u32>,
    site_pages: HashMap<u64, UnitIdSet>,
    linked_targets: HashMap<u32, NonZeroU64>,
    incoming: HashMap<HostAddr, IncomingSites>,
    incoming_pages: HashMap<usize, LinkSources>,
    site_addr_overflow: HashMap<u32, HostAddr>,
    veneer_overflow: HashMap<u32, HostAddr>,
    exit_overflow: HashMap<u32, u64>,
    ic_sites: Vec<IndirectCallIcEntry>,
    ic_by_bl: HashMap<HostAddr, u32>,
    ic_demote_by_bl: HashMap<HostAddr, u32>,
    ic_by_unit: HashMap<HostAddr, Vec<u32>>,
    ic_incoming: HashMap<HostAddr, IncomingSites>,
    ic_incoming_pages: HashMap<usize, LinkSources>,
}

fn unlink_from(
    incoming: &mut HashMap<HostAddr, IncomingSites>,
    incoming_pages: &mut HashMap<usize, LinkSources>,
    site_idx: u32,
    target: HostAddr,
    page_size: usize,
) {
    let remove_target = incoming
        .get_mut(&target)
        .is_some_and(|sites| sites.remove(site_idx));
    if remove_target {
        let _ = remove_target_from(incoming, incoming_pages, target, page_size);
    }
}

fn remove_target_from(
    incoming: &mut HashMap<HostAddr, IncomingSites>,
    incoming_pages: &mut HashMap<usize, LinkSources>,
    target: HostAddr,
    page_size: usize,
) -> Option<IncomingSites> {
    let sources = incoming.remove(&target)?;
    let page = target.get() as usize / page_size;
    let remove_page = incoming_pages
        .get_mut(&page)
        .is_some_and(|targets| targets.remove(target));
    if remove_page {
        incoming_pages.remove(&page);
    }
    Some(sources)
}

impl LinkTable {
    fn find_site(&self, site_addr: HostAddr) -> Option<(u32, u32)> {
        let page = site_addr.get() >> SITE_PAGE_SHIFT;
        let units = self.site_pages.get(&page)?;
        for &unit_idx in units.as_slice() {
            let unit = *self.units.get(unit_idx);
            let start = unit.site_start;
            let end = start + unit.count();
            for site_idx in start..end {
                let site = *self.sites.get(site_idx);
                if site.site_addr(unit.block, site_idx, &self.site_addr_overflow) == site_addr {
                    return Some((unit_idx, site_idx));
                }
            }
        }
        None
    }

    fn insert_incoming(&mut self, site_idx: u32, target: HostAddr, page_size: usize) {
        let new_target = !self.incoming.contains_key(&target);
        match self.incoming.entry(target) {
            hashbrown::hash_map::Entry::Occupied(mut sources) => {
                sources.get_mut().insert(site_idx);
            }
            hashbrown::hash_map::Entry::Vacant(sources) => {
                sources.insert(IncomingSites::from_one(site_idx));
            }
        }
        if new_target {
            let page = target.get() as usize / page_size;
            match self.incoming_pages.entry(page) {
                hashbrown::hash_map::Entry::Occupied(mut targets) => {
                    targets.get_mut().insert(target);
                }
                hashbrown::hash_map::Entry::Vacant(targets) => {
                    targets.insert(LinkSources::One(target));
                }
            }
        }
    }

    fn remove_target(&mut self, target: HostAddr, page_size: usize) -> Option<IncomingSites> {
        remove_target_from(
            &mut self.incoming,
            &mut self.incoming_pages,
            target,
            page_size,
        )
    }

    fn unlink(&mut self, site_idx: u32, target: HostAddr, page_size: usize) {
        unlink_from(
            &mut self.incoming,
            &mut self.incoming_pages,
            site_idx,
            target,
            page_size,
        );
    }
}

impl LinkIndex {
    pub(crate) fn new(platform: CodeHeapPlatform) -> Self {
        Self {
            table: ParkingMutex::new(LinkTable::default()),
            platform,
        }
    }

    #[cfg(test)]
    pub(crate) fn publish(&self, layout: PublishedCodeLayout, pending: &[PendingLink]) {
        self.publish_with_ics(layout, pending, &[]);
    }

    pub(crate) fn publish_with_ics(
        &self,
        layout: PublishedCodeLayout,
        pending: &[PendingLink],
        pending_ics: &[PendingIndirectCallIc],
    ) {
        if pending.is_empty() && pending_ics.is_empty() {
            return;
        }

        let mut table = self.table.lock();
        let block = HostAddr::new(layout.hot_base.get());
        if !pending_ics.is_empty() {
            let mut unit_ics = Vec::with_capacity(pending_ics.len());
            for ic in pending_ics {
                let (
                    Some(gate_addr),
                    Some(specialize_bl_addr),
                    Some(demote_bl_addr),
                    Some(cache_probe_addr),
                ) = (
                    layout.logical_to_pc(ic.gate_offset),
                    layout.logical_to_pc(ic.specialize_bl_offset),
                    layout.logical_to_pc(ic.demote_bl_offset),
                    layout.logical_to_pc(ic.cache_probe_offset),
                )
                else {
                    continue;
                };
                let gate_addr = HostAddr::new(gate_addr);
                let specialize_bl_addr = HostAddr::new(specialize_bl_addr);
                let demote_bl_addr = HostAddr::new(demote_bl_addr);
                let cache_probe_addr = HostAddr::new(cache_probe_addr);
                let Some(fallback_word) = direct_branch(gate_addr, cache_probe_addr, false) else {
                    continue;
                };
                let Ok(ic_idx) = u32::try_from(table.ic_sites.len()) else {
                    break;
                };
                table.ic_sites.push(IndirectCallIcEntry {
                    gate_addr,
                    cache_probe_addr,
                    fallback_word,
                    exit_rip: ic.exit_rip,
                    target_reg: ic.target_reg,
                    state: IC_STATE_UNSPECIALIZED,
                    poly_misses: 0,
                    retired: false,
                    linked_target: None,
                });
                table.ic_by_bl.insert(specialize_bl_addr, ic_idx);
                table.ic_demote_by_bl.insert(demote_bl_addr, ic_idx);
                unit_ics.push(ic_idx);
            }
            if !unit_ics.is_empty() {
                table.ic_by_unit.insert(block, unit_ics);
            }
        }
        if pending.is_empty() {
            return;
        }
        let site_start =
            u32::try_from(table.sites.len()).unwrap_or_else(|_| panic!("link site arena overflow"));
        let unit_idx =
            u32::try_from(table.units.len()).unwrap_or_else(|_| panic!("link unit arena overflow"));
        if pending.len() > (UNIT_COUNT_MASK as usize)
            || table
                .sites
                .len()
                .checked_add(pending.len())
                .is_none_or(|end| end >= (INLINE_EMPTY_U32 as usize))
            || table.units.len() >= (INLINE_EMPTY_U32 as usize)
        {
            return;
        }
        let mut count = 0_u32;
        let mut last_page = u64::MAX;

        for pending in pending {
            let Some(site_addr) = layout.logical_to_pc(pending.site_offset) else {
                continue;
            };
            let Some(veneer_addr) = layout.logical_to_pc(pending.veneer_offset) else {
                continue;
            };
            let fallback_word = if layout.is_split() {
                let Some(word) = crate::compile::split::relocate_branch26_if_cross_cut(
                    pending.fallback_word,
                    pending.site_offset,
                    layout.split_offset,
                    layout.gap_bytes,
                ) else {
                    continue;
                };
                word
            } else {
                pending.fallback_word
            };
            let site_idx = site_start + count;
            let site_word = match encode_site_word(block, site_addr) {
                Some(word) => word,
                None => {
                    table
                        .site_addr_overflow
                        .insert(site_idx, HostAddr::new(site_addr));
                    SITE_WORD_OVERFLOW
                }
            };
            let veneer_word_delta = match encode_veneer_word_delta(site_addr, veneer_addr) {
                Some(delta) => delta,
                None => {
                    table
                        .veneer_overflow
                        .insert(site_idx, HostAddr::new(veneer_addr));
                    VENEER_WORD_OVERFLOW
                }
            };
            let exit_delta = match encode_exit_delta(pending.target_rip, pending.exit_rip) {
                Some(delta) => delta,
                None => {
                    table.exit_overflow.insert(site_idx, pending.exit_rip);
                    EXIT_OVERFLOW_DELTA
                }
            };
            let pushed_idx = table.sites.push(CompactLinkSite::new(
                pending.target_rip,
                exit_delta,
                fallback_word,
                site_word,
                veneer_word_delta,
                pending.exit_tag,
            ));
            debug_assert_eq!(pushed_idx, site_idx);
            let page = site_addr >> SITE_PAGE_SHIFT;
            if page != last_page {
                match table.site_pages.entry(page) {
                    hashbrown::hash_map::Entry::Occupied(mut set) => set.get_mut().insert(unit_idx),
                    hashbrown::hash_map::Entry::Vacant(set) => {
                        set.insert(UnitIdSet::from_one(unit_idx));
                    }
                }
                last_page = page;
            }
            count += 1;
        }
        if count > 0 {
            let pushed_unit = table
                .units
                .push(UnitLinkRecord::new(block, site_start, count));
            debug_assert_eq!(pushed_unit, unit_idx);
            let previous = table.block_to_unit.insert(block, unit_idx);
            debug_assert!(previous.is_none(), "published blocks must be unique");
        }
    }

    pub(crate) fn exit(&self, site_addr: u64) -> Option<LinkExit> {
        let table = self.table.lock();
        let addr = HostAddr::new(site_addr);
        if let Some((_, site_idx)) = table.find_site(addr) {
            let site = *table.sites.get(site_idx);
            return Some(LinkExit {
                target_rip: site.target_rip,
                exit_rip: site.exit_rip(site_idx, &table.exit_overflow),
                exit_tag: site.exit_tag,
            });
        }
        let ic_idx = table
            .ic_by_bl
            .get(&addr)
            .or_else(|| table.ic_demote_by_bl.get(&addr))
            .copied()?;
        let ic = table.ic_sites[ic_idx as usize];
        Some(LinkExit {
            target_rip: 0,
            exit_rip: ic.exit_rip,
            exit_tag: ExitTag::Call,
        })
    }

    pub(crate) fn patch_indirect_call(
        &self,
        specialize_bl_addr: u64,
        target_rip: u64,
        linked_target: u64,
    ) -> bool {
        let page_size = (self.platform.page_size)().max(1);
        let bl_addr = HostAddr::new(specialize_bl_addr);
        let mut table = self.table.lock();
        if let Some(&ic_idx) = table.ic_demote_by_bl.get(&bl_addr) {
            let LinkTable {
                ic_sites,
                ic_incoming,
                ic_incoming_pages,
                ..
            } = &mut *table;
            let slot = &mut ic_sites[ic_idx as usize];
            if slot.retired || slot.state != IC_STATE_SPECIALIZED {
                return false;
            }
            slot.poly_misses = slot.poly_misses.saturating_add(1);
            if slot.poly_misses < 2 {
                return false;
            }
            if let Some(prev_target) = slot.linked_target.take() {
                unlink_from(
                    ic_incoming,
                    ic_incoming_pages,
                    ic_idx,
                    prev_target,
                    page_size,
                );
            }
            slot.state = IC_STATE_FALLBACK;
            patch_code_word(&self.platform, slot.gate_addr, slot.fallback_word);
            return true;
        }
        let Some(&ic_idx) = table.ic_by_bl.get(&bl_addr) else {
            return false;
        };
        let ic = table.ic_sites[ic_idx as usize];
        if ic.retired || ic.state != IC_STATE_UNSPECIALIZED {
            return false;
        }
        let target = HostAddr::new(linked_target);
        let scratch = u32::from(crate::shared::abi::JIT_ABI.runtime.resolver_scratch);
        let cbnz_addr = HostAddr::new(ic.gate_addr.get().wrapping_add(20));
        let call_addr = HostAddr::new(ic.gate_addr.get().wrapping_add(32));
        let (Some(cbnz_word), Some(bl_word)) = (
            (target_rip >> 48 == 0)
                .then(|| branch19_cbnz(cbnz_addr, ic.cache_probe_addr, scratch))
                .flatten(),
            direct_branch(call_addr, target, true),
        ) else {
            table.ic_sites[ic_idx as usize].state = IC_STATE_FALLBACK;
            patch_code_word(&self.platform, ic.gate_addr, ic.fallback_word);
            return false;
        };
        let mut body_patches = [
            CodePatchWord {
                addr: HostAddr::new(ic.gate_addr.get().wrapping_add(4)),
                word: aarch64_asm::enc::movz(1, scratch, (target_rip & 0xffff) as u32, 0),
            },
            CodePatchWord {
                addr: HostAddr::new(ic.gate_addr.get().wrapping_add(8)),
                word: aarch64_asm::enc::movk(1, scratch, ((target_rip >> 16) & 0xffff) as u32, 1),
            },
            CodePatchWord {
                addr: HostAddr::new(ic.gate_addr.get().wrapping_add(12)),
                word: aarch64_asm::enc::movk(1, scratch, ((target_rip >> 32) & 0xffff) as u32, 2),
            },
            CodePatchWord {
                addr: HostAddr::new(ic.gate_addr.get().wrapping_add(16)),
                word: aarch64_asm::enc::eor_shifted(
                    1,
                    scratch,
                    scratch,
                    u32::from(ic.target_reg),
                    0,
                    0,
                ),
            },
            CodePatchWord {
                addr: cbnz_addr,
                word: cbnz_word,
            },
            CodePatchWord {
                addr: call_addr,
                word: bl_word,
            },
        ];
        patch_code_words(&self.platform, &mut body_patches);
        let new_target = !table.ic_incoming.contains_key(&target);
        match table.ic_incoming.entry(target) {
            hashbrown::hash_map::Entry::Occupied(mut sources) => {
                sources.get_mut().insert(ic_idx);
            }
            hashbrown::hash_map::Entry::Vacant(sources) => {
                sources.insert(IncomingSites::from_one(ic_idx));
            }
        }
        if new_target {
            let page = target.get() as usize / page_size;
            match table.ic_incoming_pages.entry(page) {
                hashbrown::hash_map::Entry::Occupied(mut targets) => {
                    targets.get_mut().insert(target);
                }
                hashbrown::hash_map::Entry::Vacant(targets) => {
                    targets.insert(LinkSources::One(target));
                }
            }
        }
        let slot = &mut table.ic_sites[ic_idx as usize];
        slot.state = IC_STATE_SPECIALIZED;
        slot.linked_target = Some(target);
        patch_code_word(&self.platform, ic.gate_addr, aarch64_asm::enc::nop());
        true
    }

    pub(crate) fn patch(&self, site_addr: u64, linked_target: u64, cache_target: u64) -> bool {
        let page_size = (self.platform.page_size)().max(1);
        let site_addr = HostAddr::new(site_addr);
        let mut table = self.table.lock();
        let Some((unit_idx, site_idx)) = table.find_site(site_addr) else {
            return false;
        };
        if table.units.get(unit_idx).is_retired() {
            return false;
        }
        let site = *table.sites.get(site_idx);
        let target = if site.exit_tag == ExitTag::Call {
            linked_target
        } else {
            cache_target
        };
        let Some(target_id) = NonZeroU64::new(target) else {
            return false;
        };
        let target = HostAddr::new(target);
        let call = site.exit_tag == ExitTag::Call;
        let veneer_addr = site.veneer_addr(site_addr, site_idx, &table.veneer_overflow);
        let (word, via_veneer) = match direct_branch(site_addr, target, call) {
            Some(word) => (word, false),
            None => {
                let Some(word) = direct_branch(site_addr, veneer_addr, call) else {
                    return false;
                };
                (word, true)
            }
        };

        let previous = if site.is_linked() {
            table
                .linked_targets
                .get(&site_idx)
                .map(|id| HostAddr::new(id.get()))
        } else {
            None
        };
        let previous_via_veneer = site.via_veneer();
        if previous == Some(target) && previous_via_veneer == via_veneer {
            return true;
        }
        if previous_via_veneer && previous != Some(target) {
            patch_code_word(&self.platform, site_addr, site.fallback_word);
        }
        if via_veneer {
            let Some(target_addr) = veneer_addr.get().checked_add(8) else {
                return false;
            };
            patch_code_u64(&self.platform, HostAddr::new(target_addr), target.get());
        }
        if let Some(previous) = previous {
            table.unlink(site_idx, previous, page_size);
        }
        table.insert_incoming(site_idx, target, page_size);
        table.linked_targets.insert(site_idx, target_id);
        let site_mut = table.sites.get_mut(site_idx);
        site_mut.flags = SITE_FLAG_LINKED | if via_veneer { SITE_FLAG_VIA_VENEER } else { 0 };
        patch_code_word(&self.platform, site_addr, word);
        true
    }

    pub(crate) fn invalidate(&self, block: CompiledBlock) {
        let layout = block.layout();
        let start = HostAddr::new(layout.hot_base.get());
        let page_size = (self.platform.page_size)().max(1);
        let mut table = self.table.lock();
        let mut patches = Vec::new();

        if let Some(&unit_idx) = table.block_to_unit.get(&start) {
            let unit = table.units.get_mut(unit_idx);
            unit.set_retired(true);
            let unit_block = unit.block;
            let site_start = unit.site_start;
            let site_end = site_start + unit.count();
            let LinkTable {
                sites,
                linked_targets,
                incoming,
                incoming_pages,
                site_addr_overflow,
                ..
            } = &mut *table;
            for site_idx in site_start..site_end {
                let site = sites.get_mut(site_idx);
                if site.is_linked() {
                    if let Some(target_id) = linked_targets.remove(&site_idx) {
                        unlink_from(
                            incoming,
                            incoming_pages,
                            site_idx,
                            HostAddr::new(target_id.get()),
                            page_size,
                        );
                    }
                    site.flags = 0;
                    let site_addr = site.site_addr(unit_block, site_idx, site_addr_overflow);
                    patches.push(CodePatchWord {
                        addr: site_addr,
                        word: site.fallback_word,
                    });
                }
            }
        }

        if let Some(unit_ics) = table.ic_by_unit.get(&start).cloned() {
            let LinkTable {
                ic_sites,
                ic_incoming,
                ic_incoming_pages,
                ..
            } = &mut *table;
            for ic_idx in unit_ics {
                let slot = &mut ic_sites[ic_idx as usize];
                if let Some(target) = slot.linked_target.take() {
                    unlink_from(
                        ic_incoming,
                        ic_incoming_pages,
                        ic_idx,
                        target,
                        page_size,
                    );
                }
                slot.retired = true;
                if slot.state == IC_STATE_SPECIALIZED {
                    slot.state = IC_STATE_FALLBACK;
                    patches.push(CodePatchWord {
                        addr: slot.gate_addr,
                        word: slot.fallback_word,
                    });
                }
            }
        }

        let mut targets = Vec::new();
        let mut ic_targets = Vec::new();
        for (range_start, range_end) in layout.occupied_ranges() {
            if range_end <= range_start {
                continue;
            }
            let r_start = HostAddr::new(range_start);
            let r_end = HostAddr::new(range_end);
            let first_page = range_start as usize / page_size;
            let last_page = range_end.saturating_sub(1) as usize / page_size;
            for page in first_page..=last_page {
                if let Some(page_targets) = table.incoming_pages.get(&page) {
                    page_targets.extend_in_range(r_start, r_end, &mut targets);
                }
                if let Some(page_targets) = table.ic_incoming_pages.get(&page) {
                    page_targets.extend_in_range(r_start, r_end, &mut ic_targets);
                }
            }
        }
        targets.sort_unstable();
        targets.dedup();
        for target in targets {
            let Some(incoming) = table.remove_target(target, page_size) else {
                continue;
            };
            let target_nz = NonZeroU64::new(target.get());
            incoming.for_each(|site_idx| {
                if table.linked_targets.get(&site_idx).copied() != target_nz {
                    return;
                }
                table.linked_targets.remove(&site_idx);
                let Some(unit_idx) = table.units.find_unit_for_site(site_idx) else {
                    return;
                };
                let unit_block = table.units.get(unit_idx).block;
                let site = table.sites.get_mut(site_idx);
                site.flags = 0;
                let fallback_word = site.fallback_word;
                let site_addr = site.site_addr(unit_block, site_idx, &table.site_addr_overflow);
                patches.push(CodePatchWord {
                    addr: site_addr,
                    word: fallback_word,
                });
            });
        }
        ic_targets.sort_unstable();
        ic_targets.dedup();
        let LinkTable {
            ic_sites,
            ic_incoming,
            ic_incoming_pages,
            ..
        } = &mut *table;
        for target in ic_targets {
            let Some(incoming) = remove_target_from(
                ic_incoming,
                ic_incoming_pages,
                target,
                page_size,
            ) else {
                continue;
            };
            incoming.for_each(|ic_idx| {
                let slot = &mut ic_sites[ic_idx as usize];
                if slot.linked_target != Some(target) {
                    return;
                }
                slot.linked_target = None;
                slot.state = IC_STATE_FALLBACK;
                patches.push(CodePatchWord {
                    addr: slot.gate_addr,
                    word: slot.fallback_word,
                });
            });
        }
        patch_code_words(&self.platform, &mut patches);
    }

    pub(crate) fn reactivate(&self, block: CompiledBlock) {
        let start = HostAddr::new(block.code_start.get().get());
        let mut table = self.table.lock();
        if let Some(unit_ics) = table.ic_by_unit.get(&start).cloned() {
            for ic_idx in unit_ics {
                table.ic_sites[ic_idx as usize].retired = false;
            }
        }
        let Some(&unit_idx) = table.block_to_unit.get(&start) else {
            return;
        };
        let unit = table.units.get_mut(unit_idx);
        let site_start = unit.site_start;
        let site_end = site_start + unit.count();
        unit.set_retired(false);
        for site_idx in site_start..site_end {
            debug_assert!(!table.sites.get(site_idx).is_linked());
        }
    }
}

fn branch19_cbnz(source: HostAddr, target: HostAddr, reg: u32) -> Option<u32> {
    let bytes = i128::from(target.get()) - i128::from(source.get());
    if bytes & 3 != 0 {
        return None;
    }
    let words = bytes / 4;
    if !(-(1_i128 << 18)..(1_i128 << 18)).contains(&words) {
        return None;
    }
    Some(aarch64_asm::enc::cbnz(1, reg, words as i32))
}

fn direct_branch(source: HostAddr, target: HostAddr, call: bool) -> Option<u32> {
    let bytes = i128::from(target.get()) - i128::from(source.get());
    if bytes & 3 != 0 {
        return None;
    }
    let words = bytes / 4;
    if !(-(1_i128 << 25)..(1_i128 << 25)).contains(&words) {
        return None;
    }
    Some(if call {
        aarch64_asm::enc::bl(words as i32)
    } else {
        aarch64_asm::enc::b(words as i32)
    })
}

#[cfg(test)]
mod tests {
    use core::num::NonZeroU64;

    use runtime::code::{CodeHeapPlatform, CompiledBlock, HostBlockId};

    use super::*;

    fn platform() -> CodeHeapPlatform {
        CodeHeapPlatform {
            page_size: || 4096,
            map_exec_region: |_| None,
            commit_exec_range: |_, _| true,
            unmap_exec_region: |_, _| true,
            protect_guard_page: |_, _| {},
            begin_write_window: || {},
            end_write_window: || {},
            sync_instruction_visibility: |_, _| {},
        }
    }

    fn block(words: &mut [u32]) -> CompiledBlock {
        let entry = words.as_mut_ptr() as u64;
        let entry = HostBlockId::new(
            NonZeroU64::new(entry).unwrap_or_else(|| unreachable!("stack address is nonzero")),
        );
        CompiledBlock {
            code_start: entry,
            entry,
            code_len_bytes: u32::try_from(core::mem::size_of_val(words))
                .unwrap_or_else(|_| unreachable!("test buffer is small")),
            ..CompiledBlock::default()
        }
    }

    #[test]
    fn incoming_page_index_tracks_many_sites() {
        let mut table = LinkTable::default();
        let target = HostAddr::new(0x20_0100);
        for index in 0..4096_u32 {
            table.insert_incoming(index, target, 4096);
        }

        assert_eq!(
            table.incoming.get(&target).map(IncomingSites::len),
            Some(4096)
        );
        assert!(
            table
                .incoming_pages
                .get(&(target.get() as usize / 4096))
                .is_some_and(|targets| targets.contains(&target))
        );
        assert_eq!(
            table.remove_target(target, 4096).map(|sites| sites.len()),
            Some(4096)
        );
        assert!(table.incoming.is_empty());
        assert!(table.incoming_pages.is_empty());
    }

    fn test_layout(addr: u64, len_bytes: u32) -> PublishedCodeLayout {
        PublishedCodeLayout::contiguous(
            NonZeroU64::new(addr).unwrap_or_else(|| unreachable!("test address is nonzero")),
            len_bytes,
        )
    }

    #[test]
    fn patch_and_invalidation_are_symmetric() {
        let fallback = aarch64_asm::enc::b(1);
        let mut source = [fallback, 0, 0, 0];
        let mut target = [0_u32; 4];
        let source_addr = source.as_mut_ptr() as u64;
        let record_addr = source_addr;
        let target_block = block(&mut target);
        let index = LinkIndex::new(platform());
        index.publish(
            test_layout(source_addr, 16),
            &[PendingLink {
                site_offset: 0,
                veneer_offset: 0,
                fallback_word: fallback,
                target_rip: 0x2000,
                exit_rip: 0x1000,
                exit_tag: ExitTag::Branch,
            }],
        );

        assert_eq!(
            index.exit(record_addr),
            Some(LinkExit {
                target_rip: 0x2000,
                exit_rip: 0x1000,
                exit_tag: ExitTag::Branch,
            })
        );
        assert!(index.patch(
            record_addr,
            target_block.entry_addr(),
            target_block.entry_addr()
        ));
        assert_ne!(source[0], fallback);

        index.invalidate(target_block);
        assert_eq!(source[0], fallback);

        index.invalidate(block(&mut source));
        assert_eq!(
            index.exit(record_addr),
            Some(LinkExit {
                target_rip: 0x2000,
                exit_rip: 0x1000,
                exit_tag: ExitTag::Branch,
            })
        );
        assert!(!index.patch(
            record_addr,
            target_block.entry_addr(),
            target_block.entry_addr()
        ));
    }

    #[test]
    fn repatching_moves_the_reverse_link() {
        let fallback = aarch64_asm::enc::b(1);
        let mut source = [fallback, 0, 0, 0];
        let mut first_target = [0_u32; 4];
        let mut second_target = [0_u32; 4];
        let source_addr = source.as_mut_ptr() as u64;
        let first_block = block(&mut first_target);
        let second_block = block(&mut second_target);
        let index = LinkIndex::new(platform());
        index.publish(
            test_layout(source_addr, 16),
            &[PendingLink {
                site_offset: 0,
                veneer_offset: 0,
                fallback_word: fallback,
                target_rip: 0x2000,
                exit_rip: 0x1000,
                exit_tag: ExitTag::Branch,
            }],
        );

        assert!(index.patch(
            source_addr,
            first_block.entry_addr(),
            first_block.entry_addr()
        ));
        assert!(index.patch(
            source_addr,
            second_block.entry_addr(),
            second_block.entry_addr()
        ));
        let second_branch = source[0];

        index.invalidate(first_block);
        assert_eq!(source[0], second_branch);
        index.invalidate(second_block);
        assert_eq!(source[0], fallback);
    }

    #[test]
    fn invalidating_a_source_removes_its_reverse_link() {
        let fallback = aarch64_asm::enc::b(1);
        let mut source = [fallback, 0, 0, 0];
        let mut target = [0_u32; 4];
        let source_addr = source.as_mut_ptr() as u64;
        let target_block = block(&mut target);
        let index = LinkIndex::new(platform());
        index.publish(
            test_layout(source_addr, 16),
            &[PendingLink {
                site_offset: 0,
                veneer_offset: 0,
                fallback_word: fallback,
                target_rip: 0x2000,
                exit_rip: 0x1000,
                exit_tag: ExitTag::Branch,
            }],
        );
        assert!(index.patch(
            source_addr,
            target_block.entry_addr(),
            target_block.entry_addr()
        ));

        index.invalidate(block(&mut source));
        assert!(index.table.lock().incoming.is_empty());
        assert_eq!(source[0], fallback);
        assert!(index.exit(source_addr).is_some());
        assert!(!index.patch(
            source_addr,
            target_block.entry_addr(),
            target_block.entry_addr()
        ));
        index.invalidate(target_block);
    }

    #[test]
    fn alias_invalidation_uses_the_complete_code_allocation() {
        let fallback = aarch64_asm::enc::b(1);
        let mut first_source = [fallback, 0, 0, 0];
        let mut second_source = [fallback, 0, 0, 0];
        let mut target_code = [0_u32; 16];
        let target_start = target_code.as_mut_ptr() as u64;
        let inside_target = target_start + 8;
        let adjacent_target = target_start + 40;
        let index = LinkIndex::new(platform());

        for (source, target_rip) in [
            (&mut first_source[..], 0x2000),
            (&mut second_source[..], 0x3000),
        ] {
            let source_addr = source.as_mut_ptr() as u64;
            index.publish(
                test_layout(source_addr, 16),
                &[PendingLink {
                    site_offset: 0,
                    veneer_offset: 0,
                    fallback_word: fallback,
                    target_rip,
                    exit_rip: 0x1000,
                    exit_tag: ExitTag::Branch,
                }],
            );
        }
        assert!(index.patch(first_source.as_ptr() as u64, inside_target, inside_target));
        assert!(index.patch(
            second_source.as_ptr() as u64,
            adjacent_target,
            adjacent_target
        ));
        let adjacent_branch = second_source[0];

        let code_start = HostBlockId::new(
            NonZeroU64::new(target_start)
                .unwrap_or_else(|| unreachable!("stack address is nonzero")),
        );
        index.invalidate(CompiledBlock {
            code_start,
            entry: HostBlockId::new(
                NonZeroU64::new(target_start + 16)
                    .unwrap_or_else(|| unreachable!("stack address is nonzero")),
            ),
            code_len_bytes: 32,
            ..CompiledBlock::default()
        });

        assert_eq!(first_source[0], fallback);
        assert_eq!(second_source[0], adjacent_branch);
    }

    #[test]
    fn invalidating_outer_split_unit_preserves_inner_unit_in_gap() {
        let fallback = aarch64_asm::enc::b(1);
        let mut outer_hot_caller = [fallback, 0, 0, 0];
        let mut outer_cold_caller = [fallback, 0, 0, 0];
        let mut inner_caller = [fallback, 0, 0, 0];
        let mut slab = [0_u32; 32];
        let slab_base = slab.as_mut_ptr() as u64;
        let outer_hot_target = slab_base + 4;
        let inner_target = slab_base + 40;
        let outer_cold_target = slab_base + 84;
        let index = LinkIndex::new(platform());

        for (caller, target, rip) in [
            (&mut outer_hot_caller[..], outer_hot_target, 0x2000),
            (&mut inner_caller[..], inner_target, 0x3000),
            (&mut outer_cold_caller[..], outer_cold_target, 0x4000),
        ] {
            let addr = caller.as_mut_ptr() as u64;
            index.publish(
                test_layout(addr, 16),
                &[PendingLink {
                    site_offset: 0,
                    veneer_offset: 0,
                    fallback_word: fallback,
                    target_rip: rip,
                    exit_rip: 0x1000,
                    exit_tag: ExitTag::Branch,
                }],
            );
            assert!(index.patch(addr, target, target));
        }
        let inner_branch = inner_caller[0];

        let outer_start = HostBlockId::new(
            NonZeroU64::new(slab_base).unwrap_or_else(|| unreachable!("stack address is nonzero")),
        );
        index.invalidate(CompiledBlock {
            code_start: outer_start,
            entry: outer_start,
            code_len_bytes: 64,
            split_offset: 32,
            gap_bytes: 48,
            ..CompiledBlock::default()
        });

        assert_eq!(outer_hot_caller[0], fallback);
        assert_eq!(outer_cold_caller[0], fallback);
        assert_eq!(inner_caller[0], inner_branch);
    }

    #[test]
    fn republishing_a_source_reenables_linking() {
        let fallback = aarch64_asm::enc::b(1);
        let mut source = [fallback, 0, 0, 0];
        let mut target = [0_u32; 4];
        let source_addr = source.as_mut_ptr() as u64;
        let source_block = block(&mut source);
        let target_block = block(&mut target);
        let index = LinkIndex::new(platform());
        index.publish(
            test_layout(source_addr, 16),
            &[PendingLink {
                site_offset: 0,
                veneer_offset: 0,
                fallback_word: fallback,
                target_rip: 0x2000,
                exit_rip: 0x1000,
                exit_tag: ExitTag::Branch,
            }],
        );

        index.invalidate(source_block);
        assert!(!index.patch(
            source_addr,
            target_block.entry_addr(),
            target_block.entry_addr()
        ));

        index.reactivate(source_block);
        assert!(index.patch(
            source_addr,
            target_block.entry_addr(),
            target_block.entry_addr()
        ));
    }

    #[test]
    fn branch_range_and_alignment_are_checked() {
        let source = HostAddr::new(0x1000);
        assert_eq!(
            direct_branch(source, HostAddr::new(0x1004), false),
            Some(aarch64_asm::enc::b(1))
        );
        assert_eq!(
            direct_branch(source, HostAddr::new(0x1004), true),
            Some(aarch64_asm::enc::bl(1))
        );
        assert_eq!(direct_branch(source, HostAddr::new(0x1002), false), None);
        assert_eq!(
            direct_branch(source, HostAddr::new(0x1000 + (1_u64 << 27)), false),
            None
        );
    }

    #[test]
    fn far_call_uses_near_veneer() {
        #[repr(C, align(16))]
        struct AlignedCode([u32; 8]);

        let fallback = aarch64_asm::enc::bl(1);
        let mut source = AlignedCode([
            fallback,
            0,
            0,
            0,
            aarch64_asm::enc::ldr_literal(1, 2, 2),
            aarch64_asm::enc::br(2),
            0,
            0,
        ]);
        let source_addr = source.0.as_mut_ptr() as u64;
        let site_addr = source_addr;
        let target = source_addr + (1_u64 << 28);
        let index = LinkIndex::new(platform());
        index.publish(
            test_layout(source_addr, 32),
            &[PendingLink {
                site_offset: 0,
                veneer_offset: 16,
                fallback_word: fallback,
                target_rip: 0x2000,
                exit_rip: 0x1000,
                exit_tag: ExitTag::Call,
            }],
        );

        assert!(index.patch(site_addr, target, target));
        assert_eq!(source.0[0], aarch64_asm::enc::bl(4));
        assert_eq!(
            u64::from(source.0[6]) | (u64::from(source.0[7]) << 32),
            target
        );
    }

    #[test]
    fn compact_link_overflow_and_small_to_large_sources_round_trip() {
        let fallback = aarch64_asm::enc::b(1);
        let mut source = [fallback; 12];
        let source_addr = source.as_mut_ptr() as u64;
        let index = LinkIndex::new(platform());
        let pending: Vec<PendingLink> = (0..6_u32)
            .map(|i| PendingLink {
                site_offset: i * 4,
                veneer_offset: 32,
                fallback_word: fallback,
                target_rip: 0x0000_0001_0000_0000 + u64::from(i),
                exit_rip: 0x0000_0005_0000_0000 + u64::from(i) * 8,
                exit_tag: ExitTag::Branch,
            })
            .collect();
        index.publish(test_layout(source_addr, 48), &pending);
        for (i, p) in pending.iter().enumerate() {
            assert_eq!(
                index.exit(source_addr + (i as u64) * 4),
                Some(LinkExit {
                    target_rip: p.target_rip,
                    exit_rip: p.exit_rip,
                    exit_tag: p.exit_tag,
                })
            );
        }

        let mut incoming = IncomingSites::from_one(0);
        for i in 1..=30_u32 {
            incoming.insert(i);
        }
        assert_eq!(incoming.len(), 31);
        assert!(matches!(incoming, IncomingSites::Large(_)));
        for i in 1..=30_u32 {
            assert!(!incoming.remove(i));
        }
        assert!(
            matches!(incoming, IncomingSites::Inline(slots) if slots[0] == 0 && slots[1] == INLINE_EMPTY_U32)
        );
        assert!(incoming.remove(0));

        let mut sources = LinkSources::One(HostAddr::new(0x1000));
        for i in 1..=30_u64 {
            sources.insert(HostAddr::new(0x1000 + i * 4));
        }
        assert_eq!(sources.len(), 31);
        assert!(matches!(sources, LinkSources::Large(_)));
        for i in 1..=30_u64 {
            assert!(!sources.remove(HostAddr::new(0x1000 + i * 4)));
        }
        assert!(matches!(sources, LinkSources::One(addr) if addr == HostAddr::new(0x1000)));
        assert!(sources.remove(HostAddr::new(0x1000)));
    }

    #[test]
    fn compact_link_packing_and_chunked_unit_lookup_cover_boundaries() {
        for (site_word, veneer_delta) in [
            (0_u32, 0_i32),
            (1, -1),
            (131_072, 131_072),
            (SITE_WORD_OVERFLOW - 1, VENEER_WORD_MIN),
            (SITE_WORD_OVERFLOW - 1, VENEER_WORD_MAX),
            (SITE_WORD_OVERFLOW, VENEER_WORD_OVERFLOW),
        ] {
            let site = CompactLinkSite::new(
                0x1_0000,
                0,
                0xd503_201f,
                site_word,
                veneer_delta,
                ExitTag::Call,
            );
            assert_eq!(site.site_word(), site_word);
            assert_eq!(site.veneer_word_delta(), veneer_delta);
        }

        let mut units = ChunkedArena::<UnitLinkRecord>::default();
        let mut cursor = 0_u32;
        for i in 0..5000_u32 {
            let count = (i % 5) + 1;
            units.push(UnitLinkRecord::new(
                HostAddr::new(0x10_0000 + u64::from(i) * 64),
                cursor,
                count,
            ));
            cursor += count;
        }
        assert_eq!(units.find_unit_for_site(0), Some(0));
        assert_eq!(units.find_unit_for_site(cursor - 1), Some(4999));
        assert_eq!(units.find_unit_for_site(cursor), None);
        for check_unit in [0_u32, 1, 4095, 4096, 4999] {
            let rec = *units.get(check_unit);
            for s in rec.site_start..rec.site_start + rec.count() {
                assert_eq!(units.find_unit_for_site(s), Some(check_unit));
            }
        }
    }
}
