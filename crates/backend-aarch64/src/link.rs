use alloc::{boxed::Box, vec::Vec};
use core::num::NonZeroU64;

use hashbrown::{HashMap, HashSet};

use runtime::code::{
    CodeHeapPlatform, CodePatchWord, CompiledBlock, HostAddr, PublishedCodeLayout, patch_code_u64,
    patch_code_word, patch_code_words,
};
use runtime::execution::{ExitTag, LinkExit};
use runtime::sync::ParkingMutex;

const OVERFLOW_DELTA: i32 = i32::MIN;
const INLINE_EMPTY: u32 = u32::MAX;
const SMALL_SET_MAX: usize = 24;

#[inline]
fn encode_delta(base: u64, value: u64) -> Option<i32> {
    let delta = value.wrapping_sub(base) as i64;
    if delta > i64::from(OVERFLOW_DELTA) && delta <= i64::from(i32::MAX) {
        Some(delta as i32)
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

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct LinkSite {
    target_rip: u64,
    linked_target: Option<NonZeroU64>,
    fallback_word: u32,
    veneer_delta: i32,
    exit_delta: i32,
    exit_tag: ExitTag,
    retired: bool,
}

const _: () = assert!(core::mem::size_of::<LinkSite>() == 32);

impl LinkSite {
    #[inline]
    fn target(self) -> Option<HostAddr> {
        self.linked_target.map(|target| HostAddr::new(target.get()))
    }

    #[inline]
    fn veneer_addr(self, site_addr: HostAddr, overflow: &HashMap<HostAddr, HostAddr>) -> HostAddr {
        if self.veneer_delta == OVERFLOW_DELTA {
            *overflow
                .get(&site_addr)
                .unwrap_or_else(|| unreachable!("missing veneer overflow entry"))
        } else {
            HostAddr::new(
                site_addr
                    .get()
                    .wrapping_add(i64::from(self.veneer_delta) as u64),
            )
        }
    }

    #[inline]
    fn exit_rip(self, site_addr: HostAddr, overflow: &HashMap<HostAddr, u64>) -> u64 {
        if self.exit_delta == OVERFLOW_DELTA {
            *overflow
                .get(&site_addr)
                .unwrap_or_else(|| unreachable!("missing exit overflow entry"))
        } else {
            self.target_rip
                .wrapping_add(i64::from(self.exit_delta) as u64)
        }
    }

    #[inline]
    fn uses_veneer(self, site_addr: HostAddr) -> bool {
        self.target().is_some_and(|target| {
            direct_branch(site_addr, target, self.exit_tag == ExitTag::Call).is_none()
        })
    }
}

#[derive(Debug)]
pub(crate) struct LinkIndex {
    table: ParkingMutex<LinkTable>,
    platform: CodeHeapPlatform,
}

#[derive(Debug, Default)]
struct LinkTable {
    sites: HashMap<HostAddr, LinkSite>,
    outgoing: HashMap<HostAddr, LinkAddresses>,
    incoming: HashMap<HostAddr, LinkSources>,
    incoming_pages: HashMap<usize, LinkSources>,
    veneer_overflow: HashMap<HostAddr, HostAddr>,
    exit_overflow: HashMap<HostAddr, u64>,
}

#[derive(Clone, Debug)]
enum LinkAddresses {
    Inline([u32; 4]),
    Offsets(Box<[u32]>),
    Full(Box<[HostAddr]>),
}

const _: () = assert!(core::mem::size_of::<LinkAddresses>() == 24);

impl LinkAddresses {
    fn from_addrs(block: HostAddr, addrs: &[HostAddr]) -> Option<Self> {
        if addrs.is_empty() {
            return None;
        }
        let all_u32 = addrs.iter().all(|addr| {
            addr.get()
                .checked_sub(block.get())
                .and_then(|d| u32::try_from(d).ok())
                .is_some_and(|d| d != INLINE_EMPTY)
        });
        if all_u32 {
            if addrs.len() <= 4 {
                let mut slots = [INLINE_EMPTY; 4];
                for (slot, addr) in slots.iter_mut().zip(addrs.iter()) {
                    *slot = (addr.get() - block.get()) as u32;
                }
                Some(Self::Inline(slots))
            } else {
                let offsets: Vec<u32> = addrs
                    .iter()
                    .map(|addr| (addr.get() - block.get()) as u32)
                    .collect();
                Some(Self::Offsets(offsets.into_boxed_slice()))
            }
        } else {
            Some(Self::Full(addrs.to_vec().into_boxed_slice()))
        }
    }

    fn for_each(&self, block: HostAddr, mut apply: impl FnMut(HostAddr)) {
        match self {
            Self::Inline(slots) => {
                for &delta in slots {
                    if delta == INLINE_EMPTY {
                        break;
                    }
                    apply(HostAddr::new(block.get() + u64::from(delta)));
                }
            }
            Self::Offsets(offsets) => {
                for &delta in offsets.iter() {
                    apply(HostAddr::new(block.get() + u64::from(delta)));
                }
            }
            Self::Full(addresses) => {
                for &addr in addresses.iter() {
                    apply(addr);
                }
            }
        }
    }
}

#[derive(Debug)]
enum LinkSources {
    One(HostAddr),
    Small(Vec<HostAddr>),
    Large(Box<HashSet<HostAddr>>),
}

const _: () = assert!(core::mem::size_of::<LinkSources>() == 24);

impl LinkSources {
    fn insert(&mut self, site: HostAddr) {
        match self {
            Self::One(first) if *first == site => {}
            Self::One(first) => {
                let first = *first;
                let mut small = Vec::with_capacity(2);
                if first < site {
                    small.push(first);
                    small.push(site);
                } else {
                    small.push(site);
                    small.push(first);
                }
                *self = Self::Small(small);
            }
            Self::Small(small) => {
                if let Err(pos) = small.binary_search(&site) {
                    if small.len() < SMALL_SET_MAX {
                        small.insert(pos, site);
                    } else {
                        let mut large = HashSet::with_capacity(small.len() + 1);
                        large.extend(small.iter().copied());
                        large.insert(site);
                        *self = Self::Large(Box::new(large));
                    }
                }
            }
            Self::Large(large) => {
                large.insert(site);
            }
        }
    }

    fn remove(&mut self, site: HostAddr) -> bool {
        match self {
            Self::One(first) => *first == site,
            Self::Small(small) => {
                if let Ok(pos) = small.binary_search(&site) {
                    small.remove(pos);
                }
                if small.len() == 1 {
                    *self = Self::One(small[0]);
                    return false;
                }
                small.is_empty()
            }
            Self::Large(large) => {
                large.remove(&site);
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

    fn for_each(self, mut apply: impl FnMut(HostAddr)) {
        match self {
            Self::One(site) => apply(site),
            Self::Small(sites) => sites.into_iter().for_each(apply),
            Self::Large(sites) => sites.into_iter().for_each(apply),
        }
    }
}

fn unlink_from(
    incoming: &mut HashMap<HostAddr, LinkSources>,
    incoming_pages: &mut HashMap<usize, LinkSources>,
    site: HostAddr,
    target: HostAddr,
    page_size: usize,
) {
    let remove_target = incoming
        .get_mut(&target)
        .is_some_and(|sites| sites.remove(site));
    if remove_target {
        let _ = remove_target_from(incoming, incoming_pages, target, page_size);
    }
}

fn remove_target_from(
    incoming: &mut HashMap<HostAddr, LinkSources>,
    incoming_pages: &mut HashMap<usize, LinkSources>,
    target: HostAddr,
    page_size: usize,
) -> Option<LinkSources> {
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
    fn insert_incoming(&mut self, site: HostAddr, target: HostAddr, page_size: usize) {
        let new_target = !self.incoming.contains_key(&target);
        match self.incoming.entry(target) {
            hashbrown::hash_map::Entry::Occupied(mut sources) => {
                sources.get_mut().insert(site);
            }
            hashbrown::hash_map::Entry::Vacant(sources) => {
                sources.insert(LinkSources::One(site));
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

    fn remove_target(&mut self, target: HostAddr, page_size: usize) -> Option<LinkSources> {
        remove_target_from(
            &mut self.incoming,
            &mut self.incoming_pages,
            target,
            page_size,
        )
    }

    fn unlink(&mut self, site: HostAddr, target: HostAddr, page_size: usize) {
        unlink_from(
            &mut self.incoming,
            &mut self.incoming_pages,
            site,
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

    pub(crate) fn publish(&self, layout: PublishedCodeLayout, pending: &[PendingLink]) {
        if pending.is_empty() {
            return;
        }

        let mut table = self.table.lock();
        let block = HostAddr::new(layout.hot_base.get());
        let mut stack_addrs = [HostAddr::new(0); 8];
        let mut stack_len = 0_usize;
        let mut heap_addrs = Vec::new();
        let pending_count = pending.len();
        table.sites.reserve(pending_count);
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
            let site_key = HostAddr::new(site_addr);
            let veneer_delta = match encode_delta(site_addr, veneer_addr) {
                Some(delta) => delta,
                None => {
                    table
                        .veneer_overflow
                        .insert(site_key, HostAddr::new(veneer_addr));
                    OVERFLOW_DELTA
                }
            };
            let exit_delta = match encode_delta(pending.target_rip, pending.exit_rip) {
                Some(delta) => delta,
                None => {
                    table.exit_overflow.insert(site_key, pending.exit_rip);
                    OVERFLOW_DELTA
                }
            };
            let previous = table.sites.insert(
                site_key,
                LinkSite {
                    target_rip: pending.target_rip,
                    linked_target: None,
                    fallback_word,
                    veneer_delta,
                    exit_delta,
                    exit_tag: pending.exit_tag,
                    retired: false,
                },
            );
            debug_assert!(
                previous.is_none(),
                "published code addresses must be unique"
            );
            if heap_addrs.is_empty() && stack_len < stack_addrs.len() {
                stack_addrs[stack_len] = site_key;
                stack_len += 1;
            } else {
                if heap_addrs.is_empty() {
                    heap_addrs.reserve(pending_count);
                    heap_addrs.extend_from_slice(&stack_addrs[..stack_len]);
                }
                heap_addrs.push(site_key);
            }
        }
        let collected = if heap_addrs.is_empty() {
            &stack_addrs[..stack_len]
        } else {
            heap_addrs.as_slice()
        };
        if let Some(outgoing) = LinkAddresses::from_addrs(block, collected) {
            let previous = table.outgoing.insert(block, outgoing);
            debug_assert!(previous.is_none(), "published blocks must be unique");
        }
    }

    pub(crate) fn exit(&self, site_addr: u64) -> Option<LinkExit> {
        let table = self.table.lock();
        let site_key = HostAddr::new(site_addr);
        let site = table.sites.get(&site_key)?;
        Some(LinkExit {
            target_rip: site.target_rip,
            exit_rip: site.exit_rip(site_key, &table.exit_overflow),
            exit_tag: site.exit_tag,
        })
    }

    pub(crate) fn patch(&self, site_addr: u64, linked_target: u64, cache_target: u64) -> bool {
        let page_size = (self.platform.page_size)().max(1);
        let site_addr = HostAddr::new(site_addr);
        let mut table = self.table.lock();
        let Some(site) = table.sites.get(&site_addr).copied() else {
            return false;
        };
        if site.retired {
            return false;
        }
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
        let veneer_addr = site.veneer_addr(site_addr, &table.veneer_overflow);
        let (word, via_veneer) = match direct_branch(site_addr, target, call) {
            Some(word) => (word, false),
            None => {
                let Some(word) = direct_branch(site_addr, veneer_addr, call) else {
                    return false;
                };
                (word, true)
            }
        };

        let previous = site.target();
        let previous_via_veneer = site.uses_veneer(site_addr);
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
            table.unlink(site_addr, previous, page_size);
        }
        table.insert_incoming(site_addr, target, page_size);
        let Some(site) = table.sites.get_mut(&site_addr) else {
            unreachable!("link site disappeared while locked");
        };
        site.linked_target = Some(target_id);
        patch_code_word(&self.platform, site_addr, word);
        true
    }

    pub(crate) fn invalidate(&self, block: CompiledBlock) {
        let layout = block.layout();
        let start = HostAddr::new(layout.hot_base.get());
        let page_size = (self.platform.page_size)().max(1);
        let mut table = self.table.lock();
        let mut patches = alloc::vec::Vec::new();

        {
            let LinkTable {
                sites,
                outgoing,
                incoming,
                incoming_pages,
                ..
            } = &mut *table;
            if let Some(outgoing) = outgoing.get(&start) {
                outgoing.for_each(start, |site_addr| {
                    if let Some(target) = sites.get(&site_addr).and_then(|site| site.target()) {
                        unlink_from(incoming, incoming_pages, site_addr, target, page_size);
                    }
                    if let Some(site) = sites.get_mut(&site_addr) {
                        site.linked_target = None;
                        site.retired = true;
                        patches.push(CodePatchWord {
                            addr: site_addr,
                            word: site.fallback_word,
                        });
                    }
                });
            }
        }

        let mut targets = alloc::vec::Vec::new();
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
            }
        }
        targets.sort_unstable();
        targets.dedup();
        for target in targets {
            let Some(incoming) = table.remove_target(target, page_size) else {
                continue;
            };
            incoming.for_each(|patch| {
                let Some(site) = table.sites.get_mut(&patch) else {
                    return;
                };
                if site.target() == Some(target) {
                    site.linked_target = None;
                    patches.push(CodePatchWord {
                        addr: patch,
                        word: site.fallback_word,
                    });
                }
            });
        }
        patch_code_words(&self.platform, &mut patches);
    }

    pub(crate) fn reactivate(&self, block: CompiledBlock) {
        let start = HostAddr::new(block.code_start.get().get());
        let mut table = self.table.lock();
        let LinkTable {
            sites, outgoing, ..
        } = &mut *table;
        let Some(outgoing) = outgoing.get(&start) else {
            return;
        };
        outgoing.for_each(start, |site_addr| {
            if let Some(site) = sites.get_mut(&site_addr) {
                debug_assert!(site.linked_target.is_none());
                site.retired = false;
            }
        });
    }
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
        for index in 0..4096_u64 {
            table.insert_incoming(HostAddr::new(0x40_0000 + index * 4), target, 4096);
        }

        assert_eq!(
            table.incoming.get(&target).map(LinkSources::len),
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
}
