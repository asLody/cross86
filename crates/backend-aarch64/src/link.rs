use alloc::vec::Vec;
use core::num::NonZeroU64;

use hashbrown::{HashMap, HashSet};

use runtime::code::{
    CodeHeapPlatform, CodePatchWord, CompiledBlock, HostAddr, PublishedCodeLayout, patch_code_u64,
    patch_code_word, patch_code_words,
};
use runtime::execution::{ExitTag, LinkExit};
use runtime::sync::ParkingMutex;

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
    veneer_addr: HostAddr,
    fallback_word: u32,
    target_rip: u64,
    exit_rip: u64,
    exit_tag: ExitTag,
    linked_target: Option<NonZeroU64>,
    retired: bool,
}

impl LinkSite {
    #[inline]
    fn target(self) -> Option<HostAddr> {
        self.linked_target.map(|target| HostAddr::new(target.get()))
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
    incoming_pages: HashMap<usize, HashSet<HostAddr>>,
}

#[derive(Clone, Debug)]
enum LinkAddresses {
    One(HostAddr),
    Multiple(Vec<HostAddr>),
}

impl LinkAddresses {
    fn push(addresses: &mut Option<Self>, address: HostAddr) {
        match addresses {
            None => *addresses = Some(Self::One(address)),
            Some(Self::One(first)) => {
                let first = *first;
                let mut multiple = Vec::with_capacity(2);
                multiple.push(first);
                multiple.push(address);
                *addresses = Some(Self::Multiple(multiple));
            }
            Some(Self::Multiple(multiple)) => multiple.push(address),
        }
    }

    fn for_each(self, mut apply: impl FnMut(HostAddr)) {
        match self {
            Self::One(address) => apply(address),
            Self::Multiple(addresses) => addresses.into_iter().for_each(apply),
        }
    }
}

#[derive(Debug)]
enum LinkSources {
    One(HostAddr),
    Multiple(HashSet<HostAddr>),
}

impl LinkSources {
    fn insert(&mut self, site: HostAddr) {
        match self {
            Self::One(first) if *first == site => {}
            Self::One(first) => {
                let first = *first;
                let mut multiple = HashSet::with_capacity(2);
                multiple.insert(first);
                multiple.insert(site);
                *self = Self::Multiple(multiple);
            }
            Self::Multiple(multiple) => {
                multiple.insert(site);
            }
        }
    }

    fn remove(&mut self, site: HostAddr) -> bool {
        match self {
            Self::One(first) => *first == site,
            Self::Multiple(multiple) => {
                multiple.remove(&site);
                if multiple.len() == 1 {
                    let remaining = *multiple
                        .iter()
                        .next()
                        .unwrap_or_else(|| unreachable!("one source remains"));
                    *self = Self::One(remaining);
                    return false;
                }
                multiple.is_empty()
            }
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        match self {
            Self::One(_) => 1,
            Self::Multiple(multiple) => multiple.len(),
        }
    }

    fn for_each(self, mut apply: impl FnMut(HostAddr)) {
        match self {
            Self::One(site) => apply(site),
            Self::Multiple(sites) => sites.into_iter().for_each(apply),
        }
    }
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
            self.incoming_pages
                .entry(target.get() as usize / page_size)
                .or_default()
                .insert(target);
        }
    }

    fn remove_target(&mut self, target: HostAddr, page_size: usize) -> Option<LinkSources> {
        let incoming = self.incoming.remove(&target)?;
        let page = target.get() as usize / page_size;
        let remove_page = self.incoming_pages.get_mut(&page).is_some_and(|targets| {
            targets.remove(&target);
            targets.is_empty()
        });
        if remove_page {
            self.incoming_pages.remove(&page);
        }
        Some(incoming)
    }

    fn unlink(&mut self, site: HostAddr, target: HostAddr, page_size: usize) {
        let remove_target = self
            .incoming
            .get_mut(&target)
            .is_some_and(|sites| sites.remove(site));
        if remove_target {
            let _ = self.remove_target(target, page_size);
        }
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
        let mut outgoing = None;
        table.sites.reserve(pending.len());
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
            let previous = table.sites.insert(
                HostAddr::new(site_addr),
                LinkSite {
                    veneer_addr: HostAddr::new(veneer_addr),
                    fallback_word,
                    target_rip: pending.target_rip,
                    exit_rip: pending.exit_rip,
                    exit_tag: pending.exit_tag,
                    linked_target: None,
                    retired: false,
                },
            );
            debug_assert!(
                previous.is_none(),
                "published code addresses must be unique"
            );
            LinkAddresses::push(&mut outgoing, HostAddr::new(site_addr));
        }
        if let Some(outgoing) = outgoing {
            let previous = table.outgoing.insert(block, outgoing);
            debug_assert!(previous.is_none(), "published blocks must be unique");
        }
    }

    pub(crate) fn exit(&self, site_addr: u64) -> Option<LinkExit> {
        let table = self.table.lock();
        let site = table.sites.get(&HostAddr::new(site_addr))?;
        Some(LinkExit {
            target_rip: site.target_rip,
            exit_rip: site.exit_rip,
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
        let (word, via_veneer) = match direct_branch(site_addr, target, call) {
            Some(word) => (word, false),
            None => {
                let Some(word) = direct_branch(site_addr, site.veneer_addr, call) else {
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
            let Some(target_addr) = site.veneer_addr.get().checked_add(8) else {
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

        if let Some(outgoing) = table.outgoing.get(&start).cloned() {
            outgoing.for_each(|site_addr| {
                if let Some(target) = table.sites.get(&site_addr).and_then(|site| site.target()) {
                    table.unlink(site_addr, target, page_size);
                }
                if let Some(site) = table.sites.get_mut(&site_addr) {
                    site.linked_target = None;
                    site.retired = true;
                    patches.push(CodePatchWord {
                        addr: site_addr,
                        word: site.fallback_word,
                    });
                }
            });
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
                    targets.extend(
                        page_targets
                            .iter()
                            .copied()
                            .filter(|target| *target >= r_start && *target < r_end),
                    );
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
        let Some(outgoing) = table.outgoing.get(&start).cloned() else {
            return;
        };
        outgoing.for_each(|site_addr| {
            if let Some(site) = table.sites.get_mut(&site_addr) {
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
            NonZeroU64::new(slab_base)
                .unwrap_or_else(|| unreachable!("stack address is nonzero")),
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
}
