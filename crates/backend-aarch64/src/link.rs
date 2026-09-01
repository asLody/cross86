use alloc::vec::Vec;

use hashbrown::{HashMap, HashSet};
use smallvec::SmallVec;

use runtime::code::{
    CodeHeapPlatform, CodePatchWord, CompiledBlock, HostAddr, patch_code_u64, patch_code_word,
    patch_code_words,
};
use runtime::execution::{ExitTag, LinkExit, LinkPatchResult, LinkSlotRequest};
use runtime::sync::SpinMutex;

const LINK_SCRATCH: u32 = 2;
const LINK_SLOT_REQUEST: LinkSlotRequest = LinkSlotRequest::new(16, 16, (1 << 27) - 4);

#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct PendingLink {
    pub(crate) site_offset: u32,
    pub(crate) fallback_word: u32,
    pub(crate) target_rip: u64,
    pub(crate) exit_rip: u64,
    pub(crate) exit_tag: ExitTag,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct LinkSite {
    veneer_addr: Option<HostAddr>,
    fallback_word: u32,
    target_rip: u64,
    exit_rip: u64,
    exit_tag: ExitTag,
    linked_target: Option<HostAddr>,
    retired: bool,
}

impl LinkSite {
    #[inline]
    fn uses_veneer(self, site_addr: HostAddr) -> bool {
        self.linked_target.is_some_and(|target| {
            direct_branch(site_addr, target, self.exit_tag == ExitTag::Call).is_none()
        })
    }
}

#[derive(Debug)]
pub(crate) struct LinkIndex {
    table: SpinMutex<LinkTable>,
    platform: CodeHeapPlatform,
}

#[derive(Debug, Default)]
struct LinkTable {
    sites: HashMap<HostAddr, LinkSite>,
    outgoing: HashMap<HostAddr, SmallVec<[HostAddr; 1]>>,
    incoming: HashMap<HostAddr, SmallVec<[HostAddr; 1]>>,
    incoming_pages: HashMap<usize, HashSet<HostAddr>>,
}

impl LinkTable {
    fn insert_incoming(&mut self, site: HostAddr, target: HostAddr, page_size: usize) {
        let sources = self.incoming.entry(target).or_default();
        let first = sources.is_empty();
        if !sources.contains(&site) {
            sources.push(site);
        }
        if first {
            self.incoming_pages
                .entry(target.get() as usize / page_size)
                .or_default()
                .insert(target);
        }
    }

    fn remove_target(
        &mut self,
        target: HostAddr,
        page_size: usize,
    ) -> Option<SmallVec<[HostAddr; 1]>> {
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
        let remove_target = self.incoming.get_mut(&target).is_some_and(|sites| {
            if let Some(index) = sites.iter().position(|&candidate| candidate == site) {
                sites.swap_remove(index);
            }
            sites.is_empty()
        });
        if remove_target {
            let _ = self.remove_target(target, page_size);
        }
    }
}

impl LinkIndex {
    pub(crate) fn new(platform: CodeHeapPlatform) -> Self {
        Self {
            table: SpinMutex::new(LinkTable::default()),
            platform,
        }
    }

    pub(crate) fn publish(
        &self,
        entry: u64,
        link_miss_entry: u64,
        pending: alloc::vec::Vec<PendingLink>,
    ) {
        if pending.is_empty() {
            return;
        }

        let mut table = self.table.lock();
        let block = HostAddr::new(entry);
        let link_miss_entry = (link_miss_entry != 0).then_some(HostAddr::new(link_miss_entry));
        let mut outgoing = SmallVec::with_capacity(pending.len());
        let mut patches = Vec::new();
        table.sites.reserve(pending.len());
        for pending in pending {
            let Some(site_addr) = entry.checked_add(u64::from(pending.site_offset)) else {
                continue;
            };
            let site_addr = HostAddr::new(site_addr);
            let fallback_word = link_miss_entry
                .and_then(|target| direct_branch(site_addr, target, true))
                .unwrap_or(pending.fallback_word);
            if fallback_word != pending.fallback_word {
                patches.push(CodePatchWord {
                    addr: site_addr,
                    word: fallback_word,
                });
            }
            let previous = table.sites.insert(
                site_addr,
                LinkSite {
                    veneer_addr: None,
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
            outgoing.push(site_addr);
        }
        if !outgoing.is_empty() {
            let previous = table.outgoing.insert(block, outgoing);
            debug_assert!(previous.is_none(), "published blocks must be unique");
        }
        patch_code_words(&self.platform, &mut patches);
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

    pub(crate) fn patch(
        &self,
        site_addr: u64,
        call_target: u64,
        branch_target: u64,
        slot_addr: Option<u64>,
    ) -> LinkPatchResult {
        let page_size = (self.platform.page_size)().max(1);
        let site_addr = HostAddr::new(site_addr);
        let mut table = self.table.lock();
        let Some(site) = table.sites.get(&site_addr).copied() else {
            return LinkPatchResult::Unavailable;
        };
        if site.retired {
            return LinkPatchResult::Unavailable;
        }
        let target = if site.exit_tag == ExitTag::Call {
            call_target
        } else {
            branch_target
        };
        if target == 0 {
            return LinkPatchResult::Unavailable;
        }
        let target = HostAddr::new(target);
        let call = site.exit_tag == ExitTag::Call;
        let (word, veneer) = match direct_branch(site_addr, target, call) {
            Some(word) => (word, None),
            None => {
                let veneer = site
                    .veneer_addr
                    .or_else(|| slot_addr.filter(|&addr| addr != 0).map(HostAddr::new));
                let Some(veneer) = veneer else {
                    return LinkPatchResult::NeedsSlot(LINK_SLOT_REQUEST);
                };
                let Some(word) = direct_branch(site_addr, veneer, call) else {
                    return LinkPatchResult::Unavailable;
                };
                (word, Some(veneer))
            }
        };
        let via_veneer = veneer.is_some();

        let previous = site.linked_target;
        let previous_via_veneer = site.uses_veneer(site_addr);
        if previous == Some(target) && previous_via_veneer == via_veneer {
            return LinkPatchResult::Complete;
        }
        if previous_via_veneer && previous != Some(target) {
            patch_code_word(&self.platform, site_addr, site.fallback_word);
        }
        if let Some(veneer) = veneer {
            if site.veneer_addr == Some(veneer) {
                let Some(target_addr) = veneer.get().checked_add(8) else {
                    return LinkPatchResult::Unavailable;
                };
                patch_code_u64(&self.platform, HostAddr::new(target_addr), target.get());
            } else if !initialize_veneer(&self.platform, veneer, target) {
                return LinkPatchResult::Unavailable;
            }
        }
        if let Some(previous) = previous {
            table.unlink(site_addr, previous, page_size);
        }
        table.insert_incoming(site_addr, target, page_size);
        let Some(site) = table.sites.get_mut(&site_addr) else {
            unreachable!("link site disappeared while locked");
        };
        site.linked_target = Some(target);
        site.veneer_addr = site.veneer_addr.or(veneer);
        patch_code_word(&self.platform, site_addr, word);
        LinkPatchResult::Complete
    }

    pub(crate) fn invalidate(&self, block: CompiledBlock) {
        let code_start = block.code_start.get().get();
        let start = HostAddr::new(code_start);
        let Some(end_addr) = code_start.checked_add(u64::from(block.code_len_bytes)) else {
            return;
        };
        let end = HostAddr::new(end_addr);
        let page_size = (self.platform.page_size)().max(1);
        let mut table = self.table.lock();
        let mut patches = alloc::vec::Vec::new();

        if let Some(outgoing) = table.outgoing.get(&start).cloned() {
            for site_addr in outgoing {
                if let Some(target) = table
                    .sites
                    .get(&site_addr)
                    .and_then(|site| site.linked_target)
                {
                    table.unlink(site_addr, target, page_size);
                }
                if let Some(site) = table.sites.get_mut(&site_addr) {
                    // A racing thread may already hold this continuation.
                    // Preserve its immutable exit description so the fallback
                    // can reconstruct guest control flow, but never patch the
                    // retired source again.
                    site.linked_target = None;
                    site.retired = true;
                    patches.push(CodePatchWord {
                        addr: site_addr,
                        word: site.fallback_word,
                    });
                }
            }
        }

        let first_page = start.get() as usize / page_size;
        let last_page = end.get().saturating_sub(1) as usize / page_size;
        let mut targets = alloc::vec::Vec::new();
        for page in first_page..=last_page {
            if let Some(page_targets) = table.incoming_pages.get(&page) {
                targets.extend(
                    page_targets
                        .iter()
                        .copied()
                        .filter(|target| *target >= start && *target < end),
                );
            }
        }
        for target in targets {
            let Some(incoming) = table.remove_target(target, page_size) else {
                continue;
            };
            for patch in incoming {
                let Some(site) = table.sites.get_mut(&patch) else {
                    continue;
                };
                if site.linked_target == Some(target) {
                    site.linked_target = None;
                    patches.push(CodePatchWord {
                        addr: patch,
                        word: site.fallback_word,
                    });
                }
            }
        }
        patch_code_words(&self.platform, &mut patches);
    }

    pub(crate) fn reactivate(&self, block: CompiledBlock) {
        let start = HostAddr::new(block.code_start.get().get());
        let mut table = self.table.lock();
        let Some(outgoing) = table.outgoing.get(&start).cloned() else {
            return;
        };
        for site_addr in outgoing {
            if let Some(site) = table.sites.get_mut(&site_addr) {
                debug_assert!(site.linked_target.is_none());
                site.retired = false;
            }
        }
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

fn initialize_veneer(platform: &CodeHeapPlatform, veneer: HostAddr, target: HostAddr) -> bool {
    let Some(second) = veneer.get().checked_add(4) else {
        return false;
    };
    let Some(literal) = veneer.get().checked_add(8) else {
        return false;
    };
    let Some(literal_high) = veneer.get().checked_add(12) else {
        return false;
    };
    let target = target.get();
    let mut words = [
        CodePatchWord {
            addr: veneer,
            word: aarch64_asm::enc::ldr_literal(1, LINK_SCRATCH, 2),
        },
        CodePatchWord {
            addr: HostAddr::new(second),
            word: aarch64_asm::enc::br(LINK_SCRATCH),
        },
        CodePatchWord {
            addr: HostAddr::new(literal),
            word: target as u32,
        },
        CodePatchWord {
            addr: HostAddr::new(literal_high),
            word: (target >> 32) as u32,
        },
    ];
    patch_code_words(platform, &mut words);
    true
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

        assert_eq!(table.incoming.get(&target).map(SmallVec::len), Some(4096));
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
            source_addr,
            0,
            alloc::vec![PendingLink {
                site_offset: 0,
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
        assert!(
            index
                .patch(
                    record_addr,
                    target_block.entry_addr(),
                    target_block.entry_addr(),
                    None,
                )
                .is_complete()
        );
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
        assert!(
            !index
                .patch(
                    record_addr,
                    target_block.entry_addr(),
                    target_block.entry_addr(),
                    None,
                )
                .is_complete()
        );
    }

    #[test]
    fn publication_branches_directly_to_a_near_shared_miss() {
        let fallback = aarch64_asm::enc::bl(1);
        let mut source = [fallback, 0, 0, 0];
        let source_addr = source.as_mut_ptr() as u64;
        let shared_miss = source_addr + 12;
        let index = LinkIndex::new(platform());
        index.publish(
            source_addr,
            shared_miss,
            alloc::vec![PendingLink {
                site_offset: 0,
                fallback_word: fallback,
                target_rip: 0x2000,
                exit_rip: 0x1000,
                exit_tag: ExitTag::Branch,
            }],
        );

        assert_eq!(source[0], aarch64_asm::enc::bl(3));
        assert_eq!(
            index
                .table
                .lock()
                .sites
                .get(&HostAddr::new(source_addr))
                .map(|site| site.fallback_word),
            Some(aarch64_asm::enc::bl(3))
        );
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
            source_addr,
            0,
            alloc::vec![PendingLink {
                site_offset: 0,
                fallback_word: fallback,
                target_rip: 0x2000,
                exit_rip: 0x1000,
                exit_tag: ExitTag::Branch,
            }],
        );

        assert!(
            index
                .patch(
                    source_addr,
                    first_block.entry_addr(),
                    first_block.entry_addr(),
                    None,
                )
                .is_complete()
        );
        assert!(
            index
                .patch(
                    source_addr,
                    second_block.entry_addr(),
                    second_block.entry_addr(),
                    None,
                )
                .is_complete()
        );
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
            source_addr,
            0,
            alloc::vec![PendingLink {
                site_offset: 0,
                fallback_word: fallback,
                target_rip: 0x2000,
                exit_rip: 0x1000,
                exit_tag: ExitTag::Branch,
            }],
        );
        assert!(
            index
                .patch(
                    source_addr,
                    target_block.entry_addr(),
                    target_block.entry_addr(),
                    None,
                )
                .is_complete()
        );

        index.invalidate(block(&mut source));
        assert!(index.table.lock().incoming.is_empty());
        assert_eq!(source[0], fallback);
        assert!(index.exit(source_addr).is_some());
        assert!(
            !index
                .patch(
                    source_addr,
                    target_block.entry_addr(),
                    target_block.entry_addr(),
                    None,
                )
                .is_complete()
        );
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
                source_addr,
                0,
                alloc::vec![PendingLink {
                    site_offset: 0,
                    fallback_word: fallback,
                    target_rip,
                    exit_rip: 0x1000,
                    exit_tag: ExitTag::Branch,
                }],
            );
        }
        assert!(
            index
                .patch(
                    first_source.as_ptr() as u64,
                    inside_target,
                    inside_target,
                    None,
                )
                .is_complete()
        );
        assert!(
            index
                .patch(
                    second_source.as_ptr() as u64,
                    adjacent_target,
                    adjacent_target,
                    None,
                )
                .is_complete()
        );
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
    fn republishing_a_source_reenables_linking() {
        let fallback = aarch64_asm::enc::b(1);
        let mut source = [fallback, 0, 0, 0];
        let mut target = [0_u32; 4];
        let source_addr = source.as_mut_ptr() as u64;
        let source_block = block(&mut source);
        let target_block = block(&mut target);
        let index = LinkIndex::new(platform());
        index.publish(
            source_addr,
            0,
            alloc::vec![PendingLink {
                site_offset: 0,
                fallback_word: fallback,
                target_rip: 0x2000,
                exit_rip: 0x1000,
                exit_tag: ExitTag::Branch,
            }],
        );

        index.invalidate(source_block);
        assert!(
            !index
                .patch(
                    source_addr,
                    target_block.entry_addr(),
                    target_block.entry_addr(),
                    None,
                )
                .is_complete()
        );

        index.reactivate(source_block);
        assert!(
            index
                .patch(
                    source_addr,
                    target_block.entry_addr(),
                    target_block.entry_addr(),
                    None,
                )
                .is_complete()
        );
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
        let mut source = AlignedCode([fallback, 0, 0, 0, 0, 0, 0, 0]);
        let source_addr = source.0.as_mut_ptr() as u64;
        let site_addr = source_addr;
        let target = source_addr + (1_u64 << 28);
        let index = LinkIndex::new(platform());
        index.publish(
            source_addr,
            0,
            alloc::vec![PendingLink {
                site_offset: 0,
                fallback_word: fallback,
                target_rip: 0x2000,
                exit_rip: 0x1000,
                exit_tag: ExitTag::Call,
            }],
        );

        assert_eq!(
            index.patch(site_addr, target, target, None),
            LinkPatchResult::NeedsSlot(LINK_SLOT_REQUEST)
        );
        assert!(
            index
                .patch(site_addr, target, target, Some(source_addr + 16))
                .is_complete()
        );
        assert_eq!(source.0[0], aarch64_asm::enc::bl(4));
        assert_eq!(source.0[4], aarch64_asm::enc::ldr_literal(1, 2, 2));
        assert_eq!(source.0[5], aarch64_asm::enc::br(2));
        assert_eq!(
            u64::from(source.0[6]) | (u64::from(source.0[7]) << 32),
            target
        );
    }
}
