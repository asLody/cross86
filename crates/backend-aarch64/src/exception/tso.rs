use core::sync::atomic::{AtomicU32, Ordering};

use runtime::code::{CodeHeapPlatform, HostAddr, PublishedCodeLayout, patch_code_word};

use crate::compile::tso::TsoPatch;

use super::{FaultAction, HostFaultKind};

const ACTIVE: u32 = 0;
const PATCHING: u32 = 1;
const PATCHED: u32 = 2;
const STATE_MASK: u32 = 0x3;

#[derive(Copy, Clone, Debug)]
pub(super) enum TsoRole {
    Hot,
    Cold,
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct TsoSiteSpec {
    fault_word_and_kind: u32,
    fallback_word: u32,
}

impl TsoSiteSpec {
    pub(crate) fn new(layout: PublishedCodeLayout, patch: TsoPatch) -> Option<Self> {
        let (fault_offset, fallback_offset, is_store) = match patch {
            TsoPatch::Load {
                fault_offset,
                fallback_offset,
                ..
            } => (fault_offset, fallback_offset, false),
            TsoPatch::Store {
                fault_offset,
                fallback_offset,
                ..
            } => (fault_offset, fallback_offset, true),
        };
        if (fault_offset & 3) != 0 || (fallback_offset & 3) != 0 {
            return None;
        }
        let fault_word = fault_offset / 4;
        let fallback_word = fallback_offset / 4;
        if fault_word > (u32::MAX >> 2) || fallback_word > (u32::MAX >> 2) {
            return None;
        }
        let fault_pc = layout.logical_to_pc(fault_offset)?;
        let fallback_pc = layout.logical_to_pc(fallback_offset)?;
        let _ = branch_to(fault_pc, fallback_pc)?;
        Some(Self {
            fault_word_and_kind: (fault_word << 1) | u32::from(is_store),
            fallback_word,
        })
    }

    #[inline]
    pub(crate) const fn hot_pc(self, layout: PublishedCodeLayout) -> Option<u64> {
        layout.logical_to_pc((self.fault_word_and_kind >> 1) << 2)
    }
}

#[derive(Debug)]
#[repr(C)]
pub(crate) struct TsoSite {
    fault_word_and_kind: u32,
    fallback_word_and_state: AtomicU32,
}

const _: () = assert!(core::mem::size_of::<TsoSite>() == 8);
const _: () = assert!(core::mem::align_of::<TsoSite>() == 4);

impl TsoSite {
    #[inline]
    pub(crate) const fn from_spec(spec: TsoSiteSpec) -> Self {
        Self {
            fault_word_and_kind: spec.fault_word_and_kind,
            fallback_word_and_state: AtomicU32::new((spec.fallback_word << 2) | ACTIVE),
        }
    }

    #[cfg(test)]
    pub(super) fn new(layout: PublishedCodeLayout, patch: TsoPatch) -> Option<Self> {
        TsoSiteSpec::new(layout, patch).map(Self::from_spec)
    }

    #[inline]
    const fn is_store(&self) -> bool {
        (self.fault_word_and_kind & 1) != 0
    }

    #[inline]
    pub(crate) const fn hot_pc(&self, layout: PublishedCodeLayout) -> u64 {
        match layout.logical_to_pc((self.fault_word_and_kind >> 1) << 2) {
            Some(pc) => pc,
            None => 0,
        }
    }

    #[inline]
    pub(crate) fn cold_pc(&self, layout: PublishedCodeLayout) -> Option<u64> {
        let fallback_word = self.fallback_word_and_state.load(Ordering::Relaxed) >> 2;
        let fallback_pc = layout.logical_to_pc(fallback_word << 2)?;
        if self.is_store() {
            Some(fallback_pc.wrapping_add(4))
        } else {
            Some(fallback_pc)
        }
    }

    pub(super) fn resolve(
        &self,
        layout: PublishedCodeLayout,
        role: TsoRole,
        kind: HostFaultKind,
        platform: &CodeHeapPlatform,
    ) -> FaultAction {
        let fault_pc = self.hot_pc(layout);
        if matches!(role, TsoRole::Cold) {
            return FaultAction::Recover { state_pc: fault_pc };
        }
        if !matches!(kind, HostFaultKind::Alignment) {
            return FaultAction::Recover { state_pc: fault_pc };
        }
        let raw = self.fallback_word_and_state.load(Ordering::Acquire);
        let prefix = raw & !STATE_MASK;
        let fallback_word = raw >> 2;
        let Some(fallback_pc) = layout.logical_to_pc(fallback_word << 2) else {
            return FaultAction::Unhandled;
        };
        match raw & STATE_MASK {
            PATCHED => {
                return FaultAction::Redirect {
                    host_pc: fallback_pc,
                };
            }
            PATCHING => return FaultAction::Busy,
            ACTIVE => {}
            _ => return FaultAction::Unhandled,
        }
        if self
            .fallback_word_and_state
            .compare_exchange(
                prefix | ACTIVE,
                prefix | PATCHING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return FaultAction::Busy;
        }
        if let Some(branch_word) = branch_to(fault_pc, fallback_pc) {
            patch_code_word(platform, HostAddr::new(fault_pc), branch_word);
        }
        self.fallback_word_and_state
            .store(prefix | PATCHED, Ordering::Release);
        FaultAction::Redirect {
            host_pc: fallback_pc,
        }
    }
}

fn branch_to(source: u64, target: u64) -> Option<u32> {
    let delta_bytes = i128::from(target) - i128::from(source);
    if delta_bytes & 3 != 0 {
        return None;
    }
    let delta_words = delta_bytes / 4;
    if !(-(1_i128 << 25)..(1_i128 << 25)).contains(&delta_words) {
        return None;
    }
    Some(aarch64_asm::enc::b(delta_words as i32))
}

#[cfg(test)]
mod tests {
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

    #[test]
    fn load_redirects_and_retries_stale_alignment_faults() {
        let relaxed = aarch64_asm::encode::ldur(1, 2, 1, 0);
        let branch = aarch64_asm::enc::b(1);
        let mut words = [
            0,
            relaxed,
            aarch64_asm::enc::dmb(0x9),
            aarch64_asm::enc::b(-2),
        ];
        let entry = words.as_mut_ptr() as u64;
        let layout = PublishedCodeLayout::contiguous(
            core::num::NonZeroU64::new(entry).unwrap_or_else(|| unreachable!()),
            16,
        );
        let site = TsoSite::new(
            layout,
            TsoPatch::Load {
                fault_offset: 0,
                fallback_offset: 4,
                branch_word: branch,
            },
        )
        .unwrap_or_else(|| panic!("valid load fixup"));
        let platform = platform();

        assert_eq!(
            site.resolve(layout, TsoRole::Hot, HostFaultKind::Access, &platform),
            FaultAction::Recover { state_pc: entry }
        );
        assert_eq!(words[0], 0);
        assert_eq!(
            site.resolve(layout, TsoRole::Hot, HostFaultKind::Alignment, &platform),
            FaultAction::Redirect { host_pc: entry + 4 }
        );
        assert_eq!(words[0], branch);
        assert_eq!(words[1], relaxed);
        assert_eq!(words[2], aarch64_asm::enc::dmb(0x9));
        assert_eq!(site.cold_pc(layout), Some(entry + 4));
        assert_eq!(
            site.resolve(layout, TsoRole::Cold, HostFaultKind::Access, &platform),
            FaultAction::Recover { state_pc: entry }
        );
        assert_eq!(
            site.resolve(layout, TsoRole::Hot, HostFaultKind::Alignment, &platform),
            FaultAction::Redirect { host_pc: entry + 4 }
        );
    }

    #[test]
    fn store_rewrite_redirects_to_the_existing_cold_sequence() {
        let branch = aarch64_asm::enc::b(1);
        let mut words = [0_u32; 5];
        let entry = words.as_mut_ptr() as u64;
        let layout = PublishedCodeLayout::contiguous(
            core::num::NonZeroU64::new(entry).unwrap_or_else(|| unreachable!()),
            20,
        );
        let site = TsoSite::new(
            layout,
            TsoPatch::Store {
                fault_offset: 0,
                fallback_offset: 4,
                branch_word: branch,
            },
        )
        .unwrap_or_else(|| panic!("valid store fixup"));
        let platform = platform();

        assert_eq!(
            site.resolve(layout, TsoRole::Hot, HostFaultKind::Access, &platform),
            FaultAction::Recover { state_pc: entry }
        );
        assert_eq!(words, [0; 5]);
        assert_eq!(
            site.resolve(layout, TsoRole::Hot, HostFaultKind::Alignment, &platform),
            FaultAction::Redirect { host_pc: entry + 4 }
        );

        assert_eq!(words[0], branch);
        assert_eq!(
            site.resolve(layout, TsoRole::Cold, HostFaultKind::Alignment, &platform),
            FaultAction::Recover { state_pc: entry }
        );
        assert_eq!(
            site.resolve(layout, TsoRole::Hot, HostFaultKind::Alignment, &platform),
            FaultAction::Redirect { host_pc: entry + 4 }
        );
    }
}
