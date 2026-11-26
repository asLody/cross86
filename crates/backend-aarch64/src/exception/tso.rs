use core::sync::atomic::{AtomicU8, Ordering};

use runtime::code::{CodeHeapPlatform, HostAddr, PublishedCodeLayout, patch_code_word};

use crate::compile::tso::TsoPatch;

use super::{FaultAction, HostFaultKind};

const ACTIVE: u8 = 0;
const PATCHING: u8 = 1;
const PATCHED: u8 = 2;

#[derive(Copy, Clone, Debug)]
pub(super) enum TsoRole {
    Hot,
    Cold,
}

#[derive(Debug)]
pub(super) struct TsoSite {
    patch: Patch,
    state: AtomicU8,
}

impl TsoSite {
    pub(super) fn new(layout: PublishedCodeLayout, patch: TsoPatch) -> Option<Self> {
        let patch = match patch {
            TsoPatch::Load {
                fault_offset,
                fallback_offset,
                ..
            } => {
                let fault_pc = layout.logical_to_pc(fault_offset)?;
                let fallback_pc = layout.logical_to_pc(fallback_offset)?;
                let branch_word = branch_to(fault_pc, fallback_pc)?;
                Patch::Load {
                    fault_pc,
                    fallback_pc,
                    branch_word,
                }
            }
            TsoPatch::Store {
                fault_offset,
                fallback_offset,
                ..
            } => {
                let fault_pc = layout.logical_to_pc(fault_offset)?;
                let fallback_pc = layout.logical_to_pc(fallback_offset)?;
                let branch_word = branch_to(fault_pc, fallback_pc)?;
                Patch::Store {
                    fault_pc,
                    fallback_pc,
                    branch_word,
                }
            }
        };
        Some(Self {
            patch,
            state: AtomicU8::new(ACTIVE),
        })
    }

    pub(super) const fn hot_pc(&self) -> u64 {
        match self.patch {
            Patch::Load { fault_pc, .. } | Patch::Store { fault_pc, .. } => fault_pc,
        }
    }

    pub(super) const fn cold_pc(&self) -> Option<u64> {
        match self.patch {
            Patch::Load { fallback_pc, .. } => Some(fallback_pc),
            Patch::Store { fallback_pc, .. } => Some(fallback_pc.wrapping_add(4)),
        }
    }

    pub(super) fn resolve(
        &self,
        role: TsoRole,
        kind: HostFaultKind,
        platform: &CodeHeapPlatform,
    ) -> FaultAction {
        if matches!(role, TsoRole::Cold) {
            return self.recover();
        }
        if !matches!(kind, HostFaultKind::Alignment) {
            return self.recover();
        }
        match self.state.load(Ordering::Acquire) {
            PATCHED => return self.retry(),
            PATCHING => return FaultAction::Busy,
            ACTIVE => {}
            _ => return FaultAction::Unhandled,
        }
        if self
            .state
            .compare_exchange(ACTIVE, PATCHING, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return FaultAction::Busy;
        }
        self.patch(platform);
        self.state.store(PATCHED, Ordering::Release);
        self.retry()
    }

    const fn recover(&self) -> FaultAction {
        FaultAction::Recover {
            state_pc: self.hot_pc(),
        }
    }

    fn patch(&self, platform: &CodeHeapPlatform) {
        match self.patch {
            Patch::Load {
                fault_pc,
                branch_word,
                ..
            }
            | Patch::Store {
                fault_pc,
                branch_word,
                ..
            } => patch_code_word(platform, HostAddr::new(fault_pc), branch_word),
        }
    }

    const fn retry(&self) -> FaultAction {
        let host_pc = match self.patch {
            Patch::Load { fallback_pc, .. } | Patch::Store { fallback_pc, .. } => fallback_pc,
        };
        FaultAction::Redirect { host_pc }
    }
}

#[derive(Copy, Clone, Debug)]
enum Patch {
    Load {
        fault_pc: u64,
        fallback_pc: u64,
        branch_word: u32,
    },
    Store {
        fault_pc: u64,
        fallback_pc: u64,
        branch_word: u32,
    },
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
            site.resolve(TsoRole::Hot, HostFaultKind::Access, &platform),
            FaultAction::Recover { state_pc: entry }
        );
        assert_eq!(words[0], 0);
        assert_eq!(
            site.resolve(TsoRole::Hot, HostFaultKind::Alignment, &platform),
            FaultAction::Redirect { host_pc: entry + 4 }
        );
        assert_eq!(words[0], branch);
        assert_eq!(words[1], relaxed);
        assert_eq!(words[2], aarch64_asm::enc::dmb(0x9));
        assert_eq!(site.cold_pc(), Some(entry + 4));
        assert_eq!(
            site.resolve(TsoRole::Cold, HostFaultKind::Access, &platform),
            FaultAction::Recover { state_pc: entry }
        );
        assert_eq!(
            site.resolve(TsoRole::Hot, HostFaultKind::Alignment, &platform),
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
            site.resolve(TsoRole::Hot, HostFaultKind::Access, &platform),
            FaultAction::Recover { state_pc: entry }
        );
        assert_eq!(words, [0; 5]);
        assert_eq!(
            site.resolve(TsoRole::Hot, HostFaultKind::Alignment, &platform),
            FaultAction::Redirect { host_pc: entry + 4 }
        );

        assert_eq!(words[0], branch);
        assert_eq!(
            site.resolve(TsoRole::Cold, HostFaultKind::Alignment, &platform),
            FaultAction::Recover { state_pc: entry }
        );
        assert_eq!(
            site.resolve(TsoRole::Hot, HostFaultKind::Alignment, &platform),
            FaultAction::Redirect { host_pc: entry + 4 }
        );
    }
}
