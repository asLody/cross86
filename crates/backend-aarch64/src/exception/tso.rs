use core::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use runtime::code::{CodeHeapPlatform, HostAddr, patch_code_word};

use crate::compile::tso::TsoPatch;

use super::FaultAction;

const BURST_WINDOW_DIVISOR: u64 = 1_000;
const BURST_PATCH_FAULTS: u8 = 4;
const TOTAL_PATCH_FAULTS: u8 = 32;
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
    history: FaultHistory,
}

impl TsoSite {
    pub(super) fn new(host_entry: u64, patch: TsoPatch) -> Option<Self> {
        let patch = match patch {
            TsoPatch::Load {
                fault_offset,
                barrier_offset,
                fallback_offset,
                relaxed_word,
            } => Patch::Load {
                fault_pc: host_entry.checked_add(u64::from(fault_offset))?,
                barrier_pc: host_entry.checked_add(u64::from(barrier_offset))?,
                fallback_pc: host_entry.checked_add(u64::from(fallback_offset))?,
                relaxed_word,
            },
            TsoPatch::Store {
                fault_offset,
                fallback_offset,
                branch_word,
            } => Patch::Store {
                fault_pc: host_entry.checked_add(u64::from(fault_offset))?,
                fallback_pc: host_entry.checked_add(u64::from(fallback_offset))?,
                branch_word,
            },
        };
        Some(Self {
            patch,
            state: AtomicU8::new(ACTIVE),
            history: FaultHistory::default(),
        })
    }

    pub(super) const fn hot_pc(&self) -> u64 {
        match self.patch {
            Patch::Load { fault_pc, .. } | Patch::Store { fault_pc, .. } => fault_pc,
        }
    }

    pub(super) const fn cold_pc(&self) -> u64 {
        match self.patch {
            Patch::Load { fallback_pc, .. } => fallback_pc,
            Patch::Store { fallback_pc, .. } => fallback_pc.wrapping_add(4),
        }
    }

    pub(super) fn resolve(&self, role: TsoRole, platform: &CodeHeapPlatform) -> FaultAction {
        if matches!(role, TsoRole::Cold) {
            return self.recover();
        }
        match self.state.load(Ordering::Acquire) {
            PATCHED => return self.after_patch(),
            PATCHING => return FaultAction::Busy,
            ACTIVE => {}
            _ => return FaultAction::Unhandled,
        }
        if !self.history.should_patch(clock()) {
            return self.fixup();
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

    const fn fixup(&self) -> FaultAction {
        let host_pc = match self.patch {
            Patch::Load { fallback_pc, .. } | Patch::Store { fallback_pc, .. } => fallback_pc,
        };
        FaultAction::Redirect { host_pc }
    }

    fn patch(&self, platform: &CodeHeapPlatform) {
        match self.patch {
            Patch::Load {
                fault_pc,
                barrier_pc,
                relaxed_word,
                ..
            } => {
                patch_code_word(
                    platform,
                    HostAddr::new(barrier_pc),
                    aarch64_asm::enc::dmb(0x9),
                );
                patch_code_word(platform, HostAddr::new(fault_pc), relaxed_word);
            }
            Patch::Store {
                fault_pc,
                branch_word,
                ..
            } => patch_code_word(platform, HostAddr::new(fault_pc), branch_word),
        }
    }

    const fn retry(&self) -> FaultAction {
        let host_pc = match self.patch {
            Patch::Load { fault_pc, .. } => fault_pc,
            Patch::Store { fallback_pc, .. } => fallback_pc,
        };
        FaultAction::Redirect { host_pc }
    }

    const fn after_patch(&self) -> FaultAction {
        // Another core may execute the old acquire/release instruction after
        // the patch is globally published but before its I-cache observes the
        // new word. The cold instruction distinguishes that stale alignment
        // fault from a real memory fault: it succeeds for the former and
        // faults at the cold recovery PC for the latter.
        self.fixup()
    }
}

#[derive(Copy, Clone, Debug)]
enum Patch {
    Load {
        fault_pc: u64,
        barrier_pc: u64,
        fallback_pc: u64,
        relaxed_word: u32,
    },
    Store {
        fault_pc: u64,
        fallback_pc: u64,
        branch_word: u32,
    },
}

#[derive(Debug, Default)]
struct FaultHistory {
    total: AtomicU8,
    burst: AtomicU8,
    last_tick: AtomicU64,
}

impl FaultHistory {
    fn should_patch(&self, clock: FaultClock) -> bool {
        let total = increment(&self.total);
        let previous = self.last_tick.swap(clock.ticks, Ordering::AcqRel);
        let window = clock
            .frequency
            .checked_div(BURST_WINDOW_DIVISOR)
            .unwrap_or(0);
        let in_burst = previous != 0 && window != 0 && clock.ticks.wrapping_sub(previous) <= window;
        let burst = if in_burst {
            increment(&self.burst)
        } else {
            self.burst.store(1, Ordering::Release);
            1
        };
        burst >= BURST_PATCH_FAULTS || total >= TOTAL_PATCH_FAULTS
    }
}

fn increment(value: &AtomicU8) -> u8 {
    value
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
            Some(current.saturating_add(1))
        })
        .map_or(u8::MAX, |previous| previous.saturating_add(1))
}

#[derive(Copy, Clone)]
struct FaultClock {
    ticks: u64,
    frequency: u64,
}

#[cfg(target_arch = "aarch64")]
fn clock() -> FaultClock {
    let ticks: u64;
    let frequency: u64;
    unsafe {
        // SAFETY: these read-only counters are available to userspace on supported hosts.
        core::arch::asm!(
            "mrs {ticks}, cntvct_el0",
            "mrs {frequency}, cntfrq_el0",
            ticks = out(reg) ticks,
            frequency = out(reg) frequency,
            options(nomem, nostack, preserves_flags),
        );
    }
    FaultClock { ticks, frequency }
}

#[cfg(not(target_arch = "aarch64"))]
const fn clock() -> FaultClock {
    FaultClock {
        ticks: 0,
        frequency: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn platform() -> CodeHeapPlatform {
        CodeHeapPlatform {
            page_size: || 4096,
            map_exec_region: |_| None,
            unmap_exec_region: |_, _| true,
            protect_guard_page: |_, _| {},
            begin_write_window: || {},
            end_write_window: || {},
            sync_instruction_visibility: |_, _| {},
        }
    }

    #[test]
    fn load_uses_cold_fixup_then_rewrites_in_place() {
        let relaxed = aarch64_asm::encode::ldur(1, 2, 1, 0);
        let mut words = [0_u32; 5];
        let entry = words.as_mut_ptr() as u64;
        let site = TsoSite::new(
            entry,
            TsoPatch::Load {
                fault_offset: 0,
                barrier_offset: 4,
                fallback_offset: 8,
                relaxed_word: relaxed,
            },
        )
        .unwrap_or_else(|| panic!("valid load fixup"));
        let platform = platform();

        assert_eq!(
            site.resolve(TsoRole::Hot, &platform),
            FaultAction::Redirect { host_pc: entry + 8 }
        );
        assert_eq!(
            site.resolve(TsoRole::Cold, &platform),
            FaultAction::Recover { state_pc: entry }
        );
        for _ in 1..TOTAL_PATCH_FAULTS {
            let _ = site.resolve(TsoRole::Hot, &platform);
        }

        assert_eq!(words[0], relaxed);
        assert_eq!(words[1], aarch64_asm::enc::dmb(0x9));
        assert_eq!(
            site.resolve(TsoRole::Hot, &platform),
            FaultAction::Redirect { host_pc: entry + 8 }
        );
    }

    #[test]
    fn store_rewrite_redirects_to_the_existing_cold_sequence() {
        let branch = aarch64_asm::enc::b(1);
        let mut words = [0_u32; 5];
        let entry = words.as_mut_ptr() as u64;
        let site = TsoSite::new(
            entry,
            TsoPatch::Store {
                fault_offset: 0,
                fallback_offset: 4,
                branch_word: branch,
            },
        )
        .unwrap_or_else(|| panic!("valid store fixup"));
        let platform = platform();

        assert_eq!(
            site.resolve(TsoRole::Cold, &platform),
            FaultAction::Recover { state_pc: entry }
        );
        for _ in 0..TOTAL_PATCH_FAULTS {
            let _ = site.resolve(TsoRole::Hot, &platform);
        }

        assert_eq!(words[0], branch);
        assert_eq!(
            site.resolve(TsoRole::Hot, &platform),
            FaultAction::Redirect { host_pc: entry + 4 }
        );
    }
}
