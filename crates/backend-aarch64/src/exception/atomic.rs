use core::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use runtime::code::{CodeHeapPlatform, HostAddr, patch_code_word};

use crate::compile::atomic::AtomicSlowPath;
use crate::recovery::MachineState;

use super::FaultAction;

const ACTIVE: u8 = 0;
const PATCHING: u8 = 1;
const PATCHED: u8 = 2;
const PATCH_AFTER: u64 = 32;

#[derive(Debug)]
pub(super) struct AtomicSite {
    fault_pc: u64,
    entry_pc: u64,
    branch_word: u32,
    lock_scope: Option<LockScope>,
    state: AtomicU8,
    faults: AtomicU64,
}

impl AtomicSite {
    pub(super) fn new(host_entry: u64, slow_path: AtomicSlowPath) -> Option<Self> {
        Some(Self {
            fault_pc: host_entry.checked_add(u64::from(slow_path.fault_offset))?,
            entry_pc: host_entry.checked_add(u64::from(slow_path.entry_offset))?,
            branch_word: slow_path.branch_word,
            lock_scope: slow_path.lock_scope.map(|scope| LockScope {
                start_pc: host_entry.wrapping_add(u64::from(scope.start_offset)),
                end_pc: host_entry.wrapping_add(u64::from(scope.end_offset)),
                registers: scope.registers,
                owner_register: scope.owner_register,
            }),
            state: AtomicU8::new(ACTIVE),
            faults: AtomicU64::new(0),
        })
    }

    pub(super) const fn fault_pc(&self) -> u64 {
        self.fault_pc
    }

    pub(super) fn contains_lock_scope(&self, host_pc: u64) -> bool {
        self.lock_scope.is_some_and(|scope| scope.contains(host_pc))
    }

    pub(super) fn release_locks<S: MachineState>(&self, host_pc: u64, machine: &S) {
        let Some(scope) = self.lock_scope.filter(|scope| scope.contains(host_pc)) else {
            return;
        };
        let Some(owner) = machine.gpr(scope.owner_register) else {
            return;
        };
        for register in scope.registers {
            let Some(tagged) = machine.gpr(register) else {
                continue;
            };
            if tagged & 1 == 0 {
                continue;
            }
            let lock = (tagged & !1) as *const core::sync::atomic::AtomicU64;
            unsafe {
                // SAFETY: tagged lock pointers come from the process-lifetime lock table.
                let _ = (*lock).compare_exchange(owner, 0, Ordering::Release, Ordering::Relaxed);
            }
        }
    }

    pub(super) fn resolve(&self, platform: &CodeHeapPlatform) -> FaultAction {
        match self.state.load(Ordering::Acquire) {
            PATCHED => {
                return FaultAction::Redirect {
                    host_pc: self.entry_pc,
                };
            }
            PATCHING => return FaultAction::Busy,
            ACTIVE => {}
            _ => return FaultAction::Unhandled,
        }
        if self.faults.fetch_add(1, Ordering::Relaxed) + 1 < PATCH_AFTER {
            return FaultAction::Redirect {
                host_pc: self.entry_pc,
            };
        }
        if self
            .state
            .compare_exchange(ACTIVE, PATCHING, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return FaultAction::Busy;
        }
        patch_code_word(platform, HostAddr::new(self.fault_pc), self.branch_word);
        self.state.store(PATCHED, Ordering::Release);
        FaultAction::Redirect {
            host_pc: self.entry_pc,
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct LockScope {
    start_pc: u64,
    end_pc: u64,
    registers: [u8; 2],
    owner_register: u8,
}

impl LockScope {
    const fn contains(self, host_pc: u64) -> bool {
        host_pc >= self.start_pc && host_pc < self.end_pc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Registers([u64; 31]);

    impl MachineState for Registers {
        fn gpr(&self, index: u8) -> Option<u64> {
            self.0.get(index as usize).copied()
        }
    }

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
    fn occasional_faults_redirect_without_rewriting_hot_code() {
        let original = aarch64_asm::enc::nop();
        let branch = aarch64_asm::enc::b(1);
        let mut words = [original, aarch64_asm::enc::ret(30)];
        let entry = words.as_mut_ptr() as u64;
        let site = AtomicSite::new(
            entry,
            AtomicSlowPath {
                fault_offset: 0,
                entry_offset: 4,
                branch_word: branch,
                lock_scope: None,
            },
        )
        .expect("site");

        for _ in 1..PATCH_AFTER {
            assert_eq!(
                site.resolve(&platform()),
                FaultAction::Redirect { host_pc: entry + 4 }
            );
            assert_eq!(words[0], original);
        }
        assert_eq!(
            site.resolve(&platform()),
            FaultAction::Redirect { host_pc: entry + 4 }
        );
        assert_eq!(words[0], branch);
    }

    #[test]
    fn interrupted_lock_acquisition_releases_only_the_current_owner() {
        let owner_register = 2;
        let lock_register = 3;
        let lock = AtomicU64::new(0x1234);
        let tagged = (&lock as *const AtomicU64 as u64) | 1;
        let mut registers = [0; 31];
        registers[owner_register] = 0x1234;
        registers[lock_register] = tagged;
        let site = AtomicSite::new(
            0x1000,
            AtomicSlowPath {
                fault_offset: 0,
                entry_offset: 4,
                branch_word: aarch64_asm::enc::b(1),
                lock_scope: Some(crate::compile::atomic::LockScope {
                    start_offset: 8,
                    end_offset: 16,
                    registers: [lock_register as u8, 4],
                    owner_register: owner_register as u8,
                }),
            },
        )
        .expect("site");

        site.release_locks(0x100c, &Registers(registers));
        assert_eq!(lock.load(Ordering::Relaxed), 0);

        lock.store(0x5678, Ordering::Relaxed);
        site.release_locks(0x100c, &Registers(registers));
        assert_eq!(lock.load(Ordering::Relaxed), 0x5678);
    }
}
