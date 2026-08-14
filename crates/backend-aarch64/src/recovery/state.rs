use aarch64_codegen::{CompiledFlagSnapshot, CompiledFlags, CompiledRecoveryValue};
use aarch64_ir::StateSlot;
use runtime::context::GuestContext;

use crate::shared::abi::JIT_ABI;

use super::RecoveryReader;

/// Read-only view of the AArch64 register and spill state captured at a signal.
pub trait MachineState {
    fn gpr(&self, index: u8) -> Option<u64>;

    fn pstate(&self) -> Option<u64> {
        None
    }

    fn stack_pointer(&self) -> Option<u64> {
        None
    }

    fn fpsr(&self) -> Option<u32> {
        None
    }

    fn vector(&self, _index: u8) -> Option<[u8; 16]> {
        None
    }

    fn memory_u64(&self, _address: u64) -> Option<u64> {
        None
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct FaultSite {
    pub guest_ip: u64,
    pub host_return: u64,
    pub kind: FaultKind,
    pub block_start: u64,
    pub block_end: u64,
    pub instruction_count: u16,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SignalSite {
    pub frame_bytes: u32,
    pub host_return: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum FaultKind {
    Memory { bytes: u16, write: bool },
    FloatingPoint { active: u32 },
    Trap(runtime::fault::SynchronousFault),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RecoveryError {
    MissingGpr(u8),
    MissingVector(u8),
    MissingSpill(u32),
    MissingPstate,
    MissingFpsr,
    InvalidMetadata,
}

impl<S: super::MachineState> RecoveryReader<'_, S> {
    pub(super) fn apply(
        &self,
        flags: CompiledFlags,
        flag_snapshot: Option<CompiledFlagSnapshot>,
        recovery_values: &[CompiledRecoveryValue],
        context: &mut GuestContext,
    ) -> Result<(), RecoveryError> {
        let guest_gprs = guest_gprs(self.machine)?;
        let guest_vectors = guest_vectors(self.machine)?;
        let arithmetic_flags = self.flags(flags, flag_snapshot)?;

        context.gpr = guest_gprs;
        context.xmm = guest_vectors;
        context.arithmetic_flags = arithmetic_flags;
        for recovery in recovery_values {
            match recovery.slot() {
                StateSlot::Gpr(index) => {
                    let Some(destination) = context.gpr.get_mut(index as usize) else {
                        return Err(RecoveryError::InvalidMetadata);
                    };
                    *destination = if let Some(source) = recovery.value().as_guest_gpr() {
                        *guest_gprs
                            .get(source as usize)
                            .ok_or(RecoveryError::InvalidMetadata)?
                    } else {
                        self.scalar(recovery.value())?
                    };
                }
                StateSlot::YmmHigh(index) => {
                    let Some(destination) = context.ymm_hi.get_mut(index as usize) else {
                        return Err(RecoveryError::InvalidMetadata);
                    };
                    *destination = self.vector(recovery.value())?;
                }
                _ => return Err(RecoveryError::InvalidMetadata),
            }
        }
        Ok(())
    }
}

fn guest_vectors<S: MachineState>(
    machine: &S,
) -> Result<[[u8; 16]; JIT_ABI.guest.vectors.len()], RecoveryError> {
    let mut values = [[0; 16]; JIT_ABI.guest.vectors.len()];
    for (value, &register) in values.iter_mut().zip(&JIT_ABI.guest.vectors) {
        *value = machine
            .vector(register)
            .ok_or(RecoveryError::MissingVector(register))?;
    }
    Ok(values)
}

fn guest_gprs<S: MachineState>(
    machine: &S,
) -> Result<[u64; JIT_ABI.guest.gprs.len()], RecoveryError> {
    let mut values = [0; JIT_ABI.guest.gprs.len()];
    for (value, &register) in values.iter_mut().zip(&JIT_ABI.guest.gprs) {
        *value = machine
            .gpr(register)
            .ok_or(RecoveryError::MissingGpr(register))?;
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aarch64_codegen::RecoveryScalar;

    struct Registers {
        gprs: [u64; 31],
        vectors: [[u8; 16]; 32],
        pstate: u64,
    }

    impl MachineState for Registers {
        fn gpr(&self, index: u8) -> Option<u64> {
            self.gprs.get(index as usize).copied()
        }

        fn pstate(&self) -> Option<u64> {
            Some(self.pstate)
        }

        fn vector(&self, index: u8) -> Option<[u8; 16]> {
            self.vectors.get(index as usize).copied()
        }
    }

    fn machine(gprs: [u64; 31], pstate: u64) -> Registers {
        Registers {
            gprs,
            vectors: [[0; 16]; 32],
            pstate,
        }
    }

    #[test]
    fn fault_recovery_rebuilds_pinned_gprs_without_sparse_values() {
        let mut registers = [0; 31];
        for (guest, &host) in JIT_ABI.guest.gprs.iter().enumerate() {
            registers[host as usize] = 0x1000 + guest as u64;
        }
        let machine = machine(registers, 0x8000_0000);
        let reader = RecoveryReader {
            machine: &machine,
            immediates: &[],
        };
        let mut context = GuestContext::default();
        context.gpr.fill(u64::MAX);

        reader
            .apply(
                CompiledFlags::Native {
                    carry_inverted: false,
                },
                None,
                &[],
                &mut context,
            )
            .unwrap_or_else(|error| panic!("pinned GPR recovery failed: {error:?}"));

        assert_eq!(
            context.gpr,
            core::array::from_fn(|index| 0x1000 + index as u64)
        );
    }

    #[test]
    fn fault_recovery_rebuilds_native_flags_without_sparse_values() {
        let mut registers = [0; 31];
        // SUB 0,1: N=1, Z=0, C=0, V=0; result 0xff carries PF and
        // lhs^rhs=1 combines with it to produce AF.
        registers[JIT_ABI.flags.pf as usize] = 0xff;
        registers[JIT_ABI.flags.af as usize] = 1;
        let machine = machine(registers, 0x8000_0000);
        let reader = RecoveryReader {
            machine: &machine,
            immediates: &[],
        };
        let mut context = GuestContext::default();
        context.arithmetic_flags = u32::MAX;

        reader
            .apply(
                CompiledFlags::Native {
                    carry_inverted: true,
                },
                None,
                &[],
                &mut context,
            )
            .unwrap_or_else(|error| panic!("native flag recovery failed: {error:?}"));

        assert_eq!(context.arithmetic_flags, 0x95);
    }

    #[test]
    fn fault_recovery_copies_guest_register_aliases_from_the_original_frame() {
        let mut registers = [0; 31];
        for (guest, &host) in JIT_ABI.guest.gprs.iter().enumerate() {
            registers[host as usize] = 0x1000 + guest as u64;
        }
        let machine = machine(registers, 0);
        let reader = RecoveryReader {
            machine: &machine,
            immediates: &[],
        };
        let recoveries = [
            CompiledRecoveryValue::new(0, StateSlot::Gpr(0), RecoveryScalar::guest_gpr(1)),
            CompiledRecoveryValue::new(0, StateSlot::Gpr(1), RecoveryScalar::guest_gpr(0)),
        ];
        let mut context = GuestContext::default();

        reader
            .apply(
                CompiledFlags::Native {
                    carry_inverted: false,
                },
                None,
                &recoveries,
                &mut context,
            )
            .unwrap_or_else(|error| panic!("guest-register alias recovery failed: {error:?}"));

        assert_eq!(context.gpr[0], 0x1001);
        assert_eq!(context.gpr[1], 0x1000);
    }

    #[test]
    fn fault_recovery_writes_ymm_high_from_a_host_vector_register() {
        let machine = Registers {
            gprs: [0; 31],
            vectors: core::array::from_fn(|index| [index as u8; 16]),
            pstate: 0,
        };
        let reader = RecoveryReader {
            machine: &machine,
            immediates: &[],
        };
        let recoveries = [CompiledRecoveryValue::new(
            0,
            StateSlot::YmmHigh(3),
            RecoveryScalar::vector_register(7),
        )];
        let mut context = GuestContext::default();

        reader
            .apply(
                CompiledFlags::Native {
                    carry_inverted: false,
                },
                None,
                &recoveries,
                &mut context,
            )
            .unwrap_or_else(|error| panic!("ymm-high recovery failed: {error:?}"));

        assert_eq!(context.ymm_hi[3], [7; 16]);
    }

    #[test]
    fn fault_recovery_reads_current_flags_from_signal_pstate() {
        let mut registers = [0; 31];
        registers[JIT_ABI.flags.pf as usize] = 0xff;
        registers[JIT_ABI.flags.af as usize] = 1;
        let machine = machine(registers, 0x8000_0000);
        let reader = RecoveryReader {
            machine: &machine,
            immediates: &[],
        };
        let mut context = GuestContext::default();

        reader
            .apply(
                CompiledFlags::Native {
                    carry_inverted: true,
                },
                None,
                &[],
                &mut context,
            )
            .unwrap_or_else(|error| panic!("PSTATE flag recovery failed: {error:?}"));

        assert_eq!(context.arithmetic_flags, 0x95);
    }

    #[test]
    fn fault_recovery_can_publish_only_nzcv() {
        let machine = machine([0; 31], 0x8000_0000);
        let reader = RecoveryReader {
            machine: &machine,
            immediates: &[],
        };
        let mut context = GuestContext::default();

        reader
            .apply(
                CompiledFlags::Nzcv {
                    carry_inverted: true,
                },
                None,
                &[],
                &mut context,
            )
            .unwrap_or_else(|error| panic!("NZCV recovery failed: {error:?}"));

        assert_eq!(context.arithmetic_flags, 0x81);
    }
}
