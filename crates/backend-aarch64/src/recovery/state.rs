use aarch64_codegen::CompiledFlags;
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

    /// Coordinate split stores with other threads executing translated code.
    fn with_split_lock(&self, commit: &mut dyn FnMut() -> Option<u64>) -> Option<u64> {
        commit()
    }

    fn fpsr(&self) -> Option<u32> {
        None
    }

    fn stack_pointer(&self) -> Option<u64> {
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
    Trap(runtime::fault::SynchronousFault),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RecoveryError {
    MissingGpr(u8),
    MissingVector(u8),
    MissingSpill(u32),
    MissingPstate,
    InvalidMetadata,
}

impl<S: super::MachineState> RecoveryReader<'_, S> {
    pub(super) fn apply(
        &self,
        flags: CompiledFlags,
        saved_flags: Option<u8>,
        word_offset: Option<u32>,
        context: &mut GuestContext,
    ) -> Result<(), RecoveryError> {
        let guest_gprs = guest_gprs(self.machine)?;
        let guest_vectors = guest_vectors(self.machine)?;
        let arithmetic_flags = self.flags(flags, saved_flags)?;

        context.gpr = guest_gprs;
        context.xmm = guest_vectors;
        context.arithmetic_flags = arithmetic_flags;
        if let Some(fpsr) = self.machine.fpsr() {
            // The interrupted guest may reach a signal handler without
            // going through the normal dispatcher exit.
            let denormal = if context.mxcsr & (1 << 6) == 0 {
                (fpsr >> 6) & 2
            } else {
                0
            };
            context.mxcsr |= (fpsr & 1) | denormal | ((fpsr & 0x1e) << 1);
        }
        let entry_x87_top = context.x87_top & 7;
        if let Some(word_offset) = word_offset {
            self.tail
                .for_each_recovery_value_at(word_offset, |recovery| {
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
                            let index = index as usize;
                            if index >= context.ymm_hi.len() {
                                return Err(RecoveryError::InvalidMetadata);
                            }
                            context.set_ymm_hi_value(index, self.vector(recovery.value())?);
                        }
                        StateSlot::X87Slot(rel) => {
                            if rel >= 8 {
                                return Err(RecoveryError::InvalidMetadata);
                            }
                            let phys = usize::from((entry_x87_top + rel) & 7);
                            context.x87_stack[phys] = self.f64_bits(recovery.value())?;
                            context.x87_precise_valid &= !(1_u8 << phys);
                        }
                        StateSlot::X87Ext80Slot(rel) => {
                            if rel >= 8 {
                                return Err(RecoveryError::InvalidMetadata);
                            }
                            let phys = usize::from((entry_x87_top + rel) & 7);
                            let bytes = self.vector(recovery.value())?;
                            let signif = u64::from_le_bytes([
                                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5],
                                bytes[6], bytes[7],
                            ]);
                            let signexp = u16::from_le_bytes([bytes[8], bytes[9]]);
                            context.x87_precise_signif[phys] = signif;
                            context.x87_precise_signexp[phys] = signexp;
                            context.x87_precise_valid |= 1_u8 << phys;
                            context.x87_stack[phys] =
                                runtime::helpers::x87_ext80_to_f64_bits(signif, signexp);
                        }
                        StateSlot::X87Meta => {
                            let raw = self.scalar(recovery.value())?;
                            let Some(meta) = aarch64_ir::X87CommitMetaOp::decode(raw) else {
                                return Err(RecoveryError::InvalidMetadata);
                            };
                            let shift = u32::from(entry_x87_top);
                            let set_mask = meta.set_tag_mask().rotate_left(shift);
                            let clear_mask = meta.clear_tag_mask().rotate_left(shift);
                            let set_precise = meta.set_precise_mask().rotate_left(shift);
                            context.x87_tag_abridged =
                                (context.x87_tag_abridged & !clear_mask) | set_mask;
                            context.x87_precise_valid =
                                (context.x87_precise_valid & !(set_mask | clear_mask))
                                    | set_precise;
                            let new_top = (entry_x87_top + meta.delta()) & 7;
                            context.x87_top = new_top;
                            context.fp_status =
                                (context.fp_status & !0x3800) | (u16::from(new_top) << 11);
                            if meta.clears_c1() {
                                context.fp_status &= !0x0200;
                            }
                        }
                        _ => return Err(RecoveryError::InvalidMetadata),
                    }
                    Ok(())
                })?;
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
    use crate::recovery::{
        PreparedRecoveryTail, RecoveryHeader, RecoveryTail, TailArena, TailScratch,
    };
    use aarch64_codegen::{CompiledRecoveryValue, CompiledSourceMap, RecoveryScalar};
    use aarch64_ir::GuestMode;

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

    fn make_tail(arena: &mut TailArena, recoveries: &[CompiledRecoveryValue]) -> RecoveryTail {
        let mut scratch = TailScratch::default();
        let header = RecoveryHeader {
            code_len_bytes: 16,
            body_word_offset: 0,
            frame_bytes: 0,
            return_byte_offset: 0,
            guest_start: 0x1000,
            guest_end: 0x1010,
            instruction_count: 1,
            has_x87_window: false,
        };
        let source_map = CompiledSourceMap::from_entries(GuestMode::X86_64, []);
        PreparedRecoveryTail::prepare(
            header,
            &[],
            &[],
            recoveries,
            &[],
            &[],
            &source_map,
            &[],
            &mut scratch,
        )
        .unwrap_or_else(|| panic!("failed to prepare test tail"))
        .commit(arena)
        .unwrap_or_else(|| panic!("failed to commit test tail"))
    }

    #[test]
    fn fault_recovery_rebuilds_pinned_gprs_without_sparse_values() {
        let mut registers = [0; 31];
        for (guest, &host) in JIT_ABI.guest.gprs.iter().enumerate() {
            registers[host as usize] = 0x1000 + guest as u64;
        }
        let machine = machine(registers, 0x8000_0000);
        let mut arena = TailArena::default();
        let tail = make_tail(&mut arena, &[]);
        let reader = RecoveryReader {
            machine: &machine,
            tail: &tail,
        };
        let mut context = GuestContext::default();
        context.gpr.fill(u64::MAX);

        reader
            .apply(
                CompiledFlags::Native {
                    carry_inverted: false,
                },
                None,
                None,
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
        registers[JIT_ABI.flags.pf as usize] = 0xff;
        registers[JIT_ABI.flags.af as usize] = 1;
        let machine = machine(registers, 0x8000_0000);
        let mut arena = TailArena::default();
        let tail = make_tail(&mut arena, &[]);
        let reader = RecoveryReader {
            machine: &machine,
            tail: &tail,
        };
        let mut context = GuestContext::default();
        context.arithmetic_flags = u32::MAX;

        reader
            .apply(
                CompiledFlags::Native {
                    carry_inverted: true,
                },
                None,
                None,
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
        let recoveries = [
            CompiledRecoveryValue::new(0, StateSlot::Gpr(0), RecoveryScalar::guest_gpr(1)),
            CompiledRecoveryValue::new(0, StateSlot::Gpr(1), RecoveryScalar::guest_gpr(0)),
        ];
        let mut arena = TailArena::default();
        let tail = make_tail(&mut arena, &recoveries);
        let reader = RecoveryReader {
            machine: &machine,
            tail: &tail,
        };
        let mut context = GuestContext::default();

        reader
            .apply(
                CompiledFlags::Native {
                    carry_inverted: false,
                },
                None,
                Some(0),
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
        let recoveries = [CompiledRecoveryValue::new(
            0,
            StateSlot::YmmHigh(3),
            RecoveryScalar::vector_register(7),
        )];
        let mut arena = TailArena::default();
        let tail = make_tail(&mut arena, &recoveries);
        let reader = RecoveryReader {
            machine: &machine,
            tail: &tail,
        };
        let mut context = GuestContext::default();

        reader
            .apply(
                CompiledFlags::Native {
                    carry_inverted: false,
                },
                None,
                Some(0),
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
        let mut arena = TailArena::default();
        let tail = make_tail(&mut arena, &[]);
        let reader = RecoveryReader {
            machine: &machine,
            tail: &tail,
        };
        let mut context = GuestContext::default();

        reader
            .apply(
                CompiledFlags::Native {
                    carry_inverted: true,
                },
                None,
                None,
                &mut context,
            )
            .unwrap_or_else(|error| panic!("PSTATE flag recovery failed: {error:?}"));

        assert_eq!(context.arithmetic_flags, 0x95);
    }

    #[test]
    fn fault_recovery_can_publish_only_nzcv() {
        let machine = machine([0; 31], 0x8000_0000);
        let mut arena = TailArena::default();
        let tail = make_tail(&mut arena, &[]);
        let reader = RecoveryReader {
            machine: &machine,
            tail: &tail,
        };
        let mut context = GuestContext::default();

        reader
            .apply(
                CompiledFlags::Nzcv {
                    carry_inverted: true,
                },
                None,
                None,
                &mut context,
            )
            .unwrap_or_else(|error| panic!("NZCV recovery failed: {error:?}"));

        assert_eq!(context.arithmetic_flags, 0x81);
    }

    #[test]
    fn fault_recovery_restores_x87_slot_and_meta_relative_to_entry_top() {
        let mut registers = [0; 31];
        for (guest, &host) in JIT_ABI.guest.gprs.iter().enumerate() {
            registers[host as usize] = guest as u64;
        }
        let mut reg_state = machine(registers, 0);
        let value_bits = 3.5_f64.to_bits();
        reg_state.vectors[7][..8].copy_from_slice(&value_bits.to_le_bytes());

        let meta = aarch64_ir::X87CommitMetaOp::new(7, 1 << 7, 1 << 0, true);
        let mut immediates = alloc::vec::Vec::new();
        let meta_scalar =
            RecoveryScalar::immediate(meta.encode_u64(), aarch64_ir::Type::I64, &mut immediates)
                .unwrap_or_else(|()| panic!("meta immediate must encode"));
        let recoveries = [
            CompiledRecoveryValue::new(0, StateSlot::X87Meta, meta_scalar),
            CompiledRecoveryValue::new(
                0,
                StateSlot::X87Slot(7),
                RecoveryScalar::vector_register(7),
            ),
        ];

        let mut arena = TailArena::default();
        let mut scratch = TailScratch::default();
        let header = RecoveryHeader {
            code_len_bytes: 16,
            body_word_offset: 0,
            frame_bytes: 0,
            return_byte_offset: 0,
            guest_start: 0x1000,
            guest_end: 0x1010,
            instruction_count: 1,
            has_x87_window: false,
        };
        let source_map = CompiledSourceMap::from_entries(aarch64_ir::GuestMode::X86, []);
        let tail = PreparedRecoveryTail::prepare(
            header,
            &[],
            &[],
            &recoveries,
            &[],
            &immediates,
            &source_map,
            &[],
            &mut scratch,
        )
        .unwrap_or_else(|| panic!("failed to prepare x87 recovery tail"))
        .commit(&mut arena)
        .unwrap_or_else(|| panic!("failed to commit x87 recovery tail"));

        let reader = RecoveryReader {
            machine: &reg_state,
            tail: &tail,
        };
        let mut context = GuestContext::default();
        context.x87_top = 3;
        context.x87_tag_abridged = 1 << 3;
        context.x87_precise_valid = (1 << 2) | (1 << 3);
        context.fp_status = (3 << 11) | 0x0200;

        reader
            .apply(
                CompiledFlags::Native {
                    carry_inverted: false,
                },
                None,
                Some(0),
                &mut context,
            )
            .unwrap_or_else(|error| panic!("x87 recovery failed: {error:?}"));

        assert_eq!(context.x87_top, 2);
        assert_eq!(context.x87_stack[2], value_bits);
        assert_eq!(context.x87_tag_abridged, 1 << 2);
        assert_eq!(context.x87_precise_valid, 0);
        assert_eq!(context.fp_status, 2 << 11);
    }
}
