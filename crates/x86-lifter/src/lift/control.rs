use aarch64_ir::{
    AccessSize, BranchCondition, ConditionCode, ExitTarget, GuestMode, MemoryOffset, MemoryOperand,
    Signedness, StateSlot, SyscallAbi, Type, ValueId,
};
use iced_x86::{ConditionCode as IcedCondition, FlowControl, Mnemonic, OpKind, Register};

use crate::LiftError;
use crate::gpr::GprView;

use super::cfg::{SyscallMechanism, Transfer};
use super::context::LiftCtx;
use super::input::is_near_branch;
use super::operand::{access_size, address_constant};
use super::state::segment_slot;

impl LiftCtx<'_, '_> {
    /// Assembles the dividend, returning the upper half when the complete
    /// 128-bit value cannot be represented by the scalar IR.
    fn divide_dividend(
        &mut self,
        bits: u32,
        wide: Type,
        signedness: Signedness,
    ) -> Result<(ValueId, Option<ValueId>, bool), LiftError> {
        if bits == 8 {
            // AH:AL is a single 16-bit read rather than a register pair.
            let view = self.gpr(Register::AX)?;
            let value = self.state.read_gpr(self.block, self.source, view)?;
            return Ok((self.widen(value, Type::I16, wide, signedness)?, None, false));
        }
        if bits == 32 {
            // Inserting EDX over the upper half of RAX forms EDX:EAX directly.
            // The old high half of RAX is fully overwritten, avoiding separate
            // zero-extension, shift, OR, and no-op sign-extension operations.
            let low_register = match self.mode {
                GuestMode::X86 => Register::EAX,
                GuestMode::X86_64 => Register::RAX,
            };
            let low_view = self.gpr(low_register)?;
            let high_view = self.gpr(Register::EDX)?;
            let low = self.state.read_gpr(self.block, self.source, low_view)?;
            let high = self.state.read_gpr(self.block, self.source, high_view)?;
            let quotient_fits = false;
            let low = self.widen(low, low_view.ty(), Type::I64, Signedness::Unsigned)?;
            let dividend = self.block.insert(self.source, low, high, Type::I64, 4)?;
            return Ok((dividend, None, quotient_fits));
        }
        let (low, high, narrow) = match bits {
            16 => (Register::AX, Register::DX, Type::I16),
            _ => (Register::RAX, Register::RDX, Type::I64),
        };
        debug_assert!(narrow == wide || bits < 64);
        let low_view = self.gpr(low)?;
        let high_view = self.gpr(high)?;
        let low = self.state.read_gpr(self.block, self.source, low_view)?;
        let high = self.state.read_gpr(self.block, self.source, high_view)?;
        let quotient_fits = false;
        let high_wide = self.widen(high, narrow, wide, Signedness::Unsigned)?;
        if bits == 64 {
            // The 128-bit dividend cannot be formed. The caller decides
            // whether the upper half permits scalar host division.
            return Ok((low, Some(high_wide), false));
        }
        let low_wide = self.widen(low, narrow, wide, Signedness::Unsigned)?;
        let shift = self.block.immediate(self.source, wide, u64::from(bits))?;
        let shifted = self.block.shift_left(self.source, high_wide, shift, wide)?;
        let dividend = self.block.or(self.source, shifted, low_wide, wide)?;
        let dividend = match signedness {
            // The dividend occupies the low `2 * bits` and must be sign
            // extended from there for a signed divide.
            Signedness::Signed => {
                let spare = u64::from(64 - bits * 2);
                let up = self.block.immediate(self.source, wide, spare)?;
                let left = self.block.shift_left(self.source, dividend, up, wide)?;
                self.block.shift_right_signed(self.source, left, up, wide)?
            }
            Signedness::Unsigned => dividend,
        };
        Ok((dividend, None, quotient_fits))
    }

    /// Whether the quotient does not fit `bits`, which x86 reports as #DE.
    fn quotient_overflows(
        &mut self,
        quotient: ValueId,
        bits: u32,
        signedness: Signedness,
    ) -> Result<ValueId, LiftError> {
        let wide = Type::I64;
        let narrow = match bits {
            8 => Type::I8,
            16 => Type::I16,
            _ => Type::I32,
        };
        let truncated = self.block.truncate(self.source, quotient, narrow)?;
        let round_trip = self.widen(truncated, narrow, wide, signedness)?;
        self.is_nonequal(quotient, round_trip, wide)
    }

    fn write_divide_result(
        &mut self,
        bits: u32,
        quotient: ValueId,
        remainder: ValueId,
        guard: Option<ValueId>,
    ) -> Result<(), LiftError> {
        let (quotient_reg, remainder_reg, narrow) = match bits {
            8 => (Register::AL, Register::AH, Type::I8),
            16 => (Register::AX, Register::DX, Type::I16),
            32 => (Register::EAX, Register::EDX, Type::I32),
            _ => (Register::RAX, Register::RDX, Type::I64),
        };
        for (register, value) in [(quotient_reg, quotient), (remainder_reg, remainder)] {
            let view = self.gpr(register)?;
            let value = if narrow == Type::I64 {
                value
            } else {
                self.block.truncate(self.source, value, narrow)?
            };
            if let Some(ok) = guard {
                self.state
                    .write_gpr_if(self.block, self.source, view, ok, value)?;
            } else {
                self.state.write_gpr(self.block, self.source, view, value)?;
            }
        }
        Ok(())
    }

    fn widen(
        &mut self,
        value: ValueId,
        from: Type,
        to: Type,
        signedness: Signedness,
    ) -> Result<ValueId, LiftError> {
        if from == to {
            return Ok(value);
        }
        Ok(match signedness {
            Signedness::Signed => self.block.sign_extend(self.source, value, to)?,
            Signedness::Unsigned => self.block.zero_extend(self.source, value, to)?,
        })
    }

    fn is_zero(&mut self, value: ValueId, ty: Type) -> Result<ValueId, LiftError> {
        let zero = self.block.immediate(self.source, ty, 0)?;
        self.icmp(value, zero, aarch64_ir::NzcvCondition::Equal)
    }

    fn is_nonzero(&mut self, value: ValueId, ty: Type) -> Result<ValueId, LiftError> {
        let zero = self.block.immediate(self.source, ty, 0)?;
        self.icmp(value, zero, aarch64_ir::NzcvCondition::NotEqual)
    }

    fn is_nonequal(&mut self, lhs: ValueId, rhs: ValueId, ty: Type) -> Result<ValueId, LiftError> {
        let _ = ty;
        self.icmp(lhs, rhs, aarch64_ir::NzcvCondition::NotEqual)
    }

    fn any(&mut self, lhs: ValueId, rhs: ValueId) -> Result<ValueId, LiftError> {
        Ok(self.block.or(self.source, lhs, rhs, Type::I32)?)
    }

    fn signed_wide_runtime_condition(
        &mut self,
        low: ValueId,
        high: ValueId,
        divisor: ValueId,
    ) -> Result<ValueId, LiftError> {
        let high_mismatch = if self.block.is_shift_right_signed_by(high, low, 63) {
            None
        } else {
            let count = self.block.immediate(self.source, Type::I8, 63)?;
            let expected_high =
                self.block
                    .shift_right_signed(self.source, low, count, Type::I64)?;
            Some(self.is_nonequal(high, expected_high, Type::I64)?)
        };

        // AArch64 SDIV wraps INT64_MIN / -1, while x86 reports #DE.
        let minimum = self
            .block
            .immediate(self.source, Type::I64, 0x8000_0000_0000_0000)?;
        let negative_one = self.block.immediate(self.source, Type::I64, u64::MAX)?;
        let low_is_minimum = self.icmp(low, minimum, aarch64_ir::NzcvCondition::Equal)?;
        let divisor_is_negative_one =
            self.icmp(divisor, negative_one, aarch64_ir::NzcvCondition::Equal)?;
        let overflow = self.block.and(
            self.source,
            low_is_minimum,
            divisor_is_negative_one,
            Type::I32,
        )?;
        match high_mismatch {
            Some(high_mismatch) => self.any(high_mismatch, overflow),
            None => Ok(overflow),
        }
    }

    /// Emits an inline integer division and returns the condition under which
    /// it must instead be taken by the runtime.
    ///
    /// x86 raises #DE when the divisor is zero or the quotient does not fit the
    /// destination. AArch64 division never traps, so the IR returns an explicit
    /// fault predicate and commits the result conditionally.
    ///
    /// Returns `None` when the shape is not inlined at all, leaving the whole
    /// instruction on the runtime path.
    pub(super) fn inline_divide(
        &mut self,
        size: AccessSize,
        signedness: Signedness,
        divisor_narrow: ValueId,
        divisor_ty: Type,
    ) -> Result<Option<ValueId>, LiftError> {
        let bits = u32::from(size.bytes()) * 8;
        if !matches!(bits, 8 | 16 | 32 | 64) {
            return Ok(None);
        }
        // Everything is computed in the widest type so the dividend fits.
        let wide = Type::I64;
        let divisor = self.widen(divisor_narrow, divisor_ty, wide, signedness)?;

        let (dividend, upper, quotient_fits) = self.divide_dividend(bits, wide, signedness)?;
        let divisor_is_known_nonzero = self
            .block
            .immediate_value(divisor)
            .is_some_and(|value| value != 0);
        let (quotient, remainder, mut fault, results_are_guarded) =
            if bits == 64 && signedness == Signedness::Unsigned {
                let upper = upper.ok_or(LiftError::UnsupportedInstruction {
                    ip: self.inst.ip(),
                    code: self.inst.code(),
                })?;
                let results =
                    self.block
                        .unsigned_divide_wide(self.source, dividend, upper, divisor)?;
                (results[0], results[1], results[2], true)
            } else {
                let results = match signedness {
                    Signedness::Unsigned => {
                        self.block
                            .unsigned_divide(self.source, dividend, divisor, [wide, wide])?
                    }
                    Signedness::Signed => {
                        self.block
                            .signed_divide(self.source, dividend, divisor, [wide, wide])?
                    }
                };
                let mut fault = if divisor_is_known_nonzero {
                    self.block.immediate(self.source, Type::I32, 0)?
                } else {
                    self.is_zero(divisor, wide)?
                };
                if let Some(upper) = upper {
                    let runtime = if bits == 64 && signedness == Signedness::Signed {
                        self.signed_wide_runtime_condition(dividend, upper, divisor)?
                    } else {
                        self.is_nonzero(upper, wide)?
                    };
                    fault = self.any(fault, runtime)?;
                }
                (results[0], results[1], fault, false)
            };

        if bits != 64 && !quotient_fits {
            let overflow = self.quotient_overflows(quotient, bits, signedness)?;
            fault = self.any(fault, overflow)?;
        }
        let guard = if results_are_guarded || !self.precise_faults {
            None
        } else {
            Some(self.is_zero(fault, Type::I32)?)
        };
        self.write_divide_result(bits, quotient, remainder, guard)?;
        Ok(Some(fault))
    }

    pub(super) fn prepare_transfer(
        &mut self,
        transfer: Transfer,
    ) -> Result<Option<ValueId>, LiftError> {
        let target = match transfer {
            Transfer::None => return Ok(None),
            Transfer::Indirect => self.branch_target()?,
            Transfer::Call => unreachable!("calls use prepare_call"),
            Transfer::Return => self.return_target(self.return_type()?)?,
            Transfer::FarReturn => {
                self.probe_far_return()?;
                return Ok(None);
            }
            Transfer::InterruptReturn => self.interrupt_return_target()?,
            Transfer::Syscall { abi, mechanism } => {
                self.prepare_syscall(abi, mechanism)?;
                return Ok(None);
            }
            Transfer::WriteSegmentSelector => {
                self.write_segment_selector()?;
                return Ok(None);
            }
            Transfer::PopSegment(semantic) => {
                self.pop_segment(semantic)?;
                return Ok(None);
            }
            Transfer::StateAddress => {
                self.require_operands(1)?;
                self.exit_address(0)?
            }
        };
        Ok(Some(target))
    }

    fn probe_far_return(&mut self) -> Result<(), LiftError> {
        if self.inst.op_count() > 1
            || (self.inst.op_count() == 1 && self.inst.op0_kind() != OpKind::Immediate16)
        {
            return self.unsupported();
        }
        let ty = match self.inst.code() {
            iced_x86::Code::Retfw | iced_x86::Code::Retfw_imm16 => Type::I16,
            iced_x86::Code::Retfd | iced_x86::Code::Retfd_imm16 => Type::I32,
            iced_x86::Code::Retfq | iced_x86::Code::Retfq_imm16 => Type::I64,
            _ => return self.unsupported(),
        };
        let sp = stack_view(self.mode)?;
        let address = self.state.read_gpr(self.block, self.source, sp)?;
        let access = self.memory_access(access_size(ty))?;

        let selector = MemoryOperand::new(access, MemoryOffset::Scaled(1));
        let _ = self
            .block
            .load_mem(self.source, address, address, ty, selector)?;
        let target = MemoryOperand::new(access, MemoryOffset::Base);
        let _ = self
            .block
            .load_mem(self.source, address, address, ty, target)?;
        Ok(())
    }

    fn interrupt_return_target(&mut self) -> Result<ValueId, LiftError> {
        self.require_operands(0)?;
        let (ty, restores_stack) = match (self.mode, self.inst.code()) {
            (GuestMode::X86, iced_x86::Code::Iretd) => (Type::I32, false),
            (GuestMode::X86_64, iced_x86::Code::Iretq) => (Type::I64, true),
            _ => return self.unsupported(),
        };

        let target = self.pop_value(ty, 0)?;
        let cs = self.pop_value(ty, 0)?;
        let rflags = self.pop_value(ty, 0)?;
        let restored_stack = restores_stack.then(|| self.pop_value(ty, 0)).transpose()?;
        let ss = restores_stack.then(|| self.pop_value(ty, 0)).transpose()?;

        let cs = self.resize(cs, ty, Type::I16)?;
        self.state
            .set_segment_selector(self.block, StateSlot::Cs, cs)?;
        self.restore_flags_word(rflags, ty)?;

        if let (Some(restored_stack), Some(ss)) = (restored_stack, ss) {
            let rsp = self.gpr(Register::RSP)?;
            self.state
                .write_gpr(self.block, self.source, rsp, restored_stack)?;
            let ss = self.resize(ss, ty, Type::I16)?;
            self.state
                .set_segment_selector(self.block, StateSlot::Ss, ss)?;
        }
        Ok(target)
    }

    pub(super) fn prepare_call(&mut self) -> Result<(Option<ValueId>, ValueId), LiftError> {
        let target = match self.call_target()? {
            ExitTarget::None => return self.unsupported(),
            ExitTarget::Guest(_) => None,
            ExitTarget::Value(value) => Some(value),
        };
        let ty = self.call_type();
        let return_ip = address_constant(self.inst.next_ip(), ty);
        let return_address = self.block.immediate(self.source, ty, return_ip)?;
        let return_address = self.push_value(return_address, ty)?;
        Ok((target, return_address))
    }

    fn prepare_syscall(
        &mut self,
        abi: SyscallAbi,
        mechanism: SyscallMechanism,
    ) -> Result<(), LiftError> {
        match mechanism {
            SyscallMechanism::SoftwareInterrupt => {
                return self.require_operands(1);
            }
            SyscallMechanism::Instruction
                if self.mode == GuestMode::X86_64 && abi == SyscallAbi::X86_64 => {}
            SyscallMechanism::Instruction => return self.unsupported(),
        }
        self.require_operands(0)?;

        let direction = self.state.direction_flag(self.block)?;
        let system = self.state.rflags_system(self.block)?;
        let rflags = self.packed_flags(direction, system)?;
        let next_ip = self
            .block
            .immediate(self.source, Type::I64, self.inst.next_ip())?;
        let rcx = self.gpr(Register::RCX)?;
        let r11 = self.gpr(Register::R11)?;
        self.state
            .write_gpr(self.block, self.source, rcx, next_ip)?;
        self.state.write_gpr(self.block, self.source, r11, rflags)
    }

    fn write_segment_selector(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let slot = segment_slot(self.inst.op_register(0))
            .filter(|slot| *slot != StateSlot::Cs)
            .ok_or(LiftError::UnsupportedOperand {
                ip: self.inst.ip(),
                operand: 0,
            })?;
        let ty = self.operand_type(1)?;
        let value = self.read_operand(1, ty)?;
        let selector = match ty {
            Type::I16 => value,
            Type::I32 | Type::I64 => self.block.truncate(self.source, value, Type::I16)?,
            _ => return self.unsupported_operand(1),
        };
        self.state
            .set_segment_selector(self.block, slot, selector)?;
        let dirty = match slot {
            StateSlot::Fs => 1,
            StateSlot::Gs => 2,
            _ => return Ok(()),
        };
        let dirty = self.block.immediate(self.source, Type::I8, dirty)?;
        self.state.set_segment_base_dirty(self.block, dirty)
    }

    /// The condition a block's branch terminator tests.
    ///
    /// A division is a branch whose taken arm is the runtime path, and it has
    /// to hand the divisor over for that path before deciding.
    pub(super) fn branch_condition(
        &mut self,
    ) -> Result<(BranchCondition, Option<ValueId>), LiftError> {
        let class = crate::support::instruction_class(self.inst.code());
        if let crate::InstClass::Loop(semantic) = class {
            return self
                .loop_condition(semantic)
                .map(|condition| (condition, None));
        }
        let crate::InstClass::IntegerDivide(signedness) = class else {
            if matches!(
                self.inst.mnemonic(),
                Mnemonic::Jcxz | Mnemonic::Jecxz | Mnemonic::Jrcxz
            ) {
                let register = match self.inst.mnemonic() {
                    Mnemonic::Jcxz => Register::CX,
                    Mnemonic::Jecxz => Register::ECX,
                    Mnemonic::Jrcxz => Register::RCX,
                    _ => unreachable!(),
                };
                let view = self.gpr(register)?;
                let lhs = self.state.read_gpr(self.block, self.source, view)?;
                let rhs = self.block.immediate(self.source, view.ty(), 0)?;
                return Ok((
                    BranchCondition::Compare {
                        lhs,
                        rhs,
                        condition: aarch64_ir::NzcvCondition::Equal,
                    },
                    None,
                ));
            }
            let condition = map_condition(self.inst.condition_code()).ok_or(
                LiftError::UnsupportedInstruction {
                    ip: self.inst.ip(),
                    code: self.inst.code(),
                },
            )?;
            return self
                .state
                .flags_mut()
                .branch_condition(self.block, self.source, condition)
                .map(|condition| (condition, None));
        };
        self.require_operands(1)?;
        let divisor_ty = self.operand_type(0)?;
        let divisor_narrow = self.read_operand(0, divisor_ty)?;
        let target = Some(if divisor_ty == Type::I64 {
            divisor_narrow
        } else {
            self.block
                .zero_extend(self.source, divisor_narrow, Type::I64)?
        });
        let size = super::cfg::divide_size(self.inst)?;
        let condition = match self.inline_divide(size, signedness, divisor_narrow, divisor_ty)? {
            Some(fault) => fault.into(),
            // Not inlined: always take the runtime path.
            None => self.block.immediate(self.source, Type::I32, 1_u64)?.into(),
        };
        Ok((condition, target))
    }

    fn loop_condition(&mut self, semantic: crate::LoopSem) -> Result<BranchCondition, LiftError> {
        let register =
            loop_register(self.inst.code()).ok_or(LiftError::UnsupportedInstruction {
                ip: self.inst.ip(),
                code: self.inst.code(),
            })?;
        let view = self.gpr(register)?;
        let count = self.state.read_gpr(self.block, self.source, view)?;
        let one = self.block.immediate(self.source, view.ty(), 1)?;
        let count = self.block.sub(self.source, count, one, view.ty())?;
        self.state.write_gpr(self.block, self.source, view, count)?;

        let zero = self.block.immediate(self.source, view.ty(), 0)?;
        let active = match semantic {
            crate::LoopSem::Always => count,
            crate::LoopSem::Equal | crate::LoopSem::NotEqual => {
                let condition = if semantic == crate::LoopSem::Equal {
                    ConditionCode::Equal
                } else {
                    ConditionCode::NotEqual
                };
                self.state.flags_mut().select(
                    self.block,
                    self.source,
                    condition,
                    count,
                    zero,
                    view.ty(),
                )?
            }
        };
        Ok(BranchCondition::Compare {
            lhs: active,
            rhs: zero,
            condition: aarch64_ir::NzcvCondition::NotEqual,
        })
    }

    pub(super) fn condition(&mut self) -> Result<ValueId, LiftError> {
        let condition =
            map_condition(self.inst.condition_code()).ok_or(LiftError::UnsupportedInstruction {
                ip: self.inst.ip(),
                code: self.inst.code(),
            })?;
        self.test_flags(condition)
    }

    pub(super) fn select_condition(
        &mut self,
        taken: ValueId,
        skipped: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        let condition =
            map_condition(self.inst.condition_code()).ok_or(LiftError::UnsupportedInstruction {
                ip: self.inst.ip(),
                code: self.inst.code(),
            })?;
        self.state
            .flags_mut()
            .select(self.block, self.source, condition, taken, skipped, ty)
    }

    pub(super) fn test_flags(&mut self, condition: ConditionCode) -> Result<ValueId, LiftError> {
        self.flag_condition(condition)
    }

    pub(super) fn branch_target(&mut self) -> Result<ValueId, LiftError> {
        self.require_operands(1)?;
        self.read_operand(0, stack_type(self.mode))
    }

    pub(super) fn call_target(&mut self) -> Result<ExitTarget, LiftError> {
        if self.inst.mnemonic() != Mnemonic::Call {
            return self.unsupported();
        }
        match self.inst.flow_control() {
            FlowControl::Call if is_near_branch(self.inst.op0_kind()) => {
                Ok(ExitTarget::Guest(self.inst.near_branch_target()))
            }
            FlowControl::IndirectCall => {
                let target = self.read_operand(0, self.call_type())?;
                Ok(ExitTarget::Value(target))
            }
            _ => self.unsupported(),
        }
    }

    fn call_type(&self) -> Type {
        match self.inst.code() {
            iced_x86::Code::Call_rel16 | iced_x86::Code::Call_rm16 => Type::I16,
            _ => stack_type(self.mode),
        }
    }

    fn return_type(&self) -> Result<Type, LiftError> {
        crate::near_return_type(self.mode, self.inst.code()).ok_or(
            LiftError::UnsupportedInstruction {
                ip: self.inst.ip(),
                code: self.inst.code(),
            },
        )
    }

    pub(super) fn push_value(&mut self, value: ValueId, ty: Type) -> Result<ValueId, LiftError> {
        let sp = stack_view(self.mode)?;
        let old_sp = self.state.read_gpr(self.block, self.source, sp)?;
        let size = access_size(ty);
        let access = self.memory_access(size)?;
        if self.mode == GuestMode::X86_64 {
            let step = self
                .block
                .immediate(self.source, sp.ty(), u64::from(size.bytes()))?;
            let store_address = self.block.sub(self.source, old_sp, step, sp.ty())?;
            self.check_canonical_stack_address(store_address)?;
        }
        let [new_sp, stored_value] = self
            .block
            .push(self.source, value, old_sp, access)?
            .into_array();
        self.state.write_gpr(self.block, self.source, sp, new_sp)?;
        Ok(stored_value)
    }

    pub(super) fn return_target(&mut self, ty: Type) -> Result<ValueId, LiftError> {
        if self.inst.op_count() > 1
            || (self.inst.op_count() == 1 && self.inst.op0_kind() != OpKind::Immediate16)
        {
            return self.unsupported();
        }
        let extra = if self.inst.op_count() == 1 {
            self.inst.immediate16() as u64
        } else {
            0
        };
        self.pop_value(ty, extra)
    }

    pub(super) fn pop_value(&mut self, ty: Type, extra: u64) -> Result<ValueId, LiftError> {
        let sp = stack_view(self.mode)?;
        let old_sp = self.state.read_gpr(self.block, self.source, sp)?;
        self.check_canonical_stack_address(old_sp)?;
        let access = self.memory_access(access_size(ty))?;
        let results = self.block.pop(self.source, old_sp, ty, access)?;
        let (mut new_sp, value) = (results[0], results[1]);
        if extra != 0 {
            let step = self.block.immediate(self.source, sp.ty(), extra)?;
            new_sp = self.block.add(self.source, new_sp, step, sp.ty())?;
        }
        self.state.write_gpr(self.block, self.source, sp, new_sp)?;
        Ok(value)
    }

    pub(super) fn stack_operand_type(&self) -> Result<Type, LiftError> {
        match self.inst.stack_pointer_increment().unsigned_abs() {
            2 => Ok(Type::I16),
            4 => Ok(Type::I32),
            8 => Ok(Type::I64),
            _ => self.unsupported(),
        }
    }

    fn check_canonical_stack_address(&mut self, address: ValueId) -> Result<(), LiftError> {
        if self.mode != GuestMode::X86_64 {
            return Ok(());
        }

        let shift = self.block.immediate(self.source, Type::I64, 16)?;
        let low_48 = self
            .block
            .shift_left(self.source, address, shift, Type::I64)?;
        let canonical = self
            .block
            .shift_right_signed(self.source, low_48, shift, Type::I64)?;
        let noncanonical =
            self.icmp(canonical, address, aarch64_ir::NzcvCondition::NotEqual)?;
        self.block.trap_if(
            self.source,
            noncanonical,
            aarch64_ir::TrapKind::StackSegment { error_code: 0 },
        )?;
        Ok(())
    }
}

fn loop_register(code: iced_x86::Code) -> Option<Register> {
    use iced_x86::Code;

    Some(match code {
        Code::Loopne_rel8_16_CX
        | Code::Loopne_rel8_32_CX
        | Code::Loope_rel8_16_CX
        | Code::Loope_rel8_32_CX
        | Code::Loop_rel8_16_CX
        | Code::Loop_rel8_32_CX => Register::CX,
        Code::Loopne_rel8_16_ECX
        | Code::Loopne_rel8_32_ECX
        | Code::Loopne_rel8_64_ECX
        | Code::Loope_rel8_16_ECX
        | Code::Loope_rel8_32_ECX
        | Code::Loope_rel8_64_ECX
        | Code::Loop_rel8_16_ECX
        | Code::Loop_rel8_32_ECX
        | Code::Loop_rel8_64_ECX => Register::ECX,
        Code::Loopne_rel8_16_RCX
        | Code::Loopne_rel8_64_RCX
        | Code::Loope_rel8_16_RCX
        | Code::Loope_rel8_64_RCX
        | Code::Loop_rel8_16_RCX
        | Code::Loop_rel8_64_RCX => Register::RCX,
        _ => return None,
    })
}

pub(super) const fn stack_type(mode: GuestMode) -> Type {
    match mode {
        GuestMode::X86 => Type::I32,
        GuestMode::X86_64 => Type::I64,
    }
}

pub(super) const fn map_condition(condition: IcedCondition) -> Option<ConditionCode> {
    Some(match condition {
        IcedCondition::o => ConditionCode::Overflow,
        IcedCondition::no => ConditionCode::NotOverflow,
        IcedCondition::b => ConditionCode::Below,
        IcedCondition::ae => ConditionCode::AboveOrEqual,
        IcedCondition::e => ConditionCode::Equal,
        IcedCondition::ne => ConditionCode::NotEqual,
        IcedCondition::be => ConditionCode::BelowOrEqual,
        IcedCondition::a => ConditionCode::Above,
        IcedCondition::s => ConditionCode::Sign,
        IcedCondition::ns => ConditionCode::NotSign,
        IcedCondition::p => ConditionCode::Parity,
        IcedCondition::np => ConditionCode::NotParity,
        IcedCondition::l => ConditionCode::Less,
        IcedCondition::ge => ConditionCode::GreaterOrEqual,
        IcedCondition::le => ConditionCode::LessOrEqual,
        IcedCondition::g => ConditionCode::Greater,
        IcedCondition::None => return None,
    })
}

fn stack_view(mode: GuestMode) -> Result<GprView, LiftError> {
    let register = match mode {
        GuestMode::X86 => Register::ESP,
        GuestMode::X86_64 => Register::RSP,
    };
    GprView::from_register(mode, register).ok_or(LiftError::StateInvariant(StateSlot::Gpr(4)))
}

#[cfg(test)]
mod tests {
    use aarch64_ir::{GuestMode, MemoryOrder, Opcode, TrapKind};
    use iced_x86::{Decoder, DecoderOptions};

    use crate::{DecodedBlock, LiftOptions, lift};

    fn lift_single(mode: GuestMode, bits: u32, bytes: &[u8]) -> aarch64_ir::SuperBlock {
        let instruction = Decoder::with_ip(bits, bytes, 0x1000, DecoderOptions::NONE).decode();
        let instructions = [instruction];
        let blocks = [DecodedBlock::new(
            &instructions,
            crate::lift::BlockEntry::Primary,
        )];
        lift(
            mode,
            LiftOptions {
                memory_order: MemoryOrder::Relaxed,
                processor_id: 0,
                precise_faults: false,
                fault_noncanonical_addresses: true,
                observed_imul_parity: false,
                deliver_pending_x87_exceptions: true,
                strict_simd_alignment: false,
                interrupt_polling: false,
                software_interrupt_abi: crate::SoftwareInterruptAbi::Linux,
            },
            &blocks,
        )
        .unwrap_or_else(|error| panic!("instruction must lift: {error:?}"))
    }

    #[test]
    fn x86_div_rm32_assembles_edx_eax_without_a_64_bit_guest_view() {
        let ir = lift_single(GuestMode::X86, 32, &[0xf7, 0xf1]);

        assert!(
            ir.instructions()
                .any(|(_, instruction)| instruction.opcode() == Opcode::UnsignedDivide)
        );
    }

    #[test]
    fn x64_ret_checks_stack_address_before_pop() {
        let ir = lift_single(GuestMode::X86_64, 64, &[0xc3]);
        let mut saw_stack_segment_trap = false;

        for (_, instruction) in ir.instructions() {
            match instruction.opcode() {
                Opcode::TrapIf => {
                    saw_stack_segment_trap |= TrapKind::decode(instruction.aux())
                        == Some(TrapKind::StackSegment { error_code: 0 });
                }
                Opcode::Pop => {
                    assert!(saw_stack_segment_trap, "RET pop must be protected by #SS");
                    return;
                }
                _ => {}
            }
        }

        panic!("RET must lower through Pop");
    }

    #[test]
    fn x86_ret_does_not_emit_canonical_stack_check() {
        let ir = lift_single(GuestMode::X86, 32, &[0xc3]);

        assert!(!ir.instructions().any(|(_, instruction)| {
            instruction.opcode() == Opcode::TrapIf
                && TrapKind::decode(instruction.aux())
                    == Some(TrapKind::StackSegment { error_code: 0 })
        }));
    }
}
