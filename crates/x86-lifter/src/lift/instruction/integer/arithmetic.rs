use aarch64_ir::{ConditionCode, FlagArithmetic, GuestMode, Type, ValueId};
use iced_x86::{OpKind, Register};

use crate::{
    AdxSem, BinarySem, LiftError, UnarySem,
    lift::{context::LiftCtx, operand::Destination},
};

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn adx(&mut self, op: AdxSem) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let dst = self.register_view(0)?;
        if !matches!(dst.ty(), Type::I32 | Type::I64) {
            return self.unsupported();
        }

        let lhs = self.state.read_gpr(self.block, self.source, dst)?;
        let rhs = self.read_operand(1, dst.ty())?;
        let value = self.adx_with_flags(lhs, rhs, dst.ty(), op)?;
        self.state.write_gpr(self.block, self.source, dst, value)?;
        Ok(())
    }

    pub(in crate::lift::instruction) fn exchange_add(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination = self.destination(0)?;
        let source = self.register_view(1)?;
        if source.ty() != destination.ty() {
            return self.unsupported();
        }

        let rhs = self.state.read_gpr(self.block, self.source, source)?;
        let lhs = if self.inst.has_lock_prefix() {
            if !destination.is_memory() {
                return self.unsupported();
            }
            destination.atomic(self, BinarySem::Add, rhs)?
        } else {
            destination.read(self)?
        };
        if !self.inst.has_lock_prefix() && destination.is_memory() {
            let sum = self.block.add(self.source, lhs, rhs, destination.ty())?;
            destination.write(self, sum)?;
            self.add_result_flags(lhs, rhs, sum, destination.ty())?;
        } else {
            let sum = self.add_with_flags(lhs, rhs, destination.ty())?;
            if !self.inst.has_lock_prefix() {
                destination.write(self, sum)?;
            }
        }
        if !matches!(destination, Destination::Gpr(view) if view == source) {
            self.state.write_gpr(self.block, self.source, source, lhs)?;
        }
        Ok(())
    }

    pub(in crate::lift::instruction) fn compare_exchange(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination = self.destination(0)?;
        let ty = destination.ty();
        let accumulator = match ty {
            Type::I8 => Register::AL,
            Type::I16 => Register::AX,
            Type::I32 => Register::EAX,
            Type::I64 => Register::RAX,
            _ => return self.unsupported(),
        };
        let accumulator = self.gpr(accumulator)?;
        let expected = self.state.read_gpr(self.block, self.source, accumulator)?;
        let replacement = self.read_operand(1, ty)?;
        let previous = if destination.is_memory() {
            destination.compare_exchange(self, expected, replacement)?
        } else {
            destination.read(self)?
        };
        let _ = self.sub_with_flags(expected, previous, ty)?;
        let failed = self.flag_condition(ConditionCode::NotEqual)?;

        if destination.is_memory() {
            self.state
                .write_gpr_if(self.block, self.source, accumulator, failed, previous)?;
        } else {
            let succeeded = self.flag_condition(ConditionCode::Equal)?;
            let Destination::Gpr(destination) = destination else {
                return self.unsupported();
            };
            self.state.write_gpr_if(
                self.block,
                self.source,
                destination,
                succeeded,
                replacement,
            )?;
            if destination != accumulator {
                self.state
                    .write_gpr_if(self.block, self.source, accumulator, failed, previous)?;
            }
        }
        Ok(())
    }

    pub(in crate::lift::instruction) fn compare_exchange_pair(&mut self) -> Result<(), LiftError> {
        self.require_operands(1)?;
        let destination = self.destination(0)?;
        if !destination.is_memory() {
            return self.unsupported();
        }

        match destination.ty() {
            Type::I64 => self.compare_exchange_dwords(destination),
            Type::V128 if self.mode == aarch64_ir::GuestMode::X86_64 => {
                self.compare_exchange_qwords(destination)
            }
            _ => self.unsupported(),
        }
    }

    fn compare_exchange_dwords(&mut self, destination: Destination) -> Result<(), LiftError> {
        let eax = self.gpr(Register::EAX)?;
        let edx = self.gpr(Register::EDX)?;
        let ebx = self.gpr(Register::EBX)?;
        let ecx = self.gpr(Register::ECX)?;
        let expected_low = self.state.read_gpr(self.block, self.source, eax)?;
        let expected_high = self.state.read_gpr(self.block, self.source, edx)?;
        let replacement_low = self.state.read_gpr(self.block, self.source, ebx)?;
        let replacement_high = self.state.read_gpr(self.block, self.source, ecx)?;
        let expected = self.join_dwords(expected_low, expected_high)?;
        let replacement = self.join_dwords(replacement_low, replacement_high)?;
        let previous = destination.compare_exchange(self, expected, replacement)?;

        self.state.flags_mut().compare_preserve_except_zero(
            self.block,
            self.source,
            expected,
            previous,
        )?;
        let failed = self.flag_condition(ConditionCode::NotEqual)?;
        let previous_low = self.block.truncate(self.source, previous, Type::I32)?;
        let shift = self.block.immediate(self.source, Type::I8, 32)?;
        let previous_high = self
            .block
            .shift_right(self.source, previous, shift, Type::I64)?;
        let previous_high = self.block.truncate(self.source, previous_high, Type::I32)?;
        self.state
            .write_gpr_if(self.block, self.source, eax, failed, previous_low)?;
        self.state
            .write_gpr_if(self.block, self.source, edx, failed, previous_high)?;
        Ok(())
    }

    fn compare_exchange_qwords(&mut self, destination: Destination) -> Result<(), LiftError> {
        let rax = self.gpr(Register::RAX)?;
        let rdx = self.gpr(Register::RDX)?;
        let rbx = self.gpr(Register::RBX)?;
        let rcx = self.gpr(Register::RCX)?;
        let expected = [
            self.state.read_gpr(self.block, self.source, rax)?,
            self.state.read_gpr(self.block, self.source, rdx)?,
        ];
        let replacement = [
            self.state.read_gpr(self.block, self.source, rbx)?,
            self.state.read_gpr(self.block, self.source, rcx)?,
        ];
        let previous = destination.compare_exchange_pair(self, expected, replacement)?;

        let low_difference = self
            .block
            .xor(self.source, expected[0], previous[0], Type::I64)?;
        let high_difference = self
            .block
            .xor(self.source, expected[1], previous[1], Type::I64)?;
        let difference = self
            .block
            .or(self.source, low_difference, high_difference, Type::I64)?;
        let zero = self.block.immediate(self.source, Type::I64, 0)?;
        self.state.flags_mut().compare_preserve_except_zero(
            self.block,
            self.source,
            difference,
            zero,
        )?;
        let failed = self.flag_condition(ConditionCode::NotEqual)?;
        self.state
            .write_gpr_if(self.block, self.source, rax, failed, previous[0])?;
        self.state
            .write_gpr_if(self.block, self.source, rdx, failed, previous[1])?;
        Ok(())
    }

    fn join_dwords(&mut self, low: ValueId, high: ValueId) -> Result<ValueId, LiftError> {
        let low = self.block.zero_extend(self.source, low, Type::I64)?;
        let high = self.block.zero_extend(self.source, high, Type::I64)?;
        let shift = self.block.immediate(self.source, Type::I8, 32)?;
        let high = self.block.shift_left(self.source, high, shift, Type::I64)?;
        self.block
            .or(self.source, low, high, Type::I64)
            .map_err(Into::into)
    }

    pub(in crate::lift::instruction) fn binary(&mut self, op: BinarySem) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let dst = self.destination(0)?;
        if self.inst.has_lock_prefix() {
            return self.atomic_binary(op, dst);
        }
        if op == BinarySem::Xor
            && matches!(dst.ty(), Type::I32 | Type::I64)
            && self.inst.op_kind(1) == OpKind::Register
            && let Destination::Gpr(destination) = dst
            && self.register_view(1)? == destination
        {
            let input = self.state.read_gpr(self.block, self.source, destination)?;
            let value = self.zero_with_flags(input)?;
            self.state
                .write_gpr(self.block, self.source, destination, value)?;
            return Ok(());
        }
        if op == BinarySem::Test
            && self.inst.op_kind(1) == OpKind::Register
            && let Destination::Gpr(destination) = dst
            && !destination.high_byte()
            && self.register_view(1)? == destination
        {
            let input = self.state.read_gpr(self.block, self.source, destination)?;
            self.logic_flags(input, destination.ty())?;
            return Ok(());
        }
        let ptr_ty = match self.mode {
            GuestMode::X86 => Type::I32,
            GuestMode::X86_64 => Type::I64,
        };
        let preserve_stack = if let Destination::Gpr(view) = dst
            && view.ty() == ptr_ty
            && self.state.is_stack_derived(view.index())
        {
            let imm = match self.inst.op_kind(1) {
                OpKind::Immediate8 => Some(i64::from(self.inst.immediate8())),
                OpKind::Immediate8to16 => Some(i64::from(self.inst.immediate8to16())),
                OpKind::Immediate8to32 => Some(i64::from(self.inst.immediate8to32())),
                OpKind::Immediate8to64 => Some(self.inst.immediate8to64()),
                OpKind::Immediate16 => Some(i64::from(self.inst.immediate16())),
                OpKind::Immediate32 => Some(i64::from(self.inst.immediate32())),
                OpKind::Immediate32to64 => Some(self.inst.immediate32to64()),
                OpKind::Immediate64 => Some(self.inst.immediate64() as i64),
                _ => None,
            };
            match (op, imm) {
                (BinarySem::Add | BinarySem::Sub, Some(_)) => true,
                (BinarySem::And, Some(mask)) => (-4096..0).contains(&mask),
                _ => false,
            }
        } else {
            false
        };
        let lhs = dst.read(self)?;
        let rhs = self.read_operand(1, dst.ty())?;

        match op {
            BinarySem::Add | BinarySem::Adc | BinarySem::Sub | BinarySem::Sbb => {
                if dst.is_memory() {
                    let ty = dst.ty();
                    if !self.precise_faults
                        && matches!(op, BinarySem::Add | BinarySem::Sub)
                        && matches!(ty, Type::I32 | Type::I64)
                    {
                        let operation = match op {
                            BinarySem::Add => FlagArithmetic::Add,
                            BinarySem::Sub => FlagArithmetic::Sub,
                            _ => unreachable!(),
                        };
                        let value = match operation {
                            FlagArithmetic::Add => {
                                self.block.add_with_flags(self.source, lhs, rhs)?
                            }
                            FlagArithmetic::Sub => {
                                self.block.sub_with_flags(self.source, lhs, rhs)?
                            }
                        };
                        dst.write(self, value)?;
                        self.state.flags_mut().native_arithmetic_result(
                            self.block,
                            self.source,
                            lhs,
                            rhs,
                            value,
                            ty,
                            operation,
                        )?;
                    } else if matches!(op, BinarySem::Add | BinarySem::Sub)
                        && matches!(ty, Type::I8 | Type::I16)
                    {
                        let native_lhs = self.block.zero_extend(self.source, lhs, Type::I32)?;
                        let native_rhs = self.block.zero_extend(self.source, rhs, Type::I32)?;
                        let value = self.binary_value(op, native_lhs, native_rhs, Type::I32)?;
                        let stored = self.block.truncate(self.source, value, ty)?;
                        dst.write(self, stored)?;
                        self.binary_result_flags(op, native_lhs, native_rhs, value, ty)?;
                    } else {
                        let value = self.binary_value(op, lhs, rhs, ty)?;
                        dst.write(self, value)?;
                        self.binary_result_flags(op, lhs, rhs, value, ty)?;
                    }
                } else {
                    let value = self.binary_flags(op, lhs, rhs, dst.ty())?;
                    dst.write(self, value)?;
                    if preserve_stack && let Destination::Gpr(view) = dst {
                        self.state.mark_stack_derived(view.index());
                    }
                }
            }
            BinarySem::And | BinarySem::Or | BinarySem::Xor => {
                let value = match op {
                    BinarySem::And => self.block.and(self.source, lhs, rhs, dst.ty())?,
                    BinarySem::Or => match self
                        .block
                        .recombine_u32_halves(lhs, rhs)
                        .or_else(|| self.block.recombine_u32_halves(rhs, lhs))
                    {
                        Some(value) => value,
                        None => self.block.or(self.source, lhs, rhs, dst.ty())?,
                    },
                    BinarySem::Xor => self.block.xor(self.source, lhs, rhs, dst.ty())?,
                    _ => unreachable!("logic family was checked before lifting"),
                };
                dst.write(self, value)?;
                if preserve_stack && let Destination::Gpr(view) = dst {
                    self.state.mark_stack_derived(view.index());
                }
                self.logic_flags(value, dst.ty())?;
            }
            BinarySem::Cmp => {
                self.compare_flags(lhs, rhs, dst.ty())?;
            }
            BinarySem::Test => {
                let value = self.block.and(self.source, lhs, rhs, dst.ty())?;
                self.logic_flags(value, dst.ty())?;
            }
        }
        Ok(())
    }

    fn binary_value(
        &mut self,
        op: BinarySem,
        lhs: ValueId,
        rhs: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        match op {
            BinarySem::Add => self
                .block
                .add(self.source, lhs, rhs, ty)
                .map_err(Into::into),
            BinarySem::Adc => self.adc_value(lhs, rhs),
            BinarySem::Sub => self
                .block
                .sub(self.source, lhs, rhs, ty)
                .map_err(Into::into),
            BinarySem::Sbb => self.sbb_value(lhs, rhs),
            BinarySem::And | BinarySem::Or | BinarySem::Xor | BinarySem::Cmp | BinarySem::Test => {
                unreachable!("arithmetic operation was checked before lifting")
            }
        }
    }

    fn binary_flags(
        &mut self,
        op: BinarySem,
        lhs: ValueId,
        rhs: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        match op {
            BinarySem::Add => self.add_with_flags(lhs, rhs, ty),
            BinarySem::Adc => self.adc_with_flags(lhs, rhs, ty),
            BinarySem::Sub => self.sub_with_flags(lhs, rhs, ty),
            BinarySem::Sbb => self.sbb_with_flags(lhs, rhs, ty),
            BinarySem::And | BinarySem::Or | BinarySem::Xor | BinarySem::Cmp | BinarySem::Test => {
                unreachable!("arithmetic operation was checked before lifting")
            }
        }
    }

    fn binary_result_flags(
        &mut self,
        op: BinarySem,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        match op {
            BinarySem::Add => self.add_result_flags(lhs, rhs, result, ty),
            BinarySem::Sub => self.sub_result_flags(lhs, rhs, result, ty),
            BinarySem::Adc => self.adc_result_flags(lhs, rhs, result, ty),
            BinarySem::Sbb => self.sbb_result_flags(lhs, rhs, result, ty),
            BinarySem::And | BinarySem::Or | BinarySem::Xor | BinarySem::Cmp | BinarySem::Test => {
                unreachable!("arithmetic operation was checked before lifting")
            }
        }
    }

    fn atomic_binary(&mut self, op: BinarySem, dst: Destination) -> Result<(), LiftError> {
        if !dst.is_memory() || matches!(op, BinarySem::Cmp | BinarySem::Test) {
            return self.unsupported();
        }
        let ty = dst.ty();
        let rhs = self.read_operand(1, ty)?;
        let carry = if matches!(op, BinarySem::Adc | BinarySem::Sbb) {
            self.test_flags(ConditionCode::Below)?
        } else {
            self.block.immediate(self.source, Type::I32, 0)?
        };
        let update = if matches!(op, BinarySem::Adc | BinarySem::Sbb) {
            let zero = self.block.immediate(self.source, ty, 0)?;
            let one = self.block.immediate(self.source, ty, 1)?;
            let carry_value = self.block.select(self.source, carry, one, zero, ty)?;
            self.block.add(self.source, rhs, carry_value, ty)?
        } else {
            rhs
        };
        let old = dst.atomic(self, op, update)?;

        match op {
            BinarySem::Add | BinarySem::Adc | BinarySem::Sub | BinarySem::Sbb => match op {
                BinarySem::Add => {
                    let _ = self.add_with_flags(old, rhs, ty)?;
                }
                BinarySem::Adc => {
                    let _ = self.adc_with_flags(old, rhs, ty)?;
                }
                BinarySem::Sub => {
                    let _ = self.sub_with_flags(old, rhs, ty)?;
                }
                BinarySem::Sbb => {
                    let _ = self.sbb_with_flags(old, rhs, ty)?;
                }
                _ => unreachable!(),
            },
            BinarySem::And | BinarySem::Or | BinarySem::Xor => {
                let result = match op {
                    BinarySem::And => self.block.and(self.source, old, rhs, ty)?,
                    BinarySem::Or => self.block.or(self.source, old, rhs, ty)?,
                    BinarySem::Xor => self.block.xor(self.source, old, rhs, ty)?,
                    _ => unreachable!(),
                };
                self.logic_flags(result, ty)?;
            }
            BinarySem::Cmp | BinarySem::Test => unreachable!(),
        }
        Ok(())
    }

    pub(in crate::lift::instruction) fn unary(&mut self, op: UnarySem) -> Result<(), LiftError> {
        self.require_operands(1)?;
        let dst = self.destination(0)?;
        let locked = self.inst.has_lock_prefix();
        if locked && !dst.is_memory() {
            return self.unsupported();
        }

        match op {
            UnarySem::Inc | UnarySem::Dec => {
                let one = self.block.immediate(self.source, dst.ty(), 1)?;
                let input = if locked {
                    dst.atomic(
                        self,
                        if op == UnarySem::Inc {
                            BinarySem::Add
                        } else {
                            BinarySem::Sub
                        },
                        one,
                    )?
                } else {
                    dst.read(self)?
                };
                let value = if !locked && dst.is_memory() {
                    let value = if op == UnarySem::Inc {
                        self.block.add(self.source, input, one, dst.ty())?
                    } else {
                        self.block.sub(self.source, input, one, dst.ty())?
                    };
                    dst.write(self, value)?;
                    if op == UnarySem::Inc {
                        self.increment_result_flags(input, one, value, dst.ty())?;
                    } else {
                        self.decrement_result_flags(input, one, value, dst.ty())?;
                    }
                    value
                } else if op == UnarySem::Inc {
                    self.increment(input, one, dst.ty())?
                } else {
                    self.decrement(input, one, dst.ty())?
                };
                if !locked && !dst.is_memory() {
                    dst.write(self, value)?;
                }
            }
            UnarySem::Neg => {
                let input = if locked {
                    dst.atomic_neg(self)?
                } else {
                    dst.read(self)?
                };
                let value = if !locked && dst.is_memory() {
                    let zero = self.block.immediate(self.source, dst.ty(), 0)?;
                    let value = self.block.sub(self.source, zero, input, dst.ty())?;
                    dst.write(self, value)?;
                    self.neg_result_flags(input, value, dst.ty())?;
                    value
                } else {
                    self.neg_with_flags(input, dst.ty())?
                };
                if !locked && !dst.is_memory() {
                    dst.write(self, value)?;
                }
            }
            UnarySem::Not => {
                if locked {
                    let mask = self.block.immediate(self.source, dst.ty(), u64::MAX)?;
                    let _ = dst.atomic(self, BinarySem::Xor, mask)?;
                } else {
                    let input = dst.read(self)?;
                    let value = self.block.not(self.source, input, dst.ty())?;
                    dst.write(self, value)?;
                }
            }
        }
        Ok(())
    }
}
