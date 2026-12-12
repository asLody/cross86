use aarch64_asm::{enc, jit};
use aarch64_ir::{Opcode, Type, ValueId};

use crate::compile::selection::{narrow_nzcv_input, shifted_zero_test};

use super::super::super::condition::Cond;
use super::{
    AluOp, CompileError, LowerCtx, Operand, Width, canonicalize, emit_binary, emit_carry,
    emit_constant, emit_extract, emit_flagged, emit_move, emit_negate, emit_nzcv, emit_shifted,
    emit_unary, immediate, integer_bits, low_input, sign_extend, width,
};

impl LowerCtx<'_, '_, '_> {
    pub(in crate::compile::lower) fn multiply(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(result)?;
        let width = width(ty)?;
        let bits = integer_bits(ty)?;
        let lhs = low_input(self.emitter.superblock, lhs, bits)?;
        let rhs = low_input(self.emitter.superblock, rhs, bits)?;
        let lhs_immediate = immediate(self.emitter.superblock, lhs);
        let rhs_immediate = immediate(self.emitter.superblock, rhs);
        if let (Some(lhs), Some(rhs)) = (lhs_immediate, rhs_immediate) {
            let mask = if bits == 64 {
                u64::MAX
            } else {
                (1_u64 << bits) - 1
            };
            let value = (lhs as u64).wrapping_mul(rhs as u64) & mask;
            let (dst, spill) = self.output(result)?;
            emit_constant(&mut self.emitter.writer, width, dst, value as i64)?;
            return self.finish(dst, spill);
        }

        let (source, constant, value) = match (lhs_immediate, rhs_immediate) {
            (Some(value), None) => (rhs, lhs, value),
            (None, Some(value)) => (lhs, rhs, value),
            _ => return self.binary(AluOp::Mul, result, lhs, rhs),
        };
        let Some(scale) = MulScale::new(sign_extend(value, bits)) else {
            return self.binary(AluOp::Mul, result, source, constant);
        };
        let (dst, spill) = self.output(result)?;
        if matches!(scale, MulScale::Zero) {
            emit_constant(&mut self.emitter.writer, width, dst, 0)?;
            return self.finish(dst, spill);
        }
        let source = self.input(source, width)?;
        scale.emit(&mut self.emitter.writer, width, dst, source)?;
        canonicalize(&mut self.emitter.writer, dst, width, ty)?;
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn multiply_add(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        acc: ValueId,
        subtract: bool,
    ) -> Result<(), CompileError> {
        let width = width(self.value_type(result)?)?;
        let lhs = self.input(lhs, width)?;
        let rhs = self.input(rhs, width)?;
        let acc = self.input(acc, width)?;
        let (dst, spill) = self.output(result)?;
        let writer = &mut self.emitter.writer;
        match (width, subtract) {
            (Width::W32, false) => {
                jit!(writer; madd W(dst.index()), W(lhs.index()), W(rhs.index()), W(acc.index()))?
            }
            (Width::X64, false) => {
                jit!(writer; madd X(dst.index()), X(lhs.index()), X(rhs.index()), X(acc.index()))?
            }
            (Width::W32, true) => {
                jit!(writer; msub W(dst.index()), W(lhs.index()), W(rhs.index()), W(acc.index()))?
            }
            (Width::X64, true) => {
                jit!(writer; msub X(dst.index()), X(lhs.index()), X(rhs.index()), X(acc.index()))?
            }
        }
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn unsigned_multiply(
        &mut self,
        low: ValueId,
        high: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        self.multiply_wide(low, high, lhs, rhs, false)
    }

    pub(in crate::compile::lower) fn signed_multiply(
        &mut self,
        low: ValueId,
        high: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        self.multiply_wide(low, high, lhs, rhs, true)
    }

    pub(in crate::compile::lower) fn unsigned_divide(
        &mut self,
        quotient: ValueId,
        remainder: ValueId,
        dividend: ValueId,
        divisor: ValueId,
    ) -> Result<(), CompileError> {
        self.divide(quotient, remainder, dividend, divisor, false)
    }

    pub(in crate::compile::lower) fn signed_divide(
        &mut self,
        quotient: ValueId,
        remainder: ValueId,
        dividend: ValueId,
        divisor: ValueId,
    ) -> Result<(), CompileError> {
        self.divide(quotient, remainder, dividend, divisor, true)
    }

    pub(in crate::compile::lower) fn unsigned_divide_wide(
        &mut self,
        quotient: ValueId,
        remainder: ValueId,
        runtime: ValueId,
        low: ValueId,
        high: ValueId,
        divisor: ValueId,
    ) -> Result<(), CompileError> {
        let low = self.input(low, Width::X64)?;
        let high = self.input(high, Width::X64)?;
        let divisor = self.input(divisor, Width::X64)?;
        let (quotient, quotient_spill) = self.output(quotient)?;
        let (remainder, remainder_spill) = self.output(remainder)?;
        let (runtime, runtime_spill) = self.output(runtime)?;
        let high_is_zero = (self.aux() & 2) != 0;
        let writer = self.writer();

        if high_is_zero {
            jit!(writer;
                cmp X(divisor.index()), #0;
                cset W(runtime.index()), eq;
                udiv X(quotient.index()), X(low.index()), X(divisor.index());
                msub X(remainder.index()), X(quotient.index()), X(divisor.index()), X(low.index());
                csel X(quotient.index()), X(quotient.index()), X(low.index()), ne;
                csel X(remainder.index()), X(remainder.index()), X(high.index()), ne
            )?;
        } else {
            jit!(writer;
                cmp X(high.index()), #0;
                ccmp X(divisor.index()), #0, eq, #4;
                cset W(runtime.index()), eq;
                udiv X(quotient.index()), X(low.index()), X(divisor.index());
                msub X(remainder.index()), X(quotient.index()), X(divisor.index()), X(low.index());
                csel X(quotient.index()), X(quotient.index()), X(low.index()), ne;
                csel X(remainder.index()), X(remainder.index()), X(high.index()), ne
            )?;
        }

        self.finish(quotient, quotient_spill)?;
        self.finish(remainder, remainder_spill)?;
        self.finish(runtime, runtime_spill)
    }

    /// Emits `udiv`/`sdiv` and derives the remainder with `msub`.
    ///
    /// AArch64 has no remainder instruction: the remainder is the dividend
    /// less the quotient times the divisor, which `msub` computes in one go.
    /// The divisor is guaranteed non-zero by the check the lifter emits, so
    /// AArch64's divide-by-zero-yields-zero behaviour is never observed.
    fn divide(
        &mut self,
        quotient: ValueId,
        remainder: ValueId,
        dividend: ValueId,
        divisor: ValueId,
        signed: bool,
    ) -> Result<(), CompileError> {
        let quotient_needed = self.needed(quotient);
        let remainder_needed = self.needed(remainder);
        if !quotient_needed && !remainder_needed {
            return Ok(());
        }

        let ty = self.value_type(quotient)?;
        if self.value_type(remainder)? != ty {
            return Err(CompileError::InvalidValue(remainder));
        }
        let width = width(ty)?;
        let bits = integer_bits(ty)?;
        let dividend = low_input(self.emitter.superblock, dividend, bits)?;
        let divisor = low_input(self.emitter.superblock, divisor, bits)?;
        let dividend = self.input(dividend, width)?;
        let divisor = self.input(divisor, width)?;

        // The remainder needs the quotient, so it is computed even when only
        // the remainder is wanted; a scratch register holds it in that case.
        let checkpoint = self.scratch.checkpoint();
        let (quotient_register, quotient_spill) = if quotient_needed {
            let (register, spill) = self.output(quotient)?;
            (register, spill)
        } else {
            (self.scratch.take()?, None)
        };
        let sf = u32::from(width == Width::X64);
        let word = if signed {
            aarch64_asm::enc::sdiv(
                sf,
                u32::from(quotient_register.index()),
                u32::from(dividend.index()),
                u32::from(divisor.index()),
            )
        } else {
            aarch64_asm::enc::udiv(
                sf,
                u32::from(quotient_register.index()),
                u32::from(dividend.index()),
                u32::from(divisor.index()),
            )
        };
        self.emitter.writer.emit_word(word)?;

        if remainder_needed {
            let (remainder_register, remainder_spill) = self.output(remainder)?;
            self.emitter.writer.emit_word(aarch64_asm::enc::msub(
                sf,
                u32::from(remainder_register.index()),
                u32::from(quotient_register.index()),
                u32::from(divisor.index()),
                u32::from(dividend.index()),
            ))?;
            self.finish(remainder_register, remainder_spill)?;
        }
        if quotient_needed {
            self.finish(quotient_register, quotient_spill)?;
        }
        self.scratch.restore(checkpoint);
        Ok(())
    }

    fn multiply_wide(
        &mut self,
        low: ValueId,
        high: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        signed: bool,
    ) -> Result<(), CompileError> {
        let low_needed = self.needed(low);
        let high_needed = self.needed(high);
        if !high_needed {
            return if low_needed {
                self.multiply(low, lhs, rhs)
            } else {
                Ok(())
            };
        }

        let ty = self.value_type(high)?;
        if self.value_type(low)? != ty {
            return Err(CompileError::InvalidValue(low));
        }
        let width = width(ty)?;
        let bits = integer_bits(ty)?;
        let lhs = low_input(self.emitter.superblock, lhs, bits)?;
        let rhs = low_input(self.emitter.superblock, rhs, bits)?;
        let lhs = self.input(lhs, width)?;
        let rhs = self.input(rhs, width)?;
        let low_output = low_needed.then(|| self.output(low)).transpose()?;
        let (high, high_spill) = self.output(high)?;

        match (width, low_output, signed) {
            (Width::W32, Some((low, low_spill)), false) => {
                let writer = &mut self.emitter.writer;
                jit!(writer;
                    umull X(low.index()), W(lhs.index()), W(rhs.index());
                    lsr X(high.index()), X(low.index()), #32
                )?;
                self.finish(low, low_spill)?;
            }
            (Width::W32, Some((low, low_spill)), true) => {
                jit!(self.writer();
                    smull X(low.index()), W(lhs.index()), W(rhs.index());
                    asr X(high.index()), X(low.index()), #32
                )?;
                self.finish(low, low_spill)?;
            }
            (Width::W32, None, false) => {
                let writer = &mut self.emitter.writer;
                jit!(writer;
                    umull X(high.index()), W(lhs.index()), W(rhs.index());
                    lsr X(high.index()), X(high.index()), #32
                )?;
            }
            (Width::W32, None, true) => jit!(self.writer();
                smull X(high.index()), W(lhs.index()), W(rhs.index());
                asr X(high.index()), X(high.index()), #32
            )?,
            (Width::X64, Some((low, low_spill)), false) => {
                self.wide_mul64(low, high, lhs, rhs, false)?;
                self.finish(low, low_spill)?;
            }
            (Width::X64, Some((low, low_spill)), true) => {
                self.wide_mul64(low, high, lhs, rhs, true)?;
                self.finish(low, low_spill)?;
            }
            (Width::X64, None, false) => {
                let writer = &mut self.emitter.writer;
                jit!(writer; umulh X(high.index()), X(lhs.index()), X(rhs.index()))?;
            }
            (Width::X64, None, true) => {
                jit!(self.writer(); smulh X(high.index()), X(lhs.index()), X(rhs.index()))?;
            }
        }
        self.finish(high, high_spill)
    }

    fn wide_mul64(
        &mut self,
        low: crate::Gpr,
        high: crate::Gpr,
        lhs: crate::Gpr,
        rhs: crate::Gpr,
        signed: bool,
    ) -> Result<(), CompileError> {
        let low_aliases_input = low == lhs || low == rhs;
        let high_aliases_input = high == lhs || high == rhs;
        if !low_aliases_input {
            emit_mul_low(self.writer(), low, lhs, rhs)?;
            emit_mul_high(self.writer(), high, lhs, rhs, signed)?;
        } else if !high_aliases_input {
            emit_mul_high(self.writer(), high, lhs, rhs, signed)?;
            emit_mul_low(self.writer(), low, lhs, rhs)?;
        } else {
            let saved_high = self.scratch.take()?;
            emit_mul_high(self.writer(), saved_high, lhs, rhs, signed)?;
            emit_mul_low(self.writer(), low, lhs, rhs)?;
            emit_move(self.writer(), Width::X64, high, saved_high)?;
        }
        Ok(())
    }

    pub(in crate::compile::lower) fn binary(
        &mut self,
        op: AluOp,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(result)?;
        let width = width(ty)?;
        let bits = integer_bits(ty)?;
        let lhs = low_input(self.emitter.superblock, lhs, bits)?;
        let rhs = low_input(self.emitter.superblock, rhs, bits)?;
        if op == AluOp::Sub && lhs == rhs {
            let (dst, spill) = self.output(result)?;
            emit_constant(&mut self.emitter.writer, width, dst, 0)?;
            return self.finish(dst, spill);
        }
        if op == AluOp::Sub
            && immediate(self.emitter.superblock, lhs) == Some(0)
            && immediate(self.emitter.superblock, rhs).is_none()
        {
            let (dst, spill) = self.output(result)?;
            let rhs = self.input(rhs, width)?;
            emit_negate(&mut self.emitter.writer, width, Some(dst), rhs, false)?;
            canonicalize(&mut self.emitter.writer, dst, width, ty)?;
            return self.finish(dst, spill);
        }
        let (lhs, rhs) = if op.is_commutative()
            && immediate(self.emitter.superblock, lhs).is_some()
            && immediate(self.emitter.superblock, rhs).is_none()
        {
            (rhs, lhs)
        } else {
            (lhs, rhs)
        };
        let (dst, spill) = self.output(result)?;
        let lhs = self.input(lhs, width)?;
        let (op, rhs) = match immediate(self.emitter.superblock, rhs)
            .and_then(|value| op.select_immediate(width, value))
        {
            Some((op, value)) => (op, Operand::Immediate(value)),
            None => (op, Operand::Register(self.input(rhs, width)?)),
        };
        emit_binary(&mut self.emitter.writer, op, width, dst, lhs, rhs)?;
        if !matches!(op, AluOp::And | AluOp::Bic | AluOp::Or | AluOp::Xor) {
            canonicalize(&mut self.emitter.writer, dst, width, ty)?;
        }
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn add_constant(
        &mut self,
        result: ValueId,
        base: ValueId,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(result)?;
        let width = width(ty)?;
        let (dst, spill) = self.output(result)?;
        let src = self.input(base, width)?;
        let offset = self.aux() as i64;
        if offset == 0 {
            // Canceling offsets still write the W register and clear its upper half.
            if ty == Type::I32
                && dst == src
                && !super::has_zero_upper(self.emitter.superblock, base)?
            {
                jit!(self.writer(); mov W(dst.index()), W(src.index()))?;
            } else {
                emit_move(self.writer(), width, dst, src)?;
            }
        } else if let Some((op, offset)) = AluOp::Add.select_immediate(width, offset) {
            emit_binary(
                self.writer(),
                op,
                width,
                dst,
                src,
                Operand::Immediate(offset),
            )?;
        } else {
            let constant = if dst == src {
                self.scratch.take()?
            } else {
                dst
            };
            emit_constant(self.writer(), width, constant, offset)?;
            emit_binary(
                self.writer(),
                AluOp::Add,
                width,
                dst,
                src,
                Operand::Register(constant),
            )?;
        }
        canonicalize(self.writer(), dst, width, ty)?;
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn native_binary(
        &mut self,
        op: AluOp,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(result)?;
        let width = width(ty)?;
        if op == AluOp::Sub
            && immediate(self.emitter.superblock, lhs) == Some(0)
            && immediate(self.emitter.superblock, rhs).is_none()
        {
            let rhs = self.input(rhs, width)?;
            if self.result_location(result).is_none() {
                return emit_negate(&mut self.emitter.writer, width, None, rhs, true)
                    .map_err(Into::into);
            }
            let (dst, spill) = self.output(result)?;
            emit_negate(&mut self.emitter.writer, width, Some(dst), rhs, true)?;
            return self.finish(dst, spill);
        }
        let (lhs, rhs) = if op.is_commutative()
            && immediate(self.emitter.superblock, lhs).is_some()
            && immediate(self.emitter.superblock, rhs).is_none()
        {
            (rhs, lhs)
        } else {
            (lhs, rhs)
        };
        let lhs = self.input(lhs, width)?;
        let (op, rhs) = match immediate(self.emitter.superblock, rhs)
            .and_then(|value| op.select_immediate(width, value))
        {
            Some((op, value)) => (op, Operand::Immediate(value)),
            None => (op, Operand::Register(self.input(rhs, width)?)),
        };
        if self.result_location(result).is_none() {
            return emit_nzcv(&mut self.emitter.writer, op, width, lhs, rhs).map_err(Into::into);
        }
        let (dst, spill) = self.output(result)?;
        emit_flagged(&mut self.emitter.writer, op, width, dst, lhs, rhs)?;
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn native_nzcv(
        &mut self,
        op: AluOp,
        mut lhs: ValueId,
        mut rhs: ValueId,
    ) -> Result<(), CompileError> {
        let size = aarch64_ir::IntegerSize::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        if matches!(self.opcode(), Opcode::AddNzcv | Opcode::SubNzcv) {
            lhs = narrow_nzcv_input(self.emitter.superblock, lhs, size.bits())?;
            rhs = narrow_nzcv_input(self.emitter.superblock, rhs, size.bits())?;
        } else {
            lhs = low_input(self.emitter.superblock, lhs, size.bits())?;
            rhs = low_input(self.emitter.superblock, rhs, size.bits())?;
        }
        let ty = self.value_type(lhs)?;
        if integer_bits(ty)? < size.bits() {
            return Err(CompileError::InvalidValue(lhs));
        }
        let width = if size.bits() <= 32 {
            Width::W32
        } else {
            Width::X64
        };
        if size.bits() < 32 {
            let shift = i64::from(32 - size.bits());
            let mask = (1_u64 << size.bits()) - 1;
            let same_input = lhs == rhs;
            if op == AluOp::Sub && immediate(self.emitter.superblock, lhs) == Some(0) {
                let rhs = self.input(rhs, Width::W32)?;
                jit!(self.writer();
                    subs WZR, WZR, W(rhs.index()), lsl #shift
                )?;
                return Ok(());
            }
            if !same_input && let Some(rhs_imm) = immediate(self.emitter.superblock, rhs) {
                match op {
                    AluOp::Add | AluOp::Sub => {
                        let aligned_rhs = ((rhs_imm as u64 & mask) << shift) as i64;
                        if let Some((selected_op, encoded)) =
                            op.select_immediate(Width::W32, aligned_rhs)
                            && selected_op == op
                        {
                            let lhs = self.input(lhs, Width::W32)?;
                            let work = self.scratch.take()?;
                            jit!(self.writer();
                                lsl W(work.index()), W(lhs.index()), #shift
                            )?;
                            emit_nzcv(
                                self.writer(),
                                op,
                                Width::W32,
                                work,
                                Operand::Immediate(encoded),
                            )?;
                            return Ok(());
                        }
                    }
                    AluOp::And => {
                        let masked = (rhs_imm as u64 & mask) as i64;
                        if masked == 0 {
                            jit!(self.writer(); adds WZR, WZR, #0)?;
                            return Ok(());
                        }
                        if let Some((AluOp::And, encoded)) =
                            AluOp::And.select_immediate(Width::W32, masked)
                        {
                            let lhs = self.input(lhs, Width::W32)?;
                            let work = self.scratch.take()?;
                            emit_binary(
                                self.writer(),
                                AluOp::And,
                                Width::W32,
                                work,
                                lhs,
                                Operand::Immediate(encoded),
                            )?;
                            jit!(self.writer();
                                adds WZR, WZR, W(work.index()), lsl #shift
                            )?;
                            return Ok(());
                        }
                    }
                    _ => {}
                }
            }
            let lhs = self.input(lhs, Width::W32)?;
            let rhs = self.input(rhs, Width::W32)?;
            match op {
                AluOp::And if same_input => {
                    jit!(self.writer();
                        adds WZR, WZR, W(lhs.index()), lsl #shift
                    )?;
                }
                op => {
                    let work = self.scratch.take()?;
                    match op {
                        AluOp::Add => jit!(self.writer();
                            lsl W(work.index()), W(lhs.index()), #shift;
                            adds WZR, W(work.index()), W(rhs.index()), lsl #shift
                        )?,
                        AluOp::Sub => jit!(self.writer();
                            lsl W(work.index()), W(lhs.index()), #shift;
                            subs WZR, W(work.index()), W(rhs.index()), lsl #shift
                        )?,
                        AluOp::And => jit!(self.writer();
                            and W(work.index()), W(lhs.index()), W(rhs.index());
                            adds WZR, WZR, W(work.index()), lsl #shift
                        )?,
                        _ => unreachable!("native NZCV supports add, sub, and test"),
                    }
                }
            }
            return Ok(());
        }
        if size.bits() != width.bits() {
            return Err(CompileError::InvalidValue(lhs));
        }
        let lhs = self.input(lhs, width)?;
        let (op, rhs) = match immediate(self.emitter.superblock, rhs)
            .and_then(|value| op.select_immediate(width, value))
        {
            Some((op, value)) => (op, Operand::Immediate(value)),
            None => (op, Operand::Register(self.input(rhs, width)?)),
        };
        emit_nzcv(&mut self.emitter.writer, op, width, lhs, rhs).map_err(Into::into)
    }

    pub(in crate::compile::lower) fn native_zero_test(
        &mut self,
        mut lhs: ValueId,
        mut rhs: ValueId,
    ) -> Result<(), CompileError> {
        let size = aarch64_ir::IntegerSize::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        if size.bits() >= 32 {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        if let Some((src, is_64, shifted_mask)) =
            shifted_zero_test(self.emitter.superblock, lhs, rhs, size.bits())?
        {
            let test_width = if is_64 { Width::X64 } else { Width::W32 };
            let src_reg = self.input(src, test_width)?;
            let Some((op, encoded)) = AluOp::And.select_immediate(test_width, shifted_mask) else {
                return Err(CompileError::InvalidInstruction(self.inst));
            };
            return emit_nzcv(
                self.writer(),
                op,
                test_width,
                src_reg,
                Operand::Immediate(encoded),
            )
            .map_err(Into::into);
        }
        lhs = low_input(self.emitter.superblock, lhs, size.bits())?;
        rhs = low_input(self.emitter.superblock, rhs, size.bits())?;
        let mask = (1_i64 << size.bits()) - 1;
        let lhs_register = self.input(lhs, Width::W32)?;

        if let Some(value) = immediate(self.emitter.superblock, rhs)
            && let Some((op, value)) = AluOp::And.select_immediate(Width::W32, value & mask)
        {
            return emit_nzcv(
                self.writer(),
                op,
                Width::W32,
                lhs_register,
                Operand::Immediate(value),
            )
            .map_err(Into::into);
        }
        if lhs == rhs {
            return emit_nzcv(
                self.writer(),
                AluOp::And,
                Width::W32,
                lhs_register,
                Operand::Immediate(mask),
            )
            .map_err(Into::into);
        }

        let rhs = self.input(rhs, Width::W32)?;
        let work = self.scratch.take()?;
        emit_binary(
            self.writer(),
            AluOp::And,
            Width::W32,
            work,
            lhs_register,
            Operand::Register(rhs),
        )?;
        emit_nzcv(
            self.writer(),
            AluOp::And,
            Width::W32,
            work,
            Operand::Immediate(mask),
        )
        .map_err(Into::into)
    }

    pub(in crate::compile::lower) fn native_carry(
        &mut self,
        result: Option<ValueId>,
        lhs: ValueId,
        rhs: ValueId,
        subtract: bool,
        set_flags: bool,
    ) -> Result<(), CompileError> {
        let ty = result.map_or_else(|| self.value_type(lhs), |value| self.value_type(value))?;
        let width = width(ty)?;
        let output = result
            .filter(|&value| self.needed(value))
            .map(|value| self.output(value))
            .transpose()?;
        let lhs = self.input(lhs, width)?;
        let rhs = if immediate(self.emitter.superblock, rhs) == Some(0) {
            None
        } else {
            Some(self.input(rhs, width)?)
        };
        emit_carry(
            &mut self.emitter.writer,
            subtract,
            set_flags,
            width,
            output.map(|(dst, _)| dst),
            lhs,
            rhs,
        )?;
        if let Some((dst, spill)) = output {
            canonicalize(&mut self.emitter.writer, dst, width, ty)?;
            self.finish(dst, spill)?;
        }
        Ok(())
    }

    pub(in crate::compile::lower) fn narrow_carry(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        subtract: bool,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(result)?;
        let bits = match ty {
            Type::I8 => 8_u8,
            Type::I16 => 16_u8,
            _ => return Err(CompileError::UnsupportedType(ty)),
        };
        if subtract && lhs == rhs {
            let (dst, spill) = self.output_or_scratch(result)?;
            let flags = self.emitter.config.flags();
            jit!(self.writer(); sbcs W(dst.index()), WZR, WZR)?;
            canonicalize(&mut self.emitter.writer, dst, Width::W32, ty)?;
            jit!(self.writer();
                mov W(flags.pf().index()), W(dst.index());
                mov W(flags.af().index()), WZR
            )?;
            return self.finish(dst, spill);
        }
        let lhs = self.gpr_input(lhs, Width::W32)?;
        let rhs = self.gpr_input(rhs, Width::W32)?;
        let lhs_register = lhs.register();
        let rhs_register = rhs.register();
        let (dst, spill) = self.output_or_scratch(result)?;
        debug_assert_ne!(dst, lhs_register, "late lhs must not alias the result");
        debug_assert_ne!(dst, rhs_register, "late rhs must not alias the result");
        let rhs_with_carry = self.scratch.take()?;
        let overflow = if rhs.is_temporary() {
            rhs_register
        } else {
            self.scratch.take()?
        };
        let flags = self.emitter.config.flags();
        let pf = flags.pf();
        let af = flags.af();
        let increment_when = if subtract { Cond::Cs } else { Cond::Cc };
        jit!(self.writer(); eor W(af.index()), W(lhs_register.index()), W(rhs_register.index()))?;
        emit_extract(
            self.writer(),
            rhs_with_carry,
            rhs_register,
            Width::W32,
            0,
            bits,
            false,
        )?;
        emit_extract(
            self.writer(),
            overflow,
            lhs_register,
            Width::W32,
            0,
            bits,
            false,
        )?;
        jit!(self.writer();
            csinc W(rhs_with_carry.index()), W(rhs_with_carry.index()), W(rhs_with_carry.index()), Cond(increment_when as u8)
        )?;
        if subtract {
            jit!(self.writer();
                sub W(dst.index()), W(overflow.index()), W(rhs_with_carry.index())
            )?;
        } else {
            jit!(self.writer();
                add W(dst.index()), W(overflow.index()), W(rhs_with_carry.index())
            )?;
        }
        canonicalize(&mut self.emitter.writer, dst, Width::W32, ty)?;
        if subtract {
            jit!(self.writer(); cmp W(overflow.index()), W(rhs_with_carry.index()))?;
        } else {
            jit!(self.writer(); cmp W(dst.index()), W(rhs_with_carry.index()))?;
        }
        let sign = i64::from(bits - 1);
        jit!(self.writer();
            cset W(rhs_with_carry.index()), lo;
            eor W(rhs_with_carry.index()), W(rhs_with_carry.index()), #1;
            eor W(overflow.index()), W(overflow.index()), W(dst.index())
        )?;
        if subtract {
            jit!(self.writer(); and W(overflow.index()), W(af.index()), W(overflow.index()))?;
        } else {
            jit!(self.writer(); bic W(overflow.index()), W(overflow.index()), W(af.index()))?;
        }
        let nzcv = if lhs.is_temporary() {
            lhs_register
        } else {
            self.scratch.take()?
        };
        let nz_shift = i64::from(32 - bits);
        jit!(self.writer();
            ubfx X(overflow.index()), X(overflow.index()), #sign, #1;
            mov W(pf.index()), W(dst.index());
            lsl W(nzcv.index()), W(dst.index()), #nz_shift;
            adds WZR, W(nzcv.index()), #0;
            mrs X(nzcv.index()), S3_3_C4_C2_0;
            bfi X(nzcv.index()), X(rhs_with_carry.index()), #29, #1;
            bfi X(nzcv.index()), X(overflow.index()), #28, #1;
            msr S3_3_C4_C2_0, X(nzcv.index())
        )?;
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn narrow_carry_nzcv(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
        subtract: bool,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(result)?;
        let bits = match ty {
            Type::I8 => 8_u8,
            Type::I16 => 16_u8,
            _ => return Err(CompileError::UnsupportedType(ty)),
        };
        let lhs_value = lhs;
        let lhs = self.input(lhs, Width::W32)?;
        let rhs = self.input(rhs, Width::W32)?;
        let result = self.input(result, Width::W32)?;
        let adjusted = self.scratch.take()?;
        let carry = self.scratch.take()?;
        let overflow = self.scratch.take()?;
        let increment_when = if subtract { Cond::Cs } else { Cond::Cc };
        let lhs_for_carry = if crate::compile::selection::w32_upper_bits_zero(
            self.emitter.superblock,
            lhs_value,
            bits,
        )? {
            lhs
        } else {
            emit_extract(self.writer(), overflow, lhs, Width::W32, 0, bits, false)?;
            overflow
        };

        emit_extract(self.writer(), adjusted, rhs, Width::W32, 0, bits, false)?;
        jit!(self.writer();
            csinc W(adjusted.index()), W(adjusted.index()), W(adjusted.index()), Cond(increment_when as u8)
        )?;
        if subtract {
            jit!(self.writer();
                cmp W(lhs_for_carry.index()), W(adjusted.index());
                cset W(carry.index()), hs
            )?;
        } else {
            let carry_bit = i64::from(bits);
            jit!(self.writer();
                add W(adjusted.index()), W(lhs_for_carry.index()), W(adjusted.index());
                ubfx W(carry.index()), W(adjusted.index()), #carry_bit, #1
            )?;
        }
        jit!(self.writer();
            eor W(overflow.index()), W(lhs.index()), W(result.index());
            eor W(adjusted.index()), W(lhs.index()), W(rhs.index())
        )?;
        if subtract {
            jit!(self.writer();
                and W(overflow.index()), W(adjusted.index()), W(overflow.index())
            )?;
        } else {
            jit!(self.writer();
                bic W(overflow.index()), W(overflow.index()), W(adjusted.index())
            )?;
        }

        let sign = i64::from(bits - 1);
        let nz_shift = i64::from(32 - bits);
        jit!(self.writer();
            ubfx X(overflow.index()), X(overflow.index()), #sign, #1;
            lsl W(adjusted.index()), W(result.index()), #nz_shift;
            adds WZR, W(adjusted.index()), #0;
            mrs X(adjusted.index()), S3_3_C4_C2_0;
            bfi X(adjusted.index()), X(carry.index()), #29, #1;
            bfi X(adjusted.index()), X(overflow.index()), #28, #1;
            msr S3_3_C4_C2_0, X(adjusted.index())
        )?;
        Ok(())
    }

    pub(in crate::compile::lower) fn shifted(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(result)?;
        let width = width(ty)?;
        let shift =
            aarch64_ir::Shift::decode(self.aux()).ok_or(CompileError::InvalidValue(result))?;
        let (dst, spill) = self.output(result)?;
        let lhs = self.input(lhs, width)?;
        let rhs = self.input(rhs, width)?;
        let opcode = self.opcode();
        emit_shifted(
            &mut self.emitter.writer,
            opcode,
            width,
            dst,
            lhs,
            rhs,
            shift,
        )?;
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn extended_signed32(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        subtract: bool,
    ) -> Result<(), CompileError> {
        let shift = u32::try_from(self.aux())
            .ok()
            .filter(|&shift| shift <= 4)
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let (dst, spill) = self.output(result)?;
        let lhs = self.input(lhs, Width::X64)?;
        let rhs = self.input(rhs, Width::W32)?;
        let word = if subtract {
            enc::sub_ext(
                1,
                dst.index().into(),
                lhs.index().into(),
                rhs.index().into(),
                6,
                shift,
            )
        } else {
            enc::add_ext(
                1,
                dst.index().into(),
                lhs.index().into(),
                rhs.index().into(),
                6,
                shift,
            )
        };
        self.emitter.writer.emit_word(word)?;
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn abs(
        &mut self,
        result: ValueId,
        input: ValueId,
        from_nzcv: bool,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(result)?;
        let width = width(ty)?;
        let (dst, spill) = self.output(result)?;
        let src = self.input(input, width)?;
        if !from_nzcv {
            match width {
                Width::W32 => jit!(self.writer(); cmp W(src.index()), #0)?,
                Width::X64 => jit!(self.writer(); cmp X(src.index()), #0)?,
            }
        }
        self.emitter.writer.emit_word(enc::csneg(
            width.sf(),
            dst.index().into(),
            src.index().into(),
            src.index().into(),
            Cond::Pl as u32,
        ))?;
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn unary(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(result)?;
        let width = width(ty)?;
        let (dst, spill) = self.output(result)?;
        let src = self.input(input, width)?;
        let opcode = self.opcode();
        emit_unary(&mut self.emitter.writer, opcode, width, dst, src)?;
        canonicalize(&mut self.emitter.writer, dst, width, ty)?;
        self.finish(dst, spill)
    }
}

fn emit_mul_low(
    writer: &mut aarch64_asm::CodeWriter<'_>,
    dst: crate::Gpr,
    lhs: crate::Gpr,
    rhs: crate::Gpr,
) -> Result<(), CompileError> {
    jit!(writer; mul X(dst.index()), X(lhs.index()), X(rhs.index()))?;
    Ok(())
}

fn emit_mul_high(
    writer: &mut aarch64_asm::CodeWriter<'_>,
    dst: crate::Gpr,
    lhs: crate::Gpr,
    rhs: crate::Gpr,
    signed: bool,
) -> Result<(), CompileError> {
    if signed {
        jit!(writer; smulh X(dst.index()), X(lhs.index()), X(rhs.index()))?;
    } else {
        jit!(writer; umulh X(dst.index()), X(lhs.index()), X(rhs.index()))?;
    }
    Ok(())
}

#[derive(Copy, Clone)]
enum MulScale {
    Zero,
    Identity,
    Negate,
    Shift(u8),
    ShiftAdd(u8),
}

impl MulScale {
    fn new(value: i64) -> Option<Self> {
        match value {
            0 => Some(Self::Zero),
            1 => Some(Self::Identity),
            -1 => Some(Self::Negate),
            value if value > 0 && (value as u64).is_power_of_two() => {
                Some(Self::Shift((value as u64).trailing_zeros() as u8))
            }
            value if value > 1 && ((value - 1) as u64).is_power_of_two() => {
                Some(Self::ShiftAdd(((value - 1) as u64).trailing_zeros() as u8))
            }
            _ => None,
        }
    }

    fn emit(
        self,
        writer: &mut aarch64_asm::CodeWriter<'_>,
        width: Width,
        dst: crate::Gpr,
        source: crate::Gpr,
    ) -> Result<(), CompileError> {
        match (self, width) {
            (Self::Zero, _) => unreachable!("zero multiplication returns before reading input"),
            (Self::Identity, _) => emit_move(writer, width, dst, source)?,
            (Self::Negate, Width::W32) => jit!(writer; neg W(dst.index()), W(source.index()))?,
            (Self::Negate, Width::X64) => jit!(writer; neg X(dst.index()), X(source.index()))?,
            (Self::Shift(shift), Width::W32) => {
                jit!(writer; lsl W(dst.index()), W(source.index()), #shift)?
            }
            (Self::Shift(shift), Width::X64) => {
                jit!(writer; lsl X(dst.index()), X(source.index()), #shift)?
            }
            (Self::ShiftAdd(shift), Width::W32) => jit!(writer;
                add W(dst.index()), W(source.index()), W(source.index()), lsl #shift
            )?,
            (Self::ShiftAdd(shift), Width::X64) => jit!(writer;
                add X(dst.index()), X(source.index()), X(source.index()), lsl #shift
            )?,
        }
        Ok(())
    }
}
