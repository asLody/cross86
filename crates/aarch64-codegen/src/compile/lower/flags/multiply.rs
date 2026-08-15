use crate::Gpr;
use crate::compile::CompileError;
use crate::compile::condition::{Cond, MulExpr};
use crate::compile::lower::integer::{immediate, sign_extend, width};
use aarch64_asm::jit;

use super::FlagEmitter;
use super::encode::emit_cset;

impl FlagEmitter<'_, '_, '_> {
    pub(super) fn emit_multiply_word(
        &mut self,
        expression: MulExpr,
        low: aarch64_ir::ValueId,
        dst: Gpr,
    ) -> Result<(), CompileError> {
        self.emit_multiply_overflow(expression, low, dst)?;
        let writer = &mut self.emitter.writer;
        jit!(writer; orr W(dst.index()), W(dst.index()), W(dst.index()), lsl #11)?;
        Ok(())
    }

    fn emit_multiply_overflow(
        &mut self,
        expression: MulExpr,
        low: aarch64_ir::ValueId,
        dst: Gpr,
    ) -> Result<(), CompileError> {
        if let Some(overflow) = self.constant_overflow(expression) {
            return self.emit_bool(dst, overflow);
        }
        let lhs = self.multiply_input(expression.lhs)?;
        let rhs = self.multiply_input(expression.rhs)?;
        let low = (expression.bits == 64)
            .then(|| self.multiply_input(low))
            .transpose()?;
        match expression.bits {
            8 => self.emit_byte_overflow(dst, lhs, rhs),
            16 => self.emit_word_overflow(dst, lhs, rhs),
            32 => self.emit_dword_overflow(dst, lhs, rhs),
            64 => self.emit_qword_overflow(
                dst,
                lhs,
                rhs,
                low.unwrap_or_else(|| unreachable!("64-bit multiply has a low result")),
            ),
            _ => Err(CompileError::UnsupportedType(expression.ty)),
        }
    }

    fn emit_byte_overflow(&mut self, dst: Gpr, lhs: Gpr, rhs: Gpr) -> Result<(), CompileError> {
        let signed_lhs = self.scratch.take()?;
        let signed_rhs = self.scratch.take()?;
        jit!(self.writer();
            sxtb W(signed_lhs.index()), W(lhs.index());
            sxtb W(signed_rhs.index()), W(rhs.index());
            mul W(dst.index()), W(signed_lhs.index()), W(signed_rhs.index());
            sxtb W(signed_lhs.index()), W(dst.index());
            cmp W(dst.index()), W(signed_lhs.index());
            cset W(dst.index()), ne
        )?;
        Ok(())
    }

    fn constant_overflow(&self, expression: MulExpr) -> Option<bool> {
        let lhs = immediate(self.emitter.superblock, expression.lhs)
            .map(|value| sign_extend(value, expression.bits));
        let rhs = immediate(self.emitter.superblock, expression.rhs)
            .map(|value| sign_extend(value, expression.bits));
        match (lhs, rhs) {
            (Some(lhs), Some(rhs)) => {
                let product = i128::from(lhs) * i128::from(rhs);
                let bound = 1_i128 << (expression.bits - 1);
                Some(product < -bound || product >= bound)
            }
            (Some(0), _) | (Some(1), _) | (_, Some(0)) | (_, Some(1)) => Some(false),
            _ => None,
        }
    }

    fn multiply_input(&mut self, value: aarch64_ir::ValueId) -> Result<Gpr, CompileError> {
        let ty = self
            .emitter
            .superblock
            .value(value)
            .map(|value| value.ty())
            .ok_or(CompileError::InvalidValue(value))?;
        self.input(value, width(ty)?)
    }

    fn emit_word_overflow(&mut self, dst: Gpr, lhs: Gpr, rhs: Gpr) -> Result<(), CompileError> {
        let signed_lhs = self.scratch.take()?;
        let signed_rhs = self.scratch.take()?;
        let writer = &mut self.emitter.writer;
        jit!(writer;
            sxth W(signed_lhs.index()), W(lhs.index());
            sxth W(signed_rhs.index()), W(rhs.index());
            mul W(dst.index()), W(signed_lhs.index()), W(signed_rhs.index());
            sxth W(signed_lhs.index()), W(dst.index());
            cmp W(dst.index()), W(signed_lhs.index());
            cset W(dst.index()), ne
        )?;
        Ok(())
    }

    fn emit_dword_overflow(&mut self, dst: Gpr, lhs: Gpr, rhs: Gpr) -> Result<(), CompileError> {
        let writer = &mut self.emitter.writer;
        jit!(writer;
            smull X(dst.index()), W(lhs.index()), W(rhs.index());
            cmp X(dst.index()), W(dst.index()), sxtw
        )?;
        emit_cset(writer, dst, Cond::Ne)?;
        Ok(())
    }

    fn emit_qword_overflow(
        &mut self,
        dst: Gpr,
        lhs: Gpr,
        rhs: Gpr,
        low: Gpr,
    ) -> Result<(), CompileError> {
        let high = self.scratch.take()?;
        let writer = &mut self.emitter.writer;
        jit!(writer;
            smulh X(high.index()), X(lhs.index()), X(rhs.index());
            cmp X(high.index()), X(low.index()), asr #63
        )?;
        emit_cset(writer, dst, Cond::Ne)?;
        Ok(())
    }
}
