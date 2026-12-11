mod crypto;
mod element;
mod encode;
mod extend;
mod extract;
mod float;
mod horizontal;
mod multiply;
mod narrow;
mod reduction;
mod shift;
mod storage;
mod string;

use aarch64_asm::{enc, jit};
use aarch64_ir::{ElementSize, Type, ValueId, VectorBinaryOp, VectorConstantKind, VectorUnaryOp};

use super::super::allocation::{Location, SpillSlot};
use super::{CompileError, LowerCtx, StateBindings};

pub(super) use crypto::AesRound;
pub(super) use encode::BitwiseOp;
pub(super) use storage::{emit_move, emit_spill_load, emit_spill_store};

impl LowerCtx<'_, '_, '_> {
    pub(super) fn vector_unary(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let operation =
            VectorUnaryOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output_vector(result)?;
        self.emitter
            .writer
            .emit_word(encode::unary(operation, dst, input))?;
        self.finish_vector(dst, spill)
    }

    pub(super) fn vector_binary(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let operation = VectorBinaryOp::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let (dst, spill) = self.output_vector(result)?;
        self.emitter
            .writer
            .emit_word(encode::binary(operation, dst, lhs, rhs))?;
        self.finish_vector(dst, spill)
    }

    pub(super) fn vector_test(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let vector = self.vector_scratch.take()?;
        let work = self.scratch.take()?;
        let (dst, spill) = self.output(result)?;
        jit!(self.writer();
            and V(vector.index()).b16, V(lhs.index()).b16, V(rhs.index()).b16;
            umaxv V(vector.index()).b[0], V(vector.index()).b16;
            umov W(dst.index()), V(vector.index()).b[0];
            cmp W(dst.index()), #0;
            cset W(dst.index()), eq;
            bic V(vector.index()).b16, V(rhs.index()).b16, V(lhs.index()).b16;
            umaxv V(vector.index()).b[0], V(vector.index()).b16;
            umov W(work.index()), V(vector.index()).b[0];
            cmp W(work.index()), #0;
            cset W(work.index()), eq;
            orr W(dst.index()), W(work.index()), W(dst.index()), lsl #6
        )?;
        self.finish(dst, spill)
    }

    pub(super) fn vector_sign_test(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let shift = match ElementSize::decode(self.aux()) {
            Some(ElementSize::I32) => 33,
            Some(ElementSize::I64) => 65,
            _ => return Err(CompileError::InvalidInstruction(self.inst)),
        };
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let vector = self.vector_scratch.take()?;
        let work = self.scratch.take()?;
        let (dst, spill) = self.output(result)?;
        let writer = &mut self.emitter.writer;
        writer.emit_word(enc::and_vec(
            1,
            u32::from(vector.index()),
            u32::from(lhs.index()),
            u32::from(rhs.index()),
        ))?;
        writer.emit_word(enc::ushr_vec(
            1,
            shift,
            u32::from(vector.index()),
            u32::from(vector.index()),
        ))?;
        jit!(writer;
            umaxv V(vector.index()).b[0], V(vector.index()).b16;
            umov W(dst.index()), V(vector.index()).b[0];
            cmp W(dst.index()), #0;
            cset W(dst.index()), eq
        )?;
        writer.emit_word(enc::bic_vec(
            1,
            u32::from(vector.index()),
            u32::from(rhs.index()),
            u32::from(lhs.index()),
        ))?;
        writer.emit_word(enc::ushr_vec(
            1,
            shift,
            u32::from(vector.index()),
            u32::from(vector.index()),
        ))?;
        jit!(writer;
            umaxv V(vector.index()).b[0], V(vector.index()).b16;
            umov W(work.index()), V(vector.index()).b[0];
            cmp W(work.index()), #0;
            cset W(work.index()), eq;
            orr W(dst.index()), W(work.index()), W(dst.index()), lsl #6
        )?;
        self.finish(dst, spill)
    }

    pub(super) fn vector_sign_mask(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let element =
            ElementSize::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output(result)?;
        match element {
            ElementSize::I8 => return Err(CompileError::InvalidInstruction(self.inst)),
            ElementSize::I32 => {
                let work = self.scratch.take()?;
                jit!(self.writer();
                    umov X(dst.index()), V(input.index()).d[0];
                    bfi X(dst.index()), X(dst.index()), #31, #32;
                    lsr X(dst.index()), X(dst.index()), #62;
                    umov X(work.index()), V(input.index()).d[1];
                    bfi X(work.index()), X(work.index()), #31, #32;
                    lsr X(work.index()), X(work.index()), #62;
                    orr W(dst.index()), W(dst.index()), W(work.index()), lsl #2
                )?;
            }
            ElementSize::I64 => {
                let packed = self.vector_scratch.take()?;
                self.emitter.writer.emit_word(enc::uzp2_vec(
                    1,
                    2,
                    u32::from(packed.index()),
                    u32::from(input.index()),
                    u32::from(input.index()),
                ))?;
                jit!(self.writer();
                    umov X(dst.index()), V(packed.index()).d[0];
                    bfi X(dst.index()), X(dst.index()), #31, #32;
                    lsr X(dst.index()), X(dst.index()), #62
                )?;
            }
            ElementSize::I16 => {
                return Err(CompileError::InvalidInstruction(self.inst));
            }
        }
        self.finish(dst, spill)
    }

    pub(super) fn vector_constant<B: StateBindings>(
        &mut self,
        bindings: &B,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let kind = VectorConstantKind::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let offset = bindings
            .vector_constant(kind)
            .ok_or(CompileError::InvalidInstruction(self.inst))?
            .get();
        if offset % 16 != 0 || offset / 16 > 4_095 {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let base = self.emitter.config.state_base;
        let (dst, spill) = self.output_vector(result)?;
        let offset = i64::from(offset);
        jit!(self.writer(); ldr Q(dst.index()), [X(base.index()), #offset])?;
        self.finish_vector(dst, spill)
    }

    pub(super) fn vector_byte_mask(
        &mut self,
        result: ValueId,
        input: ValueId,
        weights: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let input = self.input_vector(input)?;
        let weights = self.input_vector(weights)?;
        let packed = self.vector_scratch.take()?;
        let (dst, spill) = self.output(result)?;
        jit!(self.writer();
            sshr V(packed.index()).b16, V(input.index()).b16, #7;
            and V(packed.index()).b16, V(packed.index()).b16, V(weights.index()).b16;
            addp V(packed.index()).b16, V(packed.index()).b16, V(packed.index()).b16;
            addp V(packed.index()).b8, V(packed.index()).b8, V(packed.index()).b8;
            addp V(packed.index()).b8, V(packed.index()).b8, V(packed.index()).b8;
            umov W(dst.index()), V(packed.index()).h[0]
        )?;
        self.finish(dst, spill)
    }

    pub(super) fn bitwise(
        &mut self,
        op: BitwiseOp,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        if self.value_type(result)? != Type::V128 {
            return self.binary(op.scalar(), result, lhs, rhs);
        }
        if !self.needed(result) {
            return Ok(());
        }
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let (dst, spill) = self.output_vector(result)?;
        self.emitter.writer.emit_word(op.encode(dst, lhs, rhs))?;
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn input_vector(
        &mut self,
        value: ValueId,
    ) -> Result<crate::VectorRegister, CompileError> {
        let value = self.emitter.storage(value);
        match self.input_location(value) {
            Some(Location::Vector(register)) => Ok(register),
            Some(Location::Spill(slot)) => {
                let register = self.vector_scratch.take()?;
                emit_spill_load(
                    &mut self.emitter.writer,
                    self.emitter.config.spill_offset,
                    register,
                    slot,
                )?;
                Ok(register)
            }
            Some(Location::Gpr(_)) => Err(CompileError::UnsupportedType(Type::V128)),
            None => Err(CompileError::InvalidValue(value)),
        }
    }

    pub(in crate::compile::lower) fn output_vector(
        &mut self,
        value: ValueId,
    ) -> Result<(crate::VectorRegister, Option<SpillSlot>), CompileError> {
        match self.result_location(value) {
            Some(Location::Vector(register)) => Ok((register, None)),
            Some(Location::Spill(slot)) => Ok((self.vector_scratch.take()?, Some(slot))),
            Some(Location::Gpr(_)) => Err(CompileError::UnsupportedType(Type::V128)),
            None => Err(CompileError::InvalidValue(value)),
        }
    }

    pub(in crate::compile::lower) fn finish_vector(
        &mut self,
        register: crate::VectorRegister,
        spill: Option<SpillSlot>,
    ) -> Result<(), CompileError> {
        if let Some(slot) = spill {
            emit_spill_store(
                &mut self.emitter.writer,
                self.emitter.config.spill_offset,
                register,
                slot,
            )?;
        }
        Ok(())
    }
}
