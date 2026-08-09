use aarch64_asm::{CodeWriter, enc};
use aarch64_ir::{ElementSize, Type, ValueId, VectorShiftKind, VectorShiftOp};

use crate::VectorRegister;

use super::super::integer::immediate;
use super::super::{CompileError, LowerCtx};

impl LowerCtx<'_, '_, '_> {
    pub(in crate::compile::lower) fn vector_uqshl(
        &mut self,
        result: ValueId,
        input: ValueId,
        count: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let element =
            ElementSize::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let count = immediate(self.emitter.superblock, count)
            .and_then(|count| u8::try_from(count).ok())
            .ok_or(CompileError::InvalidValue(count))?;
        let bits = element_bits(element);
        if count >= bits {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output_vector(result)?;
        self.emitter.writer.emit_word(enc::uqshl_vec(
            1,
            u32::from(bits + count),
            dst.index().into(),
            input.index().into(),
        ))?;
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_shift(
        &mut self,
        result: ValueId,
        input: ValueId,
        count: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let operation =
            VectorShiftOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;

        match self.value_type(count)? {
            Type::V128 => self.shift_by_vector(result, input, count, operation),
            ty if ty.is_integer() => self.shift_by_immediate(result, input, count, operation),
            ty => Err(CompileError::UnsupportedType(ty)),
        }
    }

    fn shift_by_immediate(
        &mut self,
        result: ValueId,
        input: VectorRegister,
        count: ValueId,
        operation: VectorShiftOp,
    ) -> Result<(), CompileError> {
        let count = immediate(self.emitter.superblock, count)
            .and_then(|count| u8::try_from(count).ok())
            .ok_or(CompileError::InvalidValue(count))?;
        let (dst, spill) = self.output_vector(result)?;
        emit_immediate(&mut self.emitter.writer, operation, dst, input, count)?;
        self.finish_vector(dst, spill)
    }

    fn shift_by_vector(
        &mut self,
        result: ValueId,
        input: VectorRegister,
        count: ValueId,
        operation: VectorShiftOp,
    ) -> Result<(), CompileError> {
        let count = self.input_vector(count)?;
        let (dst, spill) = self.output_vector(result)?;
        let shift = self.vector_scratch.take()?;
        emit_vector_count(
            &mut self.emitter.writer,
            operation,
            dst,
            input,
            count,
            shift,
        )?;
        self.finish_vector(dst, spill)
    }
}

fn emit_immediate(
    writer: &mut CodeWriter<'_>,
    operation: VectorShiftOp,
    dst: VectorRegister,
    input: VectorRegister,
    count: u8,
) -> Result<(), aarch64_asm::AssembleError> {
    let (dst, input) = (u32::from(dst.index()), u32::from(input.index()));
    if count == 0 {
        if dst != input {
            writer.emit_word(enc::orr_vec(1, dst, input, input))?;
        }
        return Ok(());
    }

    let bits = element_bits(operation.element());
    let count = match operation.kind() {
        VectorShiftKind::RightSigned => count.min(bits - 1),
        VectorShiftKind::Left | VectorShiftKind::Right if count >= bits => {
            writer.emit_word(enc::eor_vec(1, dst, dst, dst))?;
            return Ok(());
        }
        VectorShiftKind::Left | VectorShiftKind::Right => count,
    };
    let immediate = match operation.kind() {
        VectorShiftKind::Left => u32::from(bits + count),
        VectorShiftKind::Right | VectorShiftKind::RightSigned => u32::from(bits * 2 - count),
    };
    let word = match operation.kind() {
        VectorShiftKind::Left => enc::shl_vec(1, immediate, dst, input),
        VectorShiftKind::Right => enc::ushr_vec(1, immediate, dst, input),
        VectorShiftKind::RightSigned => enc::sshr_vec(1, immediate, dst, input),
    };
    writer.emit_word(word)
}

fn emit_vector_count(
    writer: &mut CodeWriter<'_>,
    operation: VectorShiftOp,
    dst: VectorRegister,
    input: VectorRegister,
    count: VectorRegister,
    shift: VectorRegister,
) -> Result<(), aarch64_asm::AssembleError> {
    let (dst, input, count, shift) = (
        u32::from(dst.index()),
        u32::from(input.index()),
        u32::from(count.index()),
        u32::from(shift.index()),
    );
    let size = u32::from(operation.element().log2_bytes());

    writer.emit_word(enc::uqshl_vec(1, 121, shift, count))?;
    writer.emit_word(enc::ushr_vec(1, 71, shift, shift))?;
    writer.emit_word(enc::dup_elem(1, 1 << size, shift, shift))?;
    if operation.kind() != VectorShiftKind::Left {
        writer.emit_word(enc::neg_vec(1, size, shift, shift))?;
    }
    writer.emit_word(match operation.kind() {
        VectorShiftKind::Left | VectorShiftKind::Right => enc::ushl_vec(1, size, dst, input, shift),
        VectorShiftKind::RightSigned => enc::sshl_vec(1, size, dst, input, shift),
    })
}

const fn element_bits(element: ElementSize) -> u8 {
    8 << element.log2_bytes()
}
