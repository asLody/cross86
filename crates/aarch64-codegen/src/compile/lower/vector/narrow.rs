use aarch64_asm::{CodeWriter, jit};
use aarch64_ir::{ElementSize, ValueId, VectorNarrowKind, VectorNarrowOp};

use crate::VectorRegister;

use super::super::{CompileError, LowerCtx};
use super::emit_move;

impl LowerCtx<'_, '_, '_> {
    pub(in crate::compile::lower) fn vector_narrow(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let operation = VectorNarrowOp::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let (dst, spill) = self.output_vector(result)?;

        if lhs == rhs {
            emit_low(&mut self.emitter.writer, operation, dst, lhs)?;
            jit!(&mut self.emitter.writer; dup V(dst.index()).d2, V(dst.index()).d[0])?;
        } else {
            let rhs = self.preserve_narrow_rhs(dst, rhs)?;
            emit_low(&mut self.emitter.writer, operation, dst, lhs)?;
            emit_high(&mut self.emitter.writer, operation, dst, rhs)?;
        }
        self.finish_vector(dst, spill)
    }

    fn preserve_narrow_rhs(
        &mut self,
        dst: VectorRegister,
        rhs: VectorRegister,
    ) -> Result<VectorRegister, CompileError> {
        if dst != rhs {
            return Ok(rhs);
        }
        let saved = self.vector_scratch.take()?;
        emit_move(&mut self.emitter.writer, saved, rhs)?;
        Ok(saved)
    }
}

fn emit_low(
    writer: &mut CodeWriter<'_>,
    operation: VectorNarrowOp,
    dst: VectorRegister,
    input: VectorRegister,
) -> Result<(), aarch64_asm::AssembleError> {
    emit_narrow(writer, operation, false, dst, input)
}

fn emit_high(
    writer: &mut CodeWriter<'_>,
    operation: VectorNarrowOp,
    dst: VectorRegister,
    input: VectorRegister,
) -> Result<(), aarch64_asm::AssembleError> {
    emit_narrow(writer, operation, true, dst, input)
}

fn emit_narrow(
    writer: &mut CodeWriter<'_>,
    operation: VectorNarrowOp,
    high: bool,
    dst: VectorRegister,
    input: VectorRegister,
) -> Result<(), aarch64_asm::AssembleError> {
    match (operation.kind(), operation.element(), high) {
        (VectorNarrowKind::Signed, ElementSize::I16, false) => {
            jit!(writer; sqxtn V(dst.index()).b8, V(input.index()).h8)
        }
        (VectorNarrowKind::Signed, ElementSize::I16, true) => {
            jit!(writer; sqxtn2 V(dst.index()).b16, V(input.index()).h8)
        }
        (VectorNarrowKind::Signed, ElementSize::I32, false) => {
            jit!(writer; sqxtn V(dst.index()).h4, V(input.index()).s4)
        }
        (VectorNarrowKind::Signed, ElementSize::I32, true) => {
            jit!(writer; sqxtn2 V(dst.index()).h8, V(input.index()).s4)
        }
        (VectorNarrowKind::Signed, ElementSize::I64, false) => {
            jit!(writer; sqxtn V(dst.index()).s2, V(input.index()).d2)
        }
        (VectorNarrowKind::Signed, ElementSize::I64, true) => {
            jit!(writer; sqxtn2 V(dst.index()).s4, V(input.index()).d2)
        }
        (VectorNarrowKind::SignedToUnsigned, ElementSize::I16, false) => {
            jit!(writer; sqxtun V(dst.index()).b8, V(input.index()).h8)
        }
        (VectorNarrowKind::SignedToUnsigned, ElementSize::I16, true) => {
            jit!(writer; sqxtun2 V(dst.index()).b16, V(input.index()).h8)
        }
        (VectorNarrowKind::SignedToUnsigned, ElementSize::I32, false) => {
            jit!(writer; sqxtun V(dst.index()).h4, V(input.index()).s4)
        }
        (VectorNarrowKind::SignedToUnsigned, ElementSize::I32, true) => {
            jit!(writer; sqxtun2 V(dst.index()).h8, V(input.index()).s4)
        }
        (VectorNarrowKind::SignedToUnsigned, ElementSize::I64, false) => {
            jit!(writer; sqxtun V(dst.index()).s2, V(input.index()).d2)
        }
        (VectorNarrowKind::SignedToUnsigned, ElementSize::I64, true) => {
            jit!(writer; sqxtun2 V(dst.index()).s4, V(input.index()).d2)
        }
        (_, ElementSize::I8, _) => {
            unreachable!("vector narrowing source must be 16, 32, or 64 bits")
        }
    }
}
