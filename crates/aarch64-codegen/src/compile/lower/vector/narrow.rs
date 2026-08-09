use aarch64_asm::enc;
use aarch64_ir::{ValueId, VectorNarrowKind, VectorNarrowOp};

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
            self.emitter.writer.emit_word(enc::dup_elem(
                1,
                8,
                u32::from(dst.index()),
                u32::from(dst.index()),
            ))?;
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
    writer: &mut aarch64_asm::CodeWriter<'_>,
    operation: VectorNarrowOp,
    dst: VectorRegister,
    input: VectorRegister,
) -> Result<(), aarch64_asm::AssembleError> {
    writer.emit_word(encode(operation, false, dst, input))
}

fn emit_high(
    writer: &mut aarch64_asm::CodeWriter<'_>,
    operation: VectorNarrowOp,
    dst: VectorRegister,
    input: VectorRegister,
) -> Result<(), aarch64_asm::AssembleError> {
    writer.emit_word(encode(operation, true, dst, input))
}

fn encode(
    operation: VectorNarrowOp,
    high: bool,
    dst: VectorRegister,
    input: VectorRegister,
) -> u32 {
    let q = u32::from(high);
    let size = u32::from(operation.element().log2_bytes() - 1);
    let (dst, input) = (u32::from(dst.index()), u32::from(input.index()));
    match operation.kind() {
        VectorNarrowKind::Signed => enc::sqxtn_vec(q, size, dst, input),
        VectorNarrowKind::SignedToUnsigned => enc::sqxtun_vec(q, size, dst, input),
    }
}
