use aarch64_asm::{CodeWriter, jit};
use aarch64_ir::{ElementSize, ValueId, VectorExtendKind, VectorExtendOp};

use crate::VectorRegister;

use super::super::{CompileError, LowerCtx};

impl LowerCtx<'_, '_, '_> {
    pub(in crate::compile::lower) fn vector_extend(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let operation = VectorExtendOp::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output_vector(result)?;
        let mut source = input;
        let mut upper = operation.uses_upper_half();

        for element in operation.source().log2_bytes()..operation.target().log2_bytes() {
            emit_extend(
                &mut self.emitter.writer,
                operation.kind(),
                element,
                upper,
                dst,
                source,
            )?;
            source = dst;
            upper = false;
        }
        self.finish_vector(dst, spill)
    }
}

fn emit_extend(
    writer: &mut CodeWriter<'_>,
    kind: VectorExtendKind,
    element: u8,
    upper: bool,
    dst: VectorRegister,
    input: VectorRegister,
) -> Result<(), aarch64_asm::AssembleError> {
    match (kind, ElementSize::decode(u64::from(element)), upper) {
        (VectorExtendKind::Sign, Some(ElementSize::I8), false) => {
            jit!(writer; sxtl V(dst.index()).h8, V(input.index()).b8)
        }
        (VectorExtendKind::Sign, Some(ElementSize::I8), true) => {
            jit!(writer; sxtl2 V(dst.index()).h8, V(input.index()).b16)
        }
        (VectorExtendKind::Sign, Some(ElementSize::I16), false) => {
            jit!(writer; sxtl V(dst.index()).s4, V(input.index()).h4)
        }
        (VectorExtendKind::Sign, Some(ElementSize::I16), true) => {
            jit!(writer; sxtl2 V(dst.index()).s4, V(input.index()).h8)
        }
        (VectorExtendKind::Sign, Some(ElementSize::I32), false) => {
            jit!(writer; sxtl V(dst.index()).d2, V(input.index()).s2)
        }
        (VectorExtendKind::Sign, Some(ElementSize::I32), true) => {
            jit!(writer; sxtl2 V(dst.index()).d2, V(input.index()).s4)
        }
        (VectorExtendKind::Zero, Some(ElementSize::I8), false) => {
            jit!(writer; uxtl V(dst.index()).h8, V(input.index()).b8)
        }
        (VectorExtendKind::Zero, Some(ElementSize::I8), true) => {
            jit!(writer; uxtl2 V(dst.index()).h8, V(input.index()).b16)
        }
        (VectorExtendKind::Zero, Some(ElementSize::I16), false) => {
            jit!(writer; uxtl V(dst.index()).s4, V(input.index()).h4)
        }
        (VectorExtendKind::Zero, Some(ElementSize::I16), true) => {
            jit!(writer; uxtl2 V(dst.index()).s4, V(input.index()).h8)
        }
        (VectorExtendKind::Zero, Some(ElementSize::I32), false) => {
            jit!(writer; uxtl V(dst.index()).d2, V(input.index()).s2)
        }
        (VectorExtendKind::Zero, Some(ElementSize::I32), true) => {
            jit!(writer; uxtl2 V(dst.index()).d2, V(input.index()).s4)
        }
        (_, Some(ElementSize::I64) | None, _) => {
            unreachable!("vector extension source must be 8, 16, or 32 bits")
        }
    }
}
