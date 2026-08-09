use aarch64_asm::enc;
use aarch64_ir::{ValueId, VectorExtendKind, VectorExtendOp};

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
            self.emitter
                .writer
                .emit_word(encode(operation.kind(), element, upper, dst, source))?;
            source = dst;
            upper = false;
        }
        self.finish_vector(dst, spill)
    }
}

fn encode(
    kind: VectorExtendKind,
    element: u8,
    upper: bool,
    dst: VectorRegister,
    input: VectorRegister,
) -> u32 {
    let lane = 8_u32 << element;
    let upper = u32::from(upper);
    let (dst, input) = (u32::from(dst.index()), u32::from(input.index()));
    match kind {
        VectorExtendKind::Sign => enc::sxtl_vec(upper, lane, dst, input),
        VectorExtendKind::Zero => enc::uxtl_vec(upper, lane, dst, input),
    }
}
