use aarch64_asm::enc;
use aarch64_ir::{ValueId, VectorHorizontalKind, VectorHorizontalOp};

use super::super::{CompileError, LowerCtx};

impl LowerCtx<'_, '_, '_> {
    pub(in crate::compile::lower) fn vector_horizontal(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let operation = VectorHorizontalOp::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let (dst, spill) = self.output_vector(result)?;
        let size = u32::from(operation.element().log2_bytes());
        let (dst_index, lhs_index, rhs_index) = (
            u32::from(dst.index()),
            u32::from(lhs.index()),
            u32::from(rhs.index()),
        );

        if operation.kind() == VectorHorizontalKind::Add {
            self.emitter
                .writer
                .emit_word(enc::addp_vec(1, size, dst_index, lhs_index, rhs_index))?;
        } else {
            let even = self.vector_scratch.take()?;
            let even_index = u32::from(even.index());
            self.emitter
                .writer
                .emit_word(enc::uzp1_vec(1, size, even_index, lhs_index, rhs_index))?;
            self.emitter
                .writer
                .emit_word(enc::uzp2_vec(1, size, dst_index, lhs_index, rhs_index))?;
            let word = match operation.kind() {
                VectorHorizontalKind::SignedSaturatingAdd => {
                    enc::sqadd_vec(1, size, dst_index, even_index, dst_index)
                }
                VectorHorizontalKind::Sub => {
                    enc::sub_vec(1, size, dst_index, even_index, dst_index)
                }
                VectorHorizontalKind::SignedSaturatingSub => {
                    enc::sqsub_vec(1, size, dst_index, even_index, dst_index)
                }
                VectorHorizontalKind::Add => unreachable!(),
            };
            self.emitter.writer.emit_word(word)?;
        }
        self.finish_vector(dst, spill)
    }
}
