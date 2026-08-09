use aarch64_asm::enc;
use aarch64_ir::{ValueId, VectorExtractOffset};

use super::super::{CompileError, LowerCtx};

impl LowerCtx<'_, '_, '_> {
    pub(in crate::compile::lower) fn vector_extract(
        &mut self,
        result: ValueId,
        lower: ValueId,
        upper: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let offset = VectorExtractOffset::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let lower = self.input_vector(lower)?;
        let upper = self.input_vector(upper)?;
        let (dst, spill) = self.output_vector(result)?;
        self.emitter.writer.emit_word(enc::ext_vec(
            1,
            dst.index().into(),
            lower.index().into(),
            upper.index().into(),
            offset.get().into(),
        ))?;
        self.finish_vector(dst, spill)
    }
}
