use aarch64_asm::jit;
use aarch64_ir::ValueId;

use crate::compile::{CompileError, lower::LowerCtx};

impl LowerCtx<'_, '_, '_> {
    pub(in crate::compile::lower) fn vector_uabdl(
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
        let (dst, spill) = self.output_vector(result)?;
        jit!(self.writer();
            uabdl V(dst.index()).h8, V(lhs.index()).b8, V(rhs.index()).b8
        )?;
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_min_position(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output_vector(result)?;
        let matches = self.vector_scratch.take()?;
        let index = self.scratch.take()?;
        jit!(self.writer();
            eor V(dst.index()).b16, V(dst.index()).b16, V(dst.index()).b16;
            uminv V(dst.index()).h8, V(input.index()).h8;
            dup V(matches.index()).h8, V(dst.index()).h[0];
            cmeq V(matches.index()).h8, V(input.index()).h8, V(matches.index()).h8;
            xtn V(matches.index()).b8, V(matches.index()).h8;
            umov X(index.index()), V(matches.index()).d[0];
            rbit X(index.index()), X(index.index());
            clz X(index.index()), X(index.index());
            lsr X(index.index()), X(index.index()), #3;
            ins V(dst.index()).h[1], W(index.index())
        )?;
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_sum_absolute_differences(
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
        let (dst, spill) = self.output_vector(result)?;
        let upper = self.vector_scratch.take()?;
        jit!(self.writer();
            uabdl2 V(upper.index()).h8, V(lhs.index()).b16, V(rhs.index()).b16;
            uabdl V(dst.index()).h8, V(lhs.index()).b8, V(rhs.index()).b8;
            addv V(dst.index()).h[0], V(dst.index()).h8;
            addv V(upper.index()).h[0], V(upper.index()).h8;
            zip1 V(dst.index()).d2, V(dst.index()).d2, V(upper.index()).d2
        )?;
        self.finish_vector(dst, spill)
    }
}
