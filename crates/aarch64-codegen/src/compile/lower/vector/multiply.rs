use aarch64_asm::{enc, jit};
use aarch64_ir::{ElementSize, ValueId, VectorWideningMultiplyKind, VectorWideningMultiplyOp};

use super::{CompileError, LowerCtx};

impl LowerCtx<'_, '_, '_> {
    pub(in crate::compile::lower) fn vector_pairwise_madd(
        &mut self,
        result: ValueId,
        unsigned: ValueId,
        signed_lower: ValueId,
        signed_upper: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let unsigned = self.input_vector(unsigned)?;
        let signed_lower = self.input_vector(signed_lower)?;
        let signed_upper = self.input_vector(signed_upper)?;
        let (dst, spill) = self.output_vector(result)?;
        let value = if dst == unsigned || dst == signed_lower || dst == signed_upper {
            self.vector_scratch.take()?
        } else {
            dst
        };
        let lower = self.vector_scratch.take()?;
        let work = self.vector_scratch.take()?;
        let (lower_index, value_index, unsigned_index) = (
            u32::from(lower.index()),
            u32::from(value.index()),
            u32::from(unsigned.index()),
        );

        let writer = self.writer();
        writer.emit_word(enc::uxtl_vec(0, 8, lower_index, unsigned_index))?;
        jit!(writer;
            mul V(lower.index()).h8, V(lower.index()).h8, V(signed_lower.index()).h8;
        )?;
        writer.emit_word(enc::uxtl_vec(1, 8, value_index, unsigned_index))?;
        jit!(writer;
            mul V(value.index()).h8, V(value.index()).h8, V(signed_upper.index()).h8;
            uzp1 V(work.index()).h8, V(lower.index()).h8, V(value.index()).h8;
            uzp2 V(value.index()).h8, V(lower.index()).h8, V(value.index()).h8;
            sqadd V(value.index()).h8, V(work.index()).h8, V(value.index()).h8
        )?;
        if value != dst {
            super::emit_move(self.writer(), dst, value)?;
        }
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_sign(
        &mut self,
        result: ValueId,
        input: ValueId,
        control: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let element =
            ElementSize::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        let control = self.input_vector(control)?;
        let (dst, spill) = self.output_vector(result)?;
        let multiplier = self.vector_scratch.take()?;
        match element {
            ElementSize::I8 => jit!(self.writer();
                sqshl V(multiplier.index()).b16, V(control.index()).b16, #7;
                srshr V(multiplier.index()).b16, V(multiplier.index()).b16, #7;
                mul V(dst.index()).b16, V(input.index()).b16, V(multiplier.index()).b16
            )?,
            ElementSize::I16 => jit!(self.writer();
                sqshl V(multiplier.index()).h8, V(control.index()).h8, #15;
                srshr V(multiplier.index()).h8, V(multiplier.index()).h8, #15;
                mul V(dst.index()).h8, V(input.index()).h8, V(multiplier.index()).h8
            )?,
            ElementSize::I32 => jit!(self.writer();
                sqshl V(multiplier.index()).s4, V(control.index()).s4, #31;
                srshr V(multiplier.index()).s4, V(multiplier.index()).s4, #31;
                mul V(dst.index()).s4, V(input.index()).s4, V(multiplier.index()).s4
            )?,
            ElementSize::I64 => return Err(CompileError::InvalidInstruction(self.inst)),
        }
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_rounded_multiply_high(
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
        let lower = if dst == lhs || dst == rhs {
            self.vector_scratch.take()?
        } else {
            dst
        };
        let upper = self.vector_scratch.take()?;
        jit!(self.writer();
            smull V(lower.index()).s4, V(lhs.index()).h4, V(rhs.index()).h4;
            smull2 V(upper.index()).s4, V(lhs.index()).h8, V(rhs.index()).h8;
            srshr V(lower.index()).s4, V(lower.index()).s4, #15;
            srshr V(upper.index()).s4, V(upper.index()).s4, #15;
            xtn V(dst.index()).h4, V(lower.index()).s4;
            xtn2 V(dst.index()).h8, V(upper.index()).s4
        )?;
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_widening_multiply(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let operation = VectorWideningMultiplyOp::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let (dst, spill) = self.output_vector(result)?;
        let (rd, rn, rm) = (dst.index(), lhs.index(), rhs.index());
        match (operation.kind(), operation.element()) {
            (VectorWideningMultiplyKind::SignedLower, aarch64_ir::ElementSize::I8) => {
                jit!(self.writer(); smull V(rd).h8, V(rn).b8, V(rm).b8)?;
            }
            (VectorWideningMultiplyKind::SignedUpper, aarch64_ir::ElementSize::I8) => {
                jit!(self.writer(); smull2 V(rd).h8, V(rn).b16, V(rm).b16)?;
            }
            (VectorWideningMultiplyKind::UnsignedLower, aarch64_ir::ElementSize::I8) => {
                jit!(self.writer(); umull V(rd).h8, V(rn).b8, V(rm).b8)?;
            }
            (VectorWideningMultiplyKind::UnsignedUpper, aarch64_ir::ElementSize::I8) => {
                jit!(self.writer(); umull2 V(rd).h8, V(rn).b16, V(rm).b16)?;
            }
            (VectorWideningMultiplyKind::SignedLower, aarch64_ir::ElementSize::I16) => {
                jit!(self.writer(); smull V(rd).s4, V(rn).h4, V(rm).h4)?;
            }
            (VectorWideningMultiplyKind::SignedUpper, aarch64_ir::ElementSize::I16) => {
                jit!(self.writer(); smull2 V(rd).s4, V(rn).h8, V(rm).h8)?;
            }
            (VectorWideningMultiplyKind::UnsignedLower, aarch64_ir::ElementSize::I16) => {
                jit!(self.writer(); umull V(rd).s4, V(rn).h4, V(rm).h4)?;
            }
            (VectorWideningMultiplyKind::UnsignedUpper, aarch64_ir::ElementSize::I16) => {
                jit!(self.writer(); umull2 V(rd).s4, V(rn).h8, V(rm).h8)?;
            }
            (VectorWideningMultiplyKind::SignedLower, aarch64_ir::ElementSize::I32) => {
                jit!(self.writer(); smull V(rd).d2, V(rn).s2, V(rm).s2)?;
            }
            (VectorWideningMultiplyKind::SignedUpper, aarch64_ir::ElementSize::I32) => {
                jit!(self.writer(); smull2 V(rd).d2, V(rn).s4, V(rm).s4)?;
            }
            (VectorWideningMultiplyKind::UnsignedLower, aarch64_ir::ElementSize::I32) => {
                jit!(self.writer(); umull V(rd).d2, V(rn).s2, V(rm).s2)?;
            }
            (VectorWideningMultiplyKind::UnsignedUpper, aarch64_ir::ElementSize::I32) => {
                jit!(self.writer(); umull2 V(rd).d2, V(rn).s4, V(rm).s4)?;
            }
            (VectorWideningMultiplyKind::PolynomialLower, aarch64_ir::ElementSize::I64) => {
                jit!(self.writer(); pmull Q(rd), D(rn), D(rm))?;
            }
            (VectorWideningMultiplyKind::PolynomialUpper, aarch64_ir::ElementSize::I64) => {
                jit!(self.writer(); pmull2 Q(rd), Q(rn), Q(rm))?;
            }
            _ => return Err(CompileError::InvalidInstruction(self.inst)),
        }
        self.finish_vector(dst, spill)
    }
}
