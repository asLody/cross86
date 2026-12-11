use aarch64_ir::{ElementSize, FlagMask, Type, ValueId};

use crate::{LiftError, VectorLogicSem, VectorTestSem, lift::context::LiftCtx};

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn vector_logic(
        &mut self,
        op: VectorLogicSem,
    ) -> Result<(), LiftError> {
        let operands = self.vector_binary_operands()?;
        self.map_vector_binary(operands, |ctx, lhs, rhs| {
            Ok(match op {
                VectorLogicSem::And => ctx.block.and(ctx.source, lhs, rhs, Type::V128)?,
                VectorLogicSem::AndNot => ctx.block.and_not(ctx.source, rhs, lhs, Type::V128)?,
                VectorLogicSem::Or => ctx.block.or(ctx.source, lhs, rhs, Type::V128)?,
                VectorLogicSem::Xor => ctx.block.xor(ctx.source, lhs, rhs, Type::V128)?,
            })
        })
    }

    pub(in crate::lift::instruction) fn vector_test(
        &mut self,
        operation: VectorTestSem,
    ) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination = self.vector_view(0)?;
        let wide = destination.is_ymm();
        let lhs = self.read_vector_halves(0, wide)?;
        let rhs = self.read_vector_halves(1, wide)?;
        let low = self.test_half(operation, lhs.low, rhs.low)?;
        let word = match (lhs.high, rhs.high) {
            (Some(lhs), Some(rhs)) => {
                let high = self.test_half(operation, lhs, rhs)?;
                self.block.and(self.source, low, high, Type::I32)?
            }
            (None, None) => low,
            _ => return self.unsupported(),
        };
        let condition = self.true_condition()?;
        self.write_rflags(word, condition, FlagMask::ARITHMETIC)
    }

    fn test_half(
        &mut self,
        operation: VectorTestSem,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, LiftError> {
        match operation {
            VectorTestSem::AllBits => self
                .block
                .vector_test(self.source, lhs, rhs)
                .map_err(Into::into),
            VectorTestSem::Sign32 => self
                .block
                .vector_sign_test(self.source, lhs, rhs, ElementSize::I32)
                .map_err(Into::into),
            VectorTestSem::Sign64 => self
                .block
                .vector_sign_test(self.source, lhs, rhs, ElementSize::I64)
                .map_err(Into::into),
        }
    }
}
