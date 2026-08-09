use aarch64_ir::{ElementSize, Type, VectorBinaryOp};

use crate::{LiftError, lift::context::LiftCtx};

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn vector_sign(
        &mut self,
        element: ElementSize,
    ) -> Result<(), LiftError> {
        let operands = self.vector_binary_operands()?;
        self.map_vector_binary(operands, |ctx, input, control| {
            ctx.block
                .vector_sign(ctx.source, input, control, element)
                .map_err(Into::into)
        })
    }

    pub(in crate::lift::instruction) fn vector_binary(
        &mut self,
        operation: VectorBinaryOp,
    ) -> Result<(), LiftError> {
        let operands = self.vector_binary_operands()?;
        self.map_vector_binary(operands, |ctx, lhs, rhs| {
            ctx.block
                .vector_binary(ctx.source, lhs, rhs, Type::V128, operation)
                .map_err(Into::into)
        })
    }
}
