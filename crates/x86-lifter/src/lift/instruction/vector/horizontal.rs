use aarch64_ir::{Type, VectorHorizontalOp};

use crate::{LiftError, lift::context::LiftCtx};

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn vector_horizontal(
        &mut self,
        operation: VectorHorizontalOp,
    ) -> Result<(), LiftError> {
        let operands = self.vector_binary_operands()?;
        self.map_vector_binary(operands, |ctx, lhs, rhs| {
            ctx.block
                .vector_horizontal(ctx.source, lhs, rhs, Type::V128, operation)
                .map_err(Into::into)
        })
    }
}
