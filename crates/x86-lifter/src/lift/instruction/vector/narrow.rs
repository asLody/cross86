use aarch64_ir::{Type, VectorNarrowOp};

use crate::{LiftError, lift::context::LiftCtx};

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn vector_narrow(
        &mut self,
        operation: VectorNarrowOp,
    ) -> Result<(), LiftError> {
        let operands = self.vector_binary_operands()?;
        self.map_vector_binary(operands, |ctx, lhs, rhs| {
            ctx.block
                .vector_narrow(ctx.source, lhs, rhs, Type::V128, operation)
                .map_err(Into::into)
        })
    }
}
