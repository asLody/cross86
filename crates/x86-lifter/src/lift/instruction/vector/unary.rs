use aarch64_ir::{Type, VectorUnaryOp};

use crate::{LiftError, lift::context::LiftCtx};

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn vector_unary(
        &mut self,
        operation: VectorUnaryOp,
    ) -> Result<(), LiftError> {
        let operands = self.vector_unary_operands(0)?;
        self.map_vector_unary(operands, |ctx, input| {
            ctx.block
                .vector_unary(ctx.source, input, Type::V128, operation)
                .map_err(Into::into)
        })
    }
}
