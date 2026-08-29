use aarch64_ir::{ElementSize, Type, VectorBinaryKind, VectorBinaryOp};
use iced_x86::{EncodingKind, OpKind};

use crate::{LiftError, lift::context::LiftCtx};

use super::VectorHalves;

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
        if operation.kind() == VectorBinaryKind::CmpEq {
            let candidate = match self.inst.encoding() {
                EncodingKind::Legacy => {
                    self.require_operands(2)?;
                    if self.inst.op_kind(1) != OpKind::Register {
                        None
                    } else {
                        let destination = self.vector_view(0)?;
                        let input = self.vector_view(1)?;
                        (destination == input).then_some((destination, input))
                    }
                }
                EncodingKind::VEX => {
                    self.require_operands(3)?;
                    if self.inst.op_kind(1) != OpKind::Register
                        || self.inst.op_kind(2) != OpKind::Register
                    {
                        None
                    } else {
                        let destination = self.vector_view(0)?;
                        let lhs = self.vector_view(1)?;
                        let rhs = self.vector_view(2)?;
                        (lhs == rhs && lhs.is_ymm() == destination.is_ymm())
                            .then_some((destination, lhs))
                    }
                }
                _ => None,
            };
            let Some((destination, input)) = candidate else {
                return self.vector_binary_general(operation);
            };
            let input = self.state.read_vector(self.block, input)?;
            let value =
                self.block
                    .vector_binary(self.source, input, input, Type::V128, operation)?;
            return self.write_vector_halves(
                destination,
                VectorHalves {
                    low: value,
                    high: destination.is_ymm().then_some(value),
                },
            );
        }
        self.vector_binary_general(operation)
    }

    fn vector_binary_general(&mut self, operation: VectorBinaryOp) -> Result<(), LiftError> {
        let operands = self.vector_binary_operands()?;
        self.map_vector_binary(operands, |ctx, lhs, rhs| {
            ctx.block
                .vector_binary(ctx.source, lhs, rhs, Type::V128, operation)
                .map_err(Into::into)
        })
    }
}
