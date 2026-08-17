use aarch64_ir::{
    ElementSize, Type, ValueId, VectorBinaryKind, VectorBinaryOp, VectorShiftKind, VectorShiftOp,
    VectorUnaryKind, VectorUnaryOp,
};
use iced_x86::{EncodingKind, OpKind};

use crate::{LiftError, lift::context::LiftCtx};

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn vector_variable_shift(
        &mut self,
        operation: VectorShiftOp,
    ) -> Result<(), LiftError> {
        let element = operation.element();
        let bits: u8 = match element {
            ElementSize::I32 => 32,
            ElementSize::I64 => 64,
            _ => return self.unsupported(),
        };
        let normalize = self
            .block
            .immediate(self.source, Type::I8, u64::from(bits - 7))?;
        let operands = self.vector_binary_operands()?;
        self.map_vector_binary(operands, |ctx, input, count| {
            ctx.variable_shift_slice(input, count, normalize, operation)
        })
    }

    pub(in crate::lift::instruction) fn vector_shift(
        &mut self,
        operation: VectorShiftOp,
    ) -> Result<(), LiftError> {
        let dst = self.vector_view(0)?;
        let wide = dst.is_ymm();
        let (input, count_operand) = match self.inst.encoding() {
            EncodingKind::Legacy => {
                self.require_operands(2)?;
                (
                    super::VectorHalves {
                        low: self.state.read_vector(self.block, dst)?,
                        high: None,
                    },
                    1,
                )
            }
            EncodingKind::VEX => {
                self.require_operands(3)?;
                (self.read_vector_halves(1, wide)?, 2)
            }
            _ => return self.unsupported(),
        };
        let count = match self.inst.op_kind(count_operand) {
            OpKind::Immediate8 => {
                self.block
                    .immediate(self.source, Type::I8, u64::from(self.inst.immediate8()))?
            }
            OpKind::Register | OpKind::Memory => self.read_operand(count_operand, Type::V128)?,
            _ => return self.unsupported_operand(count_operand),
        };
        let (low, high) = if input.high.is_some()
            && self.block.value_type(count) == Some(Type::V128)
        {
            let (count, kind) = self.scalar_shift_count(count, operation)?;
            let operation = VectorBinaryOp::new(kind, operation.element());
            let low = self
                .block
                .vector_binary(self.source, input.low, count, Type::V128, operation)?;
            let high = input
                .high
                .map(|input| {
                    self.block
                        .vector_binary(self.source, input, count, Type::V128, operation)
                        .map_err(LiftError::from)
                })
                .transpose()?;
            (low, high)
        } else {
            let low = self
                .block
                .vector_shift(self.source, input.low, count, Type::V128, operation)?;
            let high = input
                .high
                .map(|input| {
                    self.block
                        .vector_shift(self.source, input, count, Type::V128, operation)
                        .map_err(LiftError::from)
                })
                .transpose()?;
            (low, high)
        };
        self.write_vector_halves(dst, super::VectorHalves { low, high })
    }

    fn scalar_shift_count(
        &mut self,
        count: ValueId,
        operation: VectorShiftOp,
    ) -> Result<(ValueId, VectorBinaryKind), LiftError> {
        let normalize = self.block.immediate(self.source, Type::I8, 57)?;
        let count = self
            .block
            .vector_uqshl(self.source, count, normalize, ElementSize::I64)?;
        let count = self.block.vector_shift(
            self.source,
            count,
            normalize,
            Type::V128,
            VectorShiftOp::new(VectorShiftKind::Right, ElementSize::I64),
        )?;
        let count = self.block.vector_broadcast_lane(
            self.source,
            count,
            operation.element(),
        )?;
        Ok(match operation.kind() {
            VectorShiftKind::Left => (count, VectorBinaryKind::Ushl),
            VectorShiftKind::Right | VectorShiftKind::RightSigned => {
                let count = self.block.vector_unary(
                    self.source,
                    count,
                    Type::V128,
                    VectorUnaryOp::new(VectorUnaryKind::Neg, operation.element()),
                )?;
                let kind = if operation.kind() == VectorShiftKind::RightSigned {
                    VectorBinaryKind::Sshl
                } else {
                    VectorBinaryKind::Ushl
                };
                (count, kind)
            }
        })
    }

    fn variable_shift_slice(
        &mut self,
        input: ValueId,
        count: ValueId,
        normalize: ValueId,
        operation: VectorShiftOp,
    ) -> Result<ValueId, LiftError> {
        let element = operation.element();
        let count = self
            .block
            .vector_uqshl(self.source, count, normalize, element)?;
        let count = self.block.vector_shift(
            self.source,
            count,
            normalize,
            Type::V128,
            VectorShiftOp::new(VectorShiftKind::Right, element),
        )?;
        let (count, kind) = match operation.kind() {
            VectorShiftKind::Left => (count, VectorBinaryKind::Ushl),
            VectorShiftKind::Right | VectorShiftKind::RightSigned => {
                let count = self.block.vector_unary(
                    self.source,
                    count,
                    Type::V128,
                    VectorUnaryOp::new(VectorUnaryKind::Neg, element),
                )?;
                let kind = if operation.kind() == VectorShiftKind::RightSigned {
                    VectorBinaryKind::Sshl
                } else {
                    VectorBinaryKind::Ushl
                };
                (count, kind)
            }
        };
        self.block
            .vector_binary(
                self.source,
                input,
                count,
                Type::V128,
                VectorBinaryOp::new(kind, element),
            )
            .map_err(Into::into)
    }
}
