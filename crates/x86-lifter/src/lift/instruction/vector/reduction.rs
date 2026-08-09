use aarch64_ir::{
    ElementSize, Type, ValueId, VectorBinaryKind, VectorBinaryOp, VectorExtractOffset,
    VectorHorizontalKind, VectorHorizontalOp, VectorShuffleMask,
};

use crate::{LiftError, lift::context::LiftCtx};

use super::VectorHalves;

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn vector_windowed_sad(&mut self) -> Result<(), LiftError> {
        let control = self.inst.immediate8();
        let operands = self.vector_binary_immediate()?;
        let low = self.windowed_sad_slice(operands.lhs.low, operands.rhs.low, control & 7)?;
        let high = match (operands.lhs.high, operands.rhs.high) {
            (Some(lhs), Some(rhs)) => Some(self.windowed_sad_slice(lhs, rhs, control >> 3)?),
            (None, None) => None,
            _ => return self.unsupported(),
        };
        self.write_vector_halves(operands.dst, VectorHalves { low, high })
    }

    pub(in crate::lift::instruction) fn vector_min_position(&mut self) -> Result<(), LiftError> {
        let operands = self.vector_unary_operands(0)?;
        self.map_vector_unary(operands, |ctx, input| {
            ctx.block
                .vector_min_position(ctx.source, input)
                .map_err(Into::into)
        })
    }

    pub(in crate::lift::instruction) fn vector_sum_absolute_differences(
        &mut self,
    ) -> Result<(), LiftError> {
        let operands = self.vector_binary_operands()?;
        self.map_vector_binary(operands, |ctx, lhs, rhs| {
            ctx.block
                .vector_sum_absolute_differences(ctx.source, lhs, rhs)
                .map_err(Into::into)
        })
    }

    fn windowed_sad_slice(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        control: u8,
    ) -> Result<ValueId, LiftError> {
        let control = control & 7;
        let lane = control & 3;
        let mask = VectorShuffleMask::new(ElementSize::I32, &[lane; 4])
            .unwrap_or_else(|| unreachable!("dword broadcast mask is valid"));
        let rhs = self
            .block
            .vector_shuffle(self.source, rhs, Type::V128, mask)?;
        let offset = (control >> 2) * 4;
        let first = self.windowed_abs_diff(lhs, rhs, offset)?;
        let second = self.windowed_abs_diff(lhs, rhs, offset + 1)?;
        let third = self.windowed_abs_diff(lhs, rhs, offset + 2)?;
        let fourth = self.windowed_abs_diff(lhs, rhs, offset + 3)?;
        let add = VectorHorizontalOp::new(VectorHorizontalKind::Add, ElementSize::I16);
        let pairs_even =
            self.block
                .vector_horizontal(self.source, first, third, Type::V128, add)?;
        let pairs_odd =
            self.block
                .vector_horizontal(self.source, second, fourth, Type::V128, add)?;
        let even = self.block.vector_binary(
            self.source,
            pairs_even,
            pairs_odd,
            Type::V128,
            VectorBinaryOp::new(VectorBinaryKind::Transpose1, ElementSize::I32),
        )?;
        let odd = self.block.vector_binary(
            self.source,
            pairs_even,
            pairs_odd,
            Type::V128,
            VectorBinaryOp::new(VectorBinaryKind::Transpose2, ElementSize::I32),
        )?;
        self.block
            .vector_horizontal(self.source, even, odd, Type::V128, add)
            .map_err(Into::into)
    }

    fn windowed_abs_diff(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        offset: u8,
    ) -> Result<ValueId, LiftError> {
        let offset = VectorExtractOffset::new(offset)
            .unwrap_or_else(|| unreachable!("MPSADBW byte offset is in range"));
        let lhs = self
            .block
            .vector_extract(self.source, lhs, lhs, Type::V128, offset)?;
        self.block
            .vector_uabdl(self.source, lhs, rhs)
            .map_err(Into::into)
    }
}
