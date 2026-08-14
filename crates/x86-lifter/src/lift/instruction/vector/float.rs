use aarch64_ir::{
    FpBinaryOp, FpCompareOp, FpDotOp, FpFmaOp, FpMaskCompareOp, FpPredicate, FpRoundMode,
    FpRoundOp, FpSize, FpToIntOp, Type, VectorFpFmaPairOperands, VectorHalf,
};
use iced_x86::{EncodingKind, OpKind};

use crate::{LiftError, lift::context::LiftCtx};

use super::{FmaOrder, VectorHalves};

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn vector_fp_add_sub(
        &mut self,
        size: FpSize,
    ) -> Result<(), LiftError> {
        let operands = self.vector_binary_operands()?;
        self.map_vector_binary(operands, |ctx, lhs, rhs| {
            ctx.block
                .vector_fp_add_sub(ctx.source, lhs, rhs, size)
                .map_err(Into::into)
        })
    }

    pub(in crate::lift::instruction) fn vector_fp_horizontal(
        &mut self,
        operation: FpBinaryOp,
    ) -> Result<(), LiftError> {
        let operands = self.vector_binary_operands()?;
        self.map_vector_binary(operands, |ctx, lhs, rhs| {
            ctx.block
                .vector_fp_horizontal(ctx.source, lhs, rhs, operation)
                .map_err(Into::into)
        })
    }

    pub(in crate::lift::instruction) fn vector_fp_dot(
        &mut self,
        size: FpSize,
    ) -> Result<(), LiftError> {
        let operation = FpDotOp::new(size, self.inst.immediate8());
        let operands = self.vector_binary_immediate()?;
        self.map_vector_binary(operands, |ctx, lhs, rhs| {
            ctx.block
                .vector_fp_dot(ctx.source, lhs, rhs, operation)
                .map_err(Into::into)
        })
    }

    pub(in crate::lift::instruction) fn vector_fp_binary(
        &mut self,
        operation: FpBinaryOp,
    ) -> Result<(), LiftError> {
        let operands = self.vector_binary_operands()?;
        self.map_vector_binary(operands, |ctx, lhs, rhs| {
            ctx.block
                .vector_fp_binary(ctx.source, lhs, rhs, Type::V128, operation)
                .map_err(Into::into)
        })
    }

    pub(in crate::lift::instruction) fn vector_fp_fma(
        &mut self,
        operation: FpFmaOp,
        order: FmaOrder,
    ) -> Result<(), LiftError> {
        if self.inst.encoding() != EncodingKind::VEX {
            return self.unsupported();
        }
        self.require_operands(3)?;
        let dst = self.vector_view(0)?;
        let wide = dst.is_ymm();
        let destination = self.read_vector_halves(0, wide)?;
        let source1 = self.read_vector_halves(1, wide)?;
        let source2 = self.read_vector_halves(2, wide)?;
        let (lhs, rhs, addend) = order.arrange(destination, source1, source2);

        match (lhs.high, rhs.high, addend.high) {
            (Some(upper_lhs), Some(upper_rhs), Some(upper_addend)) => {
                let [low, high] = self
                    .block
                    .vector_fp_fma_pair(
                        self.source,
                        VectorFpFmaPairOperands {
                            lower_lhs: lhs.low,
                            lower_rhs: rhs.low,
                            lower_addend: addend.low,
                            upper_lhs,
                            upper_rhs,
                            upper_addend,
                        },
                        operation,
                    )?
                    .into_array();
                self.write_vector_halves(
                    dst,
                    VectorHalves {
                        low,
                        high: Some(high),
                    },
                )
            }
            (None, None, None) => {
                let low = self.block.vector_fp_fma(
                    self.source,
                    lhs.low,
                    rhs.low,
                    addend.low,
                    operation,
                )?;
                self.write_vector_halves(dst, VectorHalves { low, high: None })
            }
            _ => self.unsupported(),
        }
    }

    pub(in crate::lift::instruction) fn scalar_fp_fma(
        &mut self,
        operation: FpFmaOp,
        order: FmaOrder,
    ) -> Result<(), LiftError> {
        if self.inst.encoding() != EncodingKind::VEX {
            return self.unsupported();
        }
        self.require_operands(3)?;
        let dst = self.vector_view(0)?;
        let destination = self.read_operand(0, Type::V128)?;
        let source1 = self.read_operand(1, Type::V128)?;
        let source2 = self.read_operand(2, Type::V128)?;
        let (lhs, rhs, addend) = order.arrange(destination, source1, source2);
        let value =
            self.block
                .scalar_fp_fma(self.source, destination, lhs, rhs, addend, operation)?;
        self.write_vector(dst, value)
    }

    pub(in crate::lift::instruction) fn vector_fp_sqrt(
        &mut self,
        size: FpSize,
    ) -> Result<(), LiftError> {
        let operands = self.vector_unary_operands(0)?;
        self.map_vector_unary(operands, |ctx, input| {
            ctx.block
                .vector_fp_sqrt(ctx.source, input, Type::V128, size)
                .map_err(Into::into)
        })
    }

    pub(in crate::lift::instruction) fn scalar_fp_sqrt(
        &mut self,
        size: FpSize,
    ) -> Result<(), LiftError> {
        let dst = self.vector_view(0)?;
        let (merge, input) = match self.inst.encoding() {
            EncodingKind::Legacy => {
                self.require_operands(2)?;
                (
                    self.state.read_vector(self.block, dst)?,
                    self.read_operand(1, Type::V128)?,
                )
            }
            EncodingKind::VEX => {
                self.require_operands(3)?;
                (
                    self.read_operand(1, Type::V128)?,
                    self.read_operand(2, Type::V128)?,
                )
            }
            _ => return self.unsupported(),
        };
        let value = self
            .block
            .scalar_fp_sqrt(self.source, merge, input, Type::V128, size)?;
        self.write_vector(dst, value)
    }

    pub(in crate::lift::instruction) fn vector_fp_estimate(
        &mut self,
        kind: aarch64_ir::FpEstimateKind,
    ) -> Result<(), LiftError> {
        let operands = self.vector_unary_operands(0)?;
        self.map_vector_unary(operands, |ctx, input| {
            ctx.block
                .vector_fp_estimate(ctx.source, input, kind)
                .map_err(Into::into)
        })
    }

    pub(in crate::lift::instruction) fn scalar_fp_estimate(
        &mut self,
        kind: aarch64_ir::FpEstimateKind,
    ) -> Result<(), LiftError> {
        let dst = self.vector_view(0)?;
        let (merge, input) = match self.inst.encoding() {
            EncodingKind::Legacy => {
                self.require_operands(2)?;
                (
                    self.state.read_vector(self.block, dst)?,
                    self.read_operand(1, Type::V128)?,
                )
            }
            EncodingKind::VEX => {
                self.require_operands(3)?;
                (
                    self.read_operand(1, Type::V128)?,
                    self.read_operand(2, Type::V128)?,
                )
            }
            _ => return self.unsupported(),
        };
        let value = self
            .block
            .scalar_fp_estimate(self.source, merge, input, kind)?;
        self.write_vector(dst, value)
    }

    pub(in crate::lift::instruction) fn vector_fp_round(
        &mut self,
        size: FpSize,
    ) -> Result<(), LiftError> {
        let operation = fp_round(size, self.inst.immediate8());
        let operands = self.vector_unary_operands(1)?;
        self.map_vector_unary(operands, |ctx, input| {
            ctx.block
                .vector_fp_round(ctx.source, input, operation)
                .map_err(Into::into)
        })
    }

    pub(in crate::lift::instruction) fn scalar_fp_round(
        &mut self,
        size: FpSize,
    ) -> Result<(), LiftError> {
        let dst = self.vector_view(0)?;
        let (merge, input) = match self.inst.encoding() {
            EncodingKind::Legacy => {
                self.require_operands(3)?;
                (
                    self.state.read_vector(self.block, dst)?,
                    self.read_operand(1, Type::V128)?,
                )
            }
            EncodingKind::VEX => {
                self.require_operands(4)?;
                (
                    self.read_operand(1, Type::V128)?,
                    self.read_operand(2, Type::V128)?,
                )
            }
            _ => return self.unsupported(),
        };
        let operation = fp_round(size, self.inst.immediate8());
        let value = self
            .block
            .scalar_fp_round(self.source, merge, input, operation)?;
        self.write_vector(dst, value)
    }

    pub(in crate::lift::instruction) fn vector_fp_to_signed(
        &mut self,
        operation: FpToIntOp,
    ) -> Result<(), LiftError> {
        let operands = self.vector_unary_operands(0)?;
        self.map_vector_unary(operands, |ctx, input| {
            ctx.block
                .vector_fp_to_signed(ctx.source, input, operation)
                .map_err(Into::into)
        })
    }

    pub(in crate::lift::instruction) fn vector_signed_to_fp(
        &mut self,
        target: FpSize,
    ) -> Result<(), LiftError> {
        let operands = self.vector_unary_operands(0)?;
        self.map_vector_unary(operands, |ctx, input| {
            ctx.block
                .vector_signed_to_fp(ctx.source, input, target)
                .map_err(Into::into)
        })
    }

    pub(in crate::lift::instruction) fn vector_fp_to_signed_pair(
        &mut self,
        operation: FpToIntOp,
    ) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let dst = self.vector_view(0)?;
        if dst.is_ymm() {
            return self.unsupported_operand(0);
        }
        let input = self.read_vector_halves(1, true)?;
        let high = input.high.ok_or(LiftError::UnsupportedOperand {
            ip: self.inst.ip(),
            operand: 1,
        })?;
        let value = self
            .block
            .vector_fp_to_signed_pair(self.source, input.low, high, operation)?;
        self.write_vector(dst, value)
    }

    pub(in crate::lift::instruction) fn vector_signed_to_fp_pair(
        &mut self,
        target: FpSize,
    ) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let dst = self.vector_view(0)?;
        if !dst.is_ymm() || target != FpSize::F64 {
            return self.unsupported_operand(0);
        }
        let input = self.read_operand(1, Type::V128)?;
        let [low, high] = self
            .block
            .vector_signed_to_fp_pair(self.source, input, target)?
            .into_array();
        self.write_vector_halves(
            dst,
            VectorHalves {
                low,
                high: Some(high),
            },
        )
    }

    pub(in crate::lift::instruction) fn vector_fp_convert(
        &mut self,
        target: FpSize,
    ) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let dst = self.vector_view(0)?;
        match target {
            FpSize::F64 => {
                let input = self.read_operand(1, Type::V128)?;
                let low = self
                    .block
                    .vector_fp_widen(self.source, input, VectorHalf::Lower)?;
                let high = if dst.is_ymm() {
                    Some(
                        self.block
                            .vector_fp_widen(self.source, input, VectorHalf::Upper)?,
                    )
                } else {
                    None
                };
                self.write_vector_halves(dst, VectorHalves { low, high })
            }
            FpSize::F32 => {
                if dst.is_ymm() {
                    return self.unsupported_operand(0);
                }
                let wide = match self.inst.op_kind(1) {
                    OpKind::Register => self.vector_view(1)?.is_ymm(),
                    OpKind::Memory => self.inst.memory_size().size() == 32,
                    _ => return self.unsupported_operand(1),
                };
                let input = self.read_vector_halves(1, wide)?;
                let value = match input.high {
                    Some(high) => self
                        .block
                        .vector_fp_narrow_pair(self.source, input.low, high)?,
                    None => self.block.vector_fp_narrow(self.source, input.low)?,
                };
                self.write_vector(dst, value)
            }
        }
    }

    pub(in crate::lift::instruction) fn vector_fp16_to_fp32(&mut self) -> Result<(), LiftError> {
        if self.inst.encoding() != EncodingKind::VEX {
            return self.unsupported();
        }
        self.require_operands(2)?;
        let dst = self.vector_view(0)?;
        let input = self.read_operand(1, Type::V128)?;
        let low = self
            .block
            .vector_fp16_to_fp32(self.source, input, VectorHalf::Lower)?;
        let high = dst
            .is_ymm()
            .then(|| {
                self.block
                    .vector_fp16_to_fp32(self.source, input, VectorHalf::Upper)
            })
            .transpose()?;
        self.write_vector_halves(dst, VectorHalves { low, high })
    }

    pub(in crate::lift::instruction) fn vector_fp32_to_fp16(&mut self) -> Result<(), LiftError> {
        if self.inst.encoding() != EncodingKind::VEX {
            return self.unsupported();
        }
        self.require_operands(3)?;
        let destination = self.destination(0)?;
        let source = self.vector_view(1)?;
        let input = self.read_vector_halves(1, source.is_ymm())?;
        let operation = fp_round(FpSize::F32, self.inst.immediate8());
        let value = match input.high {
            Some(upper) => {
                self.block
                    .vector_fp32_to_fp16_pair(self.source, input.low, upper, operation)?
            }
            None => self
                .block
                .vector_fp32_to_fp16(self.source, input.low, operation)?,
        };
        destination.write(self, value)
    }

    pub(in crate::lift::instruction) fn scalar_fp_convert(
        &mut self,
        target: FpSize,
    ) -> Result<(), LiftError> {
        let dst = self.vector_view(0)?;
        let (merge, input) = match self.inst.encoding() {
            EncodingKind::Legacy => {
                self.require_operands(2)?;
                (
                    self.state.read_vector(self.block, dst)?,
                    self.read_operand(1, Type::V128)?,
                )
            }
            EncodingKind::VEX => {
                self.require_operands(3)?;
                (
                    self.read_operand(1, Type::V128)?,
                    self.read_operand(2, Type::V128)?,
                )
            }
            _ => return self.unsupported(),
        };
        let value = self
            .block
            .scalar_fp_convert(self.source, merge, input, target)?;
        self.write_vector(dst, value)
    }

    pub(in crate::lift::instruction) fn scalar_signed_to_fp(
        &mut self,
        size: FpSize,
    ) -> Result<(), LiftError> {
        let dst = self.vector_view(0)?;
        let (merge, input_index) = match self.inst.encoding() {
            EncodingKind::Legacy => {
                self.require_operands(2)?;
                (self.state.read_vector(self.block, dst)?, 1)
            }
            EncodingKind::VEX => {
                self.require_operands(3)?;
                (self.read_operand(1, Type::V128)?, 2)
            }
            _ => return self.unsupported(),
        };
        let input_type = self.operand_type(input_index)?;
        if !matches!(input_type, Type::I32 | Type::I64) {
            return self.unsupported_operand(input_index);
        }
        let input = self.read_operand(input_index, input_type)?;
        let value = self
            .block
            .scalar_signed_to_fp(self.source, merge, input, size)?;
        self.write_vector(dst, value)
    }

    pub(in crate::lift::instruction) fn scalar_fp_to_signed(
        &mut self,
        operation: FpToIntOp,
    ) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination = self.register_view(0)?;
        let result_type = self.operand_type(0)?;
        if !matches!(result_type, Type::I32 | Type::I64) {
            return self.unsupported_operand(0);
        }
        let input = self.read_operand(1, Type::V128)?;
        let value = self
            .block
            .scalar_fp_to_signed(self.source, input, result_type, operation)?;
        self.state
            .write_gpr(self.block, self.source, destination, value)
    }

    pub(in crate::lift::instruction) fn scalar_fp_compare(
        &mut self,
        operation: FpCompareOp,
    ) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let lhs = self.read_operand(0, Type::V128)?;
        let rhs = self.read_operand(1, Type::V128)?;
        self.state
            .flags_mut()
            .fp_compare(self.block, self.source, lhs, rhs, operation)
    }

    pub(in crate::lift::instruction) fn scalar_fp_mask_compare(
        &mut self,
        size: FpSize,
    ) -> Result<(), LiftError> {
        let operands = self.vector_binary_immediate()?;
        if operands.dst.is_ymm() || operands.lhs.high.is_some() || operands.rhs.high.is_some() {
            return self.unsupported();
        }
        let predicate = self.mask_compare_predicate();
        let operation = FpMaskCompareOp::new(size, predicate);
        let value = self.block.scalar_fp_mask_compare(
            self.source,
            operands.lhs.low,
            operands.rhs.low,
            operation,
        )?;
        self.write_vector(operands.dst, value)
    }

    pub(in crate::lift::instruction) fn vector_fp_mask_compare(
        &mut self,
        size: FpSize,
    ) -> Result<(), LiftError> {
        let operands = self.vector_binary_immediate()?;
        let predicate = self.mask_compare_predicate();
        let operation = FpMaskCompareOp::new(size, predicate);
        self.map_vector_binary(operands, |ctx, lhs, rhs| {
            ctx.block
                .vector_fp_mask_compare(ctx.source, lhs, rhs, operation)
                .map_err(Into::into)
        })
    }

    fn mask_compare_predicate(&self) -> FpPredicate {
        let mask = match self.inst.encoding() {
            EncodingKind::Legacy => 7,
            EncodingKind::VEX => 31,
            _ => unreachable!("mask compares only admit legacy and VEX encodings"),
        };
        FpPredicate::decode(self.inst.immediate8() & mask)
            .unwrap_or_else(|| unreachable!("masked FP predicate must decode"))
    }
}

fn fp_round(size: FpSize, control: u8) -> FpRoundOp {
    let mode = if control & 4 != 0 {
        FpRoundMode::Current
    } else {
        match control & 3 {
            0 => FpRoundMode::NearestEven,
            1 => FpRoundMode::TowardNegative,
            2 => FpRoundMode::TowardPositive,
            3 => FpRoundMode::TowardZero,
            _ => unreachable!(),
        }
    };
    FpRoundOp::new(size, mode, control & 8 != 0)
}
