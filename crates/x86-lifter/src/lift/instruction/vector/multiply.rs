use aarch64_ir::{
    ElementSize, Type, ValueId, VectorBinaryKind, VectorBinaryOp, VectorExtendKind, VectorExtendOp,
    VectorHorizontalKind, VectorHorizontalOp, VectorWideningMultiplyKind, VectorWideningMultiplyOp,
};

use crate::{LiftError, VectorMultiplySem, lift::context::LiftCtx};

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn polynomial_multiply(&mut self) -> Result<(), LiftError> {
        let selector = self.inst.immediate8() & 0x11;
        let operands = self.vector_binary_immediate()?;
        self.map_vector_binary(operands, |ctx, lhs, rhs| {
            ctx.polynomial_product(lhs, rhs, selector)
        })
    }

    pub(in crate::lift::instruction) fn vector_multiply(
        &mut self,
        operation: VectorMultiplySem,
    ) -> Result<(), LiftError> {
        let operands = self.vector_binary_operands()?;
        self.map_vector_binary(operands, |ctx, lhs, rhs| {
            ctx.vector_multiply_values(operation, lhs, rhs)
        })
    }

    pub(in crate::lift::instruction) fn vector_multiply_values(
        &mut self,
        operation: VectorMultiplySem,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, LiftError> {
        match operation {
            VectorMultiplySem::HighSigned => self.multiply_high(
                lhs,
                rhs,
                VectorWideningMultiplyKind::SignedLower,
                VectorWideningMultiplyKind::SignedUpper,
            ),
            VectorMultiplySem::HighUnsigned => self.multiply_high(
                lhs,
                rhs,
                VectorWideningMultiplyKind::UnsignedLower,
                VectorWideningMultiplyKind::UnsignedUpper,
            ),
            VectorMultiplySem::RoundedHighSigned => self
                .block
                .vector_rounded_multiply_high(self.source, lhs, rhs)
                .map_err(Into::into),
            VectorMultiplySem::PairwiseAddSigned => self.multiply_add_pairs(lhs, rhs),
            VectorMultiplySem::PairwiseAddUnsignedSignedSaturating => {
                self.multiply_add_bytes(lhs, rhs)
            }
            VectorMultiplySem::WidenEvenSigned => {
                self.multiply_even(lhs, rhs, VectorWideningMultiplyKind::SignedLower)
            }
            VectorMultiplySem::WidenEvenUnsigned => {
                self.multiply_even(lhs, rhs, VectorWideningMultiplyKind::UnsignedLower)
            }
        }
    }

    fn multiply_high(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        lower: VectorWideningMultiplyKind,
        upper: VectorWideningMultiplyKind,
    ) -> Result<ValueId, LiftError> {
        let (lower, upper) = self.widening_products(lhs, rhs, lower, upper, ElementSize::I16)?;
        self.vector_op(lower, upper, VectorBinaryKind::Unzip2, ElementSize::I16)
    }

    fn polynomial_product(
        &mut self,
        mut lhs: ValueId,
        mut rhs: ValueId,
        selector: u8,
    ) -> Result<ValueId, LiftError> {
        let kind = if selector == 0x11 {
            VectorWideningMultiplyKind::PolynomialUpper
        } else {
            if selector & 1 != 0 {
                lhs = self.duplicate_high_qword(lhs)?;
            }
            if selector & 0x10 != 0 {
                rhs = self.duplicate_high_qword(rhs)?;
            }
            VectorWideningMultiplyKind::PolynomialLower
        };
        self.widening_multiply(lhs, rhs, kind, ElementSize::I64)
    }

    fn duplicate_high_qword(&mut self, value: ValueId) -> Result<ValueId, LiftError> {
        let mask = aarch64_ir::VectorShuffleMask::new(ElementSize::I64, &[1, 1])
            .unwrap_or_else(|| unreachable!("high qword duplication is representable"));
        self.block
            .vector_shuffle(self.source, value, Type::V128, mask)
            .map_err(Into::into)
    }

    fn multiply_add_pairs(&mut self, lhs: ValueId, rhs: ValueId) -> Result<ValueId, LiftError> {
        let (lower, upper) = self.widening_products(
            lhs,
            rhs,
            VectorWideningMultiplyKind::SignedLower,
            VectorWideningMultiplyKind::SignedUpper,
            ElementSize::I16,
        )?;
        self.block
            .vector_horizontal(
                self.source,
                lower,
                upper,
                Type::V128,
                VectorHorizontalOp::new(VectorHorizontalKind::Add, ElementSize::I32),
            )
            .map_err(Into::into)
    }

    fn multiply_add_bytes(&mut self, lhs: ValueId, rhs: ValueId) -> Result<ValueId, LiftError> {
        let signed_lower = self.extend_signed_bytes(rhs, false)?;
        let signed_upper = self.extend_signed_bytes(rhs, true)?;
        self.block
            .vector_pairwise_madd(self.source, lhs, signed_lower, signed_upper)
            .map_err(Into::into)
    }

    fn extend_signed_bytes(&mut self, value: ValueId, upper: bool) -> Result<ValueId, LiftError> {
        let operation =
            VectorExtendOp::new(VectorExtendKind::Sign, ElementSize::I8, ElementSize::I16);
        let operation = if upper {
            operation.upper_half()
        } else {
            operation
        };
        self.block
            .vector_extend(self.source, value, Type::V128, operation)
            .map_err(Into::into)
    }

    fn multiply_even(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        kind: VectorWideningMultiplyKind,
    ) -> Result<ValueId, LiftError> {
        let lhs = self.vector_op(lhs, lhs, VectorBinaryKind::Unzip1, ElementSize::I32)?;
        let rhs = self.vector_op(rhs, rhs, VectorBinaryKind::Unzip1, ElementSize::I32)?;
        self.widening_multiply(lhs, rhs, kind, ElementSize::I32)
    }

    fn widening_products(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        lower: VectorWideningMultiplyKind,
        upper: VectorWideningMultiplyKind,
        element: ElementSize,
    ) -> Result<(ValueId, ValueId), LiftError> {
        Ok((
            self.widening_multiply(lhs, rhs, lower, element)?,
            self.widening_multiply(lhs, rhs, upper, element)?,
        ))
    }

    fn widening_multiply(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        kind: VectorWideningMultiplyKind,
        element: ElementSize,
    ) -> Result<ValueId, LiftError> {
        self.block
            .vector_widening_multiply(
                self.source,
                lhs,
                rhs,
                Type::V128,
                VectorWideningMultiplyOp::new(kind, element),
            )
            .map_err(Into::into)
    }

    fn vector_op(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        kind: VectorBinaryKind,
        element: ElementSize,
    ) -> Result<ValueId, LiftError> {
        self.block
            .vector_binary(
                self.source,
                lhs,
                rhs,
                Type::V128,
                VectorBinaryOp::new(kind, element),
            )
            .map_err(Into::into)
    }
}
