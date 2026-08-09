use aarch64_ir::{
    ElementSize, Sha1RoundKind, Type, ValueId, VectorBinaryKind, VectorBinaryOp, VectorBlendMask,
    VectorConstantKind, VectorExtractOffset, VectorShuffleMask, VectorUnaryKind, VectorUnaryOp,
};
use iced_x86::Register;

use crate::{LiftError, lift::context::LiftCtx, vector::VectorView};

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn sha1_next(&mut self) -> Result<(), LiftError> {
        let (dst, dest, src) = self.sha_inputs(2)?;
        let lane = self.shuffle(dest, ElementSize::I32, &[3, 3, 3, 3])?;
        let rotated = self.block.sha1_hash(self.source, lane)?;
        let rotated = self.shuffle(rotated, ElementSize::I32, &[0, 0, 0, 0])?;
        let sum = self.binary_vector(VectorBinaryKind::Add, ElementSize::I32, src, rotated)?;
        let result = self.block.vector_blend(
            self.source,
            src,
            sum,
            Type::V128,
            VectorBlendMask::new(ElementSize::I32, 0b1000),
        )?;
        self.write_vector(dst, result)
    }

    pub(in crate::lift::instruction) fn sha1_message1(&mut self) -> Result<(), LiftError> {
        let (dst, dest, src) = self.sha_inputs(2)?;
        let shifted = self.extract(src, dest, 8)?;
        let result = self.block.xor(self.source, dest, shifted, Type::V128)?;
        self.write_vector(dst, result)
    }

    pub(in crate::lift::instruction) fn sha1_message2(&mut self) -> Result<(), LiftError> {
        let (dst, dest, src) = self.sha_inputs(2)?;
        let dest = self.reverse_dwords(dest)?;
        let src = self.reverse_dwords(src)?;
        let result = self.block.sha1_schedule_update1(self.source, dest, src)?;
        let result = self.reverse_dwords(result)?;
        self.write_vector(dst, result)
    }

    pub(in crate::lift::instruction) fn sha1_rounds4(&mut self) -> Result<(), LiftError> {
        let (dst, dest, src) = self.sha_inputs(3)?;
        let (kind, constant) = match self.inst.immediate8() & 3 {
            0 => (Sha1RoundKind::Choose, VectorConstantKind::Sha1Round0),
            1 => (Sha1RoundKind::Parity, VectorConstantKind::Sha1Round1),
            2 => (Sha1RoundKind::Majority, VectorConstantKind::Sha1Round2),
            3 => (Sha1RoundKind::Parity, VectorConstantKind::Sha1Round3),
            _ => unreachable!(),
        };
        let constant = self
            .state
            .vector_constant(self.block, self.source, constant)?;
        let abcd = self.reverse_dwords(dest)?;
        let wk = self.reverse_dwords(src)?;
        let wk = self.binary_vector(VectorBinaryKind::Add, ElementSize::I32, wk, constant)?;
        let e = self.zero_vector()?;
        let result = self.block.sha1_rounds(self.source, abcd, e, wk, kind)?;
        let result = self.reverse_dwords(result)?;
        self.write_vector(dst, result)
    }

    pub(in crate::lift::instruction) fn sha256_message1(&mut self) -> Result<(), LiftError> {
        let (dst, dest, src) = self.sha_inputs(2)?;
        let result = self.block.sha256_schedule_update0(self.source, dest, src)?;
        self.write_vector(dst, result)
    }

    pub(in crate::lift::instruction) fn sha256_message2(&mut self) -> Result<(), LiftError> {
        let (dst, dest, src) = self.sha_inputs(2)?;
        let lower = self.extract(dest, dest, 12)?;
        let last = self.shuffle(dest, ElementSize::I32, &[3, 3, 3, 3])?;
        let upper = self.binary_vector(VectorBinaryKind::Zip2, ElementSize::I64, last, src)?;
        let zero = self.zero_vector()?;
        let result = self
            .block
            .sha256_schedule_update1(self.source, zero, lower, upper)?;
        self.write_vector(dst, result)
    }

    pub(in crate::lift::instruction) fn sha256_rounds2(&mut self) -> Result<(), LiftError> {
        let (dst, dest, src) = self.sha_inputs(2)?;
        let xmm0 = VectorView::from_register(self.mode, Register::XMM0).ok_or(
            LiftError::UnsupportedInstruction {
                ip: self.inst.ip(),
                code: self.inst.code(),
            },
        )?;
        let key = self.state.read_vector(self.block, xmm0)?;
        let key = self.shuffle(key, ElementSize::I64, &[0, 0])?;
        let abcd = self.sha256_abcd(dest, src)?;
        let efgh = self.sha256_efgh(dest, src)?;
        let first = self.block.sha256_rounds1(self.source, abcd, efgh, key)?;
        let second = self.block.sha256_rounds2(self.source, efgh, abcd, key)?;
        let result = self.sha256_abcd(first, second)?;
        self.write_vector(dst, result)
    }

    fn sha_inputs(&mut self, count: u32) -> Result<(VectorView, ValueId, ValueId), LiftError> {
        self.require_operands(count)?;
        let dst = self.vector_view(0)?;
        let dest = self.state.read_vector(self.block, dst)?;
        let src = self.read_operand(1, Type::V128)?;
        Ok((dst, dest, src))
    }

    fn binary_vector(
        &mut self,
        kind: VectorBinaryKind,
        element: ElementSize,
        lhs: ValueId,
        rhs: ValueId,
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

    fn reverse_words(&mut self, input: ValueId) -> Result<ValueId, LiftError> {
        self.block
            .vector_unary(
                self.source,
                input,
                Type::V128,
                VectorUnaryOp::new(VectorUnaryKind::Reverse64, ElementSize::I32),
            )
            .map_err(Into::into)
    }

    fn reverse_dwords(&mut self, input: ValueId) -> Result<ValueId, LiftError> {
        let indices = self.state.vector_constant(
            self.block,
            self.source,
            VectorConstantKind::ReverseDwords,
        )?;
        self.block
            .vector_table_lookup(self.source, input, indices, Type::V128)
            .map_err(Into::into)
    }

    fn shuffle(
        &mut self,
        input: ValueId,
        element: ElementSize,
        lanes: &[u8],
    ) -> Result<ValueId, LiftError> {
        let Some(mask) = VectorShuffleMask::new(element, lanes) else {
            return self.unsupported();
        };
        self.block
            .vector_shuffle(self.source, input, Type::V128, mask)
            .map_err(Into::into)
    }

    fn extract(
        &mut self,
        lower: ValueId,
        upper: ValueId,
        offset: u8,
    ) -> Result<ValueId, LiftError> {
        let Some(offset) = VectorExtractOffset::new(offset) else {
            return self.unsupported();
        };
        self.block
            .vector_extract(self.source, lower, upper, Type::V128, offset)
            .map_err(Into::into)
    }

    fn sha256_abcd(&mut self, first: ValueId, second: ValueId) -> Result<ValueId, LiftError> {
        let value = self.binary_vector(VectorBinaryKind::Zip2, ElementSize::I64, second, first)?;
        self.reverse_words(value)
    }

    fn sha256_efgh(&mut self, first: ValueId, second: ValueId) -> Result<ValueId, LiftError> {
        let value = self.binary_vector(VectorBinaryKind::Zip1, ElementSize::I64, second, first)?;
        self.reverse_words(value)
    }
}
