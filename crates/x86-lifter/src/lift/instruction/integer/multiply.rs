use aarch64_ir::Type;
use iced_x86::Register;

use crate::{LiftError, WideMultiplySem, lift::context::LiftCtx};

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn wide_multiply(
        &mut self,
        operation: WideMultiplySem,
    ) -> Result<(), LiftError> {
        self.require_operands(1)?;
        let ty = self.operand_type(0)?;
        let (input, low_output, high_output) = match ty {
            Type::I8 => (Register::AL, Register::AX, None),
            Type::I16 => (Register::AX, Register::AX, Some(Register::DX)),
            Type::I32 => (Register::EAX, Register::EAX, Some(Register::EDX)),
            Type::I64 => (Register::RAX, Register::RAX, Some(Register::RDX)),
            _ => return self.unsupported(),
        };
        let input = self.gpr(input)?;
        let lhs = self.state.read_gpr(self.block, self.source, input)?;
        let rhs = self.read_operand(0, ty)?;
        let [low, high] = if matches!(ty, Type::I32 | Type::I64) {
            match operation {
                WideMultiplySem::Signed => self
                    .block
                    .signed_mul_wide(self.source, lhs, rhs, [ty, ty])?
                    .into_array(),
                WideMultiplySem::Unsigned => self
                    .block
                    .unsigned_mul_wide(self.source, lhs, rhs, [ty, ty])?
                    .into_array(),
            }
        } else {
            let lhs = match operation {
                WideMultiplySem::Signed => self.block.sign_extend(self.source, lhs, Type::I32)?,
                WideMultiplySem::Unsigned => self.block.zero_extend(self.source, lhs, Type::I32)?,
            };
            let rhs = match operation {
                WideMultiplySem::Signed => self.block.sign_extend(self.source, rhs, Type::I32)?,
                WideMultiplySem::Unsigned => self.block.zero_extend(self.source, rhs, Type::I32)?,
            };
            let product = self.block.mul(self.source, lhs, rhs, Type::I32)?;
            let low_ty = if ty == Type::I8 { Type::I16 } else { ty };
            let low = self.block.truncate(self.source, product, low_ty)?;
            let bits = ty
                .bit_width()
                .unwrap_or_else(|| unreachable!("wide multiply operands are integers"));
            let count = self
                .block
                .immediate(self.source, Type::I8, u64::from(bits))?;
            let high = self
                .block
                .shift_right(self.source, product, count, Type::I32)?;
            let high = self.block.truncate(self.source, high, ty)?;
            [low, high]
        };

        let low_output = self.gpr(low_output)?;
        let high_output = high_output.map(|register| self.gpr(register)).transpose()?;
        self.state
            .write_gpr(self.block, self.source, low_output, low)?;
        if let Some(high_output) = high_output {
            self.state
                .write_gpr(self.block, self.source, high_output, high)?;
        }
        match operation {
            WideMultiplySem::Signed => self.signed_multiply_flags(lhs, rhs, low, ty),
            WideMultiplySem::Unsigned => {
                let flags = self.unsigned_mul_rflags(high, ty)?;
                self.unsigned_multiply_flags(flags, high)
            }
        }
    }

    fn unsigned_mul_rflags(
        &mut self,
        high: aarch64_ir::ValueId,
        ty: Type,
    ) -> Result<aarch64_ir::ValueId, LiftError> {
        let negated = self.block.neg(self.source, high, ty)?;
        let nonzero = self.block.or(self.source, high, negated, ty)?;
        let bits = ty
            .bit_width()
            .unwrap_or_else(|| unreachable!("multiply high half is integer"));
        let count = self
            .block
            .immediate(self.source, Type::I8, u64::from(bits - 1))?;
        let nonzero = self.block.shift_right(self.source, nonzero, count, ty)?;
        let nonzero = match ty {
            Type::I8 | Type::I16 => self.block.zero_extend(self.source, nonzero, Type::I32)?,
            Type::I32 => nonzero,
            Type::I64 => self.block.truncate(self.source, nonzero, Type::I32)?,
            _ => unreachable!("multiply high half is integer"),
        };
        let count = self.block.immediate(self.source, Type::I8, 11)?;
        let overflow = self
            .block
            .shift_left(self.source, nonzero, count, Type::I32)?;
        let word = self.block.or(self.source, nonzero, overflow, Type::I32)?;
        Ok(word)
    }

    pub(in crate::lift::instruction) fn imul(&mut self) -> Result<(), LiftError> {
        let dst = self.register_view(0)?;
        let (lhs, rhs) = match self.inst.op_count() {
            2 => (
                self.state.read_gpr(self.block, self.source, dst)?,
                self.read_operand(1, dst.ty())?,
            ),
            3 => (
                self.read_operand(1, dst.ty())?,
                self.read_operand(2, dst.ty())?,
            ),
            _ => return self.unsupported(),
        };
        let value = self.block.mul(self.source, lhs, rhs, dst.ty())?;
        self.state.write_gpr(self.block, self.source, dst, value)?;
        self.signed_multiply_flags(lhs, rhs, value, dst.ty())
    }
}
