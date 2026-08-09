use aarch64_ir::{Type, ValueId};
use iced_x86::Register;

use crate::{LiftError, LowestBitSem, ShiftSem};

use super::super::context::LiftCtx;

impl LiftCtx<'_, '_> {
    pub(super) fn andn(&mut self) -> Result<(), LiftError> {
        self.require_operands(3)?;
        let dst = self.register_view(0)?;
        let inverted = self.read_operand(1, dst.ty())?;
        let lhs = self.read_operand(2, dst.ty())?;
        let value = self.block.and_not(self.source, lhs, inverted, dst.ty())?;
        self.state.write_gpr(self.block, self.source, dst, value)?;
        self.logic_flags(value, dst.ty())
    }

    pub(super) fn lowest_bit(&mut self, op: LowestBitSem) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let dst = self.register_view(0)?;
        let input = self.read_operand(1, dst.ty())?;
        let (lhs, rhs) = match op {
            LowestBitSem::Isolate => (self.block.immediate(self.source, dst.ty(), 0)?, input),
            LowestBitSem::Mask | LowestBitSem::Reset => {
                (input, self.block.immediate(self.source, dst.ty(), 1)?)
            }
        };
        let difference = self.block.sub(self.source, lhs, rhs, dst.ty())?;
        let value = match op {
            LowestBitSem::Isolate | LowestBitSem::Reset => {
                self.block.and(self.source, input, difference, dst.ty())?
            }
            LowestBitSem::Mask => self.block.xor(self.source, input, difference, dst.ty())?,
        };
        let zero = self.block.immediate(self.source, dst.ty(), 0)?;
        let carry = self.icmp(
            input,
            zero,
            if op == LowestBitSem::Isolate {
                aarch64_ir::NzcvCondition::NotEqual
            } else {
                aarch64_ir::NzcvCondition::Equal
            },
        )?;
        self.state.write_gpr(self.block, self.source, dst, value)?;
        self.logic_flags(value, dst.ty())?;
        self.write_carry(carry)
    }

    pub(super) fn variable_shift(&mut self, op: ShiftSem) -> Result<(), LiftError> {
        self.require_operands(3)?;
        let dst = self.register_view(0)?;
        let input = self.read_operand(1, dst.ty())?;
        let count = self.read_operand(2, dst.ty())?;
        let value = match op {
            ShiftSem::Left => self.block.shift_left(self.source, input, count, dst.ty())?,
            ShiftSem::Right => self
                .block
                .shift_right(self.source, input, count, dst.ty())?,
            ShiftSem::RightSigned => {
                self.block
                    .shift_right_signed(self.source, input, count, dst.ty())?
            }
        };
        self.state.write_gpr(self.block, self.source, dst, value)
    }

    pub(super) fn bzhi(&mut self) -> Result<(), LiftError> {
        self.require_operands(3)?;
        let dst = self.register_view(0)?;
        let input = self.read_operand(1, dst.ty())?;
        let index = self.read_operand(2, dst.ty())?;
        let bits = dst
            .ty()
            .bit_width()
            .unwrap_or_else(|| unreachable!("BZHI only accepts integer registers"));
        let (high_index, out_of_range) = self.range_check(index, dst.ty(), bits)?;

        let all_ones = match bits {
            32 => u64::from(u32::MAX),
            64 => u64::MAX,
            _ => unreachable!("BZHI only accepts 32-bit and 64-bit registers"),
        };
        let all_ones = self.block.immediate(self.source, dst.ty(), all_ones)?;
        let upper_mask = self
            .block
            .shift_left(self.source, all_ones, index, dst.ty())?;
        let masked = self
            .block
            .and_not(self.source, input, upper_mask, dst.ty())?;
        let value = self
            .block
            .select(self.source, out_of_range, input, masked, dst.ty())?;

        let zero = self.block.immediate(self.source, dst.ty(), 0)?;
        let carry = self.icmp(high_index, zero, aarch64_ir::NzcvCondition::NotEqual)?;
        self.state.write_gpr(self.block, self.source, dst, value)?;
        self.logic_flags(value, dst.ty())?;
        self.write_carry(carry)
    }

    pub(super) fn bextr(&mut self) -> Result<(), LiftError> {
        self.require_operands(3)?;
        let dst = self.register_view(0)?;
        let input = self.read_operand(1, dst.ty())?;
        let control = self.read_operand(2, dst.ty())?;
        let bits = dst
            .ty()
            .bit_width()
            .unwrap_or_else(|| unreachable!("BEXTR only accepts integer registers"));
        let start = self.block.extract(self.source, control, Type::I8, 0)?;
        let length = self.block.extract(self.source, control, Type::I8, 1)?;
        let (_, start_out_of_range) = self.range_check(start, Type::I8, bits)?;
        let (_, length_out_of_range) = self.range_check(length, Type::I8, bits)?;

        let shifted = self
            .block
            .shift_right(self.source, input, start, dst.ty())?;
        let all_ones = match bits {
            32 => u64::from(u32::MAX),
            64 => u64::MAX,
            _ => unreachable!("BEXTR only accepts 32-bit and 64-bit registers"),
        };
        let all_ones = self.block.immediate(self.source, dst.ty(), all_ones)?;
        let upper_mask = self
            .block
            .shift_left(self.source, all_ones, length, dst.ty())?;
        let masked = self
            .block
            .and_not(self.source, shifted, upper_mask, dst.ty())?;
        let value =
            self.block
                .select(self.source, length_out_of_range, shifted, masked, dst.ty())?;
        let zero = self.block.immediate(self.source, dst.ty(), 0)?;
        let value = self
            .block
            .select(self.source, start_out_of_range, zero, value, dst.ty())?;
        self.state.write_gpr(self.block, self.source, dst, value)?;
        self.logic_flags(value, dst.ty())
    }

    pub(super) fn parallel_bit_deposit(&mut self) -> Result<(), LiftError> {
        self.require_operands(3)?;
        let dst = self.register_view(0)?;
        let input = self.read_operand(1, dst.ty())?;
        let mask = self.read_operand(2, dst.ty())?;
        let value = self.block.parallel_bit_deposit(self.source, input, mask)?;
        self.state.write_gpr(self.block, self.source, dst, value)
    }

    pub(super) fn parallel_bit_extract(&mut self) -> Result<(), LiftError> {
        self.require_operands(3)?;
        let dst = self.register_view(0)?;
        let input = self.read_operand(1, dst.ty())?;
        let mask = self.read_operand(2, dst.ty())?;
        let value = self.block.parallel_bit_extract(self.source, input, mask)?;
        self.state.write_gpr(self.block, self.source, dst, value)
    }

    pub(super) fn mulx(&mut self) -> Result<(), LiftError> {
        self.require_operands(3)?;
        let high_dst = self.register_view(0)?;
        let low_dst = self.register_view(1)?;
        if high_dst.ty() != low_dst.ty() {
            return self.unsupported();
        }
        let rhs = self.read_operand(2, high_dst.ty())?;
        let rdx = match high_dst.ty() {
            Type::I32 => self.gpr(Register::EDX)?,
            Type::I64 => self.gpr(Register::RDX)?,
            _ => return self.unsupported(),
        };
        let lhs = self.state.read_gpr(self.block, self.source, rdx)?;
        let [low, high] = self
            .block
            .unsigned_mul_wide(self.source, lhs, rhs, [high_dst.ty(), high_dst.ty()])?
            .into_array();

        // Intel defines the first destination as winning when both aliases.
        self.state
            .write_gpr(self.block, self.source, low_dst, low)?;
        self.state
            .write_gpr(self.block, self.source, high_dst, high)
    }

    pub(super) fn rorx(&mut self) -> Result<(), LiftError> {
        self.require_operands(3)?;
        let dst = self.register_view(0)?;
        let input = self.read_operand(1, dst.ty())?;
        let bits = dst.ty().bit_width().ok_or(LiftError::UnsupportedOperand {
            ip: self.inst.ip(),
            operand: 0,
        })?;
        let bits = u64::from(bits);
        let count = self.inst.immediate(2) & (bits - 1);
        let value = if count == 0 {
            input
        } else {
            let count = self.block.immediate(self.source, Type::I8, count)?;
            self.block
                .rotate_right(self.source, input, count, dst.ty())?
        };
        self.state.write_gpr(self.block, self.source, dst, value)
    }

    fn range_check(
        &mut self,
        index: ValueId,
        ty: Type,
        bits: u16,
    ) -> Result<(ValueId, ValueId), LiftError> {
        let range_mask = self
            .block
            .immediate(self.source, ty, 0xff_u64 & !u64::from(bits - 1))?;
        let high = self.block.and(self.source, index, range_mask, ty)?;
        let zero = self.block.immediate(self.source, ty, 0)?;
        let out_of_range = self.icmp(high, zero, aarch64_ir::NzcvCondition::NotEqual)?;
        Ok((high, out_of_range))
    }
}
