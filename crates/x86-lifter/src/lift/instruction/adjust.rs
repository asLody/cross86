use aarch64_ir::{ConditionCode, FlagMask, GuestMode, NzcvCondition, ParityControl, Type, ValueId};
use iced_x86::Register;

use crate::{LegacyAdjustSem, LiftError};

use super::super::context::LiftCtx;
use super::{RFLAGS_AF_BIT, RFLAGS_CF_BIT, RFLAGS_PF_BIT, RFLAGS_SF_BIT, RFLAGS_ZF_BIT};

#[derive(Copy, Clone)]
enum Direction {
    Add,
    Subtract,
}

#[derive(Copy, Clone)]
struct DefinedFlags {
    result: Option<ValueId>,
    carry: Option<ValueId>,
    auxiliary: Option<ValueId>,
}

impl DefinedFlags {
    const fn result(result: ValueId) -> Self {
        Self {
            result: Some(result),
            carry: None,
            auxiliary: None,
        }
    }

    const fn adjust(result: ValueId, carry: ValueId, auxiliary: ValueId) -> Self {
        Self {
            result: Some(result),
            carry: Some(carry),
            auxiliary: Some(auxiliary),
        }
    }

    const fn ascii(carry: ValueId) -> Self {
        Self {
            result: None,
            carry: Some(carry),
            auxiliary: Some(carry),
        }
    }
}

impl LiftCtx<'_, '_> {
    pub(super) fn legacy_adjust(&mut self, operation: LegacyAdjustSem) -> Result<(), LiftError> {
        if self.mode != GuestMode::X86 {
            return self.unsupported();
        }

        match operation {
            LegacyAdjustSem::Aaa => self.ascii_adjust(Direction::Add),
            LegacyAdjustSem::Aad => self.ascii_base_adjust(false),
            LegacyAdjustSem::Aam => self.ascii_base_adjust(true),
            LegacyAdjustSem::Aas => self.ascii_adjust(Direction::Subtract),
            LegacyAdjustSem::Daa => self.decimal_adjust(Direction::Add),
            LegacyAdjustSem::Das => self.decimal_adjust(Direction::Subtract),
            LegacyAdjustSem::Salc => self.salc(),
        }
    }

    fn decimal_adjust(&mut self, direction: Direction) -> Result<(), LiftError> {
        self.require_operands(0)?;
        let al_view = self.gpr(Register::AL)?;
        let al = self.state.read_gpr(self.block, self.source, al_view)?;
        let al = self.block.zero_extend(self.source, al, Type::I32)?;
        let old_carry = self.flag_condition(ConditionCode::Below)?;
        let auxiliary = self.auxiliary_carry()?;
        let low_nibble = self.and_immediate(al, 0x0f)?;
        let nine = self.immediate(9)?;
        let greater_than_nine = self.icmp(low_nibble, nine, NzcvCondition::Higher)?;
        let low_adjust = self.boolean_or(greater_than_nine, auxiliary)?;
        let six = self.immediate(6)?;
        let low_delta = self.block.mul(self.source, low_adjust, six, Type::I32)?;
        let after_low = self.directional_binary(direction, al, low_delta)?;

        let limit = self.immediate(0x99)?;
        let above_limit = self.icmp(al, limit, NzcvCondition::Higher)?;
        let high_adjust = self.boolean_or(old_carry, above_limit)?;
        let sixty = self.immediate(0x60)?;
        let high_delta = self.block.mul(self.source, high_adjust, sixty, Type::I32)?;
        let result = self.directional_binary(direction, after_low, high_delta)?;
        let result = self.low_byte(result)?;

        let carry = if matches!(direction, Direction::Subtract) {
            let low_borrow = self.icmp(al, six, NzcvCondition::CarryClear)?;
            let low_borrow = self
                .block
                .and(self.source, low_borrow, low_adjust, Type::I32)?;
            self.boolean_or(high_adjust, low_borrow)?
        } else {
            high_adjust
        };

        self.state
            .write_gpr(self.block, self.source, al_view, result)?;
        self.write_defined_flags(DefinedFlags::adjust(result, carry, low_adjust))
    }

    fn ascii_adjust(&mut self, direction: Direction) -> Result<(), LiftError> {
        self.require_operands(0)?;
        let ax_view = self.gpr(Register::AX)?;
        let ax = self.state.read_gpr(self.block, self.source, ax_view)?;
        let ax = self.block.zero_extend(self.source, ax, Type::I32)?;
        let auxiliary = self.auxiliary_carry()?;
        let low_nibble = self.and_immediate(ax, 0x0f)?;
        let nine = self.immediate(9)?;
        let greater_than_nine = self.icmp(low_nibble, nine, NzcvCondition::Higher)?;
        let adjust = self.boolean_or(greater_than_nine, auxiliary)?;

        let delta = self.immediate(0x106)?;
        let adjusted = self.directional_binary(direction, ax, delta)?;
        let selected = self
            .block
            .select(self.source, adjust, adjusted, ax, Type::I32)?;
        let mask = self.immediate(0xff0f)?;
        let result = self.block.and(self.source, selected, mask, Type::I32)?;
        let result = self.block.truncate(self.source, result, Type::I16)?;

        self.state
            .write_gpr(self.block, self.source, ax_view, result)?;
        self.write_defined_flags(DefinedFlags::ascii(adjust))
    }

    fn ascii_base_adjust(&mut self, multiply: bool) -> Result<(), LiftError> {
        self.require_operands(1)?;
        let base = u64::from(self.inst.immediate8());
        if multiply && base == 0 {
            return self.unsupported();
        }

        let ax_view = self.gpr(Register::AX)?;
        let ax = self.state.read_gpr(self.block, self.source, ax_view)?;
        let ax = self.block.zero_extend(self.source, ax, Type::I32)?;
        let al = self.and_immediate(ax, 0xff)?;
        let shift = self.block.immediate(self.source, Type::I8, 8)?;
        let ah = self.block.shift_right(self.source, ax, shift, Type::I32)?;
        let ah = self.and_immediate(ah, 0xff)?;
        let base = self.immediate(base)?;

        let result = if multiply {
            let [quotient, remainder] = self
                .block
                .unsigned_divide(self.source, al, base, [Type::I32; 2])?
                .into_array();
            let quotient = self
                .block
                .shift_left(self.source, quotient, shift, Type::I32)?;
            let ax = self.block.or(self.source, remainder, quotient, Type::I32)?;
            (ax, remainder)
        } else {
            let high = self.block.mul(self.source, ah, base, Type::I32)?;
            let sum = self.block.add(self.source, al, high, Type::I32)?;
            let result = self.low_byte(sum)?;
            let ax = self.block.zero_extend(self.source, result, Type::I16)?;
            (ax, result)
        };

        let ax = if self.block.value_type(result.0) == Some(Type::I16) {
            result.0
        } else {
            self.block.truncate(self.source, result.0, Type::I16)?
        };
        self.state.write_gpr(self.block, self.source, ax_view, ax)?;
        self.write_defined_flags(DefinedFlags::result(result.1))
    }

    fn salc(&mut self) -> Result<(), LiftError> {
        self.require_operands(0)?;
        let carry = self.flag_condition(ConditionCode::Below)?;
        let zero = self.immediate(0)?;
        let ones = self.immediate(0xff)?;
        let value = self
            .block
            .select(self.source, carry, ones, zero, Type::I32)?;
        let value = self.block.truncate(self.source, value, Type::I8)?;
        let al = self.gpr(Register::AL)?;
        self.state.write_gpr(self.block, self.source, al, value)
    }

    fn write_defined_flags(&mut self, flags: DefinedFlags) -> Result<(), LiftError> {
        let mut word = self.immediate(0)?;
        let mut mask = FlagMask::NONE;

        if let Some(result) = flags.result {
            let result = if self.block.value_type(result) == Some(Type::I32) {
                result
            } else {
                self.block.zero_extend(self.source, result, Type::I32)?
            };
            let zero = self.immediate(0)?;
            let zf = self.icmp(result, zero, NzcvCondition::Equal)?;
            let shift = self.block.immediate(self.source, Type::I8, 7)?;
            let sf = self
                .block
                .shift_right(self.source, result, shift, Type::I32)?;
            let sf = self.and_immediate(sf, 1)?;
            let pf = self
                .block
                .parity(self.source, result, ParityControl::new(true, true))?;
            word = self.insert_flag(word, pf, RFLAGS_PF_BIT)?;
            word = self.insert_flag(word, zf, RFLAGS_ZF_BIT)?;
            word = self.insert_flag(word, sf, RFLAGS_SF_BIT)?;
            mask = mask
                .union(FlagMask::PF)
                .union(FlagMask::ZF)
                .union(FlagMask::SF);
        }
        if let Some(carry) = flags.carry {
            word = self.insert_flag(word, carry, RFLAGS_CF_BIT)?;
            mask = mask.union(FlagMask::CF);
        }
        if let Some(auxiliary) = flags.auxiliary {
            word = self.insert_flag(word, auxiliary, RFLAGS_AF_BIT)?;
            mask = mask.union(FlagMask::AF);
        }

        let always = self.true_condition()?;
        self.write_rflags(word, always, mask)
    }

    fn insert_flag(
        &mut self,
        word: ValueId,
        value: ValueId,
        bit: u64,
    ) -> Result<ValueId, LiftError> {
        if bit == 0 {
            return self
                .block
                .or(self.source, word, value, Type::I32)
                .map_err(Into::into);
        }
        let shift = self.block.immediate(self.source, Type::I8, bit)?;
        let value = self
            .block
            .shift_left(self.source, value, shift, Type::I32)?;
        self.block
            .or(self.source, word, value, Type::I32)
            .map_err(Into::into)
    }

    fn directional_binary(
        &mut self,
        direction: Direction,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, LiftError> {
        match direction {
            Direction::Add => self
                .block
                .add(self.source, lhs, rhs, Type::I32)
                .map_err(Into::into),
            Direction::Subtract => self
                .block
                .sub(self.source, lhs, rhs, Type::I32)
                .map_err(Into::into),
        }
    }

    fn low_byte(&mut self, value: ValueId) -> Result<ValueId, LiftError> {
        self.block
            .truncate(self.source, value, Type::I8)
            .map_err(Into::into)
    }

    fn boolean_or(&mut self, lhs: ValueId, rhs: ValueId) -> Result<ValueId, LiftError> {
        self.block
            .or(self.source, lhs, rhs, Type::I32)
            .map_err(Into::into)
    }

    fn and_immediate(&mut self, value: ValueId, immediate: u64) -> Result<ValueId, LiftError> {
        let immediate = self.immediate(immediate)?;
        self.block
            .and(self.source, value, immediate, Type::I32)
            .map_err(Into::into)
    }

    fn immediate(&mut self, value: u64) -> Result<ValueId, LiftError> {
        self.block
            .immediate(self.source, Type::I32, value)
            .map_err(Into::into)
    }
}
