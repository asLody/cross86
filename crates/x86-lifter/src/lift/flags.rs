use aarch64_ir::{
    BranchCondition, ConditionCode, FlagArithmetic, FlagMask, FlagRecovery, FpCompareOp,
    IntegerSize, NzcvCondition, ParityControl, RecoveryFlags, RecoverySource, RmifControl, Shift,
    ShiftType, SourceId, StateSlot, Type, ValueId,
};

use crate::LiftError;

use super::BlockBuilder;

#[derive(Copy, Clone)]
pub(super) struct FlagState {
    cf_inverted: bool,
    recovery: RecoveryFlags,
}

enum ResolvedCondition {
    Value(ValueId),
    Nzcv(NzcvCondition),
    Compare {
        lhs: ValueId,
        rhs: ValueId,
        condition: NzcvCondition,
    },
}

impl FlagState {
    pub(super) const fn new() -> Self {
        Self {
            cf_inverted: true,
            recovery: RecoveryFlags::Native {
                carry_inverted: true,
            },
        }
    }

    pub(super) const fn recovery(&self) -> FlagRecovery {
        FlagRecovery::new(self.recovery, self.cf_inverted)
    }

    pub(super) const fn recovery_recipe(&self) -> RecoveryFlags {
        self.recovery
    }

    pub(super) const fn with_recovery(self, recovery: RecoveryFlags) -> Self {
        Self { recovery, ..self }
    }

    pub(super) const fn uses_gpr(&self, index: u8) -> bool {
        let RecoveryFlags::ArithmeticOperands { lhs, rhs, .. } = self.recovery else {
            return false;
        };
        matches!(lhs, RecoverySource::State(StateSlot::Gpr(slot)) if slot == index)
            || matches!(rhs, RecoverySource::State(StateSlot::Gpr(slot)) if slot == index)
    }

    pub(super) fn capture_gpr(&mut self, index: u8, value: ValueId) {
        let RecoveryFlags::ArithmeticOperands {
            operation,
            mut lhs,
            mut rhs,
            bits,
        } = self.recovery
        else {
            return;
        };
        let slot = StateSlot::Gpr(index);
        if lhs == RecoverySource::State(slot) {
            lhs = RecoverySource::value(value);
        }
        if rhs == RecoverySource::State(slot) {
            rhs = RecoverySource::value(value);
        }
        self.recovery = RecoveryFlags::ArithmeticOperands {
            operation,
            lhs,
            rhs,
            bits,
        };
    }

    pub(super) fn condition(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        condition: ConditionCode,
    ) -> Result<ValueId, LiftError> {
        if matches!(
            condition,
            ConditionCode::BelowOrEqual | ConditionCode::Above
        ) {
            return self.with_ls_carry(block, source, |_, block, source| {
                let condition = FlagState::ls_condition(condition);
                block.nzcv_select(source, condition).map_err(Into::into)
            });
        }
        match self.resolve_condition(block, source, condition)? {
            ResolvedCondition::Value(value) => Ok(value),
            ResolvedCondition::Nzcv(condition) => {
                block.nzcv_select(source, condition).map_err(Into::into)
            }
            ResolvedCondition::Compare {
                lhs,
                rhs,
                condition,
            } => block
                .icmp(source, lhs, rhs, aarch64_ir::NzcvControl::new(condition))
                .map_err(Into::into),
        }
    }

    pub(super) fn branch_condition(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        condition: ConditionCode,
    ) -> Result<BranchCondition, LiftError> {
        Ok(match self.resolve_condition(block, source, condition)? {
            ResolvedCondition::Value(value) => BranchCondition::Value(value),
            ResolvedCondition::Nzcv(condition) => BranchCondition::Nzcv(condition),
            ResolvedCondition::Compare {
                lhs,
                rhs,
                condition,
            } => BranchCondition::Compare {
                lhs,
                rhs,
                condition,
            },
        })
    }

    pub(super) fn select(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        condition: ConditionCode,
        taken: ValueId,
        skipped: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        if matches!(
            condition,
            ConditionCode::BelowOrEqual | ConditionCode::Above
        ) {
            return self.with_ls_carry(block, source, |_, block, source| {
                let condition = FlagState::ls_condition(condition);
                block
                    .select_nzcv(source, taken, skipped, ty, condition)
                    .map_err(Into::into)
            });
        }
        match self.resolve_condition(block, source, condition)? {
            ResolvedCondition::Value(condition) => block
                .select(source, condition, taken, skipped, ty)
                .map_err(Into::into),
            ResolvedCondition::Nzcv(condition) => block
                .select_nzcv(source, taken, skipped, ty, condition)
                .map_err(Into::into),
            ResolvedCondition::Compare {
                lhs,
                rhs,
                condition,
            } => {
                let condition =
                    block.icmp(source, lhs, rhs, aarch64_ir::NzcvControl::new(condition))?;
                block
                    .select(source, condition, taken, skipped, ty)
                    .map_err(Into::into)
            }
        }
    }

    pub(super) fn fp_compare(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
        operation: FpCompareOp,
    ) -> Result<(), LiftError> {
        block.fp_compare(source, lhs, rhs, operation)?;
        let inverted_overflow = block.nzcv_select(source, NzcvCondition::NotOverflow)?;
        block.store_pf(source, inverted_overflow)?;
        let zero = block.immediate(source, Type::I32, 0)?;
        block.store_af(source, zero)?;
        block.ax_flag(source, inverted_overflow)?;
        self.cf_inverted = true;
        self.use_native_recovery();
        Ok(())
    }

    fn resolve_condition(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        condition: ConditionCode,
    ) -> Result<ResolvedCondition, LiftError> {
        if let RecoveryFlags::UnsignedMultiply { high, .. } = self.recovery {
            let comparison = match condition {
                ConditionCode::Below | ConditionCode::Overflow => Some(NzcvCondition::NotEqual),
                ConditionCode::AboveOrEqual | ConditionCode::NotOverflow => {
                    Some(NzcvCondition::Equal)
                }
                _ => None,
            };
            if let Some(condition) = comparison {
                let ty = block
                    .value_type(high)
                    .unwrap_or_else(|| unreachable!("flag operands are valid IR values"));
                let zero = block.immediate(source, ty, 0)?;
                return Ok(ResolvedCondition::Compare {
                    lhs: high,
                    rhs: zero,
                    condition,
                });
            }
        }

        if matches!(condition, ConditionCode::Parity | ConditionCode::NotParity) {
            let raw = block.load_pf(source)?;
            let invert = condition == ConditionCode::Parity;
            let value = block.parity(source, raw, ParityControl::new(true, invert))?;
            return Ok(ResolvedCondition::Value(value));
        }

        let condition = match condition {
            ConditionCode::Equal => NzcvCondition::Equal,
            ConditionCode::NotEqual => NzcvCondition::NotEqual,
            ConditionCode::Below => {
                if self.cf_inverted {
                    NzcvCondition::CarryClear
                } else {
                    NzcvCondition::CarrySet
                }
            }
            ConditionCode::AboveOrEqual => {
                if self.cf_inverted {
                    NzcvCondition::CarrySet
                } else {
                    NzcvCondition::CarryClear
                }
            }
            ConditionCode::BelowOrEqual | ConditionCode::Above => {
                // Jcc keeps the inverted polarity until the terminator. SETCC
                // and CMOVcc restore it after the compare via with_ls_carry.
                self.rectify_carry(block, source, true)?;
                Self::ls_condition(condition)
            }
            ConditionCode::Sign => NzcvCondition::Minus,
            ConditionCode::NotSign => NzcvCondition::Plus,
            ConditionCode::Overflow => NzcvCondition::Overflow,
            ConditionCode::NotOverflow => NzcvCondition::NotOverflow,
            ConditionCode::Less => NzcvCondition::Less,
            ConditionCode::GreaterOrEqual => NzcvCondition::GreaterOrEqual,
            ConditionCode::LessOrEqual => NzcvCondition::LessOrEqual,
            ConditionCode::Greater => NzcvCondition::Greater,
            ConditionCode::Parity | ConditionCode::NotParity => unreachable!(),
        };
        Ok(ResolvedCondition::Nzcv(condition))
    }

    pub(super) fn add(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        let (lhs, rhs, size) = widen(block, source, lhs, rhs, ty)?;
        let af = auxiliary_source(block, source, lhs, rhs, native_type(ty))?;
        let af = raw_byte(block, source, af, native_type(ty))?;
        let (result, raw_result) = if ty.bit_width().is_some_and(|bits| bits >= 32) {
            let result = block.add_with_flags(source, lhs, rhs)?;
            (result, result)
        } else {
            block.add_nzcv(source, lhs, rhs, size)?;
            let raw_result = block.add(source, lhs, rhs, Type::I32)?;
            let result = block.truncate(source, raw_result, ty)?;
            (result, raw_result)
        };
        let pf = raw_byte(block, source, raw_result, native_type(ty))?;
        block.store_af(source, af)?;
        block.store_pf(source, pf)?;
        self.cf_inverted = false;
        self.recovery = RecoveryFlags::Arithmetic {
            operation: FlagArithmetic::Add,
            result,
            rhs,
            bits: ty.bit_width().unwrap_or(0) as u8,
            preserve: FlagMask::NONE,
            native_carry_inverted: false,
        };
        Ok(result)
    }

    pub(super) fn sub(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        let (lhs, rhs, size) = widen(block, source, lhs, rhs, ty)?;
        let af = auxiliary_source(block, source, lhs, rhs, native_type(ty))?;
        let af = raw_byte(block, source, af, native_type(ty))?;
        let (result, raw_result) = if ty.bit_width().is_some_and(|bits| bits >= 32) {
            let result = block.sub_with_flags(source, lhs, rhs)?;
            (result, result)
        } else {
            block.sub_nzcv(source, lhs, rhs, size)?;
            let raw_result = block.sub(source, lhs, rhs, Type::I32)?;
            let result = block.truncate(source, raw_result, ty)?;
            (result, raw_result)
        };
        let pf = raw_byte(block, source, raw_result, native_type(ty))?;
        block.store_af(source, af)?;
        block.store_pf(source, pf)?;
        self.cf_inverted = true;
        self.recovery = RecoveryFlags::Arithmetic {
            operation: FlagArithmetic::Sub,
            result,
            rhs,
            bits: ty.bit_width().unwrap_or(0) as u8,
            preserve: FlagMask::NONE,
            native_carry_inverted: true,
        };
        Ok(result)
    }

    pub(super) fn compare(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        let _ = self.sub(block, source, lhs, rhs, ty)?;
        self.recovery = RecoveryFlags::ArithmeticOperands {
            operation: FlagArithmetic::Sub,
            lhs: RecoverySource::value(lhs),
            rhs: RecoverySource::value(rhs),
            bits: ty.bit_width().unwrap_or(0) as u8,
        };
        Ok(())
    }

    pub(super) fn neg(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        input: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        let zero = block.immediate(source, ty, 0)?;
        let result = self.sub(block, source, zero, input, ty)?;
        self.recovery = RecoveryFlags::Neg {
            result,
            bits: ty.bit_width().unwrap_or(0) as u8,
        };
        Ok(result)
    }

    pub(super) fn add_result(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        self.arithmetic_result(block, source, lhs, rhs, result, ty, FlagArithmetic::Add)
    }

    pub(super) fn sub_result(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        self.arithmetic_result(block, source, lhs, rhs, result, ty, FlagArithmetic::Sub)
    }

    pub(super) fn native_arithmetic_result(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
        ty: Type,
        operation: FlagArithmetic,
    ) -> Result<(), LiftError> {
        let (lhs, rhs, _) = widen(block, source, lhs, rhs, ty)?;
        let af = auxiliary_source(block, source, lhs, rhs, native_type(ty))?;
        let af = raw_byte(block, source, af, native_type(ty))?;
        let pf = raw_byte(block, source, result, native_type(ty))?;
        block.store_af(source, af)?;
        block.store_pf(source, pf)?;
        self.cf_inverted = operation == FlagArithmetic::Sub;
        self.recovery = RecoveryFlags::Arithmetic {
            operation,
            result,
            rhs,
            bits: ty.bit_width().unwrap_or(0) as u8,
            preserve: FlagMask::NONE,
            native_carry_inverted: self.cf_inverted,
        };
        Ok(())
    }

    pub(super) fn neg_result(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        input: ValueId,
        result: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        let zero = block.immediate(source, ty, 0)?;
        self.sub_result(block, source, zero, input, result, ty)?;
        self.recovery = RecoveryFlags::Neg {
            result,
            bits: ty.bit_width().unwrap_or(0) as u8,
        };
        Ok(())
    }

    fn arithmetic_result(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
        ty: Type,
        operation: FlagArithmetic,
    ) -> Result<(), LiftError> {
        let (lhs, rhs, size) = widen(block, source, lhs, rhs, ty)?;
        let result_native = if ty.bit_width().is_some_and(|bits| bits >= 32)
            || block.value_type(result) == Some(Type::I32)
        {
            result
        } else {
            block.zero_extend(source, result, Type::I32)?
        };
        let af = auxiliary_source(block, source, lhs, rhs, native_type(ty))?;
        let af = raw_byte(block, source, af, native_type(ty))?;
        match operation {
            FlagArithmetic::Add => block.add_nzcv(source, lhs, rhs, size)?,
            FlagArithmetic::Sub => block.sub_nzcv(source, lhs, rhs, size)?,
        }
        let pf = raw_byte(block, source, result_native, native_type(ty))?;
        block.store_af(source, af)?;
        block.store_pf(source, pf)?;
        self.cf_inverted = operation == FlagArithmetic::Sub;
        self.recovery = RecoveryFlags::Arithmetic {
            operation,
            result,
            rhs,
            bits: ty.bit_width().unwrap_or(0) as u8,
            preserve: FlagMask::NONE,
            native_carry_inverted: self.cf_inverted,
        };
        Ok(())
    }

    pub(super) fn add_preserve_carry(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        let saved = block.load_nzcv(source)?;
        let saved = block.zero_extend(source, saved, Type::I64)?;
        let inverted = self.cf_inverted;
        let value = self.add(block, source, lhs, rhs, ty)?;
        let control = RmifControl::new(28, 0b0010)
            .unwrap_or_else(|| unreachable!("carry RMIF control is valid"));
        block.rmif_nzcv(source, saved, control)?;
        self.cf_inverted = inverted;
        self.preserve_carry(inverted);
        Ok(value)
    }

    pub(super) fn sub_preserve_carry(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        let saved = block.load_nzcv(source)?;
        let saved = block.zero_extend(source, saved, Type::I64)?;
        let inverted = self.cf_inverted;
        let value = self.sub(block, source, lhs, rhs, ty)?;
        let control = RmifControl::new(28, 0b0010)
            .unwrap_or_else(|| unreachable!("carry RMIF control is valid"));
        block.rmif_nzcv(source, saved, control)?;
        self.cf_inverted = inverted;
        self.preserve_carry(inverted);
        Ok(value)
    }

    pub(super) fn compare_preserve_except_zero(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), LiftError> {
        let saved = block.load_nzcv(source)?;
        let saved = block.zero_extend(source, saved, Type::I64)?;
        let inverted = self.cf_inverted;
        let _ = block.sub_with_flags(source, lhs, rhs)?;
        let control = RmifControl::new(28, 0b1011)
            .unwrap_or_else(|| unreachable!("NZCV preserve mask is valid"));
        block.rmif_nzcv(source, saved, control)?;
        self.cf_inverted = inverted;
        self.use_native_recovery();
        Ok(())
    }

    pub(super) fn increment(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        input: ValueId,
        one: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        if !matches!(ty, Type::I8 | Type::I16) {
            return self.add_preserve_carry(block, source, input, one, ty);
        }
        self.narrow_increment(block, source, input, one, ty, false)
    }

    pub(super) fn decrement(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        input: ValueId,
        one: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        if !matches!(ty, Type::I8 | Type::I16) {
            return self.sub_preserve_carry(block, source, input, one, ty);
        }
        self.narrow_increment(block, source, input, one, ty, true)
    }

    pub(super) fn increment_result(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        input: ValueId,
        one: ValueId,
        result: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        self.update_result(block, source, input, one, result, ty, false)
    }

    pub(super) fn decrement_result(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        input: ValueId,
        one: ValueId,
        result: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        self.update_result(block, source, input, one, result, ty, true)
    }

    fn update_result(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        input: ValueId,
        one: ValueId,
        result: ValueId,
        ty: Type,
        subtract: bool,
    ) -> Result<(), LiftError> {
        if matches!(ty, Type::I8 | Type::I16) {
            return self.narrow_update_result(block, source, input, one, result, ty, subtract);
        }
        let saved = block.load_nzcv(source)?;
        let saved = block.zero_extend(source, saved, Type::I64)?;
        let inverted = self.cf_inverted;
        if subtract {
            self.sub_result(block, source, input, one, result, ty)?;
        } else {
            self.add_result(block, source, input, one, result, ty)?;
        }
        let control = RmifControl::new(28, 0b0010)
            .unwrap_or_else(|| unreachable!("carry RMIF control is valid"));
        block.rmif_nzcv(source, saved, control)?;
        self.cf_inverted = inverted;
        self.preserve_carry(inverted);
        Ok(())
    }

    fn narrow_update_result(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        input: ValueId,
        one: ValueId,
        result: ValueId,
        ty: Type,
        subtract: bool,
    ) -> Result<(), LiftError> {
        let input32 = block.zero_extend(source, input, Type::I32)?;
        let one32 = block.zero_extend(source, one, Type::I32)?;
        let result32 = block.zero_extend(source, result, Type::I32)?;
        let pf = raw_byte(block, source, result32, Type::I32)?;
        let af = auxiliary_source(block, source, input32, one32, Type::I32)?;
        let af = raw_byte(block, source, af, Type::I32)?;
        block.store_pf(source, pf)?;
        block.store_af(source, af)?;
        block.set_small_nzv(source, result32, integer_size(ty)?)?;

        let overflow = if subtract {
            block.and_not(source, input32, result32, Type::I32)?
        } else {
            block.and_not(source, result32, input32, Type::I32)?
        };
        let overflow = block.zero_extend(source, overflow, Type::I64)?;
        let control = RmifControl::new(ty.bit_width().unwrap_or(0) as u8 - 1, 0b0001)
            .unwrap_or_else(|| unreachable!("narrow overflow RMIF control is valid"));
        block.rmif_nzcv(source, overflow, control)?;

        self.recovery = RecoveryFlags::Arithmetic {
            operation: if subtract {
                FlagArithmetic::Sub
            } else {
                FlagArithmetic::Add
            },
            result,
            rhs: one,
            bits: ty.bit_width().unwrap_or(0) as u8,
            preserve: FlagMask::CF,
            native_carry_inverted: self.cf_inverted,
        };
        Ok(())
    }

    fn narrow_increment(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        input: ValueId,
        one: ValueId,
        ty: Type,
        subtract: bool,
    ) -> Result<ValueId, LiftError> {
        let input32 = block.zero_extend(source, input, Type::I32)?;
        let one32 = block.zero_extend(source, one, Type::I32)?;
        let result32 = if subtract {
            block.sub(source, input32, one32, Type::I32)?
        } else {
            block.add(source, input32, one32, Type::I32)?
        };
        let result = block.truncate(source, result32, ty)?;
        let pf = raw_byte(block, source, result32, Type::I32)?;
        let af = auxiliary_source(block, source, input32, one32, Type::I32)?;
        let af = raw_byte(block, source, af, Type::I32)?;
        block.store_pf(source, pf)?;
        block.store_af(source, af)?;
        block.set_small_nzv(source, result32, integer_size(ty)?)?;

        let overflow = if subtract {
            block.and_not(source, input32, result32, Type::I32)?
        } else {
            block.and_not(source, result32, input32, Type::I32)?
        };
        let overflow = block.zero_extend(source, overflow, Type::I64)?;
        let control = RmifControl::new(ty.bit_width().unwrap_or(0) as u8 - 1, 0b0001)
            .unwrap_or_else(|| unreachable!("narrow overflow RMIF control is valid"));
        block.rmif_nzcv(source, overflow, control)?;

        self.recovery = RecoveryFlags::Arithmetic {
            operation: if subtract {
                FlagArithmetic::Sub
            } else {
                FlagArithmetic::Add
            },
            result,
            rhs: one,
            bits: ty.bit_width().unwrap_or(0) as u8,
            preserve: FlagMask::CF,
            native_carry_inverted: self.cf_inverted,
        };
        Ok(result)
    }

    pub(super) fn adc(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        if matches!(ty, Type::I32 | Type::I64) {
            self.rectify_carry(block, source, false)?;
            let af = block.xor(source, lhs, rhs, ty)?;
            let af = raw_byte(block, source, af, ty)?;
            let value = block.adc_with_flags(source, lhs, rhs)?;
            let pf = raw_byte(block, source, value, ty)?;
            block.store_af(source, af)?;
            block.store_pf(source, pf)?;
            self.cf_inverted = false;
            self.use_native_recovery();
            return Ok(value);
        }
        self.rectify_carry(block, source, false)?;
        let value = block.narrow_adc(source, lhs, rhs)?;
        self.cf_inverted = true;
        self.use_native_recovery();
        Ok(value)
    }

    pub(super) fn sbb(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        if matches!(ty, Type::I32 | Type::I64) {
            self.rectify_carry(block, source, true)?;
            let af = block.xor(source, lhs, rhs, ty)?;
            let af = raw_byte(block, source, af, ty)?;
            let value = block.sbb_with_flags(source, lhs, rhs)?;
            let pf = raw_byte(block, source, value, ty)?;
            block.store_af(source, af)?;
            block.store_pf(source, pf)?;
            self.cf_inverted = true;
            self.use_native_recovery();
            return Ok(value);
        }
        self.rectify_carry(block, source, true)?;
        let value = block.narrow_sbb(source, lhs, rhs)?;
        self.cf_inverted = true;
        self.use_native_recovery();
        Ok(value)
    }

    pub(super) fn adc_value(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, LiftError> {
        self.carry_value(block, source, lhs, rhs, false)
    }

    pub(super) fn sbb_value(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, LiftError> {
        self.carry_value(block, source, lhs, rhs, true)
    }

    fn carry_value(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
        subtract: bool,
    ) -> Result<ValueId, LiftError> {
        let ty = block
            .value_type(lhs)
            .ok_or(LiftError::StateInvariant(aarch64_ir::StateSlot::Flags))?;
        if matches!(ty, Type::I32 | Type::I64) {
            if !subtract && block.is_known_zero(rhs) {
                let cond = if self.cf_inverted {
                    NzcvCondition::CarryClear
                } else {
                    NzcvCondition::CarrySet
                };
                let zero = block.immediate(source, ty, 0)?;
                return block
                    .conditional_increment(source, lhs, zero, ty, cond)
                    .map_err(Into::into);
            }
            if subtract && block.is_known_all_ones(rhs) {
                let cond = if self.cf_inverted {
                    NzcvCondition::CarrySet
                } else {
                    NzcvCondition::CarryClear
                };
                return block
                    .conditional_increment(source, lhs, rhs, ty, cond)
                    .map_err(Into::into);
            }
        }
        if self.cf_inverted == subtract {
            return if subtract {
                block.sbb(source, lhs, rhs).map_err(Into::into)
            } else {
                block.adc(source, lhs, rhs).map_err(Into::into)
            };
        }

        let carry = self.condition(block, source, ConditionCode::Below)?;
        let carry = if ty == Type::I32 {
            carry
        } else if ty == Type::I64 {
            block.zero_extend(source, carry, Type::I64)?
        } else {
            block.truncate(source, carry, ty)?
        };
        let rhs = block.add(source, rhs, carry, ty)?;
        if subtract {
            block.sub(source, lhs, rhs, ty).map_err(Into::into)
        } else {
            block.add(source, lhs, rhs, ty).map_err(Into::into)
        }
    }

    pub(super) fn adc_result(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        self.carry_result(block, source, lhs, rhs, result, ty, false)
    }

    pub(super) fn sbb_result(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        self.carry_result(block, source, lhs, rhs, result, ty, true)
    }

    fn carry_result(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
        ty: Type,
        subtract: bool,
    ) -> Result<(), LiftError> {
        let (lhs_native, rhs_native, _) = widen(block, source, lhs, rhs, ty)?;
        let af = auxiliary_source(block, source, lhs_native, rhs_native, native_type(ty))?;
        let af = raw_byte(block, source, af, native_type(ty))?;
        self.rectify_carry(block, source, subtract)?;
        if matches!(ty, Type::I8 | Type::I16) {
            if subtract {
                block.narrow_sbb_nzcv(source, lhs, rhs, result)?;
            } else {
                block.narrow_adc_nzcv(source, lhs, rhs, result)?;
            }
        } else if subtract {
            block.sbb_nzcv(source, lhs, rhs)?;
        } else {
            block.adc_nzcv(source, lhs, rhs)?;
        }
        let pf = raw_byte(block, source, result, ty)?;
        block.store_af(source, af)?;
        block.store_pf(source, pf)?;
        self.cf_inverted = subtract;
        self.use_native_recovery();
        Ok(())
    }

    pub(super) fn adx(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
        ty: Type,
        overflow: bool,
    ) -> Result<ValueId, LiftError> {
        if !matches!(ty, Type::I32 | Type::I64) {
            return Err(LiftError::UnsupportedType(ty));
        }
        let previous_inversion = self.cf_inverted;
        let saved = block.load_nzcv(source)?;
        let condition = if overflow {
            ConditionCode::Overflow
        } else {
            ConditionCode::Below
        };
        let carry = self.condition(block, source, condition)?;
        let one = block.immediate(source, Type::I32, 1)?;
        let zero = block.immediate(source, Type::I32, 0)?;
        let carry = block.select(source, carry, one, zero, Type::I32)?;
        let always = block.immediate(source, Type::I32, 1)?;
        block.write_rflags(source, carry, always, FlagMask::CF)?;
        self.cf_inverted = true;
        self.rectify_carry(block, source, false)?;
        let value = block.adc_with_flags(source, lhs, rhs)?;
        let carry = block.nzcv_select(source, NzcvCondition::CarrySet)?;
        let bit = block.select(source, carry, one, zero, Type::I32)?;
        let shift = block.immediate(source, Type::I8, if overflow { 11 } else { 0 })?;
        let word = block.shift_left(source, bit, shift, Type::I32)?;
        block.store_nzcv(source, saved)?;
        self.cf_inverted = previous_inversion;
        let mask = if overflow { FlagMask::OF } else { FlagMask::CF };
        block.write_rflags(source, word, always, mask)?;
        if !overflow {
            self.cf_inverted = true;
        }
        self.use_native_recovery();
        Ok(value)
    }

    pub(super) fn logic(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        mut value: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        if ty == Type::I32 && block.value_type(value) == Some(Type::I64) {
            value = block.truncate(source, value, Type::I32)?;
        }
        let pf = if matches!(ty, Type::I32 | Type::I64) && block.value_type(value) == Some(ty) {
            if block.promote_and_with_flags(value, source) {
                // ands leaves machine C at the architectural CF=0 of a logic
                // operation, so the tracked carry is not inverted.
                self.cf_inverted = false;
                value
            } else {
                let zero = block.immediate(source, ty, 0)?;
                self.cf_inverted = true;
                block.sub_with_flags(source, value, zero)?
            }
        } else {
            block.test_nz(source, value, value, integer_size(ty)?)?;
            self.cf_inverted = false;
            value
        };
        let pf = raw_flag_source(block, source, pf, ty)?;
        block.store_pf(source, pf)?;
        // Logic instructions leave AF architecturally undefined, but hardware
        // exposes it as cleared through PUSHF/LAHF. AF is stored as an
        // auxiliary raw source, so matching PF's raw source makes the packed
        // AF bit resolve to zero.
        block.store_af(source, pf)?;
        self.recovery = RecoveryFlags::Logic {
            value,
            bits: ty.bit_width().unwrap_or(0) as u8,
        };
        Ok(())
    }

    pub(super) fn count_zeros(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        value: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        self.logic(block, source, value, ty)?;
        let bits = ty.bit_width().ok_or(LiftError::UnsupportedType(ty))?;
        let carry_bit = bits.trailing_zeros() as u8;
        let width = block.immediate(source, ty, u64::from(bits))?;
        let inverted = block.xor(source, value, width, ty)?;
        let inverted = if ty == Type::I64 {
            inverted
        } else {
            block.zero_extend(source, inverted, Type::I64)?
        };
        let control = RmifControl::new(carry_bit.wrapping_sub(1) & 63, 0b0010)
            .unwrap_or_else(|| unreachable!("count-zero carry RMIF control is valid"));
        block.rmif_nzcv(source, inverted, control)?;
        self.cf_inverted = true;
        self.use_native_recovery();
        Ok(())
    }

    pub(super) fn bzhi(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        result: ValueId,
        index: ValueId,
        carry: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        self.logic(block, source, result, ty)?;
        self.set_carry(block, source, carry)?;
        self.recovery = RecoveryFlags::Bzhi {
            result,
            index,
            bits: ty.bit_width().unwrap_or(0) as u8,
        };
        Ok(())
    }

    pub(super) fn population_count(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        value: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        let native = native_type(ty);
        let value = if native == ty {
            value
        } else {
            block.zero_extend(source, value, native)?
        };
        let zero = block.immediate(source, native, 0)?;
        let _ = block.sub_with_flags(source, value, zero)?;
        let zero = block.immediate(source, Type::I32, 0)?;
        let odd = block.immediate(source, Type::I32, 1)?;
        block.store_pf(source, odd)?;
        block.store_af(source, zero)?;
        self.cf_inverted = true;
        self.use_native_recovery();
        Ok(())
    }

    pub(super) fn shift_immediate(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        input: ValueId,
        result: ValueId,
        ty: Type,
        shift: aarch64_ir::ShiftType,
        count: u8,
    ) -> Result<(), LiftError> {
        let recovery_input = input;
        let recovery_result = result;
        let native_carry_inverted = self.cf_inverted;
        let bits = u32::from(ty.bit_width().ok_or(LiftError::UnsupportedType(ty))?);
        let native = native_type(ty);
        let input = if native == ty {
            input
        } else {
            block.zero_extend(source, input, native)?
        };
        let result = if native == ty {
            result
        } else {
            block.zero_extend(source, result, native)?
        };

        let pf = if bits >= 32 {
            let zero = block.immediate(source, native, 0)?;
            self.cf_inverted = true;
            block.sub_with_flags(source, result, zero)?
        } else {
            block.test_nz(source, result, result, integer_size(ty)?)?;
            self.cf_inverted = false;
            result
        };
        block.store_pf(source, pf)?;
        block.invalidate_flags(source, FlagMask::AF)?;

        let carry_bit = match shift {
            aarch64_ir::ShiftType::Lsl if u32::from(count) <= bits => Some(bits - u32::from(count)),
            aarch64_ir::ShiftType::Lsl => None,
            aarch64_ir::ShiftType::Lsr => Some(u32::from(count) - 1),
            aarch64_ir::ShiftType::Asr => Some((u32::from(count) - 1).min(bits - 1)),
            aarch64_ir::ShiftType::Ror => {
                unreachable!("scalar shift flags do not accept rotate")
            }
        };

        if let Some(carry_bit) = carry_bit {
            let mask = block.immediate(source, native, 1_u64 << carry_bit)?;
            let inverted = block.xor(source, input, mask, native)?;
            let inverted = if native == Type::I64 {
                inverted
            } else {
                block.zero_extend(source, inverted, Type::I64)?
            };
            let rotate = ((carry_bit + 63) & 63) as u8;
            let control = RmifControl::new(rotate, 0b0010)
                .unwrap_or_else(|| unreachable!("carry RMIF control is valid"));
            block.rmif_nzcv(source, inverted, control)?;
            self.cf_inverted = true;
        }

        let overflow = match shift {
            aarch64_ir::ShiftType::Lsl if count == 1 => {
                Some(block.xor(source, input, result, native)?)
            }
            aarch64_ir::ShiftType::Lsr if count == 1 => Some(input),
            aarch64_ir::ShiftType::Lsl
            | aarch64_ir::ShiftType::Lsr
            | aarch64_ir::ShiftType::Asr => None,
            aarch64_ir::ShiftType::Ror => unreachable!(),
        };
        if let Some(overflow) = overflow {
            let overflow = if native == Type::I64 {
                overflow
            } else {
                block.zero_extend(source, overflow, Type::I64)?
            };
            let control = RmifControl::new((bits - 1) as u8, 0b0001)
                .unwrap_or_else(|| unreachable!("overflow RMIF control is valid"));
            block.rmif_nzcv(source, overflow, control)?;
        }
        let count = block.immediate(source, Type::I8, u64::from(count))?;
        self.recovery = RecoveryFlags::Shift {
            input: recovery_input,
            result: recovery_result,
            count,
            bits: bits as u8,
            shift,
            native_carry_inverted,
        };
        Ok(())
    }

    pub(super) fn shift_variable(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        input: ValueId,
        result: ValueId,
        count: ValueId,
        recovery_count: ValueId,
        active: Option<ValueId>,
        ty: Type,
        shift: aarch64_ir::ShiftType,
    ) -> Result<(), LiftError> {
        let bits = ty.bit_width().ok_or(LiftError::UnsupportedType(ty))? as u8;
        let native_carry_inverted = self.cf_inverted;
        let previous_pf = block.load_pf(source)?;
        let previous_af = active.map(|_| block.load_af(source)).transpose()?;
        let control = aarch64_ir::ShiftFlagsControl::new(shift, self.cf_inverted);
        let pf = block.shift_flags(source, result, input, count, previous_pf, control)?;
        block.store_pf(source, pf)?;
        if let (Some(active), Some(previous_af)) = (active, previous_af) {
            let af = block.select(source, active, pf, previous_af, Type::I32)?;
            block.store_af(source, af)?;
        } else {
            block.invalidate_flags(source, FlagMask::AF)?;
        }
        self.recovery = RecoveryFlags::Shift {
            input,
            result,
            count: recovery_count,
            bits,
            shift,
            native_carry_inverted,
        };
        Ok(())
    }

    pub(super) fn rotate_immediate(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        result: ValueId,
        ty: Type,
        direction: aarch64_ir::RotateDirection,
        count: u8,
    ) -> Result<(), LiftError> {
        if count == 0 {
            return Ok(());
        }

        let bits = u32::from(ty.bit_width().ok_or(LiftError::UnsupportedType(ty))?);
        let native = native_type(ty);
        let result = if native == ty {
            result
        } else {
            block.zero_extend(source, result, native)?
        };
        let inverted = block.not(source, result, native)?;
        let inverted = if native == Type::I64 {
            inverted
        } else {
            block.zero_extend(source, inverted, Type::I64)?
        };
        let carry_bit = match direction {
            aarch64_ir::RotateDirection::Left => 0,
            aarch64_ir::RotateDirection::Right => bits - 1,
        };
        let carry = RmifControl::new(((carry_bit + 63) & 63) as u8, 0b0010)
            .unwrap_or_else(|| unreachable!("rotate carry RMIF control is valid"));
        block.rmif_nzcv(source, inverted, carry)?;
        self.cf_inverted = true;

        if count == 1 {
            let shift = match direction {
                aarch64_ir::RotateDirection::Left => bits - 1,
                aarch64_ir::RotateDirection::Right => 1,
            };
            let shift = aarch64_ir::Shift::new(
                aarch64_ir::ShiftType::Lsr,
                u8::try_from(shift).unwrap_or_else(|_| unreachable!("rotate width is bounded")),
            )
            .unwrap_or_else(|| unreachable!("rotate shift is encodable"));
            let overflow = block.xor_shift(source, result, result, native, shift)?;
            let overflow = if native == Type::I64 {
                overflow
            } else {
                block.zero_extend(source, overflow, Type::I64)?
            };
            let bit = match direction {
                aarch64_ir::RotateDirection::Left => 0,
                aarch64_ir::RotateDirection::Right => bits - 2,
            };
            let overflow_control = RmifControl::new(bit as u8, 0b0001)
                .unwrap_or_else(|| unreachable!("rotate overflow RMIF control is valid"));
            block.rmif_nzcv(source, overflow, overflow_control)?;
        }
        self.use_native_recovery();
        Ok(())
    }

    pub(super) fn rotate_variable(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        result: ValueId,
        count: ValueId,
        direction: aarch64_ir::RotateDirection,
    ) -> Result<(), LiftError> {
        // RotateFlags materializes carry in the inverted host representation when
        // count is non-zero. For count zero it intentionally skips the NZCV write,
        // so normalize the existing carry first and keep the metadata consistent.
        self.rectify_carry(block, source, true)?;
        block.rotate_flags(source, result, count, direction)?;
        self.cf_inverted = true;
        self.use_native_recovery();
        Ok(())
    }

    pub(super) fn zero(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        input: ValueId,
    ) -> Result<ValueId, LiftError> {
        let ty = block
            .value_type(input)
            .unwrap_or_else(|| unreachable!("zero idiom input is a valid value"));
        let value = block.sub_with_flags(source, input, input)?;
        let pf = raw_flag_source(block, source, value, ty)?;
        block.store_pf(source, pf)?;
        // XOR/SUB zero idioms expose AF as cleared on real hardware. Store the
        // same raw source as PF so the packed AF bit resolves to zero.
        block.store_af(source, pf)?;
        self.cf_inverted = true;
        self.recovery = RecoveryFlags::Logic {
            value,
            bits: ty.bit_width().unwrap_or(0) as u8,
        };
        Ok(value)
    }

    pub(super) fn pack(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        direction: ValueId,
        system: ValueId,
    ) -> Result<ValueId, LiftError> {
        let nzcv = block.load_nzcv(source)?;
        let pf_raw = block.load_pf(source)?;
        let af_raw = block.load_af(source)?;
        let direction = block.zero_extend(source, direction, Type::I64)?;
        let direction_shift = Shift::new(ShiftType::Lsl, 10)
            .unwrap_or_else(|| unreachable!("direction shift is encodable"));
        let mut word = block.or_shift(source, system, direction, Type::I64, direction_shift)?;
        let reserved = block.immediate(source, Type::I64, 2)?;
        word = block.or(source, word, reserved, Type::I64)?;

        let nz_shift = block.immediate(source, Type::I8, 30)?;
        let nz = block.shift_right(source, nzcv, nz_shift, Type::I32)?;
        let nz_mask = block.immediate(source, Type::I32, 0b11)?;
        let nz = block.and(source, nz, nz_mask, Type::I32)?;
        let nz = block.zero_extend(source, nz, Type::I64)?;
        let nz_shift = Shift::new(ShiftType::Lsl, 6)
            .unwrap_or_else(|| unreachable!("packed N/Z shift is encodable"));
        word = block.or_shift(source, word, nz, Type::I64, nz_shift)?;

        for (source_bit, target_bit, invert) in [(29_u8, 0_u8, self.cf_inverted), (28, 11, false)] {
            let bit = extract_bit(block, source, nzcv, source_bit)?;
            let bit = if invert {
                let one = block.immediate(source, Type::I32, 1)?;
                block.xor(source, bit, one, Type::I32)?
            } else {
                bit
            };
            word = insert_bit(block, source, word, bit, target_bit)?;
        }

        let parity = block.parity(source, pf_raw, ParityControl::new(true, true))?;
        word = insert_bit(block, source, word, parity, 2)?;

        let af = block.xor(source, af_raw, pf_raw, Type::I32)?;
        let af_mask = block.immediate(source, Type::I32, 1 << 4)?;
        let af = block.and(source, af, af_mask, Type::I32)?;
        let af = block.zero_extend(source, af, Type::I64)?;
        block.or(source, word, af, Type::I64).map_err(Into::into)
    }

    pub(super) fn set_carry(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        value: ValueId,
    ) -> Result<(), LiftError> {
        let ty = block
            .value_type(value)
            .ok_or(LiftError::StateInvariant(aarch64_ir::StateSlot::Flags))?;
        let value = raw_byte(block, source, value, ty)?;
        let true_value = block.immediate(source, Type::I32, 1)?;
        block.write_rflags(source, value, true_value, FlagMask::CF)?;
        self.cf_inverted = true;
        self.use_native_recovery();
        Ok(())
    }

    pub(super) fn set_carry_bit_zero(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        value: ValueId,
    ) -> Result<(), LiftError> {
        let ty = block
            .value_type(value)
            .ok_or(LiftError::StateInvariant(aarch64_ir::StateSlot::Flags))?;
        let value = match ty {
            Type::I8 | Type::I16 | Type::I32 => block.zero_extend(source, value, Type::I64)?,
            Type::I64 => value,
            _ => return Err(LiftError::UnsupportedType(ty)),
        };
        let control = RmifControl::new(63, 0b0010)
            .unwrap_or_else(|| unreachable!("bit-zero carry RMIF control is valid"));
        block.rmif_nzcv(source, value, control)?;
        self.cf_inverted = false;
        self.use_native_recovery();
        Ok(())
    }

    pub(super) fn complement_carry(&mut self) -> Result<(), LiftError> {
        self.cf_inverted = !self.cf_inverted;
        self.use_native_recovery();
        Ok(())
    }

    pub(super) fn auxiliary_carry(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
    ) -> Result<ValueId, LiftError> {
        let af = block.load_af(source)?;
        let pf = block.load_pf(source)?;
        let raw = block.xor(source, af, pf, Type::I32)?;
        extract_bit(block, source, raw, 4)
    }

    pub(super) fn load_status_byte(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        byte: ValueId,
    ) -> Result<(), LiftError> {
        let word = block.zero_extend(source, byte, Type::I32)?;
        self.replace_word(
            block,
            source,
            word,
            None,
            FlagMask::ARITHMETIC.without(FlagMask::OF),
        )
    }

    pub(super) fn write_word(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        value: ValueId,
        condition: ValueId,
        mask: FlagMask,
    ) -> Result<(), LiftError> {
        self.replace_word(block, source, value, Some(condition), mask)
    }

    pub(super) fn signed_multiply(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        lhs: ValueId,
        rhs: ValueId,
        low: ValueId,
        ty: Type,
        reproduce_parity: bool,
    ) -> Result<(), LiftError> {
        let overflow = block.signed_mul_rflags(source, lhs, rhs, low)?;
        if reproduce_parity {
            let parity = match ty {
                Type::I8 | Type::I16 => block.zero_extend(source, low, Type::I32)?,
                Type::I32 => low,
                Type::I64 => block.truncate(source, low, Type::I32)?,
                _ => return Err(LiftError::UnsupportedType(ty)),
            };
            let parity = block.parity(source, parity, ParityControl::new(true, false))?;
            block.store_pf(source, parity)?;
        }
        let condition = block.immediate(source, Type::I32, 1)?;
        block.write_rflags(
            source,
            overflow,
            condition,
            FlagMask::CF.union(FlagMask::OF),
        )?;
        self.cf_inverted = true;
        self.recovery = RecoveryFlags::SignedMultiply {
            word: overflow,
            lhs,
            rhs,
            bits: ty.bit_width().unwrap_or(0) as u8,
        };
        Ok(())
    }

    pub(super) fn unsigned_multiply(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        word: ValueId,
        high: ValueId,
    ) -> Result<(), LiftError> {
        let condition = block.immediate(source, Type::I32, 1)?;
        block.write_rflags(source, word, condition, FlagMask::CF.union(FlagMask::OF))?;
        self.cf_inverted = true;
        self.recovery = RecoveryFlags::UnsignedMultiply { word, high };
        Ok(())
    }

    pub(super) fn finish(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
    ) -> Result<(), LiftError> {
        self.rectify_carry(block, source, true)
    }

    pub(super) fn set_native(&mut self, carry_inverted: bool) {
        self.cf_inverted = carry_inverted;
        self.use_native_recovery();
    }

    fn replace_word(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        value: ValueId,
        condition: Option<ValueId>,
        mask: FlagMask,
    ) -> Result<(), LiftError> {
        let unconditional = condition.is_none_or(|condition| block.is_known_nonzero(condition));
        if !unconditional && mask.contains(FlagMask::CF) {
            self.rectify_carry(block, source, true)?;
        }
        let condition = match condition {
            Some(condition) => condition,
            None => block.immediate(source, Type::I32, 1)?,
        };
        block.write_rflags(source, value, condition, mask)?;
        if mask.contains(FlagMask::CF) {
            self.cf_inverted = true;
        }
        self.use_native_recovery();
        Ok(())
    }

    fn ls_condition(condition: ConditionCode) -> NzcvCondition {
        if condition == ConditionCode::BelowOrEqual {
            NzcvCondition::LowerOrSame
        } else {
            NzcvCondition::Higher
        }
    }

    fn with_ls_carry<T>(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        body: impl FnOnce(&mut Self, &mut BlockBuilder<'_>, SourceId) -> Result<T, LiftError>,
    ) -> Result<T, LiftError> {
        let previous = self.cf_inverted;
        self.rectify_carry(block, source, true)?;
        let value = body(self, block, source)?;
        self.rectify_carry(block, source, previous)?;
        Ok(value)
    }

    fn rectify_carry(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        inverted: bool,
    ) -> Result<(), LiftError> {
        if self.cf_inverted != inverted {
            block.carry_invert(source)?;
            self.cf_inverted = inverted;
        }
        Ok(())
    }

    fn preserve_carry(&mut self, native_carry_inverted: bool) {
        self.recovery = match self.recovery {
            RecoveryFlags::Arithmetic {
                operation,
                result,
                rhs,
                bits,
                preserve,
                ..
            } => RecoveryFlags::Arithmetic {
                operation,
                result,
                rhs,
                bits,
                preserve: preserve.union(FlagMask::CF),
                native_carry_inverted,
            },
            _ => RecoveryFlags::Native {
                carry_inverted: native_carry_inverted,
            },
        };
    }

    fn use_native_recovery(&mut self) {
        self.recovery = RecoveryFlags::Native {
            carry_inverted: self.cf_inverted,
        };
    }
}

fn integer_size(ty: Type) -> Result<IntegerSize, LiftError> {
    IntegerSize::from_type(ty).ok_or(LiftError::UnsupportedType(ty))
}

const fn native_type(ty: Type) -> Type {
    match ty {
        Type::I8 | Type::I16 | Type::I32 => Type::I32,
        Type::I64 => Type::I64,
        _ => ty,
    }
}

fn widen(
    block: &mut BlockBuilder<'_>,
    source: SourceId,
    lhs: ValueId,
    rhs: ValueId,
    ty: Type,
) -> Result<(ValueId, ValueId, IntegerSize), LiftError> {
    let size = integer_size(ty)?;
    if matches!(ty, Type::I8 | Type::I16) {
        let lhs = if block.value_type(lhs) == Some(Type::I32) {
            lhs
        } else {
            block.zero_extend(source, lhs, Type::I32)?
        };
        let rhs = if block.value_type(rhs) == Some(Type::I32) {
            rhs
        } else {
            block.zero_extend(source, rhs, Type::I32)?
        };
        Ok((lhs, rhs, size))
    } else {
        Ok((lhs, rhs, size))
    }
}

fn raw_byte(
    block: &mut BlockBuilder<'_>,
    source: SourceId,
    value: ValueId,
    ty: Type,
) -> Result<ValueId, LiftError> {
    match ty {
        Type::I8 | Type::I16 => block
            .zero_extend(source, value, Type::I32)
            .map_err(Into::into),
        Type::I32 => Ok(value),
        Type::I64 => block.truncate(source, value, Type::I32).map_err(Into::into),
        _ => Err(LiftError::UnsupportedType(ty)),
    }
}

fn raw_flag_source(
    block: &mut BlockBuilder<'_>,
    source: SourceId,
    value: ValueId,
    ty: Type,
) -> Result<ValueId, LiftError> {
    if matches!(ty, Type::I8 | Type::I16) && block.value_type(value) == Some(ty) {
        Ok(value)
    } else {
        raw_byte(block, source, value, ty)
    }
}

fn auxiliary_source(
    block: &mut BlockBuilder<'_>,
    source: SourceId,
    lhs: ValueId,
    rhs: ValueId,
    ty: Type,
) -> Result<ValueId, LiftError> {
    for (constant, other) in [(rhs, lhs), (lhs, rhs)] {
        if let Some(value) = block.immediate_value(constant) {
            return if value & (1 << 4) == 0 {
                Ok(other)
            } else {
                block.not(source, other, ty).map_err(Into::into)
            };
        }
    }

    if lhs == rhs {
        block.immediate(source, ty, 0).map_err(Into::into)
    } else {
        block.xor(source, lhs, rhs, ty).map_err(Into::into)
    }
}

fn extract_bit(
    block: &mut BlockBuilder<'_>,
    source: SourceId,
    value: ValueId,
    bit: u8,
) -> Result<ValueId, LiftError> {
    let shift = block.immediate(source, Type::I8, u64::from(bit))?;
    let value = block.shift_right(source, value, shift, Type::I32)?;
    let one = block.immediate(source, Type::I32, 1)?;
    block.and(source, value, one, Type::I32).map_err(Into::into)
}

fn insert_bit(
    block: &mut BlockBuilder<'_>,
    source: SourceId,
    word: ValueId,
    bit: ValueId,
    offset: u8,
) -> Result<ValueId, LiftError> {
    let bit = block.zero_extend(source, bit, Type::I64)?;
    let shift = Shift::new(ShiftType::Lsl, offset)
        .unwrap_or_else(|| unreachable!("packed flag shift is encodable"));
    block
        .or_shift(source, word, bit, Type::I64, shift)
        .map_err(Into::into)
}
