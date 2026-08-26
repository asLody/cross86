use aarch64_ir::{ConditionCode, GuestMode, MemoryOrder, SourceId, Type, ValueId};
use iced_x86::{EncodingKind, Instruction, Register};

use crate::{LiftError, gpr::GprView, vector::VectorView};

use super::{BlockBuilder, LiftOptions, state::GuestState};

pub(super) struct LiftCtx<'a, 'ir> {
    pub(super) block: &'a mut BlockBuilder<'ir>,
    pub(super) state: &'a mut GuestState,
    pub(super) inst: &'a Instruction,
    pub(super) source: SourceId,
    pub(super) mode: GuestMode,
    pub(super) order: MemoryOrder,
    pub(super) processor_id: u32,
    pub(super) precise_faults: bool,
    pub(super) fault_noncanonical_addresses: bool,
    pub(super) observed_imul_parity: bool,
    pub(super) deliver_pending_x87_exceptions: bool,
    pub(super) strict_simd_alignment: bool,
}

impl<'a, 'ir> LiftCtx<'a, 'ir> {
    pub(super) fn new(
        block: &'a mut BlockBuilder<'ir>,
        state: &'a mut GuestState,
        inst: &'a Instruction,
        source: SourceId,
        mode: GuestMode,
        options: LiftOptions,
    ) -> Self {
        Self {
            block,
            state,
            inst,
            source,
            mode,
            order: options.memory_order,
            processor_id: options.processor_id,
            precise_faults: options.precise_faults,
            fault_noncanonical_addresses: options.fault_noncanonical_addresses,
            observed_imul_parity: options.observed_imul_parity,
            deliver_pending_x87_exceptions: options.deliver_pending_x87_exceptions,
            strict_simd_alignment: options.strict_simd_alignment,
        }
    }

    pub(super) fn require_operands(&self, count: u32) -> Result<(), LiftError> {
        if self.inst.op_count() == count {
            Ok(())
        } else {
            self.unsupported()
        }
    }

    pub(super) fn unsupported<T>(&self) -> Result<T, LiftError> {
        Err(LiftError::UnsupportedInstruction {
            ip: self.inst.ip(),
            code: self.inst.code(),
        })
    }

    pub(super) fn unsupported_operand<T>(&self, operand: u32) -> Result<T, LiftError> {
        Err(LiftError::UnsupportedOperand {
            ip: self.inst.ip(),
            operand,
        })
    }

    pub(super) fn write_vector(
        &mut self,
        view: VectorView,
        value: ValueId,
    ) -> Result<(), LiftError> {
        self.state.write_vector(self.block, view, value)?;
        if self.inst.encoding() == EncodingKind::VEX {
            if self.block.is_vector_zero(value) {
                self.state.write_zero_ymm_high(self.block, view, value)?;
            } else {
                self.state.zero_ymm_high(self.block, self.source, view)?;
            }
        }
        Ok(())
    }

    pub(super) fn zero_vector(&mut self) -> Result<ValueId, LiftError> {
        self.state.zero_vector(self.block, self.source)
    }

    pub(super) fn flag_condition(
        &mut self,
        condition: ConditionCode,
    ) -> Result<ValueId, LiftError> {
        self.state
            .flags_mut()
            .condition(self.block, self.source, condition)
    }

    pub(super) fn add_with_flags(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        self.state
            .flags_mut()
            .add(self.block, self.source, lhs, rhs, ty)
    }

    pub(super) fn sub_with_flags(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        self.state
            .flags_mut()
            .sub(self.block, self.source, lhs, rhs, ty)
    }

    pub(super) fn compare_flags(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        self.state
            .flags_mut()
            .compare(self.block, self.source, lhs, rhs, ty)
    }

    pub(super) fn neg_with_flags(
        &mut self,
        input: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        self.state
            .flags_mut()
            .neg(self.block, self.source, input, ty)
    }

    pub(super) fn add_result_flags(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        self.state
            .flags_mut()
            .add_result(self.block, self.source, lhs, rhs, result, ty)
    }

    pub(super) fn sub_result_flags(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        self.state
            .flags_mut()
            .sub_result(self.block, self.source, lhs, rhs, result, ty)
    }

    pub(super) fn neg_result_flags(
        &mut self,
        input: ValueId,
        result: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        self.state
            .flags_mut()
            .neg_result(self.block, self.source, input, result, ty)
    }

    pub(super) fn increment(
        &mut self,
        input: ValueId,
        one: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        self.state
            .flags_mut()
            .increment(self.block, self.source, input, one, ty)
    }

    pub(super) fn decrement(
        &mut self,
        input: ValueId,
        one: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        self.state
            .flags_mut()
            .decrement(self.block, self.source, input, one, ty)
    }

    pub(super) fn increment_result_flags(
        &mut self,
        input: ValueId,
        one: ValueId,
        result: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        self.state
            .flags_mut()
            .increment_result(self.block, self.source, input, one, result, ty)
    }

    pub(super) fn decrement_result_flags(
        &mut self,
        input: ValueId,
        one: ValueId,
        result: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        self.state
            .flags_mut()
            .decrement_result(self.block, self.source, input, one, result, ty)
    }

    pub(super) fn adc_with_flags(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        self.state
            .flags_mut()
            .adc(self.block, self.source, lhs, rhs, ty)
    }

    pub(super) fn sbb_with_flags(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        self.state
            .flags_mut()
            .sbb(self.block, self.source, lhs, rhs, ty)
    }

    pub(super) fn adc_value(&mut self, lhs: ValueId, rhs: ValueId) -> Result<ValueId, LiftError> {
        self.state
            .flags_mut()
            .adc_value(self.block, self.source, lhs, rhs)
    }

    pub(super) fn sbb_value(&mut self, lhs: ValueId, rhs: ValueId) -> Result<ValueId, LiftError> {
        self.state
            .flags_mut()
            .sbb_value(self.block, self.source, lhs, rhs)
    }

    pub(super) fn adc_result_flags(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        self.state
            .flags_mut()
            .adc_result(self.block, self.source, lhs, rhs, result, ty)
    }

    pub(super) fn sbb_result_flags(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        self.state
            .flags_mut()
            .sbb_result(self.block, self.source, lhs, rhs, result, ty)
    }

    pub(super) fn adx_with_flags(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        ty: Type,
        op: crate::AdxSem,
    ) -> Result<ValueId, LiftError> {
        self.state.flags_mut().adx(
            self.block,
            self.source,
            lhs,
            rhs,
            ty,
            op == crate::AdxSem::Overflow,
        )
    }

    pub(super) fn logic_flags(&mut self, value: ValueId, ty: Type) -> Result<(), LiftError> {
        self.state
            .flags_mut()
            .logic(self.block, self.source, value, ty)
    }

    pub(super) fn count_zero_flags(&mut self, value: ValueId, ty: Type) -> Result<(), LiftError> {
        self.state
            .flags_mut()
            .count_zeros(self.block, self.source, value, ty)
    }

    pub(super) fn bzhi_flags(
        &mut self,
        result: ValueId,
        index: ValueId,
        carry: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        self.state
            .flags_mut()
            .bzhi(self.block, self.source, result, index, carry, ty)
    }

    pub(super) fn zero_with_flags(&mut self, input: ValueId) -> Result<ValueId, LiftError> {
        self.state.flags_mut().zero(self.block, self.source, input)
    }

    pub(super) fn packed_flags(
        &mut self,
        direction: ValueId,
        system: ValueId,
    ) -> Result<ValueId, LiftError> {
        self.state
            .flags_mut()
            .pack(self.block, self.source, direction, system)
    }

    pub(super) fn write_carry(&mut self, value: ValueId) -> Result<(), LiftError> {
        self.state
            .flags_mut()
            .set_carry(self.block, self.source, value)
    }

    pub(super) fn write_carry_bit_zero(&mut self, value: ValueId) -> Result<(), LiftError> {
        self.state
            .flags_mut()
            .set_carry_bit_zero(self.block, self.source, value)
    }

    pub(super) fn invert_carry(&mut self) -> Result<(), LiftError> {
        self.state.flags_mut().complement_carry()
    }

    pub(super) fn auxiliary_carry(&mut self) -> Result<ValueId, LiftError> {
        self.state
            .flags_mut()
            .auxiliary_carry(self.block, self.source)
    }

    pub(super) fn load_status_byte(&mut self, value: ValueId) -> Result<(), LiftError> {
        self.state
            .flags_mut()
            .load_status_byte(self.block, self.source, value)
    }

    pub(super) fn write_rflags(
        &mut self,
        value: ValueId,
        condition: ValueId,
        mask: aarch64_ir::FlagMask,
    ) -> Result<(), LiftError> {
        self.state
            .flags_mut()
            .write_word(self.block, self.source, value, condition, mask)
    }

    pub(super) fn signed_multiply_flags(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        low: ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        self.state.flags_mut().signed_multiply(
            self.block,
            self.source,
            lhs,
            rhs,
            low,
            ty,
            self.observed_imul_parity,
        )
    }

    pub(super) fn unsigned_multiply_flags(
        &mut self,
        word: ValueId,
        high: ValueId,
    ) -> Result<(), LiftError> {
        self.state
            .flags_mut()
            .unsigned_multiply(self.block, self.source, word, high)
    }

    pub(super) fn true_condition(&mut self) -> Result<ValueId, LiftError> {
        self.block
            .immediate(self.source, Type::I32, 1)
            .map_err(Into::into)
    }

    pub(super) fn icmp(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        condition: aarch64_ir::NzcvCondition,
    ) -> Result<ValueId, LiftError> {
        self.block
            .icmp(
                self.source,
                lhs,
                rhs,
                aarch64_ir::NzcvControl::new(condition),
            )
            .map_err(Into::into)
    }

    pub(super) fn gpr(&self, register: Register) -> Result<GprView, LiftError> {
        GprView::from_register(self.mode, register).ok_or(LiftError::UnsupportedInstruction {
            ip: self.inst.ip(),
            code: self.inst.code(),
        })
    }
}
