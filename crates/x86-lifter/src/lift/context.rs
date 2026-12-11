use aarch64_ir::{ConditionCode, GuestMode, MemoryOrder, SourceId, Type, ValueId};
use iced_x86::{EncodingKind, Instruction, Register};

use crate::{LiftError, gpr::GprView, vector::VectorView};

use super::{BlockBuilder, LiftOptions, SoftwareInterruptAbi, state::GuestState};

macro_rules! forward_flag_ops {
    ($(
        fn $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $result:ty => $target:ident;
    )*) => {
        $(
            pub(super) fn $name(&mut self, $($arg: $ty),*) -> Result<$result, LiftError> {
                self.state
                    .flags_mut()
                    .$target(self.block, self.source, $($arg),*)
            }
        )*
    };
}

pub(super) struct LiftCtx<'a, 'ir> {
    pub(super) block: &'a mut BlockBuilder<'ir>,
    pub(super) state: &'a mut GuestState,
    pub(super) inst: &'a Instruction,
    pub(super) source: SourceId,
    pub(super) mode: GuestMode,
    pub(super) order: MemoryOrder,
    pub(super) relax_stack_memory: bool,
    pub(super) software_interrupt_abi: SoftwareInterruptAbi,
    pub(super) processor_id: u32,
    pub(super) precise_faults: bool,
    pub(super) reproduce_imul_parity: bool,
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
            relax_stack_memory: options.relax_stack_memory,
            software_interrupt_abi: options.software_interrupt_abi,
            processor_id: options.processor_id,
            precise_faults: options.precise_faults,
            reproduce_imul_parity: options.reproduce_imul_parity,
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

    forward_flag_ops! {
        fn flag_condition(condition: ConditionCode) -> ValueId => condition;
        fn add_with_flags(lhs: ValueId, rhs: ValueId, ty: Type) -> ValueId => add;
        fn sub_with_flags(lhs: ValueId, rhs: ValueId, ty: Type) -> ValueId => sub;
        fn compare_flags(lhs: ValueId, rhs: ValueId, ty: Type) -> () => compare;
        fn neg_with_flags(input: ValueId, ty: Type) -> ValueId => neg;
        fn add_result_flags(lhs: ValueId, rhs: ValueId, result: ValueId, ty: Type) -> () => add_result;
        fn sub_result_flags(lhs: ValueId, rhs: ValueId, result: ValueId, ty: Type) -> () => sub_result;
        fn neg_result_flags(input: ValueId, result: ValueId, ty: Type) -> () => neg_result;
        fn increment(input: ValueId, one: ValueId, ty: Type) -> ValueId => increment;
        fn decrement(input: ValueId, one: ValueId, ty: Type) -> ValueId => decrement;
        fn increment_result_flags(input: ValueId, one: ValueId, result: ValueId, ty: Type) -> () => increment_result;
        fn decrement_result_flags(input: ValueId, one: ValueId, result: ValueId, ty: Type) -> () => decrement_result;
        fn adc_with_flags(lhs: ValueId, rhs: ValueId, ty: Type) -> ValueId => adc;
        fn sbb_with_flags(lhs: ValueId, rhs: ValueId, ty: Type) -> ValueId => sbb;
        fn adc_value(lhs: ValueId, rhs: ValueId) -> ValueId => adc_value;
        fn sbb_value(lhs: ValueId, rhs: ValueId) -> ValueId => sbb_value;
        fn adc_result_flags(lhs: ValueId, rhs: ValueId, result: ValueId, ty: Type) -> () => adc_result;
        fn sbb_result_flags(lhs: ValueId, rhs: ValueId, result: ValueId, ty: Type) -> () => sbb_result;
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

    forward_flag_ops! {
        fn logic_flags(value: ValueId, ty: Type) -> () => logic;
        fn count_zero_flags(value: ValueId, ty: Type) -> () => count_zeros;
        fn bzhi_flags(result: ValueId, index: ValueId, carry: ValueId, ty: Type) -> () => bzhi;
        fn zero_with_flags(input: ValueId) -> ValueId => zero;
        fn packed_flags(direction: ValueId, system: ValueId) -> ValueId => pack;
        fn write_carry(value: ValueId) -> () => set_carry;
        fn write_carry_bit_zero(value: ValueId) -> () => set_carry_bit_zero;
        fn auxiliary_carry() -> ValueId => auxiliary_carry;
        fn load_status_byte(value: ValueId) -> () => load_status_byte;
        fn write_rflags(value: ValueId, condition: ValueId, mask: aarch64_ir::FlagMask) -> () => write_word;
    }

    pub(super) fn invert_carry(&mut self) -> Result<(), LiftError> {
        self.state.flags_mut().complement_carry()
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
            self.reproduce_imul_parity,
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
