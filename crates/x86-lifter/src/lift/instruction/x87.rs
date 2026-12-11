use aarch64_ir::{
    AccessSize, ConditionCode, FlagMask, FpCompareKind, ScalarF64ToIntOp, ScalarF64UnaryOp, Type,
    ValueId, X87BinaryKind, X87BinaryOp, X87CompareOp, X87CompareValueOp, X87ComplexOp,
    X87Constant, X87FloatStoreOp, X87IntegerStoreOp, X87PopCount, X87StackFault, X87StackIndex,
    X87StackOp, X87StoreOp, X87UnaryOp,
};
use iced_x86::{Mnemonic, OpKind};

use crate::{
    LiftError, X87BinarySem, X87CompareSem, X87IntegerStoreSem, X87LoadSem, X87StackSem,
    X87StatusCompareSem, X87StoreSem, X87UnarySem,
};

use super::super::context::LiftCtx;
use super::super::x87_window::{X87SlotVal, X87VirtualStack};

impl LiftCtx<'_, '_> {
    pub(super) fn clear_mmx_state(&mut self) -> Result<(), LiftError> {
        self.require_operands(0)?;
        self.block.x87_clear_tags(self.source)?;
        Ok(())
    }

    pub(super) fn x87_load(&mut self, operation: X87LoadSem) -> Result<(), LiftError> {
        if self.state.x87_stack().is_active() {
            let ext80 = self.state.x87_stack().is_extended();
            match operation {
                X87LoadSem::Float32 => {
                    self.require_operands(1)?;
                    let value = self.read_operand(0, Type::F32)?;
                    let value = self.block.f32_to_f64(self.source, value)?;
                    self.state.x87_stack_mut().push_slot(X87SlotVal::F64 {
                        value,
                        from_f32: ext80,
                    });
                    return Ok(());
                }
                X87LoadSem::Float64 => {
                    self.require_operands(1)?;
                    let value = self.read_operand(0, Type::F64)?;
                    self.state.x87_stack_mut().push(value);
                    return Ok(());
                }
                X87LoadSem::Stack => {
                    self.require_operands(1)?;
                    if self.inst.op_kind(0) != OpKind::Register {
                        return self.unsupported_operand(0);
                    }
                    let register = self.inst.op_register(0);
                    if !register.is_st() || register.number() >= 8 {
                        return self.unsupported_operand(0);
                    }
                    let value = self.state.x87_stack_mut().read_slot(
                        self.block,
                        self.source,
                        register.number() as u8,
                    )?;
                    self.state.x87_stack_mut().push_slot(value);
                    return Ok(());
                }
                X87LoadSem::Zero | X87LoadSem::One => {
                    self.require_operands(0)?;
                    let value = self
                        .block
                        .scalar_f64_const(self.source, x87_constant(operation))?;
                    self.state.x87_stack_mut().push_slot(X87SlotVal::F64 {
                        value,
                        from_f32: ext80,
                    });
                    return Ok(());
                }
                X87LoadSem::Log2Ten
                | X87LoadSem::Log2E
                | X87LoadSem::Pi
                | X87LoadSem::Log10Two
                | X87LoadSem::LnTwo => {
                    self.require_operands(0)?;
                    if ext80 {
                        let value = self
                            .block
                            .ext80_const(self.source, x87_constant(operation))?;
                        self.state
                            .x87_stack_mut()
                            .push_slot(X87SlotVal::Ext80(value));
                    } else {
                        let value = self
                            .block
                            .scalar_f64_const(self.source, x87_constant(operation))?;
                        self.state.x87_stack_mut().push(value);
                    }
                    return Ok(());
                }
                X87LoadSem::Float80 | X87LoadSem::PackedBcd => {}
            }
        }
        match operation {
            X87LoadSem::Float32 => {
                self.require_operands(1)?;
                let value = self.read_operand(0, Type::F32)?;
                self.block.x87_push(self.source, value)?;
            }
            X87LoadSem::Float64 => {
                self.require_operands(1)?;
                let value = self.read_operand(0, Type::F64)?;
                self.block.x87_push(self.source, value)?;
            }
            X87LoadSem::Float80 => {
                self.require_operands(1)?;
                let address = self.effective_address(0)?;
                self.block.x87_load_extended(self.source, address)?;
            }
            X87LoadSem::PackedBcd => {
                self.require_operands(1)?;
                let address = self.effective_address(0)?;
                self.block.x87_load_packed_bcd(self.source, address)?;
            }
            X87LoadSem::Stack => {
                self.require_operands(1)?;
                if self.inst.op_kind(0) != OpKind::Register {
                    return self.unsupported_operand(0);
                }
                let register = self.inst.op_register(0);
                if !register.is_st() {
                    return self.unsupported_operand(0);
                }
                let Some(index) = X87StackIndex::new(register.number() as u8) else {
                    return self.unsupported_operand(0);
                };
                self.block.x87_copy_push(self.source, index)?;
            }
            X87LoadSem::Zero
            | X87LoadSem::One
            | X87LoadSem::Log2Ten
            | X87LoadSem::Log2E
            | X87LoadSem::Pi
            | X87LoadSem::Log10Two
            | X87LoadSem::LnTwo => {
                self.require_operands(0)?;
                self.block
                    .x87_push_constant(self.source, x87_constant(operation))?;
            }
        }
        Ok(())
    }

    pub(super) fn x87_load_integer(&mut self) -> Result<(), LiftError> {
        let (value, size) = self.read_x87_integer(true)?;
        if self.state.x87_stack().is_active() {
            if self.state.x87_stack().is_extended() && size == AccessSize::Qword {
                let value = self.block.i64_to_ext80(self.source, value)?;
                self.state
                    .x87_stack_mut()
                    .push_slot(X87SlotVal::Ext80(value));
            } else {
                let value = self.block.i64_to_f64(self.source, value)?;
                self.state.x87_stack_mut().push(value);
            }
            return Ok(());
        }
        self.block.x87_load_integer(self.source, value, size)?;
        Ok(())
    }

    pub(super) fn x87_binary(&mut self, operation: X87BinarySem) -> Result<(), LiftError> {
        let (kind, reverse) = x87_binary_kind(operation);
        let pop_count = if matches!(
            self.inst.mnemonic(),
            Mnemonic::Faddp
                | Mnemonic::Fmulp
                | Mnemonic::Fsubp
                | Mnemonic::Fsubrp
                | Mnemonic::Fdivp
                | Mnemonic::Fdivrp
        ) {
            X87PopCount::One
        } else {
            X87PopCount::None
        };
        if self.state.x87_stack().is_active() {
            let ext80 = self.state.x87_stack().is_extended();
            let (dst, lhs, rhs) = match self.inst.op_count() {
                1 if self.inst.op_kind(0) == OpKind::Memory => {
                    let ty = match self.inst.memory_size().size() {
                        4 => Type::F32,
                        8 => Type::F64,
                        _ => return self.unsupported_operand(0),
                    };
                    let rhs_raw = self.read_operand(0, ty)?;
                    let rhs = if ty == Type::F32 {
                        let v = self.block.f32_to_f64(self.source, rhs_raw)?;
                        X87SlotVal::F64 {
                            value: v,
                            from_f32: ext80,
                        }
                    } else {
                        X87SlotVal::F64 {
                            value: rhs_raw,
                            from_f32: false,
                        }
                    };
                    let lhs = self
                        .state
                        .x87_stack_mut()
                        .read_slot(self.block, self.source, 0)?;
                    (0_u8, lhs, rhs)
                }
                2 if self.inst.op_kind(0) == OpKind::Register
                    && self.inst.op_kind(1) == OpKind::Register
                    && self.inst.op_register(0).is_st()
                    && self.inst.op_register(1).is_st() =>
                {
                    let dst = self.inst.op_register(0).number();
                    let src = self.inst.op_register(1).number();
                    if dst >= 8 {
                        return self.unsupported_operand(0);
                    }
                    if src >= 8 {
                        return self.unsupported_operand(1);
                    }
                    let lhs = self
                        .state
                        .x87_stack_mut()
                        .read_slot(self.block, self.source, dst as u8)?;
                    let rhs = if src == dst {
                        lhs
                    } else {
                        self.state
                            .x87_stack_mut()
                            .read_slot(self.block, self.source, src as u8)?
                    };
                    (dst as u8, lhs, rhs)
                }
                _ => return self.unsupported(),
            };
            let (a, b) = if reverse { (rhs, lhs) } else { (lhs, rhs) };
            let result = if !ext80 {
                let (X87SlotVal::F64 { value: av, .. }, X87SlotVal::F64 { value: bv, .. }) = (a, b)
                else {
                    unreachable!()
                };
                X87SlotVal::F64 {
                    value: self.block.scalar_f64_binary(self.source, av, bv, kind)?,
                    from_f32: false,
                }
            } else {
                let both_f32 = matches!(
                    (a, b),
                    (
                        X87SlotVal::F64 { from_f32: true, .. },
                        X87SlotVal::F64 { from_f32: true, .. }
                    )
                );
                let result_feeds_fstp_m32 = self.state.x87_stack().next_is_fstp_m32()
                    && ((dst == 0 && pop_count == X87PopCount::None)
                        || (dst == 1 && pop_count == X87PopCount::One));
                if both_f32 && (kind == X87BinaryKind::Multiply || result_feeds_fstp_m32) {
                    let (X87SlotVal::F64 { value: av, .. }, X87SlotVal::F64 { value: bv, .. }) =
                        (a, b)
                    else {
                        unreachable!()
                    };
                    let raw = self.block.scalar_f64_binary(self.source, av, bv, kind)?;
                    let fixed = self.block.scalar_f64_fix_nan(self.source, raw, av, bv)?;
                    X87SlotVal::F64 {
                        value: fixed,
                        from_f32: false,
                    }
                } else {
                    let ae = X87VirtualStack::to_ext80(self.block, self.source, a)?;
                    let be = X87VirtualStack::to_ext80(self.block, self.source, b)?;
                    X87SlotVal::Ext80(self.block.ext80_binary(self.source, ae, be, kind)?)
                }
            };
            self.state.x87_stack_mut().write_slot(dst, result);
            if pop_count == X87PopCount::One {
                self.state.x87_stack_mut().pop();
            }
            self.state.x87_stack_mut().mark_clear_c1();
            return Ok(());
        }
        let (target, source_stack, target_value, target_valid, value, valid, source_valid) =
            match self.inst.op_count() {
                1 if self.inst.op_kind(0) == OpKind::Memory => {
                    let ty = match self.inst.memory_size().size() {
                        4 => Type::F32,
                        8 => Type::F64,
                        _ => return self.unsupported_operand(0),
                    };
                    let value = self.read_operand(0, ty)?;
                    let valid = self.block.immediate(self.source, Type::I32, 1)?;
                    let [target_value, target_valid] = self
                        .block
                        .x87_read_stack(self.source, X87StackIndex::TOP)?
                        .into_array();
                    (
                        X87StackIndex::TOP,
                        None,
                        target_value,
                        target_valid,
                        value,
                        valid,
                        true,
                    )
                }
                2 if self.inst.op_kind(0) == OpKind::Register
                    && self.inst.op_kind(1) == OpKind::Register
                    && self.inst.op_register(0).is_st()
                    && self.inst.op_register(1).is_st() =>
                {
                    let Some(target) = X87StackIndex::new(self.inst.op_register(0).number() as u8)
                    else {
                        return self.unsupported_operand(0);
                    };
                    let Some(source) = X87StackIndex::new(self.inst.op_register(1).number() as u8)
                    else {
                        return self.unsupported_operand(1);
                    };
                    let [target_value, target_valid] =
                        self.block.x87_read_stack(self.source, target)?.into_array();
                    let [value, valid] = if source == target {
                        [target_value, target_valid]
                    } else {
                        self.block.x87_read_stack(self.source, source)?.into_array()
                    };
                    (target, Some(source), target_value, target_valid, value, valid, false)
                }
                _ => return self.unsupported(),
            };
        let mut operation = X87BinaryOp::new(kind, target, reverse, pop_count)
            .with_known_validity(false, source_valid);
        if let Some(src_stack) = source_stack {
            operation = operation.with_source_stack(src_stack);
        }
        let _ = self.block.x87_binary_value(
            self.source,
            target_value,
            target_valid,
            value,
            valid,
            operation,
        )?;
        Ok(())
    }

    pub(super) fn x87_integer_binary(&mut self, operation: X87BinarySem) -> Result<(), LiftError> {
        let (value, _) = self.read_x87_integer(false)?;
        let (kind, reverse) = x87_binary_kind(operation);
        if self.state.x87_stack().is_active() {
            if self.state.x87_stack().is_extended() {
                let rhs = self.block.i64_to_ext80(self.source, value)?;
                let lhs = self
                    .state
                    .x87_stack_mut()
                    .read_slot(self.block, self.source, 0)?;
                let lhs = X87VirtualStack::to_ext80(self.block, self.source, lhs)?;
                let (a, b) = if reverse { (rhs, lhs) } else { (lhs, rhs) };
                let result = self.block.ext80_binary(self.source, a, b, kind)?;
                self.state
                    .x87_stack_mut()
                    .write_slot(0, X87SlotVal::Ext80(result));
            } else {
                let rhs = self.block.i64_to_f64(self.source, value)?;
                let lhs = self.state.x87_stack_mut().read(self.block, self.source, 0)?;
                let (a, b) = if reverse { (rhs, lhs) } else { (lhs, rhs) };
                let result = self.block.scalar_f64_binary(self.source, a, b, kind)?;
                self.state.x87_stack_mut().write(0, result);
            }
            self.state.x87_stack_mut().mark_clear_c1();
            return Ok(());
        }
        self.block.x87_binary_integer(
            self.source,
            value,
            X87BinaryOp::new(kind, X87StackIndex::TOP, reverse, X87PopCount::None),
        )?;
        Ok(())
    }

    pub(super) fn x87_compare(&mut self, operation: X87CompareSem) -> Result<(), LiftError> {
        self.require_operands(2)?;
        if self.inst.op_kind(0) != OpKind::Register
            || self.inst.op_kind(1) != OpKind::Register
            || !self.inst.op_register(0).is_st()
            || !self.inst.op_register(1).is_st()
        {
            return self.unsupported_operand(1);
        }
        let Some(source) = X87StackIndex::new(self.inst.op_register(1).number() as u8) else {
            return self.unsupported_operand(1);
        };
        let (kind, pop_count) = match operation {
            X87CompareSem::Quiet => (FpCompareKind::Quiet, X87PopCount::None),
            X87CompareSem::QuietPop => (FpCompareKind::Quiet, X87PopCount::One),
            X87CompareSem::Signaling => (FpCompareKind::Signaling, X87PopCount::None),
            X87CompareSem::SignalingPop => (FpCompareKind::Signaling, X87PopCount::One),
        };
        if self.state.x87_stack().is_active() {
            let lhs = self
                .state
                .x87_stack_mut()
                .read_slot(self.block, self.source, 0)?;
            let rhs = self
                .state
                .x87_stack_mut()
                .read_slot(self.block, self.source, source.get())?;
            let flags = self.compare_virtual_x87(lhs, rhs, kind)?;
            let condition = self.true_condition()?;
            self.write_rflags(flags, condition, FlagMask::ARITHMETIC)?;
            if pop_count == X87PopCount::One {
                self.state.x87_stack_mut().pop();
            }
            self.state.x87_stack_mut().mark_clear_c1();
            return Ok(());
        }
        let flags = self
            .block
            .x87_compare_stack(self.source, X87CompareOp::new(source, kind, pop_count))?;
        let condition = self.true_condition()?;
        self.write_rflags(flags, condition, FlagMask::ARITHMETIC)
    }

    pub(super) fn x87_status_compare(
        &mut self,
        operation: X87StatusCompareSem,
    ) -> Result<(), LiftError> {
        let (kind, pop_count) = match operation {
            X87StatusCompareSem::Quiet => (FpCompareKind::Quiet, X87PopCount::None),
            X87StatusCompareSem::QuietPop => (FpCompareKind::Quiet, X87PopCount::One),
            X87StatusCompareSem::QuietPopTwice => (FpCompareKind::Quiet, X87PopCount::Two),
            X87StatusCompareSem::Signaling => (FpCompareKind::Signaling, X87PopCount::None),
            X87StatusCompareSem::SignalingPop => (FpCompareKind::Signaling, X87PopCount::One),
            X87StatusCompareSem::SignalingPopTwice => (FpCompareKind::Signaling, X87PopCount::Two),
        };
        if self.state.x87_stack().is_active() {
            let rhs = match self.inst.op_count() {
                0 => self
                    .state
                    .x87_stack_mut()
                    .read_slot(self.block, self.source, 1)?,
                1 if self.inst.op_kind(0) == OpKind::Memory => {
                    let ty = match self.inst.memory_size().size() {
                        4 => Type::F32,
                        8 => Type::F64,
                        _ => return self.unsupported_operand(0),
                    };
                    let value = self.read_operand(0, ty)?;
                    let value = if ty == Type::F32 {
                        self.block.f32_to_f64(self.source, value)?
                    } else {
                        value
                    };
                    X87SlotVal::F64 {
                        value,
                        from_f32: false,
                    }
                }
                2 if self.inst.op_kind(0) == OpKind::Register
                    && self.inst.op_kind(1) == OpKind::Register
                    && self.inst.op_register(0).is_st()
                    && self.inst.op_register(1).is_st() =>
                {
                    let src = self.inst.op_register(1).number();
                    if src >= 8 {
                        return self.unsupported_operand(1);
                    }
                    self.state
                        .x87_stack_mut()
                        .read_slot(self.block, self.source, src as u8)?
                }
                _ => return self.unsupported(),
            };
            let lhs = self
                .state
                .x87_stack_mut()
                .read_slot(self.block, self.source, 0)?;
            let flags = self.compare_virtual_x87(lhs, rhs, kind)?;
            self.block.x87_set_condition(self.source, flags)?;
            for _ in 0..pop_count.get() {
                self.state.x87_stack_mut().pop();
            }
            return Ok(());
        }
        let flags = match self.inst.op_count() {
            0 => self.block.x87_compare_stack(
                self.source,
                X87CompareOp::new(X87StackIndex::ST1, kind, pop_count),
            )?,
            1 if self.inst.op_kind(0) == OpKind::Memory => {
                let ty = match self.inst.memory_size().size() {
                    4 => Type::F32,
                    8 => Type::F64,
                    _ => return self.unsupported_operand(0),
                };
                let value = self.read_operand(0, ty)?;
                self.block.x87_compare_value(
                    self.source,
                    value,
                    X87CompareValueOp::new(kind, pop_count),
                )?
            }
            2 if self.inst.op_kind(0) == OpKind::Register
                && self.inst.op_kind(1) == OpKind::Register
                && self.inst.op_register(0).is_st()
                && self.inst.op_register(1).is_st() =>
            {
                let Some(source) = X87StackIndex::new(self.inst.op_register(1).number() as u8)
                else {
                    return self.unsupported_operand(1);
                };
                self.block
                    .x87_compare_stack(self.source, X87CompareOp::new(source, kind, pop_count))?
            }
            _ => return self.unsupported(),
        };
        self.block.x87_set_condition(self.source, flags)?;
        Ok(())
    }

    pub(super) fn x87_integer_status_compare(
        &mut self,
        operation: X87StatusCompareSem,
    ) -> Result<(), LiftError> {
        let pop_count = match operation {
            X87StatusCompareSem::Signaling => X87PopCount::None,
            X87StatusCompareSem::SignalingPop => X87PopCount::One,
            _ => return self.unsupported(),
        };
        let (value, _) = self.read_x87_integer(false)?;
        if self.state.x87_stack().is_active() {
            let rhs = X87SlotVal::F64 {
                value: self.block.i64_to_f64(self.source, value)?,
                from_f32: false,
            };
            let lhs = self
                .state
                .x87_stack_mut()
                .read_slot(self.block, self.source, 0)?;
            let flags = self.compare_virtual_x87(lhs, rhs, FpCompareKind::Signaling)?;
            self.block.x87_set_condition(self.source, flags)?;
            if pop_count == X87PopCount::One {
                self.state.x87_stack_mut().pop();
            }
            return Ok(());
        }
        let flags = self.block.x87_compare_integer(
            self.source,
            value,
            X87CompareValueOp::new(FpCompareKind::Signaling, pop_count),
        )?;
        self.block.x87_set_condition(self.source, flags)?;
        Ok(())
    }

    pub(super) fn x87_store(&mut self, operation: X87StoreSem) -> Result<(), LiftError> {
        self.require_operands(1)?;
        if operation == X87StoreSem::PackedBcd {
            if self.inst.op_kind(0) != OpKind::Memory {
                return self.unsupported_operand(0);
            }
            let address = self.effective_address(0)?;
            self.block.x87_store_packed_bcd(self.source, address)?;
            return Ok(());
        }
        let pop_count = match operation {
            X87StoreSem::Store => X87PopCount::None,
            X87StoreSem::StorePop => X87PopCount::One,
            X87StoreSem::PackedBcd => unreachable!(),
        };
        if self.state.x87_stack().is_active() {
            if self.inst.op_kind(0) == OpKind::Memory {
                match self.inst.memory_size().size() {
                    4 => {
                        let destination = self.destination(0)?;
                        if destination.ty() != Type::I32 {
                            return self.unsupported_operand(0);
                        }
                        let slot = self
                            .state
                            .x87_stack_mut()
                            .read_slot(self.block, self.source, 0)?;
                        let value = match slot {
                            X87SlotVal::F64 { value, .. } => {
                                self.block.f64_to_f32(self.source, value)?
                            }
                            X87SlotVal::Ext80(value) => {
                                self.block.ext80_to_f32(self.source, value)?
                            }
                        };
                        destination.write(self, value)?;
                        if pop_count == X87PopCount::One {
                            self.state.x87_stack_mut().pop();
                        }
                        self.state.x87_stack_mut().mark_clear_c1();
                        return Ok(());
                    }
                    8 => {
                        let destination = self.destination(0)?;
                        if destination.ty() != Type::I64 {
                            return self.unsupported_operand(0);
                        }
                        let slot = self
                            .state
                            .x87_stack_mut()
                            .read_slot(self.block, self.source, 0)?;
                        let value = match slot {
                            X87SlotVal::F64 { value, .. } => value,
                            X87SlotVal::Ext80(value) => {
                                self.block.ext80_to_f64(self.source, value)?
                            }
                        };
                        destination.write(self, value)?;
                        if pop_count == X87PopCount::One {
                            self.state.x87_stack_mut().pop();
                        }
                        self.state.x87_stack_mut().mark_clear_c1();
                        return Ok(());
                    }
                    _ => {}
                }
            } else if self.inst.op_kind(0) == OpKind::Register && self.inst.op_register(0).is_st() {
                let target = self.inst.op_register(0).number();
                if target >= 8 {
                    return self.unsupported_operand(0);
                }
                if target == 0 && pop_count == X87PopCount::One {
                    self.state.x87_stack_mut().pop();
                    self.state.x87_stack_mut().mark_clear_c1();
                    return Ok(());
                }
                let value = self
                    .state
                    .x87_stack_mut()
                    .read_slot(self.block, self.source, 0)?;
                if target != 0 {
                    self.state.x87_stack_mut().write_slot(target as u8, value);
                }
                if pop_count == X87PopCount::One {
                    self.state.x87_stack_mut().pop();
                }
                self.state.x87_stack_mut().mark_clear_c1();
                return Ok(());
            }
        }
        if self.inst.op_kind(0) == OpKind::Memory {
            let address = self.effective_address(0)?;
            match self.inst.memory_size().size() {
                10 => {
                    if pop_count != X87PopCount::One {
                        return self.unsupported_operand(0);
                    }
                    self.block.x87_store_extended(self.source, address)?;
                    return Ok(());
                }
                4 => {
                    let order = self.memory_order_for_operand();
                    self.block.x87_store_memory(
                        self.source,
                        address,
                        X87FloatStoreOp::new(AccessSize::Dword, pop_count, order),
                    )?;
                    return Ok(());
                }
                8 => {
                    let destination = self.destination(0)?;
                    let order = self.memory_order_for_operand();
                    if destination.ty() != Type::I64 {
                        return self.unsupported_operand(0);
                    }
                    let value = self
                        .block
                        .x87_read_stack(self.source, X87StackIndex::TOP)?
                        .into_array()[0];
                    destination.write(self, value)?;
                    self.block.x87_store_memory(
                        self.source,
                        address,
                        X87FloatStoreOp::new(AccessSize::Qword, pop_count, order),
                    )?;
                    return Ok(());
                }
                _ => return self.unsupported_operand(0),
            }
        }
        if self.inst.op_kind(0) != OpKind::Register || !self.inst.op_register(0).is_st() {
            return self.unsupported_operand(0);
        }
        let Some(target) = X87StackIndex::new(self.inst.op_register(0).number() as u8) else {
            return self.unsupported_operand(0);
        };
        let empty_fault = if self.inst.mnemonic() == iced_x86::Mnemonic::Fstpnce {
            X87StackFault::Suppress
        } else {
            X87StackFault::Raise
        };
        self.block
            .x87_store_stack(self.source, X87StoreOp::new(target, pop_count, empty_fault))?;
        Ok(())
    }

    pub(super) fn x87_store_integer(
        &mut self,
        operation: X87IntegerStoreSem,
    ) -> Result<(), LiftError> {
        self.require_operands(1)?;
        if self.inst.op_kind(0) != OpKind::Memory {
            return self.unsupported_operand(0);
        }
        let (ty, size) = x87_integer_type(self.inst.memory_size().size()).ok_or(
            LiftError::UnsupportedOperand {
                ip: self.inst.ip(),
                operand: 0,
            },
        )?;
        let (pop, truncate) = match operation {
            X87IntegerStoreSem::Store => (false, false),
            X87IntegerStoreSem::StorePop => (true, false),
            X87IntegerStoreSem::TruncatePop => (true, true),
        };
        if self.state.x87_stack().is_active() {
            let destination = self.destination(0)?;
            if destination.ty() != ty {
                return self.unsupported_operand(0);
            }
            let Some(conv_op) = ScalarF64ToIntOp::new(size, truncate) else {
                return self.unsupported_operand(0);
            };
            let slot = self
                .state
                .x87_stack_mut()
                .read_slot(self.block, self.source, 0)?;
            let int_value = match slot {
                X87SlotVal::F64 { value, .. } => {
                    self.block.scalar_f64_to_int(self.source, value, ty, conv_op)?
                }
                X87SlotVal::Ext80(value) => {
                    self.block.ext80_to_int(self.source, value, ty, conv_op)?
                }
            };
            destination.write(self, int_value)?;
            if pop {
                self.state.x87_stack_mut().pop();
            }
            self.state.x87_stack_mut().mark_clear_c1();
            return Ok(());
        }
        let address = self.effective_address(0)?;
        let destination = self.destination(0)?;
        if destination.ty() != ty {
            return self.unsupported_operand(0);
        }
        let zero = self.block.immediate(self.source, ty, 0)?;
        destination.write(self, zero)?;
        self.block.x87_store_integer(
            self.source,
            address,
            X87IntegerStoreOp::new(size, pop, truncate),
        )?;
        Ok(())
    }

    pub(super) fn x87_stack(&mut self, operation: X87StackSem) -> Result<(), LiftError> {
        if self.state.x87_stack().is_active() && operation == X87StackSem::Exchange {
            self.require_operands(2)?;
            if self.inst.op_kind(1) != OpKind::Register {
                return self.unsupported_operand(1);
            }
            let register = self.inst.op_register(1);
            if !register.is_st() || register.number() >= 8 {
                return self.unsupported_operand(1);
            }
            let target = register.number() as u8;
            if target != 0 {
                let v0 = self
                    .state
                    .x87_stack_mut()
                    .read_slot(self.block, self.source, 0)?;
                let vi = self
                    .state
                    .x87_stack_mut()
                    .read_slot(self.block, self.source, target)?;
                self.state.x87_stack_mut().write_slot(0, vi);
                self.state.x87_stack_mut().write_slot(target, v0);
            }
            self.state.x87_stack_mut().mark_clear_c1();
            return Ok(());
        }
        let operation = match operation {
            X87StackSem::Exchange | X87StackSem::Free | X87StackSem::FreePop => {
                let operand = u32::from(operation == X87StackSem::Exchange);
                self.require_operands(operand + 1)?;
                if self.inst.op_kind(operand) != OpKind::Register {
                    return self.unsupported_operand(operand);
                }
                let register = self.inst.op_register(operand);
                if !register.is_st() {
                    return self.unsupported_operand(operand);
                }
                let Some(index) = X87StackIndex::new(register.number() as u8) else {
                    return self.unsupported_operand(operand);
                };
                match operation {
                    X87StackSem::Exchange => X87StackOp::exchange(index),
                    X87StackSem::Free => X87StackOp::free(index),
                    X87StackSem::FreePop => X87StackOp::free_pop(index),
                    X87StackSem::Increment | X87StackSem::Decrement => unreachable!(),
                }
            }
            X87StackSem::Increment => {
                self.require_operands(0)?;
                X87StackOp::INCREMENT
            }
            X87StackSem::Decrement => {
                self.require_operands(0)?;
                X87StackOp::DECREMENT
            }
        };
        self.block.x87_stack(self.source, operation)?;
        Ok(())
    }

    pub(super) fn x87_unary(&mut self, operation: X87UnarySem) -> Result<(), LiftError> {
        self.require_operands(0)?;
        if self.state.x87_stack().is_active() {
            let op = match operation {
                X87UnarySem::Negate => ScalarF64UnaryOp::Negate,
                X87UnarySem::Absolute => ScalarF64UnaryOp::Absolute,
            };
            let input = self
                .state
                .x87_stack_mut()
                .read_slot(self.block, self.source, 0)?;
            let result = match input {
                X87SlotVal::F64 { value, from_f32 } => X87SlotVal::F64 {
                    value: self.block.scalar_f64_unary(self.source, value, op)?,
                    from_f32,
                },
                X87SlotVal::Ext80(value) => {
                    X87SlotVal::Ext80(self.block.ext80_unary(self.source, value, op)?)
                }
            };
            self.state.x87_stack_mut().write_slot(0, result);
            self.state.x87_stack_mut().mark_clear_c1();
            return Ok(());
        }
        let operation = match operation {
            X87UnarySem::Negate => X87UnaryOp::Negate,
            X87UnarySem::Absolute => X87UnaryOp::Absolute,
        };
        self.block.x87_unary(self.source, operation)?;
        Ok(())
    }

    pub(super) fn x87_clear_exceptions(&mut self) -> Result<(), LiftError> {
        self.require_operands(0)?;
        self.block.x87_clear_exceptions(self.source)?;
        Ok(())
    }

    pub(super) fn x87_initialize(&mut self) -> Result<(), LiftError> {
        self.require_operands(0)?;
        let control = self.block.immediate(self.source, Type::I16, 0x037f)?;
        self.block.x87_write_control(self.source, control)?;
        self.state.set_committed_x87_control(control);
        self.block.x87_initialize(self.source)?;
        Ok(())
    }

    pub(super) fn x87_conditional_move(
        &mut self,
        condition: ConditionCode,
    ) -> Result<(), LiftError> {
        self.require_operands(2)?;
        if self.inst.op_kind(0) != OpKind::Register
            || self.inst.op_kind(1) != OpKind::Register
            || !self.inst.op_register(0).is_st()
            || self.inst.op_register(0).number() != 0
            || !self.inst.op_register(1).is_st()
        {
            return self.unsupported();
        }
        let Some(source) = X87StackIndex::new(self.inst.op_register(1).number() as u8) else {
            return self.unsupported_operand(1);
        };
        let condition = self.flag_condition(condition)?;
        if self.state.x87_stack().is_active() {
            let current = self
                .state
                .x87_stack_mut()
                .read_slot(self.block, self.source, 0)?;
            let src = self
                .state
                .x87_stack_mut()
                .read_slot(self.block, self.source, source.get())?;
            let result = match (current, src) {
                (
                    X87SlotVal::F64 {
                        value: cur_v,
                        from_f32: cur_f32,
                    },
                    X87SlotVal::F64 {
                        value: src_v,
                        from_f32: src_f32,
                    },
                ) => X87SlotVal::F64 {
                    value: self
                        .block
                        .scalar_f64_select(self.source, condition, src_v, cur_v)?,
                    from_f32: cur_f32 && src_f32,
                },
                (cur_s, src_s) => {
                    let cur_e = X87VirtualStack::to_ext80(self.block, self.source, cur_s)?;
                    let src_e = X87VirtualStack::to_ext80(self.block, self.source, src_s)?;
                    X87SlotVal::Ext80(self.block.ext80_select(
                        self.source,
                        condition,
                        src_e,
                        cur_e,
                    )?)
                }
            };
            self.state.x87_stack_mut().write_slot(0, result);
            self.state.x87_stack_mut().mark_clear_c1();
            return Ok(());
        }
        self.block
            .x87_conditional_move(self.source, condition, source)?;
        Ok(())
    }

    pub(super) fn x87_test(&mut self) -> Result<(), LiftError> {
        self.require_operands(0)?;
        if self.state.x87_stack().is_active() {
            let lhs = self
                .state
                .x87_stack_mut()
                .read_slot(self.block, self.source, 0)?;
            let zero = X87SlotVal::F64 {
                value: self.block.scalar_f64_const(self.source, X87Constant::Zero)?,
                from_f32: false,
            };
            let flags = self.compare_virtual_x87(lhs, zero, FpCompareKind::Signaling)?;
            self.block.x87_set_condition(self.source, flags)?;
            self.state.x87_stack_mut().mark_clear_c1();
            return Ok(());
        }
        let flags = self.block.x87_test(self.source)?;
        self.block.x87_set_condition(self.source, flags)?;
        Ok(())
    }

    pub(super) fn x87_store_status(&mut self) -> Result<(), LiftError> {
        self.require_operands(1)?;
        let destination = self.destination(0)?;
        if destination.ty() != Type::I16 {
            return self.unsupported_operand(0);
        }
        let [status, _] = self.block.x87_read_status(self.source)?.into_array();
        destination.write(self, status)
    }

    pub(in crate::lift) fn x87_pending_exception(&mut self) -> Result<(), LiftError> {
        let [status, active] = self.block.x87_read_status(self.source)?.into_array();
        self.block.x87_check_exceptions(self.source, active)?;
        if self.inst.mnemonic() == Mnemonic::Wait {
            self.state.remember_x87_status(status);
        }
        Ok(())
    }

    pub(super) fn x87_complex(&mut self, operation: X87ComplexOp) -> Result<(), LiftError> {
        self.require_operands(0)?;
        if self.state.x87_stack().is_active() && operation == X87ComplexOp::SquareRoot {
            let ext80 = self.state.x87_stack().is_extended();
            let input = self
                .state
                .x87_stack_mut()
                .read_slot(self.block, self.source, 0)?;
            let result = if !ext80 {
                let X87SlotVal::F64 { value, .. } = input else {
                    unreachable!()
                };
                let raw = self
                    .block
                    .scalar_f64_unary(self.source, value, ScalarF64UnaryOp::Sqrt)?;
                let fixed = self
                    .block
                    .scalar_f64_fix_nan(self.source, raw, value, value)?;
                X87SlotVal::F64 {
                    value: fixed,
                    from_f32: false,
                }
            } else if let X87SlotVal::F64 {
                value,
                from_f32: true,
            } = input
                && self.state.x87_stack().next_is_fstp_m32()
            {
                let raw = self
                    .block
                    .scalar_f64_unary(self.source, value, ScalarF64UnaryOp::Sqrt)?;
                let fixed = self
                    .block
                    .scalar_f64_fix_nan(self.source, raw, value, value)?;
                X87SlotVal::F64 {
                    value: fixed,
                    from_f32: false,
                }
            } else {
                let ie = X87VirtualStack::to_ext80(self.block, self.source, input)?;
                X87SlotVal::Ext80(self.block.ext80_unary(
                    self.source,
                    ie,
                    ScalarF64UnaryOp::Sqrt,
                )?)
            };
            self.state.x87_stack_mut().write_slot(0, result);
            self.state.x87_stack_mut().mark_clear_c1();
            return Ok(());
        }
        self.block.x87_complex(self.source, operation)?;
        Ok(())
    }

    pub(super) fn load_x87_control(&mut self) -> Result<(), LiftError> {
        self.require_operands(1)?;
        let control = self.read_operand(0, Type::I16)?;
        let defined = self.block.immediate(self.source, Type::I16, 0x1f7f)?;
        let control = self.block.and(self.source, control, defined, Type::I16)?;
        let reserved = self.block.immediate(self.source, Type::I16, 0x0040)?;
        let control = self.block.or(self.source, control, reserved, Type::I16)?;
        self.block.x87_write_control(self.source, control)?;
        self.state.set_committed_x87_control(control);
        Ok(())
    }

    pub(super) fn store_x87_control(&mut self) -> Result<(), LiftError> {
        self.require_operands(1)?;
        let destination = self.destination(0)?;
        if !destination.is_memory() || destination.ty() != Type::I16 {
            return self.unsupported_operand(0);
        }
        let control = self.state.x87_control(self.block)?;
        destination.write(self, control)
    }

    pub(super) fn load_x87_environment(&mut self) -> Result<(), LiftError> {
        self.require_operands(1)?;
        if self.inst.op_kind(0) != OpKind::Memory {
            return self.unsupported_operand(0);
        }
        let field_size = x87_environment_field_size(self.inst.memory_size().size()).ok_or(
            LiftError::UnsupportedOperand {
                ip: self.inst.ip(),
                operand: 0,
            },
        )?;
        let address = self.effective_address(0)?;
        let control = self
            .block
            .x87_load_environment(self.source, address, field_size)?;
        self.state.set_committed_x87_control(control);
        Ok(())
    }

    pub(super) fn store_x87_environment(&mut self) -> Result<(), LiftError> {
        self.require_operands(1)?;
        if self.inst.op_kind(0) != OpKind::Memory {
            return self.unsupported_operand(0);
        }
        let field_size = x87_environment_field_size(self.inst.memory_size().size()).ok_or(
            LiftError::UnsupportedOperand {
                ip: self.inst.ip(),
                operand: 0,
            },
        )?;
        let address = self.effective_address(0)?;
        let control = self.state.x87_control(self.block)?;
        let status = match self.state.take_previous_x87_status() {
            Some(status) => status,
            None => {
                let [status, _] = self.block.x87_read_status(self.source)?.into_array();
                status
            }
        };
        let tags = self.block.x87_read_tag_word(self.source)?;
        let zero = self.block.immediate(self.source, Type::I16, 0)?;
        let mut fields = [control, status, tags, zero, zero, zero, zero];
        if field_size == AccessSize::Dword {
            let reserved = self.block.immediate(self.source, Type::I32, 0xffff_0000)?;
            for (index, field) in fields[..3].iter_mut().enumerate() {
                let value = if index == 0 {
                    self.block.register_view(*field, Type::I32)?
                } else {
                    self.block.zero_extend(self.source, *field, Type::I32)?
                };
                *field = self.block.or(self.source, value, reserved, Type::I32)?;
            }
            fields[3] = self.block.immediate(self.source, Type::I32, 0)?;
            fields[4] = fields[3];
            fields[5] = fields[3];
            fields[6] = reserved;
        }
        let paired_tail = field_size == AccessSize::Dword && !self.precise_faults;
        let field_count = if paired_tail { 3 } else { fields.len() };
        for (index, &value) in fields[..field_count].iter().enumerate() {
            let field_address = if index == 0 {
                address
            } else {
                self.offset_address(address, u64::from(field_size.bytes()) * index as u64)?
            };
            let field_address = self.temporal_address_mode(field_address, field_size)?;
            self.block.store_mem(
                self.source,
                value,
                field_address.base,
                field_address.index,
                field_address.operand,
            )?;
        }
        if paired_tail {
            for (offset, bits) in [(12, 0), (20, 0xffff_0000_0000_0000)] {
                let value = self.block.immediate(self.source, Type::I64, bits)?;
                let field_address = self.offset_address(address, offset)?;
                let field_address = self.temporal_address_mode(field_address, AccessSize::Qword)?;
                self.block.store_mem(
                    self.source,
                    value,
                    field_address.base,
                    field_address.index,
                    field_address.operand,
                )?;
            }
        }

        let control = self.state.x87_control(self.block)?;
        let exception_masks = self.block.immediate(self.source, Type::I16, 0x003f)?;
        let control = self
            .block
            .or(self.source, control, exception_masks, Type::I16)?;
        self.block.x87_write_control(self.source, control)?;
        self.state.set_committed_x87_control(control);
        Ok(())
    }

    fn compare_virtual_x87(
        &mut self,
        lhs: X87SlotVal,
        rhs: X87SlotVal,
        kind: FpCompareKind,
    ) -> Result<ValueId, LiftError> {
        match (lhs, rhs) {
            (X87SlotVal::F64 { value: lv, .. }, X87SlotVal::F64 { value: rv, .. }) => {
                Ok(self.block.scalar_f64_compare(self.source, lv, rv, kind)?)
            }
            (ls, rs) => {
                let le = X87VirtualStack::to_ext80(self.block, self.source, ls)?;
                let re = X87VirtualStack::to_ext80(self.block, self.source, rs)?;
                Ok(self.block.ext80_compare(self.source, le, re, kind)?)
            }
        }
    }

    fn read_x87_integer(&mut self, allow_qword: bool) -> Result<(ValueId, AccessSize), LiftError> {
        self.require_operands(1)?;
        if self.inst.op_kind(0) != OpKind::Memory {
            return self.unsupported_operand(0);
        }
        let (ty, size) = x87_integer_type(self.inst.memory_size().size())
            .filter(|(_, size)| allow_qword || *size != AccessSize::Qword)
            .ok_or(LiftError::UnsupportedOperand {
                ip: self.inst.ip(),
                operand: 0,
            })?;
        let value = self.read_operand(0, ty)?;
        let value = if ty == Type::I64 {
            value
        } else {
            self.block.sign_extend(self.source, value, Type::I64)?
        };
        Ok((value, size))
    }
}

const fn x87_environment_field_size(bytes: usize) -> Option<AccessSize> {
    match bytes {
        14 => Some(AccessSize::Word),
        28 => Some(AccessSize::Dword),
        _ => None,
    }
}

const fn x87_constant(operation: X87LoadSem) -> X87Constant {
    match operation {
        X87LoadSem::Zero => X87Constant::Zero,
        X87LoadSem::One => X87Constant::One,
        X87LoadSem::Log2Ten => X87Constant::Log2Ten,
        X87LoadSem::Log2E => X87Constant::Log2E,
        X87LoadSem::Pi => X87Constant::Pi,
        X87LoadSem::Log10Two => X87Constant::Log10Two,
        X87LoadSem::LnTwo => X87Constant::LnTwo,
        X87LoadSem::Float32
        | X87LoadSem::Float64
        | X87LoadSem::Float80
        | X87LoadSem::PackedBcd
        | X87LoadSem::Stack => unreachable!(),
    }
}

const fn x87_integer_type(bytes: usize) -> Option<(Type, AccessSize)> {
    match bytes {
        2 => Some((Type::I16, AccessSize::Word)),
        4 => Some((Type::I32, AccessSize::Dword)),
        8 => Some((Type::I64, AccessSize::Qword)),
        _ => None,
    }
}

const fn x87_binary_kind(operation: X87BinarySem) -> (X87BinaryKind, bool) {
    match operation {
        X87BinarySem::Add => (X87BinaryKind::Add, false),
        X87BinarySem::Multiply => (X87BinaryKind::Multiply, false),
        X87BinarySem::Subtract => (X87BinaryKind::Subtract, false),
        X87BinarySem::SubtractReverse => (X87BinaryKind::Subtract, true),
        X87BinarySem::Divide => (X87BinaryKind::Divide, false),
        X87BinarySem::DivideReverse => (X87BinaryKind::Divide, true),
    }
}
