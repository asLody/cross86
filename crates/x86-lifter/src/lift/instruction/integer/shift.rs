use aarch64_ir::{ConditionCode, RotateDirection, ShiftType, Type, ValueId};
use iced_x86::{OpKind, Register};

use crate::{LiftError, RotateSem, ShiftSem, lift::context::LiftCtx};

#[derive(Copy, Clone)]
struct MaskedCount {
    raw: ValueId,
    effective: ValueId,
    masked: ValueId,
    active: Option<ValueId>,
    immediate: Option<u8>,
}

impl LiftCtx<'_, '_> {
    /// Complete a zero-effective-count shift, rotate, or double shift.
    ///
    /// x86 still performs the architectural destination write at count zero:
    /// memory destinations take the full read-modify-write access (verified on
    /// real hardware: read-only destinations fault), and 32-bit register
    /// destinations still write back and zero-extend. Only the value and flags
    /// are unaffected, so the unchanged input is written through the normal
    /// destination path.
    fn write_zero_count(
        &mut self,
        dst: crate::lift::operand::Destination,
        input: ValueId,
    ) -> Result<(), LiftError> {
        dst.write(self, input)
    }

    pub(in crate::lift::instruction) fn shift(&mut self, op: ShiftSem) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let dst = self.destination(0)?;
        let bits = dst.ty().bit_width().ok_or(LiftError::UnsupportedOperand {
            ip: self.inst.ip(),
            operand: 0,
        })?;
        let mask = if bits == 64 { 0x3f } else { 0x1f };
        let input = dst.read(self)?;
        let Some(MaskedCount {
            raw: shift_count,
            effective: _count,
            masked: flag_count,
            active,
            immediate,
        }) = self.masked_count(1, mask, mask)?
        else {
            self.write_zero_count(dst, input)?;
            return Ok(());
        };
        let shift = match op {
            ShiftSem::Left => ShiftType::Lsl,
            ShiftSem::Right => ShiftType::Lsr,
            ShiftSem::RightSigned => ShiftType::Asr,
        };
        let value = match shift {
            ShiftType::Lsl => self
                .block
                .shift_left(self.source, input, shift_count, dst.ty())?,
            ShiftType::Lsr => self
                .block
                .shift_right(self.source, input, shift_count, dst.ty())?,
            ShiftType::Asr => {
                self.block
                    .shift_right_signed(self.source, input, shift_count, dst.ty())?
            }
            ShiftType::Ror => unreachable!("x86 scalar shifts do not rotate"),
        };
        dst.write_rmw(self, value)?;
        if let Some(count) = immediate {
            return self.state.flags_mut().shift_immediate(
                self.block,
                self.source,
                input,
                value,
                dst.ty(),
                shift,
                count,
            );
        }
        self.state.flags_mut().shift_variable(
            self.block,
            self.source,
            input,
            value,
            flag_count,
            shift_count,
            active,
            dst.ty(),
            shift,
        )
    }

    pub(in crate::lift::instruction) fn funnel_shift(
        &mut self,
        op: ShiftSem,
    ) -> Result<(), LiftError> {
        self.require_operands(3)?;
        let dst = self.destination(0)?;
        let bits = dst.ty().bit_width().ok_or(LiftError::UnsupportedOperand {
            ip: self.inst.ip(),
            operand: 0,
        })?;
        let mask = if bits == 64 { 0x3f } else { 0x1f };
        let input = dst.read(self)?;
        let Some(MaskedCount {
            raw,
            effective: count,
            masked: flag_count,
            active,
            ..
        }) = self.masked_count(2, mask, mask)?
        else {
            self.write_zero_count(dst, input)?;
            return Ok(());
        };
        let source = self.read_operand(1, dst.ty())?;
        let (value, zero_count_is_identity) = if bits < 32 {
            let width = self
                .block
                .immediate(self.source, Type::I8, u64::from(bits))?;
            let inverse = self.block.sub(self.source, width, count, Type::I8)?;
            let (low, high) = match op {
                ShiftSem::Left => (
                    self.block.shift_left(self.source, input, count, dst.ty())?,
                    self.block
                        .shift_right(self.source, source, inverse, dst.ty())?,
                ),
                ShiftSem::Right => (
                    self.block
                        .shift_right(self.source, input, count, dst.ty())?,
                    self.block
                        .shift_left(self.source, source, inverse, dst.ty())?,
                ),
                ShiftSem::RightSigned => return self.unsupported(),
            };
            (self.block.or(self.source, low, high, dst.ty())?, false)
        } else {
            let value = match op {
                ShiftSem::Left => {
                    self.block
                        .funnel_shift_left(self.source, input, source, count, dst.ty())?
                }
                ShiftSem::Right => {
                    self.block
                        .funnel_shift_right(self.source, input, source, count, dst.ty())?
                }
                ShiftSem::RightSigned => return self.unsupported(),
            };
            (value, true)
        };
        let value =
            if let Some(active) = active.filter(|_| !zero_count_is_identity && !dst.is_memory()) {
                self.block
                    .select(self.source, active, value, input, dst.ty())?
            } else {
                value
            };
        let direction = match op {
            ShiftSem::Left => ShiftType::Lsl,
            ShiftSem::Right => ShiftType::Lsr,
            ShiftSem::RightSigned => unreachable!(),
        };
        dst.write_rmw(self, value)?;
        self.state.flags_mut().shift_variable(
            self.block,
            self.source,
            input,
            value,
            flag_count,
            raw,
            active,
            dst.ty(),
            direction,
        )
    }

    pub(in crate::lift::instruction) fn rotate(&mut self, op: RotateSem) -> Result<(), LiftError> {
        let direction = match op {
            RotateSem::ThroughCarryLeft => Some(RotateDirection::Left),
            RotateSem::ThroughCarryRight => Some(RotateDirection::Right),
            RotateSem::Left | RotateSem::Right => None,
        };
        if let Some(direction) = direction {
            return self.rotate_carry(direction);
        }

        self.require_operands(2)?;
        let dst = self.destination(0)?;
        let bits = dst.ty().bit_width().ok_or(LiftError::UnsupportedOperand {
            ip: self.inst.ip(),
            operand: 0,
        })?;
        let input = dst.read(self)?;
        let Some(MaskedCount {
            effective: count,
            masked: flag_count,
            active: _,
            immediate,
            ..
        }) = self.masked_count(1, if bits == 64 { 0x3f } else { 0x1f }, u64::from(bits - 1))?
        else {
            self.write_zero_count(dst, input)?;
            return Ok(());
        };
        let (value, direction) = match op {
            RotateSem::Left => (
                self.block
                    .rotate_left(self.source, input, count, dst.ty())?,
                RotateDirection::Left,
            ),
            RotateSem::Right => (
                self.block
                    .rotate_right(self.source, input, count, dst.ty())?,
                RotateDirection::Right,
            ),
            RotateSem::ThroughCarryLeft | RotateSem::ThroughCarryRight => unreachable!(),
        };
        dst.write_rmw(self, value)?;
        if let Some(count) = immediate {
            self.state.flags_mut().rotate_immediate(
                self.block,
                self.source,
                value,
                dst.ty(),
                direction,
                count,
            )
        } else {
            self.state.flags_mut().rotate_variable(
                self.block,
                self.source,
                value,
                flag_count,
                direction,
            )
        }
    }

    fn rotate_carry(&mut self, direction: RotateDirection) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let dst = self.destination(0)?;
        let ty = dst.ty();
        let bits = ty.bit_width().ok_or(LiftError::UnsupportedOperand {
            ip: self.inst.ip(),
            operand: 0,
        })? as u8;
        let input = dst.read(self)?;
        let Some(MaskedCount {
            effective: count,
            active,
            ..
        }) = self.rotate_carry_count(1, bits)?
        else {
            self.write_zero_count(dst, input)?;
            return Ok(());
        };

        let carry =
            self.state
                .flags_mut()
                .condition(self.block, self.source, ConditionCode::Below)?;
        let results =
            self.block
                .rotate_through_carry(self.source, input, count, carry, direction)?;
        let value = results[0];
        dst.write_rmw(self, value)?;

        let condition = match active {
            Some(condition) => condition,
            None => self.block.immediate(self.source, Type::I32, 1)?,
        };
        self.state.flags_mut().write_word(
            self.block,
            self.source,
            results[1],
            condition,
            aarch64_ir::FlagMask::CF.union(aarch64_ir::FlagMask::OF),
        )
    }

    fn rotate_carry_count(
        &mut self,
        operand: u32,
        bits: u8,
    ) -> Result<Option<MaskedCount>, LiftError> {
        let mask = if bits == 64 { 0x3f } else { 0x1f };
        match self.inst.op_kind(operand) {
            OpKind::Immediate8 | OpKind::Immediate8_2nd => {
                let masked = self.inst.immediate(operand) as u8 & mask;
                let effective = if bits < 32 {
                    masked % (bits + 1)
                } else {
                    masked
                };
                if effective == 0 {
                    return Ok(None);
                }
                let count = self
                    .block
                    .immediate(self.source, Type::I8, u64::from(effective))?;
                Ok(Some(MaskedCount {
                    raw: count,
                    effective: count,
                    masked: count,
                    active: None,
                    immediate: Some(effective),
                }))
            }
            OpKind::Register if self.inst.op_register(operand) == Register::CL => {
                let raw = self.read_operand(operand, Type::I8)?;
                let mask = self
                    .block
                    .immediate(self.source, Type::I8, u64::from(mask))?;
                let masked = self.block.and(self.source, raw, mask, Type::I8)?;
                let effective = if bits < 32 {
                    let masked = self.block.zero_extend(self.source, masked, Type::I32)?;
                    let cycle =
                        self.block
                            .immediate(self.source, Type::I32, u64::from(bits + 1))?;
                    let remainder = self
                        .block
                        .unsigned_divide(self.source, masked, cycle, [Type::I32; 2])?
                        .into_array()[1];
                    self.block.truncate(self.source, remainder, Type::I8)?
                } else {
                    masked
                };
                let zero = self.block.immediate(self.source, Type::I8, 0)?;
                let active = self.icmp(effective, zero, aarch64_ir::NzcvCondition::NotEqual)?;
                Ok(Some(MaskedCount {
                    raw,
                    effective,
                    masked,
                    active: Some(active),
                    immediate: None,
                }))
            }
            _ => self.unsupported_operand(operand),
        }
    }

    fn masked_count(
        &mut self,
        operand: u32,
        active_mask: u64,
        value_mask: u64,
    ) -> Result<Option<MaskedCount>, LiftError> {
        match self.inst.op_kind(operand) {
            OpKind::Immediate8 | OpKind::Immediate8_2nd => {
                let active_count = self.inst.immediate(operand) & active_mask;
                if active_count == 0 {
                    return Ok(None);
                }
                let count =
                    self.block
                        .immediate(self.source, Type::I8, active_count & value_mask)?;
                Ok(Some(MaskedCount {
                    raw: count,
                    effective: count,
                    masked: count,
                    active: None,
                    immediate: Some(active_count as u8),
                }))
            }
            OpKind::Register if self.inst.op_register(operand) == Register::CL => {
                let raw = self.read_operand(operand, Type::I8)?;
                let same_mask = value_mask == active_mask;
                let mask = self.block.immediate(self.source, Type::I8, active_mask)?;
                let active_count = self.block.and(self.source, raw, mask, Type::I8)?;
                let zero = self.block.immediate(self.source, Type::I8, 0)?;
                let active = self.icmp(active_count, zero, aarch64_ir::NzcvCondition::NotEqual)?;
                let value = if same_mask {
                    active_count
                } else {
                    let value_mask = self.block.immediate(self.source, Type::I8, value_mask)?;
                    self.block
                        .and(self.source, active_count, value_mask, Type::I8)?
                };
                Ok(Some(MaskedCount {
                    raw,
                    effective: value,
                    masked: active_count,
                    active: Some(active),
                    immediate: None,
                }))
            }
            _ => self.unsupported_operand(operand),
        }
    }
}
