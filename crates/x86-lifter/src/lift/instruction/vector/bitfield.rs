use aarch64_ir::{ElementSize, Type, ValueId, VectorLane};
use iced_x86::OpKind;

use crate::{LiftError, lift::context::LiftCtx};

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn vector_bit_extract(&mut self) -> Result<(), LiftError> {
        let destination = self.vector_view(0)?;
        let base = self.state.read_vector(self.block, destination)?;
        let input = self.low_qword(base)?;
        let (mask, shift) = match self.inst.op_count() {
            3 => {
                self.require_operands(3)?;
                self.immediate_bitfield_control()?
            }
            2 if self.inst.op_kind(1) == OpKind::Register => {
                self.require_operands(2)?;
                let control = self.read_vector_qword(1, 0)?;
                self.register_bitfield_control(control)?
            }
            _ => return self.unsupported(),
        };
        let shifted = self
            .block
            .shift_right(self.source, input, shift, Type::I64)?;
        let result = self.block.and(self.source, shifted, mask, Type::I64)?;
        let result = self.qword_vector(result)?;
        self.write_vector(destination, result)
    }

    pub(in crate::lift::instruction) fn vector_bit_insert(&mut self) -> Result<(), LiftError> {
        let destination = self.vector_view(0)?;
        let base = self.state.read_vector(self.block, destination)?;
        let input = self.read_vector_qword(1, 0)?;
        let (mask, shift, placed_mask) = match self.inst.op_count() {
            4 => {
                self.require_operands(4)?;
                let (mask, shift) = self.immediate_bitfield_values();
                let placed_mask = mask << shift;
                (
                    self.block.immediate(self.source, Type::I64, mask)?,
                    self.block.immediate(self.source, Type::I64, shift)?,
                    Some(self.block.immediate(self.source, Type::I64, placed_mask)?),
                )
            }
            2 if self.inst.op_kind(1) == OpKind::Register => {
                self.require_operands(2)?;
                let control = self.read_vector_qword(1, 1)?;
                let (mask, shift) = self.register_bitfield_control(control)?;
                (mask, shift, None)
            }
            _ => return self.unsupported(),
        };
        let data = self.block.and(self.source, input, mask, Type::I64)?;
        let data = self.block.shift_left(self.source, data, shift, Type::I64)?;
        let mask = match placed_mask {
            Some(mask) => mask,
            None => self.block.shift_left(self.source, mask, shift, Type::I64)?,
        };
        let previous = self.low_qword(base)?;
        let previous = self.block.and_not(self.source, previous, mask, Type::I64)?;
        let result = self.block.or(self.source, previous, data, Type::I64)?;
        let result = self.qword_vector(result)?;
        self.write_vector(destination, result)
    }

    fn immediate_bitfield_control(&mut self) -> Result<(ValueId, ValueId), LiftError> {
        let (mask, shift) = self.immediate_bitfield_values();
        let mask = self.block.immediate(self.source, Type::I64, mask)?;
        let shift = self.block.immediate(self.source, Type::I64, shift)?;
        Ok((mask, shift))
    }

    fn immediate_bitfield_values(&self) -> (u64, u64) {
        let length = self.inst.immediate8() & 63;
        let mask = if length == 0 {
            u64::MAX
        } else {
            (1_u64 << length) - 1
        };
        (mask, u64::from(self.inst.immediate8_2nd() & 63))
    }

    fn register_bitfield_control(
        &mut self,
        control: ValueId,
    ) -> Result<(ValueId, ValueId), LiftError> {
        let lane_mask = self.block.immediate(self.source, Type::I64, 63)?;
        let length = self.block.and(self.source, control, lane_mask, Type::I64)?;
        let count = self.block.immediate(self.source, Type::I8, 8)?;
        let shift = self
            .block
            .shift_right(self.source, control, count, Type::I64)?;
        let shift = self.block.and(self.source, shift, lane_mask, Type::I64)?;
        let mask = self.bitfield_mask(length)?;
        Ok((mask, shift))
    }

    fn bitfield_mask(&mut self, length: ValueId) -> Result<ValueId, LiftError> {
        let zero = self.block.immediate(self.source, Type::I64, 0)?;
        let inverse = self.block.sub(self.source, zero, length, Type::I64)?;
        let ones = self.block.immediate(self.source, Type::I64, u64::MAX)?;
        self.block
            .shift_right(self.source, ones, inverse, Type::I64)
            .map_err(Into::into)
    }

    fn read_vector_qword(&mut self, operand: u32, lane: u8) -> Result<ValueId, LiftError> {
        let source = self.vector_view(operand)?;
        let input = self.state.read_vector(self.block, source)?;
        let lane = VectorLane::new(ElementSize::I64, lane)
            .unwrap_or_else(|| unreachable!("qword lane fits"));
        self.block
            .vector_extract_element(self.source, input, Type::I64, lane)
            .map_err(Into::into)
    }

    fn low_qword(&mut self, input: ValueId) -> Result<ValueId, LiftError> {
        let lane = VectorLane::new(ElementSize::I64, 0)
            .unwrap_or_else(|| unreachable!("qword lane zero fits"));
        self.block
            .vector_extract_element(self.source, input, Type::I64, lane)
            .map_err(Into::into)
    }

    fn qword_vector(&mut self, input: ValueId) -> Result<ValueId, LiftError> {
        self.block
            .scalar_to_vector(self.source, input, Type::V128, ElementSize::I64)
            .map_err(Into::into)
    }
}
