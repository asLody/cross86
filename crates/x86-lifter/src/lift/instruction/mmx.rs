use aarch64_ir::{
    ElementSize, FpSize, FpToIntOp, MmxRegister, Type, ValueId, VectorBinaryKind, VectorBinaryOp,
    VectorConstantKind, VectorHorizontalOp, VectorLane, VectorNarrowOp, VectorShiftOp,
    VectorShuffleMask, VectorUnaryOp,
};
use iced_x86::{OpKind, Register};

use crate::{LiftError, VectorLogicSem, VectorMultiplySem};

use super::super::context::LiftCtx;

impl LiftCtx<'_, '_> {
    pub(super) fn mmx_to_vector(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination = self.vector_view(0)?;
        let source = mmx_register(self.inst.op_register(1)).ok_or_else(|| unsupported(self))?;
        let value = self.block.mmx_read(self.source, source)?;
        let value =
            self.block
                .scalar_to_vector(self.source, value, Type::V128, ElementSize::I64)?;
        self.write_vector(destination, value)
    }

    pub(super) fn vector_to_mmx(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination =
            mmx_register(self.inst.op_register(0)).ok_or_else(|| unsupported(self))?;
        let source = self.vector_view(1)?;
        let value = self.state.read_vector(self.block, source)?;
        self.write_mmx_vector(destination, value)
    }

    pub(super) fn mmx_binary(&mut self, operation: VectorBinaryOp) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination =
            mmx_register(self.inst.op_register(0)).ok_or_else(|| unsupported(self))?;
        let lhs = self.block.mmx_read(self.source, destination)?;
        let rhs = self.read_mmx_value(1)?;
        let (lhs, rhs, operation) = if operation.kind() == VectorBinaryKind::Zip2 {
            let count = self.block.immediate(self.source, Type::I64, 32)?;
            let lhs = self.block.shift_right(self.source, lhs, count, Type::I64)?;
            let rhs = self.block.shift_right(self.source, rhs, count, Type::I64)?;
            (
                lhs,
                rhs,
                VectorBinaryOp::new(VectorBinaryKind::Zip1, operation.element()),
            )
        } else {
            (lhs, rhs, operation)
        };
        let lhs = self
            .block
            .scalar_to_vector(self.source, lhs, Type::V128, ElementSize::I64)?;
        let rhs = self
            .block
            .scalar_to_vector(self.source, rhs, Type::V128, ElementSize::I64)?;
        let result = self
            .block
            .vector_binary(self.source, lhs, rhs, Type::V128, operation)?;
        self.write_mmx_vector(destination, result)
    }

    pub(super) fn mmx_logic(&mut self, operation: VectorLogicSem) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination =
            mmx_register(self.inst.op_register(0)).ok_or_else(|| unsupported(self))?;
        let lhs = self.block.mmx_read(self.source, destination)?;
        let rhs = self.read_mmx_value(1)?;
        let result = match operation {
            VectorLogicSem::And => self.block.and(self.source, lhs, rhs, Type::I64)?,
            VectorLogicSem::AndNot => self.block.and_not(self.source, rhs, lhs, Type::I64)?,
            VectorLogicSem::Or => self.block.or(self.source, lhs, rhs, Type::I64)?,
            VectorLogicSem::Xor => self.block.xor(self.source, lhs, rhs, Type::I64)?,
        };
        self.block.mmx_write(self.source, result, destination)?;
        Ok(())
    }

    pub(super) fn mmx_unary(&mut self, operation: VectorUnaryOp) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination =
            mmx_register(self.inst.op_register(0)).ok_or_else(|| unsupported(self))?;
        let input = self.read_mmx_value(1)?;
        let input =
            self.block
                .scalar_to_vector(self.source, input, Type::V128, ElementSize::I64)?;
        let result = self
            .block
            .vector_unary(self.source, input, Type::V128, operation)?;
        self.write_mmx_vector(destination, result)
    }

    pub(super) fn mmx_sign(&mut self, element: ElementSize) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination =
            mmx_register(self.inst.op_register(0)).ok_or_else(|| unsupported(self))?;
        let input = self.block.mmx_read(self.source, destination)?;
        let control = self.read_mmx_value(1)?;
        let input =
            self.block
                .scalar_to_vector(self.source, input, Type::V128, ElementSize::I64)?;
        let control =
            self.block
                .scalar_to_vector(self.source, control, Type::V128, ElementSize::I64)?;
        let result = self
            .block
            .vector_sign(self.source, input, control, element)?;
        self.write_mmx_vector(destination, result)
    }

    pub(super) fn mmx_horizontal(
        &mut self,
        operation: VectorHorizontalOp,
    ) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination =
            mmx_register(self.inst.op_register(0)).ok_or_else(|| unsupported(self))?;
        let lhs = self.block.mmx_read(self.source, destination)?;
        let rhs = self.read_mmx_value(1)?;
        let lhs = self
            .block
            .scalar_to_vector(self.source, lhs, Type::V128, ElementSize::I64)?;
        let rhs = self
            .block
            .scalar_to_vector(self.source, rhs, Type::V128, ElementSize::I64)?;
        let combined = self.block.vector_binary(
            self.source,
            lhs,
            rhs,
            Type::V128,
            VectorBinaryOp::new(VectorBinaryKind::Zip1, ElementSize::I64),
        )?;
        let result =
            self.block
                .vector_horizontal(self.source, combined, combined, Type::V128, operation)?;
        self.write_mmx_vector(destination, result)
    }

    pub(super) fn mmx_signed_to_fp(&mut self, target: FpSize) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination = self.vector_view(0)?;
        let input = self.read_mmx_value(1)?;
        let input =
            self.block
                .scalar_to_vector(self.source, input, Type::V128, ElementSize::I64)?;
        let converted = self.block.vector_signed_to_fp(self.source, input, target)?;
        let result = match target {
            FpSize::F32 => {
                let base = self.state.read_vector(self.block, destination)?;
                let lane = VectorLane::new(ElementSize::I64, 0)
                    .unwrap_or_else(|| unreachable!("lane zero fits"));
                let low =
                    self.block
                        .vector_extract_element(self.source, converted, Type::I64, lane)?;
                self.block
                    .vector_insert_element(self.source, base, low, Type::V128, lane)?
            }
            FpSize::F64 => converted,
        };
        self.write_vector(destination, result)
    }

    pub(super) fn mmx_fp_to_signed(&mut self, operation: FpToIntOp) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination =
            mmx_register(self.inst.op_register(0)).ok_or_else(|| unsupported(self))?;
        let input = match operation.size() {
            FpSize::F32 => self.read_fp32_pair(1)?,
            FpSize::F64 => self.read_operand(1, Type::V128)?,
        };
        let result = self
            .block
            .vector_fp_to_signed(self.source, input, operation)?;
        self.write_mmx_vector(destination, result)
    }

    fn read_fp32_pair(&mut self, operand: u32) -> Result<ValueId, LiftError> {
        let bits = match self.inst.op_kind(operand) {
            OpKind::Register => {
                let source = self.vector_view(operand)?;
                let input = self.state.read_vector(self.block, source)?;
                let lane = VectorLane::new(ElementSize::I64, 0)
                    .unwrap_or_else(|| unreachable!("lane zero fits"));
                self.block
                    .vector_extract_element(self.source, input, Type::I64, lane)?
            }
            OpKind::Memory => self.read_operand(operand, Type::I64)?,
            _ => return self.unsupported_operand(operand),
        };
        self.block
            .scalar_to_vector(self.source, bits, Type::V128, ElementSize::I64)
            .map_err(Into::into)
    }

    pub(super) fn mmx_narrow(&mut self, operation: VectorNarrowOp) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination =
            mmx_register(self.inst.op_register(0)).ok_or_else(|| unsupported(self))?;
        let lhs = self.block.mmx_read(self.source, destination)?;
        let rhs = self.read_mmx_value(1)?;
        let lhs = self
            .block
            .scalar_to_vector(self.source, lhs, Type::V128, ElementSize::I64)?;
        let rhs = self
            .block
            .scalar_to_vector(self.source, rhs, Type::V128, ElementSize::I64)?;
        let packed = self
            .block
            .vector_narrow(self.source, lhs, rhs, Type::V128, operation)?;
        let low_lane =
            VectorLane::new(ElementSize::I32, 0).unwrap_or_else(|| unreachable!("lane zero fits"));
        let high_lane =
            VectorLane::new(ElementSize::I32, 2).unwrap_or_else(|| unreachable!("lane two fits"));
        let low = self
            .block
            .vector_extract_element(self.source, packed, Type::I32, low_lane)?;
        let high = self
            .block
            .vector_extract_element(self.source, packed, Type::I32, high_lane)?;
        let low = self.block.zero_extend(self.source, low, Type::I64)?;
        let high = self.block.zero_extend(self.source, high, Type::I64)?;
        let count = self.block.immediate(self.source, Type::I8, 32)?;
        let high = self.block.shift_left(self.source, high, count, Type::I64)?;
        let result = self.block.or(self.source, low, high, Type::I64)?;
        self.block.mmx_write(self.source, result, destination)?;
        Ok(())
    }

    pub(super) fn mmx_multiply(&mut self, operation: VectorMultiplySem) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination =
            mmx_register(self.inst.op_register(0)).ok_or_else(|| unsupported(self))?;
        let lhs = self.block.mmx_read(self.source, destination)?;
        let rhs = self.read_mmx_value(1)?;
        let lhs = self
            .block
            .scalar_to_vector(self.source, lhs, Type::V128, ElementSize::I64)?;
        let rhs = self
            .block
            .scalar_to_vector(self.source, rhs, Type::V128, ElementSize::I64)?;
        let result = self.vector_multiply_values(operation, lhs, rhs)?;
        self.write_mmx_vector(destination, result)
    }

    pub(super) fn mmx_shuffle_words(&mut self) -> Result<(), LiftError> {
        self.require_operands(3)?;
        let destination =
            mmx_register(self.inst.op_register(0)).ok_or_else(|| unsupported(self))?;
        let input = self.read_mmx_value(1)?;
        let input =
            self.block
                .scalar_to_vector(self.source, input, Type::V128, ElementSize::I64)?;
        let immediate = self.inst.immediate8();
        let lanes = [
            immediate & 3,
            (immediate >> 2) & 3,
            (immediate >> 4) & 3,
            (immediate >> 6) & 3,
            4,
            5,
            6,
            7,
        ];
        let mask = VectorShuffleMask::new(ElementSize::I16, &lanes)
            .unwrap_or_else(|| unreachable!("word shuffle selectors are valid"));
        let result = self
            .block
            .vector_shuffle(self.source, input, Type::V128, mask)?;
        self.write_mmx_vector(destination, result)
    }

    pub(super) fn mmx_sum_absolute_differences(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination =
            mmx_register(self.inst.op_register(0)).ok_or_else(|| unsupported(self))?;
        let lhs = self.block.mmx_read(self.source, destination)?;
        let rhs = self.read_mmx_value(1)?;
        let lhs = self
            .block
            .scalar_to_vector(self.source, lhs, Type::V128, ElementSize::I64)?;
        let rhs = self
            .block
            .scalar_to_vector(self.source, rhs, Type::V128, ElementSize::I64)?;
        let result = self
            .block
            .vector_sum_absolute_differences(self.source, lhs, rhs)?;
        self.write_mmx_vector(destination, result)
    }

    pub(super) fn mmx_align_right(&mut self) -> Result<(), LiftError> {
        self.require_operands(3)?;
        let destination =
            mmx_register(self.inst.op_register(0)).ok_or_else(|| unsupported(self))?;
        let upper = self.block.mmx_read(self.source, destination)?;
        let lower = self.read_mmx_value(1)?;
        let offset = self.inst.immediate8();
        let result = match offset {
            0 => lower,
            1..=7 => {
                let count = self
                    .block
                    .immediate(self.source, Type::I8, u64::from(offset * 8))?;
                self.block
                    .funnel_shift_right(self.source, lower, upper, count, Type::I64)?
            }
            8 => upper,
            9..=15 => {
                let count =
                    self.block
                        .immediate(self.source, Type::I8, u64::from((offset - 8) * 8))?;
                self.block
                    .shift_right(self.source, upper, count, Type::I64)?
            }
            _ => self.block.immediate(self.source, Type::I64, 0)?,
        };
        self.block.mmx_write(self.source, result, destination)?;
        Ok(())
    }

    pub(super) fn mmx_byte_shuffle(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination =
            mmx_register(self.inst.op_register(0)).ok_or_else(|| unsupported(self))?;
        let table = self.block.mmx_read(self.source, destination)?;
        let indices = self.read_mmx_value(1)?;
        let table =
            self.block
                .scalar_to_vector(self.source, table, Type::V128, ElementSize::I64)?;
        let indices =
            self.block
                .scalar_to_vector(self.source, indices, Type::V128, ElementSize::I64)?;
        let mask = self.block.immediate(self.source, Type::I8, 0x87)?;
        let mask = self
            .block
            .vector_broadcast(self.source, mask, Type::V128, ElementSize::I8)?;
        let indices = self.block.and(self.source, indices, mask, Type::V128)?;
        let result = self
            .block
            .vector_table_lookup(self.source, table, indices, Type::V128)?;
        self.write_mmx_vector(destination, result)
    }

    pub(super) fn mmx_shift(&mut self, operation: VectorShiftOp) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination =
            mmx_register(self.inst.op_register(0)).ok_or_else(|| unsupported(self))?;
        let input = self.block.mmx_read(self.source, destination)?;
        let input =
            self.block
                .scalar_to_vector(self.source, input, Type::V128, ElementSize::I64)?;
        let count = match self.inst.op_kind(1) {
            OpKind::Immediate8 => {
                self.block
                    .immediate(self.source, Type::I8, u64::from(self.inst.immediate8()))?
            }
            OpKind::Register | OpKind::Memory => {
                let count = self.read_mmx_value(1)?;
                self.block
                    .scalar_to_vector(self.source, count, Type::V128, ElementSize::I64)?
            }
            _ => return self.unsupported_operand(1),
        };
        let result = self
            .block
            .vector_shift(self.source, input, count, Type::V128, operation)?;
        self.write_mmx_vector(destination, result)
    }

    fn write_mmx_vector(
        &mut self,
        destination: MmxRegister,
        value: ValueId,
    ) -> Result<(), LiftError> {
        let lane =
            VectorLane::new(ElementSize::I64, 0).unwrap_or_else(|| unreachable!("lane zero fits"));
        let result = self
            .block
            .vector_extract_element(self.source, value, Type::I64, lane)?;
        self.block.mmx_write(self.source, result, destination)?;
        Ok(())
    }

    fn read_mmx_value(&mut self, operand: u32) -> Result<ValueId, LiftError> {
        match self.inst.op_kind(operand) {
            OpKind::Register => {
                if let Some(register) = mmx_register(self.inst.op_register(operand)) {
                    self.block
                        .mmx_read(self.source, register)
                        .map_err(Into::into)
                } else {
                    let ty = self.operand_type(operand)?;
                    let value = self.read_operand(operand, ty)?;
                    self.resize(value, ty, Type::I64)
                }
            }
            OpKind::Memory => {
                let ty = self.operand_type(operand)?;
                let value = self.read_operand(operand, ty)?;
                self.resize(value, ty, Type::I64)
            }
            _ => self.unsupported_operand(operand),
        }
    }

    pub(super) fn mmx_move(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        match (self.inst.op_kind(0), self.inst.op_kind(1)) {
            (OpKind::Register, source) if mmx_register(self.inst.op_register(0)).is_some() => {
                let value = match source {
                    OpKind::Register | OpKind::Memory => self.read_mmx_value(1)?,
                    _ => return self.unsupported_operand(1),
                };
                let register = mmx_register(self.inst.op_register(0))
                    .unwrap_or_else(|| unreachable!("destination was checked as MMX"));
                self.block.mmx_write(self.source, value, register)?;
                Ok(())
            }
            (_, OpKind::Register) => {
                let register =
                    mmx_register(self.inst.op_register(1)).ok_or_else(|| unsupported(self))?;
                let value = self.block.mmx_read(self.source, register)?;
                let destination = self.destination(0)?;
                let value = self.resize(value, Type::I64, destination.ty())?;
                destination.write(self, value)
            }
            _ => self.unsupported(),
        }
    }

    pub(super) fn mmx_insert_word(&mut self) -> Result<(), LiftError> {
        self.require_operands(3)?;
        let destination =
            mmx_register(self.inst.op_register(0)).ok_or_else(|| unsupported(self))?;
        let base = self.block.mmx_read(self.source, destination)?;
        let input_ty = self.operand_type(1)?;
        let input = self.read_operand(1, input_ty)?;
        let input = self.resize(input, input_ty, Type::I16)?;
        let byte = u64::from((self.inst.immediate8() & 3) * 2);
        let result = self
            .block
            .insert(self.source, base, input, Type::I64, byte)?;
        self.block.mmx_write(self.source, result, destination)?;
        Ok(())
    }

    pub(super) fn mmx_extract_word(&mut self) -> Result<(), LiftError> {
        self.require_operands(3)?;
        let destination = self.register_view(0)?;
        let source = mmx_register(self.inst.op_register(1)).ok_or_else(|| unsupported(self))?;
        let input = self.block.mmx_read(self.source, source)?;
        let byte = u64::from((self.inst.immediate8() & 3) * 2);
        let result = self.block.extract(self.source, input, Type::I16, byte)?;
        let result = self.resize(result, Type::I16, destination.ty())?;
        self.state
            .write_gpr(self.block, self.source, destination, result)
    }

    pub(super) fn mmx_byte_mask(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination = self.register_view(0)?;
        let input = self.read_mmx_value(1)?;
        let input =
            self.block
                .scalar_to_vector(self.source, input, Type::V128, ElementSize::I64)?;
        let weights = self.state.vector_constant(
            self.block,
            self.source,
            VectorConstantKind::ByteBitWeights,
        )?;
        let result = self.block.vector_byte_mask(self.source, input, weights)?;
        let result = self.resize(result, Type::I32, destination.ty())?;
        self.state
            .write_gpr(self.block, self.source, destination, result)
    }
}

fn unsupported(ctx: &LiftCtx<'_, '_>) -> LiftError {
    LiftError::UnsupportedInstruction {
        ip: ctx.inst.ip(),
        code: ctx.inst.code(),
    }
}

fn mmx_register(register: Register) -> Option<MmxRegister> {
    let index = match register {
        Register::MM0 => 0,
        Register::MM1 => 1,
        Register::MM2 => 2,
        Register::MM3 => 3,
        Register::MM4 => 4,
        Register::MM5 => 5,
        Register::MM6 => 6,
        Register::MM7 => 7,
        _ => return None,
    };
    MmxRegister::new(index)
}
