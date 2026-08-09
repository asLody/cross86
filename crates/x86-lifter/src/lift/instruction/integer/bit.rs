use aarch64_ir::{AccessSize, GuestMode, Type, ValueId};
use iced_x86::OpKind;

use crate::{
    BitTestSem, LiftError,
    lift::{context::LiftCtx, operand::AddressMode},
};

#[derive(Copy, Clone)]
struct MemoryBit {
    address: AddressMode,
    index: ValueId,
}

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn bit_test(
        &mut self,
        operation: BitTestSem,
    ) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let ty = self.operand_type(0)?;
        let bits = ty
            .bit_width()
            .filter(|bits| matches!(bits, 16 | 32 | 64))
            .ok_or(LiftError::UnsupportedOperand {
                ip: self.inst.ip(),
                operand: 0,
            })?;
        let raw_index = self.bit_index(ty, bits)?;
        let (value, index, value_ty) = if self.inst.op_kind(0) == OpKind::Memory {
            let memory = self.memory_bit(ty, raw_index)?;
            let value = self.update_memory_bit(operation, memory)?;
            (value, memory.index, Type::I8)
        } else {
            if self.inst.has_lock_prefix() {
                return self.unsupported();
            }
            let destination = self.destination(0)?;
            let value = destination.read(self)?;
            let mask = self.block.immediate(self.source, ty, u64::from(bits - 1))?;
            let index = self.block.and(self.source, raw_index, mask, ty)?;
            if let Some(updated) = self.update_bit(operation, value, index, ty)? {
                destination.write(self, updated)?;
            }
            (value, index, ty)
        };

        let shifted = self
            .block
            .shift_right(self.source, value, index, value_ty)?;
        let one = self.block.immediate(self.source, value_ty, 1)?;
        let carry = self.block.and(self.source, shifted, one, value_ty)?;
        let carry = self.resize(carry, value_ty, Type::I32)?;
        self.write_carry(carry)
    }

    fn update_memory_bit(
        &mut self,
        operation: BitTestSem,
        memory: MemoryBit,
    ) -> Result<ValueId, LiftError> {
        let one = self.block.immediate(self.source, Type::I8, 1)?;
        let mask = self
            .block
            .shift_left(self.source, one, memory.index, Type::I8)?;
        if self.inst.has_lock_prefix() {
            return match operation {
                BitTestSem::Test => self.unsupported(),
                BitTestSem::Set => self
                    .block
                    .atomic_or_mem(
                        self.source,
                        mask,
                        memory.address.base,
                        memory.address.index,
                        Type::I8,
                        memory.address.operand,
                    )
                    .map_err(Into::into),
                BitTestSem::Reset => {
                    let mask = self.block.not(self.source, mask, Type::I8)?;
                    self.block
                        .atomic_and_mem(
                            self.source,
                            mask,
                            memory.address.base,
                            memory.address.index,
                            Type::I8,
                            memory.address.operand,
                        )
                        .map_err(Into::into)
                }
                BitTestSem::Complement => self
                    .block
                    .atomic_xor_mem(
                        self.source,
                        mask,
                        memory.address.base,
                        memory.address.index,
                        Type::I8,
                        memory.address.operand,
                    )
                    .map_err(Into::into),
            };
        }

        let previous = self.block.load_mem(
            self.source,
            memory.address.base,
            memory.address.index,
            Type::I8,
            memory.address.operand,
        )?;
        if let Some(updated) = self.update_bit(operation, previous, memory.index, Type::I8)? {
            self.block.store_mem(
                self.source,
                updated,
                memory.address.base,
                memory.address.index,
                memory.address.operand,
            )?;
        }
        Ok(previous)
    }

    fn update_bit(
        &mut self,
        operation: BitTestSem,
        value: ValueId,
        index: ValueId,
        ty: Type,
    ) -> Result<Option<ValueId>, LiftError> {
        if operation == BitTestSem::Test {
            return Ok(None);
        }
        let one = self.block.immediate(self.source, ty, 1)?;
        let mask = self.block.shift_left(self.source, one, index, ty)?;
        let updated = match operation {
            BitTestSem::Test => unreachable!("test returns before building an update"),
            BitTestSem::Set => self.block.or(self.source, value, mask, ty)?,
            BitTestSem::Reset => {
                let mask = self.block.not(self.source, mask, ty)?;
                self.block.and(self.source, value, mask, ty)?
            }
            BitTestSem::Complement => self.block.xor(self.source, value, mask, ty)?,
        };
        Ok(Some(updated))
    }

    fn bit_index(&mut self, ty: Type, bits: u16) -> Result<ValueId, LiftError> {
        if self.inst.op_kind(1) == OpKind::Register {
            self.read_operand(1, ty)
        } else if self.inst.op_kind(1) == OpKind::Immediate8 {
            self.block
                .immediate(
                    self.source,
                    ty,
                    self.inst.immediate(1) & u64::from(bits - 1),
                )
                .map_err(Into::into)
        } else {
            self.unsupported_operand(1)
        }
    }

    fn memory_bit(&mut self, index_ty: Type, raw_index: ValueId) -> Result<MemoryBit, LiftError> {
        let mask = self.block.immediate(self.source, index_ty, 7)?;
        let index = self.block.and(self.source, raw_index, mask, index_ty)?;
        let shift = self.block.immediate(self.source, Type::I8, 3)?;
        let byte_offset = self
            .block
            .shift_right_signed(self.source, raw_index, shift, index_ty)?;
        let offset_ty = match self.mode {
            GuestMode::X86 => Type::I32,
            GuestMode::X86_64 => Type::I64,
        };
        let byte_offset = match (index_ty.bit_width(), offset_ty.bit_width()) {
            (Some(from), Some(to)) if from < to => {
                self.block
                    .sign_extend(self.source, byte_offset, offset_ty)?
            }
            (Some(from), Some(to)) if from > to => {
                self.block.truncate(self.source, byte_offset, offset_ty)?
            }
            _ => byte_offset,
        };
        let base = self.effective_address(0)?;
        let base_ty = self
            .block
            .value_type(base)
            .ok_or(LiftError::UnsupportedOperand {
                ip: self.inst.ip(),
                operand: 0,
            })?;
        let address = match base_ty {
            Type::I32 | Type::I64 => self.block.add(self.source, base, byte_offset, base_ty)?,
            Type::Address32 | Type::Address64 => {
                self.block
                    .address_add(self.source, base, byte_offset, base_ty)?
            }
            _ => return Err(LiftError::UnsupportedType(base_ty)),
        };
        let address = self.temporal_address_mode(address, AccessSize::Byte)?;
        Ok(MemoryBit { address, index })
    }
}
