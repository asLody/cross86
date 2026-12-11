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
    ty: Type,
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
            (value, memory.index, memory.ty)
        } else {
            if self.inst.has_lock_prefix() {
                return self.unsupported();
            }
            let destination = self.destination(0)?;
            let value = destination.read(self)?;
            // AArch64 W/X register shifts already apply the low-5/low-6-bit
            // masking required by 32- and 64-bit x86 register operands.
            let index = if bits < 32 {
                let mask = self.block.immediate(self.source, ty, u64::from(bits - 1))?;
                self.block.and(self.source, raw_index, mask, ty)?
            } else {
                raw_index
            };
            if let Some(updated) = self.update_bit(operation, value, index, ty)? {
                destination.write(self, updated)?;
            }
            (value, index, ty)
        };

        let shifted = self
            .block
            .shift_right(self.source, value, index, value_ty)?;
        self.write_carry_bit_zero(shifted)
    }

    fn update_memory_bit(
        &mut self,
        operation: BitTestSem,
        memory: MemoryBit,
    ) -> Result<ValueId, LiftError> {
        let one = self.block.immediate(self.source, memory.ty, 1)?;
        let mask = self
            .block
            .shift_left(self.source, one, memory.index, memory.ty)?;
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
                        memory.ty,
                        memory.address.operand,
                    )
                    .map_err(Into::into),
                BitTestSem::Reset => {
                    let mask = self.block.not(self.source, mask, memory.ty)?;
                    self.block
                        .atomic_and_mem(
                            self.source,
                            mask,
                            memory.address.base,
                            memory.address.index,
                            memory.ty,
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
                        memory.ty,
                        memory.address.operand,
                    )
                    .map_err(Into::into),
            };
        }

        let previous = self.block.load_mem(
            self.source,
            memory.address.base,
            memory.address.index,
            memory.ty,
            memory.address.operand,
        )?;
        if let Some(updated) = self.update_bit(operation, previous, memory.index, memory.ty)? {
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
        let bits = index_ty
            .bit_width()
            .ok_or(LiftError::UnsupportedType(index_ty))?;
        let mask = self
            .block
            .immediate(self.source, index_ty, u64::from(bits - 1))?;
        let index = self.block.and(self.source, raw_index, mask, index_ty)?;
        let base = self.effective_address(0)?;
        let size = match index_ty {
            Type::I16 => AccessSize::Word,
            Type::I32 => AccessSize::Dword,
            Type::I64 => AccessSize::Qword,
            _ => return Err(LiftError::UnsupportedType(index_ty)),
        };
        if self.inst.op_kind(1) == OpKind::Immediate8 {
            return Ok(MemoryBit {
                address: self.temporal_address_mode(base, size)?,
                index,
                ty: index_ty,
            });
        }

        let element_shift =
            self.block
                .immediate(self.source, Type::I8, u64::from(bits.trailing_zeros()))?;
        let element =
            self.block
                .shift_right_signed(self.source, raw_index, element_shift, index_ty)?;
        let byte_shift = self.block.immediate(
            self.source,
            Type::I8,
            u64::from(size.bytes().trailing_zeros()),
        )?;
        let byte_offset = self
            .block
            .shift_left(self.source, element, byte_shift, index_ty)?;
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
        let address = self.temporal_address_mode(address, size)?;
        Ok(MemoryBit {
            address,
            index,
            ty: index_ty,
        })
    }
}

#[cfg(test)]
mod tests {
    use aarch64_ir::{AccessSize, GuestMode, MemoryOffset, MemoryOrder, Opcode};
    use iced_x86::{Decoder, DecoderOptions};

    use crate::{DecodedBlock, LiftOptions, SoftwareInterruptAbi, lift};

    #[test]
    fn immediate_memory_bit_test_keeps_operand_width_and_base() {
        let ir = lift_bytes(&[0xf0, 0x48, 0x0f, 0xba, 0x3e, 0x1c]);
        let (_, atomic) = find_opcode(&ir, Opcode::AtomicXorMem);
        let memory = aarch64_ir::MemoryOperand::decode(atomic.aux()).expect("memory operand");
        let access = ir
            .memory_access(memory.access())
            .expect("memory access contract");

        assert_eq!(access.size(), AccessSize::Qword);
        assert_eq!(memory.offset(), MemoryOffset::Base);
        assert!(
            !ir.instructions()
                .any(|(_, inst)| inst.opcode() == Opcode::ShiftRightSigned)
        );
    }

    #[test]
    fn register_memory_bit_test_selects_a_signed_element() {
        let ir = lift_bytes(&[0x48, 0x0f, 0xbb, 0x06]);
        let (_, store) = find_opcode(&ir, Opcode::StoreMem);
        let memory = aarch64_ir::MemoryOperand::decode(store.aux()).expect("memory operand");
        let access = ir
            .memory_access(memory.access())
            .expect("memory access contract");

        assert_eq!(access.size(), AccessSize::Qword);
        for opcode in [Opcode::ShiftRightSigned, Opcode::ShiftLeft] {
            assert!(
                ir.instructions().any(|(_, inst)| inst.opcode() == opcode),
                "missing {opcode:?} in:\n{}",
                ir.display()
            );
        }
    }

    #[test]
    fn locked_bit_reset_keeps_the_operand_width() {
        let ir = lift_bytes(&[0xf0, 0x48, 0x0f, 0xb3, 0x37]);
        let (atomic_id, _) = find_opcode(&ir, Opcode::AtomicAndMem);
        let mask = ir.operands(atomic_id).expect("atomic operands")[0];
        let aarch64_ir::ValueDef::Instruction {
            inst: definition, ..
        } = ir.value(mask).expect("atomic mask value").definition()
        else {
            panic!("atomic mask is not instruction-defined");
        };
        let invert = ir.instruction(definition).expect("atomic mask instruction");

        assert_eq!(
            ir.value(mask).map(|value| value.ty()),
            Some(aarch64_ir::Type::I64)
        );
        assert_eq!(invert.opcode(), Opcode::Not);
    }

    fn lift_bytes(bytes: &[u8]) -> aarch64_ir::SuperBlock {
        let instruction = Decoder::with_ip(64, bytes, 0x1000, DecoderOptions::AMD).decode();
        let instructions = [instruction];
        let blocks = [DecodedBlock::new(
            &instructions,
            crate::lift::BlockEntry::Primary,
        )];
        lift(
            GuestMode::X86_64,
            LiftOptions {
                memory_order: MemoryOrder::Relaxed,
                relax_stack_memory: false,
                processor_id: 0,
                precise_faults: false,
                reproduce_imul_parity: false,
                deliver_pending_x87_exceptions: true,
                strict_simd_alignment: false,
                interrupt_polling: false,
                software_interrupt_abi: SoftwareInterruptAbi::Linux,
                x87_precision_guard: None,
                x87_fast_stack: false,
                x87_fast_stack_ext80: false,
            },
            &blocks,
        )
        .unwrap_or_else(|error| panic!("bit-test lift failed: {error:?}"))
    }

    fn find_opcode(
        ir: &aarch64_ir::SuperBlock,
        opcode: Opcode,
    ) -> (aarch64_ir::InstId, &aarch64_ir::Instruction) {
        ir.instructions()
            .find(|(_, instruction)| instruction.opcode() == opcode)
            .unwrap_or_else(|| panic!("missing {opcode:?} in:\n{}", ir.display()))
    }
}
