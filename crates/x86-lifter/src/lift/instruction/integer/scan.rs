use aarch64_ir::{AccessSize, Type};
use iced_x86::OpKind;

use crate::{BitScanSem, LiftError, ZeroCountSem, lift::context::LiftCtx};

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn bit_scan(
        &mut self,
        op: BitScanSem,
    ) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let dst = self.register_view(0)?;
        let previous = self.state.read_gpr(self.block, self.source, dst)?;
        let input = self.read_operand(1, dst.ty())?;
        let scanned = match op {
            BitScanSem::Forward => self.block.bit_scan_forward(self.source, input, dst.ty())?,
            BitScanSem::Reverse => self.block.bit_scan_reverse(self.source, input, dst.ty())?,
        };
        let zero = self.block.immediate(self.source, dst.ty(), 0)?;
        let empty = self.icmp(input, zero, aarch64_ir::NzcvCondition::Equal)?;
        // AMD specifies, and Intel hardware implements, an unchanged
        // destination for a zero source. Real library code relies on it.
        let value = self
            .block
            .select(self.source, empty, previous, scanned, dst.ty())?;
        self.state.write_gpr(self.block, self.source, dst, value)?;
        self.logic_flags(input, dst.ty())
    }

    pub(in crate::lift::instruction) fn count_zeros(
        &mut self,
        op: ZeroCountSem,
    ) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let dst = self.register_view(0)?;
        let input = self.read_operand(1, dst.ty())?;
        let value = match op {
            ZeroCountSem::Leading => {
                self.block
                    .count_leading_zeros(self.source, input, dst.ty())?
            }
            ZeroCountSem::Trailing => {
                self.block
                    .count_trailing_zeros(self.source, input, dst.ty())?
            }
        };

        let zero = self.block.immediate(self.source, dst.ty(), 0)?;
        let carry = self.icmp(input, zero, aarch64_ir::NzcvCondition::Equal)?;
        self.state.write_gpr(self.block, self.source, dst, value)?;
        self.logic_flags(value, dst.ty())?;
        self.write_carry(carry)
    }

    pub(in crate::lift::instruction) fn population_count(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let dst = self.register_view(0)?;
        let input = self.read_operand(1, dst.ty())?;
        let value = self.block.population_count(self.source, input, dst.ty())?;
        self.state.write_gpr(self.block, self.source, dst, value)?;
        self.state
            .flags_mut()
            .population_count(self.block, self.source, value, dst.ty())
    }

    pub(in crate::lift::instruction) fn crc32(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let dst = self.register_view(0)?;
        let source_ty = match self.inst.op_kind(1) {
            OpKind::Register => self.register_view(1)?.ty(),
            OpKind::Memory => match self.inst.memory_size().size() {
                1 => Type::I8,
                2 => Type::I16,
                4 => Type::I32,
                8 => Type::I64,
                _ => return self.unsupported_operand(1),
            },
            _ => return self.unsupported_operand(1),
        };
        let size = match source_ty {
            Type::I8 => AccessSize::Byte,
            Type::I16 => AccessSize::Word,
            Type::I32 => AccessSize::Dword,
            Type::I64 => AccessSize::Qword,
            _ => return self.unsupported_operand(1),
        };

        let checksum = self.read_operand(0, dst.ty())?;
        let checksum = self.resize(checksum, dst.ty(), Type::I32)?;
        let input = self.read_operand(1, source_ty)?;
        let value = self.block.crc32(self.source, checksum, input, size)?;
        let value = self.resize(value, Type::I32, dst.ty())?;
        self.state.write_gpr(self.block, self.source, dst, value)
    }
}
