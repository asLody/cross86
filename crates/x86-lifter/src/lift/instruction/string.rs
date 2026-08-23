use aarch64_ir::{
    AccessSize, NzcvCondition, StringCompareAccess, StringRepeat, StringScanAccess, Type, ValueId,
};
use iced_x86::{OpKind, Register};

use crate::LiftError;
use crate::gpr::GprView;

use super::super::context::LiftCtx;

impl LiftCtx<'_, '_> {
    pub(super) fn string_load(&mut self, size: AccessSize) -> Result<(), LiftError> {
        let (address_register, count_register, address_type) = match self.inst.op1_kind() {
            OpKind::MemorySegRSI => (Register::RSI, Register::RCX, Type::I64),
            OpKind::MemorySegESI => (Register::ESI, Register::ECX, Type::I32),
            _ => return self.unsupported_operand(1),
        };
        let value_type = string_value_type(size);
        let encoded_value = self.gpr(self.inst.op0_register())?;
        if encoded_value.ty() != value_type {
            return self.unsupported_operand(0);
        }
        let value_view = encoded_value.full();
        let address_view = self.gpr(address_register)?;
        let count_view = self.gpr(count_register)?;
        let address = self.state.read_gpr(self.block, self.source, address_view)?;
        let (address, segment_base, operation_type) =
            self.string_source_address(address, address_type)?;
        let previous = self.state.read_gpr(self.block, self.source, value_view)?;
        let repeat = self.inst.has_rep_prefix() || self.inst.has_repne_prefix();
        let count = if repeat {
            self.state.read_gpr(self.block, self.source, count_view)?
        } else {
            self.block.immediate(self.source, address_type, 1)?
        };
        let commit = self.string_commit(count, address_type, repeat)?;
        let operation_count = self.resize(count, address_type, operation_type)?;
        let step = self.state.direction_step(self.block)?;
        let access = self.memory_access(size)?;
        let [next_address, value] = self
            .block
            .string_load(
                self.source,
                address,
                previous,
                operation_count,
                step,
                access,
            )?
            .into_array();
        let next_address =
            self.string_source_offset(next_address, segment_base, operation_type, address_type)?;
        self.write_string_gpr(address_view, next_address, commit)?;
        self.state
            .write_gpr(self.block, self.source, value_view, value)?;
        if repeat {
            let zero = self.block.immediate(self.source, address_type, 0)?;
            self.write_string_gpr(count_view, zero, commit)?;
        }
        Ok(())
    }

    pub(super) fn string_copy(&mut self, size: AccessSize) -> Result<(), LiftError> {
        let (source_register, destination_register, count_register, address_type) =
            match (self.inst.op0_kind(), self.inst.op1_kind()) {
                (OpKind::MemoryESRDI, OpKind::MemorySegRSI) => {
                    (Register::RSI, Register::RDI, Register::RCX, Type::I64)
                }
                (OpKind::MemoryESEDI, OpKind::MemorySegESI) => {
                    (Register::ESI, Register::EDI, Register::ECX, Type::I32)
                }
                _ => return self.unsupported_operand(0),
            };
        let source_view = self.gpr(source_register)?;
        let destination_view = self.gpr(destination_register)?;
        let count_view = self.gpr(count_register)?;
        let source = self.state.read_gpr(self.block, self.source, source_view)?;
        let (source, segment_base, operation_type) =
            self.string_source_address(source, address_type)?;
        let destination = self
            .state
            .read_gpr(self.block, self.source, destination_view)?;
        let destination = self.resize(destination, address_type, operation_type)?;
        let repeat = self.inst.has_rep_prefix() || self.inst.has_repne_prefix();
        let count = if repeat {
            self.state.read_gpr(self.block, self.source, count_view)?
        } else {
            self.block.immediate(self.source, address_type, 1)?
        };
        let commit = self.string_commit(count, address_type, repeat)?;
        let count = self.resize(count, address_type, operation_type)?;
        let step = self.state.direction_step(self.block)?;
        let access = self.memory_access(size)?;
        let [next_source, next_destination, next_count] = self
            .block
            .string_copy(self.source, source, destination, count, step, access)?
            .into_array();
        let next_source =
            self.string_source_offset(next_source, segment_base, operation_type, address_type)?;
        let next_destination = self.resize(next_destination, operation_type, address_type)?;
        let next_count = self.resize(next_count, operation_type, address_type)?;
        self.write_string_gpr(source_view, next_source, commit)?;
        self.write_string_gpr(destination_view, next_destination, commit)?;
        if repeat {
            self.write_string_gpr(count_view, next_count, commit)?;
        }
        Ok(())
    }

    pub(super) fn string_store(&mut self, size: AccessSize) -> Result<(), LiftError> {
        let (address_register, count_register, address_type) = match self.inst.op0_kind() {
            OpKind::MemoryESRDI => (Register::RDI, Register::RCX, Type::I64),
            OpKind::MemoryESEDI => (Register::EDI, Register::ECX, Type::I32),
            _ => return self.unsupported_operand(0),
        };
        let value_type = string_value_type(size);
        let address_view = self.gpr(address_register)?;
        let address = self.state.read_gpr(self.block, self.source, address_view)?;
        let value_view = self.gpr(self.inst.op1_register())?;
        if value_view.ty() != value_type {
            return self.unsupported_operand(1);
        }
        let value = self.state.read_gpr(self.block, self.source, value_view)?;
        let repeat = self.inst.has_rep_prefix() || self.inst.has_repne_prefix();
        let count_view = self.gpr(count_register)?;
        let count = if repeat {
            self.state.read_gpr(self.block, self.source, count_view)?
        } else {
            self.block.immediate(self.source, address_type, 1)?
        };
        let commit = self.string_commit(count, address_type, repeat)?;
        let step = self.state.direction_step(self.block)?;
        let access = self.memory_access(size)?;
        let [next_address, next_count] = self
            .block
            .string_store(self.source, address, value, count, step, access)?
            .into_array();
        self.write_string_gpr(address_view, next_address, commit)?;
        if repeat {
            self.write_string_gpr(count_view, next_count, commit)?;
        }
        Ok(())
    }

    pub(super) fn string_scan(&mut self, size: AccessSize) -> Result<(), LiftError> {
        let (address_register, count_register, address_type) = match self.inst.op1_kind() {
            OpKind::MemoryESRDI => (Register::RDI, Register::RCX, Type::I64),
            OpKind::MemoryESEDI => (Register::EDI, Register::ECX, Type::I32),
            _ => return self.unsupported_operand(1),
        };
        let value_type = string_value_type(size);
        let value_view = self.gpr(self.inst.op0_register())?;
        if value_view.ty() != value_type {
            return self.unsupported_operand(0);
        }
        let value = self.state.read_gpr(self.block, self.source, value_view)?;
        let address_view = self.gpr(address_register)?;
        let address = self.state.read_gpr(self.block, self.source, address_view)?;
        let repeat = if self.inst.has_repne_prefix() {
            StringRepeat::WhileNotEqual
        } else if self.inst.has_rep_prefix() {
            StringRepeat::WhileEqual
        } else {
            StringRepeat::None
        };
        let count_view = self.gpr(count_register)?;
        let count = if repeat == StringRepeat::None {
            self.block.immediate(self.source, address_type, 1)?
        } else {
            self.state.read_gpr(self.block, self.source, count_view)?
        };
        let commit = self.string_commit(count, address_type, repeat != StringRepeat::None)?;
        let step = self.state.direction_step(self.block)?;
        let memory = self.memory_access(size)?;
        self.state.flags_mut().finish(self.block, self.source)?;
        let [next_address, next_count] = self
            .block
            .string_scan(
                self.source,
                address,
                value,
                count,
                step,
                StringScanAccess::new(memory, repeat),
            )?
            .into_array();
        self.write_string_gpr(address_view, next_address, commit)?;
        if repeat != StringRepeat::None {
            self.write_string_gpr(count_view, next_count, commit)?;
        }
        self.state.flags_mut().set_native(true);
        Ok(())
    }

    pub(super) fn string_compare(&mut self, size: AccessSize) -> Result<(), LiftError> {
        let (source_register, destination_register, count_register, address_type) =
            match (self.inst.op0_kind(), self.inst.op1_kind()) {
                (OpKind::MemorySegRSI, OpKind::MemoryESRDI) => {
                    (Register::RSI, Register::RDI, Register::RCX, Type::I64)
                }
                (OpKind::MemorySegESI, OpKind::MemoryESEDI) => {
                    (Register::ESI, Register::EDI, Register::ECX, Type::I32)
                }
                _ => return self.unsupported_operand(0),
            };
        let source_view = self.gpr(source_register)?;
        let destination_view = self.gpr(destination_register)?;
        let count_view = self.gpr(count_register)?;
        let source_address = self.state.read_gpr(self.block, self.source, source_view)?;
        let (source_address, segment_base, operation_type) =
            self.string_source_address(source_address, address_type)?;
        let destination_address = self
            .state
            .read_gpr(self.block, self.source, destination_view)?;
        let destination_address = self.resize(destination_address, address_type, operation_type)?;
        let repeat = if self.inst.has_repne_prefix() {
            StringRepeat::WhileNotEqual
        } else if self.inst.has_rep_prefix() {
            StringRepeat::WhileEqual
        } else {
            StringRepeat::None
        };
        let count = if repeat == StringRepeat::None {
            self.block.immediate(self.source, address_type, 1)?
        } else {
            self.state.read_gpr(self.block, self.source, count_view)?
        };
        let commit = self.string_commit(count, address_type, repeat != StringRepeat::None)?;
        let count = self.resize(count, address_type, operation_type)?;
        let step = self.state.direction_step(self.block)?;
        let memory = self.memory_access(size)?;
        self.state.flags_mut().finish(self.block, self.source)?;
        let [next_source, next_destination, next_count] = self
            .block
            .string_compare(
                self.source,
                source_address,
                destination_address,
                count,
                step,
                StringCompareAccess::new(memory, repeat),
            )?
            .into_array();
        let next_source =
            self.string_source_offset(next_source, segment_base, operation_type, address_type)?;
        let next_destination = self.resize(next_destination, operation_type, address_type)?;
        let next_count = self.resize(next_count, operation_type, address_type)?;
        self.write_string_gpr(source_view, next_source, commit)?;
        self.write_string_gpr(destination_view, next_destination, commit)?;
        if repeat != StringRepeat::None {
            self.write_string_gpr(count_view, next_count, commit)?;
        }
        self.state.flags_mut().set_native(true);
        Ok(())
    }

    fn string_source_address(
        &mut self,
        offset: ValueId,
        int_type: Type,
    ) -> Result<(ValueId, Option<ValueId>, Type), LiftError> {
        if !matches!(self.inst.memory_segment(), Register::FS | Register::GS) {
            return Ok((offset, None, int_type));
        }

        let zero = self.block.immediate(self.source, int_type, 0)?;
        let base = self.segment_address(zero, int_type)?;
        let address = self.segment_address(offset, int_type)?;
        let operation_type = match self.block.value_type(address) {
            Some(Type::Address32) => Type::I32,
            Some(Type::Address64) => Type::I64,
            Some(ty) => return Err(LiftError::UnsupportedType(ty)),
            None => return self.unsupported_operand(0),
        };
        let base = self
            .block
            .address_to_int(self.source, base, operation_type)?;
        let address = self
            .block
            .address_to_int(self.source, address, operation_type)?;
        Ok((address, Some(base), operation_type))
    }

    fn string_source_offset(
        &mut self,
        address: ValueId,
        segment_base: Option<ValueId>,
        operation_type: Type,
        offset_type: Type,
    ) -> Result<ValueId, LiftError> {
        let offset = if let Some(segment_base) = segment_base {
            self.block
                .sub(self.source, address, segment_base, operation_type)?
        } else {
            address
        };
        self.resize(offset, operation_type, offset_type)
    }

    fn string_commit(
        &mut self,
        count: ValueId,
        address_type: Type,
        repeat: bool,
    ) -> Result<Option<ValueId>, LiftError> {
        if address_type != Type::I32 || !repeat {
            return Ok(None);
        }
        let zero = self.block.immediate(self.source, Type::I32, 0)?;
        self.icmp(count, zero, NzcvCondition::NotEqual).map(Some)
    }

    fn write_string_gpr(
        &mut self,
        view: GprView,
        value: ValueId,
        condition: Option<ValueId>,
    ) -> Result<(), LiftError> {
        if let Some(condition) = condition {
            self.state
                .write_gpr_if(self.block, self.source, view, condition, value)
        } else {
            self.state.write_gpr(self.block, self.source, view, value)
        }
    }
}

fn string_value_type(size: AccessSize) -> Type {
    match size {
        AccessSize::Byte => Type::I8,
        AccessSize::Word => Type::I16,
        AccessSize::Dword => Type::I32,
        AccessSize::Qword => Type::I64,
        AccessSize::Vec128 | AccessSize::Vec256 => {
            unreachable!("x86 string operations use scalar elements")
        }
    }
}
