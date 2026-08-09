//! Dense opcode support queries generated from the instruction catalog.

use iced_x86::{Code, Instruction, OpKind};

use crate::{BinarySem, BitTestSem, CODE_CLASSES, InstClass};

#[must_use]
pub(crate) fn requires_statepoint(inst: &Instruction) -> bool {
    let class = instruction_class(inst.code());
    static_trap(inst).is_some()
        || class.is_control()
        || class.requires_statepoint()
        || inst.op_kinds().any(is_memory_operand)
}

const fn is_memory_operand(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::MemorySegSI
            | OpKind::MemorySegESI
            | OpKind::MemorySegRSI
            | OpKind::MemorySegDI
            | OpKind::MemorySegEDI
            | OpKind::MemorySegRDI
            | OpKind::MemoryESDI
            | OpKind::MemoryESEDI
            | OpKind::MemoryESRDI
            | OpKind::Memory
    )
}

#[must_use]
pub const fn supports_code(code: Code) -> bool {
    !matches!(instruction_class(code), InstClass::Unsupported)
}

#[must_use]
pub fn supports_instruction(inst: &Instruction) -> bool {
    if static_trap(inst).is_some() {
        return true;
    }
    if matches!(instruction_class(inst.code()), InstClass::EnvironmentCall) {
        return inst.len() == 3 && inst.immediate8() != 0;
    }
    if !inst.has_lock_prefix() {
        return supports_code(inst.code());
    }
    supports_lock(inst)
}

fn supports_lock(inst: &Instruction) -> bool {
    inst.op_kind(0) == OpKind::Memory
        && matches!(
            instruction_class(inst.code()),
            InstClass::Binary(
                BinarySem::Add
                    | BinarySem::Adc
                    | BinarySem::Sub
                    | BinarySem::Sbb
                    | BinarySem::And
                    | BinarySem::Or
                    | BinarySem::Xor
            ) | InstClass::CompareExchange
                | InstClass::CompareExchangePair
                | InstClass::Exchange
                | InstClass::ExchangeAdd
                | InstClass::BitTest(BitTestSem::Set | BitTestSem::Reset | BitTestSem::Complement)
                | InstClass::Unary(_)
        )
}

#[must_use]
pub fn ends_block(inst: &Instruction) -> bool {
    let class = instruction_class(inst.code());
    is_terminator(inst)
        || matches!(
            class,
            InstClass::LoadMxcsr | InstClass::PopFlags | InstClass::PopSegmentExit(_)
        )
}

#[must_use]
pub(crate) fn is_terminator(inst: &Instruction) -> bool {
    static_trap(inst).is_some() || instruction_class(inst.code()).is_control()
}

#[must_use]
pub const fn starts_block(code: Code) -> bool {
    matches!(
        instruction_class(code),
        InstClass::LoadMxcsr | InstClass::StoreMxcsr
    )
}

pub(crate) const fn instruction_class(code: Code) -> InstClass {
    CODE_CLASSES[code as usize]
}

pub(crate) fn static_trap(inst: &Instruction) -> Option<aarch64_ir::TrapKind> {
    if inst.code() == Code::Aam_imm8 && inst.immediate8() == 0 {
        return Some(aarch64_ir::TrapKind::DivideError);
    }
    if (inst.code() == Code::Ud2 && inst.len() == 2)
        || (inst.has_lock_prefix() && !supports_lock(inst))
    {
        return Some(aarch64_ir::TrapKind::InvalidOpcode);
    }
    None
}

#[cfg(test)]
mod tests;
