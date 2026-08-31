//! Dense opcode support queries generated from the instruction catalog.

use iced_x86::{Code, Instruction, OpKind};

use aarch64_ir::GuestMode;

use crate::{BinarySem, BitTestSem, CODE_CLASSES, InstClass};

#[must_use]
pub(crate) fn requires_statepoint(
    inst: &Instruction,
    deliver_pending_x87_exceptions: bool,
) -> bool {
    let class = instruction_class(inst.code());
    static_trap(inst).is_some()
        || (class.is_control() && !is_next_ip_branch(inst))
        || class.requires_statepoint()
        || (deliver_pending_x87_exceptions && delivers_pending_x87(inst))
        || inst.op_kinds().any(is_memory_operand)
}

#[must_use]
pub(crate) fn delivers_pending_x87(inst: &Instruction) -> bool {
    use iced_x86::Mnemonic;

    if matches!(
        inst.mnemonic(),
        Mnemonic::Fneni
            | Mnemonic::Fndisi
            | Mnemonic::Fnsetpm
            | Mnemonic::Fnclex
            | Mnemonic::Fninit
            | Mnemonic::Fnstcw
            | Mnemonic::Fnstenv
            | Mnemonic::Fnstsw
            | Mnemonic::Fnstdw
            | Mnemonic::Fnstsg
    ) {
        return false;
    }

    match instruction_class(inst.code()) {
        InstClass::Wait
        | InstClass::LoadX87Control
        | InstClass::StoreX87Control
        | InstClass::LoadX87Environment
        | InstClass::StoreX87Environment
        | InstClass::X87Load(_)
        | InstClass::X87LoadInteger
        | InstClass::X87Binary(_)
        | InstClass::X87IntegerBinary(_)
        | InstClass::X87Compare(_)
        | InstClass::X87StatusCompare(_)
        | InstClass::X87IntegerStatusCompare(_)
        | InstClass::X87Store(_)
        | InstClass::X87StoreInteger(_)
        | InstClass::X87Stack(_)
        | InstClass::X87ConditionalMove(_)
        | InstClass::X87Unary(_)
        | InstClass::X87Complex(_)
        | InstClass::X87Test
        | InstClass::X87StoreStatus
        | InstClass::ClearX87Exceptions
        | InstClass::InitializeX87
        | InstClass::StateRestore(aarch64_ir::LegacyStateFormat::X87Word)
        | InstClass::StateRestore(aarch64_ir::LegacyStateFormat::X87Dword) => true,
        InstClass::StateSave(aarch64_ir::LegacyStateFormat::X87Word)
        | InstClass::StateSave(aarch64_ir::LegacyStateFormat::X87Dword) => {
            !matches!(inst.code(), Code::Fnsave_m94byte | Code::Fnsave_m108byte)
        }
        InstClass::Nop => matches!(
            inst.mnemonic(),
            Mnemonic::Fnop | Mnemonic::Feni | Mnemonic::Fdisi | Mnemonic::Fsetpm | Mnemonic::Frstpm
        ),
        _ => false,
    }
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

#[must_use]
pub fn supports_in_mode(mode: GuestMode, inst: &Instruction) -> bool {
    supports_instruction(inst)
        && match inst.code() {
            Code::Iretd => mode == GuestMode::X86,
            Code::Iretq => mode == GuestMode::X86_64,
            _ => true,
        }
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
    if is_next_ip_branch(inst) {
        return false;
    }
    let class = instruction_class(inst.code());
    is_terminator(inst)
        || matches!(
            class,
            InstClass::LoadMxcsr | InstClass::PopFlags | InstClass::PopSegmentExit(_)
        )
}

#[must_use]
pub fn is_next_ip_branch(inst: &Instruction) -> bool {
    if inst.near_branch_target() != inst.next_ip() {
        return false;
    }
    matches!(instruction_class(inst.code()), InstClass::DirectJump) || inst.is_jcc_short_or_near()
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
