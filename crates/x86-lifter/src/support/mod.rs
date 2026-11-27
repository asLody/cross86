//! Dense opcode support queries generated from the instruction catalog.

use iced_x86::{Code, Instruction, OpKind};

use aarch64_ir::GuestMode;

use crate::{BinarySem, BitTestSem, CODE_CLASSES, InstClass};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct DecodeInfo {
    pub supported: bool,
    pub starts_block: bool,
    pub is_next_ip_branch: bool,
    pub ends_block: bool,
    pub has_static_trap: bool,
}

#[must_use]
#[inline]
pub fn classify_decode(mode: GuestMode, inst: &Instruction) -> DecodeInfo {
    let code = inst.code();
    let class = instruction_class(code);
    let has_lock = inst.has_lock_prefix();
    let valid_lock = !has_lock || supports_lock_with_class(inst, class);
    let has_static_trap = (code == Code::Aam_imm8 && inst.immediate8() == 0)
        || (code == Code::Ud2 && inst.len() == 2)
        || !valid_lock;
    let supported = (has_static_trap
        || match class {
            InstClass::EnvironmentCall => inst.len() == 3 && inst.immediate8() != 0,
            InstClass::Unsupported => false,
            _ => valid_lock,
        })
        && match code {
            Code::Iretd => mode == GuestMode::X86,
            Code::Iretq => mode == GuestMode::X86_64,
            _ => true,
        };
    let starts_block = matches!(class, InstClass::LoadMxcsr | InstClass::StoreMxcsr);
    let is_next_ip_branch = (matches!(class, InstClass::DirectJump) || inst.is_jcc_short_or_near())
        && inst.near_branch_target() == inst.next_ip();
    let ends_block = !is_next_ip_branch
        && (has_static_trap
            || class.is_control()
            || matches!(
                class,
                InstClass::LoadMxcsr | InstClass::PopFlags | InstClass::PopSegmentExit(_)
            ));
    DecodeInfo {
        supported,
        starts_block,
        is_next_ip_branch,
        ends_block,
        has_static_trap,
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum StatepointMode {
    None,
    Empty,
    Full,
}

#[must_use]
#[inline]
pub(crate) fn statepoint_mode_with_class(
    inst: &Instruction,
    class: InstClass,
    has_static_trap: bool,
    precise_faults: bool,
    deliver_pending_x87_exceptions: bool,
) -> StatepointMode {
    if has_static_trap
        || (class.is_control() && !is_next_ip_branch(inst))
        || class.requires_statepoint()
        || (precise_faults && class.requires_fp_statepoint())
        || (deliver_pending_x87_exceptions && delivers_pending_x87_with_class(inst, class))
    {
        return StatepointMode::Full;
    }
    let count = inst.op_count();
    let mut index = 0;
    while index < count {
        if is_memory_operand(inst.op_kind(index)) {
            return StatepointMode::Full;
        }
        index += 1;
    }
    if class.requires_fp_statepoint() {
        StatepointMode::Empty
    } else {
        StatepointMode::None
    }
}

#[must_use]
#[inline]
pub(crate) fn delivers_pending_x87(inst: &Instruction) -> bool {
    delivers_pending_x87_with_class(inst, instruction_class(inst.code()))
}

#[must_use]
#[inline]
pub(crate) fn delivers_pending_x87_with_class(inst: &Instruction, class: InstClass) -> bool {
    match class {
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
        | InstClass::StateRestore(aarch64_ir::LegacyStateFormat::X87Dword)
        | InstClass::StateSave(aarch64_ir::LegacyStateFormat::X87Word)
        | InstClass::StateSave(aarch64_ir::LegacyStateFormat::X87Dword)
        | InstClass::Nop => delivers_pending_x87_slow(inst, class),
        _ => false,
    }
}

#[cold]
#[inline(never)]
fn delivers_pending_x87_slow(inst: &Instruction, class: InstClass) -> bool {
    use iced_x86::Mnemonic;

    match class {
        InstClass::StateSave(aarch64_ir::LegacyStateFormat::X87Word)
        | InstClass::StateSave(aarch64_ir::LegacyStateFormat::X87Dword) => {
            !matches!(inst.code(), Code::Fnsave_m94byte | Code::Fnsave_m108byte)
                && !is_no_wait_x87_mnemonic(inst.mnemonic())
        }
        InstClass::Nop => matches!(
            inst.mnemonic(),
            Mnemonic::Fnop | Mnemonic::Feni | Mnemonic::Fdisi | Mnemonic::Fsetpm | Mnemonic::Frstpm
        ),
        _ => !is_no_wait_x87_mnemonic(inst.mnemonic()),
    }
}

#[inline]
const fn is_no_wait_x87_mnemonic(mnemonic: iced_x86::Mnemonic) -> bool {
    use iced_x86::Mnemonic;
    matches!(
        mnemonic,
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
    )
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
#[inline]
pub(crate) fn validate_instruction_with_class(inst: &Instruction, class: InstClass) -> Option<bool> {
    let code = inst.code();
    if code == Code::Aam_imm8 && inst.immediate8() == 0 {
        return Some(true);
    }
    if code == Code::Ud2 && inst.len() == 2 {
        return Some(true);
    }
    if inst.has_lock_prefix() {
        return Some(!supports_lock_with_class(inst, class));
    }
    if matches!(class, InstClass::EnvironmentCall) {
        return (inst.len() == 3 && inst.immediate8() != 0).then_some(false);
    }
    (!matches!(class, InstClass::Unsupported)).then_some(false)
}

#[must_use]
#[inline]
pub(crate) fn supports_instruction_with_class(
    inst: &Instruction,
    class: InstClass,
    has_static_trap: bool,
) -> bool {
    if has_static_trap {
        return true;
    }
    if matches!(class, InstClass::EnvironmentCall) {
        return inst.len() == 3 && inst.immediate8() != 0;
    }
    if !inst.has_lock_prefix() {
        return !matches!(class, InstClass::Unsupported);
    }
    supports_lock_with_class(inst, class)
}

#[must_use]
pub fn supports_instruction(inst: &Instruction) -> bool {
    let class = instruction_class(inst.code());
    supports_instruction_with_class(inst, class, static_trap_with_class(inst, class).is_some())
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

#[inline]
fn supports_lock_with_class(inst: &Instruction, class: InstClass) -> bool {
    inst.op_kind(0) == OpKind::Memory
        && matches!(
            class,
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
    if (matches!(class, InstClass::DirectJump) || inst.is_jcc_short_or_near())
        && inst.near_branch_target() == inst.next_ip()
    {
        return false;
    }
    static_trap_with_class(inst, class).is_some()
        || class.is_control()
        || matches!(
            class,
            InstClass::LoadMxcsr | InstClass::PopFlags | InstClass::PopSegmentExit(_)
        )
}

#[must_use]
#[inline]
pub fn is_next_ip_branch(inst: &Instruction) -> bool {
    (matches!(instruction_class(inst.code()), InstClass::DirectJump)
        || inst.is_jcc_short_or_near())
        && inst.near_branch_target() == inst.next_ip()
}

#[must_use]
pub(crate) fn is_terminator(inst: &Instruction) -> bool {
    let class = instruction_class(inst.code());
    static_trap_with_class(inst, class).is_some() || class.is_control()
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

#[must_use]
pub fn has_static_trap(inst: &Instruction) -> bool {
    static_trap(inst).is_some()
}

#[inline]
pub(crate) fn static_trap_with_class(
    inst: &Instruction,
    class: InstClass,
) -> Option<aarch64_ir::TrapKind> {
    if inst.code() == Code::Aam_imm8 && inst.immediate8() == 0 {
        return Some(aarch64_ir::TrapKind::DivideError);
    }
    if (inst.code() == Code::Ud2 && inst.len() == 2)
        || (inst.has_lock_prefix() && !supports_lock_with_class(inst, class))
    {
        return Some(aarch64_ir::TrapKind::InvalidOpcode);
    }
    None
}

pub(crate) fn static_trap(inst: &Instruction) -> Option<aarch64_ir::TrapKind> {
    static_trap_with_class(inst, instruction_class(inst.code()))
}

#[cfg(test)]
mod tests;
