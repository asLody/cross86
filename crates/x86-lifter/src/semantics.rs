use aarch64_ir::{GuestMode, Type};
use iced_x86::{Code, Instruction};

/// Architectural operand type of a near return.
///
/// Long mode always pops a 64-bit RIP. The operand-size prefix accepted by
/// decoders as `Retnw` does not select a 16-bit return target in that mode.
#[must_use]
pub const fn near_return_type(mode: GuestMode, code: Code) -> Option<Type> {
    match (mode, code) {
        (GuestMode::X86_64, Code::Retnw | Code::Retnw_imm16 | Code::Retnq | Code::Retnq_imm16) => {
            Some(Type::I64)
        }
        (GuestMode::X86, Code::Retnw | Code::Retnw_imm16) => Some(Type::I16),
        (GuestMode::X86, Code::Retnd | Code::Retnd_imm16) => Some(Type::I32),
        _ => None,
    }
}

/// Total architectural RSP/ESP advance performed by a near return.
#[must_use]
pub fn near_return_stack_increment(mode: GuestMode, instruction: &Instruction) -> Option<u64> {
    let target_bytes = u64::from(near_return_type(mode, instruction.code())?.bit_width()?) / 8;
    let extra = match instruction.code() {
        Code::Retnw_imm16 | Code::Retnd_imm16 | Code::Retnq_imm16 => {
            u64::from(instruction.immediate16())
        }
        Code::Retnw | Code::Retnd | Code::Retnq => 0,
        _ => return None,
    };
    target_bytes.checked_add(extra)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_mode_ignores_near_return_operand_size_prefix() {
        let mut instruction = Instruction::new();
        instruction.set_code(Code::Retnw_imm16);
        instruction.set_immediate16(8);
        assert_eq!(
            near_return_type(GuestMode::X86_64, instruction.code()),
            Some(Type::I64)
        );
        assert_eq!(
            near_return_stack_increment(GuestMode::X86_64, &instruction),
            Some(16)
        );
    }

    #[test]
    fn protected_mode_keeps_near_return_operand_size() {
        assert_eq!(
            near_return_type(GuestMode::X86, Code::Retnw),
            Some(Type::I16)
        );
        assert_eq!(
            near_return_type(GuestMode::X86, Code::Retnd),
            Some(Type::I32)
        );
    }
}
