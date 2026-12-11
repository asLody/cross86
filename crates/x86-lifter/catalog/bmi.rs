use iced_x86::{Mnemonic, OpCodeOperandKind};

use super::{InstClass, LowestBitSem, ShiftSem, operands::Operands};

pub(super) fn classify(mnemonic: Mnemonic, operands: Operands<'_>) -> Option<InstClass> {
    Some(match mnemonic {
        Mnemonic::Rorx if rorx(operands) => InstClass::Rorx,
        Mnemonic::Andn if andn(operands) => InstClass::Andn,
        Mnemonic::Blsi if lowest_bit(operands) => InstClass::LowestBit(LowestBitSem::Isolate),
        Mnemonic::Blsmsk if lowest_bit(operands) => InstClass::LowestBit(LowestBitSem::Mask),
        Mnemonic::Blsr if lowest_bit(operands) => InstClass::LowestBit(LowestBitSem::Reset),
        Mnemonic::Shlx if bmi2_ternary(operands) => InstClass::VariableShift(ShiftSem::Left),
        Mnemonic::Shrx if bmi2_ternary(operands) => InstClass::VariableShift(ShiftSem::Right),
        Mnemonic::Sarx if bmi2_ternary(operands) => InstClass::VariableShift(ShiftSem::RightSigned),
        Mnemonic::Bzhi if bmi2_ternary(operands) => InstClass::Bzhi,
        Mnemonic::Bextr if bmi2_ternary(operands) => InstClass::Bextr,
        Mnemonic::Pdep if bmi2_ternary(operands) => InstClass::ParallelBitDeposit,
        Mnemonic::Pext if bmi2_ternary(operands) => InstClass::ParallelBitExtract,
        Mnemonic::Mulx if mulx(operands) => InstClass::Mulx,
        _ => return None,
    })
}

fn rorx(operands: Operands<'_>) -> bool {
    operands.count() == 3
        && operands
            .register(0)
            .zip(operands.scalar(1))
            .is_some_and(|(dst, src)| matches!(dst, 32 | 64) && dst == src)
        && operands.kind(2) == Some(OpCodeOperandKind::imm8)
}

fn andn(operands: Operands<'_>) -> bool {
    operands.count() == 3
        && operands
            .register(0)
            .zip(operands.register(1))
            .zip(operands.scalar(2))
            .is_some_and(|((dst, lhs), rhs)| matches!(dst, 32 | 64) && dst == lhs && dst == rhs)
}

fn lowest_bit(operands: Operands<'_>) -> bool {
    operands.count() == 2
        && operands
            .register(0)
            .zip(operands.scalar(1))
            .is_some_and(|(dst, src)| matches!(dst, 32 | 64) && dst == src)
}

fn bmi2_ternary(operands: Operands<'_>) -> bool {
    operands.count() == 3
        && operands
            .register(0)
            .zip(operands.scalar(1))
            .zip(operands.register(2))
            .is_some_and(|((dst, src), count)| matches!(dst, 32 | 64) && dst == src && dst == count)
}

fn mulx(operands: Operands<'_>) -> bool {
    operands.count() == 3
        && operands
            .register(0)
            .zip(operands.register(1))
            .zip(operands.scalar(2))
            .is_some_and(|((high, low), src)| matches!(high, 32 | 64) && high == low && high == src)
}
