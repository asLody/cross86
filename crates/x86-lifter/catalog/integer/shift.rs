use iced_x86::{Mnemonic, OpCodeOperandKind};

use super::super::{InstClass, RotateSem, ShiftSem, operands::Operands};

pub(super) fn classify(mnemonic: Mnemonic, operands: Operands<'_>) -> Option<InstClass> {
    Some(match mnemonic {
        Mnemonic::Shld if valid_funnel_operands(operands) => InstClass::FunnelShift(ShiftSem::Left),
        Mnemonic::Shrd if valid_funnel_operands(operands) => {
            InstClass::FunnelShift(ShiftSem::Right)
        }
        Mnemonic::Sal | Mnemonic::Shl if valid_operands(operands) => {
            InstClass::Shift(ShiftSem::Left)
        }
        Mnemonic::Shr if valid_operands(operands) => InstClass::Shift(ShiftSem::Right),
        Mnemonic::Sar if valid_operands(operands) => InstClass::Shift(ShiftSem::RightSigned),
        Mnemonic::Rol if valid_operands(operands) => InstClass::Rotate(RotateSem::Left),
        Mnemonic::Ror if valid_operands(operands) => InstClass::Rotate(RotateSem::Right),
        Mnemonic::Rcl if valid_operands(operands) => InstClass::Rotate(RotateSem::ThroughCarryLeft),
        Mnemonic::Rcr if valid_operands(operands) => {
            InstClass::Rotate(RotateSem::ThroughCarryRight)
        }
        _ => return None,
    })
}

fn valid_funnel_operands(operands: Operands<'_>) -> bool {
    operands.count() == 3
        && operands.same_scalar_width(0, 1)
        && operands.register(1).is_some()
        && matches!(
            operands.kind(2),
            Some(OpCodeOperandKind::imm8 | OpCodeOperandKind::cl)
        )
}

fn valid_operands(operands: Operands<'_>) -> bool {
    operands.count() == 2
        && operands.scalar(0).is_some()
        && matches!(
            operands.kind(1),
            Some(OpCodeOperandKind::imm8 | OpCodeOperandKind::imm8_const_1 | OpCodeOperandKind::cl)
        )
}
