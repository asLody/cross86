use iced_x86::Mnemonic;

use super::super::{InstClass, WideMultiplySem, operands::Operands};

pub(super) fn classify(mnemonic: Mnemonic, operands: Operands<'_>) -> Option<InstClass> {
    if mnemonic == Mnemonic::Imul && imul(operands) {
        return Some(InstClass::Imul);
    }
    if operands.count() == 1 && matches!(operands.scalar(0), Some(8 | 16 | 32 | 64)) {
        return match mnemonic {
            Mnemonic::Imul => Some(InstClass::WideMultiply(WideMultiplySem::Signed)),
            Mnemonic::Mul => Some(InstClass::WideMultiply(WideMultiplySem::Unsigned)),
            _ => None,
        };
    }
    None
}

fn imul(operands: Operands<'_>) -> bool {
    let Some(dst) = operands.register(0) else {
        return false;
    };
    if !matches!(dst, 16 | 32 | 64) || operands.scalar(1) != Some(dst) {
        return false;
    }
    match operands.count() {
        2 => true,
        3 => operands.is_immediate(2),
        _ => false,
    }
}
