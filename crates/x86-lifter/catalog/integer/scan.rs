use iced_x86::Mnemonic;

use super::super::{BitScanSem, InstClass, ZeroCountSem, operands::Operands};

pub(super) fn classify(mnemonic: Mnemonic, operands: Operands<'_>) -> Option<InstClass> {
    if !valid_operands(operands) {
        return None;
    }
    Some(match mnemonic {
        Mnemonic::Bsf => InstClass::BitScan(BitScanSem::Forward),
        Mnemonic::Bsr => InstClass::BitScan(BitScanSem::Reverse),
        Mnemonic::Lzcnt => InstClass::ZeroCount(ZeroCountSem::Leading),
        Mnemonic::Tzcnt => InstClass::ZeroCount(ZeroCountSem::Trailing),
        Mnemonic::Popcnt => InstClass::PopulationCount,
        _ => return None,
    })
}

fn valid_operands(operands: Operands<'_>) -> bool {
    operands.count() == 2
        && operands
            .register(0)
            .zip(operands.scalar(1))
            .is_some_and(|(dst, src)| matches!(dst, 16 | 32 | 64) && dst == src)
}
