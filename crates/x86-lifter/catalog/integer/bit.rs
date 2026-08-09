use iced_x86::Mnemonic;

use super::super::{BitTestSem, InstClass, operands::Operands};

pub(super) fn classify(mnemonic: Mnemonic, operands: Operands<'_>) -> Option<InstClass> {
    let operation = match mnemonic {
        Mnemonic::Bt => BitTestSem::Test,
        Mnemonic::Bts => BitTestSem::Set,
        Mnemonic::Btr => BitTestSem::Reset,
        Mnemonic::Btc => BitTestSem::Complement,
        _ => return None,
    };
    valid_operands(operands).then_some(InstClass::BitTest(operation))
}

fn valid_operands(operands: Operands<'_>) -> bool {
    operands.count() == 2
        && operands
            .scalar(0)
            .is_some_and(|bits| matches!(bits, 16 | 32 | 64))
        && (operands.same_scalar_width(0, 1) || operands.is_immediate(1))
}
