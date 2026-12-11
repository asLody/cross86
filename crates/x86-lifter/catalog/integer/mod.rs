mod arithmetic;
mod bit;
mod extend;
mod multiply;
mod scan;
mod shift;

use iced_x86::Mnemonic;

use super::{InstClass, operands::Operands};

pub(super) fn classify(mnemonic: Mnemonic, operands: Operands<'_>) -> Option<InstClass> {
    arithmetic::classify(mnemonic, operands)
        .or_else(|| bit::classify(mnemonic, operands))
        .or_else(|| extend::classify(mnemonic))
        .or_else(|| multiply::classify(mnemonic, operands))
        .or_else(|| scan::classify(mnemonic, operands))
        .or_else(|| shift::classify(mnemonic, operands))
}
