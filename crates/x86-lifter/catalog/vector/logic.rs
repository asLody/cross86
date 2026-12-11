use iced_x86::Mnemonic;

use super::super::{InstClass, VectorLogicSem};

pub(super) const fn classify(mnemonic: Mnemonic) -> Option<InstClass> {
    let operation = match mnemonic {
        Mnemonic::Pand
        | Mnemonic::Andps
        | Mnemonic::Andpd
        | Mnemonic::Vpand
        | Mnemonic::Vandps
        | Mnemonic::Vandpd => VectorLogicSem::And,
        Mnemonic::Pandn
        | Mnemonic::Andnps
        | Mnemonic::Andnpd
        | Mnemonic::Vpandn
        | Mnemonic::Vandnps
        | Mnemonic::Vandnpd => VectorLogicSem::AndNot,
        Mnemonic::Por
        | Mnemonic::Orps
        | Mnemonic::Orpd
        | Mnemonic::Vpor
        | Mnemonic::Vorps
        | Mnemonic::Vorpd => VectorLogicSem::Or,
        Mnemonic::Pxor
        | Mnemonic::Xorps
        | Mnemonic::Xorpd
        | Mnemonic::Vpxor
        | Mnemonic::Vxorps
        | Mnemonic::Vxorpd => VectorLogicSem::Xor,
        _ => return None,
    };
    Some(InstClass::VectorLogic(operation))
}
