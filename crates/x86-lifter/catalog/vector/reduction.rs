use iced_x86::Mnemonic;

use super::super::InstClass;

pub(super) const fn classify(mnemonic: Mnemonic) -> Option<InstClass> {
    match mnemonic {
        Mnemonic::Psadbw | Mnemonic::Vpsadbw => Some(InstClass::VectorSumAbsoluteDifferences),
        Mnemonic::Phminposuw | Mnemonic::Vphminposuw => Some(InstClass::VectorMinPosition),
        _ => None,
    }
}

pub(super) const fn classify_immediate(mnemonic: Mnemonic) -> Option<InstClass> {
    match mnemonic {
        Mnemonic::Mpsadbw | Mnemonic::Vmpsadbw => Some(InstClass::VectorWindowedSad),
        _ => None,
    }
}
