use iced_x86::Mnemonic;

use super::super::{InstClass, VectorMultiplySem};

pub(super) const fn classify(mnemonic: Mnemonic) -> Option<InstClass> {
    let operation = match mnemonic {
        Mnemonic::Pmulhw | Mnemonic::Vpmulhw => VectorMultiplySem::HighSigned,
        Mnemonic::Pmulhuw | Mnemonic::Vpmulhuw => VectorMultiplySem::HighUnsigned,
        Mnemonic::Pmulhrsw | Mnemonic::Vpmulhrsw => VectorMultiplySem::RoundedHighSigned,
        Mnemonic::Pmaddwd | Mnemonic::Vpmaddwd => VectorMultiplySem::PairwiseAddSigned,
        Mnemonic::Pmaddubsw | Mnemonic::Vpmaddubsw => {
            VectorMultiplySem::PairwiseAddUnsignedSignedSaturating
        }
        Mnemonic::Pmuldq | Mnemonic::Vpmuldq => VectorMultiplySem::WidenEvenSigned,
        Mnemonic::Pmuludq | Mnemonic::Vpmuludq => VectorMultiplySem::WidenEvenUnsigned,
        _ => return None,
    };
    Some(InstClass::VectorMultiply(operation))
}
