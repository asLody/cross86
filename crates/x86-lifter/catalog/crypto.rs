use iced_x86::Mnemonic;

use super::{AesRoundSem, InstClass, operands::Operands};

pub(super) fn classify(mnemonic: Mnemonic, operands: Operands<'_>) -> Option<InstClass> {
    if matches!(
        mnemonic,
        Mnemonic::Aeskeygenassist | Mnemonic::Vaeskeygenassist
    ) && operands.is_vector_unary_immediate()
    {
        return Some(InstClass::AesKeyGenAssist);
    }
    if matches!(mnemonic, Mnemonic::Pclmulqdq | Mnemonic::Vpclmulqdq)
        && operands.is_vector_binary_immediate()
    {
        return Some(InstClass::PolynomialMultiply);
    }
    if matches!(mnemonic, Mnemonic::Aesimc | Mnemonic::Vaesimc) && operands.is_vector_unary() {
        return Some(InstClass::AesInverseMixColumns);
    }
    if operands.is_xmm_binary() || operands.is_ymm_binary() {
        let operation = match mnemonic {
            Mnemonic::Aesenc | Mnemonic::Vaesenc => AesRoundSem::Encrypt,
            Mnemonic::Aesenclast | Mnemonic::Vaesenclast => AesRoundSem::EncryptLast,
            Mnemonic::Aesdec | Mnemonic::Vaesdec => AesRoundSem::Decrypt,
            Mnemonic::Aesdeclast | Mnemonic::Vaesdeclast => AesRoundSem::DecryptLast,
            _ => {
                if operands.is_xmm_binary() {
                    return Some(match mnemonic {
                        Mnemonic::Sha1nexte => InstClass::Sha1Next,
                        Mnemonic::Sha1msg1 => InstClass::Sha1Message1,
                        Mnemonic::Sha1msg2 => InstClass::Sha1Message2,
                        Mnemonic::Sha256msg1 => InstClass::Sha256Message1,
                        Mnemonic::Sha256msg2 => InstClass::Sha256Message2,
                        Mnemonic::Sha256rnds2 => InstClass::Sha256Rounds2,
                        _ => return None,
                    });
                }
                return None;
            }
        };
        return Some(InstClass::AesRound(operation));
    }
    (mnemonic == Mnemonic::Sha1rnds4 && operands.is_xmm_binary_immediate())
        .then_some(InstClass::Sha1Rounds4)
}
