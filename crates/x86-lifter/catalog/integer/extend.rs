use iced_x86::Mnemonic;

use super::super::InstClass;

pub(super) const fn classify(mnemonic: Mnemonic) -> Option<InstClass> {
    Some(match mnemonic {
        Mnemonic::Cbw => InstClass::Cbw,
        Mnemonic::Cwde => InstClass::Cwde,
        Mnemonic::Cdqe => InstClass::Cdqe,
        Mnemonic::Cwd => InstClass::Cwd,
        Mnemonic::Cdq => InstClass::Cdq,
        Mnemonic::Cqo => InstClass::Cqo,
        _ => return None,
    })
}
