use aarch64_ir::{ElementSize, VectorNarrowKind, VectorNarrowOp};
use iced_x86::Mnemonic;

use super::super::InstClass;

pub(super) const fn classify(mnemonic: Mnemonic) -> Option<InstClass> {
    let (kind, element) = match mnemonic {
        Mnemonic::Packsswb | Mnemonic::Vpacksswb => (VectorNarrowKind::Signed, ElementSize::I16),
        Mnemonic::Packssdw | Mnemonic::Vpackssdw => (VectorNarrowKind::Signed, ElementSize::I32),
        Mnemonic::Packuswb | Mnemonic::Vpackuswb => {
            (VectorNarrowKind::SignedToUnsigned, ElementSize::I16)
        }
        Mnemonic::Packusdw | Mnemonic::Vpackusdw => {
            (VectorNarrowKind::SignedToUnsigned, ElementSize::I32)
        }
        _ => return None,
    };
    Some(InstClass::VectorNarrow(VectorNarrowOp::new(kind, element)))
}
