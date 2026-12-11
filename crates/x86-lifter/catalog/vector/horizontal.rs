use aarch64_ir::{
    ElementSize, FpBinaryForm, FpBinaryKind, FpBinaryOp, FpSize, VectorHorizontalKind,
    VectorHorizontalOp,
};
use iced_x86::Mnemonic;

use super::super::InstClass;

pub(super) const fn classify(mnemonic: Mnemonic) -> Option<InstClass> {
    let fp = match mnemonic {
        Mnemonic::Haddps | Mnemonic::Vhaddps => Some((FpBinaryKind::Add, FpSize::F32)),
        Mnemonic::Haddpd | Mnemonic::Vhaddpd => Some((FpBinaryKind::Add, FpSize::F64)),
        Mnemonic::Hsubps | Mnemonic::Vhsubps => Some((FpBinaryKind::Sub, FpSize::F32)),
        Mnemonic::Hsubpd | Mnemonic::Vhsubpd => Some((FpBinaryKind::Sub, FpSize::F64)),
        _ => None,
    };
    if let Some((kind, size)) = fp {
        return Some(InstClass::VectorFpHorizontal(FpBinaryOp::new(
            kind,
            size,
            FpBinaryForm::Packed,
        )));
    }
    let (kind, element) = match mnemonic {
        Mnemonic::Phaddw | Mnemonic::Vphaddw => (VectorHorizontalKind::Add, ElementSize::I16),
        Mnemonic::Phaddd | Mnemonic::Vphaddd => (VectorHorizontalKind::Add, ElementSize::I32),
        Mnemonic::Phaddsw | Mnemonic::Vphaddsw => {
            (VectorHorizontalKind::SignedSaturatingAdd, ElementSize::I16)
        }
        Mnemonic::Phsubw | Mnemonic::Vphsubw => (VectorHorizontalKind::Sub, ElementSize::I16),
        Mnemonic::Phsubd | Mnemonic::Vphsubd => (VectorHorizontalKind::Sub, ElementSize::I32),
        Mnemonic::Phsubsw | Mnemonic::Vphsubsw => {
            (VectorHorizontalKind::SignedSaturatingSub, ElementSize::I16)
        }
        _ => return None,
    };
    Some(InstClass::VectorHorizontal(VectorHorizontalOp::new(
        kind, element,
    )))
}
