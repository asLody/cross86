use aarch64_ir::{ElementSize, VectorUnaryKind, VectorUnaryOp};
use iced_x86::Mnemonic;

use super::super::InstClass;

pub(super) const fn classify(mnemonic: Mnemonic) -> Option<InstClass> {
    let element = match mnemonic {
        Mnemonic::Pabsb | Mnemonic::Vpabsb => ElementSize::I8,
        Mnemonic::Pabsw | Mnemonic::Vpabsw => ElementSize::I16,
        Mnemonic::Pabsd | Mnemonic::Vpabsd => ElementSize::I32,
        _ => return None,
    };
    Some(InstClass::VectorUnary(VectorUnaryOp::new(
        VectorUnaryKind::Abs,
        element,
    )))
}
