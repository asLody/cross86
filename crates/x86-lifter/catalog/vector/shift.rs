use aarch64_ir::{ElementSize, VectorShiftKind, VectorShiftOp};
use iced_x86::Mnemonic;

use super::super::InstClass;

#[derive(Copy, Clone)]
struct ShiftRule {
    mnemonic: Mnemonic,
    kind: VectorShiftKind,
    element: ElementSize,
}

impl ShiftRule {
    const fn new(mnemonic: Mnemonic, kind: VectorShiftKind, element: ElementSize) -> Self {
        Self {
            mnemonic,
            kind,
            element,
        }
    }

    const fn class(self) -> InstClass {
        InstClass::VectorShift(VectorShiftOp::new(self.kind, self.element))
    }
}

macro_rules! shift_rules {
    ($($kind:ident $element:ident => [$($mnemonic:ident),+];)+) => {
        const SHIFTS: &[ShiftRule] = &[
            $($(ShiftRule::new(
                Mnemonic::$mnemonic,
                VectorShiftKind::$kind,
                ElementSize::$element,
            ),)+)+
        ];
    };
}

shift_rules! {
    Left I16 => [Psllw, Vpsllw];
    Left I32 => [Pslld, Vpslld];
    Left I64 => [Psllq, Vpsllq];
    Right I16 => [Psrlw, Vpsrlw];
    Right I32 => [Psrld, Vpsrld];
    Right I64 => [Psrlq, Vpsrlq];
    RightSigned I16 => [Psraw, Vpsraw];
    RightSigned I32 => [Psrad, Vpsrad];
}

pub(super) fn classify(mnemonic: Mnemonic) -> Option<InstClass> {
    SHIFTS
        .iter()
        .find(|rule| rule.mnemonic == mnemonic)
        .copied()
        .map(ShiftRule::class)
}

pub(super) fn classify_variable(mnemonic: Mnemonic) -> Option<InstClass> {
    let operation = match mnemonic {
        Mnemonic::Vpsllvd => VectorShiftOp::new(VectorShiftKind::Left, ElementSize::I32),
        Mnemonic::Vpsllvq => VectorShiftOp::new(VectorShiftKind::Left, ElementSize::I64),
        Mnemonic::Vpsrlvd => VectorShiftOp::new(VectorShiftKind::Right, ElementSize::I32),
        Mnemonic::Vpsrlvq => VectorShiftOp::new(VectorShiftKind::Right, ElementSize::I64),
        Mnemonic::Vpsravd => VectorShiftOp::new(VectorShiftKind::RightSigned, ElementSize::I32),
        _ => return None,
    };
    Some(InstClass::VectorVariableShift(operation))
}
