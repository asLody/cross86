use aarch64_ir::{ElementSize, VectorBinaryKind, VectorBinaryOp};
use iced_x86::Mnemonic;

use super::super::{InstClass, VectorTestSem};

pub(super) const fn classify_test(mnemonic: Mnemonic) -> Option<InstClass> {
    match mnemonic {
        Mnemonic::Ptest | Mnemonic::Vptest => Some(InstClass::VectorTest(VectorTestSem::AllBits)),
        Mnemonic::Vtestps => Some(InstClass::VectorTest(VectorTestSem::Sign32)),
        Mnemonic::Vtestpd => Some(InstClass::VectorTest(VectorTestSem::Sign64)),
        _ => None,
    }
}

#[derive(Copy, Clone)]
struct BinaryRule {
    mnemonic: Mnemonic,
    kind: VectorBinaryKind,
    element: ElementSize,
}

impl BinaryRule {
    const fn new(mnemonic: Mnemonic, kind: VectorBinaryKind, element: ElementSize) -> Self {
        Self {
            mnemonic,
            kind,
            element,
        }
    }

    const fn class(self) -> InstClass {
        InstClass::VectorBinary(VectorBinaryOp::new(self.kind, self.element))
    }
}

macro_rules! binary_rules {
    ($($kind:ident $element:ident => [$($mnemonic:ident),+];)+) => {
        const BINARY: &[BinaryRule] = &[
            $($(BinaryRule::new(
                Mnemonic::$mnemonic,
                VectorBinaryKind::$kind,
                ElementSize::$element,
            ),)+)+
        ];
    };
}

binary_rules! {
    Add I8 => [Paddb, Vpaddb];
    Add I16 => [Paddw, Vpaddw];
    Add I32 => [Paddd, Vpaddd];
    Add I64 => [Paddq, Vpaddq];
    Sub I8 => [Psubb, Vpsubb];
    Sub I16 => [Psubw, Vpsubw];
    Sub I32 => [Psubd, Vpsubd];
    Sub I64 => [Psubq, Vpsubq];
    Mul I16 => [Pmullw, Vpmullw];
    Mul I32 => [Pmulld, Vpmulld];
    SqAdd I8 => [Paddsb, Vpaddsb];
    SqAdd I16 => [Paddsw, Vpaddsw];
    UqAdd I8 => [Paddusb, Vpaddusb];
    UqAdd I16 => [Paddusw, Vpaddusw];
    SqSub I8 => [Psubsb, Vpsubsb];
    SqSub I16 => [Psubsw, Vpsubsw];
    UqSub I8 => [Psubusb, Vpsubusb];
    UqSub I16 => [Psubusw, Vpsubusw];
    CmpEq I8 => [Pcmpeqb, Vpcmpeqb];
    CmpEq I16 => [Pcmpeqw, Vpcmpeqw];
    CmpEq I32 => [Pcmpeqd, Vpcmpeqd];
    CmpEq I64 => [Pcmpeqq, Vpcmpeqq];
    CmpGt I8 => [Pcmpgtb, Vpcmpgtb];
    CmpGt I16 => [Pcmpgtw, Vpcmpgtw];
    CmpGt I32 => [Pcmpgtd, Vpcmpgtd];
    CmpGt I64 => [Pcmpgtq, Vpcmpgtq];
    Smin I8 => [Pminsb, Vpminsb];
    Smin I16 => [Pminsw, Vpminsw];
    Smin I32 => [Pminsd, Vpminsd];
    Smax I8 => [Pmaxsb, Vpmaxsb];
    Smax I16 => [Pmaxsw, Vpmaxsw];
    Smax I32 => [Pmaxsd, Vpmaxsd];
    Umin I8 => [Pminub, Vpminub];
    Umin I16 => [Pminuw, Vpminuw];
    Umin I32 => [Pminud, Vpminud];
    Umax I8 => [Pmaxub, Vpmaxub];
    Umax I16 => [Pmaxuw, Vpmaxuw];
    Umax I32 => [Pmaxud, Vpmaxud];
    UrhAdd I8 => [Pavgb, Vpavgb];
    UrhAdd I16 => [Pavgw, Vpavgw];
}

pub(super) fn classify(mnemonic: Mnemonic) -> Option<InstClass> {
    let sign = match mnemonic {
        Mnemonic::Psignb | Mnemonic::Vpsignb => Some(ElementSize::I8),
        Mnemonic::Psignw | Mnemonic::Vpsignw => Some(ElementSize::I16),
        Mnemonic::Psignd | Mnemonic::Vpsignd => Some(ElementSize::I32),
        _ => None,
    };
    if let Some(element) = sign {
        return Some(InstClass::VectorSign(element));
    }
    BINARY
        .iter()
        .find(|rule| rule.mnemonic == mnemonic)
        .copied()
        .map(BinaryRule::class)
}
