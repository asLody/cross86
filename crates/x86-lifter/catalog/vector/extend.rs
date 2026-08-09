use aarch64_ir::{ElementSize, VectorExtendKind, VectorExtendOp};
use iced_x86::Mnemonic;

use super::super::InstClass;

macro_rules! extend_rules {
    ($($kind:ident $source:ident => $target:ident [$($mnemonic:ident),+];)+) => {
        const EXTENDS: &[(Mnemonic, VectorExtendOp)] = &[
            $($( (
                Mnemonic::$mnemonic,
                VectorExtendOp::new(
                    VectorExtendKind::$kind,
                    ElementSize::$source,
                    ElementSize::$target,
                ),
            ),)+)+
        ];
    };
}

extend_rules! {
    Sign I8 => I16 [Pmovsxbw, Vpmovsxbw];
    Sign I8 => I32 [Pmovsxbd, Vpmovsxbd];
    Sign I8 => I64 [Pmovsxbq, Vpmovsxbq];
    Sign I16 => I32 [Pmovsxwd, Vpmovsxwd];
    Sign I16 => I64 [Pmovsxwq, Vpmovsxwq];
    Sign I32 => I64 [Pmovsxdq, Vpmovsxdq];
    Zero I8 => I16 [Pmovzxbw, Vpmovzxbw];
    Zero I8 => I32 [Pmovzxbd, Vpmovzxbd];
    Zero I8 => I64 [Pmovzxbq, Vpmovzxbq];
    Zero I16 => I32 [Pmovzxwd, Vpmovzxwd];
    Zero I16 => I64 [Pmovzxwq, Vpmovzxwq];
    Zero I32 => I64 [Pmovzxdq, Vpmovzxdq];
}

pub(super) fn classify(mnemonic: Mnemonic) -> Option<InstClass> {
    EXTENDS
        .iter()
        .find(|(candidate, _)| *candidate == mnemonic)
        .map(|&(_, operation)| InstClass::VectorExtend(operation))
}
