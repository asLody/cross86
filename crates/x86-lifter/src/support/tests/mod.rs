use aarch64_ir::{
    ElementSize, FpBinaryForm, FpBinaryKind, FpBinaryOp, FpCompareKind, FpCompareOp,
    FpRoundingMode, FpSize, FpToIntOp, GuestMode, VectorBinaryKind, VectorBinaryOp, VectorExtendKind,
    VectorExtendOp, VectorHorizontalKind, VectorHorizontalOp, VectorNarrowKind, VectorNarrowOp,
    VectorShiftKind, VectorShiftOp, VectorUnaryKind, VectorUnaryOp,
};
use iced_x86::{Code, Instruction};

use super::{
    InstClass, ends_block, instruction_class, supports_code, supports_in_mode,
    supports_instruction,
};
use crate::{
    BinarySem, LegacyAdjustSem, ShiftSem, VectorLogicSem, VectorMultiplySem, VectorPermuteSem,
    WideMultiplySem,
};

mod coverage;
mod scalar;
mod stack;
mod vector;

fn vector_binary(kind: VectorBinaryKind, element: ElementSize) -> InstClass {
    InstClass::VectorBinary(VectorBinaryOp::new(kind, element))
}

fn vector_fp_binary(kind: FpBinaryKind, size: FpSize) -> InstClass {
    InstClass::VectorFpBinary(FpBinaryOp::new(kind, size, FpBinaryForm::Packed))
}

fn scalar_fp_binary(kind: FpBinaryKind, size: FpSize) -> InstClass {
    InstClass::VectorFpBinary(FpBinaryOp::new(kind, size, FpBinaryForm::Scalar))
}

fn vector_shift(kind: VectorShiftKind, element: ElementSize) -> InstClass {
    InstClass::VectorShift(VectorShiftOp::new(kind, element))
}

fn vector_narrow(kind: VectorNarrowKind, element: ElementSize) -> InstClass {
    InstClass::VectorNarrow(VectorNarrowOp::new(kind, element))
}

fn vector_extend(kind: VectorExtendKind, source: ElementSize, target: ElementSize) -> InstClass {
    InstClass::VectorExtend(VectorExtendOp::new(kind, source, target))
}

fn vector_horizontal(kind: VectorHorizontalKind, element: ElementSize) -> InstClass {
    InstClass::VectorHorizontal(VectorHorizontalOp::new(kind, element))
}
