use aarch64_ir::{
    FpBinaryForm, FpBinaryKind, FpBinaryOp, FpCompareKind, FpCompareOp, FpFmaKind, FpFmaOp,
    FpRoundingMode, FpSize, FpToIntOp,
};
use iced_x86::Mnemonic;

use super::super::InstClass;

#[derive(Copy, Clone)]
struct BinaryRule {
    mnemonic: Mnemonic,
    operation: FpBinaryOp,
}

impl BinaryRule {
    const fn new(mnemonic: Mnemonic, kind: FpBinaryKind, size: FpSize, form: FpBinaryForm) -> Self {
        Self {
            mnemonic,
            operation: FpBinaryOp::new(kind, size, form),
        }
    }
}

macro_rules! binary_rules {
    ($($form:ident $kind:ident $size:ident => [$($mnemonic:ident),+];)+) => {
        const BINARY: &[BinaryRule] = &[
            $($(BinaryRule::new(
                Mnemonic::$mnemonic,
                FpBinaryKind::$kind,
                FpSize::$size,
                FpBinaryForm::$form,
            ),)+)+
        ];
    };
}

binary_rules! {
    Packed Add F32 => [Addps, Vaddps];
    Packed Add F64 => [Addpd, Vaddpd];
    Packed Sub F32 => [Subps, Vsubps];
    Packed Sub F64 => [Subpd, Vsubpd];
    Packed Mul F32 => [Mulps, Vmulps];
    Packed Mul F64 => [Mulpd, Vmulpd];
    Packed Div F32 => [Divps, Vdivps];
    Packed Div F64 => [Divpd, Vdivpd];
    Packed Min F32 => [Minps, Vminps];
    Packed Min F64 => [Minpd, Vminpd];
    Packed Max F32 => [Maxps, Vmaxps];
    Packed Max F64 => [Maxpd, Vmaxpd];
    Scalar Add F32 => [Addss, Vaddss];
    Scalar Add F64 => [Addsd, Vaddsd];
    Scalar Sub F32 => [Subss, Vsubss];
    Scalar Sub F64 => [Subsd, Vsubsd];
    Scalar Mul F32 => [Mulss, Vmulss];
    Scalar Mul F64 => [Mulsd, Vmulsd];
    Scalar Div F32 => [Divss, Vdivss];
    Scalar Div F64 => [Divsd, Vdivsd];
    Scalar Min F32 => [Minss, Vminss];
    Scalar Min F64 => [Minsd, Vminsd];
    Scalar Max F32 => [Maxss, Vmaxss];
    Scalar Max F64 => [Maxsd, Vmaxsd];
}

#[derive(Copy, Clone)]
enum FmaOrder {
    Order132,
    Order213,
    Order231,
}

#[derive(Copy, Clone)]
struct FmaRule {
    mnemonic: Mnemonic,
    operation: FpFmaOp,
    form: FpBinaryForm,
    order: FmaOrder,
}

impl FmaRule {
    const fn new(
        mnemonic: Mnemonic,
        kind: FpFmaKind,
        size: FpSize,
        form: FpBinaryForm,
        order: FmaOrder,
    ) -> Self {
        Self {
            mnemonic,
            operation: FpFmaOp::new(kind, size),
            form,
            order,
        }
    }

    const fn class(self) -> InstClass {
        match (self.form, self.order) {
            (FpBinaryForm::Packed, FmaOrder::Order132) => InstClass::VectorFpFma132(self.operation),
            (FpBinaryForm::Packed, FmaOrder::Order213) => InstClass::VectorFpFma213(self.operation),
            (FpBinaryForm::Packed, FmaOrder::Order231) => InstClass::VectorFpFma231(self.operation),
            (FpBinaryForm::Scalar, FmaOrder::Order132) => InstClass::ScalarFpFma132(self.operation),
            (FpBinaryForm::Scalar, FmaOrder::Order213) => InstClass::ScalarFpFma213(self.operation),
            (FpBinaryForm::Scalar, FmaOrder::Order231) => InstClass::ScalarFpFma231(self.operation),
        }
    }
}

macro_rules! fma_rules {
    ($($kind:ident $size:ident $form:ident => [$op132:ident, $op213:ident, $op231:ident];)+) => {
        const FMA: &[FmaRule] = &[
            $(
                FmaRule::new(
                    Mnemonic::$op132,
                    FpFmaKind::$kind,
                    FpSize::$size,
                    FpBinaryForm::$form,
                    FmaOrder::Order132,
                ),
                FmaRule::new(
                    Mnemonic::$op213,
                    FpFmaKind::$kind,
                    FpSize::$size,
                    FpBinaryForm::$form,
                    FmaOrder::Order213,
                ),
                FmaRule::new(
                    Mnemonic::$op231,
                    FpFmaKind::$kind,
                    FpSize::$size,
                    FpBinaryForm::$form,
                    FmaOrder::Order231,
                ),
            )+
        ];
    };
}

fma_rules! {
    MulAdd F32 Packed => [Vfmadd132ps, Vfmadd213ps, Vfmadd231ps];
    MulAdd F64 Packed => [Vfmadd132pd, Vfmadd213pd, Vfmadd231pd];
    MulAdd F32 Scalar => [Vfmadd132ss, Vfmadd213ss, Vfmadd231ss];
    MulAdd F64 Scalar => [Vfmadd132sd, Vfmadd213sd, Vfmadd231sd];
    MulSub F32 Packed => [Vfmsub132ps, Vfmsub213ps, Vfmsub231ps];
    MulSub F64 Packed => [Vfmsub132pd, Vfmsub213pd, Vfmsub231pd];
    MulSub F32 Scalar => [Vfmsub132ss, Vfmsub213ss, Vfmsub231ss];
    MulSub F64 Scalar => [Vfmsub132sd, Vfmsub213sd, Vfmsub231sd];
    NegMulAdd F32 Packed => [Vfnmadd132ps, Vfnmadd213ps, Vfnmadd231ps];
    NegMulAdd F64 Packed => [Vfnmadd132pd, Vfnmadd213pd, Vfnmadd231pd];
    NegMulAdd F32 Scalar => [Vfnmadd132ss, Vfnmadd213ss, Vfnmadd231ss];
    NegMulAdd F64 Scalar => [Vfnmadd132sd, Vfnmadd213sd, Vfnmadd231sd];
    NegMulSub F32 Packed => [Vfnmsub132ps, Vfnmsub213ps, Vfnmsub231ps];
    NegMulSub F64 Packed => [Vfnmsub132pd, Vfnmsub213pd, Vfnmsub231pd];
    NegMulSub F32 Scalar => [Vfnmsub132ss, Vfnmsub213ss, Vfnmsub231ss];
    NegMulSub F64 Scalar => [Vfnmsub132sd, Vfnmsub213sd, Vfnmsub231sd];
    MulAddSub F32 Packed => [Vfmaddsub132ps, Vfmaddsub213ps, Vfmaddsub231ps];
    MulAddSub F64 Packed => [Vfmaddsub132pd, Vfmaddsub213pd, Vfmaddsub231pd];
    MulSubAdd F32 Packed => [Vfmsubadd132ps, Vfmsubadd213ps, Vfmsubadd231ps];
    MulSubAdd F64 Packed => [Vfmsubadd132pd, Vfmsubadd213pd, Vfmsubadd231pd];
}

pub(super) fn classify(mnemonic: Mnemonic) -> Option<InstClass> {
    FMA.iter()
        .find(|rule| rule.mnemonic == mnemonic)
        .map(|rule| rule.class())
        .or(match mnemonic {
            Mnemonic::Addsubps | Mnemonic::Vaddsubps => {
                Some(InstClass::VectorFpAddSub(FpSize::F32))
            }
            Mnemonic::Addsubpd | Mnemonic::Vaddsubpd => {
                Some(InstClass::VectorFpAddSub(FpSize::F64))
            }
            _ => None,
        })
        .or_else(|| {
            BINARY
                .iter()
                .find(|rule| rule.mnemonic == mnemonic)
                .map(|rule| InstClass::VectorFpBinary(rule.operation))
        })
        .or(match mnemonic {
            Mnemonic::Sqrtps | Mnemonic::Vsqrtps => Some(InstClass::VectorFpSqrt(FpSize::F32)),
            Mnemonic::Sqrtpd | Mnemonic::Vsqrtpd => Some(InstClass::VectorFpSqrt(FpSize::F64)),
            Mnemonic::Sqrtss | Mnemonic::Vsqrtss => Some(InstClass::ScalarFpSqrt(FpSize::F32)),
            Mnemonic::Sqrtsd | Mnemonic::Vsqrtsd => Some(InstClass::ScalarFpSqrt(FpSize::F64)),
            Mnemonic::Rcpps | Mnemonic::Vrcpps => Some(InstClass::VectorFpEstimate(
                aarch64_ir::FpEstimateKind::Reciprocal,
            )),
            Mnemonic::Rcpss | Mnemonic::Vrcpss => Some(InstClass::ScalarFpEstimate(
                aarch64_ir::FpEstimateKind::Reciprocal,
            )),
            Mnemonic::Rsqrtps | Mnemonic::Vrsqrtps => Some(InstClass::VectorFpEstimate(
                aarch64_ir::FpEstimateKind::ReciprocalSqrt,
            )),
            Mnemonic::Rsqrtss | Mnemonic::Vrsqrtss => Some(InstClass::ScalarFpEstimate(
                aarch64_ir::FpEstimateKind::ReciprocalSqrt,
            )),
            Mnemonic::Cvtps2dq | Mnemonic::Vcvtps2dq => Some(InstClass::VectorFpToSigned(
                FpToIntOp::new(FpSize::F32, FpRoundingMode::Current),
            )),
            Mnemonic::Cvttps2dq | Mnemonic::Vcvttps2dq => Some(InstClass::VectorFpToSigned(
                FpToIntOp::new(FpSize::F32, FpRoundingMode::TowardZero),
            )),
            Mnemonic::Cvtpd2dq | Mnemonic::Vcvtpd2dq => Some(InstClass::VectorFpToSigned(
                FpToIntOp::new(FpSize::F64, FpRoundingMode::Current),
            )),
            Mnemonic::Cvttpd2dq | Mnemonic::Vcvttpd2dq => Some(InstClass::VectorFpToSigned(
                FpToIntOp::new(FpSize::F64, FpRoundingMode::TowardZero),
            )),
            Mnemonic::Cvtdq2ps | Mnemonic::Vcvtdq2ps => {
                Some(InstClass::VectorSignedToFp(FpSize::F32))
            }
            Mnemonic::Cvtdq2pd | Mnemonic::Vcvtdq2pd => {
                Some(InstClass::VectorSignedToFp(FpSize::F64))
            }
            Mnemonic::Ucomiss | Mnemonic::Vucomiss => Some(InstClass::ScalarFpCompare(
                FpCompareOp::new(FpSize::F32, FpCompareKind::Quiet),
            )),
            Mnemonic::Ucomisd | Mnemonic::Vucomisd => Some(InstClass::ScalarFpCompare(
                FpCompareOp::new(FpSize::F64, FpCompareKind::Quiet),
            )),
            Mnemonic::Comiss | Mnemonic::Vcomiss => Some(InstClass::ScalarFpCompare(
                FpCompareOp::new(FpSize::F32, FpCompareKind::Signaling),
            )),
            Mnemonic::Comisd | Mnemonic::Vcomisd => Some(InstClass::ScalarFpCompare(
                FpCompareOp::new(FpSize::F64, FpCompareKind::Signaling),
            )),
            _ => None,
        })
}

pub(super) const fn classify_dot(mnemonic: Mnemonic) -> Option<InstClass> {
    match mnemonic {
        Mnemonic::Dpps | Mnemonic::Vdpps => Some(InstClass::VectorFpDot(FpSize::F32)),
        Mnemonic::Dppd | Mnemonic::Vdppd => Some(InstClass::VectorFpDot(FpSize::F64)),
        _ => None,
    }
}

pub(super) const fn classify_round(mnemonic: Mnemonic) -> Option<InstClass> {
    match mnemonic {
        Mnemonic::Roundps | Mnemonic::Vroundps => Some(InstClass::VectorFpRound(FpSize::F32)),
        Mnemonic::Roundpd | Mnemonic::Vroundpd => Some(InstClass::VectorFpRound(FpSize::F64)),
        Mnemonic::Roundss | Mnemonic::Vroundss => Some(InstClass::ScalarFpRound(FpSize::F32)),
        Mnemonic::Roundsd | Mnemonic::Vroundsd => Some(InstClass::ScalarFpRound(FpSize::F64)),
        _ => None,
    }
}

pub(super) const fn classify_mask_compare(mnemonic: Mnemonic) -> Option<InstClass> {
    match mnemonic {
        Mnemonic::Cmpss | Mnemonic::Vcmpss => Some(InstClass::ScalarFpMaskCompare(FpSize::F32)),
        Mnemonic::Cmpsd | Mnemonic::Vcmpsd => Some(InstClass::ScalarFpMaskCompare(FpSize::F64)),
        Mnemonic::Cmpps | Mnemonic::Vcmpps => Some(InstClass::VectorFpMaskCompare(FpSize::F32)),
        Mnemonic::Cmppd | Mnemonic::Vcmppd => Some(InstClass::VectorFpMaskCompare(FpSize::F64)),
        _ => None,
    }
}

pub(super) const fn classify_signed_to_fp(mnemonic: Mnemonic) -> Option<InstClass> {
    match mnemonic {
        Mnemonic::Cvtsi2ss | Mnemonic::Vcvtsi2ss => Some(InstClass::ScalarSignedToFp(FpSize::F32)),
        Mnemonic::Cvtsi2sd | Mnemonic::Vcvtsi2sd => Some(InstClass::ScalarSignedToFp(FpSize::F64)),
        _ => None,
    }
}

pub(super) const fn classify_fp_convert(mnemonic: Mnemonic) -> Option<InstClass> {
    match mnemonic {
        Mnemonic::Cvtss2sd | Mnemonic::Vcvtss2sd => Some(InstClass::ScalarFpConvert(FpSize::F64)),
        Mnemonic::Cvtsd2ss | Mnemonic::Vcvtsd2ss => Some(InstClass::ScalarFpConvert(FpSize::F32)),
        _ => None,
    }
}

pub(super) const fn classify_vector_fp_convert(mnemonic: Mnemonic) -> Option<InstClass> {
    match mnemonic {
        Mnemonic::Cvtps2pd | Mnemonic::Vcvtps2pd => Some(InstClass::VectorFpConvert(FpSize::F64)),
        Mnemonic::Cvtpd2ps | Mnemonic::Vcvtpd2ps => Some(InstClass::VectorFpConvert(FpSize::F32)),
        Mnemonic::Vcvtph2ps => Some(InstClass::VectorFp16ToFp32),
        _ => None,
    }
}

pub(super) const fn classify_fp_to_signed(mnemonic: Mnemonic) -> Option<InstClass> {
    let operation = match mnemonic {
        Mnemonic::Cvtss2si | Mnemonic::Vcvtss2si => {
            FpToIntOp::new(FpSize::F32, FpRoundingMode::Current)
        }
        Mnemonic::Cvtsd2si | Mnemonic::Vcvtsd2si => {
            FpToIntOp::new(FpSize::F64, FpRoundingMode::Current)
        }
        Mnemonic::Cvttss2si | Mnemonic::Vcvttss2si => {
            FpToIntOp::new(FpSize::F32, FpRoundingMode::TowardZero)
        }
        Mnemonic::Cvttsd2si | Mnemonic::Vcvttsd2si => {
            FpToIntOp::new(FpSize::F64, FpRoundingMode::TowardZero)
        }
        _ => return None,
    };
    Some(InstClass::ScalarFpToSigned(operation))
}
