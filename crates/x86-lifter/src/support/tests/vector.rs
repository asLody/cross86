use super::*;

#[test]
fn classifies_vector_families_exactly() {
    assert!(supports_code(Code::Movaps_xmm_xmmm128));
    assert!(supports_code(Code::Movdqu_xmmm128_xmm));
    assert_eq!(
        instruction_class(Code::Pand_xmm_xmmm128),
        InstClass::VectorLogic(VectorLogicSem::And)
    );
    assert_eq!(
        instruction_class(Code::Pandn_xmm_xmmm128),
        InstClass::VectorLogic(VectorLogicSem::AndNot)
    );
    assert_eq!(
        instruction_class(Code::Orpd_xmm_xmmm128),
        InstClass::VectorLogic(VectorLogicSem::Or)
    );
    assert_eq!(
        instruction_class(Code::VEX_Vpxor_xmm_xmm_xmmm128),
        InstClass::VectorLogic(VectorLogicSem::Xor)
    );
    assert_eq!(
        instruction_class(Code::Paddb_xmm_xmmm128),
        vector_binary(VectorBinaryKind::Add, ElementSize::I8)
    );
    assert_eq!(
        instruction_class(Code::Psubq_xmm_xmmm128),
        vector_binary(VectorBinaryKind::Sub, ElementSize::I64)
    );
    assert_eq!(
        instruction_class(Code::VEX_Vpaddd_xmm_xmm_xmmm128),
        vector_binary(VectorBinaryKind::Add, ElementSize::I32)
    );
    assert_eq!(
        instruction_class(Code::Paddusb_xmm_xmmm128),
        vector_binary(VectorBinaryKind::UqAdd, ElementSize::I8)
    );
    assert_eq!(
        instruction_class(Code::Psubsw_xmm_xmmm128),
        vector_binary(VectorBinaryKind::SqSub, ElementSize::I16)
    );
    assert_eq!(
        instruction_class(Code::Pcmpeqq_xmm_xmmm128),
        vector_binary(VectorBinaryKind::CmpEq, ElementSize::I64)
    );
    assert_eq!(
        instruction_class(Code::Pminud_xmm_xmmm128),
        vector_binary(VectorBinaryKind::Umin, ElementSize::I32)
    );
    assert_eq!(
        instruction_class(Code::Pavgw_xmm_xmmm128),
        vector_binary(VectorBinaryKind::UrhAdd, ElementSize::I16)
    );
    assert_eq!(
        instruction_class(Code::Punpcklbw_xmm_xmmm128),
        vector_binary(VectorBinaryKind::Zip1, ElementSize::I8)
    );
    assert_eq!(
        instruction_class(Code::Punpckhqdq_xmm_xmmm128),
        vector_binary(VectorBinaryKind::Zip2, ElementSize::I64)
    );
    assert_eq!(
        instruction_class(Code::Pmulld_xmm_xmmm128),
        vector_binary(VectorBinaryKind::Mul, ElementSize::I32)
    );
    assert_eq!(
        instruction_class(Code::Pabsd_xmm_xmmm128),
        InstClass::VectorUnary(VectorUnaryOp::new(VectorUnaryKind::Abs, ElementSize::I32,))
    );
    assert_eq!(
        instruction_class(Code::VEX_Vpabsd_xmm_xmmm128),
        InstClass::VectorUnary(VectorUnaryOp::new(VectorUnaryKind::Abs, ElementSize::I32,))
    );
    for code in [Code::Movq_mm_rm64, Code::Movq_rm64_mm] {
        assert_eq!(instruction_class(code), InstClass::MmxMove, "{code:?}");
    }
    for code in [Code::Pinsrw_mm_r32m16_imm8, Code::Pinsrw_mm_r64m16_imm8] {
        assert_eq!(
            instruction_class(code),
            InstClass::MmxInsertWord,
            "{code:?}"
        );
    }
    for code in [Code::Pextrw_r32_mm_imm8, Code::Pextrw_r64_mm_imm8] {
        assert_eq!(
            instruction_class(code),
            InstClass::MmxExtractWord,
            "{code:?}"
        );
    }
    for code in [Code::Pmovmskb_r32_mm, Code::Pmovmskb_r64_mm] {
        assert_eq!(instruction_class(code), InstClass::MmxByteMask, "{code:?}");
    }
    for (code, kind, element) in [
        (
            Code::Phaddw_mm_mmm64,
            VectorHorizontalKind::Add,
            ElementSize::I16,
        ),
        (
            Code::Phaddd_mm_mmm64,
            VectorHorizontalKind::Add,
            ElementSize::I32,
        ),
        (
            Code::Phaddsw_mm_mmm64,
            VectorHorizontalKind::SignedSaturatingAdd,
            ElementSize::I16,
        ),
        (
            Code::Phsubw_mm_mmm64,
            VectorHorizontalKind::Sub,
            ElementSize::I16,
        ),
        (
            Code::Phsubd_mm_mmm64,
            VectorHorizontalKind::Sub,
            ElementSize::I32,
        ),
        (
            Code::Phsubsw_mm_mmm64,
            VectorHorizontalKind::SignedSaturatingSub,
            ElementSize::I16,
        ),
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::MmxHorizontal(VectorHorizontalOp::new(kind, element)),
            "{code:?}"
        );
    }
    for (code, class) in [
        (
            Code::Cvtpi2ps_xmm_mmm64,
            InstClass::MmxSignedToFp(FpSize::F32),
        ),
        (
            Code::Cvtpi2pd_xmm_mmm64,
            InstClass::MmxSignedToFp(FpSize::F64),
        ),
        (
            Code::Cvtps2pi_mm_xmmm64,
            InstClass::MmxFpToSigned(FpToIntOp::new(FpSize::F32, FpRoundingMode::Current)),
        ),
        (
            Code::Cvttps2pi_mm_xmmm64,
            InstClass::MmxFpToSigned(FpToIntOp::new(FpSize::F32, FpRoundingMode::TowardZero)),
        ),
        (
            Code::Cvtpd2pi_mm_xmmm128,
            InstClass::MmxFpToSigned(FpToIntOp::new(FpSize::F64, FpRoundingMode::Current)),
        ),
        (
            Code::Cvttpd2pi_mm_xmmm128,
            InstClass::MmxFpToSigned(FpToIntOp::new(FpSize::F64, FpRoundingMode::TowardZero)),
        ),
    ] {
        assert_eq!(instruction_class(code), class, "{code:?}");
    }
    for code in [Code::Extrq_xmm_imm8_imm8, Code::Extrq_xmm_xmm] {
        assert_eq!(
            instruction_class(code),
            InstClass::VectorBitExtract,
            "{code:?}"
        );
    }
    for code in [Code::Insertq_xmm_xmm_imm8_imm8, Code::Insertq_xmm_xmm] {
        assert_eq!(
            instruction_class(code),
            InstClass::VectorBitInsert,
            "{code:?}"
        );
    }
    assert!(supports_code(Code::VEX_Vmovaps_xmm_xmmm128));
    assert!(supports_code(Code::VEX_Vmovaps_ymm_ymmm256));
    assert!(supports_code(Code::Movapd_xmm_xmmm128));
    assert!(supports_code(Code::Movupd_xmm_xmmm128));
    assert!(supports_code(Code::VEX_Vmovapd_xmm_xmmm128));
    assert!(supports_code(Code::VEX_Vmovupd_ymm_ymmm256));
    for code in [Code::Lddqu_xmm_m128, Code::VEX_Vlddqu_xmm_m128] {
        assert_eq!(instruction_class(code), InstClass::Mov, "{code:?}");
    }
    assert_eq!(
        instruction_class(Code::VEX_Vlddqu_ymm_m256),
        InstClass::VectorMove256
    );
    for code in [
        Code::VEX_Vmaskmovps_xmm_xmm_m128,
        Code::VEX_Vmaskmovps_ymm_ymm_m256,
        Code::VEX_Vmaskmovps_m128_xmm_xmm,
        Code::VEX_Vmaskmovps_m256_ymm_ymm,
        Code::VEX_Vpmaskmovd_xmm_xmm_m128,
        Code::VEX_Vpmaskmovd_ymm_ymm_m256,
        Code::VEX_Vpmaskmovd_m128_xmm_xmm,
        Code::VEX_Vpmaskmovd_m256_ymm_ymm,
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::VectorMaskedMove(ElementSize::I32),
            "{code:?}"
        );
    }
    assert_eq!(
        instruction_class(Code::VEX_Vmaskmovdqu_rDI_xmm_xmm),
        InstClass::VectorMaskedMove(ElementSize::I8)
    );
    for code in [
        Code::VEX_Vmaskmovpd_xmm_xmm_m128,
        Code::VEX_Vmaskmovpd_ymm_ymm_m256,
        Code::VEX_Vmaskmovpd_m128_xmm_xmm,
        Code::VEX_Vmaskmovpd_m256_ymm_ymm,
        Code::VEX_Vpmaskmovq_xmm_xmm_m128,
        Code::VEX_Vpmaskmovq_ymm_ymm_m256,
        Code::VEX_Vpmaskmovq_m128_xmm_xmm,
        Code::VEX_Vpmaskmovq_m256_ymm_ymm,
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::VectorMaskedMove(ElementSize::I64),
            "{code:?}"
        );
    }
    for (code, size) in [
        (Code::Dpps_xmm_xmmm128_imm8, FpSize::F32),
        (Code::VEX_Vdpps_xmm_xmm_xmmm128_imm8, FpSize::F32),
        (Code::VEX_Vdpps_ymm_ymm_ymmm256_imm8, FpSize::F32),
        (Code::Dppd_xmm_xmmm128_imm8, FpSize::F64),
        (Code::VEX_Vdppd_xmm_xmm_xmmm128_imm8, FpSize::F64),
    ] {
        assert_eq!(instruction_class(code), InstClass::VectorFpDot(size));
    }
    for code in [
        Code::Phminposuw_xmm_xmmm128,
        Code::VEX_Vphminposuw_xmm_xmmm128,
    ] {
        assert_eq!(instruction_class(code), InstClass::VectorMinPosition);
    }
    for code in [
        Code::Mpsadbw_xmm_xmmm128_imm8,
        Code::VEX_Vmpsadbw_xmm_xmm_xmmm128_imm8,
        Code::VEX_Vmpsadbw_ymm_ymm_ymmm256_imm8,
    ] {
        assert_eq!(instruction_class(code), InstClass::VectorWindowedSad);
    }
    for (code, kind, element) in [
        (
            Code::VEX_Vpsllvd_xmm_xmm_xmmm128,
            VectorShiftKind::Left,
            ElementSize::I32,
        ),
        (
            Code::VEX_Vpsllvd_ymm_ymm_ymmm256,
            VectorShiftKind::Left,
            ElementSize::I32,
        ),
        (
            Code::VEX_Vpsllvq_xmm_xmm_xmmm128,
            VectorShiftKind::Left,
            ElementSize::I64,
        ),
        (
            Code::VEX_Vpsllvq_ymm_ymm_ymmm256,
            VectorShiftKind::Left,
            ElementSize::I64,
        ),
        (
            Code::VEX_Vpsrlvd_xmm_xmm_xmmm128,
            VectorShiftKind::Right,
            ElementSize::I32,
        ),
        (
            Code::VEX_Vpsrlvd_ymm_ymm_ymmm256,
            VectorShiftKind::Right,
            ElementSize::I32,
        ),
        (
            Code::VEX_Vpsrlvq_xmm_xmm_xmmm128,
            VectorShiftKind::Right,
            ElementSize::I64,
        ),
        (
            Code::VEX_Vpsrlvq_ymm_ymm_ymmm256,
            VectorShiftKind::Right,
            ElementSize::I64,
        ),
        (
            Code::VEX_Vpsravd_xmm_xmm_xmmm128,
            VectorShiftKind::RightSigned,
            ElementSize::I32,
        ),
        (
            Code::VEX_Vpsravd_ymm_ymm_ymmm256,
            VectorShiftKind::RightSigned,
            ElementSize::I32,
        ),
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::VectorVariableShift(VectorShiftOp::new(kind, element)),
            "{code:?}"
        );
    }
    assert_eq!(
        instruction_class(Code::VEX_Vpxor_ymm_ymm_ymmm256),
        InstClass::VectorLogic(VectorLogicSem::Xor)
    );
    assert_eq!(
        instruction_class(Code::VEX_Vpaddd_ymm_ymm_ymmm256),
        vector_binary(VectorBinaryKind::Add, ElementSize::I32)
    );
    assert!(!supports_code(Code::EVEX_Vpaddd_xmm_k1z_xmm_xmmm128b32));
}

#[test]
fn classifies_polynomial_multiply_widths() {
    for code in [
        Code::Pclmulqdq_xmm_xmmm128_imm8,
        Code::VEX_Vpclmulqdq_xmm_xmm_xmmm128_imm8,
        Code::VEX_Vpclmulqdq_ymm_ymm_ymmm256_imm8,
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::PolynomialMultiply,
            "{code:?}"
        );
    }
    assert!(!supports_code(Code::EVEX_Vpclmulqdq_xmm_xmm_xmmm128_imm8));
}

#[test]
fn classifies_non_temporal_vector_stores() {
    for code in [Code::Movntss_m32_xmm, Code::Movntsd_m64_xmm] {
        assert_eq!(
            instruction_class(code),
            InstClass::StoreNonTemporal,
            "{code:?}"
        );
    }
    for code in [
        Code::Movntps_m128_xmm,
        Code::Movntpd_m128_xmm,
        Code::Movntdq_m128_xmm,
        Code::VEX_Vmovntps_m128_xmm,
        Code::VEX_Vmovntps_m256_ymm,
        Code::VEX_Vmovntpd_m128_xmm,
        Code::VEX_Vmovntpd_m256_ymm,
        Code::VEX_Vmovntdq_m128_xmm,
        Code::VEX_Vmovntdq_m256_ymm,
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::VectorStoreNonTemporal,
            "{code:?}"
        );
    }
}

#[test]
fn classifies_non_temporal_vector_loads() {
    for code in [
        Code::Movntdqa_xmm_m128,
        Code::VEX_Vmovntdqa_xmm_m128,
        Code::VEX_Vmovntdqa_ymm_m256,
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::VectorLoadNonTemporal,
            "{code:?}"
        );
    }
}

#[test]
fn classifies_packed_fp_arithmetic() {
    assert_eq!(
        instruction_class(Code::Addps_xmm_xmmm128),
        vector_fp_binary(FpBinaryKind::Add, FpSize::F32)
    );
    assert_eq!(
        instruction_class(Code::Divpd_xmm_xmmm128),
        vector_fp_binary(FpBinaryKind::Div, FpSize::F64)
    );
    assert_eq!(
        instruction_class(Code::VEX_Vmulps_xmm_xmm_xmmm128),
        vector_fp_binary(FpBinaryKind::Mul, FpSize::F32)
    );
    assert_eq!(
        instruction_class(Code::VEX_Vaddps_ymm_ymm_ymmm256),
        vector_fp_binary(FpBinaryKind::Add, FpSize::F32)
    );
}

#[test]
fn classifies_scalar_fp_arithmetic() {
    assert_eq!(
        instruction_class(Code::Addss_xmm_xmmm32),
        scalar_fp_binary(FpBinaryKind::Add, FpSize::F32)
    );
    assert_eq!(
        instruction_class(Code::Divsd_xmm_xmmm64),
        scalar_fp_binary(FpBinaryKind::Div, FpSize::F64)
    );
    assert_eq!(
        instruction_class(Code::VEX_Vmulss_xmm_xmm_xmmm32),
        scalar_fp_binary(FpBinaryKind::Mul, FpSize::F32)
    );
}

#[test]
fn classifies_scalar_fp_moves() {
    for (code, size) in [
        (Code::Movss_xmm_xmmm32, FpSize::F32),
        (Code::Movss_xmmm32_xmm, FpSize::F32),
        (Code::VEX_Vmovss_xmm_xmm_xmm, FpSize::F32),
        (Code::VEX_Vmovss_xmm_m32, FpSize::F32),
        (Code::VEX_Vmovss_xmm_xmm_xmm_0F11, FpSize::F32),
        (Code::VEX_Vmovss_m32_xmm, FpSize::F32),
        (Code::Movsd_xmm_xmmm64, FpSize::F64),
        (Code::Movsd_xmmm64_xmm, FpSize::F64),
        (Code::VEX_Vmovsd_xmm_xmm_xmm, FpSize::F64),
        (Code::VEX_Vmovsd_xmm_m64, FpSize::F64),
        (Code::VEX_Vmovsd_xmm_xmm_xmm_0F11, FpSize::F64),
        (Code::VEX_Vmovsd_m64_xmm, FpSize::F64),
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::ScalarFpMove(size),
            "{code:?}"
        );
    }
}

#[test]
fn classifies_scalar_fp_compares() {
    for (code, expected) in [
        (
            Code::Ucomiss_xmm_xmmm32,
            FpCompareOp::new(FpSize::F32, FpCompareKind::Quiet),
        ),
        (
            Code::VEX_Vucomiss_xmm_xmmm32,
            FpCompareOp::new(FpSize::F32, FpCompareKind::Quiet),
        ),
        (
            Code::Ucomisd_xmm_xmmm64,
            FpCompareOp::new(FpSize::F64, FpCompareKind::Quiet),
        ),
        (
            Code::VEX_Vucomisd_xmm_xmmm64,
            FpCompareOp::new(FpSize::F64, FpCompareKind::Quiet),
        ),
        (
            Code::Comiss_xmm_xmmm32,
            FpCompareOp::new(FpSize::F32, FpCompareKind::Signaling),
        ),
        (
            Code::VEX_Vcomiss_xmm_xmmm32,
            FpCompareOp::new(FpSize::F32, FpCompareKind::Signaling),
        ),
        (
            Code::Comisd_xmm_xmmm64,
            FpCompareOp::new(FpSize::F64, FpCompareKind::Signaling),
        ),
        (
            Code::VEX_Vcomisd_xmm_xmmm64,
            FpCompareOp::new(FpSize::F64, FpCompareKind::Signaling),
        ),
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::ScalarFpCompare(expected)
        );
    }
}

#[test]
fn classifies_fp_square_roots() {
    assert_eq!(
        instruction_class(Code::Sqrtps_xmm_xmmm128),
        InstClass::VectorFpSqrt(FpSize::F32)
    );
    assert_eq!(
        instruction_class(Code::VEX_Vsqrtpd_xmm_xmmm128),
        InstClass::VectorFpSqrt(FpSize::F64)
    );
    assert_eq!(
        instruction_class(Code::Sqrtss_xmm_xmmm32),
        InstClass::ScalarFpSqrt(FpSize::F32)
    );
    assert_eq!(
        instruction_class(Code::VEX_Vsqrtsd_xmm_xmm_xmmm64),
        InstClass::ScalarFpSqrt(FpSize::F64)
    );
}

#[test]
fn classifies_scalar_signed_integer_to_fp() {
    for (code, expected) in [
        (Code::Cvtsi2ss_xmm_rm32, FpSize::F32),
        (Code::Cvtsi2ss_xmm_rm64, FpSize::F32),
        (Code::Cvtsi2sd_xmm_rm32, FpSize::F64),
        (Code::Cvtsi2sd_xmm_rm64, FpSize::F64),
        (Code::VEX_Vcvtsi2ss_xmm_xmm_rm32, FpSize::F32),
        (Code::VEX_Vcvtsi2ss_xmm_xmm_rm64, FpSize::F32),
        (Code::VEX_Vcvtsi2sd_xmm_xmm_rm32, FpSize::F64),
        (Code::VEX_Vcvtsi2sd_xmm_xmm_rm64, FpSize::F64),
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::ScalarSignedToFp(expected)
        );
    }
    assert!(!supports_code(Code::EVEX_Vcvtsi2sd_xmm_xmm_rm64_er));
}

#[test]
fn classifies_scalar_fp_to_signed_integer() {
    for (code, expected) in [
        (
            Code::Cvttss2si_r32_xmmm32,
            FpToIntOp::new(FpSize::F32, FpRoundingMode::TowardZero),
        ),
        (
            Code::Cvttss2si_r64_xmmm32,
            FpToIntOp::new(FpSize::F32, FpRoundingMode::TowardZero),
        ),
        (
            Code::VEX_Vcvttss2si_r32_xmmm32,
            FpToIntOp::new(FpSize::F32, FpRoundingMode::TowardZero),
        ),
        (
            Code::VEX_Vcvttss2si_r64_xmmm32,
            FpToIntOp::new(FpSize::F32, FpRoundingMode::TowardZero),
        ),
        (
            Code::Cvttsd2si_r32_xmmm64,
            FpToIntOp::new(FpSize::F64, FpRoundingMode::TowardZero),
        ),
        (
            Code::Cvttsd2si_r64_xmmm64,
            FpToIntOp::new(FpSize::F64, FpRoundingMode::TowardZero),
        ),
        (
            Code::VEX_Vcvttsd2si_r32_xmmm64,
            FpToIntOp::new(FpSize::F64, FpRoundingMode::TowardZero),
        ),
        (
            Code::VEX_Vcvttsd2si_r64_xmmm64,
            FpToIntOp::new(FpSize::F64, FpRoundingMode::TowardZero),
        ),
        (
            Code::Cvtss2si_r32_xmmm32,
            FpToIntOp::new(FpSize::F32, FpRoundingMode::Current),
        ),
        (
            Code::Cvtss2si_r64_xmmm32,
            FpToIntOp::new(FpSize::F32, FpRoundingMode::Current),
        ),
        (
            Code::VEX_Vcvtss2si_r32_xmmm32,
            FpToIntOp::new(FpSize::F32, FpRoundingMode::Current),
        ),
        (
            Code::VEX_Vcvtss2si_r64_xmmm32,
            FpToIntOp::new(FpSize::F32, FpRoundingMode::Current),
        ),
        (
            Code::Cvtsd2si_r32_xmmm64,
            FpToIntOp::new(FpSize::F64, FpRoundingMode::Current),
        ),
        (
            Code::Cvtsd2si_r64_xmmm64,
            FpToIntOp::new(FpSize::F64, FpRoundingMode::Current),
        ),
        (
            Code::VEX_Vcvtsd2si_r32_xmmm64,
            FpToIntOp::new(FpSize::F64, FpRoundingMode::Current),
        ),
        (
            Code::VEX_Vcvtsd2si_r64_xmmm64,
            FpToIntOp::new(FpSize::F64, FpRoundingMode::Current),
        ),
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::ScalarFpToSigned(expected),
            "{code:?}"
        );
    }
}

#[test]
fn classifies_wide_narrowing_conversions() {
    assert_eq!(
        instruction_class(Code::VEX_Vcvtpd2dq_xmm_ymmm256),
        InstClass::VectorFpToSignedPair(FpToIntOp::new(FpSize::F64, FpRoundingMode::Current,))
    );
    assert_eq!(
        instruction_class(Code::VEX_Vcvttpd2dq_xmm_ymmm256),
        InstClass::VectorFpToSignedPair(FpToIntOp::new(FpSize::F64, FpRoundingMode::TowardZero,))
    );
    assert_eq!(
        instruction_class(Code::VEX_Vcvtdq2pd_ymm_xmmm128),
        InstClass::VectorSignedToFpPair(FpSize::F64)
    );
}

#[test]
fn classifies_legacy_packed_shifts_by_direction_and_lane() {
    for (immediate, vector, expected) in [
        (
            Code::Psllw_xmm_imm8,
            Code::Psllw_xmm_xmmm128,
            vector_shift(VectorShiftKind::Left, ElementSize::I16),
        ),
        (
            Code::Pslld_xmm_imm8,
            Code::Pslld_xmm_xmmm128,
            vector_shift(VectorShiftKind::Left, ElementSize::I32),
        ),
        (
            Code::Psllq_xmm_imm8,
            Code::Psllq_xmm_xmmm128,
            vector_shift(VectorShiftKind::Left, ElementSize::I64),
        ),
        (
            Code::Psrlw_xmm_imm8,
            Code::Psrlw_xmm_xmmm128,
            vector_shift(VectorShiftKind::Right, ElementSize::I16),
        ),
        (
            Code::Psrld_xmm_imm8,
            Code::Psrld_xmm_xmmm128,
            vector_shift(VectorShiftKind::Right, ElementSize::I32),
        ),
        (
            Code::Psrlq_xmm_imm8,
            Code::Psrlq_xmm_xmmm128,
            vector_shift(VectorShiftKind::Right, ElementSize::I64),
        ),
        (
            Code::Psraw_xmm_imm8,
            Code::Psraw_xmm_xmmm128,
            vector_shift(VectorShiftKind::RightSigned, ElementSize::I16),
        ),
        (
            Code::Psrad_xmm_imm8,
            Code::Psrad_xmm_xmmm128,
            vector_shift(VectorShiftKind::RightSigned, ElementSize::I32),
        ),
    ] {
        assert_eq!(instruction_class(immediate), expected);
        assert_eq!(instruction_class(vector), expected);
    }

    assert_eq!(
        instruction_class(Code::VEX_Vpslld_xmm_xmm_imm8),
        vector_shift(VectorShiftKind::Left, ElementSize::I32)
    );
    assert_eq!(
        instruction_class(Code::VEX_Vpslld_xmm_xmm_xmmm128),
        vector_shift(VectorShiftKind::Left, ElementSize::I32)
    );
    assert_eq!(
        instruction_class(Code::VEX_Vpslld_ymm_ymm_imm8),
        vector_shift(VectorShiftKind::Left, ElementSize::I32)
    );
    assert_eq!(
        instruction_class(Code::VEX_Vpslld_ymm_ymm_xmmm128),
        vector_shift(VectorShiftKind::Left, ElementSize::I32)
    );
}

#[test]
fn classifies_legacy_byte_permutations() {
    assert_eq!(
        instruction_class(Code::Pshufb_xmm_xmmm128),
        InstClass::VectorByteShuffle
    );
    assert_eq!(
        instruction_class(Code::Pshufb_mm_mmm64),
        InstClass::MmxByteShuffle
    );
    assert_eq!(
        instruction_class(Code::VEX_Vpshufb_xmm_xmm_xmmm128),
        InstClass::VectorByteShuffle
    );
    assert_eq!(
        instruction_class(Code::VEX_Vpshufb_ymm_ymm_ymmm256),
        InstClass::VectorByteShuffle
    );
    assert_eq!(
        instruction_class(Code::Palignr_xmm_xmmm128_imm8),
        InstClass::VectorPermute(VectorPermuteSem::AlignRight)
    );
    assert_eq!(
        instruction_class(Code::Pslldq_xmm_imm8),
        InstClass::VectorPermute(VectorPermuteSem::ShiftLeftBytes)
    );
    assert_eq!(
        instruction_class(Code::Psrldq_xmm_imm8),
        InstClass::VectorPermute(VectorPermuteSem::ShiftRightBytes)
    );

    assert_eq!(
        instruction_class(Code::Palignr_mm_mmm64_imm8),
        InstClass::MmxAlignRight
    );
    assert_eq!(
        instruction_class(Code::VEX_Vpalignr_xmm_xmm_xmmm128_imm8),
        InstClass::VectorPermute(VectorPermuteSem::AlignRight)
    );
    assert_eq!(
        instruction_class(Code::VEX_Vpalignr_ymm_ymm_ymmm256_imm8),
        InstClass::VectorPermute(VectorPermuteSem::AlignRight)
    );
    assert_eq!(
        instruction_class(Code::VEX_Vpslldq_xmm_xmm_imm8),
        InstClass::VectorPermute(VectorPermuteSem::ShiftLeftBytes)
    );
    assert_eq!(
        instruction_class(Code::VEX_Vpsrldq_xmm_xmm_imm8),
        InstClass::VectorPermute(VectorPermuteSem::ShiftRightBytes)
    );
    assert_eq!(
        instruction_class(Code::VEX_Vpslldq_ymm_ymm_imm8),
        InstClass::VectorPermute(VectorPermuteSem::ShiftLeftBytes)
    );
    assert_eq!(
        instruction_class(Code::VEX_Vpsrldq_ymm_ymm_imm8),
        InstClass::VectorPermute(VectorPermuteSem::ShiftRightBytes)
    );
}

#[test]
fn classifies_vex_immediate_blends() {
    for (code, element) in [
        (Code::VEX_Vpblendw_xmm_xmm_xmmm128_imm8, ElementSize::I16),
        (Code::VEX_Vpblendw_ymm_ymm_ymmm256_imm8, ElementSize::I16),
        (Code::VEX_Vpblendd_xmm_xmm_xmmm128_imm8, ElementSize::I32),
        (Code::VEX_Vpblendd_ymm_ymm_ymmm256_imm8, ElementSize::I32),
        (Code::VEX_Vblendps_xmm_xmm_xmmm128_imm8, ElementSize::I32),
        (Code::VEX_Vblendps_ymm_ymm_ymmm256_imm8, ElementSize::I32),
        (Code::VEX_Vblendpd_xmm_xmm_xmmm128_imm8, ElementSize::I64),
        (Code::VEX_Vblendpd_ymm_ymm_ymmm256_imm8, ElementSize::I64),
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::VectorBlend(element),
            "{code:?}"
        );
    }
}

#[test]
fn classifies_256_bit_global_permutations() {
    for code in [
        Code::VEX_Vpermd_ymm_ymm_ymmm256,
        Code::VEX_Vpermps_ymm_ymm_ymmm256,
    ] {
        assert_eq!(instruction_class(code), InstClass::VectorPermuteDwords);
    }
    for code in [
        Code::VEX_Vpermq_ymm_ymmm256_imm8,
        Code::VEX_Vpermpd_ymm_ymmm256_imm8,
    ] {
        assert_eq!(instruction_class(code), InstClass::VectorPermuteQwords);
    }
}

#[test]
fn classifies_two_source_float_shuffles() {
    for (code, element) in [
        (Code::Shufps_xmm_xmmm128_imm8, ElementSize::I32),
        (Code::VEX_Vshufps_xmm_xmm_xmmm128_imm8, ElementSize::I32),
        (Code::VEX_Vshufps_ymm_ymm_ymmm256_imm8, ElementSize::I32),
        (Code::Shufpd_xmm_xmmm128_imm8, ElementSize::I64),
        (Code::VEX_Vshufpd_xmm_xmm_xmmm128_imm8, ElementSize::I64),
        (Code::VEX_Vshufpd_ymm_ymm_ymmm256_imm8, ElementSize::I64),
    ] {
        assert_eq!(instruction_class(code), InstClass::VectorShuffle2(element));
    }
}

#[test]
fn classifies_128_bit_lane_inserts() {
    for code in [
        Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8,
        Code::VEX_Vinserti128_ymm_ymm_xmmm128_imm8,
    ] {
        assert_eq!(instruction_class(code), InstClass::VectorInsert128);
    }
}

#[test]
fn classifies_legacy_saturating_packs() {
    for (code, expected) in [
        (
            Code::Packsswb_xmm_xmmm128,
            vector_narrow(VectorNarrowKind::Signed, ElementSize::I16),
        ),
        (
            Code::Packssdw_xmm_xmmm128,
            vector_narrow(VectorNarrowKind::Signed, ElementSize::I32),
        ),
        (
            Code::Packuswb_xmm_xmmm128,
            vector_narrow(VectorNarrowKind::SignedToUnsigned, ElementSize::I16),
        ),
        (
            Code::Packusdw_xmm_xmmm128,
            vector_narrow(VectorNarrowKind::SignedToUnsigned, ElementSize::I32),
        ),
    ] {
        assert_eq!(instruction_class(code), expected);
    }

    assert_eq!(
        instruction_class(Code::VEX_Vpacksswb_xmm_xmm_xmmm128),
        vector_narrow(VectorNarrowKind::Signed, ElementSize::I16)
    );
}

#[test]
fn classifies_legacy_vector_extensions() {
    for (code, kind, source, target) in [
        (
            Code::Pmovsxbw_xmm_xmmm64,
            VectorExtendKind::Sign,
            ElementSize::I8,
            ElementSize::I16,
        ),
        (
            Code::Pmovsxbd_xmm_xmmm32,
            VectorExtendKind::Sign,
            ElementSize::I8,
            ElementSize::I32,
        ),
        (
            Code::Pmovsxbq_xmm_xmmm16,
            VectorExtendKind::Sign,
            ElementSize::I8,
            ElementSize::I64,
        ),
        (
            Code::Pmovsxwd_xmm_xmmm64,
            VectorExtendKind::Sign,
            ElementSize::I16,
            ElementSize::I32,
        ),
        (
            Code::Pmovsxwq_xmm_xmmm32,
            VectorExtendKind::Sign,
            ElementSize::I16,
            ElementSize::I64,
        ),
        (
            Code::Pmovsxdq_xmm_xmmm64,
            VectorExtendKind::Sign,
            ElementSize::I32,
            ElementSize::I64,
        ),
        (
            Code::Pmovzxbw_xmm_xmmm64,
            VectorExtendKind::Zero,
            ElementSize::I8,
            ElementSize::I16,
        ),
        (
            Code::Pmovzxbd_xmm_xmmm32,
            VectorExtendKind::Zero,
            ElementSize::I8,
            ElementSize::I32,
        ),
        (
            Code::Pmovzxbq_xmm_xmmm16,
            VectorExtendKind::Zero,
            ElementSize::I8,
            ElementSize::I64,
        ),
        (
            Code::Pmovzxwd_xmm_xmmm64,
            VectorExtendKind::Zero,
            ElementSize::I16,
            ElementSize::I32,
        ),
        (
            Code::Pmovzxwq_xmm_xmmm32,
            VectorExtendKind::Zero,
            ElementSize::I16,
            ElementSize::I64,
        ),
        (
            Code::Pmovzxdq_xmm_xmmm64,
            VectorExtendKind::Zero,
            ElementSize::I32,
            ElementSize::I64,
        ),
    ] {
        assert_eq!(
            instruction_class(code),
            vector_extend(kind, source, target),
            "{code:?}"
        );
    }

    assert_eq!(
        instruction_class(Code::VEX_Vpmovsxbw_xmm_xmmm64),
        vector_extend(VectorExtendKind::Sign, ElementSize::I8, ElementSize::I16)
    );
}

#[test]
fn classifies_legacy_horizontal_integer_arithmetic() {
    for (code, expected) in [
        (
            Code::Phaddw_xmm_xmmm128,
            vector_horizontal(VectorHorizontalKind::Add, ElementSize::I16),
        ),
        (
            Code::Phaddd_xmm_xmmm128,
            vector_horizontal(VectorHorizontalKind::Add, ElementSize::I32),
        ),
        (
            Code::Phaddsw_xmm_xmmm128,
            vector_horizontal(VectorHorizontalKind::SignedSaturatingAdd, ElementSize::I16),
        ),
        (
            Code::Phsubw_xmm_xmmm128,
            vector_horizontal(VectorHorizontalKind::Sub, ElementSize::I16),
        ),
        (
            Code::Phsubd_xmm_xmmm128,
            vector_horizontal(VectorHorizontalKind::Sub, ElementSize::I32),
        ),
        (
            Code::Phsubsw_xmm_xmmm128,
            vector_horizontal(VectorHorizontalKind::SignedSaturatingSub, ElementSize::I16),
        ),
    ] {
        assert_eq!(instruction_class(code), expected, "{code:?}");
    }

    assert_eq!(
        instruction_class(Code::VEX_Vphaddw_xmm_xmm_xmmm128),
        vector_horizontal(VectorHorizontalKind::Add, ElementSize::I16)
    );
}

#[test]
fn classifies_legacy_widening_multiply_families() {
    for (code, operation) in [
        (Code::Pmulhw_xmm_xmmm128, VectorMultiplySem::HighSigned),
        (Code::Pmulhuw_xmm_xmmm128, VectorMultiplySem::HighUnsigned),
        (
            Code::Pmaddwd_xmm_xmmm128,
            VectorMultiplySem::PairwiseAddSigned,
        ),
        (
            Code::Pmaddubsw_xmm_xmmm128,
            VectorMultiplySem::PairwiseAddUnsignedSignedSaturating,
        ),
        (
            Code::VEX_Vpmaddubsw_ymm_ymm_ymmm256,
            VectorMultiplySem::PairwiseAddUnsignedSignedSaturating,
        ),
        (Code::Pmuldq_xmm_xmmm128, VectorMultiplySem::WidenEvenSigned),
        (
            Code::Pmuludq_xmm_xmmm128,
            VectorMultiplySem::WidenEvenUnsigned,
        ),
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::VectorMultiply(operation),
            "{code:?}"
        );
    }

    assert_eq!(
        instruction_class(Code::VEX_Vpmulhw_xmm_xmm_xmmm128),
        InstClass::VectorMultiply(VectorMultiplySem::HighSigned)
    );
}

#[test]
fn classifies_legacy_scalar_vector_transfers() {
    for (code, element) in [
        (Code::Movd_xmm_rm32, ElementSize::I32),
        (Code::Movd_rm32_xmm, ElementSize::I32),
        (Code::Movq_xmm_rm64, ElementSize::I64),
        (Code::Movq_rm64_xmm, ElementSize::I64),
        (Code::Movq_xmm_xmmm64, ElementSize::I64),
        (Code::Movq_xmmm64_xmm, ElementSize::I64),
        (Code::VEX_Vmovd_xmm_rm32, ElementSize::I32),
        (Code::VEX_Vmovd_rm32_xmm, ElementSize::I32),
        (Code::VEX_Vmovq_xmm_rm64, ElementSize::I64),
        (Code::VEX_Vmovq_rm64_xmm, ElementSize::I64),
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::VectorScalarMove(element),
            "{code:?}"
        );
    }

    for (code, element) in [
        (Code::Pinsrb_xmm_r32m8_imm8, ElementSize::I8),
        (Code::Pinsrb_xmm_r64m8_imm8, ElementSize::I8),
        (Code::Pinsrw_xmm_r32m16_imm8, ElementSize::I16),
        (Code::Pinsrw_xmm_r64m16_imm8, ElementSize::I16),
        (Code::Pinsrd_xmm_rm32_imm8, ElementSize::I32),
        (Code::Pinsrq_xmm_rm64_imm8, ElementSize::I64),
        (Code::VEX_Vpinsrb_xmm_xmm_r32m8_imm8, ElementSize::I8),
        (Code::VEX_Vpinsrw_xmm_xmm_r32m16_imm8, ElementSize::I16),
        (Code::VEX_Vpinsrd_xmm_xmm_rm32_imm8, ElementSize::I32),
        (Code::VEX_Vpinsrq_xmm_xmm_rm64_imm8, ElementSize::I64),
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::VectorInsertElement(element),
            "{code:?}"
        );
    }

    for (code, element) in [
        (Code::Pextrb_r32m8_xmm_imm8, ElementSize::I8),
        (Code::Pextrb_r64m8_xmm_imm8, ElementSize::I8),
        (Code::Pextrw_r32_xmm_imm8, ElementSize::I16),
        (Code::Pextrw_r64_xmm_imm8, ElementSize::I16),
        (Code::Pextrw_r32m16_xmm_imm8, ElementSize::I16),
        (Code::Pextrw_r64m16_xmm_imm8, ElementSize::I16),
        (Code::Pextrd_rm32_xmm_imm8, ElementSize::I32),
        (Code::Pextrq_rm64_xmm_imm8, ElementSize::I64),
        (Code::VEX_Vpextrb_r32m8_xmm_imm8, ElementSize::I8),
        (Code::VEX_Vpextrw_r32_xmm_imm8, ElementSize::I16),
        (Code::VEX_Vpextrd_rm32_xmm_imm8, ElementSize::I32),
        (Code::VEX_Vpextrq_rm64_xmm_imm8, ElementSize::I64),
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::VectorExtractElement(element),
            "{code:?}"
        );
    }

    for code in [Code::Movd_mm_rm32, Code::Movq_mm_mmm64] {
        assert_eq!(instruction_class(code), InstClass::MmxMove, "{code:?}");
    }
    for (code, element) in [
        (Code::Pabsb_mm_mmm64, ElementSize::I8),
        (Code::Pabsw_mm_mmm64, ElementSize::I16),
        (Code::Pabsd_mm_mmm64, ElementSize::I32),
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::MmxUnary(aarch64_ir::VectorUnaryOp::new(
                aarch64_ir::VectorUnaryKind::Abs,
                element,
            )),
            "{code:?}"
        );
    }
    for (code, element) in [
        (Code::Psignb_mm_mmm64, ElementSize::I8),
        (Code::Psignw_mm_mmm64, ElementSize::I16),
        (Code::Psignd_mm_mmm64, ElementSize::I32),
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::MmxSign(element),
            "{code:?}"
        );
    }
}
