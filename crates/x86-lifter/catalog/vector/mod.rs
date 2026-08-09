mod extend;
mod float;
mod horizontal;
mod integer;
mod logic;
mod multiply;
mod narrow;
mod permutation;
mod reduction;
mod shift;
mod string;
mod transfer;
mod unary;

use iced_x86::{Code, Mnemonic};

use super::{InstClass, operands::Operands};

pub(super) fn classify(
    code: Code,
    mnemonic: Mnemonic,
    operands: Operands<'_>,
) -> Option<InstClass> {
    match code {
        Code::VEX_Vcvtpd2dq_xmm_ymmm256 => {
            return Some(InstClass::VectorFpToSignedPair(aarch64_ir::FpToIntOp::new(
                aarch64_ir::FpSize::F64,
                aarch64_ir::FpRoundingMode::Current,
            )));
        }
        Code::VEX_Vcvttpd2dq_xmm_ymmm256 => {
            return Some(InstClass::VectorFpToSignedPair(aarch64_ir::FpToIntOp::new(
                aarch64_ir::FpSize::F64,
                aarch64_ir::FpRoundingMode::TowardZero,
            )));
        }
        Code::VEX_Vcvtdq2pd_ymm_xmmm128 => {
            return Some(InstClass::VectorSignedToFpPair(aarch64_ir::FpSize::F64));
        }
        Code::Cvtpi2ps_xmm_mmm64 => {
            return Some(InstClass::MmxSignedToFp(aarch64_ir::FpSize::F32));
        }
        Code::Cvtpi2pd_xmm_mmm64 => {
            return Some(InstClass::MmxSignedToFp(aarch64_ir::FpSize::F64));
        }
        Code::Cvtps2pi_mm_xmmm64 => {
            return Some(InstClass::MmxFpToSigned(aarch64_ir::FpToIntOp::new(
                aarch64_ir::FpSize::F32,
                aarch64_ir::FpRoundingMode::Current,
            )));
        }
        Code::Cvttps2pi_mm_xmmm64 => {
            return Some(InstClass::MmxFpToSigned(aarch64_ir::FpToIntOp::new(
                aarch64_ir::FpSize::F32,
                aarch64_ir::FpRoundingMode::TowardZero,
            )));
        }
        Code::Cvtpd2pi_mm_xmmm128 => {
            return Some(InstClass::MmxFpToSigned(aarch64_ir::FpToIntOp::new(
                aarch64_ir::FpSize::F64,
                aarch64_ir::FpRoundingMode::Current,
            )));
        }
        Code::Cvttpd2pi_mm_xmmm128 => {
            return Some(InstClass::MmxFpToSigned(aarch64_ir::FpToIntOp::new(
                aarch64_ir::FpSize::F64,
                aarch64_ir::FpRoundingMode::TowardZero,
            )));
        }
        Code::Extrq_xmm_imm8_imm8 | Code::Extrq_xmm_xmm => {
            return Some(InstClass::VectorBitExtract);
        }
        Code::Insertq_xmm_xmm_imm8_imm8 | Code::Insertq_xmm_xmm => {
            return Some(InstClass::VectorBitInsert);
        }
        _ => {}
    }
    if let Some(class) = string::classify(code) {
        return Some(class);
    }
    if let Some(class) = permutation::classify(mnemonic, operands) {
        return Some(class);
    }
    if let Some(class) = transfer::classify(mnemonic, operands) {
        return Some(class);
    }
    if operands.is_scalar_signed_to_fp()
        && let Some(class) = float::classify_signed_to_fp(mnemonic)
    {
        return Some(class);
    }
    if operands.is_scalar_fp_convert()
        && let Some(class) = float::classify_fp_convert(mnemonic)
    {
        return Some(class);
    }
    if operands.is_vector_fp_convert()
        && let Some(class) = float::classify_vector_fp_convert(mnemonic)
    {
        return Some(class);
    }
    if mnemonic == Mnemonic::Vcvtps2ph && operands.is_vector_fp16_narrow() {
        return Some(InstClass::VectorFp32ToFp16);
    }
    if operands.is_scalar_fp_to_signed()
        && let Some(class) = float::classify_fp_to_signed(mnemonic)
    {
        return Some(class);
    }
    if operands.is_vector_unary()
        && let Some(class) = integer::classify_test(mnemonic)
    {
        return Some(class);
    }
    if operands.is_mmx_shift()
        && let Some(InstClass::VectorShift(operation)) = shift::classify(mnemonic)
    {
        return Some(InstClass::MmxShift(operation));
    }
    if operands.is_vector_shift()
        && let Some(class) = shift::classify(mnemonic)
    {
        return Some(class);
    }
    if operands.is_mmx_binary()
        && let Some(InstClass::VectorLogic(operation)) = logic::classify(mnemonic)
    {
        return Some(InstClass::MmxLogic(operation));
    }
    if operands.is_mmx_binary()
        && let Some(InstClass::VectorUnary(operation)) = unary::classify(mnemonic)
    {
        return Some(InstClass::MmxUnary(operation));
    }
    if operands.is_mmx_binary()
        && let Some(InstClass::VectorSign(element)) = integer::classify(mnemonic)
    {
        return Some(InstClass::MmxSign(element));
    }
    if operands.is_mmx_binary()
        && let Some(InstClass::VectorHorizontal(operation)) = horizontal::classify(mnemonic)
    {
        return Some(InstClass::MmxHorizontal(operation));
    }
    if operands.is_mmx_binary()
        && let Some(InstClass::VectorNarrow(operation)) = narrow::classify(mnemonic)
    {
        return Some(InstClass::MmxNarrow(operation));
    }
    if operands.is_mmx_binary()
        && let Some(InstClass::VectorMultiply(operation)) = multiply::classify(mnemonic)
    {
        return Some(InstClass::MmxMultiply(operation));
    }
    if operands.is_mmx_binary()
        && matches!(
            reduction::classify(mnemonic),
            Some(InstClass::VectorSumAbsoluteDifferences)
        )
    {
        return Some(InstClass::MmxSumAbsoluteDifferences);
    }
    if operands.is_mmx_binary()
        && let Some(InstClass::VectorBinary(operation)) = integer::classify(mnemonic)
    {
        return Some(InstClass::MmxBinary(operation));
    }
    if operands.is_vector_extension()
        && let Some(class) = extend::classify(mnemonic)
    {
        return Some(class);
    }
    if operands.is_vector_binary_immediate()
        && let Some(class) = float::classify_mask_compare(mnemonic)
    {
        return Some(class);
    }
    if operands.is_vector_binary_immediate()
        && let Some(class) = float::classify_dot(mnemonic)
    {
        return Some(class);
    }
    if operands.is_vector_binary_immediate()
        && let Some(class) = reduction::classify_immediate(mnemonic)
    {
        return Some(class);
    }
    if (operands.is_vector_unary_immediate() || operands.is_xmm_binary_immediate())
        && let Some(class) = float::classify_round(mnemonic)
    {
        return Some(class);
    }
    if (operands.is_xmm_binary() || operands.is_ymm_binary())
        && let Some(class) = shift::classify_variable(mnemonic)
            .or_else(|| logic::classify(mnemonic))
            .or_else(|| float::classify(mnemonic))
            .or_else(|| integer::classify(mnemonic))
            .or_else(|| multiply::classify(mnemonic))
            .or_else(|| reduction::classify(mnemonic))
            .or_else(|| narrow::classify(mnemonic))
            .or_else(|| horizontal::classify(mnemonic))
    {
        return Some(class);
    }
    operands
        .is_vector_unary()
        .then(|| {
            float::classify(mnemonic)
                .or_else(|| unary::classify(mnemonic))
                .or_else(|| reduction::classify(mnemonic))
        })
        .flatten()
}
