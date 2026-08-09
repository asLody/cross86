use aarch64_ir::{ElementSize, FpSize};
use iced_x86::{EncodingKind, Mnemonic, OpCodeOperandKind};

use super::super::{
    InstClass, VectorDuplicateSem, VectorHalfSem, VectorShuffleSem, operands::Operands,
};

pub(super) fn classify(mnemonic: Mnemonic, operands: Operands<'_>) -> Option<InstClass> {
    match mnemonic {
        Mnemonic::Pinsrw if operands.is_mmx_insert_word() => Some(InstClass::MmxInsertWord),
        Mnemonic::Pextrw if operands.is_mmx_extract_word() => Some(InstClass::MmxExtractWord),
        Mnemonic::Pmovmskb if operands.is_mmx_byte_mask() => Some(InstClass::MmxByteMask),
        Mnemonic::Movlhps | Mnemonic::Vmovlhps if operands.is_xmm_binary() => {
            Some(InstClass::VectorHalfMove(VectorHalfSem::LowToHigh))
        }
        Mnemonic::Movhlps | Mnemonic::Vmovhlps if operands.is_xmm_binary() => {
            Some(InstClass::VectorHalfMove(VectorHalfSem::HighToLow))
        }
        Mnemonic::Movlps | Mnemonic::Movlpd | Mnemonic::Vmovlps | Mnemonic::Vmovlpd
            if matches!(
                operands.encoding(),
                EncodingKind::Legacy | EncodingKind::VEX
            ) =>
        {
            Some(InstClass::VectorHalfMove(VectorHalfSem::Low))
        }
        Mnemonic::Movhps | Mnemonic::Movhpd | Mnemonic::Vmovhps | Mnemonic::Vmovhpd
            if matches!(
                operands.encoding(),
                EncodingKind::Legacy | EncodingKind::VEX
            ) =>
        {
            Some(InstClass::VectorHalfMove(VectorHalfSem::High))
        }
        Mnemonic::Movsldup | Mnemonic::Vmovsldup if operands.is_vector_unary() => {
            Some(InstClass::VectorDuplicate(VectorDuplicateSem::EvenDwords))
        }
        Mnemonic::Movshdup | Mnemonic::Vmovshdup if operands.is_vector_unary() => {
            Some(InstClass::VectorDuplicate(VectorDuplicateSem::OddDwords))
        }
        Mnemonic::Movddup | Mnemonic::Vmovddup if operands.is_vector_unary() => {
            Some(InstClass::VectorDuplicate(VectorDuplicateSem::EvenQwords))
        }
        Mnemonic::Movd | Mnemonic::Vmovd if operands.is_vector_scalar_move() => {
            Some(InstClass::VectorScalarMove(ElementSize::I32))
        }
        Mnemonic::Movq | Mnemonic::Vmovq if operands.is_vector_scalar_move() => {
            Some(InstClass::VectorScalarMove(ElementSize::I64))
        }
        Mnemonic::Movss | Mnemonic::Vmovss if scalar_fp_move_operands(operands) => {
            Some(InstClass::ScalarFpMove(FpSize::F32))
        }
        Mnemonic::Movsd | Mnemonic::Vmovsd if scalar_fp_move_operands(operands) => {
            Some(InstClass::ScalarFpMove(FpSize::F64))
        }
        Mnemonic::Vpbroadcastb if operands.is_vector_broadcast() => {
            Some(InstClass::VectorBroadcast(ElementSize::I8))
        }
        Mnemonic::Vpbroadcastw if operands.is_vector_broadcast() => {
            Some(InstClass::VectorBroadcast(ElementSize::I16))
        }
        Mnemonic::Vpbroadcastd | Mnemonic::Vbroadcastss if operands.is_vector_broadcast() => {
            Some(InstClass::VectorBroadcast(ElementSize::I32))
        }
        Mnemonic::Vpbroadcastq | Mnemonic::Vbroadcastsd if operands.is_vector_broadcast() => {
            Some(InstClass::VectorBroadcast(ElementSize::I64))
        }
        Mnemonic::Vbroadcastf128 | Mnemonic::Vbroadcasti128
            if operands.encoding() == EncodingKind::VEX
                && operands.count() == 2
                && operands.kind(0) == Some(OpCodeOperandKind::ymm_reg)
                && operands.is_memory(1) =>
        {
            Some(InstClass::VectorBroadcast128)
        }
        Mnemonic::Pinsrb | Mnemonic::Vpinsrb if operands.is_vector_insert() => {
            Some(InstClass::VectorInsertElement(ElementSize::I8))
        }
        Mnemonic::Insertps | Mnemonic::Vinsertps if insert_ps_operands(operands) => {
            Some(InstClass::InsertPs)
        }
        Mnemonic::Pinsrw | Mnemonic::Vpinsrw if operands.is_vector_insert() => {
            Some(InstClass::VectorInsertElement(ElementSize::I16))
        }
        Mnemonic::Pinsrd | Mnemonic::Vpinsrd if operands.is_vector_insert() => {
            Some(InstClass::VectorInsertElement(ElementSize::I32))
        }
        Mnemonic::Pinsrq | Mnemonic::Vpinsrq if operands.is_vector_insert() => {
            Some(InstClass::VectorInsertElement(ElementSize::I64))
        }
        Mnemonic::Pextrb | Mnemonic::Vpextrb if operands.is_vector_extract() => {
            Some(InstClass::VectorExtractElement(ElementSize::I8))
        }
        Mnemonic::Extractps | Mnemonic::Vextractps if operands.is_vector_extract() => {
            Some(InstClass::VectorExtractElement(ElementSize::I32))
        }
        Mnemonic::Pextrw | Mnemonic::Vpextrw if operands.is_vector_extract() => {
            Some(InstClass::VectorExtractElement(ElementSize::I16))
        }
        Mnemonic::Pextrd | Mnemonic::Vpextrd if operands.is_vector_extract() => {
            Some(InstClass::VectorExtractElement(ElementSize::I32))
        }
        Mnemonic::Pextrq | Mnemonic::Vpextrq if operands.is_vector_extract() => {
            Some(InstClass::VectorExtractElement(ElementSize::I64))
        }
        Mnemonic::Pmovmskb | Mnemonic::Vpmovmskb if operands.is_vector_byte_mask() => {
            Some(InstClass::VectorByteMask)
        }
        Mnemonic::Movmskps | Mnemonic::Vmovmskps if operands.is_vector_sign_mask() => {
            Some(InstClass::VectorSignMask(ElementSize::I32))
        }
        Mnemonic::Movmskpd | Mnemonic::Vmovmskpd if operands.is_vector_sign_mask() => {
            Some(InstClass::VectorSignMask(ElementSize::I64))
        }
        Mnemonic::Pshufd | Mnemonic::Vpshufd if shuffle_operands(operands) => {
            Some(InstClass::VectorShuffle(VectorShuffleSem::Dword))
        }
        Mnemonic::Pshuflw | Mnemonic::Vpshuflw if shuffle_operands(operands) => {
            Some(InstClass::VectorShuffle(VectorShuffleSem::LowWord))
        }
        Mnemonic::Pshufhw | Mnemonic::Vpshufhw if shuffle_operands(operands) => {
            Some(InstClass::VectorShuffle(VectorShuffleSem::HighWord))
        }
        Mnemonic::Pblendw | Mnemonic::Vpblendw if blend_operands(operands) => {
            Some(InstClass::VectorBlend(ElementSize::I16))
        }
        Mnemonic::Blendps | Mnemonic::Vblendps | Mnemonic::Vpblendd if blend_operands(operands) => {
            Some(InstClass::VectorBlend(ElementSize::I32))
        }
        Mnemonic::Blendpd | Mnemonic::Vblendpd if blend_operands(operands) => {
            Some(InstClass::VectorBlend(ElementSize::I64))
        }
        Mnemonic::Pblendvb if operands.is_xmm_binary() => {
            Some(InstClass::VectorVariableBlend(ElementSize::I8))
        }
        Mnemonic::Blendvps if operands.is_xmm_binary() => {
            Some(InstClass::VectorVariableBlend(ElementSize::I32))
        }
        Mnemonic::Blendvpd if operands.is_xmm_binary() => {
            Some(InstClass::VectorVariableBlend(ElementSize::I64))
        }
        Mnemonic::Vpblendvb if operands.is_vector_variable_blend() => {
            Some(InstClass::VectorVariableBlend(ElementSize::I8))
        }
        Mnemonic::Vblendvps if operands.is_vector_variable_blend() => {
            Some(InstClass::VectorVariableBlend(ElementSize::I32))
        }
        Mnemonic::Vblendvpd if operands.is_vector_variable_blend() => {
            Some(InstClass::VectorVariableBlend(ElementSize::I64))
        }
        _ => None,
    }
}

fn scalar_fp_move_operands(operands: Operands<'_>) -> bool {
    match operands.encoding() {
        EncodingKind::Legacy => {
            operands.count() == 2
                && matches!(
                    (operands.kind(0), operands.kind(1)),
                    (
                        Some(OpCodeOperandKind::xmm_reg),
                        Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm)
                    ) | (
                        Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm),
                        Some(OpCodeOperandKind::xmm_reg)
                    )
                )
        }
        EncodingKind::VEX => match operands.count() {
            2 => {
                (operands.kind(0) == Some(OpCodeOperandKind::xmm_reg) && operands.is_memory(1))
                    || (operands.is_memory(0)
                        && operands.kind(1) == Some(OpCodeOperandKind::xmm_reg))
            }
            3 => matches!(
                (operands.kind(0), operands.kind(1), operands.kind(2)),
                (
                    Some(OpCodeOperandKind::xmm_reg),
                    Some(OpCodeOperandKind::xmm_vvvv),
                    Some(OpCodeOperandKind::xmm_rm)
                ) | (
                    Some(OpCodeOperandKind::xmm_rm),
                    Some(OpCodeOperandKind::xmm_vvvv),
                    Some(OpCodeOperandKind::xmm_reg)
                )
            ),
            _ => false,
        },
        _ => false,
    }
}

fn insert_ps_operands(operands: Operands<'_>) -> bool {
    match operands.encoding() {
        EncodingKind::Legacy => {
            operands.count() == 3
                && matches!(
                    (operands.kind(0), operands.kind(1), operands.kind(2)),
                    (
                        Some(OpCodeOperandKind::xmm_reg),
                        Some(OpCodeOperandKind::xmm_or_mem),
                        Some(OpCodeOperandKind::imm8),
                    )
                )
        }
        EncodingKind::VEX => {
            operands.count() == 4
                && matches!(
                    (
                        operands.kind(0),
                        operands.kind(1),
                        operands.kind(2),
                        operands.kind(3),
                    ),
                    (
                        Some(OpCodeOperandKind::xmm_reg),
                        Some(OpCodeOperandKind::xmm_vvvv),
                        Some(OpCodeOperandKind::xmm_or_mem),
                        Some(OpCodeOperandKind::imm8),
                    )
                )
        }
        _ => false,
    }
}

fn blend_operands(operands: Operands<'_>) -> bool {
    operands.is_vector_binary_immediate()
}

fn shuffle_operands(operands: Operands<'_>) -> bool {
    matches!(
        operands.encoding(),
        iced_x86::EncodingKind::Legacy | iced_x86::EncodingKind::VEX
    ) && operands.count() == 3
        && operands.is_immediate(2)
        && matches!(
            (operands.kind(0), operands.kind(1)),
            (
                Some(OpCodeOperandKind::xmm_reg),
                Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm)
            ) | (
                Some(OpCodeOperandKind::ymm_reg),
                Some(OpCodeOperandKind::ymm_or_mem | OpCodeOperandKind::ymm_rm)
            )
        )
}
