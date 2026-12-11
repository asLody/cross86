use aarch64_ir::{ElementSize, VectorBinaryKind, VectorBinaryOp};
use iced_x86::Mnemonic;

use super::super::{InstClass, VectorPermuteSem, operands::Operands};

pub(super) fn classify(mnemonic: Mnemonic, operands: Operands<'_>) -> Option<InstClass> {
    if mnemonic == Mnemonic::Pshufb && operands.is_mmx_binary() {
        return Some(InstClass::MmxByteShuffle);
    }
    if operands.is_mmx_binary()
        && let Some(operation) = interleave(mnemonic)
    {
        return Some(InstClass::MmxBinary(operation));
    }
    let binary = operands.is_xmm_binary() || operands.is_ymm_binary();
    if binary && let Some(operation) = interleave(mnemonic) {
        return Some(InstClass::VectorBinary(operation));
    }
    if matches!(mnemonic, Mnemonic::Pshufb | Mnemonic::Vpshufb) && binary {
        return Some(InstClass::VectorByteShuffle);
    }
    if matches!(mnemonic, Mnemonic::Vinsertf128 | Mnemonic::Vinserti128)
        && operands.is_vector_insert128()
    {
        return Some(InstClass::VectorInsert128);
    }
    if matches!(mnemonic, Mnemonic::Vextractf128 | Mnemonic::Vextracti128)
        && operands.is_vector_extract128()
    {
        return Some(InstClass::VectorExtract128);
    }
    if matches!(mnemonic, Mnemonic::Vperm2f128 | Mnemonic::Vperm2i128)
        && operands.is_vector_binary_immediate()
    {
        return Some(InstClass::VectorPermute128);
    }
    if matches!(mnemonic, Mnemonic::Vpermd | Mnemonic::Vpermps) && operands.is_ymm_binary() {
        return Some(InstClass::VectorPermuteDwords);
    }
    if matches!(mnemonic, Mnemonic::Vpermq | Mnemonic::Vpermpd)
        && operands.is_vector_unary_immediate()
    {
        return Some(InstClass::VectorPermuteQwords);
    }
    if let Some(element) = match mnemonic {
        Mnemonic::Vpermilps => Some(ElementSize::I32),
        Mnemonic::Vpermilpd => Some(ElementSize::I64),
        _ => None,
    } && (operands.is_vector_unary_immediate() || binary)
    {
        return Some(InstClass::VectorPermuteElements(element));
    }
    if operands.is_vector_binary_immediate() {
        let element = match mnemonic {
            Mnemonic::Shufps | Mnemonic::Vshufps => Some(ElementSize::I32),
            Mnemonic::Shufpd | Mnemonic::Vshufpd => Some(ElementSize::I64),
            _ => None,
        };
        if let Some(element) = element {
            return Some(InstClass::VectorShuffle2(element));
        }
    }
    if mnemonic == Mnemonic::Palignr && operands.is_mmx_binary_immediate() {
        return Some(InstClass::MmxAlignRight);
    }
    let operation = match mnemonic {
        Mnemonic::Palignr | Mnemonic::Vpalignr if operands.is_vector_binary_immediate() => {
            VectorPermuteSem::AlignRight
        }
        Mnemonic::Pslldq | Mnemonic::Vpslldq if operands.is_vector_shift() => {
            VectorPermuteSem::ShiftLeftBytes
        }
        Mnemonic::Psrldq | Mnemonic::Vpsrldq if operands.is_vector_shift() => {
            VectorPermuteSem::ShiftRightBytes
        }
        _ => return None,
    };
    Some(InstClass::VectorPermute(operation))
}

fn interleave(mnemonic: Mnemonic) -> Option<VectorBinaryOp> {
    let (kind, element) = match mnemonic {
        Mnemonic::Punpcklbw | Mnemonic::Vpunpcklbw => (VectorBinaryKind::Zip1, ElementSize::I8),
        Mnemonic::Punpcklwd | Mnemonic::Vpunpcklwd => (VectorBinaryKind::Zip1, ElementSize::I16),
        Mnemonic::Punpckldq | Mnemonic::Vpunpckldq | Mnemonic::Unpcklps | Mnemonic::Vunpcklps => {
            (VectorBinaryKind::Zip1, ElementSize::I32)
        }
        Mnemonic::Punpcklqdq | Mnemonic::Vpunpcklqdq | Mnemonic::Unpcklpd | Mnemonic::Vunpcklpd => {
            (VectorBinaryKind::Zip1, ElementSize::I64)
        }
        Mnemonic::Punpckhbw | Mnemonic::Vpunpckhbw => (VectorBinaryKind::Zip2, ElementSize::I8),
        Mnemonic::Punpckhwd | Mnemonic::Vpunpckhwd => (VectorBinaryKind::Zip2, ElementSize::I16),
        Mnemonic::Punpckhdq | Mnemonic::Vpunpckhdq | Mnemonic::Unpckhps | Mnemonic::Vunpckhps => {
            (VectorBinaryKind::Zip2, ElementSize::I32)
        }
        Mnemonic::Punpckhqdq | Mnemonic::Vpunpckhqdq | Mnemonic::Unpckhpd | Mnemonic::Vunpckhpd => {
            (VectorBinaryKind::Zip2, ElementSize::I64)
        }
        _ => return None,
    };
    Some(VectorBinaryOp::new(kind, element))
}
