use super::VerifyError;
use super::structure::aux_id;
use crate::{
    AccessSize, BitRange, CacheLineAccess, ElementSize, FlagMask, FpBinaryOp, FpCompareOp, FpDotOp,
    FpEstimateKind, FpFmaOp, FpMaskCompareOp, FpRoundOp, FpSize, FpToIntOp, GuestMode, IntegerSize,
    MemoryId, MemoryOperand, MmxRegister, NzcvCondition, NzcvControl, Opcode, PackedStringControl,
    PrefetchKind, RotateDirection, Sha1RoundKind, Shift, ShiftFlagsControl, ShiftType, StateSlot,
    SuperBlock, TrapKind, Type, VectorBinaryOp, VectorBlendMask, VectorConstantKind,
    VectorElementMemory, VectorExtendOp, VectorExtractOffset, VectorHalf, VectorHorizontalOp,
    VectorLane, VectorNarrowOp, VectorShiftOp, VectorShuffle2Mask, VectorShuffleMask,
    VectorUnaryOp, VectorWideningMultiplyOp, X87BinaryOp, X87CompareOp, X87CompareValueOp,
    X87ComplexOp, X87Constant, X87FloatStoreOp, X87IntegerStoreOp, X87StackIndex, X87StackOp,
    X87StoreOp, X87UnaryOp,
};

pub(super) fn verify(superblock: &SuperBlock) -> Result<(), VerifyError> {
    for (inst, instruction) in superblock.instructions.iter_enumerated() {
        let operands = superblock
            .operands(inst)
            .ok_or(VerifyError::BadOperandRange(inst))?;
        let results = superblock
            .results(inst)
            .ok_or(VerifyError::BadResultRange(inst))?;
        let operand_types = |index: usize| {
            operands
                .get(index)
                .and_then(|value| superblock.values.get(*value))
                .map(|value| value.ty())
        };
        let result_types = |index: usize| results.get(index).map(|value| value.ty());
        if let Some(types) = instruction.opcode().signature().type_scheme()
            && !types.matches(
                |index| {
                    operands
                        .get(index)
                        .and_then(|&value| superblock.value(value))
                        .map(|value| value.ty())
                },
                |index| results.get(index).map(|value| value.ty()),
            )
        {
            return Err(VerifyError::TypeMismatch(inst));
        }

        let valid = match instruction.opcode() {
            Opcode::Nop
            | Opcode::ProcessorYield
            | Opcode::UserMonitor
            | Opcode::UserWait
            | Opcode::InterruptPoll => true,
            Opcode::WaitForEventTimeout => operand_types(0) == Some(Type::I64),
            Opcode::Immediate => {
                result_types(0).is_some_and(|ty| ty.is_integer() || ty.is_address())
            }
            Opcode::GuestAddress => result_types(0) == Some(Type::I64),
            Opcode::Copy | Opcode::Not | Opcode::Neg => operand_types(0) == result_types(0),
            Opcode::ByteSwap
            | Opcode::BitScanForward
            | Opcode::BitScanReverse
            | Opcode::CountLeadingZeros
            | Opcode::CountTrailingZeros
            | Opcode::PopulationCount => {
                operand_types(0) == result_types(0)
                    && operand_types(0)
                        .and_then(Type::bit_width)
                        .is_some_and(|bits| matches!(bits, 16 | 32 | 64))
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul => {
                let ty = operand_types(0);
                ty == operand_types(1) && ty == result_types(0) && ty.is_some_and(Type::is_integer)
            }
            Opcode::AddConstant => {
                operand_types(0) == result_types(0)
                    && operand_types(0).is_some_and(Type::is_integer)
            }
            Opcode::Crc32 => matches!(
                (AccessSize::decode(instruction.aux()), operand_types(1)),
                (Some(AccessSize::Byte), Some(Type::I8))
                    | (Some(AccessSize::Word), Some(Type::I16))
                    | (Some(AccessSize::Dword), Some(Type::I32))
                    | (Some(AccessSize::Qword), Some(Type::I64))
            ),
            Opcode::AddWithFlags
            | Opcode::SubWithFlags
            | Opcode::AndWithFlags
            | Opcode::Adc
            | Opcode::AdcWithFlags
            | Opcode::Sbb
            | Opcode::SbbWithFlags => {
                let ty = operand_types(0);
                ty == operand_types(1) && ty == result_types(0) && ty.is_some_and(Type::is_integer)
            }
            Opcode::NarrowAdc | Opcode::NarrowSbb => {
                let ty = operand_types(0);
                ty == operand_types(1)
                    && ty == result_types(0)
                    && matches!(ty, Some(Type::I8 | Type::I16))
            }
            Opcode::NarrowAdcNzcv | Opcode::NarrowSbbNzcv => {
                let ty = operand_types(0);
                ty == operand_types(1)
                    && ty == operand_types(2)
                    && matches!(ty, Some(Type::I8 | Type::I16))
            }
            Opcode::AddNzcv
            | Opcode::SubNzcv
            | Opcode::TestNz
            | Opcode::TestZ
            | Opcode::AdcNzcv
            | Opcode::SbbNzcv => {
                let ty = operand_types(0);
                ty == operand_types(1) && ty.is_some_and(Type::is_integer)
            }
            Opcode::AndNot => {
                let ty = operand_types(0);
                ty == operand_types(1)
                    && ty == result_types(0)
                    && ty.is_some_and(|ty| ty.is_integer() || ty == Type::V128)
            }
            Opcode::UnsignedDivide | Opcode::SignedDivide => {
                let ty = operand_types(0);
                ty == operand_types(1)
                    && ty == result_types(0)
                    && ty == result_types(1)
                    && ty
                        .and_then(Type::bit_width)
                        .is_some_and(|bits| matches!(bits, 32 | 64))
            }
            Opcode::UnsignedDivideWide => true,
            Opcode::UnsignedMulWide | Opcode::SignedMulWide => {
                let ty = operand_types(0);
                ty == operand_types(1)
                    && ty == result_types(0)
                    && ty == result_types(1)
                    && ty
                        .and_then(Type::bit_width)
                        .is_some_and(|bits| matches!(bits, 32 | 64))
            }
            Opcode::ParallelBitDeposit | Opcode::ParallelBitExtract => true,
            Opcode::AddShift | Opcode::SubShift => shifted_binary(
                operand_types(0),
                operand_types(1),
                result_types(0),
                instruction.aux(),
                false,
            ),
            Opcode::AddSigned32 | Opcode::SubSigned32 => instruction.aux() <= 4,
            Opcode::MulAdd | Opcode::MulSub => true,
            Opcode::Abs => instruction.aux() <= 1,
            Opcode::AbsNzcv => true,
            Opcode::AndShift | Opcode::OrShift | Opcode::XorShift => shifted_binary(
                operand_types(0),
                operand_types(1),
                result_types(0),
                instruction.aux(),
                true,
            ),
            Opcode::And | Opcode::Or | Opcode::Xor => {
                let ty = operand_types(0);
                ty == operand_types(1)
                    && ty == result_types(0)
                    && ty.is_some_and(|ty| ty.is_integer() || ty == Type::V128)
            }
            Opcode::VectorBinary => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && VectorBinaryOp::decode(instruction.aux()).is_some()
            }
            Opcode::VectorSumAbsoluteDifferences => true,
            Opcode::VectorUabdl => true,
            Opcode::VectorUqshl => true,
            Opcode::VectorMinPosition => true,
            Opcode::VectorTest => {
                operand_types(0) == Some(Type::V128)
                    && operand_types(1) == Some(Type::V128)
                    && result_types(0) == Some(Type::I32)
            }
            Opcode::VectorSignTest => {
                operand_types(0) == Some(Type::V128)
                    && operand_types(1) == Some(Type::V128)
                    && result_types(0) == Some(Type::I32)
                    && matches!(
                        ElementSize::decode(instruction.aux()),
                        Some(ElementSize::I32 | ElementSize::I64)
                    )
            }
            Opcode::VectorConstant => {
                result_types(0) == Some(Type::V128)
                    && VectorConstantKind::decode(instruction.aux()).is_some()
            }
            Opcode::VectorByteMask => {
                operand_types(0) == Some(Type::V128)
                    && operand_types(1) == Some(Type::V128)
                    && result_types(0) == Some(Type::I32)
            }
            Opcode::VectorSignMask => {
                operand_types(0) == Some(Type::V128)
                    && result_types(0) == Some(Type::I32)
                    && matches!(
                        ElementSize::decode(instruction.aux()),
                        Some(ElementSize::I32 | ElementSize::I64)
                    )
            }
            Opcode::VectorFpBinary => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && FpBinaryOp::decode(instruction.aux()).is_some()
            }
            Opcode::VectorFpAddSub => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && FpSize::decode(instruction.aux()).is_some()
            }
            Opcode::VectorFpHorizontal => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && FpBinaryOp::decode(instruction.aux()).is_some_and(|operation| {
                        operation.form() == crate::FpBinaryForm::Packed
                            && matches!(
                                operation.kind(),
                                crate::FpBinaryKind::Add | crate::FpBinaryKind::Sub
                            )
                    })
            }
            Opcode::VectorFpDot => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && FpDotOp::decode(instruction.aux()).is_some()
            }
            Opcode::VectorFpFma => {
                operands.len() == 3
                    && operands.iter().all(|value| {
                        superblock
                            .values
                            .get(*value)
                            .is_some_and(|v| v.ty() == Type::V128)
                    })
                    && result_types(0) == Some(Type::V128)
                    && FpFmaOp::decode(instruction.aux()).is_some()
            }
            Opcode::VectorFpFmaPair => {
                operands.len() == 6
                    && operands.iter().all(|value| {
                        superblock
                            .values
                            .get(*value)
                            .is_some_and(|v| v.ty() == Type::V128)
                    })
                    && results.len() == 2
                    && result_types(0) == Some(Type::V128)
                    && result_types(1) == Some(Type::V128)
                    && FpFmaOp::decode(instruction.aux()).is_some()
            }
            Opcode::ScalarFpFma => {
                operands.len() == 4
                    && operands.iter().all(|value| {
                        superblock
                            .values
                            .get(*value)
                            .is_some_and(|v| v.ty() == Type::V128)
                    })
                    && result_types(0) == Some(Type::V128)
                    && FpFmaOp::decode(instruction.aux()).is_some()
            }
            Opcode::VectorFpSqrt => {
                operand_types(0) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && FpSize::decode(instruction.aux()).is_some()
            }
            Opcode::ScalarFpSqrt => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && FpSize::decode(instruction.aux()).is_some()
            }
            Opcode::VectorFpEstimate => {
                operand_types(0) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && FpEstimateKind::decode(instruction.aux()).is_some()
            }
            Opcode::ScalarFpEstimate => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && FpEstimateKind::decode(instruction.aux()).is_some()
            }
            Opcode::VectorFpRound => {
                operand_types(0) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && FpRoundOp::decode(instruction.aux()).is_some()
            }
            Opcode::ScalarFpRound => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && FpRoundOp::decode(instruction.aux()).is_some()
            }
            Opcode::VectorFpToSigned => {
                operand_types(0) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && FpToIntOp::decode(instruction.aux()).is_some()
            }
            Opcode::VectorFpToSignedPair => {
                operand_types(0) == Some(Type::V128)
                    && operand_types(1) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && FpToIntOp::decode(instruction.aux()).is_some()
            }
            Opcode::VectorSignedToFp => {
                operand_types(0) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && FpSize::decode(instruction.aux()).is_some()
            }
            Opcode::VectorSignedToFpPair => {
                operand_types(0) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && result_types(1) == Some(Type::V128)
                    && FpSize::decode(instruction.aux()).is_some()
            }
            Opcode::VectorFpWiden => {
                operand_types(0) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && VectorHalf::decode(instruction.aux()).is_some()
            }
            Opcode::VectorFpNarrow => {
                operand_types(0) == Some(Type::V128) && result_types(0) == Some(Type::V128)
            }
            Opcode::VectorFpNarrowPair => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
            }
            Opcode::VectorFp16ToFp32 => {
                operand_types(0) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && VectorHalf::decode(instruction.aux()).is_some()
            }
            Opcode::VectorFp32ToFp16 => {
                operand_types(0) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && FpRoundOp::decode(instruction.aux())
                        .is_some_and(|operation| operation.size() == FpSize::F32)
            }
            Opcode::VectorFp32ToFp16Pair => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && FpRoundOp::decode(instruction.aux())
                        .is_some_and(|operation| operation.size() == FpSize::F32)
            }
            Opcode::ScalarFpConvert => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && FpSize::decode(instruction.aux()).is_some()
            }
            Opcode::ScalarSignedToFp => {
                operand_types(0) == Some(Type::V128)
                    && matches!(operand_types(1), Some(Type::I32 | Type::I64))
                    && result_types(0) == Some(Type::V128)
                    && FpSize::decode(instruction.aux()).is_some()
            }
            Opcode::ScalarFpToSigned => {
                operand_types(0) == Some(Type::V128)
                    && matches!(result_types(0), Some(Type::I32 | Type::I64))
                    && FpToIntOp::decode(instruction.aux()).is_some()
            }
            Opcode::FpCompare => {
                operand_types(0) == Some(Type::V128)
                    && operand_types(1) == Some(Type::V128)
                    && FpCompareOp::decode(instruction.aux()).is_some()
            }
            Opcode::ScalarFpMaskCompare | Opcode::VectorFpMaskCompare => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && FpMaskCompareOp::decode(instruction.aux()).is_some()
            }
            Opcode::VectorUnary => {
                operand_types(0) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && VectorUnaryOp::decode(instruction.aux()).is_some()
            }
            Opcode::VectorNarrow => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && VectorNarrowOp::decode(instruction.aux()).is_some()
            }
            Opcode::VectorExtend => {
                operand_types(0) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && VectorExtendOp::decode(instruction.aux()).is_some()
            }
            Opcode::VectorHorizontal => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && VectorHorizontalOp::decode(instruction.aux()).is_some()
            }
            Opcode::VectorExtract => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && VectorExtractOffset::decode(instruction.aux()).is_some()
            }
            Opcode::ScalarToVector => {
                matches!(operand_types(0), Some(Type::I32 | Type::I64))
                    && result_types(0) == Some(Type::V128)
                    && ElementSize::decode(instruction.aux()).and_then(element_type)
                        == operand_types(0)
            }
            Opcode::VectorMoveScalar => {
                operand_types(0) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && matches!(
                        ElementSize::decode(instruction.aux()),
                        Some(ElementSize::I32 | ElementSize::I64)
                    )
            }
            Opcode::VectorBroadcast => {
                ElementSize::decode(instruction.aux()).and_then(element_type) == operand_types(0)
                    && result_types(0) == Some(Type::V128)
            }
            Opcode::VectorBroadcastLane => {
                operand_types(0) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && ElementSize::decode(instruction.aux()).is_some()
            }
            Opcode::VectorZero => result_types(0) == Some(Type::V128),
            Opcode::AesEncryptRound
            | Opcode::AesDecryptRound
            | Opcode::AesMixColumns
            | Opcode::AesInverseMixColumns => true,
            Opcode::AesKeyGenAssist => instruction.aux() <= u64::from(u8::MAX),
            Opcode::VectorShuffle => {
                operand_types(0) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && VectorShuffleMask::decode(instruction.aux()).is_some()
            }
            Opcode::VectorShuffle2 => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && VectorShuffle2Mask::decode(instruction.aux()).is_some()
            }
            Opcode::VectorBlend => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && VectorBlendMask::decode(instruction.aux()).is_some()
            }
            Opcode::VectorSelect => {
                operands.len() == 3
                    && operands.iter().all(|value| {
                        superblock
                            .values
                            .get(*value)
                            .is_some_and(|value| value.ty() == Type::V128)
                    })
                    && result_types(0) == Some(Type::V128)
            }
            Opcode::VectorTableLookup => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
            }
            Opcode::VectorTableLookup2 => {
                operands.len() == 3
                    && operands.iter().all(|value| {
                        superblock
                            .values
                            .get(*value)
                            .is_some_and(|value| value.ty() == Type::V128)
                    })
                    && result_types(0) == Some(Type::V128)
            }
            Opcode::PackedStringCompareImplicit | Opcode::PackedStringCompareExplicit => {
                PackedStringControl::decode(instruction.aux()).is_some()
            }
            Opcode::VectorMaskFromBits => matches!(
                ElementSize::decode(instruction.aux()),
                Some(ElementSize::I8 | ElementSize::I16)
            ),
            Opcode::Sha1Rounds => Sha1RoundKind::decode(instruction.aux()).is_some(),
            Opcode::Sha1Hash
            | Opcode::Sha1ScheduleUpdate1
            | Opcode::Sha256Rounds1
            | Opcode::Sha256Rounds2
            | Opcode::Sha256ScheduleUpdate0
            | Opcode::Sha256ScheduleUpdate1 => true,
            Opcode::VectorExtractElement => {
                operand_types(0) == Some(Type::V128)
                    && VectorLane::decode(instruction.aux())
                        .and_then(|lane| element_type(lane.element()))
                        == result_types(0)
            }
            Opcode::VectorInsertElement => {
                operand_types(0) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && VectorLane::decode(instruction.aux())
                        .and_then(|lane| element_type(lane.element()))
                        .zip(operand_types(1))
                        .is_some_and(|(element, input)| {
                            input.is_integer()
                                && input
                                    .bit_width()
                                    .zip(element.bit_width())
                                    .is_some_and(|(input, element)| input >= element)
                        })
            }
            Opcode::LoadVectorElement => load_vector_element(
                superblock,
                instruction.aux(),
                operand_types(0),
                operand_types(1),
                operand_types(2),
                result_types(0),
            ),
            Opcode::VectorGatherLane => {
                operand_types(0) == Some(Type::V128)
                    && operand_types(1) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && result_types(1) == Some(Type::V128)
                    && gather_lane(
                        superblock,
                        instruction.aux(),
                        operand_types(2),
                        operand_types(3),
                    )
            }
            Opcode::LoadVectorMasked => {
                operand_types(0) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && masked_vector_memory(
                        superblock,
                        instruction.aux(),
                        operand_types(1),
                        operand_types(2),
                    )
            }
            Opcode::StoreVectorMasked => {
                operand_types(0) == Some(Type::V128)
                    && operand_types(1) == Some(Type::V128)
                    && masked_vector_memory(
                        superblock,
                        instruction.aux(),
                        operand_types(2),
                        operand_types(3),
                    )
            }
            Opcode::VectorWideningMultiply => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && VectorWideningMultiplyOp::decode(instruction.aux()).is_some()
            }
            Opcode::VectorPairwiseMadd => true,
            Opcode::VectorRoundedMultiplyHigh => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && instruction.aux() == 0
            }
            Opcode::VectorSign => {
                vector_binary(operand_types(0), operand_types(1), result_types(0))
                    && ElementSize::decode(instruction.aux())
                        .is_some_and(|element| element != ElementSize::I64)
            }
            Opcode::VectorShift => {
                operand_types(0) == Some(Type::V128)
                    && operand_types(1).is_some_and(|ty| ty.is_integer() || ty == Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && VectorShiftOp::decode(instruction.aux()).is_some()
            }
            Opcode::ShiftLeft | Opcode::ShiftRight | Opcode::ShiftRightSigned => {
                let ty = operand_types(0);
                ty == result_types(0)
                    && ty.is_some_and(Type::is_integer)
                    && operand_types(1).is_some_and(Type::is_integer)
            }
            Opcode::ExtractBits => {
                let input = operand_types(0);
                let output = result_types(0);
                input.is_some_and(Type::is_integer)
                    && output.is_some_and(Type::is_integer)
                    && BitRange::decode(instruction.aux()).is_some_and(|range| {
                        input
                            .and_then(Type::bit_width)
                            .is_some_and(|bits| u16::from(range.lsb() + range.bits()) <= bits)
                            && output
                                .and_then(Type::bit_width)
                                .is_some_and(|bits| u16::from(range.bits()) <= bits)
                    })
            }
            Opcode::FunnelShiftLeft | Opcode::FunnelShiftRight => {
                let ty = operand_types(0);
                ty == operand_types(1)
                    && ty == result_types(0)
                    && ty
                        .and_then(Type::bit_width)
                        .is_some_and(|bits| matches!(bits, 32 | 64))
                    && operand_types(2) == Some(Type::I8)
            }
            Opcode::RotateLeft | Opcode::RotateRight => {
                let ty = operand_types(0);
                ty == result_types(0)
                    && ty
                        .and_then(Type::bit_width)
                        .is_some_and(|bits| matches!(bits, 8 | 16 | 32 | 64))
                    && operand_types(1).is_some_and(Type::is_integer)
            }
            Opcode::RotateThroughCarry => {
                let ty = operand_types(0);
                ty == result_types(0)
                    && ty
                        .and_then(Type::bit_width)
                        .is_some_and(|bits| matches!(bits, 8 | 16 | 32 | 64))
                    && operand_types(1) == Some(Type::I8)
                    && operand_types(2) == Some(Type::I32)
                    && result_types(1) == Some(Type::I32)
                    && RotateDirection::decode(instruction.aux()).is_some()
            }
            Opcode::ZeroExtend | Opcode::SignExtend => extends(operand_types(0), result_types(0)),
            Opcode::Truncate => extends(result_types(0), operand_types(0)),
            Opcode::Extract => extract(operand_types(0), result_types(0), instruction.aux()),
            Opcode::Insert => insert(
                operand_types(0),
                operand_types(1),
                result_types(0),
                instruction.aux(),
            ),
            Opcode::LoadPf | Opcode::LoadAf | Opcode::LoadNzcv => {
                result_types(0) == Some(Type::I32)
            }
            Opcode::StorePf | Opcode::StoreAf => operand_types(0).is_some_and(Type::is_integer),
            Opcode::StoreNzcv => operand_types(0) == Some(Type::I32),
            Opcode::InvalidateFlags => FlagMask::decode(instruction.aux()).is_some(),
            Opcode::WriteRflags => {
                operand_types(0) == Some(Type::I32)
                    && operand_types(1) == Some(Type::I32)
                    && FlagMask::decode(instruction.aux()).is_some()
            }
            Opcode::Icmp => {
                let ty = operand_types(0);
                ty == operand_types(1)
                    && ty.is_some_and(Type::is_integer)
                    && result_types(0) == Some(Type::I32)
                    && NzcvControl::decode(instruction.aux()).is_some()
            }
            Opcode::SignedMulRflags => {
                let ty = operand_types(0);
                ty == operand_types(1)
                    && ty.is_some_and(Type::is_integer)
                    && operand_types(2).is_some_and(Type::is_integer)
                    && result_types(0) == Some(Type::I32)
            }
            Opcode::ShiftFlags => {
                let ty = operand_types(0);
                ty == operand_types(1)
                    && ty.is_some_and(Type::is_integer)
                    && operand_types(2).is_some_and(Type::is_integer)
                    && operand_types(3) == Some(Type::I32)
                    && result_types(0) == Some(Type::I32)
                    && ShiftFlagsControl::decode(instruction.aux()).is_some()
            }
            Opcode::RotateFlags => {
                operand_types(0).is_some_and(Type::is_integer)
                    && operand_types(1).is_some_and(Type::is_integer)
                    && RotateDirection::decode(instruction.aux()).is_some()
            }
            Opcode::NzcvSelect | Opcode::Parity => result_types(0) == Some(Type::I32),
            Opcode::CarryInvert => true,
            Opcode::RmifNzcv => operand_types(0) == Some(Type::I64),
            Opcode::SetSmallNzv => {
                operand_types(0) == Some(Type::I32)
                    && matches!(
                        IntegerSize::decode(instruction.aux()),
                        Some(IntegerSize::I8 | IntegerSize::I16)
                    )
            }
            Opcode::AxFlag => operand_types(0) == Some(Type::I32),
            Opcode::Select => {
                operand_types(0) == Some(Type::I32)
                    && operand_types(1) == operand_types(2)
                    && operand_types(1) == result_types(0)
            }
            Opcode::SelectBool => {
                let result = result_types(0);
                operand_types(0) == Some(Type::I32)
                    && operand_types(1) == operand_types(2)
                    && operand_types(1) == result
                    && result.is_some_and(|ty| ty.is_integer() || ty.is_address())
            }
            Opcode::SelectCmp | Opcode::SelectTest => {
                let result = result_types(0);
                operand_types(0) == operand_types(1)
                    && operand_types(0).is_some_and(Type::is_integer)
                    && (instruction.opcode() != Opcode::SelectTest
                        || operand_types(0)
                            .and_then(Type::bit_width)
                            .is_some_and(|bits| bits >= 32))
                    && operand_types(2) == operand_types(3)
                    && operand_types(2) == result
                    && result.is_some_and(|ty| ty.is_integer() || ty.is_address())
                    && NzcvControl::decode(instruction.aux()).is_some_and(|control| {
                        instruction.opcode() != Opcode::SelectTest
                            || matches!(
                                control.condition(),
                                NzcvCondition::Equal | NzcvCondition::NotEqual
                            )
                    })
            }
            Opcode::SelectNzcv => {
                let result = result_types(0);
                operand_types(0) == operand_types(1)
                    && operand_types(0) == result
                    && result.is_some_and(|ty| ty.is_integer() || ty.is_address())
                    && NzcvCondition::decode(instruction.aux()).is_some()
            }
            Opcode::ConditionalIncrement => {
                let result = result_types(0);
                let mask = result.and_then(Type::bit_width).map(|bits| {
                    if bits >= 64 {
                        u64::MAX
                    } else {
                        (1_u64 << bits) - 1
                    }
                });
                operand_types(0) == result
                    && operand_types(1) == result
                    && result.is_some_and(Type::is_integer)
                    && mask.is_some_and(|mask| {
                        operands
                            .get(1)
                            .and_then(|&value| superblock.immediate_value(value))
                            .is_some_and(|imm| {
                                let masked = imm & mask;
                                masked == 0 || masked == mask
                            })
                    })
                    && NzcvCondition::decode(instruction.aux()).is_some()
            }
            Opcode::IntToAddress => int_to_address(operand_types(0), result_types(0)),
            Opcode::AddressToInt => address_to_int(operand_types(0), result_types(0)),
            Opcode::AddressAdd => address_add(operand_types(0), operand_types(1), result_types(0)),
            Opcode::Prefetch => PrefetchKind::decode(instruction.aux()).is_some(),
            Opcode::LoadMem => load_mem(
                superblock,
                instruction.aux(),
                operand_types(0),
                operand_types(1),
                result_types(0),
            ),
            Opcode::LoadSignedMem => {
                memory_address(operand_types(0))
                    && memory_address(operand_types(1))
                    && MemoryOperand::decode(instruction.aux())
                        .and_then(|operand| superblock.memory.get(operand.access()))
                        .is_some_and(|access| {
                            matches!(
                                access.order(),
                                crate::MemoryOrder::Relaxed | crate::MemoryOrder::AcqRel
                            ) && matches!(
                                (access.size(), result_types(0)),
                                (
                                    AccessSize::Byte | AccessSize::Word,
                                    Some(Type::I32 | Type::I64)
                                ) | (AccessSize::Dword, Some(Type::I64))
                            )
                        })
            }
            Opcode::LoadMemPair => memory_pair_mem(
                superblock,
                instruction.aux(),
                operand_types(0),
                operand_types(1),
                result_types(0),
                result_types(1),
            ),
            Opcode::StoreMem => store_mem(
                superblock,
                instruction.aux(),
                operand_types(1),
                operand_types(2),
                operand_types(0),
            ),
            Opcode::StoreMemPair => memory_pair_mem(
                superblock,
                instruction.aux(),
                operand_types(2),
                operand_types(3),
                operand_types(0),
                operand_types(1),
            ),
            Opcode::StoreMemIf => {
                operand_types(0) == Some(Type::I32)
                    && store_mem(
                        superblock,
                        instruction.aux(),
                        operand_types(2),
                        operand_types(3),
                        operand_types(1),
                    )
            }
            Opcode::Push => {
                result_types(0) == operand_types(1)
                    && store(
                        superblock,
                        instruction.aux(),
                        operand_types(1),
                        operand_types(0),
                    )
            }
            Opcode::Pop => {
                result_types(0) == operand_types(0)
                    && load(
                        superblock,
                        instruction.aux(),
                        operand_types(0),
                        result_types(1),
                    )
            }
            Opcode::AtomicAddMem
            | Opcode::AtomicSubMem
            | Opcode::AtomicAndMem
            | Opcode::AtomicOrMem
            | Opcode::AtomicXorMem
            | Opcode::AtomicExchangeMem => atomic_mem(
                superblock,
                instruction.aux(),
                operand_types(1),
                operand_types(2),
                operand_types(0),
                result_types(0),
            ),
            Opcode::AtomicNegMem => atomic_neg_mem(
                superblock,
                instruction.aux(),
                operand_types(0),
                operand_types(1),
                result_types(0),
            ),
            Opcode::AtomicCompareExchangeMem => {
                let ty = operand_types(0);
                ty == operand_types(1)
                    && atomic_mem(
                        superblock,
                        instruction.aux(),
                        operand_types(2),
                        operand_types(3),
                        ty,
                        result_types(0),
                    )
            }
            Opcode::AtomicCompareExchangePairMem => atomic_pair_mem(
                superblock,
                instruction.aux(),
                operand_types(4),
                operand_types(5),
                [
                    operand_types(0),
                    operand_types(1),
                    operand_types(2),
                    operand_types(3),
                ],
                [result_types(0), result_types(1)],
            ),
            Opcode::StringLoad => string_load(
                superblock,
                instruction.aux(),
                [
                    operand_types(0),
                    operand_types(1),
                    operand_types(2),
                    operand_types(3),
                    operand_types(4),
                ],
                [result_types(0), result_types(1)],
            ),
            Opcode::StringStore => string_store(
                superblock,
                instruction.aux(),
                [
                    operand_types(0),
                    operand_types(1),
                    operand_types(2),
                    operand_types(3),
                ],
                [result_types(0), result_types(1)],
            ),
            Opcode::StringCopy => string_copy(
                superblock,
                instruction.aux(),
                [operand_types(0), operand_types(1), operand_types(2)],
                operand_types(3),
                operand_types(4),
                [result_types(0), result_types(1), result_types(2)],
            ),
            Opcode::StringScan => string_scan(
                superblock,
                instruction.aux(),
                [operand_types(0), operand_types(2)],
                operand_types(1),
                operand_types(3),
                [result_types(0), result_types(1)],
            ),
            Opcode::StringCompare => string_compare(
                superblock,
                instruction.aux(),
                [operand_types(0), operand_types(1), operand_types(2)],
                operand_types(3),
                operand_types(4),
                [result_types(0), result_types(1), result_types(2)],
            ),
            Opcode::AlignmentCheck => memory_address(operand_types(0)),
            Opcode::TrapIf => {
                operand_types(0) == Some(Type::I32) && TrapKind::decode(instruction.aux()).is_some()
            }
            Opcode::Fence
            | Opcode::X87Push
            | Opcode::X87ClearTags
            | Opcode::X87ClearExceptions
            | Opcode::X87Initialize => true,
            Opcode::X87PushConstant => X87Constant::decode(instruction.aux()).is_some(),
            Opcode::X87CopyPush => X87StackIndex::decode(instruction.aux()).is_some(),
            Opcode::X87BinaryValue => {
                operand_types(0) == Some(Type::F64)
                    && operand_types(1) == Some(Type::I32)
                    && matches!(operand_types(2), Some(Type::F32 | Type::F64))
                    && operand_types(3) == Some(Type::I32)
                    && result_types(0) == Some(Type::F64)
                    && X87BinaryOp::decode(instruction.aux()).is_some_and(|operation| {
                        !operation.defers_write()
                            || operation.pop_count() == crate::X87PopCount::None
                    })
            }
            Opcode::X87BinaryInteger => {
                operand_types(0) == Some(Type::I64)
                    && X87BinaryOp::decode(instruction.aux()).is_some()
            }
            Opcode::X87CompareStack => {
                result_types(0) == Some(Type::I32)
                    && X87CompareOp::decode(instruction.aux()).is_some()
            }
            Opcode::X87CompareValue => {
                matches!(operand_types(0), Some(Type::F32 | Type::F64))
                    && result_types(0) == Some(Type::I32)
                    && X87CompareValueOp::decode(instruction.aux()).is_some()
            }
            Opcode::X87CompareInteger => {
                operand_types(0) == Some(Type::I64)
                    && result_types(0) == Some(Type::I32)
                    && X87CompareValueOp::decode(instruction.aux()).is_some()
            }
            Opcode::X87SetCondition => operand_types(0) == Some(Type::I32),
            Opcode::X87StoreStack => X87StoreOp::decode(instruction.aux()).is_some(),
            Opcode::X87StoreMemory => {
                operand_types(0).is_some_and(|ty| ty.is_integer() || ty.is_address())
                    && X87FloatStoreOp::decode(instruction.aux()).is_some()
            }
            Opcode::X87LoadExtended
            | Opcode::X87LoadPackedBcd
            | Opcode::X87StoreExtended
            | Opcode::X87StorePackedBcd => {
                operand_types(0).is_some_and(|ty| ty.is_integer() || ty.is_address())
            }
            Opcode::X87LoadEnvironment => {
                operand_types(0).is_some_and(|ty| ty.is_integer() || ty.is_address())
                    && result_types(0) == Some(Type::I16)
                    && matches!(
                        AccessSize::decode(instruction.aux()),
                        Some(AccessSize::Word | AccessSize::Dword)
                    )
            }
            Opcode::X87LoadInteger => {
                operand_types(0) == Some(Type::I64)
                    && matches!(
                        AccessSize::decode(instruction.aux()),
                        Some(AccessSize::Word | AccessSize::Dword | AccessSize::Qword)
                    )
            }
            Opcode::X87StoreInteger => {
                operand_types(0).is_some_and(|ty| ty.is_integer() || ty.is_address())
                    && X87IntegerStoreOp::decode(instruction.aux()).is_some()
            }
            Opcode::X87Stack => X87StackOp::decode(instruction.aux()).is_some(),
            Opcode::MmxRead => {
                result_types(0) == Some(Type::I64)
                    && MmxRegister::decode(instruction.aux()).is_some()
            }
            Opcode::MmxWrite => {
                operand_types(0) == Some(Type::I64)
                    && MmxRegister::decode(instruction.aux()).is_some()
            }
            Opcode::X87ReadStack => {
                result_types(0) == Some(Type::F64)
                    && result_types(1) == Some(Type::I32)
                    && X87StackIndex::decode(instruction.aux()).is_some()
            }
            Opcode::X87ReadStatus => {
                result_types(0) == Some(Type::I16) && result_types(1) == Some(Type::I16)
            }
            Opcode::X87ReadTagWord => result_types(0) == Some(Type::I16),
            Opcode::X87WriteControl => operand_types(0) == Some(Type::I16),
            Opcode::X87CheckExceptions => operand_types(0) == Some(Type::I16),
            Opcode::X87ConditionalMove => {
                operand_types(0) == Some(Type::I32)
                    && X87StackIndex::decode(instruction.aux()).is_some()
            }
            Opcode::X87Unary => X87UnaryOp::decode(instruction.aux()).is_some(),
            Opcode::X87Test => result_types(0) == Some(Type::I32),
            Opcode::X87Complex => X87ComplexOp::decode(instruction.aux()).is_some(),
            Opcode::ReadState => StateSlot::decode(instruction.aux())
                .is_some_and(|slot| state_type(superblock.mode, slot) == result_types(0)),
            Opcode::WriteState => StateSlot::decode(instruction.aux())
                .is_some_and(|slot| state_type(superblock.mode, slot) == operand_types(0)),
            Opcode::SetFpMode => operand_types(0) == Some(Type::I32),
            Opcode::MergeFpStatus => {
                operand_types(0) == Some(Type::I32) && result_types(0) == Some(Type::I32)
            }
            Opcode::ReadTimestamp => result_types(0) == Some(Type::I64),
            Opcode::ReadXcr0 => result_types(0) == Some(Type::I64),
            Opcode::ReadRandom => {
                result_types(0) == Some(Type::I64) && result_types(1) == Some(Type::I32)
            }
            Opcode::LoadSegmentLimit => {
                operand_types(0) == Some(Type::I16)
                    && result_types(0) == Some(Type::I64)
                    && result_types(1) == Some(Type::I32)
            }
            Opcode::CacheLine => CacheLineAccess::decode(instruction.aux())
                .is_some_and(|access| superblock.memory_access(access.memory()).is_some()),
            Opcode::ScalarF64Binary => {
                operand_types(0) == Some(Type::F64)
                    && operand_types(1) == Some(Type::F64)
                    && result_types(0) == Some(Type::F64)
                    && crate::X87BinaryKind::decode_u64(instruction.aux()).is_some()
            }
            Opcode::ScalarF64Unary => {
                operand_types(0) == Some(Type::F64)
                    && result_types(0) == Some(Type::F64)
                    && crate::ScalarF64UnaryOp::decode(instruction.aux()).is_some()
            }
            Opcode::F32ToF64 => {
                operand_types(0) == Some(Type::F32) && result_types(0) == Some(Type::F64)
            }
            Opcode::F64ToF32 => {
                operand_types(0) == Some(Type::F64) && result_types(0) == Some(Type::F32)
            }
            Opcode::I64ToF64 => {
                operand_types(0) == Some(Type::I64) && result_types(0) == Some(Type::F64)
            }
            Opcode::ScalarF64Const => {
                result_types(0) == Some(Type::F64) && X87Constant::decode(instruction.aux()).is_some()
            }
            Opcode::ScalarF64Compare => {
                operand_types(0) == Some(Type::F64)
                    && operand_types(1) == Some(Type::F64)
                    && result_types(0) == Some(Type::I32)
                    && instruction.aux() <= 1
            }
            Opcode::ScalarF64Select => {
                operand_types(0) == Some(Type::I32)
                    && operand_types(1) == Some(Type::F64)
                    && operand_types(2) == Some(Type::F64)
                    && result_types(0) == Some(Type::F64)
            }
            Opcode::ScalarF64ToInt => {
                operand_types(0) == Some(Type::F64)
                    && crate::ScalarF64ToIntOp::decode(instruction.aux()).is_some_and(|operation| {
                        let expected = match operation.size() {
                            AccessSize::Word => Type::I16,
                            AccessSize::Dword => Type::I32,
                            AccessSize::Qword => Type::I64,
                            _ => return false,
                        };
                        result_types(0) == Some(expected)
                    })
            }
            Opcode::X87WindowGuard => {
                result_types(0) == Some(Type::I32)
                    && crate::X87WindowGuardOp::decode(instruction.aux()).is_some()
            }
            Opcode::X87ReadRelative => {
                result_types(0) == Some(Type::F64)
                    && X87StackIndex::decode(instruction.aux()).is_some()
            }
            Opcode::X87WriteRelative => {
                operand_types(0) == Some(Type::F64)
                    && X87StackIndex::decode(instruction.aux()).is_some()
            }
            Opcode::X87CommitMeta => crate::X87CommitMetaOp::decode(instruction.aux()).is_some(),
            Opcode::X87ReadRelativeExt80 => {
                result_types(0) == Some(Type::V128)
                    && X87StackIndex::decode(instruction.aux() & !crate::EXT80_DISCARD_NZCV_BIT)
                        .is_some()
            }
            Opcode::X87WriteRelativeExt80 => {
                operand_types(0) == Some(Type::V128)
                    && X87StackIndex::decode(instruction.aux() & !crate::EXT80_DISCARD_NZCV_BIT)
                        .is_some()
            }
            Opcode::Ext80Const => {
                result_types(0) == Some(Type::V128)
                    && X87Constant::decode(instruction.aux()).is_some()
            }
            Opcode::F64ToExt80 => {
                operand_types(0) == Some(Type::F64) && result_types(0) == Some(Type::V128)
            }
            Opcode::I64ToExt80 => {
                operand_types(0) == Some(Type::I64) && result_types(0) == Some(Type::V128)
            }
            Opcode::Ext80ToF32 => {
                operand_types(0) == Some(Type::V128) && result_types(0) == Some(Type::F32)
            }
            Opcode::Ext80ToF64 => {
                operand_types(0) == Some(Type::V128) && result_types(0) == Some(Type::F64)
            }
            Opcode::Ext80ToInt => {
                operand_types(0) == Some(Type::V128)
                    && crate::ScalarF64ToIntOp::decode(
                        instruction.aux() & !crate::EXT80_DISCARD_NZCV_BIT,
                    )
                    .is_some_and(|operation| {
                        let expected = match operation.size() {
                            AccessSize::Word => Type::I16,
                            AccessSize::Dword => Type::I32,
                            AccessSize::Qword => Type::I64,
                            _ => return false,
                        };
                        result_types(0) == Some(expected)
                    })
            }
            Opcode::Ext80Unary => {
                operand_types(0) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && crate::ScalarF64UnaryOp::decode(instruction.aux()).is_some()
            }
            Opcode::Ext80Binary => {
                operand_types(0) == Some(Type::V128)
                    && operand_types(1) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
                    && crate::X87BinaryKind::decode_u64(
                        instruction.aux() & !crate::EXT80_DISCARD_NZCV_BIT,
                    )
                    .is_some()
            }
            Opcode::Ext80Compare => {
                operand_types(0) == Some(Type::V128)
                    && operand_types(1) == Some(Type::V128)
                    && result_types(0) == Some(Type::I32)
                    && (instruction.aux() & !crate::EXT80_DISCARD_NZCV_BIT) <= 1
            }
            Opcode::Ext80Select => {
                operand_types(0) == Some(Type::I32)
                    && operand_types(1) == Some(Type::V128)
                    && operand_types(2) == Some(Type::V128)
                    && result_types(0) == Some(Type::V128)
            }
            Opcode::ScalarF64FixNan => {
                operand_types(0) == Some(Type::F64)
                    && operand_types(1) == Some(Type::F64)
                    && operand_types(2) == Some(Type::F64)
                    && result_types(0) == Some(Type::F64)
            }
        };
        if !valid {
            return Err(VerifyError::TypeMismatch(inst));
        }
    }
    for (block, _) in superblock.blocks() {
        for taken in [true, false] {
            for (flag, source) in superblock.branch_flags(block, taken) {
                let valid = match source {
                    crate::FlagValue::Value(value) => {
                        let ty = superblock
                            .value(value)
                            .map(|value| value.ty())
                            .ok_or(VerifyError::InvalidValue(value))?;
                        if flag == FlagMask::PF {
                            ty.is_integer()
                        } else {
                            flag == FlagMask::AF && ty == Type::I32
                        }
                    }
                    crate::FlagValue::Xor { lhs, rhs } => {
                        let lhs_ty = superblock
                            .value(lhs)
                            .map(|value| value.ty())
                            .ok_or(VerifyError::InvalidValue(lhs))?;
                        let rhs_ty = superblock
                            .value(rhs)
                            .map(|value| value.ty())
                            .ok_or(VerifyError::InvalidValue(rhs))?;
                        flag == FlagMask::AF && lhs_ty == rhs_ty && lhs_ty.is_integer()
                    }
                    crate::FlagValue::Arithmetic {
                        operation: _,
                        lhs,
                        rhs,
                    } => {
                        let lhs_ty = superblock
                            .value(lhs)
                            .map(|value| value.ty())
                            .ok_or(VerifyError::InvalidValue(lhs))?;
                        let rhs_ty = superblock
                            .value(rhs)
                            .map(|value| value.ty())
                            .ok_or(VerifyError::InvalidValue(rhs))?;
                        flag == FlagMask::PF && lhs_ty == rhs_ty && lhs_ty.is_integer()
                    }
                };
                if !valid {
                    return Err(VerifyError::BadExitState);
                }
            }
        }
    }
    Ok(())
}

fn vector_binary(lhs: Option<Type>, rhs: Option<Type>, output: Option<Type>) -> bool {
    lhs == Some(Type::V128) && rhs == lhs && output == lhs
}

const fn element_type(element: ElementSize) -> Option<Type> {
    Some(match element {
        ElementSize::I8 => Type::I8,
        ElementSize::I16 => Type::I16,
        ElementSize::I32 => Type::I32,
        ElementSize::I64 => Type::I64,
    })
}

fn int_to_address(input: Option<Type>, output: Option<Type>) -> bool {
    matches!(
        (input, output),
        (Some(Type::I32), Some(Type::Address32)) | (Some(Type::I64), Some(Type::Address64))
    )
}

fn address_to_int(input: Option<Type>, output: Option<Type>) -> bool {
    matches!(
        (input, output),
        (Some(Type::Address32), Some(Type::I32)) | (Some(Type::Address64), Some(Type::I64))
    )
}

fn address_add(base: Option<Type>, offset: Option<Type>, output: Option<Type>) -> bool {
    base == output
        && matches!(
            (base, offset),
            (Some(Type::Address32), Some(Type::I32)) | (Some(Type::Address64), Some(Type::I64))
        )
}

fn shifted_binary(
    lhs: Option<Type>,
    rhs: Option<Type>,
    output: Option<Type>,
    aux: u64,
    allow_rotate: bool,
) -> bool {
    let Some(shift) = Shift::decode(aux) else {
        return false;
    };
    lhs == rhs
        && lhs == output
        && matches!(lhs, Some(Type::I32 | Type::I64))
        && (allow_rotate || shift.ty() != ShiftType::Ror)
        && lhs
            .and_then(Type::bit_width)
            .is_some_and(|width| u16::from(shift.amount()) < width)
}

fn extends(smaller: Option<Type>, larger: Option<Type>) -> bool {
    let (Some(smaller), Some(larger)) = (smaller, larger) else {
        return false;
    };
    if !(smaller.is_integer() || smaller.is_address())
        || !(larger.is_integer() || larger.is_address())
    {
        return false;
    }
    matches!(
        (smaller.bit_width(), larger.bit_width()),
        (Some(small), Some(large)) if small < large
    )
}

fn extract(input: Option<Type>, output: Option<Type>, index: u64) -> bool {
    matches!(
        (input.and_then(Type::bit_width), output.and_then(Type::bit_width)),
        (Some(input), Some(output))
            if output < input && field_fits(input, output, index)
    )
}

fn insert(base: Option<Type>, value: Option<Type>, result: Option<Type>, index: u64) -> bool {
    base == result
        && matches!(
            (base.and_then(Type::bit_width), value.and_then(Type::bit_width)),
            (Some(base), Some(value))
                if value < base && field_fits(base, value, index)
        )
}

fn field_fits(container_bits: u16, field_bits: u16, byte: u64) -> bool {
    byte.checked_mul(8)
        .and_then(|offset| offset.checked_add(u64::from(field_bits)))
        .is_some_and(|end| end <= u64::from(container_bits))
}

fn load(superblock: &SuperBlock, aux: u64, address: Option<Type>, result: Option<Type>) -> bool {
    memory_address(address)
        && aux_id::<MemoryId>(aux)
            .and_then(|id| superblock.memory.get(id))
            .is_some_and(|access| memory_value_matches(access.size(), result))
}

fn store(superblock: &SuperBlock, aux: u64, address: Option<Type>, value: Option<Type>) -> bool {
    memory_address(address)
        && aux_id::<MemoryId>(aux)
            .and_then(|id| superblock.memory.get(id))
            .is_some_and(|access| memory_value_matches(access.size(), value))
}

fn load_mem(
    superblock: &SuperBlock,
    aux: u64,
    base: Option<Type>,
    index: Option<Type>,
    result: Option<Type>,
) -> bool {
    memory_address(base)
        && memory_address(index)
        && MemoryOperand::decode(aux)
            .and_then(|operand| superblock.memory.get(operand.access()))
            .is_some_and(|access| memory_value_matches(access.size(), result))
}

fn load_vector_element(
    superblock: &SuperBlock,
    aux: u64,
    vector: Option<Type>,
    base: Option<Type>,
    index: Option<Type>,
    result: Option<Type>,
) -> bool {
    vector == Some(Type::V128)
        && result == Some(Type::V128)
        && memory_address(base)
        && memory_address(index)
        && VectorElementMemory::decode(aux)
            .and_then(|element| {
                superblock
                    .memory
                    .get(element.address().access())
                    .map(|access| (access, element.lane()))
            })
            .is_some_and(|(access, lane)| {
                access.order() == crate::MemoryOrder::Relaxed
                    && match access.size() {
                        AccessSize::Byte => lane.element() == ElementSize::I8,
                        AccessSize::Word => lane.element() == ElementSize::I16,
                        AccessSize::Dword => lane.element() == ElementSize::I32,
                        AccessSize::Qword => lane.element() == ElementSize::I64,
                        AccessSize::Vec128 | AccessSize::Vec256 => false,
                    }
            })
}

fn gather_lane(superblock: &SuperBlock, aux: u64, base: Option<Type>, index: Option<Type>) -> bool {
    memory_address(base)
        && memory_address(index)
        && VectorElementMemory::decode(aux)
            .and_then(|element| {
                superblock
                    .memory
                    .get(element.address().access())
                    .map(|access| (access, element.lane()))
            })
            .is_some_and(|(access, lane)| {
                access.cache() == crate::CachePolicy::Temporal
                    && match access.size() {
                        AccessSize::Dword => lane.element() == ElementSize::I32,
                        AccessSize::Qword => lane.element() == ElementSize::I64,
                        AccessSize::Byte
                        | AccessSize::Word
                        | AccessSize::Vec128
                        | AccessSize::Vec256 => false,
                    }
            })
}

fn masked_vector_memory(
    superblock: &SuperBlock,
    aux: u64,
    base: Option<Type>,
    index: Option<Type>,
) -> bool {
    memory_address(base)
        && memory_address(index)
        && MemoryOperand::decode(aux)
            .and_then(|operand| superblock.memory.get(operand.access()))
            .is_some_and(|access| {
                access.cache() == crate::CachePolicy::Temporal
                    && matches!(
                        access.size(),
                        AccessSize::Byte | AccessSize::Word | AccessSize::Dword | AccessSize::Qword
                    )
            })
}

fn store_mem(
    superblock: &SuperBlock,
    aux: u64,
    base: Option<Type>,
    index: Option<Type>,
    value: Option<Type>,
) -> bool {
    memory_address(base)
        && memory_address(index)
        && MemoryOperand::decode(aux)
            .and_then(|operand| superblock.memory.get(operand.access()))
            .is_some_and(|access| memory_value_matches(access.size(), value))
}

fn memory_pair_mem(
    superblock: &SuperBlock,
    aux: u64,
    base: Option<Type>,
    index: Option<Type>,
    low: Option<Type>,
    high: Option<Type>,
) -> bool {
    memory_address(base)
        && memory_address(index)
        && low == Some(Type::V128)
        && high == Some(Type::V128)
        && MemoryOperand::decode(aux)
            .and_then(|operand| superblock.memory.get(operand.access()))
            .is_some_and(|access| access.size() == AccessSize::Vec256)
}

fn memory_address(ty: Option<Type>) -> bool {
    matches!(
        ty,
        Some(Type::I32 | Type::I64 | Type::Address32 | Type::Address64)
    )
}

fn atomic_mem(
    superblock: &SuperBlock,
    aux: u64,
    base: Option<Type>,
    index: Option<Type>,
    value: Option<Type>,
    previous: Option<Type>,
) -> bool {
    value == previous
        && value.is_some_and(Type::is_integer)
        && store_mem(superblock, aux, base, index, value)
}

fn atomic_neg_mem(
    superblock: &SuperBlock,
    aux: u64,
    base: Option<Type>,
    index: Option<Type>,
    previous: Option<Type>,
) -> bool {
    previous.is_some_and(Type::is_integer) && store_mem(superblock, aux, base, index, previous)
}

fn atomic_pair_mem(
    superblock: &SuperBlock,
    aux: u64,
    base: Option<Type>,
    index: Option<Type>,
    inputs: [Option<Type>; 4],
    results: [Option<Type>; 2],
) -> bool {
    memory_address(base)
        && memory_address(index)
        && inputs.iter().all(|&ty| ty == Some(Type::I64))
        && results.iter().all(|&ty| ty == Some(Type::I64))
        && MemoryOperand::decode(aux)
            .and_then(|operand| superblock.memory.get(operand.access()))
            .is_some_and(|access| access.size() == AccessSize::Vec128)
}

fn scalar_access_matches(size: AccessSize, ty: Option<Type>) -> bool {
    ty.and_then(Type::bit_width) == Some(size.bytes() * 8)
}

fn memory_value_matches(size: AccessSize, ty: Option<Type>) -> bool {
    scalar_access_matches(size, ty)
        || (ty == Some(Type::V128)
            && matches!(
                size,
                AccessSize::Byte
                    | AccessSize::Word
                    | AccessSize::Dword
                    | AccessSize::Qword
                    | AccessSize::Vec128
            ))
}

fn state_type(mode: GuestMode, slot: StateSlot) -> Option<Type> {
    match slot {
        StateSlot::Gpr(index) if index < 16 => Some(match mode {
            GuestMode::X86 => Type::I32,
            GuestMode::X86_64 => Type::I64,
        }),
        StateSlot::Vector(index) | StateSlot::YmmHigh(index) if index < 16 => Some(Type::V128),
        StateSlot::Flags => Some(Type::Flags),
        StateSlot::Mxcsr | StateSlot::DirectionStep => Some(Type::I32),
        StateSlot::SegmentBaseDirty | StateSlot::DirectionFlag => Some(Type::I8),
        StateSlot::RflagsSystem => Some(Type::I64),
        StateSlot::X87Control
        | StateSlot::Es
        | StateSlot::Cs
        | StateSlot::Ss
        | StateSlot::Ds
        | StateSlot::Fs
        | StateSlot::Gs => Some(Type::I16),
        StateSlot::FsBase | StateSlot::GsBase | StateSlot::InstructionPointer => Some(match mode {
            GuestMode::X86 => Type::Address32,
            GuestMode::X86_64 => Type::Address64,
        }),
        _ => None,
    }
}

fn string_store(
    superblock: &SuperBlock,
    aux: u64,
    operands: [Option<Type>; 4],
    results: [Option<Type>; 2],
) -> bool {
    let [address, value, count, step] = operands;
    matches!(address, Some(Type::I32 | Type::I64))
        && address == count
        && results.iter().all(|&ty| ty == address)
        && step == Some(Type::I32)
        && aux_id::<MemoryId>(aux)
            .and_then(|id| superblock.memory.get(id))
            .is_some_and(|access| scalar_access_matches(access.size(), value))
}

fn string_load(
    superblock: &SuperBlock,
    aux: u64,
    operands: [Option<Type>; 5],
    results: [Option<Type>; 2],
) -> bool {
    let [address, previous, count, step, segment_base] = operands;
    matches!(address, Some(Type::I32 | Type::I64))
        && address == count
        && address == results[0]
        && matches!(previous, Some(Type::I32 | Type::I64))
        && previous == results[1]
        && step == Some(Type::I32)
        && segment_base == Some(Type::I64)
        && aux_id::<MemoryId>(aux)
            .and_then(|id| superblock.memory.get(id))
            .is_some_and(|access| {
                matches!(
                    access.size(),
                    AccessSize::Byte | AccessSize::Word | AccessSize::Dword | AccessSize::Qword
                ) && access.size().bytes() * 8 <= previous.and_then(Type::bit_width).unwrap_or(0)
            })
}

fn string_copy(
    superblock: &SuperBlock,
    aux: u64,
    addresses: [Option<Type>; 3],
    step: Option<Type>,
    segment_base: Option<Type>,
    results: [Option<Type>; 3],
) -> bool {
    let address = addresses[0];
    matches!(address, Some(Type::I32 | Type::I64))
        && addresses.iter().all(|&ty| ty == address)
        && results.iter().all(|&ty| ty == address)
        && step == Some(Type::I32)
        && segment_base == Some(Type::I64)
        && aux_id::<MemoryId>(aux)
            .and_then(|id| superblock.memory.get(id))
            .is_some_and(|access| {
                matches!(
                    access.size(),
                    AccessSize::Byte | AccessSize::Word | AccessSize::Dword | AccessSize::Qword
                )
            })
}

fn string_scan(
    superblock: &SuperBlock,
    aux: u64,
    addresses: [Option<Type>; 2],
    value: Option<Type>,
    step: Option<Type>,
    results: [Option<Type>; 2],
) -> bool {
    let address = addresses[0];
    matches!(address, Some(Type::I32 | Type::I64))
        && addresses[1] == address
        && results.iter().all(|&ty| ty == address)
        && step == Some(Type::I32)
        && crate::StringScanAccess::decode(aux)
            .and_then(|access| superblock.memory.get(access.memory()))
            .is_some_and(|access| scalar_access_matches(access.size(), value))
}

fn string_compare(
    superblock: &SuperBlock,
    aux: u64,
    addresses: [Option<Type>; 3],
    step: Option<Type>,
    segment_base: Option<Type>,
    results: [Option<Type>; 3],
) -> bool {
    let address = addresses[0];
    matches!(address, Some(Type::I32 | Type::I64))
        && addresses.iter().all(|&ty| ty == address)
        && results.iter().all(|&ty| ty == address)
        && step == Some(Type::I32)
        && segment_base == Some(Type::I64)
        && crate::StringCompareAccess::decode(aux)
            .and_then(|control| superblock.memory.get(control.memory()))
            .is_some_and(|access| {
                matches!(
                    access.size(),
                    AccessSize::Byte | AccessSize::Word | AccessSize::Dword | AccessSize::Qword
                )
            })
}

#[cfg(test)]
mod tests {
    use super::{Type, extends, extract, insert};

    #[test]
    fn integer_fields_use_byte_offsets() {
        assert!(extract(Some(Type::I64), Some(Type::I16), 6));
        assert!(insert(Some(Type::I64), Some(Type::I16), Some(Type::I64), 6));
        assert!(!extract(Some(Type::I64), Some(Type::I16), 7));
        assert!(!insert(
            Some(Type::I64),
            Some(Type::I16),
            Some(Type::I64),
            7
        ));
    }

    #[test]
    fn scalar_resize_stays_in_the_gpr_register_file() {
        assert!(extends(Some(Type::I32), Some(Type::I64)));
        assert!(extends(Some(Type::I32), Some(Type::Address64)));
        assert!(extends(Some(Type::Address32), Some(Type::I64)));
        assert!(!extends(Some(Type::F32), Some(Type::I64)));
        assert!(!extends(Some(Type::F32), Some(Type::F64)));
        assert!(!extends(Some(Type::F64), Some(Type::V128)));
    }
}
