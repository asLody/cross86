use alloc::vec::Vec;

use aarch64_ir::{
    ArenaId, BitRange, BlockId, BranchCondition, BranchTarget, ElementSize, ExitTarget,
    FpBinaryForm, FpBinaryKind, FpBinaryOp, FpFmaOp, FpSize, InstId, IntegerSize, MemoryAccess,
    NzcvCondition, Opcode, ParityControl, SuperBlock, TerminatorKind, Type, ValueDef, ValueId,
    VectorLane, VectorShuffle2Mask, VectorShuffleMask,
};

use super::CompileError;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum MachineInputRole {
    Input { late: bool },
    Recovery,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct MachineInput {
    pub value: ValueId,
    pub role: MachineInputRole,
}

#[inline(always)]
pub(super) fn representative(representatives: &[ValueId], value: ValueId) -> ValueId {
    if representatives.is_empty() {
        value
    } else {
        representatives[value.index()]
    }
}

pub(super) fn value_representatives(
    superblock: &SuperBlock,
    mut representatives: Vec<ValueId>,
) -> Vec<ValueId> {
    representatives.clear();
    if !superblock.has_alias() {
        return representatives;
    }
    let values = superblock.value_slice();
    let count = values.len();
    representatives.extend((0..count).map(|index| {
        ValueId::from_index(index)
            .unwrap_or_else(|| unreachable!("value indices are representable"))
    }));
    for (index, record) in values.iter().enumerate() {
        if record.is_alias()
            && let ValueDef::Alias { value: source } = record.definition()
        {
            representatives[index] = representatives[source.index()];
        }
    }
    representatives
}

pub(super) fn is_scalar(ty: Type) -> bool {
    ty.is_integer() || ty.is_address()
}

pub(super) const fn uses_vector_register(ty: Type) -> bool {
    matches!(ty, Type::F32 | Type::F64 | Type::V128)
}

/// Visits the SSA values read by the selected AArch64 instruction.
///
/// Most operations read their IR operands directly. A few absorb integer
/// views such as truncates and extracts; those operations read the backing
/// value instead. Register allocation and lowering share this selection rule
/// so an absorbed view cannot hide a live register dependency.
pub(super) fn visit_inputs(
    superblock: &SuperBlock,
    representatives: &[ValueId],
    inst: InstId,
    instruction: aarch64_ir::Instruction,
    mut visit: impl FnMut(ValueId, bool),
) -> Result<(), CompileError> {
    let operands = superblock
        .instruction_operands(&instruction)
        .ok_or(CompileError::InvalidInstruction(inst))?;
    let opcode = instruction.opcode();
    let late_uses = opcode.late_uses();
    let values = superblock.value_slice();
    let has_alias = superblock.has_alias();
    if !needs_operand_selection(opcode) {
        if late_uses == 0 {
            for &value in operands {
                let record = values
                    .get(value.index())
                    .ok_or(CompileError::InvalidValue(value))?;
                let value = if record.needs_read_view() {
                    read_view_for_record(superblock, value)?
                } else {
                    value
                };
                visit(
                    if has_alias {
                        representatives[value.index()]
                    } else {
                        value
                    },
                    false,
                );
            }
        } else {
            for (index, &value) in operands.iter().enumerate() {
                let record = values
                    .get(value.index())
                    .ok_or(CompileError::InvalidValue(value))?;
                let value = if record.needs_read_view() {
                    read_view_for_record(superblock, value)?
                } else {
                    value
                };
                let late = index < 16 && late_uses & (1_u16 << index) != 0;
                visit(
                    if has_alias {
                        representatives[value.index()]
                    } else {
                        value
                    },
                    late,
                );
            }
        }
        return Ok(());
    }

    if opcode == Opcode::StoreMem {
        if let [val, base, idx] = *operands
            && let (Some(v), Some(b), Some(i)) = (
                values.get(val.index()),
                values.get(base.index()),
                values.get(idx.index()),
            )
            && (!matches!(v.ty(), Type::I8 | Type::I16) || !v.is_view_op())
            && !v.needs_read_view()
            && !b.needs_read_view()
            && !i.needs_read_view()
        {
            visit(
                if has_alias {
                    representatives[val.index()]
                } else {
                    val
                },
                late_uses & (1_u16 << 0) != 0,
            );
            visit(
                if has_alias {
                    representatives[base.index()]
                } else {
                    base
                },
                late_uses & (1_u16 << 1) != 0,
            );
            visit(
                if has_alias {
                    representatives[idx.index()]
                } else {
                    idx
                },
                late_uses & (1_u16 << 2) != 0,
            );
            return Ok(());
        }
    } else if late_uses == 0 {
        match opcode {
            Opcode::Add | Opcode::Sub | Opcode::And | Opcode::AndNot | Opcode::Or | Opcode::Xor => {
                if let [lhs, rhs] = *operands
                    && instruction.result_count() != 0
                    && let Some(res) = values.get(instruction.result_start() as usize)
                    && let (Some(l), Some(r)) = (values.get(lhs.index()), values.get(rhs.index()))
                    && !l.needs_low_input_resolution()
                    && !l.needs_read_view()
                    && !r.needs_low_input_resolution()
                    && !r.needs_read_view()
                {
                    let res_int = res.ty().is_integer() || res.ty().is_address();
                    if !res_int
                        || ((l.ty().is_integer() || l.ty().is_address())
                            && (r.ty().is_integer() || r.ty().is_address()))
                    {
                        visit(
                            if has_alias {
                                representatives[lhs.index()]
                            } else {
                                lhs
                            },
                            false,
                        );
                        visit(
                            if has_alias {
                                representatives[rhs.index()]
                            } else {
                                rhs
                            },
                            false,
                        );
                        return Ok(());
                    }
                }
            }
            Opcode::Mul => {
                if let [lhs, rhs] = *operands
                    && instruction.result_count() != 0
                    && let Some(res) = values.get(instruction.result_start() as usize)
                    && (res.ty().is_integer() || res.ty().is_address())
                    && let (Some(l), Some(r)) = (values.get(lhs.index()), values.get(rhs.index()))
                    && !l.needs_low_input_resolution()
                    && !l.needs_read_view()
                    && !r.needs_low_input_resolution()
                    && !r.needs_read_view()
                    && (l.ty().is_integer() || l.ty().is_address())
                    && (r.ty().is_integer() || r.ty().is_address())
                {
                    visit(
                        if has_alias {
                            representatives[lhs.index()]
                        } else {
                            lhs
                        },
                        false,
                    );
                    visit(
                        if has_alias {
                            representatives[rhs.index()]
                        } else {
                            rhs
                        },
                        false,
                    );
                    return Ok(());
                }
            }
            Opcode::ShiftLeft
            | Opcode::ShiftRight
            | Opcode::ShiftRightSigned
            | Opcode::RotateLeft
            | Opcode::RotateRight => {
                if let [input, count] = *operands
                    && let (Some(in_rec), Some(cnt_rec)) =
                        (values.get(input.index()), values.get(count.index()))
                    && !in_rec.is_view_op()
                    && !in_rec.needs_read_view()
                    && !cnt_rec.needs_read_view()
                    && (in_rec.ty().is_integer() || in_rec.ty().is_address())
                {
                    visit(
                        if has_alias {
                            representatives[input.index()]
                        } else {
                            input
                        },
                        false,
                    );
                    visit(
                        if has_alias {
                            representatives[count.index()]
                        } else {
                            count
                        },
                        false,
                    );
                    return Ok(());
                }
            }
            Opcode::AddNzcv | Opcode::SubNzcv | Opcode::TestNz => {
                if let [lhs, rhs] = *operands
                    && IntegerSize::decode(instruction.aux()).is_some()
                    && let (Some(l), Some(r)) = (values.get(lhs.index()), values.get(rhs.index()))
                    && !l.needs_low_input_resolution()
                    && !l.needs_read_view()
                    && !r.needs_low_input_resolution()
                    && !r.needs_read_view()
                    && (l.ty().is_integer() || l.ty().is_address())
                    && (r.ty().is_integer() || r.ty().is_address())
                {
                    visit(
                        if has_alias {
                            representatives[lhs.index()]
                        } else {
                            lhs
                        },
                        false,
                    );
                    visit(
                        if has_alias {
                            representatives[rhs.index()]
                        } else {
                            rhs
                        },
                        false,
                    );
                    return Ok(());
                }
            }
            Opcode::TestZ => {
                if let [lhs, rhs] = *operands
                    && IntegerSize::decode(instruction.aux()).is_some_and(|size| size.bits() >= 32)
                    && let (Some(l), Some(r)) = (values.get(lhs.index()), values.get(rhs.index()))
                    && !l.needs_low_input_resolution()
                    && !l.needs_read_view()
                    && !r.needs_low_input_resolution()
                    && !r.needs_read_view()
                    && (l.ty().is_integer() || l.ty().is_address())
                    && (r.ty().is_integer() || r.ty().is_address())
                {
                    visit(
                        if has_alias {
                            representatives[lhs.index()]
                        } else {
                            lhs
                        },
                        false,
                    );
                    visit(
                        if has_alias {
                            representatives[rhs.index()]
                        } else {
                            rhs
                        },
                        false,
                    );
                    return Ok(());
                }
            }
            Opcode::ZeroExtend | Opcode::SignExtend => {
                if let [input] = *operands
                    && let Some(rec) = values.get(input.index())
                    && !rec.is_view_op()
                    && !rec.needs_read_view()
                    && (rec.ty().is_integer() || rec.ty().is_address())
                {
                    visit(
                        if has_alias {
                            representatives[input.index()]
                        } else {
                            input
                        },
                        false,
                    );
                    return Ok(());
                }
            }
            _ => {}
        }
    }

    visit_selected_inputs(
        superblock,
        representatives,
        inst,
        instruction,
        operands,
        late_uses,
        visit,
    )
}

#[inline]
pub(super) fn visit_terminator_inputs(
    superblock: &SuperBlock,
    block: BlockId,
    mut visit: impl FnMut(ValueId) -> Result<(), CompileError>,
) -> Result<(), CompileError> {
    let Some(terminator) = superblock.block(block).and_then(|block| block.terminator()) else {
        return Err(CompileError::InvalidBlock(block));
    };
    macro_rules! push {
        ($val:expr) => {
            visit(read_view(superblock, $val)?)?
        };
    }
    match terminator.kind() {
        TerminatorKind::Jump(_) => {}
        TerminatorKind::Branch {
            condition,
            taken,
            skipped,
        } => {
            match condition {
                BranchCondition::Value(value) => {
                    if constant_slice_value(superblock, value).is_none() {
                        push!(value);
                    }
                }
                BranchCondition::Compare {
                    lhs,
                    rhs,
                    condition,
                } => {
                    if constant_compare(superblock, lhs, rhs, condition).is_some() {
                    } else if let Some(slice) = zero_test(superblock, lhs, rhs, condition)? {
                        push!(slice.value());
                    } else {
                        push!(lhs);
                        push!(rhs);
                    }
                }
                BranchCondition::Nzcv(_) | BranchCondition::Constant(_) => {}
            }
            for target in [taken, skipped] {
                if let BranchTarget::Exit {
                    target: ExitTarget::Value(value),
                    ..
                } = target
                {
                    push!(value);
                }
            }
        }
        TerminatorKind::Call {
            target,
            return_address,
        } => {
            if let ExitTarget::Value(value) = target {
                push!(value);
            }
            push!(return_address);
        }
        TerminatorKind::Exit {
            target: ExitTarget::Value(value),
            ..
        } => push!(value),
        TerminatorKind::Exit { .. } => {}
    }
    for write in superblock.exit_state(block) {
        push!(write.value());
    }
    for taken in [true, false] {
        for (_, source) in superblock.branch_flags(block, taken) {
            for value in source.values().into_iter().flatten() {
                push!(value);
            }
        }
    }
    Ok(())
}

#[inline]
pub(super) fn visit_machine_inputs(
    superblock: &SuperBlock,
    representatives: &[ValueId],
    inst: InstId,
    instruction: aarch64_ir::Instruction,
    mut visit: impl FnMut(MachineInput),
) -> Result<(), CompileError> {
    if instruction.operand_count() != 0 {
        visit_inputs(
            superblock,
            representatives,
            inst,
            instruction,
            |value, late| {
                visit(MachineInput {
                    value,
                    role: MachineInputRole::Input { late },
                });
            },
        )?;
    }
    if instruction
        .opcode()
        .properties()
        .contains(aarch64_ir::OpProperties::MAY_FAULT)
        && let Some(source) = instruction.source()
    {
        let values = superblock.value_slice();
        let has_alias = superblock.has_alias();
        if let Some(flags) = superblock.instruction_recovery_flags(instruction) {
            for value in flags.values().into_iter().flatten() {
                let record = values
                    .get(value.index())
                    .ok_or(CompileError::InvalidValue(value))?;
                let value = if record.needs_read_view() {
                    read_view_for_record(superblock, value)?
                } else {
                    value
                };
                visit(MachineInput {
                    value: if has_alias {
                        representatives[value.index()]
                    } else {
                        value
                    },
                    role: MachineInputRole::Recovery,
                });
            }
        }
        for rec_val in superblock.source_recovery_values(source) {
            let Some(value) = rec_val.source().as_value() else {
                continue;
            };
            let record = values
                .get(value.index())
                .ok_or(CompileError::InvalidValue(value))?;
            let value = if record.needs_read_view() {
                read_view_for_record(superblock, value)?
            } else {
                value
            };
            visit(MachineInput {
                value: if has_alias {
                    representatives[value.index()]
                } else {
                    value
                },
                role: MachineInputRole::Recovery,
            });
        }
    }
    Ok(())
}

pub(super) const fn is_tombstone(opcode: Opcode) -> bool {
    matches!(opcode, Opcode::Nop | Opcode::InvalidateFlags)
}

const fn needs_operand_selection(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::Add
            | Opcode::Sub
            | Opcode::And
            | Opcode::AndNot
            | Opcode::Or
            | Opcode::Xor
            | Opcode::ShiftLeft
            | Opcode::ShiftRight
            | Opcode::ShiftRightSigned
            | Opcode::RotateLeft
            | Opcode::RotateRight
            | Opcode::RotateThroughCarry
            | Opcode::Mul
            | Opcode::UnsignedMulWide
            | Opcode::SignedMulWide
            | Opcode::UnsignedDivide
            | Opcode::SignedDivide
            | Opcode::UnsignedDivideWide
            | Opcode::AddNzcv
            | Opcode::SubNzcv
            | Opcode::TestNz
            | Opcode::TestZ
            | Opcode::ScalarToVector
            | Opcode::VectorBroadcast
            | Opcode::VectorInsertElement
            | Opcode::VectorFpBinary
            | Opcode::VectorFpFma
            | Opcode::VectorFpFmaPair
            | Opcode::ZeroExtend
            | Opcode::SignExtend
            | Opcode::ByteSwap
            | Opcode::BitScanForward
            | Opcode::BitScanReverse
            | Opcode::CountLeadingZeros
            | Opcode::CountTrailingZeros
            | Opcode::PopulationCount
            | Opcode::ShiftFlags
            | Opcode::StoreMem
            | Opcode::Select
            | Opcode::SelectCmp
            | Opcode::SelectTest
            | Opcode::SelectNzcv
    )
}

#[inline(never)]
fn visit_selected_inputs(
    superblock: &SuperBlock,
    representatives: &[ValueId],
    inst: InstId,
    instruction: aarch64_ir::Instruction,
    operands: &[ValueId],
    late_uses: u16,
    mut visit: impl FnMut(ValueId, bool),
) -> Result<(), CompileError> {
    let mut selected = |index: usize, value: ValueId| -> Result<(), CompileError> {
        let value = read_view(superblock, value)?;
        let late = index < 16 && late_uses & (1_u16 << index) != 0;
        visit(representative(representatives, value), late);
        Ok(())
    };

    match instruction.opcode() {
        Opcode::Add | Opcode::Sub | Opcode::And | Opcode::AndNot | Opcode::Or | Opcode::Xor => {
            let ty = superblock
                .result_id(inst, 0)
                .and_then(|value| superblock.value(value))
                .map(|value| value.ty())
                .ok_or(CompileError::InvalidInstruction(inst))?;
            if !ty.is_integer() && !ty.is_address() {
                for (index, &value) in operands.iter().enumerate() {
                    selected(index, value)?;
                }
                return Ok(());
            }
            let bits = ty
                .bit_width()
                .and_then(|bits| u8::try_from(bits).ok())
                .ok_or(CompileError::InvalidInstruction(inst))?;
            for (index, &value) in operands.iter().enumerate() {
                selected(index, low_input(superblock, value, bits)?)?;
            }
        }
        Opcode::ShiftLeft
        | Opcode::ShiftRight
        | Opcode::ShiftRightSigned
        | Opcode::RotateLeft
        | Opcode::RotateRight => {
            let [input, count] = operands else {
                return Err(CompileError::InvalidInstruction(inst));
            };
            selected(0, BitSlice::resolve(superblock, *input)?.value())?;
            selected(1, *count)?;
        }
        Opcode::RotateThroughCarry => {
            let [input, count, carry] = operands else {
                return Err(CompileError::InvalidInstruction(inst));
            };
            selected(0, BitSlice::resolve(superblock, *input)?.value())?;
            selected(1, *count)?;
            selected(2, *carry)?;
        }
        Opcode::Mul
        | Opcode::UnsignedMulWide
        | Opcode::SignedMulWide
        | Opcode::UnsignedDivide
        | Opcode::SignedDivide
        | Opcode::UnsignedDivideWide => {
            let bits = superblock
                .result_id(inst, 0)
                .and_then(|value| superblock.value(value))
                .map(|value| value.ty())
                .and_then(Type::bit_width)
                .and_then(|bits| u8::try_from(bits).ok())
                .ok_or(CompileError::InvalidInstruction(inst))?;
            for (index, &value) in operands.iter().enumerate() {
                selected(index, low_input(superblock, value, bits)?)?;
            }
        }
        Opcode::AddNzcv | Opcode::SubNzcv => {
            let bits = IntegerSize::decode(instruction.aux())
                .map(IntegerSize::bits)
                .ok_or(CompileError::InvalidInstruction(inst))?;
            for (index, &value) in operands.iter().enumerate() {
                selected(index, narrow_nzcv_input(superblock, value, bits)?)?;
            }
        }
        Opcode::TestNz | Opcode::TestZ => {
            let bits = IntegerSize::decode(instruction.aux())
                .map(IntegerSize::bits)
                .ok_or(CompileError::InvalidInstruction(inst))?;
            if instruction.opcode() == Opcode::TestZ
                && bits < 32
                && let [lhs, rhs] = operands
                && let Some((src, _, _)) = shifted_zero_test(superblock, *lhs, *rhs, bits)?
            {
                selected(0, src)?;
                return Ok(());
            }
            for (index, &value) in operands.iter().enumerate() {
                selected(index, low_input(superblock, value, bits)?)?;
            }
        }
        Opcode::ScalarToVector | Opcode::VectorBroadcast => {
            let [input] = operands else {
                return Err(CompileError::InvalidInstruction(inst));
            };
            let bits = ElementSize::decode(instruction.aux())
                .map(|element| 8 << element.log2_bytes())
                .ok_or(CompileError::InvalidInstruction(inst))?;
            selected(0, low_input(superblock, *input, bits)?)?;
        }
        Opcode::VectorInsertElement => {
            let [base, input] = operands else {
                return Err(CompileError::InvalidInstruction(inst));
            };
            let bits = VectorLane::decode(instruction.aux())
                .map(|lane| 8 << lane.element().log2_bytes())
                .ok_or(CompileError::InvalidInstruction(inst))?;
            selected(0, *base)?;
            selected(1, low_input(superblock, *input, bits)?)?;
        }
        Opcode::VectorFpBinary => {
            let [lhs, rhs] = operands else {
                return Err(CompileError::InvalidInstruction(inst));
            };
            let op = FpBinaryOp::decode(instruction.aux())
                .ok_or(CompileError::InvalidInstruction(inst))?;
            if op.form() == FpBinaryForm::Packed && op.kind() == FpBinaryKind::Mul {
                let (sel_lhs, sel_rhs, _) =
                    select_fp_broadcast_pair(superblock, *lhs, *rhs, op.size());
                selected(0, sel_lhs)?;
                selected(1, sel_rhs)?;
            } else {
                selected(0, *lhs)?;
                selected(1, *rhs)?;
            }
        }
        Opcode::VectorFpFma => {
            let [lhs, rhs, addend] = operands else {
                return Err(CompileError::InvalidInstruction(inst));
            };
            let op =
                FpFmaOp::decode(instruction.aux()).ok_or(CompileError::InvalidInstruction(inst))?;
            let (sel_lhs, sel_rhs, _) = select_fp_broadcast_pair(superblock, *lhs, *rhs, op.size());
            selected(0, sel_lhs)?;
            selected(1, sel_rhs)?;
            selected(2, *addend)?;
        }
        Opcode::VectorFpFmaPair => {
            let [ll, lr, la, ul, ur, ua] = operands else {
                return Err(CompileError::InvalidInstruction(inst));
            };
            let op =
                FpFmaOp::decode(instruction.aux()).ok_or(CompileError::InvalidInstruction(inst))?;
            let (sel_ll, sel_lr, _) = select_fp_broadcast_pair(superblock, *ll, *lr, op.size());
            let (sel_ul, sel_ur, _) = select_fp_broadcast_pair(superblock, *ul, *ur, op.size());
            selected(0, sel_ll)?;
            selected(1, sel_lr)?;
            selected(2, *la)?;
            selected(3, sel_ul)?;
            selected(4, sel_ur)?;
            selected(5, *ua)?;
        }
        Opcode::ZeroExtend | Opcode::SignExtend => {
            let [input] = operands else {
                return Err(CompileError::InvalidInstruction(inst));
            };
            selected(0, BitSlice::resolve(superblock, *input)?.value())?;
        }
        Opcode::StoreMem => {
            let [value, base, index] = operands else {
                return Err(CompileError::InvalidInstruction(inst));
            };
            selected(0, narrow_store_input(superblock, *value)?)?;
            selected(1, *base)?;
            selected(2, *index)?;
        }
        Opcode::ByteSwap
        | Opcode::BitScanForward
        | Opcode::BitScanReverse
        | Opcode::CountLeadingZeros
        | Opcode::CountTrailingZeros
        | Opcode::PopulationCount => {
            let [input] = operands else {
                return Err(CompileError::InvalidInstruction(inst));
            };
            let ty = superblock
                .result_id(inst, 0)
                .and_then(|value| superblock.value(value))
                .map(|value| value.ty())
                .ok_or(CompileError::InvalidInstruction(inst))?;
            selected(0, word_input(superblock, *input, ty)?)?;
        }
        Opcode::ShiftFlags => {
            let [result, input, count, previous_pf] = operands else {
                return Err(CompileError::InvalidInstruction(inst));
            };
            selected(0, *result)?;
            selected(1, *input)?;
            selected(2, *count)?;
            let bits = superblock
                .value(*result)
                .and_then(|value| value.ty().bit_width())
                .ok_or(CompileError::InvalidValue(*result))?;
            let mask = if bits == 64 { 0x3f } else { 0x1f };
            if immediate_value(superblock, *count).is_none_or(|count| count as u64 & mask == 0) {
                selected(3, *previous_pf)?;
            }
        }
        Opcode::Select | Opcode::SelectCmp | Opcode::SelectTest | Opcode::SelectNzcv => {
            let (taken_idx, skipped_idx) = match instruction.opcode() {
                Opcode::Select => {
                    let [condition, _, _] = operands else {
                        return Err(CompileError::InvalidInstruction(inst));
                    };
                    selected(0, *condition)?;
                    (1, 2)
                }
                Opcode::SelectCmp | Opcode::SelectTest => {
                    let [lhs, rhs, _, _] = operands else {
                        return Err(CompileError::InvalidInstruction(inst));
                    };
                    selected(0, *lhs)?;
                    selected(1, *rhs)?;
                    (2, 3)
                }
                Opcode::SelectNzcv => {
                    if operands.len() != 2 {
                        return Err(CompileError::InvalidInstruction(inst));
                    }
                    (0, 1)
                }
                _ => unreachable!(),
            };
            let ty = superblock
                .result_id(inst, 0)
                .and_then(|value| superblock.value(value))
                .map(|value| value.ty())
                .ok_or(CompileError::InvalidInstruction(inst))?;
            match SelectPlan::choose(superblock, operands[taken_idx], operands[skipped_idx], ty) {
                SelectPlan::Zero | SelectPlan::Cset { .. } | SelectPlan::Csetm { .. } => {}
                SelectPlan::CselZero {
                    value,
                    value_is_taken,
                }
                | SelectPlan::CsincZero {
                    value,
                    value_is_taken,
                }
                | SelectPlan::CsinvZero {
                    value,
                    value_is_taken,
                } => {
                    let idx = if value_is_taken {
                        taken_idx
                    } else {
                        skipped_idx
                    };
                    selected(idx, value)?;
                }
                SelectPlan::Csel { taken, skipped } => {
                    selected(taken_idx, taken)?;
                    selected(skipped_idx, skipped)?;
                }
            }
        }
        _ => unreachable!("direct operands bypass selection"),
    }
    Ok(())
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum SelectPlan {
    Zero,
    Cset {
        invert: bool,
    },
    Csetm {
        invert: bool,
    },
    CselZero {
        value: ValueId,
        value_is_taken: bool,
    },
    CsincZero {
        value: ValueId,
        value_is_taken: bool,
    },
    CsinvZero {
        value: ValueId,
        value_is_taken: bool,
    },
    Csel {
        taken: ValueId,
        skipped: ValueId,
    },
}

impl SelectPlan {
    pub(super) fn choose(
        superblock: &SuperBlock,
        taken: ValueId,
        skipped: ValueId,
        ty: Type,
    ) -> Self {
        let Some(bits) = ty.bit_width().filter(|&b| (1..=64).contains(&b)) else {
            return Self::Csel { taken, skipped };
        };
        let mask = bit_mask(bits as u8);
        let allow_all_ones = matches!(bits, 32 | 64);
        let taken_imm = immediate_value(superblock, taken).map(|v| (v as u64) & mask);
        let skipped_imm = immediate_value(superblock, skipped).map(|v| (v as u64) & mask);
        match (taken_imm, skipped_imm) {
            (Some(0), Some(0)) => Self::Zero,
            (Some(1), Some(0)) => Self::Cset { invert: false },
            (Some(0), Some(1)) => Self::Cset { invert: true },
            (Some(v), Some(0)) if allow_all_ones && v == mask => Self::Csetm { invert: false },
            (Some(0), Some(v)) if allow_all_ones && v == mask => Self::Csetm { invert: true },
            (_, Some(0)) => Self::CselZero {
                value: taken,
                value_is_taken: true,
            },
            (Some(0), _) => Self::CselZero {
                value: skipped,
                value_is_taken: false,
            },
            (_, Some(1)) => Self::CsincZero {
                value: taken,
                value_is_taken: true,
            },
            (Some(1), _) => Self::CsincZero {
                value: skipped,
                value_is_taken: false,
            },
            (_, Some(v)) if allow_all_ones && v == mask => Self::CsinvZero {
                value: taken,
                value_is_taken: true,
            },
            (Some(v), _) if allow_all_ones && v == mask => Self::CsinvZero {
                value: skipped,
                value_is_taken: false,
            },
            _ => Self::Csel { taken, skipped },
        }
    }
}

pub(super) fn shifted_zero_test(
    superblock: &SuperBlock,
    lhs: ValueId,
    rhs: ValueId,
    size_bits: u8,
) -> Result<Option<(ValueId, bool, i64)>, CompileError> {
    if size_bits >= 32 {
        return Ok(None);
    }
    let same = superblock.resolve_alias(lhs) == superblock.resolve_alias(rhs);
    let (candidate, mask_imm) = if same {
        (lhs, bit_mask(size_bits))
    } else if let Some(imm) = immediate_value(superblock, rhs) {
        (lhs, (imm as u64) & bit_mask(size_bits))
    } else if let Some(imm) = immediate_value(superblock, lhs) {
        (rhs, (imm as u64) & bit_mask(size_bits))
    } else {
        return Ok(None);
    };
    if mask_imm == 0 {
        return Ok(None);
    }
    let resolved = superblock.resolve_alias(candidate).unwrap_or(candidate);
    let slice = BitSlice::resolve(superblock, resolved)?;
    let (src, lsb, slice_bits) = if let Some(record) = superblock.value(slice.value())
        && let ValueDef::Instruction { inst, result: 0 } = record.definition()
        && let Some(instruction) = superblock.instruction(inst)
        && instruction.opcode() == Opcode::ExtractBits
        && let Some(range) = BitRange::decode(instruction.aux())
        && let Some(&input) = superblock.operands(inst).and_then(|ops| ops.first())
    {
        let Some(combined_lsb) = slice.lsb().checked_add(range.lsb()) else {
            return Ok(None);
        };
        let available = range.bits().saturating_sub(slice.lsb());
        (input, combined_lsb, slice.bits().min(available))
    } else {
        (slice.value(), slice.lsb(), slice.bits())
    };
    if lsb == 0 || immediate_value(superblock, src).is_some() {
        return Ok(None);
    }
    let Some(src_record) = superblock.value(src) else {
        return Ok(None);
    };
    if !src_record.ty().is_integer() && !src_record.ty().is_address() {
        return Ok(None);
    }
    let effective_bits = size_bits.min(slice_bits);
    if effective_bits == 0 {
        return Ok(None);
    }
    let end = u16::from(lsb) + u16::from(effective_bits);
    if end > u16::from(value_bits(superblock, src)?) || end > 64 {
        return Ok(None);
    }
    let masked = mask_imm & bit_mask(effective_bits);
    if masked == 0 {
        return Ok(None);
    }
    let shifted = masked << lsb;
    let is_64 = end > 32;
    let encodable = if is_64 {
        aarch64_asm::imm::encode_logical_imm_64(shifted).is_some()
    } else {
        aarch64_asm::imm::encode_logical_imm_32(shifted as u32).is_some()
    };
    Ok(encodable.then_some((src, is_64, shifted as i64)))
}

/// Selects the physical value that can provide a read-only scalar view.
///
/// AArch64 W-register reads naturally select the low 32 bits of an X
/// register. Keeping this as an input-selection rule avoids merging the two
/// SSA values, so a later write to the I32 value cannot clobber a live I64
/// source.
#[inline]
pub(super) fn read_view(superblock: &SuperBlock, value: ValueId) -> Result<ValueId, CompileError> {
    let record = superblock
        .value(value)
        .ok_or(CompileError::InvalidValue(value))?;
    if !record.needs_read_view() {
        return Ok(value);
    }
    read_view_for_record(superblock, value)
}

#[inline]
fn read_view_for_record(superblock: &SuperBlock, value: ValueId) -> Result<ValueId, CompileError> {
    let slice = BitSlice {
        value,
        lsb: 0,
        bits: 32,
    }
    .resolve_views(superblock, false)?;
    Ok(if slice.lsb() == 0 && slice.bits() == 32 {
        slice.value()
    } else {
        value
    })
}

pub(super) fn narrow_store_input(
    superblock: &SuperBlock,
    value: ValueId,
) -> Result<ValueId, CompileError> {
    let record = superblock
        .value(value)
        .ok_or(CompileError::InvalidValue(value))?;
    if !matches!(record.ty(), Type::I8 | Type::I16) {
        return Ok(value);
    }
    let ValueDef::Instruction { inst, result: 0 } = record.definition() else {
        return Ok(value);
    };
    if superblock
        .instruction(inst)
        .is_none_or(|instruction| instruction.opcode() != Opcode::Truncate)
    {
        return Ok(value);
    }
    let input = superblock
        .operands(inst)
        .and_then(|operands| operands.first())
        .copied()
        .ok_or(CompileError::InvalidInstruction(inst))?;
    Ok(
        if superblock.value(input).map(|record| record.ty()) == Some(Type::I32) {
            input
        } else {
            value
        },
    )
}

/// Evaluates a scalar value whose resolved bit slice is backed by an immediate.
pub(super) fn constant_slice_value(superblock: &SuperBlock, value: ValueId) -> Option<u64> {
    let slice = BitSlice::direct(superblock, value)
        .ok()?
        .resolve_views(superblock, true)
        .ok()?;
    let raw = immediate_value(superblock, slice.value())? as u64;
    Some((raw >> slice.lsb()) & bit_mask(slice.bits()))
}

/// Returns the bit slice consumed by an equality comparison against zero.
///
/// Both allocation and branch lowering use this query so an absorbed extract
/// keeps its backing register live through the terminator.
pub(super) fn zero_test(
    superblock: &SuperBlock,
    lhs: ValueId,
    rhs: ValueId,
    condition: NzcvCondition,
) -> Result<Option<BitSlice>, CompileError> {
    let value = match condition {
        NzcvCondition::Equal | NzcvCondition::NotEqual
            if constant_slice_value(superblock, rhs) == Some(0) =>
        {
            constant_slice_value(superblock, lhs)
                .is_none()
                .then_some(lhs)
        }
        NzcvCondition::Equal | NzcvCondition::NotEqual
            if constant_slice_value(superblock, lhs) == Some(0) =>
        {
            constant_slice_value(superblock, rhs)
                .is_none()
                .then_some(rhs)
        }
        _ => None,
    };
    value
        .map(|value| BitSlice::resolve(superblock, value))
        .transpose()
}

/// Evaluates equality conditions whose operands are both constants.
pub(super) fn constant_compare(
    superblock: &SuperBlock,
    lhs: ValueId,
    rhs: ValueId,
    condition: NzcvCondition,
) -> Option<bool> {
    let lhs = constant_slice_value(superblock, lhs)?;
    let rhs = constant_slice_value(superblock, rhs)?;
    match condition {
        NzcvCondition::Equal => Some(lhs == rhs),
        NzcvCondition::NotEqual => Some(lhs != rhs),
        _ => None,
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum AddressMode {
    Base,
    Scaled(u16),
    Unscaled(i16),
    Register { index: ValueId, scaled: bool },
    RegisterSigned32 { index: ValueId, scaled: bool },
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct MemoryAddress {
    base: ValueId,
    mode: AddressMode,
}

impl MemoryAddress {
    pub(super) const fn new(base: ValueId, mode: AddressMode) -> Self {
        Self { base, mode }
    }

    pub(super) const fn base(self) -> ValueId {
        self.base
    }

    pub(super) const fn mode(self) -> AddressMode {
        self.mode
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct SelectedMemory {
    access: MemoryAccess,
    address: MemoryAddress,
}

impl SelectedMemory {
    pub(super) const fn new(access: MemoryAccess, address: MemoryAddress) -> Self {
        Self { access, address }
    }

    pub(super) const fn access(self) -> MemoryAccess {
        self.access
    }

    pub(super) const fn address(self) -> MemoryAddress {
        self.address
    }
}

#[inline(always)]
pub(super) fn immediate_value(superblock: &SuperBlock, value: ValueId) -> Option<i64> {
    let orig = *superblock.value(value)?;
    if !orig.is_immediate() && !orig.is_alias() {
        return None;
    }
    immediate_value_slow(superblock, value, orig)
}

#[inline(never)]
fn immediate_value_slow(
    superblock: &SuperBlock,
    value: ValueId,
    orig: aarch64_ir::Value,
) -> Option<i64> {
    let record = if orig.is_alias() {
        let resolved = superblock.resolve_alias(value)?;
        *superblock.value(resolved)?
    } else {
        orig
    };
    if !record.is_immediate() {
        return None;
    }
    let bits = match orig.ty() {
        ty if ty.is_integer() || ty.is_address() => ty.bit_width()?,
        _ => return None,
    };
    let ValueDef::Instruction { inst, result: 0 } = record.definition() else {
        return None;
    };
    let instruction = superblock.instruction(inst)?;
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    };
    Some((instruction.aux() & mask) as i64)
}

/// Returns bits that are provably zero in the scalar value.
///
/// This is intentionally a demand query rather than a whole-function pass:
/// instruction selection only asks for facts when they remove an AArch64
/// instruction, and the short SSA chains involved do not justify another
/// analysis table.
pub(super) fn known_zero_bits(
    superblock: &SuperBlock,
    value: ValueId,
) -> Result<u64, CompileError> {
    Ok(known_bits(superblock, value, 0)?.zero)
}

pub(super) fn upper_bits_are_zero(
    superblock: &SuperBlock,
    value: ValueId,
    bits: u8,
) -> Result<bool, CompileError> {
    let value_bits = value_bits(superblock, value)?;
    if bits >= value_bits {
        return Ok(true);
    }
    let upper = bit_mask(value_bits) & !bit_mask(bits);
    Ok(known_zero_bits(superblock, value)? & upper == upper)
}

#[derive(Copy, Clone, Default)]
struct KnownBits {
    zero: u64,
    one: u64,
}

fn known_bits(
    superblock: &SuperBlock,
    value: ValueId,
    depth: u8,
) -> Result<KnownBits, CompileError> {
    let bits = value_bits(superblock, value)?;
    let mask = bit_mask(bits);
    if depth == 12 {
        return Ok(KnownBits::default());
    }
    let record = superblock
        .value(value)
        .ok_or(CompileError::InvalidValue(value))?;
    let inst = match record.definition() {
        ValueDef::Alias { value: source } => {
            let source_bits = value_bits(superblock, source)?;
            let facts = known_bits(superblock, source, depth + 1)?;
            let mut zero = facts.zero;
            if source_bits < bits
                && source_bits <= 32
                && w32_upper_bits_zero_inner(superblock, source, source_bits, depth + 1)?
            {
                zero |= mask & !bit_mask(source_bits);
            }
            return Ok(KnownBits {
                zero: zero & mask,
                one: facts.one & mask,
            });
        }
        ValueDef::Instruction { inst, result: 0 } => inst,
        ValueDef::Instruction { .. } => return Ok(KnownBits::default()),
    };
    let instruction = superblock
        .instruction(inst)
        .ok_or(CompileError::InvalidInstruction(inst))?;
    if instruction.opcode() == Opcode::Immediate {
        let one = instruction.aux() & mask;
        return Ok(KnownBits {
            zero: !one & mask,
            one,
        });
    }

    let operands = superblock
        .operands(inst)
        .ok_or(CompileError::InvalidInstruction(inst))?;
    let unary = || {
        operands
            .first()
            .copied()
            .ok_or(CompileError::InvalidInstruction(inst))
    };
    let binary = || {
        let [lhs, rhs] = operands else {
            return Err(CompileError::InvalidInstruction(inst));
        };
        Ok((*lhs, *rhs))
    };
    let next = depth + 1;
    let facts = match instruction.opcode() {
        Opcode::Copy | Opcode::Truncate => known_bits(superblock, unary()?, next)?,
        Opcode::NzcvSelect | Opcode::Icmp => KnownBits {
            zero: mask & !1,
            one: 0,
        },
        Opcode::Parity
            if ParityControl::decode(instruction.aux())
                .is_some_and(|control| control.mask() && !control.boolean_input()) =>
        {
            KnownBits {
                zero: mask & !1,
                one: 0,
            }
        }
        Opcode::ExtractBits => {
            if let Some(range) = BitRange::decode(instruction.aux()) {
                KnownBits {
                    zero: mask & !bit_mask(range.bits().min(bits)),
                    one: 0,
                }
            } else {
                KnownBits::default()
            }
        }
        Opcode::ZeroExtend => {
            let input = unary()?;
            let input_bits = value_bits(superblock, input)?;
            let mut facts = known_bits(superblock, input, next)?;
            facts.zero |= mask & !bit_mask(input_bits);
            facts
        }
        Opcode::And => {
            let (lhs, rhs) = binary()?;
            let lhs = known_bits(superblock, lhs, next)?;
            let rhs = known_bits(superblock, rhs, next)?;
            KnownBits {
                zero: lhs.zero | rhs.zero,
                one: lhs.one & rhs.one,
            }
        }
        Opcode::Or => {
            let (lhs, rhs) = binary()?;
            let lhs = known_bits(superblock, lhs, next)?;
            let rhs = known_bits(superblock, rhs, next)?;
            KnownBits {
                zero: lhs.zero & rhs.zero,
                one: lhs.one | rhs.one,
            }
        }
        Opcode::Xor => {
            let (lhs, rhs) = binary()?;
            let lhs = known_bits(superblock, lhs, next)?;
            let rhs = known_bits(superblock, rhs, next)?;
            KnownBits {
                zero: (lhs.zero & rhs.zero) | (lhs.one & rhs.one),
                one: (lhs.zero & rhs.one) | (lhs.one & rhs.zero),
            }
        }
        Opcode::Not => {
            let input = known_bits(superblock, unary()?, next)?;
            KnownBits {
                zero: input.one,
                one: input.zero,
            }
        }
        Opcode::ShiftLeft => {
            let (input, count) = binary()?;
            let Some(count) = immediate_value(superblock, count)
                .and_then(|count| u32::try_from(count).ok())
                .filter(|&count| count < u32::from(bits))
            else {
                return Ok(KnownBits::default());
            };
            let input = known_bits(superblock, input, next)?;
            KnownBits {
                zero: (input.zero << count) | bit_mask(count as u8),
                one: input.one << count,
            }
        }
        Opcode::ShiftRight => {
            let (input, count) = binary()?;
            let Some(count) = immediate_value(superblock, count)
                .and_then(|count| u32::try_from(count).ok())
                .filter(|&count| count < u32::from(bits))
            else {
                return Ok(KnownBits::default());
            };
            let input = known_bits(superblock, input, next)?;
            let retained = bits - count as u8;
            KnownBits {
                zero: (input.zero >> count) | (mask & !bit_mask(retained)),
                one: input.one >> count,
            }
        }
        _ => KnownBits::default(),
    };
    Ok(KnownBits {
        zero: facts.zero & mask,
        one: facts.one & mask,
    })
}

pub(super) fn w32_upper_bits_zero(
    superblock: &SuperBlock,
    value: ValueId,
    bits: u8,
) -> Result<bool, CompileError> {
    if bits >= 32 {
        return Ok(true);
    }
    w32_upper_bits_zero_inner(superblock, value, bits, 0)
}

fn w32_upper_bits_zero_inner(
    superblock: &SuperBlock,
    value: ValueId,
    bits: u8,
    depth: u8,
) -> Result<bool, CompileError> {
    if depth >= 6 || bits >= 32 {
        return Ok(bits >= 32);
    }
    let record = superblock
        .value(value)
        .ok_or(CompileError::InvalidValue(value))?;
    let val_bits = value_bits(superblock, value)?;
    let inst = match record.definition() {
        ValueDef::Alias { value: source } => {
            return w32_upper_bits_zero_inner(superblock, source, bits, depth + 1);
        }
        ValueDef::Instruction { inst, result: 0 } => inst,
        ValueDef::Instruction { .. } => return Ok(false),
    };
    let instruction = superblock
        .instruction(inst)
        .ok_or(CompileError::InvalidInstruction(inst))?;
    let limit = 1_u64 << bits;
    let val_mask = bit_mask(val_bits);
    let result = match instruction.opcode() {
        Opcode::Immediate => (instruction.aux() & val_mask) < limit,
        Opcode::LoadMem | Opcode::Extract | Opcode::Truncate => val_bits <= bits,
        Opcode::ZeroExtend => superblock
            .operands(inst)
            .and_then(|ops| ops.first())
            .and_then(|&src| superblock.value(src))
            .and_then(|record| record.ty().bit_width())
            .is_some_and(|src_bits| src_bits <= u16::from(bits)),
        Opcode::Copy => {
            if let Some(&src) = superblock.operands(inst).and_then(|ops| ops.first()) {
                w32_upper_bits_zero_inner(superblock, src, bits, depth + 1)?
            } else {
                false
            }
        }
        Opcode::ExtractBits => {
            BitRange::decode(instruction.aux()).is_some_and(|range| range.bits() <= bits)
        }
        Opcode::And => superblock.operands(inst).is_some_and(|ops| {
            ops.iter().any(|&op| {
                immediate_value(superblock, op).is_some_and(|imm| (imm as u64 & val_mask) < limit)
            })
        }),
        Opcode::ShiftRight => {
            val_bits <= 32
                && superblock.operands(inst).is_some_and(|ops| {
                    ops.get(1)
                        .and_then(|&count| immediate_value(superblock, count))
                        .and_then(|count| u8::try_from(count).ok())
                        .is_some_and(|count| count < val_bits && val_bits - count <= bits)
                })
        }
        Opcode::NzcvSelect | Opcode::Icmp => true,
        Opcode::Parity => ParityControl::decode(instruction.aux())
            .is_some_and(|control| control.mask() && !control.boolean_input()),
        _ => false,
    };
    Ok(result)
}

/// Proves that a narrow definition wrote its backing W register.
pub(super) fn has_zero_upper(
    superblock: &SuperBlock,
    mut value: ValueId,
) -> Result<bool, CompileError> {
    loop {
        let record = superblock
            .value(value)
            .ok_or(CompileError::InvalidValue(value))?;
        let Some(value_bits) = record.ty().bit_width().filter(|&bits| bits <= 32) else {
            return Ok(false);
        };
        let ValueDef::Instruction { inst, result } = record.definition() else {
            return Ok(false);
        };
        let instruction = superblock
            .instruction(inst)
            .ok_or(CompileError::InvalidInstruction(inst))?;
        if result != 0 {
            return Ok(result == 1
                && value_bits == 32
                && matches!(
                    instruction.opcode(),
                    Opcode::UnsignedDivide | Opcode::SignedDivide
                ));
        }
        match instruction.opcode() {
            Opcode::Copy | Opcode::Truncate | Opcode::IntToAddress | Opcode::AddressToInt => {
                value = superblock
                    .operands(inst)
                    .and_then(|operands| operands.first())
                    .copied()
                    .ok_or(CompileError::InvalidInstruction(inst))?;
            }
            Opcode::UnsignedMulWide | Opcode::SignedMulWide | Opcode::ReadState => {
                return Ok(false);
            }
            Opcode::X87ReadStatus | Opcode::X87ReadTagWord => return Ok(true),
            _ => return Ok(value_bits == 32),
        }
    }
}

const fn bit_mask(bits: u8) -> u64 {
    if bits == 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    }
}

/// A contiguous range of bits carried by an SSA value.
///
/// Resolving this view lets instruction selection absorb representation-only
/// extracts without introducing another IR or allocating their results.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct BitSlice {
    value: ValueId,
    lsb: u8,
    bits: u8,
}

impl BitSlice {
    pub(super) fn direct(superblock: &SuperBlock, value: ValueId) -> Result<Self, CompileError> {
        Ok(Self {
            value,
            lsb: 0,
            bits: value_bits(superblock, value)?,
        })
    }

    pub(super) fn resolve(superblock: &SuperBlock, value: ValueId) -> Result<Self, CompileError> {
        let slice = Self::direct(superblock, value)?;
        slice.resolve_views(superblock, false)
    }

    fn resolve_views(
        mut self,
        superblock: &SuperBlock,
        aliases: bool,
    ) -> Result<Self, CompileError> {
        loop {
            let record = superblock
                .value(self.value)
                .ok_or(CompileError::InvalidValue(self.value))?;
            let inst = match record.definition() {
                ValueDef::Alias { value }
                    if aliases && self.end() <= value_bits(superblock, value)? =>
                {
                    self.value = value;
                    continue;
                }
                ValueDef::Alias { .. } => break,
                ValueDef::Instruction { inst, result: 0 } => inst,
                ValueDef::Instruction { .. } => break,
            };
            let instruction = superblock
                .instruction(inst)
                .ok_or(CompileError::InvalidInstruction(inst))?;
            if !matches!(
                instruction.opcode(),
                Opcode::Copy
                    | Opcode::Truncate
                    | Opcode::Extract
                    | Opcode::ZeroExtend
                    | Opcode::SignExtend
            ) {
                break;
            }
            let input = superblock
                .operands(inst)
                .and_then(|values| values.first())
                .copied()
                .ok_or(CompileError::InvalidInstruction(inst))?;
            let input_bits = value_bits(superblock, input)?;
            let offset = match instruction.opcode() {
                Opcode::Copy | Opcode::Truncate => 0,
                Opcode::Extract => u8::try_from(
                    instruction
                        .aux()
                        .checked_mul(8)
                        .ok_or(CompileError::InvalidInstruction(inst))?,
                )
                .map_err(|_| CompileError::InvalidInstruction(inst))?,
                Opcode::ZeroExtend | Opcode::SignExtend
                    if u16::from(self.lsb) + u16::from(self.bits) <= u16::from(input_bits) =>
                {
                    0
                }
                _ => break,
            };
            let Some(lsb) = self.lsb.checked_add(offset) else {
                return Err(CompileError::InvalidInstruction(inst));
            };
            if u16::from(lsb) + u16::from(self.bits) > u16::from(input_bits) {
                return Err(CompileError::InvalidInstruction(inst));
            }
            self.value = input;
            self.lsb = lsb;
        }
        Ok(self)
    }

    pub(super) const fn value(self) -> ValueId {
        self.value
    }

    pub(super) const fn lsb(self) -> u8 {
        self.lsb
    }

    pub(super) const fn bits(self) -> u8 {
        self.bits
    }

    pub(super) const fn end(self) -> u8 {
        self.lsb + self.bits
    }
}

pub(super) fn word_input(
    superblock: &SuperBlock,
    input: ValueId,
    ty: Type,
) -> Result<ValueId, CompileError> {
    if !matches!(ty, Type::I32 | Type::Address32) {
        return Ok(input);
    }
    low_input(superblock, input, 32)
}

#[inline]
pub(super) fn low_input(
    superblock: &SuperBlock,
    input: ValueId,
    bits: u8,
) -> Result<ValueId, CompileError> {
    let record = superblock
        .value(input)
        .ok_or(CompileError::InvalidValue(input))?;
    let ty = record.ty();
    if !ty.is_integer() && !ty.is_address() {
        return Err(CompileError::UnsupportedType(ty));
    }
    if !record.needs_low_input_resolution() {
        return Ok(input);
    }
    low_input_slow(superblock, input, ty, bits)
}

#[cold]
#[inline(never)]
fn low_input_slow(
    superblock: &SuperBlock,
    input: ValueId,
    ty: Type,
    bits: u8,
) -> Result<ValueId, CompileError> {
    let input_bits = ty
        .bit_width()
        .and_then(|width| u8::try_from(width).ok())
        .ok_or(CompileError::UnsupportedType(ty))?;
    let slice = BitSlice {
        value: input,
        lsb: 0,
        bits: input_bits,
    }
    .resolve_views(superblock, true)?;
    Ok(if slice.lsb() == 0 && slice.bits() == bits {
        slice.value()
    } else {
        input
    })
}

#[inline]
pub(super) fn narrow_nzcv_input(
    superblock: &SuperBlock,
    input: ValueId,
    bits: u8,
) -> Result<ValueId, CompileError> {
    let Some(record) = superblock.value(input) else {
        return Err(CompileError::InvalidValue(input));
    };
    if !record.needs_low_input_resolution() {
        let ty = record.ty();
        if !ty.is_integer() && !ty.is_address() {
            return Err(CompileError::UnsupportedType(ty));
        }
        return Ok(input);
    }
    narrow_nzcv_input_slow(superblock, input, *record, bits)
}

#[cold]
#[inline(never)]
fn narrow_nzcv_input_slow(
    superblock: &SuperBlock,
    input: ValueId,
    record: aarch64_ir::Value,
    bits: u8,
) -> Result<ValueId, CompileError> {
    let ValueDef::Instruction { inst, result: 0 } = record.definition() else {
        return low_input_slow(superblock, input, record.ty(), bits);
    };
    if superblock
        .instruction(inst)
        .is_none_or(|instruction| instruction.opcode() != Opcode::ZeroExtend)
    {
        return low_input_slow(superblock, input, record.ty(), bits);
    }
    let Some(source) = superblock
        .operands(inst)
        .and_then(|operands| operands.first())
        .copied()
    else {
        return Err(CompileError::InvalidInstruction(inst));
    };
    if record.ty() != Type::I32
        || superblock
            .value(source)
            .and_then(|value| value.ty().bit_width())
            != Some(bits.into())
    {
        return low_input_slow(superblock, input, record.ty(), bits);
    }
    Ok(source)
}

fn value_bits(superblock: &SuperBlock, value: ValueId) -> Result<u8, CompileError> {
    let ty = superblock
        .value(value)
        .map(|record| record.ty())
        .ok_or(CompileError::InvalidValue(value))?;
    if !ty.is_integer() && !ty.is_address() {
        return Err(CompileError::UnsupportedType(ty));
    }
    ty.bit_width()
        .and_then(|bits| u8::try_from(bits).ok())
        .ok_or(CompileError::UnsupportedType(ty))
}

fn vector_broadcast_source(
    superblock: &SuperBlock,
    value: ValueId,
    size: FpSize,
) -> Option<(ValueId, u8)> {
    let expected = match size {
        FpSize::F32 => ElementSize::I32,
        FpSize::F64 => ElementSize::I64,
    };
    let resolved = superblock.resolve_alias(value).unwrap_or(value);
    let (inst, 0) = superblock.defining_instruction(resolved)? else {
        return None;
    };
    let instruction = superblock.instruction(inst)?;
    match instruction.opcode() {
        Opcode::VectorShuffle => {
            let mask = VectorShuffleMask::decode(instruction.aux())?;
            if mask.element() != expected {
                return None;
            }
            let lane = mask.lane(0)?;
            if !(1..mask.lane_count()).all(|index| mask.lane(index) == Some(lane)) {
                return None;
            }
            let [source] = superblock.operands(inst)? else {
                return None;
            };
            Some((*source, lane))
        }
        Opcode::VectorBroadcastLane => {
            let element = ElementSize::decode(instruction.aux())?;
            if element != expected {
                return None;
            }
            let [source] = superblock.operands(inst)? else {
                return None;
            };
            Some((*source, 0))
        }
        Opcode::VectorShuffle2 => {
            let mask = VectorShuffle2Mask::decode(instruction.aux())?;
            if mask.element() != expected {
                return None;
            }
            let [lhs, rhs] = superblock.operands(inst)? else {
                return None;
            };
            let count = mask.lane_count();
            let first = mask.lane(0)?;
            let same_input = superblock.resolve_alias(*lhs) == superblock.resolve_alias(*rhs);
            let (source, lane) = if first < count {
                (*lhs, first)
            } else {
                (*rhs, first - count)
            };
            let matches_all = (1..count).all(|index| {
                let Some(sel) = mask.lane(index) else {
                    return false;
                };
                if same_input {
                    (if sel < count { sel } else { sel - count }) == lane
                } else {
                    sel == first
                }
            });
            matches_all.then_some((source, lane))
        }
        _ => None,
    }
}

pub(super) fn select_fp_broadcast_pair(
    superblock: &SuperBlock,
    lhs: ValueId,
    rhs: ValueId,
    size: FpSize,
) -> (ValueId, ValueId, Option<(bool, u8)>) {
    if let Some((source, lane)) = vector_broadcast_source(superblock, rhs, size) {
        return (lhs, source, Some((false, lane)));
    }
    if let Some((source, lane)) = vector_broadcast_source(superblock, lhs, size) {
        return (source, rhs, Some((true, lane)));
    }
    (lhs, rhs, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aarch64_ir::{
        ExitReason, ExitTarget, GuestMode, GuestSource, StateSlot, SuperBlockBuilder,
    };

    #[test]
    fn shifted_zero_test_folds_extract_and_extract_bits() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("builder must initialize: {error:?}"));
        let entry = builder.entry();
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must fit: {error:?}"));
        let (raw, byte1, mask6, bits_trunc, mask3) = {
            let mut block = builder
                .block(entry)
                .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
            let raw = block
                .read_state(source, Type::I64, StateSlot::Gpr(0))
                .unwrap_or_else(|error| panic!("read_state must build: {error:?}"));
            let byte1 = block
                .extract(source, raw, Type::I8, 1)
                .unwrap_or_else(|error| panic!("extract must build: {error:?}"));
            let mask6 = block
                .immediate(source, Type::I8, 6)
                .unwrap_or_else(|error| panic!("mask6 must build: {error:?}"));
            let range = BitRange::new(40, 8).unwrap_or_else(|| panic!("bit range must encode"));
            let bits = block
                .extract_bits(source, raw, Type::I64, range)
                .unwrap_or_else(|error| panic!("extract_bits must build: {error:?}"));
            let bits_trunc = block
                .truncate(source, bits, Type::I8)
                .unwrap_or_else(|error| panic!("truncate must build: {error:?}"));
            let mask3 = block
                .immediate(source, Type::I8, 3)
                .unwrap_or_else(|error| panic!("mask3 must build: {error:?}"));
            block
                .exit(Some(source), ExitReason::Return, ExitTarget::None)
                .unwrap_or_else(|error| panic!("exit must close: {error:?}"));
            (raw, byte1, mask6, bits_trunc, mask3)
        };
        let superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("superblock must verify: {error:?}"));

        assert_eq!(
            shifted_zero_test(&superblock, byte1, mask6, 8)
                .unwrap_or_else(|error| panic!("shifted_zero_test must succeed: {error:?}")),
            Some((raw, false, 0x600))
        );
        assert_eq!(
            shifted_zero_test(&superblock, byte1, byte1, 8)
                .unwrap_or_else(|error| panic!("shifted_zero_test must succeed: {error:?}")),
            Some((raw, false, 0xff00))
        );
        assert_eq!(
            shifted_zero_test(&superblock, bits_trunc, mask3, 8)
                .unwrap_or_else(|error| panic!("shifted_zero_test must succeed: {error:?}")),
            Some((raw, true, 0x3_0000_0000_00))
        );
    }

    #[test]
    fn constant_slice_folds_extracted_and_truncated_immediates() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("builder must initialize: {error:?}"));
        let entry = builder.entry();
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must fit: {error:?}"));
        let (live, zero_byte, nonzero_byte, zero_trunc, zero_imm) = {
            let mut block = builder
                .block(entry)
                .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
            let live = block
                .read_state(source, Type::I64, StateSlot::Gpr(0))
                .unwrap_or_else(|error| panic!("read_state must build: {error:?}"));
            let imm = block
                .immediate(source, Type::I64, 0x00ab_00cd_u64)
                .unwrap_or_else(|error| panic!("imm must build: {error:?}"));
            let zero_byte = block
                .extract(source, imm, Type::I8, 1)
                .unwrap_or_else(|error| panic!("zero_byte must build: {error:?}"));
            let nonzero_byte = block
                .extract(source, imm, Type::I8, 2)
                .unwrap_or_else(|error| panic!("nonzero_byte must build: {error:?}"));
            let high_zero = block
                .immediate(source, Type::I64, 0x0000_0001_0000_0000_u64)
                .unwrap_or_else(|error| panic!("high_zero must build: {error:?}"));
            let zero_trunc = block
                .truncate(source, high_zero, Type::I32)
                .unwrap_or_else(|error| panic!("zero_trunc must build: {error:?}"));
            let zero_imm = block
                .immediate(source, Type::I8, 0)
                .unwrap_or_else(|error| panic!("zero_imm must build: {error:?}"));
            block
                .exit(Some(source), ExitReason::Return, ExitTarget::None)
                .unwrap_or_else(|error| panic!("exit must close: {error:?}"));
            (live, zero_byte, nonzero_byte, zero_trunc, zero_imm)
        };
        let superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("superblock must verify: {error:?}"));

        assert_eq!(constant_slice_value(&superblock, zero_byte), Some(0));
        assert_eq!(constant_slice_value(&superblock, nonzero_byte), Some(0xab));
        assert_eq!(constant_slice_value(&superblock, zero_trunc), Some(0));
        assert_eq!(
            constant_compare(&superblock, nonzero_byte, zero_imm, NzcvCondition::NotEqual),
            Some(true)
        );
        assert_eq!(
            constant_compare(&superblock, zero_byte, zero_imm, NzcvCondition::Equal),
            Some(true)
        );
        assert_eq!(
            zero_test(&superblock, nonzero_byte, zero_imm, NzcvCondition::Equal)
                .unwrap_or_else(|error| panic!("zero_test must succeed: {error:?}")),
            None
        );
        assert!(
            zero_test(&superblock, live, zero_trunc, NzcvCondition::Equal)
                .unwrap_or_else(|error| panic!("zero_test must succeed: {error:?}"))
                .is_some()
        );
    }
}
