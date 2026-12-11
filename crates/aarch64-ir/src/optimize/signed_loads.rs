use crate::{
    ArenaId, InstId, MemoryOffset, MemoryOperand, MemoryOrder, Opcode, Shift, ShiftType,
    SuperBlock, Type, ValueDef, ValueId,
};

const SIGNED_OFFSET_WINDOW: usize = 24;

pub(super) fn combine(superblock: &mut SuperBlock) {
    let mut has_signed32_extend = false;
    let count = superblock.instruction_count();
    for index in 0..count {
        let instruction = superblock.instructions.as_slice()[index];
        match instruction.opcode() {
            Opcode::SignExtend => {
                handle_sign_extend(superblock, index, &mut has_signed32_extend);
            }
            Opcode::LoadMem | Opcode::LoadSignedMem | Opcode::StoreMem if has_signed32_extend => {
                fold_signed_register_offset(superblock, index, instruction);
            }
            Opcode::Add | Opcode::Sub | Opcode::AddShift | Opcode::SubShift
                if has_signed32_extend =>
            {
                fold_signed_add_sub(superblock, index);
            }
            _ => {}
        }
    }
}

#[inline]
pub(super) fn handle_sign_extend(
    superblock: &mut SuperBlock,
    index: usize,
    has_signed32_extend: &mut bool,
) {
    if !combine_signed_load(superblock, index) && is_signed32_extend(superblock, index) {
        *has_signed32_extend = true;
    }
}

fn combine_signed_load(superblock: &mut SuperBlock, index: usize) -> bool {
    let Some(inst) = InstId::from_index(index) else {
        return false;
    };
    let Some(&input) = superblock.operands(inst).and_then(|values| values.first()) else {
        return false;
    };
    let Some(value) = superblock.value(input).copied() else {
        return false;
    };
    if value.use_count() != 1 {
        return false;
    }
    let ValueDef::Instruction {
        inst: load,
        result: 0,
    } = value.definition()
    else {
        return false;
    };
    let instruction = superblock.instructions[load];
    if instruction.opcode() != Opcode::LoadMem {
        return false;
    }
    let Some(access) = MemoryOperand::decode(instruction.aux())
        .and_then(|operand| superblock.memory_access(operand.access()))
    else {
        return false;
    };
    if !matches!(access.order(), MemoryOrder::Relaxed | MemoryOrder::AcqRel) {
        return false;
    }
    let Some(result) = superblock.result_id(inst, 0) else {
        return false;
    };
    let Some(ty @ (Type::I32 | Type::I64)) = superblock.value(result).map(|value| value.ty())
    else {
        return false;
    };
    if !matches!(
        (access.size(), ty),
        (crate::AccessSize::Byte | crate::AccessSize::Word, Type::I32 | Type::I64)
            | (crate::AccessSize::Dword, Type::I64)
    ) {
        return false;
    }
    superblock.values[input].set_type(ty);
    superblock.instructions[load].replace_opcode(Opcode::LoadSignedMem, instruction.aux());
    superblock.remove_instruction(inst);
    for _ in 0..superblock.values[result].use_count() {
        superblock.retain_value(input);
    }
    superblock.values[result].set_alias(input);
    superblock.hints |= crate::superblock::hints::ALIAS;
    superblock.instructions[inst].discard_results(Opcode::Nop, 0);
    true
}

fn is_signed32_extend(superblock: &SuperBlock, index: usize) -> bool {
    let Some(inst) = InstId::from_index(index) else {
        return false;
    };
    let Some(result) = superblock.result_id(inst, 0) else {
        return false;
    };
    if superblock.value(result).map(|value| value.ty()) != Some(Type::I64) {
        return false;
    }
    superblock
        .operands(inst)
        .and_then(|operands| operands.first())
        .and_then(|&src| superblock.value(src))
        .is_some_and(|value| value.ty() == Type::I32)
}

pub(super) fn fold_signed_register_offset(
    superblock: &mut SuperBlock,
    index: usize,
    instruction: crate::Instruction,
) {
    let opcode = instruction.opcode();
    let (base_pos, index_pos) = match opcode {
        Opcode::LoadMem | Opcode::LoadSignedMem => (0, 1),
        Opcode::StoreMem => (1, 2),
        _ => return,
    };
    let Some(operand) = MemoryOperand::decode(instruction.aux()) else {
        return;
    };
    let MemoryOffset::Register { scaled } = operand.offset() else {
        return;
    };
    let Some(access) = superblock.memory_access(operand.access()).copied() else {
        return;
    };
    if scaled && access.size().bytes() > 16 {
        return;
    }
    let Some(inst) = InstId::from_index(index) else {
        return;
    };
    let Some(operands) = superblock.operands(inst) else {
        return;
    };
    let Some(&base) = operands.get(base_pos) else {
        return;
    };
    let Some(&offset_value) = operands.get(index_pos) else {
        return;
    };
    let (swap_base, ext_inst, ext_result, src) =
        if let Some(found) = signed32_extend_source(superblock, offset_value) {
            (false, found.0, found.1, found.2)
        } else if !scaled
            && base != offset_value
            && matches!(
                superblock.value(offset_value).map(|value| value.ty()),
                Some(Type::I64 | Type::Address64)
            )
            && let Some(found) = signed32_extend_source(superblock, base)
        {
            (true, found.0, found.1, found.2)
        } else {
            return;
        };
    let Some(uses) = superblock.use_count(ext_result) else {
        return;
    };
    if uses != 1 && index.saturating_sub(ext_inst.index()) > SIGNED_OFFSET_WINDOW {
        return;
    }
    if swap_base {
        if !superblock.replace_operand(inst, base_pos, offset_value) {
            return;
        }
        if !superblock.replace_operand(inst, index_pos, src) {
            return;
        }
    } else if !superblock.replace_operand(inst, index_pos, src) {
        return;
    }
    let new_aux =
        MemoryOperand::new(operand.access(), MemoryOffset::RegisterSigned32 { scaled }).encode();
    superblock.instructions[inst].replace_opcode(opcode, new_aux);
    if superblock.use_count(ext_result) == Some(0) {
        superblock.remove_instruction(ext_inst);
    }
}

fn signed32_extend_source(
    superblock: &SuperBlock,
    value: ValueId,
) -> Option<(InstId, ValueId, ValueId)> {
    let resolved = superblock.resolve_alias(value)?;
    let record = superblock.value(resolved)?;
    if record.ty() != Type::I64 {
        return None;
    }
    let ValueDef::Instruction {
        inst: ext_inst,
        result: 0,
    } = record.definition()
    else {
        return None;
    };
    if superblock.instruction(ext_inst)?.opcode() != Opcode::SignExtend {
        return None;
    }
    let &src = superblock.operands(ext_inst)?.first()?;
    if superblock.value(src)?.ty() != Type::I32 {
        return None;
    }
    Some((ext_inst, resolved, src))
}

pub(super) fn fold_signed_add_sub(superblock: &mut SuperBlock, index: usize) {
    let Some(inst) = InstId::from_index(index) else {
        return;
    };
    let Some(instruction) = superblock.instruction(inst).copied() else {
        return;
    };
    let (fused_opcode, shift, commutative) = match instruction.opcode() {
        Opcode::Add => (Opcode::AddSigned32, 0_u64, true),
        Opcode::Sub => (Opcode::SubSigned32, 0_u64, false),
        Opcode::AddShift => {
            let Some(shift) = Shift::decode(instruction.aux()) else {
                return;
            };
            if shift.ty() != ShiftType::Lsl || shift.amount() > 4 {
                return;
            }
            (Opcode::AddSigned32, u64::from(shift.amount()), false)
        }
        Opcode::SubShift => {
            let Some(shift) = Shift::decode(instruction.aux()) else {
                return;
            };
            if shift.ty() != ShiftType::Lsl || shift.amount() > 4 {
                return;
            }
            (Opcode::SubSigned32, u64::from(shift.amount()), false)
        }
        _ => return,
    };
    let Some(result) = superblock.result_id(inst, 0) else {
        return;
    };
    if superblock.value(result).map(|value| value.ty()) != Some(Type::I64) {
        return;
    }
    let Some([lhs, rhs]) = superblock.operands(inst) else {
        return;
    };
    let (lhs, rhs) = (*lhs, *rhs);
    let (swap, base, ext_inst, ext_result, src) =
        if let Some((ext_inst, ext_result, src)) = signed32_extend_source(superblock, rhs) {
            (false, lhs, ext_inst, ext_result, src)
        } else if commutative
            && let Some((ext_inst, ext_result, src)) = signed32_extend_source(superblock, lhs)
        {
            (true, rhs, ext_inst, ext_result, src)
        } else {
            return;
        };
    if let Some(imm) = superblock.immediate_value(base) {
        if imm == 0 {
            return;
        }
        if shift == 0 {
            let mag = (imm as i64).unsigned_abs();
            if mag <= 0xfff || ((mag & 0xfff) == 0 && (mag >> 12) <= 0xfff) {
                return;
            }
        }
    }
    if superblock.use_count(ext_result) != Some(1) {
        return;
    }
    if swap {
        if !superblock.replace_operand(inst, 0, base) {
            return;
        }
        if !superblock.replace_operand(inst, 1, src) {
            let _ = superblock.replace_operand(inst, 0, lhs);
            return;
        }
    } else if !superblock.replace_operand(inst, 1, src) {
        return;
    }
    superblock.instructions[inst].replace_opcode(fused_opcode, shift);
    if superblock.use_count(ext_result) == Some(0) {
        superblock.remove_instruction(ext_inst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AccessSize, Alignment, ExitReason, ExitTarget, FaultMode, FlagRecovery, GuestMode,
        GuestSource, MemoryAccess, MemoryOffset, RecoveryFlags, RestartMode, StateSlot,
        SuperBlockBuilder,
    };

    #[test]
    fn combines_only_unobserved_relaxed_load_results() {
        for (size, input_ty, result_ty) in [
            (AccessSize::Byte, Type::I8, Type::I32),
            (AccessSize::Byte, Type::I8, Type::I64),
            (AccessSize::Word, Type::I16, Type::I32),
            (AccessSize::Word, Type::I16, Type::I64),
            (AccessSize::Dword, Type::I32, Type::I64),
        ] {
            for order in [
                MemoryOrder::Relaxed,
                MemoryOrder::AcqRel,
                MemoryOrder::Barriered,
            ] {
                for extra_use in [false, true] {
                    let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
                    let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
                    let mut block = builder.block(builder.entry()).unwrap();
                    let base = block
                        .read_state(source, Type::I64, StateSlot::Gpr(0))
                        .unwrap();
                    let memory = block
                        .add_memory(
                            MemoryAccess::temporal(
                                size,
                                Alignment::Unknown,
                                order,
                                FaultMode::Infallible,
                                RestartMode::None,
                            )
                            .unwrap(),
                        )
                        .unwrap();
                    block
                        .set_statepoint(
                            source,
                            FlagRecovery::new(
                                RecoveryFlags::Native {
                                    carry_inverted: false,
                                },
                                false,
                            ),
                            [],
                        )
                        .unwrap();
                    let input = block
                        .load_mem(
                            source,
                            base,
                            base,
                            input_ty,
                            MemoryOperand::new(memory, MemoryOffset::Base),
                        )
                        .unwrap();
                    let extended = block.sign_extend(source, input, result_ty).unwrap();
                    let view = block.register_view(extended, Type::I64).unwrap();
                    block.write_state(source, view, StateSlot::Gpr(1)).unwrap();
                    if extra_use {
                        block.add(source, input, input, input_ty).unwrap();
                    }
                    block
                        .exit(Some(source), ExitReason::Return, ExitTarget::None)
                        .unwrap();
                    let mut ir = builder.finish().unwrap();
                    let (load, _) = ir.defining_instruction(input).unwrap();
                    let (extend, _) = ir.defining_instruction(extended).unwrap();
                    let recovery = ir.recovery_flags(load);
                    combine(&mut ir);
                    crate::verify(&ir).unwrap();
                    let combined =
                        matches!(order, MemoryOrder::Relaxed | MemoryOrder::AcqRel) && !extra_use;
                    assert_eq!(
                        ir.instruction(load).unwrap().opcode(),
                        if combined {
                            Opcode::LoadSignedMem
                        } else {
                            Opcode::LoadMem
                        }
                    );
                    assert_eq!(
                        ir.instruction(extend).unwrap().opcode(),
                        if combined {
                            Opcode::Nop
                        } else {
                            Opcode::SignExtend
                        }
                    );
                    assert_eq!(ir.recovery_flags(load), recovery);
                    assert_eq!(ir.instruction(load).unwrap().source(), Some(source));
                    if combined {
                        assert_eq!(ir.resolve_alias(extended), Some(input));
                        assert_eq!(ir.resolve_alias(view), Some(input));
                        assert_eq!(ir.use_count(input), ir.use_count(extended));
                    }
                }
            }
        }
    }

    #[test]
    fn folds_signed_32_bit_register_offsets_for_loads_and_stores() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x2000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let base = block
            .read_state(source, Type::I64, StateSlot::Gpr(0))
            .unwrap();
        let idx64 = block
            .read_state(source, Type::I64, StateSlot::Gpr(1))
            .unwrap();
        let idx32 = block.register_view(idx64, Type::I32).unwrap();
        let ext = block.sign_extend(source, idx32, Type::I64).unwrap();
        let idx16 = block.register_view(idx64, Type::I16).unwrap();
        let ext16 = block.sign_extend(source, idx16, Type::I64).unwrap();
        let memory = block
            .add_memory(
                MemoryAccess::temporal(
                    AccessSize::Dword,
                    Alignment::Unknown,
                    MemoryOrder::Relaxed,
                    FaultMode::Infallible,
                    RestartMode::None,
                )
                .unwrap(),
            )
            .unwrap();
        block
            .set_statepoint(
                source,
                FlagRecovery::new(
                    RecoveryFlags::Native {
                        carry_inverted: false,
                    },
                    false,
                ),
                [],
            )
            .unwrap();
        let loaded = block
            .load_mem(
                source,
                base,
                ext,
                Type::I32,
                MemoryOperand::new(memory, MemoryOffset::Register { scaled: true }),
            )
            .unwrap();
        let loaded16 = block
            .load_mem(
                source,
                base,
                ext16,
                Type::I32,
                MemoryOperand::new(memory, MemoryOffset::Register { scaled: true }),
            )
            .unwrap();
        let sum = block.add(source, loaded, loaded16, Type::I32).unwrap();
        block
            .store_mem(
                source,
                sum,
                base,
                ext,
                MemoryOperand::new(memory, MemoryOffset::Register { scaled: true }),
            )
            .unwrap();
        block
            .exit(Some(source), ExitReason::Return, ExitTarget::None)
            .unwrap();
        let mut ir = builder.finish().unwrap();
        let (ext_inst, _) = ir.defining_instruction(ext).unwrap();
        let (load_inst, _) = ir.defining_instruction(loaded).unwrap();
        let (load16_inst, _) = ir.defining_instruction(loaded16).unwrap();
        combine(&mut ir);
        assert_eq!(
            MemoryOperand::decode(ir.instruction(load_inst).unwrap().aux())
                .unwrap()
                .offset(),
            MemoryOffset::RegisterSigned32 { scaled: true }
        );
        assert_eq!(ir.operands(load_inst).unwrap(), &[base, idx32]);
        assert_eq!(
            MemoryOperand::decode(ir.instruction(load16_inst).unwrap().aux())
                .unwrap()
                .offset(),
            MemoryOffset::Register { scaled: true }
        );
        assert_eq!(ir.instruction(ext_inst).unwrap().opcode(), Opcode::Nop);
    }

    #[test]
    fn folds_single_use_sign_extend_into_add_and_add_shift() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let base = block
            .read_state(source, Type::I64, StateSlot::Gpr(0))
            .unwrap();
        let idx64 = block
            .read_state(source, Type::I64, StateSlot::Gpr(1))
            .unwrap();
        let idx = block.truncate(source, idx64, Type::I32).unwrap();
        let ext = block.sign_extend(source, idx, Type::I64).unwrap();
        let shift = Shift::new(ShiftType::Lsl, 2).unwrap();
        let addr = block
            .add_shift(source, base, ext, Type::I64, shift)
            .unwrap();
        block.write_state(source, addr, StateSlot::Gpr(2)).unwrap();
        block
            .exit(Some(source), ExitReason::Return, ExitTarget::None)
            .unwrap();
        let mut ir = builder.finish().unwrap();
        let (ext_inst, _) = ir.defining_instruction(ext).unwrap();
        let (addr_inst, _) = ir.defining_instruction(addr).unwrap();
        crate::optimize(&mut ir, false);
        assert_eq!(ir.instruction(ext_inst).unwrap().opcode(), Opcode::Nop);
        assert_eq!(
            ir.instruction(addr_inst).unwrap().opcode(),
            Opcode::AddSigned32
        );
        assert_eq!(ir.instruction(addr_inst).unwrap().aux(), 2);
        assert_eq!(ir.operands(addr_inst).unwrap(), &[base, idx]);
    }
}
