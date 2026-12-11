use crate::op::AuxValue;
use crate::{ArenaId, InstId, Opcode, Shift, ShiftType, SuperBlock, Type, ValueId};

pub(super) fn combine(superblock: &mut SuperBlock) {
    let has_alias = superblock.has_alias();
    let block_count = superblock.blocks.len();
    for block_index in 0..block_count {
        let block = &superblock.blocks.as_slice()[block_index];
        let start = block.first_inst as usize;
        let end = start + block.inst_count as usize;
        if end > superblock.instructions.len() {
            continue;
        }
        let range = start..end;
        let mut shift_bloom = 0_u64;
        for index in start..end {
            let instruction = superblock.instructions.as_slice()[index];
            match instruction.opcode() {
                Opcode::ShiftLeft
                | Opcode::ShiftRight
                | Opcode::ShiftRightSigned
                | Opcode::RotateLeft
                | Opcode::RotateRight => {
                    record_candidate(superblock, index, instruction, has_alias, &mut shift_bloom);
                }
                Opcode::Add | Opcode::Sub | Opcode::And | Opcode::Or | Opcode::Xor
                    if shift_bloom != 0 =>
                {
                    combine_at(superblock, index, instruction, &range, shift_bloom);
                }
                _ => {}
            }
        }
    }
}

#[inline]
pub(super) fn record_candidate(
    superblock: &SuperBlock,
    index: usize,
    instruction: crate::Instruction,
    has_alias: bool,
    shift_bloom: &mut u64,
) {
    if instruction.result_count() != 1 {
        return;
    }
    let result_index = instruction.result_start() as usize;
    let Some(record) = superblock.values.as_slice().get(result_index) else {
        return;
    };
    if !matches!(record.ty(), Type::I32 | Type::I64) || record.use_count() == 0 {
        return;
    }
    let Some([_, count]) = superblock.instruction_operands(&instruction) else {
        return;
    };
    if superblock.immediate_value(*count).is_none() {
        return;
    }
    let _ = index;
    if has_alias {
        *shift_bloom = u64::MAX;
    } else {
        *shift_bloom |= 1_u64 << (result_index & 63);
    }
}

#[inline]
pub(super) fn combine_at(
    superblock: &mut SuperBlock,
    index: usize,
    instruction: crate::Instruction,
    range: &core::ops::Range<usize>,
    shift_bloom: u64,
) {
    if instruction.result_count() != 1 {
        return;
    }
    let Some([lhs, rhs]) = superblock.instruction_operands(&instruction) else {
        return;
    };
    let (lhs, rhs) = (*lhs, *rhs);
    let hit = ((shift_bloom >> (lhs.index() & 63)) | (shift_bloom >> (rhs.index() & 63))) & 1;
    if hit == 0 {
        return;
    }
    combine_at_slow(superblock, index, instruction, range, lhs, rhs);
}

#[inline(never)]
fn combine_at_slow(
    superblock: &mut SuperBlock,
    index: usize,
    instruction: crate::Instruction,
    range: &core::ops::Range<usize>,
    lhs: ValueId,
    rhs: ValueId,
) {
    let (fused_opcode, commutative, allow_ror) = match instruction.opcode() {
        Opcode::Add => (Opcode::AddShift, true, false),
        Opcode::Sub => (Opcode::SubShift, false, false),
        Opcode::And => (Opcode::AndShift, true, true),
        Opcode::Or => (Opcode::OrShift, true, true),
        Opcode::Xor => (Opcode::XorShift, true, true),
        _ => return,
    };
    let Some(inst) = InstId::from_index(index) else {
        return;
    };
    let Some(result) = superblock.result_id(inst, 0) else {
        return;
    };
    let Some(ty) = superblock.value(result).map(|value| value.ty()) else {
        return;
    };
    let bits = match ty {
        Type::I32 => 32_u8,
        Type::I64 => 64_u8,
        _ => return,
    };
    let candidate = match_pair(superblock, range, index, lhs, rhs, ty, bits, allow_ror)
        .map(|(input, shift)| (lhs, input, shift))
        .or_else(|| {
            commutative
                .then(|| {
                    match_pair(superblock, range, index, rhs, lhs, ty, bits, allow_ror)
                        .map(|(input, shift)| (rhs, input, shift))
                })
                .flatten()
        });
    let Some((base, shift_input, shift)) = candidate else {
        return;
    };
    if base != lhs && !superblock.replace_operand(inst, 0, base) {
        return;
    }
    if !superblock.replace_operand(inst, 1, shift_input) {
        if base != lhs {
            let _ = superblock.replace_operand(inst, 0, lhs);
        }
        return;
    }
    superblock.instructions[inst].replace_opcode(fused_opcode, shift.encode());
}

#[allow(clippy::too_many_arguments)]
fn match_pair(
    superblock: &SuperBlock,
    range: &core::ops::Range<usize>,
    index: usize,
    base: ValueId,
    shifted: ValueId,
    ty: Type,
    bits: u8,
    allow_ror: bool,
) -> Option<(ValueId, Shift)> {
    if superblock.immediate_value(base).is_some() {
        return None;
    }
    let resolved = resolve_same_type_alias(superblock, shifted, ty)?;
    if superblock.use_count(resolved) != Some(1) {
        return None;
    }
    let (shift_inst, 0) = superblock.defining_instruction(resolved)? else {
        return None;
    };
    if !range.contains(&shift_inst.index()) || shift_inst.index() >= index {
        return None;
    }
    let shift_instruction = superblock.instruction(shift_inst)?;
    if shift_instruction.result_count() != 1 {
        return None;
    }
    let [shift_input, shift_count] = superblock.operands(shift_inst)? else {
        return None;
    };
    let shift_input = *shift_input;
    if superblock.value(shift_input)?.ty() != ty {
        return None;
    }
    let raw_count = superblock.immediate_value(*shift_count)?;
    let shift = match shift_instruction.opcode() {
        Opcode::ShiftLeft if raw_count >= 1 && raw_count < u64::from(bits) => {
            Shift::new(ShiftType::Lsl, raw_count as u8)?
        }
        Opcode::ShiftRight if raw_count >= 1 && raw_count < u64::from(bits) => {
            Shift::new(ShiftType::Lsr, raw_count as u8)?
        }
        Opcode::ShiftRightSigned if raw_count >= 1 && raw_count < u64::from(bits) => {
            Shift::new(ShiftType::Asr, raw_count as u8)?
        }
        Opcode::RotateRight if allow_ror => {
            let count = (raw_count as u8) & (bits - 1);
            if count == 0 {
                return None;
            }
            Shift::new(ShiftType::Ror, count)?
        }
        Opcode::RotateLeft if allow_ror => {
            let count = (raw_count as u8) & (bits - 1);
            if count == 0 {
                return None;
            }
            Shift::new(ShiftType::Ror, bits - count)?
        }
        _ => return None,
    };
    Some((shift_input, shift))
}

fn resolve_same_type_alias(
    superblock: &SuperBlock,
    mut value: ValueId,
    ty: Type,
) -> Option<ValueId> {
    loop {
        let record = superblock.value(value)?;
        if record.ty() != ty {
            return None;
        }
        match record.definition() {
            crate::ValueDef::Alias { value: next } => value = next,
            crate::ValueDef::Instruction { .. } => return Some(value),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::op::AuxValue;
    use crate::{
        ExitReason, ExitTarget, GuestMode, GuestSource, Opcode, Shift, ShiftType, StateSlot,
        SuperBlockBuilder, Type, optimize, verify,
    };

    #[test]
    fn fuses_single_use_shift_into_alu_and_respects_constraints() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let a = block.read_state(source, Type::I64, StateSlot::Gpr(0)).unwrap();
        let b = block.read_state(source, Type::I64, StateSlot::Gpr(1)).unwrap();
        let c13 = block.immediate(source, Type::I64, 13).unwrap();
        let c29 = block.immediate(source, Type::I64, 29).unwrap();
        let c5 = block.immediate(source, Type::I64, 5).unwrap();
        let c7 = block.immediate(source, Type::I64, 7).unwrap();

        let s1 = block.shift_left(source, a, c13, Type::I64).unwrap();
        let r1 = block.add(source, s1, b, Type::I64).unwrap();

        let s2 = block.shift_right(source, r1, c29, Type::I64).unwrap();
        let r2 = block.xor(source, r1, s2, Type::I64).unwrap();

        let s3 = block.shift_right_signed(source, b, c5, Type::I64).unwrap();
        let r3 = block.sub(source, r2, s3, Type::I64).unwrap();

        let s4 = block.rotate_left(source, a, c7, Type::I64).unwrap();
        let r4 = block.or(source, r3, s4, Type::I64).unwrap();

        let s5 = block.shift_left(source, b, c5, Type::I64).unwrap();
        let r5 = block.sub(source, s5, r4, Type::I64).unwrap();

        let s6 = block.rotate_right(source, a, c7, Type::I64).unwrap();
        let r6 = block.add(source, r5, s6, Type::I64).unwrap();

        block
            .write_state(source, r6, StateSlot::Gpr(0))
            .unwrap();
        block
            .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(0x1020))
            .unwrap();
        let mut ir = builder.finish().unwrap();
        optimize(&mut ir, false);
        verify(&ir).unwrap();

        let opcodes: alloc::vec::Vec<(Opcode, u64)> = ir
            .instructions()
            .filter(|(_, inst)| inst.opcode() != Opcode::Nop)
            .map(|(_, inst)| (inst.opcode(), inst.aux()))
            .collect();
        assert!(opcodes.contains(&(
            Opcode::AddShift,
            Shift::new(ShiftType::Lsl, 13).unwrap().encode()
        )));
        assert!(opcodes.contains(&(
            Opcode::XorShift,
            Shift::new(ShiftType::Lsr, 29).unwrap().encode()
        )));
        assert!(opcodes.contains(&(
            Opcode::SubShift,
            Shift::new(ShiftType::Asr, 5).unwrap().encode()
        )));
        assert!(opcodes.contains(&(
            Opcode::OrShift,
            Shift::new(ShiftType::Ror, 57).unwrap().encode()
        )));
        assert!(opcodes.iter().any(|(op, _)| *op == Opcode::Sub));
        assert!(opcodes.iter().any(|(op, _)| *op == Opcode::RotateRight));
    }

    #[test]
    fn skips_shift_fusion_for_immediate_base_and_multi_use_shift() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let a64 = block.read_state(source, Type::I64, StateSlot::Gpr(0)).unwrap();
        let b64 = block.read_state(source, Type::I64, StateSlot::Gpr(1)).unwrap();
        let a = block.truncate(source, a64, Type::I32).unwrap();
        let b = block.truncate(source, b64, Type::I32).unwrap();
        let c3 = block.immediate(source, Type::I32, 3).unwrap();
        let c16 = block.immediate(source, Type::I32, 16).unwrap();

        let s_imm = block.shift_left(source, a, c3, Type::I32).unwrap();
        let r_imm = block.add(source, s_imm, c16, Type::I32).unwrap();

        let s_multi = block.shift_right(source, b, c3, Type::I32).unwrap();
        let r_m1 = block.xor(source, r_imm, s_multi, Type::I32).unwrap();
        let r_m2 = block.or(source, r_m1, s_multi, Type::I32).unwrap();
        let out = block.zero_extend(source, r_m2, Type::I64).unwrap();

        block
            .write_state(source, out, StateSlot::Gpr(0))
            .unwrap();
        block
            .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(0x1020))
            .unwrap();
        let mut ir = builder.finish().unwrap();
        optimize(&mut ir, false);
        verify(&ir).unwrap();

        assert!(!ir.instructions().any(|(_, inst)| matches!(
            inst.opcode(),
            Opcode::AddShift | Opcode::XorShift | Opcode::OrShift
        )));
    }

    #[test]
    fn fuses_state_bound_single_use_shift_unless_observed_by_state_write() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let a = block.read_state(source, Type::I64, StateSlot::Gpr(0)).unwrap();
        let b = block.read_state(source, Type::I64, StateSlot::Gpr(1)).unwrap();
        let c5 = block.immediate(source, Type::I64, 5).unwrap();
        let c9 = block.immediate(source, Type::I64, 9).unwrap();

        let s_dead_state = block.shift_right(source, a, c5, Type::I64).unwrap();
        block.mark_state_bound(s_dead_state).unwrap();
        let r1 = block.xor(source, b, s_dead_state, Type::I64).unwrap();

        let s_live_state = block.rotate_right(source, r1, c9, Type::I64).unwrap();
        block.mark_state_bound(s_live_state).unwrap();
        let r2 = block.xor(source, a, s_live_state, Type::I64).unwrap();

        block
            .write_state(source, s_live_state, StateSlot::Gpr(1))
            .unwrap();
        block
            .write_state(source, r2, StateSlot::Gpr(0))
            .unwrap();
        block
            .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(0x1020))
            .unwrap();
        let mut ir = builder.finish().unwrap();
        optimize(&mut ir, false);
        verify(&ir).unwrap();

        let opcodes: alloc::vec::Vec<(Opcode, u64)> = ir
            .instructions()
            .filter(|(_, inst)| inst.opcode() != Opcode::Nop)
            .map(|(_, inst)| (inst.opcode(), inst.aux()))
            .collect();
        assert!(opcodes.contains(&(
            Opcode::XorShift,
            Shift::new(ShiftType::Lsr, 5).unwrap().encode()
        )));
        assert_eq!(ir.use_count(s_dead_state), Some(0));
        assert_eq!(ir.use_count(s_live_state), Some(2));
        assert!(opcodes.iter().any(|(op, _)| *op == Opcode::RotateRight));
        assert!(opcodes.iter().any(|(op, _)| *op == Opcode::Xor));
    }
}
