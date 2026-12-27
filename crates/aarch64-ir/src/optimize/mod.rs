mod alignment_checks;
mod constant_offsets;
mod dead_flags;
mod dead_state;
mod extract_bits;
mod guest_addresses;
mod memory_forward;
mod sha1;
mod shift_alu;
mod signed_loads;
mod vector_zero;
mod x87_stack;

use crate::SuperBlock;

use crate::pool::BufferPool;
use crate::superblock::hints;
pub use guest_addresses::{redirect_kuser_shared_data, reuse_guest_addresses};
/// Canonicalizes and removes dead operations in place.
pub fn optimize(superblock: &mut SuperBlock, precise_fault_flags: bool) {
    optimize_pooled(superblock, &BufferPool::default(), precise_fault_flags)
}

const PASS_SHIFT: u8 = 1 << 0;
const PASS_ADD_SUB: u8 = 1 << 1;
const PASS_AND: u8 = 1 << 2;
const PASS_OR_XOR: u8 = 1 << 3;
const PASS_SIGN_EXTEND: u8 = 1 << 4;
const PASS_MEM_OFFSET: u8 = 1 << 5;
const PASS_SHIFTED_ADD_SUB: u8 = 1 << 6;
const PASS_MUL: u8 = 1 << 7;

const PASS_TABLE: [u8; crate::Opcode::COUNT] = {
    let mut table = [0_u8; crate::Opcode::COUNT];
    let mut index = 0;
    while index < crate::Opcode::COUNT {
        let opcode = crate::Opcode::ALL[index];
        table[opcode as usize] = match opcode {
            crate::Opcode::ShiftLeft
            | crate::Opcode::ShiftRight
            | crate::Opcode::ShiftRightSigned
            | crate::Opcode::RotateLeft
            | crate::Opcode::RotateRight => PASS_SHIFT,
            crate::Opcode::Add | crate::Opcode::Sub => PASS_ADD_SUB,
            crate::Opcode::AddShift | crate::Opcode::SubShift => PASS_SHIFTED_ADD_SUB,
            crate::Opcode::And => PASS_AND,
            crate::Opcode::Or | crate::Opcode::Xor => PASS_OR_XOR,
            crate::Opcode::SignExtend => PASS_SIGN_EXTEND,
            crate::Opcode::LoadMem | crate::Opcode::LoadSignedMem | crate::Opcode::StoreMem => {
                PASS_MEM_OFFSET
            }
            crate::Opcode::Mul => PASS_MUL,
            _ => 0,
        };
        index += 1;
    }
    table
};

pub fn optimize_pooled(superblock: &mut SuperBlock, pool: &BufferPool, precise_fault_flags: bool) {
    optimize_pooled_with_apflg(superblock, pool, precise_fault_flags, false);
}

pub fn optimize_pooled_with_apflg(
    superblock: &mut SuperBlock,
    pool: &BufferPool,
    precise_fault_flags: bool,
    hardware_apflg: bool,
) {
    debug_assert!(crate::verify(superblock).is_ok());
    let forward = has_only_forward_edges(superblock);
    if superblock.has_hint(hints::ALIGNMENT_CHECK) {
        alignment_checks::eliminate(superblock, pool);
    }
    if superblock.has_hint(hints::X87) {
        x87_stack::forward(superblock);
    }
    if superblock.has_hint(hints::YMM_HIGH) {
        vector_zero::forward(superblock, pool);
    }
    if superblock.has_hint(hints::REVERSE_DWORDS) {
        sha1::combine(superblock);
    }
    dead_flags::eliminate_with_apflg(
        superblock,
        pool,
        forward,
        precise_fault_flags,
        hardware_apflg,
    );
    if superblock.has_hint(hints::BRANCH_EXIT) {
        dead_state::eliminate(superblock, pool, forward);
    }
    let has_shift = superblock.has_hint(hints::SHIFT);
    let has_extract = has_shift && superblock.has_hint(hints::AND);
    let has_add_sub = superblock.has_hint(hints::ADD_SUB);
    let has_sign_extend = superblock.has_hint(hints::SIGN_EXTEND);
    if has_shift || has_add_sub || has_sign_extend {
        if blocks_in_instruction_order(superblock) {
            combine_block_passes(
                superblock,
                has_extract,
                has_shift,
                has_add_sub,
                has_sign_extend,
            );
        } else {
            if has_extract {
                extract_bits::combine(superblock);
            }
            if has_shift {
                shift_alu::combine(superblock);
            }
            if has_add_sub {
                constant_offsets::combine(superblock);
            }
            if has_sign_extend {
                signed_loads::combine(superblock);
            }
        }
    }
    memory_forward::forward(superblock);
}

fn blocks_in_instruction_order(superblock: &SuperBlock) -> bool {
    let mut prev = 0_u32;
    for block in superblock.blocks.as_slice() {
        if block.first_inst < prev {
            return false;
        }
        prev = block.first_inst;
    }
    true
}

#[inline(never)]
fn combine_block_passes(
    superblock: &mut SuperBlock,
    has_extract: bool,
    has_shift: bool,
    has_add_sub: bool,
    has_sign_extend: bool,
) {
    let mut base_active = 0_u8;
    if has_shift {
        base_active |= PASS_SHIFT;
    }
    if has_add_sub {
        base_active |= PASS_ADD_SUB | PASS_MUL;
    }
    if has_extract {
        base_active |= PASS_AND;
    }
    if has_sign_extend {
        base_active |= PASS_SIGN_EXTEND;
    }
    let mut has_signed32_extend = false;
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
        let mut mul_bloom = 0_u64;
        let mut active = base_active;
        let mut index = start;
        loop {
            let insts = &superblock.instructions.as_slice()[..end];
            while index < end && PASS_TABLE[insts[index].opcode() as usize] & active == 0 {
                index += 1;
            }
            if index >= end {
                break;
            }
            let instruction = insts[index];
            let opcode = instruction.opcode();
            let tag = PASS_TABLE[opcode as usize];
            match tag {
                PASS_SHIFT => {
                    shift_alu::record_candidate(
                        superblock,
                        index,
                        instruction,
                        has_alias,
                        &mut shift_bloom,
                    );
                    if shift_bloom != 0 {
                        active |= PASS_ADD_SUB | PASS_AND | PASS_OR_XOR;
                    }
                }
                PASS_MUL => {
                    record_mul_candidate(superblock, instruction, has_alias, &mut mul_bloom);
                }
                PASS_ADD_SUB => {
                    let mut combined_offset = false;
                    if has_add_sub
                        && let Some([_, rhs]) = superblock.instruction_operands(&instruction)
                        && let Some(rhs_rec) = superblock.values.get(*rhs)
                        && (rhs_rec.is_immediate() || rhs_rec.is_alias())
                        && let Some(inst) = crate::ArenaId::from_index(index)
                    {
                        constant_offsets::combine_at(superblock, inst, &range);
                        combined_offset = superblock.instructions.as_slice()[index].opcode() != opcode;
                    }
                    if !combined_offset && mul_bloom != 0 {
                        combine_mul_add_sub(superblock, index, instruction, &range, mul_bloom);
                        combined_offset = superblock.instructions.as_slice()[index].opcode() != opcode;
                    }
                    if !combined_offset && shift_bloom != 0 {
                        shift_alu::combine_at(superblock, index, instruction, &range, shift_bloom);
                    }
                    if has_signed32_extend {
                        signed_loads::fold_signed_add_sub(superblock, index);
                    }
                }
                PASS_SHIFTED_ADD_SUB => {
                    signed_loads::fold_signed_add_sub(superblock, index);
                }
                PASS_AND => {
                    let mut extracted = false;
                    if has_extract
                        && instruction.result_count() == 1
                        && let Some([lhs, rhs]) = superblock.instruction_operands(&instruction)
                        && let (Some(l), Some(r)) =
                            (superblock.values.get(*lhs), superblock.values.get(*rhs))
                        && (l.is_immediate() || l.is_alias() || r.is_immediate() || r.is_alias())
                        && let Some(inst) = crate::ArenaId::from_index(index)
                    {
                        extracted = extract_bits::combine_at(superblock, inst);
                    }
                    if !extracted && shift_bloom != 0 {
                        shift_alu::combine_at(superblock, index, instruction, &range, shift_bloom);
                    }
                }
                PASS_OR_XOR => {
                    shift_alu::combine_at(superblock, index, instruction, &range, shift_bloom);
                }
                PASS_SIGN_EXTEND => {
                    signed_loads::handle_sign_extend(superblock, index, &mut has_signed32_extend);
                    if has_signed32_extend {
                        base_active |= PASS_MEM_OFFSET | PASS_ADD_SUB | PASS_SHIFTED_ADD_SUB;
                        active |= PASS_MEM_OFFSET | PASS_ADD_SUB | PASS_SHIFTED_ADD_SUB;
                    }
                }
                PASS_MEM_OFFSET => {
                    signed_loads::fold_signed_register_offset(superblock, index, instruction);
                }
                _ => {}
            }
            index += 1;
        }
    }
}

#[inline]
fn record_mul_candidate(
    superblock: &SuperBlock,
    instruction: crate::Instruction,
    has_alias: bool,
    mul_bloom: &mut u64,
) {
    if instruction.result_count() != 1 {
        return;
    }
    let result_index = instruction.result_start() as usize;
    let Some(record) = superblock.values.as_slice().get(result_index) else {
        return;
    };
    if !matches!(record.ty(), crate::Type::I32 | crate::Type::I64) || record.use_count() != 1 {
        return;
    }
    if has_alias {
        *mul_bloom = u64::MAX;
    } else {
        *mul_bloom |= 1_u64 << (result_index & 63);
    }
}

#[inline]
fn is_cheap_mul_immediate(value: u64, is_64: bool) -> bool {
    let signed = if is_64 {
        value as i64
    } else {
        i64::from(value as i32)
    };
    if matches!(signed, -1..=1) {
        return true;
    }
    let abs = signed.unsigned_abs();
    if abs.is_power_of_two() {
        return true;
    }
    let shifted = abs >> abs.trailing_zeros();
    (shifted - 1).is_power_of_two() || (shifted + 1).is_power_of_two()
}

fn match_mul_operand(
    superblock: &SuperBlock,
    range: &core::ops::Range<usize>,
    index: usize,
    value: crate::ValueId,
    ty: crate::Type,
) -> Option<(crate::ValueId, crate::ValueId)> {
    let resolved = superblock.resolve_alias(value)?;
    let record = superblock.value(resolved)?;
    if record.ty() != ty || record.use_count() != 1 {
        return None;
    }
    let (mul_inst, 0) = superblock.defining_instruction(resolved)? else {
        return None;
    };
    if !range.contains(&mul_inst.index()) || mul_inst.index() >= index {
        return None;
    }
    let mul_instruction = superblock.instruction(mul_inst)?;
    if mul_instruction.opcode() != crate::Opcode::Mul || mul_instruction.result_count() != 1 {
        return None;
    }
    let [mul_lhs, mul_rhs] = *superblock.operands(mul_inst)? else {
        return None;
    };
    if superblock.value(mul_lhs)?.ty() != ty || superblock.value(mul_rhs)?.ty() != ty {
        return None;
    }
    let is_64 = ty == crate::Type::I64;
    let lhs_imm = superblock.immediate_value(mul_lhs);
    let rhs_imm = superblock.immediate_value(mul_rhs);
    if lhs_imm.is_some() && rhs_imm.is_some() {
        return None;
    }
    if lhs_imm.is_some_and(|v| is_cheap_mul_immediate(v, is_64))
        || rhs_imm.is_some_and(|v| is_cheap_mul_immediate(v, is_64))
    {
        return None;
    }
    Some((mul_lhs, mul_rhs))
}

#[inline]
fn combine_mul_add_sub(
    superblock: &mut SuperBlock,
    index: usize,
    instruction: crate::Instruction,
    range: &core::ops::Range<usize>,
    mul_bloom: u64,
) {
    use crate::ArenaId;
    if instruction.result_count() != 1 {
        return;
    }
    let Some([lhs, rhs]) = superblock.instruction_operands(&instruction) else {
        return;
    };
    let (lhs, rhs) = (*lhs, *rhs);
    let hit = ((mul_bloom >> (lhs.index() & 63)) | (mul_bloom >> (rhs.index() & 63))) & 1;
    if hit == 0 {
        return;
    }
    let Some(inst) = crate::InstId::from_index(index) else {
        return;
    };
    let Some(result) = superblock.result_id(inst, 0) else {
        return;
    };
    let Some(ty) = superblock.value(result).map(|value| value.ty()) else {
        return;
    };
    if !matches!(ty, crate::Type::I32 | crate::Type::I64) {
        return;
    }
    let (fused_opcode, matched) = match instruction.opcode() {
        crate::Opcode::Add => {
            let m = if superblock.immediate_value(lhs).is_none() {
                match_mul_operand(superblock, range, index, rhs, ty)
                    .map(|(x, y)| (x, y, lhs))
            } else {
                None
            }
            .or_else(|| {
                if superblock.immediate_value(rhs).is_none() {
                    match_mul_operand(superblock, range, index, lhs, ty)
                        .map(|(x, y)| (x, y, rhs))
                } else {
                    None
                }
            });
            (crate::Opcode::MulAdd, m)
        }
        crate::Opcode::Sub => {
            let m = if superblock.immediate_value(lhs).is_none() {
                match_mul_operand(superblock, range, index, rhs, ty)
                    .map(|(x, y)| (x, y, lhs))
            } else {
                None
            };
            (crate::Opcode::MulSub, m)
        }
        _ => return,
    };
    let Some((mul_lhs, mul_rhs, acc)) = matched else {
        return;
    };
    superblock.replace_with_operands(inst, fused_opcode, &[mul_lhs, mul_rhs, acc], 0);
}

fn has_only_forward_edges(superblock: &SuperBlock) -> bool {
    superblock.blocks().all(|(block, data)| {
        let mut forward = true;
        if let Some(terminator) = data.terminator() {
            forward = terminator
                .kind()
                .edges()
                .all(|edge| edge.block().index() > block.index());
        }
        forward
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExitReason, ExitTarget, GuestMode, SuperBlockBuilder};

    #[test]
    fn forward_edge_check_rejects_loops() {
        for (self_loop, back_edge) in [(false, false), (true, false), (false, true)] {
            let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
            let entry = builder.entry();
            let next = builder.create_block().unwrap();
            let mut block = builder.block(entry).unwrap();
            let edge = block.edge(if self_loop { entry } else { next }).unwrap();
            block.jump(None, edge).unwrap();
            let mut block = builder.block(next).unwrap();
            if back_edge {
                let edge = block.edge(entry).unwrap();
                block.jump(None, edge).unwrap();
            } else {
                block
                    .exit(None, ExitReason::Direct, ExitTarget::Guest(0x1000))
                    .unwrap();
            }
            let ir = builder.finish_unchecked().unwrap();
            assert_eq!(has_only_forward_edges(&ir), !self_loop && !back_edge);
        }
    }
}
