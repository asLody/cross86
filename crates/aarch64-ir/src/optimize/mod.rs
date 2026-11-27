mod alignment_checks;
mod constant_offsets;
mod dead_flags;
mod dead_state;
mod extract_bits;
mod guest_addresses;
mod memory_forward;
mod shift_alu;
mod signed_loads;
mod vector_zero;
mod x87_stack;

use crate::SuperBlock;

use crate::pool::BufferPool;
use crate::superblock::hints;
pub use guest_addresses::reuse_guest_addresses;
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
            _ => 0,
        };
        index += 1;
    }
    table
};

pub fn optimize_pooled(superblock: &mut SuperBlock, pool: &BufferPool, precise_fault_flags: bool) {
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
    dead_flags::eliminate(superblock, pool, forward, precise_fault_flags);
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
        base_active |= PASS_ADD_SUB;
    }
    if has_extract {
        base_active |= PASS_AND;
    }
    if has_sign_extend {
        base_active |= PASS_SIGN_EXTEND;
    }
    let mut has_signed32_extend = false;
    let has_alias = has_shift && superblock.has_alias();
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
