use crate::{ArenaId, InstId, Opcode, SuperBlock, Type};

pub(super) fn combine(superblock: &mut SuperBlock) {
    let block_count = superblock.blocks.len();
    for block_index in 0..block_count {
        let block = &superblock.blocks.as_slice()[block_index];
        let start = block.first_inst as usize;
        let end = start + block.inst_count as usize;
        if end > superblock.instructions.len() {
            continue;
        }
        let range = start..end;
        for index in start..end {
            let opcode = superblock.instructions.as_slice()[index].opcode();
            if !matches!(opcode, Opcode::Add | Opcode::Sub) {
                continue;
            }
            let Some(inst) = InstId::from_index(index) else {
                continue;
            };
            combine_at(superblock, inst, &range);
        }
    }
}

pub(super) fn combine_at(superblock: &mut SuperBlock, inst: InstId, block: &core::ops::Range<usize>) {
    let Some(instruction) = superblock.instruction(inst).copied() else {
        return;
    };
    let subtract = match instruction.opcode() {
        Opcode::Add => false,
        Opcode::Sub => true,
        _ => return,
    };
    let Some(result) = superblock.result_id(inst, 0) else {
        return;
    };
    let Some(bits) = superblock
        .value(result)
        .map(|value| value.ty())
        .filter(|ty| ty.is_integer())
        .and_then(Type::bit_width)
        .and_then(|bits| u8::try_from(bits).ok())
    else {
        return;
    };
    let Some([lhs, rhs]) = superblock.operands(inst) else {
        return;
    };
    let Some(rhs_offset) = superblock.immediate_value(*rhs) else {
        return;
    };
    let mut base = *lhs;
    let mut offset = if subtract {
        0_u64.wrapping_sub(rhs_offset)
    } else {
        rhs_offset
    };
    let original_rhs = *rhs;
    let mask = bit_mask(bits);
    offset &= mask;
    let mut combined = false;

    loop {
        let Some(base_value) = superblock.resolve_alias(base) else {
            return;
        };
        if superblock.use_count(base_value) != Some(1) {
            break;
        }
        let Some((producer, 0)) = superblock.defining_instruction(base_value) else {
            break;
        };
        if !block.contains(&producer.index()) || producer.index() >= inst.index() {
            break;
        }
        let Some(producer_instruction) = superblock.instruction(producer) else {
            break;
        };
        let (inner_base, inner_offset) = match producer_instruction.opcode() {
            Opcode::Add | Opcode::Sub => {
                let Some([inner_base, inner_rhs]) = superblock.operands(producer) else {
                    break;
                };
                let Some(inner_offset) = superblock.immediate_value(*inner_rhs) else {
                    break;
                };
                let inner_offset = if producer_instruction.opcode() == Opcode::Sub {
                    0_u64.wrapping_sub(inner_offset)
                } else {
                    inner_offset
                };
                (*inner_base, inner_offset)
            }
            Opcode::AddConstant => {
                let Some([inner_base]) = superblock.operands(producer) else {
                    break;
                };
                (*inner_base, producer_instruction.aux())
            }
            _ => break,
        };
        if superblock.value(base_value).map(|value| value.ty())
            != superblock.value(result).map(|value| value.ty())
        {
            break;
        }
        base = inner_base;
        offset = offset.wrapping_add(inner_offset) & mask;
        combined = true;
    }

    if !combined || !superblock.replace_operand(inst, 0, base) {
        return;
    }
    // Recovery records keep the original final operand. They can still rebuild
    // that guest operation from its unchanged result while code uses the sum.
    superblock.release_value(original_rhs);
    superblock.instructions[inst].rewrite(Opcode::AddConstant, 1, offset);
}

const fn bit_mask(bits: u8) -> u64 {
    if bits == 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    }
}
