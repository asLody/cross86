use crate::op::AuxValue;
use crate::{ArenaId, BitRange, InstId, Opcode, SuperBlock, ValueId};

pub(super) fn combine(superblock: &mut SuperBlock) {
    for index in 0..superblock.instructions.len() {
        let Some(inst) = InstId::from_index(index) else {
            continue;
        };
        let Some(instruction) = superblock.instruction(inst).copied() else {
            continue;
        };
        if instruction.opcode() != Opcode::And || instruction.result_count() != 1 {
            continue;
        }
        let Some([lhs, rhs]) = superblock.operands(inst) else {
            continue;
        };
        let (lhs, rhs) = (*lhs, *rhs);
        let Some((input, range)) =
            match_extract(superblock, lhs, rhs).or_else(|| match_extract(superblock, rhs, lhs))
        else {
            continue;
        };
        if !superblock.replace_operand(inst, 0, input) {
            continue;
        }
        superblock.release_value(rhs);
        superblock.instructions[inst].rewrite(Opcode::ExtractBits, 1, range.encode());
    }
}

fn match_extract(
    superblock: &SuperBlock,
    shifted: ValueId,
    mask: ValueId,
) -> Option<(ValueId, BitRange)> {
    let mask = superblock.immediate_value(mask)?;
    if mask == 0 || mask & mask.wrapping_add(1) != 0 {
        return None;
    }
    let bits = u8::try_from(mask.count_ones()).ok()?;
    let (shift_inst, result) = superblock.defining_instruction(shifted)?;
    if result != 0 || superblock.instruction(shift_inst)?.opcode() != Opcode::ShiftRight {
        return None;
    }
    let [input, count] = superblock.operands(shift_inst)? else {
        return None;
    };
    let lsb = u8::try_from(superblock.immediate_value(*count)?).ok()?;
    let width = superblock.value(shifted)?.ty().bit_width()?;
    if lsb == 0 || u16::from(lsb) + u16::from(bits) > width {
        return None;
    }
    Some((*input, BitRange::new(lsb, bits)?))
}
