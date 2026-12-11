use crate::op::AuxValue;
use crate::{ArenaId, BitRange, InstId, Opcode, SuperBlock, ValueDef, ValueId};

pub(super) fn combine(superblock: &mut SuperBlock) {
    for index in 0..superblock.instructions.len() {
        let instruction = superblock.instructions.as_slice()[index];
        if instruction.opcode() != Opcode::And || instruction.result_count() != 1 {
            continue;
        }
        let Some(inst) = InstId::from_index(index) else {
            continue;
        };
        combine_at(superblock, inst);
    }
}

#[inline]
pub(super) fn combine_at(superblock: &mut SuperBlock, inst: InstId) -> bool {
    let Some([lhs, rhs]) = superblock.operands(inst) else {
        return false;
    };
    let (lhs, rhs) = (*lhs, *rhs);
    let Some((input, range)) =
        match_extract(superblock, lhs, rhs).or_else(|| match_extract(superblock, rhs, lhs))
    else {
        return false;
    };
    if !superblock.replace_operand(inst, 0, input) {
        return false;
    }
    superblock.release_value(rhs);
    superblock.instructions[inst].rewrite(Opcode::ExtractBits, 1, range.encode());
    true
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
    let shifted = low_bits_input(superblock, shifted, bits)?;
    let (shift_inst, result) = superblock.defining_instruction(shifted)?;
    if result != 0
        || !matches!(
            superblock.instruction(shift_inst)?.opcode(),
            Opcode::ShiftRight | Opcode::ShiftRightSigned
        )
    {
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

fn low_bits_input(superblock: &SuperBlock, mut value: ValueId, bits: u8) -> Option<ValueId> {
    loop {
        let record = superblock.value(value)?;
        if u16::from(bits) > record.ty().bit_width()? {
            return None;
        }
        let inst = match record.definition() {
            ValueDef::Alias { value: input } => {
                value = input;
                continue;
            }
            ValueDef::Instruction { inst, result: 0 } => inst,
            ValueDef::Instruction { .. } => return Some(value),
        };
        let instruction = superblock.instruction(inst)?;
        let operands = superblock.operands(inst)?;
        match instruction.opcode() {
            Opcode::Copy | Opcode::Truncate | Opcode::ZeroExtend | Opcode::SignExtend => {
                value = *operands.first()?;
            }
            Opcode::Extract if instruction.aux() == 0 => {
                value = *operands.first()?;
            }
            Opcode::Insert => {
                let [base, inserted] = operands else {
                    return None;
                };
                let offset = instruction.aux().checked_mul(8)?;
                // Follow only a single source of all bits selected by the mask.
                if u64::from(bits) <= offset {
                    value = *base;
                } else if offset == 0
                    && u16::from(bits) <= superblock.value(*inserted)?.ty().bit_width()?
                {
                    value = *inserted;
                } else {
                    return Some(value);
                }
            }
            _ => return Some(value),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        BitRange, ExitReason, ExitTarget, GuestMode, GuestSource, SuperBlockBuilder, Type,
    };

    #[test]
    fn extraction_checks_source_and_destination_widths() {
        for (input_type, output_type, lsb, bits, valid) in [
            (Type::I8, Type::I32, 5, 2, true),
            (Type::I16, Type::I64, 3, 5, true),
            (Type::I64, Type::I32, 40, 16, true),
            (Type::I32, Type::I64, 0, 32, true),
            (Type::I64, Type::I8, 0, 16, false),
            (Type::I8, Type::I32, 7, 2, false),
        ] {
            let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
            let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
            let mut block = builder.block(builder.entry()).unwrap();
            let input = block.immediate(source, input_type, 0).unwrap();
            block
                .extract_bits(
                    source,
                    input,
                    output_type,
                    BitRange::new(lsb, bits).unwrap(),
                )
                .unwrap();
            let target = block.immediate(source, Type::I64, 0x2000).unwrap();
            block
                .exit(Some(source), ExitReason::Direct, ExitTarget::Value(target))
                .unwrap();
            assert_eq!(
                builder.finish().is_ok(),
                valid,
                "{input_type:?} -> {output_type:?}, {lsb}:{bits}"
            );
        }
    }
}
