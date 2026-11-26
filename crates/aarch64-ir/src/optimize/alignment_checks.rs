use alloc::vec::Vec;

use crate::{Alignment, BufferPool, InstId, Opcode, SuperBlock, Type, ValueDef, ValueId};

const UNKNOWN: u8 = 0;

#[cold]
#[inline(never)]
pub(super) fn eliminate(superblock: &mut SuperBlock, pool: &BufferPool) {
    if !superblock
        .instructions()
        .any(|(_, instruction)| instruction.opcode() == Opcode::AlignmentCheck)
    {
        return;
    }

    let mut facts = pool.take_bytes();
    facts.resize(superblock.value_count(), UNKNOWN);
    let mut redundant = pool.take_insts();

    for (block, _) in superblock.blocks() {
        facts.fill(UNKNOWN);
        let Some(instructions) = superblock.block_instructions(block) else {
            continue;
        };
        for inst in instructions {
            analyze(superblock, inst, &mut facts, &mut redundant);
        }
    }

    for inst in redundant.iter().copied() {
        superblock.remove_instruction(inst);
    }
    pool.give_insts(redundant);
    pool.give_bytes(facts);
}

fn analyze(superblock: &SuperBlock, inst: InstId, facts: &mut [u8], redundant: &mut Vec<InstId>) {
    let Some(instruction) = superblock.instruction(inst).copied() else {
        return;
    };
    let Some(operands) = superblock.operands(inst) else {
        return;
    };

    if instruction.opcode() == Opcode::AlignmentCheck {
        let Some(&address) = operands.first() else {
            return;
        };
        let Some(Alignment::Known(required)) = Alignment::decode(instruction.aux()) else {
            return;
        };
        let address = representative(superblock, address);
        let known = fact(facts, address);
        if known >= required {
            redundant.push(inst);
        } else if let Some(slot) = facts.get_mut(address.index()) {
            *slot = required;
        }
        return;
    }

    let Some(mut results) = superblock.result_ids(inst) else {
        return;
    };
    let Some(result) = results.next() else {
        return;
    };
    facts[result.index()] = result_alignment(
        superblock,
        result,
        instruction.opcode(),
        instruction.aux(),
        operands,
        facts,
    );
    for result in results {
        facts[result.index()] = UNKNOWN;
    }
}

fn result_alignment(
    superblock: &SuperBlock,
    result: ValueId,
    opcode: Opcode,
    aux: u64,
    operands: &[ValueId],
    facts: &[u8],
) -> u8 {
    let bits = superblock
        .value(result)
        .map(|value| value.ty())
        .filter(|ty| ty.is_integer() || ty.is_address())
        .and_then(Type::bit_width)
        .and_then(|bits| u8::try_from(bits).ok());
    let Some(bits) = bits else {
        return UNKNOWN;
    };
    let unary = || {
        operands
            .first()
            .copied()
            .map(|value| fact(facts, representative(superblock, value)))
    };
    let binary = || {
        let [lhs, rhs] = operands else {
            return None;
        };
        Some((
            fact(facts, representative(superblock, *lhs)),
            fact(facts, representative(superblock, *rhs)),
        ))
    };

    match opcode {
        Opcode::Immediate => (aux & bit_mask(bits)).trailing_zeros().min(u32::from(bits)) as u8,
        Opcode::Copy | Opcode::Truncate | Opcode::ZeroExtend | Opcode::SignExtend | Opcode::Neg => {
            unary().unwrap_or(UNKNOWN).min(bits)
        }
        Opcode::Extract if aux == 0 => unary().unwrap_or(UNKNOWN).min(bits),
        Opcode::And => binary()
            .map(|(lhs, rhs)| lhs.max(rhs).min(bits))
            .unwrap_or(UNKNOWN),
        Opcode::Add | Opcode::Sub | Opcode::Or | Opcode::Xor => binary()
            .map(|(lhs, rhs)| lhs.min(rhs).min(bits))
            .unwrap_or(UNKNOWN),
        Opcode::Mul => binary()
            .map(|(lhs, rhs)| lhs.saturating_add(rhs).min(bits))
            .unwrap_or(UNKNOWN),
        Opcode::ShiftLeft => shift_alignment(superblock, operands, facts, bits),
        _ => UNKNOWN,
    }
}

fn shift_alignment(superblock: &SuperBlock, operands: &[ValueId], facts: &[u8], bits: u8) -> u8 {
    let [input, count] = operands else {
        return UNKNOWN;
    };
    let Some(count) = immediate(superblock, *count)
        .and_then(|count| u8::try_from(count).ok())
        .filter(|&count| count < bits)
    else {
        return UNKNOWN;
    };
    fact(facts, representative(superblock, *input))
        .saturating_add(count)
        .min(bits)
}

fn immediate(superblock: &SuperBlock, value: ValueId) -> Option<u64> {
    let value = representative(superblock, value);
    let ValueDef::Instruction { inst, result: 0 } = superblock.value(value)?.definition() else {
        return None;
    };
    let instruction = superblock.instruction(inst)?;
    (instruction.opcode() == Opcode::Immediate).then(|| instruction.aux())
}

fn representative(superblock: &SuperBlock, value: ValueId) -> ValueId {
    superblock.resolve_alias(value).unwrap_or(value)
}

fn fact(facts: &[u8], value: ValueId) -> u8 {
    facts.get(value.index()).copied().unwrap_or(UNKNOWN)
}

const fn bit_mask(bits: u8) -> u64 {
    if bits == 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    }
}
