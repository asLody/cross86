use crate::pool::BufferPool;
use crate::{ArenaId, BlockId, InstId, Opcode, StateSlot, SuperBlock};

#[cold]
#[inline(never)]
pub(super) fn forward(superblock: &mut SuperBlock, pool: &BufferPool) {
    let block_count = superblock.blocks().count();
    if block_count == 0 {
        return;
    }

    let mut preserved = pool.take_shorts();
    let mut forced = pool.take_shorts();
    preserved.resize(block_count, u16::MAX);
    forced.resize(block_count, 0);
    for (block, _) in superblock.blocks() {
        (preserved[block.index()], forced[block.index()]) = block_transfer(superblock, block);
    }

    let mut entry = pool.take_shorts();
    entry.resize(block_count, u16::MAX);
    for root in superblock.cfg_roots() {
        entry[root.index()] = 0;
    }

    loop {
        let mut changed = false;
        for (block, data) in superblock.blocks() {
            let output = (entry[block.index()] & preserved[block.index()]) | forced[block.index()];
            let Some(terminator) = data.terminator() else {
                continue;
            };
            for edge in terminator.kind().edges() {
                let successor = edge.block();
                if superblock.is_cfg_root(successor) {
                    continue;
                }
                let index = successor.index();
                let merged = entry[index] & output;
                if merged != entry[index] {
                    entry[index] = merged;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    for index in 0..block_count {
        let Some(block) = BlockId::from_index(index) else {
            continue;
        };
        let mut known = entry[index];
        let Some(range) = superblock.block_instruction_range(block) else {
            continue;
        };
        for instruction_index in range {
            let Some(inst) = InstId::from_index(instruction_index) else {
                continue;
            };
            let Some(instruction) = superblock.instruction(inst).copied() else {
                continue;
            };
            match instruction.opcode() {
                Opcode::ReadState => {
                    let Some(StateSlot::YmmHigh(register)) = StateSlot::decode(instruction.aux())
                    else {
                        continue;
                    };
                    if known & (1 << register) != 0 {
                        superblock.instructions[inst].replace_opcode(Opcode::VectorZero, 0);
                    }
                }
                Opcode::WriteState => {
                    if let Some((bit, zero)) = ymm_high_write(superblock, inst) {
                        update_known(&mut known, bit, zero);
                    }
                }
                _ => {}
            }
        }
    }

    pool.give_shorts(preserved);
    pool.give_shorts(forced);
    pool.give_shorts(entry);
}

fn block_transfer(superblock: &SuperBlock, block: BlockId) -> (u16, u16) {
    let mut preserved = u16::MAX;
    let mut forced = 0_u16;
    let Some(instructions) = superblock.block_instructions(block) else {
        return (preserved, forced);
    };
    for inst in instructions {
        let Some((bit, zero)) = ymm_high_write(superblock, inst) else {
            continue;
        };
        preserved &= !bit;
        update_known(&mut forced, bit, zero);
    }
    (preserved, forced)
}

fn ymm_high_write(superblock: &SuperBlock, inst: InstId) -> Option<(u16, bool)> {
    let instruction = superblock.instruction(inst)?;
    if instruction.opcode() != Opcode::WriteState {
        return None;
    }
    let StateSlot::YmmHigh(register) = StateSlot::decode(instruction.aux())? else {
        return None;
    };
    let value = *superblock.operands(inst)?.first()?;
    Some((1_u16 << register, is_zero(superblock, value)))
}

fn update_known(known: &mut u16, bit: u16, zero: bool) {
    if zero {
        *known |= bit;
    } else {
        *known &= !bit;
    }
}

fn is_zero(superblock: &SuperBlock, value: crate::ValueId) -> bool {
    superblock
        .defining_instruction(value)
        .and_then(|(inst, result)| (result == 0).then_some(inst))
        .and_then(|inst| superblock.instruction(inst))
        .is_some_and(|instruction| instruction.opcode() == Opcode::VectorZero)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExitReason, ExitTarget, GuestMode, GuestSource, SuperBlockBuilder, Type};

    #[test]
    fn local_write_invalidates_entry_zero() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("builder must initialize: {error:?}"));
        let entry = builder.entry();
        let next = builder
            .create_block()
            .unwrap_or_else(|error| panic!("next block must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));

        {
            let mut block = builder
                .block(entry)
                .unwrap_or_else(|error| panic!("entry block must open: {error:?}"));
            let zero = block
                .vector_zero(source, Type::V128)
                .unwrap_or_else(|error| panic!("zero vector must build: {error:?}"));
            block
                .write_state(source, zero, StateSlot::YmmHigh(0))
                .unwrap_or_else(|error| panic!("zero write must build: {error:?}"));
            let edge = block
                .edge(next)
                .unwrap_or_else(|error| panic!("next edge must build: {error:?}"));
            block
                .jump(Some(source), edge)
                .unwrap_or_else(|error| panic!("entry jump must build: {error:?}"));
        }

        let read = {
            let mut block = builder
                .block(next)
                .unwrap_or_else(|error| panic!("next block must open: {error:?}"));
            let replacement = block
                .read_state(source, Type::V128, StateSlot::YmmHigh(1))
                .unwrap_or_else(|error| panic!("replacement read must build: {error:?}"));
            block
                .write_state(source, replacement, StateSlot::YmmHigh(0))
                .unwrap_or_else(|error| panic!("replacement write must build: {error:?}"));
            let read = block
                .read_state(source, Type::V128, StateSlot::YmmHigh(0))
                .unwrap_or_else(|error| panic!("final read must build: {error:?}"));
            block
                .exit(Some(source), ExitReason::Return, ExitTarget::None)
                .unwrap_or_else(|error| panic!("exit must build: {error:?}"));
            read
        };
        let mut superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("input IR must verify: {error:?}"));

        forward(&mut superblock, &BufferPool::default());

        let (inst, _) = superblock
            .defining_instruction(read)
            .unwrap_or_else(|| panic!("final read must have a producer"));
        assert_eq!(
            superblock
                .instruction(inst)
                .map(|instruction| instruction.opcode()),
            Some(Opcode::ReadState)
        );
    }
}
