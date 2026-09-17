use crate::pool::BufferPool;
use crate::state::StateWriteRange;
use crate::{
    ArenaId, BlockId, BranchTarget, InstId, Opcode, StateSlot, StateWrite, SuperBlock,
    TerminatorKind,
};

const ALL_STATE: usize = usize::MAX >> (usize::BITS as usize - StateSlot::COUNT);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ExitReason, ExitTarget, FlagRecovery, GuestMode, GuestSource, RecoveryFlags,
        SuperBlockBuilder, Type,
    };

    #[test]
    fn poll_observes_state_before_later_overwrites() {
        for polling in [false, true] {
            let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
            let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
            let entry = builder.entry();
            let mut block = builder.block(entry).unwrap();
            if polling {
                block
                    .set_statepoint(
                        source,
                        FlagRecovery::new(
                            RecoveryFlags::Native {
                                carry_inverted: true,
                            },
                            true,
                        ),
                        [],
                    )
                    .unwrap();
                block.interrupt_poll(source).unwrap();
                block.clear_statepoint();
            }
            let value = block.immediate(source, Type::I64, 1).unwrap();
            block.write_state(source, value, StateSlot::Gpr(0)).unwrap();
            block
                .exit(Some(source), ExitReason::Return, ExitTarget::None)
                .unwrap();
            let ir = builder.finish().unwrap();
            let live = scan_block(&ir, entry, &[0]);
            assert_eq!(live & (1 << StateSlot::Gpr(0).index()) != 0, polling);
        }
    }
}

pub(super) fn eliminate(superblock: &mut SuperBlock, pool: &BufferPool, forward: bool) {
    let block_count = superblock.blocks().count();
    let mut live_in = pool.take_words();
    live_in.resize(block_count, 0);

    if forward {
        for index in (0..block_count).rev() {
            let block = BlockId::from_index(index)
                .unwrap_or_else(|| unreachable!("block indices are representable"));
            live_in[index] = scan_block(superblock, block, &live_in);
        }
    } else {
        loop {
            let mut changed = false;
            for index in (0..block_count).rev() {
                let block = BlockId::from_index(index)
                    .unwrap_or_else(|| unreachable!("block indices are representable"));
                let live = scan_block(superblock, block, &live_in);
                if live != live_in[index] {
                    live_in[index] = live;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    sink_exit_writes(superblock, &live_in);
    pool.give_words(live_in);
}

fn scan_block(superblock: &SuperBlock, block: BlockId, live_in: &[usize]) -> usize {
    let mut live = live_out(superblock, block, live_in);
    if let Some(range) = superblock.block_instruction_range(block) {
        for index in range.rev() {
            let inst = InstId::from_index(index)
                .unwrap_or_else(|| unreachable!("instruction indices are representable"));
            let Some(instruction) = superblock.instruction(inst) else {
                continue;
            };
            if instruction.opcode() == Opcode::InterruptPoll {
                // A cooperative exit exposes state before later block writes.
                live = ALL_STATE;
                continue;
            }
            let Some(slot) = state_slot(instruction.opcode(), instruction.aux()) else {
                continue;
            };
            let bit = 1_usize << slot.index();
            match instruction.opcode() {
                Opcode::ReadState => live |= bit,
                Opcode::WriteState => live &= !bit,
                _ => unreachable!("state_slot only classifies state operations"),
            }
        }
    }
    live
}

fn sink_exit_writes(superblock: &mut SuperBlock, live_in: &[usize]) {
    for index in 0..superblock.blocks().count() {
        let block = BlockId::from_index(index)
            .unwrap_or_else(|| unreachable!("block indices are representable"));
        let Some(terminator) = superblock.block(block).and_then(|block| block.terminator()) else {
            continue;
        };
        let TerminatorKind::Branch { taken, skipped, .. } = terminator.kind() else {
            continue;
        };
        if !matches!(taken, BranchTarget::Exit { .. })
            && !matches!(skipped, BranchTarget::Exit { .. })
        {
            continue;
        }
        let internal_live = internal_state(taken, live_in) | internal_state(skipped, live_in);
        let Some(range) = superblock.block_instruction_range(block) else {
            continue;
        };
        let start = superblock.exit_state_writes.len();
        let mut sunk = 0_usize;
        for index in range.rev() {
            let inst = InstId::from_index(index)
                .unwrap_or_else(|| unreachable!("instruction indices are representable"));
            let Some(instruction) = superblock.instruction(inst).copied() else {
                continue;
            };
            match instruction.opcode() {
                Opcode::Nop => continue,
                Opcode::WriteState => {
                    let Some(slot) = StateSlot::decode(instruction.aux()) else {
                        break;
                    };
                    if internal_live & (1_usize << slot.index()) != 0 {
                        continue;
                    }
                    let bit = 1_usize << slot.index();
                    if sunk & bit != 0 {
                        superblock.remove_instruction(inst);
                        continue;
                    }
                    sunk |= bit;
                    let Some(&value) = superblock.operands(inst).and_then(|values| values.first())
                    else {
                        break;
                    };
                    superblock.retain_value(value);
                    superblock
                        .exit_state_writes
                        .push(StateWrite::new(slot, value));
                    superblock.remove_instruction(inst);
                }
                _ => break,
            }
        }
        let len = superblock.exit_state_writes.len() - start;
        if len != 0 {
            superblock.exit_state_ranges[block.index()] = StateWriteRange::new(start, len)
                .unwrap_or_else(|| unreachable!("exit state ranges are representable"));
        }
    }
}

fn live_out(superblock: &SuperBlock, block: BlockId, live_in: &[usize]) -> usize {
    let Some(terminator) = superblock.block(block).and_then(|block| block.terminator()) else {
        return ALL_STATE;
    };
    match terminator.kind() {
        TerminatorKind::Jump(edge) => live_in[edge.block().index()],
        TerminatorKind::Branch { taken, skipped, .. } => {
            target_state(taken, live_in) | target_state(skipped, live_in)
        }
        TerminatorKind::Call { .. } | TerminatorKind::Exit { .. } => ALL_STATE,
    }
}

fn target_state(target: BranchTarget, live_in: &[usize]) -> usize {
    match target {
        BranchTarget::Block(edge) => live_in[edge.block().index()],
        BranchTarget::Exit { .. } => ALL_STATE,
    }
}

fn internal_state(target: BranchTarget, live_in: &[usize]) -> usize {
    match target {
        BranchTarget::Block(edge) => live_in[edge.block().index()],
        BranchTarget::Exit { .. } => 0,
    }
}

fn state_slot(opcode: Opcode, aux: u64) -> Option<StateSlot> {
    matches!(opcode, Opcode::ReadState | Opcode::WriteState)
        .then(|| StateSlot::decode(aux))
        .flatten()
}
