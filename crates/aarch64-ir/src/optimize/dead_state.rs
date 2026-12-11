use crate::pool::BufferPool;
use crate::state::StateWriteRange;
use crate::{
    ArenaId, BlockId, BranchTarget, InstId, OpProperties, Opcode, StateSlot, StateWrite,
    SuperBlock, TerminatorKind,
};

const ALL_STATE: usize = usize::MAX >> (usize::BITS as usize - StateSlot::COUNT);

const STATE_IGNORE: u8 = 0;
const STATE_READ: u8 = 1;
const STATE_WRITE: u8 = 2;
const STATE_ALL: u8 = 3;

const STATE_OP: [u8; Opcode::COUNT] = {
    let mut table = [STATE_IGNORE; Opcode::COUNT];
    let mut index = 0;
    while index < Opcode::COUNT {
        let opcode = Opcode::ALL[index];
        table[opcode as usize] = if opcode.properties().contains(OpProperties::MAY_FAULT)
            || matches!(opcode, Opcode::InterruptPoll)
        {
            STATE_ALL
        } else if matches!(opcode, Opcode::ReadState) {
            STATE_READ
        } else if matches!(opcode, Opcode::WriteState) {
            STATE_WRITE
        } else {
            STATE_IGNORE
        };
        index += 1;
    }
    table
};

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

    #[test]
    fn summarize_block_matches_scan_block_across_read_write_and_poll() {
        for polling in [false, true] {
            let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
            let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
            let entry = builder.entry();
            let mut block = builder.block(entry).unwrap();
            let v0 = block
                .read_state(source, Type::I64, StateSlot::Gpr(0))
                .unwrap();
            block.write_state(source, v0, StateSlot::Gpr(1)).unwrap();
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
            let v2 = block.immediate(source, Type::I64, 5).unwrap();
            block.write_state(source, v2, StateSlot::Gpr(2)).unwrap();
            block
                .exit(Some(source), ExitReason::Return, ExitTarget::None)
                .unwrap();
            let ir = builder.finish().unwrap();
            let (gen_mask, kill_mask) = summarize_block(&ir, entry);
            let out = live_out(&ir, entry, &[0]);
            assert_eq!(gen_mask | (out & !kill_mask), scan_block(&ir, entry, &[0]));
        }
    }

    #[test]
    fn faulting_instruction_observes_state_before_later_overwrites() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let entry = builder.entry();
        let mut block = builder.block(entry).unwrap();
        let addr = block.read_state(source, Type::I64, StateSlot::Gpr(7)).unwrap();
        let access = block
            .add_memory(crate::MemoryAccess::temporal(
                crate::AccessSize::Qword,
                crate::Alignment::Unknown,
                crate::MemoryOrder::Relaxed,
                crate::FaultMode::Guest,
                crate::RestartMode::Source,
            )
            .unwrap())
            .unwrap();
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
        block
            .load_mem(
                source,
                addr,
                addr,
                Type::I64,
                crate::MemoryOperand::new(access, crate::MemoryOffset::Base),
            )
            .unwrap();
        block.clear_statepoint();
        let value = block.immediate(source, Type::I64, 0).unwrap();
        block.write_state(source, value, StateSlot::Gpr(0)).unwrap();
        block
            .exit(Some(source), ExitReason::Return, ExitTarget::None)
            .unwrap();
        let ir = builder.finish().unwrap();
        let live = scan_block(&ir, entry, &[0]);
        assert_ne!(live & (1 << StateSlot::Gpr(0).index()), 0);
        let (gen_mask, kill_mask) = summarize_block(&ir, entry);
        assert_eq!(gen_mask | (0 & !kill_mask), live);
    }
}

#[inline(never)]
pub(super) fn eliminate(superblock: &mut SuperBlock, pool: &BufferPool, forward: bool) {
    if !has_sinkable_branch_exit(superblock) {
        return;
    }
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
        let mut gen_masks = pool.take_words();
        gen_masks.resize(block_count, 0);
        let mut kill_masks = pool.take_words();
        kill_masks.resize(block_count, 0);
        for index in 0..block_count {
            let block = BlockId::from_index(index)
                .unwrap_or_else(|| unreachable!("block indices are representable"));
            let (gen_mask, kill_mask) = summarize_block(superblock, block);
            gen_masks[index] = gen_mask;
            kill_masks[index] = kill_mask;
        }
        loop {
            let mut changed = false;
            for index in (0..block_count).rev() {
                let block = BlockId::from_index(index)
                    .unwrap_or_else(|| unreachable!("block indices are representable"));
                let out = live_out(superblock, block, &live_in);
                let live = gen_masks[index] | (out & !kill_masks[index]);
                if live != live_in[index] {
                    live_in[index] = live;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        pool.give_words(gen_masks);
        pool.give_words(kill_masks);
    }

    sink_exit_writes(superblock, &live_in);
    pool.give_words(live_in);
}

fn has_sinkable_branch_exit(superblock: &SuperBlock) -> bool {
    for (block, data) in superblock.blocks() {
        let Some(terminator) = data.terminator() else {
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
        let Some((_, instructions)) = superblock.block_instruction_slice(block) else {
            continue;
        };
        for instruction in instructions.iter().rev() {
            match instruction.opcode() {
                Opcode::Nop => continue,
                Opcode::WriteState => return true,
                _ => break,
            }
        }
    }
    false
}

fn summarize_block(superblock: &SuperBlock, block: BlockId) -> (usize, usize) {
    let mut gen_mask = 0_usize;
    let mut kill_mask = 0_usize;
    if let Some((_, instructions)) = superblock.block_instruction_slice(block) {
        for instruction in instructions.iter().rev() {
            match STATE_OP[instruction.opcode() as usize] {
                STATE_IGNORE => continue,
                STATE_READ => {
                    if let Some(slot) = StateSlot::decode(instruction.aux()) {
                        gen_mask |= 1_usize << slot.index();
                    }
                }
                STATE_WRITE => {
                    if let Some(slot) = StateSlot::decode(instruction.aux()) {
                        let bit = 1_usize << slot.index();
                        gen_mask &= !bit;
                        kill_mask |= bit;
                    }
                }
                _ => {
                    gen_mask = ALL_STATE;
                    kill_mask = ALL_STATE;
                }
            }
        }
    }
    (gen_mask, kill_mask)
}

fn scan_block(superblock: &SuperBlock, block: BlockId, live_in: &[usize]) -> usize {
    let mut live = live_out(superblock, block, live_in);
    if let Some((_, instructions)) = superblock.block_instruction_slice(block) {
        for instruction in instructions.iter().rev() {
            match STATE_OP[instruction.opcode() as usize] {
                STATE_IGNORE => continue,
                STATE_READ => {
                    if let Some(slot) = StateSlot::decode(instruction.aux()) {
                        live |= 1_usize << slot.index();
                    }
                }
                STATE_WRITE => {
                    if let Some(slot) = StateSlot::decode(instruction.aux()) {
                        live &= !(1_usize << slot.index());
                    }
                }
                _ => {
                    live = ALL_STATE;
                }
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
