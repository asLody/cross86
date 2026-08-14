use alloc::vec;
use alloc::vec::Vec;

use super::{Ownership, VerifyError};
use crate::{
    ArenaId, BlockId, BranchTarget, Edge, ExitTarget, InstId, SuperBlock, TerminatorKind, Type,
    ValueDef, ValueId,
};

pub(super) fn verify(superblock: &SuperBlock, ownership: &Ownership) -> Result<(), VerifyError> {
    let predecessors = predecessors(superblock)?;
    let reachable = reachable(superblock);
    for (block, _) in superblock.blocks.iter_enumerated() {
        if !reachable[block.index()] {
            return Err(VerifyError::UnreachableBlock(block));
        }
    }
    let dominators = dominators(superblock, &predecessors);

    for (block_id, block) in superblock.blocks.iter_enumerated() {
        let insts =
            block.first_inst as usize..block.first_inst as usize + block.inst_count as usize;
        for index in insts {
            let Some(inst) = InstId::from_index(index) else {
                return Err(VerifyError::BadInstructionRange(block_id));
            };
            if ownership.inst_block(inst) != Some(block_id) {
                return Err(VerifyError::InvalidInstruction(inst));
            }
            for &operand in superblock
                .operands(inst)
                .ok_or(VerifyError::BadOperandRange(inst))?
            {
                check_use(
                    superblock,
                    ownership,
                    &dominators,
                    block_id,
                    operand,
                    Some(inst),
                )?;
            }
            if let Some(flags) = superblock.recovery_flags(inst) {
                let mut result = Ok(());
                flags.visit_values(|value| {
                    if result.is_ok() {
                        result = check_use(
                            superblock,
                            ownership,
                            &dominators,
                            block_id,
                            value,
                            Some(inst),
                        );
                    }
                });
                result?;
            }
            for recovery in superblock.recovery_values(inst) {
                if let crate::RecoverySource::Value(value) = recovery.source() {
                    check_use(
                        superblock,
                        ownership,
                        &dominators,
                        block_id,
                        value,
                        Some(inst),
                    )?;
                }
            }
        }

        let Some(terminator) = block.terminator else {
            return Err(VerifyError::UnsealedBlock(block_id));
        };
        match terminator.kind() {
            TerminatorKind::Jump(edge) => {
                check_edge(superblock, ownership, &dominators, block_id, edge)?;
            }
            TerminatorKind::Branch {
                condition,
                taken,
                skipped,
            } => {
                match condition {
                    crate::BranchCondition::Value(condition) => {
                        if superblock.values[condition].ty() != Type::I32 {
                            return Err(VerifyError::BranchCondition(block_id));
                        }
                        check_use(
                            superblock,
                            ownership,
                            &dominators,
                            block_id,
                            condition,
                            None,
                        )?;
                    }
                    crate::BranchCondition::Compare { lhs, rhs, .. } => {
                        let lhs_ty = superblock.values[lhs].ty();
                        if lhs_ty != superblock.values[rhs].ty() || !lhs_ty.is_integer() {
                            return Err(VerifyError::BranchCondition(block_id));
                        }
                        for value in [lhs, rhs] {
                            check_use(superblock, ownership, &dominators, block_id, value, None)?;
                        }
                    }
                    crate::BranchCondition::Nzcv(_) | crate::BranchCondition::Constant(_) => {}
                }
                check_branch_target(superblock, ownership, &dominators, block_id, taken)?;
                check_branch_target(superblock, ownership, &dominators, block_id, skipped)?;
            }
            TerminatorKind::Call {
                target,
                return_address,
            } => {
                check_exit_target(superblock, ownership, &dominators, block_id, target)?;
                check_use(
                    superblock,
                    ownership,
                    &dominators,
                    block_id,
                    return_address,
                    None,
                )?;
            }
            TerminatorKind::Exit {
                target: ExitTarget::Value(value),
                ..
            } => {
                check_use(superblock, ownership, &dominators, block_id, value, None)?;
            }
            TerminatorKind::Exit { .. } => {}
        }
        let exit_state = superblock.exit_state(block_id);
        if !exit_state.is_empty()
            && !matches!(
                terminator.kind(),
                TerminatorKind::Branch { taken, skipped, .. }
                    if matches!(taken, BranchTarget::Exit { .. })
                        || matches!(skipped, BranchTarget::Exit { .. })
            )
        {
            return Err(VerifyError::BadTerminator(block_id));
        }
        for write in exit_state {
            check_use(
                superblock,
                ownership,
                &dominators,
                block_id,
                write.value(),
                None,
            )?;
        }
        let has_branch_flags = [true, false]
            .into_iter()
            .any(|taken| superblock.branch_flags(block_id, taken).next().is_some());
        if has_branch_flags && !matches!(terminator.kind(), TerminatorKind::Branch { .. }) {
            return Err(VerifyError::BadTerminator(block_id));
        }
        for taken in [true, false] {
            for (_, source) in superblock.branch_flags(block_id, taken) {
                for value in source.values().into_iter().flatten() {
                    check_use(superblock, ownership, &dominators, block_id, value, None)?;
                }
            }
        }
    }
    Ok(())
}

fn predecessors(superblock: &SuperBlock) -> Result<Vec<Vec<BlockId>>, VerifyError> {
    let mut predecessors = vec![Vec::new(); superblock.blocks.len()];
    for (block, record) in superblock.blocks.iter_enumerated() {
        let Some(terminator) = record.terminator else {
            return Err(VerifyError::UnsealedBlock(block));
        };
        match terminator.kind() {
            TerminatorKind::Jump(edge) => {
                add_predecessor(superblock, &mut predecessors, block, edge)?
            }
            TerminatorKind::Branch { taken, skipped, .. } => {
                if let Some(edge) = taken.edge() {
                    add_predecessor(superblock, &mut predecessors, block, edge)?;
                }
                if let Some(edge) = skipped.edge() {
                    add_predecessor(superblock, &mut predecessors, block, edge)?;
                }
            }
            TerminatorKind::Call { .. } => {}
            TerminatorKind::Exit { .. } => {}
        }
    }
    Ok(predecessors)
}

fn add_predecessor(
    superblock: &SuperBlock,
    predecessors: &mut [Vec<BlockId>],
    block: BlockId,
    edge: Edge,
) -> Result<(), VerifyError> {
    if superblock.blocks.get(edge.block()).is_none() {
        return Err(VerifyError::BadTerminator(block));
    }
    predecessors[edge.block().index()].push(block);
    Ok(())
}

fn reachable(superblock: &SuperBlock) -> Vec<bool> {
    let mut reachable = vec![false; superblock.blocks.len()];
    let mut pending = superblock.cfg_roots().collect::<Vec<_>>();
    while let Some(block) = pending.pop() {
        if reachable[block.index()] {
            continue;
        }
        reachable[block.index()] = true;
        let Some(terminator) = superblock.blocks[block].terminator else {
            continue;
        };
        match terminator.kind() {
            TerminatorKind::Jump(edge) => pending.push(edge.block()),
            TerminatorKind::Branch { taken, skipped, .. } => {
                if let Some(edge) = taken.edge() {
                    pending.push(edge.block());
                }
                if let Some(edge) = skipped.edge() {
                    pending.push(edge.block());
                }
            }
            TerminatorKind::Call { .. } => {}
            TerminatorKind::Exit { .. } => {}
        }
    }
    reachable
}

fn dominators(superblock: &SuperBlock, predecessors: &[Vec<BlockId>]) -> Vec<BitSet> {
    let blocks = superblock.blocks.len();
    let mut sets = Vec::with_capacity(blocks);
    for index in 0..blocks {
        let Some(block) = BlockId::from_index(index) else {
            unreachable!("arena indices are representable");
        };
        sets.push(if superblock.is_cfg_root(block) {
            BitSet::single(blocks, index)
        } else {
            BitSet::full(blocks)
        });
    }

    loop {
        let mut changed = false;
        for index in 0..blocks {
            let Some(block) = BlockId::from_index(index) else {
                unreachable!("arena indices are representable");
            };
            if superblock.is_cfg_root(block) {
                continue;
            }
            let mut next = BitSet::full(blocks);
            if predecessors[index].is_empty() {
                next.clear();
            } else {
                for &predecessor in &predecessors[index] {
                    next.intersect(&sets[predecessor.index()]);
                }
            }
            next.insert(index);
            if next != sets[index] {
                sets[index] = next;
                changed = true;
            }
        }
        if !changed {
            return sets;
        }
    }
}

fn check_edge(
    superblock: &SuperBlock,
    _ownership: &Ownership,
    _dominators: &[BitSet],
    block: BlockId,
    edge: Edge,
) -> Result<(), VerifyError> {
    if superblock.block(edge.block()).is_none() {
        return Err(VerifyError::BadTerminator(block));
    }
    Ok(())
}

fn check_branch_target(
    superblock: &SuperBlock,
    ownership: &Ownership,
    dominators: &[BitSet],
    block: BlockId,
    target: BranchTarget,
) -> Result<(), VerifyError> {
    match target {
        BranchTarget::Block(edge) => check_edge(superblock, ownership, dominators, block, edge),
        BranchTarget::Exit {
            target: ExitTarget::Value(value),
            ..
        } => check_use(superblock, ownership, dominators, block, value, None),
        BranchTarget::Exit { .. } => Ok(()),
    }
}

fn check_exit_target(
    superblock: &SuperBlock,
    ownership: &Ownership,
    dominators: &[BitSet],
    block: BlockId,
    target: ExitTarget,
) -> Result<(), VerifyError> {
    if let ExitTarget::Value(value) = target {
        check_use(superblock, ownership, dominators, block, value, None)?;
    }
    Ok(())
}

fn check_use(
    superblock: &SuperBlock,
    ownership: &Ownership,
    dominators: &[BitSet],
    block: BlockId,
    value: ValueId,
    at: Option<InstId>,
) -> Result<(), VerifyError> {
    let Some(definition_block) = ownership.value_block(value) else {
        return Err(VerifyError::InvalidValue(value));
    };
    if definition_block != block {
        let _ = dominators;
        return Err(VerifyError::CrossBlockUse { block, value });
    }

    if let (ValueDef::Instruction { inst, .. }, Some(at)) =
        (superblock.values[value].definition(), at)
        && inst.index() >= at.index()
    {
        return Err(VerifyError::UseBeforeDefinition { block, value });
    }
    Ok(())
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    fn full(bits: usize) -> Self {
        let words = bits.div_ceil(64);
        let mut result = Self {
            words: vec![u64::MAX; words],
        };
        if let Some(last) = result.words.last_mut()
            && bits % 64 != 0
        {
            *last = (1 << (bits % 64)) - 1;
        }
        result
    }

    fn single(bits: usize, bit: usize) -> Self {
        let mut result = Self {
            words: vec![0; bits.div_ceil(64)],
        };
        result.insert(bit);
        result
    }

    fn clear(&mut self) {
        self.words.fill(0);
    }

    fn insert(&mut self, bit: usize) {
        self.words[bit / 64] |= 1 << (bit % 64);
    }

    fn intersect(&mut self, other: &Self) {
        for (word, other) in self.words.iter_mut().zip(&other.words) {
            *word &= *other;
        }
    }
}
