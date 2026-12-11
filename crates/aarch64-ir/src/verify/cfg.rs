use alloc::vec;
use alloc::vec::Vec;

use super::{Ownership, VerifyError};
use crate::{
    ArenaId, BlockId, BranchTarget, Edge, ExitTarget, InstId, SuperBlock, TerminatorKind, Type,
    ValueDef, ValueId,
};

pub(super) fn verify(superblock: &SuperBlock, ownership: &Ownership) -> Result<(), VerifyError> {
    validate_edges(superblock)?;
    let reachable = reachable(superblock);
    for (block, _) in superblock.blocks.iter_enumerated() {
        if !reachable[block.index()] {
            return Err(VerifyError::UnreachableBlock(block));
        }
    }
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
                check_use(superblock, ownership, block_id, operand, Some(inst))?;
            }
            for value in superblock.recovery_inputs(inst) {
                check_use(superblock, ownership, block_id, value, Some(inst))?;
            }
        }

        let Some(terminator) = block.terminator else {
            return Err(VerifyError::UnsealedBlock(block_id));
        };
        match terminator.kind() {
            TerminatorKind::Jump(edge) => {
                check_edge(superblock, block_id, edge)?;
            }
            TerminatorKind::Branch {
                condition,
                taken,
                skipped,
            } => {
                match condition {
                    crate::BranchCondition::Value(condition) => {
                        if !matches!(superblock.values[condition].ty(), Type::I32 | Type::I64) {
                            return Err(VerifyError::BranchCondition(block_id));
                        }
                        check_use(superblock, ownership, block_id, condition, None)?;
                    }
                    crate::BranchCondition::Compare { lhs, rhs, .. } => {
                        let lhs_ty = superblock.values[lhs].ty();
                        if lhs_ty != superblock.values[rhs].ty() || !lhs_ty.is_integer() {
                            return Err(VerifyError::BranchCondition(block_id));
                        }
                        for value in [lhs, rhs] {
                            check_use(superblock, ownership, block_id, value, None)?;
                        }
                    }
                    crate::BranchCondition::Nzcv(_) | crate::BranchCondition::Constant(_) => {}
                }
                check_branch_target(superblock, ownership, block_id, taken)?;
                check_branch_target(superblock, ownership, block_id, skipped)?;
                if condition.clobbers_nzcv(superblock) {
                    for target in [taken, skipped] {
                        if let BranchTarget::Block(edge) = target
                            && target_reads_clobbered_nzcv(superblock, edge.block())
                        {
                            return Err(VerifyError::BranchCondition(block_id));
                        }
                    }
                }
            }
            TerminatorKind::Call {
                target,
                return_address,
            } => {
                check_exit_target(superblock, ownership, block_id, target)?;
                check_use(superblock, ownership, block_id, return_address, None)?;
            }
            TerminatorKind::Exit {
                target: ExitTarget::Value(value),
                ..
            } => {
                check_use(superblock, ownership, block_id, value, None)?;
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
            check_use(superblock, ownership, block_id, write.value(), None)?;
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
                    check_use(superblock, ownership, block_id, value, None)?;
                }
            }
        }
    }
    Ok(())
}

fn target_reads_clobbered_nzcv(superblock: &SuperBlock, target: BlockId) -> bool {
    let Some(range) = superblock.block_instruction_range(target) else {
        return false;
    };
    for index in range {
        let Some(inst) = InstId::from_index(index) else {
            return false;
        };
        let Some(instruction) = superblock.instruction(inst) else {
            return false;
        };
        match instruction.opcode() {
            crate::Opcode::Adc
            | crate::Opcode::Sbb
            | crate::Opcode::AdcWithFlags
            | crate::Opcode::SbbWithFlags
            | crate::Opcode::NarrowAdc
            | crate::Opcode::NarrowSbb
            | crate::Opcode::NzcvSelect
            | crate::Opcode::SelectNzcv
            | crate::Opcode::ConditionalIncrement
            | crate::Opcode::AbsNzcv
            | crate::Opcode::LoadNzcv
            | crate::Opcode::CarryInvert
            | crate::Opcode::ShiftFlags
            | crate::Opcode::RotateFlags
            | crate::Opcode::AxFlag => return true,
            crate::Opcode::AddWithFlags
            | crate::Opcode::SubWithFlags
            | crate::Opcode::SubNzcv
            | crate::Opcode::AndWithFlags
            | crate::Opcode::TestNz
            | crate::Opcode::TestZ
            | crate::Opcode::FpCompare
            | crate::Opcode::StoreNzcv => return false,
            _ => {}
        }
    }
    matches!(
        superblock
            .block(target)
            .and_then(|block| block.terminator())
            .map(|terminator| terminator.kind()),
        Some(TerminatorKind::Branch {
            condition: crate::BranchCondition::Nzcv(_),
            ..
        })
    )
}

fn validate_edges(superblock: &SuperBlock) -> Result<(), VerifyError> {
    for (block, record) in superblock.blocks.iter_enumerated() {
        let Some(terminator) = record.terminator else {
            return Err(VerifyError::UnsealedBlock(block));
        };
        for edge in terminator.kind().edges() {
            check_edge(superblock, block, edge)?;
        }
    }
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
        pending.extend(terminator.kind().edges().map(|edge| edge.block()));
    }
    reachable
}

fn check_edge(superblock: &SuperBlock, block: BlockId, edge: Edge) -> Result<(), VerifyError> {
    if superblock.block(edge.block()).is_none() {
        return Err(VerifyError::BadTerminator(block));
    }
    Ok(())
}

fn check_branch_target(
    superblock: &SuperBlock,
    ownership: &Ownership,
    block: BlockId,
    target: BranchTarget,
) -> Result<(), VerifyError> {
    match target {
        BranchTarget::Block(edge) => check_edge(superblock, block, edge),
        BranchTarget::Exit {
            target: ExitTarget::Value(value),
            ..
        } => check_use(superblock, ownership, block, value, None),
        BranchTarget::Exit { .. } => Ok(()),
    }
}

fn check_exit_target(
    superblock: &SuperBlock,
    ownership: &Ownership,
    block: BlockId,
    target: ExitTarget,
) -> Result<(), VerifyError> {
    if let ExitTarget::Value(value) = target {
        check_use(superblock, ownership, block, value, None)?;
    }
    Ok(())
}

fn check_use(
    superblock: &SuperBlock,
    ownership: &Ownership,
    block: BlockId,
    value: ValueId,
    at: Option<InstId>,
) -> Result<(), VerifyError> {
    let Some(definition_block) = ownership.value_block(value) else {
        return Err(VerifyError::InvalidValue(value));
    };
    if definition_block != block {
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
