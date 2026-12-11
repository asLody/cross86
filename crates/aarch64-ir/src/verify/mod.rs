mod cfg;
mod structure;
mod types;

use alloc::vec::Vec;

use crate::{BlockId, InstId, Opcode, SuperBlock, ValueId};

/// Verifies all structural, type, control-flow, and SSA invariants.
pub fn verify(superblock: &SuperBlock) -> Result<(), VerifyError> {
    let ownership = structure::verify(superblock)?;
    types::verify(superblock)?;
    cfg::verify(superblock, &ownership)
}

pub(super) struct Ownership {
    inst_blocks: Vec<BlockId>,
    value_blocks: Vec<BlockId>,
}

impl Ownership {
    fn inst_block(&self, inst: InstId) -> Option<BlockId> {
        self.inst_blocks.get(inst.index()).copied()
    }

    fn value_block(&self, value: ValueId) -> Option<BlockId> {
        self.value_blocks.get(value.index()).copied()
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum VerifyError {
    BadAux(InstId),
    BadInstructionRange(BlockId),
    BadOpcodeArity(InstId, Opcode),
    BadOperandRange(InstId),
    BadResultRange(InstId),
    BadTerminator(BlockId),
    BadUseCount(ValueId),
    BranchCondition(BlockId),
    CrossBlockUse { block: BlockId, value: ValueId },
    DuplicateInstruction(InstId),
    DuplicateValue(ValueId),
    InvalidEntry(BlockId),
    InvalidInstruction(InstId),
    InvalidValue(ValueId),
    BadExitState,
    BadRecoveryTable,
    MissingRecovery(InstId),
    UnexpectedRecovery(InstId),
    OrphanInstruction(InstId),
    OrphanValue(ValueId),
    TypeMismatch(InstId),
    UnreachableBlock(BlockId),
    UnsealedBlock(BlockId),
    UseBeforeDefinition { block: BlockId, value: ValueId },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BranchCondition, BranchTarget, ExitReason, ExitTarget, GuestMode, GuestSource,
        NzcvCondition, SuperBlockBuilder, Type,
    };

    #[test]
    fn verify_rejects_nzcv_clobbering_compare_branch_into_nzcv_consumer() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let target = builder.create_block().unwrap();
        let exit = BranchTarget::Exit {
            reason: ExitReason::Direct,
            target: ExitTarget::Guest(0x2000),
        };
        let mut entry = builder.block(builder.entry()).unwrap();
        let lhs = entry.immediate(source, Type::I32, 3).unwrap();
        let rhs = entry.immediate(source, Type::I32, 5).unwrap();
        let cond = BranchCondition::Compare {
            lhs,
            rhs,
            condition: NzcvCondition::NotEqual,
        };
        let edge = entry.edge(target).unwrap();
        entry
            .branch_targets(Some(source), cond, BranchTarget::Block(edge), exit)
            .unwrap();
        let mut dest = builder.block(target).unwrap();
        let _ = dest.nzcv_select(source, NzcvCondition::CarrySet).unwrap();
        dest.exit(Some(source), ExitReason::Direct, ExitTarget::Guest(0x3000))
            .unwrap();
        let result = builder.finish();
        assert!(matches!(
            result,
            Err(crate::BuildError::Verification(VerifyError::BranchCondition(block))) if block.index() == 0
        ));
    }

    #[test]
    fn verify_accepts_zero_compare_branch_into_nzcv_consumer() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let target = builder.create_block().unwrap();
        let exit = BranchTarget::Exit {
            reason: ExitReason::Direct,
            target: ExitTarget::Guest(0x2000),
        };
        let mut entry = builder.block(builder.entry()).unwrap();
        let lhs = entry.immediate(source, Type::I8, 7).unwrap();
        let rhs = entry.immediate(source, Type::I8, 0).unwrap();
        let cond = BranchCondition::Compare {
            lhs,
            rhs,
            condition: NzcvCondition::NotEqual,
        };
        let edge = entry.edge(target).unwrap();
        entry
            .branch_targets(Some(source), cond, BranchTarget::Block(edge), exit)
            .unwrap();
        let mut dest = builder.block(target).unwrap();
        let _ = dest.nzcv_select(source, NzcvCondition::CarrySet).unwrap();
        dest.exit(Some(source), ExitReason::Direct, ExitTarget::Guest(0x3000))
            .unwrap();
        let ir = builder.finish().unwrap();
        assert!(!cond.clobbers_nzcv(&ir));
        assert_eq!(verify(&ir), Ok(()));
    }
}
