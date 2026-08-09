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
    DefinitionDoesNotDominate { block: BlockId, value: ValueId },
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
