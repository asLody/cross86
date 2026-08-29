use core::fmt;

use crate::{
    ArenaId, BranchTarget, Edge, ExitTarget, FlagValue, InstId, SuperBlock, TerminatorKind, ValueId,
};

/// Deterministic textual view of a semantic superblock.
pub struct SuperBlockDisplay<'a> {
    superblock: &'a SuperBlock,
    instruction_ids: bool,
}

impl<'a> SuperBlockDisplay<'a> {
    #[must_use]
    pub const fn new(superblock: &'a SuperBlock) -> Self {
        Self {
            superblock,
            instruction_ids: false,
        }
    }

    #[must_use]
    const fn with_instruction_ids(superblock: &'a SuperBlock) -> Self {
        Self {
            superblock,
            instruction_ids: true,
        }
    }
}

impl fmt::Display for SuperBlockDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "superblock {:?} {{", self.superblock.mode())?;
        writeln!(f, "  entry b{}", self.superblock.entry().index())?;

        for (block_id, block) in self.superblock.blocks() {
            writeln!(f, "\n  b{}:", block_id.index())?;

            let Some(instructions) = self.superblock.block_instructions(block_id) else {
                return Err(fmt::Error);
            };
            for inst in instructions {
                write_instruction(self.superblock, f, inst, self.instruction_ids)?;
            }
            let Some(terminator) = block.terminator() else {
                writeln!(f, "    <unsealed>")?;
                continue;
            };
            write!(f, "    ")?;
            match terminator.kind() {
                TerminatorKind::Jump(edge) => {
                    write!(f, "jump ")?;
                    write_edge(self.superblock, f, edge)?;
                }
                TerminatorKind::Branch {
                    condition,
                    taken,
                    skipped,
                } => {
                    match condition {
                        crate::BranchCondition::Value(value) => {
                            write!(f, "branch v{}, ", value.index())?;
                        }
                        crate::BranchCondition::Nzcv(condition) => {
                            write!(f, "branch.nzcv {condition:?}, ")?;
                        }
                        crate::BranchCondition::Compare {
                            lhs,
                            rhs,
                            condition,
                        } => {
                            write!(
                                f,
                                "branch.cmp {condition:?} v{}, v{}, ",
                                lhs.index(),
                                rhs.index()
                            )?;
                        }
                        crate::BranchCondition::Constant(condition) => {
                            write!(f, "branch.const {condition}, ")?;
                        }
                    }
                    write_branch_target(self.superblock, f, taken)?;
                    write!(f, ", ")?;
                    write_branch_target(self.superblock, f, skipped)?;
                    write_branch_flags(self.superblock, f, block_id, true, "taken")?;
                    write_branch_flags(self.superblock, f, block_id, false, "skipped")?;
                }
                TerminatorKind::Call {
                    target,
                    return_address,
                } => {
                    write!(f, "call ")?;
                    write_exit_target(f, target)?;
                    write!(f, ", return v{}", return_address.index())?;
                }
                TerminatorKind::Exit { reason, target } => {
                    write!(f, "exit {reason:?}")?;
                    write_exit_target(f, target)?;
                }
            }
            write_exit_state(self.superblock, f, block_id)?;
            writeln!(f)?;
        }
        writeln!(f, "}}")
    }
}

fn write_exit_state(
    superblock: &SuperBlock,
    f: &mut fmt::Formatter<'_>,
    block: crate::BlockId,
) -> fmt::Result {
    let writes = superblock.exit_state(block);
    if writes.is_empty() {
        return Ok(());
    }
    write!(f, ", exit_state={{")?;
    for (index, write) in writes.iter().enumerate() {
        if index != 0 {
            write!(f, ", ")?;
        }
        write!(f, "{:?}:v{}", write.slot(), write.value().index())?;
    }
    write!(f, "}}")
}

fn write_branch_flags(
    superblock: &SuperBlock,
    f: &mut fmt::Formatter<'_>,
    block: crate::BlockId,
    taken: bool,
    label: &str,
) -> fmt::Result {
    let mut flags = superblock.branch_flags(block, taken).peekable();
    if flags.peek().is_none() {
        return Ok(());
    }
    write!(f, ", {label}_flags={{")?;
    for (index, (flag, source)) in flags.enumerate() {
        if index != 0 {
            write!(f, ", ")?;
        }
        write!(f, "{flag:?}:")?;
        match source {
            FlagValue::Value(value) => write!(f, "v{}", value.index())?,
            FlagValue::Xor { lhs, rhs } => {
                write!(f, "xor(v{}, v{})", lhs.index(), rhs.index())?;
            }
            FlagValue::Arithmetic {
                operation,
                lhs,
                rhs,
            } => {
                write!(f, "{operation:?}(v{}, v{})", lhs.index(), rhs.index())?;
            }
        }
    }
    write!(f, "}}")
}

fn write_exit_target(f: &mut fmt::Formatter<'_>, target: ExitTarget) -> fmt::Result {
    match target {
        ExitTarget::None => Ok(()),
        ExitTarget::Guest(target) => write!(f, " {target:#x}"),
        ExitTarget::Value(value) => write!(f, " v{}", value.index()),
    }
}

fn write_instruction(
    superblock: &SuperBlock,
    f: &mut fmt::Formatter<'_>,
    inst: InstId,
    show_id: bool,
) -> fmt::Result {
    let Some(instruction) = superblock.instruction(inst).copied() else {
        return Err(fmt::Error);
    };
    write!(f, "    ")?;
    if show_id {
        write!(f, "i{}: ", inst.index())?;
    }
    for index in 0..instruction.result_count() as usize {
        if index != 0 {
            write!(f, ", ")?;
        }
        let Some(value) = ValueId::from_index(instruction.result_start() as usize + index) else {
            return Err(fmt::Error);
        };
        write_value(superblock, f, value)?;
    }
    if instruction.result_count() != 0 {
        write!(f, " = ")?;
    }
    write!(f, "{}", instruction.opcode().name())?;
    if let Some(operands) = superblock.operands(inst) {
        for &operand in operands {
            write!(f, " v{}", operand.index())?;
        }
    }
    if instruction.aux() != 0 {
        write!(f, " [{:#x}]", instruction.aux())?;
    }
    if let Some(source) = instruction
        .source()
        .and_then(|source| superblock.source(source))
    {
        write!(f, " ; {:#x}", source.ip())?;
    }
    if let Some(recovery) = superblock.recovery_flags(inst) {
        write!(f, " recovery={recovery:?}")?;
    }
    if !superblock.recovery_values(inst).is_empty() {
        write!(f, " state={:?}", superblock.recovery_values(inst))?;
    }
    writeln!(f)
}

fn write_value(superblock: &SuperBlock, f: &mut fmt::Formatter<'_>, value: ValueId) -> fmt::Result {
    let Some(record) = superblock.value(value) else {
        return Err(fmt::Error);
    };
    write!(f, "v{}:{:?}", value.index(), record.ty())
}

fn write_edge(_superblock: &SuperBlock, f: &mut fmt::Formatter<'_>, edge: Edge) -> fmt::Result {
    write!(f, "b{}", edge.block().index())
}

fn write_branch_target(
    superblock: &SuperBlock,
    f: &mut fmt::Formatter<'_>,
    target: BranchTarget,
) -> fmt::Result {
    match target {
        BranchTarget::Block(edge) => write_edge(superblock, f, edge),
        BranchTarget::Exit { reason, target } => {
            write!(f, "exit {reason:?}")?;
            match target {
                ExitTarget::None => Ok(()),
                ExitTarget::Guest(rip) => write!(f, " {rip:#x}"),
                ExitTarget::Value(value) => write!(f, " v{}", value.index()),
            }
        }
    }
}

impl SuperBlock {
    #[must_use]
    pub const fn display(&self) -> SuperBlockDisplay<'_> {
        SuperBlockDisplay::new(self)
    }

    #[must_use]
    pub const fn display_with_ids(&self) -> SuperBlockDisplay<'_> {
        SuperBlockDisplay::with_instruction_ids(self)
    }
}
