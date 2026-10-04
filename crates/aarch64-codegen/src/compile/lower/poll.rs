//! Cooperative interrupt polls.
//!
//! A poll runs at every entry and loop backedge. Its hot path is a doorbell
//! load and an untaken `cbnz`; the trap lives out of line after the block body
//! so a loop does not take a branch around it on every iteration.

use aarch64_asm::{BranchRelocKind, enc, jit, patch_relocation};
use aarch64_ir::{InstId, SourceId};

use super::super::output::CompiledRecoveryValue;
use super::{CompileError, Emitter, LowerCtx};

pub(super) struct PollTrap {
    inst: InstId,
    branch_word_offset: usize,
    statepoint_word_offset: u32,
    source: Option<SourceId>,
    trap: u16,
}

impl LowerCtx<'_, '_, '_> {
    pub(super) fn interrupt_poll(&mut self) -> Result<(), CompileError> {
        let poll = self
            .emitter
            .config
            .interrupt_poll
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let scratch = self.scratch.take()?.index();
        let state = self.emitter.config.state_base.index();
        let doorbell = i64::from(poll.doorbell().get());
        let trap = poll.trap();
        let poll_word_offset =
            u32::try_from(self.writer().pos()).map_err(|_| CompileError::CodeTooLarge)?;
        // Signal recovery resolves the trap through the statepoint recorded
        // for this poll. Without one the trap must stay at the poll itself.
        let has_statepoint = self
            .emitter
            .metadata
            .statepoints
            .last()
            .is_some_and(|point| point.word_offset() == poll_word_offset);
        jit!(self.writer(); ldr W(scratch), [X(state), #doorbell])?;
        if !has_statepoint {
            jit!(self.writer();
                cbz W(scratch), 2_i64;
                brk i64::from(trap)
            )?;
            return Ok(());
        }
        let branch_word_offset = self.writer().pos();
        self.writer()
            .emit_word(enc::cbnz(0, u32::from(scratch), 0))?;
        self.emitter.poll_traps.push(PollTrap {
            inst: self.inst,
            branch_word_offset,
            statepoint_word_offset: poll_word_offset,
            source: self.instruction.source(),
            trap,
        });
        Ok(())
    }
}

impl Emitter<'_, '_> {
    /// Emits each deferred poll trap with the guest view of its poll.
    pub(super) fn emit_poll_traps(&mut self) -> Result<(), CompileError> {
        for trap in core::mem::take(&mut self.poll_traps) {
            let trap_word_offset = self.writer.pos();
            let word_offset =
                u32::try_from(trap_word_offset).map_err(|_| CompileError::CodeTooLarge)?;
            self.mark_source(trap.source)?;
            let point = self
                .metadata
                .statepoints
                .iter()
                .copied()
                .find(|point| point.word_offset() == trap.statepoint_word_offset)
                .ok_or(CompileError::InvalidInstruction(trap.inst))?;
            let inherited = self
                .metadata
                .recovery_values
                .iter()
                .copied()
                .filter(|value| value.word_offset() == trap.statepoint_word_offset)
                .collect::<alloc::vec::Vec<_>>();
            self.metadata.statepoints.push(point.at(word_offset));
            self.metadata.recovery_values.extend(
                inherited.into_iter().map(|value| {
                    CompiledRecoveryValue::new(word_offset, value.slot(), value.value())
                }),
            );
            jit!(&mut self.writer; brk i64::from(trap.trap))?;
            patch_relocation(
                &mut self.writer,
                trap.branch_word_offset,
                trap_word_offset,
                BranchRelocKind::Cbz19,
            )?;
        }
        Ok(())
    }
}
