use alloc::vec::Vec;

use aarch64_asm::{BranchRelocKind, enc, jit, patch_relocation};
use aarch64_ir::{
    BlockId, BranchTarget, Edge, ExitReason, ExitTarget, MemoryOffset, MemoryOperand,
    NzcvCondition, Opcode, Terminator, TerminatorKind,
};

use crate::{Gpr, GprClass, RegisterSet};

use super::super::allocation::Location;
use super::super::condition::Cond;
use super::super::output::CompiledBlockEntry;
use super::super::scratch::BufferPool;
use super::super::selection::{
    BitSlice, constant_compare, constant_slice_value, upper_bits_are_zero, zero_test,
};
use super::super::{CompileError, CompiledExit, CompiledExitTarget, LoweringSite, StateBindings};
use super::Emitter;
use super::copies::ParallelCopy;
use super::flags;
use super::integer::{Scratch, emit_spill_load};
use super::state;

const NO_OFFSET: u32 = u32::MAX;

#[inline]
fn encode_offset(pos: usize) -> Result<u32, CompileError> {
    u32::try_from(pos)
        .ok()
        .filter(|&offset| offset != NO_OFFSET)
        .ok_or(CompileError::CodeTooLarge)
}

#[inline]
fn decode_offset(table: &[u32], index: usize) -> Option<u32> {
    table
        .get(index)
        .copied()
        .filter(|&offset| offset != NO_OFFSET)
}

pub(super) struct ControlOutput {
    pub(super) exits: Vec<CompiledExit>,
    pub(super) block_entries: Vec<CompiledBlockEntry>,
}

pub(super) fn emit<B: StateBindings>(
    emitter: &mut Emitter<'_, '_>,
    bindings: &B,
    pool: &BufferPool,
) -> Result<ControlOutput, CompileError> {
    ControlEmitter::new(emitter, bindings, pool).emit_all()
}

struct ControlEmitter<'a, 'ir, 'code, 'bindings, 'pool, B> {
    emitter: &'a mut Emitter<'ir, 'code>,
    bindings: &'bindings B,
    pool: &'pool BufferPool,
    entry_prefix_offsets: Vec<u32>,
    block_offsets: Vec<u32>,
    poll_offsets: Vec<u32>,
    edge_stub_offsets: Vec<u32>,
    exit_stub_offsets: Vec<u32>,
    edge_stubs: Vec<EdgeStub>,
    exit_stubs: Vec<ExitStub>,
    fixups: Vec<Fixup>,
    exits: Vec<CompiledExit>,
}

impl<B> Drop for ControlEmitter<'_, '_, '_, '_, '_, B> {
    fn drop(&mut self) {
        self.pool
            .give_positions(core::mem::take(&mut self.entry_prefix_offsets));
        self.pool
            .give_positions(core::mem::take(&mut self.block_offsets));
        self.pool
            .give_positions(core::mem::take(&mut self.poll_offsets));
        self.pool
            .give_positions(core::mem::take(&mut self.edge_stub_offsets));
        self.pool
            .give_positions(core::mem::take(&mut self.exit_stub_offsets));
        self.pool
            .give_edge_stubs(core::mem::take(&mut self.edge_stubs));
        self.pool
            .give_exit_stubs(core::mem::take(&mut self.exit_stubs));
        self.pool.give_fixups(core::mem::take(&mut self.fixups));
    }
}

impl<'a, 'ir, 'code, 'bindings, 'pool, B: StateBindings>
    ControlEmitter<'a, 'ir, 'code, 'bindings, 'pool, B>
{
    fn new(
        emitter: &'a mut Emitter<'ir, 'code>,
        bindings: &'bindings B,
        pool: &'pool BufferPool,
    ) -> Self {
        let block_count = emitter.superblock.blocks().count();
        let mut entry_prefix_offsets = pool.take_positions();
        entry_prefix_offsets.resize(block_count, NO_OFFSET);
        let mut block_offsets = pool.take_positions();
        block_offsets.resize(block_count, NO_OFFSET);
        let mut poll_offsets = pool.take_positions();
        poll_offsets.resize(block_count, NO_OFFSET);
        Self {
            entry_prefix_offsets,
            block_offsets,
            poll_offsets,
            edge_stub_offsets: pool.take_positions(),
            exit_stub_offsets: pool.take_positions(),
            edge_stubs: pool.take_edge_stubs(),
            exit_stubs: pool.take_exit_stubs(),
            fixups: pool.take_fixups(),
            exits: Vec::new(),
            emitter,
            bindings,
            pool,
        }
    }

    fn emit_all(mut self) -> Result<ControlOutput, CompileError> {
        self.emit_blocks()?;
        self.emit_edge_stubs()?;
        self.emit_exit_stubs()?;
        let block_entries = self.emit_runtime_entries()?;
        self.resolve_fixups()?;
        Ok(ControlOutput {
            exits: core::mem::take(&mut self.exits),
            block_entries,
        })
    }

    fn emit_runtime_entries(&mut self) -> Result<Vec<CompiledBlockEntry>, CompileError> {
        let mut entries = Vec::new();
        let primary = self.emitter.superblock.primary_block();
        let block_count = self.emitter.layout.blocks().len();
        for index in 0..block_count {
            let block = self.emitter.layout.blocks()[index];
            if block == primary {
                continue;
            }
            let Some(source) = self
                .emitter
                .superblock
                .block(block)
                .and_then(aarch64_ir::Block::entry_source)
            else {
                continue;
            };
            let guest_ip = self
                .emitter
                .superblock
                .source(source)
                .map(aarch64_ir::GuestSource::ip)
                .ok_or(CompileError::InvalidBlock(block))?;
            let word_offset = decode_offset(&self.poll_offsets, block.index())
                .or_else(|| decode_offset(&self.block_offsets, block.index()))
                .ok_or(CompileError::CodeTooLarge)?;
            let prefix_word_offset =
                decode_offset(&self.entry_prefix_offsets, block.index()).unwrap_or(word_offset);
            entries.push(CompiledBlockEntry::new(
                guest_ip,
                prefix_word_offset,
                word_offset,
            ));
        }
        Ok(entries)
    }

    fn emit_blocks(&mut self) -> Result<(), CompileError> {
        let block_count = self.emitter.layout.blocks().len();
        let entry = self.emitter.superblock.entry();
        if self.emitter.layout.blocks().first().copied() != Some(entry) {
            self.reserve(Branch::Always, Label::Block(entry))?;
        }
        for layout_index in 0..block_count {
            let block = self.emitter.layout.blocks()[layout_index];
            self.emitter.prepare_block(block)?;
            self.emit_entry_prefix(block)?;
            let polled = self.emit_interrupt_poll(block)?;
            if polled {
                self.poll_offsets[block.index()] = self.block_offsets[block.index()];
            }
            self.block_offsets[block.index()] = encode_offset(self.emitter.writer.pos())?;
            super::emit_block_instructions(
                self.emitter,
                self.bindings,
                block,
                usize::from(polled),
            )?;
            let next = self.emitter.layout.blocks().get(layout_index + 1).copied();
            self.emit_terminator(block, next)?;
        }
        Ok(())
    }

    fn emit_entry_prefix(&mut self, block: BlockId) -> Result<(), CompileError> {
        if block == self.emitter.superblock.primary_block()
            || self
                .emitter
                .superblock
                .block(block)
                .and_then(aarch64_ir::Block::entry_source)
                .is_none()
        {
            return Ok(());
        }
        self.entry_prefix_offsets[block.index()] = encode_offset(self.emitter.writer.pos())?;
        for _ in 0..self.emitter.config.block_entry_words() {
            self.emitter.writer.emit_word(enc::nop())?;
        }
        Ok(())
    }

    fn emit_interrupt_poll(&mut self, block: BlockId) -> Result<bool, CompileError> {
        let first = self
            .emitter
            .layout
            .instructions(block)
            .and_then(|mut instructions| instructions.next())
            .and_then(|(position, inst)| {
                self.emitter
                    .superblock
                    .instruction(inst)
                    .copied()
                    .map(|instruction| (position, inst, instruction))
            });
        let Some((position, inst, instruction)) = first else {
            return Ok(false);
        };
        if instruction.opcode() != Opcode::InterruptPoll {
            return Ok(false);
        }
        self.block_offsets[block.index()] = encode_offset(self.emitter.writer.pos())?;
        super::emit_instruction(
            self.emitter,
            self.bindings,
            position,
            inst,
            instruction,
            None,
        )?;
        Ok(true)
    }

    fn emit_terminator(
        &mut self,
        block: BlockId,
        next: Option<BlockId>,
    ) -> Result<(), CompileError> {
        let terminator = self
            .emitter
            .superblock
            .block(block)
            .and_then(|record| record.terminator())
            .ok_or(CompileError::InvalidBlock(block))?;
        self.emitter.enter_terminator();
        self.emitter.mark_source(terminator.source())?;
        let result = match terminator.kind() {
            TerminatorKind::Jump(edge) => self.emit_edge(edge, next),
            TerminatorKind::Branch {
                condition,
                taken,
                skipped,
            } => self.emit_branch(block, terminator, condition, taken, skipped, next),
            TerminatorKind::Call {
                target,
                return_address,
            } => self.emit_exit(
                block,
                terminator,
                ExitReason::Call,
                target,
                Some(return_address),
            ),
            TerminatorKind::Exit { reason, target } => {
                self.emit_exit(block, terminator, reason, target, None)
            }
        };
        result.map_err(|error| error.at(LoweringSite::Terminator(block)))
    }

    fn emit_edge(&mut self, edge: Edge, next: Option<BlockId>) -> Result<(), CompileError> {
        if next != Some(edge.block()) || self.requires_entry_branch(edge.block()) {
            self.reserve(Branch::Always, self.edge_label(edge.block()))?;
        }
        Ok(())
    }

    fn emit_branch(
        &mut self,
        block: BlockId,
        terminator: Terminator,
        condition: aarch64_ir::BranchCondition,
        taken: BranchTarget,
        skipped: BranchTarget,
        next: Option<BlockId>,
    ) -> Result<(), CompileError> {
        let branch = match condition {
            aarch64_ir::BranchCondition::Value(value) => {
                if let Some(constant) = constant_slice_value(self.emitter.superblock, value) {
                    let taken_branch = constant != 0;
                    return self.emit_constant_target(
                        block,
                        taken_branch,
                        terminator,
                        if taken_branch { taken } else { skipped },
                        next,
                    );
                }
                Branch::NonZero(
                    self.branch_test(BitSlice::direct(self.emitter.superblock, value)?)?,
                )
            }
            aarch64_ir::BranchCondition::Constant(value) => {
                return self.emit_constant_target(
                    block,
                    value,
                    terminator,
                    if value { taken } else { skipped },
                    next,
                );
            }
            aarch64_ir::BranchCondition::Compare {
                lhs,
                rhs,
                condition,
            } => {
                if let Some(value) = constant_compare(self.emitter.superblock, lhs, rhs, condition)
                {
                    return self.emit_constant_target(
                        block,
                        value,
                        terminator,
                        if value { taken } else { skipped },
                        next,
                    );
                }
                self.emit_compare_branch(lhs, rhs, condition)?
            }
            aarch64_ir::BranchCondition::Nzcv(condition) => {
                Branch::Conditional(Cond::from_nzcv(condition))
            }
        };
        match (taken, skipped) {
            (BranchTarget::Block(taken), BranchTarget::Block(skipped)) => {
                self.emit_block_branch(block, branch, taken, skipped, next)
            }
            _ => self.emit_exit_branch(block, terminator, branch, taken, skipped, next),
        }
    }

    fn emit_compare_branch(
        &mut self,
        lhs: aarch64_ir::ValueId,
        rhs: aarch64_ir::ValueId,
        condition: NzcvCondition,
    ) -> Result<Branch, CompileError> {
        if let Some(slice) = zero_test(self.emitter.superblock, lhs, rhs, condition)? {
            let test = self.branch_test(slice)?;
            return Ok(match condition {
                NzcvCondition::Equal => Branch::Zero(test),
                NzcvCondition::NotEqual => Branch::NonZero(test),
                _ => unreachable!("only equality conditions form a zero test"),
            });
        }

        let scratch = Scratch::new(self.emitter.config.gprs.scratch);
        let cond = Cond::from_nzcv(condition);
        flags::emit_compare(self.emitter, scratch, lhs, rhs, cond)?;
        Ok(Branch::Conditional(cond))
    }

    fn emit_block_branch(
        &mut self,
        source: BlockId,
        branch: Branch,
        taken: Edge,
        skipped: Edge,
        next: Option<BlockId>,
    ) -> Result<(), CompileError> {
        let (branch, target, fallthrough, fallthrough_taken) = if next == Some(taken.block()) {
            (branch.inverted(), skipped, taken, true)
        } else {
            (branch, taken, skipped, false)
        };
        let target_taken = !fallthrough_taken;
        let target = self.branch_edge_label(source, target_taken, target.block());
        self.reserve(branch, target)?;
        state::write_branch_flags(self.emitter, source, fallthrough_taken)?;
        self.emit_edge(fallthrough, next)
    }

    fn branch_edge_label(&mut self, source: BlockId, taken: bool, target: BlockId) -> Label {
        if self
            .emitter
            .superblock
            .branch_flags(source, taken)
            .next()
            .is_none()
        {
            return self.edge_label(target);
        }
        let id = EdgeStubId(self.edge_stubs.len());
        self.edge_stubs.push(EdgeStub {
            source,
            taken,
            target,
        });
        Label::EdgeStub(id)
    }

    fn edge_label(&self, block: BlockId) -> Label {
        // Forward edges are resolved before the target's poll offset exists.
        if self.has_interrupt_poll(block) {
            Label::Poll(block)
        } else {
            Label::Block(block)
        }
    }

    fn has_interrupt_poll(&self, block: BlockId) -> bool {
        self.emitter
            .layout
            .instructions(block)
            .and_then(|mut instructions| instructions.next())
            .and_then(|(_, inst)| self.emitter.superblock.instruction(inst))
            .is_some_and(|instruction| instruction.opcode() == Opcode::InterruptPoll)
    }

    /// A fallthrough runs a target's poll, which starts where the previous
    /// block ends; only a patchable external entry prefix needs a branch.
    fn requires_entry_branch(&self, block: BlockId) -> bool {
        self.emitter.config.block_entry_words() != 0
            && block != self.emitter.superblock.primary_block()
            && self
                .emitter
                .superblock
                .block(block)
                .and_then(aarch64_ir::Block::entry_source)
                .is_some()
    }

    fn emit_constant_target(
        &mut self,
        block: BlockId,
        taken: bool,
        terminator: Terminator,
        target: BranchTarget,
        next: Option<BlockId>,
    ) -> Result<(), CompileError> {
        state::write_branch_flags(self.emitter, block, taken)?;
        match target {
            BranchTarget::Block(edge) => self.emit_edge(edge, next),
            BranchTarget::Exit { reason, target } => {
                state::write_exit_state(self.emitter, self.bindings, block)?;
                if terminator.exit_carry_inverted() {
                    let mut scratch = super::Scratch::new(self.emitter.config.gprs.scratch);
                    flags::emit_carry_invert(self.emitter, &mut scratch)?;
                }
                self.emit_exit(block, terminator, reason, target, None)
            }
        }
    }

    fn emit_exit_branch(
        &mut self,
        block: BlockId,
        terminator: Terminator,
        branch: Branch,
        taken: BranchTarget,
        skipped: BranchTarget,
        next: Option<BlockId>,
    ) -> Result<(), CompileError> {
        match (taken, skipped) {
            (BranchTarget::Exit { reason, target }, BranchTarget::Block(edge)) => {
                if self.edge_requires_branch(edge, next)
                    && self
                        .emitter
                        .superblock
                        .branch_flags(block, false)
                        .next()
                        .is_none()
                {
                    return self.emit_local_branch_with_fallthrough_exit(
                        block,
                        terminator,
                        branch.inverted(),
                        edge,
                        true,
                        reason,
                        target,
                    );
                }
                let label = self.exit_label(block, true, terminator, reason, target, true);
                self.reserve(branch, label)?;
                self.emit_edge(edge, next)
            }
            (BranchTarget::Block(edge), BranchTarget::Exit { reason, target }) => {
                if self.edge_requires_branch(edge, next)
                    && self
                        .emitter
                        .superblock
                        .branch_flags(block, true)
                        .next()
                        .is_none()
                {
                    return self.emit_local_branch_with_fallthrough_exit(
                        block, terminator, branch, edge, false, reason, target,
                    );
                }
                let label = self.exit_label(block, false, terminator, reason, target, true);
                self.reserve(branch.inverted(), label)?;
                self.emit_edge(edge, next)
            }
            (
                BranchTarget::Exit {
                    reason: taken_reason,
                    target: taken_target,
                },
                BranchTarget::Exit {
                    reason: skipped_reason,
                    target: skipped_target,
                },
            ) => {
                let state_published = matches!(branch, Branch::Conditional(_))
                    && matches!(taken_target, ExitTarget::None | ExitTarget::Guest(_))
                    && matches!(skipped_target, ExitTarget::None | ExitTarget::Guest(_))
                    && self
                        .emitter
                        .superblock
                        .branch_flags(block, true)
                        .next()
                        .is_none()
                    && self
                        .emitter
                        .superblock
                        .branch_flags(block, false)
                        .next()
                        .is_none();
                if state_published {
                    // Register and memory state copies preserve NZCV, so static exits
                    // can share them before selecting the target-specific stub.
                    state::write_exit_state(self.emitter, self.bindings, block)?;
                    let taken =
                        self.exit_label(block, true, terminator, taken_reason, taken_target, false);
                    self.reserve(branch, taken)?;
                    if terminator.exit_carry_inverted() {
                        let mut scratch = super::Scratch::new(self.emitter.config.gprs.scratch);
                        flags::emit_carry_invert(self.emitter, &mut scratch)?;
                    }
                    return self.emit_exit(block, terminator, skipped_reason, skipped_target, None);
                }
                let taken = self.exit_label(
                    block,
                    true,
                    terminator,
                    taken_reason,
                    taken_target,
                    !state_published,
                );
                let skipped = self.exit_label(
                    block,
                    false,
                    terminator,
                    skipped_reason,
                    skipped_target,
                    !state_published,
                );
                self.reserve(branch, taken)?;
                self.reserve(Branch::Always, skipped)
            }
            (BranchTarget::Block(_), BranchTarget::Block(_)) => unreachable!(),
        }
    }

    fn edge_requires_branch(&self, edge: Edge, next: Option<BlockId>) -> bool {
        next != Some(edge.block()) || self.requires_entry_branch(edge.block())
    }

    fn emit_local_branch_with_fallthrough_exit(
        &mut self,
        block: BlockId,
        terminator: Terminator,
        branch: Branch,
        edge: Edge,
        exit_taken: bool,
        reason: ExitReason,
        target: ExitTarget,
    ) -> Result<(), CompileError> {
        self.reserve(branch, self.edge_label(edge.block()))?;
        state::write_branch_flags(self.emitter, block, exit_taken)?;
        state::write_exit_state(self.emitter, self.bindings, block)?;
        if terminator.exit_carry_inverted() {
            let mut scratch = super::Scratch::new(self.emitter.config.gprs.scratch);
            flags::emit_carry_invert(self.emitter, &mut scratch)?;
        }
        self.emit_exit(block, terminator, reason, target, None)
    }

    fn exit_label(
        &mut self,
        source: BlockId,
        taken: bool,
        terminator: Terminator,
        reason: ExitReason,
        target: ExitTarget,
        write_state: bool,
    ) -> Label {
        let id = ExitStubId(self.exit_stubs.len());
        self.exit_stubs.push(ExitStub {
            source,
            taken,
            terminator,
            reason,
            target,
            write_state,
        });
        Label::ExitStub(id)
    }

    fn branch_test(&mut self, slice: BitSlice) -> Result<BranchTest, CompileError> {
        let value = slice.value();
        let ty = self
            .emitter
            .superblock
            .value(value)
            .map(|record| record.ty())
            .ok_or(CompileError::InvalidValue(value))?;
        let (register, from_scratch) = match self.emitter.location(value) {
            Some(Location::Gpr(register)) => (register, false),
            Some(Location::Spill(slot)) => {
                let mut scratch = self.emitter.config.gprs.scratch;
                let register = scratch
                    .take_first()
                    .ok_or_else(CompileError::insufficient_scratch)?;
                emit_spill_load(
                    &mut self.emitter.writer,
                    self.emitter.config.spill_offset,
                    register,
                    slot,
                )?;
                (register, true)
            }
            Some(Location::Vector(_)) => return Err(CompileError::UnsupportedType(ty)),
            None => match super::integer::immediate(self.emitter.superblock, value) {
                Some(raw) => {
                    let mut scratch = self.emitter.config.gprs.scratch;
                    let register = scratch
                        .take_first()
                        .ok_or_else(CompileError::insufficient_scratch)?;
                    let width = super::integer::width(ty)?;
                    super::integer::emit_constant(&mut self.emitter.writer, width, register, raw)?;
                    (register, true)
                }
                None => return Err(CompileError::InvalidValue(value)),
            },
        };
        let value_bits = ty.bit_width().unwrap_or(32) as u8;
        let direct = slice.lsb() == 0
            && (slice.bits() == value_bits
                || matches!(slice.bits(), 32 | 64)
                || (value_bits <= 32
                    && upper_bits_are_zero(self.emitter.superblock, value, slice.bits())?));
        let wide = if direct {
            slice.bits() > 32
        } else {
            slice.end() > 32
        };
        if direct {
            return Ok(BranchTest { register, wide });
        }
        let masked = if from_scratch {
            register
        } else {
            let mut scratch = self.emitter.config.gprs.scratch;
            scratch
                .take_first()
                .ok_or_else(CompileError::insufficient_scratch)?
        };
        let mask = ((!0_u64 >> (64 - slice.bits())) << slice.lsb()) as i64;
        if wide {
            jit!(&mut self.emitter.writer; and X(masked.index()), X(register.index()), mask)?;
        } else {
            jit!(&mut self.emitter.writer; and W(masked.index()), W(register.index()), mask)?;
        }
        Ok(BranchTest {
            register: masked,
            wide,
        })
    }

    fn emit_exit(
        &mut self,
        block: BlockId,
        terminator: Terminator,
        reason: aarch64_ir::ExitReason,
        target: ExitTarget,
        return_address: Option<aarch64_ir::ValueId>,
    ) -> Result<(), CompileError> {
        let callret_prediction = reason == aarch64_ir::ExitReason::Return
            && !self.return_target_was_exchanged(block, target);
        let mut copies = ParallelCopy::new();
        let (target, target_register) = match target {
            ExitTarget::None => (CompiledExitTarget::None, None),
            ExitTarget::Guest(rip) => (CompiledExitTarget::Guest(rip), None),
            ExitTarget::Value(value) => {
                let stored = self.emitter.storage(value);
                let register = match self.emitter.location(stored) {
                    Some(Location::Gpr(register)) if !copies.writes_gpr(register) => register,
                    Some(Location::Gpr(_) | Location::Spill(_) | Location::Vector(_)) | None => {
                        let register = self.emitter.config.result;
                        copies.push(self.emitter, Location::Gpr(register), value)?;
                        register
                    }
                };
                (CompiledExitTarget::Register(register), Some(register))
            }
        };
        let return_address = return_address
            .map(|value| self.call_return_register(&mut copies, value, target_register))
            .transpose()?;
        let copy_scratch = self.exit_scratch(&copies, target_register)?;
        copies.emit_with_gpr_scratch(self.emitter, copy_scratch)?;

        let word_offset =
            u32::try_from(self.emitter.writer.pos()).map_err(|_| CompileError::CodeTooLarge)?;
        jit!(&mut self.emitter.writer; ret)?;
        let patch_words = match (reason, target) {
            (aarch64_ir::ExitReason::Indirect, CompiledExitTarget::Register(_)) => {
                self.emitter.config.indirect_exit_patch_words
            }
            (aarch64_ir::ExitReason::Call, CompiledExitTarget::Register(_)) => {
                self.emitter.config.call_exit_patch_words
            }
            (aarch64_ir::ExitReason::Call, CompiledExitTarget::Guest(_)) => {
                self.emitter.config.direct_call_exit_patch_words
            }
            (aarch64_ir::ExitReason::Return, _) if callret_prediction => {
                self.emitter.config.return_exit_patch_words
            }
            _ => 1,
        };
        for _ in 1..patch_words {
            self.emitter.writer.emit_word(enc::nop())?;
        }
        let guest_ip = terminator
            .source()
            .and_then(|source| self.emitter.superblock.source(source))
            .map(|source| source.ip());
        self.exits.push(CompiledExit {
            word_offset,
            patch_words,
            guest_ip,
            reason,
            target,
            return_address,
            callret_prediction,
        });
        Ok(())
    }

    fn return_target_was_exchanged(&self, block: BlockId, target: ExitTarget) -> bool {
        let ExitTarget::Value(target) = target else {
            return false;
        };
        let ir = self.emitter.superblock;
        let target = ir.resolve_alias(target).unwrap_or(target);
        let Some((pop, result)) = ir.defining_instruction(target) else {
            return false;
        };
        if result != 1
            || ir
                .instruction(pop)
                .is_none_or(|inst| inst.opcode() != Opcode::Pop)
        {
            return false;
        }
        let Some([return_address]) = ir.operands(pop) else {
            return false;
        };
        let return_address = ir.resolve_alias(*return_address).unwrap_or(*return_address);
        let Some(instructions) = ir.block_instructions(block) else {
            return false;
        };
        for inst in instructions {
            if inst == pop {
                break;
            }
            let Some(instruction) = ir.instruction(inst) else {
                continue;
            };
            if instruction.opcode() != Opcode::AtomicExchangeMem
                || MemoryOperand::decode(instruction.aux()).is_none_or(|memory| {
                    !matches!(
                        memory.offset(),
                        MemoryOffset::Base | MemoryOffset::Scaled(0) | MemoryOffset::Unscaled(0)
                    )
                })
            {
                continue;
            }
            let Some([_, base, _]) = ir.operands(inst) else {
                continue;
            };
            if ir.resolve_alias(*base).unwrap_or(*base) == return_address {
                return true;
            }
        }
        false
    }

    fn call_return_register(
        &self,
        copies: &mut ParallelCopy,
        value: aarch64_ir::ValueId,
        target: Option<Gpr>,
    ) -> Result<Gpr, CompileError> {
        let stored = self.emitter.storage(value);
        let reserved = target.map_or(RegisterSet::EMPTY, |target| RegisterSet::EMPTY.with(target));
        if let Some(Location::Gpr(register)) = self.emitter.location(stored)
            && !reserved.contains(register)
            && !copies.writes_gpr(register)
        {
            return Ok(register);
        }

        let sources = copies.gpr_sources();
        let result = self.emitter.config.result;
        let register = if !reserved.contains(result)
            && !sources.contains(result)
            && !copies.writes_gpr(result)
        {
            result
        } else {
            let mut candidates = self
                .emitter
                .config
                .gprs
                .allocatable
                .difference(reserved.union(sources));
            loop {
                let register = candidates
                    .take_first()
                    .ok_or_else(CompileError::insufficient_scratch)?;
                if !copies.writes_gpr(register) {
                    break register;
                }
            }
        };
        copies.push(self.emitter, Location::Gpr(register), value)?;
        Ok(register)
    }

    fn exit_scratch(
        &self,
        copies: &ParallelCopy,
        target: Option<Gpr>,
    ) -> Result<RegisterSet<GprClass>, CompileError> {
        let mut protected = copies.gpr_sources();
        if let Some(target) = target {
            protected = protected.with(target);
        }
        Ok(self
            .emitter
            .config
            .gprs
            .scratch
            .union(self.emitter.config.gprs.allocatable.difference(protected)))
    }

    fn emit_exit_stubs(&mut self) -> Result<(), CompileError> {
        let stubs = core::mem::take(&mut self.exit_stubs);
        self.exit_stub_offsets.resize(stubs.len(), NO_OFFSET);
        for (index, stub) in stubs.into_iter().enumerate() {
            self.emitter.enter_block(stub.source);
            self.exit_stub_offsets[index] = encode_offset(self.emitter.writer.pos())?;
            self.emitter.mark_source(stub.terminator.source())?;
            state::write_branch_flags(self.emitter, stub.source, stub.taken)?;
            if stub.write_state {
                state::write_exit_state(self.emitter, self.bindings, stub.source)?;
            }
            if stub.terminator.exit_carry_inverted() {
                let mut scratch = super::Scratch::new(self.emitter.config.gprs.scratch);
                flags::emit_carry_invert(self.emitter, &mut scratch)?;
            }
            self.emit_exit(stub.source, stub.terminator, stub.reason, stub.target, None)
                .map_err(|error| error.at(LoweringSite::Terminator(stub.source)))?;
        }
        Ok(())
    }

    fn emit_edge_stubs(&mut self) -> Result<(), CompileError> {
        let stubs = core::mem::take(&mut self.edge_stubs);
        self.edge_stub_offsets.resize(stubs.len(), NO_OFFSET);
        for (index, stub) in stubs.into_iter().enumerate() {
            self.emitter.enter_block(stub.source);
            self.edge_stub_offsets[index] = encode_offset(self.emitter.writer.pos())?;
            let source = self
                .emitter
                .superblock
                .block(stub.source)
                .and_then(aarch64_ir::Block::terminator)
                .and_then(Terminator::source);
            self.emitter.mark_source(source)?;
            state::write_branch_flags(self.emitter, stub.source, stub.taken)?;
            self.reserve(Branch::Always, self.edge_label(stub.target))?;
        }
        Ok(())
    }

    fn reserve(&mut self, branch: Branch, target: Label) -> Result<(), CompileError> {
        let (from, kind) = match branch {
            Branch::Always => {
                let from = self.emitter.writer.pos();
                self.emitter.writer.emit_word(enc::b(0))?;
                (from, BranchRelocKind::B26)
            }
            Branch::NonZero(test) => {
                let from = self.emitter.writer.pos();
                self.emitter.writer.emit_word(enc::cbnz(
                    u32::from(test.wide),
                    u32::from(test.register.index()),
                    0,
                ))?;
                (from, BranchRelocKind::Cbz19)
            }
            Branch::Zero(test) => {
                let from = self.emitter.writer.pos();
                self.emitter.writer.emit_word(enc::cbz(
                    u32::from(test.wide),
                    u32::from(test.register.index()),
                    0,
                ))?;
                (from, BranchRelocKind::Cbz19)
            }
            Branch::Conditional(condition) => {
                let from = self.emitter.writer.pos();
                self.emitter
                    .writer
                    .emit_word(enc::b_cond(u32::from(condition as u8), 0))?;
                (from, BranchRelocKind::BCond19)
            }
        };
        self.fixups.push(Fixup { from, target, kind });
        Ok(())
    }

    fn resolve_fixups(&mut self) -> Result<(), CompileError> {
        let fixups = core::mem::take(&mut self.fixups);
        for fixup in fixups {
            let target = match fixup.target {
                Label::Block(block) => decode_offset(&self.block_offsets, block.index()),
                Label::Poll(block) => decode_offset(&self.poll_offsets, block.index()),
                Label::EdgeStub(id) => decode_offset(&self.edge_stub_offsets, id.0),
                Label::ExitStub(id) => decode_offset(&self.exit_stub_offsets, id.0),
            }
            .map(|offset| offset as usize)
            .ok_or(CompileError::InvalidBlock(self.emitter.superblock.entry()))?;
            patch_relocation(&mut self.emitter.writer, fixup.from, target, fixup.kind)?;
        }
        Ok(())
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct EdgeStub {
    source: BlockId,
    taken: bool,
    target: BlockId,
}

#[derive(Copy, Clone, Debug)]
struct EdgeStubId(usize);

#[derive(Copy, Clone, Debug)]
pub(crate) struct ExitStub {
    source: BlockId,
    taken: bool,
    terminator: Terminator,
    reason: ExitReason,
    target: ExitTarget,
    write_state: bool,
}

#[derive(Copy, Clone, Debug)]
struct ExitStubId(usize);

#[derive(Copy, Clone, Debug)]
pub(crate) struct Fixup {
    from: usize,
    target: Label,
    kind: BranchRelocKind,
}

#[derive(Copy, Clone, Debug)]
enum Label {
    Block(BlockId),
    Poll(BlockId),
    EdgeStub(EdgeStubId),
    ExitStub(ExitStubId),
}

#[derive(Copy, Clone)]
enum Branch {
    Always,
    NonZero(BranchTest),
    Zero(BranchTest),
    Conditional(Cond),
}

#[derive(Copy, Clone)]
struct BranchTest {
    register: Gpr,
    wide: bool,
}

impl Branch {
    fn inverted(self) -> Self {
        match self {
            Self::Always => unreachable!("unconditional branches cannot be inverted"),
            Self::NonZero(register) => Self::Zero(register),
            Self::Zero(register) => Self::NonZero(register),
            Self::Conditional(condition) => Self::Conditional(condition.inverted()),
        }
    }
}
