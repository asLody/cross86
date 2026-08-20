mod call;
mod control;
mod copies;
mod flags;
mod integer;
mod memory;
mod recovery;
mod state;
mod system;
mod vector;
mod x87;

pub(super) use call::emit_preserving_stub;

use alloc::{vec, vec::Vec};

use aarch64_asm::{CodeWriter, jit};
use aarch64_ir::{
    BlockId, BranchTarget, InstId, Instruction, OpProperties, Opcode, SuperBlock, TerminatorKind,
    ValueId, X87BinaryOp, X87PopCount, X87StackIndex, X87StoreOp,
};

use super::allocation::Allocation;
use super::layout::Layout;
use super::output::{
    CompiledAtomicSlowPath, CompiledBlockEntry, CompiledFault, CompiledFlags,
    CompiledRecoveryValue, CompiledStatepoint, CompiledTsoPatch, Emission, RecoveryImmediate,
};
use super::source_map::SourceMapBuilder;
use super::{
    CallClobbers, CompileConfig, CompileError, CompiledExit, LoweringSite, ScratchRequest,
    StateBindings,
};
use crate::{GprClass, Register, RegisterClass, RegisterSet, VectorClass, VectorRegister};

#[derive(Copy, Clone, Eq, PartialEq)]
pub(super) enum AllocationMode {
    Ready,
    BlockLocal,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum EmissionPoint {
    None,
    Block(BlockId),
    Instruction {
        block: BlockId,
        position: usize,
        inst: InstId,
    },
}

#[derive(Copy, Clone)]
struct NzcvInterval {
    end: usize,
    register: Register<GprClass>,
}

struct X87BinaryPair {
    instructions: Vec<(usize, InstId, Instruction)>,
    source: X87StackIndex,
    operations: [X87BinaryOp; 2],
}

struct X87CopyPopPair {
    instructions: Vec<(usize, InstId, Instruction)>,
    source: X87StackIndex,
}

#[derive(Copy, Clone)]
pub(super) struct X87LoopCache {
    source: VectorRegister,
    target: VectorRegister,
    source_index: X87StackIndex,
    target_index: X87StackIndex,
    poll: bool,
}

impl EmissionPoint {
    const fn block(self) -> Option<BlockId> {
        match self {
            Self::None => None,
            Self::Block(block) | Self::Instruction { block, .. } => Some(block),
        }
    }

    const fn instruction(self) -> Option<(usize, InstId)> {
        match self {
            Self::Instruction { position, inst, .. } => Some((position, inst)),
            Self::None | Self::Block(_) => None,
        }
    }
}

struct EmissionMetadata {
    faults: Vec<CompiledFault>,
    atomic_slow_paths: Vec<CompiledAtomicSlowPath>,
    tso_patches: Vec<CompiledTsoPatch>,
    statepoints: Vec<CompiledStatepoint>,
    recovery_values: Vec<CompiledRecoveryValue>,
    flag_recipes: Vec<CompiledFlags>,
    recovery_immediates: Vec<RecoveryImmediate>,
    source_map: SourceMapBuilder,
}

impl EmissionMetadata {
    fn new(superblock: &SuperBlock) -> Self {
        Self {
            faults: Vec::new(),
            atomic_slow_paths: Vec::new(),
            tso_patches: Vec::new(),
            statepoints: Vec::new(),
            recovery_values: Vec::new(),
            flag_recipes: Vec::new(),
            recovery_immediates: Vec::new(),
            source_map: SourceMapBuilder::with_capacity(
                superblock.mode(),
                superblock.source_count().min(16),
            ),
        }
    }

    fn finish(
        self,
        words: usize,
        literal_pool_offset: Option<u32>,
        block_entries: Vec<CompiledBlockEntry>,
        exits: Vec<CompiledExit>,
    ) -> Emission {
        Emission {
            words,
            literal_pool_offset,
            block_entries,
            exits,
            faults: self.faults,
            atomic_slow_paths: self.atomic_slow_paths,
            tso_patches: self.tso_patches,
            statepoints: self.statepoints,
            recovery_values: self.recovery_values,
            flag_recipes: self.flag_recipes,
            recovery_immediates: self.recovery_immediates,
            source_map: self.source_map.finish(),
        }
    }
}

pub(super) fn word_overhead(instruction: Instruction, call_clobbers: CallClobbers) -> usize {
    let lowering = match instruction.opcode() {
        Opcode::X87Push | Opcode::X87PushConstant | Opcode::X87LoadInteger => 48,
        Opcode::X87CopyPush => 52,
        Opcode::X87BinaryValue | Opcode::X87BinaryInteger | Opcode::X87StoreStack => 64,
        Opcode::X87CompareStack
        | Opcode::X87CompareValue
        | Opcode::X87CompareInteger
        | Opcode::X87StoreMemory
        | Opcode::X87StoreInteger
        | Opcode::X87Unary
        | Opcode::X87Test => 48,
        Opcode::X87ConditionalMove => 64,
        Opcode::X87Stack
            if aarch64_ir::X87StackOp::decode(instruction.aux()).is_some_and(|operation| {
                operation.action() == aarch64_ir::X87StackAction::Exchange
                    && operation.index() != aarch64_ir::X87StackIndex::TOP
            }) =>
        {
            64
        }
        Opcode::X87SetCondition
        | Opcode::X87Stack
        | Opcode::X87ClearTags
        | Opcode::X87ReadStack
        | Opcode::X87ReadStatus
        | Opcode::X87ReadTagWord
        | Opcode::X87WriteStatus
        | Opcode::X87WriteControl
        | Opcode::X87CheckExceptions
        | Opcode::X87ClearExceptions
        | Opcode::X87Initialize
        | Opcode::X87Complex => 16,
        Opcode::PackedStringCompareImplicit | Opcode::PackedStringCompareExplicit => 192,
        Opcode::AtomicAddMem
        | Opcode::AtomicSubMem
        | Opcode::AtomicAndMem
        | Opcode::AtomicOrMem
        | Opcode::AtomicXorMem
        | Opcode::AtomicNegMem
        | Opcode::AtomicExchangeMem
        | Opcode::AtomicCompareExchangeMem => 80,
        _ => 0,
    };
    let (native_calls, results) = match instruction.opcode() {
        Opcode::X87CopyPush => (2, 0),
        Opcode::X87Push
        | Opcode::X87PushConstant
        | Opcode::X87StoreStack
        | Opcode::X87StoreMemory
        | Opcode::X87LoadExtended
        | Opcode::X87LoadPackedBcd
        | Opcode::X87StoreExtended
        | Opcode::X87StorePackedBcd
        | Opcode::X87LoadEnvironment
        | Opcode::X87LoadInteger
        | Opcode::X87StoreInteger
        | Opcode::X87ConditionalMove
        | Opcode::X87Complex
        | Opcode::X87Unary => (1, 0),
        Opcode::X87Stack
            if aarch64_ir::X87StackOp::decode(instruction.aux()).is_some_and(|operation| {
                operation.action() == aarch64_ir::X87StackAction::Exchange
                    && operation.index() != aarch64_ir::X87StackIndex::TOP
            }) =>
        {
            (1, 0)
        }
        Opcode::LoadSegmentLimit => (1, 2),
        _ => (0, 0),
    };

    lowering + native_calls * call::CallFrame::maximum_words(call_clobbers, results)
}

pub(super) struct Emitter<'a, 'code> {
    superblock: &'a SuperBlock,
    layout: &'a Layout,
    allocation: &'a mut Allocation,
    config: CompileConfig,
    writer: CodeWriter<'code>,
    metadata: EmissionMetadata,
    atomic_fallbacks: Vec<memory::AtomicFallback>,
    x87_loop_caches: Vec<Option<X87LoopCache>>,
    x87_loop_offsets: Vec<Option<usize>>,
    point: EmissionPoint,
    allocation_mode: AllocationMode,
}

impl<'a, 'code> Emitter<'a, 'code> {
    pub(super) fn new(
        superblock: &'a SuperBlock,
        layout: &'a Layout,
        allocation: &'a mut Allocation,
        config: CompileConfig,
        code: &'code mut [u32],
        allocation_mode: AllocationMode,
    ) -> Self {
        Self {
            superblock,
            layout,
            allocation,
            config,
            writer: CodeWriter::with_literal_pool(code),
            metadata: EmissionMetadata::new(superblock),
            atomic_fallbacks: Vec::new(),
            x87_loop_caches: vec![None; superblock.blocks().count()],
            x87_loop_offsets: vec![None; superblock.blocks().count()],
            point: EmissionPoint::None,
            allocation_mode,
        }
    }

    pub(super) fn compile_value<B: StateBindings>(
        mut self,
        bindings: &B,
        root: ValueId,
    ) -> Result<Emission, CompileError> {
        for &block in self.layout.blocks() {
            self.prepare_block(block)?;
            emit_block_instructions(&mut self, bindings, block, 0)?;
        }
        self.emit_result(root)?;
        jit!(&mut self.writer; ret)?;
        let literal_pool_offset = self.flush_literal_pool()?;
        Ok(self.finish(Vec::new(), Vec::new(), literal_pool_offset))
    }

    #[inline(never)]
    pub(super) fn compile_superblock<B: StateBindings>(
        mut self,
        bindings: &B,
    ) -> Result<Emission, CompileError> {
        let control = control::emit(&mut self, bindings)?;
        self.emit_atomic_fallbacks()?;
        let literal_pool_offset = self.flush_literal_pool()?;
        Ok(self.finish(control.exits, control.block_entries, literal_pool_offset))
    }

    fn flush_literal_pool(&mut self) -> Result<Option<u32>, CompileError> {
        self.writer
            .flush_literal_pool()?
            .map(|offset| u32::try_from(offset).map_err(|_| CompileError::CodeTooLarge))
            .transpose()
    }

    fn finish(
        self,
        exits: Vec<CompiledExit>,
        block_entries: Vec<CompiledBlockEntry>,
        literal_pool_offset: Option<u32>,
    ) -> Emission {
        self.metadata
            .finish(self.writer.pos(), literal_pool_offset, block_entries, exits)
    }

    #[inline]
    fn mark_source(&mut self, source: Option<aarch64_ir::SourceId>) -> Result<(), CompileError> {
        if !self.config.source_map {
            return Ok(());
        }
        let Some(guest_ip) = source
            .and_then(|source| self.superblock.source(source))
            .map(aarch64_ir::GuestSource::ip)
        else {
            return Ok(());
        };
        if self.metadata.source_map.last_guest() == Some(guest_ip) {
            return Ok(());
        }
        let word_offset =
            u32::try_from(self.writer.pos()).map_err(|_| CompileError::CodeTooLarge)?;
        self.metadata
            .source_map
            .push(word_offset, guest_ip)
            .then_some(())
            .ok_or(CompileError::CodeTooLarge)
    }

    fn enter_block(&mut self, block: BlockId) {
        self.point = EmissionPoint::Block(block);
    }

    fn enter_instruction(&mut self, position: usize, inst: InstId) {
        let block = self
            .point
            .block()
            .unwrap_or_else(|| unreachable!("instructions are emitted within a block"));
        self.point = EmissionPoint::Instruction {
            block,
            position,
            inst,
        };
    }

    fn prepare_block(&mut self, block: BlockId) -> Result<(), CompileError> {
        if self.allocation_mode == AllocationMode::BlockLocal {
            self.allocation.allocate_block_local(
                self.superblock,
                self.layout,
                self.config,
                block,
            )?;
        }
        self.enter_block(block);
        Ok(())
    }

    fn enter_terminator(&mut self) {
        if let Some(block) = self.point.block() {
            self.point = EmissionPoint::Block(block);
        }
    }

    fn emit_allocation_moves(&mut self, position: usize) -> Result<(), CompileError> {
        if !self.allocation.has_moves_before(position) {
            return Ok(());
        }
        let mut copies = copies::ParallelCopy::new();
        for movement in self.allocation.moves_before(position) {
            copies.push_location(movement.source, movement.destination, movement.ty);
        }
        copies.emit(self)
    }

    fn has_effective_moves_before(&self, position: usize) -> bool {
        self.allocation
            .moves_before(position)
            .any(|movement| movement.source != movement.destination)
    }

    fn install_x87_loop_cache(&mut self, block: BlockId, cache: X87LoopCache, offset: usize) {
        self.x87_loop_caches[block.index()] = Some(cache);
        self.x87_loop_offsets[block.index()] = Some(offset);
    }

    pub(super) fn x87_loop_cache(&self, block: BlockId) -> Option<X87LoopCache> {
        self.x87_loop_caches.get(block.index()).copied().flatten()
    }

    pub(super) fn x87_loop_offset(&self, block: BlockId) -> Option<usize> {
        self.x87_loop_offsets.get(block.index()).copied().flatten()
    }

    fn scratch_vectors(&self, inst: InstId) -> RegisterSet<VectorClass> {
        let mut available = self.allocation.scratch_vectors(inst, self.config);
        if let Some(block) = self.point.block()
            && let Some(cache) = self.x87_loop_cache(block)
        {
            available = available
                .without(cache.source)
                .without(cache.target);
        }
        available
    }

    fn location(&self, value: ValueId) -> Option<super::allocation::Location> {
        let block = self.point.block()?;
        self.allocation
            .location(self.superblock, block, self.point.instruction(), value)
    }

    fn storage(&self, value: ValueId) -> ValueId {
        self.allocation.representative(value)
    }

    fn contains(&self, value: ValueId) -> bool {
        self.allocation
            .contains(self.superblock, self.storage(value))
    }

    fn missing_location(&self, value: ValueId) -> CompileError {
        let record = self.superblock.value(value);
        let definition = record.map(|record| record.definition());
        let opcode = self
            .superblock
            .defining_instruction(value)
            .and_then(|(inst, _)| self.superblock.instruction(inst))
            .map(|instruction| instruction.opcode());
        CompileError::MissingLocation {
            value,
            storage: self.storage(value),
            block: self.point.block(),
            site: None,
            definition,
            ty: record.map(|record| record.ty()),
            opcode,
            scheduled: self.contains(value),
        }
    }
}

#[inline(never)]
fn emit_block_instructions<B: StateBindings>(
    emitter: &mut Emitter<'_, '_>,
    bindings: &B,
    block: BlockId,
    skip: usize,
) -> Result<(), CompileError> {
    let block_instructions = emitter
        .layout
        .instructions(block)
        .ok_or(CompileError::InvalidBlock(block))?;
    let mut instructions = block_instructions
        .skip(skip)
        .map(|(position, inst)| {
            let instruction = *emitter
                .superblock
                .instruction(inst)
                .unwrap_or_else(|| unreachable!("layout instructions must exist"));
            (position, inst, instruction)
        })
        .peekable();
    let mut nzcv = None;

    while let Some((position, inst, instruction)) = instructions.next() {
        if emitter.allocation.is_redundant_state_access(position) {
            emitter.emit_allocation_moves(position)?;
            continue;
        }
        if let Some(pair) = detect_x87_copy_pop_pair(emitter, block, (position, inst, instruction))
            && emit_x87_copy_pop_pair(emitter, bindings, &pair)?
        {
            for _ in 0..pair.instructions.len() - 1 {
                let _ = instructions.next();
            }
            continue;
        }
        if let Some(pair) = detect_x87_binary_pair(emitter, block, (position, inst, instruction))
            && emit_x87_binary_pair(emitter, bindings, block, &pair)?
        {
            for _ in 0..pair.instructions.len() - 1 {
                let _ = instructions.next();
            }
            continue;
        }
        let next_pair = (emitter.config.fuse_memory_across_instructions
            && matches!(
                instruction.opcode(),
                Opcode::LoadMem | Opcode::Pop | Opcode::Push | Opcode::StoreMem
            ))
            .then(|| {
                let mut lookahead = emitter
                    .layout
                    .instructions(block)?
                    .skip_while(|&(next_position, _)| next_position <= position);
                let mut skipped = 0;
                loop {
                    let (next_position, next_inst) = lookahead.next()?;
                    let next_instruction = *emitter
                        .superblock
                        .instruction(next_inst)
                        .unwrap_or_else(|| unreachable!("layout instructions must exist"));
                    let next = (next_position, next_inst, next_instruction);
                    let unused_noop = matches!(instruction.opcode(), Opcode::LoadMem | Opcode::StoreMem)
                        && matches!(next.2.opcode(), Opcode::Immediate | Opcode::Nop)
                        && emitter
                            .superblock
                            .result_ids(next_inst)
                            .is_some_and(|results| {
                                results.into_iter().all(|result| emitter.location(result).is_none())
                            });
                    let stack_state_access = matches!(
                        instruction.opcode(),
                        Opcode::Pop | Opcode::Push
                    )
                        && next.2.opcode() == Opcode::WriteState;
                    if instruction.opcode() == Opcode::StoreMem
                        && next.2.opcode() == Opcode::WriteState
                    {
                        return None;
                    }
                    if !emitter.allocation.is_redundant_state_access(next.0)
                        && !unused_noop
                        && !stack_state_access
                    {
                        return (next.2.opcode() == instruction.opcode())
                            .then_some((skipped, next));
                    }
                    if !matches!(instruction.opcode(), Opcode::Pop | Opcode::Push)
                        && emitter.has_effective_moves_before(next.0)
                    {
                        return None;
                    }
                    skipped += 1;
                }
            })
            .flatten();
        if let Some((skipped, (next_position, next_inst, next_instruction))) = next_pair
            && (matches!(
                instruction.opcode(),
                Opcode::Pop | Opcode::Push | Opcode::StoreMem
            )
                || !emitter.has_effective_moves_before(next_position))
            && match instruction.opcode() {
                Opcode::Pop => memory::pop_pair(
                    emitter,
                    (position, inst, instruction),
                    (next_position, next_inst, next_instruction),
                )?,
                Opcode::Push => memory::push_pair(
                    emitter,
                    (position, inst, instruction),
                    (next_position, next_inst, next_instruction),
                )?,
                Opcode::StoreMem => memory::store_pair(
                    emitter,
                    (position, inst, instruction),
                    (next_position, next_inst, next_instruction),
                )?,
                Opcode::LoadMem => memory::load_pair(
                    emitter,
                    (position, inst, instruction),
                    (next_position, next_inst, next_instruction),
                )?,
                _ => false,
            }
        {
            for _ in 0..=skipped {
                let _ = instructions.next();
            }
            continue;
        }
        let start_nzcv = nzcv.is_none();
        if start_nzcv {
            nzcv = nzcv_interval(emitter, block, position, instruction);
        }
        if start_nzcv && let Some(interval) = nzcv {
            emitter.mark_source(instruction.source())?;
            jit!(
                &mut emitter.writer;
                mrs X(interval.register.index()), S3_3_C4_C2_0
            )?;
        }
        let grouped = matches!(instruction.opcode(), Opcode::ReadState | Opcode::WriteState)
            && !emitter.allocation.has_moves_before(position)
            && instructions
                .peek()
                .is_some_and(|&(next_position, _, next_instruction)| {
                    if emitter.allocation.has_moves_before(next_position)
                        || emitter.allocation.is_redundant_state_access(next_position)
                    {
                        return false;
                    }
                    next_instruction.opcode() == instruction.opcode()
                        && next_instruction.source() == instruction.source()
                });
        if !grouped {
            emit_instruction(
                emitter,
                bindings,
                position,
                inst,
                instruction,
                nzcv.map(|interval| interval.register),
            )?;
            if let Some(interval) = nzcv
                && interval.end == position
            {
                jit!(
                    &mut emitter.writer;
                    msr S3_3_C4_C2_0, X(interval.register.index())
                )?;
                nzcv = None;
            }
            continue;
        }

        let mut writes = Vec::with_capacity(4);
        writes.push((position, inst));
        while instructions
            .peek()
            .is_some_and(|&(next_position, _, next_instruction)| {
                if emitter.allocation.has_moves_before(next_position)
                    || emitter.allocation.is_redundant_state_access(next_position)
                {
                    return false;
                }
                next_instruction.opcode() == instruction.opcode()
                    && next_instruction.source() == instruction.source()
            })
        {
            let Some((next_position, next, _)) = instructions.next() else {
                unreachable!("peeked instruction must be present");
            };
            writes.push((next_position, next));
        }
        emitter.mark_source(instruction.source())?;
        if instruction.opcode() == Opcode::ReadState {
            state::read_batch(emitter, bindings, &writes)?;
        } else {
            state::write_batch(emitter, bindings, &writes)?;
        }
    }
    debug_assert!(nzcv.is_none());
    Ok(())
}

fn detect_x87_copy_pop_pair(
    emitter: &Emitter<'_, '_>,
    block: BlockId,
    first: (usize, InstId, Instruction),
) -> Option<X87CopyPopPair> {
    if first.2.opcode() != Opcode::X87CopyPush {
        return None;
    }
    let mut lookahead = emitter
        .layout
        .instructions(block)?
        .skip_while(|&(position, _)| position <= first.0);
    let mut next = || {
        let (position, inst) = lookahead.next()?;
        let instruction = *emitter.superblock.instruction(inst)?;
        Some((position, inst, instruction))
    };
    let candidate = next()?;
    let (pending, store) = if candidate.2.opcode() == Opcode::X87ReadStatus {
        let write_status = next()?;
        let check = next()?;
        (Some((candidate, write_status, check)), next()?)
    } else {
        (None, candidate)
    };
    let mut instructions = Vec::with_capacity(if pending.is_some() { 5 } else { 2 });
    instructions.push(first);
    if let Some((status, write_status, check)) = pending {
        instructions.extend([status, write_status, check]);
    }
    instructions.push(store);

    if instructions.iter().any(|&(position, _, instruction)| {
        emitter.allocation.is_redundant_state_access(position)
            || emitter.has_effective_moves_before(position)
            || instruction.opcode() == Opcode::Nop
    }) || store.2.opcode() != Opcode::X87StoreStack
    {
        return None;
    }
    let operation = X87StoreOp::decode(store.2.aux())?;
    if operation.target() != X87StackIndex::TOP
        || operation.pop_count() != X87PopCount::One
    {
        return None;
    }
    if let Some((status, write_status, check)) = pending {
        let status_results = [
            emitter.superblock.result_id(status.1, 0)?,
            emitter.superblock.result_id(status.1, 1)?,
        ];
        if write_status.2.opcode() != Opcode::X87WriteStatus
            || check.2.opcode() != Opcode::X87CheckExceptions
            || status.2.source() != write_status.2.source()
            || status.2.source() != check.2.source()
            || status.2.source() != store.2.source()
            || emitter.superblock.operands(write_status.1)? != &status_results[..1]
            || emitter.superblock.operands(check.1)? != &status_results[1..]
            || status_results
                .into_iter()
                .any(|value| emitter.superblock.use_count(value) != Some(1))
        {
            return None;
        }
    }

    Some(X87CopyPopPair {
        instructions,
        source: X87StackIndex::decode(first.2.aux())?,
    })
}

fn emit_x87_copy_pop_pair<B: StateBindings>(
    emitter: &mut Emitter<'_, '_>,
    bindings: &B,
    pair: &X87CopyPopPair,
) -> Result<bool, CompileError> {
    let mut gprs = RegisterSet::<GprClass>::all();
    for &(_, inst, _) in &pair.instructions {
        gprs = RegisterSet::from_bits(
            gprs.bits() & emitter.allocation.scratch_gprs(inst, emitter.config).bits(),
        )
        .unwrap_or_else(|| unreachable!("intersected GPR sets remain valid"));
    }
    if gprs.len() < 3 {
        return Ok(false);
    }

    emitter.mark_source(pair.instructions[0].2.source())?;
    let done = x87::begin_copy_pop_fast_path(emitter, bindings, gprs, pair.source)?;
    for &(position, inst, instruction) in &pair.instructions {
        emit_instruction(emitter, bindings, position, inst, instruction, None)?;
    }
    x87::finish_copy_pop_fast_path(emitter, done)?;
    Ok(true)
}

fn detect_x87_binary_pair(
    emitter: &Emitter<'_, '_>,
    block: BlockId,
    first: (usize, InstId, Instruction),
) -> Option<X87BinaryPair> {
    if first.2.opcode() != Opcode::X87ReadStack {
        return None;
    }
    let mut lookahead = emitter
        .layout
        .instructions(block)?
        .skip_while(|&(position, _)| position <= first.0);
    let mut next = || {
        let (position, inst) = lookahead.next()?;
        let instruction = *emitter.superblock.instruction(inst)?;
        Some((position, inst, instruction))
    };
    let binary0 = next()?;
    let candidate = next()?;
    let (pending, read1) = if candidate.2.opcode() == Opcode::X87ReadStatus {
        let write_status = next()?;
        let check = next()?;
        (Some((candidate, write_status, check)), next()?)
    } else {
        (None, candidate)
    };
    let binary1 = next()?;
    let mut instructions = Vec::with_capacity(if pending.is_some() { 7 } else { 4 });
    instructions.extend([first, binary0]);
    if let Some((status, write_status, check)) = pending {
        instructions.extend([status, write_status, check]);
    }
    instructions.extend([read1, binary1]);

    if instructions.iter().any(|&(position, _, instruction)| {
        emitter.allocation.is_redundant_state_access(position)
            || emitter.has_effective_moves_before(position)
            || instruction.opcode() == Opcode::Nop
    }) || binary0.2.opcode() != Opcode::X87BinaryValue
        || read1.2.opcode() != Opcode::X87ReadStack
        || binary1.2.opcode() != Opcode::X87BinaryValue
    {
        return None;
    }

    let source0 = X87StackIndex::decode(first.2.aux())?;
    let source1 = X87StackIndex::decode(read1.2.aux())?;
    let operation0 = X87BinaryOp::decode(binary0.2.aux())?;
    let operation1 = X87BinaryOp::decode(binary1.2.aux())?;
    if source0 != source1
        || operation0.target() != operation1.target()
        || operation0.target() == source0
        || operation0.pop_count() != X87PopCount::None
        || operation1.pop_count() != X87PopCount::None
        || first.2.source() != binary0.2.source()
        || read1.2.source() != binary1.2.source()
    {
        return None;
    }

    let read0_results = [
        emitter.superblock.result_id(first.1, 0)?,
        emitter.superblock.result_id(first.1, 1)?,
    ];
    let read1_results = [
        emitter.superblock.result_id(read1.1, 0)?,
        emitter.superblock.result_id(read1.1, 1)?,
    ];
    if emitter.superblock.operands(binary0.1)? != read0_results
        || emitter.superblock.operands(binary1.1)? != read1_results
        || read0_results
            .into_iter()
            .chain(read1_results)
            .any(|value| emitter.superblock.use_count(value) != Some(1))
    {
        return None;
    }
    if let Some((status, write_status, check)) = pending {
        let status_results = [
            emitter.superblock.result_id(status.1, 0)?,
            emitter.superblock.result_id(status.1, 1)?,
        ];
        if write_status.2.opcode() != Opcode::X87WriteStatus
            || check.2.opcode() != Opcode::X87CheckExceptions
            || status.2.source() != write_status.2.source()
            || status.2.source() != check.2.source()
            || status.2.source() != read1.2.source()
            || emitter.superblock.operands(write_status.1)? != &status_results[..1]
            || emitter.superblock.operands(check.1)? != &status_results[1..]
            || status_results
                .into_iter()
                .any(|value| emitter.superblock.use_count(value) != Some(1))
        {
            return None;
        }
    }

    Some(X87BinaryPair {
        instructions,
        source: source0,
        operations: [operation0, operation1],
    })
}

fn emit_x87_binary_pair<B: StateBindings>(
    emitter: &mut Emitter<'_, '_>,
    bindings: &B,
    block: BlockId,
    pair: &X87BinaryPair,
) -> Result<bool, CompileError> {
    let mut gprs = RegisterSet::<GprClass>::all();
    let mut vectors = RegisterSet::<VectorClass>::all();
    for &(_, inst, _) in &pair.instructions {
        gprs = RegisterSet::from_bits(
            gprs.bits() & emitter.allocation.scratch_gprs(inst, emitter.config).bits(),
        )
        .unwrap_or_else(|| unreachable!("intersected GPR sets remain valid"));
        vectors = RegisterSet::from_bits(
            vectors.bits()
                & emitter
                    .allocation
                    .scratch_vectors(inst, emitter.config)
                    .bits(),
        )
        .unwrap_or_else(|| unreachable!("intersected vector sets remain valid"));
    }
    if gprs.len() < 4 || vectors.len() < 2 {
        return Ok(false);
    }

    let cache = detect_x87_loop_cache(emitter, block, pair);
    emitter.mark_source(pair.instructions[0].2.source())?;
    if let Some(cache) = cache {
        x87::load_binary_loop_cache(emitter, bindings, gprs, cache)?;
        let loop_offset = emitter.writer.pos();
        if cache.poll {
            x87::emit_loop_interrupt_poll(emitter, bindings, gprs, cache)?;
        }
        emitter.install_x87_loop_cache(block, cache, loop_offset);
    }
    let done = x87::begin_binary_pair_fast_path(
        emitter,
        bindings,
        gprs,
        vectors,
        pair.source,
        pair.operations,
        pair.instructions[pair.instructions.len() - 2].2.source(),
        cache,
    )?;
    for &(position, inst, instruction) in &pair.instructions {
        emit_instruction(emitter, bindings, position, inst, instruction, None)?;
    }
    x87::finish_binary_pair_fast_path(emitter, bindings, done, gprs, cache)?;
    Ok(true)
}

pub(super) fn has_x87_arithmetic_self_loop(superblock: &SuperBlock, layout: &Layout) -> bool {
    layout.blocks().iter().copied().any(|block| {
        let Some(TerminatorKind::Branch {
            taken: BranchTarget::Block(taken),
            skipped: BranchTarget::Block(skipped),
            ..
        }) = superblock
            .block(block)
            .and_then(|item| item.terminator())
            .map(|item| item.kind())
        else {
            return false;
        };
        let Some(layout_index) = layout.blocks().iter().position(|&item| item == block) else {
            return false;
        };
        if taken.block() != block
            || layout.blocks().get(layout_index + 1).copied() != Some(skipped.block())
        {
            return false;
        }
        let Some(instructions) = layout.instructions(block) else {
            return false;
        };
        instructions
            .filter_map(|(_, inst)| superblock.instruction(inst))
            .filter(|instruction| instruction.opcode() == Opcode::X87BinaryValue)
            .filter_map(|instruction| X87BinaryOp::decode(instruction.aux()))
            .filter(|operation| operation.pop_count() == X87PopCount::None)
            .take(2)
            .count()
            == 2
    })
}

fn detect_x87_loop_cache(
    emitter: &Emitter<'_, '_>,
    block: BlockId,
    pair: &X87BinaryPair,
) -> Option<X87LoopCache> {
    if emitter.config.tracks_x87_exception_status() {
        return None;
    }
    let (block_start, _) = emitter.layout.instruction_slice(block)?;
    let poll = pair.instructions.first()?.0 != block_start;
    if poll {
        let (position, inst) = emitter.layout.instructions(block)?.next()?;
        if position != block_start
            || pair.instructions.first()?.0 != block_start + 1
            || emitter.superblock.instruction(inst)?.opcode() != Opcode::InterruptPoll
        {
            return None;
        }
    }
    let TerminatorKind::Branch {
        taken: BranchTarget::Block(taken),
        skipped: BranchTarget::Block(skipped),
        ..
    } = emitter.superblock.block(block)?.terminator()?.kind()
    else {
        return None;
    };
    let layout_index = emitter.layout.blocks().iter().position(|&item| item == block)?;
    if taken.block() != block
        || emitter.layout.blocks().get(layout_index + 1).copied() != Some(skipped.block())
    {
        return None;
    }

    for (position, inst) in emitter.layout.instructions(block)? {
        let instruction = emitter.superblock.instruction(inst)?;
        let paired = pair
            .instructions
            .iter()
            .any(|&(paired_position, _, _)| paired_position == position);
        if !paired
            && instruction.opcode() != Opcode::InterruptPoll
            && (is_x87_opcode(instruction.opcode())
                || instruction
                    .properties()
                    .intersects(OpProperties::MAY_FAULT.union(OpProperties::BARRIER)))
        {
            return None;
        }
    }
    let [source, target] = emitter.config.x87_loop_cache?;
    Some(X87LoopCache {
        source,
        target,
        source_index: pair.source,
        target_index: pair.operations[0].target(),
        poll,
    })
}

const fn is_x87_opcode(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::X87Push
            | Opcode::X87PushConstant
            | Opcode::X87CopyPush
            | Opcode::X87BinaryValue
            | Opcode::X87BinaryInteger
            | Opcode::X87CompareStack
            | Opcode::X87CompareValue
            | Opcode::X87CompareInteger
            | Opcode::X87SetCondition
            | Opcode::X87StoreStack
            | Opcode::X87LoadEnvironment
            | Opcode::X87StoreMemory
            | Opcode::X87LoadExtended
            | Opcode::X87LoadPackedBcd
            | Opcode::X87StoreExtended
            | Opcode::X87StorePackedBcd
            | Opcode::X87LoadInteger
            | Opcode::X87StoreInteger
            | Opcode::X87Stack
            | Opcode::X87ClearTags
            | Opcode::X87ReadStack
            | Opcode::X87ReadStatus
            | Opcode::X87ReadTagWord
            | Opcode::X87WriteStatus
            | Opcode::X87WriteControl
            | Opcode::X87CheckExceptions
            | Opcode::X87ClearExceptions
            | Opcode::X87Initialize
            | Opcode::X87ConditionalMove
            | Opcode::X87Unary
            | Opcode::X87Test
            | Opcode::X87Complex
    )
}

fn nzcv_interval(
    emitter: &Emitter<'_, '_>,
    block: BlockId,
    start: usize,
    first: Instruction,
) -> Option<NzcvInterval> {
    if !first
        .properties()
        .contains(OpProperties::IMPLICIT_NZCV_CLOBBER)
    {
        return None;
    }
    let source = first.source()?;
    let barriers = OpProperties::MAY_FAULT
        .union(OpProperties::BARRIER)
        .union(OpProperties::STATE)
        .union(OpProperties::CLOBBERS_NZCV)
        .union(OpProperties::FAULT_EARLY_CLOBBER);
    let mut available = RegisterSet::<GprClass>::all();
    let mut clobbers = 0;
    let mut best = None;
    let (block_start, instructions) = emitter.layout.instruction_slice(block)?;
    let offset = start.checked_sub(block_start)?;

    for (relative, &inst) in instructions.get(offset..)?.iter().enumerate() {
        let position = start + relative;
        let instruction = *emitter.superblock.instruction(inst)?;
        if instruction.source() != Some(source)
            || emitter.has_effective_moves_before(position)
            || instruction.properties().intersects(barriers)
        {
            break;
        }
        if emitter.allocation.is_redundant_state_access(position) {
            continue;
        }

        let scratch = emitter.allocation.scratch_gprs(inst, emitter.config);
        available = RegisterSet::from_bits(available.bits() & scratch.bits())?;
        if available.is_empty() {
            break;
        }
        if instruction
            .properties()
            .contains(OpProperties::IMPLICIT_NZCV_CLOBBER)
        {
            clobbers += 1;
            if clobbers >= 2 {
                best = Some(NzcvInterval {
                    end: position,
                    register: available.iter().next()?,
                });
            }
        }
    }
    best
}

pub(super) struct LowerCtx<'a, 'ir, 'code> {
    emitter: &'a mut Emitter<'ir, 'code>,
    position: usize,
    inst: InstId,
    instruction: Instruction,
    input_cursor: usize,
    scratch: Scratch<GprClass>,
    vector_scratch: Scratch<VectorClass>,
    recovery_origin: Option<u32>,
}

#[derive(Copy, Clone)]
pub(super) struct Scratch<C> {
    free: RegisterSet<C>,
}

impl<C: RegisterClass> Scratch<C> {
    pub(super) const fn new(free: RegisterSet<C>) -> Self {
        Self { free }
    }

    pub(super) fn take(&mut self) -> Result<Register<C>, CompileError> {
        let available = self.free.bits();
        self.free.take_first().ok_or_else(|| {
            CompileError::insufficient_scratch_for(ScratchRequest::Register, available)
        })
    }

    pub(super) fn try_take(&mut self) -> Option<Register<C>> {
        self.free.take_first()
    }

    pub(super) fn take_pair(&mut self) -> Result<[Register<C>; 2], CompileError> {
        for first in self.free.iter() {
            let Some(index) = first.index().checked_add(1) else {
                continue;
            };
            let Some(second) = Register::new(index) else {
                continue;
            };
            if self.free.contains(second) {
                self.free = self.free.without(first).without(second);
                return Ok([first, second]);
            }
        }
        Err(CompileError::insufficient_scratch_for(
            ScratchRequest::Pair,
            self.free.bits(),
        ))
    }

    pub(super) fn take_aligned_pair(&mut self) -> Result<[Register<C>; 2], CompileError> {
        for first in self
            .free
            .iter()
            .filter(|register| register.index() & 1 == 0)
        {
            let Some(second) = Register::new(first.index() + 1) else {
                continue;
            };
            if self.free.contains(second) {
                self.free = self.free.without(first).without(second);
                return Ok([first, second]);
            }
        }
        Err(CompileError::insufficient_scratch_for(
            ScratchRequest::AlignedPair,
            self.free.bits(),
        ))
    }

    pub(super) const fn checkpoint(self) -> RegisterSet<C> {
        self.free
    }

    pub(super) fn restore(&mut self, checkpoint: RegisterSet<C>) {
        self.free = checkpoint;
    }
}

impl<'a, 'ir, 'code> LowerCtx<'a, 'ir, 'code> {
    fn new(
        emitter: &'a mut Emitter<'ir, 'code>,
        position: usize,
        inst: InstId,
        instruction: Instruction,
        scratch: RegisterSet<GprClass>,
    ) -> Self {
        Self {
            scratch: Scratch::new(scratch),
            vector_scratch: Scratch::new(emitter.scratch_vectors(inst)),
            emitter,
            position,
            inst,
            instruction,
            input_cursor: 0,
            recovery_origin: None,
        }
    }

    fn opcode(&self) -> Opcode {
        self.instruction.opcode()
    }

    fn writer(&mut self) -> &mut CodeWriter<'code> {
        &mut self.emitter.writer
    }

    pub(super) fn aux(&self) -> u64 {
        self.instruction.aux()
    }

    fn operands<const N: usize>(&self) -> Result<[ValueId; N], CompileError> {
        self.emitter
            .superblock
            .operands(self.inst)
            .and_then(|operands| operands.try_into().ok())
            .ok_or(CompileError::InvalidInstruction(self.inst))
    }

    fn results<const N: usize>(&self) -> Result<[ValueId; N], CompileError> {
        if usize::from(self.instruction.result_count()) != N {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        Ok(core::array::from_fn(|index| {
            self.emitter
                .superblock
                .result_id(self.inst, index as u16)
                .unwrap_or_else(|| unreachable!("verified result range must exist"))
        }))
    }

    #[inline(always)]
    fn input_location(&mut self, value: ValueId) -> Option<super::allocation::Location> {
        if let Some((location, cursor)) =
            self.emitter
                .allocation
                .input_location(self.position, value, self.input_cursor)
        {
            self.input_cursor = cursor;
            return location;
        }
        self.emitter.location(value)
    }

    fn rewind_inputs(&mut self) {
        self.input_cursor = 0;
    }

    fn result_location(&self, value: ValueId) -> Option<super::allocation::Location> {
        self.emitter.location(value)
    }

    pub(super) fn needed(&self, value: ValueId) -> bool {
        self.emitter.contains(value)
    }
}

macro_rules! lower {
    (
        $ctx:ident, $bindings:ident {
            supported {
                $(
                    $opcode:ident ($($operand:ident),* $(,)?) -> ($($result:ident),* $(,)?)
                    $body:block
                )*
            }
            unsupported { $($unsupported:ident),* $(,)? }
        }
    ) => {{
        $(
            struct $opcode;

            impl $opcode {
                fn emit<B: StateBindings>(
                    $ctx: &mut LowerCtx<'_, '_, '_>,
                    $bindings: &B,
                ) -> Result<(), CompileError> {
                    let _ = $bindings;
                    let [$($operand),*] = $ctx.operands()?;
                    let [$($result),*] = $ctx.results()?;
                    $body
                }
            }
        )*

        match $ctx.opcode() {
            $(
                Opcode::$opcode => $opcode::emit(&mut $ctx, $bindings),
            )*
            $(Opcode::$unsupported => $ctx.unsupported(),)*
        }
    }};
}

fn emit_instruction<B: StateBindings>(
    emitter: &mut Emitter<'_, '_>,
    bindings: &B,
    position: usize,
    inst: InstId,
    instruction: Instruction,
    preserved_nzcv: Option<Register<GprClass>>,
) -> Result<(), CompileError> {
    emitter.emit_allocation_moves(position)?;
    emitter.mark_source(instruction.source())?;
    emitter.enter_instruction(position, inst);
    let mut scratch = emitter.allocation.scratch_gprs(inst, emitter.config);
    if let Some(register) = preserved_nzcv {
        debug_assert!(scratch.contains(register));
        scratch = scratch.without(register);
    }
    let saved_nzcv = if preserved_nzcv.is_none()
        && instruction
            .properties()
            .contains(aarch64_ir::OpProperties::IMPLICIT_NZCV_CLOBBER)
    {
        let register = scratch.take_first().ok_or_else(|| {
            CompileError::insufficient_scratch_for(ScratchRequest::Register, scratch.bits())
        })?;
        jit!(&mut emitter.writer; mrs X(register.index()), S3_3_C4_C2_0)?;
        Some(register)
    } else {
        None
    };
    let result = {
        let mut ctx = LowerCtx::new(emitter, position, inst, instruction, scratch);
        if let Some(flags) = ctx.emitter.superblock.recovery_flags(inst) {
            recovery::record(&mut ctx, flags)?;
            ctx.rewind_inputs();
        }
        lower!(ctx, bindings {
            supported {
            Nop() -> () { Ok(()) }
            ProcessorYield() -> () {
                jit!(ctx.writer(); YIELD)?;
                Ok(())
            }
            InterruptPoll() -> () {
                let poll = ctx
                    .emitter
                    .config
                    .interrupt_poll
                    .ok_or(CompileError::InvalidInstruction(ctx.inst))?;
                let scratch = ctx.scratch.take()?.index();
                let state = ctx.emitter.config.state_base.index();
                let doorbell = i64::from(poll.doorbell().get());
                let trap = i64::from(poll.trap());
                jit!(ctx.writer();
                    ldr W(scratch), [X(state), #doorbell];
                    cbz W(scratch), 2_i64;
                    brk trap
                )?;
                Ok(())
            }
            Immediate() -> (value) { ctx.define_immediate(value) }
            Copy(_input) -> (_value) { Ok(()) }
            Add(lhs, rhs) -> (value) { ctx.binary(integer::AluOp::Add, value, lhs, rhs) }
            AddShift(lhs, rhs) -> (value) { ctx.shifted(value, lhs, rhs) }
            Sub(lhs, rhs) -> (value) { ctx.binary(integer::AluOp::Sub, value, lhs, rhs) }
            SubShift(lhs, rhs) -> (value) { ctx.shifted(value, lhs, rhs) }
            Mul(lhs, rhs) -> (value) { ctx.multiply(value, lhs, rhs) }
            Crc32(checksum, input) -> (value) { ctx.crc32(value, checksum, input) }
            UnsignedMulWide(lhs, rhs) -> (low, high) {
                ctx.unsigned_multiply(low, high, lhs, rhs)
            }
            SignedMulWide(lhs, rhs) -> (low, high) {
                ctx.signed_multiply(low, high, lhs, rhs)
            }
            ParallelBitDeposit(input, mask) -> (value) {
                ctx.parallel_bit_deposit(value, input, mask)
            }
            ParallelBitExtract(input, mask) -> (value) {
                ctx.parallel_bit_extract(value, input, mask)
            }
            UnsignedDivide(dividend, divisor) -> (quotient, remainder) {
                ctx.unsigned_divide(quotient, remainder, dividend, divisor)
            }
            SignedDivide(dividend, divisor) -> (quotient, remainder) {
                ctx.signed_divide(quotient, remainder, dividend, divisor)
            }
            UnsignedDivideWide(low, high, divisor) -> (quotient, remainder, runtime) {
                ctx.unsigned_divide_wide(
                    quotient, remainder, runtime, low, high, divisor,
                )
            }
            And(lhs, rhs) -> (value) { ctx.bitwise(vector::BitwiseOp::And, value, lhs, rhs) }
            AndNot(lhs, rhs) -> (value) {
                ctx.bitwise(vector::BitwiseOp::AndNot, value, lhs, rhs)
            }
            AndShift(lhs, rhs) -> (value) { ctx.shifted(value, lhs, rhs) }
            Or(lhs, rhs) -> (value) { ctx.bitwise(vector::BitwiseOp::Or, value, lhs, rhs) }
            OrShift(lhs, rhs) -> (value) { ctx.shifted(value, lhs, rhs) }
            Xor(lhs, rhs) -> (value) { ctx.bitwise(vector::BitwiseOp::Xor, value, lhs, rhs) }
            XorShift(lhs, rhs) -> (value) { ctx.shifted(value, lhs, rhs) }
            VectorBinary(lhs, rhs) -> (value) { ctx.vector_binary(value, lhs, rhs) }
            VectorSumAbsoluteDifferences(lhs, rhs) -> (value) {
                ctx.vector_sum_absolute_differences(value, lhs, rhs)
            }
            VectorUabdl(lhs, rhs) -> (value) { ctx.vector_uabdl(value, lhs, rhs) }
            VectorUqshl(input, count) -> (value) { ctx.vector_uqshl(value, input, count) }
            VectorMinPosition(input) -> (value) { ctx.vector_min_position(value, input) }
            VectorTest(lhs, rhs) -> (word) { ctx.vector_test(word, lhs, rhs) }
            VectorSignTest(lhs, rhs) -> (word) { ctx.vector_sign_test(word, lhs, rhs) }
            VectorConstant() -> (value) { ctx.vector_constant(bindings, value) }
            VectorByteMask(input, weights) -> (word) {
                ctx.vector_byte_mask(word, input, weights)
            }
            VectorSignMask(input) -> (word) { ctx.vector_sign_mask(word, input) }
            VectorFpBinary(lhs, rhs) -> (value) { ctx.vector_fp_binary(value, lhs, rhs) }
            VectorFpAddSub(lhs, rhs) -> (value) {
                ctx.vector_fp_add_sub(bindings, value, lhs, rhs)
            }
            VectorFpHorizontal(lhs, rhs) -> (value) {
                ctx.vector_fp_horizontal(value, lhs, rhs)
            }
            VectorFpDot(lhs, rhs) -> (value) { ctx.vector_fp_dot(value, lhs, rhs) }
            VectorFpFma(lhs, rhs, addend) -> (value) {
                ctx.vector_fp_fma(bindings, value, lhs, rhs, addend)
            }
            VectorFpFmaPair(
                lower_lhs,
                lower_rhs,
                lower_addend,
                upper_lhs,
                upper_rhs,
                upper_addend,
            ) -> (lower, upper) {
                ctx.vector_fp_fma_pair(
                    bindings,
                    [lower, upper],
                    [lower_lhs, lower_rhs, lower_addend],
                    [upper_lhs, upper_rhs, upper_addend],
                )
            }
            ScalarFpFma(merge, lhs, rhs, addend) -> (value) {
                ctx.scalar_fp_fma(value, merge, lhs, rhs, addend)
            }
            VectorFpSqrt(input) -> (value) { ctx.vector_fp_sqrt(value, input) }
            ScalarFpSqrt(merge, input) -> (value) { ctx.scalar_fp_sqrt(value, merge, input) }
            VectorFpEstimate(input) -> (value) { ctx.vector_fp_estimate(value, input) }
            ScalarFpEstimate(merge, input) -> (value) {
                ctx.scalar_fp_estimate(value, merge, input)
            }
            VectorFpRound(input) -> (value) { ctx.vector_fp_round(value, input) }
            ScalarFpRound(merge, input) -> (value) { ctx.scalar_fp_round(value, merge, input) }
            VectorFpToSigned(input) -> (value) {
                ctx.vector_fp_to_signed(value, input)
            }
            VectorFpToSignedPair(lower, upper) -> (value) {
                ctx.vector_fp_to_signed_pair(value, lower, upper)
            }
            VectorSignedToFp(input) -> (value) {
                ctx.vector_signed_to_fp(value, input)
            }
            VectorSignedToFpPair(input) -> (lower, upper) {
                ctx.vector_signed_to_fp_pair(lower, upper, input)
            }
            VectorFpWiden(input) -> (value) {
                ctx.vector_fp_widen(value, input)
            }
            VectorFpNarrow(input) -> (value) {
                ctx.vector_fp_narrow(value, input)
            }
            VectorFpNarrowPair(lower, upper) -> (value) {
                ctx.vector_fp_narrow_pair(value, lower, upper)
            }
            VectorFp16ToFp32(input) -> (value) {
                ctx.vector_fp16_to_fp32(value, input)
            }
            VectorFp32ToFp16(input) -> (value) {
                ctx.vector_fp32_to_fp16(value, input, None)
            }
            VectorFp32ToFp16Pair(lower, upper) -> (value) {
                ctx.vector_fp32_to_fp16(value, lower, Some(upper))
            }
            ScalarFpConvert(merge, input) -> (value) {
                ctx.scalar_fp_convert(value, merge, input)
            }
            ScalarSignedToFp(merge, input) -> (value) {
                ctx.scalar_signed_to_fp(value, merge, input)
            }
            ScalarFpToSigned(input) -> (value) {
                ctx.scalar_fp_to_signed(value, input)
            }
            FpCompare(lhs, rhs) -> () { ctx.fp_compare(lhs, rhs) }
            ScalarFpMaskCompare(lhs, rhs) -> (value) {
                ctx.scalar_fp_mask_compare(value, lhs, rhs)
            }
            VectorFpMaskCompare(lhs, rhs) -> (value) {
                ctx.vector_fp_mask_compare(value, lhs, rhs)
            }
            VectorUnary(input) -> (value) { ctx.vector_unary(value, input) }
            VectorNarrow(lhs, rhs) -> (value) { ctx.vector_narrow(value, lhs, rhs) }
            VectorExtend(input) -> (value) { ctx.vector_extend(value, input) }
            VectorHorizontal(lhs, rhs) -> (value) { ctx.vector_horizontal(value, lhs, rhs) }
            VectorExtract(lower, upper) -> (value) { ctx.vector_extract(value, lower, upper) }
            ScalarToVector(input) -> (value) { ctx.scalar_to_vector(value, input) }
            VectorMoveScalar(input) -> (value) { ctx.vector_move_scalar(value, input) }
            VectorBroadcast(input) -> (value) { ctx.vector_broadcast(value, input) }
            VectorBroadcastLane(input) -> (value) { ctx.vector_broadcast_lane(value, input) }
            VectorZero() -> (value) { ctx.vector_zero(value) }
            AesEncryptRound(state, key) -> (value) {
                ctx.aes_round(value, state, key, vector::AesRound::Encrypt)
            }
            AesDecryptRound(state, key) -> (value) {
                ctx.aes_round(value, state, key, vector::AesRound::Decrypt)
            }
            AesMixColumns(input) -> (value) {
                ctx.aes_mix_columns(value, input, false)
            }
            AesInverseMixColumns(input) -> (value) {
                ctx.aes_mix_columns(value, input, true)
            }
            AesKeyGenAssist(input, swizzle) -> (value) {
                ctx.aes_key_gen_assist(value, input, swizzle)
            }
            VectorShuffle(input) -> (value) { ctx.vector_shuffle(value, input) }
            VectorShuffle2(lhs, rhs) -> (value) { ctx.vector_shuffle2(value, lhs, rhs) }
            VectorBlend(lhs, rhs) -> (value) { ctx.vector_blend(value, lhs, rhs) }
            VectorSelect(mask, on_true, on_false) -> (value) {
                ctx.vector_select(value, mask, on_true, on_false)
            }
            VectorTableLookup(table, indices) -> (value) {
                ctx.vector_table_lookup(value, table, indices)
            }
            VectorTableLookup2(first, second, indices) -> (value) {
                ctx.vector_table_lookup2(value, first, second, indices)
            }
            Sha1Rounds(abcd, e, wk) -> (value) { ctx.sha1_rounds(value, abcd, e, wk) }
            Sha1Hash(input) -> (value) { ctx.sha1_hash(value, input) }
            Sha1ScheduleUpdate1(base, input) -> (value) {
                ctx.sha1_schedule(value, base, input)
            }
            Sha256Rounds1(abcd, efgh, wk) -> (value) {
                ctx.sha256_rounds1(value, abcd, efgh, wk)
            }
            Sha256Rounds2(efgh, abcd, wk) -> (value) {
                ctx.sha256_rounds2(value, efgh, abcd, wk)
            }
            Sha256ScheduleUpdate0(base, input) -> (value) {
                ctx.sha256_schedule0(value, base, input)
            }
            Sha256ScheduleUpdate1(base, lower, upper) -> (value) {
                ctx.sha256_schedule1(value, base, lower, upper)
            }
            VectorExtractElement(input) -> (value) {
                ctx.vector_extract_element(value, input)
            }
            VectorInsertElement(base, input) -> (value) {
                ctx.vector_insert_element(value, base, input)
            }
            LoadVectorElement(vector, base, index) -> (value) {
                ctx.load_vector_element(value, vector, base, index)
            }
            VectorGatherLane(vector, mask, base, index) -> (value, mask_value) {
                ctx.vector_gather_lane(value, mask_value, vector, mask, base, index)
            }
            LoadVectorMasked(mask, base, index) -> (value) {
                ctx.load_vector_masked(value, mask, base, index)
            }
            StoreVectorMasked(mask, value, base, index) -> () {
                ctx.store_vector_masked(mask, value, base, index)
            }
            VectorWideningMultiply(lhs, rhs) -> (value) {
                ctx.vector_widening_multiply(value, lhs, rhs)
            }
            VectorPairwiseMadd(unsigned, signed_lower, signed_upper) -> (value) {
                ctx.vector_pairwise_madd(value, unsigned, signed_lower, signed_upper)
            }
            VectorRoundedMultiplyHigh(lhs, rhs) -> (value) {
                ctx.vector_rounded_multiply_high(value, lhs, rhs)
            }
            VectorSign(input, control) -> (value) {
                ctx.vector_sign(value, input, control)
            }
            VectorShift(input, count) -> (value) { ctx.vector_shift(value, input, count) }
            PackedStringCompareImplicit(lhs, rhs) -> (packed) {
                ctx.packed_string_compare_implicit(packed, lhs, rhs)
            }
            PackedStringCompareExplicit(lhs, rhs, lhs_length, rhs_length) -> (packed) {
                ctx.packed_string_compare_explicit(
                    packed,
                    lhs,
                    rhs,
                    lhs_length,
                    rhs_length,
                )
            }
            VectorMaskFromBits(mask) -> (value) {
                ctx.vector_mask_from_bits(value, mask)
            }
            Not(input) -> (value) { ctx.unary(value, input) }
            Neg(input) -> (value) { ctx.unary(value, input) }
            ByteSwap(input) -> (value) { ctx.byte_swap(value, input) }
            BitScanForward(input) -> (value) { ctx.bit_scan(value, input) }
            BitScanReverse(input) -> (value) { ctx.bit_scan(value, input) }
            CountLeadingZeros(input) -> (value) { ctx.count_zeros(value, input) }
            CountTrailingZeros(input) -> (value) { ctx.count_zeros(value, input) }
            PopulationCount(input) -> (value) { ctx.population_count(value, input) }
            RotateLeft(input, count) -> (value) { ctx.rotate(value, input, count) }
            RotateRight(input, count) -> (value) { ctx.rotate(value, input, count) }
            RotateThroughCarry(input, count, carry) -> (value, flags) {
                ctx.rotate_through_carry(value, flags, input, count, carry)
            }
            ShiftLeft(input, count) -> (value) { ctx.shift(value, input, count) }
            ShiftRight(input, count) -> (value) { ctx.shift(value, input, count) }
            ShiftRightSigned(input, count) -> (value) { ctx.shift(value, input, count) }
            FunnelShiftLeft(lhs, rhs, count) -> (value) {
                ctx.funnel_shift(value, lhs, rhs, count)
            }
            FunnelShiftRight(lhs, rhs, count) -> (value) {
                ctx.funnel_shift(value, lhs, rhs, count)
            }
            ZeroExtend(input) -> (value) { ctx.resize(value, input) }
            SignExtend(input) -> (value) { ctx.resize(value, input) }
            Truncate(input) -> (value) { ctx.resize(value, input) }
            Extract(input) -> (value) { ctx.extract(value, input) }
            Insert(base, input) -> (value) { ctx.insert(value, base, input) }
            AddWithFlags(lhs, rhs) -> (value) {
                ctx.native_binary(integer::AluOp::Add, value, lhs, rhs)
            }
            SubWithFlags(lhs, rhs) -> (value) {
                ctx.native_binary(integer::AluOp::Sub, value, lhs, rhs)
            }
            AndWithFlags(lhs, rhs) -> (value) {
                ctx.native_binary(integer::AluOp::And, value, lhs, rhs)
            }
            AddNzcv(lhs, rhs) -> () {
                ctx.native_nzcv(integer::AluOp::Add, lhs, rhs)
            }
            SubNzcv(lhs, rhs) -> () {
                ctx.native_nzcv(integer::AluOp::Sub, lhs, rhs)
            }
            TestNz(lhs, rhs) -> () {
                ctx.native_nzcv(integer::AluOp::And, lhs, rhs)
            }
            TestZ(lhs, rhs) -> () {
                ctx.native_zero_test(lhs, rhs)
            }
            Adc(lhs, rhs) -> (value) {
                ctx.native_carry(Some(value), lhs, rhs, false, false)
            }
            AdcWithFlags(lhs, rhs) -> (value) {
                ctx.native_carry(Some(value), lhs, rhs, false, true)
            }
            Sbb(lhs, rhs) -> (value) {
                ctx.native_carry(Some(value), lhs, rhs, true, false)
            }
            SbbWithFlags(lhs, rhs) -> (value) {
                ctx.native_carry(Some(value), lhs, rhs, true, true)
            }
            NarrowAdc(lhs, rhs) -> (value) {
                ctx.narrow_carry(value, lhs, rhs, false)
            }
            NarrowSbb(lhs, rhs) -> (value) {
                ctx.narrow_carry(value, lhs, rhs, true)
            }
            AdcNzcv(lhs, rhs) -> () {
                ctx.native_carry(None, lhs, rhs, false, true)
            }
            SbbNzcv(lhs, rhs) -> () {
                ctx.native_carry(None, lhs, rhs, true, true)
            }
            NarrowAdcNzcv(lhs, rhs, result) -> () {
                ctx.narrow_carry_nzcv(lhs, rhs, result, false)
            }
            NarrowSbbNzcv(lhs, rhs, result) -> () {
                ctx.narrow_carry_nzcv(lhs, rhs, result, true)
            }
            LoadPf() -> (value) { ctx.load_pf(value) }
            StorePf(value) -> () { ctx.store_pf(value) }
            LoadAf() -> (value) { ctx.load_af(value) }
            StoreAf(value) -> () { ctx.store_af(value) }
            LoadNzcv() -> (value) { ctx.load_nzcv(value) }
            StoreNzcv(value) -> () { ctx.store_nzcv(value) }
            InvalidateFlags() -> () { Ok(()) }
            WriteRflags(value, condition) -> () { ctx.write_rflags(value, condition) }
            Icmp(lhs, rhs) -> (value) { ctx.icmp(value, lhs, rhs) }
            SignedMulRflags(lhs, rhs, low) -> (value) {
                ctx.signed_mul_rflags(value, lhs, rhs, low)
            }
            ShiftFlags(result, input, count, previous_pf) -> (pf) {
                ctx.shift_flags(pf, result, input, count, previous_pf)
            }
            RotateFlags(result, count) -> () { ctx.rotate_flags(result, count) }
            NzcvSelect() -> (condition) { ctx.nzcv_select(condition) }
            Parity(raw) -> (condition) { ctx.parity(condition, raw) }
            CarryInvert() -> () { ctx.carry_invert() }
            RmifNzcv(value) -> () { ctx.rmif_nzcv(value) }
            SetSmallNzv(value) -> () { ctx.set_small_nzv(value) }
            AxFlag(inverted_overflow) -> () { ctx.ax_flag(inverted_overflow) }
            Select(condition, taken, skipped) -> (value) {
                ctx.select(value, condition, taken, skipped)
            }
            SelectCmp(lhs, rhs, taken, skipped) -> (value) {
                ctx.select_cmp(value, lhs, rhs, taken, skipped)
            }
            SelectTest(lhs, rhs, taken, skipped) -> (value) {
                ctx.select_test(value, lhs, rhs, taken, skipped)
            }
            SelectNzcv(taken, skipped) -> (value) {
                ctx.select_nzcv(value, taken, skipped)
            }
            ConditionalIncrement(input, _zero) -> (value) {
                ctx.conditional_increment(value, input)
            }
            IntToAddress(_input) -> (_address) { Ok(()) }
            AddressAdd(base, offset) -> (address) {
                ctx.binary(integer::AluOp::Add, address, base, offset)
            }
            Prefetch(address) -> () { ctx.prefetch(address) }
            AlignmentCheck(address) -> () { ctx.alignment_check(address) }
            TrapIf(condition) -> () { ctx.trap_if(condition) }
            ReadState() -> (value) { ctx.read_state(bindings, value) }
            WriteState(value) -> () { ctx.write_state(bindings, value) }
            SetFpMode(mxcsr) -> () { ctx.set_fp_mode(mxcsr) }
            ReadTimestamp() -> (value) { ctx.read_timestamp(value) }
            ReadXcr0() -> (value) { ctx.read_xcr0(bindings, value) }
            ReadRandom() -> (value, success) { ctx.read_random(value, success) }
            LoadSegmentLimit(selector) -> (limit, success) {
                ctx.load_segment_limit(bindings, limit, success, selector)
            }
            LoadMem(base, index) -> (value) { ctx.load_mem(value, base, index) }
            LoadMemIf(condition, fallback, base, index) -> (value) {
                ctx.load_mem_if(value, condition, fallback, base, index)
            }
            LoadMemPair(base, index) -> (low, high) {
                ctx.load_mem_pair(low, high, base, index)
            }
            StoreMem(value, base, index) -> () { ctx.store_mem(value, base, index) }
            StoreMemPair(low, high, base, index) -> () {
                ctx.store_mem_pair(low, high, base, index)
            }
            StoreMemIf(condition, value, base, index) -> () {
                ctx.store_mem_if(condition, value, base, index)
            }
            Push(value, address) -> (next_address, stored_value) {
                ctx.push(next_address, stored_value, value, address)
            }
            Pop(address) -> (next_address, value) {
                ctx.pop(next_address, value, address)
            }
            AtomicAddMem(input, base, index) -> (previous) {
                ctx.atomic_mem(memory::AtomicOp::Add, previous, input, base, index)
            }
            AtomicSubMem(input, base, index) -> (previous) {
                ctx.atomic_mem(memory::AtomicOp::Sub, previous, input, base, index)
            }
            AtomicAndMem(input, base, index) -> (previous) {
                ctx.atomic_mem(memory::AtomicOp::And, previous, input, base, index)
            }
            AtomicOrMem(input, base, index) -> (previous) {
                ctx.atomic_mem(memory::AtomicOp::Or, previous, input, base, index)
            }
            AtomicXorMem(input, base, index) -> (previous) {
                ctx.atomic_mem(memory::AtomicOp::Xor, previous, input, base, index)
            }
            AtomicNegMem(base, index) -> (previous) {
                ctx.atomic_neg_mem(previous, base, index)
            }
            AtomicExchangeMem(input, base, index) -> (previous) {
                ctx.exchange_mem(previous, input, base, index)
            }
            AtomicCompareExchangeMem(expected, replacement, base, index) -> (previous) {
                ctx.compare_exchange_mem(previous, expected, replacement, base, index)
            }
            AtomicCompareExchangePairMem(
                expected_low,
                expected_high,
                replacement_low,
                replacement_high,
                base,
                index,
            ) -> (previous_low, previous_high) {
                ctx.compare_exchange_pair_mem(
                    previous_low,
                    previous_high,
                    expected_low,
                    expected_high,
                    replacement_low,
                    replacement_high,
                    base,
                    index,
                )
            }
            StringLoad(address, previous, count, step) -> (next_address, value) {
                ctx.string_load(next_address, value, address, previous, count, step)
            }
            StringStore(address, value, count, step) -> (next_address, next_count) {
                ctx.string_store(next_address, next_count, address, value, count, step)
            }
            StringCopy(source_address, destination_address, count, step) -> (next_source, next_destination, next_count) {
                ctx.string_copy(
                    next_source,
                    next_destination,
                    next_count,
                    source_address,
                    destination_address,
                    count,
                    step,
                )
            }
            StringScan(address, value, count, step) -> (next_address, next_count) {
                ctx.string_scan(next_address, next_count, address, value, count, step)
            }
            StringCompare(source_address, destination_address, count, step) -> (next_source, next_destination, next_count) {
                ctx.string_compare(
                    next_source,
                    next_destination,
                    next_count,
                    source_address,
                    destination_address,
                    count,
                    step,
                )
            }
            CacheLine(address) -> () { ctx.cache_line(address) }
            Fence() -> () { ctx.fence() }
            X87Push(value) -> () { ctx.x87_push(bindings, value) }
            X87PushConstant() -> () { ctx.x87_push_constant(bindings) }
            X87CopyPush() -> () { ctx.x87_copy_push(bindings) }
            X87BinaryValue(value, valid) -> () { ctx.x87_binary_value(bindings, value, valid) }
            X87BinaryInteger(value) -> () { ctx.x87_binary_integer(bindings, value) }
            X87CompareStack() -> (flags) { ctx.x87_compare_stack(bindings, flags) }
            X87CompareValue(value) -> (flags) { ctx.x87_compare_value(bindings, value, flags) }
            X87CompareInteger(value) -> (flags) { ctx.x87_compare_integer(bindings, value, flags) }
            X87SetCondition(flags) -> () { ctx.x87_set_condition(bindings, flags) }
            X87StoreStack() -> () { ctx.x87_store_stack(bindings) }
            X87StoreMemory(address) -> () { ctx.x87_store_memory(bindings, address) }
            X87LoadExtended(address) -> () { ctx.x87_load_extended(bindings, address) }
            X87LoadPackedBcd(address) -> () { ctx.x87_load_packed_bcd(bindings, address) }
            X87StoreExtended(address) -> () { ctx.x87_store_extended(bindings, address) }
            X87StorePackedBcd(address) -> () { ctx.x87_store_packed_bcd(bindings, address) }
            X87LoadEnvironment(address) -> (control) {
                ctx.x87_load_environment(bindings, address, control)
            }
            X87LoadInteger(value) -> () { ctx.x87_load_integer(bindings, value) }
            X87StoreInteger(address) -> () { ctx.x87_store_integer(bindings, address) }
            X87Stack() -> () { ctx.x87_stack(bindings) }
            X87ClearTags() -> () { ctx.x87_clear_tags(bindings) }
            MmxRead() -> (value) { ctx.mmx_read(bindings, value) }
            MmxWrite(value) -> () { ctx.mmx_write(bindings, value) }
            X87ReadStack() -> (value, valid) { ctx.x87_read_stack(bindings, value, valid) }
            X87ReadStatus() -> (value, active) {
                ctx.x87_read_status(bindings, value, active)
            }
            X87ReadTagWord() -> (value) { ctx.x87_read_tag_word(bindings, value) }
            X87WriteStatus(value) -> () { ctx.x87_write_status(bindings, value) }
            X87WriteControl(value) -> () { ctx.x87_write_control(bindings, value) }
            X87CheckExceptions(active) -> () { ctx.x87_check_exceptions(active) }
            X87ClearExceptions() -> () { ctx.x87_clear_exceptions(bindings) }
            X87Initialize() -> () { ctx.x87_initialize(bindings) }
            X87ConditionalMove(condition) -> () { ctx.x87_conditional_move(bindings, condition) }
            X87Complex() -> () { ctx.x87_complex(bindings) }
            X87Unary() -> () { ctx.x87_unary(bindings) }
            X87Test() -> (flags) { ctx.x87_test(bindings, flags) }
        }
        unsupported {}
        })
    };
    if result.is_ok()
        && let Some(register) = saved_nzcv
    {
        jit!(&mut emitter.writer; msr S3_3_C4_C2_0, X(register.index()))?;
    }
    emitter.enter_terminator();
    result.map_err(|error| {
        error.at(LoweringSite::Instruction {
            inst,
            opcode: instruction.opcode(),
        })
    })
}
