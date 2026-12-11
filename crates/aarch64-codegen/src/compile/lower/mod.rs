mod call;
pub(super) mod control;
mod copies;
mod dispatch;
mod flags;
mod integer;
mod memory;
mod poll;
mod recovery;
mod state;
mod system;
mod vector;
mod x87;
mod x87_ext80;

pub(super) use call::{emit_preserving_gpr_stub, emit_preserving_stub};
use dispatch::emit_instruction;

use alloc::vec::Vec;

use aarch64_asm::{CodeWriter, jit};
use aarch64_ir::{
    BlockId, InstId, Instruction, OpProperties, Opcode, SuperBlock, ValueId, X87PopCount,
    X87StackIndex, X87StoreOp,
};

use super::allocation::Allocation;
use super::layout::Layout;
use super::output::{
    CompiledAtomicSlowPath, CompiledBlockEntry, CompiledFault, CompiledFlags,
    CompiledRecoveryValue, CompiledStatepoint, CompiledTsoPatch, Emission, GuestAddressSlot,
    RecoveryImmediate,
};
use super::source_map::SourceMapBuilder;
use super::{
    CallClobbers, CompileConfig, CompileError, CompiledExit, LoweringSite, ScratchRequest,
    StateBindings,
};
use crate::{GprClass, Register, RegisterClass, RegisterSet, VectorClass};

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

struct X87CopyPopPair {
    instructions: Vec<(usize, InstId, Instruction)>,
    source: X87StackIndex,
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
    guest_address_slots: Vec<GuestAddressSlot>,
    source_map: SourceMapBuilder,
}

impl EmissionMetadata {
    fn new(superblock: &SuperBlock, pool: Option<&super::scratch::BufferPool>) -> Self {
        match pool {
            Some(pool) => Self {
                faults: pool.take_faults(),
                atomic_slow_paths: Vec::new(),
                tso_patches: Vec::new(),
                statepoints: pool.take_statepoints(),
                recovery_values: pool.take_recovery_values(),
                flag_recipes: pool.take_flag_recipes(),
                recovery_immediates: pool.take_recovery_immediates(),
                guest_address_slots: Vec::new(),
                source_map: SourceMapBuilder::from_buffer(
                    superblock.mode(),
                    pool.take_source_map_entries(),
                ),
            },
            None => Self {
                faults: Vec::new(),
                atomic_slow_paths: Vec::new(),
                tso_patches: Vec::new(),
                statepoints: Vec::new(),
                recovery_values: Vec::new(),
                flag_recipes: Vec::new(),
                recovery_immediates: Vec::new(),
                guest_address_slots: Vec::new(),
                source_map: SourceMapBuilder::from_buffer(superblock.mode(), Vec::new()),
            },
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
            guest_address_slots: self.guest_address_slots,
            source_map: self.source_map.finish(),
        }
    }
}

#[inline]
pub(super) fn word_overhead(instruction: Instruction, call_clobbers: CallClobbers) -> usize {
    match instruction.opcode() {
        Opcode::X87Push
        | Opcode::X87PushConstant
        | Opcode::X87LoadInteger
        | Opcode::X87CopyPush
        | Opcode::X87BinaryValue
        | Opcode::X87BinaryInteger
        | Opcode::X87StoreStack
        | Opcode::X87StoreMemory
        | Opcode::X87CompareStack
        | Opcode::X87CompareValue
        | Opcode::X87CompareInteger
        | Opcode::X87StoreInteger
        | Opcode::X87Unary
        | Opcode::X87Test
        | Opcode::X87ConditionalMove
        | Opcode::X87Stack
        | Opcode::X87SetCondition
        | Opcode::X87ClearTags
        | Opcode::X87ReadStack
        | Opcode::X87ReadStatus
        | Opcode::X87ReadTagWord
        | Opcode::X87WriteControl
        | Opcode::X87CheckExceptions
        | Opcode::X87ClearExceptions
        | Opcode::X87Initialize
        | Opcode::X87Complex
        | Opcode::X87LoadExtended
        | Opcode::X87LoadPackedBcd
        | Opcode::X87StoreExtended
        | Opcode::X87StorePackedBcd
        | Opcode::X87LoadEnvironment
        | Opcode::ScalarF64Compare
        | Opcode::ScalarF64ToInt
        | Opcode::X87WindowGuard
        | Opcode::X87ReadRelative
        | Opcode::X87WriteRelative
        | Opcode::X87CommitMeta
        | Opcode::X87ReadRelativeExt80
        | Opcode::X87WriteRelativeExt80
        | Opcode::Ext80Const
        | Opcode::F64ToExt80
        | Opcode::I64ToExt80
        | Opcode::Ext80ToF32
        | Opcode::Ext80ToF64
        | Opcode::Ext80ToInt
        | Opcode::Ext80Unary
        | Opcode::Ext80Binary
        | Opcode::Ext80Compare
        | Opcode::Ext80Select
        | Opcode::ScalarF64FixNan
        | Opcode::PackedStringCompareImplicit
        | Opcode::PackedStringCompareExplicit
        | Opcode::AtomicAddMem
        | Opcode::AtomicSubMem
        | Opcode::AtomicAndMem
        | Opcode::AtomicOrMem
        | Opcode::AtomicXorMem
        | Opcode::AtomicNegMem
        | Opcode::AtomicExchangeMem
        | Opcode::AtomicCompareExchangeMem
        | Opcode::AtomicCompareExchangePairMem
        | Opcode::LoadSegmentLimit => word_overhead_slow(instruction, call_clobbers),
        _ => 0,
    }
}

#[cold]
#[inline(never)]
fn word_overhead_slow(instruction: Instruction, call_clobbers: CallClobbers) -> usize {
    let (lowering, native_calls, results) = match instruction.opcode() {
        Opcode::X87Push | Opcode::X87PushConstant | Opcode::X87LoadInteger => (48, 1, 0),
        Opcode::X87CopyPush => (52, 2, 0),
        Opcode::X87BinaryValue | Opcode::X87BinaryInteger => (64, 1, 0),
        Opcode::X87StoreStack => (64, 1, 0),
        Opcode::X87StoreMemory => (96, 1, 0),
        Opcode::X87CompareStack | Opcode::X87CompareValue | Opcode::X87CompareInteger => (56, 1, 0),
        Opcode::X87StoreInteger | Opcode::X87Unary => (48, 1, 0),
        Opcode::X87Test => (48, 1, 0),
        Opcode::X87ConditionalMove => (64, 1, 0),
        Opcode::X87Stack
            if aarch64_ir::X87StackOp::decode(instruction.aux()).is_some_and(|operation| {
                operation.action() == aarch64_ir::X87StackAction::Exchange
                    && operation.index() != aarch64_ir::X87StackIndex::TOP
            }) =>
        {
            (64, 1, 0)
        }
        Opcode::X87Complex => (72, 1, 0),
        Opcode::X87ReadTagWord => (48, 0, 0),
        Opcode::X87SetCondition
        | Opcode::X87Stack
        | Opcode::X87ClearTags
        | Opcode::X87ReadStack
        | Opcode::X87ReadStatus
        | Opcode::X87WriteControl
        | Opcode::X87CheckExceptions
        | Opcode::X87ClearExceptions
        | Opcode::X87Initialize => (16, 0, 0),
        Opcode::X87LoadExtended | Opcode::X87StoreExtended => (48, 1, 0),
        Opcode::X87LoadPackedBcd | Opcode::X87StorePackedBcd | Opcode::X87LoadEnvironment => {
            (0, 1, 0)
        }
        Opcode::ScalarF64Compare => (16, 0, 0),
        Opcode::ScalarF64ToInt => (12, 0, 0),
        Opcode::X87WindowGuard => (36, 0, 0),
        Opcode::X87ReadRelative | Opcode::X87WriteRelative => (8, 0, 0),
        Opcode::X87CommitMeta => (36, 0, 0),
        Opcode::X87ReadRelativeExt80 => (48, 0, 0),
        Opcode::X87WriteRelativeExt80 => (96, 0, 0),
        Opcode::Ext80Const => (8, 0, 0),
        Opcode::F64ToExt80 => (36, 0, 0),
        Opcode::I64ToExt80 => (20, 0, 0),
        Opcode::Ext80ToF32 | Opcode::Ext80ToF64 => (80, 0, 0),
        Opcode::Ext80ToInt => (72, 0, 0),
        Opcode::Ext80Unary => (32, 0, 0),
        Opcode::Ext80Binary => (180, 0, 0),
        Opcode::Ext80Compare => (112, 0, 0),
        Opcode::Ext80Select => (8, 0, 0),
        Opcode::ScalarF64FixNan => (48, 0, 0),
        Opcode::PackedStringCompareImplicit | Opcode::PackedStringCompareExplicit => (192, 0, 0),
        Opcode::AtomicAddMem
        | Opcode::AtomicSubMem
        | Opcode::AtomicAndMem
        | Opcode::AtomicOrMem
        | Opcode::AtomicXorMem
        | Opcode::AtomicNegMem
        | Opcode::AtomicExchangeMem
        | Opcode::AtomicCompareExchangeMem => (80, 1, 0),
        Opcode::AtomicCompareExchangePairMem => (16, 0, 0),
        Opcode::LoadSegmentLimit => (0, 1, 2),
        _ => (0, 0, 0),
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
    poll_traps: Vec<poll::PollTrap>,
    point: EmissionPoint,
    allocation_mode: AllocationMode,
    last_source: Option<aarch64_ir::SourceId>,
    store_barrier_clean: bool,
    pending_load_barrier: bool,
}

impl<'a, 'code> Emitter<'a, 'code> {
    pub(super) fn new(
        superblock: &'a SuperBlock,
        layout: &'a Layout,
        allocation: &'a mut Allocation,
        config: CompileConfig,
        code: &'code mut [u32],
        allocation_mode: AllocationMode,
        pool: Option<&super::scratch::BufferPool>,
    ) -> Self {
        Self {
            superblock,
            layout,
            allocation,
            config,
            writer: CodeWriter::with_literal_pool(code),
            metadata: EmissionMetadata::new(superblock, pool),
            atomic_fallbacks: Vec::new(),
            poll_traps: Vec::new(),
            point: EmissionPoint::None,
            allocation_mode,
            last_source: None,
            store_barrier_clean: false,
            pending_load_barrier: false,
        }
    }

    #[inline(never)]
    pub(super) fn compile_superblock<B: StateBindings>(
        mut self,
        bindings: &B,
        pool: &super::scratch::BufferPool,
    ) -> Result<Emission, CompileError> {
        let control = control::emit(&mut self, bindings, pool)?;
        self.emit_poll_traps()?;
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
        if !self.config.source_map || source == self.last_source {
            return Ok(());
        }
        self.mark_source_slow(source)
    }

    #[inline(never)]
    fn mark_source_slow(
        &mut self,
        source: Option<aarch64_ir::SourceId>,
    ) -> Result<(), CompileError> {
        self.last_source = source;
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
        self.store_barrier_clean = false;
        self.pending_load_barrier = false;
    }

    pub(super) fn flush_load_barrier(&mut self) -> Result<(), CompileError> {
        if self.pending_load_barrier {
            self.pending_load_barrier = false;
            let writer = &mut self.writer;
            jit!(writer; dmb 0x9_i64)?;
        }
        Ok(())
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

    #[inline]
    fn emit_allocation_moves(&mut self, position: usize) -> Result<(), CompileError> {
        if !self.allocation.has_moves_before(position) {
            return Ok(());
        }
        self.emit_allocation_moves_slow(position)
    }

    #[cold]
    #[inline(never)]
    fn emit_allocation_moves_slow(&mut self, position: usize) -> Result<(), CompileError> {
        let (start, end) = self.allocation.move_range(position);
        for index in start..end {
            let movement = self.allocation.move_at(index);
            if let Err(error) = copies::emit_sequential_move(
                self,
                movement.source,
                movement.destination,
                movement.ty,
            ) {
                let site = self.layout.instruction(position).and_then(|inst| {
                    self.superblock
                        .instruction(inst)
                        .map(|instruction| LoweringSite::Instruction {
                            inst,
                            opcode: instruction.opcode(),
                        })
                });
                return Err(match site {
                    Some(site) => error.at(site),
                    None => error,
                });
            }
        }
        Ok(())
    }

    fn has_effective_moves_before(&self, position: usize) -> bool {
        self.allocation
            .moves_before(position)
            .any(|movement| movement.source != movement.destination)
    }

    fn scratch_vectors(&self, inst: InstId) -> RegisterSet<VectorClass> {
        self.allocation.scratch_vectors(inst, self.config)
    }

    fn location(&self, value: ValueId) -> Option<super::allocation::Location> {
        let block = self.point.block()?;
        self.allocation.location(
            self.superblock,
            self.layout.representatives(),
            block,
            self.point.instruction(),
            value,
        )
    }

    fn storage(&self, value: ValueId) -> ValueId {
        self.layout.representative(value)
    }

    fn contains(&self, value: ValueId) -> bool {
        self.allocation.contains(
            self.superblock,
            self.layout.representatives(),
            self.storage(value),
        )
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
    let (block_start, insts) = emitter
        .layout
        .instruction_slice(block)
        .ok_or(CompileError::InvalidBlock(block))?;
    let fuse_memory = emitter.config.fuse_memory_across_instructions;
    let mut nzcv = None;
    let mut idx = skip;

    while idx < insts.len() {
        let position = block_start + idx;
        let inst = insts[idx];
        let instruction = *emitter
            .superblock
            .instruction(inst)
            .unwrap_or_else(|| unreachable!("layout instructions must exist"));
        idx += 1;

        if emitter.allocation.is_redundant_state_access(position) {
            emitter.emit_allocation_moves(position)?;
            continue;
        }
        if instruction.opcode() == Opcode::X87CopyPush
            && let Some(pair) =
                detect_x87_copy_pop_pair(emitter, block, (position, inst, instruction))
        {
            emitter.store_barrier_clean = false;
            emitter.flush_load_barrier()?;
            if emit_x87_copy_pop_pair(emitter, bindings, &pair).map_err(|error| {
                error.at(LoweringSite::Instruction {
                    inst,
                    opcode: instruction.opcode(),
                })
            })? {
                idx += pair.instructions.len() - 1;
                continue;
            }
        }
        let next_pair = (fuse_memory
            && matches!(
                instruction.opcode(),
                Opcode::LoadMem | Opcode::Pop | Opcode::Push | Opcode::StoreMem
            ))
        .then(|| {
            let mut look_idx = idx;
            let mut skipped = 0;
            while look_idx < insts.len() {
                let next_position = block_start + look_idx;
                let next_inst = insts[look_idx];
                let next_instruction = *emitter
                    .superblock
                    .instruction(next_inst)
                    .unwrap_or_else(|| unreachable!("layout instructions must exist"));
                look_idx += 1;
                let next = (next_position, next_inst, next_instruction);
                let unused_noop =
                    matches!(instruction.opcode(), Opcode::LoadMem | Opcode::StoreMem)
                        && matches!(next.2.opcode(), Opcode::Immediate | Opcode::Nop)
                        && emitter
                            .superblock
                            .result_ids(next_inst)
                            .is_some_and(|results| {
                                results
                                    .into_iter()
                                    .all(|result| emitter.location(result).is_none())
                            });
                let stack_state_access = matches!(instruction.opcode(), Opcode::Pop | Opcode::Push)
                    && next.2.opcode() == Opcode::WriteState;
                if instruction.opcode() == Opcode::StoreMem && next.2.opcode() == Opcode::WriteState
                {
                    return None;
                }
                if !emitter.allocation.is_redundant_state_access(next.0)
                    && !unused_noop
                    && !stack_state_access
                {
                    return (next.2.opcode() == instruction.opcode()).then_some((skipped, next));
                }
                if !matches!(instruction.opcode(), Opcode::Pop | Opcode::Push)
                    && emitter.has_effective_moves_before(next.0)
                {
                    return None;
                }
                skipped += 1;
            }
            None
        })
        .flatten();
        if let Some((skipped, (next_position, next_inst, next_instruction))) = next_pair
            && (matches!(
                instruction.opcode(),
                Opcode::Pop | Opcode::Push | Opcode::StoreMem
            ) || !emitter.has_effective_moves_before(next_position))
        {
            if (match instruction.opcode() {
                Opcode::Pop => memory::pop_pair(
                    emitter,
                    (position, inst, instruction),
                    (next_position, next_inst, next_instruction),
                ),
                Opcode::Push => memory::push_pair(
                    emitter,
                    (position, inst, instruction),
                    (next_position, next_inst, next_instruction),
                ),
                Opcode::StoreMem => memory::store_pair(
                    emitter,
                    (position, inst, instruction),
                    (next_position, next_inst, next_instruction),
                ),
                Opcode::LoadMem => memory::load_pair(
                    emitter,
                    (position, inst, instruction),
                    (next_position, next_inst, next_instruction),
                ),
                _ => Ok(false),
            })
            .map_err(|error| {
                error.at(LoweringSite::Instruction {
                    inst,
                    opcode: instruction.opcode(),
                })
            })? {
                if instruction.opcode() == Opcode::Pop {
                    emitter.store_barrier_clean = false;
                }
                idx += skipped + 1;
                continue;
            }
        }
        if nzcv.is_none()
            && instruction
                .properties()
                .contains(OpProperties::IMPLICIT_NZCV_CLOBBER)
            && let Some(interval) = nzcv_interval(emitter, block, position, instruction)
        {
            nzcv = Some(interval);
            emitter.mark_source(instruction.source())?;
            jit!(
                &mut emitter.writer;
                mrs X(interval.register.index()), S3_3_C4_C2_0
            )?;
        }
        let grouped = matches!(instruction.opcode(), Opcode::ReadState | Opcode::WriteState)
            && !emitter.allocation.has_moves_before(position)
            && insts.get(idx).is_some_and(|&next_inst| {
                let next_position = block_start + idx;
                if emitter.allocation.has_moves_before(next_position)
                    || emitter.allocation.is_redundant_state_access(next_position)
                {
                    return false;
                }
                let next_instruction = *emitter
                    .superblock
                    .instruction(next_inst)
                    .unwrap_or_else(|| unreachable!("layout instructions must exist"));
                next_instruction.opcode() == instruction.opcode()
                    && next_instruction.source() == instruction.source()
            });
        if !grouped {
            if !preserves_store_barrier_inst(emitter.superblock, instruction) {
                emitter.store_barrier_clean = false;
                emitter.flush_load_barrier()?;
            }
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

        idx = emit_grouped_state_access(
            emitter,
            bindings,
            block_start,
            insts,
            idx,
            position,
            inst,
            instruction,
        )?;
    }
    emitter.flush_load_barrier()?;
    debug_assert!(nzcv.is_none());
    Ok(())
}

fn preserves_store_barrier_inst(superblock: &SuperBlock, instruction: Instruction) -> bool {
    let opcode = instruction.opcode();
    if preserves_store_barrier(opcode) {
        return true;
    }
    if matches!(opcode, Opcode::LoadMem | Opcode::LoadSignedMem)
        && let Some(operand) = aarch64_ir::MemoryOperand::decode(instruction.aux())
        && let Some(access) = superblock.memory_access(operand.access())
    {
        return access.order() == aarch64_ir::MemoryOrder::Relaxed;
    }
    false
}

const fn preserves_store_barrier(opcode: Opcode) -> bool {
    let props = opcode.properties();
    if !props.intersects(
        OpProperties::READS_MEMORY
            .union(OpProperties::WRITES_MEMORY)
            .union(OpProperties::BARRIER),
    ) && (!props.contains(OpProperties::MAY_FAULT)
        || props.contains(OpProperties::FLOATING_POINT))
    {
        return true;
    }
    matches!(opcode, Opcode::StoreMem | Opcode::StoreMemPair)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn emit_grouped_state_access<B: StateBindings>(
    emitter: &mut Emitter<'_, '_>,
    bindings: &B,
    block_start: usize,
    insts: &[InstId],
    mut idx: usize,
    position: usize,
    inst: InstId,
    instruction: Instruction,
) -> Result<usize, CompileError> {
    let mut stack_writes = [(position, inst); 32];
    let mut stack_len = 1_usize;
    let mut overflow_writes: Option<Vec<(usize, InstId)>> = None;
    while idx < insts.len() {
        let next_position = block_start + idx;
        let next_inst = insts[idx];
        if emitter.allocation.has_moves_before(next_position)
            || emitter.allocation.is_redundant_state_access(next_position)
        {
            break;
        }
        let next_instruction = *emitter
            .superblock
            .instruction(next_inst)
            .unwrap_or_else(|| unreachable!("layout instructions must exist"));
        if next_instruction.opcode() != instruction.opcode()
            || next_instruction.source() != instruction.source()
        {
            break;
        }
        idx += 1;
        if let Some(vec) = overflow_writes.as_mut() {
            vec.push((next_position, next_inst));
        } else if stack_len < stack_writes.len() {
            stack_writes[stack_len] = (next_position, next_inst);
            stack_len += 1;
        } else {
            let mut vec = Vec::with_capacity(stack_writes.len() * 2);
            vec.extend_from_slice(&stack_writes);
            vec.push((next_position, next_inst));
            overflow_writes = Some(vec);
        }
    }
    emitter.mark_source(instruction.source())?;
    let slice = overflow_writes
        .as_deref()
        .unwrap_or(&stack_writes[..stack_len]);
    if instruction.opcode() == Opcode::ReadState {
        state::read_batch(emitter, bindings, slice)?;
    } else {
        state::write_batch(emitter, bindings, slice)?;
    }
    Ok(idx)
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
        let check = next()?;
        (Some((candidate, check)), next()?)
    } else {
        (None, candidate)
    };
    let mut instructions = Vec::with_capacity(if pending.is_some() { 4 } else { 2 });
    instructions.push(first);
    if let Some((status, check)) = pending {
        instructions.extend([status, check]);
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
    if operation.target() != X87StackIndex::TOP || operation.pop_count() != X87PopCount::One {
        return None;
    }
    if let Some((status, check)) = pending {
        let status_results = [
            emitter.superblock.result_id(status.1, 0)?,
            emitter.superblock.result_id(status.1, 1)?,
        ];
        if check.2.opcode() != Opcode::X87CheckExceptions
            || status.2.source() != check.2.source()
            || status.2.source() != store.2.source()
            || emitter.superblock.operands(check.1)? != &status_results[1..]
            || emitter.superblock.use_count(status_results[0]) != Some(0)
            || emitter.superblock.use_count(status_results[1]) != Some(1)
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

#[inline(never)]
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

    let ext80_span = first.opcode().is_ext80_discardable_nzcv();
    for (relative, &inst) in instructions.get(offset..)?.iter().enumerate() {
        let position = start + relative;
        let instruction = *emitter.superblock.instruction(inst)?;
        let reads_nzcv = matches!(
            instruction.opcode(),
            Opcode::LoadNzcv
                | Opcode::NzcvSelect
                | Opcode::SelectNzcv
                | Opcode::ConditionalIncrement
                | Opcode::AbsNzcv
                | Opcode::Adc
                | Opcode::Sbb
                | Opcode::AdcWithFlags
                | Opcode::SbbWithFlags
                | Opcode::NarrowAdc
                | Opcode::NarrowSbb
                | Opcode::ShiftFlags
                | Opcode::RotateFlags
                | Opcode::CarryInvert
                | Opcode::AxFlag
                | Opcode::RmifNzcv
                | Opcode::WriteRflags
                | Opcode::InvalidateFlags
        );
        let same_span = instruction.source() == Some(source)
            || (ext80_span
                && matches!(
                    instruction.opcode(),
                    Opcode::Ext80Binary
                        | Opcode::Ext80Unary
                        | Opcode::Ext80Const
                        | Opcode::Ext80Select
                        | Opcode::Ext80ToF32
                        | Opcode::Ext80ToF64
                        | Opcode::Ext80ToInt
                        | Opcode::F64ToExt80
                        | Opcode::I64ToExt80
                        | Opcode::ScalarF64FixNan
                        | Opcode::Copy
                ));
        if !same_span
            || reads_nzcv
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

    #[inline]
    fn operands<const N: usize>(&self) -> Result<[ValueId; N], CompileError> {
        self.emitter
            .superblock
            .instruction_operands(&self.instruction)
            .and_then(|operands| operands.try_into().ok())
            .ok_or(CompileError::InvalidInstruction(self.inst))
    }

    #[inline]
    fn results<const N: usize>(&self) -> Result<[ValueId; N], CompileError> {
        if usize::from(self.instruction.result_count()) != N {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let start = self.instruction.result_start() as usize;
        Ok(core::array::from_fn(|index| {
            aarch64_ir::ArenaId::from_index(start + index)
                .unwrap_or_else(|| unreachable!("verified result range must exist"))
        }))
    }

    #[inline(always)]
    fn input_location(&mut self, value: ValueId) -> Option<super::allocation::Location> {
        if let Some((location, cursor)) = self.emitter.allocation.input_location(
            self.emitter.layout.representatives(),
            self.position,
            value,
            self.input_cursor,
        ) {
            self.input_cursor = cursor;
            return location;
        }
        self.emitter.location(value)
    }

    fn rewind_inputs(&mut self) {
        self.input_cursor = 0;
    }

    #[inline]
    fn result_location(&self, value: ValueId) -> Option<super::allocation::Location> {
        self.emitter.allocation.result_location(value)
    }

    pub(super) fn needed(&self, value: ValueId) -> bool {
        self.emitter.contains(value)
    }
}
