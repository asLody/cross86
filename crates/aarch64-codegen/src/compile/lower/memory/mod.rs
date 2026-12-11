use aarch64_asm::{BranchRelocKind, enc, jit, patch_relocation};
use core::num::NonZeroU32;

use aarch64_ir::{
    AccessSize, Alignment, CacheLineAccess, CacheLineOp, CachePolicy, ElementSize, FaultMode,
    FenceKind, InstId, Instruction, MemoryAccess, MemoryId, MemoryOffset, MemoryOperand,
    MemoryOrder, Opcode, PrefetchKind, RestartMode, StateSlot, StringCompareAccess, StringRepeat,
    StringScanAccess, ValueId, VectorBinaryKind, VectorBinaryOp, VectorElementMemory,
};

use super::copies::ParallelCopy;
use super::integer::{Width, emit_constant, emit_move, emit_spill_store, immediate, width};
use super::vector::emit_move as emit_vector_move;
use super::{CompileError, Emitter, LowerCtx, Scratch, ScratchRequest};
use crate::compile::SpillSlot;
use crate::compile::allocation::Location;
use crate::compile::output::{
    CompiledAtomicSlowPath, CompiledFault, CompiledFaultKind, CompiledFlagSnapshot,
    CompiledMemoryFault, CompiledRecoveryValue, CompiledTsoPatch, MemoryAccessKind, RecoveryScalar,
};
use crate::compile::selection::{
    AddressMode, MemoryAddress, SelectedMemory, narrow_store_input, uses_vector_register,
};
use crate::{
    Aarch64Features, Gpr, GprClass, RegisterSet, StringFaultSemantics, VectorClass, VectorRegister,
};

mod atomic;
mod scalar;
mod string;

pub(super) use atomic::{AtomicFallback, AtomicOp};
use scalar::*;

#[derive(Copy, Clone)]
struct ScheduledPop {
    position: usize,
    inst: InstId,
    instruction: Instruction,
    address: ValueId,
    next: ValueId,
    value: ValueId,
    access: MemoryAccess,
}

impl ScheduledPop {
    fn new(
        superblock: &aarch64_ir::SuperBlock,
        scheduled: (usize, InstId, Instruction),
    ) -> Option<Self> {
        let (position, inst, instruction) = scheduled;
        let operands = superblock.operands(inst)?;
        if operands.len() != 1 {
            return None;
        }
        Some(Self {
            position,
            inst,
            instruction,
            address: operands[0],
            next: superblock.result_id(inst, 0)?,
            value: superblock.result_id(inst, 1)?,
            access: stack_access(superblock, instruction)?,
        })
    }

    fn pairs_with(self, next: Self) -> bool {
        self.next == next.address
            && self.access == next.access
            && matches!(self.access.size(), AccessSize::Qword)
            && matches!(self.access.order(), MemoryOrder::Relaxed)
    }
}

#[derive(Copy, Clone)]
struct ScheduledPush {
    position: usize,
    inst: InstId,
    instruction: Instruction,
    value: ValueId,
    address: ValueId,
    next: ValueId,
    stored: ValueId,
    access: MemoryAccess,
}

#[derive(Copy, Clone)]
struct ScheduledStore {
    position: usize,
    inst: InstId,
    instruction: Instruction,
    value: ValueId,
    base: ValueId,
    resolved_base: ValueId,
    access: MemoryAccess,
    offset: i32,
}

#[derive(Copy, Clone)]
enum StoreSource {
    Register(Gpr),
    Zero,
}

#[derive(Copy, Clone)]
struct ScheduledLoad {
    position: usize,
    inst: InstId,
    instruction: Instruction,
    base: ValueId,
    resolved_base: ValueId,
    value: ValueId,
    access: MemoryAccess,
    offset: i32,
}

impl ScheduledLoad {
    fn new(
        superblock: &aarch64_ir::SuperBlock,
        scheduled: (usize, InstId, Instruction),
    ) -> Option<Self> {
        let (position, inst, instruction) = scheduled;
        let [base, _] = superblock.operands(inst)? else {
            return None;
        };
        if instruction.opcode() != aarch64_ir::Opcode::LoadMem {
            return None;
        }
        let operand = MemoryOperand::decode(instruction.aux())?;
        let access = *superblock.memory_access(operand.access())?;
        let bytes = i32::from(access.size().bytes());
        let offset = match operand.offset() {
            MemoryOffset::Base => 0,
            MemoryOffset::Scaled(offset) => i32::from(offset) * bytes,
            MemoryOffset::Unscaled(offset) => i32::from(offset),
            MemoryOffset::Register { .. } | MemoryOffset::RegisterSigned32 { .. } => return None,
        };
        Some(Self {
            position,
            inst,
            instruction,
            base: *base,
            resolved_base: superblock.resolve_alias(*base)?,
            value: superblock.result_id(inst, 0)?,
            access,
            offset,
        })
    }

    fn pairing(self, next: Self) -> Option<(i32, bool)> {
        let bytes = i32::from(self.access.size().bytes());
        let compatible = self.resolved_base == next.resolved_base
            && self.access == next.access
            && matches!(
                self.access.size(),
                AccessSize::Dword | AccessSize::Qword | AccessSize::Vec128
            )
            && self.access.order() == MemoryOrder::Relaxed
            && self.access.cache() == CachePolicy::Temporal
            && self.offset % bytes == 0;
        let (offset, reversed) = if self.offset.checked_add(bytes) == Some(next.offset) {
            (self.offset, false)
        } else if next.offset.checked_add(bytes) == Some(self.offset) {
            (next.offset, true)
        } else {
            return None;
        };
        (compatible && (-64..=63).contains(&(offset / bytes))).then_some((offset, reversed))
    }
}

impl ScheduledStore {
    fn new(
        superblock: &aarch64_ir::SuperBlock,
        scheduled: (usize, InstId, Instruction),
    ) -> Option<Self> {
        let (position, inst, instruction) = scheduled;
        let [value, base, _] = superblock.operands(inst)? else {
            return None;
        };
        if instruction.opcode() != aarch64_ir::Opcode::StoreMem {
            return None;
        }
        let operand = MemoryOperand::decode(instruction.aux())?;
        let access = *superblock.memory_access(operand.access())?;
        let bytes = i32::from(access.size().bytes());
        let offset = match operand.offset() {
            MemoryOffset::Base => 0,
            MemoryOffset::Scaled(offset) => i32::from(offset) * bytes,
            MemoryOffset::Unscaled(offset) => i32::from(offset),
            MemoryOffset::Register { .. } | MemoryOffset::RegisterSigned32 { .. } => return None,
        };
        Some(Self {
            position,
            inst,
            instruction,
            value: *value,
            base: *base,
            resolved_base: superblock.resolve_alias(*base)?,
            access,
            offset,
        })
    }

    fn pairing(self, next: Self) -> Option<(i32, bool)> {
        let bytes = i32::from(self.access.size().bytes());
        let compatible = self.resolved_base == next.resolved_base
            && self.access == next.access
            && matches!(
                self.access.size(),
                AccessSize::Dword | AccessSize::Qword | AccessSize::Vec128
            )
            && self.access.order() == MemoryOrder::Relaxed
            && self.access.cache() == CachePolicy::Temporal
            && self.offset % bytes == 0;
        let (offset, reversed) = if self.offset.checked_add(bytes) == Some(next.offset) {
            (self.offset, false)
        } else if next.offset.checked_add(bytes) == Some(self.offset) {
            (next.offset, true)
        } else {
            return None;
        };
        (compatible && (-64..=63).contains(&(offset / bytes))).then_some((offset, reversed))
    }
}

impl ScheduledPush {
    fn new(
        superblock: &aarch64_ir::SuperBlock,
        scheduled: (usize, InstId, Instruction),
    ) -> Option<Self> {
        let (position, inst, instruction) = scheduled;
        let [value, address] = superblock.operands(inst)? else {
            return None;
        };
        Some(Self {
            position,
            inst,
            instruction,
            value: *value,
            address: *address,
            next: superblock.result_id(inst, 0)?,
            stored: superblock.result_id(inst, 1)?,
            access: stack_access(superblock, instruction)?,
        })
    }

    fn pairs_with(self, next: Self) -> bool {
        self.next == next.address
            && self.access == next.access
            && matches!(self.access.size(), AccessSize::Qword)
            && matches!(self.access.order(), MemoryOrder::Relaxed)
    }
}

#[derive(Copy, Clone)]
struct PopRegisters {
    base: Gpr,
    first: Gpr,
    second: Gpr,
    relocate: Option<(Gpr, Gpr)>,
}

impl PopRegisters {
    fn resolve(
        emitter: &Emitter<'_, '_>,
        first: ScheduledPop,
        second: ScheduledPop,
    ) -> Option<Self> {
        let first_position = first.position;
        let second_position = second.position;
        let block = emitter.point.block()?;
        let location = |pop: ScheduledPop, value| {
            emitter.allocation.location(
                emitter.superblock,
                emitter.layout.representatives(),
                block,
                Some((pop.position, pop.inst)),
                value,
            )
        };
        let (
            Location::Gpr(base),
            Location::Gpr(first_base),
            Location::Gpr(first),
            Location::Gpr(second_input),
            Location::Gpr(second_base),
            Location::Gpr(second),
        ) = (
            location(first, first.address)?,
            location(first, first.next)?,
            location(first, first.value)?,
            location(second, second.address)?,
            location(second, second.next)?,
            location(second, second.value)?,
        )
        else {
            return None;
        };
        if base == first_base
            && base == second_input
            && base == second_base
            && first != second
            && first != base
            && second != base
        {
            return Some(Self {
                base,
                first,
                second,
                relocate: None,
            });
        }

        let expected_source = Location::Gpr(first_base);
        let expected_destination = Location::Gpr(second_base);
        let mut absorbed = 0;
        for position in first_position + 1..=second_position {
            for movement in emitter.allocation.moves_before(position) {
                if movement.source == movement.destination {
                    continue;
                }
                if movement.source != expected_source
                    || movement.destination != expected_destination
                {
                    return None;
                }
                absorbed += 1;
            }
        }
        if absorbed == 0
            && first_base == second_input
            && first_base == second_base
            && base != first_base
            && first != second
            && first != first_base
            && second != first_base
        {
            return Some(Self {
                base: first_base,
                first,
                second,
                relocate: Some((first_base, base)),
            });
        }
        (absorbed == 1
            && second_input == second_base
            && first_base != second_base
            && first != second
            && first != second_base
            && second != second_base)
            .then_some(Self {
                base: second_base,
                first,
                second,
                relocate: Some((second_base, base)),
            })
    }
}

#[derive(Copy, Clone)]
struct PushRegisters {
    base: Gpr,
    first: u8,
    second: u8,
    relocate: Option<(Gpr, Gpr)>,
}

impl PushRegisters {
    fn resolve(
        emitter: &Emitter<'_, '_>,
        first: ScheduledPush,
        second: ScheduledPush,
    ) -> Option<Self> {
        let first_position = first.position;
        let second_position = second.position;
        let block = emitter.point.block()?;
        let location = |push: ScheduledPush, value| {
            emitter.allocation.location(
                emitter.superblock,
                emitter.layout.representatives(),
                block,
                Some((push.position, push.inst)),
                value,
            )
        };
        let (
            Location::Gpr(base),
            Location::Gpr(first_next),
            Location::Gpr(second_input),
            Location::Gpr(second_next),
        ) = (
            location(first, first.address)?,
            location(first, first.next)?,
            location(second, second.address)?,
            location(second, second.next)?,
        )
        else {
            return None;
        };
        let value_register = |push, value| match location(push, value) {
            Some(Location::Gpr(register)) => Some(register.index()),
            None if immediate(emitter.superblock, value) == Some(0) => Some(31),
            None | Some(Location::Spill(_) | Location::Vector(_)) => None,
        };
        let first_value = value_register(first, first.value)?;
        let second_value = value_register(second, second.value)?;
        let stored_matches = |push, stored, value| match location(push, stored) {
            None => true,
            Some(Location::Gpr(register)) => register.index() == value,
            Some(Location::Spill(_) | Location::Vector(_)) => false,
        };
        if base == first_next
            && base == second_input
            && base == second_next
            && first_value != base.index()
            && second_value != base.index()
            && stored_matches(first, first.stored, first_value)
            && stored_matches(second, second.stored, second_value)
        {
            return Some(Self {
                base,
                first: first_value,
                second: second_value,
                relocate: None,
            });
        }

        let expected_source = Location::Gpr(first_next);
        let expected_destination = Location::Gpr(second_next);
        let mut absorbed = 0;
        for position in first_position + 1..=second_position {
            for movement in emitter.allocation.moves_before(position) {
                if movement.source == movement.destination {
                    continue;
                }
                if movement.source != expected_source
                    || movement.destination != expected_destination
                {
                    return None;
                }
                absorbed += 1;
            }
        }
        if absorbed == 0
            && base == first_next
            && base == second_input
            && base != second_next
            && first_value != second_next.index()
            && second_value != second_next.index()
            && stored_matches(first, first.stored, first_value)
            && stored_matches(second, second.stored, second_value)
        {
            return Some(Self {
                base: second_next,
                first: first_value,
                second: second_value,
                relocate: Some((second_next, base)),
            });
        }
        (absorbed == 1
            && base == first_next
            && second_input == second_next
            && first_next != second_next
            && first_value != second_next.index()
            && second_value != second_next.index()
            && stored_matches(first, first.stored, first_value)
            && stored_matches(second, second.stored, second_value))
        .then_some(Self {
            base: second_next,
            first: first_value,
            second: second_value,
            relocate: Some((second_next, base)),
        })
    }
}

pub(super) fn push_pair(
    emitter: &mut Emitter<'_, '_>,
    first: (usize, InstId, Instruction),
    second: (usize, InstId, Instruction),
) -> Result<bool, CompileError> {
    let Some(first) = ScheduledPush::new(emitter.superblock, first) else {
        return Ok(false);
    };
    let Some(second) = ScheduledPush::new(emitter.superblock, second) else {
        return Ok(false);
    };
    if emitter.superblock.use_count(first.next) != Some(1) {
        return Ok(false);
    }
    let Some(registers) = first
        .pairs_with(second)
        .then(|| PushRegisters::resolve(emitter, first, second))
        .flatten()
    else {
        return Ok(false);
    };

    emitter.flush_load_barrier()?;
    emitter.emit_allocation_moves(first.position)?;
    emitter.mark_source(first.instruction.source())?;
    emitter.enter_instruction(first.position, first.inst);
    if let Some((destination, source)) = registers.relocate {
        emit_move(&mut emitter.writer, Width::X64, destination, source)?;
    }
    let fault = u32::try_from(emitter.writer.pos()).map_err(|_| CompileError::CodeTooLarge)?;
    jit!(&mut emitter.writer;
        stp X(registers.second), X(registers.first),
            [X(registers.base.index()), #-16]!
    )?;

    let scratch = emitter.allocation.scratch_gprs(first.inst, emitter.config);
    let mut ctx = LowerCtx::new(
        emitter,
        first.position,
        first.inst,
        first.instruction,
        scratch,
    );
    if let Some(flags) = ctx.emitter.superblock.recovery_flags(first.inst) {
        super::recovery::record(&mut ctx, flags)?;
        ctx.rewind_inputs();
    }
    ctx.record_memory(fault, MemoryAccessKind::Store, first.access)?;

    emitter.emit_allocation_moves(second.position)?;
    emitter.mark_source(second.instruction.source())?;
    emitter.enter_instruction(second.position, second.inst);
    Ok(true)
}

pub(super) fn store_pair(
    emitter: &mut Emitter<'_, '_>,
    first: (usize, InstId, Instruction),
    second: (usize, InstId, Instruction),
) -> Result<bool, CompileError> {
    let Some(first) = ScheduledStore::new(emitter.superblock, first) else {
        return Ok(false);
    };
    let Some(second) = ScheduledStore::new(emitter.superblock, second) else {
        return Ok(false);
    };
    let Some((pair_offset, reversed)) = first.pairing(second) else {
        return Ok(false);
    };
    if (first.position + 1..=second.position)
        .any(|position| emitter.has_effective_moves_before(position))
    {
        return Ok(false);
    }
    let Some(block) = emitter.point.block() else {
        return Ok(false);
    };
    let Some(Location::Gpr(first_base)) = emitter.allocation.location(
        emitter.superblock,
        emitter.layout.representatives(),
        block,
        Some((first.position, first.inst)),
        first.base,
    ) else {
        return Ok(false);
    };
    if first.access.size() == AccessSize::Vec128 {
        let vector_location = |store: ScheduledStore, value| {
            emitter.allocation.location(
                emitter.superblock,
                emitter.layout.representatives(),
                block,
                Some((store.position, store.inst)),
                value,
            )
        };
        let (Some(Location::Vector(first_value)), Some(Location::Vector(second_value))) = (
            vector_location(first, first.value),
            vector_location(second, second.value),
        ) else {
            return Ok(false);
        };
        emitter.flush_load_barrier()?;
        emitter.emit_allocation_moves(first.position)?;
        emitter.mark_source(first.instruction.source())?;
        emitter.enter_instruction(first.position, first.inst);
        let fault = u32::try_from(emitter.writer.pos()).map_err(|_| CompileError::CodeTooLarge)?;
        let (low, high) = if reversed {
            (second_value, first_value)
        } else {
            (first_value, second_value)
        };
        emitter.writer.emit_word(enc::stp_simd_off(
            2,
            low.index().into(),
            high.index().into(),
            first_base.index().into(),
            pair_offset / 16,
        ))?;
        let scratch = emitter.allocation.scratch_gprs(first.inst, emitter.config);
        let mut ctx = LowerCtx::new(
            emitter,
            first.position,
            first.inst,
            first.instruction,
            scratch,
        );
        if let Some(flags) = ctx.emitter.superblock.recovery_flags(first.inst) {
            super::recovery::record(&mut ctx, flags)?;
            ctx.rewind_inputs();
        }
        ctx.record_memory(fault, MemoryAccessKind::Store, first.access)?;
        emitter.emit_allocation_moves(second.position)?;
        emitter.mark_source(second.instruction.source())?;
        emitter.enter_instruction(second.position, second.inst);
        return Ok(true);
    }
    let store_source = |store: ScheduledStore, value| {
        if let Some(value) = immediate(emitter.superblock, value) {
            return (value == 0).then_some(StoreSource::Zero);
        }
        match emitter.allocation.location(
            emitter.superblock,
            emitter.layout.representatives(),
            block,
            Some((store.position, store.inst)),
            value,
        ) {
            Some(Location::Gpr(register)) => Some(StoreSource::Register(register)),
            None | Some(Location::Spill(_) | Location::Vector(_)) => None,
        }
    };
    let Some(first_source) = store_source(first, first.value) else {
        return Ok(false);
    };
    let Some(second_source) = store_source(second, second.value) else {
        return Ok(false);
    };
    emitter.flush_load_barrier()?;
    emitter.emit_allocation_moves(first.position)?;
    let first_value = match first_source {
        StoreSource::Register(register) => register.index(),
        StoreSource::Zero => 31,
    };
    let second_value = match second_source {
        StoreSource::Register(register) => register.index(),
        StoreSource::Zero => 31,
    };
    emitter.mark_source(first.instruction.source())?;
    emitter.enter_instruction(first.position, first.inst);
    let fault = u32::try_from(emitter.writer.pos()).map_err(|_| CompileError::CodeTooLarge)?;
    let sf = u32::from(first.access.size() == AccessSize::Qword);
    let (low, high) = if reversed {
        (second_value, first_value)
    } else {
        (first_value, second_value)
    };
    emitter.writer.emit_word(enc::stp_off(
        sf,
        low.into(),
        high.into(),
        first_base.index().into(),
        pair_offset / i32::from(first.access.size().bytes()),
    ))?;

    let scratch = emitter.allocation.scratch_gprs(first.inst, emitter.config);
    let mut ctx = LowerCtx::new(
        emitter,
        first.position,
        first.inst,
        first.instruction,
        scratch,
    );
    if let Some(flags) = ctx.emitter.superblock.recovery_flags(first.inst) {
        super::recovery::record(&mut ctx, flags)?;
        ctx.rewind_inputs();
    }
    ctx.record_memory(fault, MemoryAccessKind::Store, first.access)?;

    emitter.emit_allocation_moves(second.position)?;
    emitter.mark_source(second.instruction.source())?;
    emitter.enter_instruction(second.position, second.inst);
    Ok(true)
}

pub(super) fn load_pair(
    emitter: &mut Emitter<'_, '_>,
    first: (usize, InstId, Instruction),
    second: (usize, InstId, Instruction),
) -> Result<bool, CompileError> {
    let Some(first) = ScheduledLoad::new(emitter.superblock, first) else {
        return Ok(false);
    };
    let Some(second) = ScheduledLoad::new(emitter.superblock, second) else {
        return Ok(false);
    };
    let Some((pair_offset, reversed)) = first.pairing(second) else {
        return Ok(false);
    };
    let Some(block) = emitter.point.block() else {
        return Ok(false);
    };
    let location = |load: ScheduledLoad, value| {
        emitter.allocation.location(
            emitter.superblock,
            emitter.layout.representatives(),
            block,
            Some((load.position, load.inst)),
            value,
        )
    };
    let (Some(Location::Gpr(base)),) = (location(first, first.base),) else {
        return Ok(false);
    };

    if first.access.size() == AccessSize::Vec128 {
        let (Some(Location::Vector(first_value)), Some(Location::Vector(second_value))) =
            (location(first, first.value), location(second, second.value))
        else {
            return Ok(false);
        };
        // LDP defines both outputs at the first guest load. The second output
        // must already be dead there or it can clobber guest state too early.
        if first_value == second_value
            || !emitter.scratch_vectors(first.inst).contains(second_value)
        {
            return Ok(false);
        }
        emitter.emit_allocation_moves(first.position)?;
        emitter.mark_source(first.instruction.source())?;
        emitter.enter_instruction(first.position, first.inst);
        let fault = u32::try_from(emitter.writer.pos()).map_err(|_| CompileError::CodeTooLarge)?;
        let (low, high) = if reversed {
            (second_value, first_value)
        } else {
            (first_value, second_value)
        };
        emitter.writer.emit_word(enc::ldp_simd_off(
            2,
            low.index().into(),
            high.index().into(),
            base.index().into(),
            pair_offset / 16,
        ))?;
        let scratch = emitter.allocation.scratch_gprs(first.inst, emitter.config);
        let mut ctx = LowerCtx::new(
            emitter,
            first.position,
            first.inst,
            first.instruction,
            scratch,
        );
        if let Some(flags) = ctx.emitter.superblock.recovery_flags(first.inst) {
            super::recovery::record(&mut ctx, flags)?;
            ctx.rewind_inputs();
        }
        ctx.record_memory(fault, MemoryAccessKind::Load, first.access)?;
        emitter.mark_source(second.instruction.source())?;
        emitter.enter_instruction(second.position, second.inst);
        return Ok(true);
    }

    let (Some(Location::Gpr(first_value)), Some(Location::Gpr(second_value))) =
        (location(first, first.value), location(second, second.value))
    else {
        return Ok(false);
    };
    // The allocator normally makes the second destination available only at
    // the second load. Pair only when it is already free at the first load.
    if first_value == second_value
        || first_value == base
        || second_value == base
        || !emitter
            .allocation
            .scratch_gprs(first.inst, emitter.config)
            .contains(second_value)
    {
        return Ok(false);
    }

    emitter.emit_allocation_moves(first.position)?;
    emitter.mark_source(first.instruction.source())?;
    emitter.enter_instruction(first.position, first.inst);
    let fault = u32::try_from(emitter.writer.pos()).map_err(|_| CompileError::CodeTooLarge)?;
    let sf = u32::from(first.access.size() == AccessSize::Qword);
    let (low, high) = if reversed {
        (second_value, first_value)
    } else {
        (first_value, second_value)
    };
    emitter.writer.emit_word(enc::ldp_off(
        sf,
        low.index().into(),
        high.index().into(),
        base.index().into(),
        pair_offset / i32::from(first.access.size().bytes()),
    ))?;

    let scratch = emitter.allocation.scratch_gprs(first.inst, emitter.config);
    let mut ctx = LowerCtx::new(
        emitter,
        first.position,
        first.inst,
        first.instruction,
        scratch,
    );
    if let Some(flags) = ctx.emitter.superblock.recovery_flags(first.inst) {
        super::recovery::record(&mut ctx, flags)?;
        ctx.rewind_inputs();
    }
    ctx.record_memory(fault, MemoryAccessKind::Load, first.access)?;

    emitter.mark_source(second.instruction.source())?;
    emitter.enter_instruction(second.position, second.inst);
    Ok(true)
}

pub(super) fn pop_pair(
    emitter: &mut Emitter<'_, '_>,
    first: (usize, InstId, Instruction),
    second: (usize, InstId, Instruction),
) -> Result<bool, CompileError> {
    let Some(first) = ScheduledPop::new(emitter.superblock, first) else {
        return Ok(false);
    };
    let Some(second) = ScheduledPop::new(emitter.superblock, second) else {
        return Ok(false);
    };
    if emitter.superblock.use_count(first.next) != Some(1) {
        return Ok(false);
    }
    let Some(registers) = first
        .pairs_with(second)
        .then(|| PopRegisters::resolve(emitter, first, second))
        .flatten()
    else {
        return Ok(false);
    };

    emitter.flush_load_barrier()?;
    emitter.emit_allocation_moves(first.position)?;
    emitter.mark_source(first.instruction.source())?;
    emitter.enter_instruction(first.position, first.inst);
    if let Some((destination, source)) = registers.relocate {
        emit_move(&mut emitter.writer, Width::X64, destination, source)?;
    }
    let fault = u32::try_from(emitter.writer.pos()).map_err(|_| CompileError::CodeTooLarge)?;
    jit!(&mut emitter.writer;
        ldp X(registers.first.index()), X(registers.second.index()),
            [X(registers.base.index())], #16
    )?;

    let scratch = emitter.allocation.scratch_gprs(first.inst, emitter.config);
    let mut ctx = LowerCtx::new(
        emitter,
        first.position,
        first.inst,
        first.instruction,
        scratch,
    );
    if let Some(flags) = ctx.emitter.superblock.recovery_flags(first.inst) {
        super::recovery::record(&mut ctx, flags)?;
        ctx.rewind_inputs();
    }
    ctx.record_memory(fault, MemoryAccessKind::Load, first.access)?;

    emitter.mark_source(second.instruction.source())?;
    emitter.enter_instruction(second.position, second.inst);
    Ok(true)
}

fn stack_access(
    superblock: &aarch64_ir::SuperBlock,
    instruction: Instruction,
) -> Option<MemoryAccess> {
    let raw = u32::try_from(instruction.aux())
        .ok()
        .and_then(NonZeroU32::new)?;
    superblock.memory_access(MemoryId::from_raw(raw)).copied()
}

impl LowerCtx<'_, '_, '_> {
    fn copy_inputs(&mut self, inputs: &[(Gpr, ValueId)]) -> Result<(), CompileError> {
        let mut copies = ParallelCopy::new();
        for &(destination, source) in inputs {
            copies.push(self.emitter, Location::Gpr(destination), source)?;
        }
        copies.emit(self.emitter)
    }

    fn finish_working_output(
        &mut self,
        result: ValueId,
        source: Gpr,
        width: Width,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        match self.result_location(result) {
            Some(Location::Gpr(destination)) => {
                emit_move(&mut self.emitter.writer, width, destination, source)
            }
            Some(Location::Spill(slot)) => emit_spill_store(
                &mut self.emitter.writer,
                self.emitter.config.spill_offset,
                source,
                slot,
            ),
            Some(Location::Vector(_)) => Err(CompileError::InvalidValue(result)),
            None => Err(self.emitter.missing_location(result)),
        }
    }

    fn copy_to(
        &mut self,
        destination: Gpr,
        value: ValueId,
        width: Width,
    ) -> Result<(), CompileError> {
        if let Some(value) = immediate(self.emitter.superblock, value) {
            emit_constant(&mut self.emitter.writer, width, destination, value)?;
            return Ok(());
        }
        let checkpoint = self.scratch.checkpoint();
        let source = self.input(value, width)?;
        emit_move(&mut self.emitter.writer, width, destination, source)?;
        self.scratch.restore(checkpoint);
        Ok(())
    }

    fn selected_memory_operand(
        &self,
        base: ValueId,
        index: ValueId,
    ) -> Result<SelectedMemory, CompileError> {
        let operand =
            MemoryOperand::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        self.select_memory_operand(base, index, operand)
    }

    fn select_memory_operand(
        &self,
        base: ValueId,
        index: ValueId,
        operand: MemoryOperand,
    ) -> Result<SelectedMemory, CompileError> {
        let access = self
            .emitter
            .superblock
            .memory_access(operand.access())
            .copied()
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let mode = match operand.offset() {
            MemoryOffset::Base => AddressMode::Base,
            MemoryOffset::Scaled(offset) => AddressMode::Scaled(offset),
            MemoryOffset::Unscaled(offset) => AddressMode::Unscaled(offset),
            MemoryOffset::Register { scaled } => AddressMode::Register { index, scaled },
            MemoryOffset::RegisterSigned32 { scaled } => {
                AddressMode::RegisterSigned32 { index, scaled }
            }
        };
        Ok(SelectedMemory::new(access, MemoryAddress::new(base, mode)))
    }

    pub(super) fn prefetch(&mut self, address: ValueId) -> Result<(), CompileError> {
        let kind =
            PrefetchKind::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let address = self.input(address, Width::X64)?;
        let hint = i64::from(kind as u8);
        jit!(self.writer(); prfm #hint, [X(address.index())])?;
        Ok(())
    }

    pub(super) fn alignment_check(&mut self, address: ValueId) -> Result<(), CompileError> {
        let Alignment::Known(log2) =
            Alignment::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?
        else {
            return Err(CompileError::InvalidInstruction(self.inst));
        };
        let address = self.input(address, Width::X64)?;
        let test = self.scratch.take()?;
        let mask = (1_i64 << log2) - 1;
        let writer = &mut self.emitter.writer;
        jit!(writer; and X(test.index()), X(address.index()), mask)?;
        let aligned = writer.pos();
        jit!(writer; cbz X(test.index()), 0_i64)?;
        let fault = writer.pos();
        jit!(writer; hlt 0xc086_i64)?;
        let done = writer.pos();
        patch_relocation(writer, aligned, done, BranchRelocKind::Cbz19)?;

        let word_offset = u32::try_from(fault).map_err(|_| CompileError::CodeTooLarge)?;
        let guest_ip = self
            .instruction
            .source()
            .and_then(|source| self.emitter.superblock.source(source))
            .map(|source| source.ip())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        self.emitter.metadata.faults.push(CompiledFault {
            word_offset,
            guest_ip,
            kind: CompiledFaultKind::Trap(aarch64_ir::TrapKind::GeneralProtection {
                error_code: 0,
            }),
        });
        Ok(())
    }

    pub(super) fn load_mem_pair(
        &mut self,
        low: ValueId,
        high: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let selected = self.selected_memory_operand(base, index)?;
        self.load_pair_selected(low, high, selected)
    }

    fn load_pair_selected(
        &mut self,
        low: ValueId,
        high: ValueId,
        selected: SelectedMemory,
    ) -> Result<(), CompileError> {
        let access = selected.access();
        if access.size() != AccessSize::Vec256 {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let (address, offset) =
            HostAddress::resolve(self, selected.address())?.pair_address(self)?;
        let offset = i64::from(offset);
        let low_needed = self.needed(low);
        let high_needed = self.needed(high);
        let (mut low_reg, low_spill) = self.pair_output(low)?;
        let (mut high_reg, high_spill) = self.pair_output(high)?;
        if low_reg == high_reg {
            if low_spill.is_some() || !low_needed {
                low_reg = self.vector_scratch.take()?;
            } else if high_spill.is_some() || !high_needed {
                high_reg = self.vector_scratch.take()?;
            } else {
                return Err(CompileError::InvalidInstruction(self.inst));
            }
        }
        let fault = self.position()?;
        let writer = &mut self.emitter.writer;
        match access.cache() {
            CachePolicy::Temporal => {
                jit!(writer;
                    ldp Q(low_reg.index()), Q(high_reg.index()),
                        [X(address.index()), #offset]
                )?;
            }
            CachePolicy::NonTemporal => {
                jit!(writer;
                    ldnp Q(low_reg.index()), Q(high_reg.index()),
                        [X(address.index()), #offset]
                )?;
            }
        }
        if !matches!(access.order(), MemoryOrder::Relaxed) {
            self.emitter.pending_load_barrier = true;
            self.emitter.store_barrier_clean = false;
        }
        self.record_memory(fault, MemoryAccessKind::Load, access)?;
        self.finish_vector(low_reg, low_spill)?;
        self.finish_vector(high_reg, high_spill)
    }

    pub(super) fn store_mem_pair(
        &mut self,
        low: ValueId,
        high: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let selected = self.selected_memory_operand(base, index)?;
        self.store_pair_selected(low, high, selected)
    }

    fn store_pair_selected(
        &mut self,
        low: ValueId,
        high: ValueId,
        selected: SelectedMemory,
    ) -> Result<(), CompileError> {
        let access = selected.access();
        if access.size() != AccessSize::Vec256 {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let (address, offset) =
            HostAddress::resolve(self, selected.address())?.pair_address(self)?;
        let offset = i64::from(offset);
        let low = self.input_vector(low)?;
        let high = self.input_vector(high)?;
        if matches!(access.order(), MemoryOrder::Relaxed) {
            self.emitter.flush_load_barrier()?;
        } else {
            let clean = access.order() == MemoryOrder::AcqRel
                && self.emitter.store_barrier_clean
                && !self.emitter.pending_load_barrier;
            if !clean {
                self.emitter.pending_load_barrier = false;
            }
            let writer = &mut self.emitter.writer;
            if clean {
                jit!(writer; dmb 0xa_i64)?;
            } else {
                jit!(writer; dmb 0xb_i64)?;
            }
            self.emitter.store_barrier_clean = true;
        }
        let fault = self.position()?;
        let writer = &mut self.emitter.writer;
        match access.cache() {
            CachePolicy::Temporal => {
                jit!(writer;
                    stp Q(low.index()), Q(high.index()), [X(address.index()), #offset]
                )?;
            }
            CachePolicy::NonTemporal => {
                jit!(writer;
                    stnp Q(low.index()), Q(high.index()), [X(address.index()), #offset]
                )?;
            }
        }
        self.record_memory(fault, MemoryAccessKind::Store, access)
    }

    fn pair_output(
        &mut self,
        value: ValueId,
    ) -> Result<(VectorRegister, Option<SpillSlot>), CompileError> {
        if self.needed(value) {
            self.output_vector(value)
        } else {
            Ok((self.vector_scratch.take()?, None))
        }
    }

    pub(super) fn load_mem(
        &mut self,
        result: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let selected = self.selected_memory_operand(base, index)?;
        self.load_selected(result, selected)
    }

    pub(super) fn load_signed_mem(
        &mut self,
        result: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let selected = self.selected_memory_operand(base, index)?;
        let ty = self.value_type(result)?;
        let access = selected.access();
        let size =
            ScalarSize::from_access(access.size()).ok_or(CompileError::UnsupportedType(ty))?;
        let address = HostAddress::resolve(self, selected.address())?;
        let (dst, spill) = if self.needed(result) {
            self.output(result)?
        } else {
            (self.scratch.take()?, None)
        };
        let target_width = width(ty)?;
        let fault = match access.order() {
            MemoryOrder::Relaxed => self.emit_word(size.load_signed(dst, address, target_width))?,
            MemoryOrder::AcqRel => {
                let needs_patchable_alignment = needs_alignment_patch(access);
                let features = self.emitter.config.features;
                let has_lse2 = features.contains(Aarch64Features::LSE2);
                if needs_patchable_alignment
                    && (!self.emitter.config.dynamic_unaligned_tso_patches
                        || address.needs_barriered_tso(size, has_lse2))
                {
                    let fault = self.emit_word(size.load_signed(dst, address, target_width))?;
                    let writer = &mut self.emitter.writer;
                    jit!(writer; dmb 0x9_i64)?;
                    fault
                } else if features.contains(Aarch64Features::RCPC2)
                    && !features.contains(Aarch64Features::AVOID_LDAPUR)
                {
                    let fault = if let Some((base, offset)) = address.rcpc2(size) {
                        let fault = self.position()?;
                        size.acquire_signed_unscaled(
                            &mut self.emitter.writer,
                            dst,
                            base,
                            offset,
                            target_width,
                        )?;
                        fault
                    } else {
                        let base = address.atomic_address(self, size, None)?;
                        let fault = self.position()?;
                        size.acquire_signed_unscaled(
                            &mut self.emitter.writer,
                            dst,
                            base,
                            0,
                            target_width,
                        )?;
                        fault
                    };
                    if needs_patchable_alignment && self.emitter.config.eager_tso_fallbacks {
                        self.emitter
                            .metadata
                            .tso_patches
                            .push(CompiledTsoPatch::Load {
                                fault_word_offset: fault,
                                resume_word_offset: self.position()?,
                                relaxed_word: size.load_signed(dst, address, target_width),
                            });
                    }
                    fault
                } else {
                    let fault = self.acquire_load(access, size, address, dst)?;
                    size.sign_extend_gpr(&mut self.emitter.writer, dst, target_width)?;
                    fault
                }
            }
            MemoryOrder::Barriered => {
                let fault = self.emit_word(size.load_signed(dst, address, target_width))?;
                let writer = &mut self.emitter.writer;
                jit!(writer; dmb 0x9_i64)?;
                fault
            }
        };
        self.record_memory(fault, MemoryAccessKind::Load, access)?;
        self.finish(dst, spill)
    }

    pub(super) fn load_vector_element(
        &mut self,
        result: ValueId,
        vector: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let element = VectorElementMemory::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let selected = self.select_memory_operand(base, index, element.address())?;
        let access = selected.access();
        if access.order() != MemoryOrder::Relaxed {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let size = ScalarSize::from_access(access.size())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let address = HostAddress::resolve(self, selected.address())?.as_register(self, size)?;
        let vector = self.input_vector(vector)?;
        let (dst, spill) = self.output_vector(result)?;
        if dst != vector {
            emit_vector_move(&mut self.emitter.writer, dst, vector)?;
        }

        let lane = element.lane();
        let lane_index = lane.index();
        let fault = self.position()?;
        let writer = &mut self.emitter.writer;
        match lane.element() {
            ElementSize::I8 => jit!(writer;
                ld1 V(dst.index()).b[lane_index], [X(address.index())]
            )?,
            ElementSize::I16 => jit!(writer;
                ld1 V(dst.index()).h[lane_index], [X(address.index())]
            )?,
            ElementSize::I32 => jit!(writer;
                ld1 V(dst.index()).s[lane_index], [X(address.index())]
            )?,
            ElementSize::I64 => jit!(writer;
                ld1 V(dst.index()).d[lane_index], [X(address.index())]
            )?,
        }
        self.record_memory(fault, MemoryAccessKind::Load, access)?;
        self.finish_vector(dst, spill)
    }

    pub(super) fn vector_gather_lane(
        &mut self,
        result: ValueId,
        mask_result: ValueId,
        vector: ValueId,
        mask: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let element = VectorElementMemory::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let selected = self.select_memory_operand(base, index, element.address())?;
        let access = selected.access();
        let size =
            masked_element_size(access).ok_or(CompileError::InvalidInstruction(self.inst))?;
        if element.lane().element() != access_element(access.size()) {
            return Err(CompileError::InvalidInstruction(self.inst));
        }

        let vector_needed = self.needed(result);
        let vector = vector_needed
            .then(|| self.input_vector(vector))
            .transpose()?;
        let (dst, dst_spill) = if vector_needed {
            self.output_vector(result)?
        } else {
            (self.vector_scratch.take()?, None)
        };
        let mask_output = self
            .needed(mask_result)
            .then(|| self.output_vector(mask_result))
            .transpose()?;
        let mask_is_all_ones = vector_is_all_ones(self.emitter.superblock, mask);
        let mask = (!mask_is_all_ones || mask_output.is_some())
            .then(|| self.input_vector(mask))
            .transpose()?;
        let lane = element.lane().index();
        let value = self.scratch.take()?;
        if !mask_is_all_ones {
            size.extract_lane(
                &mut self.emitter.writer,
                value,
                mask.unwrap_or_else(|| unreachable!("dynamic gather mask must be available")),
                lane,
            )?;
        }

        let mut copies = ParallelCopy::new();
        if let Some(vector) = vector {
            copies.push_location(
                Location::Vector(vector),
                Location::Vector(dst),
                aarch64_ir::Type::V128,
            );
        }
        if let Some((mask_dst, _)) = mask_output {
            copies.push_location(
                Location::Vector(
                    mask.unwrap_or_else(|| unreachable!("live gather mask must be available")),
                ),
                Location::Vector(mask_dst),
                aarch64_ir::Type::V128,
            );
        }
        copies.emit(self.emitter)?;

        let skip_load = if mask_is_all_ones {
            None
        } else {
            let position = self.emitter.writer.pos();
            self.emitter.writer.emit_word(size.masked_branch(value))?;
            Some(position)
        };

        let address = HostAddress::resolve(self, selected.address())?;
        let address = if let Some(base) = address.base_register() {
            base
        } else {
            address.walking_base(self, size)?
        };
        let fault = match access.order() {
            MemoryOrder::Relaxed => {
                let fault = self.position()?;
                size.load_lane(&mut self.emitter.writer, dst, address, lane)?;
                fault
            }
            MemoryOrder::AcqRel => {
                let fault = self.acquire_load(access, size, HostAddress::base(address), value)?;
                size.insert_lane(&mut self.emitter.writer, dst, value, lane)?;
                fault
            }
            MemoryOrder::Barriered => {
                let fault = self.position()?;
                size.load_lane(&mut self.emitter.writer, dst, address, lane)?;
                jit!(self.writer(); dmb 0x9_i64)?;
                fault
            }
        };
        self.record_memory(fault, MemoryAccessKind::Load, access)?;

        if let Some(skip_load) = skip_load {
            let clear_mask = self.emitter.writer.pos();
            patch_relocation(
                &mut self.emitter.writer,
                skip_load,
                clear_mask,
                BranchRelocKind::Tbz14,
            )?;
        }
        if let Some((mask_dst, _)) = mask_output {
            size.clear_lane(&mut self.emitter.writer, mask_dst, lane)?;
        }
        if vector_needed {
            self.finish_vector(dst, dst_spill)?;
        }
        if let Some((mask_dst, mask_spill)) = mask_output {
            self.finish_vector(mask_dst, mask_spill)?;
        }
        Ok(())
    }

    pub(super) fn load_vector_masked(
        &mut self,
        result: ValueId,
        mask: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let selected = self.selected_memory_operand(base, index)?;
        let access = selected.access();
        let size =
            masked_element_size(access).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let mask = self.input_vector(mask)?;
        let address = HostAddress::resolve(self, selected.address())?.walking_base(self, size)?;
        let (dst, spill) = if self.needed(result) {
            self.output_vector(result)?
        } else {
            (self.vector_scratch.take()?, None)
        };
        // Dest is zeroed before any lane is loaded. If the allocator reused
        // the mask register, copy it first so the predicate survives.
        let mask = if mask == dst {
            let copy = self.vector_scratch.take()?;
            emit_vector_move(&mut self.emitter.writer, copy, mask)?;
            copy
        } else {
            mask
        };
        jit!(self.writer();
            eor V(dst.index()).b16, V(dst.index()).b16, V(dst.index()).b16
        )?;
        self.masked_load_lanes(access, size, mask, dst, address)?;
        if access.order() != MemoryOrder::Relaxed {
            jit!(self.writer(); dmb 0x9_i64)?;
        }
        self.finish_vector(dst, spill)
    }

    pub(super) fn store_vector_masked(
        &mut self,
        mask: ValueId,
        value: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let selected = self.selected_memory_operand(base, index)?;
        let access = selected.access();
        let size =
            masked_element_size(access).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let mask = self.input_vector(mask)?;
        let value = self.input_vector(value)?;
        let address = HostAddress::resolve(self, selected.address())?.walking_base(self, size)?;
        if access.order() != MemoryOrder::Relaxed {
            jit!(self.writer(); dmb 0xb_i64)?;
        }
        self.masked_store_lanes(access, size, mask, value, address)
    }

    fn masked_load_lanes(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        mask: VectorRegister,
        dst: VectorRegister,
        address: Gpr,
    ) -> Result<(), CompileError> {
        let predicate = self.scratch.take()?;
        for lane in 0..size.vector_lanes() {
            size.extract_lane(&mut self.emitter.writer, predicate, mask, lane)?;
            let skip = self.emitter.writer.pos();
            self.emitter
                .writer
                .emit_word(size.masked_branch(predicate))?;
            let fault = self.position()?;
            size.load_lane(&mut self.emitter.writer, dst, address, lane)?;
            self.record_memory(fault, MemoryAccessKind::Load, access)?;
            let next = self.emitter.writer.pos();
            patch_relocation(&mut self.emitter.writer, skip, next, BranchRelocKind::Tbz14)?;
            if lane + 1 != size.vector_lanes() {
                let bytes = i64::from(access.size().bytes());
                jit!(self.writer(); add X(address.index()), X(address.index()), bytes)?;
            }
        }
        Ok(())
    }

    fn masked_store_lanes(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        mask: VectorRegister,
        value: VectorRegister,
        address: Gpr,
    ) -> Result<(), CompileError> {
        let predicate = self.scratch.take()?;
        for lane in 0..size.vector_lanes() {
            size.extract_lane(&mut self.emitter.writer, predicate, mask, lane)?;
            let skip = self.emitter.writer.pos();
            self.emitter
                .writer
                .emit_word(size.masked_branch(predicate))?;
            let fault = self.position()?;
            size.store_lane(&mut self.emitter.writer, value, address, lane)?;
            self.record_memory(fault, MemoryAccessKind::Store, access)?;
            let next = self.emitter.writer.pos();
            patch_relocation(&mut self.emitter.writer, skip, next, BranchRelocKind::Tbz14)?;
            if lane + 1 != size.vector_lanes() {
                let bytes = i64::from(access.size().bytes());
                jit!(self.writer(); add X(address.index()), X(address.index()), bytes)?;
            }
        }
        Ok(())
    }

    fn load_selected(
        &mut self,
        result: ValueId,
        selected: SelectedMemory,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(result)?;
        if uses_vector_register(ty) {
            self.load_vector(result, selected)?;
        } else {
            self.load_scalar(result, selected, ty)?;
        }
        Ok(())
    }

    fn load_scalar(
        &mut self,
        result: ValueId,
        selected: SelectedMemory,
        ty: aarch64_ir::Type,
    ) -> Result<(), CompileError> {
        let access = selected.access();
        let size =
            ScalarSize::from_access(access.size()).ok_or(CompileError::UnsupportedType(ty))?;
        let address = HostAddress::resolve(self, selected.address())?;
        let (dst, spill) = if self.needed(result) {
            self.output(result)?
        } else {
            (self.scratch.take()?, None)
        };
        let relaxed = size.load(dst, address);
        let fault = match access.order() {
            MemoryOrder::Relaxed => self.emit_word(relaxed)?,
            MemoryOrder::AcqRel => self.acquire_load_inner(access, size, address, dst, true)?,
            MemoryOrder::Barriered => {
                let fault = self.emit_word(relaxed)?;
                let writer = &mut self.emitter.writer;
                jit!(writer; dmb 0x9_i64)?;
                fault
            }
        };
        self.record_memory(fault, MemoryAccessKind::Load, access)?;
        self.finish(dst, spill)
    }

    pub(super) fn store_mem(
        &mut self,
        value: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let selected = self.selected_memory_operand(base, index)?;
        self.store_selected(selected, value)
    }

    fn store_selected(
        &mut self,
        selected: SelectedMemory,
        value: ValueId,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(value)?;
        if uses_vector_register(ty) {
            self.store_vector(selected, value)?;
        } else {
            let value = narrow_store_input(self.emitter.superblock, value)?;
            self.store_scalar(selected, value, ty)?;
        }
        Ok(())
    }

    fn store_scalar(
        &mut self,
        selected: SelectedMemory,
        value: ValueId,
        ty: aarch64_ir::Type,
    ) -> Result<(), CompileError> {
        let access = selected.access();
        let size =
            ScalarSize::from_access(access.size()).ok_or(CompileError::UnsupportedType(ty))?;
        let address = HostAddress::resolve(self, selected.address())?;
        let value = if immediate(self.emitter.superblock, value) == Some(0) {
            StoreOperand::Zero
        } else {
            StoreOperand::Register(self.input(value, width(ty)?)?)
        };
        let relaxed = size.store(value, address);
        let (fault, clean_store) = match access.order() {
            MemoryOrder::Relaxed => {
                self.emitter.flush_load_barrier()?;
                (self.emit_word(relaxed)?, false)
            }
            MemoryOrder::AcqRel => {
                let clean = self.emitter.store_barrier_clean && !self.emitter.pending_load_barrier;
                let fault = self.release_store_coalesced(access, size, address, value)?;
                self.emitter.store_barrier_clean = true;
                (fault, clean)
            }
            MemoryOrder::Barriered => {
                self.emitter.pending_load_barrier = false;
                let writer = &mut self.emitter.writer;
                jit!(writer; dmb 0xb_i64)?;
                self.emitter.store_barrier_clean = true;
                (self.emit_word(relaxed)?, false)
            }
        };
        self.record_memory_with_clean(fault, MemoryAccessKind::Store, access, clean_store)
    }

    fn load_vector(
        &mut self,
        result: ValueId,
        selected: SelectedMemory,
    ) -> Result<(), CompileError> {
        let access = selected.access();
        let (size, opc) =
            vector_encoding(access.size()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let address = HostAddress::resolve(self, selected.address())?;
        let (dst, spill) = if self.needed(result) {
            self.output_vector(result)?
        } else {
            (self.vector_scratch.take()?, None)
        };
        let relaxed = address.load_vector(dst, size, opc);
        let fault = match access.order() {
            MemoryOrder::Relaxed => self.emit_word(relaxed)?,
            MemoryOrder::AcqRel if access.size() != AccessSize::Vec128 => {
                let scalar = ScalarSize::from_access(access.size())
                    .ok_or(CompileError::InvalidInstruction(self.inst))?;
                let has_lse2 = self.emitter.config.features.contains(Aarch64Features::LSE2);
                if needs_alignment_patch(access)
                    && (!self.emitter.config.dynamic_unaligned_tso_patches
                        || address.needs_barriered_tso(scalar, has_lse2))
                {
                    let fault = self.emit_word(relaxed)?;
                    self.emitter.pending_load_barrier = true;
                    self.emitter.store_barrier_clean = false;
                    fault
                } else {
                    let word = self.scratch.take()?;
                    let fault = self.acquire_load_inner(access, scalar, address, word, true)?;
                    scalar.move_to_vector(&mut self.emitter.writer, dst, word)?;
                    fault
                }
            }
            MemoryOrder::AcqRel | MemoryOrder::Barriered => {
                let fault = self.emit_word(relaxed)?;
                self.emitter.pending_load_barrier = true;
                self.emitter.store_barrier_clean = false;
                fault
            }
        };
        self.record_memory(fault, MemoryAccessKind::Load, access)?;
        self.finish_vector(dst, spill)
    }

    fn store_vector(
        &mut self,
        selected: SelectedMemory,
        value: ValueId,
    ) -> Result<(), CompileError> {
        let access = selected.access();
        let (size, opc) =
            vector_encoding(access.size()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let address = HostAddress::resolve(self, selected.address())?;
        let value = self.input_vector(value)?;
        let relaxed = address.store_vector(value, size, opc);
        let (fault, clean_store) = match access.order() {
            MemoryOrder::Relaxed => {
                self.emitter.flush_load_barrier()?;
                (self.emit_word(relaxed)?, false)
            }
            MemoryOrder::AcqRel if access.size() != AccessSize::Vec128 => {
                let clean = self.emitter.store_barrier_clean && !self.emitter.pending_load_barrier;
                let scalar = ScalarSize::from_access(access.size())
                    .ok_or(CompileError::InvalidInstruction(self.inst))?;
                let has_lse2 = self.emitter.config.features.contains(Aarch64Features::LSE2);
                if needs_alignment_patch(access)
                    && (!self.emitter.config.dynamic_unaligned_tso_patches
                        || address.needs_barriered_tso(scalar, has_lse2))
                {
                    if !clean {
                        self.emitter.pending_load_barrier = false;
                    }
                    let writer = &mut self.emitter.writer;
                    if clean {
                        jit!(writer; dmb 0xa_i64)?;
                    } else {
                        jit!(writer; dmb 0xb_i64)?;
                    }
                    self.emitter.store_barrier_clean = true;
                    (self.emit_word(relaxed)?, false)
                } else {
                    let source = self.scratch.take()?;
                    scalar.move_from_vector(&mut self.emitter.writer, source, value)?;
                    let fault =
                        self.release_store_coalesced(access, scalar, address, source.into())?;
                    self.emitter.store_barrier_clean = true;
                    (fault, clean)
                }
            }
            MemoryOrder::AcqRel => {
                let clean = self.emitter.store_barrier_clean && !self.emitter.pending_load_barrier;
                if !clean {
                    self.emitter.pending_load_barrier = false;
                }
                let writer = &mut self.emitter.writer;
                if clean {
                    jit!(writer; dmb 0xa_i64)?;
                } else {
                    jit!(writer; dmb 0xb_i64)?;
                }
                self.emitter.store_barrier_clean = true;
                (self.emit_word(relaxed)?, false)
            }
            MemoryOrder::Barriered => {
                self.emitter.pending_load_barrier = false;
                let writer = &mut self.emitter.writer;
                jit!(writer; dmb 0xb_i64)?;
                self.emitter.store_barrier_clean = true;
                (self.emit_word(relaxed)?, false)
            }
        };
        self.record_memory_with_clean(fault, MemoryAccessKind::Store, access, clean_store)
    }

    fn acquire_load(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        address: HostAddress,
        result: Gpr,
    ) -> Result<u32, CompileError> {
        self.acquire_load_inner(access, size, address, result, false)
    }

    fn acquire_load_inner(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        address: HostAddress,
        result: Gpr,
        defer_load_barrier: bool,
    ) -> Result<u32, CompileError> {
        let needs_patchable_alignment = needs_alignment_patch(access);
        let features = self.emitter.config.features;
        let has_lse2 = features.contains(Aarch64Features::LSE2);
        if needs_patchable_alignment
            && (!self.emitter.config.dynamic_unaligned_tso_patches
                || address.needs_barriered_tso(size, has_lse2))
        {
            let fault = self.emit_word(size.load(result, address))?;
            if defer_load_barrier {
                self.emitter.pending_load_barrier = true;
                self.emitter.store_barrier_clean = false;
            } else {
                let writer = &mut self.emitter.writer;
                jit!(writer; dmb 0x9_i64)?;
            }
            return Ok(fault);
        }

        let direct = (features.contains(Aarch64Features::RCPC2)
            && !features.contains(Aarch64Features::AVOID_LDAPUR))
        .then(|| address.rcpc2(size))
        .flatten();
        let fault = if let Some((base, offset)) = direct {
            let fault = self.position()?;
            size.acquire_unscaled(&mut self.emitter.writer, result, base, offset)?;
            fault
        } else {
            let base = address.atomic_address(self, size, None)?;
            let fault = self.position()?;
            size.acquire(
                &mut self.emitter.writer,
                result,
                base,
                features.contains(Aarch64Features::RCPC),
            )?;
            fault
        };
        if needs_patchable_alignment && self.emitter.config.eager_tso_fallbacks {
            self.emitter
                .metadata
                .tso_patches
                .push(CompiledTsoPatch::Load {
                    fault_word_offset: fault,
                    resume_word_offset: self.position()?,
                    relaxed_word: size.load(result, address),
                });
        }
        Ok(fault)
    }

    fn release_store_coalesced(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        address: HostAddress,
        value: StoreOperand,
    ) -> Result<u32, CompileError> {
        let needs_patchable_alignment = needs_alignment_patch(access);
        let has_lse2 = self.emitter.config.features.contains(Aarch64Features::LSE2);
        if needs_patchable_alignment
            && (!self.emitter.config.dynamic_unaligned_tso_patches
                || address.needs_barriered_tso(size, has_lse2))
        {
            let clean = self.emitter.store_barrier_clean && !self.emitter.pending_load_barrier;
            if !clean {
                self.emitter.pending_load_barrier = false;
            }
            let writer = &mut self.emitter.writer;
            if clean {
                jit!(writer; dmb 0xa_i64)?;
            } else {
                jit!(writer; dmb 0xb_i64)?;
            }
            return self.emit_word(size.store(value, address));
        }
        self.emitter.flush_load_barrier()?;
        self.release_store(access, size, address, value)
    }

    fn release_store(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        address: HostAddress,
        value: StoreOperand,
    ) -> Result<u32, CompileError> {
        let needs_patchable_alignment = needs_alignment_patch(access);
        let has_lse2 = self.emitter.config.features.contains(Aarch64Features::LSE2);
        if needs_patchable_alignment
            && (!self.emitter.config.dynamic_unaligned_tso_patches
                || address.needs_barriered_tso(size, has_lse2))
        {
            let writer = &mut self.emitter.writer;
            jit!(writer; dmb 0xb_i64)?;
            return self.emit_word(size.store(value, address));
        }

        let direct = self
            .emitter
            .config
            .features
            .contains(Aarch64Features::RCPC2)
            .then(|| address.rcpc2(size))
            .flatten();
        let fault = if let Some((base, offset)) = direct {
            let fault = self.position()?;
            size.release_unscaled(&mut self.emitter.writer, value, base, offset)?;
            fault
        } else {
            let base = address.atomic_address(self, size, value.register())?;
            let fault = self.position()?;
            size.release(&mut self.emitter.writer, value, base)?;
            fault
        };
        if needs_patchable_alignment && self.emitter.config.eager_tso_fallbacks {
            self.emitter
                .metadata
                .tso_patches
                .push(CompiledTsoPatch::Store {
                    fault_word_offset: fault,
                    resume_word_offset: self.position()?,
                    relaxed_word: size.store(value, address),
                });
        }
        Ok(fault)
    }

    pub(super) fn store_mem_if(
        &mut self,
        condition: ValueId,
        value: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let condition = self.input(condition, Width::W32)?;
        let branch = self.emitter.writer.pos();
        self.emitter
            .writer
            .emit_word(enc::cbz(0, condition.index().into(), 0))?;
        let selected = self.selected_memory_operand(base, index)?;
        self.store_selected(selected, value)?;
        self.emitter.store_barrier_clean = false;
        let target = self.emitter.writer.pos();
        patch_relocation(
            &mut self.emitter.writer,
            branch,
            target,
            BranchRelocKind::Cbz19,
        )?;
        Ok(())
    }

    pub(super) fn push(
        &mut self,
        next_address: ValueId,
        stored_value: ValueId,
        value: ValueId,
        address: ValueId,
    ) -> Result<(), CompileError> {
        let access = self.memory_access()?;
        let size = ScalarSize::from_access(access.size())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let address_width = width(self.value_type(next_address)?)?;
        let value_width = width(self.value_type(value)?)?;
        let (dst, spill) = self.output_or_scratch(next_address)?;
        let address = self.input(address, address_width)?;
        let stored = if self.needed(stored_value) {
            Some(self.output(stored_value)?)
        } else {
            None
        };
        let mut value = if let Some((output, _)) = stored.filter(|(output, _)| *output != address) {
            self.copy_to(output, value, value_width)?;
            output
        } else {
            self.input(value, value_width)?
        };
        let offset = -i32::from(access.size().bytes());

        if value == address {
            let copy = self.scratch.take()?;
            emit_move(&mut self.emitter.writer, value_width, copy, value)?;
            value = copy;
        }

        let fault = if dst == address {
            self.emit_word(size.store_pre(value, dst, offset))?
        } else if dst == value {
            let fault =
                self.emit_word(size.store_unscaled(value.into(), address, offset as i16))?;
            let amount = i64::from(-offset);
            let writer = &mut self.emitter.writer;
            match address_width {
                Width::W32 => jit!(writer; sub W(dst.index()), W(address.index()), amount)?,
                Width::X64 => jit!(writer; sub X(dst.index()), X(address.index()), amount)?,
            }
            fault
        } else {
            emit_move(&mut self.emitter.writer, address_width, dst, address)?;
            self.emit_word(size.store_pre(value, dst, offset))?
        };
        self.record_memory(fault, MemoryAccessKind::Store, access)?;
        self.finish(dst, spill)?;
        if let Some((output, spill)) = stored {
            emit_move(&mut self.emitter.writer, value_width, output, value)?;
            self.finish(output, spill)?;
        }
        Ok(())
    }

    pub(super) fn pop(
        &mut self,
        next_address: ValueId,
        value: ValueId,
        address: ValueId,
    ) -> Result<(), CompileError> {
        let access = self.memory_access()?;
        let size = ScalarSize::from_access(access.size())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let address_width = width(self.value_type(next_address)?)?;
        let (base, base_spill) = self.output_or_scratch(next_address)?;
        let (dst, value_spill) = self.output_or_scratch(value)?;
        let address = self.input(address, address_width)?;
        if dst == base {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let offset = i32::from(access.size().bytes());
        let (fault, staged_base) = if base == address || base_spill.is_some() {
            if base != address {
                emit_move(&mut self.emitter.writer, address_width, base, address)?;
            }
            (self.emit_word(size.load_post(dst, base, offset))?, None)
        } else {
            // Do not publish a new guest stack pointer until the load succeeds.
            let cursor = self.scratch.take()?;
            emit_move(&mut self.emitter.writer, address_width, cursor, address)?;
            (
                self.emit_word(size.load_post(dst, cursor, offset))?,
                Some(cursor),
            )
        };
        self.record_memory(fault, MemoryAccessKind::Load, access)?;
        if let Some(cursor) = staged_base {
            emit_move(&mut self.emitter.writer, address_width, base, cursor)?;
        }
        self.finish(base, base_spill)?;
        self.finish(dst, value_spill)
    }

    pub(super) fn fence(&mut self) -> Result<(), CompileError> {
        let kind =
            FenceKind::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let option = match kind {
            FenceKind::Load => 0x9,
            FenceKind::Store => 0xa,
            FenceKind::Full => 0xb,
        };
        jit!(self.writer(); dmb #option)?;
        Ok(())
    }

    pub(super) fn cache_line(&mut self, address: ValueId) -> Result<(), CompileError> {
        let operation = CacheLineAccess::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let access = self
            .emitter
            .superblock
            .memory_access(operation.memory())
            .copied()
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let address = self.input(address, Width::X64)?;
        if self
            .emitter
            .config
            .features
            .contains(Aarch64Features::CACHE_MAINTENANCE)
        {
            let fault = self.position()?;
            match operation.operation() {
                CacheLineOp::Clean => {
                    jit!(self.writer(); dc cvac, X(address.index()))?;
                }
                CacheLineOp::CleanInvalidate => {
                    jit!(self.writer(); dc civac, X(address.index()))?;
                }
                CacheLineOp::CleanInvalidateSync => {
                    jit!(self.writer()
                        ; dc civac, X(address.index())
                        ; dsb ish
                    )?;
                }
            }
            self.record_memory(fault, MemoryAccessKind::Load, access)?;
        } else {
            let fault = self.position()?;
            jit!(self.writer(); ldrb WZR, [X(address.index())])?;
            self.record_memory(fault, MemoryAccessKind::Load, access)?;
            match operation.operation() {
                CacheLineOp::Clean => jit!(self.writer(); dmb st)?,
                CacheLineOp::CleanInvalidate | CacheLineOp::CleanInvalidateSync => {
                    jit!(self.writer(); dmb sy)?;
                }
            }
        }
        Ok(())
    }

    fn emit_word(&mut self, word: u32) -> Result<u32, CompileError> {
        let offset = self.position()?;
        self.emitter.writer.emit_word(word)?;
        Ok(offset)
    }

    fn position(&self) -> Result<u32, CompileError> {
        u32::try_from(self.emitter.writer.pos()).map_err(|_| CompileError::CodeTooLarge)
    }

    pub(super) fn record_memory(
        &mut self,
        word_offset: u32,
        kind: MemoryAccessKind,
        access: MemoryAccess,
    ) -> Result<(), CompileError> {
        self.record_memory_inner(word_offset, kind, access, None, false)
    }

    fn record_memory_with_clean(
        &mut self,
        word_offset: u32,
        kind: MemoryAccessKind,
        access: MemoryAccess,
        clean_store: bool,
    ) -> Result<(), CompileError> {
        self.record_memory_inner(word_offset, kind, access, None, clean_store)
    }

    fn record_memory_with_snapshot(
        &mut self,
        word_offset: u32,
        kind: MemoryAccessKind,
        access: MemoryAccess,
        flag_snapshot: Option<CompiledFlagSnapshot>,
    ) -> Result<(), CompileError> {
        self.record_memory_inner(word_offset, kind, access, flag_snapshot, false)
    }

    fn record_memory_inner(
        &mut self,
        word_offset: u32,
        kind: MemoryAccessKind,
        access: MemoryAccess,
        flag_snapshot: Option<CompiledFlagSnapshot>,
        clean_store: bool,
    ) -> Result<(), CompileError> {
        if access.fault() == FaultMode::Infallible {
            return Ok(());
        }
        if access.restart() != RestartMode::Source {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let guest_ip = self
            .instruction
            .source()
            .and_then(|source| self.emitter.superblock.source(source))
            .map(|source| source.ip())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        self.emitter.metadata.faults.push(CompiledFault {
            word_offset,
            guest_ip,
            kind: CompiledFaultKind::Memory(CompiledMemoryFault::new_with_clean(
                kind,
                access,
                flag_snapshot,
                clean_store,
            )),
        });
        if let Some(origin) = self.recovery_origin {
            let point = self
                .emitter
                .metadata
                .statepoints
                .iter()
                .copied()
                .find(|point| point.word_offset() == origin)
                .ok_or(CompileError::InvalidInstruction(self.inst))?;
            let inherited = self
                .emitter
                .metadata
                .recovery_values
                .iter()
                .copied()
                .filter(|value| value.word_offset() == origin)
                .collect::<alloc::vec::Vec<_>>();
            self.emitter
                .metadata
                .statepoints
                .push(point.at(word_offset));
            self.emitter.metadata.recovery_values.extend(
                inherited.into_iter().map(|value| {
                    CompiledRecoveryValue::new(word_offset, value.slot(), value.value())
                }),
            );
        }
        Ok(())
    }

    fn memory_access(&self) -> Result<MemoryAccess, CompileError> {
        let raw = u32::try_from(self.aux())
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        self.emitter
            .superblock
            .memory_access(MemoryId::from_raw(raw))
            .copied()
            .ok_or(CompileError::InvalidInstruction(self.inst))
    }
}

fn vector_is_all_ones(superblock: &aarch64_ir::SuperBlock, value: ValueId) -> bool {
    let value = superblock.resolve_alias(value).unwrap_or(value);
    let Some((inst, 0)) = superblock.defining_instruction(value) else {
        return false;
    };
    let Some(instruction) = superblock.instruction(inst) else {
        return false;
    };
    let Some(operation) = VectorBinaryOp::decode(instruction.aux()) else {
        return false;
    };
    if instruction.opcode() != Opcode::VectorBinary || operation.kind() != VectorBinaryKind::CmpEq {
        return false;
    }
    let Some([lhs, rhs]) = superblock
        .operands(inst)
        .and_then(|operands| <&[ValueId; 2]>::try_from(operands).ok())
    else {
        return false;
    };
    superblock.resolve_alias(*lhs) == superblock.resolve_alias(*rhs)
}
