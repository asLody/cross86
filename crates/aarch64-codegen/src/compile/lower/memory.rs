use aarch64_asm::{AssembleError, BranchRelocKind, CodeWriter, enc, jit, patch_relocation};
use core::num::NonZeroU32;

use aarch64_ir::{
    AccessSize, Alignment, ArenaId, CacheLineAccess, CacheLineOp, CachePolicy, ElementSize, FaultMode,
    FenceKind, InstId, Instruction, MemoryAccess, MemoryId, MemoryOffset, MemoryOperand,
    MemoryOrder, PrefetchKind, RestartMode, StateSlot, StringCompareAccess, StringRepeat,
    StringScanAccess, ValueId, VectorElementMemory,
};

use super::copies::ParallelCopy;
use super::integer::{Width, emit_constant, emit_move, emit_spill_store, immediate, width};
use super::vector::emit_move as emit_vector_move;
use super::{CompileError, LowerCtx, Scratch};
use crate::compile::SpillSlot;
use crate::compile::allocation::Location;
use crate::compile::output::{
    CompiledAtomicSlowPath, CompiledFault, CompiledFaultKind, CompiledFlagSnapshot,
    CompiledLockScope, CompiledMemoryFault, CompiledRecoveryValue, CompiledTsoPatch,
    MemoryAccessKind, RecoveryScalar,
};
use crate::compile::selection::{AddressMode, MemoryAddress, SelectedMemory, uses_vector_register};
use crate::{
    Aarch64Features, Gpr, GprClass, RegisterSet, StringFaultSemantics, VectorClass, VectorRegister,
};

#[derive(Copy, Clone)]
pub(super) enum AtomicOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
}

#[derive(Copy, Clone)]
enum UnalignedUpdate {
    Rmw(AtomicOp, Gpr),
    Neg,
    Exchange(Gpr),
    CompareExchange { expected: Gpr, replacement: Gpr },
}

pub(super) struct AtomicFallback {
    position: usize,
    inst: InstId,
    instruction: Instruction,
    access: MemoryAccess,
    size: ScalarSize,
    base: Gpr,
    old: Gpr,
    work: Gpr,
    update: UnalignedUpdate,
    scratch: RegisterSet<GprClass>,
    vector_scratch: RegisterSet<VectorClass>,
    fault_word_offset: u32,
    resume_word_offset: u32,
    recovery_origin: u32,
}

struct AtomicFallbackSpec {
    access: MemoryAccess,
    size: ScalarSize,
    base: Gpr,
    old: Gpr,
    work: Gpr,
    update: UnalignedUpdate,
    scratch: RegisterSet<GprClass>,
    vector_scratch: RegisterSet<VectorClass>,
    fault_word_offset: u32,
}

impl super::Emitter<'_, '_> {
    pub(super) fn emit_atomic_fallbacks(&mut self) -> Result<(), CompileError> {
        for fallback in core::mem::take(&mut self.atomic_fallbacks) {
            let fallback_word_offset =
                u32::try_from(self.writer.pos()).map_err(|_| CompileError::CodeTooLarge)?;
            self.mark_source(fallback.instruction.source())?;
            let mut ctx = LowerCtx {
                emitter: self,
                position: fallback.position,
                inst: fallback.inst,
                instruction: fallback.instruction,
                input_cursor: 0,
                scratch: super::Scratch::new(fallback.scratch),
                vector_scratch: super::Scratch::new(fallback.vector_scratch),
                recovery_origin: Some(fallback.recovery_origin),
            };
            let lock_scope = ctx.unaligned_atomic(
                fallback.access,
                fallback.size,
                fallback.base,
                fallback.old,
                fallback.work,
                fallback.update,
            )?;
            let branch = ctx.writer().pos();
            jit!(ctx.writer(); b 0_i64)?;
            patch_relocation(
                ctx.writer(),
                branch,
                fallback.resume_word_offset as usize,
                BranchRelocKind::B26,
            )?;
            ctx.emitter
                .atomic_slow_paths
                .push(CompiledAtomicSlowPath::new(
                    fallback.fault_word_offset,
                    fallback_word_offset,
                    lock_scope,
                ));
        }
        Ok(())
    }
}

impl LowerCtx<'_, '_, '_> {
    fn defer_atomic(&mut self, spec: AtomicFallbackSpec) -> Result<(), CompileError> {
        let recovery_origin = self
            .emitter
            .statepoints
            .last()
            .copied()
            .filter(|point| {
                self.instruction
                    .source()
                    .and_then(|source| self.emitter.superblock.source(source))
                    .is_some_and(|source| source.ip() == point.guest_ip())
            })
            .map(|point| point.word_offset())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let resume_word_offset = self.position()?;
        self.emitter.atomic_fallbacks.push(AtomicFallback {
            position: self.position,
            inst: self.inst,
            instruction: self.instruction,
            access: spec.access,
            size: spec.size,
            base: spec.base,
            old: spec.old,
            work: spec.work,
            update: spec.update,
            scratch: spec.scratch,
            vector_scratch: spec.vector_scratch,
            fault_word_offset: spec.fault_word_offset,
            resume_word_offset,
            recovery_origin,
        });
        Ok(())
    }

    fn record_string_memory(
        &mut self,
        word_offset: u32,
        kind: MemoryAccessKind,
        access: MemoryAccess,
        native_flags: bool,
        flag_snapshot: Option<CompiledFlagSnapshot>,
        progress: &[(StateSlot, Gpr, Width)],
    ) -> Result<(), CompileError> {
        self.record_memory_with_snapshot(word_offset, kind, access, flag_snapshot)?;
        let point = self
            .emitter
            .statepoints
            .last()
            .copied()
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let inherited = self
            .emitter
            .recovery_values
            .iter()
            .copied()
            .filter(|value| value.word_offset() == point.word_offset())
            .collect::<alloc::vec::Vec<_>>();
        let point = if native_flags {
            point.at_native(
                word_offset,
                self.emitter.config.string_fault_semantics == StringFaultSemantics::Windows,
            )
        } else {
            point.at(word_offset)
        };
        self.emitter.statepoints.push(point);
        self.emitter.recovery_values.extend(
            inherited
                .into_iter()
                .map(|value| CompiledRecoveryValue::new(word_offset, value.slot(), value.value())),
        );
        self.emitter
            .recovery_values
            .extend(progress.iter().map(|&(slot, register, width)| {
                let bits = match width {
                    Width::W32 => 32,
                    Width::X64 => 64,
                };
                CompiledRecoveryValue::new(
                    word_offset,
                    slot,
                    RecoveryScalar::register(register, 0, bits),
                )
            }));
        Ok(())
    }

    fn copy_inputs(&mut self, inputs: &[(Gpr, ValueId)]) -> Result<(), CompileError> {
        let mut copies = ParallelCopy::new();
        for &(destination, source) in inputs {
            copies.push(self.emitter, Location::Gpr(destination), source)?;
        }
        copies.emit(self.emitter)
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
        self.emitter.faults.push(CompiledFault {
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
        let address = HostAddress::resolve(self, selected.address())?.pair_base(self)?;
        let (low_reg, low_spill) = self.pair_output(low)?;
        let (high_reg, high_spill) = self.pair_output(high)?;
        let fault = self.position()?;
        let writer = &mut self.emitter.writer;
        match access.cache() {
            CachePolicy::Temporal => {
                jit!(writer;
                    ldp Q(low_reg.index()), Q(high_reg.index()), [X(address.index())]
                )?;
            }
            CachePolicy::NonTemporal => {
                jit!(writer;
                    ldnp Q(low_reg.index()), Q(high_reg.index()), [X(address.index())]
                )?;
            }
        }
        if !matches!(access.order(), MemoryOrder::Relaxed) {
            jit!(writer; dmb 0x9_i64)?;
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
        let address = HostAddress::resolve(self, selected.address())?.pair_base(self)?;
        let low = self.input_vector(low)?;
        let high = self.input_vector(high)?;
        let writer = &mut self.emitter.writer;
        if !matches!(access.order(), MemoryOrder::Relaxed) {
            jit!(writer; dmb 0xb_i64)?;
        }
        let fault = self.position()?;
        let writer = &mut self.emitter.writer;
        match access.cache() {
            CachePolicy::Temporal => {
                jit!(writer;
                    stp Q(low.index()), Q(high.index()), [X(address.index())]
                )?;
            }
            CachePolicy::NonTemporal => {
                jit!(writer;
                    stnp Q(low.index()), Q(high.index()), [X(address.index())]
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

    pub(super) fn load_mem_if(
        &mut self,
        result: ValueId,
        condition: ValueId,
        fallback: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(result)?;
        let condition = self.input(condition, Width::W32)?;
        let fallback = self.input(fallback, width(ty)?)?;
        let selected = self.selected_memory_operand(base, index)?;
        let access = selected.access();
        let size = ScalarSize::from_access(access.size())
            .filter(|_| ty.is_integer() || ty.is_address())
            .ok_or(CompileError::UnsupportedType(ty))?;
        let address = HostAddress::resolve(self, selected.address())?;
        let result_needed = self.needed(result);
        let (dst, spill) = if result_needed {
            self.output(result)?
        } else {
            (self.scratch.take()?, None)
        };

        let inactive = self.writer().pos();
        jit!(self.writer(); cbz W(condition.index()), 0_i64)?;
        let relaxed = size.load(dst, address);
        let fault = match access.order() {
            MemoryOrder::Relaxed => self.emit_word(relaxed)?,
            MemoryOrder::AcqRel => self.acquire_load(access, size, address, dst)?,
            MemoryOrder::Barriered => {
                let fault = self.emit_word(relaxed)?;
                jit!(self.writer(); dmb 0x9_i64)?;
                fault
            }
        };
        self.record_memory(fault, MemoryAccessKind::Load, access)?;
        self.finish(dst, spill)?;
        let completed = self.writer().pos();
        jit!(self.writer(); b 0_i64)?;

        let use_fallback = self.writer().pos();
        patch_relocation(
            self.writer(),
            inactive,
            use_fallback,
            BranchRelocKind::Cbz19,
        )?;
        if result_needed {
            if dst != fallback {
                size.move_gpr(self.writer(), dst, fallback)?;
            }
            self.finish(dst, spill)?;
        }
        let done = self.writer().pos();
        patch_relocation(self.writer(), completed, done, BranchRelocKind::B26)?;
        Ok(())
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
        let mask = self.input_vector(mask)?;
        let (dst, dst_spill) = if vector_needed {
            self.output_vector(result)?
        } else {
            (self.vector_scratch.take()?, None)
        };
        let mask_output = self
            .needed(mask_result)
            .then(|| self.output_vector(mask_result))
            .transpose()?;
        let lane = element.lane().index();
        let value = self.scratch.take()?;
        size.extract_lane(&mut self.emitter.writer, value, mask, lane)?;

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
                Location::Vector(mask),
                Location::Vector(mask_dst),
                aarch64_ir::Type::V128,
            );
        }
        copies.emit(self.emitter)?;

        let skip_load = self.emitter.writer.pos();
        self.emitter.writer.emit_word(size.masked_branch(value))?;

        let address = HostAddress::resolve(self, selected.address())?;
        let address = match address {
            HostAddress::Base(base) => base,
            address => address.walking_base(self, size)?,
        };
        let fault = match access.order() {
            MemoryOrder::Relaxed => {
                let fault = self.position()?;
                size.load_lane(&mut self.emitter.writer, dst, address, lane)?;
                fault
            }
            MemoryOrder::AcqRel => {
                let fault = self.acquire_load(access, size, HostAddress::Base(address), value)?;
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

        let clear_mask = self.emitter.writer.pos();
        patch_relocation(
            &mut self.emitter.writer,
            skip_load,
            clear_mask,
            BranchRelocKind::Tbz14,
        )?;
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
            MemoryOrder::AcqRel => self.acquire_load(access, size, address, dst)?,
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
            self.store_scalar(selected, value, ty)?;
        }
        Ok(())
    }

    pub(super) fn atomic_mem(
        &mut self,
        operation: AtomicOp,
        previous: ValueId,
        value: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let selected = self.selected_memory_operand(base, index)?;
        self.atomic_selected(operation, previous, value, selected)
    }

    fn atomic_selected(
        &mut self,
        operation: AtomicOp,
        previous: ValueId,
        value: ValueId,
        selected: SelectedMemory,
    ) -> Result<(), CompileError> {
        let access = selected.access();
        let ty = self.value_type(previous)?;
        let size = ScalarSize::from_access(access.size())
            .filter(|_| ty.is_integer())
            .ok_or(CompileError::UnsupportedType(ty))?;
        let address = HostAddress::resolve(self, selected.address())?;
        let (old, spill) = if self.needed(previous) {
            self.output(previous)?
        } else {
            (self.scratch.take()?, None)
        };
        let ty_width = width(ty)?;
        let input = self.input(value, ty_width)?;
        let input = self.preserve_atomic_input(size, input, old)?;
        let base = address.atomic_address(self, size, Some(old))?;
        let work = self.scratch.take()?;
        let fallback_scratch = self.scratch.checkpoint();
        let fallback_vectors = self.vector_scratch.checkpoint();
        let fault = if self.emitter.config.features.contains(Aarch64Features::LSE) {
            let source = self.lse_atomic_source(operation, input, size)?;
            self.atomic_lse(operation, access, size, base, source, old)?
        } else {
            self.atomic_exclusive(operation, access, size, base, input, old)?
        };
        self.defer_atomic(AtomicFallbackSpec {
            access,
            size,
            base,
            old,
            work,
            update: UnalignedUpdate::Rmw(operation, input),
            scratch: fallback_scratch,
            vector_scratch: fallback_vectors,
            fault_word_offset: fault,
        })?;
        self.finish(old, spill)
    }

    pub(super) fn atomic_neg_mem(
        &mut self,
        previous: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let selected = self.selected_memory_operand(base, index)?;
        self.atomic_neg_selected(previous, selected)
    }

    fn atomic_neg_selected(
        &mut self,
        previous: ValueId,
        selected: SelectedMemory,
    ) -> Result<(), CompileError> {
        let access = selected.access();
        let ty = self.value_type(previous)?;
        let size = ScalarSize::from_access(access.size())
            .filter(|_| ty.is_integer())
            .ok_or(CompileError::UnsupportedType(ty))?;
        let address = HostAddress::resolve(self, selected.address())?;
        let (old, spill) = if self.needed(previous) {
            self.output(previous)?
        } else {
            (self.scratch.take()?, None)
        };
        let base = address.atomic_address(self, size, Some(old))?;
        let work = self.scratch.take()?;
        let fallback_scratch = self.scratch.checkpoint();
        let fallback_vectors = self.vector_scratch.checkpoint();

        let fault = if self.emitter.config.features.contains(Aarch64Features::LSE) {
            self.atomic_neg_lse(access, size, base, old)?
        } else {
            self.atomic_neg_exclusive(access, size, base, old)?
        };
        self.defer_atomic(AtomicFallbackSpec {
            access,
            size,
            base,
            old,
            work,
            update: UnalignedUpdate::Neg,
            scratch: fallback_scratch,
            vector_scratch: fallback_vectors,
            fault_word_offset: fault,
        })?;
        self.finish(old, spill)
    }

    pub(super) fn compare_exchange_mem(
        &mut self,
        previous: ValueId,
        expected: ValueId,
        replacement: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let selected = self.selected_memory_operand(base, index)?;
        self.compare_exchange_selected(previous, expected, replacement, selected)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn compare_exchange_pair_mem(
        &mut self,
        previous_low: ValueId,
        previous_high: ValueId,
        expected_low: ValueId,
        expected_high: ValueId,
        replacement_low: ValueId,
        replacement_high: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let selected = self.selected_memory_operand(base, index)?;
        let access = selected.access();
        if access.size() != AccessSize::Vec128 {
            return Err(CompileError::InvalidInstruction(self.inst));
        }

        let address_scratch = self.scratch.checkpoint();
        let base = HostAddress::resolve(self, selected.address())?.atomic_pair_address(self)?;
        let temporary_base = address_scratch.contains(base);
        let expected = [
            self.input(expected_low, Width::X64)?,
            self.input(expected_high, Width::X64)?,
        ];
        let replacement = [
            self.input(replacement_low, Width::X64)?,
            self.input(replacement_high, Width::X64)?,
        ];

        let previous = if self.emitter.config.features.contains(Aarch64Features::LSE) {
            self.compare_exchange_pair_lse(
                access,
                base,
                temporary_base,
                expected,
                replacement,
                [previous_low, previous_high],
            )?
        } else {
            self.compare_exchange_pair_exclusive(
                access,
                base,
                expected,
                replacement,
                [previous_low, previous_high],
            )?
        };
        self.finish_working_output(previous_low, previous[0], Width::X64)?;
        self.finish_working_output(previous_high, previous[1], Width::X64)
    }

    fn compare_exchange_pair_lse(
        &mut self,
        access: MemoryAccess,
        mut base: Gpr,
        temporary_base: bool,
        expected: [Gpr; 2],
        replacement: [Gpr; 2],
        results: [ValueId; 2],
    ) -> Result<[Gpr; 2], CompileError> {
        let direct_previous = self
            .direct_pair_results(results)
            .filter(|pair| is_atomic_pair(*pair) && !pair.contains(&base));
        let direct_replacement = is_atomic_pair(replacement)
            .then_some(replacement)
            .filter(|pair| !pair.contains(&base))
            .filter(|pair| {
                direct_previous
                    .is_none_or(|previous| !pair.iter().any(|register| previous.contains(register)))
            });
        let pair_count =
            usize::from(direct_previous.is_none()) + usize::from(direct_replacement.is_none());
        let (next_base, pairs) = self.reserve_atomic_pairs(base, temporary_base, pair_count)?;
        base = next_base;
        let mut pairs = pairs.into_iter().flatten();
        let previous = direct_previous.unwrap_or_else(|| {
            pairs
                .next()
                .unwrap_or_else(|| unreachable!("required CASP result pair was reserved"))
        });
        let replacement = if let Some(replacement) = direct_replacement {
            replacement
        } else {
            let pair = pairs
                .next()
                .unwrap_or_else(|| unreachable!("required CASP input pair was reserved"));
            emit_move(self.writer(), Width::X64, pair[0], replacement[0])?;
            emit_move(self.writer(), Width::X64, pair[1], replacement[1])?;
            pair
        };
        emit_move(self.writer(), Width::X64, previous[0], expected[0])?;
        emit_move(self.writer(), Width::X64, previous[1], expected[1])?;
        let fault = self.position()?;
        jit!(self.writer();
            caspal
                X(previous[0].index()),
                X(previous[1].index()),
                X(replacement[0].index()),
                X(replacement[1].index()),
                [X(base.index())]
        )?;
        self.record_memory(fault, MemoryAccessKind::Store, access)?;
        Ok(previous)
    }

    fn reserve_atomic_pairs(
        &mut self,
        base: Gpr,
        temporary_base: bool,
        count: usize,
    ) -> Result<(Gpr, [Option<[Gpr; 2]>; 2]), CompileError> {
        let available = self.scratch.checkpoint();
        if let Some((remaining, pairs)) = reserve_aligned_pairs(available, count) {
            self.scratch.restore(remaining);
            return Ok((base, pairs));
        }
        if temporary_base {
            for replacement in available.iter() {
                let available = available.with(base).without(replacement);
                let Some((remaining, pairs)) = reserve_aligned_pairs(available, count) else {
                    continue;
                };
                emit_move(self.writer(), Width::X64, replacement, base)?;
                self.scratch.restore(remaining);
                return Ok((replacement, pairs));
            }
        }
        Err(CompileError::insufficient_scratch_for(
            super::ScratchRequest::AlignedPair,
            available.bits(),
        ))
    }

    fn compare_exchange_pair_exclusive(
        &mut self,
        access: MemoryAccess,
        base: Gpr,
        expected: [Gpr; 2],
        replacement: [Gpr; 2],
        results: [ValueId; 2],
    ) -> Result<[Gpr; 2], CompileError> {
        let previous = match self.direct_pair_results(results) {
            Some(pair) => pair,
            None => [self.scratch.take()?, self.scratch.take()?],
        };
        let status = self.scratch.take()?;
        let retry = self.writer().pos();
        let load = self.position()?;
        jit!(self.writer();
            ldaxp X(previous[0].index()), X(previous[1].index()), [X(base.index())]
        )?;
        self.record_memory(load, MemoryAccessKind::Load, access)?;

        jit!(self.writer();
            eor X(status.index()), X(previous[0].index()), X(expected[0].index())
        )?;
        let low_mismatch = self.writer().pos();
        jit!(self.writer(); cbnz X(status.index()), 0_i64)?;
        jit!(self.writer();
            eor X(status.index()), X(previous[1].index()), X(expected[1].index())
        )?;
        let high_mismatch = self.writer().pos();
        jit!(self.writer(); cbnz X(status.index()), 0_i64)?;

        let store = self.position()?;
        jit!(self.writer();
            stlxp
                W(status.index()),
                X(replacement[0].index()),
                X(replacement[1].index()),
                [X(base.index())]
        )?;
        self.record_memory(store, MemoryAccessKind::Store, access)?;
        let retry_branch = self.writer().pos();
        jit!(self.writer(); cbnz W(status.index()), 0_i64)?;
        patch_relocation(self.writer(), retry_branch, retry, BranchRelocKind::Cbz19)?;
        let done = self.writer().pos();
        jit!(self.writer(); b 0_i64)?;

        let mismatch = self.writer().pos();
        jit!(self.writer(); clrex)?;
        let end = self.writer().pos();
        patch_relocation(
            self.writer(),
            low_mismatch,
            mismatch,
            BranchRelocKind::Cbz19,
        )?;
        patch_relocation(
            self.writer(),
            high_mismatch,
            mismatch,
            BranchRelocKind::Cbz19,
        )?;
        patch_relocation(self.writer(), done, end, BranchRelocKind::B26)?;
        Ok(previous)
    }

    fn direct_pair_results(&self, results: [ValueId; 2]) -> Option<[Gpr; 2]> {
        if !results.iter().all(|&result| self.needed(result)) {
            return None;
        }
        match (
            self.result_location(results[0]),
            self.result_location(results[1]),
        ) {
            (Some(Location::Gpr(low)), Some(Location::Gpr(high))) if low != high => {
                Some([low, high])
            }
            _ => None,
        }
    }

    fn compare_exchange_selected(
        &mut self,
        previous: ValueId,
        expected: ValueId,
        replacement: ValueId,
        selected: SelectedMemory,
    ) -> Result<(), CompileError> {
        let access = selected.access();
        let ty = self.value_type(previous)?;
        let size = ScalarSize::from_access(access.size())
            .filter(|_| ty.is_integer())
            .ok_or(CompileError::UnsupportedType(ty))?;
        let address = HostAddress::resolve(self, selected.address())?;
        let expected = self.input(expected, width(ty)?)?;
        let replacement = self.input(replacement, width(ty)?)?;
        let (old, spill) = if self.needed(previous) {
            self.output(previous)?
        } else {
            (self.scratch.take()?, None)
        };
        let expected = self.preserve_atomic_input(size, expected, old)?;
        let replacement = self.preserve_atomic_input(size, replacement, old)?;
        let base = address.atomic_address(self, size, Some(old))?;
        let work = self.scratch.take()?;
        let fallback_scratch = self.scratch.checkpoint();
        let fallback_vectors = self.vector_scratch.checkpoint();

        let fault = if self.emitter.config.features.contains(Aarch64Features::LSE) {
            size.move_gpr(&mut self.emitter.writer, old, expected)?;
            let fault = self.position()?;
            size.compare_exchange(&mut self.emitter.writer, old, replacement, base)?;
            self.record_memory(fault, MemoryAccessKind::Store, access)?;
            fault
        } else {
            let fault = self.position()?;
            self.compare_exchange_exclusive(access, size, base, expected, replacement, old)?;
            fault
        };
        self.defer_atomic(AtomicFallbackSpec {
            access,
            size,
            base,
            old,
            work,
            update: UnalignedUpdate::CompareExchange {
                expected,
                replacement,
            },
            scratch: fallback_scratch,
            vector_scratch: fallback_vectors,
            fault_word_offset: fault,
        })?;
        self.finish(old, spill)
    }

    pub(super) fn exchange_mem(
        &mut self,
        previous: ValueId,
        value: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let selected = self.selected_memory_operand(base, index)?;
        self.exchange_selected(previous, value, selected)
    }

    fn exchange_selected(
        &mut self,
        previous: ValueId,
        value: ValueId,
        selected: SelectedMemory,
    ) -> Result<(), CompileError> {
        let access = selected.access();
        let ty = self.value_type(previous)?;
        let size = ScalarSize::from_access(access.size())
            .filter(|_| ty.is_integer())
            .ok_or(CompileError::UnsupportedType(ty))?;
        let address = HostAddress::resolve(self, selected.address())?;
        let input = self.input(value, width(ty)?)?;
        let (old, spill) = if self.needed(previous) {
            self.output(previous)?
        } else {
            (self.scratch.take()?, None)
        };
        let input = self.preserve_atomic_input(size, input, old)?;
        let base = address.atomic_address(self, size, Some(old))?;
        let work = self.scratch.take()?;
        let fallback_scratch = self.scratch.checkpoint();
        let fallback_vectors = self.vector_scratch.checkpoint();

        let fault = if self.emitter.config.features.contains(Aarch64Features::LSE) {
            let fault = self.position()?;
            size.exchange(&mut self.emitter.writer, input, old, base)?;
            self.record_memory(fault, MemoryAccessKind::Store, access)?;
            fault
        } else {
            self.exchange_exclusive(access, size, base, input, old)?
        };
        self.defer_atomic(AtomicFallbackSpec {
            access,
            size,
            base,
            old,
            work,
            update: UnalignedUpdate::Exchange(input),
            scratch: fallback_scratch,
            vector_scratch: fallback_vectors,
            fault_word_offset: fault,
        })?;
        self.finish(old, spill)
    }

    fn preserve_atomic_input(
        &mut self,
        size: ScalarSize,
        input: Gpr,
        output: Gpr,
    ) -> Result<Gpr, CompileError> {
        if input != output {
            return Ok(input);
        }
        let copy = self.scratch.take()?;
        size.move_gpr(&mut self.emitter.writer, copy, input)?;
        Ok(copy)
    }

    /// Emulate an unaligned x86 LOCK RMW atomically.
    ///
    /// Accesses that fit in one 16-byte granule use LDAXP/STLXP on that
    /// covering pair. Accesses that span two granules take hashed per-line
    /// locks and then use ordinary LDR/STR. A byte exclusive store-same at
    /// the architectural EA makes a write #PF report that address rather
    /// than the aligned container.
    fn unaligned_atomic(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        base: Gpr,
        old: Gpr,
        work: Gpr,
        update: UnalignedUpdate,
    ) -> Result<Option<CompiledLockScope>, CompileError> {
        let scratch = self.scratch.checkpoint();
        let boundary = self.scratch.take()?;
        self.probe_atomic_write(access, base, old, work)?;
        jit!(self.writer(); add X(work.index()), X(base.index()), i64::from(size.bytes()) - 1)?;
        let page_mask = self.emitter.config.host_page_size - 1;
        emit_constant(self.writer(), Width::X64, boundary, page_mask as i64)?;
        jit!(self.writer();
            orr X(boundary.index()), X(base.index()), X(boundary.index())
            ; add X(boundary.index()), X(boundary.index()), 1_i64
            ; cmp X(work.index()), X(boundary.index())
        )?;
        let within_page = self.writer().pos();
        jit!(self.writer(); b.lo 0_i64)?;
        self.probe_atomic_write(access, boundary, old, work)?;
        let probed = self.writer().pos();
        patch_relocation(self.writer(), within_page, probed, BranchRelocKind::BCond19)?;
        self.scratch.restore(scratch);

        jit!(self.writer(); and X(work.index()), X(base.index()), 0xf_i64)?;
        jit!(self.writer(); add X(work.index()), X(work.index()), i64::from(size.bytes()))?;
        jit!(self.writer(); sub X(work.index()), X(work.index()), 17_i64)?;
        let crossing = self.writer().pos();
        self.emit_word(enc::tbnz(1, 31, u32::from(work.index()), 0))?;
        // Both alternatives are emitted, but only one executes. Reuse the same
        // scratch pool rather than charging the second path for the first.
        let branch_scratch = self.scratch.checkpoint();
        let branch_vectors = self.vector_scratch.checkpoint();
        let lock_scope = self.unaligned_locked(access, size, base, old, work, update)?;
        let done = self.writer().pos();
        jit!(self.writer(); b 0_i64)?;
        let exclusive = self.writer().pos();
        patch_relocation(self.writer(), crossing, exclusive, BranchRelocKind::Tbz14)?;
        self.scratch.restore(branch_scratch);
        self.vector_scratch.restore(branch_vectors);
        self.unaligned_covering_exclusive(access, size, base, old, work, update)?;
        let end = self.writer().pos();
        patch_relocation(self.writer(), done, end, BranchRelocKind::B26)?;
        Ok(Some(lock_scope))
    }

    fn probe_atomic_write(
        &mut self,
        access: MemoryAccess,
        address: Gpr,
        value: Gpr,
        status: Gpr,
    ) -> Result<(), CompileError> {
        let retry = self.writer().pos();
        let load = self.position()?;
        ScalarSize::Byte.load_exclusive(self.writer(), value, address)?;
        self.record_memory(load, MemoryAccessKind::Load, access)?;
        let store = self.position()?;
        ScalarSize::Byte.store_exclusive(self.writer(), status, value, address)?;
        self.record_memory(store, MemoryAccessKind::Store, access)?;
        let failed = self.writer().pos();
        jit!(self.writer(); cbnz W(status.index()), 0_i64)?;
        patch_relocation(self.writer(), failed, retry, BranchRelocKind::Cbz19)?;
        Ok(())
    }

    fn unaligned_covering_exclusive(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        base: Gpr,
        old: Gpr,
        work: Gpr,
        update: UnalignedUpdate,
    ) -> Result<(), CompileError> {
        let lo = self.scratch.take()?;
        let hi = self.scratch.take()?;
        let shift = self.scratch.take()?;
        let container = self.vector_scratch.take()?;
        let saved_old = self.vector_scratch.take()?;
        jit!(self.writer(); bic X(work.index()), X(base.index()), 0xf_i64)?;
        let retry = self.writer().pos();
        jit!(self.writer(); and X(shift.index()), X(base.index()), 0xf_i64)?;
        jit!(self.writer(); lsl X(shift.index()), X(shift.index()), 3_i64)?;
        let load = self.position()?;
        jit!(self.writer();
            ldaxp X(lo.index()), X(hi.index()), [X(work.index())]
        )?;
        self.record_memory(load, MemoryAccessKind::Load, access)?;
        jit!(self.writer(); ins V(container.index()).d[0], X(lo.index()))?;
        jit!(self.writer(); ins V(container.index()).d[1], X(hi.index()))?;
        self.extract_from_pair(lo, hi, shift, old, size, work)?;
        let mismatch = self.unaligned_mismatch_branch(size, old, lo, update)?;
        let updated = self.unaligned_updated_value(size, old, shift, update)?;
        jit!(self.writer(); umov X(lo.index()), V(container.index()).d[0])?;
        jit!(self.writer(); umov X(hi.index()), V(container.index()).d[1])?;
        jit!(self.writer(); and X(work.index()), X(base.index()), 0xf_i64)?;
        jit!(self.writer(); lsl X(work.index()), X(work.index()), 3_i64)?;
        jit!(self.writer(); ins V(saved_old.index()).d[0], X(old.index()))?;
        self.insert_into_pair(lo, hi, work, updated, size, old)?;
        jit!(self.writer(); umov X(old.index()), V(saved_old.index()).d[0])?;
        jit!(self.writer(); bic X(work.index()), X(base.index()), 0xf_i64)?;
        let store = self.position()?;
        jit!(self.writer();
            stlxp W(shift.index()), X(lo.index()), X(hi.index()), [X(work.index())]
        )?;
        self.record_memory(store, MemoryAccessKind::Store, access)?;
        let retry_branch = self.writer().pos();
        jit!(self.writer(); cbnz W(shift.index()), 0_i64)?;
        patch_relocation(self.writer(), retry_branch, retry, BranchRelocKind::Cbz19)?;
        if let Some(mismatch) = mismatch {
            let done = self.writer().pos();
            jit!(self.writer(); b 0_i64)?;
            let clear = self.writer().pos();
            jit!(self.writer(); clrex)?;
            patch_relocation(self.writer(), mismatch, clear, BranchRelocKind::Cbz19)?;
            let end = self.writer().pos();
            patch_relocation(self.writer(), done, end, BranchRelocKind::B26)?;
        }
        Ok(())
    }

    fn unaligned_locked(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        base: Gpr,
        old: Gpr,
        work: Gpr,
        update: UnalignedUpdate,
    ) -> Result<CompiledLockScope, CompileError> {
        let line = self.scratch.take()?;
        let scratch = self.scratch.take()?;
        let first = self.position()?;
        self.emit_word(ScalarSize::Byte.load(old, HostAddress::Base(base)))?;
        self.record_memory(first, MemoryAccessKind::Load, access)?;
        jit!(self.writer(); add X(work.index()), X(base.index()), i64::from(size.bytes()) - 1)?;
        let last = self.position()?;
        self.emit_word(ScalarSize::Byte.load(old, HostAddress::Base(work)))?;
        self.record_memory(last, MemoryAccessKind::Load, access)?;

        let locks = self.emitter.config.unaligned_atomic_locks;
        let owner = self.emitter.config.state_base;
        if locks == 0 {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        emit_constant(self.writer(), Width::X64, work, locks as i64)?;
        jit!(self.writer(); lsr X(line.index()), X(base.index()), 6_i64)?;
        jit!(self.writer(); and X(line.index()), X(line.index()), 63_i64)?;
        jit!(self.writer(); add X(line.index()), X(work.index()), X(line.index()), lsl #3)?;
        jit!(self.writer(); add X(scratch.index()), X(base.index()), i64::from(size.bytes()) - 1)?;
        jit!(self.writer(); lsr X(scratch.index()), X(scratch.index()), 6_i64)?;
        jit!(self.writer(); and X(scratch.index()), X(scratch.index()), 63_i64)?;
        jit!(self.writer(); add X(scratch.index()), X(work.index()), X(scratch.index()), lsl #3)?;
        jit!(self.writer(); cmp X(line.index()), X(scratch.index()))?;
        jit!(self.writer(); csel X(work.index()), X(line.index()), X(scratch.index()), lo)?;
        jit!(self.writer(); csel X(scratch.index()), X(scratch.index()), X(line.index()), lo)?;
        let critical_start = self.position()?;
        self.acquire_unaligned_lock(work, line, old, owner)?;
        jit!(self.writer(); eor X(line.index()), X(scratch.index()), X(work.index()))?;
        jit!(self.writer(); and X(line.index()), X(line.index()), -2_i64)?;
        let second = self.writer().pos();
        jit!(self.writer(); cbz X(line.index()), 0_i64)?;
        self.acquire_unaligned_lock(scratch, line, old, owner)?;
        let locked = self.writer().pos();
        patch_relocation(self.writer(), second, locked, BranchRelocKind::Cbz19)?;

        self.unaligned_atomic_load(access, size, base, old)?;
        let mismatch = self.unaligned_mismatch_branch(size, old, line, update)?;
        let updated = self.unaligned_updated_value(size, old, line, update)?;
        self.unaligned_atomic_store(access, size, base, updated)?;
        if let Some(mismatch) = mismatch {
            let stored = self.writer().pos();
            jit!(self.writer(); b 0_i64)?;
            let skip_store = self.writer().pos();
            jit!(self.writer(); dmb 0xb_i64)?;
            patch_relocation(self.writer(), mismatch, skip_store, BranchRelocKind::Cbz19)?;
            let released = self.writer().pos();
            patch_relocation(self.writer(), stored, released, BranchRelocKind::B26)?;
        }

        self.release_unaligned_lock(scratch, line)?;
        self.release_unaligned_lock(work, line)?;
        let critical_end = self.position()?;
        Ok(CompiledLockScope::new(
            critical_start,
            critical_end,
            [work.index(), scratch.index()],
            owner.index(),
        ))
    }

    fn acquire_unaligned_lock(
        &mut self,
        lock: Gpr,
        status: Gpr,
        data: Gpr,
        owner: Gpr,
    ) -> Result<(), CompileError> {
        let retry = self.writer().pos();
        ScalarSize::Qword.load_exclusive(self.writer(), data, lock)?;
        let available = self.writer().pos();
        jit!(self.writer(); cbz X(data.index()), 0_i64)?;
        jit!(self.writer(); cmp X(data.index()), X(owner.index()))?;
        let occupied = self.writer().pos();
        jit!(self.writer(); b.ne 0_i64)?;
        jit!(self.writer(); clrex)?;
        let owned = self.writer().pos();
        jit!(self.writer(); b 0_i64)?;
        let acquire = self.writer().pos();
        patch_relocation(self.writer(), available, acquire, BranchRelocKind::Cbz19)?;
        patch_relocation(self.writer(), occupied, retry, BranchRelocKind::BCond19)?;
        jit!(self.writer();
            orr X(lock.index()), X(lock.index()), 1_i64
            ; sub X(data.index()), X(lock.index()), 1_i64
        )?;
        ScalarSize::Qword.store_exclusive(self.writer(), status, owner, data)?;
        let acquired = self.writer().pos();
        jit!(self.writer(); cbz W(status.index()), 0_i64)?;
        jit!(self.writer(); and X(lock.index()), X(lock.index()), -2_i64)?;
        let retry_branch = self.writer().pos();
        jit!(self.writer(); b 0_i64)?;
        let done = self.writer().pos();
        patch_relocation(self.writer(), owned, done, BranchRelocKind::B26)?;
        patch_relocation(self.writer(), acquired, done, BranchRelocKind::Cbz19)?;
        patch_relocation(self.writer(), retry_branch, retry, BranchRelocKind::B26)?;
        Ok(())
    }

    fn release_unaligned_lock(&mut self, tagged: Gpr, address: Gpr) -> Result<(), CompileError> {
        let skip = self.writer().pos();
        self.emit_word(enc::tbz(0, 0, u32::from(tagged.index()), 0))?;
        jit!(self.writer(); and X(address.index()), X(tagged.index()), -2_i64)?;
        jit!(self.writer(); stlr XZR, [X(address.index())])?;
        let done = self.writer().pos();
        patch_relocation(self.writer(), skip, done, BranchRelocKind::Tbz14)?;
        Ok(())
    }

    fn unaligned_mismatch_branch(
        &mut self,
        size: ScalarSize,
        old: Gpr,
        scratch: Gpr,
        update: UnalignedUpdate,
    ) -> Result<Option<usize>, CompileError> {
        let UnalignedUpdate::CompareExchange { expected, .. } = update else {
            return Ok(None);
        };
        size.difference(self.writer(), scratch, old, expected)?;
        let mismatch = self.writer().pos();
        match size {
            ScalarSize::Qword => jit!(self.writer(); cbnz X(scratch.index()), 0_i64)?,
            ScalarSize::Byte | ScalarSize::Word | ScalarSize::Dword => {
                jit!(self.writer(); cbnz W(scratch.index()), 0_i64)?;
            }
        }
        Ok(Some(mismatch))
    }

    fn unaligned_updated_value(
        &mut self,
        size: ScalarSize,
        old: Gpr,
        updated: Gpr,
        update: UnalignedUpdate,
    ) -> Result<Gpr, CompileError> {
        match update {
            UnalignedUpdate::Rmw(operation, input) => {
                size.combine(self.writer(), operation, updated, old, input)?;
                Ok(updated)
            }
            UnalignedUpdate::Neg => {
                size.negate(self.writer(), updated, old)?;
                Ok(updated)
            }
            UnalignedUpdate::Exchange(input)
            | UnalignedUpdate::CompareExchange {
                replacement: input, ..
            } => {
                size.move_gpr(self.writer(), updated, input)?;
                Ok(updated)
            }
        }
    }

    fn extract_from_pair(
        &mut self,
        lo: Gpr,
        hi: Gpr,
        shift: Gpr,
        dest: Gpr,
        size: ScalarSize,
        tmp: Gpr,
    ) -> Result<(), CompileError> {
        let high = self.writer().pos();
        self.emit_word(enc::tbnz(0, 6, u32::from(shift.index()), 0))?;
        jit!(self.writer(); lsr X(dest.index()), X(lo.index()), X(shift.index()))?;
        jit!(self.writer(); mov X(tmp.index()), 64_i64)?;
        jit!(self.writer(); sub X(tmp.index()), X(tmp.index()), X(shift.index()))?;
        jit!(self.writer(); lsl X(tmp.index()), X(hi.index()), X(tmp.index()))?;
        jit!(self.writer(); orr X(dest.index()), X(dest.index()), X(tmp.index()))?;
        let done = self.writer().pos();
        jit!(self.writer(); b 0_i64)?;
        let high_path = self.writer().pos();
        patch_relocation(self.writer(), high, high_path, BranchRelocKind::Tbz14)?;
        jit!(self.writer(); sub X(tmp.index()), X(shift.index()), 64_i64)?;
        jit!(self.writer(); lsr X(dest.index()), X(hi.index()), X(tmp.index()))?;
        let end = self.writer().pos();
        patch_relocation(self.writer(), done, end, BranchRelocKind::B26)?;
        if let Some(mask) = size.operand_mask() {
            jit!(self.writer(); and X(dest.index()), X(dest.index()), mask)?;
        }
        Ok(())
    }

    fn insert_into_pair(
        &mut self,
        lo: Gpr,
        hi: Gpr,
        shift: Gpr,
        value: Gpr,
        size: ScalarSize,
        tmp: Gpr,
    ) -> Result<(), CompileError> {
        if let Some(mask) = size.operand_mask() {
            jit!(self.writer(); and X(value.index()), X(value.index()), mask)?;
        }
        let high = self.writer().pos();
        self.emit_word(enc::tbnz(0, 6, u32::from(shift.index()), 0))?;
        emit_constant(self.writer(), Width::X64, tmp, size.insert_mask())?;
        jit!(self.writer(); lsl X(tmp.index()), X(tmp.index()), X(shift.index()))?;
        jit!(self.writer(); bic X(lo.index()), X(lo.index()), X(tmp.index()))?;
        jit!(self.writer(); lsl X(tmp.index()), X(value.index()), X(shift.index()))?;
        jit!(self.writer(); orr X(lo.index()), X(lo.index()), X(tmp.index()))?;
        jit!(self.writer(); mov X(tmp.index()), 64_i64)?;
        jit!(self.writer(); sub X(tmp.index()), X(tmp.index()), X(shift.index()))?;
        emit_constant(self.writer(), Width::X64, shift, size.insert_mask())?;
        jit!(self.writer(); lsr X(shift.index()), X(shift.index()), X(tmp.index()))?;
        jit!(self.writer(); bic X(hi.index()), X(hi.index()), X(shift.index()))?;
        jit!(self.writer(); lsr X(tmp.index()), X(value.index()), X(tmp.index()))?;
        jit!(self.writer(); orr X(hi.index()), X(hi.index()), X(tmp.index()))?;
        let done = self.writer().pos();
        jit!(self.writer(); b 0_i64)?;
        let high_path = self.writer().pos();
        patch_relocation(self.writer(), high, high_path, BranchRelocKind::Tbz14)?;
        jit!(self.writer(); sub X(tmp.index()), X(shift.index()), 64_i64)?;
        emit_constant(self.writer(), Width::X64, shift, size.insert_mask())?;
        jit!(self.writer(); lsl X(shift.index()), X(shift.index()), X(tmp.index()))?;
        jit!(self.writer(); bic X(hi.index()), X(hi.index()), X(shift.index()))?;
        jit!(self.writer(); lsl X(tmp.index()), X(value.index()), X(tmp.index()))?;
        jit!(self.writer(); orr X(hi.index()), X(hi.index()), X(tmp.index()))?;
        let end = self.writer().pos();
        patch_relocation(self.writer(), done, end, BranchRelocKind::B26)?;
        Ok(())
    }

    fn unaligned_atomic_load(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        base: Gpr,
        old: Gpr,
    ) -> Result<u32, CompileError> {
        jit!(self.writer(); dmb 0xb_i64)?;
        let load = self.position()?;
        self.emit_word(size.load(old, HostAddress::Base(base)))?;
        self.record_memory(load, MemoryAccessKind::Load, access)?;
        Ok(load)
    }

    fn unaligned_atomic_store(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        base: Gpr,
        value: Gpr,
    ) -> Result<u32, CompileError> {
        let store = self.position()?;
        self.emit_word(size.store(value.into(), HostAddress::Base(base)))?;
        self.record_memory(store, MemoryAccessKind::Store, access)?;
        jit!(self.writer(); dmb 0xb_i64)?;
        Ok(store)
    }

    fn compare_exchange_exclusive(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        base: Gpr,
        expected: Gpr,
        replacement: Gpr,
        old: Gpr,
    ) -> Result<(), CompileError> {
        let status = self.scratch.take()?;
        let retry = self.emitter.writer.pos();
        let load = self.position()?;
        size.load_exclusive(&mut self.emitter.writer, old, base)?;
        self.record_memory(load, MemoryAccessKind::Load, access)?;
        size.difference(&mut self.emitter.writer, status, old, expected)?;
        let mismatch = self.emitter.writer.pos();
        let writer = &mut self.emitter.writer;
        match size {
            ScalarSize::Qword => jit!(writer; cbnz X(status.index()), 0_i64)?,
            ScalarSize::Byte | ScalarSize::Word | ScalarSize::Dword => {
                jit!(writer; cbnz W(status.index()), 0_i64)?
            }
        }
        let store = self.position()?;
        size.store_exclusive(&mut self.emitter.writer, status, replacement, base)?;
        self.record_memory(store, MemoryAccessKind::Store, access)?;
        let retry_branch = self.emitter.writer.pos();
        let writer = &mut self.emitter.writer;
        jit!(writer; cbnz W(status.index()), 0_i64)?;
        patch_relocation(writer, retry_branch, retry, BranchRelocKind::Cbz19)?;
        let done = self.emitter.writer.pos();
        let writer = &mut self.emitter.writer;
        jit!(writer; b 0_i64)?;
        let clear = writer.pos();
        jit!(writer; clrex)?;
        let end = writer.pos();
        patch_relocation(writer, mismatch, clear, BranchRelocKind::BCond19)?;
        patch_relocation(writer, done, end, BranchRelocKind::B26)?;
        Ok(())
    }

    fn exchange_exclusive(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        base: Gpr,
        input: Gpr,
        old: Gpr,
    ) -> Result<u32, CompileError> {
        let status = self.scratch.take()?;
        let retry = self.emitter.writer.pos();
        let load = self.position()?;
        size.load_exclusive(&mut self.emitter.writer, old, base)?;
        self.record_memory(load, MemoryAccessKind::Load, access)?;
        let store = self.position()?;
        size.store_exclusive(&mut self.emitter.writer, status, input, base)?;
        self.record_memory(store, MemoryAccessKind::Store, access)?;
        let branch = self.emitter.writer.pos();
        let writer = &mut self.emitter.writer;
        jit!(writer; cbnz W(status.index()), 0_i64)?;
        patch_relocation(writer, branch, retry, BranchRelocKind::Cbz19)?;
        Ok(load)
    }

    fn atomic_lse(
        &mut self,
        operation: AtomicOp,
        access: MemoryAccess,
        size: ScalarSize,
        base: Gpr,
        source: Gpr,
        old: Gpr,
    ) -> Result<u32, CompileError> {
        let fault = self.position()?;
        size.emit_lse(&mut self.emitter.writer, operation, source, old, base)?;
        self.record_memory(fault, MemoryAccessKind::Store, access)?;
        Ok(fault)
    }

    fn lse_atomic_source(
        &mut self,
        operation: AtomicOp,
        input: Gpr,
        size: ScalarSize,
    ) -> Result<Gpr, CompileError> {
        match operation {
            AtomicOp::Sub => {
                let source = self.scratch.take()?;
                size.negate(&mut self.emitter.writer, source, input)?;
                Ok(source)
            }
            AtomicOp::And => {
                let source = self.scratch.take()?;
                size.invert(&mut self.emitter.writer, source, input)?;
                Ok(source)
            }
            AtomicOp::Add | AtomicOp::Or | AtomicOp::Xor => Ok(input),
        }
    }

    fn atomic_exclusive(
        &mut self,
        operation: AtomicOp,
        access: MemoryAccess,
        size: ScalarSize,
        base: Gpr,
        input: Gpr,
        old: Gpr,
    ) -> Result<u32, CompileError> {
        let updated = self.scratch.take()?;
        let status = self.scratch.take()?;
        let retry = self.emitter.writer.pos();
        let load = self.position()?;
        size.load_exclusive(&mut self.emitter.writer, old, base)?;
        self.record_memory(load, MemoryAccessKind::Load, access)?;
        size.combine(&mut self.emitter.writer, operation, updated, old, input)?;
        let store = self.position()?;
        size.store_exclusive(&mut self.emitter.writer, status, updated, base)?;
        self.record_memory(store, MemoryAccessKind::Store, access)?;
        let branch = self.emitter.writer.pos();
        let writer = &mut self.emitter.writer;
        jit!(writer; cbnz W(status.index()), 0_i64)?;
        patch_relocation(writer, branch, retry, BranchRelocKind::Cbz19)?;
        Ok(load)
    }

    fn atomic_neg_lse(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        base: Gpr,
        old: Gpr,
    ) -> Result<u32, CompileError> {
        let expected = self.scratch.take()?;
        let replacement = self.scratch.take()?;
        let load = self.position()?;
        self.emit_word(size.load(old, HostAddress::Base(base)))?;
        self.record_memory(load, MemoryAccessKind::Load, access)?;

        let retry = self.emitter.writer.pos();
        size.negate(self.writer(), replacement, old)?;
        size.move_gpr(self.writer(), expected, old)?;
        let compare_exchange = self.position()?;
        size.compare_exchange(self.writer(), expected, replacement, base)?;
        self.record_memory(compare_exchange, MemoryAccessKind::Store, access)?;
        size.compare(self.writer(), expected, old)?;
        size.move_gpr(self.writer(), old, expected)?;
        let retry_branch = self.emitter.writer.pos();
        jit!(self.writer(); b.ne 0_i64)?;
        patch_relocation(self.writer(), retry_branch, retry, BranchRelocKind::BCond19)?;
        Ok(compare_exchange)
    }

    fn atomic_neg_exclusive(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        base: Gpr,
        old: Gpr,
    ) -> Result<u32, CompileError> {
        let replacement = self.scratch.take()?;
        let status = self.scratch.take()?;
        let retry = self.emitter.writer.pos();
        let load = self.position()?;
        size.load_exclusive(self.writer(), old, base)?;
        self.record_memory(load, MemoryAccessKind::Load, access)?;
        size.negate(self.writer(), replacement, old)?;
        let store = self.position()?;
        size.store_exclusive(self.writer(), status, replacement, base)?;
        self.record_memory(store, MemoryAccessKind::Store, access)?;
        let retry_branch = self.emitter.writer.pos();
        jit!(self.writer(); cbnz W(status.index()), 0_i64)?;
        patch_relocation(self.writer(), retry_branch, retry, BranchRelocKind::Cbz19)?;
        Ok(load)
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
        let fault = match access.order() {
            MemoryOrder::Relaxed => self.emit_word(relaxed)?,
            MemoryOrder::AcqRel => self.release_store(access, size, address, value)?,
            MemoryOrder::Barriered => {
                let writer = &mut self.emitter.writer;
                jit!(writer; dmb 0xb_i64)?;
                self.emit_word(relaxed)?
            }
        };
        self.record_memory(fault, MemoryAccessKind::Store, access)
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
                let word = self.scratch.take()?;
                let fault = self.acquire_load(access, scalar, address, word)?;
                scalar.move_to_vector(&mut self.emitter.writer, dst, word)?;
                fault
            }
            MemoryOrder::AcqRel | MemoryOrder::Barriered => {
                let fault = self.emit_word(relaxed)?;
                let writer = &mut self.emitter.writer;
                jit!(writer; dmb 0x9_i64)?;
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
        let fault = match access.order() {
            MemoryOrder::Relaxed => self.emit_word(relaxed)?,
            MemoryOrder::AcqRel if access.size() != AccessSize::Vec128 => {
                let scalar = ScalarSize::from_access(access.size())
                    .ok_or(CompileError::InvalidInstruction(self.inst))?;
                let source = self.scratch.take()?;
                scalar.move_from_vector(&mut self.emitter.writer, source, value)?;
                self.release_store(access, scalar, address, source.into())?
            }
            MemoryOrder::AcqRel | MemoryOrder::Barriered => {
                let writer = &mut self.emitter.writer;
                jit!(writer; dmb 0xb_i64)?;
                self.emit_word(relaxed)?
            }
        };
        self.record_memory(fault, MemoryAccessKind::Store, access)
    }

    fn acquire_load(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        address: HostAddress,
        result: Gpr,
    ) -> Result<u32, CompileError> {
        let features = self.emitter.config.features;
        let direct = features
            .contains(Aarch64Features::RCPC2)
            .then(|| address.rcpc2(size))
            .flatten();
        let fault = if let Some((base, offset)) = direct {
            let fault = self.position()?;
            size.acquire_unscaled(&mut self.emitter.writer, result, base, offset)?;
            fault
        } else {
            let base = address.atomic_address(self, size, Some(result))?;
            let fault = self.position()?;
            size.acquire(
                &mut self.emitter.writer,
                result,
                base,
                features.contains(Aarch64Features::RCPC),
            )?;
            fault
        };
        if needs_alignment_patch(access) {
            let barrier_word_offset = self.position()?;
            let writer = &mut self.emitter.writer;
            jit!(writer; nop)?;
            self.emitter.tso_patches.push(CompiledTsoPatch::Load {
                fault_word_offset: fault,
                barrier_word_offset,
                relaxed_word: size.load(result, address),
            });
        }
        Ok(fault)
    }

    fn release_store(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        address: HostAddress,
        value: StoreOperand,
    ) -> Result<u32, CompileError> {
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
        if needs_alignment_patch(access) {
            self.emitter.tso_patches.push(CompiledTsoPatch::Store {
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

    pub(super) fn push_pair(
        &mut self,
        next_address: ValueId,
        first_next: ValueId,
        first_stored: ValueId,
        second_stored: ValueId,
        first_value: ValueId,
        second_value: ValueId,
        address: ValueId,
        first_position: usize,
    ) -> Result<(), CompileError> {
        let access = self.memory_access()?;
        let size = ScalarSize::from_access(access.size())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        if !matches!(size, ScalarSize::Dword | ScalarSize::Qword) {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let address_width = width(self.value_type(next_address)?)?;
        let value_width = width(self.value_type(first_value)?)?;
        let pair_offset = -i32::from(access.size().bytes()) * 2;
        let (dst, spill) = self.output_or_scratch(next_address)?;
        let second_position = self.position;
        self.position = first_position;
        self.rewind_inputs();
        let address = self.input(address, address_width)?;
        let first = self.input(first_value, value_width)?;
        self.position = second_position;
        self.rewind_inputs();
        let second = self.input(second_value, value_width)?;
        let mut first = first;
        let mut second = second;
        if first == address {
            let copy = self.scratch.take()?;
            emit_move(&mut self.emitter.writer, value_width, copy, first)?;
            first = copy;
        }
        if second == address || second == first {
            let copy = self.scratch.take()?;
            emit_move(&mut self.emitter.writer, value_width, copy, second)?;
            second = copy;
        }

        let fault = if dst == address {
            self.emit_stp_pre(value_width, second, first, dst, pair_offset)?
        } else if dst == first || dst == second {
            let fault =
                self.emit_stp_unscaled(value_width, second, first, address, pair_offset)?;
            let amount = i64::from(-pair_offset);
            let writer = &mut self.emitter.writer;
            match address_width {
                Width::W32 => jit!(writer; sub W(dst.index()), W(address.index()), amount)?,
                Width::X64 => jit!(writer; sub X(dst.index()), X(address.index()), amount)?,
            }
            fault
        } else {
            emit_move(&mut self.emitter.writer, address_width, dst, address)?;
            self.emit_stp_pre(value_width, second, first, dst, pair_offset)?
        };
        self.record_memory(fault, MemoryAccessKind::Store, access)?;
        self.finish(dst, spill)?;

        if first_next_is_live_after_pair(self.emitter, first_next, self.inst) {
            let (out, spill) = self.output(first_next)?;
            let step = i64::from(access.size().bytes());
            let writer = &mut self.emitter.writer;
            match address_width {
                Width::W32 => jit!(writer; add W(out.index()), W(dst.index()), step)?,
                Width::X64 => jit!(writer; add X(out.index()), X(dst.index()), step)?,
            }
            self.finish(out, spill)?;
        }
        if self.needed(first_stored) {
            let (out, spill) = self.output(first_stored)?;
            emit_move(&mut self.emitter.writer, value_width, out, first)?;
            self.finish(out, spill)?;
        }
        if self.needed(second_stored) {
            let (out, spill) = self.output(second_stored)?;
            emit_move(&mut self.emitter.writer, value_width, out, second)?;
            self.finish(out, spill)?;
        }
        Ok(())
    }

    fn emit_stp_pre(
        &mut self,
        width: Width,
        low: Gpr,
        high: Gpr,
        base: Gpr,
        offset: i32,
    ) -> Result<u32, CompileError> {
        let fault = self.position()?;
        let writer = &mut self.emitter.writer;
        let offset = i64::from(offset);
        match width {
            Width::W32 => {
                jit!(writer; stp W(low.index()), W(high.index()), [X(base.index()), #offset]!)
            }
            Width::X64 => {
                jit!(writer; stp X(low.index()), X(high.index()), [X(base.index()), #offset]!)
            }
        }?;
        Ok(fault)
    }

    fn emit_stp_unscaled(
        &mut self,
        width: Width,
        low: Gpr,
        high: Gpr,
        base: Gpr,
        offset: i32,
    ) -> Result<u32, CompileError> {
        let fault = self.position()?;
        let writer = &mut self.emitter.writer;
        let offset = i64::from(offset);
        match width {
            Width::W32 => {
                jit!(writer; stp W(low.index()), W(high.index()), [X(base.index()), #offset])
            }
            Width::X64 => {
                jit!(writer; stp X(low.index()), X(high.index()), [X(base.index()), #offset])
            }
        }?;
        Ok(fault)
    }

    pub(super) fn pop_pair(
        &mut self,
        next_address: ValueId,
        _first_next: ValueId,
        first_value: ValueId,
        second_value: ValueId,
        address: ValueId,
        first_position: usize,
        first_inst: InstId,
    ) -> Result<(), CompileError> {
        let access = self.memory_access()?;
        let size = ScalarSize::from_access(access.size())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        if !matches!(size, ScalarSize::Dword | ScalarSize::Qword) {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let address_width = width(self.value_type(next_address)?)?;
        let value_width = width(self.value_type(first_value)?)?;
        let pair_offset = i32::from(access.size().bytes()) * 2;
        let (dst, spill) = self.output_or_scratch(next_address)?;
        let second_position = self.position;
        let second_inst = self.inst;
        self.position = first_position;
        self.inst = first_inst;
        self.emitter.current_inst = Some(first_inst);
        self.emitter.current_position = Some(first_position);
        self.rewind_inputs();
        let address = self.input(address, address_width)?;
        let (first, first_spill) = self.output_or_scratch(first_value)?;
        self.position = second_position;
        self.inst = second_inst;
        self.emitter.current_inst = Some(second_inst);
        self.emitter.current_position = Some(second_position);
        self.rewind_inputs();
        let (second, second_spill) = self.output_or_scratch(second_value)?;
        if first == second || dst != address || dst == first || dst == second {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let fault = self.emit_ldp_post(value_width, first, second, dst, pair_offset)?;
        self.record_memory(fault, MemoryAccessKind::Load, access)?;
        self.finish(dst, spill)?;
        self.finish(first, first_spill)?;
        self.finish(second, second_spill)?;
        Ok(())
    }

    fn emit_ldp_post(
        &mut self,
        width: Width,
        low: Gpr,
        high: Gpr,
        base: Gpr,
        offset: i32,
    ) -> Result<u32, CompileError> {
        let fault = self.position()?;
        let writer = &mut self.emitter.writer;
        let offset = i64::from(offset);
        match width {
            Width::W32 => {
                jit!(writer; ldp W(low.index()), W(high.index()), [X(base.index())], #offset)
            }
            Width::X64 => {
                jit!(writer; ldp X(low.index()), X(high.index()), [X(base.index())], #offset)
            }
        }?;
        Ok(fault)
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

    pub(super) fn string_load(
        &mut self,
        next_address: ValueId,
        result: ValueId,
        address: ValueId,
        previous: ValueId,
        count: ValueId,
        step: ValueId,
    ) -> Result<(), CompileError> {
        let access = self.memory_access()?;
        let size = ScalarSize::from_access(access.size())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let address_width = width(self.value_type(next_address)?)?;
        let value_width = width(self.value_type(result)?)?;
        let single = immediate(self.emitter.superblock, count) == Some(1);

        let (address_out, address_spill) = self.output_or_scratch(next_address)?;
        let (value_out, value_spill) = self.output_or_scratch(result)?;
        if !single || matches!(access.size(), AccessSize::Byte | AccessSize::Word) {
            self.copy_inputs(&[(address_out, address), (value_out, previous)])?;
        } else {
            self.copy_inputs(&[(address_out, address)])?;
        }

        if access.order() == MemoryOrder::Barriered {
            jit!(self.writer(); dmb 0x9_i64)?;
        }

        if single {
            let step = self.element_step(step, access.size())?;
            self.load_string_element(access, size, address_out, value_out, value_width, None)?;
            self.advance_address(address_out, address_width, step)?;
        } else {
            let count_out = self.scratch.take()?;
            self.copy_to(count_out, count, address_width)?;
            let done_branch = self.writer().pos();
            match address_width {
                Width::W32 => jit!(self.writer(); cbz W(count_out.index()), 0_i64)?,
                Width::X64 => jit!(self.writer(); cbz X(count_out.index()), 0_i64)?,
            }

            let step = self.element_step(step, access.size())?;
            let loop_start = self.writer().pos();
            let progress = [
                (StateSlot::Gpr(6), address_out, address_width),
                (StateSlot::Gpr(1), count_out, address_width),
            ];
            let accumulator = (StateSlot::Gpr(0), value_out, value_width);
            let progress_with_accumulator = [progress[0], progress[1], accumulator];
            let progress = if self.emitter.config.string_fault_semantics
                == StringFaultSemantics::Architectural
            {
                &progress_with_accumulator[..]
            } else {
                &progress[..]
            };
            self.load_string_element(
                access,
                size,
                address_out,
                value_out,
                value_width,
                Some(progress),
            )?;
            self.advance_address(address_out, address_width, step)?;
            match address_width {
                Width::W32 => jit!(self.writer();
                    sub W(count_out.index()), W(count_out.index()), 1_i64
                )?,
                Width::X64 => jit!(self.writer();
                    sub X(count_out.index()), X(count_out.index()), 1_i64
                )?,
            }
            let loop_branch = self.writer().pos();
            match address_width {
                Width::W32 => jit!(self.writer(); cbnz W(count_out.index()), 0_i64)?,
                Width::X64 => jit!(self.writer(); cbnz X(count_out.index()), 0_i64)?,
            }
            patch_relocation(
                self.writer(),
                loop_branch,
                loop_start,
                BranchRelocKind::Cbz19,
            )?;
            let done = self.writer().pos();
            patch_relocation(self.writer(), done_branch, done, BranchRelocKind::Cbz19)?;
        }

        if access.order() == MemoryOrder::Barriered {
            jit!(self.writer(); dmb 0xb_i64)?;
        }
        self.finish(address_out, address_spill)?;
        self.finish(value_out, value_spill)
    }

    fn load_string_element(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        address: Gpr,
        value: Gpr,
        value_width: Width,
        progress: Option<&[(StateSlot, Gpr, Width)]>,
    ) -> Result<(), CompileError> {
        let loaded = if matches!(access.size(), AccessSize::Byte | AccessSize::Word) {
            self.scratch.take()?
        } else {
            value
        };
        let address = HostAddress::Base(address);
        let relaxed = size.load(loaded, address);
        let fault = match access.order() {
            MemoryOrder::Relaxed | MemoryOrder::Barriered => self.emit_word(relaxed)?,
            MemoryOrder::AcqRel => self.acquire_load(access, size, address, loaded)?,
        };
        if let Some(progress) = progress {
            self.record_string_memory(
                fault,
                MemoryAccessKind::Load,
                access,
                false,
                None,
                progress,
            )?;
        } else {
            self.record_memory(fault, MemoryAccessKind::Load, access)?;
        }

        let bits = match access.size() {
            AccessSize::Byte => 8,
            AccessSize::Word => 16,
            AccessSize::Dword | AccessSize::Qword => return Ok(()),
            AccessSize::Vec128 | AccessSize::Vec256 => unreachable!(),
        };
        match value_width {
            Width::W32 => jit!(self.writer();
                bfxil W(value.index()), W(loaded.index()), #0, #bits
            )?,
            Width::X64 => jit!(self.writer();
                bfxil X(value.index()), X(loaded.index()), #0, #bits
            )?,
        }
        Ok(())
    }

    pub(super) fn string_store(
        &mut self,
        next_address: ValueId,
        next_count: ValueId,
        address: ValueId,
        value: ValueId,
        count: ValueId,
        step: ValueId,
    ) -> Result<(), CompileError> {
        let access = self.memory_access()?;
        let size = ScalarSize::from_access(access.size())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let address_width = width(self.value_type(next_address)?)?;
        let value_width = width(self.value_type(value)?)?;

        let (address_out, address_spill) = self.output_or_scratch(next_address)?;
        let (count_out, count_spill) = self.output_or_scratch(next_count)?;
        self.copy_inputs(&[(address_out, address), (count_out, count)])?;

        if immediate(self.emitter.superblock, count) == Some(1) {
            let step_reg = self.element_step(step, access.size())?;
            let value = self.input(value, value_width)?;
            if access.order() == MemoryOrder::Barriered {
                jit!(self.writer(); dmb 0x9_i64)?;
            }
            let address = HostAddress::Base(address_out);
            let relaxed = size.store(value.into(), address);
            let fault = match access.order() {
                MemoryOrder::Relaxed | MemoryOrder::Barriered => self.emit_word(relaxed)?,
                MemoryOrder::AcqRel => self.release_store(access, size, address, value.into())?,
            };
            self.record_memory(fault, MemoryAccessKind::Store, access)?;
            self.advance_address(address_out, address_width, step_reg)?;
            match address_width {
                Width::W32 => {
                    jit!(self.writer(); sub W(count_out.index()), W(count_out.index()), 1_i64)?
                }
                Width::X64 => {
                    jit!(self.writer(); sub X(count_out.index()), X(count_out.index()), 1_i64)?
                }
            }
            if access.order() == MemoryOrder::Barriered {
                jit!(self.writer(); dmb 0xb_i64)?;
            }
            self.finish(address_out, address_spill)?;
            return self.finish(count_out, count_spill);
        }

        let step_reg = self.scratch.take()?;
        let checkpoint = self.scratch.checkpoint();
        let step_in = self.input(step, Width::W32)?;
        emit_move(&mut self.emitter.writer, Width::W32, step_reg, step_in)?;
        self.scratch.restore(checkpoint);

        let step_shift = match access.size() {
            AccessSize::Byte => 0,
            AccessSize::Word => 8,
            AccessSize::Dword => 16,
            AccessSize::Qword => 24,
            AccessSize::Vec128 | AccessSize::Vec256 => unreachable!(),
        };
        let writer = &mut self.emitter.writer;
        if step_shift != 0 {
            jit!(writer; asr W(step_reg.index()), W(step_reg.index()), #step_shift)?;
        }
        jit!(writer; sxtb W(step_reg.index()), W(step_reg.index()))?;
        if address_width == Width::X64 {
            jit!(writer; sxtw X(step_reg.index()), W(step_reg.index()))?;
        }

        if access.order() == MemoryOrder::Barriered {
            jit!(writer; dmb 0x9_i64)?;
        }
        let done_branch = writer.pos();
        match address_width {
            Width::W32 => jit!(writer; cbz W(count_out.index()), 0_i64)?,
            Width::X64 => jit!(writer; cbz X(count_out.index()), 0_i64)?,
        }
        let loop_start = writer.pos();
        let value = self.input(value, value_width)?;
        let address = HostAddress::Base(address_out);
        let relaxed = size.store(value.into(), address);
        let fault = match access.order() {
            MemoryOrder::Relaxed | MemoryOrder::Barriered => self.emit_word(relaxed)?,
            MemoryOrder::AcqRel => self.release_store(access, size, address, value.into())?,
        };
        let progress = [
            (StateSlot::Gpr(7), address_out, address_width),
            (StateSlot::Gpr(1), count_out, address_width),
        ];
        self.record_string_memory(
            fault,
            MemoryAccessKind::Store,
            access,
            false,
            None,
            &progress,
        )?;
        let writer = &mut self.emitter.writer;
        match address_width {
            Width::W32 => jit!(writer;
                add W(address_out.index()), W(address_out.index()), W(step_reg.index());
                sub W(count_out.index()), W(count_out.index()), 1_i64
            )?,
            Width::X64 => jit!(writer;
                add X(address_out.index()), X(address_out.index()), X(step_reg.index());
                sub X(count_out.index()), X(count_out.index()), 1_i64
            )?,
        }
        let loop_branch = writer.pos();
        match address_width {
            Width::W32 => jit!(writer; cbnz W(count_out.index()), 0_i64)?,
            Width::X64 => jit!(writer; cbnz X(count_out.index()), 0_i64)?,
        }
        patch_relocation(writer, loop_branch, loop_start, BranchRelocKind::Cbz19)?;
        let done = writer.pos();
        patch_relocation(writer, done_branch, done, BranchRelocKind::Cbz19)?;
        if access.order() == MemoryOrder::Barriered {
            jit!(writer; dmb 0xb_i64)?;
        }
        self.finish(address_out, address_spill)?;
        self.finish(count_out, count_spill)
    }

    pub(super) fn string_copy(
        &mut self,
        next_source: ValueId,
        next_destination: ValueId,
        next_count: ValueId,
        source: ValueId,
        destination: ValueId,
        count: ValueId,
        step: ValueId,
    ) -> Result<(), CompileError> {
        let access = self.memory_access()?;
        let size = ScalarSize::from_access(access.size())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let address_width = width(self.value_type(next_source)?)?;
        if self.value_type(next_destination)? != self.value_type(next_source)? {
            return Err(CompileError::InvalidInstruction(self.inst));
        }

        let initial_scratch = self.scratch.checkpoint();
        let (destination_reg, destination_spill) = self.output_or_scratch(next_destination)?;
        let (source_reg, source_spill) = self.output_or_scratch(next_source)?;
        let (count_reg, count_spill) = self.output_or_scratch(next_count)?;
        self.copy_inputs(&[
            (destination_reg, destination),
            (source_reg, source),
            (count_reg, count),
        ])?;

        if immediate(self.emitter.superblock, count) == Some(1) {
            let loop_scratch = self.scratch.checkpoint();
            let value = self.scratch.take()?;
            if access.order() == MemoryOrder::Barriered {
                jit!(self.writer(); dmb 0x9_i64)?;
            }

            let source_address = HostAddress::Base(source_reg);
            let relaxed = size.load(value, source_address);
            let load = match access.order() {
                MemoryOrder::Relaxed | MemoryOrder::Barriered => self.emit_word(relaxed)?,
                MemoryOrder::AcqRel => self.acquire_load(access, size, source_address, value)?,
            };
            self.record_memory(load, MemoryAccessKind::Load, access)?;

            let destination_address = HostAddress::Base(destination_reg);
            let relaxed = size.store(value.into(), destination_address);
            let store = match access.order() {
                MemoryOrder::Relaxed | MemoryOrder::Barriered => self.emit_word(relaxed)?,
                MemoryOrder::AcqRel => {
                    self.release_store(access, size, destination_address, value.into())?
                }
            };
            self.record_memory(store, MemoryAccessKind::Store, access)?;

            self.scratch.restore(loop_scratch);
            let step_reg = self.element_step(step, access.size())?;
            self.advance_address(source_reg, address_width, step_reg)?;
            self.advance_address(destination_reg, address_width, step_reg)?;
            match address_width {
                Width::W32 => {
                    jit!(self.writer(); sub W(count_reg.index()), W(count_reg.index()), 1_i64)?
                }
                Width::X64 => {
                    jit!(self.writer(); sub X(count_reg.index()), X(count_reg.index()), 1_i64)?
                }
            }
            if access.order() == MemoryOrder::Barriered {
                jit!(self.writer(); dmb 0xb_i64)?;
            }
            self.scratch.restore(initial_scratch);
            self.finish(source_reg, source_spill)?;
            self.finish(destination_reg, destination_spill)?;
            return self.finish(count_reg, count_spill);
        }

        if access.order() == MemoryOrder::Barriered {
            jit!(self.writer(); dmb 0x9_i64)?;
        }
        let done_branch = self.emitter.writer.pos();
        match address_width {
            Width::W32 => jit!(self.writer(); cbz W(count_reg.index()), 0_i64)?,
            Width::X64 => jit!(self.writer(); cbz X(count_reg.index()), 0_i64)?,
        }

        let direction =
            immediate(self.emitter.superblock, step).map(|step| (step as u32 as i32) < 0);
        let backward_branch = if direction.is_none() {
            let checkpoint = self.scratch.checkpoint();
            let step = self.input(step, Width::W32)?;
            let branch = self.emitter.writer.pos();
            self.writer()
                .emit_word(enc::tbnz(0, 31, u32::from(step.index()), 0))?;
            self.scratch.restore(checkpoint);
            Some(branch)
        } else {
            None
        };
        let value = self.scratch.take()?;
        let copy_loop = StringCopyLoop {
            source: source_reg,
            destination: destination_reg,
            count: count_reg,
            value,
            size,
            access,
            address_width,
        };

        let skip_backward = match direction {
            Some(backward) => {
                self.emit_copy_loop(copy_loop, backward)?;
                None
            }
            None => {
                self.emit_copy_loop(copy_loop, false)?;
                let skip = self.emitter.writer.pos();
                jit!(self.writer(); b 0_i64)?;
                let backward = self.emitter.writer.pos();
                patch_relocation(
                    self.writer(),
                    backward_branch.unwrap_or_else(|| unreachable!()),
                    backward,
                    BranchRelocKind::Tbz14,
                )?;
                self.emit_copy_loop(copy_loop, true)?;
                Some(skip)
            }
        };
        let done = self.emitter.writer.pos();
        if let Some(skip) = skip_backward {
            patch_relocation(self.writer(), skip, done, BranchRelocKind::B26)?;
        }
        patch_relocation(self.writer(), done_branch, done, BranchRelocKind::Cbz19)?;
        if access.order() == MemoryOrder::Barriered {
            jit!(self.writer(); dmb 0xb_i64)?;
        }
        self.scratch.restore(initial_scratch);
        self.finish(source_reg, source_spill)?;
        self.finish(destination_reg, destination_spill)?;
        self.finish(count_reg, count_spill)
    }

    pub(super) fn string_scan(
        &mut self,
        next_address: ValueId,
        next_count: ValueId,
        address: ValueId,
        value: ValueId,
        count: ValueId,
        step: ValueId,
    ) -> Result<(), CompileError> {
        let control = StringScanAccess::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let access = self
            .emitter
            .superblock
            .memory_access(control.memory())
            .copied()
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let size = ScalarSize::from_access(access.size())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let address_width = width(self.value_type(next_address)?)?;
        if self.value_type(next_count)? != self.value_type(next_address)? {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let value_width = width(self.value_type(value)?)?;

        let (address_out, address_spill) = self.output_or_scratch(next_address)?;
        let (count_out, count_spill) = self.output_or_scratch(next_count)?;
        self.copy_inputs(&[(address_out, address), (count_out, count)])?;

        if access.order() == MemoryOrder::Barriered {
            jit!(self.writer(); dmb 0x9_i64)?;
        }
        let initial_done = self.writer().pos();
        match address_width {
            Width::W32 => jit!(self.writer(); cbz W(count_out.index()), 0_i64)?,
            Width::X64 => jit!(self.writer(); cbz X(count_out.index()), 0_i64)?,
        }
        let step = self.element_step(step, access.size())?;
        let value = self.input(value, value_width)?;
        let value = if [
            self.emitter.config.flags().pf(),
            self.emitter.config.flags().af(),
        ]
        .contains(&value)
        {
            let preserved = self.scratch.take()?;
            emit_move(&mut self.emitter.writer, value_width, preserved, value)?;
            preserved
        } else {
            value
        };
        let loaded = self.scratch.take()?;
        let flag_snapshot =
            if self.emitter.config.string_fault_semantics == StringFaultSemantics::Architectural {
                let saved = self.vector_scratch.take()?;
                Some(self.save_native_flags(saved, loaded)?)
            } else {
                None
            };
        let loop_start = self.writer().pos();
        let address = HostAddress::Base(address_out);
        let relaxed = size.load(loaded, address);
        let fault = match access.order() {
            MemoryOrder::Relaxed | MemoryOrder::Barriered => self.emit_word(relaxed)?,
            MemoryOrder::AcqRel => self.acquire_load(access, size, address, loaded)?,
        };
        let progress = [
            (StateSlot::Gpr(7), address_out, address_width),
            (StateSlot::Gpr(1), count_out, address_width),
        ];
        let progress = match control.repeat() {
            StringRepeat::None => &progress[..1],
            StringRepeat::WhileEqual | StringRepeat::WhileNotEqual => &progress[..],
        };
        self.record_string_memory(
            fault,
            MemoryAccessKind::Load,
            access,
            true,
            flag_snapshot,
            progress,
        )?;

        self.compare_string_element(size, value, loaded)?;
        self.advance_address(address_out, address_width, step)?;
        match address_width {
            Width::W32 => jit!(self.writer();
                sub W(count_out.index()), W(count_out.index()), 1_i64
            )?,
            Width::X64 => jit!(self.writer();
                sub X(count_out.index()), X(count_out.index()), 1_i64
            )?,
        }

        let exhausted = if control.repeat() == StringRepeat::None {
            None
        } else {
            let branch = self.writer().pos();
            match address_width {
                Width::W32 => jit!(self.writer(); cbz W(count_out.index()), 0_i64)?,
                Width::X64 => jit!(self.writer(); cbz X(count_out.index()), 0_i64)?,
            }
            Some(branch)
        };
        let repeat = match control.repeat() {
            StringRepeat::None => None,
            StringRepeat::WhileEqual => {
                let branch = self.writer().pos();
                jit!(self.writer(); b.eq 0_i64)?;
                Some(branch)
            }
            StringRepeat::WhileNotEqual => {
                let branch = self.writer().pos();
                jit!(self.writer(); b.ne 0_i64)?;
                Some(branch)
            }
        };

        let done = self.writer().pos();
        patch_relocation(
            &mut self.emitter.writer,
            initial_done,
            done,
            BranchRelocKind::Cbz19,
        )?;
        if let Some(branch) = exhausted {
            patch_relocation(
                &mut self.emitter.writer,
                branch,
                done,
                BranchRelocKind::Cbz19,
            )?;
        }
        if let Some(branch) = repeat {
            patch_relocation(
                &mut self.emitter.writer,
                branch,
                loop_start,
                BranchRelocKind::BCond19,
            )?;
        }
        if access.order() == MemoryOrder::Barriered {
            jit!(self.writer(); dmb 0xb_i64)?;
        }
        self.finish(address_out, address_spill)?;
        self.finish(count_out, count_spill)
    }

    pub(super) fn string_compare(
        &mut self,
        next_source: ValueId,
        next_destination: ValueId,
        next_count: ValueId,
        source: ValueId,
        destination: ValueId,
        count: ValueId,
        step: ValueId,
    ) -> Result<(), CompileError> {
        let control = StringCompareAccess::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let access = self
            .emitter
            .superblock
            .memory_access(control.memory())
            .copied()
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let size = ScalarSize::from_access(access.size())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let address_width = width(self.value_type(next_source)?)?;
        if self.value_type(next_destination)? != self.value_type(next_source)?
            || self.value_type(next_count)? != self.value_type(next_source)?
        {
            return Err(CompileError::InvalidInstruction(self.inst));
        }

        let (source_out, source_spill) = self.output_or_scratch(next_source)?;
        let (destination_out, destination_spill) = self.output_or_scratch(next_destination)?;
        let (count_out, count_spill) = self.output_or_scratch(next_count)?;
        self.copy_inputs(&[
            (source_out, source),
            (destination_out, destination),
            (count_out, count),
        ])?;

        if access.order() == MemoryOrder::Barriered {
            jit!(self.writer(); dmb 0x9_i64)?;
        }
        let initial_done = self.writer().pos();
        match address_width {
            Width::W32 => jit!(self.writer(); cbz W(count_out.index()), 0_i64)?,
            Width::X64 => jit!(self.writer(); cbz X(count_out.index()), 0_i64)?,
        }
        let step = self.element_step(step, access.size())?;
        let source_value = self.scratch.take()?;
        let destination_value = self.emitter.config.flags().pf();
        let flag_snapshot =
            if self.emitter.config.string_fault_semantics == StringFaultSemantics::Architectural {
                let saved = self.vector_scratch.take()?;
                Some(self.save_native_flags(saved, source_value)?)
            } else {
                None
            };
        let loop_start = self.writer().pos();
        for (address, value) in [
            (source_out, source_value),
            (destination_out, destination_value),
        ] {
            let address = HostAddress::Base(address);
            let relaxed = size.load(value, address);
            let fault = match access.order() {
                MemoryOrder::Relaxed | MemoryOrder::Barriered => self.emit_word(relaxed)?,
                MemoryOrder::AcqRel => self.acquire_load(access, size, address, value)?,
            };
            let progress = [
                (StateSlot::Gpr(6), source_out, address_width),
                (StateSlot::Gpr(7), destination_out, address_width),
                (StateSlot::Gpr(1), count_out, address_width),
            ];
            let progress = match control.repeat() {
                StringRepeat::None => &progress[..2],
                StringRepeat::WhileEqual | StringRepeat::WhileNotEqual => &progress[..],
            };
            self.record_string_memory(
                fault,
                MemoryAccessKind::Load,
                access,
                true,
                flag_snapshot,
                progress,
            )?;
        }
        self.advance_address(source_out, address_width, step)?;
        self.advance_address(destination_out, address_width, step)?;
        match address_width {
            Width::W32 => jit!(self.writer();
                sub W(count_out.index()), W(count_out.index()), 1_i64
            )?,
            Width::X64 => jit!(self.writer();
                sub X(count_out.index()), X(count_out.index()), 1_i64
            )?,
        }
        self.compare_string_element(size, source_value, destination_value)?;

        let exhausted = if control.repeat() == StringRepeat::None {
            None
        } else {
            let branch = self.writer().pos();
            match address_width {
                Width::W32 => jit!(self.writer(); cbz W(count_out.index()), 0_i64)?,
                Width::X64 => jit!(self.writer(); cbz X(count_out.index()), 0_i64)?,
            }
            Some(branch)
        };
        let repeat = match control.repeat() {
            StringRepeat::None => None,
            StringRepeat::WhileEqual => {
                let branch = self.writer().pos();
                jit!(self.writer(); b.eq 0_i64)?;
                Some(branch)
            }
            StringRepeat::WhileNotEqual => {
                let branch = self.writer().pos();
                jit!(self.writer(); b.ne 0_i64)?;
                Some(branch)
            }
        };

        let done = self.writer().pos();
        patch_relocation(self.writer(), initial_done, done, BranchRelocKind::Cbz19)?;
        if let Some(branch) = exhausted {
            patch_relocation(self.writer(), branch, done, BranchRelocKind::Cbz19)?;
        }
        if let Some(branch) = repeat {
            patch_relocation(self.writer(), branch, loop_start, BranchRelocKind::BCond19)?;
        }
        if access.order() == MemoryOrder::Barriered {
            jit!(self.writer(); dmb 0xb_i64)?;
        }
        self.finish(source_out, source_spill)?;
        self.finish(destination_out, destination_spill)?;
        self.finish(count_out, count_spill)
    }

    fn compare_string_element(
        &mut self,
        size: ScalarSize,
        lhs: Gpr,
        rhs: Gpr,
    ) -> Result<(), CompileError> {
        let pf = self.emitter.config.flags().pf();
        let af = self.emitter.config.flags().af();
        let formula = self.scratch.take()?;
        match size {
            ScalarSize::Byte | ScalarSize::Word => {
                let shift = if matches!(size, ScalarSize::Byte) {
                    24_i64
                } else {
                    16_i64
                };
                jit!(self.writer();
                    lsl W(formula.index()), W(lhs.index()), #shift;
                    subs WZR, W(formula.index()), W(rhs.index()), lsl #shift;
                    eor W(formula.index()), W(lhs.index()), W(rhs.index());
                    sub W(pf.index()), W(lhs.index()), W(rhs.index())
                )?;
            }
            ScalarSize::Dword => jit!(self.writer();
                eor W(formula.index()), W(lhs.index()), W(rhs.index());
                subs W(pf.index()), W(lhs.index()), W(rhs.index())
            )?,
            ScalarSize::Qword => jit!(self.writer();
                eor W(formula.index()), W(lhs.index()), W(rhs.index());
                subs X(pf.index()), X(lhs.index()), X(rhs.index())
            )?,
        }
        emit_move(self.writer(), Width::W32, af, formula)?;
        Ok(())
    }

    fn save_native_flags(
        &mut self,
        dst: VectorRegister,
        scratch: Gpr,
    ) -> Result<CompiledFlagSnapshot, CompileError> {
        let pf = self.emitter.config.flags().pf();
        let af = self.emitter.config.flags().af();
        jit!(self.writer();
            fmov S(dst.index()), W(pf.index());
            ins V(dst.index()).s[1], W(af.index());
            mrs X(scratch.index()), S3_3_C4_C2_0;
            ins V(dst.index()).s[2], W(scratch.index())
        )?;
        CompiledFlagSnapshot::new(dst.index()).ok_or(CompileError::InvalidInstruction(self.inst))
    }

    fn emit_copy_loop(&mut self, copy: StringCopyLoop, backward: bool) -> Result<(), CompileError> {
        if !backward
            && copy.size == ScalarSize::Byte
            && copy.access.order() == MemoryOrder::Relaxed
            && copy.address_width == Width::X64
            && !self.scratch.checkpoint().is_empty()
            && self.vector_scratch.checkpoint().bits().count_ones() >= 2
        {
            return self.emit_forward_byte_copy(copy);
        }

        let loop_start = self.emitter.writer.pos();
        self.emit_copy_element(copy, backward)?;
        let loop_branch = self.emitter.writer.pos();
        match copy.address_width {
            Width::W32 => jit!(self.writer(); cbnz W(copy.count.index()), 0_i64)?,
            Width::X64 => jit!(self.writer(); cbnz X(copy.count.index()), 0_i64)?,
        }
        patch_relocation(
            self.writer(),
            loop_branch,
            loop_start,
            BranchRelocKind::Cbz19,
        )?;
        Ok(())
    }

    fn emit_forward_byte_copy(&mut self, copy: StringCopyLoop) -> Result<(), CompileError> {
        const PAIR_BYTES: i64 = 32;

        let vector_checkpoint = self.vector_scratch.checkpoint();
        let low = self.vector_scratch.take()?;
        let high = self.vector_scratch.take()?;
        let page_count = self.scratch.take()?;

        jit!(self.writer(); sub X(copy.value.index()), X(copy.destination.index()), X(copy.source.index()))?;
        let positive_distance = self.writer().pos();
        self.writer()
            .emit_word(enc::tbz(1, 31, u32::from(copy.value.index()), 0))?;
        jit!(self.writer(); neg X(copy.value.index()), X(copy.value.index()))?;
        let distance_ready = self.writer().pos();
        patch_relocation(
            self.writer(),
            positive_distance,
            distance_ready,
            BranchRelocKind::Tbz14,
        )?;
        jit!(self.writer(); lsr X(copy.value.index()), X(copy.value.index()), 5_i64)?;
        let overlap = self.writer().pos();
        jit!(self.writer(); cbz X(copy.value.index()), 0_i64)?;

        let fast = self.writer().pos();
        jit!(self.writer(); lsr X(copy.value.index()), X(copy.count.index()), 6_i64)?;
        let short = self.writer().pos();
        jit!(self.writer(); cbz X(copy.value.index()), 0_i64)?;

        let page_size = self.emitter.config.host_page_size;
        let page_mask = page_size - 1;
        jit!(self.writer();
            and X(copy.value.index()), X(copy.source.index()), #page_mask;
            and X(page_count.index()), X(copy.destination.index()), #page_mask;
            cmp X(copy.value.index()), X(page_count.index());
            csel X(copy.value.index()), X(copy.value.index()), X(page_count.index()), hi
        )?;
        emit_constant(self.writer(), Width::X64, page_count, page_size as i64)?;
        jit!(self.writer();
            sub X(page_count.index()), X(page_count.index()), X(copy.value.index());
            lsr X(page_count.index()), X(page_count.index()), 6_i64;
            lsr X(copy.value.index()), X(copy.count.index()), 6_i64;
            cmp X(page_count.index()), X(copy.value.index());
            csel X(page_count.index()), X(page_count.index()), X(copy.value.index()), lo
        )?;
        let page_tail = self.writer().pos();
        jit!(self.writer(); cbz X(page_count.index()), 0_i64)?;

        let page_loop = self.writer().pos();
        self.emit_vector_copy_pair(copy, low, high)?;
        self.emit_vector_copy_pair(copy, low, high)?;
        jit!(self.writer(); sub X(page_count.index()), X(page_count.index()), 1_i64)?;
        let repeat_page = self.writer().pos();
        jit!(self.writer(); cbnz X(page_count.index()), 0_i64)?;
        patch_relocation(
            self.writer(),
            repeat_page,
            page_loop,
            BranchRelocKind::Cbz19,
        )?;
        let repeat64 = self.writer().pos();
        jit!(self.writer(); cbnz X(copy.count.index()), 0_i64)?;
        let done64 = self.writer().pos();
        jit!(self.writer(); b 0_i64)?;
        patch_relocation(self.writer(), repeat64, fast, BranchRelocKind::Cbz19)?;

        let pair = self.writer().pos();
        patch_relocation(self.writer(), short, pair, BranchRelocKind::Cbz19)?;
        patch_relocation(self.writer(), page_tail, pair, BranchRelocKind::Cbz19)?;
        jit!(self.writer(); lsr X(copy.value.index()), X(copy.count.index()), 5_i64)?;
        let tail = self.writer().pos();
        jit!(self.writer(); cbz X(copy.value.index()), 0_i64)?;

        let page32 = self.emit_copy_page_checks(copy, PAIR_BYTES)?;
        self.emit_vector_copy_pair(copy, low, high)?;
        let repeat32 = self.writer().pos();
        jit!(self.writer(); cbnz X(copy.count.index()), 0_i64)?;
        let done32 = self.writer().pos();
        jit!(self.writer(); b 0_i64)?;
        patch_relocation(self.writer(), repeat32, fast, BranchRelocKind::Cbz19)?;

        let scalar_once = self.writer().pos();
        for branch in [tail, page32[0], page32[1]] {
            patch_relocation(
                self.writer(),
                branch,
                scalar_once,
                if branch == tail {
                    BranchRelocKind::Cbz19
                } else {
                    BranchRelocKind::Tbz14
                },
            )?;
        }
        self.emit_copy_element(copy, false)?;
        let retry_fast = self.writer().pos();
        jit!(self.writer(); cbnz X(copy.count.index()), 0_i64)?;
        let scalar_done = self.writer().pos();
        jit!(self.writer(); b 0_i64)?;
        patch_relocation(self.writer(), retry_fast, fast, BranchRelocKind::Cbz19)?;

        let scalar_loop = self.writer().pos();
        patch_relocation(self.writer(), overlap, scalar_loop, BranchRelocKind::Cbz19)?;
        self.emit_copy_element(copy, false)?;
        let repeat_scalar = self.writer().pos();
        jit!(self.writer(); cbnz X(copy.count.index()), 0_i64)?;
        patch_relocation(
            self.writer(),
            repeat_scalar,
            scalar_loop,
            BranchRelocKind::Cbz19,
        )?;
        let done = self.writer().pos();
        patch_relocation(self.writer(), done64, done, BranchRelocKind::B26)?;
        patch_relocation(self.writer(), done32, done, BranchRelocKind::B26)?;
        patch_relocation(self.writer(), scalar_done, done, BranchRelocKind::B26)?;
        self.vector_scratch.restore(vector_checkpoint);
        Ok(())
    }

    fn emit_copy_page_checks(
        &mut self,
        copy: StringCopyLoop,
        bytes: i64,
    ) -> Result<[usize; 2], CompileError> {
        let end = bytes - 1;
        let page_bit = self.emitter.config.host_page_size.trailing_zeros();
        let mut branches = [0; 2];
        for (branch, address) in branches.iter_mut().zip([copy.source, copy.destination]) {
            jit!(self.writer();
                add X(copy.value.index()), X(address.index()), #end;
                eor X(copy.value.index()), X(copy.value.index()), X(address.index())
            )?;
            *branch = self.writer().pos();
            self.writer()
                .emit_word(enc::tbnz(0, page_bit, u32::from(copy.value.index()), 0))?;
        }
        Ok(branches)
    }

    fn emit_vector_copy_pair(
        &mut self,
        copy: StringCopyLoop,
        low: VectorRegister,
        high: VectorRegister,
    ) -> Result<(), CompileError> {
        const BYTES: i64 = 32;

        let progress = [
            (StateSlot::Gpr(6), copy.source, copy.address_width),
            (StateSlot::Gpr(7), copy.destination, copy.address_width),
            (StateSlot::Gpr(1), copy.count, copy.address_width),
        ];
        let load = self.position()?;
        jit!(self.writer();
            ldp Q(low.index()), Q(high.index()), [X(copy.source.index())]
        )?;
        self.record_string_memory(
            load,
            MemoryAccessKind::Load,
            copy.access,
            false,
            None,
            &progress,
        )?;
        let store = self.position()?;
        jit!(self.writer();
            stp Q(low.index()), Q(high.index()), [X(copy.destination.index())], BYTES
        )?;
        self.record_string_memory(
            store,
            MemoryAccessKind::Store,
            copy.access,
            false,
            None,
            &progress,
        )?;
        jit!(self.writer();
            add X(copy.source.index()), X(copy.source.index()), BYTES;
            sub X(copy.count.index()), X(copy.count.index()), BYTES
        )?;
        Ok(())
    }

    fn emit_copy_element(
        &mut self,
        copy: StringCopyLoop,
        backward: bool,
    ) -> Result<(), CompileError> {
        let StringCopyLoop {
            source,
            destination,
            count,
            value,
            size,
            access,
            address_width,
        } = copy;
        let distance = i64::from(access.size().bytes());

        let source_address = HostAddress::Base(source);
        let load = match access.order() {
            MemoryOrder::Relaxed | MemoryOrder::Barriered => {
                self.emit_word(size.load(value, source_address))?
            }
            MemoryOrder::AcqRel => self.acquire_load(access, size, source_address, value)?,
        };
        let progress = [
            (StateSlot::Gpr(6), source, address_width),
            (StateSlot::Gpr(7), destination, address_width),
            (StateSlot::Gpr(1), count, address_width),
        ];
        self.record_string_memory(load, MemoryAccessKind::Load, access, false, None, &progress)?;

        let destination_address = HostAddress::Base(destination);
        let store = match access.order() {
            MemoryOrder::Relaxed | MemoryOrder::Barriered => {
                self.emit_word(size.store(value.into(), destination_address))?
            }
            MemoryOrder::AcqRel => {
                self.release_store(access, size, destination_address, value.into())?
            }
        };
        self.record_string_memory(
            store,
            MemoryAccessKind::Store,
            access,
            false,
            None,
            &progress,
        )?;

        let writer = self.writer();
        match (address_width, backward) {
            (Width::W32, false) => jit!(writer;
                add W(source.index()), W(source.index()), #distance;
                add W(destination.index()), W(destination.index()), #distance
            )?,
            (Width::W32, true) => jit!(writer;
                sub W(source.index()), W(source.index()), #distance;
                sub W(destination.index()), W(destination.index()), #distance
            )?,
            (Width::X64, false) => jit!(writer;
                add X(source.index()), X(source.index()), #distance;
                add X(destination.index()), X(destination.index()), #distance
            )?,
            (Width::X64, true) => jit!(writer;
                sub X(source.index()), X(source.index()), #distance;
                sub X(destination.index()), X(destination.index()), #distance
            )?,
        }
        match address_width {
            Width::W32 => jit!(writer; sub W(count.index()), W(count.index()), 1_i64)?,
            Width::X64 => jit!(writer; sub X(count.index()), X(count.index()), 1_i64)?,
        }
        Ok(())
    }

    fn element_step(&mut self, step: ValueId, size: AccessSize) -> Result<Gpr, CompileError> {
        let shift = match size {
            AccessSize::Byte => 0,
            AccessSize::Word => 8,
            AccessSize::Dword => 16,
            AccessSize::Qword => 24,
            AccessSize::Vec128 | AccessSize::Vec256 => unreachable!(),
        };
        let step = self.gpr_input(step, Width::W32)?;
        let register = step.register();
        if shift == 0 {
            return Ok(register);
        }
        let shifted = if step.is_temporary() {
            register
        } else {
            self.scratch.take()?
        };
        jit!(self.writer(); asr W(shifted.index()), W(register.index()), #shift)?;
        Ok(shifted)
    }

    fn advance_address(
        &mut self,
        address: Gpr,
        width: Width,
        step: Gpr,
    ) -> Result<(), CompileError> {
        match width {
            Width::W32 => jit!(self.writer();
                add W(address.index()), W(address.index()), W(step.index()), sxtb
            )?,
            Width::X64 => jit!(self.writer();
                add X(address.index()), X(address.index()), W(step.index()), sxtb
            )?,
        }
        Ok(())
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

    fn record_memory(
        &mut self,
        word_offset: u32,
        kind: MemoryAccessKind,
        access: MemoryAccess,
    ) -> Result<(), CompileError> {
        self.record_memory_with_snapshot(word_offset, kind, access, None)
    }

    fn record_memory_with_snapshot(
        &mut self,
        word_offset: u32,
        kind: MemoryAccessKind,
        access: MemoryAccess,
        flag_snapshot: Option<CompiledFlagSnapshot>,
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
        self.emitter.faults.push(CompiledFault {
            word_offset,
            guest_ip,
            kind: CompiledFaultKind::Memory(CompiledMemoryFault::new(kind, access, flag_snapshot)),
        });
        if let Some(origin) = self.recovery_origin {
            let point = self
                .emitter
                .statepoints
                .iter()
                .copied()
                .find(|point| point.word_offset() == origin)
                .ok_or(CompileError::InvalidInstruction(self.inst))?;
            let inherited = self
                .emitter
                .recovery_values
                .iter()
                .copied()
                .filter(|value| value.word_offset() == origin)
                .collect::<alloc::vec::Vec<_>>();
            self.emitter.statepoints.push(point.at(word_offset));
            self.emitter.recovery_values.extend(
                inherited.into_iter().map(|value| {
                    CompiledRecoveryValue::new(word_offset, value.slot(), value.value())
                }),
            );
        }
        Ok(())
    }

    fn memory_access(&self) -> Result<MemoryAccess, CompileError> {
        instruction_access(self.emitter, self.inst)
    }
}

pub(super) fn first_next_is_live_after_pair(
    emitter: &super::Emitter<'_, '_>,
    first_next: ValueId,
    second_inst: InstId,
) -> bool {
    emitter.superblock.instruction_slice().iter().enumerate().any(|(index, instruction)| {
        let inst = InstId::from_index(index).unwrap_or(second_inst);
        if inst == second_inst {
            return false;
        }
        if instruction.opcode() == aarch64_ir::Opcode::WriteState {
            let slot = StateSlot::decode(instruction.aux());
            let value = emitter
                .superblock
                .operands(inst)
                .and_then(|operands| operands.first().copied());
            if value == Some(first_next) && slot == Some(StateSlot::Gpr(4)) {
                return false;
            }
        }
        emitter
            .superblock
            .operands(inst)
            .is_some_and(|operands| operands.contains(&first_next))
    })
}

pub(super) fn instruction_access(
    emitter: &super::Emitter<'_, '_>,
    inst: InstId,
) -> Result<MemoryAccess, CompileError> {
    let instruction = emitter
        .superblock
        .instruction(inst)
        .ok_or(CompileError::InvalidInstruction(inst))?;
    let raw = u32::try_from(instruction.aux())
        .ok()
        .and_then(NonZeroU32::new)
        .ok_or(CompileError::InvalidInstruction(inst))?;
    emitter
        .superblock
        .memory_access(MemoryId::from_raw(raw))
        .copied()
        .ok_or(CompileError::InvalidInstruction(inst))
}

fn needs_alignment_patch(access: MemoryAccess) -> bool {
    let bytes = access.size().bytes();
    if bytes == 1 {
        return false;
    }
    match access.alignment() {
        Alignment::Unknown => true,
        Alignment::Known(log2) => (1_u16 << log2) < bytes,
    }
}

fn masked_element_size(access: MemoryAccess) -> Option<ScalarSize> {
    if access.cache() != CachePolicy::Temporal {
        return None;
    }
    match access.size() {
        AccessSize::Byte => Some(ScalarSize::Byte),
        AccessSize::Word => Some(ScalarSize::Word),
        AccessSize::Dword => Some(ScalarSize::Dword),
        AccessSize::Qword => Some(ScalarSize::Qword),
        _ => None,
    }
}

fn access_element(size: AccessSize) -> ElementSize {
    match size {
        AccessSize::Dword => ElementSize::I32,
        AccessSize::Qword => ElementSize::I64,
        AccessSize::Byte | AccessSize::Word | AccessSize::Vec128 | AccessSize::Vec256 => {
            unreachable!("gather accepts only dword and qword elements")
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum ScalarSize {
    Byte,
    Word,
    Dword,
    Qword,
}

#[derive(Copy, Clone)]
enum StoreOperand {
    Register(Gpr),
    Zero,
}

impl StoreOperand {
    const fn index(self) -> u8 {
        match self {
            Self::Register(register) => register.index(),
            Self::Zero => 31,
        }
    }

    const fn register(self) -> Option<Gpr> {
        match self {
            Self::Register(register) => Some(register),
            Self::Zero => None,
        }
    }
}

impl From<Gpr> for StoreOperand {
    fn from(register: Gpr) -> Self {
        Self::Register(register)
    }
}

#[derive(Copy, Clone)]
struct StringCopyLoop {
    source: Gpr,
    destination: Gpr,
    count: Gpr,
    value: Gpr,
    size: ScalarSize,
    access: MemoryAccess,
    address_width: Width,
}

#[derive(Copy, Clone)]
enum HostAddress {
    Base(Gpr),
    Scaled { base: Gpr, offset: u16 },
    Unscaled { base: Gpr, offset: i16 },
    Register { base: Gpr, index: Gpr, scaled: bool },
}

impl HostAddress {
    fn resolve(
        ctx: &mut LowerCtx<'_, '_, '_>,
        address: MemoryAddress,
    ) -> Result<Self, CompileError> {
        let base = ctx.input(address.base(), Width::X64)?;
        Ok(match address.mode() {
            AddressMode::Base => Self::Base(base),
            AddressMode::Scaled(offset) => Self::Scaled { base, offset },
            AddressMode::Unscaled(offset) => Self::Unscaled { base, offset },
            AddressMode::Register { index, scaled } => Self::Register {
                base,
                index: ctx.input(index, Width::X64)?,
                scaled,
            },
        })
    }

    fn rcpc2(self, size: ScalarSize) -> Option<(Gpr, i16)> {
        match self {
            Self::Base(base) => Some((base, 0)),
            Self::Scaled { base, offset } => {
                let offset = i32::from(offset) << size.shift();
                i16::try_from(offset)
                    .ok()
                    .filter(|offset| (-256..=255).contains(offset))
                    .map(|offset| (base, offset))
            }
            Self::Unscaled { base, offset } if (-256..=255).contains(&offset) => {
                Some((base, offset))
            }
            Self::Unscaled { .. } | Self::Register { .. } => None,
        }
    }

    fn walking_base(
        self,
        ctx: &mut LowerCtx<'_, '_, '_>,
        size: ScalarSize,
    ) -> Result<Gpr, CompileError> {
        let address = ctx.scratch.take()?;
        let writer = &mut ctx.emitter.writer;
        match self {
            Self::Base(base) => jit!(writer; mov X(address.index()), X(base.index()))?,
            Self::Scaled { base, offset } => {
                let offset = i64::from(offset) << size.shift();
                emit_address(writer, address, base, offset)?;
            }
            Self::Unscaled { base, offset } => {
                emit_address(writer, address, base, i64::from(offset))?;
            }
            Self::Register {
                base,
                index,
                scaled,
            } => {
                let shift = if scaled { size.shift() } else { 0 };
                jit!(writer;
                    add X(address.index()), X(base.index()), X(index.index()), lsl #shift
                )?;
            }
        }
        Ok(address)
    }

    fn pair_base(self, ctx: &mut LowerCtx<'_, '_, '_>) -> Result<Gpr, CompileError> {
        if let Self::Base(base) = self {
            return Ok(base);
        }
        let address = ctx.scratch.take()?;
        let writer = &mut ctx.emitter.writer;
        match self {
            Self::Base(_) => unreachable!(),
            Self::Scaled { base, offset } => {
                emit_address(writer, address, base, i64::from(offset) << 5)?;
            }
            Self::Unscaled { base, offset } => {
                emit_address(writer, address, base, i64::from(offset))?;
            }
            Self::Register {
                base,
                index,
                scaled,
            } => {
                let shift = if scaled { 5_u8 } else { 0_u8 };
                jit!(writer;
                    add X(address.index()), X(base.index()), X(index.index()), lsl #shift
                )?;
            }
        }
        Ok(address)
    }

    fn atomic_address(
        self,
        ctx: &mut LowerCtx<'_, '_, '_>,
        size: ScalarSize,
        clobbered: Option<Gpr>,
    ) -> Result<Gpr, CompileError> {
        if let Self::Base(base) = self
            && Some(base) != clobbered
        {
            return Ok(base);
        }

        let address = ctx.scratch.take()?;
        let writer = &mut ctx.emitter.writer;
        match self {
            Self::Base(base) => jit!(writer; mov X(address.index()), X(base.index()))?,
            Self::Scaled { base, offset } => {
                let offset = i64::from(offset) << size.shift();
                emit_address(writer, address, base, offset)?;
            }
            Self::Unscaled { base, offset } => {
                emit_address(writer, address, base, i64::from(offset))?;
            }
            Self::Register {
                base,
                index,
                scaled,
            } => {
                let shift = if scaled { size.shift() } else { 0 };
                jit!(writer;
                    add X(address.index()), X(base.index()), X(index.index()), lsl #shift
                )?;
            }
        }
        Ok(address)
    }

    fn atomic_pair_address(self, ctx: &mut LowerCtx<'_, '_, '_>) -> Result<Gpr, CompileError> {
        if let Self::Base(base) = self {
            return Ok(base);
        }

        let address = ctx.scratch.take()?;
        let writer = &mut ctx.emitter.writer;
        match self {
            Self::Base(_) => unreachable!(),
            Self::Scaled { base, offset } => {
                emit_address(writer, address, base, i64::from(offset) << 4)?;
            }
            Self::Unscaled { base, offset } => {
                emit_address(writer, address, base, i64::from(offset))?;
            }
            Self::Register {
                base,
                index,
                scaled,
            } => {
                let shift = if scaled { 4_u8 } else { 0_u8 };
                jit!(writer;
                    add X(address.index()), X(base.index()), X(index.index()), lsl #shift
                )?;
            }
        }
        Ok(address)
    }

    fn as_register(
        self,
        ctx: &mut LowerCtx<'_, '_, '_>,
        size: ScalarSize,
    ) -> Result<Gpr, CompileError> {
        if let Self::Base(base) = self {
            return Ok(base);
        }

        let address = ctx.scratch.take()?;
        let writer = &mut ctx.emitter.writer;
        match self {
            Self::Base(_) => unreachable!(),
            Self::Scaled { base, offset } => {
                let offset = i64::from(offset) << size.shift();
                emit_address(writer, address, base, offset)?;
            }
            Self::Unscaled { base, offset } => {
                emit_address(writer, address, base, i64::from(offset))?;
            }
            Self::Register {
                base,
                index,
                scaled,
            } => {
                let shift = if scaled { size.shift() } else { 0 };
                jit!(writer;
                    add X(address.index()), X(base.index()), X(index.index()), lsl #shift
                )?;
            }
        }
        Ok(address)
    }

    fn load_vector(self, dst: VectorRegister, size: u32, opc: u32) -> u32 {
        let dst = u32::from(dst.index());
        match self {
            Self::Base(base) => enc::ldr_simd_uoff(size, opc, dst, u32::from(base.index()), 0),
            Self::Scaled { base, offset } => {
                enc::ldr_simd_uoff(size, opc, dst, u32::from(base.index()), u32::from(offset))
            }
            Self::Unscaled { base, offset } => {
                enc::ldur_simd(size, opc, dst, u32::from(base.index()), i32::from(offset))
            }
            Self::Register {
                base,
                index,
                scaled,
            } => enc::ldr_simd_reg(
                size,
                opc,
                dst,
                u32::from(base.index()),
                u32::from(index.index()),
                3,
                u32::from(scaled),
            ),
        }
    }

    fn store_vector(self, value: VectorRegister, size: u32, opc: u32) -> u32 {
        let value = u32::from(value.index());
        match self {
            Self::Base(base) => enc::str_simd_uoff(size, opc, value, u32::from(base.index()), 0),
            Self::Scaled { base, offset } => {
                enc::str_simd_uoff(size, opc, value, u32::from(base.index()), u32::from(offset))
            }
            Self::Unscaled { base, offset } => {
                enc::stur_simd(size, opc, value, u32::from(base.index()), i32::from(offset))
            }
            Self::Register {
                base,
                index,
                scaled,
            } => enc::str_simd_reg(
                size,
                opc,
                value,
                u32::from(base.index()),
                u32::from(index.index()),
                3,
                u32::from(scaled),
            ),
        }
    }
}

fn emit_address(
    writer: &mut CodeWriter<'_>,
    dst: Gpr,
    base: Gpr,
    offset: i64,
) -> Result<(), AssembleError> {
    if (0..=4_095).contains(&offset) {
        jit!(writer; add X(dst.index()), X(base.index()), #offset)
    } else if (-4_095..0).contains(&offset) {
        let offset = -offset;
        jit!(writer; sub X(dst.index()), X(base.index()), #offset)
    } else {
        emit_constant(writer, Width::X64, dst, offset)?;
        jit!(writer; add X(dst.index()), X(base.index()), X(dst.index()))
    }
}

const fn is_atomic_pair(pair: [Gpr; 2]) -> bool {
    pair[0].index() & 1 == 0 && pair[1].index() == pair[0].index() + 1
}

fn reserve_aligned_pairs(
    available: RegisterSet<GprClass>,
    count: usize,
) -> Option<(RegisterSet<GprClass>, [Option<[Gpr; 2]>; 2])> {
    let mut scratch = Scratch::new(available);
    let mut pairs = [None; 2];
    for pair in pairs.iter_mut().take(count) {
        *pair = Some(scratch.take_aligned_pair().ok()?);
    }
    Some((scratch.checkpoint(), pairs))
}

const fn vector_encoding(size: AccessSize) -> Option<(u32, u32)> {
    match size {
        AccessSize::Byte => Some((0, 0)),
        AccessSize::Word => Some((1, 0)),
        AccessSize::Dword => Some((2, 0)),
        AccessSize::Qword => Some((3, 0)),
        AccessSize::Vec128 => Some((0, 2)),
        AccessSize::Vec256 => None,
    }
}

impl ScalarSize {
    const fn from_access(size: AccessSize) -> Option<Self> {
        match size {
            AccessSize::Byte => Some(Self::Byte),
            AccessSize::Word => Some(Self::Word),
            AccessSize::Dword => Some(Self::Dword),
            AccessSize::Qword => Some(Self::Qword),
            AccessSize::Vec128 | AccessSize::Vec256 => None,
        }
    }

    const fn shift(self) -> u8 {
        match self {
            Self::Byte => 0,
            Self::Word => 1,
            Self::Dword => 2,
            Self::Qword => 3,
        }
    }

    const fn bytes(self) -> u8 {
        match self {
            Self::Byte => 1,
            Self::Word => 2,
            Self::Dword => 4,
            Self::Qword => 8,
        }
    }

    const fn operand_mask(self) -> Option<i64> {
        match self {
            Self::Byte => Some(0xff),
            Self::Word => Some(0xffff),
            Self::Dword => Some(0xffff_ffff),
            Self::Qword => None,
        }
    }

    const fn insert_mask(self) -> i64 {
        match self {
            Self::Byte => 0xff,
            Self::Word => 0xffff,
            Self::Dword => 0xffff_ffff,
            Self::Qword => -1,
        }
    }

    const fn vector_lanes(self) -> u8 {
        match self {
            Self::Byte => 16,
            Self::Word => 8,
            Self::Dword => 4,
            Self::Qword => 2,
        }
    }

    fn extract_lane(
        self,
        writer: &mut CodeWriter<'_>,
        dst: Gpr,
        source: VectorRegister,
        lane: u8,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer; umov W(dst.index()), V(source.index()).b[lane]),
            Self::Word => jit!(writer; umov W(dst.index()), V(source.index()).h[lane]),
            Self::Dword => jit!(writer; umov W(dst.index()), V(source.index()).s[lane]),
            Self::Qword => jit!(writer; umov X(dst.index()), V(source.index()).d[lane]),
        }
    }

    fn masked_branch(self, predicate: Gpr) -> u32 {
        match self {
            Self::Byte => enc::tbz(0, 7, u32::from(predicate.index()), 0),
            Self::Word => enc::tbz(0, 15, u32::from(predicate.index()), 0),
            Self::Dword => enc::tbz(0, 31, u32::from(predicate.index()), 0),
            Self::Qword => enc::tbz(1, 31, u32::from(predicate.index()), 0),
        }
    }

    fn load_lane(
        self,
        writer: &mut CodeWriter<'_>,
        dst: VectorRegister,
        address: Gpr,
        lane: u8,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer; ld1 V(dst.index()).b[lane], [X(address.index())]),
            Self::Word => jit!(writer; ld1 V(dst.index()).h[lane], [X(address.index())]),
            Self::Dword => jit!(writer; ld1 V(dst.index()).s[lane], [X(address.index())]),
            Self::Qword => jit!(writer; ld1 V(dst.index()).d[lane], [X(address.index())]),
        }
    }

    fn insert_lane(
        self,
        writer: &mut CodeWriter<'_>,
        dst: VectorRegister,
        value: Gpr,
        lane: u8,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer; ins V(dst.index()).b[lane], W(value.index())),
            Self::Word => jit!(writer; ins V(dst.index()).h[lane], W(value.index())),
            Self::Dword => jit!(writer; ins V(dst.index()).s[lane], W(value.index())),
            Self::Qword => jit!(writer; ins V(dst.index()).d[lane], X(value.index())),
        }
    }

    fn clear_lane(
        self,
        writer: &mut CodeWriter<'_>,
        dst: VectorRegister,
        lane: u8,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer; ins V(dst.index()).b[lane], WZR),
            Self::Word => jit!(writer; ins V(dst.index()).h[lane], WZR),
            Self::Dword => jit!(writer; ins V(dst.index()).s[lane], WZR),
            Self::Qword => jit!(writer; ins V(dst.index()).d[lane], XZR),
        }
    }

    fn store_lane(
        self,
        writer: &mut CodeWriter<'_>,
        source: VectorRegister,
        address: Gpr,
        lane: u8,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer; st1 V(source.index()).b[lane], [X(address.index())]),
            Self::Word => jit!(writer; st1 V(source.index()).h[lane], [X(address.index())]),
            Self::Dword => jit!(writer; st1 V(source.index()).s[lane], [X(address.index())]),
            Self::Qword => jit!(writer; st1 V(source.index()).d[lane], [X(address.index())]),
        }
    }

    fn emit_lse(
        self,
        writer: &mut CodeWriter<'_>,
        operation: AtomicOp,
        source: Gpr,
        old: Gpr,
        base: Gpr,
    ) -> Result<(), AssembleError> {
        macro_rules! emit {
            ($byte:ident, $word:ident, $wide:ident) => {
                match self {
                    Self::Byte => jit!(writer;
                        $byte W(source.index()), W(old.index()), [X(base.index())]
                    ),
                    Self::Word => jit!(writer;
                        $word W(source.index()), W(old.index()), [X(base.index())]
                    ),
                    Self::Dword => jit!(writer;
                        $wide W(source.index()), W(old.index()), [X(base.index())]
                    ),
                    Self::Qword => jit!(writer;
                        $wide X(source.index()), X(old.index()), [X(base.index())]
                    ),
                }
            };
        }
        match operation {
            AtomicOp::Add | AtomicOp::Sub => emit!(ldaddalb, ldaddalh, ldaddal),
            AtomicOp::And => emit!(ldclralb, ldclralh, ldclral),
            AtomicOp::Or => emit!(ldsetalb, ldsetalh, ldsetal),
            AtomicOp::Xor => emit!(ldeoralb, ldeoralh, ldeoral),
        }
    }

    fn exchange(
        self,
        writer: &mut CodeWriter<'_>,
        source: Gpr,
        old: Gpr,
        base: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer;
                swpalb W(source.index()), W(old.index()), [X(base.index())]
            ),
            Self::Word => jit!(writer;
                swpalh W(source.index()), W(old.index()), [X(base.index())]
            ),
            Self::Dword => jit!(writer;
                swpal W(source.index()), W(old.index()), [X(base.index())]
            ),
            Self::Qword => jit!(writer;
                swpal X(source.index()), X(old.index()), [X(base.index())]
            ),
        }
    }

    fn load_exclusive(
        self,
        writer: &mut CodeWriter<'_>,
        old: Gpr,
        base: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer; ldaxrb W(old.index()), X(base.index())),
            Self::Word => jit!(writer; ldaxrh W(old.index()), X(base.index())),
            Self::Dword => jit!(writer; ldaxr W(old.index()), X(base.index())),
            Self::Qword => jit!(writer; ldaxr X(old.index()), X(base.index())),
        }
    }

    fn compare_exchange(
        self,
        writer: &mut CodeWriter<'_>,
        expected: Gpr,
        replacement: Gpr,
        base: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer;
                casalb W(expected.index()), W(replacement.index()), [X(base.index())]
            ),
            Self::Word => jit!(writer;
                casalh W(expected.index()), W(replacement.index()), [X(base.index())]
            ),
            Self::Dword => jit!(writer;
                casal W(expected.index()), W(replacement.index()), [X(base.index())]
            ),
            Self::Qword => jit!(writer;
                casal X(expected.index()), X(replacement.index()), [X(base.index())]
            ),
        }
    }

    fn move_gpr(
        self,
        writer: &mut CodeWriter<'_>,
        dst: Gpr,
        src: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte | Self::Word | Self::Dword => {
                jit!(writer; mov W(dst.index()), W(src.index()))
            }
            Self::Qword => jit!(writer; mov X(dst.index()), X(src.index())),
        }
    }

    fn difference(
        self,
        writer: &mut CodeWriter<'_>,
        result: Gpr,
        lhs: Gpr,
        rhs: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte | Self::Word | Self::Dword => jit!(writer;
                eor W(result.index()), W(lhs.index()), W(rhs.index())
            ),
            Self::Qword => jit!(writer;
                eor X(result.index()), X(lhs.index()), X(rhs.index())
            ),
        }
    }

    fn compare(self, writer: &mut CodeWriter<'_>, lhs: Gpr, rhs: Gpr) -> Result<(), AssembleError> {
        match self {
            Self::Byte | Self::Word | Self::Dword => {
                jit!(writer; cmp W(lhs.index()), W(rhs.index()))
            }
            Self::Qword => jit!(writer; cmp X(lhs.index()), X(rhs.index())),
        }
    }

    fn store_exclusive(
        self,
        writer: &mut CodeWriter<'_>,
        status: Gpr,
        value: Gpr,
        base: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer;
                stlxrb W(value.index()), X(base.index()), W(status.index())
            ),
            Self::Word => jit!(writer;
                stlxrh W(value.index()), X(base.index()), W(status.index())
            ),
            Self::Dword => jit!(writer;
                stlxr W(value.index()), X(base.index()), W(status.index())
            ),
            Self::Qword => jit!(writer;
                stlxr X(value.index()), X(base.index()), W(status.index())
            ),
        }
    }

    fn negate(
        self,
        writer: &mut CodeWriter<'_>,
        result: Gpr,
        input: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte | Self::Word | Self::Dword => {
                jit!(writer; neg W(result.index()), W(input.index()))
            }
            Self::Qword => jit!(writer; neg X(result.index()), X(input.index())),
        }
    }

    fn invert(
        self,
        writer: &mut CodeWriter<'_>,
        result: Gpr,
        input: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte | Self::Word | Self::Dword => {
                jit!(writer; mvn W(result.index()), W(input.index()))
            }
            Self::Qword => jit!(writer; mvn X(result.index()), X(input.index())),
        }
    }

    fn combine(
        self,
        writer: &mut CodeWriter<'_>,
        operation: AtomicOp,
        result: Gpr,
        lhs: Gpr,
        rhs: Gpr,
    ) -> Result<(), AssembleError> {
        macro_rules! emit {
            ($register:ident) => {
                match operation {
                    AtomicOp::Add => jit!(writer;
                        add $register(result.index()), $register(lhs.index()), $register(rhs.index())
                    ),
                    AtomicOp::Sub => jit!(writer;
                        sub $register(result.index()), $register(lhs.index()), $register(rhs.index())
                    ),
                    AtomicOp::And => jit!(writer;
                        and $register(result.index()), $register(lhs.index()), $register(rhs.index())
                    ),
                    AtomicOp::Or => jit!(writer;
                        orr $register(result.index()), $register(lhs.index()), $register(rhs.index())
                    ),
                    AtomicOp::Xor => jit!(writer;
                        eor $register(result.index()), $register(lhs.index()), $register(rhs.index())
                    ),
                }
            };
        }
        match self {
            Self::Byte | Self::Word | Self::Dword => emit!(W),
            Self::Qword => emit!(X),
        }
    }

    fn acquire(
        self,
        writer: &mut CodeWriter<'_>,
        dst: Gpr,
        base: Gpr,
        rcpc: bool,
    ) -> Result<(), AssembleError> {
        match (rcpc, self) {
            (true, Self::Byte) => jit!(writer; ldaprb W(dst.index()), [X(base.index())]),
            (true, Self::Word) => jit!(writer; ldaprh W(dst.index()), [X(base.index())]),
            (true, Self::Dword) => jit!(writer; ldapr W(dst.index()), [X(base.index())]),
            (true, Self::Qword) => jit!(writer; ldapr X(dst.index()), [X(base.index())]),
            (false, Self::Byte) => jit!(writer; ldarb W(dst.index()), [X(base.index())]),
            (false, Self::Word) => jit!(writer; ldarh W(dst.index()), [X(base.index())]),
            (false, Self::Dword) => jit!(writer; ldar W(dst.index()), [X(base.index())]),
            (false, Self::Qword) => jit!(writer; ldar X(dst.index()), [X(base.index())]),
        }
    }

    fn acquire_unscaled(
        self,
        writer: &mut CodeWriter<'_>,
        dst: Gpr,
        base: Gpr,
        offset: i16,
    ) -> Result<(), AssembleError> {
        let offset = i64::from(offset);
        match self {
            Self::Byte => jit!(writer; ldapurb W(dst.index()), [X(base.index()), #offset]),
            Self::Word => jit!(writer; ldapurh W(dst.index()), [X(base.index()), #offset]),
            Self::Dword => jit!(writer; ldapur W(dst.index()), [X(base.index()), #offset]),
            Self::Qword => jit!(writer; ldapur X(dst.index()), [X(base.index()), #offset]),
        }
    }

    fn release(
        self,
        writer: &mut CodeWriter<'_>,
        value: StoreOperand,
        base: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer; stlrb W(value.index()), [X(base.index())]),
            Self::Word => jit!(writer; stlrh W(value.index()), [X(base.index())]),
            Self::Dword => jit!(writer; stlr W(value.index()), [X(base.index())]),
            Self::Qword => jit!(writer; stlr X(value.index()), [X(base.index())]),
        }
    }

    fn release_unscaled(
        self,
        writer: &mut CodeWriter<'_>,
        value: StoreOperand,
        base: Gpr,
        offset: i16,
    ) -> Result<(), AssembleError> {
        let offset = i64::from(offset);
        match self {
            Self::Byte => jit!(writer; stlurb W(value.index()), [X(base.index()), #offset]),
            Self::Word => jit!(writer; stlurh W(value.index()), [X(base.index()), #offset]),
            Self::Dword => jit!(writer; stlur W(value.index()), [X(base.index()), #offset]),
            Self::Qword => jit!(writer; stlur X(value.index()), [X(base.index()), #offset]),
        }
    }

    fn move_to_vector(
        self,
        writer: &mut CodeWriter<'_>,
        dst: VectorRegister,
        source: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte | Self::Word | Self::Dword => {
                jit!(writer; fmov S(dst.index()), W(source.index()))
            }
            Self::Qword => jit!(writer; fmov D(dst.index()), X(source.index())),
        }
    }

    fn move_from_vector(
        self,
        writer: &mut CodeWriter<'_>,
        dst: Gpr,
        source: VectorRegister,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer; umov W(dst.index()), V(source.index()).b[0]),
            Self::Word => jit!(writer; umov W(dst.index()), V(source.index()).h[0]),
            Self::Dword => jit!(writer; umov W(dst.index()), V(source.index()).s[0]),
            Self::Qword => jit!(writer; umov X(dst.index()), V(source.index()).d[0]),
        }
    }

    fn load(self, dst: Gpr, address: HostAddress) -> u32 {
        match address {
            HostAddress::Base(base) => self.load_scaled(dst, base, 0),
            HostAddress::Scaled { base, offset } => self.load_scaled(dst, base, offset),
            HostAddress::Unscaled { base, offset } => self.load_unscaled(dst, base, offset),
            HostAddress::Register {
                base,
                index,
                scaled,
            } => self.load_register(dst, base, index, scaled),
        }
    }

    fn store(self, value: StoreOperand, address: HostAddress) -> u32 {
        match address {
            HostAddress::Base(base) => self.store_scaled(value, base, 0),
            HostAddress::Scaled { base, offset } => self.store_scaled(value, base, offset),
            HostAddress::Unscaled { base, offset } => self.store_unscaled(value, base, offset),
            HostAddress::Register {
                base,
                index,
                scaled,
            } => self.store_register(value, base, index, scaled),
        }
    }

    fn load_post(self, dst: Gpr, base: Gpr, offset: i32) -> u32 {
        let dst = u32::from(dst.index());
        let base = u32::from(base.index());
        match self {
            Self::Byte => enc::ldrb_post(dst, base, offset),
            Self::Word => enc::ldrh_post(dst, base, offset),
            Self::Dword => enc::ldr_post(0, dst, base, offset),
            Self::Qword => enc::ldr_post(1, dst, base, offset),
        }
    }

    fn store_pre(self, value: Gpr, base: Gpr, offset: i32) -> u32 {
        let value = u32::from(value.index());
        let base = u32::from(base.index());
        match self {
            Self::Byte => enc::strb_pre(value, base, offset),
            Self::Word => enc::strh_pre(value, base, offset),
            Self::Dword => enc::str_pre(0, value, base, offset),
            Self::Qword => enc::str_pre(1, value, base, offset),
        }
    }

    fn load_scaled(self, dst: Gpr, base: Gpr, offset: u16) -> u32 {
        let dst = u32::from(dst.index());
        let base = u32::from(base.index());
        let offset = u32::from(offset);
        match self {
            Self::Byte => enc::ldrb_uoff(dst, base, offset),
            Self::Word => enc::ldrh_uoff(dst, base, offset),
            Self::Dword => enc::ldr_uoff(0, dst, base, offset),
            Self::Qword => enc::ldr_uoff(1, dst, base, offset),
        }
    }

    fn load_unscaled(self, dst: Gpr, base: Gpr, offset: i16) -> u32 {
        let dst = u32::from(dst.index());
        let base = u32::from(base.index());
        let offset = i32::from(offset);
        match self {
            Self::Byte => enc::ldurb(dst, base, offset),
            Self::Word => enc::ldurh(dst, base, offset),
            Self::Dword => enc::ldur(0, dst, base, offset),
            Self::Qword => enc::ldur(1, dst, base, offset),
        }
    }

    fn load_register(self, dst: Gpr, base: Gpr, index: Gpr, scaled: bool) -> u32 {
        let dst = u32::from(dst.index());
        let base = u32::from(base.index());
        let index = u32::from(index.index());
        let scaled = u32::from(scaled);
        match self {
            Self::Byte => enc::ldrb_reg(dst, base, index, 3, scaled),
            Self::Word => enc::ldrh_reg(dst, base, index, 3, scaled),
            Self::Dword => enc::ldr_reg(0, dst, base, index, 3, scaled),
            Self::Qword => enc::ldr_reg(1, dst, base, index, 3, scaled),
        }
    }

    fn store_scaled(self, value: StoreOperand, base: Gpr, offset: u16) -> u32 {
        let value = u32::from(value.index());
        let base = u32::from(base.index());
        let offset = u32::from(offset);
        match self {
            Self::Byte => enc::strb_uoff(value, base, offset),
            Self::Word => enc::strh_uoff(value, base, offset),
            Self::Dword => enc::str_uoff(0, value, base, offset),
            Self::Qword => enc::str_uoff(1, value, base, offset),
        }
    }

    fn store_unscaled(self, value: StoreOperand, base: Gpr, offset: i16) -> u32 {
        let value = u32::from(value.index());
        let base = u32::from(base.index());
        let offset = i32::from(offset);
        match self {
            Self::Byte => enc::sturb(value, base, offset),
            Self::Word => enc::sturh(value, base, offset),
            Self::Dword => enc::stur(0, value, base, offset),
            Self::Qword => enc::stur(1, value, base, offset),
        }
    }

    fn store_register(self, value: StoreOperand, base: Gpr, index: Gpr, scaled: bool) -> u32 {
        let value = u32::from(value.index());
        let base = u32::from(base.index());
        let index = u32::from(index.index());
        let scaled = u32::from(scaled);
        match self {
            Self::Byte => enc::strb_reg(value, base, index, 3, scaled),
            Self::Word => enc::strh_reg(value, base, index, 3, scaled),
            Self::Dword => enc::str_reg(0, value, base, index, 3, scaled),
            Self::Qword => enc::str_reg(1, value, base, index, 3, scaled),
        }
    }
}
