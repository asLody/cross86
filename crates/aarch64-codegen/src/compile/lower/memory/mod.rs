use aarch64_asm::{AssembleError, BranchRelocKind, CodeWriter, enc, jit, patch_relocation};
use core::num::NonZeroU32;

use aarch64_ir::{
    AccessSize, Alignment, CacheLineAccess, CacheLineOp, CachePolicy, ElementSize, FaultMode,
    FenceKind, InstId, Instruction, MemoryAccess, MemoryId, MemoryOffset, MemoryOperand,
    MemoryOrder, PrefetchKind, RestartMode, StateSlot, StringCompareAccess, StringRepeat,
    StringScanAccess, ValueId, VectorElementMemory,
};

use super::copies::ParallelCopy;
use super::integer::{Width, emit_constant, emit_move, emit_spill_store, immediate, width};
use super::vector::emit_move as emit_vector_move;
use super::{CompileError, Emitter, LowerCtx, Scratch, ScratchRequest};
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

mod atomic;
mod string;

pub(super) use atomic::{AtomicFallback, AtomicOp};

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
            self.emitter
                .metadata
                .tso_patches
                .push(CompiledTsoPatch::Load {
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
        self.emitter.metadata.faults.push(CompiledFault {
            word_offset,
            guest_ip,
            kind: CompiledFaultKind::Memory(CompiledMemoryFault::new(kind, access, flag_snapshot)),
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
