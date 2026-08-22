use super::*;
use crate::compile::LoweringSite;

#[derive(Copy, Clone)]
pub(in crate::compile::lower) enum AtomicOp {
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

pub(in crate::compile::lower) struct AtomicFallback {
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

// The pair lanes and dynamic bit offset stay live together while rebuilding
// the covering 16-byte value. Two vectors preserve that value and the guest
// result across the update.
const COVERING_EXCLUSIVE_GPR_SCRATCH: u32 = 3;
const COVERING_EXCLUSIVE_VECTOR_SCRATCH: u32 = 2;

impl Emitter<'_, '_> {
    pub(in crate::compile::lower) fn emit_atomic_fallbacks(&mut self) -> Result<(), CompileError> {
        for fallback in core::mem::take(&mut self.atomic_fallbacks) {
            let site = LoweringSite::Instruction {
                inst: fallback.inst,
                opcode: fallback.instruction.opcode(),
            };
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
            let lock_scope = ctx
                .unaligned_atomic(
                    fallback.access,
                    fallback.size,
                    fallback.base,
                    fallback.old,
                    fallback.work,
                    fallback.update,
                )
                .map_err(|error| error.at(site))?;
            let branch = ctx.writer().pos();
            jit!(ctx.writer(); b 0_i64)?;
            patch_relocation(
                ctx.writer(),
                branch,
                fallback.resume_word_offset as usize,
                BranchRelocKind::B26,
            )?;
            ctx.emitter
                .metadata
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
    fn has_covering_exclusive_scratch(&self) -> bool {
        self.scratch.checkpoint().len() >= COVERING_EXCLUSIVE_GPR_SCRATCH
            && self.vector_scratch.checkpoint().len() >= COVERING_EXCLUSIVE_VECTOR_SCRATCH
    }

    fn defer_atomic(&mut self, spec: AtomicFallbackSpec) -> Result<(), CompileError> {
        if !self.emitter.config.unaligned_atomic_fallbacks {
            return Ok(());
        }
        let recovery_origin = self
            .emitter
            .metadata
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

    pub(in crate::compile::lower) fn atomic_mem(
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

    pub(in crate::compile::lower) fn atomic_neg_mem(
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

    pub(in crate::compile::lower) fn compare_exchange_mem(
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
    pub(in crate::compile::lower) fn compare_exchange_pair_mem(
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
            ScratchRequest::AlignedPair,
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

    pub(in crate::compile::lower) fn exchange_mem(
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
        if !self.emitter.config.precise_unaligned_atomics || !self.has_covering_exclusive_scratch()
        {
            return self
                .unaligned_locked(access, size, base, old, work, update)
                .map(Some);
        }

        let scratch = self.scratch.checkpoint();
        let boundary = self.scratch.take()?;
        self.probe_atomic_write(access, base, old, work)?;
        jit!(self.writer(); add X(work.index()), X(base.index()), i64::from(size.bytes()) - 1)?;
        let page_base_mask = !(self.emitter.config.host_page_size - 1) as i64;
        let page_shift = self.emitter.config.host_page_size.trailing_zeros();
        jit!(self.writer(); eor X(boundary.index()), X(base.index()), X(work.index()))?;
        let within_page = self.writer().pos();
        self.emit_word(enc::tbz(
            page_shift >> 5,
            page_shift & 31,
            u32::from(boundary.index()),
            0,
        ))?;
        jit!(self.writer(); and X(boundary.index()), X(work.index()), page_base_mask)?;
        self.probe_atomic_write(access, boundary, old, work)?;
        let probed = self.writer().pos();
        patch_relocation(self.writer(), within_page, probed, BranchRelocKind::Tbz14)?;
        self.scratch.restore(scratch);

        jit!(self.writer(); eor X(work.index()), X(base.index()), X(work.index()))?;
        let crossing = self.writer().pos();
        self.emit_word(enc::tbz(0, 4, u32::from(work.index()), 0))?;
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
        if matches!(update, UnalignedUpdate::CompareExchange { .. }) {
            self.extract_from_pair(lo, hi, shift, old, size, work)?;
        } else {
            let load = self.position()?;
            self.emit_word(size.load(old, HostAddress::Base(base)))?;
            self.record_memory(load, MemoryAccessKind::Load, access)?;
        }
        let mismatch = self.unaligned_mismatch_branch(size, old, lo, update)?;
        let updated = self.unaligned_updated_value(size, old, work, update)?;
        jit!(self.writer(); umov X(lo.index()), V(container.index()).d[0])?;
        jit!(self.writer(); umov X(hi.index()), V(container.index()).d[1])?;
        jit!(self.writer(); ins V(saved_old.index()).d[0], X(old.index()))?;
        self.insert_into_pair(lo, hi, shift, updated, size, old)?;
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

        let locks = self.emitter.config.unaligned_atomic_locks;
        let owner = self.emitter.config.state_base;
        let precise = self.emitter.config.precise_unaligned_atomics;
        if locks == 0 {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let lse_locks = self.emitter.config.features.contains(Aarch64Features::LSE);
        if precise {
            jit!(self.writer(); add X(work.index()), X(base.index()), i64::from(size.bytes()) - 1)?;
            emit_constant(self.writer(), Width::X64, scratch, locks as i64)?;
            jit!(self.writer(); ubfx X(line.index()), X(base.index()), #6, #6)?;
            jit!(self.writer(); add X(line.index()), X(scratch.index()), X(line.index()), lsl #3)?;
            jit!(self.writer(); ubfx X(work.index()), X(work.index()), #6, #6)?;
            jit!(self.writer(); add X(work.index()), X(scratch.index()), X(work.index()), lsl #3)?;
            jit!(self.writer(); cmp X(line.index()), X(work.index()))?;
            jit!(self.writer(); csel X(scratch.index()), X(line.index()), X(work.index()), hs)?;
            jit!(self.writer(); csel X(work.index()), X(line.index()), X(work.index()), lo)?;
            if lse_locks {
                jit!(self.writer(); cset W(line.index()), eq)?;
            }
        } else {
            emit_constant(self.writer(), Width::X64, work, locks as i64)?;
            jit!(self.writer(); ubfx X(line.index()), X(base.index()), #6, #6)?;
            jit!(self.writer(); add X(work.index()), X(work.index()), X(line.index()), lsl #3)?;
        }
        let critical_start = self.position()?;
        self.acquire_unaligned_lock(work, line, old, owner)?;
        if precise {
            let second = self.writer().pos();
            if lse_locks {
                jit!(self.writer(); cbnz W(line.index()), 0_i64)?;
            } else {
                jit!(self.writer(); eor X(line.index()), X(scratch.index()), X(work.index()))?;
                jit!(self.writer(); and X(line.index()), X(line.index()), -2_i64)?;
                jit!(self.writer(); cbz X(line.index()), 0_i64)?;
            }
            self.acquire_unaligned_lock(scratch, line, old, owner)?;
            let locked = self.writer().pos();
            patch_relocation(self.writer(), second, locked, BranchRelocKind::Cbz19)?;
        }

        self.unaligned_atomic_load(access, size, base, old, precise)?;
        let mismatch = self.unaligned_mismatch_branch(size, old, line, update)?;
        let updated = self.unaligned_updated_value(size, old, line, update)?;
        self.unaligned_atomic_store(access, size, base, updated, precise && mismatch.is_none())?;
        if precise && let Some(mismatch) = mismatch {
            let ordered = self.writer().pos();
            jit!(self.writer(); dmb 0xb_i64)?;
            patch_relocation(self.writer(), mismatch, ordered, BranchRelocKind::Cbz19)?;
        } else if let Some(mismatch) = mismatch {
            let released = self.writer().pos();
            patch_relocation(self.writer(), mismatch, released, BranchRelocKind::Cbz19)?;
        }

        if precise {
            self.release_unaligned_lock(scratch, line)?;
        }
        self.release_unaligned_lock(work, line)?;
        let critical_end = self.position()?;
        let lock_registers = if precise {
            [work.index(), scratch.index()]
        } else {
            [work.index(), work.index()]
        };
        Ok(CompiledLockScope::new(
            critical_start,
            critical_end,
            lock_registers,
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
        if self.emitter.config.features.contains(Aarch64Features::LSE) {
            return self.acquire_unaligned_lock_lse(lock, data, owner);
        }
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
        ScalarSize::Qword.store_exclusive(self.writer(), status, owner, lock)?;
        let failed = self.writer().pos();
        jit!(self.writer(); cbnz W(status.index()), 0_i64)?;
        jit!(self.writer(); orr X(lock.index()), X(lock.index()), 1_i64)?;
        let done = self.writer().pos();
        patch_relocation(self.writer(), owned, done, BranchRelocKind::B26)?;
        patch_relocation(self.writer(), failed, retry, BranchRelocKind::Cbz19)?;
        Ok(())
    }

    fn acquire_unaligned_lock_lse(
        &mut self,
        lock: Gpr,
        data: Gpr,
        owner: Gpr,
    ) -> Result<(), CompileError> {
        let retry = self.writer().pos();
        jit!(self.writer(); mov X(data.index()), 0_i64)?;
        ScalarSize::Qword.compare_exchange(self.writer(), data, owner, lock)?;
        jit!(self.writer(); cmp X(data.index()), X(owner.index()))?;
        let owned = self.writer().pos();
        jit!(self.writer(); b.eq 0_i64)?;
        let occupied = self.writer().pos();
        jit!(self.writer(); cbnz X(data.index()), 0_i64)?;
        jit!(self.writer(); orr X(lock.index()), X(lock.index()), 1_i64)?;
        let done = self.writer().pos();
        patch_relocation(self.writer(), owned, done, BranchRelocKind::BCond19)?;
        patch_relocation(self.writer(), occupied, retry, BranchRelocKind::Cbz19)?;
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
        if let Some(mask) = size.operand_mask().filter(|_| size != ScalarSize::Dword) {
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
        barrier: bool,
    ) -> Result<u32, CompileError> {
        if barrier {
            jit!(self.writer(); dmb 0xb_i64)?;
        }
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
        barrier: bool,
    ) -> Result<u32, CompileError> {
        let store = self.position()?;
        self.emit_word(size.store(value.into(), HostAddress::Base(base)))?;
        self.record_memory(store, MemoryAccessKind::Store, access)?;
        if barrier {
            jit!(self.writer(); dmb 0xb_i64)?;
        }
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
}
