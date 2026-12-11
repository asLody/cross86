use super::super::call::{ContextHelperArgument, emit_context_helper};
use super::*;
use crate::{AtomicHelper, StateBindings};

#[derive(Copy, Clone)]
pub(in crate::compile::lower) enum AtomicOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
}

pub(in crate::compile::lower) struct AtomicFallback {
    position: usize,
    inst: InstId,
    instruction: Instruction,
    access: MemoryAccess,
    size: ScalarSize,
    base: Gpr,
    work: Gpr,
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
    work: Gpr,
    fault_word_offset: u32,
}

impl Emitter<'_, '_> {
    pub(in crate::compile::lower) fn emit_atomic_fallbacks(&mut self) -> Result<(), CompileError> {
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
            ctx.probe_lse_atomic_pages(
                fallback.access,
                fallback.size,
                fallback.base,
                fallback.work,
            )?;
            // The permission checks used the register holding the lock address.
            ctx.reload_atomic_lock(fallback.work)?;
            let retry_word_offset = ctx.position()?;
            jit!(ctx.writer(); nop)?;
            ctx.record_memory(retry_word_offset, MemoryAccessKind::Store, fallback.access)?;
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
                    retry_word_offset,
                ));
        }
        Ok(())
    }
}

impl LowerCtx<'_, '_, '_> {
    // Aligned LSE operations can overlap either side of a split operand. Claim
    // the same slot as the handler, even for byte operations and CMPXCHG16B.
    // The result register is free until the guest operation starts.
    fn acquire_atomic_lock(&mut self, base: Gpr, lock: Gpr, tmp: Gpr) -> Result<(), CompileError> {
        let Some(layout) = self.emitter.config.atomic_locks else {
            return Ok(());
        };
        let state = self.emitter.config.state_base.index();
        let lock = lock.index();
        let tmp = tmp.index();
        let table = i64::from(layout.table.get());
        let active = i64::from(layout.active.get());
        let mask = layout.mask as i64;
        jit!(self.writer();
            ldr X(lock), [X(state), #table];
            and X(tmp), X(base.index()), mask;
            add X(lock), X(lock), X(tmp);
            str X(lock), [X(state), #active]
        )?;
        self.emit_word(enc::movz(0, u32::from(tmp), 0, 0))?;
        self.emit_word(enc::casal(
            3,
            u32::from(tmp),
            u32::from(state),
            u32::from(lock),
        ))?;
        self.emit_word(enc::cbnz(1, u32::from(tmp), -2))?;
        Ok(())
    }

    fn reload_atomic_lock(&mut self, lock: Gpr) -> Result<(), CompileError> {
        if let Some(layout) = self.emitter.config.atomic_locks {
            let state = self.emitter.config.state_base.index();
            let active = i64::from(layout.active.get());
            jit!(self.writer(); ldr X(lock.index()), [X(state), #active])?;
        }
        Ok(())
    }

    fn release_atomic_lock(&mut self, lock: Gpr) -> Result<(), CompileError> {
        if let Some(layout) = self.emitter.config.atomic_locks {
            let state = self.emitter.config.state_base.index();
            self.emit_word(enc::stlr(3, 31, u32::from(lock.index())))?;
            self.emit_word(enc::str_uoff(
                1,
                31,
                u32::from(state),
                layout.active.get() / 8,
            ))?;
        }
        Ok(())
    }

    fn use_atomic_helper(&self, access: MemoryAccess) -> bool {
        !self.emitter.config.dynamic_unaligned_tso_patches && needs_alignment_patch(access)
    }

    fn emit_atomic_helper<B: StateBindings, const N: usize>(
        &mut self,
        bindings: &B,
        helper: AtomicHelper,
        access: MemoryAccess,
        size: ScalarSize,
        base: Gpr,
        work: Gpr,
        old: Gpr,
        arguments: [Option<ContextHelperArgument>; N],
    ) -> Result<(), CompileError> {
        let binding = bindings
            .atomic_helper(helper)
            .ok_or(CompileError::InvalidStateRegisters)?;
        let call_clobbers = self.emitter.config.call_clobbers();
        let state_base = self.emitter.config.state_base;
        self.probe_lse_atomic_pages(access, size, base, work)?;
        emit_context_helper(self.writer(), call_clobbers, state_base, binding, arguments)?;
        let result = binding
            .context_argument(0)
            .ok_or(CompileError::InvalidStateRegisters)?;
        jit!(self.writer();
            ldr X(old.index()), [X(state_base.index()), #i64::from(result.get())]
        )?;
        Ok(())
    }

    fn finish_atomic(&mut self, spec: AtomicFallbackSpec) -> Result<(), CompileError> {
        // Byte atomics cannot be misaligned. Their ordinary memory metadata
        // already handles access faults, so they need no alignment fallback.
        if matches!(spec.size, ScalarSize::Byte) {
            return self.release_atomic_lock(spec.work);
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
        // The hardware path and the handler both resume at the same unlock.
        let resume_word_offset = self.position()?;
        self.emitter.atomic_fallbacks.push(AtomicFallback {
            position: self.position,
            inst: self.inst,
            instruction: self.instruction,
            access: spec.access,
            size: spec.size,
            base: spec.base,
            work: spec.work,
            scratch: self.scratch.checkpoint(),
            vector_scratch: self.vector_scratch.checkpoint(),
            fault_word_offset: spec.fault_word_offset,
            resume_word_offset,
            recovery_origin,
        });
        self.release_atomic_lock(spec.work)
    }

    fn probe_lse_atomic_pages(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        base: Gpr,
        work: Gpr,
    ) -> Result<(), CompileError> {
        let first = self.position()?;
        // LDSETALB with a zero source performs an atomic write of the byte's
        // existing value. Unlike CASALB wzr, wzr, it probes write permission
        // regardless of the byte value while leaving memory unchanged.
        self.emit_word(enc::ldsetal(0, 31, 31, u32::from(base.index())))?;
        self.record_memory(first, MemoryAccessKind::Store, access)?;

        let saved_end = self.scratch.try_take();
        let end = saved_end.unwrap_or(work);
        jit!(self.writer(); add X(end.index()), X(base.index()), i64::from(size.bytes()) - 1)?;
        jit!(self.writer(); eor X(work.index()), X(base.index()), X(end.index()))?;
        let page_shift = self.emitter.config.host_page_size.trailing_zeros();
        let same_page = self.writer().pos();
        self.emit_word(enc::tbz(
            page_shift >> 5,
            page_shift & 31,
            u32::from(work.index()),
            0,
        ))?;
        if saved_end.is_none() {
            jit!(self.writer(); add X(work.index()), X(base.index()), i64::from(size.bytes()) - 1)?;
        }
        let page_base_mask = !(self.emitter.config.host_page_size - 1) as i64;
        jit!(self.writer(); and X(end.index()), X(end.index()), page_base_mask)?;
        let second = self.position()?;
        self.emit_word(enc::ldsetal(0, 31, 31, u32::from(end.index())))?;
        self.record_memory(second, MemoryAccessKind::Store, access)?;
        let done = self.writer().pos();
        patch_relocation(self.writer(), same_page, done, BranchRelocKind::Tbz14)?;
        Ok(())
    }

    pub(in crate::compile::lower) fn atomic_mem<B: StateBindings>(
        &mut self,
        bindings: &B,
        operation: AtomicOp,
        previous: ValueId,
        value: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let selected = self.selected_memory_operand(base, index)?;
        self.atomic_selected(bindings, operation, previous, value, selected)
    }

    fn atomic_selected<B: StateBindings>(
        &mut self,
        bindings: &B,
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
        if self.use_atomic_helper(access) {
            let helper = match operation {
                AtomicOp::Add => AtomicHelper::Add {
                    size: size.access_size(),
                },
                AtomicOp::Sub => AtomicHelper::Sub {
                    size: size.access_size(),
                },
                AtomicOp::And => AtomicHelper::And {
                    size: size.access_size(),
                },
                AtomicOp::Or => AtomicHelper::Or {
                    size: size.access_size(),
                },
                AtomicOp::Xor => AtomicHelper::Xor {
                    size: size.access_size(),
                },
            };
            self.emit_atomic_helper(
                bindings,
                helper,
                access,
                size,
                base,
                work,
                old,
                [
                    Some(ContextHelperArgument::Register(base)),
                    Some(ContextHelperArgument::Register(input)),
                ],
            )?;
            return self.finish(old, spill);
        }
        let source = self.lse_atomic_source(operation, input, size)?;
        self.acquire_atomic_lock(base, work, old)?;
        let fault = self.atomic_lse(operation, access, size, base, source, old)?;
        self.finish_atomic(AtomicFallbackSpec {
            access,
            size,
            base,
            work,
            fault_word_offset: fault,
        })?;
        self.finish(old, spill)
    }

    pub(in crate::compile::lower) fn atomic_neg_mem<B: StateBindings>(
        &mut self,
        bindings: &B,
        previous: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let selected = self.selected_memory_operand(base, index)?;
        self.atomic_neg_selected(bindings, previous, selected)
    }

    fn atomic_neg_selected<B: StateBindings>(
        &mut self,
        bindings: &B,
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
        if self.use_atomic_helper(access) {
            self.emit_atomic_helper(
                bindings,
                AtomicHelper::Neg {
                    size: size.access_size(),
                },
                access,
                size,
                base,
                work,
                old,
                [Some(ContextHelperArgument::Register(base))],
            )?;
            return self.finish(old, spill);
        }
        self.atomic_neg_lse(access, size, base, old, work)?;
        self.finish(old, spill)
    }

    pub(in crate::compile::lower) fn compare_exchange_mem<B: StateBindings>(
        &mut self,
        bindings: &B,
        previous: ValueId,
        expected: ValueId,
        replacement: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let selected = self.selected_memory_operand(base, index)?;
        self.compare_exchange_selected(bindings, previous, expected, replacement, selected)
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

        let previous = self.compare_exchange_pair_lse(
            access,
            base,
            temporary_base,
            expected,
            replacement,
            [previous_low, previous_high],
        )?;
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
            .filter(|pair| is_atomic_pair(*pair) && !pair.contains(&base))
            .filter(|pair| !pair.iter().any(|register| expected.contains(register)));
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
        self.acquire_atomic_lock(base, previous[0], previous[1])?;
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
        if self.emitter.config.atomic_locks.is_some() {
            // A copied replacement pair is dead after CASP.
            let work = if direct_replacement.is_none() {
                replacement[0]
            } else if temporary_base {
                base
            } else {
                self.scratch.take()?
            };
            self.reload_atomic_lock(work)?;
            self.release_atomic_lock(work)?;
        }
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

    fn compare_exchange_selected<B: StateBindings>(
        &mut self,
        bindings: &B,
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
        if self.use_atomic_helper(access) {
            self.emit_atomic_helper(
                bindings,
                AtomicHelper::CompareExchange {
                    size: size.access_size(),
                },
                access,
                size,
                base,
                work,
                old,
                [
                    Some(ContextHelperArgument::Register(base)),
                    Some(ContextHelperArgument::Register(expected)),
                    Some(ContextHelperArgument::Register(replacement)),
                ],
            )?;
            return self.finish(old, spill);
        }
        self.acquire_atomic_lock(base, work, old)?;
        size.move_gpr(&mut self.emitter.writer, old, expected)?;
        let fault = self.position()?;
        size.compare_exchange(&mut self.emitter.writer, old, replacement, base)?;
        self.record_memory(fault, MemoryAccessKind::Store, access)?;
        self.finish_atomic(AtomicFallbackSpec {
            access,
            size,
            base,
            work,
            fault_word_offset: fault,
        })?;
        self.finish(old, spill)
    }

    pub(in crate::compile::lower) fn exchange_mem<B: StateBindings>(
        &mut self,
        bindings: &B,
        previous: ValueId,
        value: ValueId,
        base: ValueId,
        index: ValueId,
    ) -> Result<(), CompileError> {
        let selected = self.selected_memory_operand(base, index)?;
        self.exchange_selected(bindings, previous, value, selected)
    }

    fn exchange_selected<B: StateBindings>(
        &mut self,
        bindings: &B,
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
        if self.use_atomic_helper(access) {
            self.emit_atomic_helper(
                bindings,
                AtomicHelper::Swap {
                    size: size.access_size(),
                },
                access,
                size,
                base,
                work,
                old,
                [
                    Some(ContextHelperArgument::Register(base)),
                    Some(ContextHelperArgument::Register(input)),
                ],
            )?;
            return self.finish(old, spill);
        }
        self.acquire_atomic_lock(base, work, old)?;
        let fault = self.position()?;
        size.exchange(&mut self.emitter.writer, input, old, base)?;
        self.record_memory(fault, MemoryAccessKind::Store, access)?;
        self.finish_atomic(AtomicFallbackSpec {
            access,
            size,
            base,
            work,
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

    fn atomic_neg_lse(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        base: Gpr,
        old: Gpr,
        work: Gpr,
    ) -> Result<(), CompileError> {
        let expected = self.scratch.take()?;
        let replacement = self.scratch.take()?;
        let load = self.position()?;
        self.emit_word(size.load(old, HostAddress::base(base)))?;
        self.record_memory(load, MemoryAccessKind::Load, access)?;

        let retry = self.emitter.writer.pos();
        size.negate(self.writer(), replacement, old)?;
        self.acquire_atomic_lock(base, work, expected)?;
        size.move_gpr(self.writer(), expected, old)?;
        let compare_exchange = self.position()?;
        size.compare_exchange(self.writer(), expected, replacement, base)?;
        self.record_memory(compare_exchange, MemoryAccessKind::Store, access)?;
        self.finish_atomic(AtomicFallbackSpec {
            access,
            size,
            base,
            work,
            fault_word_offset: compare_exchange,
        })?;
        size.compare(self.writer(), expected, old)?;
        size.move_gpr(self.writer(), old, expected)?;
        let retry_branch = self.emitter.writer.pos();
        jit!(self.writer(); b.ne 0_i64)?;
        patch_relocation(self.writer(), retry_branch, retry, BranchRelocKind::BCond19)?;
        Ok(())
    }
}
