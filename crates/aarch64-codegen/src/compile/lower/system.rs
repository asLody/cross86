use aarch64_asm::{BranchRelocKind, jit, patch_relocation};
use aarch64_ir::{RandomKind, TimestampOrder, TrapKind, ValueId};

use crate::compile::output::{CompiledFault, CompiledFaultKind};

use super::integer::{Width, emit_constant};
use super::{CompileError, LowerCtx, StateBindings, emit_helper_call};

impl LowerCtx<'_, '_, '_> {
    pub(super) fn set_fp_mode(&mut self, mxcsr: ValueId) -> Result<(), CompileError> {
        let mxcsr = self.input(mxcsr, Width::W32)?;
        let fpcr = self.scratch.take()?;
        let work = self.scratch.take()?;
        let writer = &mut self.emitter.writer;

        jit!(writer; tst W(mxcsr.index()), #0xffff0000_i64)?;
        let valid = writer.pos();
        jit!(writer; b.eq 0_i64)?;
        let fault = writer.pos();
        jit!(writer; hlt 0xc086_i64)?;
        let configure = writer.pos();
        patch_relocation(writer, valid, configure, BranchRelocKind::BCond19)?;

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
            kind: CompiledFaultKind::Trap(TrapKind::GeneralProtection { error_code: 0 }),
        });

        jit!(writer;
            mrs X(fpcr.index()), S3_3_C4_C4_0;
            ubfx W(work.index()), W(mxcsr.index()), #13, #2;
            rbit W(work.index()), W(work.index());
            lsr W(work.index()), W(work.index()), #30;
            bfi X(fpcr.index()), X(work.index()), #22, #2;
            lsr W(work.index()), W(mxcsr.index()), #15;
            bfi X(fpcr.index()), X(work.index()), #24, #1
        )?;
        if self
            .emitter
            .config
            .features
            .contains(super::super::Aarch64Features::AFP)
        {
            jit!(writer;
                orr X(fpcr.index()), X(fpcr.index()), #0x6;
                bfxil X(fpcr.index()), X(mxcsr.index()), #6, #1
            )?;
        }
        jit!(writer;
            msr S3_3_C4_C4_0, X(fpcr.index());
            msr S3_3_C4_C4_1, XZR
        )?;
        Ok(())
    }

    pub(super) fn trap_if(&mut self, condition: ValueId) -> Result<(), CompileError> {
        let kind =
            TrapKind::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let condition = self.input(condition, Width::W32)?;
        let writer = &mut self.emitter.writer;
        let skipped = writer.pos();
        jit!(writer; cbz W(condition.index()), 0_i64)?;
        let fault = writer.pos();
        jit!(writer; hlt 0xc086_i64)?;
        let done = writer.pos();
        patch_relocation(writer, skipped, done, BranchRelocKind::Cbz19)?;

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
            kind: CompiledFaultKind::Trap(kind),
        });
        Ok(())
    }

    pub(super) fn read_timestamp(&mut self, result: ValueId) -> Result<(), CompileError> {
        let (dst, spill) = self.output(result)?;
        let order = TimestampOrder::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let writer = &mut self.emitter.writer;
        if order == TimestampOrder::PriorLoads {
            jit!(writer; isb sy)?;
        }
        jit!(writer; mrs X(dst.index()), S3_3_C14_C0_2)?;
        let scale = self.emitter.config.counter_scale;
        if scale.is_identity() {
            return self.finish(dst, spill);
        }

        let multiplier = self.scratch.take()?;
        emit_constant(writer, Width::X64, multiplier, scale.multiplier as i64)?;
        if scale.shift == 0 {
            jit!(writer;
                mul X(dst.index()), X(dst.index()), X(multiplier.index())
            )?;
            return self.finish(dst, spill);
        }

        let high = self.scratch.take()?;
        let shift = i64::from(scale.shift);
        jit!(writer;
            umulh X(high.index()), X(dst.index()), X(multiplier.index());
            mul X(dst.index()), X(dst.index()), X(multiplier.index());
            extr X(dst.index()), X(high.index()), X(dst.index()), #shift
        )?;
        self.finish(dst, spill)
    }

    pub(super) fn read_random<B: StateBindings>(
        &mut self,
        bindings: &B,
        value: ValueId,
        success: ValueId,
    ) -> Result<(), CompileError> {
        let kind =
            RandomKind::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let (value, value_spill) = self.output_or_scratch(value)?;
        let (success, success_spill) = self.output_or_scratch(success)?;
        if self
            .emitter
            .config
            .features
            .contains(super::super::Aarch64Features::RNG)
        {
            match kind {
                RandomKind::Random => {
                    jit!(self.writer(); mrs X(value.index()), S3_3_C2_C4_0)?;
                }
                RandomKind::Seed => {
                    jit!(self.writer(); mrs X(value.index()), S3_3_C2_C4_1)?;
                }
            }
            jit!(self.writer(); cset W(success.index()), ne)?;
            self.finish(value, value_spill)?;
            return self.finish(success, success_spill);
        }

        let state = bindings
            .random_state()
            .ok_or(CompileError::InvalidStateRegisters)?;
        let offset = i64::from(state.get());
        let base = self.emitter.config.state_base;
        jit!(self.writer();
            ldr X(value.index()), [X(base.index()), #offset];
            cmp X(value.index()), #0_i64;
            csinc X(value.index()), X(value.index()), X(value.index()), ne;
            eor X(value.index()), X(value.index()), X(value.index()), lsr #12;
            eor X(value.index()), X(value.index()), X(value.index()), lsl #25;
            eor X(value.index()), X(value.index()), X(value.index()), lsr #27;
            str X(value.index()), [X(base.index()), #offset];
            mov W(success.index()), #1_i64
        )?;
        self.finish(value, value_spill)?;
        self.finish(success, success_spill)
    }

    pub(super) fn load_segment_limit<B: StateBindings>(
        &mut self,
        bindings: &B,
        limit: ValueId,
        success: ValueId,
        selector: ValueId,
    ) -> Result<(), CompileError> {
        let binding = bindings
            .segment_limit()
            .ok_or(CompileError::InvalidStateRegisters)?;
        let selector = self.input(selector, Width::W32)?;
        let state = self.emitter.config.state_base;
        let table_offset = i64::from(binding.table().get());
        let gate_offset = i64::from(binding.gate().get());
        let context_offset = i64::from(binding.context().get());
        let entry_offset = i64::from(binding.entry().get());
        jit!(self.writer();
            mov W(1), W(selector.index());
            ldr X(0), [X(state.index()), #context_offset];
            ldr X(2), [X(state.index()), #entry_offset];
            ldr X(3), [X(state.index()), #table_offset];
            ldr X(3), [X(3), #gate_offset]
        )?;
        emit_helper_call(self.writer(), 3)?;

        let (limit_dst, limit_spill) = self.output(limit)?;
        if limit_dst.index() != 0 {
            jit!(self.writer(); mov X(limit_dst.index()), X(0))?;
        }
        self.finish(limit_dst, limit_spill)?;

        let (success_dst, success_spill) = self.output(success)?;
        if success_dst.index() != 1 {
            jit!(self.writer(); mov W(success_dst.index()), W(1))?;
        }
        self.finish(success_dst, success_spill)
    }
}
