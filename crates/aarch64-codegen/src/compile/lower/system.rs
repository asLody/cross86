use aarch64_asm::{BranchRelocKind, jit, patch_relocation};
use aarch64_ir::{RandomKind, TimestampOrder, TrapKind, ValueId};

use crate::Gpr;
use crate::compile::output::{CompiledFault, CompiledFaultKind};
use crate::compile::{Aarch64Features, CounterScale};

use super::call::{CallFrame, CallResult, emit_context_helper};
use super::integer::{Width, emit_constant};
use super::{CompileError, LowerCtx, StateBindings};

impl LowerCtx<'_, '_, '_> {
    pub(super) fn set_fp_mode(&mut self, mxcsr: ValueId) -> Result<(), CompileError> {
        let mxcsr = self.input(mxcsr, Width::W32)?;
        let fpcr = self.scratch.take()?;
        let work = self.scratch.take()?;
        let writer = &mut self.emitter.writer;

        // Reserved bits #GP must not write NZCV: LDMXCSR does not update RFLAGS.
        jit!(writer; and W(work.index()), W(mxcsr.index()), #0xffff0000_i64)?;
        let valid = writer.pos();
        jit!(writer; cbz W(work.index()), 0_i64)?;
        let fault = writer.pos();
        jit!(writer; hlt 0xc086_i64)?;
        let configure = writer.pos();
        patch_relocation(writer, valid, configure, BranchRelocKind::Cbz19)?;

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

    pub(super) fn merge_fp_status(
        &mut self,
        mxcsr: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let input = self.input(mxcsr, Width::W32)?;
        let (dst, spill) = self.output(result)?;
        let fpsr = self.scratch.take()?;
        let flags = self.scratch.take()?;
        jit!(self.writer(); mrs X(fpsr.index()), S3_3_C4_C4_1)?;
        crate::emit_mxcsr(
            self.writer(),
            input.index(),
            fpsr.index(),
            flags.index(),
            dst.index(),
        )?;
        self.finish(dst, spill)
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
        self.emitter.metadata.faults.push(CompiledFault {
            word_offset,
            guest_ip,
            kind: CompiledFaultKind::Trap(kind),
        });
        Ok(())
    }

    pub(super) fn read_timestamp(&mut self, result: ValueId) -> Result<(), CompileError> {
        let order = TimestampOrder::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        if order == TimestampOrder::PriorLoads {
            jit!(self.writer(); isb sy)?;
        }
        // A later timestamp read can leave this one without uses after
        // register-write elimination; it stays scheduled only for ordering.
        if !self.needed(result) {
            return Ok(());
        }
        let (dst, spill) = self.output(result)?;
        jit!(self.writer(); mrs X(dst.index()), S3_3_C14_C0_2)?;
        let scale = self.emitter.config.counter_scale;
        self.scale_counter(dst, scale)?;
        self.finish(dst, spill)
    }

    pub(super) fn wait_for_event_timeout(&mut self, deadline: ValueId) -> Result<(), CompileError> {
        // WAITPKG waits may complete early. On hosts without FEAT_WFxT, use that
        // architecturally permitted fast-return path instead of failing translation.
        if !self.emitter.config.features.contains(Aarch64Features::WFXT) {
            return Ok(());
        }

        let input = self.gpr_input(deadline, Width::X64)?;
        let scale = self.emitter.config.deadline_scale;
        let deadline = if scale.is_identity() || input.is_temporary() {
            input.register()
        } else {
            let deadline = self.scratch.take()?;
            jit!(self.writer(); mov X(deadline.index()), X(input.register().index()))?;
            deadline
        };
        self.scale_counter(deadline, scale)?;
        jit!(self.writer();
            CLREX;
            WFET X(deadline.index())
        )?;
        Ok(())
    }

    pub(super) fn waitpkg_hint(&self) -> Result<(), CompileError> {
        // UMONITOR and UMWAIT are scheduling hints in this backend. Their
        // fast-return implementation does not require FEAT_WFxT.
        Ok(())
    }

    fn scale_counter(&mut self, value: Gpr, scale: CounterScale) -> Result<(), CompileError> {
        if scale.is_identity() {
            return Ok(());
        }

        if scale.multiplier.is_power_of_two() {
            let exponent = scale.multiplier.trailing_zeros() as i16 - i16::from(scale.shift);
            if exponent > 0 {
                jit!(self.writer(); lsl X(value.index()), X(value.index()), #i64::from(exponent))?;
            } else if exponent < 0 {
                jit!(self.writer(); lsr X(value.index()), X(value.index()), #i64::from(-exponent))?;
            }
            return Ok(());
        }

        let multiplier = self.scratch.take()?;
        emit_constant(
            self.writer(),
            Width::X64,
            multiplier,
            scale.multiplier as i64,
        )?;
        if scale.shift == 0 {
            jit!(self.writer();
                mul X(value.index()), X(value.index()), X(multiplier.index())
            )?;
            return Ok(());
        }

        let high = self.scratch.take()?;
        let shift = i64::from(scale.shift);
        jit!(self.writer();
            umulh X(high.index()), X(value.index()), X(multiplier.index());
            mul X(value.index()), X(value.index()), X(multiplier.index());
            extr X(value.index()), X(high.index()), X(value.index()), #shift
        )?;
        Ok(())
    }

    pub(super) fn read_xcr0<B: StateBindings>(
        &mut self,
        bindings: &B,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let offset = bindings.xcr0().ok_or(CompileError::InvalidStateRegisters)?;
        let offset = i64::from(offset.get());
        let (dst, spill) = self.output(result)?;
        let state = self.emitter.config.state_base;
        jit!(self.writer();
            ldr X(dst.index()), [X(state.index()), #offset]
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

        let fallback = bindings
            .random_fallback()
            .ok_or(CompileError::InvalidStateRegisters)?;
        let state = self.emitter.config.state_base;
        let call_clobbers = self.emitter.config.call_clobbers();
        emit_context_helper(
            self.writer(),
            call_clobbers,
            state,
            fallback.helper(),
            [None; 2],
        )?;
        let result_offset = i64::from(fallback.result().get());
        jit!(self.writer();
            ldr X(value.index()), [X(state.index()), #result_offset];
            mov W(success.index()), #1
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
        let (limit_dst, limit_spill) = self.output_or_scratch(limit)?;
        let (success_dst, success_spill) = self.output_or_scratch(success)?;
        let call_clobbers = self.emitter.config.call_clobbers();
        let call = CallFrame::open(self.writer(), call_clobbers)?;
        jit!(self.writer();
            mov W(1), W(selector.index());
            ldr X(0), [X(state.index()), #context_offset];
            ldr X(2), [X(state.index()), #entry_offset];
            ldr X(3), [X(state.index()), #table_offset];
            ldr X(3), [X(3), #gate_offset]
        )?;
        call.invoke(
            self.writer(),
            3,
            &[
                CallResult::new(0, limit_dst),
                CallResult::new(1, success_dst),
            ],
        )?;
        self.finish(limit_dst, limit_spill)?;
        self.finish(success_dst, success_spill)
    }
}
