use aarch64_asm::{BranchRelocKind, CodeWriter, enc, jit, patch_relocation};
use aarch64_ir::{
    AccessSize, Alignment, FaultMode, FpCompareKind, MemoryAccess, MemoryOrder, MmxRegister,
    RestartMode, ScalarF64ToIntOp, ScalarF64UnaryOp, StateSlot, Type, ValueId, X87BinaryKind,
    X87BinaryOp, X87CommitMetaOp, X87CompareOp, X87CompareValueOp, X87ComplexOp, X87Constant,
    X87FloatStoreOp, X87IntegerStoreOp, X87PopCount, X87StackAction, X87StackIndex, X87StackOp,
    X87StoreOp, X87UnaryOp, X87WindowGuardOp,
};

use super::call::{
    ContextHelperArgument as HelperArgument, emit_context_helper,
    emit_context_helper_with_free_gprs,
};
use super::integer::{Width, emit_constant};
use super::{CompileError, Emitter, LowerCtx, Scratch};
use crate::compile::output::CompiledTsoPatch;
use crate::{
    Aarch64Features, CallClobbers, CompiledFault, CompiledFaultKind, Gpr, GprClass, HelperBinding,
    MemoryAccessKind, RegisterSet, StateBinding, StateBindings, VectorRegister, X87Helper,
    X87StateBinding,
};

#[derive(Copy, Clone)]
struct PushRegisters {
    metadata: Gpr,
    top: Gpr,
    work: Gpr,
}

#[derive(Copy, Clone)]
struct PopRegisters {
    metadata: Gpr,
    work: Gpr,
}

#[derive(Copy, Clone)]
struct X87ConvertRegisters {
    saved_fpsr: Gpr,
    saved_fpcr: Gpr,
    work: Gpr,
}

#[derive(Copy, Clone)]
enum CompareSource {
    Stack(X87StackIndex),
    Value(VectorRegister, Type),
    Integer(Gpr),
}

#[derive(Copy, Clone)]
enum BinarySource {
    Value {
        register: VectorRegister,
        ty: Type,
        valid: Option<Gpr>,
    },
    Integer(Gpr),
}

#[derive(Copy, Clone)]
enum BinaryTarget {
    Stack,
    Value {
        register: VectorRegister,
        valid: Option<Gpr>,
        result: ValueId,
    },
}

pub(super) fn begin_copy_pop_fast_path<B: StateBindings>(
    emitter: &mut Emitter<'_, '_>,
    bindings: &B,
    gprs: RegisterSet<GprClass>,
    source: X87StackIndex,
) -> Result<usize, CompileError> {
    let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
    let mut gprs = Scratch::new(gprs);
    let metadata = gprs.take()?;
    let source_index = gprs.take()?;
    let work = gprs.take()?;
    let state = emitter.config.state_base;
    let metadata_offset = i64::from(layout.metadata().get());
    let status_offset = i64::from(layout.status().get());
    let writer = &mut emitter.writer;

    jit!(writer;
        ldr W(metadata.index()), [X(state.index()), #metadata_offset];
        and W(source_index.index()), W(metadata.index()), #7
    )?;
    if source != X87StackIndex::TOP {
        let offset = i64::from(source.get());
        jit!(writer;
            add W(source_index.index()), W(source_index.index()), #offset;
            and W(source_index.index()), W(source_index.index()), #7
        )?;
    }
    jit!(writer;
        lsr W(work.index()), W(metadata.index()), W(source_index.index())
    )?;
    let source_empty = writer.pos();
    writer.emit_word(enc::tbz(0, 8, u32::from(work.index()), 0))?;
    jit!(writer;
        and W(source_index.index()), W(metadata.index()), #7;
        sub W(source_index.index()), W(source_index.index()), #1;
        and W(source_index.index()), W(source_index.index()), #7;
        lsr W(work.index()), W(metadata.index()), W(source_index.index())
    )?;
    let destination_occupied = writer.pos();
    writer.emit_word(enc::tbnz(0, 8, u32::from(work.index()), 0))?;
    jit!(writer; ldrh W(work.index()), [X(state.index()), #status_offset])?;
    let c1_already_clear = writer.pos();
    writer.emit_word(enc::tbz(0, 9, u32::from(work.index()), 0))?;
    jit!(writer;
        and W(work.index()), W(work.index()), #0xfffffdff;
        strh W(work.index()), [X(state.index()), #status_offset]
    )?;
    let done = writer.pos();
    patch_relocation(writer, c1_already_clear, done, BranchRelocKind::Tbz14)?;
    writer.emit_word(enc::b(0))?;
    let slow = writer.pos();
    patch_relocation(writer, source_empty, slow, BranchRelocKind::Tbz14)?;
    patch_relocation(writer, destination_occupied, slow, BranchRelocKind::Tbz14)?;
    Ok(done)
}

pub(super) fn finish_copy_pop_fast_path(
    emitter: &mut Emitter<'_, '_>,
    done: usize,
) -> Result<(), CompileError> {
    let end = emitter.writer.pos();
    patch_relocation(&mut emitter.writer, done, end, BranchRelocKind::B26)?;
    Ok(())
}

impl LowerCtx<'_, '_, '_> {
    pub(super) fn x87_push<B: StateBindings>(
        &mut self,
        bindings: &B,
        value: ValueId,
    ) -> Result<(), CompileError> {
        let preserve_extended = self.emitter.config.preserves_extended_x87();
        let track_exceptions = self.emitter.config.tracks_x87_exception_status();
        let call_clobbers = self.emitter.config.call_clobbers();
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let overflow = bindings
            .x87_helper(X87Helper::PushOverflow)
            .ok_or(CompileError::MissingX87StateBinding)?;
        let ty = self.value_type(value)?;
        let input = self.input_vector(value)?;
        let converted = (ty == Type::F32)
            .then(|| self.vector_scratch.take())
            .transpose()?;
        if !matches!(ty, Type::F32 | Type::F64) {
            return Err(CompileError::UnsupportedType(ty));
        }
        let saved_fpsr = (converted.is_some() && preserve_extended)
            .then(|| self.scratch.take())
            .transpose()?;
        let registers = PushRegisters {
            metadata: self.scratch.take()?,
            top: self.scratch.take()?,
            work: self.scratch.take()?,
        };
        let state = self.emitter.config.state_base;
        let mxcsr_offset = match bindings.gpr(StateSlot::Mxcsr, Type::I32) {
            Some(StateBinding::Memory(offset)) => Some(i64::from(offset.get())),
            _ => None,
        };
        let check_daz = self.emitter.config.features.contains(Aarch64Features::AFP);
        let metadata_offset = i64::from(layout.metadata().get());
        let writer = &mut self.emitter.writer;

        let value = if let Some(converted) = converted {
            if let Some(saved_fpsr) = saved_fpsr {
                convert_x87_f32(
                    writer,
                    state,
                    layout,
                    converted,
                    input,
                    X87ConvertRegisters {
                        saved_fpsr,
                        saved_fpcr: registers.metadata,
                        work: registers.work,
                    },
                    track_exceptions,
                    mxcsr_offset,
                    check_daz,
                )?;
            } else {
                jit!(writer;
                    mrs X(registers.metadata.index()), S3_3_C4_C4_1;
                    fcvt D(converted.index()), S(input.index());
                    msr S3_3_C4_C4_1, X(registers.metadata.index())
                )?;
            }
            converted
        } else {
            input
        };
        if ty == Type::F64 && preserve_extended && track_exceptions {
            set_x87_f64_denormal(
                writer,
                state,
                layout,
                value,
                registers.metadata,
                registers.work,
            )?;
        }
        jit!(writer;
            ldr W(registers.metadata.index()), [X(state.index()), #metadata_offset];
            and W(registers.top.index()), W(registers.metadata.index()), #7
        )?;
        emit_push(
            writer,
            call_clobbers,
            state,
            layout,
            value,
            registers,
            None,
            None,
            overflow,
        )
    }

    pub(super) fn x87_push_constant<B: StateBindings>(
        &mut self,
        bindings: &B,
    ) -> Result<(), CompileError> {
        let call_clobbers = self.emitter.config.call_clobbers();
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let overflow = bindings
            .x87_helper(X87Helper::PushOverflow)
            .ok_or(CompileError::MissingX87StateBinding)?;
        let value = self.vector_scratch.take()?;
        let bits = self.scratch.take()?;
        let registers = PushRegisters {
            metadata: self.scratch.take()?,
            top: self.scratch.take()?,
            work: self.scratch.take()?,
        };
        let state = self.emitter.config.state_base;
        let metadata_offset = i64::from(layout.metadata().get());
        let constant =
            X87Constant::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let writer = &mut self.emitter.writer;

        if constant == X87Constant::Zero {
            jit!(writer; movi V(value.index()).b16, #0)?;
        } else {
            emit_constant(writer, Width::X64, bits, constant.f64_bits() as i64)?;
            jit!(writer; fmov D(value.index()), X(bits.index()))?;
        }
        jit!(writer;
            ldr W(registers.metadata.index()), [X(state.index()), #metadata_offset];
            and W(registers.top.index()), W(registers.metadata.index()), #7
        )?;
        emit_push(
            writer,
            call_clobbers,
            state,
            layout,
            value,
            registers,
            self.emitter
                .config
                .preserves_extended_x87()
                .then_some((constant, bits)),
            None,
            overflow,
        )
    }

    pub(super) fn x87_copy_push<B: StateBindings>(
        &mut self,
        bindings: &B,
    ) -> Result<(), CompileError> {
        let call_clobbers = self.emitter.config.call_clobbers();
        let index =
            X87StackIndex::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let overflow = bindings
            .x87_helper(X87Helper::PushOverflow)
            .ok_or(CompileError::MissingX87StateBinding)?;
        let empty = bindings
            .x87_helper(X87Helper::EmptyCopyPush)
            .ok_or(CompileError::MissingX87StateBinding)?;
        let value = self.vector_scratch.take()?;
        let registers = PushRegisters {
            metadata: self.scratch.take()?,
            top: self.scratch.take()?,
            work: self.scratch.take()?,
        };
        let source = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let stack_offset = i64::from(layout.stack().get());
        let metadata_offset = i64::from(layout.metadata().get());
        let writer = &mut self.emitter.writer;

        jit!(writer;
            ldr W(registers.metadata.index()), [X(state.index()), #metadata_offset];
            and W(registers.top.index()), W(registers.metadata.index()), #7
        )?;
        if index.get() != 0 {
            let index = i64::from(index.get());
            jit!(writer;
                add W(registers.top.index()), W(registers.top.index()), #index;
                and W(registers.top.index()), W(registers.top.index()), #7
            )?;
        }
        jit!(writer;
            lsr W(registers.work.index()), W(registers.metadata.index()), W(registers.top.index())
        )?;
        let source_empty = writer.pos();
        writer.emit_word(enc::tbz(0, 8, u32::from(registers.work.index()), 0))?;
        jit!(writer;
            add X(registers.work.index()), X(state.index()), #stack_offset;
            ldr D(value.index()), [X(registers.work.index()), X(registers.top.index()), lsl #3];
            mov W(source.index()), W(registers.top.index());
            and W(registers.top.index()), W(registers.metadata.index()), #7
        )?;
        emit_push(
            writer,
            call_clobbers,
            state,
            layout,
            value,
            registers,
            None,
            self.emitter
                .config
                .preserves_extended_x87()
                .then_some(source),
            overflow,
        )?;
        let done = writer.pos();
        writer.emit_word(enc::b(0))?;

        let cold = writer.pos();
        patch_relocation(writer, source_empty, cold, BranchRelocKind::Tbz14)?;
        let status_offset = i64::from(layout.status().get());
        jit!(writer;
            and W(registers.top.index()), W(registers.metadata.index()), #7;
            sub W(registers.top.index()), W(registers.top.index()), #1;
            and W(registers.top.index()), W(registers.top.index()), #7;
            bfi W(registers.metadata.index()), W(registers.top.index()), #0, #8;
            str W(registers.metadata.index()), [X(state.index()), #metadata_offset];
            ldrh W(registers.work.index()), [X(state.index()), #status_offset];
            bfi W(registers.work.index()), W(registers.top.index()), #11, #3;
            strh W(registers.work.index()), [X(state.index()), #status_offset]
        )?;
        emit_x87_helper(writer, call_clobbers, state, empty, [None; 2])?;
        patch_relocation(writer, done, writer.pos(), BranchRelocKind::B26)?;
        Ok(())
    }

    pub(super) fn x87_binary_value<B: StateBindings>(
        &mut self,
        bindings: &B,
        target: ValueId,
        target_valid: ValueId,
        value: ValueId,
        valid: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        let operation =
            X87BinaryOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let ty = self.value_type(value)?;
        if !matches!(ty, Type::F32 | Type::F64) {
            return Err(CompileError::UnsupportedType(ty));
        }
        let target = self.input_vector(target)?;
        let target_valid = (!operation.target_is_valid())
            .then(|| self.input(target_valid, Width::W32))
            .transpose()?;
        let register = self.input_vector(value)?;
        let valid = (!operation.source_is_valid())
            .then(|| self.input(valid, Width::W32))
            .transpose()?;
        self.lower_x87_binary(
            bindings,
            operation,
            BinarySource::Value {
                register,
                ty,
                valid,
            },
            BinaryTarget::Value {
                register: target,
                valid: target_valid,
                result,
            },
        )
    }

    pub(super) fn x87_binary_integer<B: StateBindings>(
        &mut self,
        bindings: &B,
        value: ValueId,
    ) -> Result<(), CompileError> {
        let operation =
            X87BinaryOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let value = self.input(value, Width::X64)?;
        self.lower_x87_binary(
            bindings,
            operation,
            BinarySource::Integer(value),
            BinaryTarget::Stack,
        )
    }

    fn lower_x87_binary<B: StateBindings>(
        &mut self,
        bindings: &B,
        operation: X87BinaryOp,
        source: BinarySource,
        target: BinaryTarget,
    ) -> Result<(), CompileError> {
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        if self.emitter.config.preserves_extended_x87()
            && let Some(helper) = bindings.x87_helper(X87Helper::BinaryExt80)
        {
            let call_clobbers = self.emitter.config.call_clobbers();
            let free_gprs = self.scratch.checkpoint();
            let state = self.emitter.config.state_base;
            let desc_reg = self.scratch.take()?;
            let kind_bits = match operation.kind() {
                X87BinaryKind::Add => 0_u64,
                X87BinaryKind::Subtract => 1,
                X87BinaryKind::Multiply => 2,
                X87BinaryKind::Divide => 3,
            };
            let (src_kind, src_st) = if let Some(st) = operation.source_stack() {
                (0_u64, u64::from(st.get()))
            } else {
                match source {
                    BinarySource::Value { ty: Type::F32, .. } => (1_u64, 0),
                    BinarySource::Value { ty: Type::F64, .. } => (2_u64, 0),
                    BinarySource::Integer(_) => (3_u64, 0),
                    _ => return Err(CompileError::InvalidInstruction(self.inst)),
                }
            };
            let arg0 = match source {
                BinarySource::Value {
                    register,
                    ty: Type::F32,
                    ..
                } if operation.source_stack().is_none() => {
                    let src_bits = self.scratch.take()?;
                    jit!(self.writer(); fmov W(src_bits.index()), S(register.index()))?;
                    Some(HelperArgument::Register(src_bits))
                }
                BinarySource::Value {
                    register,
                    ty: Type::F64,
                    ..
                } if operation.source_stack().is_none() => {
                    let src_bits = self.scratch.take()?;
                    jit!(self.writer(); fmov X(src_bits.index()), D(register.index()))?;
                    Some(HelperArgument::Register(src_bits))
                }
                BinarySource::Integer(reg) => Some(HelperArgument::Register(reg)),
                _ => None,
            };
            let descriptor = u64::from(operation.target().get())
                | (kind_bits << 3)
                | (u64::from(operation.is_reversed()) << 5)
                | (u64::from(operation.pop_count().get()) << 6)
                | (src_kind << 8)
                | (src_st << 10)
                | (u64::from(self.emitter.config.tracks_x87_exception_status()) << 13);
            emit_x87_helper_with_free_gprs(
                self.writer(),
                call_clobbers,
                free_gprs,
                state,
                helper,
                [
                    arg0,
                    Some(HelperArgument::Immediate {
                        scratch: desc_reg,
                        value: descriptor,
                    }),
                ],
            )?;
            self.scratch.restore(free_gprs);
            if let BinaryTarget::Value { result, .. } = target
                && self.needed(result)
            {
                let (register, spill) = self.output_vector(result)?;
                let idx_reg = self.scratch.take()?;
                let base_reg = self.scratch.take()?;
                let metadata_offset = i64::from(layout.metadata().get());
                let stack_offset = i64::from(layout.stack().get());
                let post_pop_target = operation
                    .target()
                    .get()
                    .wrapping_sub(operation.pop_count().get())
                    & 7;
                let writer = &mut self.emitter.writer;
                jit!(writer;
                    ldrb W(idx_reg.index()), [X(state.index()), #metadata_offset];
                    and W(idx_reg.index()), W(idx_reg.index()), #7
                )?;
                if post_pop_target != 0 {
                    let offset = i64::from(post_pop_target);
                    jit!(writer;
                        add W(idx_reg.index()), W(idx_reg.index()), #offset;
                        and W(idx_reg.index()), W(idx_reg.index()), #7
                    )?;
                }
                jit!(writer;
                    add X(base_reg.index()), X(state.index()), #stack_offset;
                    ldr D(register.index()), [X(base_reg.index()), X(idx_reg.index()), lsl #3]
                )?;
                self.finish_vector(register, spill)?;
            }
            return Ok(());
        }
        let converted = match source {
            BinarySource::Value { ty: Type::F64, .. } => None,
            BinarySource::Value { ty: Type::F32, .. } | BinarySource::Integer(_) => {
                Some(self.vector_scratch.take()?)
            }
            BinarySource::Value { ty, .. } => return Err(CompileError::UnsupportedType(ty)),
        };
        let target_register = match target {
            BinaryTarget::Stack => None,
            BinaryTarget::Value { register, .. } => Some(register),
        };
        let output_value = match target {
            BinaryTarget::Value { result, .. } if self.needed(result) => {
                Some(self.output_vector(result)?)
            }
            BinaryTarget::Stack | BinaryTarget::Value { .. } => None,
        };
        let output = match output_value {
            Some((register, _)) => register,
            None => self.vector_scratch.take()?,
        };
        let track_exceptions = self.emitter.config.tracks_x87_exception_status();
        let metadata = self.scratch.take()?;
        let index = self.scratch.take()?;
        let base = self.scratch.take()?;
        let fp_status = track_exceptions.then(|| self.scratch.take()).transpose()?;
        let state = self.emitter.config.state_base;
        let stack_offset = i64::from(layout.stack().get());
        let metadata_offset = i64::from(layout.metadata().get());
        let defer_write = operation.defers_write();
        let needs_metadata = matches!(target, BinaryTarget::Stack) || !defer_write;
        let writer = &mut self.emitter.writer;
        if needs_metadata {
            jit!(writer;
                ldr W(metadata.index()), [X(state.index()), #metadata_offset]
            )?;
        }
        if matches!(target, BinaryTarget::Stack) {
            jit!(writer;
                and W(index.index()), W(metadata.index()), #7
            )?;
            if operation.target() != X87StackIndex::TOP {
                let offset = i64::from(operation.target().get());
                jit!(writer;
                    add W(index.index()), W(index.index()), #offset;
                    and W(index.index()), W(index.index()), #7
                )?;
            }
            jit!(writer;
                add X(base.index()), X(state.index()), #stack_offset;
                ldr D(output.index()), [X(base.index()), X(index.index()), lsl #3];
                lsr W(base.index()), W(metadata.index()), W(index.index());
                ubfx W(base.index()), W(base.index()), #8, #1
            )?;
        } else {
            let target_register = target_register
                .unwrap_or_else(|| unreachable!("explicit x87 target has a register"));
            if output != target_register {
                jit!(writer; fmov D(output.index()), D(target_register.index()))?;
            }
            jit!(writer; mov W(base.index()), #1)?;
            if let BinaryTarget::Value {
                valid: Some(valid), ..
            } = target
            {
                jit!(writer; and W(base.index()), W(base.index()), W(valid.index()))?;
            }
        }
        if let BinarySource::Value {
            valid: Some(valid), ..
        } = source
        {
            jit!(writer; and W(base.index()), W(base.index()), W(valid.index()))?;
        }
        jit!(writer; eor W(base.index()), W(base.index()), #1)?;
        // FPSR carries pending SIMD exceptions even when x87 status
        // tracking is disabled. Keep x87 arithmetic in a separate domain.
        jit!(writer; mrs X(index.index()), S3_3_C4_C4_1)?;
        if let Some(fp_status) = fp_status {
            jit!(writer;
                bic W(fp_status.index()), W(index.index()), #0x1f;
                bic W(fp_status.index()), W(fp_status.index()), #0x80;
                msr S3_3_C4_C4_1, X(fp_status.index())
            )?;
        }
        let input = match (source, converted) {
            (
                BinarySource::Value {
                    register,
                    ty: Type::F32,
                    ..
                },
                Some(converted),
            ) => {
                jit!(writer; fcvt D(converted.index()), S(register.index()))?;
                converted
            }
            (
                BinarySource::Value {
                    register,
                    ty: Type::F64,
                    ..
                },
                None,
            ) => register,
            (BinarySource::Integer(register), Some(converted)) => {
                jit!(writer; scvtf D(converted.index()), X(register.index()))?;
                converted
            }
            _ => unreachable!("x87 binary source reserved its conversion register"),
        };
        emit_binary(writer, operation, output, input)?;
        if let Some(fp_status) = fp_status {
            jit!(writer;
                mrs X(fp_status.index()), S3_3_C4_C4_1;
                msr S3_3_C4_C4_1, X(index.index())
            )?;
            let empty_result = writer.pos();
            writer.emit_word(enc::cbnz(0, u32::from(base.index()), 0))?;
            merge_x87_fpsr(writer, state, layout, fp_status, index)?;
            patch_relocation(writer, empty_result, writer.pos(), BranchRelocKind::Cbz19)?;
        } else {
            jit!(writer; msr S3_3_C4_C4_1, X(index.index()))?;
        }
        let valid_result = writer.pos();
        writer.emit_word(enc::cbz(0, u32::from(base.index()), 0))?;
        jit!(writer;
            mov X(base.index()), #0xfff8000000000000_u64;
            fmov D(output.index()), X(base.index());
            ldrh W(base.index()), [X(state.index()), #layout.status().get()];
            orr W(base.index()), W(base.index()), #1;
            orr W(base.index()), W(base.index()), #0x40;
            strh W(base.index()), [X(state.index()), #layout.status().get()]
        )?;
        patch_relocation(writer, valid_result, writer.pos(), BranchRelocKind::Cbz19)?;
        if !defer_write {
            jit!(writer;
                and W(index.index()), W(metadata.index()), #7
            )?;
            if operation.target() != X87StackIndex::TOP {
                let offset = i64::from(operation.target().get());
                jit!(writer;
                    add W(index.index()), W(index.index()), #offset;
                    and W(index.index()), W(index.index()), #7
                )?;
            }
            jit!(writer;
                mov W(base.index()), #1;
                lsl W(base.index()), W(base.index()), W(index.index());
                lsl W(base.index()), W(base.index()), #8;
                orr W(metadata.index()), W(metadata.index()), W(base.index());
                lsl W(base.index()), W(base.index()), #8;
                bic W(metadata.index()), W(metadata.index()), W(base.index());
                add X(base.index()), X(state.index()), #stack_offset;
                str D(output.index()), [X(base.index()), X(index.index()), lsl #3];
                str W(metadata.index()), [X(state.index()), #metadata_offset]
            )?;
            if operation.pop_count() != X87PopCount::None {
                emit_pop(
                    writer,
                    state,
                    layout,
                    operation.pop_count(),
                    false,
                    PopRegisters {
                        metadata,
                        work: base,
                    },
                )?;
            }
        }
        if let Some((register, spill)) = output_value {
            self.finish_vector(register, spill)?;
        }
        Ok(())
    }

    pub(super) fn x87_compare_stack<B: StateBindings>(
        &mut self,
        bindings: &B,
        result: ValueId,
    ) -> Result<(), CompileError> {
        let operation =
            X87CompareOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        self.compare_x87(
            bindings,
            operation.kind(),
            operation.pop_count(),
            CompareSource::Stack(operation.source()),
            result,
        )
    }

    pub(super) fn x87_compare_value<B: StateBindings>(
        &mut self,
        bindings: &B,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        let operation = X87CompareValueOp::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let ty = self.value_type(value)?;
        if !matches!(ty, Type::F32 | Type::F64) {
            return Err(CompileError::UnsupportedType(ty));
        }
        let value = self.input_vector(value)?;
        self.compare_x87(
            bindings,
            operation.kind(),
            operation.pop_count(),
            CompareSource::Value(value, ty),
            result,
        )
    }

    pub(super) fn x87_compare_integer<B: StateBindings>(
        &mut self,
        bindings: &B,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        let operation = X87CompareValueOp::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let value = self.input(value, Width::X64)?;
        self.compare_x87(
            bindings,
            operation.kind(),
            operation.pop_count(),
            CompareSource::Integer(value),
            result,
        )
    }

    fn compare_x87<B: StateBindings>(
        &mut self,
        bindings: &B,
        kind: FpCompareKind,
        pop_count: X87PopCount,
        source: CompareSource,
        result: ValueId,
    ) -> Result<(), CompileError> {
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        if self.emitter.config.preserves_extended_x87()
            && let Some(helper) = bindings.x87_helper(X87Helper::CompareExt80)
        {
            let call_clobbers = self.emitter.config.call_clobbers();
            let free_gprs = self.scratch.checkpoint();
            let state = self.emitter.config.state_base;
            let desc_reg = self.scratch.take()?;
            let (src_kind, src_st, arg0) = match source {
                CompareSource::Stack(st) => (0_u64, u64::from(st.get()), None),
                CompareSource::Value(reg, Type::F32) => {
                    let src_bits = self.scratch.take()?;
                    jit!(self.writer(); fmov W(src_bits.index()), S(reg.index()))?;
                    (1_u64, 0, Some(HelperArgument::Register(src_bits)))
                }
                CompareSource::Value(reg, Type::F64) => {
                    let src_bits = self.scratch.take()?;
                    jit!(self.writer(); fmov X(src_bits.index()), D(reg.index()))?;
                    (2_u64, 0, Some(HelperArgument::Register(src_bits)))
                }
                CompareSource::Integer(reg) => (3_u64, 0, Some(HelperArgument::Register(reg))),
                CompareSource::Value(_, ty) => return Err(CompileError::UnsupportedType(ty)),
            };
            let signaling = u64::from(matches!(kind, FpCompareKind::Signaling));
            let descriptor = src_st
                | (src_kind << 3)
                | (signaling << 5)
                | (u64::from(pop_count.get()) << 6)
                | (u64::from(self.emitter.config.tracks_x87_exception_status()) << 8)
                | (1_u64 << 9);
            emit_x87_helper_with_free_gprs(
                self.writer(),
                call_clobbers,
                free_gprs,
                state,
                helper,
                [
                    arg0,
                    Some(HelperArgument::Immediate {
                        scratch: desc_reg,
                        value: descriptor,
                    }),
                ],
            )?;
            self.scratch.restore(free_gprs);
            if self.needed(result) {
                let (dst, spill) = self.output(result)?;
                let arg0_slot = helper
                    .context_argument(0)
                    .ok_or(CompileError::MissingX87StateBinding)?;
                let arg0_offset = i64::from(arg0_slot.get());
                jit!(self.writer(); ldr W(dst.index()), [X(state.index()), #arg0_offset])?;
                self.finish(dst, spill)?;
            }
            return Ok(());
        }
        let lhs = self.vector_scratch.take()?;
        let rhs = match source {
            CompareSource::Stack(X87StackIndex::TOP) => lhs,
            CompareSource::Stack(_)
            | CompareSource::Value(_, Type::F32)
            | CompareSource::Integer(_) => self.vector_scratch.take()?,
            CompareSource::Value(register, Type::F64) => register,
            CompareSource::Value(_, ty) => return Err(CompileError::UnsupportedType(ty)),
        };
        let metadata = self.scratch.take()?;
        let work = self.scratch.take()?;
        let invalid = self.scratch.take()?;
        let output = if self.needed(result) {
            Some(self.output(result)?)
        } else {
            None
        };
        let conditions = match output {
            Some((register, _)) => register,
            None => self.scratch.take()?,
        };
        let track_exceptions = self.emitter.config.tracks_x87_exception_status();
        let state = self.emitter.config.state_base;
        let stack_offset = i64::from(layout.stack().get());
        let metadata_offset = i64::from(layout.metadata().get());
        {
            let writer = &mut self.emitter.writer;

            jit!(writer;
                ldr W(metadata.index()), [X(state.index()), #metadata_offset];
                and W(work.index()), W(metadata.index()), #7;
                lsl W(work.index()), W(work.index()), #3;
                add W(work.index()), W(work.index()), #stack_offset;
                ldr D(lhs.index()), [X(state.index()), X(work.index())]
            )?;
            match source {
                CompareSource::Stack(source) if source != X87StackIndex::TOP => {
                    let offset = i64::from(source.get());
                    jit!(writer;
                        and W(work.index()), W(metadata.index()), #7;
                        add W(work.index()), W(work.index()), #offset;
                        and W(work.index()), W(work.index()), #7;
                        lsl W(work.index()), W(work.index()), #3;
                        add W(work.index()), W(work.index()), #stack_offset;
                        ldr D(rhs.index()), [X(state.index()), X(work.index())]
                    )?;
                }
                CompareSource::Value(register, Type::F32) => {
                    if !self.emitter.config.preserves_extended_x87() && !track_exceptions {
                        jit!(writer;
                            mrs X(invalid.index()), S3_3_C4_C4_1;
                            fcvt D(rhs.index()), S(register.index());
                            msr S3_3_C4_C4_1, X(invalid.index())
                        )?;
                    } else {
                        let mxcsr_offset = match bindings.gpr(StateSlot::Mxcsr, Type::I32) {
                            Some(StateBinding::Memory(offset)) => Some(i64::from(offset.get())),
                            _ => None,
                        };
                        let check_daz =
                            self.emitter.config.features.contains(Aarch64Features::AFP);
                        convert_x87_f32(
                            writer,
                            state,
                            layout,
                            rhs,
                            register,
                            X87ConvertRegisters {
                                saved_fpsr: conditions,
                                saved_fpcr: invalid,
                                work,
                            },
                            track_exceptions,
                            mxcsr_offset,
                            check_daz,
                        )?;
                    }
                }
                CompareSource::Integer(register) => {
                    jit!(writer; scvtf D(rhs.index()), X(register.index()))?;
                }
                CompareSource::Stack(_) | CompareSource::Value(_, Type::F64) => {}
                CompareSource::Value(_, ty) => return Err(CompileError::UnsupportedType(ty)),
            }
            match source {
                CompareSource::Stack(source) if source != X87StackIndex::TOP => {
                    let offset = i64::from(source.get());
                    jit!(writer;
                        and W(work.index()), W(metadata.index()), #7;
                        lsr W(conditions.index()), W(metadata.index()), W(work.index());
                        ubfx W(conditions.index()), W(conditions.index()), #8, #1;
                        add W(work.index()), W(work.index()), #offset;
                        and W(work.index()), W(work.index()), #7;
                        lsr W(work.index()), W(metadata.index()), W(work.index());
                        ubfx W(work.index()), W(work.index()), #8, #1;
                        and W(work.index()), W(work.index()), W(conditions.index())
                    )?;
                }
                CompareSource::Stack(_)
                | CompareSource::Value(_, _)
                | CompareSource::Integer(_) => {
                    jit!(writer;
                        and W(work.index()), W(metadata.index()), #7;
                        lsr W(work.index()), W(metadata.index()), W(work.index());
                        ubfx W(work.index()), W(work.index()), #8, #1
                    )?;
                }
            }
            jit!(writer; eor W(work.index()), W(work.index()), #1)?;
            if track_exceptions {
                jit!(writer; mrs X(metadata.index()), S3_3_C4_C4_1)?;
                if kind == FpCompareKind::Quiet {
                    let cleared = writer.pos();
                    writer.emit_word(enc::tbz(0, 0, u32::from(metadata.index()), 0))?;
                    jit!(writer;
                        bic W(invalid.index()), W(metadata.index()), #1;
                        msr S3_3_C4_C4_1, X(invalid.index())
                    )?;
                    patch_relocation(writer, cleared, writer.pos(), BranchRelocKind::Tbz14)?;
                }
                match kind {
                    FpCompareKind::Quiet => jit!(writer; fcmp D(lhs.index()), D(rhs.index()))?,
                    FpCompareKind::Signaling => {
                        jit!(writer; fcmpe D(lhs.index()), D(rhs.index()))?
                    }
                }
                jit!(writer;
                    mrs X(invalid.index()), S3_3_C4_C4_1;
                    eor X(conditions.index()), X(invalid.index()), X(metadata.index())
                )?;
                let restored = writer.pos();
                writer.emit_word(enc::cbz(1, u32::from(conditions.index()), 0))?;
                jit!(writer; msr S3_3_C4_C4_1, X(metadata.index()))?;
                patch_relocation(writer, restored, writer.pos(), BranchRelocKind::Cbz19)?;
                if kind == FpCompareKind::Signaling {
                    jit!(writer; cset W(invalid.index()), vs)?;
                } else {
                    jit!(writer; ubfx W(invalid.index()), W(invalid.index()), #0, #1)?;
                }
                jit!(writer;
                    cset W(conditions.index()), lt;
                    cset W(metadata.index()), vs;
                    orr W(conditions.index()), W(conditions.index()), W(metadata.index()), lsl #2;
                    cset W(metadata.index()), eq;
                    orr W(metadata.index()), W(metadata.index()), W(conditions.index()), lsr #2;
                    orr W(conditions.index()), W(conditions.index()), W(metadata.index()), lsl #6;
                    mov W(metadata.index()), #0x45;
                    cmp W(work.index()), #0;
                    csel W(conditions.index()), W(metadata.index()), W(conditions.index()), ne
                )?;
                set_x87_exception(writer, state, layout, metadata, work, invalid)?;
            } else {
                jit!(writer;
                    mrs X(invalid.index()), S3_3_C4_C4_1;
                    fcmp D(lhs.index()), D(rhs.index());
                    msr S3_3_C4_C4_1, X(invalid.index());
                    cset W(conditions.index()), lt;
                    cset W(invalid.index()), vs;
                    orr W(conditions.index()), W(conditions.index()), W(invalid.index()), lsl #2;
                    cset W(metadata.index()), eq;
                    orr W(metadata.index()), W(metadata.index()), W(conditions.index()), lsr #2;
                    orr W(conditions.index()), W(conditions.index()), W(metadata.index()), lsl #6;
                    mov W(metadata.index()), #0x45;
                    cmp W(work.index()), #0;
                    csel W(conditions.index()), W(metadata.index()), W(conditions.index()), ne
                )?;
                if kind == FpCompareKind::Signaling {
                    jit!(writer; orr W(metadata.index()), W(work.index()), W(invalid.index()))?;
                    let no_status = writer.pos();
                    writer.emit_word(enc::cbz(0, u32::from(metadata.index()), 0))?;
                    jit!(writer;
                        ldrh W(invalid.index()), [X(state.index()), #layout.status().get()];
                        orr W(invalid.index()), W(invalid.index()), #1
                    )?;
                    let not_empty = writer.pos();
                    writer.emit_word(enc::cbz(0, u32::from(work.index()), 0))?;
                    jit!(writer; orr W(invalid.index()), W(invalid.index()), #0x40)?;
                    patch_relocation(writer, not_empty, writer.pos(), BranchRelocKind::Cbz19)?;
                    jit!(writer;
                        strh W(invalid.index()), [X(state.index()), #layout.status().get()]
                    )?;
                    patch_relocation(writer, no_status, writer.pos(), BranchRelocKind::Cbz19)?;
                } else {
                    let valid_compare = writer.pos();
                    writer.emit_word(enc::cbz(0, u32::from(work.index()), 0))?;
                    jit!(writer;
                        ldrh W(invalid.index()), [X(state.index()), #layout.status().get()];
                        orr W(invalid.index()), W(invalid.index()), #1;
                        orr W(invalid.index()), W(invalid.index()), #0x40;
                        strh W(invalid.index()), [X(state.index()), #layout.status().get()]
                    )?;
                    patch_relocation(writer, valid_compare, writer.pos(), BranchRelocKind::Cbz19)?;
                }
            }
            if pop_count != X87PopCount::None {
                jit!(writer; ldr W(metadata.index()), [X(state.index()), #metadata_offset])?;
                emit_pop(
                    writer,
                    state,
                    layout,
                    pop_count,
                    false,
                    PopRegisters { metadata, work },
                )?;
            }
        }
        if let Some((dst, spill)) = output {
            self.finish(dst, spill)?;
        }
        Ok(())
    }

    pub(super) fn x87_set_condition<B: StateBindings>(
        &mut self,
        bindings: &B,
        flags: ValueId,
    ) -> Result<(), CompileError> {
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let flags = self.input(flags, Width::W32)?;
        let status = self.scratch.take()?;
        let work = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let status_offset = i64::from(layout.status().get());
        jit!(self.writer();
            ldrh W(status.index()), [X(state.index()), #status_offset];
            bfi W(status.index()), W(flags.index()), #8, #3;
            ubfx W(work.index()), W(flags.index()), #6, #1;
            bfi W(status.index()), W(work.index()), #14, #1;
            strh W(status.index()), [X(state.index()), #status_offset]
        )?;
        Ok(())
    }

    pub(super) fn x87_store_stack<B: StateBindings>(
        &mut self,
        bindings: &B,
    ) -> Result<(), CompileError> {
        let preserve_extended = self.emitter.config.preserves_extended_x87();
        let call_clobbers = self.emitter.config.call_clobbers();
        let operation =
            X87StoreOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let invalid = bindings
            .x87_helper(X87Helper::InvalidStackStore)
            .ok_or(CompileError::MissingX87StateBinding)?;
        let metadata = self.scratch.take()?;
        let index = self.scratch.take()?;
        let work = self.scratch.take()?;
        let source = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let metadata_offset = i64::from(layout.metadata().get());
        let writer = &mut self.emitter.writer;

        jit!(writer;
            ldr W(metadata.index()), [X(state.index()), #metadata_offset];
            and W(index.index()), W(metadata.index()), #7;
            lsr W(work.index()), W(metadata.index()), W(index.index())
        )?;
        let empty = writer.pos();
        writer.emit_word(enc::tbz(0, 8, u32::from(work.index()), 0))?;

        if operation.target() == X87StackIndex::TOP && operation.pop_count() != X87PopCount::None {
            emit_pop(
                writer,
                state,
                layout,
                operation.pop_count(),
                true,
                PopRegisters {
                    metadata,
                    work: index,
                },
            )?;
        } else {
            let value = self.vector_scratch.take()?;
            let stack_offset = i64::from(layout.stack().get());
            jit!(writer;
                add X(work.index()), X(state.index()), #stack_offset;
                ldr D(value.index()), [X(work.index()), X(index.index()), lsl #3]
            )?;
            if operation.target() != X87StackIndex::TOP {
                let offset = i64::from(operation.target().get());
                jit!(writer;
                    mov W(source.index()), W(index.index());
                    add W(index.index()), W(index.index()), #offset;
                    and W(index.index()), W(index.index()), #7;
                    str D(value.index()), [X(work.index()), X(index.index()), lsl #3];
                    mov W(work.index()), #1;
                    lsl W(work.index()), W(work.index()), W(index.index());
                    lsl W(work.index()), W(work.index()), #8;
                    orr W(metadata.index()), W(metadata.index()), W(work.index())
                )?;
                if preserve_extended {
                    jit!(writer;
                        lsr W(work.index()), W(metadata.index()), W(source.index());
                        ubfx W(work.index()), W(work.index()), #16, #1
                    )?;
                    let imprecise = writer.pos();
                    writer.emit_word(enc::cbz(0, u32::from(work.index()), 0))?;

                    let signif_offset = i64::from(layout.precise_signif().get());
                    let signexp_offset = i64::from(layout.precise_signexp().get());
                    jit!(writer;
                        mov W(work.index()), #1;
                        lsl W(work.index()), W(work.index()), W(index.index());
                        lsl W(work.index()), W(work.index()), #16;
                        orr W(metadata.index()), W(metadata.index()), W(work.index());
                        add X(work.index()), X(state.index()), #signif_offset;
                        ldr D(value.index()), [X(work.index()), X(source.index()), lsl #3];
                        str D(value.index()), [X(work.index()), X(index.index()), lsl #3];
                        add X(work.index()), X(state.index()), #signexp_offset;
                        add X(source.index()), X(work.index()), X(source.index()), lsl #1;
                        add X(index.index()), X(work.index()), X(index.index()), lsl #1;
                        ldrh W(work.index()), [X(source.index())];
                        strh W(work.index()), [X(index.index())];
                        str W(metadata.index()), [X(state.index()), #metadata_offset]
                    )?;
                    let sidecar_done = writer.pos();
                    writer.emit_word(enc::b(0))?;

                    patch_relocation(writer, imprecise, writer.pos(), BranchRelocKind::Cbz19)?;
                    let target = i64::from(operation.target().get());
                    jit!(writer;
                        and W(index.index()), W(metadata.index()), #7;
                        add W(index.index()), W(index.index()), #target;
                        and W(index.index()), W(index.index()), #7;
                        mov W(work.index()), #1;
                        lsl W(work.index()), W(work.index()), W(index.index());
                        lsl W(work.index()), W(work.index()), #16;
                        bic W(metadata.index()), W(metadata.index()), W(work.index());
                        str W(metadata.index()), [X(state.index()), #metadata_offset]
                    )?;
                    patch_relocation(writer, sidecar_done, writer.pos(), BranchRelocKind::B26)?;
                } else {
                    jit!(writer;
                        lsl W(work.index()), W(work.index()), #8;
                        bic W(metadata.index()), W(metadata.index()), W(work.index());
                        str W(metadata.index()), [X(state.index()), #metadata_offset]
                    )?;
                }
            }
            if operation.pop_count() != X87PopCount::None {
                emit_pop(
                    writer,
                    state,
                    layout,
                    operation.pop_count(),
                    true,
                    PopRegisters { metadata, work },
                )?;
            } else {
                emit_clear_c1(writer, state, layout, work)?;
            }
        }
        let done = writer.pos();
        writer.emit_word(enc::b(0))?;
        let cold = writer.pos();
        patch_relocation(writer, empty, cold, BranchRelocKind::Tbz14)?;
        if operation.empty_fault() == aarch64_ir::X87StackFault::Suppress {
            if operation.pop_count() != X87PopCount::None {
                emit_pop(
                    writer,
                    state,
                    layout,
                    operation.pop_count(),
                    true,
                    PopRegisters {
                        metadata,
                        work: index,
                    },
                )?;
            } else {
                emit_clear_c1(writer, state, layout, source)?;
            }
        } else {
            let argument =
                u64::from(operation.target().get()) | ((operation.pop_count() as u64) << 8);
            emit_x87_helper(
                writer,
                call_clobbers,
                state,
                invalid,
                [
                    None,
                    Some(HelperArgument::Immediate {
                        scratch: metadata,
                        value: argument,
                    }),
                ],
            )?;
        }
        patch_relocation(writer, done, writer.pos(), BranchRelocKind::B26)?;
        Ok(())
    }

    fn try_x87_store_f32_native(
        &mut self,
        layout: X87StateBinding,
        helper: HelperBinding,
        address: Gpr,
        pop_count: X87PopCount,
        order: MemoryOrder,
    ) -> Result<bool, CompileError> {
        if !self.emitter.config.tracks_x87_exception_status()
            && !self.emitter.config.preserves_extended_x87()
        {
            return self.try_x87_store_f32_fast(layout, helper, address, pop_count, order);
        }
        let [
            Some(metadata),
            Some(index),
            Some(work),
            Some(flags),
            Some(fpsr),
        ] = core::array::from_fn(|_| self.scratch.try_take())
        else {
            return Ok(false);
        };
        let [Some(value), Some(converted)] =
            core::array::from_fn(|_| self.vector_scratch.try_take())
        else {
            return Ok(false);
        };
        let state = self.emitter.config.state_base;
        let call_clobbers = self.emitter.config.call_clobbers();
        let metadata_offset = i64::from(layout.metadata().get());
        let stack_offset = i64::from(layout.stack().get());
        let control_offset = i64::from(layout.control().get());
        let status_offset = i64::from(layout.status().get());
        let writer = &mut self.emitter.writer;
        jit!(writer;
            mrs X(flags.index()), S3_3_C4_C2_0;
            ldr W(metadata.index()), [X(state.index()), #metadata_offset];
            and W(index.index()), W(metadata.index()), #7;
            lsr W(work.index()), W(metadata.index()), W(index.index())
        )?;
        let empty = writer.pos();
        writer.emit_word(enc::tbz(0, 8, u32::from(work.index()), 0))?;
        let precise = writer.pos();
        writer.emit_word(enc::tbnz(0, 16, u32::from(work.index()), 0))?;
        jit!(writer;
            ldrh W(work.index()), [X(state.index()), #control_offset];
            mov W(fpsr.index()), #0xc3f;
            and W(work.index()), W(work.index()), W(fpsr.index());
            cmp W(work.index()), #0x3f
        )?;
        let fcw = writer.pos();
        jit!(writer; b.ne 0_i64)?;
        jit!(writer;
            add X(work.index()), X(state.index()), #stack_offset;
            ldr D(value.index()), [X(work.index()), X(index.index()), lsl #3];
            fmov X(work.index()), D(value.index());
            lsl X(work.index()), X(work.index()), #1
        )?;
        let zero = writer.pos();
        writer.emit_word(enc::cbz(1, u32::from(work.index()), 0))?;
        jit!(writer;
            lsr X(work.index()), X(work.index()), #53;
            sub W(work.index()), W(work.index()), #0x381;
            cmp W(work.index()), #0xfc
        )?;
        let range = writer.pos();
        jit!(writer; b.hi 0_i64)?;
        patch_relocation(writer, zero, writer.pos(), BranchRelocKind::Cbz19)?;
        jit!(writer;
            fmov X(work.index()), D(value.index());
            and W(fpsr.index()), W(work.index()), #0x1fffffff
        )?;
        let exact = writer.pos();
        writer.emit_word(enc::cbz(0, u32::from(fpsr.index()), 0))?;
        jit!(writer; lsr X(index.index()), X(work.index()), #29)?;
        emit_constant(writer, Width::W32, fpsr, 0x40000000)?;
        jit!(writer;
            add W(index.index()), W(index.index()), W(fpsr.index());
            lsr X(fpsr.index()), X(work.index()), #63;
            bfi W(index.index()), W(fpsr.index()), #31, #1;
            and W(fpsr.index()), W(work.index()), #0x1fffffff;
            and W(work.index()), W(index.index()), #1;
            add W(work.index()), W(work.index()), W(fpsr.index())
        )?;
        emit_constant(writer, Width::W32, fpsr, 0x0fffffff)?;
        jit!(writer;
            add W(work.index()), W(work.index()), W(fpsr.index());
            lsr W(work.index()), W(work.index()), #29;
            add W(index.index()), W(index.index()), W(work.index());
            lsl W(work.index()), W(work.index()), #9;
            orr W(work.index()), W(work.index()), #0x20
        )?;
        let converted_value = writer.pos();
        writer.emit_word(enc::b(0))?;
        patch_relocation(writer, exact, writer.pos(), BranchRelocKind::Cbz19)?;
        jit!(writer;
            fcvt S(converted.index()), D(value.index());
            fmov W(index.index()), S(converted.index());
            mov W(work.index()), #0
        )?;
        patch_relocation(writer, converted_value, writer.pos(), BranchRelocKind::B26)?;
        jit!(writer; msr S3_3_C4_C2_0, X(flags.index()))?;
        let fault = match order {
            MemoryOrder::Relaxed => {
                let fault = u32::try_from(self.emitter.writer.pos())
                    .map_err(|_| CompileError::CodeTooLarge)?;
                jit!(self.writer(); str W(index.index()), [X(address.index())])?;
                fault
            }
            MemoryOrder::AcqRel if self.emitter.config.dynamic_unaligned_tso_patches => {
                let fault = u32::try_from(self.emitter.writer.pos())
                    .map_err(|_| CompileError::CodeTooLarge)?;
                if self.emitter.config.features.contains(Aarch64Features::RCPC2) {
                    jit!(self.writer(); stlur W(index.index()), [X(address.index()), #0])?;
                } else {
                    jit!(self.writer(); stlr W(index.index()), [X(address.index())])?;
                }
                if self.emitter.config.eager_tso_fallbacks {
                    let resume = u32::try_from(self.emitter.writer.pos())
                        .map_err(|_| CompileError::CodeTooLarge)?;
                    self.emitter
                        .metadata
                        .tso_patches
                        .push(CompiledTsoPatch::Store {
                            fault_word_offset: fault,
                            resume_word_offset: resume,
                            relaxed_word: enc::str_uoff(
                                0,
                                index.index().into(),
                                address.index().into(),
                                0,
                            ),
                        });
                }
                fault
            }
            MemoryOrder::AcqRel | MemoryOrder::Barriered => {
                jit!(self.writer(); dmb #0xb)?;
                let fault = u32::try_from(self.emitter.writer.pos())
                    .map_err(|_| CompileError::CodeTooLarge)?;
                jit!(self.writer(); str W(index.index()), [X(address.index())])?;
                fault
            }
        };
        let access = MemoryAccess::temporal(
            AccessSize::Dword,
            Alignment::Unknown,
            order,
            FaultMode::Guest,
            RestartMode::Source,
        )
        .map_err(|_| CompileError::InvalidInstruction(self.inst))?;
        self.record_memory(fault, MemoryAccessKind::Store, access)?;
        let writer = &mut self.emitter.writer;
        jit!(writer;
            ldrh W(index.index()), [X(state.index()), #status_offset];
            mov W(fpsr.index()), #0x8280;
            bic W(index.index()), W(index.index()), W(fpsr.index());
            bic W(index.index()), W(index.index()), #0x3800;
            and W(fpsr.index()), W(metadata.index()), #7;
            lsl W(fpsr.index()), W(fpsr.index()), #11;
            orr W(index.index()), W(index.index()), W(fpsr.index());
            orr W(index.index()), W(index.index()), W(work.index());
            strh W(index.index()), [X(state.index()), #status_offset]
        )?;
        if pop_count != X87PopCount::None {
            emit_pop(
                writer,
                state,
                layout,
                pop_count,
                false,
                PopRegisters {
                    metadata,
                    work: index,
                },
            )?;
        }
        let done = writer.pos();
        writer.emit_word(enc::b(0))?;
        let cold = writer.pos();
        for (branch, kind) in [
            (empty, BranchRelocKind::Tbz14),
            (precise, BranchRelocKind::Tbz14),
            (fcw, BranchRelocKind::BCond19),
            (range, BranchRelocKind::BCond19),
        ] {
            patch_relocation(writer, branch, cold, kind)?;
        }
        jit!(writer; msr S3_3_C4_C2_0, X(flags.index()))?;
        let probe_fault = u32::try_from(self.emitter.writer.pos())
            .map_err(|_| CompileError::CodeTooLarge)?;
        jit!(self.writer(); str WZR, [X(address.index())])?;
        let probe_access = MemoryAccess::temporal(
            AccessSize::Dword,
            Alignment::Unknown,
            MemoryOrder::Relaxed,
            FaultMode::Guest,
            RestartMode::Source,
        )
        .map_err(|_| CompileError::InvalidInstruction(self.inst))?;
        self.record_memory(probe_fault, MemoryAccessKind::Store, probe_access)?;
        emit_x87_helper(
            self.writer(),
            call_clobbers,
            state,
            helper,
            [Some(HelperArgument::Register(address)), None],
        )?;
        let end = self.emitter.writer.pos();
        patch_relocation(&mut self.emitter.writer, done, end, BranchRelocKind::B26)?;
        Ok(true)
    }

    fn try_x87_store_f32_fast(
        &mut self,
        layout: X87StateBinding,
        helper: HelperBinding,
        address: Gpr,
        pop_count: X87PopCount,
        order: MemoryOrder,
    ) -> Result<bool, CompileError> {
        let [Some(metadata), Some(index), Some(work)] =
            core::array::from_fn(|_| self.scratch.try_take())
        else {
            return Ok(false);
        };
        let [Some(value), Some(converted)] =
            core::array::from_fn(|_| self.vector_scratch.try_take())
        else {
            return Ok(false);
        };
        let state = self.emitter.config.state_base;
        let call_clobbers = self.emitter.config.call_clobbers();
        let metadata_offset = i64::from(layout.metadata().get());
        let stack_offset = i64::from(layout.stack().get());
        let control_offset = i64::from(layout.control().get());
        let writer = &mut self.emitter.writer;
        jit!(writer;
            ldr W(metadata.index()), [X(state.index()), #metadata_offset];
            and W(index.index()), W(metadata.index()), #7;
            lsr W(work.index()), W(metadata.index()), W(index.index())
        )?;
        let empty = writer.pos();
        writer.emit_word(enc::tbz(0, 8, u32::from(work.index()), 0))?;
        let precise = writer.pos();
        writer.emit_word(enc::tbnz(0, 16, u32::from(work.index()), 0))?;
        jit!(writer;
            ldrh W(work.index()), [X(state.index()), #control_offset];
            and W(work.index()), W(work.index()), #0xc00
        )?;
        let fcw = writer.pos();
        jit!(writer; cbnz W(work.index()), 0_i64)?;
        jit!(writer;
            add X(work.index()), X(state.index()), #stack_offset;
            ldr D(value.index()), [X(work.index()), X(index.index()), lsl #3];
            mrs X(work.index()), S3_3_C4_C4_1;
            fcvt S(converted.index()), D(value.index());
            msr S3_3_C4_C4_1, X(work.index())
        )?;
        let fault = match order {
            MemoryOrder::Relaxed => {
                let fault = u32::try_from(self.emitter.writer.pos())
                    .map_err(|_| CompileError::CodeTooLarge)?;
                jit!(self.writer(); str S(converted.index()), [X(address.index())])?;
                fault
            }
            MemoryOrder::AcqRel if self.emitter.config.dynamic_unaligned_tso_patches => {
                jit!(self.writer(); fmov W(index.index()), S(converted.index()))?;
                let fault = u32::try_from(self.emitter.writer.pos())
                    .map_err(|_| CompileError::CodeTooLarge)?;
                if self.emitter.config.features.contains(Aarch64Features::RCPC2) {
                    jit!(self.writer(); stlur W(index.index()), [X(address.index()), #0])?;
                } else {
                    jit!(self.writer(); stlr W(index.index()), [X(address.index())])?;
                }
                if self.emitter.config.eager_tso_fallbacks {
                    let resume = u32::try_from(self.emitter.writer.pos())
                        .map_err(|_| CompileError::CodeTooLarge)?;
                    self.emitter
                        .metadata
                        .tso_patches
                        .push(CompiledTsoPatch::Store {
                            fault_word_offset: fault,
                            resume_word_offset: resume,
                            relaxed_word: enc::str_uoff(
                                0,
                                index.index().into(),
                                address.index().into(),
                                0,
                            ),
                        });
                }
                fault
            }
            MemoryOrder::AcqRel | MemoryOrder::Barriered => {
                jit!(self.writer(); dmb 0xb_i64)?;
                let fault = u32::try_from(self.emitter.writer.pos())
                    .map_err(|_| CompileError::CodeTooLarge)?;
                jit!(self.writer(); str S(converted.index()), [X(address.index())])?;
                fault
            }
        };
        let store_access = MemoryAccess::temporal(
            AccessSize::Dword,
            Alignment::Unknown,
            order,
            FaultMode::Guest,
            RestartMode::Source,
        )
        .map_err(|_| CompileError::InvalidInstruction(self.inst))?;
        self.record_memory(fault, MemoryAccessKind::Store, store_access)?;
        let writer = &mut self.emitter.writer;
        if pop_count != X87PopCount::None {
            emit_pop(
                writer,
                state,
                layout,
                pop_count,
                true,
                PopRegisters {
                    metadata,
                    work: index,
                },
            )?;
        } else {
            emit_clear_c1(writer, state, layout, work)?;
        }
        let done = writer.pos();
        writer.emit_word(enc::b(0))?;
        let cold = writer.pos();
        patch_relocation(writer, empty, cold, BranchRelocKind::Tbz14)?;
        patch_relocation(writer, precise, cold, BranchRelocKind::Tbz14)?;
        patch_relocation(writer, fcw, cold, BranchRelocKind::Cbz19)?;
        let probe_fault = u32::try_from(self.emitter.writer.pos())
            .map_err(|_| CompileError::CodeTooLarge)?;
        jit!(self.writer(); str WZR, [X(address.index())])?;
        let probe_access = MemoryAccess::temporal(
            AccessSize::Dword,
            Alignment::Unknown,
            MemoryOrder::Relaxed,
            FaultMode::Guest,
            RestartMode::Source,
        )
        .map_err(|_| CompileError::InvalidInstruction(self.inst))?;
        self.record_memory(probe_fault, MemoryAccessKind::Store, probe_access)?;
        emit_x87_helper(
            self.writer(),
            call_clobbers,
            state,
            helper,
            [Some(HelperArgument::Register(address)), None],
        )?;
        let end = self.emitter.writer.pos();
        patch_relocation(&mut self.emitter.writer, done, end, BranchRelocKind::B26)?;
        Ok(true)
    }

    pub(super) fn x87_store_memory<B: StateBindings>(
        &mut self,
        bindings: &B,
        address: ValueId,
    ) -> Result<(), CompileError> {
        let call_clobbers = self.emitter.config.call_clobbers();
        let operation = X87FloatStoreOp::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let pop_count = operation.pop_count();
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let helper = bindings
            .x87_helper(X87Helper::StoreFloat {
                size: operation.size(),
                pop_count,
            })
            .ok_or(CompileError::MissingX87StateBinding)?;
        let width = match self.value_type(address)? {
            Type::I32 | Type::Address32 => Width::W32,
            Type::I64 | Type::Address64 => Width::X64,
            ty => return Err(CompileError::UnsupportedType(ty)),
        };
        let address = self.input(address, width)?;
        if operation.size() == AccessSize::Dword {
            if self.try_x87_store_f32_native(
                layout,
                helper,
                address,
                pop_count,
                operation.memory_order(),
            )? {
                return Ok(());
            }
            let probe_fault = u32::try_from(self.emitter.writer.pos())
                .map_err(|_| CompileError::CodeTooLarge)?;
            jit!(self.writer(); str WZR, [X(address.index())])?;
            let probe_access = MemoryAccess::temporal(
                AccessSize::Dword,
                Alignment::Unknown,
                MemoryOrder::Relaxed,
                FaultMode::Guest,
                RestartMode::Source,
            )
            .map_err(|_| CompileError::InvalidInstruction(self.inst))?;
            self.record_memory(probe_fault, MemoryAccessKind::Store, probe_access)?;
            let state = self.emitter.config.state_base;
            return emit_x87_helper(
                self.writer(),
                call_clobbers,
                state,
                helper,
                [Some(HelperArgument::Register(address)), None],
            );
        }
        let metadata = self.scratch.take()?;
        let index = self.scratch.take()?;
        let work = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let metadata_offset = i64::from(layout.metadata().get());
        let writer = &mut self.emitter.writer;
        jit!(writer;
            ldr W(metadata.index()), [X(state.index()), #metadata_offset];
            and W(index.index()), W(metadata.index()), #7;
            lsr W(work.index()), W(metadata.index()), W(index.index())
        )?;
        let empty = writer.pos();
        writer.emit_word(enc::tbz(0, 8, u32::from(work.index()), 0))?;
        let precise = writer.pos();
        writer.emit_word(enc::tbnz(0, 16, u32::from(work.index()), 0))?;

        if pop_count != X87PopCount::None {
            emit_pop(
                writer,
                state,
                layout,
                pop_count,
                true,
                PopRegisters { metadata, work },
            )?;
        } else {
            emit_clear_c1(writer, state, layout, work)?;
        }
        let done = writer.pos();
        writer.emit_word(enc::b(0))?;

        let cold = writer.pos();
        patch_relocation(writer, empty, cold, BranchRelocKind::Tbz14)?;
        patch_relocation(writer, precise, cold, BranchRelocKind::Tbz14)?;
        emit_x87_helper(
            writer,
            call_clobbers,
            state,
            helper,
            [Some(HelperArgument::Register(address)), None],
        )?;
        patch_relocation(writer, done, writer.pos(), BranchRelocKind::B26)?;
        Ok(())
    }

    pub(super) fn x87_load_extended<B: StateBindings>(
        &mut self,
        bindings: &B,
        address: ValueId,
    ) -> Result<(), CompileError> {
        let call_clobbers = self.emitter.config.call_clobbers();
        let helper = bindings
            .x87_helper(X87Helper::LoadExtended)
            .ok_or(CompileError::MissingX87StateBinding)?;
        let width = match self.value_type(address)? {
            Type::I32 | Type::Address32 => Width::W32,
            Type::I64 | Type::Address64 => Width::X64,
            ty => return Err(CompileError::UnsupportedType(ty)),
        };
        let address = self.input(address, width)?;
        let state = self.emitter.config.state_base;
        let free_gprs = self.scratch.checkpoint();
        if let Some(layout) = bindings.x87()
            && let (Some(meta), Some(top), Some(sig), Some(exp)) = (
                self.scratch.try_take(),
                self.scratch.try_take(),
                self.scratch.try_take(),
                self.scratch.try_take(),
            )
        {
            let metadata_offset = i64::from(layout.metadata().get());
            let stack_offset = i64::from(layout.stack().get());
            let status_offset = i64::from(layout.status().get());
            let precise_signif_offset = i64::from(layout.precise_signif().get());
            let precise_signexp_offset = i64::from(layout.precise_signexp().get());
            let writer = &mut self.emitter.writer;

            jit!(writer;
                ldr W(meta.index()), [X(state.index()), #metadata_offset];
                sub W(top.index()), W(meta.index()), #1;
                and W(top.index()), W(top.index()), #7;
                lsr W(sig.index()), W(meta.index()), W(top.index())
            )?;
            let occupied = writer.pos();
            writer.emit_word(enc::tbnz(0, 8, u32::from(sig.index()), 0))?;

            jit!(writer;
                ldrh W(exp.index()), [X(address.index()), #8];
                and W(sig.index()), W(exp.index()), #0x7fff;
                sub W(sig.index()), W(sig.index()), #0x3000;
                sub W(sig.index()), W(sig.index()), #0xe00;
                lsr W(sig.index()), W(sig.index()), #10
            )?;
            let out_of_range = writer.pos();
            writer.emit_word(enc::cbnz(0, u32::from(sig.index()), 0))?;

            jit!(writer; ldr X(sig.index()), [X(address.index())])?;
            let unnormal = writer.pos();
            writer.emit_word(enc::tbz(1, 31, u32::from(sig.index()), 0))?;

            // Passed all guards! Save precise ext80 sidecar first, freeing meta after commit:
            emit_constant(writer, Width::W32, meta, 0x0001_0100)?;
            jit!(writer;
                lsl W(meta.index()), W(meta.index()), W(top.index());
                ldr W(sig.index()), [X(state.index()), #metadata_offset];
                bfi W(sig.index()), W(top.index()), #0, #8;
                orr W(meta.index()), W(sig.index()), W(meta.index());
                ldr X(sig.index()), [X(address.index())];
                str W(meta.index()), [X(state.index()), #metadata_offset];

                add X(meta.index()), X(state.index()), #precise_signif_offset;
                str X(sig.index()), [X(meta.index()), X(top.index()), lsl #3];
                add X(meta.index()), X(state.index()), #precise_signexp_offset;
                strh W(exp.index()), [X(meta.index()), X(top.index()), lsl #1];

                // Flagless exact RNE ext80 -> f64 (meta & sig are now scratch!):
                and X(meta.index()), X(sig.index()), #1;
                lsr X(sig.index()), X(sig.index()), #1;
                orr X(meta.index()), X(meta.index()), X(sig.index());
                ubfx X(sig.index()), X(meta.index()), #10, #1;
                add X(meta.index()), X(meta.index()), #0x1ff;
                add X(meta.index()), X(meta.index()), X(sig.index());
                lsr X(meta.index()), X(meta.index()), #10;

                and W(sig.index()), W(exp.index()), #0x7fff;
                sub W(sig.index()), W(sig.index()), #0x3000;
                sub W(sig.index()), W(sig.index()), #0xc01;
                lsl X(sig.index()), X(sig.index()), #52;
                add X(meta.index()), X(meta.index()), X(sig.index());
                and X(sig.index()), X(exp.index()), #0x8000;
                lsl X(sig.index()), X(sig.index()), #48;
                orr X(meta.index()), X(meta.index()), X(sig.index());

                add X(sig.index()), X(state.index()), #stack_offset;
                str X(meta.index()), [X(sig.index()), X(top.index()), lsl #3];

                ldrh W(sig.index()), [X(state.index()), #status_offset];
                mov W(exp.index()), #0xc5ff;
                and W(sig.index()), W(sig.index()), W(exp.index());
                lsl W(top.index()), W(top.index()), #11;
                orr W(sig.index()), W(sig.index()), W(top.index());
                strh W(sig.index()), [X(state.index()), #status_offset]
            )?;
            let done = writer.pos();
            writer.emit_word(enc::b(0))?;

            let cold = writer.pos();
            patch_relocation(writer, occupied, cold, BranchRelocKind::Tbz14)?;
            patch_relocation(writer, out_of_range, cold, BranchRelocKind::Cbz19)?;
            patch_relocation(writer, unnormal, cold, BranchRelocKind::Tbz14)?;
            emit_x87_helper_with_free_gprs(
                writer,
                call_clobbers,
                free_gprs,
                state,
                helper,
                [Some(HelperArgument::Register(address)), None],
            )?;
            patch_relocation(writer, done, writer.pos(), BranchRelocKind::B26)?;
            return Ok(());
        }
        emit_x87_helper_with_free_gprs(
            self.writer(),
            call_clobbers,
            free_gprs,
            state,
            helper,
            [Some(HelperArgument::Register(address)), None],
        )
    }

    pub(super) fn x87_store_extended<B: StateBindings>(
        &mut self,
        bindings: &B,
        address: ValueId,
    ) -> Result<(), CompileError> {
        let call_clobbers = self.emitter.config.call_clobbers();
        let helper = bindings
            .x87_helper(X87Helper::StoreExtended)
            .ok_or(CompileError::MissingX87StateBinding)?;
        let width = match self.value_type(address)? {
            Type::I32 | Type::Address32 => Width::W32,
            Type::I64 | Type::Address64 => Width::X64,
            ty => return Err(CompileError::UnsupportedType(ty)),
        };
        let address = self.input(address, width)?;
        let state = self.emitter.config.state_base;
        let free_gprs = self.scratch.checkpoint();
        if let Some(layout) = bindings.x87()
            && let (Some(meta), Some(top), Some(sig), Some(exp)) = (
                self.scratch.try_take(),
                self.scratch.try_take(),
                self.scratch.try_take(),
                self.scratch.try_take(),
            )
        {
            let metadata_offset = i64::from(layout.metadata().get());
            let precise_signif_offset = i64::from(layout.precise_signif().get());
            let precise_signexp_offset = i64::from(layout.precise_signexp().get());
            let writer = &mut self.emitter.writer;

            jit!(writer;
                ldr W(meta.index()), [X(state.index()), #metadata_offset];
                and W(top.index()), W(meta.index()), #7;
                lsr W(sig.index()), W(meta.index()), W(top.index())
            )?;
            let empty = writer.pos();
            writer.emit_word(enc::tbz(0, 8, u32::from(sig.index()), 0))?;
            let imprecise = writer.pos();
            writer.emit_word(enc::tbz(0, 16, u32::from(sig.index()), 0))?;

            jit!(writer;
                add X(sig.index()), X(state.index()), #precise_signif_offset;
                ldr X(sig.index()), [X(sig.index()), X(top.index()), lsl #3];
                add X(exp.index()), X(state.index()), #precise_signexp_offset;
                ldrh W(exp.index()), [X(exp.index()), X(top.index()), lsl #1];
                str X(sig.index()), [X(address.index())];
                strh W(exp.index()), [X(address.index()), #8]
            )?;
            emit_pop(
                writer,
                state,
                layout,
                X87PopCount::One,
                false,
                PopRegisters {
                    metadata: meta,
                    work: top,
                },
            )?;
            let done = writer.pos();
            writer.emit_word(enc::b(0))?;

            let cold = writer.pos();
            patch_relocation(writer, empty, cold, BranchRelocKind::Tbz14)?;
            patch_relocation(writer, imprecise, cold, BranchRelocKind::Tbz14)?;
            emit_x87_helper_with_free_gprs(
                writer,
                call_clobbers,
                free_gprs,
                state,
                helper,
                [Some(HelperArgument::Register(address)), None],
            )?;
            patch_relocation(writer, done, writer.pos(), BranchRelocKind::B26)?;
            return Ok(());
        }
        emit_x87_helper_with_free_gprs(
            self.writer(),
            call_clobbers,
            free_gprs,
            state,
            helper,
            [Some(HelperArgument::Register(address)), None],
        )
    }

    pub(super) fn x87_load_packed_bcd<B: StateBindings>(
        &mut self,
        bindings: &B,
        address: ValueId,
    ) -> Result<(), CompileError> {
        self.x87_extended_memory(bindings, address, X87Helper::LoadPackedBcd)
    }

    pub(super) fn x87_store_packed_bcd<B: StateBindings>(
        &mut self,
        bindings: &B,
        address: ValueId,
    ) -> Result<(), CompileError> {
        self.x87_extended_memory(bindings, address, X87Helper::StorePackedBcd)
    }

    pub(super) fn x87_load_environment<B: StateBindings>(
        &mut self,
        bindings: &B,
        address: ValueId,
        control: ValueId,
    ) -> Result<(), CompileError> {
        let call_clobbers = self.emitter.config.call_clobbers();
        let field_size =
            AccessSize::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        if !matches!(field_size, AccessSize::Word | AccessSize::Dword) {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let helper = bindings
            .x87_helper(X87Helper::LoadEnvironment { field_size })
            .ok_or(CompileError::MissingX87StateBinding)?;
        let width = match self.value_type(address)? {
            Type::I32 | Type::Address32 => Width::W32,
            Type::I64 | Type::Address64 => Width::X64,
            ty => return Err(CompileError::UnsupportedType(ty)),
        };
        let address = self.input(address, width)?;
        let state = self.emitter.config.state_base;
        emit_x87_helper(
            self.writer(),
            call_clobbers,
            state,
            helper,
            [Some(HelperArgument::Register(address)), None],
        )?;

        if !self.needed(control) {
            return Ok(());
        }
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let (dst, spill) = self.output(control)?;
        let offset = i64::from(layout.control().get());
        jit!(self.writer(); ldrh W(dst.index()), [X(state.index()), #offset])?;
        self.finish(dst, spill)
    }

    fn x87_extended_memory<B: StateBindings>(
        &mut self,
        bindings: &B,
        address: ValueId,
        operation: X87Helper,
    ) -> Result<(), CompileError> {
        let call_clobbers = self.emitter.config.call_clobbers();
        let helper = bindings
            .x87_helper(operation)
            .ok_or(CompileError::MissingX87StateBinding)?;
        let width = match self.value_type(address)? {
            Type::I32 | Type::Address32 => Width::W32,
            Type::I64 | Type::Address64 => Width::X64,
            ty => return Err(CompileError::UnsupportedType(ty)),
        };
        let address = self.input(address, width)?;
        let state = self.emitter.config.state_base;
        emit_x87_helper(
            self.writer(),
            call_clobbers,
            state,
            helper,
            [Some(HelperArgument::Register(address)), None],
        )
    }

    pub(super) fn x87_load_integer<B: StateBindings>(
        &mut self,
        bindings: &B,
        value: ValueId,
    ) -> Result<(), CompileError> {
        let preserve_extended = self.emitter.config.preserves_extended_x87();
        let call_clobbers = self.emitter.config.call_clobbers();
        let size =
            AccessSize::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        if !matches!(
            size,
            AccessSize::Word | AccessSize::Dword | AccessSize::Qword
        ) {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let value = self.input(value, Width::X64)?;
        let state = self.emitter.config.state_base;
        if size == AccessSize::Qword && preserve_extended {
            let helper = bindings
                .x87_helper(X87Helper::LoadInteger64)
                .ok_or(CompileError::MissingX87StateBinding)?;
            let free_gprs = self.scratch.checkpoint();
            return emit_x87_helper_with_free_gprs(
                self.writer(),
                call_clobbers,
                free_gprs,
                state,
                helper,
                [Some(HelperArgument::Register(value)), None],
            );
        }

        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let overflow = bindings
            .x87_helper(X87Helper::PushOverflow)
            .ok_or(CompileError::MissingX87StateBinding)?;
        let converted = self.vector_scratch.take()?;
        let registers = PushRegisters {
            metadata: self.scratch.take()?,
            top: self.scratch.take()?,
            work: self.scratch.take()?,
        };
        let metadata_offset = i64::from(layout.metadata().get());
        let writer = self.writer();
        jit!(writer;
            mrs X(registers.metadata.index()), S3_3_C4_C4_1;
            scvtf D(converted.index()), X(value.index());
            msr S3_3_C4_C4_1, X(registers.metadata.index());
            ldr W(registers.metadata.index()), [X(state.index()), #metadata_offset];
            and W(registers.top.index()), W(registers.metadata.index()), #7
        )?;
        emit_push(
            writer,
            call_clobbers,
            state,
            layout,
            converted,
            registers,
            None,
            None,
            overflow,
        )
    }

    pub(super) fn x87_store_integer<B: StateBindings>(
        &mut self,
        bindings: &B,
        address: ValueId,
    ) -> Result<(), CompileError> {
        let call_clobbers = self.emitter.config.call_clobbers();
        let operation = X87IntegerStoreOp::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let helper = bindings
            .x87_helper(X87Helper::StoreInteger)
            .ok_or(CompileError::MissingX87StateBinding)?;
        let width = match self.value_type(address)? {
            Type::I32 | Type::Address32 => Width::W32,
            Type::I64 | Type::Address64 => Width::X64,
            ty => return Err(CompileError::UnsupportedType(ty)),
        };
        let address = self.input(address, width)?;
        let argument = u64::from(operation.size().bytes())
            | (u64::from(operation.pops()) << 8)
            | (u64::from(operation.truncates()) << 9);
        let argument_register = self.scratch.take()?;
        let free_gprs = self.scratch.checkpoint().with(argument_register);
        let state = self.emitter.config.state_base;
        emit_x87_helper_with_free_gprs(
            self.writer(),
            call_clobbers,
            free_gprs,
            state,
            helper,
            [
                Some(HelperArgument::Register(address)),
                Some(HelperArgument::Immediate {
                    scratch: argument_register,
                    value: argument,
                }),
            ],
        )
    }

    pub(super) fn x87_stack<B: StateBindings>(&mut self, bindings: &B) -> Result<(), CompileError> {
        let operation =
            X87StackOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        match operation.action() {
            X87StackAction::Exchange => self.x87_exchange(bindings, operation.index()),
            X87StackAction::Free | X87StackAction::FreePop => self.x87_free(bindings, operation),
            X87StackAction::Increment | X87StackAction::Decrement => {
                self.x87_adjust_top(bindings, operation.action())
            }
        }
    }

    fn x87_exchange<B: StateBindings>(
        &mut self,
        bindings: &B,
        target: X87StackIndex,
    ) -> Result<(), CompileError> {
        let preserve_extended = self.emitter.config.preserves_extended_x87();
        let call_clobbers = self.emitter.config.call_clobbers();
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let helper = bindings
            .x87_helper(X87Helper::InvalidExchange)
            .ok_or(CompileError::MissingX87StateBinding)?;
        let metadata = self.scratch.take()?;
        let lhs = self.scratch.take()?;
        let rhs = self.scratch.take()?;
        let work = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let metadata_offset = i64::from(layout.metadata().get());
        let writer = &mut self.emitter.writer;

        jit!(writer;
            ldr W(metadata.index()), [X(state.index()), #metadata_offset];
            and W(lhs.index()), W(metadata.index()), #7
        )?;
        let mut invalid = [None; 2];
        jit!(writer; lsr W(work.index()), W(metadata.index()), W(lhs.index()))?;
        invalid[0] = Some(writer.pos());
        writer.emit_word(enc::tbz(0, 8, u32::from(work.index()), 0))?;
        if target == X87StackIndex::TOP {
        } else {
            let offset = i64::from(target.get());
            jit!(writer;
                add W(rhs.index()), W(lhs.index()), #offset;
                and W(rhs.index()), W(rhs.index()), #7;
                lsr W(work.index()), W(metadata.index()), W(rhs.index())
            )?;
            invalid[1] = Some(writer.pos());
            writer.emit_word(enc::tbz(0, 8, u32::from(work.index()), 0))?;
        }

        if target != X87StackIndex::TOP {
            let left_value = self.vector_scratch.take()?;
            let right_value = self.vector_scratch.take()?;
            let target_offset = i64::from(target.get());
            let stack_offset = i64::from(layout.stack().get());
            jit!(writer;
                add X(work.index()), X(state.index()), #stack_offset;
                ldr D(left_value.index()), [X(work.index()), X(lhs.index()), lsl #3];
                ldr D(right_value.index()), [X(work.index()), X(rhs.index()), lsl #3];
                str D(right_value.index()), [X(work.index()), X(lhs.index()), lsl #3];
                str D(left_value.index()), [X(work.index()), X(rhs.index()), lsl #3]
            )?;
            if preserve_extended {
                let signif_offset = i64::from(layout.precise_signif().get());
                let signexp_offset = i64::from(layout.precise_signexp().get());
                jit!(writer;
                    add X(work.index()), X(state.index()), #signif_offset;
                    ldr D(left_value.index()), [X(work.index()), X(lhs.index()), lsl #3];
                    ldr D(right_value.index()), [X(work.index()), X(rhs.index()), lsl #3];
                    str D(right_value.index()), [X(work.index()), X(lhs.index()), lsl #3];
                    str D(left_value.index()), [X(work.index()), X(rhs.index()), lsl #3];

                    add X(work.index()), X(state.index()), #signexp_offset;
                    add X(lhs.index()), X(work.index()), X(lhs.index()), lsl #1;
                    add X(rhs.index()), X(work.index()), X(rhs.index()), lsl #1;
                    ldrh W(work.index()), [X(lhs.index())];
                    ldrh W(metadata.index()), [X(rhs.index())];
                    strh W(metadata.index()), [X(lhs.index())];
                    strh W(work.index()), [X(rhs.index())];

                    ldr W(metadata.index()), [X(state.index()), #metadata_offset];
                    and W(lhs.index()), W(metadata.index()), #7;
                    add W(rhs.index()), W(lhs.index()), #target_offset;
                    and W(rhs.index()), W(rhs.index()), #7;
                    lsr W(work.index()), W(metadata.index()), W(lhs.index());
                    lsr W(lhs.index()), W(metadata.index()), W(rhs.index());
                    eor W(work.index()), W(work.index()), W(lhs.index());
                    ubfx W(work.index()), W(work.index()), #16, #1;
                    lsl W(lhs.index()), W(work.index()), W(rhs.index());
                    lsl W(lhs.index()), W(lhs.index()), #16;
                    eor W(metadata.index()), W(metadata.index()), W(lhs.index());
                    sub W(rhs.index()), W(rhs.index()), #target_offset;
                    and W(rhs.index()), W(rhs.index()), #7;
                    lsl W(work.index()), W(work.index()), W(rhs.index());
                    lsl W(work.index()), W(work.index()), #16;
                    eor W(metadata.index()), W(metadata.index()), W(work.index());
                    str W(metadata.index()), [X(state.index()), #metadata_offset]
                )?;
            } else {
                jit!(writer;
                    mov W(work.index()), #1;
                    lsl W(lhs.index()), W(work.index()), W(lhs.index());
                    lsl W(rhs.index()), W(work.index()), W(rhs.index());
                    orr W(work.index()), W(lhs.index()), W(rhs.index());
                    lsl W(work.index()), W(work.index()), #16;
                    bic W(metadata.index()), W(metadata.index()), W(work.index());
                    str W(metadata.index()), [X(state.index()), #metadata_offset]
                )?;
            }
        }
        emit_clear_c1(writer, state, layout, work)?;
        let done = writer.pos();
        writer.emit_word(enc::b(0))?;
        let cold = writer.pos();
        for branch in invalid.into_iter().flatten() {
            patch_relocation(writer, branch, cold, BranchRelocKind::Tbz14)?;
        }
        emit_x87_helper(
            writer,
            call_clobbers,
            state,
            helper,
            [
                None,
                Some(HelperArgument::Immediate {
                    scratch: metadata,
                    value: target.get().into(),
                }),
            ],
        )?;
        patch_relocation(writer, done, writer.pos(), BranchRelocKind::B26)?;
        Ok(())
    }

    fn x87_free<B: StateBindings>(
        &mut self,
        bindings: &B,
        operation: X87StackOp,
    ) -> Result<(), CompileError> {
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let metadata = self.scratch.take()?;
        let index = self.scratch.take()?;
        let work = self.scratch.take()?;
        let status = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let metadata_offset = i64::from(layout.metadata().get());
        let status_offset = i64::from(layout.status().get());
        let offset = i64::from(operation.index().get());
        let writer = &mut self.emitter.writer;
        jit!(writer;
            ldr W(metadata.index()), [X(state.index()), #metadata_offset];
            and W(index.index()), W(metadata.index()), #7;
            add W(work.index()), W(index.index()), #offset;
            and W(work.index()), W(work.index()), #7;
            mov W(status.index()), #1;
            lsl W(status.index()), W(status.index()), W(work.index())
        )?;
        if operation.action() == X87StackAction::FreePop {
            jit!(writer;
                mov W(work.index()), #1;
                lsl W(work.index()), W(work.index()), W(index.index());
                orr W(status.index()), W(status.index()), W(work.index())
            )?;
        }
        jit!(writer;
            lsl W(status.index()), W(status.index()), #8;
            bic W(metadata.index()), W(metadata.index()), W(status.index());
            lsl W(status.index()), W(status.index()), #8;
            bic W(metadata.index()), W(metadata.index()), W(status.index())
        )?;
        if operation.action() == X87StackAction::FreePop {
            jit!(writer;
                add W(index.index()), W(index.index()), #1;
                and W(index.index()), W(index.index()), #7;
                bfi W(metadata.index()), W(index.index()), #0, #8
            )?;
        }
        jit!(writer;
            str W(metadata.index()), [X(state.index()), #metadata_offset];
            ldrh W(status.index()), [X(state.index()), #status_offset]
        )?;
        if operation.action() == X87StackAction::FreePop {
            jit!(writer; bfi W(status.index()), W(index.index()), #11, #3)?;
        }
        jit!(writer;
            bic W(status.index()), W(status.index()), #0x200;
            strh W(status.index()), [X(state.index()), #status_offset]
        )?;
        Ok(())
    }

    fn x87_adjust_top<B: StateBindings>(
        &mut self,
        bindings: &B,
        action: X87StackAction,
    ) -> Result<(), CompileError> {
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let metadata = self.scratch.take()?;
        let top = self.scratch.take()?;
        let status = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let metadata_offset = i64::from(layout.metadata().get());
        let status_offset = i64::from(layout.status().get());
        let writer = &mut self.emitter.writer;
        jit!(writer;
            ldr W(metadata.index()), [X(state.index()), #metadata_offset];
            and W(top.index()), W(metadata.index()), #7
        )?;
        match action {
            X87StackAction::Increment => jit!(writer; add W(top.index()), W(top.index()), #1)?,
            X87StackAction::Decrement => jit!(writer; sub W(top.index()), W(top.index()), #1)?,
            X87StackAction::Exchange | X87StackAction::Free | X87StackAction::FreePop => {
                unreachable!()
            }
        }
        jit!(writer;
            and W(top.index()), W(top.index()), #7;
            bfi W(metadata.index()), W(top.index()), #0, #8;
            str W(metadata.index()), [X(state.index()), #metadata_offset];
            ldrh W(status.index()), [X(state.index()), #status_offset];
            bfi W(status.index()), W(top.index()), #11, #3;
            bic W(status.index()), W(status.index()), #0x200;
            strh W(status.index()), [X(state.index()), #status_offset]
        )?;
        Ok(())
    }

    pub(super) fn x87_clear_tags<B: StateBindings>(
        &mut self,
        bindings: &B,
    ) -> Result<(), CompileError> {
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let zero = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let metadata = i64::from(layout.metadata().get());
        jit!(self.writer();
            ldr W(zero.index()), [X(state.index()), #metadata];
            and W(zero.index()), W(zero.index()), #0xff;
            str W(zero.index()), [X(state.index()), #metadata]
        )?;
        Ok(())
    }

    pub(super) fn mmx_read<B: StateBindings>(
        &mut self,
        bindings: &B,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let register =
            MmxRegister::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let metadata = self.scratch.take()?;
        let (result, spill) = self.output(result)?;
        let state = self.emitter.config.state_base;
        let metadata_offset = i64::from(layout.metadata().get());
        let stack_offset = i64::from(layout.stack().get()) + i64::from(register.get()) * 8;
        emit_constant(
            &mut self.emitter.writer,
            Width::X64,
            result,
            -0x0008_0000_0000_0000_i64,
        )?;
        jit!(self.writer();
            ldr W(metadata.index()), [X(state.index()), #metadata_offset]
        )?;
        let empty = self.emitter.writer.pos();
        self.emitter.writer.emit_word(enc::tbz(
            0,
            u32::from(register.get() + 8),
            u32::from(metadata.index()),
            0,
        ))?;
        jit!(self.writer();
            ldr X(result.index()), [X(state.index()), #stack_offset]
        )?;
        let done = self.emitter.writer.pos();
        patch_relocation(self.writer(), empty, done, BranchRelocKind::Tbz14)?;
        self.finish(result, spill)
    }

    pub(super) fn mmx_write<B: StateBindings>(
        &mut self,
        bindings: &B,
        value: ValueId,
    ) -> Result<(), CompileError> {
        let register =
            MmxRegister::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let value = self.input(value, Width::X64)?;
        let metadata = self.scratch.take()?;
        let work = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let slot = i64::from(register.get());
        let stack_offset = i64::from(layout.stack().get()) + slot * 8;
        let metadata_offset = i64::from(layout.metadata().get());
        let significand_offset = i64::from(layout.precise_signif().get()) + slot * 8;
        let signexp_offset = i64::from(layout.precise_signexp().get()) + slot * 2;
        let valid = 1_i64 << register.get();
        jit!(self.writer();
            str X(value.index()), [X(state.index()), #stack_offset];
            str X(value.index()), [X(state.index()), #significand_offset];
            ldr W(metadata.index()), [X(state.index()), #metadata_offset];
            orr W(metadata.index()), W(metadata.index()), #0xff00;
            mov W(work.index()), #valid;
            bfi W(metadata.index()), W(work.index()), #16, #8;
            str W(metadata.index()), [X(state.index()), #metadata_offset];
            mov W(work.index()), #0xffff;
            strh W(work.index()), [X(state.index()), #signexp_offset]
        )?;
        Ok(())
    }

    pub(super) fn x87_read_stack<B: StateBindings>(
        &mut self,
        bindings: &B,
        value: ValueId,
        valid: ValueId,
    ) -> Result<(), CompileError> {
        let need_value = self.needed(value);
        let need_valid = self.needed(valid);
        if !need_value && !need_valid {
            return Ok(());
        }
        let source =
            X87StackIndex::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let output_value = need_value.then(|| self.output_vector(value)).transpose()?;
        let output_valid = need_valid.then(|| self.output(valid)).transpose()?;
        let metadata = self.scratch.take()?;
        let index = self.scratch.take()?;
        let base = need_value.then(|| self.scratch.take()).transpose()?;
        let state = self.emitter.config.state_base;
        let metadata_offset = i64::from(layout.metadata().get());
        let stack_offset = i64::from(layout.stack().get());
        jit!(self.writer();
            ldr W(metadata.index()), [X(state.index()), #metadata_offset];
            and W(index.index()), W(metadata.index()), #7
        )?;
        if source != X87StackIndex::TOP {
            let offset = i64::from(source.get());
            jit!(self.writer();
                add W(index.index()), W(index.index()), #offset;
                and W(index.index()), W(index.index()), #7
            )?;
        }
        if let Some((dst, _)) = output_value {
            let base = base.unwrap_or_else(|| unreachable!("value output reserved an address"));
            jit!(self.writer();
                add X(base.index()), X(state.index()), #stack_offset;
                ldr D(dst.index()), [X(base.index()), X(index.index()), lsl #3]
            )?;
        }
        let validity = output_valid.map(|(dst, _)| dst).or(base);
        if let Some(validity) = validity {
            jit!(self.writer();
                lsr W(validity.index()), W(metadata.index()), W(index.index());
                ubfx W(validity.index()), W(validity.index()), #8, #1
            )?;
            if let Some((dst, _)) = output_value {
                let present = self.writer().pos();
                self.writer()
                    .emit_word(enc::cbnz(0, u32::from(validity.index()), 0))?;
                let bits = base.unwrap_or_else(|| unreachable!("value output reserved an address"));
                jit!(self.writer();
                    mov X(bits.index()), #0xfff8000000000000_u64;
                    fmov D(dst.index()), X(bits.index())
                )?;
                let end = self.writer().pos();
                patch_relocation(self.writer(), present, end, BranchRelocKind::Cbz19)?;
            }
        }
        if let Some((dst, spill)) = output_value {
            self.finish_vector(dst, spill)?;
        }
        if let Some((dst, spill)) = output_valid {
            self.finish(dst, spill)?;
        }
        Ok(())
    }

    pub(super) fn x87_read_status<B: StateBindings>(
        &mut self,
        bindings: &B,
        result: ValueId,
        active: ValueId,
    ) -> Result<(), CompileError> {
        let need_result = self.needed(result);
        let need_active = self.needed(active);
        if !need_result && !need_active {
            return Ok(());
        }
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let result_output = need_result.then(|| self.output(result)).transpose()?;
        let active_output = need_active.then(|| self.output(active)).transpose()?;
        let dst = match result_output {
            Some((register, _)) => register,
            None => self.scratch.take()?,
        };
        let active = match active_output {
            Some((register, _)) => register,
            None => self.scratch.take()?,
        };
        let summary = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let status_offset = i64::from(layout.status().get());
        let control_offset = i64::from(layout.control().get());
        jit!(self.writer();
            ldrh W(dst.index()), [X(state.index()), #status_offset];
            ldrh W(summary.index()), [X(state.index()), #control_offset];
            bic W(active.index()), W(dst.index()), W(summary.index());
            and W(active.index()), W(active.index()), #0x3f;
            mov W(summary.index()), #0x8080;
            bic W(dst.index()), W(dst.index()), W(summary.index())
        )?;
        let inactive = self.writer().pos();
        self.writer()
            .emit_word(enc::cbz(0, u32::from(active.index()), 0))?;
        jit!(self.writer();
            orr W(dst.index()), W(dst.index()), W(summary.index())
        )?;
        let done = self.writer().pos();
        patch_relocation(self.writer(), inactive, done, BranchRelocKind::Cbz19)?;
        if let Some((dst, spill)) = result_output {
            self.finish(dst, spill)?;
        }
        if let Some((active, spill)) = active_output {
            self.finish(active, spill)?;
        }
        Ok(())
    }

    pub(super) fn x87_read_tag_word<B: StateBindings>(
        &mut self,
        bindings: &B,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let (dst, spill) = self.output(result)?;
        let slot = self.scratch.take()?;
        let meta = self.scratch.take()?;
        let tmp = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let metadata_offset = i64::from(layout.metadata().get());
        let stack_offset = i64::from(layout.stack().get());
        let signexp_offset = i64::from(layout.precise_signexp().get());
        let signif_offset = i64::from(layout.precise_signif().get());
        let writer = self.writer();
        jit!(writer;
            mov W(dst.index()), #0;
            mov W(slot.index()), #0;
            ldr W(meta.index()), [X(state.index()), #metadata_offset]
        )?;
        let lbl_loop = writer.pos();
        jit!(writer; lsr W(tmp.index()), W(meta.index()), W(slot.index()))?;
        let br_empty = writer.pos();
        writer.emit_word(enc::tbz(0, 8, u32::from(tmp.index()), 0))?;
        let br_precise = writer.pos();
        writer.emit_word(enc::tbnz(0, 16, u32::from(tmp.index()), 0))?;

        jit!(writer;
            add X(tmp.index()), X(state.index()), #stack_offset;
            ldr X(tmp.index()), [X(tmp.index()), X(slot.index()), lsl #3];
            lsl X(tmp.index()), X(tmp.index()), #1
        )?;
        let br_f64_zero = writer.pos();
        writer.emit_word(enc::cbz(1, u32::from(tmp.index()), 0))?;
        jit!(writer;
            lsr X(tmp.index()), X(tmp.index()), #53;
            add W(tmp.index()), W(tmp.index()), #1
        )?;
        let br_f64_special = writer.pos();
        writer.emit_word(enc::tbnz(0, 11, u32::from(tmp.index()), 0))?;
        let br_f64_valid = writer.pos();
        writer.emit_word(enc::b(0))?;

        let lbl_precise = writer.pos();
        patch_relocation(writer, br_precise, lbl_precise, BranchRelocKind::Tbz14)?;
        jit!(writer;
            add X(tmp.index()), X(state.index()), #signexp_offset;
            add X(tmp.index()), X(tmp.index()), X(slot.index()), lsl #1;
            ldrh W(tmp.index()), [X(tmp.index())];
            and W(tmp.index()), W(tmp.index()), #0x7fff
        )?;
        let br_p_exp0 = writer.pos();
        writer.emit_word(enc::cbz(0, u32::from(tmp.index()), 0))?;
        jit!(writer; add W(tmp.index()), W(tmp.index()), #1)?;
        let br_p_inf_nan = writer.pos();
        writer.emit_word(enc::tbnz(0, 15, u32::from(tmp.index()), 0))?;
        jit!(writer;
            add X(tmp.index()), X(state.index()), #signif_offset;
            ldr X(tmp.index()), [X(tmp.index()), X(slot.index()), lsl #3];
            lsr X(tmp.index()), X(tmp.index()), #63
        )?;
        let br_p_unnormal = writer.pos();
        writer.emit_word(enc::cbz(1, u32::from(tmp.index()), 0))?;
        let br_p_valid = writer.pos();
        writer.emit_word(enc::b(0))?;

        let lbl_p_exp0 = writer.pos();
        patch_relocation(writer, br_p_exp0, lbl_p_exp0, BranchRelocKind::Cbz19)?;
        jit!(writer;
            add X(tmp.index()), X(state.index()), #signif_offset;
            ldr X(tmp.index()), [X(tmp.index()), X(slot.index()), lsl #3]
        )?;
        let br_p_zero = writer.pos();
        writer.emit_word(enc::cbz(1, u32::from(tmp.index()), 0))?;
        let br_p_denorm = writer.pos();
        writer.emit_word(enc::b(0))?;

        let lbl_zero = writer.pos();
        patch_relocation(writer, br_f64_zero, lbl_zero, BranchRelocKind::Cbz19)?;
        patch_relocation(writer, br_p_zero, lbl_zero, BranchRelocKind::Cbz19)?;
        jit!(writer; mov W(tmp.index()), #1)?;
        let br_or_zero = writer.pos();
        writer.emit_word(enc::b(0))?;

        let lbl_special = writer.pos();
        patch_relocation(writer, br_f64_special, lbl_special, BranchRelocKind::Tbz14)?;
        patch_relocation(writer, br_p_inf_nan, lbl_special, BranchRelocKind::Tbz14)?;
        patch_relocation(writer, br_p_unnormal, lbl_special, BranchRelocKind::Cbz19)?;
        patch_relocation(writer, br_p_denorm, lbl_special, BranchRelocKind::B26)?;
        jit!(writer; mov W(tmp.index()), #2)?;
        let br_or_special = writer.pos();
        writer.emit_word(enc::b(0))?;

        let lbl_empty = writer.pos();
        patch_relocation(writer, br_empty, lbl_empty, BranchRelocKind::Tbz14)?;
        jit!(writer; mov W(tmp.index()), #3)?;

        let lbl_or_tag = writer.pos();
        patch_relocation(writer, br_or_zero, lbl_or_tag, BranchRelocKind::B26)?;
        patch_relocation(writer, br_or_special, lbl_or_tag, BranchRelocKind::B26)?;
        jit!(writer;
            lsl W(tmp.index()), W(tmp.index()), W(slot.index());
            lsl W(tmp.index()), W(tmp.index()), W(slot.index());
            orr W(dst.index()), W(dst.index()), W(tmp.index())
        )?;

        let lbl_next = writer.pos();
        patch_relocation(writer, br_f64_valid, lbl_next, BranchRelocKind::B26)?;
        patch_relocation(writer, br_p_valid, lbl_next, BranchRelocKind::B26)?;
        jit!(writer; add W(slot.index()), W(slot.index()), #1)?;
        let br_loop = writer.pos();
        writer.emit_word(enc::tbz(0, 3, u32::from(slot.index()), 0))?;
        patch_relocation(writer, br_loop, lbl_loop, BranchRelocKind::Tbz14)?;
        self.finish(dst, spill)
    }

    pub(super) fn x87_write_control<B: StateBindings>(
        &mut self,
        bindings: &B,
        value: ValueId,
    ) -> Result<(), CompileError> {
        let value = self.input(value, Width::W32)?;
        let StateBinding::Memory(offset) = bindings
            .gpr(aarch64_ir::StateSlot::X87Control, Type::I16)
            .ok_or(CompileError::MissingX87StateBinding)?
        else {
            return Err(CompileError::MissingX87StateBinding);
        };
        let state = self.emitter.config.state_base;
        let offset = i64::from(offset.get());
        jit!(self.writer(); strh W(value.index()), [X(state.index()), #offset])?;
        Ok(())
    }

    pub(super) fn x87_check_exceptions(&mut self, active: ValueId) -> Result<(), CompileError> {
        let active = self.input(active, Width::W32)?;
        let writer = self.writer();
        let skipped = writer.pos();
        jit!(writer; cbz W(active.index()), 0_i64)?;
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
            kind: CompiledFaultKind::X87FloatingPoint { active },
        });
        Ok(())
    }

    pub(super) fn x87_clear_exceptions<B: StateBindings>(
        &mut self,
        bindings: &B,
    ) -> Result<(), CompileError> {
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let status = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let offset = i64::from(layout.status().get());
        jit!(self.writer();
            ldrh W(status.index()), [X(state.index()), #offset];
            and W(status.index()), W(status.index()), #0x7f00;
            strh W(status.index()), [X(state.index()), #offset]
        )?;
        Ok(())
    }

    pub(super) fn x87_initialize<B: StateBindings>(
        &mut self,
        bindings: &B,
    ) -> Result<(), CompileError> {
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let state = self.emitter.config.state_base;
        let status = i64::from(layout.status().get());
        let metadata = i64::from(layout.metadata().get());
        jit!(self.writer();
            strh WZR, [X(state.index()), #status];
            str WZR, [X(state.index()), #metadata]
        )?;
        Ok(())
    }

    pub(super) fn x87_conditional_move<B: StateBindings>(
        &mut self,
        bindings: &B,
        condition: ValueId,
    ) -> Result<(), CompileError> {
        let preserve_extended = self.emitter.config.preserves_extended_x87();
        let call_clobbers = self.emitter.config.call_clobbers();
        let source =
            X87StackIndex::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let invalid = bindings
            .x87_helper(X87Helper::InvalidResult)
            .ok_or(CompileError::MissingX87StateBinding)?;
        let condition = self.input(condition, Width::W32)?;
        let metadata = self.scratch.take()?;
        let top = self.scratch.take()?;
        let index = self.scratch.take()?;
        let work = self.scratch.take()?;
        let value = self.vector_scratch.take()?;
        let state = self.emitter.config.state_base;
        let metadata_offset = i64::from(layout.metadata().get());
        let stack_offset = i64::from(layout.stack().get());
        let precise_signif_offset = i64::from(layout.precise_signif().get());
        let precise_signexp_offset = i64::from(layout.precise_signexp().get());
        let writer = self.writer();

        jit!(writer;
            ldr W(metadata.index()), [X(state.index()), #metadata_offset];
            and W(top.index()), W(metadata.index()), #7;
            lsr W(work.index()), W(metadata.index()), W(top.index())
        )?;
        let target_empty = writer.pos();
        writer.emit_word(enc::tbz(0, 8, u32::from(work.index()), 0))?;
        let source_offset = i64::from(source.get());
        jit!(writer;
            add W(index.index()), W(top.index()), #source_offset;
            and W(index.index()), W(index.index()), #7;
            lsr W(work.index()), W(metadata.index()), W(index.index())
        )?;
        let source_empty = writer.pos();
        writer.emit_word(enc::tbz(0, 8, u32::from(work.index()), 0))?;
        let not_selected = writer.pos();
        writer.emit_word(enc::cbz(0, u32::from(condition.index()), 0))?;
        let imprecise = preserve_extended
            .then(|| {
                let branch = writer.pos();
                writer
                    .emit_word(enc::tbz(0, 16, u32::from(work.index()), 0))
                    .map(|_| branch)
            })
            .transpose()?;
        if preserve_extended {
            jit!(writer;
                add X(work.index()), X(state.index()), #stack_offset;
                ldr D(value.index()), [X(work.index()), X(index.index()), lsl #3];
                str D(value.index()), [X(work.index()), X(top.index()), lsl #3];
                mov W(work.index()), #1;
                lsl W(work.index()), W(work.index()), W(top.index());
                lsl W(work.index()), W(work.index()), #16;
                orr W(metadata.index()), W(metadata.index()), W(work.index());
                str W(metadata.index()), [X(state.index()), #metadata_offset];
                add X(work.index()), X(state.index()), #precise_signif_offset;
                ldr D(value.index()), [X(work.index()), X(index.index()), lsl #3];
                str D(value.index()), [X(work.index()), X(top.index()), lsl #3];
                add X(work.index()), X(state.index()), #precise_signexp_offset;
                ldrh W(index.index()), [X(work.index()), X(index.index()), lsl #1];
                strh W(index.index()), [X(work.index()), X(top.index()), lsl #1]
            )?;
        }
        let copied = preserve_extended
            .then(|| {
                let branch = writer.pos();
                writer.emit_word(enc::b(0)).map(|_| branch)
            })
            .transpose()?;

        if let Some(imprecise) = imprecise {
            patch_relocation(writer, imprecise, writer.pos(), BranchRelocKind::Tbz14)?;
        }
        jit!(writer;
            add X(work.index()), X(state.index()), #stack_offset;
            ldr D(value.index()), [X(work.index()), X(index.index()), lsl #3];
            str D(value.index()), [X(work.index()), X(top.index()), lsl #3];
            mov W(work.index()), #1;
            lsl W(work.index()), W(work.index()), W(top.index());
            lsl W(work.index()), W(work.index()), #16;
            bic W(metadata.index()), W(metadata.index()), W(work.index());
            str W(metadata.index()), [X(state.index()), #metadata_offset]
        )?;
        let selected = writer.pos();
        writer.emit_word(enc::b(0))?;

        let cold = writer.pos();
        patch_relocation(writer, target_empty, cold, BranchRelocKind::Tbz14)?;
        patch_relocation(writer, source_empty, cold, BranchRelocKind::Tbz14)?;
        emit_x87_helper(
            writer,
            call_clobbers,
            state,
            invalid,
            [
                None,
                Some(HelperArgument::Immediate {
                    scratch: metadata,
                    value: 0,
                }),
            ],
        )?;
        let done = writer.pos();
        patch_relocation(writer, not_selected, done, BranchRelocKind::Cbz19)?;
        if let Some(copied) = copied {
            patch_relocation(writer, copied, done, BranchRelocKind::B26)?;
        }
        patch_relocation(writer, selected, done, BranchRelocKind::B26)?;
        Ok(())
    }

    pub(super) fn x87_complex<B: StateBindings>(
        &mut self,
        bindings: &B,
    ) -> Result<(), CompileError> {
        let call_clobbers = self.emitter.config.call_clobbers();
        let operation =
            X87ComplexOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let state = self.emitter.config.state_base;
        let free_gprs = self.scratch.checkpoint();
        if operation == X87ComplexOp::Examine
            && let Some(layout) = bindings.x87()
            && let (Some(meta), Some(bits), Some(cond), Some(tmp)) = (
                self.scratch.try_take(),
                self.scratch.try_take(),
                self.scratch.try_take(),
                self.scratch.try_take(),
            )
        {
            let metadata_offset = i64::from(layout.metadata().get());
            let stack_offset = i64::from(layout.stack().get());
            let signexp_offset = i64::from(layout.precise_signexp().get());
            let signif_offset = i64::from(layout.precise_signif().get());
            let status_offset = i64::from(layout.status().get());
            let writer = self.writer();
            jit!(writer;
                ldr W(meta.index()), [X(state.index()), #metadata_offset];
                and W(tmp.index()), W(meta.index()), #7;
                lsr W(meta.index()), W(meta.index()), W(tmp.index())
            )?;
            let br_empty = writer.pos();
            writer.emit_word(enc::tbz(0, 8, u32::from(meta.index()), 0))?;
            let br_precise = writer.pos();
            writer.emit_word(enc::tbnz(0, 16, u32::from(meta.index()), 0))?;

            jit!(writer;
                add X(bits.index()), X(state.index()), #stack_offset;
                ldr X(bits.index()), [X(bits.index()), X(tmp.index()), lsl #3];
                lsr X(cond.index()), X(bits.index()), #54;
                and W(cond.index()), W(cond.index()), #0x0200;
                lsl X(tmp.index()), X(bits.index()), #1
            )?;
            let br_zero = writer.pos();
            writer.emit_word(enc::cbz(1, u32::from(tmp.index()), 0))?;

            jit!(writer;
                asr X(meta.index()), X(tmp.index()), #53;
                add X(meta.index()), X(meta.index()), #1
            )?;
            let br_inf_nan = writer.pos();
            writer.emit_word(enc::cbz(1, u32::from(meta.index()), 0))?;

            jit!(writer; orr W(cond.index()), W(cond.index()), #0x0400)?;
            let br_done_norm = writer.pos();
            writer.emit_word(enc::b(0))?;

            let lbl_inf_nan = writer.pos();
            patch_relocation(writer, br_inf_nan, lbl_inf_nan, BranchRelocKind::Cbz19)?;
            jit!(writer; lsl X(tmp.index()), X(bits.index()), #12)?;
            let br_nan = writer.pos();
            writer.emit_word(enc::cbnz(1, u32::from(tmp.index()), 0))?;
            jit!(writer;
                mov W(meta.index()), #0x0500;
                orr W(cond.index()), W(cond.index()), W(meta.index())
            )?;
            let br_done_inf = writer.pos();
            writer.emit_word(enc::b(0))?;

            let lbl_precise = writer.pos();
            patch_relocation(writer, br_precise, lbl_precise, BranchRelocKind::Tbz14)?;
            jit!(writer;
                add X(bits.index()), X(state.index()), #signexp_offset;
                add X(bits.index()), X(bits.index()), X(tmp.index()), lsl #1;
                ldrh W(meta.index()), [X(bits.index())];
                add X(bits.index()), X(state.index()), #signif_offset;
                ldr X(bits.index()), [X(bits.index()), X(tmp.index()), lsl #3];
                lsr W(cond.index()), W(meta.index()), #6;
                and W(cond.index()), W(cond.index()), #0x0200;
                and W(meta.index()), W(meta.index()), #0x7fff
            )?;
            let br_p_exp0 = writer.pos();
            writer.emit_word(enc::cbz(0, u32::from(meta.index()), 0))?;
            jit!(writer; lsr X(tmp.index()), X(bits.index()), #63)?;
            let br_p_unsupported = writer.pos();
            writer.emit_word(enc::cbz(1, u32::from(tmp.index()), 0))?;
            jit!(writer; add W(meta.index()), W(meta.index()), #1)?;
            let br_p_inf_nan = writer.pos();
            writer.emit_word(enc::tbnz(0, 15, u32::from(meta.index()), 0))?;
            jit!(writer; orr W(cond.index()), W(cond.index()), #0x0400)?;
            let br_done_p_norm = writer.pos();
            writer.emit_word(enc::b(0))?;

            let lbl_p_exp0 = writer.pos();
            patch_relocation(writer, br_p_exp0, lbl_p_exp0, BranchRelocKind::Cbz19)?;
            let br_p_zero = writer.pos();
            writer.emit_word(enc::cbz(1, u32::from(bits.index()), 0))?;
            jit!(writer;
                mov W(tmp.index()), #0x4400;
                orr W(cond.index()), W(cond.index()), W(tmp.index())
            )?;
            let br_done_p_denorm = writer.pos();
            writer.emit_word(enc::b(0))?;

            let lbl_p_inf_nan = writer.pos();
            patch_relocation(writer, br_p_inf_nan, lbl_p_inf_nan, BranchRelocKind::Tbz14)?;
            jit!(writer; lsl X(tmp.index()), X(bits.index()), #1)?;
            let br_p_nan = writer.pos();
            writer.emit_word(enc::cbnz(1, u32::from(tmp.index()), 0))?;
            jit!(writer;
                mov W(meta.index()), #0x0500;
                orr W(cond.index()), W(cond.index()), W(meta.index())
            )?;
            let br_done_p_inf = writer.pos();
            writer.emit_word(enc::b(0))?;

            let lbl_nan = writer.pos();
            patch_relocation(writer, br_nan, lbl_nan, BranchRelocKind::Cbz19)?;
            patch_relocation(writer, br_p_nan, lbl_nan, BranchRelocKind::Cbz19)?;
            jit!(writer; orr W(cond.index()), W(cond.index()), #0x0100)?;
            let br_done_nan = writer.pos();
            writer.emit_word(enc::b(0))?;

            let lbl_zero = writer.pos();
            patch_relocation(writer, br_zero, lbl_zero, BranchRelocKind::Cbz19)?;
            patch_relocation(writer, br_p_zero, lbl_zero, BranchRelocKind::Cbz19)?;
            jit!(writer; orr W(cond.index()), W(cond.index()), #0x4000)?;
            let br_done_zero = writer.pos();
            writer.emit_word(enc::b(0))?;

            let lbl_empty = writer.pos();
            patch_relocation(writer, br_empty, lbl_empty, BranchRelocKind::Tbz14)?;
            jit!(writer; mov W(cond.index()), #0x4100)?;

            let lbl_write_sw = writer.pos();
            patch_relocation(writer, br_p_unsupported, lbl_write_sw, BranchRelocKind::Cbz19)?;
            for br in [
                br_done_norm,
                br_done_inf,
                br_done_p_norm,
                br_done_p_denorm,
                br_done_p_inf,
                br_done_nan,
                br_done_zero,
            ] {
                patch_relocation(writer, br, lbl_write_sw, BranchRelocKind::B26)?;
            }
            jit!(writer;
                ldrh W(tmp.index()), [X(state.index()), #status_offset];
                mov W(meta.index()), #0xb8ff;
                and W(tmp.index()), W(tmp.index()), W(meta.index());
                orr W(tmp.index()), W(tmp.index()), W(cond.index());
                strh W(tmp.index()), [X(state.index()), #status_offset]
            )?;
            return Ok(());
        }
        if operation == X87ComplexOp::SquareRoot
            && !self.emitter.config.preserves_extended_x87()
            && !self.emitter.config.tracks_x87_exception_status()
            && let Some(layout) = bindings.x87()
            && let Some(helper) = bindings.x87_helper(X87Helper::Complex(operation))
            && let (Some(meta), Some(top), Some(base), Some(tmp), Some(val)) = (
                self.scratch.try_take(),
                self.scratch.try_take(),
                self.scratch.try_take(),
                self.scratch.try_take(),
                self.vector_scratch.try_take(),
            )
        {
            let metadata_offset = i64::from(layout.metadata().get());
            let stack_offset = i64::from(layout.stack().get());
            let writer = self.writer();
            jit!(writer;
                ldr W(meta.index()), [X(state.index()), #metadata_offset];
                and W(top.index()), W(meta.index()), #7;
                lsr W(tmp.index()), W(meta.index()), W(top.index())
            )?;
            let empty = writer.pos();
            writer.emit_word(enc::tbz(0, 8, u32::from(tmp.index()), 0))?;
            let precise = writer.pos();
            writer.emit_word(enc::tbnz(0, 16, u32::from(tmp.index()), 0))?;
            jit!(writer;
                add X(base.index()), X(state.index()), #stack_offset;
                ldr D(val.index()), [X(base.index()), X(top.index()), lsl #3];
                fmov X(tmp.index()), D(val.index());
                lsl X(meta.index()), X(tmp.index()), #1
            )?;
            let zero = writer.pos();
            writer.emit_word(enc::cbz(1, u32::from(meta.index()), 0))?;
            let negative = writer.pos();
            writer.emit_word(enc::tbnz(1, 31, u32::from(tmp.index()), 0))?;
            patch_relocation(writer, zero, writer.pos(), BranchRelocKind::Cbz19)?;
            jit!(writer;
                mrs X(tmp.index()), S3_3_C4_C4_1;
                fsqrt D(val.index()), D(val.index());
                msr S3_3_C4_C4_1, X(tmp.index());
                str D(val.index()), [X(base.index()), X(top.index()), lsl #3]
            )?;
            emit_clear_c1(writer, state, layout, tmp)?;
            let done = writer.pos();
            writer.emit_word(enc::b(0))?;
            let cold = writer.pos();
            patch_relocation(writer, empty, cold, BranchRelocKind::Tbz14)?;
            patch_relocation(writer, precise, cold, BranchRelocKind::Tbz14)?;
            patch_relocation(writer, negative, cold, BranchRelocKind::Tbz14)?;
            emit_x87_helper_with_free_gprs(
                writer,
                call_clobbers,
                free_gprs,
                state,
                helper,
                [None; 2],
            )?;
            patch_relocation(writer, done, writer.pos(), BranchRelocKind::B26)?;
            return Ok(());
        }
        let helper = bindings
            .x87_helper(X87Helper::Complex(operation))
            .ok_or(CompileError::MissingX87StateBinding)?;
        emit_x87_helper_with_free_gprs(
            self.writer(),
            call_clobbers,
            free_gprs,
            state,
            helper,
            [None; 2],
        )
    }

    pub(super) fn x87_unary<B: StateBindings>(&mut self, bindings: &B) -> Result<(), CompileError> {
        let preserve_extended = self.emitter.config.preserves_extended_x87();
        let call_clobbers = self.emitter.config.call_clobbers();
        let operation =
            X87UnaryOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let invalid = bindings
            .x87_helper(X87Helper::InvalidResult)
            .ok_or(CompileError::MissingX87StateBinding)?;
        let metadata = self.scratch.take()?;
        let top = self.scratch.take()?;
        let base = self.scratch.take()?;
        let value = self.vector_scratch.take()?;
        let state = self.emitter.config.state_base;
        let metadata_offset = i64::from(layout.metadata().get());
        let stack_offset = i64::from(layout.stack().get());
        let precise_signexp_offset = i64::from(layout.precise_signexp().get());
        let writer = self.writer();

        jit!(writer;
            ldr W(metadata.index()), [X(state.index()), #metadata_offset];
            and W(top.index()), W(metadata.index()), #7;
            lsr W(base.index()), W(metadata.index()), W(top.index())
        )?;
        let empty = writer.pos();
        writer.emit_word(enc::tbz(0, 8, u32::from(base.index()), 0))?;

        jit!(writer;
            add X(base.index()), X(state.index()), #stack_offset;
            ldr D(value.index()), [X(base.index()), X(top.index()), lsl #3]
        )?;
        jit!(writer; fmov X(metadata.index()), D(value.index()))?;
        match operation {
            X87UnaryOp::Negate => {
                jit!(writer; eor X(metadata.index()), X(metadata.index()), #0x8000000000000000_u64)?
            }
            X87UnaryOp::Absolute => {
                jit!(writer; bic X(metadata.index()), X(metadata.index()), #0x8000000000000000_u64)?
            }
        }
        jit!(writer;
            fmov D(value.index()), X(metadata.index());
            str D(value.index()), [X(base.index()), X(top.index()), lsl #3]
        )?;
        if preserve_extended {
            jit!(writer;
                add X(base.index()), X(state.index()), #precise_signexp_offset;
                ldrh W(metadata.index()), [X(base.index()), X(top.index()), lsl #1]
            )?;
            match operation {
                X87UnaryOp::Negate => {
                    jit!(writer; eor W(metadata.index()), W(metadata.index()), #0x8000)?
                }
                X87UnaryOp::Absolute => {
                    jit!(writer; bic W(metadata.index()), W(metadata.index()), #0x8000)?
                }
            }
            jit!(writer;
                strh W(metadata.index()), [X(base.index()), X(top.index()), lsl #1]
            )?;
        } else {
            let metadata_offset = i64::from(layout.metadata().get());
            jit!(writer;
                ldr W(metadata.index()), [X(state.index()), #metadata_offset];
                mov W(base.index()), #1;
                lsl W(base.index()), W(base.index()), W(top.index());
                lsl W(base.index()), W(base.index()), #16;
                bic W(metadata.index()), W(metadata.index()), W(base.index());
                str W(metadata.index()), [X(state.index()), #metadata_offset]
            )?;
        }
        emit_clear_c1(writer, state, layout, metadata)?;
        let done = writer.pos();
        writer.emit_word(enc::b(0))?;

        let cold = writer.pos();
        patch_relocation(writer, empty, cold, BranchRelocKind::Tbz14)?;
        emit_x87_helper(
            writer,
            call_clobbers,
            state,
            invalid,
            [
                None,
                Some(HelperArgument::Immediate {
                    scratch: metadata,
                    value: 0,
                }),
            ],
        )?;
        patch_relocation(writer, done, writer.pos(), BranchRelocKind::B26)?;
        Ok(())
    }

    pub(super) fn x87_test<B: StateBindings>(
        &mut self,
        bindings: &B,
        result: ValueId,
    ) -> Result<(), CompileError> {
        let zero = self.vector_scratch.take()?;
        jit!(self.writer(); movi V(zero.index()).b16, #0)?;
        self.compare_x87(
            bindings,
            FpCompareKind::Signaling,
            X87PopCount::None,
            CompareSource::Value(zero, Type::F64),
            result,
        )?;
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let status = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        emit_clear_c1(self.writer(), state, layout, status)
    }

    pub(super) fn scalar_f64_binary(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let kind = X87BinaryKind::decode_u64(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let (dst, spill) = self.output_vector(result)?;
        let saved = self.scratch.take()?;
        let writer = self.writer();
        jit!(writer; mrs X(saved.index()), S3_3_C4_C4_1)?;
        match kind {
            X87BinaryKind::Add => {
                jit!(writer; fadd D(dst.index()), D(lhs.index()), D(rhs.index()))?
            }
            X87BinaryKind::Multiply => {
                jit!(writer; fmul D(dst.index()), D(lhs.index()), D(rhs.index()))?
            }
            X87BinaryKind::Subtract => {
                jit!(writer; fsub D(dst.index()), D(lhs.index()), D(rhs.index()))?
            }
            X87BinaryKind::Divide => {
                jit!(writer; fdiv D(dst.index()), D(lhs.index()), D(rhs.index()))?
            }
        }
        jit!(writer; msr S3_3_C4_C4_1, X(saved.index()))?;
        self.finish_vector(dst, spill)
    }

    pub(super) fn scalar_f64_unary(
        &mut self,
        input: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let operation = ScalarF64UnaryOp::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output_vector(result)?;
        let afp = self.emitter.config.features.contains(Aarch64Features::AFP);
        match operation {
            ScalarF64UnaryOp::Negate if afp => {
                let bits = self.scratch.take()?;
                let writer = self.writer();
                jit!(writer;
                    fmov X(bits.index()), D(input.index());
                    eor X(bits.index()), X(bits.index()), #0x8000000000000000_u64;
                    fmov D(dst.index()), X(bits.index())
                )?;
            }
            ScalarF64UnaryOp::Negate => {
                self.writer().emit_word(enc::fneg_scalar(
                    1,
                    u32::from(dst.index()),
                    u32::from(input.index()),
                ))?;
            }
            ScalarF64UnaryOp::Absolute if afp => {
                let bits = self.scratch.take()?;
                let writer = self.writer();
                jit!(writer;
                    fmov X(bits.index()), D(input.index());
                    bic X(bits.index()), X(bits.index()), #0x8000000000000000_u64;
                    fmov D(dst.index()), X(bits.index())
                )?;
            }
            ScalarF64UnaryOp::Absolute => {
                self.writer().emit_word(enc::fabs_scalar(
                    1,
                    u32::from(dst.index()),
                    u32::from(input.index()),
                ))?;
            }
            ScalarF64UnaryOp::Sqrt => {
                let saved = self.scratch.take()?;
                jit!(self.writer();
                    mrs X(saved.index()), S3_3_C4_C4_1;
                    fsqrt D(dst.index()), D(input.index());
                    msr S3_3_C4_C4_1, X(saved.index())
                )?;
            }
        }
        self.finish_vector(dst, spill)
    }

    pub(super) fn f32_to_f64(
        &mut self,
        input: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output_vector(result)?;
        let saved = self.scratch.take()?;
        jit!(self.writer();
            mrs X(saved.index()), S3_3_C4_C4_1;
            fcvt D(dst.index()), S(input.index());
            msr S3_3_C4_C4_1, X(saved.index())
        )?;
        self.finish_vector(dst, spill)
    }

    pub(super) fn f64_to_f32(
        &mut self,
        input: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output_vector(result)?;
        let saved = self.scratch.take()?;
        jit!(self.writer();
            mrs X(saved.index()), S3_3_C4_C4_1;
            fcvt S(dst.index()), D(input.index());
            msr S3_3_C4_C4_1, X(saved.index())
        )?;
        self.finish_vector(dst, spill)
    }

    pub(super) fn i64_to_f64(
        &mut self,
        input: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let input = self.input(input, Width::X64)?;
        let (dst, spill) = self.output_vector(result)?;
        let saved = self.scratch.take()?;
        jit!(self.writer();
            mrs X(saved.index()), S3_3_C4_C4_1;
            scvtf D(dst.index()), X(input.index());
            msr S3_3_C4_C4_1, X(saved.index())
        )?;
        self.finish_vector(dst, spill)
    }

    pub(super) fn scalar_f64_const(&mut self, result: ValueId) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let constant =
            X87Constant::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let (dst, spill) = self.output_vector(result)?;
        if constant == X87Constant::Zero {
            jit!(self.writer(); movi V(dst.index()).b16, #0)?;
        } else {
            let bits = self.scratch.take()?;
            let writer = self.writer();
            emit_constant(writer, Width::X64, bits, constant.f64_bits() as i64)?;
            jit!(writer; fmov D(dst.index()), X(bits.index()))?;
        }
        self.finish_vector(dst, spill)
    }

    pub(super) fn scalar_f64_compare<B: StateBindings>(
        &mut self,
        bindings: &B,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        let kind = FpCompareKind::decode(self.aux() as u8)
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let output = if self.needed(result) {
            Some(self.output(result)?)
        } else {
            None
        };
        let dst = match output {
            Some((register, _)) => register,
            None => self.scratch.take()?,
        };
        let tmp = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let layout = if kind == FpCompareKind::Signaling {
            Some(bindings.x87().ok_or(CompileError::MissingX87StateBinding)?)
        } else {
            None
        };
        let writer = &mut self.emitter.writer;
        jit!(writer;
            mrs X(tmp.index()), S3_3_C4_C4_1;
            fcmp D(lhs.index()), D(rhs.index());
            msr S3_3_C4_C4_1, X(tmp.index());
            cset W(dst.index()), lt;
            cset W(tmp.index()), vs;
            orr W(dst.index()), W(dst.index()), W(tmp.index()), lsl #2;
            cset W(tmp.index()), eq;
            orr W(tmp.index()), W(tmp.index()), W(dst.index()), lsr #2;
            orr W(dst.index()), W(dst.index()), W(tmp.index()), lsl #6
        )?;
        if let Some(layout) = layout {
            let status_offset = i64::from(layout.status().get());
            let ordered = writer.pos();
            writer.emit_word(enc::tbz(0, 2, u32::from(dst.index()), 0))?;
            jit!(writer;
                ldrh W(tmp.index()), [X(state.index()), #status_offset];
                orr W(tmp.index()), W(tmp.index()), #1;
                strh W(tmp.index()), [X(state.index()), #status_offset]
            )?;
            patch_relocation(writer, ordered, writer.pos(), BranchRelocKind::Tbz14)?;
        }
        if let Some((register, spill)) = output {
            self.finish(register, spill)?;
        }
        Ok(())
    }

    pub(super) fn scalar_f64_select(
        &mut self,
        condition: ValueId,
        taken: ValueId,
        skipped: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let condition = self.input(condition, Width::W32)?;
        let taken = self.input_vector(taken)?;
        let skipped = self.input_vector(skipped)?;
        let (dst, spill) = self.output_vector(result)?;
        jit!(self.writer();
            cmp W(condition.index()), #0;
            fcsel D(dst.index()), D(taken.index()), D(skipped.index()), ne
        )?;
        self.finish_vector(dst, spill)
    }

    pub(super) fn scalar_f64_to_int(
        &mut self,
        input: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let operation = ScalarF64ToIntOp::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let src = self.input_vector(input)?;
        let (dst, spill) = self.output(result)?;
        let tmp = self.scratch.take()?;
        let indef = self.scratch.take()?;
        let writer = self.writer();
        jit!(writer; mrs X(tmp.index()), S3_3_C4_C4_1)?;
        if operation.truncates() {
            writer.emit_word(enc::fcvtzs_scalar(
                1,
                1,
                u32::from(dst.index()),
                u32::from(src.index()),
            ))?;
        } else {
            writer.emit_word(enc::fcvtns_scalar(
                1,
                1,
                u32::from(dst.index()),
                u32::from(src.index()),
            ))?;
        }
        jit!(writer;
            fcmp D(src.index()), D(src.index());
            msr S3_3_C4_C4_1, X(tmp.index())
        )?;
        match operation.size() {
            AccessSize::Word => {
                jit!(writer; sxth X(tmp.index()), W(dst.index()))?;
                writer.emit_word(enc::ccmp_reg(
                    1,
                    u32::from(dst.index()),
                    u32::from(tmp.index()),
                    0,
                    7,
                ))?;
                jit!(writer;
                    mov W(indef.index()), #0x8000;
                    csel W(dst.index()), W(dst.index()), W(indef.index()), eq
                )?;
            }
            AccessSize::Dword => {
                jit!(writer; sxtw X(tmp.index()), W(dst.index()))?;
                writer.emit_word(enc::ccmp_reg(
                    1,
                    u32::from(dst.index()),
                    u32::from(tmp.index()),
                    0,
                    7,
                ))?;
                emit_constant(writer, Width::W32, indef, -0x8000_0000_i64)?;
                jit!(writer;
                    csel W(dst.index()), W(dst.index()), W(indef.index()), eq
                )?;
            }
            AccessSize::Qword => {
                emit_constant(writer, Width::X64, indef, i64::MIN)?;
                jit!(writer; add X(tmp.index()), X(dst.index()), #1)?;
                writer.emit_word(enc::ccmp_reg(
                    1,
                    u32::from(tmp.index()),
                    u32::from(indef.index()),
                    4,
                    7,
                ))?;
                jit!(writer;
                    csel X(dst.index()), X(indef.index()), X(dst.index()), eq
                )?;
            }
            _ => return Err(CompileError::InvalidInstruction(self.inst)),
        }
        self.finish(dst, spill)
    }

    pub(super) fn x87_window_guard<B: StateBindings>(
        &mut self,
        bindings: &B,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let guard = X87WindowGuardOp::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let (dst, spill) = self.output(result)?;
        let meta = self.scratch.take()?;
        let top = self.scratch.take()?;
        let work = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let metadata_offset = i64::from(layout.metadata().get());
        let control_offset = i64::from(layout.control().get());
        let push_mask = u64::from(guard.push_mask());
        let read_mask = u64::from(guard.read_mask());
        let combined_mask = push_mask | read_mask;
        let writer = &mut self.emitter.writer;
        if combined_mask != 0 {
            jit!(writer;
                ldr W(meta.index()), [X(state.index()), #metadata_offset];
                and W(top.index()), W(meta.index()), #7;
                ubfx W(dst.index()), W(meta.index()), #8, #8;
                orr W(dst.index()), W(dst.index()), W(dst.index()), lsl #8;
                lsr W(dst.index()), W(dst.index()), W(top.index());
                mov W(work.index()), #combined_mask;
                and W(dst.index()), W(dst.index()), W(work.index())
            )?;
            if read_mask != 0 {
                if guard.is_ext80() {
                    jit!(writer;
                        mov W(work.index()), #read_mask;
                        eor W(dst.index()), W(dst.index()), W(work.index())
                    )?;
                } else {
                    jit!(writer;
                        mov W(work.index()), #read_mask;
                        eor W(dst.index()), W(dst.index()), W(work.index());
                        ubfx W(meta.index()), W(meta.index()), #16, #8;
                        orr W(meta.index()), W(meta.index()), W(meta.index()), lsl #8;
                        lsr W(meta.index()), W(meta.index()), W(top.index());
                        and W(meta.index()), W(meta.index()), W(work.index());
                        orr W(dst.index()), W(dst.index()), W(meta.index())
                    )?;
                }
            }
        } else {
            jit!(writer; mov W(dst.index()), #0)?;
        }
        if guard.is_ext80() {
            jit!(writer;
                ldrh W(work.index()), [X(state.index()), #control_offset];
                and W(work.index()), W(work.index()), #0x0f00;
                eor W(work.index()), W(work.index()), #0x0300;
                orr W(dst.index()), W(dst.index()), W(work.index())
            )?;
        } else if guard.check_round_nearest() {
            jit!(writer;
                ldrh W(work.index()), [X(state.index()), #control_offset];
                and W(work.index()), W(work.index()), #0xc00;
                orr W(dst.index()), W(dst.index()), W(work.index())
            )?;
        }
        if guard.checks_mxcsr_rne()
            && let Some(StateBinding::Memory(mxcsr_offset)) =
                bindings.gpr(StateSlot::Mxcsr, Type::I32)
        {
            let mxcsr_off = i64::from(mxcsr_offset.get());
            emit_constant(writer, Width::W32, meta, 0xe040)?;
            jit!(writer;
                ldr W(work.index()), [X(state.index()), #mxcsr_off];
                and W(work.index()), W(work.index()), W(meta.index());
                orr W(dst.index()), W(dst.index()), W(work.index())
            )?;
        }
        self.finish(dst, spill)
    }

    pub(super) fn x87_read_relative<B: StateBindings>(
        &mut self,
        bindings: &B,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let rel =
            X87StackIndex::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let (dst, spill) = self.output_vector(result)?;
        let index = self.scratch.take()?;
        let base = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let metadata_offset = i64::from(layout.metadata().get());
        let stack_offset = i64::from(layout.stack().get());
        let writer = &mut self.emitter.writer;
        jit!(writer; ldrb W(index.index()), [X(state.index()), #metadata_offset])?;
        if rel != X87StackIndex::TOP {
            let offset = i64::from(rel.get());
            jit!(writer; add W(index.index()), W(index.index()), #offset)?;
        }
        jit!(writer;
            and W(index.index()), W(index.index()), #7;
            add X(base.index()), X(state.index()), #stack_offset;
            ldr D(dst.index()), [X(base.index()), X(index.index()), lsl #3]
        )?;
        self.finish_vector(dst, spill)
    }

    pub(super) fn x87_write_relative<B: StateBindings>(
        &mut self,
        bindings: &B,
        value: ValueId,
    ) -> Result<(), CompileError> {
        let rel =
            X87StackIndex::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let value = self.input_vector(value)?;
        let index = self.scratch.take()?;
        let base = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let metadata_offset = i64::from(layout.metadata().get());
        let stack_offset = i64::from(layout.stack().get());
        let writer = &mut self.emitter.writer;
        jit!(writer; ldrb W(index.index()), [X(state.index()), #metadata_offset])?;
        if rel != X87StackIndex::TOP {
            let offset = i64::from(rel.get());
            jit!(writer; add W(index.index()), W(index.index()), #offset)?;
        }
        jit!(writer;
            and W(index.index()), W(index.index()), #7;
            add X(base.index()), X(state.index()), #stack_offset;
            str D(value.index()), [X(base.index()), X(index.index()), lsl #3]
        )?;
        Ok(())
    }

    pub(super) fn x87_commit_meta<B: StateBindings>(
        &mut self,
        bindings: &B,
    ) -> Result<(), CompileError> {
        let meta_op = X87CommitMetaOp::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        if meta_op.is_noop() {
            return Ok(());
        }
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let state = self.emitter.config.state_base;
        let metadata_offset = i64::from(layout.metadata().get());
        let status_offset = i64::from(layout.status().get());
        let delta = meta_op.delta();
        let set_mask = meta_op.set_tag_mask();
        let set_precise_mask = meta_op.set_precise_mask();
        let clear_mask = meta_op.clear_tag_mask();
        let clear_c1 = meta_op.clears_c1();
        if delta == 0 && set_mask == 0 && set_precise_mask == 0 && clear_mask == 0 {
            let work = self.scratch.take()?;
            let writer = &mut self.emitter.writer;
            jit!(writer; ldrh W(work.index()), [X(state.index()), #status_offset])?;
            let skip = writer.pos();
            writer.emit_word(enc::tbz(0, 9, u32::from(work.index()), 0))?;
            jit!(writer;
                bic W(work.index()), W(work.index()), #0x200;
                strh W(work.index()), [X(state.index()), #status_offset]
            )?;
            patch_relocation(writer, skip, writer.pos(), BranchRelocKind::Tbz14)?;
            return Ok(());
        }
        let meta = self.scratch.take()?;
        let top = self.scratch.take()?;
        let work = self.scratch.take()?;
        let writer = &mut self.emitter.writer;
        jit!(writer;
            ldr W(meta.index()), [X(state.index()), #metadata_offset];
            and W(top.index()), W(meta.index()), #7
        )?;
        if set_mask != 0 {
            let mask_imm = u64::from(set_mask);
            jit!(writer;
                mov W(work.index()), #mask_imm;
                lsl W(work.index()), W(work.index()), W(top.index());
                orr W(work.index()), W(work.index()), W(work.index()), lsr #8;
                and W(work.index()), W(work.index()), #0xff;
                orr W(meta.index()), W(meta.index()), W(work.index()), lsl #8;
                bic W(meta.index()), W(meta.index()), W(work.index()), lsl #16
            )?;
        }
        if set_precise_mask != 0 {
            let mask_imm = u64::from(set_precise_mask);
            jit!(writer;
                mov W(work.index()), #mask_imm;
                lsl W(work.index()), W(work.index()), W(top.index());
                orr W(work.index()), W(work.index()), W(work.index()), lsr #8;
                and W(work.index()), W(work.index()), #0xff;
                orr W(meta.index()), W(meta.index()), W(work.index()), lsl #16
            )?;
        }
        if clear_mask != 0 {
            let mask_imm = u64::from(clear_mask);
            jit!(writer;
                mov W(work.index()), #mask_imm;
                lsl W(work.index()), W(work.index()), W(top.index());
                orr W(work.index()), W(work.index()), W(work.index()), lsr #8;
                and W(work.index()), W(work.index()), #0xff;
                bic W(meta.index()), W(meta.index()), W(work.index()), lsl #8;
                bic W(meta.index()), W(meta.index()), W(work.index()), lsl #16
            )?;
        }
        if delta != 0 {
            let delta_imm = i64::from(delta);
            jit!(writer;
                add W(top.index()), W(top.index()), #delta_imm;
                and W(top.index()), W(top.index()), #7;
                bfi W(meta.index()), W(top.index()), #0, #8
            )?;
        }
        jit!(writer; str W(meta.index()), [X(state.index()), #metadata_offset])?;
        if delta != 0 {
            jit!(writer;
                ldrh W(work.index()), [X(state.index()), #status_offset];
                bfi W(work.index()), W(top.index()), #11, #3
            )?;
            if clear_c1 {
                jit!(writer; bic W(work.index()), W(work.index()), #0x200)?;
            }
            jit!(writer; strh W(work.index()), [X(state.index()), #status_offset])?;
        } else if clear_c1 {
            jit!(writer; ldrh W(work.index()), [X(state.index()), #status_offset])?;
            let skip = writer.pos();
            writer.emit_word(enc::tbz(0, 9, u32::from(work.index()), 0))?;
            jit!(writer;
                bic W(work.index()), W(work.index()), #0x200;
                strh W(work.index()), [X(state.index()), #status_offset]
            )?;
            patch_relocation(writer, skip, writer.pos(), BranchRelocKind::Tbz14)?;
        }
        Ok(())
    }
}

fn emit_x87_helper(
    writer: &mut CodeWriter<'_>,
    call_clobbers: CallClobbers,
    state: Gpr,
    helper: HelperBinding,
    arguments: [Option<HelperArgument>; 2],
) -> Result<(), CompileError> {
    match emit_context_helper(writer, call_clobbers, state, helper, arguments) {
        Err(CompileError::InvalidStateRegisters) => Err(CompileError::MissingX87StateBinding),
        result => result,
    }
}

fn emit_x87_helper_with_free_gprs(
    writer: &mut CodeWriter<'_>,
    call_clobbers: CallClobbers,
    free_gprs: RegisterSet<GprClass>,
    state: Gpr,
    helper: HelperBinding,
    arguments: [Option<HelperArgument>; 2],
) -> Result<(), CompileError> {
    match emit_context_helper_with_free_gprs(
        writer,
        call_clobbers,
        free_gprs,
        state,
        helper,
        arguments,
    ) {
        Err(CompileError::InvalidStateRegisters) => Err(CompileError::MissingX87StateBinding),
        result => result,
    }
}

fn emit_clear_c1(
    writer: &mut CodeWriter<'_>,
    state: Gpr,
    layout: X87StateBinding,
    status: Gpr,
) -> Result<(), CompileError> {
    let offset = i64::from(layout.status().get());
    jit!(writer;
        ldrh W(status.index()), [X(state.index()), #offset];
        bic W(status.index()), W(status.index()), #0x200;
        strh W(status.index()), [X(state.index()), #offset]
    )?;
    Ok(())
}

fn emit_push(
    writer: &mut CodeWriter<'_>,
    call_clobbers: CallClobbers,
    state: Gpr,
    layout: X87StateBinding,
    value: VectorRegister,
    registers: PushRegisters,
    precise: Option<(X87Constant, Gpr)>,
    copy_precise_from: Option<Gpr>,
    overflow: HelperBinding,
) -> Result<(), CompileError> {
    debug_assert!(precise.is_none() || copy_precise_from.is_none());
    let metadata_offset = i64::from(layout.metadata().get());
    let status_offset = i64::from(layout.status().get());

    jit!(writer;
        sub W(registers.work.index()), W(registers.top.index()), #1;
        and W(registers.work.index()), W(registers.work.index()), #7;
        lsr W(registers.work.index()), W(registers.metadata.index()), W(registers.work.index())
    )?;
    let occupied = writer.pos();
    writer.emit_word(enc::tbnz(0, 8, u32::from(registers.work.index()), 0))?;

    jit!(writer;
        sub W(registers.top.index()), W(registers.top.index()), #1;
        and W(registers.top.index()), W(registers.top.index()), #7;
        add X(registers.work.index()), X(state.index()), #layout.stack().get();
        str D(value.index()), [X(registers.work.index()), X(registers.top.index()), lsl #3];

        mov W(registers.work.index()), #1;
        lsl W(registers.work.index()), W(registers.work.index()), W(registers.top.index());
        bfi W(registers.metadata.index()), W(registers.top.index()), #0, #8;
        lsl W(registers.work.index()), W(registers.work.index()), #8;
        orr W(registers.metadata.index()), W(registers.metadata.index()), W(registers.work.index());
        lsl W(registers.work.index()), W(registers.work.index()), #8
    )?;
    if precise.is_some() {
        jit!(writer;
            orr W(registers.metadata.index()), W(registers.metadata.index()), W(registers.work.index())
        )?;
    } else {
        jit!(writer;
            bic W(registers.metadata.index()), W(registers.metadata.index()), W(registers.work.index())
        )?;
    }

    if let Some((constant, bits)) = precise {
        emit_constant(writer, Width::X64, bits, constant.significand() as i64)?;
        jit!(writer;
            add X(registers.work.index()), X(state.index()), #layout.precise_signif().get();
            str X(bits.index()), [X(registers.work.index()), X(registers.top.index()), lsl #3]
        )?;
        emit_constant(
            writer,
            Width::W32,
            bits,
            i64::from(constant.sign_exponent()),
        )?;
        jit!(writer;
            add X(registers.work.index()), X(state.index()), #layout.precise_signexp().get();
            strh W(bits.index()), [X(registers.work.index()), X(registers.top.index()), lsl #1]
        )?;
    }

    if let Some(source) = copy_precise_from {
        // The ordinary x87 slot is a f64 cache.  FLD ST(i) must copy the
        // ext80 sidecar too: dropping it changes a later guest-visible read.
        jit!(writer;
            lsr W(registers.work.index()), W(registers.metadata.index()), W(source.index());
            ubfx W(registers.work.index()), W(registers.work.index()), #16, #1
        )?;
        let imprecise = writer.pos();
        writer.emit_word(enc::cbz(0, u32::from(registers.work.index()), 0))?;

        let signif_offset = i64::from(layout.precise_signif().get());
        let signexp_offset = i64::from(layout.precise_signexp().get());
        jit!(writer;
            mov W(registers.work.index()), #1;
            lsl W(registers.work.index()), W(registers.work.index()), W(registers.top.index());
            lsl W(registers.work.index()), W(registers.work.index()), #16;
            orr W(registers.metadata.index()), W(registers.metadata.index()), W(registers.work.index());
            add X(registers.work.index()), X(state.index()), #signif_offset;
            ldr D(value.index()), [X(registers.work.index()), X(source.index()), lsl #3];
            str D(value.index()), [X(registers.work.index()), X(registers.top.index()), lsl #3];
            add X(registers.work.index()), X(state.index()), #signexp_offset;
            add X(source.index()), X(registers.work.index()), X(source.index()), lsl #1;
            ldrh W(source.index()), [X(source.index())];
            strh W(source.index()), [X(registers.work.index()), X(registers.top.index()), lsl #1]
        )?;
        patch_relocation(writer, imprecise, writer.pos(), BranchRelocKind::Cbz19)?;
    }

    jit!(writer;
        ldrh W(registers.work.index()), [X(state.index()), #status_offset];
        bfi W(registers.work.index()), W(registers.top.index()), #11, #3;
        bic W(registers.work.index()), W(registers.work.index()), #0x200;
        strh W(registers.work.index()), [X(state.index()), #status_offset];

        // The packed metadata store is the architectural commit point.
        str W(registers.metadata.index()), [X(state.index()), #metadata_offset]
    )?;
    let done = writer.pos();
    writer.emit_word(enc::b(0))?;

    let cold = writer.pos();
    patch_relocation(writer, occupied, cold, BranchRelocKind::Tbz14)?;
    jit!(writer;
        sub W(registers.top.index()), W(registers.top.index()), #1;
        and W(registers.top.index()), W(registers.top.index()), #7;
        bfi W(registers.metadata.index()), W(registers.top.index()), #0, #8;
        str W(registers.metadata.index()), [X(state.index()), #metadata_offset];
        ldrh W(registers.work.index()), [X(state.index()), #status_offset];
        bfi W(registers.work.index()), W(registers.top.index()), #11, #3;
        strh W(registers.work.index()), [X(state.index()), #status_offset]
    )?;
    emit_x87_helper(writer, call_clobbers, state, overflow, [None; 2])?;
    patch_relocation(writer, done, writer.pos(), BranchRelocKind::B26)?;
    Ok(())
}

fn emit_binary(
    writer: &mut CodeWriter<'_>,
    operation: X87BinaryOp,
    target: VectorRegister,
    input: VectorRegister,
) -> Result<(), CompileError> {
    match (operation.kind(), operation.is_reversed()) {
        (X87BinaryKind::Add, _) => {
            jit!(writer; fadd D(target.index()), D(target.index()), D(input.index()))?
        }
        (X87BinaryKind::Multiply, _) => {
            jit!(writer; fmul D(target.index()), D(target.index()), D(input.index()))?
        }
        (X87BinaryKind::Subtract, false) => {
            jit!(writer; fsub D(target.index()), D(target.index()), D(input.index()))?
        }
        (X87BinaryKind::Subtract, true) => {
            jit!(writer; fsub D(target.index()), D(input.index()), D(target.index()))?
        }
        (X87BinaryKind::Divide, false) => {
            jit!(writer; fdiv D(target.index()), D(target.index()), D(input.index()))?
        }
        (X87BinaryKind::Divide, true) => {
            jit!(writer; fdiv D(target.index()), D(input.index()), D(target.index()))?
        }
    }
    Ok(())
}

fn set_x87_exception(
    writer: &mut CodeWriter<'_>,
    state: Gpr,
    layout: X87StateBinding,
    status: Gpr,
    stack_fault: Gpr,
    invalid: Gpr,
) -> Result<(), CompileError> {
    let status_offset = i64::from(layout.status().get());
    jit!(writer;
        ldrh W(status.index()), [X(state.index()), #status_offset];
        orr W(status.index()), W(status.index()), W(stack_fault.index()), lsl #6;
        orr W(stack_fault.index()), W(stack_fault.index()), W(invalid.index());
        orr W(status.index()), W(status.index()), W(stack_fault.index());
        strh W(status.index()), [X(state.index()), #status_offset]
    )?;
    Ok(())
}

fn convert_x87_f32(
    writer: &mut CodeWriter<'_>,
    state: Gpr,
    layout: X87StateBinding,
    dst: VectorRegister,
    src: VectorRegister,
    registers: X87ConvertRegisters,
    track_exceptions: bool,
    mxcsr_offset: Option<i64>,
    check_daz: bool,
) -> Result<(), CompileError> {
    const FPCR_FIZ: u32 = 1;
    const FPCR_FZ: u32 = 1 << 24;

    if !track_exceptions && let Some(mxcsr_offset) = mxcsr_offset {
        jit!(writer;
            mrs X(registers.saved_fpsr.index()), S3_3_C4_C4_1;
            ldr W(registers.work.index()), [X(state.index()), #mxcsr_offset]
        )?;
        let ftz = writer.pos();
        writer.emit_word(enc::tbnz(0, 15, u32::from(registers.work.index()), 0))?;
        let daz = if check_daz {
            let pos = writer.pos();
            writer.emit_word(enc::tbnz(0, 6, u32::from(registers.work.index()), 0))?;
            Some(pos)
        } else {
            None
        };
        jit!(writer; fcvt D(dst.index()), S(src.index()))?;
        let done = writer.pos();
        writer.emit_word(enc::b(0))?;
        let slow = writer.pos();
        patch_relocation(writer, ftz, slow, BranchRelocKind::Tbz14)?;
        if let Some(daz) = daz {
            patch_relocation(writer, daz, slow, BranchRelocKind::Tbz14)?;
        }
        jit!(writer;
            mrs X(registers.saved_fpcr.index()), S3_3_C4_C4_0;
            bic W(registers.work.index()), W(registers.saved_fpcr.index()), #FPCR_FZ;
            bic W(registers.work.index()), W(registers.work.index()), #FPCR_FIZ;
            msr S3_3_C4_C4_0, X(registers.work.index());
            fcvt D(dst.index()), S(src.index());
            msr S3_3_C4_C4_0, X(registers.saved_fpcr.index())
        )?;
        patch_relocation(writer, done, writer.pos(), BranchRelocKind::B26)?;
        jit!(writer; msr S3_3_C4_C4_1, X(registers.saved_fpsr.index()))?;
        return Ok(());
    }

    jit!(writer;
        mrs X(registers.saved_fpsr.index()), S3_3_C4_C4_1;
        mrs X(registers.saved_fpcr.index()), S3_3_C4_C4_0;
        mov W(registers.work.index()), #0;
        msr S3_3_C4_C4_1, X(registers.work.index());
        bic W(registers.work.index()), W(registers.saved_fpcr.index()), #FPCR_FZ;
        bic W(registers.work.index()), W(registers.work.index()), #FPCR_FIZ;
        eor W(registers.work.index()), W(registers.work.index()), W(registers.saved_fpcr.index())
    )?;
    let no_fpcr_change = writer.pos();
    writer.emit_word(enc::cbz(0, u32::from(registers.work.index()), 0))?;
    jit!(writer;
        bic W(registers.work.index()), W(registers.saved_fpcr.index()), #FPCR_FZ;
        bic W(registers.work.index()), W(registers.work.index()), #FPCR_FIZ;
        msr S3_3_C4_C4_0, X(registers.work.index());
        fcvt D(dst.index()), S(src.index());
        mrs X(registers.work.index()), S3_3_C4_C4_1;
        msr S3_3_C4_C4_0, X(registers.saved_fpcr.index())
    )?;
    let converted = writer.pos();
    writer.emit_word(enc::b(0))?;
    patch_relocation(writer, no_fpcr_change, writer.pos(), BranchRelocKind::Cbz19)?;
    jit!(writer;
        fcvt D(dst.index()), S(src.index());
        mrs X(registers.work.index()), S3_3_C4_C4_1
    )?;
    patch_relocation(writer, converted, writer.pos(), BranchRelocKind::B26)?;
    jit!(writer; msr S3_3_C4_C4_1, X(registers.saved_fpsr.index()))?;
    if track_exceptions {
        merge_x87_fpsr(writer, state, layout, registers.work, registers.saved_fpcr)?;
    }
    Ok(())
}

fn merge_x87_fpsr(
    writer: &mut CodeWriter<'_>,
    state: Gpr,
    layout: X87StateBinding,
    fpsr: Gpr,
    work: Gpr,
) -> Result<(), CompileError> {
    let status_offset = i64::from(layout.status().get());
    crate::compile::emit_x86_fp_status(writer, fpsr.index(), work.index())?;
    jit!(writer;
        ldrh W(fpsr.index()), [X(state.index()), #status_offset];
        orr W(fpsr.index()), W(fpsr.index()), W(work.index());
        strh W(fpsr.index()), [X(state.index()), #status_offset]
    )?;
    Ok(())
}

fn set_x87_f64_denormal(
    writer: &mut CodeWriter<'_>,
    state: Gpr,
    layout: X87StateBinding,
    value: VectorRegister,
    bits: Gpr,
    work: Gpr,
) -> Result<(), CompileError> {
    let status_offset = i64::from(layout.status().get());
    jit!(writer;
        fmov X(bits.index()), D(value.index());
        lsl X(bits.index()), X(bits.index()), #1;
        lsr X(work.index()), X(bits.index()), #53
    )?;
    let normal_or_special = writer.pos();
    writer.emit_word(enc::cbnz(1, u32::from(work.index()), 0))?;
    let zero = writer.pos();
    writer.emit_word(enc::cbz(1, u32::from(bits.index()), 0))?;
    jit!(writer;
        ldrh W(work.index()), [X(state.index()), #status_offset];
        orr W(work.index()), W(work.index()), #0x2;
        strh W(work.index()), [X(state.index()), #status_offset]
    )?;
    let done = writer.pos();
    patch_relocation(writer, normal_or_special, done, BranchRelocKind::Cbz19)?;
    patch_relocation(writer, zero, done, BranchRelocKind::Cbz19)?;
    Ok(())
}

fn emit_pop(
    writer: &mut CodeWriter<'_>,
    state: Gpr,
    layout: X87StateBinding,
    pop_count: X87PopCount,
    clear_c1: bool,
    registers: PopRegisters,
) -> Result<(), CompileError> {
    let metadata_offset = i64::from(layout.metadata().get());
    let status_offset = i64::from(layout.status().get());

    for _ in 0..pop_count.get() {
        jit!(writer;
            and W(registers.work.index()), W(registers.metadata.index()), #7;
            rorv W(registers.metadata.index()), W(registers.metadata.index()), W(registers.work.index());
            bic W(registers.metadata.index()), W(registers.metadata.index()), #0x100;
            bic W(registers.metadata.index()), W(registers.metadata.index()), #0x10000;
            neg W(registers.work.index()), W(registers.work.index());
            rorv W(registers.metadata.index()), W(registers.metadata.index()), W(registers.work.index());
            and W(registers.work.index()), W(registers.metadata.index()), #7;
            add W(registers.work.index()), W(registers.work.index()), #1;
            and W(registers.work.index()), W(registers.work.index()), #7;
            bfi W(registers.metadata.index()), W(registers.work.index()), #0, #8
        )?;
    }
    if pop_count != X87PopCount::None {
        jit!(writer;
            ldrh W(registers.work.index()), [X(state.index()), #status_offset];
            bfi W(registers.work.index()), W(registers.metadata.index()), #11, #3
        )?;
        if clear_c1 {
            jit!(writer; bic W(registers.work.index()), W(registers.work.index()), #0x200)?;
        }
        jit!(writer;
            strh W(registers.work.index()), [X(state.index()), #status_offset];
            str W(registers.metadata.index()), [X(state.index()), #metadata_offset]
        )?;
    }
    Ok(())
}
