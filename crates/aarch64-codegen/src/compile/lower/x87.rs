use aarch64_asm::{BranchRelocKind, CodeWriter, enc, jit, patch_relocation};
use aarch64_ir::{
    AccessSize, FpCompareKind, MmxRegister, SourceId, Type, ValueId, X87BinaryKind, X87BinaryOp,
    X87CompareOp, X87CompareValueOp, X87ComplexOp, X87Constant, X87FloatStoreOp, X87IntegerStoreOp,
    X87PopCount, X87StackAction, X87StackIndex, X87StackOp, X87StoreOp, X87UnaryOp,
};

use super::call::CallFrame;
use super::integer::{Width, emit_constant};
use super::{CompileError, Emitter, LowerCtx, Scratch, X87LoopCache};
use crate::{
    CallClobbers, CompiledFault, CompiledFaultKind, Gpr, GprClass, HelperBinding, RegisterSet,
    StateBinding, StateBindings, VectorClass, VectorRegister, X87Helper, X87StateBinding,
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
        valid: Gpr,
    },
    Integer(Gpr),
}

#[derive(Copy, Clone)]
enum HelperArgument {
    Register(Gpr),
    Immediate { scratch: Gpr, value: u64 },
}

pub(super) fn load_binary_loop_cache<B: StateBindings>(
    emitter: &mut Emitter<'_, '_>,
    bindings: &B,
    gprs: RegisterSet<GprClass>,
    cache: X87LoopCache,
) -> Result<(), CompileError> {
    let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
    let mut gprs = Scratch::new(gprs);
    let metadata = gprs.take()?;
    let source_index = gprs.take()?;
    let target_index = gprs.take()?;
    let base = gprs.take()?;
    let state = emitter.config.state_base;
    let metadata_offset = i64::from(layout.metadata().get());
    let stack_offset = i64::from(layout.stack().get());
    let writer = &mut emitter.writer;

    jit!(writer;
        ldr W(metadata.index()), [X(state.index()), #metadata_offset];
        and W(source_index.index()), W(metadata.index()), #7
    )?;
    if cache.source_index != X87StackIndex::TOP {
        let offset = i64::from(cache.source_index.get());
        jit!(writer;
            add W(source_index.index()), W(source_index.index()), #offset;
            and W(source_index.index()), W(source_index.index()), #7
        )?;
    }
    jit!(writer;
        and W(target_index.index()), W(metadata.index()), #7
    )?;
    if cache.target_index != X87StackIndex::TOP {
        let offset = i64::from(cache.target_index.get());
        jit!(writer;
            add W(target_index.index()), W(target_index.index()), #offset;
            and W(target_index.index()), W(target_index.index()), #7
        )?;
    }
    jit!(writer;
        add X(base.index()), X(state.index()), #stack_offset;
        ldr D(cache.source.index()), [X(base.index()), X(source_index.index()), lsl #3];
        ldr D(cache.target.index()), [X(base.index()), X(target_index.index()), lsl #3]
    )?;
    Ok(())
}

pub(super) fn flush_binary_loop_cache<B: StateBindings>(
    emitter: &mut Emitter<'_, '_>,
    bindings: &B,
    cache: X87LoopCache,
) -> Result<(), CompileError> {
    let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
    let mut gprs = Scratch::new(emitter.config.gprs.scratch);
    let metadata = gprs.take()?;
    let target_index = gprs.take()?;
    let base = gprs.take()?;
    let state = emitter.config.state_base;
    let metadata_offset = i64::from(layout.metadata().get());
    let stack_offset = i64::from(layout.stack().get());
    let writer = &mut emitter.writer;

    jit!(writer;
        ldr W(metadata.index()), [X(state.index()), #metadata_offset];
        and W(target_index.index()), W(metadata.index()), #7
    )?;
    if cache.target_index != X87StackIndex::TOP {
        let offset = i64::from(cache.target_index.get());
        jit!(writer;
            add W(target_index.index()), W(target_index.index()), #offset;
            and W(target_index.index()), W(target_index.index()), #7
        )?;
    }
    jit!(writer;
        add X(base.index()), X(state.index()), #stack_offset;
        str D(cache.target.index()), [X(base.index()), X(target_index.index()), lsl #3]
    )?;
    Ok(())
}

pub(super) fn emit_loop_interrupt_poll<B: StateBindings>(
    emitter: &mut Emitter<'_, '_>,
    bindings: &B,
    gprs: RegisterSet<GprClass>,
    cache: X87LoopCache,
) -> Result<(), CompileError> {
    let poll = emitter
        .config
        .interrupt_poll
        .ok_or(CompileError::InvalidBlock(emitter.superblock.entry()))?;
    let scratch = Scratch::new(gprs).take()?;
    let state = emitter.config.state_base;
    let doorbell = i64::from(poll.doorbell().get());
    let trap = i64::from(poll.trap());
    jit!(&mut emitter.writer;
        ldr W(scratch.index()), [X(state.index()), #doorbell]
    )?;
    let clear = emitter.writer.pos();
    emitter
        .writer
        .emit_word(enc::cbz(0, u32::from(scratch.index()), 0))?;
    flush_binary_loop_cache(emitter, bindings, cache)?;
    jit!(&mut emitter.writer; brk trap)?;
    let done = emitter.writer.pos();
    patch_relocation(&mut emitter.writer, clear, done, BranchRelocKind::Cbz19)?;
    Ok(())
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
    patch_relocation(
        writer,
        destination_occupied,
        slow,
        BranchRelocKind::Tbz14,
    )?;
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

pub(super) fn begin_binary_pair_fast_path<B: StateBindings>(
    emitter: &mut Emitter<'_, '_>,
    bindings: &B,
    gprs: RegisterSet<GprClass>,
    vectors: RegisterSet<VectorClass>,
    source: X87StackIndex,
    operations: [X87BinaryOp; 2],
    second_source: Option<SourceId>,
    cache: Option<X87LoopCache>,
) -> Result<usize, CompileError> {
    let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
    let mut gprs = Scratch::new(gprs);
    let mut vectors = Scratch::new(vectors);
    let metadata = gprs.take()?;
    let source_index = gprs.take()?;
    let target_index = gprs.take()?;
    let work = gprs.take()?;
    let (source_value, target_value) = if let Some(cache) = cache {
        (cache.source, cache.target)
    } else {
        (vectors.take()?, vectors.take()?)
    };
    let state = emitter.config.state_base;
    let control_offset = i64::from(layout.control().get());
    let metadata_offset = i64::from(layout.metadata().get());
    let stack_offset = i64::from(layout.stack().get());
    let target = operations[0].target();
    let track_exceptions = emitter.config.tracks_x87_exception_status();
    let writer = &mut emitter.writer;

    let unmasked = if track_exceptions {
        jit!(writer;
            ldrh W(work.index()), [X(state.index()), #control_offset];
            and W(work.index()), W(work.index()), #0x3f;
            eor W(work.index()), W(work.index()), #0x3f
        )?;
        let unmasked = writer.pos();
        writer.emit_word(enc::cbnz(0, u32::from(work.index()), 0))?;
        Some(unmasked)
    } else {
        None
    };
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
        and W(target_index.index()), W(metadata.index()), #7
    )?;
    if target != X87StackIndex::TOP {
        let offset = i64::from(target.get());
        jit!(writer;
            add W(target_index.index()), W(target_index.index()), #offset;
            and W(target_index.index()), W(target_index.index()), #7
        )?;
    }
    jit!(writer;
        lsr W(work.index()), W(metadata.index()), W(source_index.index())
    )?;
    let source_empty = writer.pos();
    writer.emit_word(enc::tbz(0, 8, u32::from(work.index()), 0))?;
    jit!(writer;
        lsr W(work.index()), W(metadata.index()), W(target_index.index())
    )?;
    let target_empty = writer.pos();
    writer.emit_word(enc::tbz(0, 8, u32::from(work.index()), 0))?;
    if cache.is_none() {
        jit!(writer;
            add X(work.index()), X(state.index()), #stack_offset;
            ldr D(source_value.index()), [X(work.index()), X(source_index.index()), lsl #3];
            ldr D(target_value.index()), [X(work.index()), X(target_index.index()), lsl #3]
        )?;
    }
    if track_exceptions {
        jit!(writer;
            mrs X(source_index.index()), S3_3_C4_C4_1;
            bic W(work.index()), W(source_index.index()), #0x1f;
            bic W(work.index()), W(work.index()), #0x80;
            msr S3_3_C4_C4_1, X(work.index())
        )?;
    }
    emit_binary(writer, operations[0], target_value, source_value)?;
    emitter.mark_source(second_source)?;
    emit_binary(
        &mut emitter.writer,
        operations[1],
        target_value,
        source_value,
    )?;
    if track_exceptions {
        jit!(&mut emitter.writer;
            mrs X(work.index()), S3_3_C4_C4_1;
            msr S3_3_C4_C4_1, X(source_index.index())
        )?;
        merge_x87_fpsr(&mut emitter.writer, state, layout, work, source_index)?;
    }
    if cache.is_none() {
        jit!(&mut emitter.writer;
            add X(source_index.index()), X(state.index()), #stack_offset;
            str D(target_value.index()), [X(source_index.index()), X(target_index.index()), lsl #3];
            mov W(work.index()), #1;
            lsl W(work.index()), W(work.index()), W(target_index.index());
            lsl W(work.index()), W(work.index()), #16;
            bic W(metadata.index()), W(metadata.index()), W(work.index());
            str W(metadata.index()), [X(state.index()), #metadata_offset]
        )?;
    }
    let done = emitter.writer.pos();
    emitter.writer.emit_word(enc::b(0))?;
    let slow = emitter.writer.pos();
    if let Some(unmasked) = unmasked {
        patch_relocation(&mut emitter.writer, unmasked, slow, BranchRelocKind::Cbz19)?;
    }
    patch_relocation(
        &mut emitter.writer,
        source_empty,
        slow,
        BranchRelocKind::Tbz14,
    )?;
    patch_relocation(
        &mut emitter.writer,
        target_empty,
        slow,
        BranchRelocKind::Tbz14,
    )?;
    Ok(done)
}

pub(super) fn finish_binary_pair_fast_path(
    emitter: &mut Emitter<'_, '_>,
    bindings: &impl StateBindings,
    done: usize,
    gprs: RegisterSet<GprClass>,
    cache: Option<X87LoopCache>,
) -> Result<(), CompileError> {
    if let Some(cache) = cache {
        load_binary_loop_cache(emitter, bindings, gprs, cache)?;
    }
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
                )?;
            } else {
                jit!(writer; fcvt D(converted.index()), S(input.index()))?;
            }
            converted
        } else {
            input
        };
        if ty == Type::F64 && preserve_extended {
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
        value: ValueId,
        valid: ValueId,
    ) -> Result<(), CompileError> {
        let operation =
            X87BinaryOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let ty = self.value_type(value)?;
        if !matches!(ty, Type::F32 | Type::F64) {
            return Err(CompileError::UnsupportedType(ty));
        }
        let register = self.input_vector(value)?;
        let valid = self.input(valid, Width::W32)?;
        self.lower_x87_binary(
            bindings,
            operation,
            BinarySource::Value {
                register,
                ty,
                valid,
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
        self.lower_x87_binary(bindings, operation, BinarySource::Integer(value))
    }

    fn lower_x87_binary<B: StateBindings>(
        &mut self,
        bindings: &B,
        operation: X87BinaryOp,
        source: BinarySource,
    ) -> Result<(), CompileError> {
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let converted = match source {
            BinarySource::Value { ty: Type::F64, .. } => None,
            BinarySource::Value { ty: Type::F32, .. } | BinarySource::Integer(_) => {
                Some(self.vector_scratch.take()?)
            }
            BinarySource::Value { ty, .. } => return Err(CompileError::UnsupportedType(ty)),
        };
        let output = self.vector_scratch.take()?;
        let metadata = self.scratch.take()?;
        let index = self.scratch.take()?;
        let base = self.scratch.take()?;
        let fp_status = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let stack_offset = i64::from(layout.stack().get());
        let metadata_offset = i64::from(layout.metadata().get());
        let writer = &mut self.emitter.writer;

        jit!(writer;
            ldr W(metadata.index()), [X(state.index()), #metadata_offset];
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
        if let BinarySource::Value { valid, .. } = source {
            jit!(writer; and W(base.index()), W(base.index()), W(valid.index()))?;
        }
        jit!(writer;
            eor W(base.index()), W(base.index()), #1;
            mrs X(index.index()), S3_3_C4_C4_1;
            bic W(fp_status.index()), W(index.index()), #0x1f;
            bic W(fp_status.index()), W(fp_status.index()), #0x80;
            msr S3_3_C4_C4_1, X(fp_status.index())
        )?;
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
        jit!(writer;
            mrs X(fp_status.index()), S3_3_C4_C4_1;
            msr S3_3_C4_C4_1, X(index.index())
        )?;
        let empty_result = writer.pos();
        writer.emit_word(enc::cbnz(0, u32::from(base.index()), 0))?;
        merge_x87_fpsr(writer, state, layout, fp_status, index)?;
        patch_relocation(writer, empty_result, writer.pos(), BranchRelocKind::Cbz19)?;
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
        let valid_result = writer.pos();
        writer.emit_word(enc::cbz(0, u32::from(base.index()), 0))?;
        jit!(writer;
            mov X(base.index()), #0xfff8000000000000_u64;
            fmov D(output.index()), X(base.index());
            mov W(base.index()), #1;
            lsl W(base.index()), W(base.index()), W(index.index());
            lsl W(base.index()), W(base.index()), #8;
            orr W(metadata.index()), W(metadata.index()), W(base.index());
            lsl W(base.index()), W(base.index()), #8;
            bic W(metadata.index()), W(metadata.index()), W(base.index());
            ldrh W(base.index()), [X(state.index()), #layout.status().get()];
            orr W(base.index()), W(base.index()), #1;
            orr W(base.index()), W(base.index()), #0x40;
            strh W(base.index()), [X(state.index()), #layout.status().get()];
            str W(metadata.index()), [X(state.index()), #metadata_offset]
        )?;
        patch_relocation(writer, valid_result, writer.pos(), BranchRelocKind::Cbz19)?;
        jit!(writer;
            add X(base.index()), X(state.index()), #stack_offset;
            str D(output.index()), [X(base.index()), X(index.index()), lsl #3];
            mov W(base.index()), #1;
            lsl W(base.index()), W(base.index()), W(index.index());
            lsl W(base.index()), W(base.index()), #16;
            bic W(metadata.index()), W(metadata.index()), W(base.index());
            str W(metadata.index()), [X(state.index()), #metadata_offset]
        )?;
        if operation.pop_count() != X87PopCount::None {
            emit_pop(
                writer,
                state,
                layout,
                operation.pop_count(),
                PopRegisters {
                    metadata,
                    work: base,
                },
            )?;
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
                    convert_x87_f32(
                        writer,
                        state,
                        layout,
                        rhs,
                        register,
                        X87ConvertRegisters {
                            saved_fpsr: conditions,
                            saved_fpcr: metadata,
                            work,
                        },
                    )?;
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
            jit!(writer;
                eor W(work.index()), W(work.index()), #1;
                mrs X(metadata.index()), S3_3_C4_C4_1;
                mov W(invalid.index()), #0;
                msr S3_3_C4_C4_1, X(invalid.index())
            )?;
            match kind {
                FpCompareKind::Quiet => jit!(writer; fcmp D(lhs.index()), D(rhs.index()))?,
                FpCompareKind::Signaling => jit!(writer; fcmpe D(lhs.index()), D(rhs.index()))?,
            }

            jit!(writer;
                mrs X(invalid.index()), S3_3_C4_C4_1;
                msr S3_3_C4_C4_1, X(metadata.index());
                ubfx W(invalid.index()), W(invalid.index()), #0, #1;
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
            if pop_count != X87PopCount::None {
                jit!(writer; ldr W(metadata.index()), [X(state.index()), #metadata_offset])?;
                emit_pop(
                    writer,
                    state,
                    layout,
                    pop_count,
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
                PopRegisters {
                    metadata,
                    work: index,
                },
            )?;
            emit_clear_c1(writer, state, layout, source)?;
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
                    PopRegisters { metadata, work },
                )?;
            }
            emit_clear_c1(writer, state, layout, work)?;
        }
        let done = writer.pos();
        writer.emit_word(enc::b(0))?;
        let cold = writer.pos();
        patch_relocation(writer, empty, cold, BranchRelocKind::Tbz14)?;
        if operation.empty_fault() == aarch64_ir::X87StackFault::Suppress {
            emit_pop(
                writer,
                state,
                layout,
                operation.pop_count(),
                PopRegisters {
                    metadata,
                    work: index,
                },
            )?;
            emit_clear_c1(writer, state, layout, source)?;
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
                PopRegisters { metadata, work },
            )?;
        }
        emit_clear_c1(writer, state, layout, work)?;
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
        self.x87_extended_memory(bindings, address, X87Helper::LoadExtended)
    }

    pub(super) fn x87_store_extended<B: StateBindings>(
        &mut self,
        bindings: &B,
        address: ValueId,
    ) -> Result<(), CompileError> {
        self.x87_extended_memory(bindings, address, X87Helper::StoreExtended)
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
            return emit_x87_helper(
                self.writer(),
                call_clobbers,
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
            scvtf D(converted.index()), X(value.index());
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
        let state = self.emitter.config.state_base;
        emit_x87_helper(
            self.writer(),
            call_clobbers,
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
        let work = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let metadata_offset = i64::from(layout.metadata().get());
        jit!(self.writer();
            ldr W(dst.index()), [X(state.index()), #metadata_offset];
            ubfx W(dst.index()), W(dst.index()), #8, #8;
            orr W(work.index()), W(dst.index()), W(dst.index()), lsl #4;
            and W(dst.index()), W(work.index()), #0x0f0f0f0f;
            orr W(work.index()), W(dst.index()), W(dst.index()), lsl #2;
            and W(dst.index()), W(work.index()), #0x33333333;
            orr W(work.index()), W(dst.index()), W(dst.index()), lsl #1;
            and W(dst.index()), W(work.index()), #0x55555555;
            orr W(dst.index()), W(dst.index()), W(dst.index()), lsl #1;
            eor W(dst.index()), W(dst.index()), #0xffff
        )?;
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

    pub(super) fn x87_write_status<B: StateBindings>(
        &mut self,
        bindings: &B,
        value: ValueId,
    ) -> Result<(), CompileError> {
        let value = self.input(value, Width::W32)?;
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let state = self.emitter.config.state_base;
        let offset = i64::from(layout.status().get());
        jit!(self.writer(); strh W(value.index()), [X(state.index()), #offset])?;
        Ok(())
    }

    pub(super) fn x87_check_exceptions(
        &mut self,
        active: ValueId,
    ) -> Result<(), CompileError> {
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
        let helper = bindings
            .x87_helper(X87Helper::Complex(operation))
            .ok_or(CompileError::MissingX87StateBinding)?;
        let state = self.emitter.config.state_base;
        emit_x87_helper(self.writer(), call_clobbers, state, helper, [None; 2])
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
}

fn emit_x87_helper(
    writer: &mut CodeWriter<'_>,
    call_clobbers: CallClobbers,
    state: Gpr,
    helper: HelperBinding,
    arguments: [Option<HelperArgument>; 2],
) -> Result<(), CompileError> {
    for (index, argument) in arguments.into_iter().enumerate() {
        let Some(argument) = argument else {
            continue;
        };
        let slot = helper
            .context_argument(index)
            .ok_or(CompileError::MissingX87StateBinding)?;
        let offset = i64::from(slot.get());
        match argument {
            HelperArgument::Register(register) => {
                jit!(writer; str X(register.index()), [X(state.index()), #offset])?;
            }
            HelperArgument::Immediate { scratch, value } => {
                let value =
                    i64::try_from(value).map_err(|_| CompileError::MissingX87StateBinding)?;
                jit!(writer;
                    mov X(scratch.index()), #value;
                    str X(scratch.index()), [X(state.index()), #offset]
                )?;
            }
        }
    }
    let table_offset = i64::from(helper.table().get());
    let entry_offset = i64::from(helper.entry().get());
    let operation =
        i64::try_from(helper.argument()).map_err(|_| CompileError::MissingX87StateBinding)?;
    if let Some(preserving_entry) = helper.preserving_entry() {
        let preserving_entry = preserving_entry.get();
        if preserving_entry % 8 != 0 {
            return Err(CompileError::MissingX87StateBinding);
        }
        writer.emit_word(enc::stp_pre(1, 0, 1, 31, -4))?;
        writer.emit_word(enc::stp_off(1, 2, 30, 31, 2))?;
        jit!(writer;
            mov X(0), X(state.index());
            mov X(1), #operation;
            ldr X(2), [X(state.index()), #table_offset];
            ldr X(2), [X(2), #entry_offset]
        )?;
        writer.emit_word(enc::ldr_uoff(
            1,
            30,
            u32::from(state.index()),
            preserving_entry / 8,
        ))?;
        writer.emit_word(enc::blr(30))?;
        writer.emit_word(enc::ldp_off(1, 2, 30, 31, 2))?;
        writer.emit_word(enc::ldp_post(1, 0, 1, 31, 4))?;
        return Ok(());
    }
    let call = CallFrame::open(writer, call_clobbers)?;
    jit!(writer;
        mov X(0), X(state.index());
        mov X(1), #operation;
        ldr X(2), [X(state.index()), #table_offset];
        ldr X(2), [X(2), #entry_offset]
    )?;
    call.invoke(writer, 2, &[])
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
) -> Result<(), CompileError> {
    const FPCR_FIZ: u32 = 1;
    const FPCR_FZ: u32 = 1 << 24;

    jit!(writer;
        mrs X(registers.saved_fpsr.index()), S3_3_C4_C4_1;
        mrs X(registers.saved_fpcr.index()), S3_3_C4_C4_0;
        mov W(registers.work.index()), #0;
        msr S3_3_C4_C4_1, X(registers.work.index());
        bic W(registers.work.index()), W(registers.saved_fpcr.index()), #FPCR_FZ;
        bic W(registers.work.index()), W(registers.work.index()), #FPCR_FIZ;
        msr S3_3_C4_C4_0, X(registers.work.index());
        fcvt D(dst.index()), S(src.index());
        mrs X(registers.work.index()), S3_3_C4_C4_1;
        msr S3_3_C4_C4_0, X(registers.saved_fpcr.index());
        msr S3_3_C4_C4_1, X(registers.saved_fpsr.index())
    )?;
    merge_x87_fpsr(writer, state, layout, registers.work, registers.saved_fpcr)
}

fn merge_x87_fpsr(
    writer: &mut CodeWriter<'_>,
    state: Gpr,
    layout: X87StateBinding,
    fpsr: Gpr,
    work: Gpr,
) -> Result<(), CompileError> {
    let status_offset = i64::from(layout.status().get());
    jit!(writer;
        ubfx W(work.index()), W(fpsr.index()), #7, #1;
        lsl W(work.index()), W(work.index()), #1;
        bfi W(work.index()), W(fpsr.index()), #0, #1;
        ubfx W(fpsr.index()), W(fpsr.index()), #1, #4;
        orr W(work.index()), W(work.index()), W(fpsr.index()), lsl #2;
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
            bfi W(registers.work.index()), W(registers.metadata.index()), #11, #3;
            strh W(registers.work.index()), [X(state.index()), #status_offset];
            // Publish TOP and tags together after the stack values are no longer live.
            str W(registers.metadata.index()), [X(state.index()), #metadata_offset]
        )?;
    }
    Ok(())
}
