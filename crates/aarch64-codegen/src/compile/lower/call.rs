use aarch64_asm::{CodeWriter, enc, jit};

use crate::{Gpr, GprClass, HelperBinding, Register, RegisterClass, RegisterSet, VectorClass};

use super::super::{CallClobbers, CompileError};

const NZCV: u32 = 0xda10;
const FPCR: u32 = 0xda20;
const FPSR: u32 = 0xda21;

pub(super) struct CallFrame {
    clobbers: CallClobbers,
    vector_offset: u32,
    nzcv_offset: u32,
    fpcr_offset: u32,
    fpsr_offset: u32,
    frame_size: u32,
}

#[derive(Copy, Clone)]
pub(super) struct CallResult {
    source: u8,
    destination: Gpr,
}

#[derive(Copy, Clone)]
pub(super) enum ContextHelperArgument {
    Register(Gpr),
    Immediate { scratch: Gpr, value: u64 },
}

impl CallResult {
    pub(super) const fn new(source: u8, destination: Gpr) -> Self {
        Self {
            source,
            destination,
        }
    }
}

impl CallFrame {
    pub(super) fn maximum_words(clobbers: CallClobbers, results: usize) -> usize {
        let link = Gpr::new(30).unwrap_or_else(|| unreachable!("x30 is an AArch64 GPR"));
        let clobbers = CallClobbers::new(clobbers.gprs.with(link), clobbers.vectors);
        let result_moves = match results {
            0 => 0,
            1 => 1,
            2 => 3,
            _ => unreachable!("native helpers return at most two GPR values"),
        };

        21 + paired_transfer_words(clobbers.gprs.len())
            + paired_transfer_words(clobbers.vectors.len())
            + result_moves
    }

    pub(super) fn open(
        writer: &mut CodeWriter<'_>,
        clobbers: CallClobbers,
    ) -> Result<Self, CompileError> {
        let link = Gpr::new(30).unwrap_or_else(|| unreachable!("x30 is an AArch64 GPR"));
        let clobbers = CallClobbers::new(clobbers.gprs.with(link), clobbers.vectors);
        let gpr_bytes = clobbers.gprs.len() * 8;
        let vector_offset = align(gpr_bytes, 16);
        let vector_bytes = clobbers.vectors.len() * 16;
        let nzcv_offset = vector_offset + vector_bytes;
        let fpcr_offset = nzcv_offset + 8;
        let fpsr_offset = fpcr_offset + 8;
        let frame_size = align(fpsr_offset + 8, 16);
        debug_assert!(frame_size <= 4_095);

        writer.emit_word(enc::sub_imm(1, 31, 31, frame_size, 0))?;
        save_gprs(writer, clobbers.gprs)?;
        save_vectors(writer, clobbers.vectors, vector_offset)?;
        writer.emit_word(enc::mrs(30, NZCV))?;
        writer.emit_word(enc::str_uoff(1, 30, 31, nzcv_offset / 8))?;
        writer.emit_word(enc::mrs(30, FPCR))?;
        writer.emit_word(enc::str_uoff(1, 30, 31, fpcr_offset / 8))?;
        writer.emit_word(enc::mrs(30, FPSR))?;
        writer.emit_word(enc::str_uoff(1, 30, 31, fpsr_offset / 8))?;

        Ok(Self {
            clobbers,
            vector_offset,
            nzcv_offset,
            fpcr_offset,
            fpsr_offset,
            frame_size,
        })
    }

    pub(super) fn invoke(
        self,
        mut writer: &mut CodeWriter<'_>,
        target: u8,
        results: &[CallResult],
    ) -> Result<(), CompileError> {
        writer.emit_word(enc::blr(u32::from(target)))?;
        let result_registers = results
            .iter()
            .fold(0_u32, |set, result| set | (1 << result.destination.index()));
        debug_assert_eq!(result_registers.count_ones(), results.len() as u32);
        let work = self
            .clobbers
            .gprs
            .iter()
            .find(|register| result_registers & (1 << register.index()) == 0)
            .unwrap_or_else(|| unreachable!("native call frame has a working register"));
        emit_results(writer, results, work)?;

        writer.emit_word(enc::ldr_uoff(
            1,
            u32::from(work.index()),
            31,
            self.fpcr_offset / 8,
        ))?;
        // Rewriting FPCR can serialize execution even when the value is unchanged.
        // Compare before restoring NZCV so the helper cannot change guest flags.
        let current =
            self.clobbers.gprs.iter().find(|register| {
                *register != work && result_registers & (1 << register.index()) == 0
            });
        if let Some(current) = current {
            jit!(writer;
                mrs X(current.index()), S3_3_C4_C4_0;
                cmp X(current.index()), X(work.index());
                b.eq >restored;
                msr S3_3_C4_C4_0, X(work.index());
                restored:
            )?;
        } else {
            writer.emit_word(enc::msr(FPCR, u32::from(work.index())))?;
        }
        writer.emit_word(enc::ldr_uoff(
            1,
            u32::from(work.index()),
            31,
            self.fpsr_offset / 8,
        ))?;
        if let Some(current) = current {
            jit!(writer;
                mrs X(current.index()), S3_3_C4_C4_1;
                cmp X(current.index()), X(work.index());
                b.eq >restored;
                msr S3_3_C4_C4_1, X(work.index());
                restored:
            )?;
        } else {
            writer.emit_word(enc::msr(FPSR, u32::from(work.index())))?;
        }
        writer.emit_word(enc::ldr_uoff(
            1,
            u32::from(work.index()),
            31,
            self.nzcv_offset / 8,
        ))?;
        writer.emit_word(enc::msr(NZCV, u32::from(work.index())))?;

        restore_vectors(writer, self.clobbers.vectors, self.vector_offset)?;
        restore_gprs(writer, self.clobbers.gprs, result_registers)?;
        writer.emit_word(enc::add_imm(1, 31, 31, self.frame_size, 0))?;
        Ok(())
    }
}

pub(super) fn emit_context_helper<const N: usize>(
    writer: &mut CodeWriter<'_>,
    call_clobbers: CallClobbers,
    state: Gpr,
    helper: HelperBinding,
    arguments: [Option<ContextHelperArgument>; N],
) -> Result<(), CompileError> {
    emit_context_helper_with_free_gprs(
        writer,
        call_clobbers,
        RegisterSet::EMPTY,
        state,
        helper,
        arguments,
    )
}

pub(super) fn emit_context_helper_with_free_gprs<const N: usize>(
    writer: &mut CodeWriter<'_>,
    call_clobbers: CallClobbers,
    free_gprs: RegisterSet<GprClass>,
    state: Gpr,
    helper: HelperBinding,
    arguments: [Option<ContextHelperArgument>; N],
) -> Result<(), CompileError> {
    for (index, argument) in arguments.into_iter().enumerate() {
        let Some(argument) = argument else {
            continue;
        };
        let slot = helper
            .context_argument(index)
            .ok_or(CompileError::InvalidStateRegisters)?;
        let offset = i64::from(slot.get());
        match argument {
            ContextHelperArgument::Register(register) => {
                jit!(writer; str X(register.index()), [X(state.index()), #offset])?;
            }
            ContextHelperArgument::Immediate { scratch, value } => {
                let value =
                    i64::try_from(value).map_err(|_| CompileError::InvalidStateRegisters)?;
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
        i64::try_from(helper.argument()).map_err(|_| CompileError::InvalidStateRegisters)?;
    if let Some(direct_jit_entry) = helper.direct_jit_entry() {
        let direct_offset = direct_jit_entry.get();
        if direct_offset % 8 != 0 {
            return Err(CompileError::InvalidStateRegisters);
        }
        let x16 = Gpr::new(16).unwrap_or_else(|| unreachable!("x16 is an AArch64 GPR"));
        let x30 = Gpr::new(30).unwrap_or_else(|| unreachable!("x30 is an AArch64 GPR"));
        if state.index() == 28 {
            let scratch_ready = free_gprs.contains(x16) && free_gprs.contains(x30);
            if !scratch_ready {
                writer.emit_word(enc::stp_pre(1, 16, 30, 31, -2))?;
            }
            jit!(writer; mov X(16), #operation)?;
            writer.emit_word(enc::ldr_uoff(1, 30, 28, direct_offset / 8))?;
            writer.emit_word(enc::blr(30))?;
            if !scratch_ready {
                writer.emit_word(enc::ldp_post(1, 16, 30, 31, 2))?;
            }
            return Ok(());
        }
        writer.emit_word(enc::stp_pre(1, 16, 28, 31, -4))?;
        writer.emit_word(enc::str_uoff(1, 30, 31, 2))?;
        jit!(writer;
            mov X(28), X(state.index());
            mov X(16), #operation
        )?;
        writer.emit_word(enc::ldr_uoff(1, 30, 28, direct_offset / 8))?;
        writer.emit_word(enc::blr(30))?;
        writer.emit_word(enc::ldr_uoff(1, 30, 31, 2))?;
        writer.emit_word(enc::ldp_post(1, 16, 28, 31, 4))?;
        return Ok(());
    }
    if let Some(preserving_entry) = helper.preserving_entry() {
        let preserving_entry = preserving_entry.get();
        if preserving_entry % 8 != 0 {
            return Err(CompileError::InvalidStateRegisters);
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

fn save_gprs(
    writer: &mut CodeWriter<'_>,
    registers: RegisterSet<GprClass>,
) -> Result<(), CompileError> {
    for_register_pairs(registers, |slot, first, second| match second {
        Some(second) => writer.emit_word(enc::stp_off(
            1,
            u32::from(first.index()),
            u32::from(second.index()),
            31,
            slot as i32,
        )),
        None => writer.emit_word(enc::str_uoff(1, u32::from(first.index()), 31, slot)),
    })
}

fn restore_gprs(
    writer: &mut CodeWriter<'_>,
    registers: RegisterSet<GprClass>,
    results: u32,
) -> Result<(), CompileError> {
    for_register_pairs(registers, |slot, first, second| {
        let first_result = results & (1 << first.index()) != 0;
        let second_result = second.is_some_and(|register| results & (1 << register.index()) != 0);
        match (first_result, second, second_result) {
            (false, Some(second), false) => writer.emit_word(enc::ldp_off(
                1,
                u32::from(first.index()),
                u32::from(second.index()),
                31,
                slot as i32,
            )),
            (false, _, _) => writer.emit_word(enc::ldr_uoff(1, u32::from(first.index()), 31, slot)),
            (true, Some(second), false) => {
                writer.emit_word(enc::ldr_uoff(1, u32::from(second.index()), 31, slot + 1))
            }
            _ => Ok(()),
        }
    })
}

fn save_vectors(
    writer: &mut CodeWriter<'_>,
    registers: RegisterSet<VectorClass>,
    offset: u32,
) -> Result<(), CompileError> {
    let base = offset / 16;
    for_register_pairs(registers, |slot, first, second| match second {
        Some(second) => writer.emit_word(enc::stp_simd_off(
            2,
            u32::from(first.index()),
            u32::from(second.index()),
            31,
            (base + slot) as i32,
        )),
        None => writer.emit_word(enc::str_simd_uoff(
            0,
            2,
            u32::from(first.index()),
            31,
            base + slot,
        )),
    })
}

fn restore_vectors(
    writer: &mut CodeWriter<'_>,
    registers: RegisterSet<VectorClass>,
    offset: u32,
) -> Result<(), CompileError> {
    let base = offset / 16;
    for_register_pairs(registers, |slot, first, second| match second {
        Some(second) => writer.emit_word(enc::ldp_simd_off(
            2,
            u32::from(first.index()),
            u32::from(second.index()),
            31,
            (base + slot) as i32,
        )),
        None => writer.emit_word(enc::ldr_simd_uoff(
            0,
            2,
            u32::from(first.index()),
            31,
            base + slot,
        )),
    })
}

fn for_register_pairs<C: RegisterClass>(
    registers: RegisterSet<C>,
    mut emit: impl FnMut(
        u32,
        Register<C>,
        Option<Register<C>>,
    ) -> Result<(), aarch64_asm::AssembleError>,
) -> Result<(), CompileError> {
    let mut registers = registers.iter();
    let mut slot = 0;
    while let Some(first) = registers.next() {
        let second = registers.next();
        emit(slot, first, second)?;
        slot += if second.is_some() { 2 } else { 1 };
    }
    Ok(())
}

const fn paired_transfer_words(registers: u32) -> usize {
    (registers as usize).div_ceil(2) * 2
}

pub(crate) fn emit_preserving_stub(
    writer: &mut CodeWriter<'_>,
    clobbers: CallClobbers,
) -> Result<(), CompileError> {
    let arguments = [0_u8, 1, 2]
        .into_iter()
        .filter_map(Gpr::new)
        .fold(crate::RegisterSet::EMPTY, |set, register| {
            set.with(register)
        });
    let clobbers = CallClobbers::new(clobbers.gprs.difference(arguments), clobbers.vectors);
    let frame = CallFrame::open(writer, clobbers)?;
    frame.invoke(writer, 2, &[])?;
    writer.emit_word(enc::ret(30))?;
    Ok(())
}

pub(crate) fn emit_preserving_gpr_stub(
    writer: &mut CodeWriter<'_>,
    gprs: RegisterSet<GprClass>,
) -> Result<(), CompileError> {
    let arguments = [0_u8, 1, 2]
        .into_iter()
        .filter_map(Gpr::new)
        .fold(crate::RegisterSet::EMPTY, |set, register| {
            set.with(register)
        });
    let link = Gpr::new(30).unwrap_or_else(|| unreachable!("x30 is an AArch64 GPR"));
    let gprs = gprs.difference(arguments).with(link);
    let nzcv_offset = gprs.len() * 8;
    let frame_size = align(nzcv_offset + 8, 16);
    debug_assert!(frame_size <= 4_095);

    writer.emit_word(enc::sub_imm(1, 31, 31, frame_size, 0))?;
    save_gprs(writer, gprs)?;
    writer.emit_word(enc::mrs(30, NZCV))?;
    writer.emit_word(enc::str_uoff(1, 30, 31, nzcv_offset / 8))?;
    writer.emit_word(enc::blr(2))?;
    writer.emit_word(enc::ldr_uoff(1, 30, 31, nzcv_offset / 8))?;
    writer.emit_word(enc::msr(NZCV, 30))?;
    restore_gprs(writer, gprs, 0)?;
    writer.emit_word(enc::add_imm(1, 31, 31, frame_size, 0))?;
    writer.emit_word(enc::ret(30))?;
    Ok(())
}

fn emit_results(
    writer: &mut CodeWriter<'_>,
    results: &[CallResult],
    work: Gpr,
) -> Result<(), CompileError> {
    let move_one = |writer: &mut CodeWriter<'_>, result: CallResult| {
        if result.source != result.destination.index() {
            writer.emit_word(enc::orr_shifted(
                1,
                u32::from(result.destination.index()),
                31,
                u32::from(result.source),
                0,
                0,
            ))?;
        }
        Ok::<_, CompileError>(())
    };
    match results {
        [] => Ok(()),
        [result] => move_one(writer, *result),
        [first, second]
            if first.destination.index() == second.source
                && second.destination.index() == first.source =>
        {
            writer.emit_word(enc::orr_shifted(
                1,
                u32::from(work.index()),
                31,
                u32::from(first.source),
                0,
                0,
            ))?;
            move_one(writer, CallResult::new(second.source, first.destination))?;
            move_one(writer, CallResult::new(work.index(), second.destination))
        }
        [first, second] if first.destination.index() == second.source => {
            move_one(writer, *second)?;
            move_one(writer, *first)
        }
        [first, second] => {
            move_one(writer, *first)?;
            move_one(writer, *second)
        }
        _ => unreachable!("native helpers return at most two GPR values"),
    }
}

const fn align(value: u32, alignment: u32) -> u32 {
    value.div_ceil(alignment) * alignment
}
