use aarch64_asm::{CodeWriter, enc};

use crate::Gpr;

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

        15 + clobbers.gprs.len() as usize * 2 + clobbers.vectors.len() as usize * 2 + result_moves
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
        for (slot, register) in clobbers.gprs.iter().enumerate() {
            writer.emit_word(enc::str_uoff(
                1,
                u32::from(register.index()),
                31,
                u32::try_from(slot).unwrap_or_else(|_| unreachable!("GPR slot fits")),
            ))?;
        }
        for (slot, register) in clobbers.vectors.iter().enumerate() {
            writer.emit_word(enc::str_simd_uoff(
                0,
                2,
                u32::from(register.index()),
                31,
                vector_offset / 16
                    + u32::try_from(slot).unwrap_or_else(|_| unreachable!("vector slot fits")),
            ))?;
        }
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
        writer: &mut CodeWriter<'_>,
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
            self.nzcv_offset / 8,
        ))?;
        writer.emit_word(enc::msr(NZCV, u32::from(work.index())))?;
        writer.emit_word(enc::ldr_uoff(
            1,
            u32::from(work.index()),
            31,
            self.fpcr_offset / 8,
        ))?;
        writer.emit_word(enc::msr(FPCR, u32::from(work.index())))?;
        writer.emit_word(enc::ldr_uoff(
            1,
            u32::from(work.index()),
            31,
            self.fpsr_offset / 8,
        ))?;
        writer.emit_word(enc::msr(FPSR, u32::from(work.index())))?;

        for (slot, register) in self.clobbers.vectors.iter().enumerate() {
            writer.emit_word(enc::ldr_simd_uoff(
                0,
                2,
                u32::from(register.index()),
                31,
                self.vector_offset / 16
                    + u32::try_from(slot).unwrap_or_else(|_| unreachable!("vector slot fits")),
            ))?;
        }
        for (slot, register) in self.clobbers.gprs.iter().enumerate() {
            if result_registers & (1 << register.index()) == 0 {
                writer.emit_word(enc::ldr_uoff(
                    1,
                    u32::from(register.index()),
                    31,
                    u32::try_from(slot).unwrap_or_else(|_| unreachable!("GPR slot fits")),
                ))?;
            }
        }
        writer.emit_word(enc::add_imm(1, 31, 31, self.frame_size, 0))?;
        Ok(())
    }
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
