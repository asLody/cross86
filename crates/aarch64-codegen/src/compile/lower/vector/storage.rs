use aarch64_asm::{CodeWriter, enc};

use crate::VectorRegister;

use super::super::super::allocation::SpillSlot;
use super::super::CompileError;

pub(in crate::compile::lower) fn emit_move(
    writer: &mut CodeWriter<'_>,
    dst: VectorRegister,
    src: VectorRegister,
) -> Result<(), CompileError> {
    if dst == src {
        return Ok(());
    }
    writer.emit_word(enc::orr_vec(
        1,
        u32::from(dst.index()),
        u32::from(src.index()),
        u32::from(src.index()),
    ))?;
    Ok(())
}

pub(in crate::compile::lower) fn emit_spill_load(
    writer: &mut CodeWriter<'_>,
    base_offset: u32,
    register: VectorRegister,
    slot: SpillSlot,
) -> Result<(), CompileError> {
    writer.emit_word(enc::ldr_simd_uoff(
        0,
        2,
        u32::from(register.index()),
        31,
        spill_index(base_offset, slot)?,
    ))?;
    Ok(())
}

pub(in crate::compile::lower) fn emit_spill_store(
    writer: &mut CodeWriter<'_>,
    base_offset: u32,
    register: VectorRegister,
    slot: SpillSlot,
) -> Result<(), CompileError> {
    writer.emit_word(enc::str_simd_uoff(
        0,
        2,
        u32::from(register.index()),
        31,
        spill_index(base_offset, slot)?,
    ))?;
    Ok(())
}

fn spill_index(base_offset: u32, slot: SpillSlot) -> Result<u32, CompileError> {
    let offset = base_offset
        .checked_add(slot.offset())
        .ok_or(CompileError::SpillFrameTooLarge(slot))?;
    if offset % 16 != 0 || offset / 16 > 4_095 {
        Err(CompileError::SpillFrameTooLarge(slot))
    } else {
        Ok(offset / 16)
    }
}
