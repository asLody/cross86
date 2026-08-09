use aarch64_asm::{AssembleError, CodeWriter, jit};
use aarch64_ir::Type;

use crate::Gpr;

use super::{AluOp, Width, canonicalize, emit_constant, emit_extract};
use crate::compile::CompileError;
use crate::compile::selection::BitSlice;

pub(super) struct ImmediateShift {
    pub(super) op: AluOp,
    pub(super) width: Width,
    pub(super) dst: Gpr,
    pub(super) src: Gpr,
    pub(super) slice: BitSlice,
    pub(super) count: u8,
    pub(super) ty: Type,
}

impl ImmediateShift {
    pub(super) fn emit(self, writer: &mut CodeWriter<'_>) -> Result<(), CompileError> {
        let bits = self.slice.bits();
        match self.op {
            AluOp::Lsl if self.count >= bits => {
                emit_constant(writer, self.width, self.dst, 0)?;
            }
            AluOp::Lsl => {
                if self.slice.lsb() == 0 {
                    emit_ubfiz(
                        writer,
                        self.width,
                        self.dst,
                        self.src,
                        self.count,
                        bits - self.count,
                    )?;
                } else {
                    emit_extract(
                        writer,
                        self.dst,
                        self.src,
                        slice_width(self.slice)?,
                        self.slice.lsb(),
                        bits,
                        false,
                    )?;
                    emit_ubfiz(
                        writer,
                        self.width,
                        self.dst,
                        self.dst,
                        self.count,
                        bits - self.count,
                    )?;
                }
            }
            AluOp::Lsr if self.count >= bits => {
                emit_constant(writer, self.width, self.dst, 0)?;
            }
            AluOp::Lsr => emit_extract(
                writer,
                self.dst,
                self.src,
                slice_width(self.slice)?,
                self.slice.lsb() + self.count,
                bits - self.count,
                false,
            )?,
            AluOp::Asr => {
                let consumed = self.count.min(bits - 1);
                emit_extract(
                    writer,
                    self.dst,
                    self.src,
                    slice_width(self.slice)?,
                    self.slice.lsb() + consumed,
                    bits - consumed,
                    true,
                )?;
                canonicalize(writer, self.dst, self.width, self.ty)?;
            }
            _ => unreachable!("shift selection only accepts scalar shifts"),
        }
        Ok(())
    }
}

fn emit_ubfiz(
    writer: &mut CodeWriter<'_>,
    width: Width,
    dst: Gpr,
    src: Gpr,
    lsb: u8,
    bits: u8,
) -> Result<(), AssembleError> {
    let lsb = i64::from(lsb);
    let bits = i64::from(bits);
    match width {
        Width::W32 => jit!(writer; ubfiz W(dst.index()), W(src.index()), #lsb, #bits),
        Width::X64 => jit!(writer; ubfiz X(dst.index()), X(src.index()), #lsb, #bits),
    }
}

pub(super) fn slice_width(slice: BitSlice) -> Result<Width, CompileError> {
    match slice.end() {
        1..=32 => Ok(Width::W32),
        33..=64 => Ok(Width::X64),
        _ => Err(CompileError::InvalidValue(slice.value())),
    }
}
