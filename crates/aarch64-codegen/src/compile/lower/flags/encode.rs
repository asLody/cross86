use aarch64_asm::{AssembleError, CodeWriter, jit};

use crate::Gpr;
use crate::compile::condition::Cond;

pub(super) fn emit_cset(
    writer: &mut CodeWriter<'_>,
    dst: Gpr,
    condition: Cond,
) -> Result<(), AssembleError> {
    jit!(writer; cset W(dst.index()), Cond(condition as u8))
}

pub(super) fn emit_extract(
    writer: &mut CodeWriter<'_>,
    dst: Gpr,
    src: Gpr,
    lsb: u8,
    bits: u8,
) -> Result<(), AssembleError> {
    if lsb == 0 && bits == 32 {
        return jit!(writer; mov W(dst.index()), W(src.index()));
    }
    jit!(writer;
        ubfx X(dst.index()), X(src.index()), #i64::from(lsb), #i64::from(bits)
    )
}
