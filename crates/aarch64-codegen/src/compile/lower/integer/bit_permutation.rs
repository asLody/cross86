use aarch64_asm::{BranchRelocKind, enc, jit, patch_relocation};
use aarch64_ir::ValueId;

use super::{Width, emit_move, width};
use crate::Gpr;
use crate::compile::CompileError;
use crate::compile::lower::LowerCtx;

impl LowerCtx<'_, '_, '_> {
    pub(in crate::compile::lower) fn parallel_bit_deposit(
        &mut self,
        result: ValueId,
        input: ValueId,
        mask: ValueId,
    ) -> Result<(), CompileError> {
        let width = width(self.value_type(result)?)?;
        let input = self.working_copy(input, width)?;
        let mask = self.working_copy(mask, width)?;
        let (dst, spill) = self.output(result)?;
        let bit = self.scratch.take()?;
        let writer = &mut self.emitter.writer;

        match width {
            Width::W32 => jit!(writer;
                mov W(dst.index()), wzr;
                cbz W(mask.index()), 0_i64
            )?,
            Width::X64 => jit!(writer;
                mov X(dst.index()), xzr;
                cbz X(mask.index()), 0_i64
            )?,
        }
        let done = writer.pos() - 1;
        let next = writer.pos();

        match width {
            Width::W32 => jit!(writer;
                neg W(bit.index()), W(mask.index());
                and W(bit.index()), W(bit.index()), W(mask.index())
            )?,
            Width::X64 => jit!(writer;
                neg X(bit.index()), X(mask.index());
                and X(bit.index()), X(bit.index()), X(mask.index())
            )?,
        }
        let clear = writer.pos();
        writer.emit_word(enc::tbz(0, 0, input.index().into(), 0))?;
        match width {
            Width::W32 => jit!(writer; orr W(dst.index()), W(dst.index()), W(bit.index()))?,
            Width::X64 => jit!(writer; orr X(dst.index()), X(dst.index()), X(bit.index()))?,
        }
        let advance = writer.pos();
        patch_relocation(writer, clear, advance, BranchRelocKind::Tbz14)?;
        match width {
            Width::W32 => jit!(writer;
                eor W(mask.index()), W(mask.index()), W(bit.index());
                lsr W(input.index()), W(input.index()), 1_i64;
                cbnz W(mask.index()), 0_i64
            )?,
            Width::X64 => jit!(writer;
                eor X(mask.index()), X(mask.index()), X(bit.index());
                lsr X(input.index()), X(input.index()), 1_i64;
                cbnz X(mask.index()), 0_i64
            )?,
        }
        let repeat = writer.pos() - 1;
        patch_relocation(writer, repeat, next, BranchRelocKind::Cbz19)?;
        let end = writer.pos();
        patch_relocation(writer, done, end, BranchRelocKind::Cbz19)?;
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn parallel_bit_extract(
        &mut self,
        result: ValueId,
        input: ValueId,
        mask: ValueId,
    ) -> Result<(), CompileError> {
        let width = width(self.value_type(result)?)?;
        let value = self.working_copy(input, width)?;
        let mask = self.working_copy(mask, width)?;
        let (dst, spill) = self.output(result)?;
        let shift = self.scratch.take()?;
        let writer = &mut self.emitter.writer;

        match width {
            Width::W32 => jit!(writer;
                mov W(dst.index()), wzr;
                cbz W(mask.index()), 0_i64
            )?,
            Width::X64 => jit!(writer;
                mov X(dst.index()), xzr;
                cbz X(mask.index()), 0_i64
            )?,
        }
        let done = writer.pos() - 1;
        let next = writer.pos();
        match width {
            Width::W32 => jit!(writer;
                clz W(shift.index()), W(mask.index());
                lslv W(value.index()), W(value.index()), W(shift.index());
                lslv W(mask.index()), W(mask.index()), W(shift.index());
                extr W(dst.index()), W(dst.index()), W(value.index()), 31_i64;
                bfc W(mask.index()), 31_i64, 1_i64;
                cbnz W(mask.index()), 0_i64
            )?,
            Width::X64 => jit!(writer;
                clz X(shift.index()), X(mask.index());
                lslv X(value.index()), X(value.index()), X(shift.index());
                lslv X(mask.index()), X(mask.index()), X(shift.index());
                extr X(dst.index()), X(dst.index()), X(value.index()), 63_i64;
                bfc X(mask.index()), 63_i64, 1_i64;
                cbnz X(mask.index()), 0_i64
            )?,
        }
        let repeat = writer.pos() - 1;
        patch_relocation(writer, repeat, next, BranchRelocKind::Cbz19)?;
        let end = writer.pos();
        patch_relocation(writer, done, end, BranchRelocKind::Cbz19)?;
        self.finish(dst, spill)
    }

    fn working_copy(&mut self, value: ValueId, width: Width) -> Result<Gpr, CompileError> {
        let input = self.gpr_input(value, width)?;
        if input.is_temporary() {
            return Ok(input.register());
        }
        let copy = self.scratch.take()?;
        emit_move(&mut self.emitter.writer, width, copy, input.register())?;
        Ok(copy)
    }
}
