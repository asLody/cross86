use aarch64_asm::jit;
use aarch64_ir::{Opcode, ValueId};

use super::{CompileError, LowerCtx, Width, immediate, width};

impl LowerCtx<'_, '_, '_> {
    pub(in crate::compile::lower) fn funnel_shift(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        count: ValueId,
    ) -> Result<(), CompileError> {
        let width = width(self.value_type(result)?)?;
        let lhs = self.gpr_input(lhs, width)?;
        let lhs_register = lhs.register();
        let rhs = self.input(rhs, width)?;
        let (dst, spill) = self.output(result)?;
        let left = self.opcode() == Opcode::FunnelShiftLeft;

        if let Some(count) = immediate(self.emitter.superblock, count) {
            let count = (count as u8) & (width.bits() - 1);
            if count == 0 {
                let writer = &mut self.emitter.writer;
                match width {
                    Width::W32 => jit!(writer; mov W(dst.index()), W(lhs_register.index()))?,
                    Width::X64 => jit!(writer; mov X(dst.index()), X(lhs_register.index()))?,
                }
                return self.finish(dst, spill);
            }
            let shift = if left { width.bits() - count } else { count };
            let (high, low) = if left {
                (lhs_register, rhs)
            } else {
                (rhs, lhs_register)
            };
            let writer = &mut self.emitter.writer;
            match width {
                Width::W32 => jit!(writer;
                    extr W(dst.index()), W(high.index()), W(low.index()), #shift
                )?,
                Width::X64 => jit!(writer;
                    extr X(dst.index()), X(high.index()), X(low.index()), #shift
                )?,
            }
        } else {
            let count = self.input(count, Width::W32)?;
            let work = if lhs.is_temporary() && lhs_register != rhs {
                lhs_register
            } else {
                self.scratch.take()?
            };
            let writer = &mut self.emitter.writer;
            match (width, left) {
                (Width::W32, true) => jit!(writer;
                    lslv W(dst.index()), W(lhs_register.index()), W(count.index());
                    neg W(work.index()), W(count.index());
                    lsrv W(work.index()), W(rhs.index()), W(work.index());
                    cmp W(count.index()), #0_i64;
                    csel W(work.index()), WZR, W(work.index()), eq;
                    orr W(dst.index()), W(dst.index()), W(work.index())
                )?,
                (Width::W32, false) => jit!(writer;
                    lsrv W(dst.index()), W(lhs_register.index()), W(count.index());
                    neg W(work.index()), W(count.index());
                    lslv W(work.index()), W(rhs.index()), W(work.index());
                    cmp W(count.index()), #0_i64;
                    csel W(work.index()), WZR, W(work.index()), eq;
                    orr W(dst.index()), W(dst.index()), W(work.index())
                )?,
                (Width::X64, true) => jit!(writer;
                    lslv X(dst.index()), X(lhs_register.index()), X(count.index());
                    neg W(work.index()), W(count.index());
                    lsrv X(work.index()), X(rhs.index()), X(work.index());
                    cmp W(count.index()), #0_i64;
                    csel X(work.index()), XZR, X(work.index()), eq;
                    orr X(dst.index()), X(dst.index()), X(work.index())
                )?,
                (Width::X64, false) => jit!(writer;
                    lsrv X(dst.index()), X(lhs_register.index()), X(count.index());
                    neg W(work.index()), W(count.index());
                    lslv X(work.index()), X(rhs.index()), X(work.index());
                    cmp W(count.index()), #0_i64;
                    csel X(work.index()), XZR, X(work.index()), eq;
                    orr X(dst.index()), X(dst.index()), X(work.index())
                )?,
            }
        }
        self.finish(dst, spill)
    }
}
