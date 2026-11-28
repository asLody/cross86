use aarch64_asm::{BranchRelocKind, CodeWriter, enc, jit, patch_relocation};
use aarch64_ir::{FlagMask, IntegerSize, NzcvCondition, ParityControl, RmifControl, ValueId};

use crate::Gpr;
use crate::compile::condition::{Cond, MulExpr};
use crate::compile::selection::w32_upper_bits_zero;
use crate::compile::{Aarch64Features, CompileError};

use super::integer::{
    AluOp, Operand, Scratch, Width, emit_extract, emit_move, emit_nzcv, immediate, integer_bits,
    width,
};
use super::{Emitter, LowerCtx};

mod encode;
mod multiply;
mod rotate;
mod shift;
mod source;

#[derive(Copy, Clone)]
enum RmifSource {
    Preserve(Gpr),
    Clobber(Gpr),
}

impl LowerCtx<'_, '_, '_> {
    pub(super) fn load_pf(&mut self, result: ValueId) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let (dst, spill) = self.output(result)?;
        let pf = self.emitter.config.flags().pf();
        emit_move(self.writer(), Width::W32, dst, pf)?;
        self.finish(dst, spill)
    }

    pub(super) fn store_pf(&mut self, value: ValueId) -> Result<(), CompileError> {
        let value = self.input(value, Width::W32)?;
        let pf = self.emitter.config.flags().pf();
        emit_move(self.writer(), Width::W32, pf, value)?;
        Ok(())
    }

    pub(super) fn load_af(&mut self, result: ValueId) -> Result<(), CompileError> {
        let (dst, spill) = self.output(result)?;
        let af = self.emitter.config.flags().af();
        emit_move(self.writer(), Width::W32, dst, af)?;
        self.finish(dst, spill)
    }

    pub(super) fn store_af(&mut self, value: ValueId) -> Result<(), CompileError> {
        let value = self.input(value, Width::W32)?;
        let af = self.emitter.config.flags().af();
        emit_move(self.writer(), Width::W32, af, value)?;
        Ok(())
    }

    pub(super) fn load_nzcv(&mut self, result: ValueId) -> Result<(), CompileError> {
        let (dst, spill) = self.output(result)?;
        jit!(self.writer(); mrs X(dst.index()), S3_3_C4_C2_0)?;
        self.finish(dst, spill)
    }

    pub(super) fn store_nzcv(&mut self, value: ValueId) -> Result<(), CompileError> {
        let value = self.input(value, Width::W32)?;
        jit!(self.writer(); msr S3_3_C4_C2_0, X(value.index()))?;
        Ok(())
    }

    pub(super) fn write_rflags(
        &mut self,
        value: ValueId,
        condition: ValueId,
    ) -> Result<(), CompileError> {
        let mask =
            FlagMask::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        if mask.is_empty() || immediate(self.emitter.superblock, condition) == Some(0) {
            return Ok(());
        }

        let checkpoint = self.scratch.checkpoint();
        let skip = if immediate(self.emitter.superblock, condition).is_some() {
            None
        } else {
            let condition = self.input(condition, Width::W32)?;
            let branch = self.writer().pos();
            self.writer()
                .emit_word(enc::cbz(0, u32::from(condition.index()), 0))?;
            Some(branch)
        };
        let value = self.input(value, Width::W32)?;
        let flags = self.emitter.config.flags();
        let work = self.scratch.take()?;
        let nzcv = FlagMask::CF
            .union(FlagMask::ZF)
            .union(FlagMask::SF)
            .union(FlagMask::OF);
        let use_flagm = self
            .emitter
            .config
            .features
            .contains(Aarch64Features::FLAGM);
        let bit = if mask.contains(FlagMask::AF) || (!use_flagm && !mask.intersect(nzcv).is_empty())
        {
            Some(self.scratch.take()?)
        } else {
            None
        };

        let inverted = if !mask.intersect(FlagMask::PF.union(FlagMask::CF)).is_empty() {
            jit!(self.writer(); mvn W(work.index()), W(value.index()))?;
            Some(work)
        } else {
            None
        };

        if mask.contains(FlagMask::PF) {
            let inverted = inverted.unwrap_or_else(|| unreachable!("PF requires inverted flags"));
            jit!(self.writer(); ubfx W(flags.pf().index()), W(inverted.index()), #2, #1)?;
        }
        if mask.contains(FlagMask::AF) {
            let bit = bit.unwrap_or_else(|| unreachable!("AF requires a bit register"));
            jit!(self.writer();
                ubfx W(bit.index()), W(value.index()), #4, #1;
                eor W(flags.af().index()), W(flags.pf().index()), W(bit.index()), lsl #4
            )?;
        }

        if !mask.intersect(nzcv).is_empty() {
            let fields = [
                (FlagMask::SF, 7_u8, 3_u8, false),
                (FlagMask::ZF, 6, 2, false),
                (FlagMask::CF, 0, 1, true),
                (FlagMask::OF, 11, 0, false),
            ];
            if use_flagm {
                for (flag, source_bit, destination_bit, invert) in fields {
                    if !mask.contains(flag) {
                        continue;
                    }
                    let source = if invert {
                        inverted.unwrap_or_else(|| unreachable!("CF requires inverted flags"))
                    } else {
                        value
                    };
                    let rotate = (64 + source_bit - destination_bit) & 63;
                    let control = RmifControl::new(rotate, 1 << destination_bit)
                        .unwrap_or_else(|| unreachable!("packed flag RMIF is valid"));
                    self.rmif_register(source, control)?;
                }
            } else {
                let state = self.scratch.take()?;
                let bit =
                    bit.unwrap_or_else(|| unreachable!("NZCV fallback requires a bit register"));
                jit!(self.writer(); mrs X(state.index()), S3_3_C4_C2_0)?;
                for (flag, source_bit, destination_bit, invert) in fields {
                    if !mask.contains(flag) {
                        continue;
                    }
                    let source = if invert {
                        inverted.unwrap_or_else(|| unreachable!("CF requires inverted flags"))
                    } else {
                        value
                    };
                    let source_bit = i64::from(source_bit);
                    let destination_bit = i64::from(destination_bit) + 28;
                    jit!(self.writer();
                        ubfx W(bit.index()), W(source.index()), #source_bit, #1;
                        bfi W(state.index()), W(bit.index()), #destination_bit, #1
                    )?;
                }
                jit!(self.writer(); msr S3_3_C4_C2_0, X(state.index()))?;
            }
        }

        if let Some(branch) = skip {
            let done = self.writer().pos();
            patch_relocation(self.writer(), branch, done, BranchRelocKind::Cbz19)?;
        }
        self.scratch.restore(checkpoint);
        Ok(())
    }

    pub(super) fn icmp(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let condition = aarch64_ir::NzcvControl::decode(self.aux())
            .map(aarch64_ir::NzcvControl::condition)
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        emit_compare(
            self.emitter,
            self.scratch,
            lhs,
            rhs,
            Cond::from_nzcv(condition),
        )?;
        let (dst, spill) = self.output(result)?;
        jit!(self.writer(); cset W(dst.index()), Cond(condition as u8))?;
        self.finish(dst, spill)
    }

    pub(super) fn signed_mul_rflags(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        low: ValueId,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(lhs)?;
        let expression = MulExpr {
            lhs,
            rhs,
            ty,
            bits: integer_bits(ty)?,
        };
        let (dst, spill) = self.output(result)?;
        FlagEmitter::new(self.emitter, self.scratch).emit_multiply_word(expression, low, dst)?;
        self.finish(dst, spill)
    }

    pub(super) fn nzcv_select(&mut self, result: ValueId) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let condition =
            NzcvCondition::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let (dst, spill) = self.output(result)?;
        jit!(self.writer(); cset W(dst.index()), Cond(condition as u8))?;
        self.finish(dst, spill)
    }

    pub(super) fn parity(&mut self, result: ValueId, raw: ValueId) -> Result<(), CompileError> {
        let control =
            ParityControl::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let (dst, spill) = self.output(result)?;
        let raw = self.input(raw, Width::W32)?;
        if control.boolean_input() {
            if control.invert() {
                jit!(self.writer(); eor W(dst.index()), W(raw.index()), #1)?;
            } else {
                emit_move(self.writer(), Width::W32, dst, raw)?;
            }
            return self.finish(dst, spill);
        }
        let writer = self.writer();
        jit!(writer;
            eor W(dst.index()), W(raw.index()), W(raw.index()), lsr #4;
            eor W(dst.index()), W(dst.index()), W(dst.index()), lsr #2
        )?;
        if control.invert() {
            jit!(writer; eon W(dst.index()), W(dst.index()), W(dst.index()), lsr #1)?;
        } else {
            jit!(writer; eor W(dst.index()), W(dst.index()), W(dst.index()), lsr #1)?;
        }
        if control.mask() {
            jit!(writer; and W(dst.index()), W(dst.index()), #1)?;
        }
        self.finish(dst, spill)
    }

    pub(super) fn carry_invert(&mut self) -> Result<(), CompileError> {
        emit_carry_invert(self.emitter, &mut self.scratch)
    }

    pub(super) fn rmif_nzcv(&mut self, value: ValueId) -> Result<(), CompileError> {
        let control =
            RmifControl::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let value = self.input(value, Width::X64)?;
        self.rmif_register(value, control)
    }

    fn rmif_register(&mut self, value: Gpr, control: RmifControl) -> Result<(), CompileError> {
        self.rmif(RmifSource::Preserve(value), control)
    }

    fn rmif_temporary(&mut self, value: Gpr, control: RmifControl) -> Result<(), CompileError> {
        self.rmif(RmifSource::Clobber(value), control)
    }

    fn rmif(&mut self, source: RmifSource, control: RmifControl) -> Result<(), CompileError> {
        let value = match source {
            RmifSource::Preserve(value) | RmifSource::Clobber(value) => value,
        };
        if self
            .emitter
            .config
            .features
            .contains(Aarch64Features::FLAGM)
        {
            self.emitter.writer.emit_word(enc::rmif(
                value.index().into(),
                u32::from(control.rotate()),
                u32::from(control.mask()),
            ))?;
            return Ok(());
        }

        let checkpoint = self.scratch.checkpoint();
        let rotated = if control.rotate() == 0 {
            value
        } else {
            let rotated = match source {
                RmifSource::Preserve(_) => self.scratch.take()?,
                RmifSource::Clobber(value) => value,
            };
            let rotate = i64::from(control.rotate());
            jit!(self.writer(); ror X(rotated.index()), X(value.index()), #rotate)?;
            rotated
        };
        let nzcv = self.scratch.take()?;
        let insert = self.scratch.take()?;
        jit!(self.writer(); mrs X(nzcv.index()), S3_3_C4_C2_0)?;
        for bit in 0..4_u8 {
            if control.mask() & (1 << bit) != 0 {
                let destination = i64::from(28 + bit);
                let source = i64::from(bit);
                jit!(self.writer();
                    ubfx W(insert.index()), W(rotated.index()), #source, #1;
                    bfi W(nzcv.index()), W(insert.index()), #destination, #1
                )?;
            }
        }
        jit!(self.writer(); msr S3_3_C4_C2_0, X(nzcv.index()))?;
        self.scratch.restore(checkpoint);
        Ok(())
    }

    pub(super) fn set_small_nzv(&mut self, value: ValueId) -> Result<(), CompileError> {
        let size = IntegerSize::decode(self.aux())
            .filter(|size| matches!(size, IntegerSize::I8 | IntegerSize::I16))
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let value = self.input(value, Width::W32)?;

        if self
            .emitter
            .config
            .features
            .contains(Aarch64Features::FLAGM)
        {
            let checkpoint = self.scratch.checkpoint();
            let saved = self.scratch.take()?;
            jit!(self.writer(); mrs X(saved.index()), S3_3_C4_C2_0)?;
            match size {
                IntegerSize::I8 => jit!(self.writer(); setf8 W(value.index()))?,
                IntegerSize::I16 => jit!(self.writer(); setf16 W(value.index()))?,
                IntegerSize::I32 | IntegerSize::I64 => unreachable!(),
            }
            self.emitter
                .writer
                .emit_word(enc::rmif(saved.index().into(), 28, 0b0010))?;
            self.scratch.restore(checkpoint);
            return Ok(());
        }

        let checkpoint = self.scratch.checkpoint();
        let saved = self.scratch.take()?;
        let flags = self.scratch.take()?;
        let work = self.scratch.take()?;
        let bits = i64::from(size.bits());
        let sign = bits - 1;
        let shift = 32 - bits;
        jit!(self.writer();
            mrs X(saved.index()), S3_3_C4_C2_0;
            eor W(flags.index()), W(value.index()), W(value.index()), lsr #1;
            ubfx W(flags.index()), W(flags.index()), #sign, #1;
            lsl W(work.index()), W(value.index()), #shift;
            adds WZR, W(work.index()), #0;
            mrs X(work.index()), S3_3_C4_C2_0;
            ubfx W(saved.index()), W(saved.index()), #29, #1;
            bfi X(work.index()), X(saved.index()), #29, #1;
            bfi X(work.index()), X(flags.index()), #28, #1;
            msr S3_3_C4_C2_0, X(work.index())
        )?;
        self.scratch.restore(checkpoint);
        Ok(())
    }

    pub(super) fn ax_flag(&mut self, inverted_overflow: ValueId) -> Result<(), CompileError> {
        if self
            .emitter
            .config
            .features
            .contains(Aarch64Features::FLAGM2)
        {
            jit!(self.writer(); axflag)?;
            return Ok(());
        }

        let inverted_overflow = self.input(inverted_overflow, Width::W32)?;
        let checkpoint = self.scratch.checkpoint();
        let equal = self.scratch.take()?;
        jit!(self.writer();
            csetm X(equal.index()), eq;
            ccmn X(inverted_overflow.index()), X(equal.index()), le, #2
        )?;
        self.scratch.restore(checkpoint);
        Ok(())
    }
}

pub(super) fn emit_carry_invert(
    emitter: &mut Emitter<'_, '_>,
    scratch: &mut Scratch,
) -> Result<(), CompileError> {
    if emitter.config.features.contains(Aarch64Features::FLAGM) {
        emitter.writer.emit_word(enc::cfinv())?;
        return Ok(());
    }
    let checkpoint = scratch.checkpoint();
    let nzcv = scratch.take()?;
    jit!(&mut emitter.writer;
        mrs X(nzcv.index()), S3_3_C4_C2_0;
        eor X(nzcv.index()), X(nzcv.index()), #(1_i64 << 29);
        msr S3_3_C4_C2_0, X(nzcv.index())
    )?;
    scratch.restore(checkpoint);
    Ok(())
}

struct FlagEmitter<'a, 'ir, 'code> {
    emitter: &'a mut Emitter<'ir, 'code>,
    scratch: Scratch,
}

impl FlagEmitter<'_, '_, '_> {
    fn compare(&mut self, lhs: ValueId, rhs: ValueId, condition: Cond) -> Result<(), CompileError> {
        let ty = self
            .emitter
            .superblock
            .value(lhs)
            .map(|value| value.ty())
            .ok_or(CompileError::InvalidValue(lhs))?;
        let bits = integer_bits(ty)?;
        if bits < 32 {
            return self.compare_narrow(lhs, rhs, bits, condition);
        }
        let width = width(ty)?;
        let lhs = self.input(lhs, width)?;
        let (op, rhs) = match immediate(self.emitter.superblock, rhs)
            .and_then(|value| AluOp::Sub.select_immediate(width, value))
        {
            Some((op, value)) => (op, Operand::Immediate(value)),
            None => (AluOp::Sub, Operand::Register(self.input(rhs, width)?)),
        };
        emit_nzcv(&mut self.emitter.writer, op, width, lhs, rhs)?;
        Ok(())
    }

    fn compare_narrow(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        bits: u8,
        condition: Cond,
    ) -> Result<(), CompileError> {
        let shift = 32 - bits;
        let lhs_id = lhs;
        let lhs = self.input(lhs, Width::W32)?;

        if let Some(rhs_imm) = immediate(self.emitter.superblock, rhs) {
            let mask = (1_u64 << bits) - 1;
            match condition {
                Cond::Eq | Cond::Ne | Cond::Cs | Cond::Cc | Cond::Hi | Cond::Ls => {
                    let rhs_unsigned = (rhs_imm as u64 & mask) as i64;
                    if let Some((AluOp::Sub, encoded)) =
                        AluOp::Sub.select_immediate(Width::W32, rhs_unsigned)
                    {
                        let target = if w32_upper_bits_zero(self.emitter.superblock, lhs_id, bits)? {
                            lhs
                        } else {
                            let work = self.scratch.take()?;
                            emit_extract(self.writer(), work, lhs, Width::W32, 0, bits, false)?;
                            work
                        };
                        emit_nzcv(
                            self.writer(),
                            AluOp::Sub,
                            Width::W32,
                            target,
                            Operand::Immediate(encoded),
                        )?;
                        return Ok(());
                    }
                }
                Cond::Lt | Cond::Ge | Cond::Le | Cond::Gt => {
                    let rhs_signed = i64::from(((rhs_imm as u32) << shift) as i32 >> shift);
                    if let Some((op, encoded)) = AluOp::Sub.select_immediate(Width::W32, rhs_signed)
                    {
                        let work = self.scratch.take()?;
                        emit_extract(self.writer(), work, lhs, Width::W32, 0, bits, true)?;
                        emit_nzcv(
                            self.writer(),
                            op,
                            Width::W32,
                            work,
                            Operand::Immediate(encoded),
                        )?;
                        return Ok(());
                    }
                }
                _ => {}
            }
            let aligned_lhs = self.scratch.take()?;
            jit!(self.writer();
                lsl W(aligned_lhs.index()), W(lhs.index()), #shift
            )?;
            let aligned_rhs = ((rhs_imm as u64 & mask) << shift) as i64;
            if let Some((AluOp::Sub, immediate)) =
                AluOp::Sub.select_immediate(Width::W32, aligned_rhs)
            {
                emit_nzcv(
                    self.writer(),
                    AluOp::Sub,
                    Width::W32,
                    aligned_lhs,
                    Operand::Immediate(immediate),
                )?;
                return Ok(());
            }
            let rhs = self.constant(Width::W32, aligned_rhs)?;
            emit_nzcv(
                self.writer(),
                AluOp::Sub,
                Width::W32,
                aligned_lhs,
                Operand::Register(rhs),
            )?;
            return Ok(());
        }

        if matches!(
            condition,
            Cond::Eq | Cond::Ne | Cond::Cs | Cond::Cc | Cond::Hi | Cond::Ls
        ) && w32_upper_bits_zero(self.emitter.superblock, lhs_id, bits)?
            && w32_upper_bits_zero(self.emitter.superblock, rhs, bits)?
        {
            let rhs = self.input(rhs, Width::W32)?;
            emit_nzcv(
                self.writer(),
                AluOp::Sub,
                Width::W32,
                lhs,
                Operand::Register(rhs),
            )?;
            return Ok(());
        }

        let aligned_lhs = self.scratch.take()?;
        jit!(self.writer();
            lsl W(aligned_lhs.index()), W(lhs.index()), #shift
        )?;
        let rhs = self.input(rhs, Width::W32)?;
        jit!(self.writer();
            subs WZR, W(aligned_lhs.index()), W(rhs.index()), lsl #shift
        )?;
        Ok(())
    }
}

pub(super) fn emit_compare(
    emitter: &mut Emitter<'_, '_>,
    scratch: Scratch,
    lhs: ValueId,
    rhs: ValueId,
    condition: Cond,
) -> Result<(), CompileError> {
    FlagEmitter::new(emitter, scratch).compare(lhs, rhs, condition)
}

impl<'a, 'ir, 'code> FlagEmitter<'a, 'ir, 'code> {
    const fn new(emitter: &'a mut Emitter<'ir, 'code>, scratch: Scratch) -> Self {
        Self { emitter, scratch }
    }

    fn writer(&mut self) -> &mut CodeWriter<'code> {
        &mut self.emitter.writer
    }

    fn emit_bool(&mut self, dst: Gpr, value: bool) -> Result<(), CompileError> {
        self.emitter
            .writer
            .emit_mov_imm(dst.index(), false, i64::from(value))?;
        Ok(())
    }
}
