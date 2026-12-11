use aarch64_asm::{BranchRelocKind, CodeWriter, enc, jit, patch_relocation};
use aarch64_ir::{
    AccessSize, EXT80_DISCARD_NZCV_BIT, FpCompareKind, ScalarF64ToIntOp, ScalarF64UnaryOp, ValueId,
    X87BinaryKind, X87Constant, X87StackIndex,
};

use super::integer::{Width, emit_constant as emit_i64_constant};
use super::{CompileError, LowerCtx};
use crate::{Gpr, GprClass, RegisterSet, StateBindings, VectorRegister};

fn emit_constant(
    writer: &mut CodeWriter<'_>,
    width: Width,
    reg: Gpr,
    value: u64,
) -> Result<(), CompileError> {
    emit_i64_constant(writer, width, reg, value as i64)?;
    Ok(())
}

fn emit_pack_ext80(
    writer: &mut CodeWriter<'_>,
    dst: VectorRegister,
    sig: Gpr,
    se: Gpr,
) -> Result<(), CompileError> {
    jit!(writer;
        fmov D(dst.index()), X(sig.index());
        ins V(dst.index()).h[4], W(se.index())
    )?;
    Ok(())
}

fn emit_unpack_ext80(
    writer: &mut CodeWriter<'_>,
    src: VectorRegister,
    sig: Gpr,
    se: Gpr,
) -> Result<(), CompileError> {
    jit!(writer;
        fmov X(sig.index()), D(src.index());
        umov W(se.index()), V(src.index()).h[4]
    )?;
    Ok(())
}

pub(super) fn emit_f64_to_ext80_gprs(
    writer: &mut CodeWriter<'_>,
    raw: Gpr,
    sig: Gpr,
    se: Gpr,
) -> Result<(), CompileError> {
    jit!(writer;
        ubfx X(sig.index()), X(raw.index()), #52, #11;
        lsr X(se.index()), X(raw.index()), #48;
        and W(se.index()), W(se.index()), #0x8000;
        sub W(sig.index()), W(sig.index()), #1;
        cmp W(sig.index()), #0x7fe
    )?;
    let cold = writer.pos();
    jit!(writer; b.hs 0_i64)?;
    jit!(writer;
        add W(sig.index()), W(sig.index()), #0x3000;
        add W(sig.index()), W(sig.index()), #0xc01;
        orr W(se.index()), W(se.index()), W(sig.index());
        lsl X(sig.index()), X(raw.index()), #11;
        orr X(sig.index()), X(sig.index()), #0x8000000000000000_u64
    )?;
    let done = writer.pos();
    writer.emit_word(enc::b(0))?;

    let cold_pos = writer.pos();
    patch_relocation(writer, cold, cold_pos, BranchRelocKind::BCond19)?;
    jit!(writer; cmp W(sig.index()), #0x7fe)?;
    let inf_nan = writer.pos();
    jit!(writer; b.eq 0_i64)?;
    jit!(writer; and X(sig.index()), X(raw.index()), #0x000fffffffffffff_u64)?;
    let is_zero = writer.pos();
    writer.emit_word(enc::cbz(1, u32::from(sig.index()), 0))?;
    jit!(writer;
        clz X(raw.index()), X(sig.index());
        lsl X(sig.index()), X(sig.index()), X(raw.index());
        neg W(raw.index()), W(raw.index());
        add W(raw.index()), W(raw.index()), #0x3000;
        add W(raw.index()), W(raw.index()), #0xc0c;
        orr W(se.index()), W(se.index()), W(raw.index())
    )?;
    let subnorm_done = writer.pos();
    writer.emit_word(enc::b(0))?;

    let inf_nan_pos = writer.pos();
    patch_relocation(writer, inf_nan, inf_nan_pos, BranchRelocKind::BCond19)?;
    jit!(writer;
        orr W(se.index()), W(se.index()), #0x7fff;
        and X(sig.index()), X(raw.index()), #0x000fffffffffffff_u64
    )?;
    let is_inf = writer.pos();
    writer.emit_word(enc::cbz(1, u32::from(sig.index()), 0))?;
    jit!(writer;
        lsl X(sig.index()), X(sig.index()), #11;
        orr X(sig.index()), X(sig.index()), #0xc000000000000000_u64
    )?;
    let nan_done = writer.pos();
    writer.emit_word(enc::b(0))?;

    let is_inf_pos = writer.pos();
    patch_relocation(writer, is_inf, is_inf_pos, BranchRelocKind::Cbz19)?;
    emit_constant(writer, Width::X64, sig, 0x8000_0000_0000_0000)?;

    let end = writer.pos();
    patch_relocation(writer, done, end, BranchRelocKind::B26)?;
    patch_relocation(writer, is_zero, end, BranchRelocKind::Cbz19)?;
    patch_relocation(writer, subnorm_done, end, BranchRelocKind::B26)?;
    patch_relocation(writer, nan_done, end, BranchRelocKind::B26)?;
    Ok(())
}

pub(super) fn emit_ext80_to_f64_gprs(
    writer: &mut CodeWriter<'_>,
    src_vec: VectorRegister,
    sig: Gpr,
    se: Gpr,
    out: Gpr,
) -> Result<(), CompileError> {
    emit_unpack_ext80(writer, src_vec, sig, se)?;
    jit!(writer;
        and W(out.index()), W(se.index()), #0x7fff;
        sub W(out.index()), W(out.index()), #0x3000;
        sub W(out.index()), W(out.index()), #0xc01;
        cmp W(out.index()), #0x7fe;
        ccmp X(sig.index()), #0, lo, #0
    )?;
    let cold = writer.pos();
    jit!(writer; b.pl 0_i64)?;

    jit!(writer;
        lsl X(out.index()), X(out.index()), #52;
        lsr W(se.index()), W(se.index()), #15;
        orr X(out.index()), X(out.index()), X(se.index()), lsl #63;
        and X(se.index()), X(sig.index()), #1;
        orr X(se.index()), X(se.index()), X(sig.index()), lsr #1;
        and X(sig.index()), X(se.index()), #0x3ff;
        add X(se.index()), X(se.index()), #0x200;
        lsr X(se.index()), X(se.index()), #10;
        cmp X(sig.index()), #0x200;
        bic X(sig.index()), X(se.index()), #1;
        csel X(se.index()), X(sig.index()), X(se.index()), eq;
        add X(out.index()), X(out.index()), X(se.index())
    )?;
    let done = writer.pos();
    writer.emit_word(enc::b(0))?;

    let cold_pos = writer.pos();
    patch_relocation(writer, cold, cold_pos, BranchRelocKind::BCond19)?;
    jit!(writer; and W(out.index()), W(se.index()), #0x7fff)?;
    let exp_zero = writer.pos();
    writer.emit_word(enc::cbz(0, u32::from(out.index()), 0))?;
    let unnormal = writer.pos();
    writer.emit_word(enc::tbz(1, 31, u32::from(sig.index()), 0))?;
    emit_constant(writer, Width::W32, se, 0x7fff)?;
    jit!(writer; cmp W(out.index()), W(se.index()))?;
    let exp_inf_nan = writer.pos();
    jit!(writer; b.eq 0_i64)?;
    emit_constant(writer, Width::W32, se, 0x43ff)?;
    jit!(writer; cmp W(out.index()), W(se.index()))?;
    let overflow = writer.pos();
    jit!(writer; b.hs 0_i64)?;

    emit_constant(writer, Width::W32, se, 0x3c01)?;
    jit!(writer;
        sub W(se.index()), W(se.index()), W(out.index());
        cmp W(se.index()), #53
    )?;
    let underflow = writer.pos();
    jit!(writer; b.hi 0_i64)?;
    jit!(writer;
        add W(se.index()), W(se.index()), #10;
        lsr X(out.index()), X(sig.index()), X(se.index());
        neg W(se.index()), W(se.index());
        lsl X(sig.index()), X(sig.index()), X(se.index());
        lsr X(se.index()), X(out.index()), #1
    )?;
    let sub_no_inc_g = writer.pos();
    writer.emit_word(enc::tbz(0, 0, u32::from(out.index()), 0))?;
    let sub_do_inc = writer.pos();
    writer.emit_word(enc::cbnz(1, u32::from(sig.index()), 0))?;
    let sub_no_inc_e = writer.pos();
    writer.emit_word(enc::tbz(0, 0, u32::from(se.index()), 0))?;
    let sub_do_inc_pos = writer.pos();
    patch_relocation(writer, sub_do_inc, sub_do_inc_pos, BranchRelocKind::Cbz19)?;
    jit!(writer; add X(se.index()), X(se.index()), #1)?;
    let sub_pack = writer.pos();
    patch_relocation(writer, sub_no_inc_g, sub_pack, BranchRelocKind::Tbz14)?;
    patch_relocation(writer, sub_no_inc_e, sub_pack, BranchRelocKind::Tbz14)?;
    jit!(writer;
        mov X(out.index()), X(se.index());
        umov W(se.index()), V(src_vec.index()).h[4];
        lsr W(se.index()), W(se.index()), #15;
        orr X(out.index()), X(out.index()), X(se.index()), lsl #63
    )?;
    let sub_done = writer.pos();
    writer.emit_word(enc::b(0))?;

    let exp_zero_pos = writer.pos();
    patch_relocation(writer, exp_zero, exp_zero_pos, BranchRelocKind::Cbz19)?;
    patch_relocation(writer, underflow, exp_zero_pos, BranchRelocKind::BCond19)?;
    jit!(writer;
        umov W(se.index()), V(src_vec.index()).h[4];
        lsr W(se.index()), W(se.index()), #15;
        lsl X(out.index()), X(se.index()), #63
    )?;
    let zero_done = writer.pos();
    writer.emit_word(enc::b(0))?;

    let unnormal_pos = writer.pos();
    patch_relocation(writer, unnormal, unnormal_pos, BranchRelocKind::Tbz14)?;
    emit_constant(writer, Width::X64, out, 0xfff8_0000_0000_0000)?;
    let unnormal_done = writer.pos();
    writer.emit_word(enc::b(0))?;

    let inf_nan_pos = writer.pos();
    patch_relocation(writer, exp_inf_nan, inf_nan_pos, BranchRelocKind::BCond19)?;
    jit!(writer; lsl X(se.index()), X(sig.index()), #1)?;
    let is_inf = writer.pos();
    writer.emit_word(enc::cbz(1, u32::from(se.index()), 0))?;
    jit!(writer;
        lsr X(sig.index()), X(sig.index()), #11;
        and X(sig.index()), X(sig.index()), #0x0007ffffffffffff_u64
    )?;
    emit_constant(writer, Width::X64, out, 0x7ff8_0000_0000_0000)?;
    jit!(writer;
        orr X(out.index()), X(out.index()), X(sig.index());
        umov W(se.index()), V(src_vec.index()).h[4];
        lsr W(se.index()), W(se.index()), #15;
        orr X(out.index()), X(out.index()), X(se.index()), lsl #63
    )?;
    let nan_done = writer.pos();
    writer.emit_word(enc::b(0))?;

    let ovf_inf_pos = writer.pos();
    patch_relocation(writer, overflow, ovf_inf_pos, BranchRelocKind::BCond19)?;
    patch_relocation(writer, is_inf, ovf_inf_pos, BranchRelocKind::Cbz19)?;
    emit_constant(writer, Width::X64, out, 0x7ff0_0000_0000_0000)?;
    jit!(writer;
        umov W(se.index()), V(src_vec.index()).h[4];
        lsr W(se.index()), W(se.index()), #15;
        orr X(out.index()), X(out.index()), X(se.index()), lsl #63
    )?;

    let end = writer.pos();
    patch_relocation(writer, done, end, BranchRelocKind::B26)?;
    patch_relocation(writer, sub_done, end, BranchRelocKind::B26)?;
    patch_relocation(writer, zero_done, end, BranchRelocKind::B26)?;
    patch_relocation(writer, unnormal_done, end, BranchRelocKind::B26)?;
    patch_relocation(writer, nan_done, end, BranchRelocKind::B26)?;
    Ok(())
}

pub(super) fn emit_ext80_to_f32_gprs(
    writer: &mut CodeWriter<'_>,
    src_vec: VectorRegister,
    sig: Gpr,
    se: Gpr,
    out: Gpr,
) -> Result<(), CompileError> {
    emit_unpack_ext80(writer, src_vec, sig, se)?;
    jit!(writer;
        and W(out.index()), W(se.index()), #0x7fff;
        sub W(out.index()), W(out.index()), #0x3000;
        sub W(out.index()), W(out.index()), #0xf81;
        cmp W(out.index()), #0xfe;
        ccmp X(sig.index()), #0, lo, #0
    )?;
    let cold = writer.pos();
    jit!(writer; b.pl 0_i64)?;

    jit!(writer;
        lsl W(out.index()), W(out.index()), #23;
        lsr W(se.index()), W(se.index()), #15;
        orr W(out.index()), W(out.index()), W(se.index()), lsl #31;
        lsr X(se.index()), X(sig.index()), #40;
        lsl X(sig.index()), X(sig.index()), #24;
        cmp X(sig.index()), #0
    )?;
    let no_inc_lt = writer.pos();
    jit!(writer; b.pl 0_i64)?;
    jit!(writer; lsl X(sig.index()), X(sig.index()), #1)?;
    let do_inc = writer.pos();
    writer.emit_word(enc::cbnz(1, u32::from(sig.index()), 0))?;
    let no_inc_even = writer.pos();
    writer.emit_word(enc::tbz(0, 0, u32::from(se.index()), 0))?;
    let do_inc_pos = writer.pos();
    patch_relocation(writer, do_inc, do_inc_pos, BranchRelocKind::Cbz19)?;
    jit!(writer; add W(se.index()), W(se.index()), #1)?;
    let add_pack = writer.pos();
    patch_relocation(writer, no_inc_lt, add_pack, BranchRelocKind::BCond19)?;
    patch_relocation(writer, no_inc_even, add_pack, BranchRelocKind::Tbz14)?;
    jit!(writer; add W(out.index()), W(out.index()), W(se.index()))?;
    let done = writer.pos();
    writer.emit_word(enc::b(0))?;

    let cold_pos = writer.pos();
    patch_relocation(writer, cold, cold_pos, BranchRelocKind::BCond19)?;
    jit!(writer; and W(out.index()), W(se.index()), #0x7fff)?;
    let exp_zero = writer.pos();
    writer.emit_word(enc::cbz(0, u32::from(out.index()), 0))?;
    let unnormal = writer.pos();
    writer.emit_word(enc::tbz(1, 31, u32::from(sig.index()), 0))?;
    emit_constant(writer, Width::W32, se, 0x7fff)?;
    jit!(writer; cmp W(out.index()), W(se.index()))?;
    let exp_inf_nan = writer.pos();
    jit!(writer; b.eq 0_i64)?;
    emit_constant(writer, Width::W32, se, 0x407f)?;
    jit!(writer; cmp W(out.index()), W(se.index()))?;
    let overflow = writer.pos();
    jit!(writer; b.hs 0_i64)?;

    emit_constant(writer, Width::W32, se, 0x3f81)?;
    jit!(writer;
        sub W(se.index()), W(se.index()), W(out.index());
        cmp W(se.index()), #24
    )?;
    let underflow = writer.pos();
    jit!(writer; b.hi 0_i64)?;
    jit!(writer;
        add W(se.index()), W(se.index()), #39;
        lsr X(out.index()), X(sig.index()), X(se.index());
        neg W(se.index()), W(se.index());
        lsl X(sig.index()), X(sig.index()), X(se.index());
        lsr X(se.index()), X(out.index()), #1
    )?;
    let sub_no_inc_g = writer.pos();
    writer.emit_word(enc::tbz(0, 0, u32::from(out.index()), 0))?;
    let sub_do_inc = writer.pos();
    writer.emit_word(enc::cbnz(1, u32::from(sig.index()), 0))?;
    let sub_no_inc_e = writer.pos();
    writer.emit_word(enc::tbz(0, 0, u32::from(se.index()), 0))?;
    let sub_do_inc_pos = writer.pos();
    patch_relocation(writer, sub_do_inc, sub_do_inc_pos, BranchRelocKind::Cbz19)?;
    jit!(writer; add W(se.index()), W(se.index()), #1)?;
    let sub_pack = writer.pos();
    patch_relocation(writer, sub_no_inc_g, sub_pack, BranchRelocKind::Tbz14)?;
    patch_relocation(writer, sub_no_inc_e, sub_pack, BranchRelocKind::Tbz14)?;
    jit!(writer;
        mov W(out.index()), W(se.index());
        umov W(se.index()), V(src_vec.index()).h[4];
        lsr W(se.index()), W(se.index()), #15;
        orr W(out.index()), W(out.index()), W(se.index()), lsl #31
    )?;
    let sub_done = writer.pos();
    writer.emit_word(enc::b(0))?;

    let exp_zero_pos = writer.pos();
    patch_relocation(writer, exp_zero, exp_zero_pos, BranchRelocKind::Cbz19)?;
    patch_relocation(writer, underflow, exp_zero_pos, BranchRelocKind::BCond19)?;
    jit!(writer;
        umov W(se.index()), V(src_vec.index()).h[4];
        lsr W(se.index()), W(se.index()), #15;
        lsl W(out.index()), W(se.index()), #31
    )?;
    let zero_done = writer.pos();
    writer.emit_word(enc::b(0))?;

    let unnormal_pos = writer.pos();
    patch_relocation(writer, unnormal, unnormal_pos, BranchRelocKind::Tbz14)?;
    emit_constant(writer, Width::W32, out, 0xffc0_0000)?;
    let unnormal_done = writer.pos();
    writer.emit_word(enc::b(0))?;

    let inf_nan_pos = writer.pos();
    patch_relocation(writer, exp_inf_nan, inf_nan_pos, BranchRelocKind::BCond19)?;
    jit!(writer; lsl X(se.index()), X(sig.index()), #1)?;
    let is_inf = writer.pos();
    writer.emit_word(enc::cbz(1, u32::from(se.index()), 0))?;
    jit!(writer;
        lsr X(sig.index()), X(sig.index()), #40;
        and W(sig.index()), W(sig.index()), #0x003fffff
    )?;
    emit_constant(writer, Width::W32, out, 0x7fc0_0000)?;
    jit!(writer;
        orr W(out.index()), W(out.index()), W(sig.index());
        umov W(se.index()), V(src_vec.index()).h[4];
        lsr W(se.index()), W(se.index()), #15;
        orr W(out.index()), W(out.index()), W(se.index()), lsl #31
    )?;
    let nan_done = writer.pos();
    writer.emit_word(enc::b(0))?;

    let ovf_inf_pos = writer.pos();
    patch_relocation(writer, overflow, ovf_inf_pos, BranchRelocKind::BCond19)?;
    patch_relocation(writer, is_inf, ovf_inf_pos, BranchRelocKind::Cbz19)?;
    emit_constant(writer, Width::W32, out, 0x7f80_0000)?;
    jit!(writer;
        umov W(se.index()), V(src_vec.index()).h[4];
        lsr W(se.index()), W(se.index()), #15;
        orr W(out.index()), W(out.index()), W(se.index()), lsl #31
    )?;

    let end = writer.pos();
    patch_relocation(writer, done, end, BranchRelocKind::B26)?;
    patch_relocation(writer, sub_done, end, BranchRelocKind::B26)?;
    patch_relocation(writer, zero_done, end, BranchRelocKind::B26)?;
    patch_relocation(writer, unnormal_done, end, BranchRelocKind::B26)?;
    patch_relocation(writer, nan_done, end, BranchRelocKind::B26)?;
    Ok(())
}

fn emit_ext80_reg_call(
    writer: &mut CodeWriter<'_>,
    state: Gpr,
    entry_offset: u32,
    spill_offset: u32,
    scratch_bank: RegisterSet<GprClass>,
    free_gprs: RegisterSet<GprClass>,
    op: u32,
    a: VectorRegister,
    b: Option<VectorRegister>,
    dst: VectorRegister,
) -> Result<(), CompileError> {
    let mut bank_iter = scratch_bank.iter();
    let (Some(s0), Some(s1), Some(s2), Some(s3)) = (
        bank_iter.next(),
        bank_iter.next(),
        bank_iter.next(),
        bank_iter.next(),
    ) else {
        return Err(CompileError::InvalidStateRegisters);
    };
    let x30 = Gpr::new(30).unwrap_or_else(|| unreachable!());
    let args_free = free_gprs.contains(s0)
        && free_gprs.contains(s1)
        && free_gprs.contains(s2)
        && free_gprs.contains(s3);
    let lr_free = free_gprs.contains(x30);
    let spill_base = spill_offset / 8;
    let state_idx = u32::from(state.index());
    if !args_free {
        writer.emit_word(enc::str_uoff(1, u32::from(s0.index()), state_idx, spill_base))?;
        writer.emit_word(enc::str_uoff(1, u32::from(s1.index()), state_idx, spill_base + 1))?;
        writer.emit_word(enc::str_uoff(1, u32::from(s2.index()), state_idx, spill_base + 2))?;
        writer.emit_word(enc::str_uoff(1, u32::from(s3.index()), state_idx, spill_base + 3))?;
        writer.emit_word(enc::str_uoff(1, 30, state_idx, spill_base + 4))?;
    } else if !lr_free {
        writer.emit_word(enc::str_uoff(1, 30, state_idx, spill_base + 4))?;
    }

    emit_unpack_ext80(writer, a, s0, s1)?;
    if let Some(b) = b {
        emit_unpack_ext80(writer, b, s2, s3)?;
    }
    if op != 0 {
        let op_mask = u64::from(op) << 16;
        jit!(writer; orr W(s1.index()), W(s1.index()), #op_mask)?;
    }
    writer.emit_word(enc::ldr_uoff(
        1,
        30,
        state_idx,
        entry_offset / 8,
    ))?;
    writer.emit_word(enc::blr(30))?;
    emit_pack_ext80(writer, dst, s0, s1)?;

    if !args_free {
        writer.emit_word(enc::ldr_uoff(1, 30, state_idx, spill_base + 4))?;
        writer.emit_word(enc::ldr_uoff(1, u32::from(s3.index()), state_idx, spill_base + 3))?;
        writer.emit_word(enc::ldr_uoff(1, u32::from(s2.index()), state_idx, spill_base + 2))?;
        writer.emit_word(enc::ldr_uoff(1, u32::from(s1.index()), state_idx, spill_base + 1))?;
        writer.emit_word(enc::ldr_uoff(1, u32::from(s0.index()), state_idx, spill_base))?;
    } else if !lr_free {
        writer.emit_word(enc::ldr_uoff(1, 30, state_idx, spill_base + 4))?;
    }
    Ok(())
}

impl LowerCtx<'_, '_, '_> {
    pub(super) fn x87_read_relative_ext80<B: StateBindings>(
        &mut self,
        bindings: &B,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let discard_nzcv = (self.aux() & EXT80_DISCARD_NZCV_BIT) != 0;
        let rel = X87StackIndex::decode(self.aux() & !EXT80_DISCARD_NZCV_BIT)
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let (dst, spill) = self.output_vector(result)?;
        let t0 = self.scratch.take()?;
        let t1 = self.scratch.take()?;
        let t2 = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let metadata_offset = i64::from(layout.metadata().get());
        let stack_offset = i64::from(layout.stack().get());
        let signexp_offset = i64::from(layout.precise_signexp().get());
        let signif_offset = i64::from(layout.precise_signif().get());
        let writer = &mut self.emitter.writer;

        jit!(writer;
            ldr W(t1.index()), [X(state.index()), #metadata_offset];
            and W(t0.index()), W(t1.index()), #7
        )?;
        if rel != X87StackIndex::TOP {
            let offset = i64::from(rel.get());
            jit!(writer;
                add W(t0.index()), W(t0.index()), #offset;
                and W(t0.index()), W(t0.index()), #7
            )?;
        }
        jit!(writer; lsr W(t1.index()), W(t1.index()), W(t0.index()))?;
        let not_precise = writer.pos();
        writer.emit_word(enc::tbz(0, 16, u32::from(t1.index()), 0))?;

        jit!(writer;
            add X(t1.index()), X(state.index()), #signif_offset;
            ldr X(t1.index()), [X(t1.index()), X(t0.index()), lsl #3];
            add X(t2.index()), X(state.index()), #signexp_offset;
            ldrh W(t2.index()), [X(t2.index()), X(t0.index()), lsl #1]
        )?;
        let pack_pos = writer.pos();
        writer.emit_word(enc::b(0))?;

        let f64_pos = writer.pos();
        patch_relocation(writer, not_precise, f64_pos, BranchRelocKind::Tbz14)?;
        jit!(writer;
            add X(t1.index()), X(state.index()), #stack_offset;
            ldr X(t0.index()), [X(t1.index()), X(t0.index()), lsl #3]
        )?;
        if !discard_nzcv {
            jit!(writer;
                mrs X(t1.index()), S3_3_C4_C2_0;
                fmov D(dst.index()), X(t1.index())
            )?;
        }
        emit_f64_to_ext80_gprs(writer, t0, t1, t2)?;
        if !discard_nzcv {
            jit!(writer;
                fmov X(t0.index()), D(dst.index());
                msr S3_3_C4_C2_0, X(t0.index())
            )?;
        }

        let end_pack = writer.pos();
        patch_relocation(writer, pack_pos, end_pack, BranchRelocKind::B26)?;
        emit_pack_ext80(writer, dst, t1, t2)?;
        self.finish_vector(dst, spill)
    }

    pub(super) fn x87_write_relative_ext80<B: StateBindings>(
        &mut self,
        bindings: &B,
        value: ValueId,
    ) -> Result<(), CompileError> {
        let rel = X87StackIndex::decode(self.aux() & !EXT80_DISCARD_NZCV_BIT)
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let value = self.input_vector(value)?;
        let t0 = self.scratch.take()?;
        let t1 = self.scratch.take()?;
        let t2 = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let metadata_offset = i64::from(layout.metadata().get());
        let stack_offset = i64::from(layout.stack().get());
        let signexp_offset = i64::from(layout.precise_signexp().get());
        let signif_offset = i64::from(layout.precise_signif().get());
        let writer = &mut self.emitter.writer;

        jit!(writer; ldrb W(t0.index()), [X(state.index()), #metadata_offset])?;
        if rel != X87StackIndex::TOP {
            let offset = i64::from(rel.get());
            jit!(writer; add W(t0.index()), W(t0.index()), #offset)?;
        }
        jit!(writer;
            and W(t0.index()), W(t0.index()), #7;
            fmov X(t2.index()), D(value.index());
            add X(t1.index()), X(state.index()), #signif_offset;
            str X(t2.index()), [X(t1.index()), X(t0.index()), lsl #3];
            umov W(t2.index()), V(value.index()).h[4];
            add X(t1.index()), X(state.index()), #signexp_offset;
            strh W(t2.index()), [X(t1.index()), X(t0.index()), lsl #1]
        )?;
        emit_ext80_to_f64_gprs(writer, value, t0, t1, t2)?;
        jit!(writer; ldrb W(t0.index()), [X(state.index()), #metadata_offset])?;
        if rel != X87StackIndex::TOP {
            let offset = i64::from(rel.get());
            jit!(writer; add W(t0.index()), W(t0.index()), #offset)?;
        }
        jit!(writer;
            and W(t0.index()), W(t0.index()), #7;
            add X(t1.index()), X(state.index()), #stack_offset;
            str X(t2.index()), [X(t1.index()), X(t0.index()), lsl #3]
        )?;
        Ok(())
    }

    pub(super) fn ext80_const(&mut self, result: ValueId) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let constant =
            X87Constant::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let (dst, spill) = self.output_vector(result)?;
        if constant == X87Constant::Zero {
            jit!(self.writer(); movi V(dst.index()).b16, #0)?;
            return self.finish_vector(dst, spill);
        }
        let sig = self.scratch.take()?;
        let se = self.scratch.take()?;
        let writer = &mut self.emitter.writer;
        emit_constant(writer, Width::X64, sig, constant.significand())?;
        emit_constant(writer, Width::W32, se, u64::from(constant.sign_exponent()))?;
        emit_pack_ext80(writer, dst, sig, se)?;
        self.finish_vector(dst, spill)
    }

    pub(super) fn f64_to_ext80(
        &mut self,
        input: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output_vector(result)?;
        let raw = self.scratch.take()?;
        let sig = self.scratch.take()?;
        let se = self.scratch.take()?;
        let writer = &mut self.emitter.writer;
        jit!(writer; fmov X(raw.index()), D(input.index()))?;
        emit_f64_to_ext80_gprs(writer, raw, sig, se)?;
        emit_pack_ext80(writer, dst, sig, se)?;
        self.finish_vector(dst, spill)
    }

    pub(super) fn i64_to_ext80(
        &mut self,
        input: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let input = self.input(input, Width::X64)?;
        let (dst, spill) = self.output_vector(result)?;
        let sig = self.scratch.take()?;
        let se = self.scratch.take()?;
        let writer = &mut self.emitter.writer;

        let is_zero = writer.pos();
        writer.emit_word(enc::cbz(1, u32::from(input.index()), 0))?;
        jit!(writer;
            cmp X(input.index()), #0;
            neg X(sig.index()), X(input.index());
            csel X(sig.index()), X(sig.index()), X(input.index()), lt;
            clz X(se.index()), X(sig.index());
            lsl X(sig.index()), X(sig.index()), X(se.index());
            neg W(se.index()), W(se.index());
            add W(se.index()), W(se.index()), #0x4000;
            add W(se.index()), W(se.index()), #0x3e
        )?;
        let is_pos = writer.pos();
        writer.emit_word(enc::tbz(1, 31, u32::from(input.index()), 0))?;
        jit!(writer; orr W(se.index()), W(se.index()), #0x8000)?;
        let pack_pos = writer.pos();
        patch_relocation(writer, is_pos, pack_pos, BranchRelocKind::Tbz14)?;
        emit_pack_ext80(writer, dst, sig, se)?;
        let done = writer.pos();
        writer.emit_word(enc::b(0))?;

        let zero_pos = writer.pos();
        patch_relocation(writer, is_zero, zero_pos, BranchRelocKind::Cbz19)?;
        jit!(writer; movi V(dst.index()).b16, #0)?;

        let end = writer.pos();
        patch_relocation(writer, done, end, BranchRelocKind::B26)?;
        self.finish_vector(dst, spill)
    }

    pub(super) fn ext80_to_f32(
        &mut self,
        input: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output_vector(result)?;
        let sig = self.scratch.take()?;
        let se = self.scratch.take()?;
        let out = self.scratch.take()?;
        let writer = &mut self.emitter.writer;
        emit_ext80_to_f32_gprs(writer, input, sig, se, out)?;
        jit!(writer; fmov S(dst.index()), W(out.index()))?;
        self.finish_vector(dst, spill)
    }

    pub(super) fn ext80_to_f64(
        &mut self,
        input: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output_vector(result)?;
        let sig = self.scratch.take()?;
        let se = self.scratch.take()?;
        let out = self.scratch.take()?;
        let writer = &mut self.emitter.writer;
        emit_ext80_to_f64_gprs(writer, input, sig, se, out)?;
        jit!(writer; fmov D(dst.index()), X(out.index()))?;
        self.finish_vector(dst, spill)
    }

    pub(super) fn ext80_to_int(
        &mut self,
        input: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let operation = ScalarF64ToIntOp::decode(self.aux() & !EXT80_DISCARD_NZCV_BIT)
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output(result)?;
        let sig = self.scratch.take()?;
        let tmp = self.scratch.take()?;
        let (max_e, indefinite, max_pos_limit) = match operation.size() {
            AccessSize::Word => (14_u64, 0x8000_u64, 0x8000_u64),
            AccessSize::Dword => (30_u64, 0x8000_0000_u64, 0x8000_0000_u64),
            AccessSize::Qword => (62_u64, 0x8000_0000_0000_0000_u64, 0x8000_0000_0000_0000_u64),
            _ => return Err(CompileError::InvalidInstruction(self.inst)),
        };
        let truncate = operation.truncates();
        let writer = &mut self.emitter.writer;

        emit_unpack_ext80(writer, input, sig, tmp)?;
        jit!(writer; and W(tmp.index()), W(tmp.index()), #0x7fff)?;
        let exp_zero = writer.pos();
        writer.emit_word(enc::cbz(0, u32::from(tmp.index()), 0))?;
        let unnormal = writer.pos();
        writer.emit_word(enc::tbz(1, 31, u32::from(sig.index()), 0))?;
        emit_constant(writer, Width::W32, dst, 0x3fff)?;
        jit!(writer; subs W(tmp.index()), W(tmp.index()), W(dst.index()))?;
        let lt_one = writer.pos();
        jit!(writer; b.lt 0_i64)?;
        jit!(writer; cmp W(tmp.index()), #max_e)?;
        let too_big = writer.pos();
        jit!(writer; b.hi 0_i64)?;

        jit!(writer;
            mov W(dst.index()), #63;
            sub W(dst.index()), W(dst.index()), W(tmp.index());
            lsr X(dst.index()), X(sig.index()), X(dst.index())
        )?;
        let mut round_ovf = None;
        if !truncate {
            jit!(writer;
                add W(tmp.index()), W(tmp.index()), #1;
                lsl X(sig.index()), X(sig.index()), X(tmp.index());
                cmp X(sig.index()), #0
            )?;
            let no_inc_lt = writer.pos();
            jit!(writer; b.pl 0_i64)?;
            jit!(writer; lsl X(sig.index()), X(sig.index()), #1)?;
            let do_inc = writer.pos();
            writer.emit_word(enc::cbnz(1, u32::from(sig.index()), 0))?;
            let no_inc_even = writer.pos();
            writer.emit_word(enc::tbz(0, 0, u32::from(dst.index()), 0))?;
            let do_inc_pos = writer.pos();
            patch_relocation(writer, do_inc, do_inc_pos, BranchRelocKind::Cbz19)?;
            jit!(writer; add X(dst.index()), X(dst.index()), #1)?;
            emit_constant(writer, Width::X64, tmp, max_pos_limit)?;
            jit!(writer;
                umov W(sig.index()), V(input.index()).h[4];
                lsr W(sig.index()), W(sig.index()), #15;
                cmp X(dst.index()), X(tmp.index());
                ccmp W(sig.index()), #1, eq, #2
            )?;
            let ovf = writer.pos();
            jit!(writer; b.lo 0_i64)?;
            round_ovf = Some(ovf);
            let done_round = writer.pos();
            patch_relocation(writer, no_inc_lt, done_round, BranchRelocKind::BCond19)?;
            patch_relocation(writer, no_inc_even, done_round, BranchRelocKind::Tbz14)?;
        }
        jit!(writer;
            umov W(sig.index()), V(input.index()).h[4];
            tst W(sig.index()), #0x8000;
            neg X(tmp.index()), X(dst.index());
            csel X(dst.index()), X(tmp.index()), X(dst.index()), ne
        )?;
        let done = writer.pos();
        writer.emit_word(enc::b(0))?;

        let lt_one_pos = writer.pos();
        patch_relocation(writer, lt_one, lt_one_pos, BranchRelocKind::BCond19)?;
        let (lt_one_done, lt_one_one_done) = if truncate {
            jit!(writer; mov X(dst.index()), #0)?;
            let pos = writer.pos();
            writer.emit_word(enc::b(0))?;
            (Some(pos), None)
        } else {
            jit!(writer; cmn W(tmp.index()), #1)?;
            let round_zero = writer.pos();
            jit!(writer; b.ne 0_i64)?;
            jit!(writer;
                lsl X(sig.index()), X(sig.index()), #1;
                cmp X(sig.index()), #0
            )?;
            let exact_half = writer.pos();
            jit!(writer; b.eq 0_i64)?;
            jit!(writer;
                mov X(dst.index()), #1;
                umov W(sig.index()), V(input.index()).h[4];
                tst W(sig.index()), #0x8000;
                neg X(tmp.index()), X(dst.index());
                csel X(dst.index()), X(tmp.index()), X(dst.index()), ne
            )?;
            let one_done = writer.pos();
            writer.emit_word(enc::b(0))?;
            let zero_pos = writer.pos();
            patch_relocation(writer, round_zero, zero_pos, BranchRelocKind::BCond19)?;
            patch_relocation(writer, exact_half, zero_pos, BranchRelocKind::BCond19)?;
            jit!(writer; mov X(dst.index()), #0)?;
            let pos = writer.pos();
            writer.emit_word(enc::b(0))?;
            (Some(pos), Some(one_done))
        };

        let exp_zero_pos = writer.pos();
        patch_relocation(writer, exp_zero, exp_zero_pos, BranchRelocKind::Cbz19)?;
        jit!(writer; mov X(dst.index()), #0)?;
        let zero_done = writer.pos();
        writer.emit_word(enc::b(0))?;

        let indef_pos = writer.pos();
        patch_relocation(writer, unnormal, indef_pos, BranchRelocKind::Tbz14)?;
        patch_relocation(writer, too_big, indef_pos, BranchRelocKind::BCond19)?;
        if let Some(ovf) = round_ovf {
            patch_relocation(writer, ovf, indef_pos, BranchRelocKind::BCond19)?;
        }
        emit_constant(writer, Width::X64, dst, indefinite)?;

        let end = writer.pos();
        patch_relocation(writer, done, end, BranchRelocKind::B26)?;
        if let Some(d) = lt_one_done {
            patch_relocation(writer, d, end, BranchRelocKind::B26)?;
        }
        if let Some(d) = lt_one_one_done {
            patch_relocation(writer, d, end, BranchRelocKind::B26)?;
        }
        patch_relocation(writer, zero_done, end, BranchRelocKind::B26)?;
        self.finish(dst, spill)
    }

    pub(super) fn ext80_unary<B: StateBindings>(
        &mut self,
        bindings: &B,
        input: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let op = ScalarF64UnaryOp::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output_vector(result)?;
        match op {
            ScalarF64UnaryOp::Negate | ScalarF64UnaryOp::Absolute => {
                let tmp = self.scratch.take()?;
                let writer = &mut self.emitter.writer;
                if dst != input {
                    jit!(writer; orr V(dst.index()).b16, V(input.index()).b16, V(input.index()).b16)?;
                }
                jit!(writer; umov W(tmp.index()), V(dst.index()).h[4])?;
                match op {
                    ScalarF64UnaryOp::Negate => {
                        jit!(writer; eor W(tmp.index()), W(tmp.index()), #0x8000)?;
                    }
                    ScalarF64UnaryOp::Absolute => {
                        jit!(writer; bic W(tmp.index()), W(tmp.index()), #0x8000)?;
                    }
                    ScalarF64UnaryOp::Sqrt => unreachable!(),
                }
                jit!(writer; ins V(dst.index()).h[4], W(tmp.index()))?;
            }
            ScalarF64UnaryOp::Sqrt => {
                let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
                let entry_offset = layout
                    .ext80_reg_entry()
                    .ok_or(CompileError::MissingX87StateBinding)?
                    .get();
                let spill_offset = layout
                    .ext80_spill()
                    .ok_or(CompileError::MissingX87StateBinding)?
                    .get();
                let state = self.emitter.config.state_base;
                let scratch_bank = self.emitter.config.gprs.scratch;
                let free_gprs = self.scratch.checkpoint();
                emit_ext80_reg_call(
                    &mut self.emitter.writer,
                    state,
                    entry_offset,
                    spill_offset,
                    scratch_bank,
                    free_gprs,
                    4,
                    input,
                    None,
                    dst,
                )?;
            }
        }
        self.finish_vector(dst, spill)
    }

    pub(super) fn ext80_binary<B: StateBindings>(
        &mut self,
        bindings: &B,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let kind = X87BinaryKind::decode_u64(self.aux() & !EXT80_DISCARD_NZCV_BIT)
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
        let entry_offset = layout
            .ext80_reg_entry()
            .ok_or(CompileError::MissingX87StateBinding)?
            .get();
        let spill_offset = layout
            .ext80_spill()
            .ok_or(CompileError::MissingX87StateBinding)?
            .get();
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let (dst, spill) = self.output_vector(result)?;
        let state = self.emitter.config.state_base;
        let scratch_bank = self.emitter.config.gprs.scratch;
        let free_gprs = self.scratch.checkpoint();

        let op_code = match kind {
            X87BinaryKind::Add => 0_u32,
            X87BinaryKind::Subtract => 1,
            X87BinaryKind::Multiply => 2,
            X87BinaryKind::Divide => 3,
        };

        if kind == X87BinaryKind::Divide {
            emit_ext80_reg_call(
                &mut self.emitter.writer,
                state,
                entry_offset,
                spill_offset,
                scratch_bank,
                free_gprs,
                op_code,
                lhs,
                Some(rhs),
                dst,
            )?;
            return self.finish_vector(dst, spill);
        }

        if kind == X87BinaryKind::Add && lhs == rhs {
            let a_sig = self.scratch.take()?;
            let a_se = self.scratch.take()?;
            let tmp = self.scratch.take()?;
            let writer = &mut self.emitter.writer;
            emit_unpack_ext80(writer, lhs, a_sig, a_se)?;
            jit!(writer;
                and W(tmp.index()), W(a_se.index()), #0x7fff;
                sub W(tmp.index()), W(tmp.index()), #1
            )?;
            emit_constant(writer, Width::W32, a_sig, 0x7ffd)?;
            jit!(writer; cmp W(tmp.index()), W(a_sig.index()))?;
            let cold1 = writer.pos();
            jit!(writer; b.hs 0_i64)?;
            jit!(writer; fmov X(a_sig.index()), D(lhs.index()))?;
            let cold2 = writer.pos();
            writer.emit_word(enc::tbz(1, 31, u32::from(a_sig.index()), 0))?;
            jit!(writer; add W(a_se.index()), W(a_se.index()), #1)?;
            emit_pack_ext80(writer, dst, a_sig, a_se)?;
            let done = writer.pos();
            writer.emit_word(enc::b(0))?;
            let cold_pos = writer.pos();
            patch_relocation(writer, cold1, cold_pos, BranchRelocKind::BCond19)?;
            patch_relocation(writer, cold2, cold_pos, BranchRelocKind::Tbz14)?;
            emit_ext80_reg_call(
                writer,
                state,
                entry_offset,
                spill_offset,
                scratch_bank,
                free_gprs,
                op_code,
                lhs,
                Some(rhs),
                dst,
            )?;
            patch_relocation(writer, done, writer.pos(), BranchRelocKind::B26)?;
            return self.finish_vector(dst, spill);
        }

        let regs = [
            self.scratch.try_take(),
            self.scratch.try_take(),
            self.scratch.try_take(),
            self.scratch.try_take(),
            self.scratch.try_take(),
            self.scratch.try_take(),
            self.scratch.try_take(),
            self.scratch.try_take(),
        ];
        if let [
            Some(a_sig),
            Some(a_se),
            Some(b_sig),
            Some(b_se),
            Some(r0),
            Some(r1),
            Some(r2),
            Some(r3),
        ] = regs
        {
            let writer = &mut self.emitter.writer;
            emit_unpack_ext80(writer, lhs, a_sig, a_se)?;
            emit_unpack_ext80(writer, rhs, b_sig, b_se)?;
            if kind == X87BinaryKind::Multiply {
                jit!(writer;
                    eor W(r0.index()), W(a_se.index()), W(b_se.index());
                    and W(r0.index()), W(r0.index()), #0x8000;
                    and W(a_se.index()), W(a_se.index()), #0x7fff;
                    and W(b_se.index()), W(b_se.index()), #0x7fff;
                    sub W(r1.index()), W(a_se.index()), #1;
                    sub W(r2.index()), W(b_se.index()), #1
                )?;
                emit_constant(writer, Width::W32, r3, 0x7ffe)?;
                jit!(writer;
                    cmp W(r1.index()), W(r3.index());
                    ccmp W(r2.index()), W(r3.index()), lo, #2
                )?;
                let cold1 = writer.pos();
                jit!(writer; b.hs 0_i64)?;
                jit!(writer; and X(r3.index()), X(a_sig.index()), X(b_sig.index()))?;
                let cold2 = writer.pos();
                writer.emit_word(enc::tbz(1, 31, u32::from(r3.index()), 0))?;

                jit!(writer;
                    mul X(r1.index()), X(a_sig.index()), X(b_sig.index());
                    umulh X(r2.index()), X(a_sig.index()), X(b_sig.index());
                    add W(a_se.index()), W(a_se.index()), W(b_se.index())
                )?;
                emit_constant(writer, Width::W32, r3, 0x3fff)?;
                jit!(writer;
                    sub W(a_se.index()), W(a_se.index()), W(r3.index());
                    adds X(a_sig.index()), X(r1.index()), X(r1.index());
                    adc X(b_sig.index()), X(r2.index()), X(r2.index());
                    lsr X(r3.index()), X(r2.index()), #63;
                    add W(a_se.index()), W(a_se.index()), W(r3.index());
                    cmp X(r2.index()), #0;
                    csel X(b_sig.index()), X(r2.index()), X(b_sig.index()), mi;
                    csel X(a_sig.index()), X(r1.index()), X(a_sig.index()), mi;
                    sub W(r1.index()), W(a_se.index()), #1
                )?;
                emit_constant(writer, Width::W32, r2, 0x7ffd)?;
                jit!(writer; cmp W(r1.index()), W(r2.index()))?;
                let cold3 = writer.pos();
                jit!(writer; b.hs 0_i64)?;

                let exact = writer.pos();
                writer.emit_word(enc::cbz(1, u32::from(a_sig.index()), 0))?;
                jit!(writer;
                    and X(r1.index()), X(b_sig.index()), #1;
                    orr X(r1.index()), X(r1.index()), X(a_sig.index()), lsl #1;
                    cmp X(a_sig.index()), #0;
                    ccmp X(r1.index()), #0, mi, #4;
                    add X(r2.index()), X(b_sig.index()), #1;
                    csel X(b_sig.index()), X(r2.index()), X(b_sig.index()), ne
                )?;
                let no_carry = writer.pos();
                writer.emit_word(enc::cbnz(1, u32::from(b_sig.index()), 0))?;
                jit!(writer; add W(a_se.index()), W(a_se.index()), #1)?;
                emit_constant(writer, Width::X64, b_sig, 0x8000_0000_0000_0000)?;

                let pack_pos = writer.pos();
                patch_relocation(writer, exact, pack_pos, BranchRelocKind::Cbz19)?;
                patch_relocation(writer, no_carry, pack_pos, BranchRelocKind::Cbz19)?;
                jit!(writer; orr W(a_se.index()), W(r0.index()), W(a_se.index()))?;
                emit_pack_ext80(writer, dst, b_sig, a_se)?;
                let done = writer.pos();
                writer.emit_word(enc::b(0))?;

                let cold_pos = writer.pos();
                patch_relocation(writer, cold1, cold_pos, BranchRelocKind::BCond19)?;
                patch_relocation(writer, cold2, cold_pos, BranchRelocKind::Tbz14)?;
                patch_relocation(writer, cold3, cold_pos, BranchRelocKind::BCond19)?;
                emit_ext80_reg_call(
                    writer,
                    state,
                    entry_offset,
                    spill_offset,
                    scratch_bank,
                    free_gprs,
                    op_code,
                    lhs,
                    Some(rhs),
                    dst,
                )?;
                patch_relocation(writer, done, writer.pos(), BranchRelocKind::B26)?;
                return self.finish_vector(dst, spill);
            }

            jit!(writer;
                and W(r0.index()), W(a_se.index()), #0x8000;
                eor W(r1.index()), W(a_se.index()), W(b_se.index());
                and W(a_se.index()), W(a_se.index()), #0x7fff;
                and W(b_se.index()), W(b_se.index()), #0x7fff;
                sub W(r2.index()), W(a_se.index()), #1;
                sub W(r3.index()), W(b_se.index()), #1
            )?;
            let sub_jump = writer.pos();
            if kind == X87BinaryKind::Add {
                writer.emit_word(enc::tbnz(0, 15, u32::from(r1.index()), 0))?;
            } else {
                writer.emit_word(enc::tbz(0, 15, u32::from(r1.index()), 0))?;
            }

            emit_constant(writer, Width::W32, r1, 0x7ffd)?;
            jit!(writer;
                cmp W(r2.index()), W(r1.index());
                ccmp W(r3.index()), W(r1.index()), lo, #2
            )?;
            let add_cold1 = writer.pos();
            jit!(writer; b.hs 0_i64)?;
            jit!(writer; and X(r3.index()), X(a_sig.index()), X(b_sig.index()))?;
            let add_cold2 = writer.pos();
            writer.emit_word(enc::tbz(1, 31, u32::from(r3.index()), 0))?;

            jit!(writer; subs W(r1.index()), W(a_se.index()), W(b_se.index()))?;
            let add_eq_exp = writer.pos();
            jit!(writer; b.eq 0_i64)?;
            jit!(writer;
                neg W(r3.index()), W(r1.index());
                csel W(r1.index()), W(r1.index()), W(r3.index()), gt;
                csel W(a_se.index()), W(a_se.index()), W(b_se.index()), gt;
                mov X(r3.index()), X(a_sig.index());
                csel X(a_sig.index()), X(a_sig.index()), X(b_sig.index()), gt;
                csel X(b_sig.index()), X(b_sig.index()), X(r3.index()), gt;
                cmp W(r1.index()), #64
            )?;
            let add_cold3 = writer.pos();
            jit!(writer; b.hs 0_i64)?;
            jit!(writer;
                lsr X(r3.index()), X(b_sig.index()), X(r1.index());
                neg W(b_se.index()), W(r1.index());
                lsl X(r2.index()), X(b_sig.index()), X(b_se.index());
                adds X(a_sig.index()), X(a_sig.index()), X(r3.index())
            )?;
            let add_no_ovf = writer.pos();
            jit!(writer; b.lo 0_i64)?;
            jit!(writer;
                cmp X(r2.index()), #0;
                cset X(r3.index()), ne;
                lsl X(r2.index()), X(a_sig.index()), #63;
                orr X(r2.index()), X(r2.index()), X(r3.index());
                lsr X(a_sig.index()), X(a_sig.index()), #1;
                orr X(a_sig.index()), X(a_sig.index()), #0x8000000000000000_u64;
                add W(a_se.index()), W(a_se.index()), #1
            )?;
            let add_to_rne = writer.pos();
            writer.emit_word(enc::b(0))?;

            let add_eq_pos = writer.pos();
            patch_relocation(writer, add_eq_exp, add_eq_pos, BranchRelocKind::BCond19)?;
            jit!(writer;
                add X(r3.index()), X(a_sig.index()), X(b_sig.index());
                lsl X(r2.index()), X(r3.index()), #63;
                lsr X(a_sig.index()), X(r3.index()), #1;
                orr X(a_sig.index()), X(a_sig.index()), #0x8000000000000000_u64;
                add W(a_se.index()), W(a_se.index()), #1
            )?;
            let eq_to_rne = writer.pos();
            writer.emit_word(enc::b(0))?;

            let sub_pos = writer.pos();
            patch_relocation(writer, sub_jump, sub_pos, BranchRelocKind::Tbz14)?;
            emit_constant(writer, Width::W32, r1, 0x7ffe)?;
            jit!(writer;
                cmp W(r2.index()), W(r1.index());
                ccmp W(r3.index()), W(r1.index()), lo, #2
            )?;
            let sub_cold1 = writer.pos();
            jit!(writer; b.hs 0_i64)?;
            jit!(writer; and X(r3.index()), X(a_sig.index()), X(b_sig.index()))?;
            let sub_cold2 = writer.pos();
            writer.emit_word(enc::tbz(1, 31, u32::from(r3.index()), 0))?;

            jit!(writer; subs W(r1.index()), W(a_se.index()), W(b_se.index()))?;
            let sub_diff_nz = writer.pos();
            jit!(writer; b.ne 0_i64)?;
            jit!(writer; subs X(r3.index()), X(a_sig.index()), X(b_sig.index()))?;
            let sub_zero = writer.pos();
            jit!(writer; b.eq 0_i64)?;
            jit!(writer;
                neg X(r2.index()), X(r3.index());
                csel X(r3.index()), X(r2.index()), X(r3.index()), lo;
                eor W(r2.index()), W(r0.index()), #0x8000;
                csel W(r0.index()), W(r2.index()), W(r0.index()), lo;
                clz X(r2.index()), X(r3.index());
                subs W(a_se.index()), W(a_se.index()), W(r2.index())
            )?;
            let sub_cold3 = writer.pos();
            jit!(writer; b.le 0_i64)?;
            jit!(writer;
                lsl X(a_sig.index()), X(r3.index()), X(r2.index());
                orr W(a_se.index()), W(r0.index()), W(a_se.index())
            )?;
            emit_pack_ext80(writer, dst, a_sig, a_se)?;
            let sub_eq_done = writer.pos();
            writer.emit_word(enc::b(0))?;

            let sub_zero_pos = writer.pos();
            patch_relocation(writer, sub_zero, sub_zero_pos, BranchRelocKind::BCond19)?;
            jit!(writer; movi V(dst.index()).b16, #0)?;
            let sub_zero_done = writer.pos();
            writer.emit_word(enc::b(0))?;

            let sub_diff_pos = writer.pos();
            patch_relocation(writer, sub_diff_nz, sub_diff_pos, BranchRelocKind::BCond19)?;
            jit!(writer;
                eor W(r3.index()), W(r0.index()), #0x8000;
                csel W(r0.index()), W(r0.index()), W(r3.index()), gt;
                neg W(r3.index()), W(r1.index());
                csel W(r1.index()), W(r1.index()), W(r3.index()), gt;
                csel W(a_se.index()), W(a_se.index()), W(b_se.index()), gt;
                mov X(r3.index()), X(a_sig.index());
                csel X(a_sig.index()), X(a_sig.index()), X(b_sig.index()), gt;
                csel X(b_sig.index()), X(b_sig.index()), X(r3.index()), gt;
                cmp W(r1.index()), #64
            )?;
            let sub_cold4 = writer.pos();
            jit!(writer; b.hs 0_i64)?;
            jit!(writer;
                lsr X(r3.index()), X(b_sig.index()), X(r1.index());
                neg W(b_se.index()), W(r1.index());
                lsl X(r2.index()), X(b_sig.index()), X(b_se.index());
                subs X(r2.index()), XZR, X(r2.index());
                sbc X(a_sig.index()), X(a_sig.index()), X(r3.index())
            )?;
            let sub_cold5 = writer.pos();
            writer.emit_word(enc::cbz(1, u32::from(a_sig.index()), 0))?;
            jit!(writer; clz X(r3.index()), X(a_sig.index()))?;
            let sub_norm_skip = writer.pos();
            writer.emit_word(enc::cbz(0, u32::from(r3.index()), 0))?;
            jit!(writer;
                sub W(a_se.index()), W(a_se.index()), W(r3.index());
                lsl X(a_sig.index()), X(a_sig.index()), X(r3.index());
                neg X(b_se.index()), X(r3.index());
                lsr X(b_se.index()), X(r2.index()), X(b_se.index());
                orr X(a_sig.index()), X(a_sig.index()), X(b_se.index());
                lsl X(r2.index()), X(r2.index()), X(r3.index())
            )?;
            let sub_check_pos = writer.pos();
            patch_relocation(writer, sub_norm_skip, sub_check_pos, BranchRelocKind::Cbz19)?;
            jit!(writer; cmp W(a_se.index()), #0)?;
            let sub_cold6 = writer.pos();
            jit!(writer; b.le 0_i64)?;

            let rne_pos = writer.pos();
            patch_relocation(writer, add_no_ovf, rne_pos, BranchRelocKind::BCond19)?;
            patch_relocation(writer, add_to_rne, rne_pos, BranchRelocKind::B26)?;
            patch_relocation(writer, eq_to_rne, rne_pos, BranchRelocKind::B26)?;
            let exact = writer.pos();
            writer.emit_word(enc::cbz(1, u32::from(r2.index()), 0))?;
            jit!(writer;
                and X(r1.index()), X(a_sig.index()), #1;
                orr X(r1.index()), X(r1.index()), X(r2.index()), lsl #1;
                cmp X(r2.index()), #0;
                ccmp X(r1.index()), #0, mi, #4;
                add X(r3.index()), X(a_sig.index()), #1;
                csel X(a_sig.index()), X(r3.index()), X(a_sig.index()), ne
            )?;
            let no_carry = writer.pos();
            writer.emit_word(enc::cbnz(1, u32::from(a_sig.index()), 0))?;
            jit!(writer; add W(a_se.index()), W(a_se.index()), #1)?;
            emit_constant(writer, Width::X64, a_sig, 0x8000_0000_0000_0000)?;

            let pack_pos = writer.pos();
            patch_relocation(writer, exact, pack_pos, BranchRelocKind::Cbz19)?;
            patch_relocation(writer, no_carry, pack_pos, BranchRelocKind::Cbz19)?;
            jit!(writer; orr W(a_se.index()), W(r0.index()), W(a_se.index()))?;
            emit_pack_ext80(writer, dst, a_sig, a_se)?;
            let done = writer.pos();
            writer.emit_word(enc::b(0))?;

            let cold_pos = writer.pos();
            patch_relocation(writer, add_cold1, cold_pos, BranchRelocKind::BCond19)?;
            patch_relocation(writer, add_cold2, cold_pos, BranchRelocKind::Tbz14)?;
            patch_relocation(writer, add_cold3, cold_pos, BranchRelocKind::BCond19)?;
            patch_relocation(writer, sub_cold1, cold_pos, BranchRelocKind::BCond19)?;
            patch_relocation(writer, sub_cold2, cold_pos, BranchRelocKind::Tbz14)?;
            patch_relocation(writer, sub_cold3, cold_pos, BranchRelocKind::BCond19)?;
            patch_relocation(writer, sub_cold4, cold_pos, BranchRelocKind::BCond19)?;
            patch_relocation(writer, sub_cold5, cold_pos, BranchRelocKind::Cbz19)?;
            patch_relocation(writer, sub_cold6, cold_pos, BranchRelocKind::BCond19)?;
            emit_ext80_reg_call(
                writer,
                state,
                entry_offset,
                spill_offset,
                scratch_bank,
                free_gprs,
                op_code,
                lhs,
                Some(rhs),
                dst,
            )?;

            let end = writer.pos();
            patch_relocation(writer, sub_eq_done, end, BranchRelocKind::B26)?;
            patch_relocation(writer, sub_zero_done, end, BranchRelocKind::B26)?;
            patch_relocation(writer, done, end, BranchRelocKind::B26)?;
            return self.finish_vector(dst, spill);
        }

        emit_ext80_reg_call(
            &mut self.emitter.writer,
            state,
            entry_offset,
            spill_offset,
            scratch_bank,
            free_gprs,
            op_code,
            lhs,
            Some(rhs),
            dst,
        )?;
        self.finish_vector(dst, spill)
    }

    pub(super) fn ext80_compare<B: StateBindings>(
        &mut self,
        bindings: &B,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        let kind = u8::try_from(self.aux() & !EXT80_DISCARD_NZCV_BIT)
            .ok()
            .and_then(FpCompareKind::decode)
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let layout = bindings.x87().ok_or(CompileError::MissingX87StateBinding)?;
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
        let t1 = self.scratch.take()?;
        let t2 = self.scratch.take()?;
        let state = self.emitter.config.state_base;
        let status_offset = i64::from(layout.status().get());
        let writer = &mut self.emitter.writer;

        let classify = |writer: &mut CodeWriter<'_>,
                        vec: VectorRegister,
                        key: Gpr,
                        tmp: Gpr|
         -> Result<(usize, usize), CompileError> {
            jit!(writer;
                umov W(key.index()), V(vec.index()).h[4];
                and W(tmp.index()), W(key.index()), #0x7fff;
                lsr W(key.index()), W(key.index()), #15;
                lsl W(key.index()), W(key.index()), #31
            )?;
            let exp_zero = writer.pos();
            writer.emit_word(enc::cbz(0, u32::from(tmp.index()), 0))?;
            jit!(writer;
                orr W(key.index()), W(key.index()), W(tmp.index());
                fmov X(tmp.index()), D(vec.index())
            )?;
            let unnormal = writer.pos();
            writer.emit_word(enc::tbz(1, 31, u32::from(tmp.index()), 0))?;
            jit!(writer;
                and W(tmp.index()), W(key.index()), #0x7fff;
                add W(tmp.index()), W(tmp.index()), #1;
                tst W(tmp.index()), #0x7fff
            )?;
            let is_normal = writer.pos();
            jit!(writer; b.ne 0_i64)?;
            jit!(writer;
                fmov X(tmp.index()), D(vec.index());
                lsl X(tmp.index()), X(tmp.index()), #1
            )?;
            let is_nan = writer.pos();
            writer.emit_word(enc::cbnz(1, u32::from(tmp.index()), 0))?;
            jit!(writer; add W(key.index()), W(key.index()), #64)?;
            let inf_done = writer.pos();
            writer.emit_word(enc::b(0))?;

            let norm_pos = writer.pos();
            patch_relocation(writer, is_normal, norm_pos, BranchRelocKind::BCond19)?;
            jit!(writer; add W(key.index()), W(key.index()), #64)?;
            let norm_done = writer.pos();
            writer.emit_word(enc::b(0))?;

            let zero_pos = writer.pos();
            patch_relocation(writer, exp_zero, zero_pos, BranchRelocKind::Cbz19)?;
            jit!(writer; fmov X(tmp.index()), D(vec.index()))?;
            let true_zero = writer.pos();
            writer.emit_word(enc::cbz(1, u32::from(tmp.index()), 0))?;
            jit!(writer;
                clz X(tmp.index()), X(tmp.index());
                neg W(tmp.index()), W(tmp.index());
                add W(tmp.index()), W(tmp.index()), #65;
                orr W(key.index()), W(key.index()), W(tmp.index())
            )?;

            let end = writer.pos();
            patch_relocation(writer, inf_done, end, BranchRelocKind::B26)?;
            patch_relocation(writer, norm_done, end, BranchRelocKind::B26)?;
            patch_relocation(writer, true_zero, end, BranchRelocKind::Cbz19)?;
            Ok((unnormal, is_nan))
        };

        let (a_unnorm, a_nan) = classify(writer, lhs, dst, t2)?;
        let (b_unnorm, b_nan) = classify(writer, rhs, t1, t2)?;

        jit!(writer; and W(t2.index()), W(dst.index()), #0xffff)?;
        let a_is_zero = writer.pos();
        writer.emit_word(enc::cbz(0, u32::from(t2.index()), 0))?;
        jit!(writer; and W(t2.index()), W(t1.index()), #0xffff)?;
        let b_is_zero = writer.pos();
        writer.emit_word(enc::cbz(0, u32::from(t2.index()), 0))?;

        jit!(writer;
            eor W(t2.index()), W(dst.index()), W(t1.index());
            cmp W(t2.index()), #0
        )?;
        let diff_sign = writer.pos();
        jit!(writer; b.lt 0_i64)?;

        jit!(writer; cmp W(dst.index()), W(t1.index()))?;
        let same_exp = writer.pos();
        jit!(writer; b.eq 0_i64)?;
        jit!(writer;
            cset W(t2.index()), lo;
            lsr W(dst.index()), W(dst.index()), #31;
            eor W(dst.index()), W(t2.index()), W(dst.index())
        )?;
        let exp_done = writer.pos();
        writer.emit_word(enc::b(0))?;

        let same_exp_pos = writer.pos();
        patch_relocation(writer, same_exp, same_exp_pos, BranchRelocKind::BCond19)?;
        jit!(writer;
            fmov X(t2.index()), D(lhs.index());
            fmov X(t1.index()), D(rhs.index());
            cmp X(t2.index()), X(t1.index())
        )?;
        let sig_eq = writer.pos();
        jit!(writer; b.eq 0_i64)?;
        jit!(writer;
            cset W(t2.index()), lo;
            lsr W(dst.index()), W(dst.index()), #31;
            eor W(dst.index()), W(t2.index()), W(dst.index())
        )?;
        let sig_done = writer.pos();
        writer.emit_word(enc::b(0))?;

        let a_zero_pos = writer.pos();
        patch_relocation(writer, a_is_zero, a_zero_pos, BranchRelocKind::Cbz19)?;
        jit!(writer; and W(t2.index()), W(t1.index()), #0xffff)?;
        let both_zero = writer.pos();
        writer.emit_word(enc::cbz(0, u32::from(t2.index()), 0))?;
        jit!(writer;
            lsr W(dst.index()), W(t1.index()), #31;
            eor W(dst.index()), W(dst.index()), #1
        )?;
        let a_zero_done = writer.pos();
        writer.emit_word(enc::b(0))?;

        let b_zero_pos = writer.pos();
        patch_relocation(writer, b_is_zero, b_zero_pos, BranchRelocKind::Cbz19)?;
        patch_relocation(writer, diff_sign, b_zero_pos, BranchRelocKind::BCond19)?;
        jit!(writer; lsr W(dst.index()), W(dst.index()), #31)?;
        let b_zero_done = writer.pos();
        writer.emit_word(enc::b(0))?;

        let eq_pos = writer.pos();
        patch_relocation(writer, sig_eq, eq_pos, BranchRelocKind::BCond19)?;
        patch_relocation(writer, both_zero, eq_pos, BranchRelocKind::Cbz19)?;
        jit!(writer; mov W(dst.index()), #0x40)?;
        let eq_done = writer.pos();
        writer.emit_word(enc::b(0))?;

        if kind == FpCompareKind::Signaling {
            let unord_pos = writer.pos();
            patch_relocation(writer, a_unnorm, unord_pos, BranchRelocKind::Tbz14)?;
            patch_relocation(writer, a_nan, unord_pos, BranchRelocKind::Cbz19)?;
            patch_relocation(writer, b_unnorm, unord_pos, BranchRelocKind::Tbz14)?;
            patch_relocation(writer, b_nan, unord_pos, BranchRelocKind::Cbz19)?;
            jit!(writer;
                ldrh W(t1.index()), [X(state.index()), #status_offset];
                orr W(t1.index()), W(t1.index()), #1;
                strh W(t1.index()), [X(state.index()), #status_offset];
                mov W(dst.index()), #0x45
            )?;
        } else {
            let nan_check_pos = writer.pos();
            patch_relocation(writer, a_nan, nan_check_pos, BranchRelocKind::Cbz19)?;
            patch_relocation(writer, b_nan, nan_check_pos, BranchRelocKind::Cbz19)?;
            let mut snan_jumps = [0usize; 2];
            for (idx, vec) in [lhs, rhs].into_iter().enumerate() {
                jit!(writer;
                    umov W(t1.index()), V(vec.index()).h[4];
                    and W(t1.index()), W(t1.index()), #0x7fff;
                    add W(t1.index()), W(t1.index()), #1;
                    tst W(t1.index()), #0x7fff
                )?;
                let not_exp_max = writer.pos();
                jit!(writer; b.ne 0_i64)?;
                jit!(writer;
                    fmov X(t2.index()), D(vec.index());
                    lsl X(t1.index()), X(t2.index()), #1
                )?;
                let not_nan = writer.pos();
                writer.emit_word(enc::cbz(1, u32::from(t1.index()), 0))?;
                snan_jumps[idx] = writer.pos();
                writer.emit_word(enc::tbz(1, 30, u32::from(t2.index()), 0))?;
                let next_op = writer.pos();
                patch_relocation(writer, not_exp_max, next_op, BranchRelocKind::BCond19)?;
                patch_relocation(writer, not_nan, next_op, BranchRelocKind::Cbz19)?;
            }
            let skip_ie = writer.pos();
            writer.emit_word(enc::b(0))?;
            let ie_pos = writer.pos();
            patch_relocation(writer, a_unnorm, ie_pos, BranchRelocKind::Tbz14)?;
            patch_relocation(writer, b_unnorm, ie_pos, BranchRelocKind::Tbz14)?;
            patch_relocation(writer, snan_jumps[0], ie_pos, BranchRelocKind::Tbz14)?;
            patch_relocation(writer, snan_jumps[1], ie_pos, BranchRelocKind::Tbz14)?;
            jit!(writer;
                ldrh W(t1.index()), [X(state.index()), #status_offset];
                orr W(t1.index()), W(t1.index()), #1;
                strh W(t1.index()), [X(state.index()), #status_offset]
            )?;
            let unord_val_pos = writer.pos();
            patch_relocation(writer, skip_ie, unord_val_pos, BranchRelocKind::B26)?;
            jit!(writer; mov W(dst.index()), #0x45)?;
        }

        let end = writer.pos();
        patch_relocation(writer, exp_done, end, BranchRelocKind::B26)?;
        patch_relocation(writer, sig_done, end, BranchRelocKind::B26)?;
        patch_relocation(writer, a_zero_done, end, BranchRelocKind::B26)?;
        patch_relocation(writer, b_zero_done, end, BranchRelocKind::B26)?;
        patch_relocation(writer, eq_done, end, BranchRelocKind::B26)?;
        if let Some((register, spill)) = output {
            self.finish(register, spill)?;
        }
        Ok(())
    }

    pub(super) fn ext80_select(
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
        let mask = self.scratch.take()?;
        let writer = &mut self.emitter.writer;
        jit!(writer;
            cmp W(condition.index()), #0;
            csetm X(mask.index()), ne
        )?;
        if dst != taken && dst != skipped {
            jit!(writer;
                dup V(dst.index()).d2, X(mask.index());
                bsl V(dst.index()).b16, V(taken.index()).b16, V(skipped.index()).b16
            )?;
        } else {
            let vmask = self.vector_scratch.take()?;
            let writer = &mut self.emitter.writer;
            jit!(writer;
                dup V(vmask.index()).d2, X(mask.index());
                bsl V(vmask.index()).b16, V(taken.index()).b16, V(skipped.index()).b16;
                orr V(dst.index()).b16, V(vmask.index()).b16, V(vmask.index()).b16
            )?;
        }
        self.finish_vector(dst, spill)
    }

    pub(super) fn scalar_f64_fix_nan(
        &mut self,
        value: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let value = self.input_vector(value)?;
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let (dst, spill) = self.output_vector(result)?;
        let t0 = self.scratch.take()?;
        let t1 = self.scratch.take()?;
        let t2 = self.scratch.take()?;
        let writer = &mut self.emitter.writer;
        // Classify NaNs using the magnitude bits. A floating compare on
        // a signaling NaN or subnormal would modify the live SIMD flags.
        jit!(writer; mov X(t1.index()), #0xffe0_0000_0000_0000_u64)?;
        let test_nan = |writer: &mut CodeWriter<'_>, input: VectorRegister| {
            jit!(writer;
                fmov X(t0.index()), D(input.index());
                cmp X(t1.index()), X(t0.index()), lsl #1
            )
        };
        test_nan(writer, value)?;
        let is_nan = writer.pos();
        jit!(writer; b.lo 0_i64)?;
        if dst != value {
            jit!(writer; fmov D(dst.index()), D(value.index()))?;
        }
        let done = writer.pos();
        writer.emit_word(enc::b(0))?;

        let nan_pos = writer.pos();
        patch_relocation(writer, is_nan, nan_pos, BranchRelocKind::BCond19)?;
        test_nan(writer, lhs)?;
        let lhs_nan = writer.pos();
        jit!(writer; b.lo 0_i64)?;
        test_nan(writer, rhs)?;
        let rhs_nan = writer.pos();
        jit!(writer; b.lo 0_i64)?;
        emit_constant(writer, Width::X64, t0, 0xfff8_0000_0000_0000)?;
        jit!(writer; fmov D(dst.index()), X(t0.index()))?;
        let fixed_done = writer.pos();
        writer.emit_word(enc::b(0))?;

        let lhs_nan_pos = writer.pos();
        patch_relocation(writer, lhs_nan, lhs_nan_pos, BranchRelocKind::BCond19)?;
        let (only_lhs_nan, both_done) = if lhs != rhs {
            test_nan(writer, rhs)?;
            let only_lhs = writer.pos();
            jit!(writer; b.hs 0_i64)?;
            jit!(writer;
                fmov X(t0.index()), D(lhs.index());
                fmov X(t1.index()), D(rhs.index());
                lsl X(t2.index()), X(t0.index()), #1;
                cmp X(t2.index()), X(t1.index()), lsl #1;
                csel X(t2.index()), X(t0.index()), X(t1.index()), hi
            )?;
            let mag_ne = writer.pos();
            jit!(writer; b.ne 0_i64)?;
            jit!(writer;
                cmp X(t0.index()), X(t1.index());
                csel X(t2.index()), X(t0.index()), X(t1.index()), lo
            )?;
            let quiet_pos = writer.pos();
            patch_relocation(writer, mag_ne, quiet_pos, BranchRelocKind::BCond19)?;
            jit!(writer;
                orr X(t2.index()), X(t2.index()), #0x0008_0000_0000_0000_u64;
                fmov D(dst.index()), X(t2.index())
            )?;
            let bd = writer.pos();
            writer.emit_word(enc::b(0))?;
            (Some(only_lhs), Some(bd))
        } else {
            (None, None)
        };

        let prop_pos = writer.pos();
        if let Some(only_lhs) = only_lhs_nan {
            patch_relocation(writer, only_lhs, prop_pos, BranchRelocKind::BCond19)?;
        }
        patch_relocation(writer, rhs_nan, prop_pos, BranchRelocKind::BCond19)?;
        if dst != value {
            jit!(writer; fmov D(dst.index()), D(value.index()))?;
        }

        let end = writer.pos();
        patch_relocation(writer, done, end, BranchRelocKind::B26)?;
        patch_relocation(writer, fixed_done, end, BranchRelocKind::B26)?;
        if let Some(bd) = both_done {
            patch_relocation(writer, bd, end, BranchRelocKind::B26)?;
        }
        self.finish_vector(dst, spill)
    }
}
