use aarch64_asm::{BranchRelocKind, CodeWriter, enc, jit, patch_relocation};
use aarch64_ir::{
    ElementSize, PackedStringAggregation, PackedStringControl, PackedStringElement,
    PackedStringPolarity, ValueId,
};

use crate::{Gpr, GprClass, VectorClass, VectorRegister};

use super::super::integer::{Width, emit_constant, emit_move as emit_gpr_move, width};
use super::super::{CompileError, LowerCtx, Scratch};
use super::emit_move as emit_vector_move;

const EQ: u32 = 0;
const NE: u32 = 1;
const LO: u32 = 3;
const HI: u32 = 8;
const LS: u32 = 9;
const PL: u32 = 5;

impl LowerCtx<'_, '_, '_> {
    pub(in crate::compile::lower) fn packed_string_compare_implicit(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let control = self.packed_string_control()?;
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let (dst, spill) = self.output(result)?;
        emit_constant(self.writer(), Width::X64, dst, 0)?;

        let gpr_checkpoint = self.scratch.checkpoint();
        let vector_checkpoint = self.vector_scratch.checkpoint();
        {
            let writer = &mut self.emitter.writer;
            let mut emitter = PackedStringEmitter::new(
                writer,
                &mut self.scratch,
                &mut self.vector_scratch,
                control,
                lhs,
                rhs,
                dst,
            );
            emitter.emit_implicit_lengths()?;
        }
        self.scratch.restore(gpr_checkpoint);
        self.vector_scratch.restore(vector_checkpoint);

        {
            let writer = &mut self.emitter.writer;
            let mut emitter = PackedStringEmitter::new(
                writer,
                &mut self.scratch,
                &mut self.vector_scratch,
                control,
                lhs,
                rhs,
                dst,
            );
            emitter.emit_compare()?;
        }
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn packed_string_compare_explicit(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        lhs_length: ValueId,
        rhs_length: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let control = self.packed_string_control()?;
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let (dst, spill) = self.output(result)?;
        let checkpoint = self.scratch.checkpoint();
        let length_width = width(self.value_type(lhs_length)?)?;
        let lhs_length = self.writable_gpr(lhs_length, length_width)?;
        let rhs_length = self.writable_gpr(rhs_length, length_width)?;

        let writer = &mut self.emitter.writer;
        normalize_length(
            writer,
            &mut self.scratch,
            lhs_length,
            length_width,
            control.lane_count(),
        )?;
        normalize_length(
            writer,
            &mut self.scratch,
            rhs_length,
            length_width,
            control.lane_count(),
        )?;
        emit_constant(writer, Width::X64, dst, 0)?;
        insert_u8(writer, dst, lhs_length, 32)?;
        insert_u8(writer, dst, rhs_length, 40)?;
        self.scratch.restore(checkpoint);

        {
            let writer = &mut self.emitter.writer;
            let mut emitter = PackedStringEmitter::new(
                writer,
                &mut self.scratch,
                &mut self.vector_scratch,
                control,
                lhs,
                rhs,
                dst,
            );
            emitter.emit_compare()?;
        }
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_mask_from_bits(
        &mut self,
        result: ValueId,
        mask: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let element =
            ElementSize::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let mask = self.input(mask, Width::W32)?;
        let (dst, spill) = self.output_vector(result)?;
        let source = self.vector_scratch.take()?;
        let upper = self.vector_scratch.take()?;
        let shifts = self.vector_scratch.take()?;
        let constant = self.scratch.take()?;
        let writer = self.writer();

        writer.emit_word(enc::dup_gpr(
            1,
            2,
            u32::from(source.index()),
            u32::from(mask.index()),
        ))?;
        match element {
            ElementSize::I8 => {
                writer.emit_word(enc::xtn_vec(
                    0,
                    0,
                    u32::from(dst.index()),
                    u32::from(source.index()),
                ))?;
                writer.emit_word(enc::ushr_vec(
                    1,
                    24,
                    u32::from(source.index()),
                    u32::from(source.index()),
                ))?;
                writer.emit_word(enc::xtn_vec(
                    0,
                    0,
                    u32::from(upper.index()),
                    u32::from(source.index()),
                ))?;
                jit!(writer; ins V(dst.index()).d[1], V(upper.index()).d[0])?;

                emit_constant(writer, Width::X64, constant, 0x0001_0203_0405_0607)?;
                jit!(writer; fmov D(shifts.index()), X(constant.index()))?;
                jit!(writer; ins V(shifts.index()).d[1], V(shifts.index()).d[0])?;
                writer.emit_word(enc::ushl_vec(
                    1,
                    0,
                    u32::from(dst.index()),
                    u32::from(dst.index()),
                    u32::from(shifts.index()),
                ))?;
                writer.emit_word(enc::sshr_vec(
                    1,
                    9,
                    u32::from(dst.index()),
                    u32::from(dst.index()),
                ))?;
            }
            ElementSize::I16 => {
                emit_constant(writer, Width::X64, constant, 0x000c_000d_000e_000f)?;
                jit!(writer; fmov D(shifts.index()), X(constant.index()))?;
                emit_constant(writer, Width::X64, constant, 0x0008_0009_000a_000b)?;
                jit!(writer; fmov D(upper.index()), X(constant.index()))?;
                jit!(writer; ins V(shifts.index()).d[1], V(upper.index()).d[0])?;
                writer.emit_word(enc::ushl_vec(
                    1,
                    1,
                    u32::from(dst.index()),
                    u32::from(source.index()),
                    u32::from(shifts.index()),
                ))?;
                writer.emit_word(enc::sshr_vec(
                    1,
                    17,
                    u32::from(dst.index()),
                    u32::from(dst.index()),
                ))?;
            }
            ElementSize::I32 | ElementSize::I64 => {
                return Err(CompileError::InvalidInstruction(self.inst));
            }
        }
        self.finish_vector(dst, spill)
    }

    fn packed_string_control(&self) -> Result<PackedStringControl, CompileError> {
        PackedStringControl::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))
    }

    fn writable_gpr(&mut self, value: ValueId, width: Width) -> Result<Gpr, CompileError> {
        let input = self.input(value, width)?;
        if self.emitter.config.gprs.scratch.contains(input) {
            return Ok(input);
        }
        let dst = self.scratch.take()?;
        emit_gpr_move(self.writer(), width, dst, input)?;
        Ok(dst)
    }
}

struct PackedStringEmitter<'a, 'code> {
    writer: &'a mut CodeWriter<'code>,
    gprs: &'a mut Scratch<GprClass>,
    vectors: &'a mut Scratch<VectorClass>,
    control: PackedStringControl,
    lhs: VectorRegister,
    rhs: VectorRegister,
    dst: Gpr,
}

impl<'a, 'code> PackedStringEmitter<'a, 'code> {
    fn new(
        writer: &'a mut CodeWriter<'code>,
        gprs: &'a mut Scratch<GprClass>,
        vectors: &'a mut Scratch<VectorClass>,
        control: PackedStringControl,
        lhs: VectorRegister,
        rhs: VectorRegister,
        dst: Gpr,
    ) -> Self {
        Self {
            writer,
            gprs,
            vectors,
            control,
            lhs,
            rhs,
            dst,
        }
    }

    fn emit_implicit_lengths(&mut self) -> Result<(), CompileError> {
        let zero = self.vectors.take()?;
        let compared = self.vectors.take()?;
        let length = self.gprs.take()?;
        let work = self.gprs.take()?;
        self.writer.emit_word(enc::eor_vec(
            1,
            u32::from(zero.index()),
            u32::from(zero.index()),
            u32::from(zero.index()),
        ))?;

        self.implicit_length(self.lhs, zero, compared, length, work)?;
        insert_u8(self.writer, self.dst, length, 32)?;
        self.implicit_length(self.rhs, zero, compared, length, work)?;
        insert_u8(self.writer, self.dst, length, 40)
    }

    fn emit_compare(&mut self) -> Result<(), CompileError> {
        let gpr_checkpoint = self.gprs.checkpoint();
        let vector_checkpoint = self.vectors.checkpoint();
        match self.control.aggregation() {
            PackedStringAggregation::EqualAny => self.equal_any()?,
            PackedStringAggregation::Ranges => self.ranges()?,
            PackedStringAggregation::EqualEach => self.equal_each()?,
            PackedStringAggregation::EqualOrdered => self.equal_ordered()?,
        }
        self.gprs.restore(gpr_checkpoint);
        self.vectors.restore(vector_checkpoint);
        self.apply_polarity()?;
        self.gprs.restore(gpr_checkpoint);
        self.pack_flags()
    }

    fn implicit_length(
        &mut self,
        input: VectorRegister,
        zero: VectorRegister,
        compared: VectorRegister,
        length: Gpr,
        work: Gpr,
    ) -> Result<(), CompileError> {
        self.writer.emit_word(enc::cmeq_vec(
            1,
            self.element_size(),
            u32::from(compared.index()),
            u32::from(input.index()),
            u32::from(zero.index()),
        ))?;
        self.movemask(compared, length, work)?;
        jit!(self.writer; rbit W(length.index()), W(length.index()))?;
        jit!(self.writer; clz W(length.index()), W(length.index()))?;
        emit_constant(
            self.writer,
            Width::W32,
            work,
            i64::from(self.control.lane_count()),
        )?;
        self.writer.emit_word(enc::subs_imm(
            0,
            31,
            u32::from(length.index()),
            u32::from(self.control.lane_count()),
            0,
        ))?;
        self.writer.emit_word(enc::csel(
            0,
            u32::from(length.index()),
            u32::from(length.index()),
            u32::from(work.index()),
            LO,
        ))?;
        Ok(())
    }

    fn equal_any(&mut self) -> Result<(), CompileError> {
        let lhs = self.mutable_copy(self.lhs)?;
        let compared = self.vectors.take()?;

        let count = self.gprs.take()?;
        let work = self.gprs.take()?;
        let weight = self.gprs.take()?;
        extract_u8(self.writer, count, self.dst, 32)?;
        let empty = forward_cbz(self.writer, count)?;
        let loop_head = self.writer.pos();

        self.writer.emit_word(enc::dup_elem(
            1,
            self.element_imm5(0),
            u32::from(compared.index()),
            u32::from(lhs.index()),
        ))?;
        self.writer.emit_word(enc::cmeq_vec(
            1,
            self.element_size(),
            u32::from(compared.index()),
            u32::from(self.rhs.index()),
            u32::from(compared.index()),
        ))?;
        self.movemask(compared, work, weight)?;
        self.accumulate_mask(work)?;
        self.shift_vector(lhs)?;
        self.writer.emit_word(enc::subs_imm(
            0,
            u32::from(count.index()),
            u32::from(count.index()),
            1,
            0,
        ))?;
        emit_back_cond(self.writer, NE, loop_head)?;
        bind(self.writer, empty, BranchRelocKind::Cbz19)?;

        extract_low_mask(self.writer, count, self.dst)?;
        self.mask_invalid_rhs(count, work, weight)?;
        insert_low_mask(self.writer, self.dst, count)
    }

    fn ranges(&mut self) -> Result<(), CompileError> {
        let lhs = self.mutable_copy(self.lhs)?;
        let compared = self.vectors.take()?;

        let count = self.gprs.take()?;
        let work = self.gprs.take()?;
        let weight = self.gprs.take()?;
        let lower = self.gprs.take()?;
        extract_u8(self.writer, count, self.dst, 32)?;
        jit!(self.writer; lsr W(count.index()), W(count.index()), #1)?;
        let empty = forward_cbz(self.writer, count)?;
        let loop_head = self.writer.pos();

        self.writer.emit_word(enc::dup_elem(
            1,
            self.element_imm5(0),
            u32::from(compared.index()),
            u32::from(lhs.index()),
        ))?;
        self.writer
            .emit_word(self.lower_bound_compare(compared, compared))?;
        self.movemask(compared, lower, weight)?;
        self.shift_vector(lhs)?;
        self.writer.emit_word(enc::dup_elem(
            1,
            self.element_imm5(0),
            u32::from(compared.index()),
            u32::from(lhs.index()),
        ))?;
        self.writer.emit_word(self.upper_bound_compare(compared))?;
        self.movemask(compared, work, weight)?;
        self.writer.emit_word(enc::and_shifted(
            0,
            u32::from(work.index()),
            u32::from(work.index()),
            u32::from(lower.index()),
            0,
            0,
        ))?;
        self.accumulate_mask(work)?;
        self.shift_vector(lhs)?;
        self.writer.emit_word(enc::subs_imm(
            0,
            u32::from(count.index()),
            u32::from(count.index()),
            1,
            0,
        ))?;
        emit_back_cond(self.writer, NE, loop_head)?;
        bind(self.writer, empty, BranchRelocKind::Cbz19)?;

        extract_low_mask(self.writer, count, self.dst)?;
        self.mask_invalid_rhs(count, work, weight)?;
        insert_low_mask(self.writer, self.dst, count)
    }

    fn equal_each(&mut self) -> Result<(), CompileError> {
        let compared = self.vectors.take()?;
        let result = self.gprs.take()?;
        let lhs = self.gprs.take()?;
        let rhs = self.gprs.take()?;
        self.writer.emit_word(enc::cmeq_vec(
            1,
            self.element_size(),
            u32::from(compared.index()),
            u32::from(self.lhs.index()),
            u32::from(self.rhs.index()),
        ))?;
        self.movemask(compared, result, lhs)?;

        extract_u8(self.writer, lhs, self.dst, 32)?;
        extract_u8(self.writer, rhs, self.dst, 40)?;
        self.writer.emit_word(enc::subs_shifted(
            0,
            31,
            u32::from(lhs.index()),
            u32::from(rhs.index()),
            0,
            0,
        ))?;
        self.writer.emit_word(enc::csel(
            0,
            u32::from(lhs.index()),
            u32::from(lhs.index()),
            u32::from(rhs.index()),
            LS,
        ))?;
        low_mask(self.writer, lhs, rhs)?;
        self.writer.emit_word(enc::and_shifted(
            0,
            u32::from(result.index()),
            u32::from(result.index()),
            u32::from(lhs.index()),
            0,
            0,
        ))?;

        extract_u8(self.writer, lhs, self.dst, 32)?;
        extract_u8(self.writer, rhs, self.dst, 40)?;
        self.writer.emit_word(enc::subs_shifted(
            0,
            31,
            u32::from(lhs.index()),
            u32::from(rhs.index()),
            0,
            0,
        ))?;
        self.writer.emit_word(enc::csel(
            0,
            u32::from(lhs.index()),
            u32::from(lhs.index()),
            u32::from(rhs.index()),
            HI,
        ))?;
        low_mask(self.writer, lhs, rhs)?;
        self.writer.emit_word(enc::orn_shifted(
            0,
            u32::from(lhs.index()),
            31,
            u32::from(lhs.index()),
            0,
            0,
        ))?;
        self.writer.emit_word(enc::orr_shifted(
            0,
            u32::from(result.index()),
            u32::from(result.index()),
            u32::from(lhs.index()),
            0,
            0,
        ))?;
        emit_constant(self.writer, Width::W32, rhs, i64::from(self.full_mask()))?;
        self.writer.emit_word(enc::and_shifted(
            0,
            u32::from(result.index()),
            u32::from(result.index()),
            u32::from(rhs.index()),
            0,
            0,
        ))?;
        insert_low_mask(self.writer, self.dst, result)
    }

    fn equal_ordered(&mut self) -> Result<(), CompileError> {
        let rhs = self.mutable_copy(self.rhs)?;
        let compared = self.vectors.take()?;
        let value = self.gprs.take()?;
        let work = self.gprs.take()?;
        let other = self.gprs.take()?;

        extract_u8(self.writer, value, self.dst, 32)?;
        let nonempty = forward_cbnz(self.writer, value)?;
        emit_constant(self.writer, Width::W32, value, i64::from(self.full_mask()))?;
        self.writer.emit_word(enc::orr_shifted(
            1,
            u32::from(self.dst.index()),
            u32::from(self.dst.index()),
            u32::from(value.index()),
            0,
            0,
        ))?;
        let empty_done = forward_b(self.writer)?;
        bind(self.writer, nonempty, BranchRelocKind::Cbz19)?;
        let loop_head = self.writer.pos();

        self.writer.emit_word(enc::cmeq_vec(
            1,
            self.element_size(),
            u32::from(compared.index()),
            u32::from(self.lhs.index()),
            u32::from(rhs.index()),
        ))?;
        self.movemask(compared, value, work)?;
        extract_u8(self.writer, work, self.dst, 40)?;
        self.writer.emit_word(enc::subs_imm(
            0,
            31,
            u32::from(work.index()),
            u32::from(self.control.lane_count()),
            0,
        ))?;
        let full_rhs = forward_cond(self.writer, EQ)?;

        extract_u8(self.writer, work, self.dst, 48)?;
        extract_u8(self.writer, other, self.dst, 32)?;
        self.writer.emit_word(enc::add_shifted(
            0,
            u32::from(work.index()),
            u32::from(work.index()),
            u32::from(other.index()),
            0,
            0,
        ))?;
        extract_u8(self.writer, other, self.dst, 40)?;
        self.writer.emit_word(enc::subs_shifted(
            0,
            31,
            u32::from(work.index()),
            u32::from(other.index()),
            0,
            0,
        ))?;
        let no_match = forward_cond(self.writer, HI)?;
        extract_u8(self.writer, other, self.dst, 32)?;
        let check = forward_b(self.writer)?;

        bind(self.writer, full_rhs, BranchRelocKind::BCond19)?;
        extract_u8(self.writer, work, self.dst, 48)?;
        self.writer.emit_word(enc::sub_shifted(
            0,
            u32::from(work.index()),
            31,
            u32::from(work.index()),
            0,
            0,
        ))?;
        self.writer.emit_word(enc::add_imm(
            0,
            u32::from(work.index()),
            u32::from(work.index()),
            u32::from(self.control.lane_count()),
            0,
        ))?;
        extract_u8(self.writer, other, self.dst, 32)?;
        self.writer.emit_word(enc::subs_shifted(
            0,
            31,
            u32::from(other.index()),
            u32::from(work.index()),
            0,
            0,
        ))?;
        self.writer.emit_word(enc::csel(
            0,
            u32::from(other.index()),
            u32::from(other.index()),
            u32::from(work.index()),
            LS,
        ))?;

        bind(self.writer, check, BranchRelocKind::B26)?;
        low_mask(self.writer, other, work)?;
        self.writer.emit_word(enc::bics_shifted(
            0,
            31,
            u32::from(other.index()),
            u32::from(value.index()),
            0,
            0,
        ))?;
        let unequal = forward_cond(self.writer, NE)?;
        extract_u8(self.writer, work, self.dst, 48)?;
        emit_constant(self.writer, Width::W32, other, 1)?;
        self.writer.emit_word(enc::lslv(
            0,
            u32::from(work.index()),
            u32::from(other.index()),
            u32::from(work.index()),
        ))?;
        self.writer.emit_word(enc::orr_shifted(
            1,
            u32::from(self.dst.index()),
            u32::from(self.dst.index()),
            u32::from(work.index()),
            0,
            0,
        ))?;

        let advance = self.writer.pos();
        bind_at(self.writer, no_match, advance, BranchRelocKind::BCond19)?;
        bind_at(self.writer, unequal, advance, BranchRelocKind::BCond19)?;
        self.shift_vector(rhs)?;
        extract_u8(self.writer, work, self.dst, 48)?;
        self.writer.emit_word(enc::add_imm(
            0,
            u32::from(work.index()),
            u32::from(work.index()),
            1,
            0,
        ))?;
        insert_u8(self.writer, self.dst, work, 48)?;
        self.writer.emit_word(enc::subs_imm(
            0,
            31,
            u32::from(work.index()),
            u32::from(self.control.lane_count()),
            0,
        ))?;
        emit_back_cond(self.writer, LO, loop_head)?;
        bind(self.writer, empty_done, BranchRelocKind::B26)?;
        Ok(())
    }

    fn apply_polarity(&mut self) -> Result<(), CompileError> {
        if self.control.polarity() == PackedStringPolarity::Positive
            || self.control.polarity() == PackedStringPolarity::PositiveMasked
        {
            return Ok(());
        }
        let result = self.gprs.take()?;
        let toggle = self.gprs.take()?;
        let work = self.gprs.take()?;
        extract_low_mask(self.writer, result, self.dst)?;
        match self.control.polarity() {
            PackedStringPolarity::Negative => {
                emit_constant(self.writer, Width::W32, toggle, i64::from(self.full_mask()))?;
            }
            PackedStringPolarity::NegativeMasked => {
                extract_u8(self.writer, toggle, self.dst, 40)?;
                low_mask(self.writer, toggle, work)?;
            }
            PackedStringPolarity::Positive | PackedStringPolarity::PositiveMasked => {
                unreachable!()
            }
        }
        self.writer.emit_word(enc::eor_shifted(
            0,
            u32::from(result.index()),
            u32::from(result.index()),
            u32::from(toggle.index()),
            0,
            0,
        ))?;
        insert_low_mask(self.writer, self.dst, result)
    }

    fn pack_flags(&mut self) -> Result<(), CompileError> {
        let mask = self.gprs.take()?;
        let flags = self.gprs.take()?;
        let work = self.gprs.take()?;
        extract_low_mask(self.writer, mask, self.dst)?;
        self.writer
            .emit_word(enc::subs_imm(0, 31, u32::from(mask.index()), 0, 0))?;
        jit!(self.writer; cset W(flags.index()), ne)?;

        self.writer.emit_word(enc::and_imm(
            0,
            u32::from(mask.index()),
            u32::from(mask.index()),
            0,
            0,
            0,
        ))?;
        self.writer.emit_word(enc::orr_shifted(
            0,
            u32::from(flags.index()),
            u32::from(flags.index()),
            u32::from(mask.index()),
            0,
            11,
        ))?;

        extract_u8(self.writer, work, self.dst, 40)?;
        self.writer.emit_word(enc::subs_imm(
            0,
            31,
            u32::from(work.index()),
            u32::from(self.control.lane_count()),
            0,
        ))?;
        jit!(self.writer; cset W(work.index()), lo)?;
        self.writer.emit_word(enc::orr_shifted(
            0,
            u32::from(flags.index()),
            u32::from(flags.index()),
            u32::from(work.index()),
            0,
            6,
        ))?;

        extract_u8(self.writer, work, self.dst, 32)?;
        self.writer.emit_word(enc::subs_imm(
            0,
            31,
            u32::from(work.index()),
            u32::from(self.control.lane_count()),
            0,
        ))?;
        jit!(self.writer; cset W(work.index()), lo)?;
        self.writer.emit_word(enc::orr_shifted(
            0,
            u32::from(flags.index()),
            u32::from(flags.index()),
            u32::from(work.index()),
            0,
            7,
        ))?;
        jit!(self.writer; bfi X(self.dst.index()), X(flags.index()), #16, #16)?;
        jit!(self.writer; mov W(self.dst.index()), W(self.dst.index()))?;
        Ok(())
    }

    fn movemask(
        &mut self,
        vector: VectorRegister,
        dst: Gpr,
        work: Gpr,
    ) -> Result<(), CompileError> {
        let shift = match self.control.element().size() {
            ElementSize::I8 => 9,
            ElementSize::I16 => 17,
            ElementSize::I32 | ElementSize::I64 => unreachable!(),
        };
        self.writer.emit_word(enc::ushr_vec(
            1,
            shift,
            u32::from(vector.index()),
            u32::from(vector.index()),
        ))?;
        if self.control.element().size() == ElementSize::I16 {
            self.writer.emit_word(enc::xtn_vec(
                0,
                0,
                u32::from(vector.index()),
                u32::from(vector.index()),
            ))?;
        }
        jit!(self.writer; umov X(work.index()), V(vector.index()).d[0])?;
        emit_constant(self.writer, Width::X64, dst, 0x0102_0408_1020_4080)?;
        jit!(self.writer; mul X(work.index()), X(work.index()), X(dst.index()))?;
        jit!(self.writer; lsr X(work.index()), X(work.index()), #56)?;
        if self.control.element().size() == ElementSize::I8 {
            jit!(self.writer; bfi X(self.dst.index()), X(work.index()), #56, #8)?;
            jit!(self.writer; umov X(work.index()), V(vector.index()).d[1])?;
            jit!(self.writer; mul X(work.index()), X(work.index()), X(dst.index()))?;
            jit!(self.writer; lsr X(work.index()), X(work.index()), #56)?;
            jit!(self.writer; ubfx X(dst.index()), X(self.dst.index()), #56, #8)?;
            self.writer.emit_word(enc::orr_shifted(
                0,
                u32::from(dst.index()),
                u32::from(dst.index()),
                u32::from(work.index()),
                0,
                8,
            ))?;
        } else {
            emit_gpr_move(self.writer, Width::W32, dst, work)?;
        }
        Ok(())
    }

    fn accumulate_mask(&mut self, mask: Gpr) -> Result<(), CompileError> {
        self.writer.emit_word(enc::orr_shifted(
            1,
            u32::from(self.dst.index()),
            u32::from(self.dst.index()),
            u32::from(mask.index()),
            0,
            0,
        ))?;
        Ok(())
    }

    fn mask_invalid_rhs(&mut self, result: Gpr, valid: Gpr, work: Gpr) -> Result<(), CompileError> {
        extract_u8(self.writer, valid, self.dst, 40)?;
        low_mask(self.writer, valid, work)?;
        self.writer.emit_word(enc::and_shifted(
            0,
            u32::from(result.index()),
            u32::from(result.index()),
            u32::from(valid.index()),
            0,
            0,
        ))?;
        Ok(())
    }

    fn mutable_copy(&mut self, input: VectorRegister) -> Result<VectorRegister, CompileError> {
        let copy = self.vectors.take()?;
        emit_vector_move(self.writer, copy, input)?;
        Ok(copy)
    }

    fn shift_vector(&mut self, register: VectorRegister) -> Result<(), CompileError> {
        self.writer.emit_word(enc::ext_vec(
            1,
            u32::from(register.index()),
            u32::from(register.index()),
            u32::from(register.index()),
            u32::from(self.element_bytes()),
        ))?;
        self.writer.emit_word(enc::ins_gpr(
            self.element_imm5(self.control.lane_count() - 1),
            u32::from(register.index()),
            31,
        ))?;
        Ok(())
    }

    fn lower_bound_compare(&self, dst: VectorRegister, lower: VectorRegister) -> u32 {
        let (dst, lower, rhs) = (
            u32::from(dst.index()),
            u32::from(lower.index()),
            u32::from(self.rhs.index()),
        );
        match self.control.element() {
            PackedStringElement::U8 | PackedStringElement::U16 => {
                enc::cmhs_vec(1, self.element_size(), dst, rhs, lower)
            }
            PackedStringElement::I8 | PackedStringElement::I16 => {
                enc::cmge_vec(1, self.element_size(), dst, rhs, lower)
            }
        }
    }

    fn upper_bound_compare(&self, upper: VectorRegister) -> u32 {
        let (upper, rhs) = (u32::from(upper.index()), u32::from(self.rhs.index()));
        match self.control.element() {
            PackedStringElement::U8 | PackedStringElement::U16 => {
                enc::cmhs_vec(1, self.element_size(), upper, upper, rhs)
            }
            PackedStringElement::I8 | PackedStringElement::I16 => {
                enc::cmge_vec(1, self.element_size(), upper, upper, rhs)
            }
        }
    }

    const fn element_size(&self) -> u32 {
        self.control.element().size().log2_bytes() as u32
    }

    const fn element_bytes(&self) -> u8 {
        1 << self.control.element().size().log2_bytes()
    }

    const fn element_imm5(&self, lane: u8) -> u32 {
        let size = self.control.element().size().log2_bytes();
        (1_u32 << size) | ((lane as u32) << (size + 1))
    }

    const fn full_mask(&self) -> u32 {
        (1_u32 << self.control.lane_count()) - 1
    }
}

fn normalize_length(
    writer: &mut CodeWriter<'_>,
    scratch: &mut Scratch<GprClass>,
    length: Gpr,
    width: Width,
    limit: u8,
) -> Result<(), CompileError> {
    let temporary_checkpoint = scratch.checkpoint();
    let limit_register = scratch.take()?;
    let sf = u32::from(width == Width::X64);
    writer.emit_word(enc::subs_imm(sf, 31, u32::from(length.index()), 0, 0))?;
    writer.emit_word(enc::csneg(
        sf,
        u32::from(length.index()),
        u32::from(length.index()),
        u32::from(length.index()),
        PL,
    ))?;
    emit_constant(writer, width, limit_register, i64::from(limit))?;
    writer.emit_word(enc::subs_imm(
        sf,
        31,
        u32::from(length.index()),
        u32::from(limit),
        0,
    ))?;
    writer.emit_word(enc::csel(
        sf,
        u32::from(length.index()),
        u32::from(length.index()),
        u32::from(limit_register.index()),
        LS,
    ))?;
    scratch.restore(temporary_checkpoint);
    Ok(())
}

fn low_mask(writer: &mut CodeWriter<'_>, length: Gpr, work: Gpr) -> Result<(), CompileError> {
    emit_constant(writer, Width::W32, work, -1)?;
    writer.emit_word(enc::lslv(
        0,
        u32::from(work.index()),
        u32::from(work.index()),
        u32::from(length.index()),
    ))?;
    writer.emit_word(enc::orn_shifted(
        0,
        u32::from(length.index()),
        31,
        u32::from(work.index()),
        0,
        0,
    ))?;
    Ok(())
}

fn extract_u8(
    writer: &mut CodeWriter<'_>,
    dst: Gpr,
    src: Gpr,
    lsb: u8,
) -> Result<(), CompileError> {
    jit!(writer; ubfx X(dst.index()), X(src.index()), #lsb, #8)?;
    Ok(())
}

fn insert_u8(writer: &mut CodeWriter<'_>, dst: Gpr, src: Gpr, lsb: u8) -> Result<(), CompileError> {
    jit!(writer; bfi X(dst.index()), X(src.index()), #lsb, #8)?;
    Ok(())
}

fn extract_low_mask(writer: &mut CodeWriter<'_>, dst: Gpr, src: Gpr) -> Result<(), CompileError> {
    jit!(writer; ubfx W(dst.index()), W(src.index()), #0, #16)?;
    Ok(())
}

fn insert_low_mask(writer: &mut CodeWriter<'_>, dst: Gpr, src: Gpr) -> Result<(), CompileError> {
    jit!(writer; bfi X(dst.index()), X(src.index()), #0, #16)?;
    Ok(())
}

fn forward_cbz(writer: &mut CodeWriter<'_>, register: Gpr) -> Result<usize, CompileError> {
    let at = writer.pos();
    writer.emit_word(enc::cbz(0, u32::from(register.index()), 0))?;
    Ok(at)
}

fn forward_cbnz(writer: &mut CodeWriter<'_>, register: Gpr) -> Result<usize, CompileError> {
    let at = writer.pos();
    writer.emit_word(enc::cbnz(0, u32::from(register.index()), 0))?;
    Ok(at)
}

fn forward_cond(writer: &mut CodeWriter<'_>, condition: u32) -> Result<usize, CompileError> {
    let at = writer.pos();
    writer.emit_word(enc::b_cond(condition, 0))?;
    Ok(at)
}

fn forward_b(writer: &mut CodeWriter<'_>) -> Result<usize, CompileError> {
    let at = writer.pos();
    writer.emit_word(enc::b(0))?;
    Ok(at)
}

fn emit_back_cond(
    writer: &mut CodeWriter<'_>,
    condition: u32,
    target: usize,
) -> Result<(), CompileError> {
    let offset = i32::try_from(target)
        .ok()
        .and_then(|target| i32::try_from(writer.pos()).ok().map(|from| target - from))
        .ok_or(CompileError::CodeTooLarge)?;
    writer.emit_word(enc::b_cond(condition, offset))?;
    Ok(())
}

fn bind(
    writer: &mut CodeWriter<'_>,
    branch: usize,
    kind: BranchRelocKind,
) -> Result<(), CompileError> {
    bind_at(writer, branch, writer.pos(), kind)
}

fn bind_at(
    writer: &mut CodeWriter<'_>,
    branch: usize,
    target: usize,
    kind: BranchRelocKind,
) -> Result<(), CompileError> {
    patch_relocation(writer, branch, target, kind)?;
    Ok(())
}
