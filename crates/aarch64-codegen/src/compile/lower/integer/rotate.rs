use aarch64_asm::{BranchRelocKind, enc, jit, patch_relocation};
use aarch64_ir::{Opcode, RotateDirection, ValueId};

use crate::Gpr;

use super::{
    CompileError, LowerCtx, Width, canonicalize, emit_extract, emit_move, immediate, integer_bits,
    slice_width, width,
};
use crate::compile::selection::BitSlice;

#[derive(Copy, Clone)]
enum Count {
    Immediate(u8),
    Register(Gpr),
}

impl LowerCtx<'_, '_, '_> {
    pub(in crate::compile::lower) fn rotate(
        &mut self,
        result: ValueId,
        input: ValueId,
        count: ValueId,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(result)?;
        let width = width(ty)?;
        let bits = integer_bits(ty)?;
        let slice = BitSlice::resolve(self.emitter.superblock, input)?;
        if slice.bits() != bits {
            return Err(CompileError::InvalidValue(input));
        }
        let src = self.input(slice.value(), slice_width(slice)?)?;
        let (dst, spill) = self.output(result)?;
        let mut count = match immediate(self.emitter.superblock, count) {
            Some(value) => Count::Immediate((value as u8) & (bits - 1)),
            None => Count::Register(self.input(count, Width::W32)?),
        };
        let direction = match self.opcode() {
            Opcode::RotateLeft => RotateDirection::Left,
            Opcode::RotateRight => RotateDirection::Right,
            _ => unreachable!("rotate lowering only accepts rotate opcodes"),
        };

        if bits < 32 {
            if matches!(count, Count::Register(register) if register == dst) {
                let saved = self.scratch.take()?;
                emit_move(&mut self.emitter.writer, Width::W32, saved, dst)?;
                count = Count::Register(saved);
            }
            self.prepare_narrow_rotate(dst, src, slice, direction)?;
            self.emit_rotate(width, dst, dst, count, direction)?;
            canonicalize(&mut self.emitter.writer, dst, width, ty)?;
        } else {
            self.emit_rotate(width, dst, src, count, direction)?;
        }
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn rotate_through_carry(
        &mut self,
        value: ValueId,
        flags: ValueId,
        input: ValueId,
        count: ValueId,
        carry: ValueId,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(value)?;
        let width = width(ty)?;
        let bits = integer_bits(ty)?;
        let direction = RotateDirection::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let slice = BitSlice::resolve(self.emitter.superblock, input)?;
        if slice.bits() != bits {
            return Err(CompileError::InvalidValue(input));
        }
        let source = self.input(slice.value(), slice_width(slice)?)?;
        let input = if bits < 32 {
            let input = self.scratch.take()?;
            emit_extract(
                &mut self.emitter.writer,
                input,
                source,
                slice_width(slice)?,
                slice.lsb(),
                bits,
                false,
            )?;
            input
        } else {
            source
        };
        let carry = self.input(carry, Width::W32)?;
        let count = self.carry_count(count)?;
        let value_needed = self.needed(value);
        let flags_needed = self.needed(flags);

        let (flags_dst, flags_spill, flags_work) = if flags_needed {
            let (dst, spill) = self.output(flags)?;
            let aliases_input = dst == input
                || dst == carry
                || matches!(count, Count::Register(register) if dst == register);
            let work = if aliases_input {
                self.scratch.take()?
            } else {
                dst
            };
            (Some(dst), spill, Some(work))
        } else {
            (None, None, None)
        };

        let reusable = self.scratch.checkpoint();
        if let Some(dst) = flags_work {
            self.emit_rotate_carry_flags(dst, input, carry, count, bits, width, direction)?;
        }
        self.scratch.restore(reusable);

        if value_needed {
            let (dst, spill) = self.output(value)?;
            let aliases_input =
                dst == carry || matches!(count, Count::Register(register) if dst == register);
            let work = if aliases_input {
                self.scratch.take()?
            } else {
                dst
            };
            self.emit_rotate_carry_value(work, input, carry, count, bits, width, direction)?;
            canonicalize(&mut self.emitter.writer, work, width, ty)?;
            if work != dst {
                emit_move(&mut self.emitter.writer, width, dst, work)?;
            }
            self.finish(dst, spill)?;
        }

        if let (Some(dst), Some(work)) = (flags_dst, flags_work) {
            if dst != work {
                emit_move(&mut self.emitter.writer, Width::W32, dst, work)?;
            }
            self.finish(dst, flags_spill)?;
        }
        Ok(())
    }

    fn carry_count(&mut self, count: ValueId) -> Result<Count, CompileError> {
        if let Some(count) = immediate(self.emitter.superblock, count) {
            return Ok(Count::Immediate(count as u8));
        }

        let count = self.input(count, Width::W32)?;
        Ok(Count::Register(count))
    }

    fn emit_rotate_carry_flags(
        &mut self,
        dst: Gpr,
        input: Gpr,
        carry: Gpr,
        count: Count,
        bits: u8,
        width: Width,
        direction: RotateDirection,
    ) -> Result<(), CompileError> {
        match count {
            Count::Immediate(0) => {
                emit_move(&mut self.emitter.writer, Width::W32, dst, carry)?;
            }
            Count::Immediate(count) => {
                let carry_bit = match direction {
                    RotateDirection::Left => bits - count,
                    RotateDirection::Right => count - 1,
                };
                match width {
                    Width::W32 => jit!(&mut self.emitter.writer;
                        ubfx W(dst.index()), W(input.index()), #carry_bit, #1
                    )?,
                    Width::X64 => jit!(&mut self.emitter.writer;
                        ubfx X(dst.index()), X(input.index()), #carry_bit, #1
                    )?,
                }
                if count == 1 {
                    let overflow = self.scratch.take()?;
                    self.emit_rotate_carry_overflow(
                        overflow, input, carry, bits, width, direction,
                    )?;
                    jit!(&mut self.emitter.writer;
                        bfi W(dst.index()), W(overflow.index()), #11, #1
                    )?;
                }
            }
            Count::Register(count) => {
                let overflow = self.scratch.take()?;
                self.emit_rotate_carry_overflow(overflow, input, carry, bits, width, direction)?;
                let shift = self.scratch.take()?;
                match direction {
                    RotateDirection::Left => jit!(&mut self.emitter.writer;
                        neg W(shift.index()), W(count.index());
                        add W(shift.index()), W(shift.index()), #bits
                    )?,
                    RotateDirection::Right => jit!(&mut self.emitter.writer;
                        sub W(shift.index()), W(count.index()), #1
                    )?,
                }
                match width {
                    Width::W32 => jit!(&mut self.emitter.writer;
                        lsr W(dst.index()), W(input.index()), W(shift.index())
                    )?,
                    Width::X64 => jit!(&mut self.emitter.writer;
                        lsr X(dst.index()), X(input.index()), W(shift.index())
                    )?,
                }
                jit!(&mut self.emitter.writer;
                    and W(dst.index()), W(dst.index()), #1
                )?;

                jit!(&mut self.emitter.writer;
                    bfi W(dst.index()), W(overflow.index()), #11, #1
                )?;
                if bits < 32 {
                    jit!(&mut self.emitter.writer;
                        sub W(shift.index()), W(count.index()), #1;
                        asr W(shift.index()), W(shift.index()), #31;
                        eor W(overflow.index()), W(dst.index()), W(carry.index());
                        and W(overflow.index()), W(overflow.index()), W(shift.index());
                        eor W(dst.index()), W(dst.index()), W(overflow.index())
                    )?;
                }
            }
        }
        Ok(())
    }

    fn emit_rotate_carry_overflow(
        &mut self,
        dst: Gpr,
        input: Gpr,
        carry: Gpr,
        bits: u8,
        width: Width,
        direction: RotateDirection,
    ) -> Result<(), CompileError> {
        let shift = i64::from(bits - 1);
        match (direction, width) {
            (RotateDirection::Left, Width::W32) => jit!(&mut self.emitter.writer;
                eor W(dst.index()), W(input.index()), W(input.index()), lsl #1;
                lsr W(dst.index()), W(dst.index()), #shift
            )?,
            (RotateDirection::Left, Width::X64) => jit!(&mut self.emitter.writer;
                eor X(dst.index()), X(input.index()), X(input.index()), lsl #1;
                lsr X(dst.index()), X(dst.index()), #shift
            )?,
            (RotateDirection::Right, Width::W32) => jit!(&mut self.emitter.writer;
                lsr W(dst.index()), W(input.index()), #shift;
                eor W(dst.index()), W(dst.index()), W(carry.index())
            )?,
            (RotateDirection::Right, Width::X64) => jit!(&mut self.emitter.writer;
                lsr X(dst.index()), X(input.index()), #shift;
                eor W(dst.index()), W(dst.index()), W(carry.index())
            )?,
        }
        Ok(())
    }

    fn emit_rotate_carry_value(
        &mut self,
        dst: Gpr,
        input: Gpr,
        carry: Gpr,
        count: Count,
        bits: u8,
        width: Width,
        direction: RotateDirection,
    ) -> Result<(), CompileError> {
        match count {
            Count::Immediate(0) => emit_move(&mut self.emitter.writer, width, dst, input),
            Count::Immediate(1) => {
                self.emit_rotate_carry_one(dst, input, carry, bits, width, direction)
            }
            Count::Immediate(count) => {
                self.emit_rotate_carry_immediate(dst, input, carry, count, bits, width, direction)
            }
            Count::Register(count) => {
                self.emit_rotate_carry_register(dst, input, carry, count, bits, width, direction)
            }
        }
    }

    fn emit_rotate_carry_one(
        &mut self,
        dst: Gpr,
        input: Gpr,
        carry: Gpr,
        bits: u8,
        width: Width,
        direction: RotateDirection,
    ) -> Result<(), CompileError> {
        match (direction, width, bits) {
            (RotateDirection::Left, Width::W32, _) => jit!(&mut self.emitter.writer;
                orr W(dst.index()), W(carry.index()), W(input.index()), lsl #1
            )?,
            (RotateDirection::Left, Width::X64, _) => jit!(&mut self.emitter.writer;
                orr X(dst.index()), X(carry.index()), X(input.index()), lsl #1
            )?,
            (RotateDirection::Right, Width::W32, 32) => jit!(&mut self.emitter.writer;
                extr W(dst.index()), W(carry.index()), W(input.index()), #1
            )?,
            (RotateDirection::Right, Width::X64, 64) => jit!(&mut self.emitter.writer;
                extr X(dst.index()), X(carry.index()), X(input.index()), #1
            )?,
            (RotateDirection::Right, Width::W32, _) => {
                let shift = i64::from(bits);
                jit!(&mut self.emitter.writer;
                    orr W(dst.index()), W(input.index()), W(carry.index()), lsl #shift;
                    lsr W(dst.index()), W(dst.index()), #1
                )?
            }
            _ => unreachable!("integer rotate widths are 8, 16, 32, or 64 bits"),
        }
        Ok(())
    }

    fn emit_rotate_carry_immediate(
        &mut self,
        dst: Gpr,
        input: Gpr,
        carry: Gpr,
        count: u8,
        bits: u8,
        width: Width,
        direction: RotateDirection,
    ) -> Result<(), CompileError> {
        let wrap_shift = i64::from(bits + 1 - count);
        let carry_shift = i64::from(match direction {
            RotateDirection::Left => count - 1,
            RotateDirection::Right => bits - count,
        });
        let data_shift = i64::from(count);
        let wrap = self.scratch.take()?;

        match (direction, width) {
            (RotateDirection::Left, Width::W32) => jit!(&mut self.emitter.writer;
                lsr W(wrap.index()), W(input.index()), #wrap_shift;
                lsl W(dst.index()), W(input.index()), #data_shift;
                orr W(dst.index()), W(dst.index()), W(carry.index()), lsl #carry_shift;
                orr W(dst.index()), W(dst.index()), W(wrap.index())
            )?,
            (RotateDirection::Left, Width::X64) => jit!(&mut self.emitter.writer;
                lsr X(wrap.index()), X(input.index()), #wrap_shift;
                lsl X(dst.index()), X(input.index()), #data_shift;
                orr X(dst.index()), X(dst.index()), X(carry.index()), lsl #carry_shift;
                orr X(dst.index()), X(dst.index()), X(wrap.index())
            )?,
            (RotateDirection::Right, Width::W32) => jit!(&mut self.emitter.writer;
                lsl W(wrap.index()), W(input.index()), #wrap_shift;
                lsr W(dst.index()), W(input.index()), #data_shift;
                orr W(dst.index()), W(dst.index()), W(carry.index()), lsl #carry_shift;
                orr W(dst.index()), W(dst.index()), W(wrap.index())
            )?,
            (RotateDirection::Right, Width::X64) => jit!(&mut self.emitter.writer;
                lsl X(wrap.index()), X(input.index()), #wrap_shift;
                lsr X(dst.index()), X(input.index()), #data_shift;
                orr X(dst.index()), X(dst.index()), X(carry.index()), lsl #carry_shift;
                orr X(dst.index()), X(dst.index()), X(wrap.index())
            )?,
        }
        Ok(())
    }

    fn emit_rotate_carry_register(
        &mut self,
        dst: Gpr,
        input: Gpr,
        carry: Gpr,
        count: Gpr,
        bits: u8,
        width: Width,
        direction: RotateDirection,
    ) -> Result<(), CompileError> {
        if bits == 32 {
            jit!(&mut self.emitter.writer;
                mov W(dst.index()), W(input.index())
            )?;
        } else {
            emit_move(&mut self.emitter.writer, width, dst, input)?;
        }
        let done = self.emitter.writer.pos();
        self.emitter
            .writer
            .emit_word(enc::cbz(0, count.index().into(), 0))?;

        let temporary = self.scratch.take()?;
        jit!(&mut self.emitter.writer;
            neg W(temporary.index()), W(count.index())
        )?;
        if bits < 32 {
            jit!(&mut self.emitter.writer;
                add W(temporary.index()), W(temporary.index()), #(bits + 1)
            )?;
        }
        match (direction, width) {
            (RotateDirection::Left, Width::W32) => {
                jit!(&mut self.emitter.writer;
                    lsr W(temporary.index()), W(input.index()), W(temporary.index())
                )?;
                if bits == 32 {
                    jit!(&mut self.emitter.writer;
                        lsr W(temporary.index()), W(temporary.index()), #1
                    )?;
                }
            }
            (RotateDirection::Left, Width::X64) => jit!(&mut self.emitter.writer;
                lsr X(temporary.index()), X(input.index()), W(temporary.index());
                lsr X(temporary.index()), X(temporary.index()), #1
            )?,
            (RotateDirection::Right, Width::W32) => {
                jit!(&mut self.emitter.writer;
                    lsl W(temporary.index()), W(input.index()), W(temporary.index())
                )?;
                if bits == 32 {
                    jit!(&mut self.emitter.writer;
                        lsl W(temporary.index()), W(temporary.index()), #1
                    )?;
                }
            }
            (RotateDirection::Right, Width::X64) => jit!(&mut self.emitter.writer;
                lsl X(temporary.index()), X(input.index()), W(temporary.index());
                lsl X(temporary.index()), X(temporary.index()), #1
            )?,
        }

        match (direction, width) {
            (RotateDirection::Left, Width::W32) => jit!(&mut self.emitter.writer;
                lsl W(dst.index()), W(input.index()), W(count.index())
            )?,
            (RotateDirection::Left, Width::X64) => jit!(&mut self.emitter.writer;
                lsl X(dst.index()), X(input.index()), W(count.index())
            )?,
            (RotateDirection::Right, Width::W32) => jit!(&mut self.emitter.writer;
                lsr W(dst.index()), W(input.index()), W(count.index())
            )?,
            (RotateDirection::Right, Width::X64) => jit!(&mut self.emitter.writer;
                lsr X(dst.index()), X(input.index()), W(count.index())
            )?,
        }
        match width {
            Width::W32 => jit!(&mut self.emitter.writer;
                orr W(dst.index()), W(dst.index()), W(temporary.index())
            )?,
            Width::X64 => jit!(&mut self.emitter.writer;
                orr X(dst.index()), X(dst.index()), X(temporary.index())
            )?,
        }

        match direction {
            RotateDirection::Left => jit!(&mut self.emitter.writer;
                sub W(temporary.index()), W(count.index()), #1
            )?,
            RotateDirection::Right => jit!(&mut self.emitter.writer;
                neg W(temporary.index()), W(count.index());
                add W(temporary.index()), W(temporary.index()), #bits
            )?,
        }
        match width {
            Width::W32 => jit!(&mut self.emitter.writer;
                lsl W(temporary.index()), W(carry.index()), W(temporary.index());
                orr W(dst.index()), W(dst.index()), W(temporary.index())
            )?,
            Width::X64 => jit!(&mut self.emitter.writer;
                lsl X(temporary.index()), X(carry.index()), W(temporary.index());
                orr X(dst.index()), X(dst.index()), X(temporary.index())
            )?,
        }
        let target = self.emitter.writer.pos();
        patch_relocation(
            &mut self.emitter.writer,
            done,
            target,
            BranchRelocKind::Cbz19,
        )?;
        Ok(())
    }

    fn prepare_narrow_rotate(
        &mut self,
        dst: Gpr,
        src: Gpr,
        slice: BitSlice,
        direction: RotateDirection,
    ) -> Result<(), CompileError> {
        let bits = slice.bits();
        if slice.lsb() == 0 {
            if dst != src {
                emit_move(&mut self.emitter.writer, Width::W32, dst, src)?;
            }
        } else {
            emit_extract(
                &mut self.emitter.writer,
                dst,
                src,
                slice_width(slice)?,
                slice.lsb(),
                bits,
                false,
            )?;
        }

        let duplicate = match direction {
            RotateDirection::Left => 32 - bits,
            RotateDirection::Right => bits,
        };
        let writer = &mut self.emitter.writer;
        jit!(writer; bfi W(dst.index()), W(dst.index()), #duplicate, #bits)?;

        Ok(())
    }

    fn emit_rotate(
        &mut self,
        width: Width,
        dst: Gpr,
        src: Gpr,
        count: Count,
        direction: RotateDirection,
    ) -> Result<(), CompileError> {
        match count {
            Count::Immediate(count) => {
                let count = match direction {
                    RotateDirection::Left => (width.bits() - count) & (width.bits() - 1),
                    RotateDirection::Right => count,
                };
                let writer = &mut self.emitter.writer;
                match width {
                    Width::W32 => jit!(writer;
                        extr W(dst.index()), W(src.index()), W(src.index()), #count
                    )?,
                    Width::X64 => jit!(writer;
                        extr X(dst.index()), X(src.index()), X(src.index()), #count
                    )?,
                }
            }
            Count::Register(count) if direction == RotateDirection::Left => {
                let rotated = self.scratch.take()?;
                let writer = &mut self.emitter.writer;
                jit!(writer; neg W(rotated.index()), W(count.index()))?;
                match width {
                    Width::W32 => jit!(writer;
                        rorv W(dst.index()), W(src.index()), W(rotated.index())
                    )?,
                    Width::X64 => jit!(writer;
                        rorv X(dst.index()), X(src.index()), X(rotated.index())
                    )?,
                }
            }
            Count::Register(count) => {
                let writer = &mut self.emitter.writer;
                match width {
                    Width::W32 => jit!(writer;
                        rorv W(dst.index()), W(src.index()), W(count.index())
                    )?,
                    Width::X64 => jit!(writer;
                        rorv X(dst.index()), X(src.index()), X(count.index())
                    )?,
                }
            }
        }
        Ok(())
    }
}
