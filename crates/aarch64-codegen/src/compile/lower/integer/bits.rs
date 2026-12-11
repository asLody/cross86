use aarch64_asm::{enc, jit};
use aarch64_ir::{AccessSize, BitRange, Opcode, Type, ValueId};

use crate::{
    Aarch64Features,
    compile::selection::{BitSlice, upper_bits_are_zero},
};

use super::{
    CompileError, LowerCtx, Width, emit_extract, emit_insert, emit_move, emit_resize,
    has_zero_upper, integer_bits, width, word_input,
};

impl LowerCtx<'_, '_, '_> {
    pub(in crate::compile::lower) fn extract_bits(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let width = match (
            width(self.value_type(input)?)?,
            width(self.value_type(result)?)?,
        ) {
            (Width::W32, Width::W32) => Width::W32,
            _ => Width::X64,
        };
        let range =
            BitRange::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let source = self.input(input, width)?;
        let (dst, spill) = self.output(result)?;
        emit_extract(
            &mut self.emitter.writer,
            dst,
            source,
            width,
            range.lsb(),
            range.bits(),
            false,
        )?;
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn crc32(
        &mut self,
        result: ValueId,
        checksum: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        if !self
            .emitter
            .config
            .features
            .contains(Aarch64Features::CRC32)
        {
            return Err(CompileError::MissingHostFeature(Aarch64Features::CRC32));
        }
        let size = AccessSize::decode(self.aux())
            .filter(|size| {
                matches!(
                    size,
                    AccessSize::Byte | AccessSize::Word | AccessSize::Dword | AccessSize::Qword
                )
            })
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let expected = match size {
            AccessSize::Byte => Type::I8,
            AccessSize::Word => Type::I16,
            AccessSize::Dword => Type::I32,
            AccessSize::Qword => Type::I64,
            AccessSize::Vec128 | AccessSize::Vec256 => unreachable!(),
        };
        if self.value_type(input)? != expected {
            return Err(CompileError::InvalidInstruction(self.inst));
        }

        let checksum = self.input(checksum, super::Width::W32)?;
        let input = self.input(input, width(expected)?)?;
        let (dst, spill) = self.output(result)?;
        let (rd, rn, rm) = (
            u32::from(dst.index()),
            u32::from(checksum.index()),
            u32::from(input.index()),
        );
        let word = match size {
            AccessSize::Byte => enc::crc32cb(rd, rn, rm),
            AccessSize::Word => enc::crc32ch(rd, rn, rm),
            AccessSize::Dword => enc::crc32cw(rd, rn, rm),
            AccessSize::Qword => enc::crc32cx(rd, rn, rm),
            AccessSize::Vec128 | AccessSize::Vec256 => unreachable!(),
        };
        self.emitter.writer.emit_word(word)?;
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn byte_swap(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(result)?;
        let width = width(ty)?;
        let bits = integer_bits(ty)?;
        let input = word_input(self.emitter.superblock, input, ty)?;
        let src = self.input(input, width)?;
        let (dst, spill) = self.output(result)?;
        let writer = &mut self.emitter.writer;
        match bits {
            16 => jit!(writer; rev16 W(dst.index()), W(src.index()))?,
            32 => jit!(writer; rev W(dst.index()), W(src.index()))?,
            64 => jit!(writer; rev X(dst.index()), X(src.index()))?,
            _ => return Err(CompileError::UnsupportedType(ty)),
        }
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn bit_scan(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(result)?;
        let width = width(ty)?;
        let bits = integer_bits(ty)?;
        let input = word_input(self.emitter.superblock, input, ty)?;
        let src = self.input(input, width)?;
        let (dst, spill) = self.output(result)?;
        let opcode = self.opcode();
        let writer = &mut self.emitter.writer;
        match (opcode, bits) {
            (Opcode::BitScanForward, 16) => jit!(writer;
                uxth W(dst.index()), W(src.index());
                rbit W(dst.index()), W(dst.index());
                clz W(dst.index()), W(dst.index())
            )?,
            (Opcode::BitScanForward, 32) => jit!(writer;
                rbit W(dst.index()), W(src.index());
                clz W(dst.index()), W(dst.index())
            )?,
            (Opcode::BitScanForward, 64) => jit!(writer;
                rbit X(dst.index()), X(src.index());
                clz X(dst.index()), X(dst.index())
            )?,
            (Opcode::BitScanReverse, 16) => jit!(writer;
                uxth W(dst.index()), W(src.index());
                clz W(dst.index()), W(dst.index());
                eor W(dst.index()), W(dst.index()), #31_i64
            )?,
            (Opcode::BitScanReverse, 32) => jit!(writer;
                clz W(dst.index()), W(src.index());
                eor W(dst.index()), W(dst.index()), #31_i64
            )?,
            (Opcode::BitScanReverse, 64) => jit!(writer;
                clz X(dst.index()), X(src.index());
                eor X(dst.index()), X(dst.index()), #63_i64
            )?,
            _ => return Err(CompileError::UnsupportedType(ty)),
        }
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn count_zeros(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(result)?;
        let width = width(ty)?;
        let bits = integer_bits(ty)?;
        let input = word_input(self.emitter.superblock, input, ty)?;
        let src = self.input(input, width)?;
        let (dst, spill) = self.output(result)?;
        let opcode = self.opcode();
        let writer = &mut self.emitter.writer;
        match (opcode, bits) {
            (Opcode::CountLeadingZeros, 16) => jit!(writer;
                uxth W(dst.index()), W(src.index());
                clz W(dst.index()), W(dst.index());
                sub W(dst.index()), W(dst.index()), #16_i64
            )?,
            (Opcode::CountLeadingZeros, 32) => {
                jit!(writer; clz W(dst.index()), W(src.index()))?;
            }
            (Opcode::CountLeadingZeros, 64) => {
                jit!(writer; clz X(dst.index()), X(src.index()))?;
            }
            (Opcode::CountTrailingZeros, 16) => jit!(writer;
                orr W(dst.index()), W(src.index()), #0x1_0000_i64;
                rbit W(dst.index()), W(dst.index());
                clz W(dst.index()), W(dst.index())
            )?,
            (Opcode::CountTrailingZeros, 32) => jit!(writer;
                rbit W(dst.index()), W(src.index());
                clz W(dst.index()), W(dst.index())
            )?,
            (Opcode::CountTrailingZeros, 64) => jit!(writer;
                rbit X(dst.index()), X(src.index());
                clz X(dst.index()), X(dst.index())
            )?,
            _ => return Err(CompileError::UnsupportedType(ty)),
        }
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn population_count(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(result)?;
        let width = width(ty)?;
        let bits = integer_bits(ty)?;
        let input = word_input(self.emitter.superblock, input, ty)?;
        let src = self.input(input, width)?;
        let (dst, spill) = self.output(result)?;
        let vector = self.vector_scratch.take()?;
        let writer = &mut self.emitter.writer;
        match bits {
            16 => jit!(writer;
                uxth W(dst.index()), W(src.index());
                fmov S(vector.index()), W(dst.index())
            )?,
            32 => jit!(writer; fmov S(vector.index()), W(src.index()))?,
            64 => jit!(writer; fmov D(vector.index()), X(src.index()))?,
            _ => return Err(CompileError::UnsupportedType(ty)),
        }
        jit!(writer;
            cnt V(vector.index()).b8, V(vector.index()).b8;
            addv V(vector.index()).b[0], V(vector.index()).b8;
            umov W(dst.index()), V(vector.index()).b[0]
        )?;
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn resize(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        if self.emitter.storage(result) != result {
            return Ok(());
        }
        if self.result_location(result).is_none() {
            return Ok(());
        }
        let source_ty = self.value_type(input)?;
        let result_ty = self.value_type(result)?;
        let opcode = self.opcode();
        if opcode == Opcode::Truncate && result_ty == Type::I32 {
            let source = self.emitter.storage(input);
            let result_location = self.result_location(result);
            if result_location.is_some() && result_location == self.input_location(source) {
                return Ok(());
            }
        }
        let slice = matches!(opcode, Opcode::ZeroExtend | Opcode::SignExtend)
            .then(|| BitSlice::resolve(self.emitter.superblock, input))
            .transpose()?;
        let selected = slice.map_or(input, BitSlice::value);
        let selected_ty = self.value_type(selected)?;
        let stored = self.emitter.storage(selected);
        let stored_ty = self.value_type(stored)?;
        let (dst, spill) = self.output(result)?;
        let src = self.input(selected, width(selected_ty)?)?;
        if opcode == Opcode::Truncate
            && upper_bits_are_zero(self.emitter.superblock, input, integer_bits(result_ty)?)?
        {
            if dst != src {
                emit_move(&mut self.emitter.writer, width(result_ty)?, dst, src)?;
            }
            return self.finish(dst, spill);
        }
        if opcode == Opcode::ZeroExtend
            && integer_bits(source_ty)? < integer_bits(result_ty)?
            && integer_bits(stored_ty)? > integer_bits(source_ty)?
            && upper_bits_are_zero(self.emitter.superblock, stored, integer_bits(source_ty)?)?
        {
            if dst != src {
                emit_move(&mut self.emitter.writer, width(result_ty)?, dst, src)?;
            }
            return self.finish(dst, spill);
        }
        if opcode == Opcode::ZeroExtend
            && selected == input
            && integer_bits(source_ty)? < integer_bits(result_ty)?
            && dst == src
            && has_zero_upper(self.emitter.superblock, input)?
        {
            return self.finish(dst, spill);
        }
        if let Some(slice) = slice {
            let result_width = width(result_ty)?;
            let result_bits = integer_bits(result_ty)?;
            let signed = opcode == Opcode::SignExtend;
            emit_extract(
                &mut self.emitter.writer,
                dst,
                src,
                result_width,
                slice.lsb(),
                slice.bits().min(result_bits),
                signed,
            )?;
            if signed && result_bits < result_width.bits() {
                emit_extract(
                    &mut self.emitter.writer,
                    dst,
                    dst,
                    result_width,
                    0,
                    result_bits,
                    false,
                )?;
            }
        } else {
            emit_resize(
                &mut self.emitter.writer,
                opcode,
                dst,
                src,
                source_ty,
                result_ty,
            )?;
        }
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn extract(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        if self.result_location(result).is_none() {
            return Ok(());
        }
        let source_ty = self.value_type(input)?;
        let result_ty = self.value_type(result)?;
        let source_width = width(source_ty)?;
        let bits = integer_bits(result_ty)?;
        let lsb = self
            .aux()
            .checked_mul(8)
            .and_then(|value| u8::try_from(value).ok())
            .ok_or(CompileError::InvalidValue(result))?;
        let (dst, spill) = self.output(result)?;
        let src = self.input(input, source_width)?;
        emit_extract(
            &mut self.emitter.writer,
            dst,
            src,
            source_width,
            lsb,
            bits,
            false,
        )?;
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn insert(
        &mut self,
        result: ValueId,
        base: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let result_ty = self.value_type(result)?;
        let input_ty = self.value_type(input)?;
        let result_width = width(result_ty)?;
        let bits = integer_bits(input_ty)?;
        let lsb = self
            .aux()
            .checked_mul(8)
            .and_then(|value| u8::try_from(value).ok())
            .ok_or(CompileError::InvalidValue(result))?;
        let (dst, spill) = self.output(result)?;
        let base = self.input(base, result_width)?;
        let input = self.input(input, width(input_ty)?)?;
        emit_insert(
            &mut self.emitter.writer,
            dst,
            base,
            input,
            result_width,
            lsb,
            bits,
        )?;
        self.finish(dst, spill)
    }
}
