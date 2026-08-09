use aarch64_ir::{
    ElementSize, Type, ValueId, VectorBinaryKind, VectorBinaryOp, VectorExtractOffset,
    VectorShiftKind, VectorShiftOp, VectorShuffle2Mask, VectorShuffleMask,
};
use iced_x86::{EncodingKind, OpKind};

use crate::{LiftError, VectorPermuteSem, lift::context::LiftCtx};

#[derive(Copy, Clone)]
struct PermuteControl {
    element: ElementSize,
    mask: ValueId,
    offsets: ValueId,
    byte_shift: ValueId,
    selector_shift: Option<ValueId>,
}

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn vector_extract128(&mut self) -> Result<(), LiftError> {
        if self.inst.encoding() != EncodingKind::VEX {
            return self.unsupported();
        }
        self.require_operands(3)?;
        let destination = self.destination(0)?;
        let source = self.vector_view(1)?;
        if !source.is_ymm() {
            return self.unsupported_operand(1);
        }
        let value = if self.inst.immediate8() & 1 == 0 {
            self.state.read_vector(self.block, source)?
        } else {
            self.state.read_ymm_high(self.block, source)?
        };
        destination.write(self, value)
    }

    pub(in crate::lift::instruction) fn vector_insert128(&mut self) -> Result<(), LiftError> {
        if self.inst.encoding() != EncodingKind::VEX {
            return self.unsupported();
        }
        self.require_operands(4)?;
        let destination = self.vector_view(0)?;
        if !destination.is_ymm() {
            return self.unsupported();
        }
        let base = self.read_vector_halves(1, true)?;
        let input = self.read_operand(2, Type::V128)?;
        let (low, high) = match self.inst.immediate8() & 1 {
            0 => (
                input,
                base.high
                    .unwrap_or_else(|| unreachable!("YMM input has a high half")),
            ),
            1 => (base.low, input),
            _ => unreachable!(),
        };
        self.write_vector_halves(
            destination,
            super::VectorHalves {
                low,
                high: Some(high),
            },
        )
    }

    pub(in crate::lift::instruction) fn vector_permute128(&mut self) -> Result<(), LiftError> {
        let operands = self.vector_binary_immediate()?;
        if !operands.dst.is_ymm() {
            return self.unsupported();
        }
        let Some(lhs_high) = operands.lhs.high else {
            return self.unsupported();
        };
        let Some(rhs_high) = operands.rhs.high else {
            return self.unsupported();
        };
        let candidates = [operands.lhs.low, lhs_high, operands.rhs.low, rhs_high];
        let control = self.inst.immediate8();
        let zero = if control & 0x88 != 0 {
            Some(self.zero_vector()?)
        } else {
            None
        };
        let low = if control & 0x08 != 0 {
            zero.unwrap_or_else(|| unreachable!("low-half zero was requested"))
        } else {
            candidates[usize::from(control & 3)]
        };
        let high = if control & 0x80 != 0 {
            zero.unwrap_or_else(|| unreachable!("high-half zero was requested"))
        } else {
            candidates[usize::from((control >> 4) & 3)]
        };
        self.write_vector_halves(
            operands.dst,
            super::VectorHalves {
                low,
                high: Some(high),
            },
        )
    }

    pub(in crate::lift::instruction) fn vector_permute_dwords(&mut self) -> Result<(), LiftError> {
        let operands = self.vector_binary_operands()?;
        let (Some(indices_high), Some(table_high)) = (operands.lhs.high, operands.rhs.high) else {
            return self.unsupported();
        };
        if !operands.dst.is_ymm() {
            return self.unsupported();
        }

        let mask = self.block.immediate(self.source, Type::I32, 7)?;
        let mask = self
            .block
            .vector_broadcast(self.source, mask, Type::V128, ElementSize::I32)?;
        let offsets = self.block.immediate(self.source, Type::I32, 0x0302_0100)?;
        let offsets =
            self.block
                .vector_broadcast(self.source, offsets, Type::V128, ElementSize::I32)?;
        let shift = self.block.immediate(self.source, Type::I8, 2)?;

        let low = self.permute_dword_half(
            operands.rhs.low,
            table_high,
            operands.lhs.low,
            mask,
            offsets,
            shift,
        )?;
        let high = self.permute_dword_half(
            operands.rhs.low,
            table_high,
            indices_high,
            mask,
            offsets,
            shift,
        )?;
        self.write_vector_halves(
            operands.dst,
            super::VectorHalves {
                low,
                high: Some(high),
            },
        )
    }

    fn permute_dword_half(
        &mut self,
        table_low: ValueId,
        table_high: ValueId,
        indices: ValueId,
        mask: ValueId,
        offsets: ValueId,
        shift: ValueId,
    ) -> Result<ValueId, LiftError> {
        let indices = self.block.and(self.source, indices, mask, Type::V128)?;
        let transpose_bytes = VectorBinaryOp::new(VectorBinaryKind::Transpose1, ElementSize::I8);
        let indices =
            self.block
                .vector_binary(self.source, indices, indices, Type::V128, transpose_bytes)?;
        let transpose_halfwords =
            VectorBinaryOp::new(VectorBinaryKind::Transpose1, ElementSize::I16);
        let indices = self.block.vector_binary(
            self.source,
            indices,
            indices,
            Type::V128,
            transpose_halfwords,
        )?;
        let indices = self.block.vector_shift(
            self.source,
            indices,
            shift,
            Type::V128,
            VectorShiftOp::new(VectorShiftKind::Left, ElementSize::I8),
        )?;
        let indices = self.block.vector_binary(
            self.source,
            indices,
            offsets,
            Type::V128,
            VectorBinaryOp::new(VectorBinaryKind::Add, ElementSize::I8),
        )?;
        self.block
            .vector_table_lookup2(self.source, table_low, table_high, indices)
            .map_err(Into::into)
    }

    pub(in crate::lift::instruction) fn vector_permute_qwords(&mut self) -> Result<(), LiftError> {
        let operands = self.vector_unary_operands(1)?;
        let Some(input_high) = operands.input.high else {
            return self.unsupported();
        };
        if !operands.dst.is_ymm() {
            return self.unsupported();
        }

        let control = self.inst.immediate8();
        let low = self.permute_qword_half(operands.input.low, input_high, control)?;
        let high = self.permute_qword_half(operands.input.low, input_high, control >> 4)?;
        self.write_vector_halves(
            operands.dst,
            super::VectorHalves {
                low,
                high: Some(high),
            },
        )
    }

    fn permute_qword_half(
        &mut self,
        low: ValueId,
        high: ValueId,
        control: u8,
    ) -> Result<ValueId, LiftError> {
        let mask = VectorShuffle2Mask::new(ElementSize::I64, &[control & 3, (control >> 2) & 3])
            .unwrap_or_else(|| unreachable!("VPERMQ selectors always fit"));
        self.block
            .vector_shuffle2(self.source, low, high, mask)
            .map_err(Into::into)
    }

    pub(in crate::lift::instruction) fn vector_permute_elements(
        &mut self,
        element: ElementSize,
    ) -> Result<(), LiftError> {
        if self.inst.encoding() != EncodingKind::VEX {
            return self.unsupported();
        }
        self.require_operands(3)?;
        let dst = self.vector_view(0)?;
        let wide = dst.is_ymm();
        let input = self.read_vector_halves(1, wide)?;
        let (low, high) = if self.inst.op_kind(2) == OpKind::Immediate8 {
            let control = self.inst.immediate8();
            let low = self.permute_elements_immediate(input.low, element, control)?;
            let high = input
                .high
                .map(|input| {
                    let control = if element == ElementSize::I64 {
                        control >> 2
                    } else {
                        control
                    };
                    self.permute_elements_immediate(input, element, control)
                })
                .transpose()?;
            (low, high)
        } else {
            let indices = self.read_vector_halves(2, wide)?;
            let control = self.permute_control(element)?;
            let low = self.permute_elements_variable(input.low, indices.low, control)?;
            let high = input
                .high
                .zip(indices.high)
                .map(|(input, indices)| self.permute_elements_variable(input, indices, control))
                .transpose()?;
            (low, high)
        };
        self.write_vector_halves(dst, super::VectorHalves { low, high })
    }

    fn permute_elements_immediate(
        &mut self,
        input: ValueId,
        element: ElementSize,
        control: u8,
    ) -> Result<ValueId, LiftError> {
        let mask = match element {
            ElementSize::I32 => VectorShuffleMask::new(
                element,
                &[
                    control & 3,
                    (control >> 2) & 3,
                    (control >> 4) & 3,
                    (control >> 6) & 3,
                ],
            ),
            ElementSize::I64 => VectorShuffleMask::new(element, &[control & 1, (control >> 1) & 1]),
            ElementSize::I8 | ElementSize::I16 => None,
        }
        .unwrap_or_else(|| unreachable!("VPERMIL selectors fit one 128-bit lane"));
        self.block
            .vector_shuffle(self.source, input, Type::V128, mask)
            .map_err(Into::into)
    }

    fn permute_control(&mut self, element: ElementSize) -> Result<PermuteControl, LiftError> {
        let (element_ty, selector_mask, byte_offsets, byte_shift, selector_shift) = match element {
            ElementSize::I32 => (Type::I32, 3, 0x0302_0100, 2, None),
            ElementSize::I64 => (
                Type::I64,
                1,
                0x0706_0504_0302_0100,
                3,
                Some(self.block.immediate(self.source, Type::I8, 1)?),
            ),
            ElementSize::I8 | ElementSize::I16 => unreachable!(),
        };
        let mask = self
            .block
            .immediate(self.source, element_ty, selector_mask)?;
        let mask = self
            .block
            .vector_broadcast(self.source, mask, Type::V128, element)?;
        let offsets = self
            .block
            .immediate(self.source, element_ty, byte_offsets)?;
        let offsets = self
            .block
            .vector_broadcast(self.source, offsets, Type::V128, element)?;
        let byte_shift = self.block.immediate(self.source, Type::I8, byte_shift)?;
        Ok(PermuteControl {
            element,
            mask,
            offsets,
            byte_shift,
            selector_shift,
        })
    }

    fn permute_elements_variable(
        &mut self,
        input: ValueId,
        mut indices: ValueId,
        control: PermuteControl,
    ) -> Result<ValueId, LiftError> {
        if let Some(shift) = control.selector_shift {
            indices = self.block.vector_shift(
                self.source,
                indices,
                shift,
                Type::V128,
                VectorShiftOp::new(VectorShiftKind::Right, ElementSize::I64),
            )?;
        }
        indices = self
            .block
            .and(self.source, indices, control.mask, Type::V128)?;
        for transpose in [ElementSize::I8, ElementSize::I16] {
            indices = self.block.vector_binary(
                self.source,
                indices,
                indices,
                Type::V128,
                VectorBinaryOp::new(VectorBinaryKind::Transpose1, transpose),
            )?;
        }
        if control.element == ElementSize::I64 {
            indices = self.block.vector_binary(
                self.source,
                indices,
                indices,
                Type::V128,
                VectorBinaryOp::new(VectorBinaryKind::Transpose1, ElementSize::I32),
            )?;
        }
        indices = self.block.vector_shift(
            self.source,
            indices,
            control.byte_shift,
            Type::V128,
            VectorShiftOp::new(VectorShiftKind::Left, ElementSize::I8),
        )?;
        indices = self.block.vector_binary(
            self.source,
            indices,
            control.offsets,
            Type::V128,
            VectorBinaryOp::new(VectorBinaryKind::Add, ElementSize::I8),
        )?;
        self.block
            .vector_table_lookup(self.source, input, indices, Type::V128)
            .map_err(Into::into)
    }

    pub(in crate::lift::instruction) fn vector_shuffle2(
        &mut self,
        element: ElementSize,
    ) -> Result<(), LiftError> {
        let operands = self.vector_binary_immediate()?;
        let immediate = self.inst.immediate8();
        let low = self.shuffle_half(operands.lhs.low, operands.rhs.low, element, immediate)?;
        let high = match (operands.lhs.high, operands.rhs.high) {
            (Some(lhs), Some(rhs)) => {
                let control = match element {
                    ElementSize::I32 => immediate,
                    ElementSize::I64 => immediate >> 2,
                    ElementSize::I8 | ElementSize::I16 => unreachable!(),
                };
                Some(self.shuffle_half(lhs, rhs, element, control)?)
            }
            (None, None) => None,
            _ => return self.unsupported(),
        };
        self.write_vector_halves(operands.dst, super::VectorHalves { low, high })
    }

    fn shuffle_half(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        element: ElementSize,
        control: u8,
    ) -> Result<ValueId, LiftError> {
        let mask = match element {
            ElementSize::I32 => VectorShuffle2Mask::new(
                element,
                &[
                    control & 3,
                    (control >> 2) & 3,
                    4 + ((control >> 4) & 3),
                    4 + ((control >> 6) & 3),
                ],
            ),
            ElementSize::I64 => {
                VectorShuffle2Mask::new(element, &[control & 1, 2 + ((control >> 1) & 1)])
            }
            ElementSize::I8 | ElementSize::I16 => None,
        }
        .unwrap_or_else(|| unreachable!("x86 SHUF selectors always fit"));
        self.block
            .vector_shuffle2(self.source, lhs, rhs, mask)
            .map_err(Into::into)
    }

    pub(in crate::lift::instruction) fn vector_byte_shuffle(&mut self) -> Result<(), LiftError> {
        let destination = self.vector_view(0)?;
        let ymm = destination.is_ymm();
        let (table, indices_operand) = match self.inst.encoding() {
            EncodingKind::Legacy => {
                self.require_operands(2)?;
                (self.read_vector_halves(0, ymm)?, 1)
            }
            EncodingKind::VEX => {
                self.require_operands(3)?;
                (self.read_vector_halves(1, ymm)?, 2)
            }
            _ => return self.unsupported(),
        };
        let indices = self.read_vector_halves(indices_operand, ymm)?;
        let mask = self.block.immediate(self.source, Type::I8, 0x8f)?;
        let mask = self
            .block
            .vector_broadcast(self.source, mask, Type::V128, ElementSize::I8)?;
        let low = self.byte_shuffle_half(table.low, indices.low, mask)?;
        let high = table
            .high
            .zip(indices.high)
            .map(|(table, indices)| self.byte_shuffle_half(table, indices, mask))
            .transpose()?;
        self.write_vector_halves(destination, super::VectorHalves { low, high })
    }

    fn byte_shuffle_half(
        &mut self,
        table: ValueId,
        indices: ValueId,
        mask: ValueId,
    ) -> Result<ValueId, LiftError> {
        let indices = self.block.and(self.source, indices, mask, Type::V128)?;
        self.block
            .vector_table_lookup(self.source, table, indices, Type::V128)
            .map_err(Into::into)
    }

    pub(in crate::lift::instruction) fn vector_permute(
        &mut self,
        operation: VectorPermuteSem,
    ) -> Result<(), LiftError> {
        match operation {
            VectorPermuteSem::AlignRight => self.align_right(),
            VectorPermuteSem::ShiftLeftBytes | VectorPermuteSem::ShiftRightBytes => {
                self.shift_bytes(operation)
            }
        }
    }

    fn align_right(&mut self) -> Result<(), LiftError> {
        let operands = self.vector_binary_immediate()?;
        let offset = self.inst.immediate8();
        self.map_vector_binary(operands, |ctx, upper, lower| {
            ctx.align_half(upper, lower, offset)
        })
    }

    fn align_half(
        &mut self,
        upper: ValueId,
        lower: ValueId,
        offset: u8,
    ) -> Result<ValueId, LiftError> {
        Ok(match offset {
            0 => lower,
            1..=15 => self.extract_vectors(lower, upper, offset)?,
            16 => upper,
            17..=31 => {
                let zero = self.zero_vector()?;
                self.extract_vectors(upper, zero, offset - 16)?
            }
            _ => self.zero_vector()?,
        })
    }

    fn shift_bytes(&mut self, operation: VectorPermuteSem) -> Result<(), LiftError> {
        let dst = self.vector_view(0)?;
        let inputs = match self.inst.encoding() {
            EncodingKind::Legacy => {
                self.require_operands(2)?;
                super::VectorHalves {
                    low: self.state.read_vector(self.block, dst)?,
                    high: None,
                }
            }
            EncodingKind::VEX => {
                self.require_operands(3)?;
                self.read_vector_halves(1, dst.is_ymm())?
            }
            _ => return self.unsupported(),
        };
        let count = self.inst.immediate8();
        let low = self.shift_byte_half(inputs.low, operation, count)?;
        let high = inputs
            .high
            .map(|input| self.shift_byte_half(input, operation, count))
            .transpose()?;
        self.write_vector_halves(dst, super::VectorHalves { low, high })
    }

    fn shift_byte_half(
        &mut self,
        input: ValueId,
        operation: VectorPermuteSem,
        count: u8,
    ) -> Result<ValueId, LiftError> {
        Ok(match count {
            0 => input,
            16.. => self.zero_vector()?,
            _ => {
                let zero = self.zero_vector()?;
                match operation {
                    VectorPermuteSem::ShiftLeftBytes => {
                        self.extract_vectors(zero, input, 16 - count)?
                    }
                    VectorPermuteSem::ShiftRightBytes => {
                        self.extract_vectors(input, zero, count)?
                    }
                    VectorPermuteSem::AlignRight => unreachable!(),
                }
            }
        })
    }

    fn extract_vectors(
        &mut self,
        lower: ValueId,
        upper: ValueId,
        offset: u8,
    ) -> Result<ValueId, LiftError> {
        let Some(offset) = VectorExtractOffset::new(offset) else {
            return self.unsupported();
        };
        self.block
            .vector_extract(self.source, lower, upper, Type::V128, offset)
            .map_err(Into::into)
    }
}
