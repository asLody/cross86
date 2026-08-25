use aarch64_ir::{
    AccessSize, ElementSize, FpSize, Type, ValueId, VectorBlendMask, VectorConstantKind,
    VectorLane, VectorShiftKind, VectorShiftOp, VectorShuffle2Mask, VectorShuffleMask,
};
use iced_x86::{EncodingKind, OpKind, Register};

use crate::{
    LiftError, VectorDuplicateSem, VectorHalfSem, VectorShuffleSem, lift::context::LiftCtx,
    lift::operand::Destination, vector::VectorView,
};

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn vector_duplicate(
        &mut self,
        kind: VectorDuplicateSem,
    ) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination = self.vector_view(0)?;
        if kind == VectorDuplicateSem::EvenQwords
            && !destination.is_ymm()
            && self.inst.op_kind(1) == OpKind::Memory
        {
            let input = self.read_operand(1, Type::I64)?;
            let value =
                self.block
                    .vector_broadcast(self.source, input, Type::V128, ElementSize::I64)?;
            return self.write_vector(destination, value);
        }

        let (element, lanes): (ElementSize, &[u8]) = match kind {
            VectorDuplicateSem::EvenDwords => (ElementSize::I32, &[0, 0, 2, 2]),
            VectorDuplicateSem::OddDwords => (ElementSize::I32, &[1, 1, 3, 3]),
            VectorDuplicateSem::EvenQwords => (ElementSize::I64, &[0, 0]),
        };
        let mask = VectorShuffleMask::new(element, lanes)
            .unwrap_or_else(|| unreachable!("duplicate lanes form a valid shuffle"));
        let input = self.read_vector_halves(1, destination.is_ymm())?;
        let low = self
            .block
            .vector_shuffle(self.source, input.low, Type::V128, mask)?;
        let high = input
            .high
            .map(|input| {
                self.block
                    .vector_shuffle(self.source, input, Type::V128, mask)
            })
            .transpose()?;
        self.write_vector_halves(destination, super::VectorHalves { low, high })
    }

    pub(in crate::lift::instruction) fn scalar_fp_move(
        &mut self,
        size: FpSize,
    ) -> Result<(), LiftError> {
        let element = match size {
            FpSize::F32 => ElementSize::I32,
            FpSize::F64 => ElementSize::I64,
        };
        let lane = VectorLane::new(element, 0).unwrap_or_else(|| unreachable!("low lane must fit"));

        if self.inst.op_kind(0) == OpKind::Memory {
            self.require_operands(2)?;
            let destination = self.destination(0)?;
            let source = self.vector_view(1)?;
            let vector = self.state.read_vector(self.block, source)?;
            let value = self.block.vector_extract_element(
                self.source,
                vector,
                element_type(element),
                lane,
            )?;
            return destination.write(self, value);
        }

        let destination = self.vector_view(0)?;
        let (base, source_operand) = match self.inst.encoding() {
            EncodingKind::Legacy => {
                self.require_operands(2)?;
                if self.inst.op_kind(1) == OpKind::Memory {
                    let scalar = self.read_operand(1, element_type(element))?;
                    let value = self.block.scalar_to_vector(
                        self.source,
                        scalar,
                        Type::V128,
                        element,
                    )?;
                    return self.write_vector(destination, value);
                }
                (self.state.read_vector(self.block, destination)?, 1)
            }
            EncodingKind::VEX => match self.inst.op_count() {
                2 if self.inst.op_kind(1) == OpKind::Memory => {
                    let scalar = self.read_operand(1, element_type(element))?;
                    let value = self.block.scalar_to_vector(
                        self.source,
                        scalar,
                        Type::V128,
                        element,
                    )?;
                    return self.write_vector(destination, value);
                }
                3 => (self.read_operand(1, Type::V128)?, 2),
                _ => return self.unsupported(),
            },
            _ => return self.unsupported(),
        };
        let source = self.read_operand(source_operand, Type::V128)?;
        let scalar =
            self.block
                .vector_extract_element(self.source, source, element_type(element), lane)?;
        let value =
            self.block
                .vector_insert_element(self.source, base, scalar, Type::V128, lane)?;
        self.write_vector(destination, value)
    }

    pub(in crate::lift::instruction) fn vector_broadcast128(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination = self.vector_view(0)?;
        if !destination.is_ymm() || self.inst.op_kind(1) != OpKind::Memory {
            return self.unsupported();
        }
        let value = self.read_operand(1, Type::V128)?;
        self.state.write_vector(self.block, destination, value)?;
        self.state.write_ymm_high(self.block, destination, value)
    }

    pub(in crate::lift::instruction) fn vector_move256(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination = self.inst.op_kind(0);
        let source = self.inst.op_kind(1);
        match (destination, source) {
            (OpKind::Register, OpKind::Register) => {
                let dst = self.vector_view(0)?;
                let src = self.vector_view(1)?;
                if !dst.is_ymm() || !src.is_ymm() {
                    return self.unsupported();
                }
                let low = self.state.read_vector(self.block, src)?;
                let high = self.state.read_ymm_high(self.block, src)?;
                self.state.write_vector(self.block, dst, low)?;
                self.state.write_ymm_high(self.block, dst, high)
            }
            (OpKind::Register, OpKind::Memory) => {
                let dst = self.vector_view(0)?;
                if !dst.is_ymm() {
                    return self.unsupported();
                }
                let address = self.effective_address(1)?;
                let address = self.temporal_address_mode(address, AccessSize::Vec256)?;
                let [low, high] = self
                    .block
                    .load_mem_pair(
                        self.source,
                        address.base,
                        address.index,
                        [Type::V128; 2],
                        address.operand,
                    )?
                    .into_array();
                self.state.write_vector(self.block, dst, low)?;
                self.state.write_ymm_high(self.block, dst, high)
            }
            (OpKind::Memory, OpKind::Register) => {
                let src = self.vector_view(1)?;
                if !src.is_ymm() {
                    return self.unsupported();
                }
                let address = self.effective_address(0)?;
                let address = self.temporal_address_mode(address, AccessSize::Vec256)?;
                let low = self.state.read_vector(self.block, src)?;
                let high = self.state.read_ymm_high(self.block, src)?;
                self.block
                    .store_mem_pair(
                        self.source,
                        low,
                        high,
                        address.base,
                        address.index,
                        address.operand,
                    )
                    .map_err(Into::into)
            }
            _ => self.unsupported(),
        }
    }

    pub(in crate::lift::instruction) fn vector_masked_move(
        &mut self,
        element: ElementSize,
    ) -> Result<(), LiftError> {
        self.require_operands(3)?;
        let access = match element {
            ElementSize::I8 => AccessSize::Byte,
            ElementSize::I16 => AccessSize::Word,
            ElementSize::I32 => AccessSize::Dword,
            ElementSize::I64 => AccessSize::Qword,
        };

        match (self.inst.op_kind(0), self.inst.op_kind(2)) {
            (OpKind::Register, OpKind::Memory) => {
                let destination = self.vector_view(0)?;
                let mask = self.read_vector_halves(1, destination.is_ymm())?;
                let address = self.effective_address(2)?;
                let low_address = self.temporal_address_mode(address, access)?;
                let low = self.block.load_vector_masked(
                    self.source,
                    mask.low,
                    low_address.base,
                    low_address.index,
                    low_address.operand,
                )?;
                let high = mask
                    .high
                    .map(|mask| {
                        let address = self.offset_address(address, 16)?;
                        let address = self.temporal_address_mode(address, access)?;
                        self.block
                            .load_vector_masked(
                                self.source,
                                mask,
                                address.base,
                                address.index,
                                address.operand,
                            )
                            .map_err(LiftError::from)
                    })
                    .transpose()?;
                self.write_vector_halves(destination, super::VectorHalves { low, high })
            }
            (OpKind::Memory | OpKind::MemorySegRDI, OpKind::Register) => {
                let implicit = self.inst.op_kind(0) == OpKind::MemorySegRDI;
                let (data_operand, mask_operand) = if implicit { (1, 2) } else { (2, 1) };
                let data_view = self.vector_view(data_operand)?;
                let mask = self.read_vector_halves(mask_operand, data_view.is_ymm())?;
                let data = self.read_vector_halves(data_operand, data_view.is_ymm())?;
                let address = self.effective_address(0)?;
                let low_address = self.temporal_address_mode(address, access)?;
                self.block.store_vector_masked(
                    self.source,
                    mask.low,
                    data.low,
                    low_address.base,
                    low_address.index,
                    low_address.operand,
                )?;
                match (mask.high, data.high) {
                    (Some(mask), Some(data)) => {
                        let address = self.offset_address(address, 16)?;
                        let address = self.temporal_address_mode(address, access)?;
                        self.block.store_vector_masked(
                            self.source,
                            mask,
                            data,
                            address.base,
                            address.index,
                            address.operand,
                        )?;
                    }
                    (None, None) => {}
                    _ => return self.unsupported(),
                }
                Ok(())
            }
            _ => self.unsupported(),
        }
    }

    pub(in crate::lift::instruction) fn vector_store_non_temporal(
        &mut self,
    ) -> Result<(), LiftError> {
        self.require_operands(2)?;
        if self.inst.op_kind(0) != OpKind::Memory || self.inst.op_kind(1) != OpKind::Register {
            return self.unsupported();
        }
        let source = self.vector_view(1)?;
        let address = self.effective_address(0)?;
        if source.is_ymm() {
            let address = self.non_temporal_address_mode(address, AccessSize::Vec256)?;
            let low = self.state.read_vector(self.block, source)?;
            let high = self.state.read_ymm_high(self.block, source)?;
            self.block
                .store_mem_pair(
                    self.source,
                    low,
                    high,
                    address.base,
                    address.index,
                    address.operand,
                )
                .map_err(Into::into)
        } else {
            let address = self.non_temporal_address_mode(address, AccessSize::Vec128)?;
            let value = self.state.read_vector(self.block, source)?;
            self.block
                .store_mem(
                    self.source,
                    value,
                    address.base,
                    address.index,
                    address.operand,
                )
                .map_err(Into::into)
        }
    }

    pub(in crate::lift::instruction) fn vector_load_non_temporal(
        &mut self,
    ) -> Result<(), LiftError> {
        self.require_operands(2)?;
        if self.inst.op_kind(0) != OpKind::Register || self.inst.op_kind(1) != OpKind::Memory {
            return self.unsupported();
        }
        let destination = self.vector_view(0)?;
        let address = self.effective_address(1)?;
        if destination.is_ymm() {
            let address = self.non_temporal_address_mode(address, AccessSize::Vec256)?;
            let [low, high] = self
                .block
                .load_mem_pair(
                    self.source,
                    address.base,
                    address.index,
                    [Type::V128; 2],
                    address.operand,
                )?
                .into_array();
            self.state.write_vector(self.block, destination, low)?;
            self.state.write_ymm_high(self.block, destination, high)
        } else {
            let address = self.non_temporal_address_mode(address, AccessSize::Vec128)?;
            let value = self.block.load_mem(
                self.source,
                address.base,
                address.index,
                Type::V128,
                address.operand,
            )?;
            self.write_vector(destination, value)
        }
    }

    pub(in crate::lift::instruction) fn vector_broadcast(
        &mut self,
        element: ElementSize,
    ) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination = self.vector_view(0)?;
        let ty = element_type(element);
        let input = if self.inst.op_kind(1) == OpKind::Memory {
            self.read_operand(1, ty)?
        } else {
            let source = self.vector_view(1)?;
            let vector = self.state.read_vector(self.block, source)?;
            let lane = VectorLane::new(element, 0).unwrap_or_else(|| unreachable!());
            self.block
                .vector_extract_element(self.source, vector, ty, lane)?
        };
        let value = self
            .block
            .vector_broadcast(self.source, input, Type::V128, element)?;
        self.state.write_vector(self.block, destination, value)?;
        if destination.is_ymm() {
            self.state.write_ymm_high(self.block, destination, value)
        } else {
            self.state
                .zero_ymm_high(self.block, self.source, destination)
        }
    }

    pub(in crate::lift::instruction) fn vector_zero_upper(&mut self) -> Result<(), LiftError> {
        self.require_operands(0)?;
        let count = match self.mode {
            aarch64_ir::GuestMode::X86 => 8,
            aarch64_ir::GuestMode::X86_64 => 16,
        };
        self.state.clear_ymm_highs(self.block, self.source, count)
    }

    pub(in crate::lift::instruction) fn vector_zero_all(&mut self) -> Result<(), LiftError> {
        self.require_operands(0)?;
        let count = match self.mode {
            aarch64_ir::GuestMode::X86 => 8,
            aarch64_ir::GuestMode::X86_64 => 16,
        };
        self.state.clear_vectors(self.block, self.source, count)
    }

    pub(in crate::lift::instruction) fn vector_shuffle(
        &mut self,
        operation: VectorShuffleSem,
    ) -> Result<(), LiftError> {
        self.require_operands(3)?;
        let destination = self.vector_view(0)?;
        let (element, offset, lane_count) = match operation {
            VectorShuffleSem::Dword => (ElementSize::I32, 0, 4),
            VectorShuffleSem::LowWord => (ElementSize::I16, 0, 8),
            VectorShuffleSem::HighWord => (ElementSize::I16, 4, 8),
        };
        let mut lanes = [0, 1, 2, 3, 4, 5, 6, 7];
        let control = self.inst.immediate8();
        for lane in 0..4 {
            lanes[offset + lane] = offset as u8 + ((control >> (lane * 2)) & 3);
        }
        let mask = VectorShuffleMask::new(element, &lanes[..lane_count])
            .unwrap_or_else(|| unreachable!("x86 lane shuffles produce a valid mask"));
        let inputs = self.read_vector_halves(1, destination.is_ymm())?;
        let low = self
            .block
            .vector_shuffle(self.source, inputs.low, Type::V128, mask)?;
        let high = inputs
            .high
            .map(|input| {
                self.block
                    .vector_shuffle(self.source, input, Type::V128, mask)
            })
            .transpose()?;
        self.write_vector_halves(destination, super::VectorHalves { low, high })
    }

    pub(in crate::lift::instruction) fn vector_blend(
        &mut self,
        element: ElementSize,
    ) -> Result<(), LiftError> {
        let operands = self.vector_binary_immediate()?;
        let control = self.inst.immediate8();
        let low = self.blend_half(operands.lhs.low, operands.rhs.low, element, control)?;
        let high = match (operands.lhs.high, operands.rhs.high) {
            (Some(lhs), Some(rhs)) => {
                let control = match element {
                    ElementSize::I16 => control,
                    ElementSize::I32 => control >> 4,
                    ElementSize::I64 => control >> 2,
                    ElementSize::I8 => unreachable!(),
                };
                Some(self.blend_half(lhs, rhs, element, control)?)
            }
            (None, None) => None,
            _ => return self.unsupported(),
        };
        self.write_vector_halves(operands.dst, super::VectorHalves { low, high })
    }

    fn blend_half(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        element: ElementSize,
        control: u8,
    ) -> Result<ValueId, LiftError> {
        let mask = VectorBlendMask::new(element, control.into());
        self.block
            .vector_blend(self.source, lhs, rhs, Type::V128, mask)
            .map_err(Into::into)
    }

    pub(in crate::lift::instruction) fn vector_variable_blend(
        &mut self,
        element: ElementSize,
    ) -> Result<(), LiftError> {
        let destination = self.vector_view(0)?;
        let (lhs, rhs, mask) = match self.inst.encoding() {
            EncodingKind::Legacy => {
                self.require_operands(2)?;
                let mask = VectorView::from_register(self.mode, Register::XMM0)
                    .unwrap_or_else(|| unreachable!("XMM0 exists in every guest mode"));
                (
                    super::VectorHalves {
                        low: self.state.read_vector(self.block, destination)?,
                        high: None,
                    },
                    self.read_vector_halves(1, false)?,
                    super::VectorHalves {
                        low: self.state.read_vector(self.block, mask)?,
                        high: None,
                    },
                )
            }
            EncodingKind::VEX => {
                self.require_operands(4)?;
                let wide = destination.is_ymm();
                (
                    self.read_vector_halves(1, wide)?,
                    self.read_vector_halves(2, wide)?,
                    self.read_vector_halves(3, wide)?,
                )
            }
            _ => return self.unsupported(),
        };
        // The selector is the sign bit of each mask lane: expand it to a
        // full-lane mask, then take rhs (src2) where set and lhs (src1) where clear.
        let shift = (8_u8 << element.log2_bytes()) - 1;
        let operation = VectorShiftOp::new(VectorShiftKind::RightSigned, element);
        let count = self
            .block
            .immediate(self.source, Type::I8, u64::from(shift))?;
        let select = |ctx: &mut Self,
                      mask: ValueId,
                      rhs: ValueId,
                      lhs: ValueId|
         -> Result<ValueId, LiftError> {
            let expanded =
                ctx.block
                    .vector_shift(ctx.source, mask, count, Type::V128, operation)?;
            ctx.block
                .vector_select(ctx.source, expanded, rhs, lhs)
                .map_err(Into::into)
        };
        let low = select(self, mask.low, rhs.low, lhs.low)?;
        let high = match (lhs.high, rhs.high, mask.high) {
            (Some(lhs), Some(rhs), Some(mask)) => Some(select(self, mask, rhs, lhs)?),
            (None, None, None) => None,
            _ => return self.unsupported(),
        };
        self.write_vector_halves(destination, super::VectorHalves { low, high })
    }

    pub(in crate::lift::instruction) fn vector_byte_mask(&mut self) -> Result<(), LiftError> {
        self.vector_sign_mask(ElementSize::I8)
    }

    pub(in crate::lift::instruction) fn vector_sign_mask(
        &mut self,
        element: ElementSize,
    ) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination = self.register_view(0)?;
        let source = self.vector_view(1)?;
        let vector = self.state.read_vector(self.block, source)?;
        let mut mask = self.pack_sign_bits(vector, element)?;
        if source.is_ymm() {
            let vector = self.state.read_ymm_high(self.block, source)?;
            let high = self.pack_sign_bits(vector, element)?;
            let lane_count = 16_u8 >> element.log2_bytes();
            let shift = self
                .block
                .immediate(self.source, Type::I8, u64::from(lane_count))?;
            let high = self.block.shift_left(self.source, high, shift, Type::I32)?;
            mask = self.block.or(self.source, mask, high, Type::I32)?;
        }
        let mask = self.resize(mask, Type::I32, destination.ty())?;
        self.state
            .write_gpr(self.block, self.source, destination, mask)
    }

    fn pack_sign_bits(
        &mut self,
        vector: ValueId,
        element: ElementSize,
    ) -> Result<ValueId, LiftError> {
        if element != ElementSize::I8 {
            return self
                .block
                .vector_sign_mask(self.source, vector, element)
                .map_err(Into::into);
        }
        let weights = self.state.vector_constant(
            self.block,
            self.source,
            VectorConstantKind::ByteBitWeights,
        )?;
        self.block
            .vector_byte_mask(self.source, vector, weights)
            .map_err(Into::into)
    }

    pub(in crate::lift::instruction) fn vector_half_move(
        &mut self,
        half: VectorHalfSem,
    ) -> Result<(), LiftError> {
        match half {
            VectorHalfSem::LowToHigh | VectorHalfSem::HighToLow => {
                return self.vector_register_half_move(half);
            }
            VectorHalfSem::Low | VectorHalfSem::High => {}
        }
        let lane = match half {
            VectorHalfSem::Low => 0,
            VectorHalfSem::High => 1,
            VectorHalfSem::LowToHigh | VectorHalfSem::HighToLow => unreachable!(),
        };
        if self.inst.op_kind(0) == OpKind::Memory {
            self.require_operands(2)?;
            let destination = self.destination(0)?;
            let src = self.vector_view(1)?;
            let vector = self.state.read_vector(self.block, src)?;
            let lane = VectorLane::new(ElementSize::I64, lane)
                .unwrap_or_else(|| unreachable!("64-bit lane must fit"));
            let value = self
                .block
                .vector_extract_element(self.source, vector, Type::I64, lane)?;
            return destination.write(self, value);
        }

        let dst = self.vector_view(0)?;
        let (base, input_operand) = match self.inst.encoding() {
            EncodingKind::Legacy => {
                self.require_operands(2)?;
                (self.state.read_vector(self.block, dst)?, 1)
            }
            EncodingKind::VEX => {
                self.require_operands(3)?;
                (self.read_operand(1, Type::V128)?, 2)
            }
            _ => return self.unsupported(),
        };
        if self.inst.op_kind(input_operand) != OpKind::Memory {
            return self.unsupported_operand(input_operand);
        }
        let lane = VectorLane::new(ElementSize::I64, lane)
            .unwrap_or_else(|| unreachable!("64-bit lane must fit"));
        let value = if let Some(value) = self.read_vector_element(input_operand, base, lane)? {
            value
        } else {
            let input = self.read_operand(input_operand, Type::I64)?;
            self.block
                .vector_insert_element(self.source, base, input, Type::V128, lane)?
        };
        self.write_vector(dst, value)
    }

    fn vector_register_half_move(&mut self, half: VectorHalfSem) -> Result<(), LiftError> {
        let dst = self.vector_view(0)?;
        let (base, input_operand) = match self.inst.encoding() {
            EncodingKind::Legacy => {
                self.require_operands(2)?;
                (self.state.read_vector(self.block, dst)?, 1)
            }
            EncodingKind::VEX => {
                self.require_operands(3)?;
                (self.read_operand(1, Type::V128)?, 2)
            }
            _ => return self.unsupported(),
        };
        let input = self.read_operand(input_operand, Type::V128)?;
        let lanes = match half {
            VectorHalfSem::LowToHigh => [0, 2],
            VectorHalfSem::HighToLow => [3, 1],
            VectorHalfSem::Low | VectorHalfSem::High => unreachable!(),
        };
        let mask = VectorShuffle2Mask::new(ElementSize::I64, &lanes)
            .unwrap_or_else(|| unreachable!("two 64-bit lane selectors must fit"));
        let value = self.block.vector_shuffle2(self.source, base, input, mask)?;
        self.write_vector(dst, value)
    }

    pub(in crate::lift::instruction) fn vector_scalar_move(
        &mut self,
        element: ElementSize,
    ) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination = self.destination(0)?;
        let value = match destination {
            Destination::Vector(_) => self.scalar_move_to_vector(element)?,
            Destination::Gpr(_) => {
                self.scalar_move_from_vector(element, destination)?;
                return Ok(());
            }
            Destination::Memory(_) => {
                let src = self.vector_view(1)?;
                let value = self.state.read_vector(self.block, src)?;
                destination.write(self, value)?;
                return Ok(());
            }
        };
        destination.write(self, value)
    }

    pub(in crate::lift::instruction) fn vector_insert_element(
        &mut self,
        element: ElementSize,
    ) -> Result<(), LiftError> {
        let dst = self.vector_view(0)?;
        let (base, input_operand) = match self.inst.encoding() {
            EncodingKind::Legacy => {
                self.require_operands(3)?;
                (self.state.read_vector(self.block, dst)?, 1)
            }
            EncodingKind::VEX => {
                self.require_operands(4)?;
                (self.read_operand(1, Type::V128)?, 2)
            }
            _ => return self.unsupported(),
        };
        let lane = selected_lane(element, self.inst.immediate8());
        let value = if let Some(value) = self.read_vector_element(input_operand, base, lane)? {
            value
        } else {
            let input_ty = self.operand_type(input_operand)?;
            let input = self.read_operand(input_operand, input_ty)?;
            self.block
                .vector_insert_element(self.source, base, input, Type::V128, lane)?
        };
        self.write_vector(dst, value)
    }

    pub(in crate::lift::instruction) fn insert_ps(&mut self) -> Result<(), LiftError> {
        let dst = self.vector_view(0)?;
        let (mut value, input_operand) = match self.inst.encoding() {
            EncodingKind::Legacy => {
                self.require_operands(3)?;
                (self.state.read_vector(self.block, dst)?, 1)
            }
            EncodingKind::VEX => {
                self.require_operands(4)?;
                (self.read_operand(1, Type::V128)?, 2)
            }
            _ => return self.unsupported(),
        };
        let control = self.inst.immediate8();
        let zero_mask = control & 0xf;
        if zero_mask == 0xf {
            value = self.zero_vector()?;
        } else {
            let destination_lane = (control >> 4) & 3;
            if zero_mask & (1 << destination_lane) == 0 {
                let lane = VectorLane::new(ElementSize::I32, destination_lane)
                    .unwrap_or_else(|| unreachable!("INSERTPS destination lane must fit"));
                value = if let Some(value) = self.read_vector_element(input_operand, value, lane)? {
                    value
                } else if self.inst.op_kind(input_operand) == OpKind::Register {
                    let source = self.read_operand(input_operand, Type::V128)?;
                    let mut lanes = [0, 1, 2, 3];
                    lanes[usize::from(destination_lane)] = 4 + (control >> 6);
                    let mask = VectorShuffle2Mask::new(ElementSize::I32, &lanes)
                        .unwrap_or_else(|| unreachable!("INSERTPS lane selectors must fit"));
                    self.block
                        .vector_shuffle2(self.source, value, source, mask)?
                } else {
                    let input_ty = self.operand_type(input_operand)?;
                    let source = self.read_operand(input_operand, input_ty)?;
                    let element = self.resize(source, input_ty, Type::I32)?;
                    self.block.vector_insert_element(
                        self.source,
                        value,
                        element,
                        Type::V128,
                        lane,
                    )?
                };
            }
            if zero_mask != 0 {
                let zero = self.zero_vector()?;
                value = self.block.vector_blend(
                    self.source,
                    value,
                    zero,
                    Type::V128,
                    VectorBlendMask::new(ElementSize::I32, zero_mask.into()),
                )?;
            }
        }
        self.write_vector(dst, value)
    }

    pub(in crate::lift::instruction) fn vector_extract_element(
        &mut self,
        element: ElementSize,
    ) -> Result<(), LiftError> {
        self.require_operands(3)?;
        let destination = self.destination(0)?;
        let src = self.vector_view(1)?;
        let input = self.state.read_vector(self.block, src)?;
        let lane = selected_lane(element, self.inst.immediate8());
        if destination.is_memory() && lane.index() == 0 {
            return destination.write(self, input);
        }
        let value =
            self.block
                .vector_extract_element(self.source, input, element_type(element), lane)?;
        let value = self.resize(value, element_type(element), destination.ty())?;
        destination.write(self, value)
    }

    fn scalar_move_to_vector(
        &mut self,
        element: ElementSize,
    ) -> Result<aarch64_ir::ValueId, LiftError> {
        if self.inst.op_kind(1) == OpKind::Memory {
            return self.read_operand(1, Type::V128);
        }
        if let Ok(src) = self.vector_view(1) {
            let input = self.state.read_vector(self.block, src)?;
            return self
                .block
                .vector_move_scalar(self.source, input, Type::V128, element)
                .map_err(Into::into);
        }
        let input_ty = self.operand_type(1)?;
        let input = self.read_operand(1, input_ty)?;
        let input = self.resize(input, input_ty, element_type(element))?;
        self.block
            .scalar_to_vector(self.source, input, Type::V128, element)
            .map_err(Into::into)
    }

    fn scalar_move_from_vector(
        &mut self,
        element: ElementSize,
        destination: Destination,
    ) -> Result<(), LiftError> {
        let src = self.vector_view(1)?;
        let input = self.state.read_vector(self.block, src)?;
        let lane = VectorLane::new(element, 0).unwrap_or_else(|| unreachable!());
        let value =
            self.block
                .vector_extract_element(self.source, input, element_type(element), lane)?;
        let value = self.resize(value, element_type(element), destination.ty())?;
        destination.write(self, value)
    }
}

const fn element_type(element: ElementSize) -> Type {
    match element {
        ElementSize::I8 => Type::I8,
        ElementSize::I16 => Type::I16,
        ElementSize::I32 => Type::I32,
        ElementSize::I64 => Type::I64,
    }
}

fn selected_lane(element: ElementSize, immediate: u8) -> VectorLane {
    let lanes = 16 >> element.log2_bytes();
    VectorLane::new(element, immediate & (lanes - 1))
        .unwrap_or_else(|| unreachable!("masked lane must fit"))
}
