use aarch64_ir::{AccessSize, ElementSize, GuestSource, Type, ValueId, VectorGatherOp, VectorLane};
use iced_x86::{EncodingKind, OpKind};

use crate::{LiftError, vector::VectorView};

use super::{super::super::context::LiftCtx, VectorHalves};

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn vector_gather(
        &mut self,
        operation: VectorGatherOp,
    ) -> Result<(), LiftError> {
        let data_element = operation.data();
        let index_element = operation.index();
        self.require_operands(3)?;
        if self.inst.encoding() != EncodingKind::VEX
            || self.inst.op_kind(0) != OpKind::Register
            || self.inst.op_kind(1) != OpKind::Memory
            || self.inst.op_kind(2) != OpKind::Register
        {
            return self.unsupported();
        }

        let destination = self.vector_view(0)?;
        let mask = self.vector_view(2)?;
        let index = VectorView::from_register(self.mode, self.inst.memory_index()).ok_or(
            LiftError::UnsupportedOperand {
                ip: self.inst.ip(),
                operand: 1,
            },
        )?;
        if destination.is_ymm() != mask.is_ymm()
            || destination.index() == mask.index()
            || destination.index() == index.index()
            || mask.index() == index.index()
        {
            return self.unsupported();
        }

        let mut values = self.read_gather_halves(destination)?;
        let mut masks = self.read_gather_halves(mask)?;
        let indices = self.read_gather_halves(index)?;
        let data_bytes = 1_usize << data_element.log2_bytes();
        let index_bytes = 1_usize << index_element.log2_bytes();
        let destination_bytes = if destination.is_ymm() { 32 } else { 16 };
        let index_vector_bytes = if index.is_ymm() { 32 } else { 16 };
        let active_lanes = (destination_bytes / data_bytes).min(index_vector_bytes / index_bytes);

        for lane in 0..active_lanes {
            if lane != 0 {
                self.next_gather_statepoint()?;
            }
            let index_half = lane * index_bytes / 16;
            let index_lane = (lane * index_bytes % 16) / index_bytes;
            let index_vector = halves_get(indices, index_half).ok_or_else(|| {
                LiftError::UnsupportedInstruction {
                    ip: self.inst.ip(),
                    code: self.inst.code(),
                }
            })?;
            let index_lane = VectorLane::new(index_element, index_lane as u8)
                .unwrap_or_else(|| unreachable!("gather index lane fits one vector half"));
            let index_value = self.block.vector_extract_element(
                self.source,
                index_vector,
                element_type(index_element),
                index_lane,
            )?;
            let address = self.gather_address(
                1,
                index_value,
                element_type(index_element),
                access_size(data_element),
            )?;

            let data_half = lane * data_bytes / 16;
            let data_lane = (lane * data_bytes % 16) / data_bytes;
            let input = halves_get(values, data_half)
                .unwrap_or_else(|| unreachable!("active gather lane has a destination half"));
            let mask_input = halves_get(masks, data_half)
                .unwrap_or_else(|| unreachable!("active gather lane has a mask half"));
            let data_lane = VectorLane::new(data_element, data_lane as u8)
                .unwrap_or_else(|| unreachable!("gather data lane fits one vector half"));
            let access = aarch64_ir::VectorElementMemory::new(address.operand, data_lane);
            let [value, mask_value] = self
                .block
                .vector_gather_lane(
                    self.source,
                    input,
                    mask_input,
                    address.base,
                    address.index,
                    access,
                )?
                .into_array();
            halves_set(&mut values, data_half, value);
            self.write_gather_half(destination, data_half, value)?;
            if self.precise_faults {
                halves_set(&mut masks, data_half, mask_value);
                self.write_gather_half(mask, data_half, mask_value)?;
            }
            if lane == 0 && !destination.is_ymm() && !index.is_ymm() {
                self.state
                    .zero_ymm_high(self.block, self.source, destination)?;
                if self.precise_faults {
                    self.state.zero_ymm_high(self.block, self.source, mask)?;
                }
            }
        }

        let total_lanes = destination_bytes / data_bytes;
        for lane in active_lanes..total_lanes {
            let half = lane * data_bytes / 16;
            let lane_index = (lane * data_bytes % 16) / data_bytes;
            let vector_lane = VectorLane::new(data_element, lane_index as u8)
                .unwrap_or_else(|| unreachable!("inactive gather lane fits one vector half"));
            let zero = self
                .block
                .immediate(self.source, element_type(data_element), 0)?;
            let value = self.block.vector_insert_element(
                self.source,
                halves_get(values, half)
                    .unwrap_or_else(|| unreachable!("inactive gather lane has a destination half")),
                zero,
                Type::V128,
                vector_lane,
            )?;
            halves_set(&mut values, half, value);
            self.write_gather_half(destination, half, value)?;
            if self.precise_faults {
                let mask_value = self.block.vector_insert_element(
                    self.source,
                    halves_get(masks, half)
                        .unwrap_or_else(|| unreachable!("inactive gather lane has a mask half")),
                    zero,
                    Type::V128,
                    vector_lane,
                )?;
                halves_set(&mut masks, half, mask_value);
                self.write_gather_half(mask, half, mask_value)?;
            }
        }
        if !self.precise_faults {
            let zero = self.zero_vector()?;
            self.write_vector(mask, zero)?;
        }
        if !destination.is_ymm() && index.is_ymm() {
            self.state
                .zero_ymm_high(self.block, self.source, destination)?;
            if self.precise_faults {
                self.state.zero_ymm_high(self.block, self.source, mask)?;
            }
        }
        Ok(())
    }

    fn read_gather_halves(&mut self, view: VectorView) -> Result<VectorHalves, LiftError> {
        let low = self.state.read_vector(self.block, view)?;
        let high = view
            .is_ymm()
            .then(|| self.state.read_ymm_high(self.block, view))
            .transpose()?;
        Ok(VectorHalves { low, high })
    }

    fn write_gather_half(
        &mut self,
        view: VectorView,
        half: usize,
        value: ValueId,
    ) -> Result<(), LiftError> {
        match half {
            0 => self.state.write_vector(self.block, view, value),
            1 if view.is_ymm() => self.state.write_ymm_high(self.block, view, value),
            _ => self.unsupported(),
        }
    }

    fn next_gather_statepoint(&mut self) -> Result<(), LiftError> {
        let source = self.block.add_source(GuestSource::new(self.inst.ip()))?;
        self.state.begin_instruction(source);
        self.state.set_statepoint(self.block, source)?;
        self.source = source;
        Ok(())
    }
}

fn halves_get(values: VectorHalves, half: usize) -> Option<ValueId> {
    match half {
        0 => Some(values.low),
        1 => values.high,
        _ => None,
    }
}

fn halves_set(values: &mut VectorHalves, half: usize, value: ValueId) {
    match half {
        0 => values.low = value,
        1 => values.high = Some(value),
        _ => unreachable!("a gather has at most two vector halves"),
    }
}

fn element_type(element: ElementSize) -> Type {
    match element {
        ElementSize::I32 => Type::I32,
        ElementSize::I64 => Type::I64,
        ElementSize::I8 | ElementSize::I16 => unreachable!("gather elements are 32 or 64 bits"),
    }
}

fn access_size(element: ElementSize) -> AccessSize {
    match element {
        ElementSize::I32 => AccessSize::Dword,
        ElementSize::I64 => AccessSize::Qword,
        ElementSize::I8 | ElementSize::I16 => unreachable!("gather elements are 32 or 64 bits"),
    }
}
