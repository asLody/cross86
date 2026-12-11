mod binary;
mod bitfield;
mod crypto;
mod extend;
mod float;
mod gather;
mod horizontal;
mod logic;
mod multiply;
mod narrow;
mod permutation;
mod reduction;
mod shift;
mod string;
mod transfer;
mod unary;

use aarch64_ir::{AccessSize, Type, ValueId};
use iced_x86::{EncodingKind, OpKind};

use crate::{LiftError, vector::VectorView};

use super::super::context::LiftCtx;

struct BinaryOperands {
    dst: VectorView,
    lhs: VectorHalves,
    rhs: VectorHalves,
}

struct UnaryOperands {
    dst: VectorView,
    input: VectorHalves,
}

#[derive(Copy, Clone)]
struct VectorHalves {
    low: ValueId,
    high: Option<ValueId>,
}

#[derive(Copy, Clone)]
pub(super) enum FmaOrder {
    Order132,
    Order213,
    Order231,
}

impl FmaOrder {
    fn arrange<T: Copy>(self, destination: T, source1: T, source2: T) -> (T, T, T) {
        match self {
            Self::Order132 => (destination, source2, source1),
            Self::Order213 => (source1, destination, source2),
            Self::Order231 => (source1, source2, destination),
        }
    }
}

impl LiftCtx<'_, '_> {
    fn vector_unary_operands(&mut self, trailing: u32) -> Result<UnaryOperands, LiftError> {
        match self.inst.encoding() {
            EncodingKind::Legacy | EncodingKind::VEX => {}
            _ => return self.unsupported(),
        }
        self.require_operands(2 + trailing)?;
        let dst = self.vector_view(0)?;
        let input = self.read_vector_halves(1, dst.is_ymm())?;
        Ok(UnaryOperands { dst, input })
    }

    fn vector_binary_operands(&mut self) -> Result<BinaryOperands, LiftError> {
        self.binary_operands(0)
    }

    fn vector_binary_immediate(&mut self) -> Result<BinaryOperands, LiftError> {
        self.binary_operands(1)
    }

    fn binary_operands(&mut self, trailing: u32) -> Result<BinaryOperands, LiftError> {
        let dst = self.vector_view(0)?;
        let (lhs, rhs) = match self.inst.encoding() {
            EncodingKind::Legacy => {
                self.require_operands(2 + trailing)?;
                (
                    VectorHalves {
                        low: self.state.read_vector(self.block, dst)?,
                        high: None,
                    },
                    self.read_vector_halves(1, false)?,
                )
            }
            EncodingKind::VEX => {
                self.require_operands(3 + trailing)?;
                (
                    self.read_vector_halves(1, dst.is_ymm())?,
                    self.read_vector_halves(2, dst.is_ymm())?,
                )
            }
            _ => return self.unsupported(),
        };
        Ok(BinaryOperands { dst, lhs, rhs })
    }

    fn read_vector_halves(&mut self, operand: u32, wide: bool) -> Result<VectorHalves, LiftError> {
        if !wide {
            return Ok(VectorHalves {
                low: self.read_operand(operand, Type::V128)?,
                high: None,
            });
        }
        match self.inst.op_kind(operand) {
            OpKind::Register => {
                let view = self.vector_view(operand)?;
                if !view.is_ymm() {
                    return self.unsupported_operand(operand);
                }
                Ok(VectorHalves {
                    low: self.state.read_vector(self.block, view)?,
                    high: Some(self.state.read_ymm_high(self.block, view)?),
                })
            }
            OpKind::Memory => {
                let address = self.effective_address(operand)?;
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
                Ok(VectorHalves {
                    low,
                    high: Some(high),
                })
            }
            _ => self.unsupported_operand(operand),
        }
    }

    fn map_vector_binary(
        &mut self,
        operands: BinaryOperands,
        mut operation: impl FnMut(&mut Self, ValueId, ValueId) -> Result<ValueId, LiftError>,
    ) -> Result<(), LiftError> {
        let low = operation(self, operands.lhs.low, operands.rhs.low)?;
        let high = match (operands.lhs.high, operands.rhs.high) {
            (Some(lhs), Some(rhs)) => Some(operation(self, lhs, rhs)?),
            (None, None) => None,
            _ => return self.unsupported(),
        };
        self.write_vector_halves(operands.dst, VectorHalves { low, high })
    }

    fn map_vector_unary(
        &mut self,
        operands: UnaryOperands,
        mut operation: impl FnMut(&mut Self, ValueId) -> Result<ValueId, LiftError>,
    ) -> Result<(), LiftError> {
        let low = operation(self, operands.input.low)?;
        let high = operands
            .input
            .high
            .map(|input| operation(self, input))
            .transpose()?;
        self.write_vector_halves(operands.dst, VectorHalves { low, high })
    }

    fn write_vector_halves(
        &mut self,
        destination: VectorView,
        values: VectorHalves,
    ) -> Result<(), LiftError> {
        match (destination.is_ymm(), values.high) {
            (true, Some(high)) => {
                self.state
                    .write_vector(self.block, destination, values.low)?;
                self.state.write_ymm_high(self.block, destination, high)
            }
            (false, None) => self.write_vector(destination, values.low),
            _ => self.unsupported(),
        }
    }
}
