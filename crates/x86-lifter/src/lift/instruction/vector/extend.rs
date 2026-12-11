use aarch64_ir::{Type, VectorExtendOp, VectorExtractOffset};

use crate::{LiftError, lift::context::LiftCtx};

use super::VectorHalves;

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn vector_extend(
        &mut self,
        operation: VectorExtendOp,
    ) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let dst = self.vector_view(0)?;
        let input = self.read_operand(1, Type::V128)?;
        let low = self
            .block
            .vector_extend(self.source, input, Type::V128, operation)?;
        if !dst.is_ymm() {
            return self.write_vector(dst, low);
        }

        let stages = operation.target().log2_bytes() - operation.source().log2_bytes();
        let high = if stages == 1 {
            self.block
                .vector_extend(self.source, input, Type::V128, operation.upper_half())?
        } else {
            let offset = VectorExtractOffset::new(16 >> stages)
                .unwrap_or_else(|| unreachable!("vector extension source offset is bounded"));
            let zero = self.block.vector_zero(self.source, Type::V128)?;
            let input = self
                .block
                .vector_extract(self.source, input, zero, Type::V128, offset)?;
            self.block
                .vector_extend(self.source, input, Type::V128, operation)?
        };
        self.write_vector_halves(
            dst,
            VectorHalves {
                low,
                high: Some(high),
            },
        )
    }
}
