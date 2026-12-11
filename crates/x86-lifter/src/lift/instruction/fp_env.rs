use aarch64_ir::Type;

use crate::LiftError;

use super::super::context::LiftCtx;

impl LiftCtx<'_, '_> {
    pub(super) fn load_mxcsr(&mut self) -> Result<(), LiftError> {
        self.require_operands(1)?;
        let mxcsr = self.read_operand(0, Type::I32)?;
        self.block.set_fp_mode(self.source, mxcsr)?;
        self.state.set_mxcsr(self.block, mxcsr)?;
        Ok(())
    }

    pub(super) fn store_mxcsr(&mut self) -> Result<(), LiftError> {
        self.require_operands(1)?;
        let destination = self.destination(0)?;
        if !destination.is_memory() || destination.ty() != Type::I32 {
            return self.unsupported_operand(0);
        }
        let mxcsr = self.state.mxcsr(self.block)?;
        let value = self.block.merge_fp_status(self.source, mxcsr)?;
        destination.write(self, value)
    }
}
