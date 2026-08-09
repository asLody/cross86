use aarch64_ir::{ConditionCode, GuestMode, TrapKind, Type};

use crate::LiftError;

use super::super::context::LiftCtx;

impl LiftCtx<'_, '_> {
    pub(super) fn into(&mut self) -> Result<(), LiftError> {
        self.require_operands(0)?;
        if self.mode != GuestMode::X86 {
            return self.unsupported();
        }
        let overflow = self.flag_condition(ConditionCode::Overflow)?;
        self.block
            .trap_if(self.source, overflow, TrapKind::Overflow)
            .map_err(Into::into)
    }

    pub(super) fn cmov(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let dst = self.register_view(0)?;
        let taken = self.read_operand(1, dst.ty())?;
        let skipped = self.state.read_gpr(self.block, self.source, dst)?;
        let value = self.select_condition(taken, skipped, dst.ty())?;
        self.state.write_gpr(self.block, self.source, dst, value)
    }

    pub(super) fn setcc(&mut self) -> Result<(), LiftError> {
        self.require_operands(1)?;
        let dst = self.destination(0)?;
        if dst.ty() != Type::I8 {
            return self.unsupported_operand(0);
        }
        let condition = self.condition()?;
        let value = self.block.truncate(self.source, condition, Type::I8)?;
        dst.write(self, value)
    }
}
