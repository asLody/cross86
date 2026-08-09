use aarch64_ir::Type;
use iced_x86::Register;

use crate::{LiftError, lift::context::LiftCtx};

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn cbw(&mut self) -> Result<(), LiftError> {
        self.extend_acc(Register::AL, Register::AX)
    }

    pub(in crate::lift::instruction) fn cwde(&mut self) -> Result<(), LiftError> {
        self.extend_acc(Register::AX, Register::EAX)
    }

    pub(in crate::lift::instruction) fn cdqe(&mut self) -> Result<(), LiftError> {
        self.extend_acc(Register::EAX, Register::RAX)
    }

    pub(in crate::lift::instruction) fn cwd(&mut self) -> Result<(), LiftError> {
        self.extend_high(Register::AX, Register::DX)
    }

    pub(in crate::lift::instruction) fn cdq(&mut self) -> Result<(), LiftError> {
        self.extend_high(Register::EAX, Register::EDX)
    }

    pub(in crate::lift::instruction) fn cqo(&mut self) -> Result<(), LiftError> {
        self.extend_high(Register::RAX, Register::RDX)
    }

    fn extend_acc(&mut self, src: Register, dst: Register) -> Result<(), LiftError> {
        let src = self.gpr(src)?;
        let dst = self.gpr(dst)?;
        let input = self.state.read_gpr(self.block, self.source, src)?;
        let value = self.block.sign_extend(self.source, input, dst.ty())?;
        self.state.write_gpr(self.block, self.source, dst, value)
    }

    fn extend_high(&mut self, src: Register, dst: Register) -> Result<(), LiftError> {
        let src = self.gpr(src)?;
        let dst = self.gpr(dst)?;
        let input = self.state.read_gpr(self.block, self.source, src)?;
        let bits = src
            .ty()
            .bit_width()
            .unwrap_or_else(|| unreachable!("GPR views have integer widths"));
        let count = self
            .block
            .immediate(self.source, Type::I8, u64::from(bits - 1))?;
        let value = self
            .block
            .shift_right_signed(self.source, input, count, dst.ty())?;
        self.state.write_gpr(self.block, self.source, dst, value)
    }
}
