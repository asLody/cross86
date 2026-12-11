use aarch64_asm::{BranchRelocKind, enc, jit, patch_relocation};
use aarch64_ir::{RmifControl, RotateDirection, ValueId};

use crate::compile::lower::LowerCtx;
use crate::compile::lower::integer::{Width, width};
use crate::compile::{Aarch64Features, CompileError};

impl LowerCtx<'_, '_, '_> {
    pub(in crate::compile::lower) fn rotate_flags(
        &mut self,
        result: ValueId,
        count: ValueId,
    ) -> Result<(), CompileError> {
        let direction = RotateDirection::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let ty = self.value_type(result)?;
        let bits = ty
            .bit_width()
            .and_then(|bits| u8::try_from(bits).ok())
            .ok_or(CompileError::UnsupportedType(ty))?;
        let width = width(ty)?;
        let result = self.input(result, width)?;
        let count = self.input(count, width)?;
        let checkpoint = self.scratch.checkpoint();

        let done = self.writer().pos();
        self.writer().emit_word(enc::cbz(
            u32::from(width == Width::X64),
            count.index().into(),
            0,
        ))?;

        let overflow = self.scratch.take()?;
        let carry = self.scratch.take()?;
        let shift = i64::from(match direction {
            RotateDirection::Left => bits - 1,
            RotateDirection::Right => 1,
        });
        jit!(self.writer(); eor X(overflow.index()), X(result.index()), X(result.index()), lsr #shift)?;
        jit!(self.writer(); mvn X(carry.index()), X(result.index()))?;

        let carry_bit = match direction {
            RotateDirection::Left => 0,
            RotateDirection::Right => bits - 1,
        };
        let overflow_bit = match direction {
            RotateDirection::Left => 0,
            RotateDirection::Right => bits - 2,
        };

        if self
            .emitter
            .config
            .features
            .contains(Aarch64Features::FLAGM)
        {
            let carry_control = RmifControl::new(carry_bit.wrapping_sub(1) & 63, 0b0010)
                .unwrap_or_else(|| unreachable!("rotate carry RMIF control is valid"));
            let overflow_control = RmifControl::new(overflow_bit, 0b0001)
                .unwrap_or_else(|| unreachable!("rotate overflow RMIF control is valid"));
            self.rmif_register(carry, carry_control)?;
            self.rmif_register(overflow, overflow_control)?;
        } else {
            if overflow_bit != 0 {
                let shift = i64::from(overflow_bit);
                match width {
                    Width::W32 => {
                        jit!(self.writer(); lsr W(overflow.index()), W(overflow.index()), #shift)?
                    }
                    Width::X64 => {
                        jit!(self.writer(); lsr X(overflow.index()), X(overflow.index()), #shift)?
                    }
                }
            }
            if carry_bit != 0 {
                let shift = i64::from(carry_bit);
                match width {
                    Width::W32 => {
                        jit!(self.writer(); lsr W(carry.index()), W(carry.index()), #shift)?
                    }
                    Width::X64 => {
                        jit!(self.writer(); lsr X(carry.index()), X(carry.index()), #shift)?
                    }
                }
            }
            let flags = self.scratch.take()?;
            jit!(self.writer();
                mrs X(flags.index()), S3_3_C4_C2_0;
                bfi W(flags.index()), W(overflow.index()), #28, #1;
                bfi W(flags.index()), W(carry.index()), #29, #1;
                msr S3_3_C4_C2_0, X(flags.index())
            )?;
        }

        let target = self.writer().pos();
        patch_relocation(self.writer(), done, target, BranchRelocKind::Cbz19)?;
        self.scratch.restore(checkpoint);
        Ok(())
    }
}
