use aarch64_asm::{BranchRelocKind, enc, jit, patch_relocation};
use aarch64_ir::{RmifControl, ShiftFlagsControl, ShiftType, ValueId};

use crate::compile::Aarch64Features;
use crate::compile::CompileError;
use crate::compile::lower::LowerCtx;
use crate::compile::lower::integer::{Width, emit_move, immediate};

impl LowerCtx<'_, '_, '_> {
    pub(in crate::compile::lower) fn shift_flags(
        &mut self,
        pf: ValueId,
        result: ValueId,
        input: ValueId,
        count: ValueId,
        previous_pf: ValueId,
    ) -> Result<(), CompileError> {
        let control = ShiftFlagsControl::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let ty = self.value_type(result)?;
        let bits = ty
            .bit_width()
            .and_then(|bits| u8::try_from(bits).ok())
            .ok_or(CompileError::UnsupportedType(ty))?;
        let width = if bits == 64 { Width::X64 } else { Width::W32 };
        let count_mask = if bits == 64 { 0x3f_u8 } else { 0x1f_u8 };
        let immediate_count =
            immediate(self.emitter.superblock, count).map(|count| (count as u8) & count_mask);
        let pf_output = self.needed(pf).then(|| self.output(pf)).transpose()?;
        if immediate_count.is_none_or(|count| count == 0)
            && let Some((pf, _)) = pf_output
        {
            let previous_pf = self.input(previous_pf, Width::W32)?;
            emit_move(self.writer(), Width::W32, pf, previous_pf)?;
        }

        if immediate_count == Some(0) {
            if let Some((pf, spill)) = pf_output {
                self.finish(pf, spill)?;
            }
            return Ok(());
        }
        let direct_count = immediate_count.filter(|&count| count <= bits);

        let result = self.input(result, width)?;
        let input = self.input(input, width)?;
        let temporary = self.scratch.take()?;
        let done = if direct_count.is_none() {
            let count = self.input(count, Width::W32)?;
            jit!(self.writer(); and W(temporary.index()), W(count.index()), #i64::from(count_mask))?;
            let done = self.writer().pos();
            self.writer().emit_word(enc::cbz(
                u32::from(width == Width::X64),
                temporary.index().into(),
                0,
            ))?;
            Some(done)
        } else {
            None
        };

        if bits >= 32 {
            match (width, pf_output) {
                (Width::W32, Some((pf, _))) => {
                    jit!(self.writer(); ands W(pf.index()), W(result.index()), W(result.index()))?
                }
                (Width::X64, Some((pf, _))) => {
                    jit!(self.writer(); ands X(pf.index()), X(result.index()), X(result.index()))?
                }
                (Width::W32, None) => {
                    jit!(self.writer(); ands WZR, W(result.index()), W(result.index()))?
                }
                (Width::X64, None) => {
                    jit!(self.writer(); ands XZR, X(result.index()), X(result.index()))?
                }
            }
        } else {
            if let Some((pf, _)) = pf_output {
                emit_move(self.writer(), Width::W32, pf, result)?;
            }
            let shift = i64::from(32 - bits);
            jit!(self.writer(); adds WZR, WZR, W(result.index()), lsl #shift)?;
        }

        if let Some(count) = direct_count {
            let carry_bit = match control.shift() {
                ShiftType::Lsl => bits - count,
                ShiftType::Lsr | ShiftType::Asr => count - 1,
                ShiftType::Ror => return Err(CompileError::InvalidInstruction(self.inst)),
            };
            let carry_control = RmifControl::new(carry_bit.wrapping_sub(1) & 63, 0b0010)
                .unwrap_or_else(|| unreachable!("carry RMIF control is valid"));
            if control.inverted_carry()
                && !self
                    .emitter
                    .config
                    .features
                    .contains(Aarch64Features::FLAGM)
            {
                jit!(self.writer(); mvn X(temporary.index()), X(input.index()))?;
                self.rmif_temporary(temporary, carry_control)?;
            } else {
                self.rmif_register(input, carry_control)?;
                if control.inverted_carry() {
                    super::emit_carry_invert(self.emitter, &mut self.scratch)?;
                }
            }
        } else {
            // Narrow shifts operate on an aligned 32-bit image when deriving
            // carry. This discards dirty upper bits and keeps the shifted-out
            // bit available after the data result has been canonicalized.
            let carry_input = match (control.shift(), bits) {
                (ShiftType::Lsl, 1..=31) => {
                    let aligned = self.scratch.take()?;
                    let shift = i64::from(32 - bits);
                    jit!(self.writer(); lsl W(aligned.index()), W(input.index()), #shift)?;
                    aligned
                }
                (ShiftType::Asr, 1..=31) => {
                    let extended = self.scratch.take()?;
                    let shift = i64::from(32 - bits);
                    jit!(self.writer(); lsl W(extended.index()), W(input.index()), #shift)?;
                    jit!(self.writer(); asr W(extended.index()), W(extended.index()), #shift)?;
                    extended
                }
                (ShiftType::Lsr, 1..=31) => {
                    let extended = self.scratch.take()?;
                    jit!(self.writer();
                        ubfx W(extended.index()), W(input.index()), #0, #i64::from(bits)
                    )?;
                    extended
                }
                _ => input,
            };
            match control.shift() {
                ShiftType::Lsl => match width {
                    Width::W32 => {
                        jit!(self.writer(); neg W(temporary.index()), W(temporary.index()))?
                    }
                    Width::X64 => {
                        jit!(self.writer(); neg X(temporary.index()), X(temporary.index()))?
                    }
                },
                ShiftType::Lsr | ShiftType::Asr => {
                    jit!(self.writer(); sub X(temporary.index()), X(temporary.index()), #1)?;
                }
                ShiftType::Ror => return Err(CompileError::InvalidInstruction(self.inst)),
            }
            match width {
                Width::W32 => {
                    jit!(self.writer(); lsr W(temporary.index()), W(carry_input.index()), W(temporary.index()))?
                }
                Width::X64 => {
                    jit!(self.writer(); lsr X(temporary.index()), X(carry_input.index()), X(temporary.index()))?
                }
            }
            if control.inverted_carry() {
                jit!(self.writer(); mvn X(temporary.index()), X(temporary.index()))?;
            }
            let carry_control = RmifControl::new(63, 0b0010)
                .unwrap_or_else(|| unreachable!("carry RMIF control is valid"));
            self.rmif_temporary(temporary, carry_control)?;
        }

        if control.shift() != ShiftType::Asr {
            match width {
                Width::W32 => {
                    jit!(self.writer(); eor W(temporary.index()), W(input.index()), W(result.index()))?
                }
                Width::X64 => {
                    jit!(self.writer(); eor X(temporary.index()), X(input.index()), X(result.index()))?
                }
            }
            let overflow = RmifControl::new(bits - 1, 0b0001)
                .unwrap_or_else(|| unreachable!("overflow RMIF control is valid"));
            self.rmif_temporary(temporary, overflow)?;
        }

        if let Some(done) = done {
            let target = self.writer().pos();
            patch_relocation(self.writer(), done, target, BranchRelocKind::Cbz19)?;
        }
        if let Some((pf, spill)) = pf_output {
            self.finish(pf, spill)?;
        }
        Ok(())
    }
}
