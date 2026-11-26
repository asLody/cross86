use aarch64_asm::{AssembleError, CodeWriter, enc, jit};
use aarch64_ir::{Opcode, Shift, ShiftType, Type};

use crate::Gpr;

use super::{AluOp, CompileError, Width, integer_bits, width};

#[derive(Copy, Clone)]
pub(in crate::compile::lower) enum Operand {
    Register(Gpr),
    Immediate(i64),
}

impl AluOp {
    pub(super) const fn is_commutative(self) -> bool {
        matches!(
            self,
            Self::Add | Self::Mul | Self::And | Self::Or | Self::Xor
        )
    }

    pub(super) fn accepts_immediate(self, width: Width, value: i64) -> bool {
        match self {
            Self::Add | Self::Sub => is_addsub_immediate(value),
            Self::And | Self::Or | Self::Xor => is_logical_immediate(width, value),
            Self::Lsl | Self::Lsr | Self::Asr => value >= 0 && value < i64::from(width.bits()),
            Self::Mul | Self::Bic => false,
        }
    }

    pub(in crate::compile::lower) fn select_immediate(
        self,
        width: Width,
        value: i64,
    ) -> Option<(Self, i64)> {
        let value = if matches!(self, Self::Add | Self::Sub) && width == Width::W32 {
            i64::from(value as i32)
        } else {
            value
        };
        if self.accepts_immediate(width, value) {
            return Some((self, value));
        }
        if self == Self::Bic {
            let inverted = match width {
                Width::W32 => i64::from(!(value as u32)),
                Width::X64 => !value,
            };
            return Self::And
                .accepts_immediate(width, inverted)
                .then_some((Self::And, inverted));
        }
        let inverse = match self {
            Self::Add => Self::Sub,
            Self::Sub => Self::Add,
            _ => return None,
        };
        let value = value.checked_neg()?;
        inverse
            .accepts_immediate(width, value)
            .then_some((inverse, value))
    }
}

pub(in crate::compile::lower) fn emit_binary(
    writer: &mut CodeWriter<'_>,
    op: AluOp,
    width: Width,
    dst: Gpr,
    lhs: Gpr,
    rhs: Operand,
) -> Result<(), AssembleError> {
    match rhs {
        Operand::Register(rhs) => emit_binary_register(writer, op, width, dst, lhs, rhs),
        Operand::Immediate(rhs) => emit_binary_immediate(writer, op, width, dst, lhs, rhs),
    }
}

pub(super) fn emit_flagged(
    writer: &mut CodeWriter<'_>,
    op: AluOp,
    width: Width,
    dst: Gpr,
    lhs: Gpr,
    rhs: Operand,
) -> Result<(), AssembleError> {
    match (op, width, rhs) {
        (AluOp::Add, Width::W32, Operand::Register(rhs)) => {
            jit!(writer; adds W(dst.index()), W(lhs.index()), W(rhs.index()))
        }
        (AluOp::Add, Width::X64, Operand::Register(rhs)) => {
            jit!(writer; adds X(dst.index()), X(lhs.index()), X(rhs.index()))
        }
        (AluOp::Sub, Width::W32, Operand::Register(rhs)) => {
            jit!(writer; subs W(dst.index()), W(lhs.index()), W(rhs.index()))
        }
        (AluOp::Sub, Width::X64, Operand::Register(rhs)) => {
            jit!(writer; subs X(dst.index()), X(lhs.index()), X(rhs.index()))
        }
        (AluOp::Add, Width::W32, Operand::Immediate(rhs)) => {
            jit!(writer; adds W(dst.index()), W(lhs.index()), rhs)
        }
        (AluOp::Add, Width::X64, Operand::Immediate(rhs)) => {
            jit!(writer; adds X(dst.index()), X(lhs.index()), rhs)
        }
        (AluOp::Sub, Width::W32, Operand::Immediate(rhs)) => {
            jit!(writer; subs W(dst.index()), W(lhs.index()), rhs)
        }
        (AluOp::Sub, Width::X64, Operand::Immediate(rhs)) => {
            jit!(writer; subs X(dst.index()), X(lhs.index()), rhs)
        }
        (AluOp::And, Width::W32, Operand::Register(rhs)) => {
            jit!(writer; ands W(dst.index()), W(lhs.index()), W(rhs.index()))
        }
        (AluOp::And, Width::X64, Operand::Register(rhs)) => {
            jit!(writer; ands X(dst.index()), X(lhs.index()), X(rhs.index()))
        }
        (AluOp::And, Width::W32, Operand::Immediate(rhs)) => {
            jit!(writer; ands W(dst.index()), W(lhs.index()), rhs)
        }
        (AluOp::And, Width::X64, Operand::Immediate(rhs)) => {
            jit!(writer; ands X(dst.index()), X(lhs.index()), rhs)
        }
        (AluOp::Bic, Width::W32, Operand::Register(rhs)) => {
            jit!(writer; bics W(dst.index()), W(lhs.index()), W(rhs.index()))
        }
        (AluOp::Bic, Width::X64, Operand::Register(rhs)) => {
            jit!(writer; bics X(dst.index()), X(lhs.index()), X(rhs.index()))
        }
        (AluOp::Mul | AluOp::Or | AluOp::Xor | AluOp::Lsl | AluOp::Lsr | AluOp::Asr, _, _) => {
            unreachable!("only addition and subtraction produce arithmetic flags")
        }
        (AluOp::Bic, _, Operand::Immediate(_)) => {
            unreachable!("bit clear does not accept immediate operands")
        }
    }
}

pub(in crate::compile::lower) fn emit_nzcv(
    writer: &mut CodeWriter<'_>,
    op: AluOp,
    width: Width,
    lhs: Gpr,
    rhs: Operand,
) -> Result<(), AssembleError> {
    match (op, width, rhs) {
        (AluOp::Add, Width::W32, Operand::Register(rhs)) => {
            jit!(writer; adds WZR, W(lhs.index()), W(rhs.index()))
        }
        (AluOp::Add, Width::X64, Operand::Register(rhs)) => {
            jit!(writer; adds XZR, X(lhs.index()), X(rhs.index()))
        }
        (AluOp::Sub, Width::W32, Operand::Register(rhs)) => {
            jit!(writer; subs WZR, W(lhs.index()), W(rhs.index()))
        }
        (AluOp::Sub, Width::X64, Operand::Register(rhs)) => {
            jit!(writer; subs XZR, X(lhs.index()), X(rhs.index()))
        }
        (AluOp::And, Width::W32, Operand::Register(rhs)) => {
            jit!(writer; tst W(lhs.index()), W(rhs.index()))
        }
        (AluOp::And, Width::X64, Operand::Register(rhs)) => {
            jit!(writer; tst X(lhs.index()), X(rhs.index()))
        }
        (AluOp::Add, Width::W32, Operand::Immediate(rhs)) => {
            jit!(writer; adds WZR, W(lhs.index()), rhs)
        }
        (AluOp::Add, Width::X64, Operand::Immediate(rhs)) => {
            jit!(writer; adds XZR, X(lhs.index()), rhs)
        }
        (AluOp::Sub, Width::W32, Operand::Immediate(rhs)) => {
            jit!(writer; subs WZR, W(lhs.index()), rhs)
        }
        (AluOp::Sub, Width::X64, Operand::Immediate(rhs)) => {
            jit!(writer; subs XZR, X(lhs.index()), rhs)
        }
        (AluOp::And, Width::W32, Operand::Immediate(rhs)) => {
            jit!(writer; tst W(lhs.index()), rhs)
        }
        (AluOp::And, Width::X64, Operand::Immediate(rhs)) => {
            jit!(writer; tst X(lhs.index()), rhs)
        }
        (
            AluOp::Bic | AluOp::Mul | AluOp::Or | AluOp::Xor | AluOp::Lsl | AluOp::Lsr | AluOp::Asr,
            _,
            _,
        ) => unreachable!("operation has no native NZCV form"),
    }
}

pub(super) fn emit_carry(
    writer: &mut CodeWriter<'_>,
    subtract: bool,
    set_flags: bool,
    width: Width,
    dst: Option<Gpr>,
    lhs: Gpr,
    rhs: Option<Gpr>,
) -> Result<(), AssembleError> {
    let rhs = rhs.map_or(31, |register| u32::from(register.index()));
    match (subtract, set_flags, width, dst) {
        (false, false, Width::W32, Some(dst)) => {
            jit!(writer; adc W(dst.index()), W(lhs.index()), W(rhs))
        }
        (false, false, Width::X64, Some(dst)) => {
            jit!(writer; adc X(dst.index()), X(lhs.index()), X(rhs))
        }
        (true, false, Width::W32, Some(dst)) => {
            jit!(writer; sbc W(dst.index()), W(lhs.index()), W(rhs))
        }
        (true, false, Width::X64, Some(dst)) => {
            jit!(writer; sbc X(dst.index()), X(lhs.index()), X(rhs))
        }
        (false, true, Width::W32, Some(dst)) => {
            jit!(writer; adcs W(dst.index()), W(lhs.index()), W(rhs))
        }
        (false, true, Width::X64, Some(dst)) => {
            jit!(writer; adcs X(dst.index()), X(lhs.index()), X(rhs))
        }
        (true, true, Width::W32, Some(dst)) => {
            jit!(writer; sbcs W(dst.index()), W(lhs.index()), W(rhs))
        }
        (true, true, Width::X64, Some(dst)) => {
            jit!(writer; sbcs X(dst.index()), X(lhs.index()), X(rhs))
        }
        (false, true, Width::W32, None) => jit!(writer; adcs WZR, W(lhs.index()), W(rhs)),
        (false, true, Width::X64, None) => jit!(writer; adcs XZR, X(lhs.index()), X(rhs)),
        (true, true, Width::W32, None) => jit!(writer; sbcs WZR, W(lhs.index()), W(rhs)),
        (true, true, Width::X64, None) => jit!(writer; sbcs XZR, X(lhs.index()), X(rhs)),
        (_, false, _, None) => unreachable!("a flagless carry operation needs a result"),
    }
}

pub(super) fn emit_negate(
    writer: &mut CodeWriter<'_>,
    width: Width,
    dst: Option<Gpr>,
    src: Gpr,
    set_flags: bool,
) -> Result<(), AssembleError> {
    match (width, dst, set_flags) {
        (Width::W32, Some(dst), false) => jit!(writer; sub W(dst.index()), WZR, W(src.index())),
        (Width::X64, Some(dst), false) => jit!(writer; sub X(dst.index()), XZR, X(src.index())),
        (Width::W32, Some(dst), true) => jit!(writer; subs W(dst.index()), WZR, W(src.index())),
        (Width::X64, Some(dst), true) => jit!(writer; subs X(dst.index()), XZR, X(src.index())),
        (Width::W32, None, true) => jit!(writer; subs WZR, WZR, W(src.index())),
        (Width::X64, None, true) => jit!(writer; subs XZR, XZR, X(src.index())),
        (_, None, false) => unreachable!("a flagless negate needs a result"),
    }
}

fn emit_binary_register(
    writer: &mut CodeWriter<'_>,
    op: AluOp,
    width: Width,
    dst: Gpr,
    lhs: Gpr,
    rhs: Gpr,
) -> Result<(), AssembleError> {
    match (op, width) {
        (AluOp::Add, Width::W32) => {
            jit!(writer; add W(dst.index()), W(lhs.index()), W(rhs.index()))
        }
        (AluOp::Add, Width::X64) => {
            jit!(writer; add X(dst.index()), X(lhs.index()), X(rhs.index()))
        }
        (AluOp::Sub, Width::W32) => {
            jit!(writer; sub W(dst.index()), W(lhs.index()), W(rhs.index()))
        }
        (AluOp::Sub, Width::X64) => {
            jit!(writer; sub X(dst.index()), X(lhs.index()), X(rhs.index()))
        }
        (AluOp::Mul, Width::W32) => {
            jit!(writer; mul W(dst.index()), W(lhs.index()), W(rhs.index()))
        }
        (AluOp::Mul, Width::X64) => {
            jit!(writer; mul X(dst.index()), X(lhs.index()), X(rhs.index()))
        }
        (AluOp::And, Width::W32) => {
            jit!(writer; and W(dst.index()), W(lhs.index()), W(rhs.index()))
        }
        (AluOp::And, Width::X64) => {
            jit!(writer; and X(dst.index()), X(lhs.index()), X(rhs.index()))
        }
        (AluOp::Bic, Width::W32) => {
            jit!(writer; bic W(dst.index()), W(lhs.index()), W(rhs.index()))
        }
        (AluOp::Bic, Width::X64) => {
            jit!(writer; bic X(dst.index()), X(lhs.index()), X(rhs.index()))
        }
        (AluOp::Or, Width::W32) => jit!(writer; orr W(dst.index()), W(lhs.index()), W(rhs.index())),
        (AluOp::Or, Width::X64) => jit!(writer; orr X(dst.index()), X(lhs.index()), X(rhs.index())),
        (AluOp::Xor, Width::W32) => {
            jit!(writer; eor W(dst.index()), W(lhs.index()), W(rhs.index()))
        }
        (AluOp::Xor, Width::X64) => {
            jit!(writer; eor X(dst.index()), X(lhs.index()), X(rhs.index()))
        }
        (AluOp::Lsl, Width::W32) => {
            jit!(writer; lsl W(dst.index()), W(lhs.index()), W(rhs.index()))
        }
        (AluOp::Lsl, Width::X64) => {
            jit!(writer; lsl X(dst.index()), X(lhs.index()), X(rhs.index()))
        }
        (AluOp::Lsr, Width::W32) => {
            jit!(writer; lsr W(dst.index()), W(lhs.index()), W(rhs.index()))
        }
        (AluOp::Lsr, Width::X64) => {
            jit!(writer; lsr X(dst.index()), X(lhs.index()), X(rhs.index()))
        }
        (AluOp::Asr, Width::W32) => {
            jit!(writer; asr W(dst.index()), W(lhs.index()), W(rhs.index()))
        }
        (AluOp::Asr, Width::X64) => {
            jit!(writer; asr X(dst.index()), X(lhs.index()), X(rhs.index()))
        }
    }
}

fn emit_binary_immediate(
    writer: &mut CodeWriter<'_>,
    op: AluOp,
    width: Width,
    dst: Gpr,
    lhs: Gpr,
    rhs: i64,
) -> Result<(), AssembleError> {
    match (op, width) {
        (AluOp::Add, Width::W32) => jit!(writer; add W(dst.index()), W(lhs.index()), rhs),
        (AluOp::Add, Width::X64) => jit!(writer; add X(dst.index()), X(lhs.index()), rhs),
        (AluOp::Sub, Width::W32) => jit!(writer; sub W(dst.index()), W(lhs.index()), rhs),
        (AluOp::Sub, Width::X64) => jit!(writer; sub X(dst.index()), X(lhs.index()), rhs),
        (AluOp::And, Width::W32) => jit!(writer; and W(dst.index()), W(lhs.index()), rhs),
        (AluOp::And, Width::X64) => jit!(writer; and X(dst.index()), X(lhs.index()), rhs),
        (AluOp::Or, Width::W32) => jit!(writer; orr W(dst.index()), W(lhs.index()), rhs),
        (AluOp::Or, Width::X64) => jit!(writer; orr X(dst.index()), X(lhs.index()), rhs),
        (AluOp::Xor, Width::W32) => jit!(writer; eor W(dst.index()), W(lhs.index()), rhs),
        (AluOp::Xor, Width::X64) => jit!(writer; eor X(dst.index()), X(lhs.index()), rhs),
        (AluOp::Lsl, Width::W32) => jit!(writer; lsl W(dst.index()), W(lhs.index()), #rhs),
        (AluOp::Lsl, Width::X64) => jit!(writer; lsl X(dst.index()), X(lhs.index()), #rhs),
        (AluOp::Lsr, Width::W32) => jit!(writer; lsr W(dst.index()), W(lhs.index()), #rhs),
        (AluOp::Lsr, Width::X64) => jit!(writer; lsr X(dst.index()), X(lhs.index()), #rhs),
        (AluOp::Asr, Width::W32) => jit!(writer; asr W(dst.index()), W(lhs.index()), #rhs),
        (AluOp::Asr, Width::X64) => jit!(writer; asr X(dst.index()), X(lhs.index()), #rhs),
        (AluOp::Mul | AluOp::Bic, _) => unreachable!("operation has no immediate encoding"),
    }
}

pub(super) fn emit_shifted(
    writer: &mut CodeWriter<'_>,
    opcode: Opcode,
    width: Width,
    dst: Gpr,
    lhs: Gpr,
    rhs: Gpr,
    shift: Shift,
) -> Result<(), AssembleError> {
    let shift_ty = match shift.ty() {
        ShiftType::Lsl => 0,
        ShiftType::Lsr => 1,
        ShiftType::Asr => 2,
        ShiftType::Ror => 3,
    };
    let sf = width.sf();
    let word = match opcode {
        Opcode::AddShift => enc::add_shifted(
            sf,
            dst.index().into(),
            lhs.index().into(),
            rhs.index().into(),
            shift_ty,
            shift.amount().into(),
        ),
        Opcode::SubShift => enc::sub_shifted(
            sf,
            dst.index().into(),
            lhs.index().into(),
            rhs.index().into(),
            shift_ty,
            shift.amount().into(),
        ),
        Opcode::AndShift => enc::and_shifted(
            sf,
            dst.index().into(),
            lhs.index().into(),
            rhs.index().into(),
            shift_ty,
            shift.amount().into(),
        ),
        Opcode::OrShift => enc::orr_shifted(
            sf,
            dst.index().into(),
            lhs.index().into(),
            rhs.index().into(),
            shift_ty,
            shift.amount().into(),
        ),
        Opcode::XorShift => enc::eor_shifted(
            sf,
            dst.index().into(),
            lhs.index().into(),
            rhs.index().into(),
            shift_ty,
            shift.amount().into(),
        ),
        _ => unreachable!(),
    };
    writer.emit_word(word)
}

pub(super) fn emit_unary(
    writer: &mut CodeWriter<'_>,
    opcode: Opcode,
    width: Width,
    dst: Gpr,
    src: Gpr,
) -> Result<(), AssembleError> {
    match (opcode, width) {
        (Opcode::Not, Width::W32) => jit!(writer; mvn W(dst.index()), W(src.index())),
        (Opcode::Not, Width::X64) => jit!(writer; mvn X(dst.index()), X(src.index())),
        (Opcode::Neg, Width::W32) => jit!(writer; neg W(dst.index()), W(src.index())),
        (Opcode::Neg, Width::X64) => jit!(writer; neg X(dst.index()), X(src.index())),
        _ => unreachable!(),
    }
}

pub(super) fn emit_resize(
    writer: &mut CodeWriter<'_>,
    opcode: Opcode,
    dst: Gpr,
    src: Gpr,
    source: Type,
    result: Type,
) -> Result<(), CompileError> {
    let source_bits = integer_bits(source)?;
    let result_bits = integer_bits(result)?;
    let result_width = width(result)?;
    let signed = opcode == Opcode::SignExtend;
    emit_extract(
        writer,
        dst,
        src,
        result_width,
        0,
        source_bits.min(result_bits),
        signed,
    )?;
    if signed && result_bits < result_width.bits() {
        emit_extract(writer, dst, dst, result_width, 0, result_bits, false)?;
    }
    Ok(())
}

pub(in crate::compile::lower) fn emit_extract(
    writer: &mut CodeWriter<'_>,
    dst: Gpr,
    src: Gpr,
    width: Width,
    lsb: u8,
    bits: u8,
    signed: bool,
) -> Result<(), AssembleError> {
    if !signed && lsb == 0 && bits == 32 {
        return jit!(writer; mov W(dst.index()), W(src.index()));
    }
    let lsb = i64::from(lsb);
    let bits = i64::from(bits);
    match (signed, width) {
        (false, Width::W32) => jit!(writer; ubfx W(dst.index()), W(src.index()), #lsb, #bits),
        (false, Width::X64) => jit!(writer; ubfx X(dst.index()), X(src.index()), #lsb, #bits),
        (true, Width::W32) => jit!(writer; sbfx W(dst.index()), W(src.index()), #lsb, #bits),
        (true, Width::X64) => jit!(writer; sbfx X(dst.index()), X(src.index()), #lsb, #bits),
    }
}

pub(super) fn emit_insert(
    writer: &mut CodeWriter<'_>,
    dst: Gpr,
    base: Gpr,
    value: Gpr,
    width: Width,
    lsb: u8,
    bits: u8,
) -> Result<(), AssembleError> {
    let lsb = i64::from(lsb);
    let bits = i64::from(bits);
    match width {
        Width::W32 => {
            if dst != base {
                jit!(writer; mov W(dst.index()), W(base.index()))?;
            }
            jit!(writer; bfi W(dst.index()), W(value.index()), #lsb, #bits)
        }
        Width::X64 => {
            if dst != base {
                jit!(writer; mov X(dst.index()), X(base.index()))?;
            }
            jit!(writer; bfi X(dst.index()), X(value.index()), #lsb, #bits)
        }
    }
}

pub(super) fn canonicalize(
    writer: &mut CodeWriter<'_>,
    register: Gpr,
    width: Width,
    ty: Type,
) -> Result<(), CompileError> {
    let bits = integer_bits(ty)?;
    if bits < width.bits() {
        emit_extract(writer, register, register, width, 0, bits, false)?;
    }
    Ok(())
}

fn is_addsub_immediate(value: i64) -> bool {
    let Ok(value) = u64::try_from(value) else {
        return false;
    };
    value <= 0xfff || value & 0xfff == 0 && value >> 12 <= 0xfff
}

fn is_logical_immediate(width: Width, value: i64) -> bool {
    match width {
        Width::W32 => aarch64_asm::imm::encode_logical_imm_32(value as u32).is_some(),
        Width::X64 => aarch64_asm::imm::encode_logical_imm_64(value as u64).is_some(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_clear_uses_complemented_logical_immediates() {
        assert_eq!(
            AluOp::Bic.select_immediate(Width::X64, 0x3f_fe00),
            Some((AluOp::And, !0x3f_fe00))
        );
        assert_eq!(
            AluOp::Bic.select_immediate(Width::W32, 0x3f_fe00),
            Some((AluOp::And, i64::from(!0x3f_fe00_u32)))
        );
    }

    #[test]
    fn carry_with_zero_rhs_uses_the_zero_register() {
        let mut actual = [0; 1];
        let mut writer = CodeWriter::new(&mut actual);
        emit_carry(
            &mut writer,
            false,
            false,
            Width::W32,
            Gpr::new(2),
            Gpr::new(3).unwrap_or_else(|| panic!("w3 must exist")),
            None,
        )
        .unwrap_or_else(|error| panic!("ADC with WZR must encode: {error:?}"));

        let mut expected = [0; 1];
        let mut writer = CodeWriter::new(&mut expected);
        jit!(writer; adc W(2), W(3), WZR)
            .unwrap_or_else(|error| panic!("expected ADC must encode: {error:?}"));

        assert_eq!(actual, expected);
    }
}
