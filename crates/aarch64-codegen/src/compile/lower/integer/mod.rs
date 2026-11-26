use aarch64_asm::{AssembleError, CodeWriter, enc, jit};
use aarch64_ir::{Opcode, SuperBlock, Type, ValueId};

use crate::{Gpr, GprClass};

use super::super::CompileError;
use super::super::allocation::{Location, SpillSlot};
use super::super::condition::{Cond, SelectCondition};
use super::super::output::GuestAddressSlot;
use super::super::selection::{
    BitSlice, SelectPlan, has_zero_upper, immediate_value, low_input, word_input,
};
use super::{Emitter, LowerCtx};

mod arithmetic;
mod bit_permutation;
mod bits;
mod encode;
mod funnel;
mod rotate;
mod shift;

pub(super) use encode::{Operand, emit_binary, emit_extract, emit_nzcv};
use encode::{
    canonicalize, emit_carry, emit_flagged, emit_insert, emit_negate, emit_resize, emit_shifted,
    emit_unary,
};
use shift::{ImmediateShift, slice_width};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum Width {
    W32,
    X64,
}

#[derive(Copy, Clone)]
pub(super) struct GprInput {
    register: Gpr,
    temporary: bool,
}

impl GprInput {
    pub(super) const fn register(self) -> Gpr {
        self.register
    }

    pub(super) const fn is_temporary(self) -> bool {
        self.temporary
    }
}

impl Width {
    pub(super) const fn bits(self) -> u8 {
        match self {
            Self::W32 => 32,
            Self::X64 => 64,
        }
    }

    pub(super) const fn sf(self) -> u32 {
        match self {
            Self::W32 => 0,
            Self::X64 => 1,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum AluOp {
    Add,
    Sub,
    Mul,
    And,
    Bic,
    Or,
    Xor,
    Lsl,
    Lsr,
    Asr,
}

pub(super) type Scratch = super::Scratch<GprClass>;

impl Emitter<'_, '_> {
    pub(super) fn emit_result(&mut self, root: ValueId) -> Result<(), CompileError> {
        let root = self.storage(root);
        let ty = self
            .superblock
            .value(root)
            .map(|value| value.ty())
            .ok_or(CompileError::InvalidValue(root))?;
        let width = width(ty)?;
        match self.location(root) {
            Some(Location::Gpr(register)) if register == self.config.result => Ok(()),
            Some(Location::Gpr(register)) => {
                emit_move(&mut self.writer, width, self.config.result, register)
            }
            Some(Location::Spill(slot)) => emit_spill_load(
                &mut self.writer,
                self.config.spill_offset,
                self.config.result,
                slot,
            ),
            Some(Location::Vector(_)) => Err(CompileError::UnsupportedType(ty)),
            None => immediate(self.superblock, root).map_or_else(
                || Err(CompileError::InvalidValue(root)),
                |value| {
                    emit_constant(&mut self.writer, width, self.config.result, value)
                        .map_err(Into::into)
                },
            ),
        }
    }
}

impl LowerCtx<'_, '_, '_> {
    pub(super) fn define_immediate(&mut self, result: ValueId) -> Result<(), CompileError> {
        let value =
            immediate(self.emitter.superblock, result).ok_or(CompileError::InvalidValue(result))?;
        let width = width(self.value_type(result)?)?;
        match self.result_location(result) {
            Some(Location::Gpr(register)) => {
                emit_constant(&mut self.emitter.writer, width, register, value)?;
                Ok(())
            }
            Some(Location::Spill(_) | Location::Vector(_)) => {
                Err(CompileError::InvalidValue(result))
            }
            None => Ok(()),
        }
    }

    pub(super) fn define_guest_address(&mut self, result: ValueId) -> Result<(), CompileError> {
        let address = self.aux();
        let (register, spill) = self.output(result)?;
        if self.emitter.config.guest_address_slots {
            let word_offset =
                u32::try_from(self.emitter.writer.pos()).map_err(|_| CompileError::CodeTooLarge)?;
            for shift in 0..4 {
                let half = ((address >> (shift * 16)) & 0xffff) as u32;
                let word = if shift == 0 {
                    enc::movz(1, register.index().into(), half, shift)
                } else {
                    enc::movk(1, register.index().into(), half, shift)
                };
                self.emitter.writer.emit_word(word)?;
            }
            self.emitter
                .metadata
                .guest_address_slots
                .push(GuestAddressSlot {
                    word_offset,
                    register: register.index(),
                    guest_address: address,
                });
        } else {
            // Guest addresses feed memory accesses and control transfers;
            // loading them from a pool adds a dependent data-cache access.
            self.emitter
                .writer
                .emit_mov_imm_inline(register.index(), true, address as i64)?;
        }
        self.finish(register, spill)
    }

    pub(super) fn shift(
        &mut self,
        result: ValueId,
        input: ValueId,
        count: ValueId,
    ) -> Result<(), CompileError> {
        let op = match self.opcode() {
            Opcode::ShiftLeft => AluOp::Lsl,
            Opcode::ShiftRight => AluOp::Lsr,
            Opcode::ShiftRightSigned => AluOp::Asr,
            _ => unreachable!("shift lowering is only used by shift opcodes"),
        };
        let ty = self.value_type(result)?;
        let width = width(ty)?;
        let bits = integer_bits(ty)?;
        let slice = BitSlice::resolve(self.emitter.superblock, input)?;
        if slice.bits() != bits {
            return Err(CompileError::InvalidValue(input));
        }
        let (dst, spill) = self.output(result)?;
        let source_width = slice_width(slice)?;
        let src = self.input(slice.value(), source_width)?;
        if let Some(count) = immediate(self.emitter.superblock, count)
            .and_then(|value| u8::try_from(value).ok())
            .filter(|&value| op.accepts_immediate(width, i64::from(value)))
        {
            ImmediateShift {
                op,
                width,
                dst,
                src,
                slice,
                count,
                ty,
            }
            .emit(&mut self.emitter.writer)?;
            return self.finish(dst, spill);
        }

        let needs_extract = slice.lsb() != 0 || (op != AluOp::Lsl && bits < width.bits());
        let mut count = self.input(count, width)?;
        if needs_extract && count == dst {
            let saved = self.scratch.take()?;
            emit_move(&mut self.emitter.writer, width, saved, count)?;
            count = saved;
        }
        let count = Operand::Register(count);
        if needs_extract {
            emit_extract(
                &mut self.emitter.writer,
                dst,
                src,
                source_width,
                slice.lsb(),
                bits,
                op == AluOp::Asr,
            )?;
            emit_binary(&mut self.emitter.writer, op, width, dst, dst, count)?;
        } else {
            emit_binary(&mut self.emitter.writer, op, width, dst, src, count)?;
        }
        canonicalize(&mut self.emitter.writer, dst, width, ty)?;
        self.finish(dst, spill)
    }

    pub(super) fn select(
        &mut self,
        result: ValueId,
        condition: ValueId,
        taken: ValueId,
        skipped: ValueId,
    ) -> Result<(), CompileError> {
        self.select_resolved(result, SelectCondition::Value(condition), taken, skipped)
    }

    pub(super) fn select_bool(
        &mut self,
        result: ValueId,
        condition: ValueId,
        taken: ValueId,
        skipped: ValueId,
    ) -> Result<(), CompileError> {
        let width = width(self.value_type(result)?)?;
        let condition = self.input(condition, Width::W32)?;
        let taken = self.input(taken, width)?;
        let skipped = self.input(skipped, width)?;
        let (dst, spill) = self.output(result)?;
        let work = self.scratch.take()?;
        match width {
            Width::W32 => jit!(self.writer();
                sub W(work.index()), W(taken.index()), W(skipped.index());
                madd W(dst.index()), W(work.index()), W(condition.index()), W(skipped.index())
            )?,
            Width::X64 => jit!(self.writer();
                sub X(work.index()), X(taken.index()), X(skipped.index());
                madd X(dst.index()), X(work.index()), X(condition.index()), X(skipped.index())
            )?,
        }
        self.finish(dst, spill)
    }

    pub(super) fn select_cmp(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        taken: ValueId,
        skipped: ValueId,
    ) -> Result<(), CompileError> {
        let condition = aarch64_ir::NzcvControl::decode(self.aux())
            .map(aarch64_ir::NzcvControl::condition)
            .map(Cond::from_nzcv)
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        self.select_resolved(
            result,
            SelectCondition::Compare {
                lhs,
                rhs,
                condition,
            },
            taken,
            skipped,
        )
    }

    pub(super) fn select_nzcv(
        &mut self,
        result: ValueId,
        taken: ValueId,
        skipped: ValueId,
    ) -> Result<(), CompileError> {
        let condition = aarch64_ir::NzcvCondition::decode(self.aux())
            .map(Cond::from_nzcv)
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        self.select_resolved(result, SelectCondition::Pstate(condition), taken, skipped)
    }

    pub(super) fn conditional_increment(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let condition = aarch64_ir::NzcvCondition::decode(self.aux())
            .map(Cond::from_nzcv)
            .map(Cond::inverted)
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let ty = self.value_type(result)?;
        let width = width(ty)?;
        let input = self.input(input, width)?;
        let (dst, spill) = self.output(result)?;
        match width {
            Width::W32 => jit!(self.writer();
                csinc W(dst.index()), W(input.index()), W(input.index()), Cond(condition as u8)
            )?,
            Width::X64 => jit!(self.writer();
                csinc X(dst.index()), X(input.index()), X(input.index()), Cond(condition as u8)
            )?,
        }
        self.finish(dst, spill)
    }

    pub(super) fn select_test(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        taken: ValueId,
        skipped: ValueId,
    ) -> Result<(), CompileError> {
        let condition = aarch64_ir::NzcvControl::decode(self.aux())
            .map(aarch64_ir::NzcvControl::condition)
            .map(Cond::from_nzcv)
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        self.select_resolved(
            result,
            SelectCondition::Test {
                lhs,
                rhs,
                condition,
            },
            taken,
            skipped,
        )
    }

    fn select_resolved(
        &mut self,
        result: ValueId,
        condition: SelectCondition,
        taken: ValueId,
        skipped: ValueId,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(result)?;
        let result_width = width(ty)?;
        let plan = SelectPlan::choose(self.emitter.superblock, taken, skipped, ty);
        let (dst, spill) = self.output(result)?;
        let single_or_pair = match plan {
            SelectPlan::Zero | SelectPlan::Cset { .. } | SelectPlan::Csetm { .. } => None,
            SelectPlan::CselZero { value, .. }
            | SelectPlan::CsincZero { value, .. }
            | SelectPlan::CsinvZero { value, .. } => Some((self.input(value, result_width)?, None)),
            SelectPlan::Csel { taken, skipped } => Some((
                self.input(taken, result_width)?,
                Some(self.input(skipped, result_width)?),
            )),
        };
        let predicate = match condition {
            SelectCondition::Compare {
                lhs,
                rhs,
                condition,
            } => {
                super::flags::emit_compare(self.emitter, self.scratch, lhs, rhs, condition)?;
                condition
            }
            SelectCondition::Test {
                lhs,
                rhs,
                condition,
            } => {
                let test_width = width(self.value_type(lhs)?)?;
                let lhs = self.input(lhs, test_width)?;
                let rhs = match immediate(self.emitter.superblock, rhs)
                    .and_then(|value| AluOp::And.select_immediate(test_width, value))
                {
                    Some((AluOp::And, value)) => Operand::Immediate(value),
                    _ => Operand::Register(self.input(rhs, test_width)?),
                };
                emit_nzcv(self.writer(), AluOp::And, test_width, lhs, rhs)?;
                condition
            }
            SelectCondition::Pstate(condition) => condition,
            SelectCondition::Value(condition) => {
                let condition = self.input(condition, Width::W32)?;
                jit!(self.writer(); tst W(condition.index()), W(condition.index()))?;
                Cond::Ne
            }
        };
        let sf = result_width.sf();
        let rd = u32::from(dst.index());
        match plan {
            SelectPlan::Zero => {
                emit_constant(&mut self.emitter.writer, result_width, dst, 0)?;
            }
            SelectPlan::Cset { invert } => {
                let cond = if invert {
                    predicate
                } else {
                    predicate.inverted()
                };
                self.emitter
                    .writer
                    .emit_word(enc::csinc(0, rd, 31, 31, cond as u32))?;
            }
            SelectPlan::Csetm { invert } => {
                let cond = if invert {
                    predicate
                } else {
                    predicate.inverted()
                };
                self.emitter
                    .writer
                    .emit_word(enc::csinv(sf, rd, 31, 31, cond as u32))?;
            }
            SelectPlan::CselZero { value_is_taken, .. } => {
                let (val, _) = single_or_pair.unwrap_or_else(|| unreachable!());
                let (rn, rm) = if value_is_taken {
                    (u32::from(val.index()), 31)
                } else {
                    (31, u32::from(val.index()))
                };
                self.emitter
                    .writer
                    .emit_word(enc::csel(sf, rd, rn, rm, predicate as u32))?;
            }
            SelectPlan::CsincZero { value_is_taken, .. } => {
                let (val, _) = single_or_pair.unwrap_or_else(|| unreachable!());
                let cond = if value_is_taken {
                    predicate
                } else {
                    predicate.inverted()
                };
                self.emitter.writer.emit_word(enc::csinc(
                    sf,
                    rd,
                    u32::from(val.index()),
                    31,
                    cond as u32,
                ))?;
            }
            SelectPlan::CsinvZero { value_is_taken, .. } => {
                let (val, _) = single_or_pair.unwrap_or_else(|| unreachable!());
                let cond = if value_is_taken {
                    predicate
                } else {
                    predicate.inverted()
                };
                self.emitter.writer.emit_word(enc::csinv(
                    sf,
                    rd,
                    u32::from(val.index()),
                    31,
                    cond as u32,
                ))?;
            }
            SelectPlan::Csel { .. } => {
                let (taken, skipped) = match single_or_pair {
                    Some((taken, Some(skipped))) => (taken, skipped),
                    _ => unreachable!(),
                };
                let writer = &mut self.emitter.writer;
                match result_width {
                    Width::W32 => jit!(writer;
                        csel W(dst.index()), W(taken.index()), W(skipped.index()), Cond(predicate as u8)
                    )?,
                    Width::X64 => jit!(writer;
                        csel X(dst.index()), X(taken.index()), X(skipped.index()), Cond(predicate as u8)
                    )?,
                }
            }
        }
        self.finish(dst, spill)
    }

    pub(super) fn value_type(&self, value: ValueId) -> Result<Type, CompileError> {
        self.emitter
            .superblock
            .value(value)
            .map(|value| value.ty())
            .ok_or(CompileError::InvalidValue(value))
    }

    #[inline]
    pub(super) fn input(&mut self, value: ValueId, width: Width) -> Result<Gpr, CompileError> {
        self.gpr_input(value, width).map(GprInput::register)
    }

    #[inline]
    pub(super) fn gpr_input(
        &mut self,
        value: ValueId,
        width: Width,
    ) -> Result<GprInput, CompileError> {
        let value = self.emitter.storage(value);
        match self.input_location(value) {
            Some(Location::Gpr(register)) => Ok(GprInput {
                register,
                temporary: false,
            }),
            other => self.gpr_input_slow(value, width, other),
        }
    }

    #[cold]
    #[inline(never)]
    fn gpr_input_slow(
        &mut self,
        value: ValueId,
        width: Width,
        location: Option<Location>,
    ) -> Result<GprInput, CompileError> {
        match location {
            Some(Location::Gpr(register)) => Ok(GprInput {
                register,
                temporary: false,
            }),
            Some(Location::Spill(slot)) => {
                let register = self.scratch.take()?;
                emit_spill_load(
                    &mut self.emitter.writer,
                    self.emitter.config.spill_offset,
                    register,
                    slot,
                )?;
                Ok(GprInput {
                    register,
                    temporary: true,
                })
            }
            Some(Location::Vector(_)) => Err(CompileError::UnsupportedType(Type::V128)),
            None => match immediate(self.emitter.superblock, value) {
                Some(value) => {
                    let register = self.scratch.take()?;
                    emit_constant(&mut self.emitter.writer, width, register, value)?;
                    Ok(GprInput {
                        register,
                        temporary: true,
                    })
                }
                None => Err(self.emitter.missing_location(value)),
            },
        }
    }

    #[inline]
    pub(super) fn output(
        &mut self,
        value: ValueId,
    ) -> Result<(Gpr, Option<SpillSlot>), CompileError> {
        match self.result_location(value) {
            Some(Location::Gpr(register)) => Ok((register, None)),
            Some(Location::Spill(slot)) => Ok((self.scratch.take()?, Some(slot))),
            Some(Location::Vector(_)) => Err(CompileError::UnsupportedType(Type::V128)),
            None => Err(self.emitter.missing_location(value)),
        }
    }

    #[inline]
    pub(super) fn output_or_scratch(
        &mut self,
        value: ValueId,
    ) -> Result<(Gpr, Option<SpillSlot>), CompileError> {
        if self.needed(value) {
            self.output(value)
        } else {
            Ok((self.scratch.take()?, None))
        }
    }

    #[inline]
    pub(super) fn finish(
        &mut self,
        register: Gpr,
        spill: Option<SpillSlot>,
    ) -> Result<(), CompileError> {
        if let Some(slot) = spill {
            emit_spill_store(
                &mut self.emitter.writer,
                self.emitter.config.spill_offset,
                register,
                slot,
            )?;
        }
        Ok(())
    }
}

pub(super) const fn sign_extend(value: i64, bits: u8) -> i64 {
    let shift = 64 - bits;
    (value << shift) >> shift
}

#[cold]
#[inline(never)]
pub(super) fn emit_spill_load(
    writer: &mut CodeWriter<'_>,
    base_offset: u32,
    register: Gpr,
    slot: SpillSlot,
) -> Result<(), CompileError> {
    let offset = spill_offset(base_offset, slot)?;
    jit!(writer; ldr X(register.index()), [sp, #offset])?;
    Ok(())
}

#[cold]
#[inline(never)]
pub(super) fn emit_spill_store(
    writer: &mut CodeWriter<'_>,
    base_offset: u32,
    register: Gpr,
    slot: SpillSlot,
) -> Result<(), CompileError> {
    let offset = spill_offset(base_offset, slot)?;
    jit!(writer; str X(register.index()), [sp, #offset])?;
    Ok(())
}

fn spill_offset(base_offset: u32, slot: SpillSlot) -> Result<i64, CompileError> {
    let offset = base_offset
        .checked_add(slot.offset())
        .ok_or(CompileError::SpillFrameTooLarge(slot))?;
    if offset / 8 > 4_095 || offset % 8 != 0 {
        Err(CompileError::SpillFrameTooLarge(slot))
    } else {
        Ok(i64::from(offset))
    }
}

pub(super) fn emit_constant(
    writer: &mut CodeWriter<'_>,
    width: Width,
    dst: Gpr,
    value: i64,
) -> Result<(), AssembleError> {
    let value = match width {
        Width::W32 => i64::from(value as u32),
        Width::X64 => value,
    };
    writer.emit_mov_imm(dst.index(), width == Width::X64, value)
}

pub(super) fn emit_move(
    writer: &mut CodeWriter<'_>,
    width: Width,
    dst: Gpr,
    src: Gpr,
) -> Result<(), CompileError> {
    if dst == src {
        return Ok(());
    }
    match width {
        Width::W32 => jit!(writer; mov W(dst.index()), W(src.index()))?,
        Width::X64 => jit!(writer; mov X(dst.index()), X(src.index()))?,
    }
    Ok(())
}

#[inline]
pub(super) fn immediate(superblock: &SuperBlock, value: ValueId) -> Option<i64> {
    immediate_value(superblock, value)
}

pub(super) const fn width(ty: Type) -> Result<Width, CompileError> {
    match integer_bits(ty) {
        Ok(1..=32) => Ok(Width::W32),
        Ok(64) => Ok(Width::X64),
        _ => Err(CompileError::UnsupportedType(ty)),
    }
}

pub(super) const fn integer_bits(ty: Type) -> Result<u8, CompileError> {
    if !ty.is_integer() && !ty.is_address() {
        return Err(CompileError::UnsupportedType(ty));
    }
    match ty.bit_width() {
        Some(bits @ 1..=64) => Ok(bits as u8),
        _ => Err(CompileError::UnsupportedType(ty)),
    }
}
