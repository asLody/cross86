use aarch64_ir::{FlagRecovery, Opcode, RecoveryFlags, RecoverySource, StateSlot, Type, ValueId};

use super::super::allocation::Location;
use super::super::output::{
    CompiledFlags, CompiledRecoveryValue, CompiledStatepoint, RecoveryScalar,
};
use super::integer::immediate;
use super::{CompileError, LowerCtx};

pub(super) fn record(
    ctx: &mut LowerCtx<'_, '_, '_>,
    flags: FlagRecovery,
) -> Result<(), CompileError> {
    let word_offset =
        u32::try_from(ctx.emitter.writer.pos()).map_err(|_| CompileError::CodeTooLarge)?;
    let source = ctx
        .instruction
        .source()
        .ok_or(CompileError::InvalidInstruction(ctx.inst))?;
    let guest_ip = ctx
        .emitter
        .superblock
        .source(source)
        .map(|source| source.ip())
        .ok_or(CompileError::InvalidInstruction(ctx.inst))?;
    let flags = compile_flags(ctx, flags.recipe())?;
    let recoveries = ctx.emitter.superblock.source_recovery_values(source);
    if !recoveries.is_empty() {
        ctx.emitter
            .metadata
            .recovery_values
            .reserve(recoveries.len());
        for &recovery in recoveries {
            let value = match recovery.source() {
                RecoverySource::Value(value) => match ctx.value_type(value)? {
                    Type::V128 | Type::F64 | Type::F32 => vector(ctx, value)?,
                    _ => scalar(ctx, value)?,
                },
                RecoverySource::State(StateSlot::Gpr(index)) => RecoveryScalar::guest_gpr(index),
                RecoverySource::Immediate { value, ty } => RecoveryScalar::immediate(
                    value,
                    ty,
                    &mut ctx.emitter.metadata.recovery_immediates,
                )
                .map_err(|()| CompileError::CodeTooLarge)?,
                RecoverySource::State(_) => {
                    return Err(CompileError::InvalidInstruction(ctx.inst));
                }
            };
            ctx.emitter
                .metadata
                .recovery_values
                .push(CompiledRecoveryValue::new(
                    word_offset,
                    recovery.slot(),
                    value,
                ));
        }
    }
    let point = CompiledStatepoint::new(
        word_offset,
        guest_ip,
        flags,
        &mut ctx.emitter.metadata.flag_recipes,
    )
    .map_err(|()| CompileError::CodeTooLarge)?;
    ctx.emitter.metadata.statepoints.push(point);
    Ok(())
}

fn compile_flags(
    ctx: &mut LowerCtx<'_, '_, '_>,
    flags: RecoveryFlags,
) -> Result<CompiledFlags, CompileError> {
    Ok(match flags {
        RecoveryFlags::Native { carry_inverted } => CompiledFlags::Native { carry_inverted },
        RecoveryFlags::Arithmetic {
            operation,
            result,
            rhs,
            bits,
            preserve,
            native_carry_inverted,
        } => CompiledFlags::Arithmetic {
            operation,
            result: scalar(ctx, result)?,
            rhs: scalar(ctx, rhs)?,
            bits,
            preserve,
            native_carry_inverted,
        },
        RecoveryFlags::ArithmeticOperands {
            operation,
            lhs,
            rhs,
            bits,
        } => CompiledFlags::ArithmeticOperands {
            operation,
            lhs: recovery_source(ctx, lhs)?,
            rhs: recovery_source(ctx, rhs)?,
            bits,
        },
        RecoveryFlags::Neg { result, bits } => CompiledFlags::Neg {
            result: scalar(ctx, result)?,
            bits,
        },
        RecoveryFlags::Logic { value, bits } => CompiledFlags::Logic {
            value: scalar(ctx, value)?,
            bits,
        },
        RecoveryFlags::Bzhi {
            result,
            index,
            bits,
        } => CompiledFlags::Bzhi {
            result: scalar(ctx, result)?,
            index: scalar(ctx, index)?,
            bits,
        },
        RecoveryFlags::SignedMultiply {
            word,
            lhs,
            rhs,
            bits,
        } => {
            if producer_is_hot(ctx, word) {
                CompiledFlags::Native {
                    carry_inverted: true,
                }
            } else {
                CompiledFlags::SignedMultiply {
                    lhs: scalar(ctx, lhs)?,
                    rhs: scalar(ctx, rhs)?,
                    bits,
                }
            }
        }
        RecoveryFlags::UnsignedMultiply { word, high } => {
            if producer_is_hot(ctx, word) {
                CompiledFlags::Native {
                    carry_inverted: true,
                }
            } else {
                CompiledFlags::UnsignedMultiply {
                    high: scalar(ctx, high)?,
                }
            }
        }
        RecoveryFlags::Shift {
            input,
            result,
            count,
            bits,
            shift,
            native_carry_inverted,
        } => CompiledFlags::Shift {
            input: scalar(ctx, input)?,
            result: scalar(ctx, result)?,
            count: scalar(ctx, count)?,
            bits,
            shift,
            native_carry_inverted,
        },
    })
}

fn recovery_source(
    ctx: &mut LowerCtx<'_, '_, '_>,
    source: RecoverySource,
) -> Result<RecoveryScalar, CompileError> {
    match source {
        RecoverySource::Value(value) => scalar(ctx, value),
        RecoverySource::State(StateSlot::Gpr(index)) => Ok(RecoveryScalar::guest_gpr(index)),
        RecoverySource::State(_) => Err(CompileError::InvalidInstruction(ctx.inst)),
        RecoverySource::Immediate { value, ty } => {
            RecoveryScalar::immediate(value, ty, &mut ctx.emitter.metadata.recovery_immediates)
                .map_err(|()| CompileError::CodeTooLarge)
        }
    }
}

fn producer_is_hot(ctx: &LowerCtx<'_, '_, '_>, word: ValueId) -> bool {
    ctx.emitter
        .superblock
        .defining_instruction(word)
        .and_then(|(inst, _)| ctx.emitter.superblock.instruction(inst))
        .is_some_and(|instruction| instruction.opcode() != Opcode::Nop)
}

fn vector(ctx: &mut LowerCtx<'_, '_, '_>, value: ValueId) -> Result<RecoveryScalar, CompileError> {
    match ctx.input_location(value) {
        Some(Location::Vector(register)) => Ok(RecoveryScalar::vector_register(register.index())),
        Some(Location::Spill(slot)) => {
            let offset = ctx
                .emitter
                .config
                .spill_offset
                .checked_add(slot.offset())
                .ok_or(CompileError::SpillFrameTooLarge(slot))?;
            Ok(RecoveryScalar::vector_spill(offset))
        }
        Some(Location::Gpr(_)) => Err(CompileError::UnsupportedType(Type::V128)),
        None if is_vector_zero(ctx, value) => {
            RecoveryScalar::immediate(0, Type::V128, &mut ctx.emitter.metadata.recovery_immediates)
                .map_err(|()| CompileError::CodeTooLarge)
        }
        None => Err(ctx.emitter.missing_location(value)),
    }
}

fn is_vector_zero(ctx: &LowerCtx<'_, '_, '_>, value: ValueId) -> bool {
    let value = ctx.emitter.superblock.resolve_alias(value).unwrap_or(value);
    let Some((inst, 0)) = ctx.emitter.superblock.defining_instruction(value) else {
        return false;
    };
    ctx.emitter
        .superblock
        .instruction(inst)
        .is_some_and(|inst| inst.opcode() == Opcode::VectorZero)
}

fn scalar(ctx: &mut LowerCtx<'_, '_, '_>, value: ValueId) -> Result<RecoveryScalar, CompileError> {
    let record = *ctx
        .emitter
        .superblock
        .value(value)
        .ok_or(CompileError::InvalidValue(value))?;
    let ty = record.ty();
    let bits = ty
        .bit_width()
        .and_then(|bits| u8::try_from(bits).ok())
        .ok_or(CompileError::UnsupportedType(ty))?;
    if (record.is_immediate() || record.is_alias())
        && let Some(value) = immediate(ctx.emitter.superblock, value)
    {
        return RecoveryScalar::immediate(
            value as u64,
            ty,
            &mut ctx.emitter.metadata.recovery_immediates,
        )
        .map_err(|()| CompileError::CodeTooLarge);
    }
    match ctx.input_location(value) {
        Some(Location::Gpr(register)) => Ok(RecoveryScalar::register(register, 0, bits)),
        Some(Location::Spill(slot)) => {
            let offset = ctx
                .emitter
                .config
                .spill_offset
                .checked_add(slot.offset())
                .ok_or(CompileError::SpillFrameTooLarge(slot))?;
            Ok(RecoveryScalar::spill(offset, 0, bits))
        }
        Some(Location::Vector(_)) => Err(CompileError::UnsupportedType(ty)),
        None => Err(ctx.emitter.missing_location(value)),
    }
}
