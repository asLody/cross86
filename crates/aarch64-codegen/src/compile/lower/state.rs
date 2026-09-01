use alloc::vec::Vec;

use aarch64_asm::{CodeWriter, encode as enc, imm, jit};
use aarch64_ir::{InstId, Opcode, StateSlot, Type, ValueId};

use crate::{Gpr, GprClass, RegisterSet, VectorClass, VectorRegister};

use super::super::allocation::{Location, SpillSlot};
use super::super::{CompileError, StateBinding, StateBindings, StateOffset};
use super::copies::ParallelCopy;
use super::integer::{
    AluOp, Operand, Width, emit_binary, emit_constant, emit_move as emit_gpr_move, emit_spill_load,
    emit_spill_store, immediate, width,
};
use super::vector;
use super::{Emitter, LowerCtx};

pub(super) fn read_batch<B: StateBindings>(
    emitter: &mut Emitter<'_, '_>,
    bindings: &B,
    reads: &[(usize, InstId)],
) -> Result<(), CompileError> {
    let mut copies = ParallelCopy::new();
    for &(position, inst) in reads {
        emitter.enter_instruction(position, inst);
        let instruction = emitter
            .superblock
            .instruction(inst)
            .ok_or(CompileError::InvalidInstruction(inst))?;
        let result = emitter
            .superblock
            .result_id(inst, 0)
            .ok_or(CompileError::InvalidInstruction(inst))?;
        let ty = emitter
            .superblock
            .value(result)
            .map(|value| value.ty())
            .ok_or(CompileError::InvalidValue(result))?;
        let slot =
            StateSlot::decode(instruction.aux()).ok_or(CompileError::InvalidInstruction(inst))?;
        let destination = emitter
            .location(result)
            .ok_or_else(|| emitter.missing_location(result))?;
        match ty {
            Type::V128 => match vector_binding(bindings, slot, ty)? {
                StateBinding::Register(source) => {
                    copies.push_location(Location::Vector(source), destination, ty);
                }
                StateBinding::Memory(_) => load_entry(emitter, bindings, destination, slot, ty)?,
            },
            _ => match gpr_binding(bindings, slot, ty)? {
                StateBinding::Register(source) => {
                    copies.push_location(Location::Gpr(source), destination, ty);
                }
                StateBinding::Memory(_) => load_entry(emitter, bindings, destination, slot, ty)?,
            },
        }
    }
    copies.emit(emitter)?;
    emitter.enter_terminator();
    Ok(())
}

pub(super) fn write_batch<B: StateBindings>(
    emitter: &mut Emitter<'_, '_>,
    bindings: &B,
    writes: &[(usize, InstId)],
) -> Result<(), CompileError> {
    let mut vector_stores = Vec::new();
    let mut zero_status = VectorZeroEdits::default();
    for &(position, inst) in writes {
        emitter.enter_instruction(position, inst);
        let instruction = emitter
            .superblock
            .instruction(inst)
            .ok_or(CompileError::InvalidInstruction(inst))?;
        let value = *emitter
            .superblock
            .operands(inst)
            .and_then(|operands| operands.first())
            .ok_or(CompileError::InvalidInstruction(inst))?;
        let ty = emitter
            .superblock
            .value(value)
            .map(|record| record.ty())
            .ok_or(CompileError::InvalidValue(value))?;
        let slot =
            StateSlot::decode(instruction.aux()).ok_or(CompileError::InvalidInstruction(inst))?;
        if slot == StateSlot::Flags || ty == Type::Flags {
            return Err(CompileError::UnsupportedType(ty));
        }
        match ty {
            Type::V128 => match vector_binding(bindings, slot, ty)? {
                StateBinding::Register(destination) => {
                    emit_vector_store_run(emitter, &mut vector_stores)?;
                    let source = resolve_vector_source(emitter, value)?;
                    let source = load_vector_source(emitter, source, RegisterSet::EMPTY)?;
                    vector::emit_move(&mut emitter.writer, destination, source)?;
                }
                StateBinding::Memory(offset) => {
                    queue_vector_write(
                        emitter,
                        bindings,
                        slot,
                        value,
                        offset,
                        &mut vector_stores,
                        &mut zero_status,
                    )?;
                }
            },
            _ => {
                emit_vector_store_run(emitter, &mut vector_stores)?;
                match gpr_binding(bindings, slot, ty)? {
                    StateBinding::Register(destination) => {
                        write_gpr_register(emitter, value, ty, destination)?;
                    }
                    StateBinding::Memory(offset) => {
                        publish(emitter, value, ty, offset, emitter.config.gprs.scratch)?
                    }
                }
            }
        }
    }
    emit_vector_store_run(emitter, &mut vector_stores)?;
    zero_status.emit(emitter)?;
    emitter.enter_terminator();
    Ok(())
}

pub(super) fn write_exit_state<B: StateBindings>(
    emitter: &mut Emitter<'_, '_>,
    bindings: &B,
    block: aarch64_ir::BlockId,
) -> Result<(), CompileError> {
    let superblock = emitter.superblock;
    let mut vector_stores = Vec::new();
    let mut zero_status = VectorZeroEdits::default();
    for &write in superblock.exit_state(block) {
        let value = write.value();
        let ty = emitter
            .superblock
            .value(value)
            .map(|value| value.ty())
            .ok_or(CompileError::InvalidValue(value))?;
        match ty {
            Type::V128 => match vector_binding(bindings, write.slot(), ty)? {
                StateBinding::Register(_) => {
                    emit_vector_store_run(emitter, &mut vector_stores)?;
                }
                StateBinding::Memory(offset) => {
                    queue_vector_write(
                        emitter,
                        bindings,
                        write.slot(),
                        value,
                        offset,
                        &mut vector_stores,
                        &mut zero_status,
                    )?;
                }
            },
            _ => {
                emit_vector_store_run(emitter, &mut vector_stores)?;
                if let StateBinding::Memory(offset) = gpr_binding(bindings, write.slot(), ty)? {
                    publish(emitter, value, ty, offset, emitter.config.gprs.scratch)?;
                }
            }
        }
    }
    emit_vector_store_run(emitter, &mut vector_stores)?;
    zero_status.emit(emitter)?;

    let mut copies = ParallelCopy::new();
    for &write in superblock.exit_state(block) {
        let value = write.value();
        let ty = emitter
            .superblock
            .value(value)
            .map(|value| value.ty())
            .ok_or(CompileError::InvalidValue(value))?;
        match ty {
            Type::V128 => {
                if let StateBinding::Register(register) =
                    vector_binding(bindings, write.slot(), ty)?
                {
                    copies.push(emitter, Location::Vector(register), value)?;
                }
            }
            _ => {
                if let StateBinding::Register(register) = gpr_binding(bindings, write.slot(), ty)? {
                    copies.push(emitter, Location::Gpr(register), value)?;
                }
            }
        }
    }
    copies.emit(emitter)
}

pub(super) fn write_branch_flags(
    emitter: &mut Emitter<'_, '_>,
    block: aarch64_ir::BlockId,
    taken: bool,
) -> Result<(), CompileError> {
    if write_flag_expressions(emitter, block, taken)? {
        return Ok(());
    }

    let mut copies = ParallelCopy::new();
    let mut expression_lhs = None;
    let mut xor_af = false;
    let mut arithmetic_pf = None;
    for (flag, source) in emitter.superblock.branch_flags(block, taken) {
        let destination = if flag == aarch64_ir::FlagMask::PF {
            emitter.config.flags().pf()
        } else if flag == aarch64_ir::FlagMask::AF {
            emitter.config.flags().af()
        } else {
            return Err(CompileError::InvalidBlock(block));
        };
        match source {
            aarch64_ir::FlagValue::Value(value) => {
                copies.push(emitter, Location::Gpr(destination), value)?;
            }
            aarch64_ir::FlagValue::Xor { lhs, rhs }
                if flag == aarch64_ir::FlagMask::AF && !xor_af =>
            {
                set_expression_lhs(&mut expression_lhs, lhs, block)?;
                copies.push(emitter, Location::Gpr(destination), rhs)?;
                xor_af = true;
            }
            aarch64_ir::FlagValue::Arithmetic {
                operation,
                lhs,
                rhs,
            } if flag == aarch64_ir::FlagMask::PF && arithmetic_pf.is_none() => {
                set_expression_lhs(&mut expression_lhs, lhs, block)?;
                copies.push(emitter, Location::Gpr(destination), rhs)?;
                arithmetic_pf = Some(operation);
            }
            aarch64_ir::FlagValue::Xor { .. } => {
                return Err(CompileError::InvalidBlock(block));
            }
            aarch64_ir::FlagValue::Arithmetic { .. } => {
                return Err(CompileError::InvalidBlock(block));
            }
        }
    }
    if let Some(lhs) = expression_lhs {
        copies.push(emitter, Location::Gpr(emitter.config.result), lhs)?;
    }
    copies.emit(emitter)?;
    if xor_af {
        let result = emitter.config.result;
        let af = emitter.config.flags().af();
        jit!(&mut emitter.writer; eor X(af.index()), X(result.index()), X(af.index()))?;
    }
    if let Some(operation) = arithmetic_pf {
        let result = emitter.config.result;
        let pf = emitter.config.flags().pf();
        match operation {
            aarch64_ir::FlagArithmetic::Add => {
                jit!(&mut emitter.writer; add X(pf.index()), X(result.index()), X(pf.index()))?;
            }
            aarch64_ir::FlagArithmetic::Sub => {
                jit!(&mut emitter.writer; sub X(pf.index()), X(result.index()), X(pf.index()))?;
            }
        }
    }
    Ok(())
}

fn write_flag_expressions(
    emitter: &mut Emitter<'_, '_>,
    block: aarch64_ir::BlockId,
    taken: bool,
) -> Result<bool, CompileError> {
    let mut writes = [None, None];
    for (flag, source) in emitter.superblock.branch_flags(block, taken) {
        let (index, destination) = if flag == aarch64_ir::FlagMask::PF {
            (0, emitter.config.flags().pf())
        } else if flag == aarch64_ir::FlagMask::AF {
            (1, emitter.config.flags().af())
        } else {
            return Ok(false);
        };
        if writes[index].is_some() {
            return Ok(false);
        }
        let Some(write) = direct_flag_write(emitter, destination, source) else {
            return Ok(false);
        };
        writes[index] = Some(write);
    }

    if writes.iter().all(Option::is_none) {
        return Ok(false);
    }
    for write in writes.into_iter().flatten().rev() {
        match write {
            DirectFlagWrite::Move {
                destination,
                source,
            } => emit_gpr_move(&mut emitter.writer, Width::X64, destination, source)?,
            DirectFlagWrite::Binary {
                operation,
                destination,
                lhs,
                rhs,
            } => emit_binary(
                &mut emitter.writer,
                operation,
                Width::X64,
                destination,
                lhs,
                rhs,
            )?,
        }
    }
    Ok(true)
}

#[derive(Copy, Clone)]
enum DirectFlagWrite {
    Move {
        destination: Gpr,
        source: Gpr,
    },
    Binary {
        operation: AluOp,
        destination: Gpr,
        lhs: Gpr,
        rhs: Operand,
    },
}

fn direct_flag_write(
    emitter: &Emitter<'_, '_>,
    destination: Gpr,
    source: aarch64_ir::FlagValue,
) -> Option<DirectFlagWrite> {
    match source {
        aarch64_ir::FlagValue::Value(value) => Some(DirectFlagWrite::Move {
            destination,
            source: direct_flag_register(emitter, value)?,
        }),
        aarch64_ir::FlagValue::Xor { lhs, rhs } => {
            direct_flag_binary(emitter, destination, AluOp::Xor, lhs, rhs)
        }
        aarch64_ir::FlagValue::Arithmetic {
            operation,
            lhs,
            rhs,
        } => direct_flag_binary(
            emitter,
            destination,
            match operation {
                aarch64_ir::FlagArithmetic::Add => AluOp::Add,
                aarch64_ir::FlagArithmetic::Sub => AluOp::Sub,
            },
            lhs,
            rhs,
        ),
    }
}

fn direct_flag_binary(
    emitter: &Emitter<'_, '_>,
    destination: Gpr,
    operation: AluOp,
    lhs: ValueId,
    rhs: ValueId,
) -> Option<DirectFlagWrite> {
    let lhs = direct_flag_register(emitter, lhs)?;
    let (operation, rhs) = match immediate(emitter.superblock, rhs)
        .and_then(|value| operation.select_immediate(Width::X64, value))
    {
        Some((operation, immediate)) => (operation, Operand::Immediate(immediate)),
        None => (
            operation,
            Operand::Register(direct_flag_register(emitter, rhs)?),
        ),
    };
    let flags = emitter.config.flags();
    let rhs_register = match rhs {
        Operand::Register(register) => Some(register),
        Operand::Immediate(_) => None,
    };
    let sources = [Some(lhs), rhs_register];
    if sources
        .into_iter()
        .flatten()
        .any(|source| source == flags.pf() || source == flags.af())
    {
        return None;
    }
    Some(DirectFlagWrite::Binary {
        operation,
        destination,
        lhs,
        rhs,
    })
}

fn direct_flag_register(emitter: &Emitter<'_, '_>, value: ValueId) -> Option<Gpr> {
    match emitter.location(emitter.storage(value)) {
        Some(Location::Gpr(register)) => Some(register),
        Some(Location::Vector(_) | Location::Spill(_)) | None => None,
    }
}

fn set_expression_lhs(
    current: &mut Option<ValueId>,
    value: ValueId,
    block: aarch64_ir::BlockId,
) -> Result<(), CompileError> {
    match *current {
        Some(existing) if existing != value => Err(CompileError::InvalidBlock(block)),
        Some(_) => Ok(()),
        None => {
            *current = Some(value);
            Ok(())
        }
    }
}

pub(super) fn load_entry<B: StateBindings>(
    emitter: &mut Emitter<'_, '_>,
    bindings: &B,
    location: Location,
    slot: StateSlot,
    ty: Type,
) -> Result<(), CompileError> {
    if slot == StateSlot::Flags || ty == Type::Flags {
        return Err(CompileError::UnsupportedType(ty));
    }

    match (ty, location) {
        (Type::V128, Location::Vector(register)) => {
            let StateBinding::Memory(offset) = vector_binding(bindings, slot, ty)? else {
                return Err(CompileError::InvalidStateRegisters);
            };
            load_vector_value(
                &mut emitter.writer,
                emitter.config.state_base,
                offset,
                register,
                bindings.vector_zero_status(slot),
                emitter.config.gprs.scratch,
            )
        }
        (Type::V128, Location::Spill(spill)) => {
            let StateBinding::Memory(offset) = vector_binding(bindings, slot, ty)? else {
                return Err(CompileError::InvalidStateRegisters);
            };
            let mut scratch = emitter.config.vectors.scratch;
            let register = scratch
                .take_first()
                .ok_or_else(CompileError::insufficient_scratch)?;
            load_vector_value(
                &mut emitter.writer,
                emitter.config.state_base,
                offset,
                register,
                bindings.vector_zero_status(slot),
                emitter.config.gprs.scratch,
            )?;
            vector::emit_spill_store(
                &mut emitter.writer,
                emitter.config.spill_offset,
                register,
                spill,
            )
        }
        (Type::V128, Location::Gpr(_)) => Err(CompileError::UnsupportedType(ty)),
        (_, Location::Gpr(register)) => {
            let StateBinding::Memory(offset) = gpr_binding(bindings, slot, ty)? else {
                return Err(CompileError::InvalidStateRegisters);
            };
            load_gpr(
                &mut emitter.writer,
                emitter.config.state_base,
                offset,
                ty,
                register,
            )
        }
        (_, Location::Spill(spill)) => {
            let StateBinding::Memory(offset) = gpr_binding(bindings, slot, ty)? else {
                return Err(CompileError::InvalidStateRegisters);
            };
            let mut scratch = emitter.config.gprs.scratch;
            let register = scratch
                .take_first()
                .ok_or_else(CompileError::insufficient_scratch)?;
            load_gpr(
                &mut emitter.writer,
                emitter.config.state_base,
                offset,
                ty,
                register,
            )?;
            emit_spill_store(
                &mut emitter.writer,
                emitter.config.spill_offset,
                register,
                spill,
            )
        }
        (_, Location::Vector(_)) => Err(CompileError::UnsupportedType(ty)),
    }
}

impl LowerCtx<'_, '_, '_> {
    pub(super) fn read_state<B: StateBindings>(
        &mut self,
        bindings: &B,
        result: ValueId,
    ) -> Result<(), CompileError> {
        let ty = self
            .emitter
            .superblock
            .value(result)
            .map(|value| value.ty())
            .ok_or(CompileError::InvalidValue(result))?;
        let slot =
            StateSlot::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        match ty {
            Type::V128 => match vector_binding(bindings, slot, ty)? {
                StateBinding::Register(register) => self.copy_vector_state(result, register),
                StateBinding::Memory(offset) => {
                    self.load_vector_state(result, offset, bindings.vector_zero_status(slot))
                }
            },
            _ => match gpr_binding(bindings, slot, ty)? {
                StateBinding::Register(register) => self.copy_gpr_state(result, ty, register),
                StateBinding::Memory(offset) => self.load_gpr_state(result, ty, offset),
            },
        }
    }

    pub(super) fn write_state<B: StateBindings>(
        &mut self,
        bindings: &B,
        value: ValueId,
    ) -> Result<(), CompileError> {
        let ty = self.value_type(value)?;
        let slot =
            StateSlot::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        if slot == StateSlot::Flags || ty == Type::Flags {
            return Err(CompileError::UnsupportedType(ty));
        }

        match ty {
            Type::V128 => match vector_binding(bindings, slot, ty)? {
                StateBinding::Register(destination) => {
                    let source = self.input_vector(value)?;
                    vector::emit_move(&mut self.emitter.writer, destination, source)
                }
                StateBinding::Memory(offset) => {
                    let status = bindings.vector_zero_status(slot);
                    let zero = status.is_some() && vector_is_zero(self.emitter.superblock, value);
                    if !zero {
                        publish(
                            self.emitter,
                            value,
                            ty,
                            offset,
                            self.emitter.config.gprs.scratch,
                        )?;
                    }
                    let mut edits = VectorZeroEdits::default();
                    if let Some(status) = status {
                        edits.note(status, zero)?;
                    }
                    edits.emit(self.emitter)
                }
            },
            _ => match gpr_binding(bindings, slot, ty)? {
                StateBinding::Register(destination) => self.write_gpr_state(value, ty, destination),
                StateBinding::Memory(offset) => publish(
                    self.emitter,
                    value,
                    ty,
                    offset,
                    self.emitter.config.gprs.scratch,
                ),
            },
        }
    }

    fn write_gpr_state(
        &mut self,
        value: ValueId,
        ty: Type,
        destination: Gpr,
    ) -> Result<(), CompileError> {
        let width = width(ty)?;
        let stored = self.emitter.storage(value);
        match self.input_location(stored) {
            Some(Location::Gpr(source)) => {
                emit_gpr_move(&mut self.emitter.writer, width, destination, source)
            }
            Some(Location::Spill(spill)) => emit_spill_load(
                &mut self.emitter.writer,
                self.emitter.config.spill_offset,
                destination,
                spill,
            ),
            Some(Location::Vector(_)) => Err(CompileError::UnsupportedType(ty)),
            None => {
                let constant = immediate(self.emitter.superblock, stored)
                    .ok_or_else(|| self.emitter.missing_location(value))?;
                emit_constant(&mut self.emitter.writer, width, destination, constant)
                    .map_err(Into::into)
            }
        }
    }

    fn copy_gpr_state(
        &mut self,
        result: ValueId,
        ty: Type,
        source: Gpr,
    ) -> Result<(), CompileError> {
        match self.result_location(result) {
            Some(Location::Gpr(destination)) => {
                emit_gpr_move(&mut self.emitter.writer, width(ty)?, destination, source)
            }
            Some(Location::Spill(spill)) => emit_spill_store(
                &mut self.emitter.writer,
                self.emitter.config.spill_offset,
                source,
                spill,
            ),
            Some(Location::Vector(_)) | None => Err(CompileError::InvalidValue(result)),
        }
    }

    fn copy_vector_state(
        &mut self,
        result: ValueId,
        source: VectorRegister,
    ) -> Result<(), CompileError> {
        match self.result_location(result) {
            Some(Location::Vector(destination)) => {
                vector::emit_move(&mut self.emitter.writer, destination, source)
            }
            Some(Location::Spill(spill)) => vector::emit_spill_store(
                &mut self.emitter.writer,
                self.emitter.config.spill_offset,
                source,
                spill,
            ),
            Some(Location::Gpr(_)) | None => Err(CompileError::InvalidValue(result)),
        }
    }

    fn load_gpr_state(
        &mut self,
        result: ValueId,
        ty: Type,
        offset: StateOffset,
    ) -> Result<(), CompileError> {
        match self.result_location(result) {
            Some(Location::Gpr(register)) => load_gpr(
                &mut self.emitter.writer,
                self.emitter.config.state_base,
                offset,
                ty,
                register,
            ),
            Some(Location::Spill(slot)) => {
                let register = self.scratch.take()?;
                load_gpr(
                    &mut self.emitter.writer,
                    self.emitter.config.state_base,
                    offset,
                    ty,
                    register,
                )?;
                emit_spill_store(
                    &mut self.emitter.writer,
                    self.emitter.config.spill_offset,
                    register,
                    slot,
                )
            }
            Some(Location::Vector(_)) | None => Err(CompileError::InvalidValue(result)),
        }
    }

    fn load_vector_state(
        &mut self,
        result: ValueId,
        offset: StateOffset,
        zero_status: Option<(StateOffset, u8)>,
    ) -> Result<(), CompileError> {
        match self.result_location(result) {
            Some(Location::Vector(register)) => load_vector_value(
                &mut self.emitter.writer,
                self.emitter.config.state_base,
                offset,
                register,
                zero_status,
                self.emitter.config.gprs.scratch,
            ),
            Some(Location::Spill(slot)) => {
                let register = self.vector_scratch.take()?;
                load_vector_value(
                    &mut self.emitter.writer,
                    self.emitter.config.state_base,
                    offset,
                    register,
                    zero_status,
                    self.emitter.config.gprs.scratch,
                )?;
                vector::emit_spill_store(
                    &mut self.emitter.writer,
                    self.emitter.config.spill_offset,
                    register,
                    slot,
                )
            }
            Some(Location::Gpr(_)) | None => Err(CompileError::InvalidValue(result)),
        }
    }
}

pub(super) fn publish(
    emitter: &mut Emitter<'_, '_>,
    value: ValueId,
    ty: Type,
    offset: StateOffset,
    gpr_scratch: RegisterSet<GprClass>,
) -> Result<(), CompileError> {
    let stored = emitter.storage(value);
    let location = emitter.location(stored);
    match ty {
        Type::V128 => publish_vector(emitter, value, offset),
        _ => publish_gpr(emitter, stored, ty, location, offset, gpr_scratch),
    }
}

fn publish_gpr(
    emitter: &mut Emitter<'_, '_>,
    value: ValueId,
    ty: Type,
    location: Option<Location>,
    offset: StateOffset,
    gpr_scratch: RegisterSet<GprClass>,
) -> Result<(), CompileError> {
    let source = match location {
        Some(Location::Gpr(register)) => register,
        Some(Location::Spill(slot)) => {
            let mut scratch = gpr_scratch;
            let register = scratch
                .take_first()
                .ok_or_else(CompileError::insufficient_scratch)?;
            emit_spill_load(
                &mut emitter.writer,
                emitter.config.spill_offset,
                register,
                slot,
            )?;
            register
        }
        Some(Location::Vector(_)) => return Err(CompileError::UnsupportedType(ty)),
        None => {
            let constant = immediate(emitter.superblock, value)
                .ok_or_else(|| emitter.missing_location(value))?;
            let mut scratch = gpr_scratch;
            let register = scratch
                .take_first()
                .ok_or_else(CompileError::insufficient_scratch)?;
            emit_constant(&mut emitter.writer, gpr_width(ty)?, register, constant)?;
            register
        }
    };
    store_gpr(
        &mut emitter.writer,
        emitter.config.state_base,
        offset,
        ty,
        source,
    )
}

#[derive(Copy, Clone)]
enum VectorSource {
    Register(VectorRegister),
    Spill(SpillSlot),
}

#[derive(Copy, Clone)]
struct VectorStore {
    offset: StateOffset,
    source: VectorSource,
}

#[derive(Default)]
struct VectorZeroEdits {
    offset: Option<StateOffset>,
    set: u32,
    clear: u32,
}

impl VectorZeroEdits {
    fn note(&mut self, status: (StateOffset, u8), zero: bool) -> Result<(), CompileError> {
        let (offset, bit) = status;
        if bit >= 16 || self.offset.is_some_and(|current| current != offset) {
            return Err(CompileError::InvalidStateRegisters);
        }
        self.offset = Some(offset);
        let bit = 1_u32 << bit;
        if zero {
            self.set |= bit;
            self.clear &= !bit;
        } else {
            self.clear |= bit;
            self.set &= !bit;
        }
        Ok(())
    }

    fn emit(&self, emitter: &mut Emitter<'_, '_>) -> Result<(), CompileError> {
        let Some(offset) = self.offset else {
            return Ok(());
        };
        let register = emitter
            .config
            .gprs
            .scratch
            .iter()
            .next()
            .ok_or_else(CompileError::insufficient_scratch)?;
        if self.set == 0xffff && self.clear == 0 {
            emit_constant(&mut emitter.writer, Width::W32, register, 0xffff)?;
            return store_gpr(
                &mut emitter.writer,
                emitter.config.state_base,
                offset,
                Type::I32,
                register,
            );
        }
        load_gpr(
            &mut emitter.writer,
            emitter.config.state_base,
            offset,
            Type::I32,
            register,
        )?;
        let keep = !self.clear;
        if self.clear != 0 && imm::encode_logical_imm_32(keep).is_some() {
            jit!(&mut emitter.writer; and W(register.index()), W(register.index()), #(i64::from(keep)))?;
        } else {
            for bit in set_bits(self.clear) {
                let value = i64::from(1_u32 << bit);
                jit!(&mut emitter.writer; bic W(register.index()), W(register.index()), #value)?;
            }
        }
        if self.set != 0 && imm::encode_logical_imm_32(self.set).is_some() {
            jit!(&mut emitter.writer; orr W(register.index()), W(register.index()), #(i64::from(self.set)))?;
        } else {
            for bit in set_bits(self.set) {
                let value = i64::from(1_u32 << bit);
                jit!(&mut emitter.writer; orr W(register.index()), W(register.index()), #value)?;
            }
        }
        store_gpr(
            &mut emitter.writer,
            emitter.config.state_base,
            offset,
            Type::I32,
            register,
        )
    }
}

fn set_bits(mut bits: u32) -> impl Iterator<Item = u32> {
    core::iter::from_fn(move || {
        if bits == 0 {
            return None;
        }
        let bit = bits.trailing_zeros();
        bits &= !(1 << bit);
        Some(bit)
    })
}

fn vector_is_zero(superblock: &aarch64_ir::SuperBlock, value: ValueId) -> bool {
    let value = superblock.resolve_alias(value).unwrap_or(value);
    let Some((inst, 0)) = superblock.defining_instruction(value) else {
        return false;
    };
    superblock
        .instruction(inst)
        .is_some_and(|instruction| instruction.opcode() == Opcode::VectorZero)
}

fn queue_vector_write<B: StateBindings>(
    emitter: &Emitter<'_, '_>,
    bindings: &B,
    slot: StateSlot,
    value: ValueId,
    offset: StateOffset,
    stores: &mut Vec<VectorStore>,
    zero_status: &mut VectorZeroEdits,
) -> Result<(), CompileError> {
    if let Some(status) = bindings.vector_zero_status(slot) {
        let zero = vector_is_zero(emitter.superblock, value);
        zero_status.note(status, zero)?;
        if zero {
            return Ok(());
        }
    }
    let source = resolve_vector_source(emitter, value)?;
    stores.push(VectorStore { offset, source });
    Ok(())
}

/// Classifies the exit/batch store source without emitting any code. Spilled
/// values keep their slot identity so the store run can place each reload
/// immediately before the store that consumes it; resolving eagerly into a
/// scratch register here would let a later reload of the same scratch
/// register clobber an earlier, not-yet-stored value.
fn resolve_vector_source(
    emitter: &Emitter<'_, '_>,
    value: ValueId,
) -> Result<VectorSource, CompileError> {
    let stored = emitter.storage(value);
    match emitter.location(stored) {
        Some(Location::Vector(register)) => Ok(VectorSource::Register(register)),
        Some(Location::Spill(slot)) => Ok(VectorSource::Spill(slot)),
        Some(Location::Gpr(_)) | None => Err(CompileError::InvalidValue(value)),
    }
}

/// Returns the register used by a vector store, reloading a spilled source
/// immediately before its consumer. `reserved` excludes the scratch already
/// holding the paired value so one store run can fuse two spills into `stp`.
/// Allocated and fixed-home registers never overlap the scratch bank.
fn load_vector_source(
    emitter: &mut Emitter<'_, '_>,
    source: VectorSource,
    reserved: RegisterSet<VectorClass>,
) -> Result<VectorRegister, CompileError> {
    match source {
        VectorSource::Register(register) => Ok(register),
        VectorSource::Spill(slot) => {
            let mut scratch = emitter.config.vectors.scratch.difference(reserved);
            let register = scratch
                .take_first()
                .ok_or_else(CompileError::insufficient_scratch)?;
            vector::emit_spill_load(
                &mut emitter.writer,
                emitter.config.spill_offset,
                register,
                slot,
            )?;
            Ok(register)
        }
    }
}

fn write_gpr_register(
    emitter: &mut Emitter<'_, '_>,
    value: ValueId,
    ty: Type,
    destination: Gpr,
) -> Result<(), CompileError> {
    let width = width(ty)?;
    let stored = emitter.storage(value);
    match emitter.location(stored) {
        Some(Location::Gpr(source)) => {
            emit_gpr_move(&mut emitter.writer, width, destination, source)
        }
        Some(Location::Spill(spill)) => emit_spill_load(
            &mut emitter.writer,
            emitter.config.spill_offset,
            destination,
            spill,
        ),
        Some(Location::Vector(_)) => Err(CompileError::UnsupportedType(ty)),
        None => {
            let constant = immediate(emitter.superblock, stored)
                .ok_or_else(|| emitter.missing_location(value))?;
            emit_constant(&mut emitter.writer, width, destination, constant).map_err(Into::into)
        }
    }
}

fn simd_stp_offset_ok(byte_offset: u32) -> bool {
    byte_offset % 16 == 0 && byte_offset / 16 <= 63
}

fn emit_vector_store_run(
    emitter: &mut Emitter<'_, '_>,
    stores: &mut Vec<VectorStore>,
) -> Result<(), CompileError> {
    if stores.is_empty() {
        return Ok(());
    }
    stores.sort_by_key(|store| store.offset.get());
    let base = emitter.config.state_base;
    let mut index = 0;
    while index < stores.len() {
        let first = stores[index];
        let pair = stores.get(index + 1).copied().filter(|next| {
            next.offset
                .get()
                .checked_sub(first.offset.get())
                .is_some_and(|delta| delta == 16)
        });
        if let Some(second) = pair {
            if simd_stp_offset_ok(first.offset.get()) {
                let (left, right) = load_vector_pair(emitter, first.source, second.source)?;
                let offset = i64::from(first.offset.get());
                jit!(&mut emitter.writer;
                    stp Q(left.index()), Q(right.index()), [X(base.index()), #offset]
                )?;
                index += 2;
                continue;
            }
            let remaining = stores.len() - index;
            if remaining >= 4 {
                let tmp = emitter
                    .config
                    .gprs
                    .scratch
                    .iter()
                    .next()
                    .ok_or_else(CompileError::insufficient_scratch)?;
                add_state_base(&mut emitter.writer, tmp, base, first.offset.get())?;
                let origin = first.offset.get();
                while index + 1 < stores.len() {
                    let left = stores[index];
                    let right = stores[index + 1];
                    let relative = match left.offset.get().checked_sub(origin) {
                        Some(offset) if simd_stp_offset_ok(offset) => offset,
                        _ => break,
                    };
                    if right.offset.get().checked_sub(left.offset.get()) != Some(16) {
                        break;
                    }
                    let (left, right) = load_vector_pair(emitter, left.source, right.source)?;
                    let offset = i64::from(relative);
                    jit!(&mut emitter.writer;
                        stp Q(left.index()), Q(right.index()), [X(tmp.index()), #offset]
                    )?;
                    index += 2;
                }
                continue;
            }
        }
        let source = load_vector_source(emitter, first.source, RegisterSet::EMPTY)?;
        store_vector(&mut emitter.writer, base, first.offset, source)?;
        index += 1;
    }
    stores.clear();
    Ok(())
}

/// Resolves both sources of a store pair into distinct registers. Two spilled
/// sources take two different scratch registers; anything else needs at most
/// one scratch reload.
fn load_vector_pair(
    emitter: &mut Emitter<'_, '_>,
    left: VectorSource,
    right: VectorSource,
) -> Result<(VectorRegister, VectorRegister), CompileError> {
    let left_register = load_vector_source(emitter, left, RegisterSet::EMPTY)?;
    let reserved = match left {
        VectorSource::Spill(_) => RegisterSet::EMPTY.with(left_register),
        VectorSource::Register(_) => RegisterSet::EMPTY,
    };
    let right_register = load_vector_source(emitter, right, reserved)?;
    Ok((left_register, right_register))
}

fn add_state_base(
    writer: &mut CodeWriter<'_>,
    dst: Gpr,
    base: Gpr,
    offset: u32,
) -> Result<(), CompileError> {
    if offset <= 4_095 {
        let offset = i64::from(offset);
        jit!(writer; add X(dst.index()), X(base.index()), #offset)?;
        return Ok(());
    }
    emit_constant(writer, Width::X64, dst, i64::from(offset))?;
    jit!(writer; add X(dst.index()), X(base.index()), X(dst.index()))?;
    Ok(())
}

fn publish_vector(
    emitter: &mut Emitter<'_, '_>,
    value: ValueId,
    offset: StateOffset,
) -> Result<(), CompileError> {
    let source = resolve_vector_source(emitter, value)?;
    let source = load_vector_source(emitter, source, RegisterSet::EMPTY)?;
    store_vector(
        &mut emitter.writer,
        emitter.config.state_base,
        offset,
        source,
    )
}

pub(super) fn gpr_binding<B: StateBindings>(
    bindings: &B,
    slot: StateSlot,
    ty: Type,
) -> Result<StateBinding<Gpr>, CompileError> {
    bindings
        .gpr(slot, ty)
        .ok_or(CompileError::MissingStateBinding { slot, ty })
}

pub(super) fn vector_binding<B: StateBindings>(
    bindings: &B,
    slot: StateSlot,
    ty: Type,
) -> Result<StateBinding<VectorRegister>, CompileError> {
    bindings
        .vector(slot, ty)
        .ok_or(CompileError::MissingStateBinding { slot, ty })
}

fn load_gpr(
    writer: &mut CodeWriter<'_>,
    base: Gpr,
    offset: StateOffset,
    ty: Type,
    dst: Gpr,
) -> Result<(), CompileError> {
    let offset = state_offset(offset, ty)?;
    match scalar_state_bytes(ty)? {
        1 => jit!(writer; ldrb W(dst.index()), [X(base.index()), #offset])?,
        2 => jit!(writer; ldrh W(dst.index()), [X(base.index()), #offset])?,
        4 => jit!(writer; ldr W(dst.index()), [X(base.index()), #offset])?,
        8 => jit!(writer; ldr X(dst.index()), [X(base.index()), #offset])?,
        _ => unreachable!("scalar guest state is at most eight bytes"),
    }
    Ok(())
}

fn store_gpr(
    writer: &mut CodeWriter<'_>,
    base: Gpr,
    offset: StateOffset,
    ty: Type,
    source: Gpr,
) -> Result<(), CompileError> {
    let offset = state_offset(offset, ty)?;
    match scalar_state_bytes(ty)? {
        1 => jit!(writer; strb W(source.index()), [X(base.index()), #offset])?,
        2 => jit!(writer; strh W(source.index()), [X(base.index()), #offset])?,
        4 => jit!(writer; str W(source.index()), [X(base.index()), #offset])?,
        8 => jit!(writer; str X(source.index()), [X(base.index()), #offset])?,
        _ => unreachable!("scalar guest state is at most eight bytes"),
    }
    Ok(())
}

fn load_vector_value(
    writer: &mut CodeWriter<'_>,
    base: Gpr,
    offset: StateOffset,
    dst: VectorRegister,
    zero_status: Option<(StateOffset, u8)>,
    mut gpr_scratch: RegisterSet<GprClass>,
) -> Result<(), CompileError> {
    load_vector(writer, base, offset, dst)?;
    let Some((status_offset, bit)) = zero_status else {
        return Ok(());
    };
    if bit >= 16 {
        return Err(CompileError::InvalidStateRegisters);
    }
    let status = gpr_scratch
        .take_first()
        .ok_or_else(CompileError::insufficient_scratch)?;
    load_gpr(writer, base, status_offset, Type::I32, status)?;
    writer.emit_word(enc::tbz(0, u32::from(bit), status.index().into(), 2))?;
    jit!(writer; eor V(dst.index()).b16, V(dst.index()).b16, V(dst.index()).b16)?;
    Ok(())
}

fn load_vector(
    writer: &mut CodeWriter<'_>,
    base: Gpr,
    offset: StateOffset,
    dst: VectorRegister,
) -> Result<(), CompileError> {
    let offset = state_offset(offset, Type::V128)?;
    jit!(writer; ldr Q(dst.index()), [X(base.index()), #offset])?;
    Ok(())
}

fn store_vector(
    writer: &mut CodeWriter<'_>,
    base: Gpr,
    offset: StateOffset,
    source: VectorRegister,
) -> Result<(), CompileError> {
    let offset = state_offset(offset, Type::V128)?;
    jit!(writer; str Q(source.index()), [X(base.index()), #offset])?;
    Ok(())
}

fn state_offset(offset: StateOffset, ty: Type) -> Result<i64, CompileError> {
    let bytes = if ty == Type::V128 {
        16
    } else {
        scalar_state_bytes(ty)?
    };
    let offset_value = offset.get();
    if offset_value % bytes == 0 && offset_value / bytes <= 4_095 {
        Ok(i64::from(offset_value))
    } else {
        Err(CompileError::StateOffsetOutOfRange { offset, ty })
    }
}

fn scalar_state_bytes(ty: Type) -> Result<u32, CompileError> {
    match ty {
        Type::I8 => Ok(1),
        Type::I16 => Ok(2),
        Type::I32 | Type::F32 | Type::Flags | Type::Address32 => Ok(4),
        Type::I64 | Type::F64 | Type::Address64 => Ok(8),
        _ => Err(CompileError::UnsupportedType(ty)),
    }
}

fn gpr_width(ty: Type) -> Result<Width, CompileError> {
    if ty == Type::Flags {
        Ok(Width::W32)
    } else {
        width(ty)
    }
}
