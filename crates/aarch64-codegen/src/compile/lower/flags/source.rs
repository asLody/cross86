use aarch64_ir::{Type, ValueId};

use crate::Gpr;

use super::super::super::CompileError;
use super::super::super::allocation::Location;
use super::super::super::selection::BitSlice;
use super::super::integer::{Width, emit_constant, emit_spill_load, immediate};
use super::FlagEmitter;
use super::encode::emit_extract;

impl FlagEmitter<'_, '_, '_> {
    pub(super) fn input(&mut self, value: ValueId, width: Width) -> Result<Gpr, CompileError> {
        let value = self.emitter.storage(value);
        let ty = self
            .emitter
            .superblock
            .value(value)
            .map(|record| record.ty())
            .ok_or(CompileError::InvalidValue(value))?;
        match self.emitter.location(value) {
            Some(Location::Gpr(register)) => Ok(register),
            Some(Location::Spill(slot)) => {
                let register = self.scratch.take()?;
                emit_spill_load(
                    &mut self.emitter.writer,
                    self.emitter.config.spill_offset,
                    register,
                    slot,
                )?;
                Ok(register)
            }
            Some(Location::Vector(_)) => Err(CompileError::UnsupportedType(ty)),
            None => match immediate(self.emitter.superblock, value) {
                Some(value) => self.constant(width, value),
                None => self.rematerialize(value, width),
            },
        }
    }

    fn rematerialize(&mut self, value: ValueId, width: Width) -> Result<Gpr, CompileError> {
        let slice = BitSlice::resolve(self.emitter.superblock, value)?;
        if slice.value() == value {
            return Err(self.emitter.missing_location(value));
        }

        let source = slice.value();
        if let Some(value) = immediate(self.emitter.superblock, source) {
            let mask = !0_u64 >> (64 - slice.bits());
            let value = ((value as u64 >> slice.lsb()) & mask) as i64;
            return self.constant(width, value);
        }

        let (register, extract, writable) = match self.emitter.location(source) {
            Some(Location::Gpr(register)) => {
                let extract = slice.lsb() != 0 || slice.bits() < width.bits();
                (register, extract, false)
            }
            Some(Location::Spill(slot)) => {
                let register = self.scratch.take()?;
                emit_spill_load(
                    &mut self.emitter.writer,
                    self.emitter.config.spill_offset,
                    register,
                    slot,
                )?;
                (register, true, true)
            }
            Some(Location::Vector(_)) => return Err(CompileError::UnsupportedType(Type::V128)),
            None => return Err(self.emitter.missing_location(source)),
        };
        if !extract {
            return Ok(register);
        }
        let destination = if writable {
            register
        } else {
            self.scratch.take()?
        };
        emit_extract(
            &mut self.emitter.writer,
            destination,
            register,
            slice.lsb(),
            slice.bits(),
        )?;
        Ok(destination)
    }

    pub(super) fn constant(&mut self, width: Width, value: i64) -> Result<Gpr, CompileError> {
        let register = self.scratch.take()?;
        emit_constant(&mut self.emitter.writer, width, register, value)?;
        Ok(register)
    }
}
