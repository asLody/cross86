use alloc::{vec, vec::Vec};

use aarch64_asm::CodeWriter;
use aarch64_ir::{Type, ValueId};

use crate::{Gpr, GprClass, Register, RegisterClass, RegisterSet, VectorClass};

use super::super::CompileError;
use super::super::allocation::Location;
use super::super::selection::uses_vector_register;
use super::Emitter;
use super::integer::{
    Width, emit_constant, emit_move, emit_spill_load, emit_spill_store, immediate, width,
};
use super::vector;

#[derive(Clone)]
pub(super) struct ParallelCopy {
    moves: Vec<Move>,
}

impl ParallelCopy {
    pub(super) fn new() -> Self {
        Self { moves: Vec::new() }
    }

    pub(super) fn push(
        &mut self,
        emitter: &Emitter<'_, '_>,
        destination: Location,
        value: ValueId,
    ) -> Result<(), CompileError> {
        let superblock = emitter.superblock;
        let ty = superblock
            .value(value)
            .map(|record| record.ty())
            .ok_or(CompileError::InvalidValue(value))?;
        let stored = emitter.storage(value);
        let source = match emitter.location(stored) {
            Some(location) => Source::Location(location),
            None => immediate(superblock, stored)
                .map(Source::Immediate)
                .ok_or_else(|| {
                    let error = emitter.missing_location(value);
                    match emitter.point.block() {
                        Some(block) => error.at(super::LoweringSite::Terminator(block)),
                        None => error,
                    }
                })?,
        };
        if source == Source::Location(destination) {
            return Ok(());
        }
        self.moves.push(Move {
            destination,
            source,
            ty,
        });
        Ok(())
    }

    pub(super) fn push_location(&mut self, source: Location, destination: Location, ty: Type) {
        if source != destination {
            self.moves.push(Move {
                destination,
                source: Source::Location(source),
                ty,
            });
        }
    }

    pub(super) fn gpr_sources(&self) -> RegisterSet<GprClass> {
        self.moves
            .iter()
            .filter_map(|movement| match movement.source {
                Source::Location(Location::Gpr(register)) => Some(register),
                Source::Immediate(_)
                | Source::Location(Location::Vector(_) | Location::Spill(_)) => None,
            })
            .fold(RegisterSet::EMPTY, RegisterSet::with)
    }

    pub(super) fn writes_gpr(&self, register: Gpr) -> bool {
        self.moves
            .iter()
            .any(|movement| movement.destination == Location::Gpr(register))
    }

    pub(super) fn emit(self, emitter: &mut Emitter<'_, '_>) -> Result<(), CompileError> {
        let scratch = emitter.config.gprs.scratch.with(emitter.config.result);
        self.emit_with_gpr_scratch(emitter, scratch)
    }

    pub(super) fn emit_with_gpr_scratch(
        self,
        emitter: &mut Emitter<'_, '_>,
        gpr_scratch: RegisterSet<GprClass>,
    ) -> Result<(), CompileError> {
        if self.moves.is_empty() {
            return Ok(());
        }
        let config = emitter.config;
        let mut gpr_moves = Vec::with_capacity(self.moves.len());
        let mut vector_moves = Vec::new();
        for movement in self.moves {
            if uses_vector_register(movement.ty) {
                vector_moves.push(movement);
            } else {
                gpr_moves.push(movement);
            }
        }
        GprCopyEmitter::new(gpr_moves, emitter, gpr_scratch)?.run()?;
        CopyEmitter::<VectorClass>::new(
            vector_moves,
            &mut emitter.writer,
            config.spill_offset,
            config.vectors.scratch,
        )
        .run()
    }
}

pub(super) fn emit_sequential_move(
    emitter: &mut Emitter<'_, '_>,
    source: Location,
    destination: Location,
    ty: Type,
) -> Result<(), CompileError> {
    emit_sequential_move_to_writer(&mut emitter.writer, emitter.config, source, destination, ty)
}

fn emit_sequential_move_to_writer(
    writer: &mut CodeWriter<'_>,
    config: crate::compile::CompileConfig,
    source: Location,
    destination: Location,
    ty: Type,
) -> Result<(), CompileError> {
    if source == destination {
        return Ok(());
    }
    let spill_offset = config.spill_offset;
    if uses_vector_register(ty) {
        match (source, destination) {
            (Location::Vector(src), Location::Vector(dst)) => vector::emit_move(writer, dst, src),
            (Location::Vector(src), Location::Spill(dst)) => {
                vector::emit_spill_store(writer, spill_offset, src, dst)
            }
            (Location::Spill(src), Location::Vector(dst)) => {
                vector::emit_spill_load(writer, spill_offset, dst, src)
            }
            (Location::Spill(src), Location::Spill(dst)) => {
                let temp = config
                    .vectors
                    .scratch
                    .first()
                    .ok_or_else(CompileError::insufficient_scratch)?;
                vector::emit_spill_load(writer, spill_offset, temp, src)?;
                vector::emit_spill_store(writer, spill_offset, temp, dst)
            }
            _ => Err(CompileError::UnsupportedType(ty)),
        }
    } else {
        match (source, destination) {
            (Location::Gpr(src), Location::Gpr(dst)) => emit_move(writer, gpr_width(ty)?, dst, src),
            (Location::Gpr(src), Location::Spill(dst)) => {
                emit_spill_store(writer, spill_offset, src, dst)
            }
            (Location::Spill(src), Location::Gpr(dst)) => {
                emit_spill_load(writer, spill_offset, dst, src)
            }
            (Location::Spill(src), Location::Spill(dst)) => {
                let temp = config
                    .gprs
                    .scratch
                    .with(config.result)
                    .first()
                    .ok_or_else(CompileError::insufficient_scratch)?;
                emit_spill_load(writer, spill_offset, temp, src)?;
                emit_spill_store(writer, spill_offset, temp, dst)
            }
            _ => Err(CompileError::UnsupportedType(ty)),
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq)]
struct Move {
    destination: Location,
    source: Source,
    ty: Type,
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum Source {
    Location(Location),
    Immediate(i64),
}

struct GprCopyEmitter<'a, 'ir, 'code> {
    moves: Vec<Move>,
    order: MoveOrder,
    emitter: &'a mut Emitter<'ir, 'code>,
    scratch: CopyScratch<GprClass>,
}

impl<'a, 'ir, 'code> GprCopyEmitter<'a, 'ir, 'code> {
    fn new(
        moves: Vec<Move>,
        emitter: &'a mut Emitter<'ir, 'code>,
        scratch: RegisterSet<GprClass>,
    ) -> Result<Self, CompileError> {
        let order = MoveOrder::new(&moves);
        let scratch = CopyScratch::new(scratch, &moves);
        Ok(Self {
            moves,
            order,
            emitter,
            scratch,
        })
    }

    fn run(mut self) -> Result<(), CompileError> {
        while !self.order.is_empty() {
            if let Some(index) = self.order.take_ready() {
                let movement = self.moves[index];
                self.order.complete(index, &self.moves);
                self.emit_one(movement)?;
            } else {
                self.break_cycle()?;
            }
        }
        Ok(())
    }

    fn break_cycle(&mut self) -> Result<(), CompileError> {
        let index = self
            .order
            .first_pending()
            .ok_or_else(CompileError::insufficient_scratch)?;
        let movement = self.moves[index];
        let destination = movement.destination;
        let temporary = self.scratch.cycle()?;
        self.save_location(destination, temporary)?;
        for index in 0..self.moves.len() {
            if self.order.is_pending(index)
                && self.moves[index].source == Source::Location(destination)
            {
                self.moves[index].source = Source::Location(Location::Gpr(temporary));
                self.order.release(destination, &self.moves);
            }
        }
        Ok(())
    }

    fn emit_one(&mut self, movement: Move) -> Result<(), CompileError> {
        match movement.source {
            Source::Immediate(value) => {
                self.write_immediate(movement.destination, movement.ty, value)
            }
            Source::Location(source) => {
                self.copy_location(source, movement.destination, movement.ty)
            }
        }
    }

    fn write_immediate(
        &mut self,
        destination: Location,
        ty: Type,
        value: i64,
    ) -> Result<(), CompileError> {
        if let Location::Gpr(destination) = destination {
            return GprClass::emit_immediate(&mut self.emitter.writer, ty, destination, value);
        }
        let Location::Spill(destination) = destination else {
            return Err(CompileError::UnsupportedType(ty));
        };
        let temporary = self.scratch.work()?;
        GprClass::emit_immediate(&mut self.emitter.writer, ty, temporary, value)?;
        GprClass::emit_store(
            &mut self.emitter.writer,
            self.emitter.config.spill_offset,
            destination,
            temporary,
        )
    }

    fn copy_location(
        &mut self,
        source: Location,
        destination: Location,
        ty: Type,
    ) -> Result<(), CompileError> {
        match (GprClass::register(source), GprClass::register(destination)) {
            (Some(source), Some(destination)) => {
                GprClass::emit_move(&mut self.emitter.writer, ty, destination, source)
            }
            (Some(source), None) => {
                let Location::Spill(destination) = destination else {
                    return Err(CompileError::UnsupportedType(ty));
                };
                GprClass::emit_store(
                    &mut self.emitter.writer,
                    self.emitter.config.spill_offset,
                    destination,
                    source,
                )
            }
            (None, Some(destination)) => {
                let Location::Spill(source) = source else {
                    return Err(CompileError::UnsupportedType(ty));
                };
                GprClass::emit_load(
                    &mut self.emitter.writer,
                    self.emitter.config.spill_offset,
                    destination,
                    source,
                )
            }
            (None, None) => {
                let (Location::Spill(source), Location::Spill(destination)) = (source, destination)
                else {
                    return Err(CompileError::UnsupportedType(ty));
                };
                let temporary = self.scratch.work()?;
                GprClass::emit_load(
                    &mut self.emitter.writer,
                    self.emitter.config.spill_offset,
                    temporary,
                    source,
                )?;
                GprClass::emit_store(
                    &mut self.emitter.writer,
                    self.emitter.config.spill_offset,
                    destination,
                    temporary,
                )
            }
        }
    }

    fn save_location(&mut self, source: Location, destination: Gpr) -> Result<(), CompileError> {
        if let Location::Gpr(source) = source {
            GprClass::emit_move(&mut self.emitter.writer, Type::I64, destination, source)
        } else if let Location::Spill(source) = source {
            GprClass::emit_load(
                &mut self.emitter.writer,
                self.emitter.config.spill_offset,
                destination,
                source,
            )
        } else {
            Err(CompileError::UnsupportedType(Type::I64))
        }
    }
}

struct MoveOrder {
    pending: Vec<bool>,
    readers: Vec<usize>,
    ready: Vec<usize>,
    remaining: usize,
}

impl MoveOrder {
    fn new(moves: &[Move]) -> Self {
        let mut readers = vec![0; moves.len()];
        for movement in moves {
            visit_reads(movement.source, |source| {
                for (index, candidate) in moves.iter().enumerate() {
                    if candidate.destination == source {
                        readers[index] += 1;
                    }
                }
            });
        }
        let ready = readers
            .iter()
            .enumerate()
            .filter_map(|(index, &readers)| (readers == 0).then_some(index))
            .collect();
        Self {
            pending: vec![true; moves.len()],
            readers,
            ready,
            remaining: moves.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.remaining == 0
    }

    fn is_pending(&self, index: usize) -> bool {
        self.pending.get(index).copied().unwrap_or(false)
    }

    fn first_pending(&self) -> Option<usize> {
        self.pending.iter().position(|&pending| pending)
    }

    fn take_ready(&mut self) -> Option<usize> {
        while let Some(index) = self.ready.pop() {
            if self.is_pending(index) && self.readers[index] == 0 {
                return Some(index);
            }
        }
        None
    }

    fn complete(&mut self, index: usize, moves: &[Move]) {
        self.pending[index] = false;
        self.remaining -= 1;
        self.release_source(moves[index].source, moves);
    }

    fn release_source(&mut self, source: Source, moves: &[Move]) {
        visit_reads(source, |location| self.release(location, moves));
    }

    fn release(&mut self, location: Location, moves: &[Move]) {
        for (index, movement) in moves.iter().enumerate() {
            if self.is_pending(index)
                && movement.destination == location
                && self.readers[index] != 0
            {
                self.readers[index] -= 1;
                if self.readers[index] == 0 {
                    self.ready.push(index);
                }
            }
        }
    }
}

fn visit_reads(source: Source, mut visit: impl FnMut(Location)) {
    match source {
        Source::Location(location) => visit(location),
        Source::Immediate(_) => {}
    }
}

trait CopyClass: RegisterClass {
    const STORAGE_TYPE: Type;

    fn register(location: Location) -> Option<Register<Self>>;
    fn location(register: Register<Self>) -> Location;
    fn emit_immediate(
        writer: &mut CodeWriter<'_>,
        ty: Type,
        destination: Register<Self>,
        value: i64,
    ) -> Result<(), CompileError>;
    fn emit_move(
        writer: &mut CodeWriter<'_>,
        ty: Type,
        destination: Register<Self>,
        source: Register<Self>,
    ) -> Result<(), CompileError>;
    fn emit_load(
        writer: &mut CodeWriter<'_>,
        base_offset: u32,
        destination: Register<Self>,
        source: super::super::allocation::SpillSlot,
    ) -> Result<(), CompileError>;
    fn emit_store(
        writer: &mut CodeWriter<'_>,
        base_offset: u32,
        destination: super::super::allocation::SpillSlot,
        source: Register<Self>,
    ) -> Result<(), CompileError>;
}

impl CopyClass for GprClass {
    const STORAGE_TYPE: Type = Type::I64;

    fn register(location: Location) -> Option<Register<Self>> {
        match location {
            Location::Gpr(register) => Some(register),
            Location::Vector(_) | Location::Spill(_) => None,
        }
    }

    fn location(register: Register<Self>) -> Location {
        Location::Gpr(register)
    }

    fn emit_immediate(
        writer: &mut CodeWriter<'_>,
        ty: Type,
        destination: Register<Self>,
        value: i64,
    ) -> Result<(), CompileError> {
        emit_constant(writer, gpr_width(ty)?, destination, value)?;
        Ok(())
    }

    fn emit_move(
        writer: &mut CodeWriter<'_>,
        ty: Type,
        destination: Register<Self>,
        source: Register<Self>,
    ) -> Result<(), CompileError> {
        emit_move(writer, gpr_width(ty)?, destination, source)
    }

    fn emit_load(
        writer: &mut CodeWriter<'_>,
        base_offset: u32,
        destination: Register<Self>,
        source: super::super::allocation::SpillSlot,
    ) -> Result<(), CompileError> {
        emit_spill_load(writer, base_offset, destination, source)
    }

    fn emit_store(
        writer: &mut CodeWriter<'_>,
        base_offset: u32,
        destination: super::super::allocation::SpillSlot,
        source: Register<Self>,
    ) -> Result<(), CompileError> {
        emit_spill_store(writer, base_offset, source, destination)
    }
}

fn gpr_width(ty: Type) -> Result<Width, CompileError> {
    width(ty)
}

impl CopyClass for VectorClass {
    const STORAGE_TYPE: Type = Type::V128;

    fn register(location: Location) -> Option<Register<Self>> {
        match location {
            Location::Vector(register) => Some(register),
            Location::Gpr(_) | Location::Spill(_) => None,
        }
    }

    fn location(register: Register<Self>) -> Location {
        Location::Vector(register)
    }

    fn emit_immediate(
        _writer: &mut CodeWriter<'_>,
        ty: Type,
        _destination: Register<Self>,
        _value: i64,
    ) -> Result<(), CompileError> {
        Err(CompileError::UnsupportedType(ty))
    }

    fn emit_move(
        writer: &mut CodeWriter<'_>,
        ty: Type,
        destination: Register<Self>,
        source: Register<Self>,
    ) -> Result<(), CompileError> {
        if !uses_vector_register(ty) {
            return Err(CompileError::UnsupportedType(ty));
        }
        vector::emit_move(writer, destination, source)
    }

    fn emit_load(
        writer: &mut CodeWriter<'_>,
        base_offset: u32,
        destination: Register<Self>,
        source: super::super::allocation::SpillSlot,
    ) -> Result<(), CompileError> {
        vector::emit_spill_load(writer, base_offset, destination, source)
    }

    fn emit_store(
        writer: &mut CodeWriter<'_>,
        base_offset: u32,
        destination: super::super::allocation::SpillSlot,
        source: Register<Self>,
    ) -> Result<(), CompileError> {
        vector::emit_spill_store(writer, base_offset, source, destination)
    }
}

struct CopyEmitter<'a, 'code, C> {
    moves: Vec<Move>,
    order: MoveOrder,
    writer: &'a mut CodeWriter<'code>,
    spill_offset: u32,
    scratch: CopyScratch<C>,
}

impl<'a, 'code, C: CopyClass> CopyEmitter<'a, 'code, C> {
    fn new(
        moves: Vec<Move>,
        writer: &'a mut CodeWriter<'code>,
        spill_offset: u32,
        scratch: RegisterSet<C>,
    ) -> Self {
        Self {
            order: MoveOrder::new(&moves),
            scratch: CopyScratch::new(scratch, &moves),
            moves,
            writer,
            spill_offset,
        }
    }

    fn run(mut self) -> Result<(), CompileError> {
        while !self.order.is_empty() {
            if let Some(index) = self.order.take_ready() {
                let movement = self.moves[index];
                self.order.complete(index, &self.moves);
                self.emit_one(movement)?;
            } else {
                self.break_cycle()?;
            }
        }
        Ok(())
    }

    fn break_cycle(&mut self) -> Result<(), CompileError> {
        let index = self
            .order
            .first_pending()
            .ok_or_else(CompileError::insufficient_scratch)?;
        let movement = self.moves[index];
        let destination = movement.destination;
        let temporary = self.scratch.cycle()?;
        self.save_location(destination, temporary)?;
        for index in 0..self.moves.len() {
            if self.order.is_pending(index)
                && self.moves[index].source == Source::Location(destination)
            {
                self.moves[index].source = Source::Location(C::location(temporary));
                self.order.release(destination, &self.moves);
            }
        }
        Ok(())
    }

    fn emit_one(&mut self, movement: Move) -> Result<(), CompileError> {
        match movement.source {
            Source::Immediate(value) => {
                self.write_immediate(movement.destination, movement.ty, value)
            }
            Source::Location(source) => {
                self.copy_location(source, movement.destination, movement.ty)
            }
        }
    }

    fn write_immediate(
        &mut self,
        destination: Location,
        ty: Type,
        value: i64,
    ) -> Result<(), CompileError> {
        if let Some(destination) = C::register(destination) {
            return C::emit_immediate(self.writer, ty, destination, value);
        }
        let Location::Spill(destination) = destination else {
            return Err(CompileError::UnsupportedType(ty));
        };
        let temporary = self.scratch.work()?;
        C::emit_immediate(self.writer, ty, temporary, value)?;
        C::emit_store(self.writer, self.spill_offset, destination, temporary)
    }

    fn copy_location(
        &mut self,
        source: Location,
        destination: Location,
        ty: Type,
    ) -> Result<(), CompileError> {
        match (C::register(source), C::register(destination)) {
            (Some(source), Some(destination)) => C::emit_move(self.writer, ty, destination, source),
            (Some(source), None) => {
                let Location::Spill(destination) = destination else {
                    return Err(CompileError::UnsupportedType(ty));
                };
                C::emit_store(self.writer, self.spill_offset, destination, source)
            }
            (None, Some(destination)) => {
                let Location::Spill(source) = source else {
                    return Err(CompileError::UnsupportedType(ty));
                };
                C::emit_load(self.writer, self.spill_offset, destination, source)
            }
            (None, None) => {
                let (Location::Spill(source), Location::Spill(destination)) = (source, destination)
                else {
                    return Err(CompileError::UnsupportedType(ty));
                };
                let temporary = self.scratch.work()?;
                C::emit_load(self.writer, self.spill_offset, temporary, source)?;
                C::emit_store(self.writer, self.spill_offset, destination, temporary)
            }
        }
    }

    fn save_location(
        &mut self,
        source: Location,
        destination: Register<C>,
    ) -> Result<(), CompileError> {
        if let Some(source) = C::register(source) {
            C::emit_move(self.writer, C::STORAGE_TYPE, destination, source)
        } else if let Location::Spill(source) = source {
            C::emit_load(self.writer, self.spill_offset, destination, source)
        } else {
            Err(CompileError::UnsupportedType(C::STORAGE_TYPE))
        }
    }
}

struct CopyScratch<C> {
    free: RegisterSet<C>,
    cycle: Option<Register<C>>,
    work: Option<Register<C>>,
}

impl<C: CopyClass> CopyScratch<C> {
    fn new(mut free: RegisterSet<C>, moves: &[Move]) -> Self {
        for movement in moves {
            if let Some(register) = C::register(movement.destination) {
                free = free.without(register);
            }
            if let Source::Location(location) = movement.source
                && let Some(register) = C::register(location)
            {
                free = free.without(register);
            }
        }
        Self {
            free,
            cycle: None,
            work: None,
        }
    }

    fn cycle(&mut self) -> Result<Register<C>, CompileError> {
        if let Some(register) = self.cycle {
            return Ok(register);
        }
        let register = self.take()?;
        self.cycle = Some(register);
        Ok(register)
    }

    fn work(&mut self) -> Result<Register<C>, CompileError> {
        if let Some(register) = self.work {
            return Ok(register);
        }
        let register = self.take()?;
        self.work = Some(register);
        Ok(register)
    }

    fn take(&mut self) -> Result<Register<C>, CompileError> {
        self.free
            .take_first()
            .ok_or_else(CompileError::insufficient_scratch)
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use aarch64_asm::enc;
    use aarch64_ir::Type;

    use crate::compile::{CompileConfig, RegisterBank, SpillSlot};
    use crate::{GprClass, VectorClass, VectorRegister};

    use super::*;

    fn gpr(index: u8) -> Gpr {
        Gpr::new(index).unwrap_or_else(|| panic!("x{index} must exist"))
    }

    fn vector(index: u8) -> VectorRegister {
        VectorRegister::new(index).unwrap_or_else(|| panic!("v{index} must exist"))
    }

    fn config() -> CompileConfig {
        let allocatable = RegisterSet::from_bits(0xff)
            .unwrap_or_else(|| panic!("allocation registers must exist"));
        let scratch =
            RegisterSet::from_bits(0x300).unwrap_or_else(|| panic!("scratch registers must exist"));
        let gprs = RegisterBank::new(allocatable, scratch)
            .unwrap_or_else(|| panic!("GPR sets must be disjoint"));
        let vectors = RegisterBank::new(
            RegisterSet::<VectorClass>::from_bits(0xff)
                .unwrap_or_else(|| panic!("vector allocation registers must exist")),
            RegisterSet::<VectorClass>::from_bits(0x300)
                .unwrap_or_else(|| panic!("vector scratch registers must exist")),
        )
        .unwrap_or_else(|| panic!("vector sets must be disjoint"));
        CompileConfig::new(gprs, vectors, gpr(8), gpr(19))
            .unwrap_or_else(|| panic!("register sets must be disjoint"))
    }

    #[test]
    fn swaps_registers_without_clobbering_a_copy_location() {
        let copies = ParallelCopy {
            moves: vec![
                Move {
                    destination: Location::Gpr(gpr(8)),
                    source: Source::Location(Location::Gpr(gpr(1))),
                    ty: Type::I64,
                },
                Move {
                    destination: Location::Gpr(gpr(1)),
                    source: Source::Location(Location::Gpr(gpr(8))),
                    ty: Type::I64,
                },
            ],
        };
        let mut words = [0; 8];
        let mut writer = CodeWriter::new(&mut words);
        let config = config();

        CopyEmitter::<GprClass>::new(
            copies.moves,
            &mut writer,
            config.spill_offset,
            config.gprs.scratch,
        )
        .run()
        .unwrap_or_else(|error| panic!("register swap must emit: {error:?}"));
        let emitted = writer.pos();

        assert_eq!(
            &words[..emitted],
            [
                enc::orr_shifted(1, 9, 31, 8, 0, 0),
                enc::orr_shifted(1, 8, 31, 1, 0, 0),
                enc::orr_shifted(1, 1, 31, 9, 0, 0),
            ]
        );
    }

    #[test]
    fn preserves_full_register_in_a_mixed_width_cycle() {
        let copies = ParallelCopy {
            moves: vec![
                Move {
                    destination: Location::Gpr(gpr(8)),
                    source: Source::Location(Location::Gpr(gpr(1))),
                    ty: Type::I32,
                },
                Move {
                    destination: Location::Gpr(gpr(1)),
                    source: Source::Location(Location::Gpr(gpr(8))),
                    ty: Type::Address64,
                },
            ],
        };
        let mut words = [0; 8];
        let mut writer = CodeWriter::new(&mut words);
        let config = config();

        CopyEmitter::<GprClass>::new(
            copies.moves,
            &mut writer,
            config.spill_offset,
            config.gprs.scratch,
        )
        .run()
        .unwrap_or_else(|error| panic!("mixed-width register swap must emit: {error:?}"));
        let emitted = writer.pos();

        assert_eq!(
            &words[..emitted],
            [
                enc::orr_shifted(1, 9, 31, 8, 0, 0),
                enc::orr_shifted(0, 8, 31, 1, 0, 0),
                enc::orr_shifted(1, 1, 31, 9, 0, 0),
            ]
        );
    }

    #[test]
    fn resolves_a_spill_cycle_with_two_scratch_registers() {
        let copies = ParallelCopy {
            moves: vec![
                Move {
                    destination: Location::Spill(SpillSlot::new(0)),
                    source: Source::Location(Location::Spill(SpillSlot::new(8))),
                    ty: Type::I64,
                },
                Move {
                    destination: Location::Spill(SpillSlot::new(8)),
                    source: Source::Location(Location::Spill(SpillSlot::new(0))),
                    ty: Type::I64,
                },
            ],
        };
        let mut words = [0; 8];
        let mut writer = CodeWriter::new(&mut words);
        let config = config();

        CopyEmitter::<GprClass>::new(
            copies.moves,
            &mut writer,
            config.spill_offset,
            config.gprs.scratch,
        )
        .run()
        .unwrap_or_else(|error| panic!("spill swap must emit: {error:?}"));
        let emitted = writer.pos();

        assert_eq!(
            &words[..emitted],
            [
                enc::ldr_uoff(1, 8, 31, 0),
                enc::ldr_uoff(1, 9, 31, 1),
                enc::str_uoff(1, 9, 31, 0),
                enc::str_uoff(1, 8, 31, 1),
            ]
        );
    }

    #[test]
    fn swaps_vector_registers_with_a_vector_temporary() {
        let copies = ParallelCopy {
            moves: vec![
                Move {
                    destination: Location::Vector(vector(8)),
                    source: Source::Location(Location::Vector(vector(1))),
                    ty: Type::V128,
                },
                Move {
                    destination: Location::Vector(vector(1)),
                    source: Source::Location(Location::Vector(vector(8))),
                    ty: Type::V128,
                },
            ],
        };
        let mut words = [0; 8];
        let mut writer = CodeWriter::new(&mut words);
        let config = config();

        CopyEmitter::<VectorClass>::new(
            copies.moves,
            &mut writer,
            config.spill_offset,
            config.vectors.scratch,
        )
        .run()
        .unwrap_or_else(|error| panic!("vector swap must emit: {error:?}"));
        let emitted = writer.pos();

        assert_eq!(
            &words[..emitted],
            [
                enc::orr_vec(1, 9, 8, 8),
                enc::orr_vec(1, 8, 1, 1),
                enc::orr_vec(1, 1, 9, 9),
            ]
        );
    }

    #[test]
    fn sequential_allocation_moves_preserve_chain_and_overwrite_order() {
        let mut words = [0; 8];
        let mut writer = CodeWriter::new(&mut words);
        let config = config();

        emit_sequential_move_to_writer(
            &mut writer,
            config,
            Location::Gpr(gpr(1)),
            Location::Gpr(gpr(2)),
            Type::I32,
        )
        .unwrap();
        emit_sequential_move_to_writer(
            &mut writer,
            config,
            Location::Gpr(gpr(2)),
            Location::Spill(SpillSlot::new(0)),
            Type::I32,
        )
        .unwrap();
        emit_sequential_move_to_writer(
            &mut writer,
            config,
            Location::Spill(SpillSlot::new(8)),
            Location::Gpr(gpr(2)),
            Type::I32,
        )
        .unwrap();

        let emitted = writer.pos();
        assert_eq!(
            &words[..emitted],
            [
                enc::orr_shifted(0, 2, 31, 1, 0, 0),
                enc::str_uoff(1, 2, 31, 0),
                enc::ldr_uoff(1, 2, 31, 1),
            ]
        );
    }
}
