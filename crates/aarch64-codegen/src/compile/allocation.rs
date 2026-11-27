use alloc::vec::Vec;

use aarch64_ir::{
    ArenaId, BlockId, FlagMask, OpProperties, Opcode, StateSlot, SuperBlock, Type, ValueDef,
    ValueId,
};

use crate::{Gpr, GprClass, Register, RegisterClass, RegisterSet, VectorClass, VectorRegister};

use super::layout::Layout;
use super::scratch::BufferPool;
use super::selection::{MachineInputRole, is_scalar, uses_vector_register};
use super::{CompileConfig, CompileError, RegisterBank, StateBindings};

mod analysis;
mod register_file;

#[cfg(test)]
use analysis::InstructionOperands;
use analysis::OperandInfo;
use register_file::RegisterFile;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(transparent)]
pub struct SpillSlot(u32);

impl SpillSlot {
    pub(super) const fn new(index: u32) -> Self {
        Self(index)
    }

    pub const fn offset(self) -> u32 {
        self.0
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum Location {
    Gpr(Gpr),
    Vector(VectorRegister),
    Spill(SpillSlot),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(transparent)]
pub(super) struct PackedLocation(u32);

impl PackedLocation {
    const NONE: Self = Self(0);

    fn new(location: Location) -> Self {
        let encoded = match location {
            Location::Gpr(register) => (u32::from(register.index()) << 2) | 1,
            Location::Vector(register) => (u32::from(register.index()) << 2) | 2,
            Location::Spill(slot) => {
                debug_assert_eq!(slot.offset() & 3, 0);
                slot.offset() | 3
            }
        };
        Self(encoded)
    }

    fn get(self) -> Option<Location> {
        match self.0 & 3 {
            0 => None,
            1 => Gpr::new((self.0 >> 2) as u8).map(Location::Gpr),
            2 => VectorRegister::new((self.0 >> 2) as u8).map(Location::Vector),
            3 => Some(Location::Spill(SpillSlot::new(self.0 & !3))),
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    fn physical_register(self) -> Option<PhysicalRegister> {
        match self.0 & 3 {
            1 => Some(PhysicalRegister((self.0 >> 2) as u8 + 1)),
            2 => Some(PhysicalRegister((self.0 >> 2) as u8 + 33)),
            _ => None,
        }
    }

    #[inline(always)]
    fn is_spill(self) -> bool {
        self.0 & 3 == 3
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(transparent)]
pub(super) struct PhysicalRegister(u8);

impl PhysicalRegister {
    const NONE: Self = Self(0);

    fn new(location: Location) -> Option<Self> {
        match location {
            Location::Gpr(register) => Some(Self(register.index() + 1)),
            Location::Vector(register) => Some(Self(register.index() + 33)),
            Location::Spill(_) => None,
        }
    }

    fn get(self) -> Option<Location> {
        match self.0 {
            0 => None,
            1..=32 => Gpr::new(self.0 - 1).map(Location::Gpr),
            33..=64 => VectorRegister::new(self.0 - 33).map(Location::Vector),
            _ => unreachable!("physical register encoding is valid"),
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(transparent)]
pub(super) struct AllocatedOperand(u32);

impl AllocatedOperand {
    const VALUE_MASK: u32 = (1 << 22) - 1;
    const RECOVERY: u32 = 1 << 22;
    const KILL_SHIFT: u32 = 23;
    const KILL: u32 = 1 << Self::KILL_SHIFT;
    const LATE: u32 = 1 << 24;
    const REGISTER_SHIFT: u32 = 25;
    const REGISTER_MASK: u32 = 0x7f << Self::REGISTER_SHIFT;
    const IMMEDIATE: u32 = 65;

    fn pending(value: ValueId, role: OperandRole) -> Self {
        let value = value.raw().get();
        debug_assert!(value <= Self::VALUE_MASK);
        Self(
            value
                | if role.is_recovery() {
                    Self::RECOVERY
                } else {
                    0
                }
                | if role.is_late() { Self::LATE } else { 0 },
        )
    }

    fn value(self) -> ValueId {
        let raw = self.0 & Self::VALUE_MASK;
        ValueId::from_index(raw as usize - 1)
            .unwrap_or_else(|| unreachable!("allocated operand value is valid"))
    }

    fn mark_kill(&mut self) {
        self.0 |= Self::KILL;
    }

    #[inline(always)]
    fn mark_kill_if(&mut self, kill: bool) {
        self.0 |= u32::from(kill) << Self::KILL_SHIFT;
    }

    fn clear_kill(&mut self) {
        self.0 &= !Self::KILL;
    }

    const fn kills(self) -> bool {
        self.0 & Self::KILL != 0
    }

    const fn is_late(self) -> bool {
        self.0 & Self::LATE != 0
    }

    fn mark_late(&mut self) {
        self.0 |= Self::LATE;
    }

    const fn is_recovery(self) -> bool {
        self.0 & Self::RECOVERY != 0
    }

    fn assign(&mut self, register: PhysicalRegister) {
        let encoded = if register == PhysicalRegister::NONE {
            Self::IMMEDIATE
        } else {
            u32::from(register.0)
        };
        self.0 = (self.0 & !Self::REGISTER_MASK) | (encoded << Self::REGISTER_SHIFT);
    }

    const fn register(self) -> Option<PhysicalRegister> {
        let encoded = (self.0 & Self::REGISTER_MASK) >> Self::REGISTER_SHIFT;
        match encoded {
            0 => None,
            Self::IMMEDIATE => Some(PhysicalRegister::NONE),
            _ => Some(PhysicalRegister(encoded as u8)),
        }
    }

    const fn releases_late(self) -> bool {
        self.kills() && self.is_late()
    }
}

const _: () = assert!(core::mem::size_of::<AllocatedOperand>() == 4);

#[derive(Copy, Clone)]
enum OperandRole {
    Input { late: bool },
    Recovery { early_clobber: bool },
}

impl OperandRole {
    const fn input(late: bool) -> Self {
        Self::Input { late }
    }

    const fn recovery(early_clobber: bool) -> Self {
        Self::Recovery { early_clobber }
    }

    const fn is_recovery(self) -> bool {
        matches!(self, Self::Recovery { .. })
    }

    const fn is_late(self) -> bool {
        match self {
            Self::Input { late } => late,
            Self::Recovery { early_clobber } => early_clobber,
        }
    }
}

pub(super) struct Allocation {
    retained_count: usize,
    gprs: RegisterFile<GprClass>,
    vectors: RegisterFile<VectorClass>,
    input_ranges: Vec<IndexRange>,
    allocated_operands: Vec<AllocatedOperand>,
    result_locations: Vec<PackedLocation>,
    terminator_locations: Vec<PackedLocation>,
    move_ranges: Vec<IndexRange>,
    moves: Vec<AllocationMove>,
    available_gprs: Vec<u32>,
    available_vectors: Vec<u32>,
    spill_bytes: u32,
    input_next: Vec<u32>,
    first_next: Vec<u32>,
    preferences: Vec<Option<StaticRegister>>,
    static_accesses: Vec<Option<StaticAccess>>,
    static_access_ranges: Vec<(u32, u32)>,
    static_access_list: Vec<(u32, StaticAccess)>,
    live_in_ranges: Vec<(u32, u32)>,
    live_ins: Vec<(StaticRegister, ValueId)>,
    spill_slots: Vec<Option<SpillSlot>>,
    current_locations: Vec<PackedLocation>,
    current_next_uses: Vec<u32>,
    root: Option<ValueId>,
}

#[derive(Copy, Clone, Debug)]
pub(super) struct AllocationMove {
    pub(super) source: Location,
    pub(super) destination: Location,
    pub(super) ty: Type,
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
#[repr(C)]
pub(super) struct IndexRange {
    start: u32,
    end: u32,
}

impl IndexRange {
    const EMPTY: Self = Self { start: 0, end: 0 };

    fn new(start: usize, end: usize) -> Result<Self, CompileError> {
        Ok(Self {
            start: u32::try_from(start).map_err(|_| CompileError::CodeTooLarge)?,
            end: u32::try_from(end).map_err(|_| CompileError::CodeTooLarge)?,
        })
    }

    const fn indices(self) -> (usize, usize) {
        (self.start as usize, self.end as usize)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum StaticRegister {
    Gpr(Gpr),
    Vector(VectorRegister),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct StaticAccess {
    value: ValueId,
    register: StaticRegister,
    kind: StaticAccessKind,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum StaticAccessKind {
    Read,
    Write,
}

impl Allocation {
    pub(super) fn for_value<B: StateBindings>(
        superblock: &SuperBlock,
        layout: &Layout,
        bindings: &B,
        root: ValueId,
        config: CompileConfig,
    ) -> Result<Self, CompileError> {
        Self::prepare(
            superblock,
            layout,
            bindings,
            Some(root),
            config,
            &BufferPool::default(),
        )
    }

    #[inline(never)]
    pub(super) fn for_superblock<B: StateBindings>(
        superblock: &SuperBlock,
        layout: &Layout,
        bindings: &B,
        config: CompileConfig,
        pool: &BufferPool,
    ) -> Result<Self, CompileError> {
        Self::prepare(superblock, layout, bindings, None, config, pool)
    }

    pub(super) fn recycle(self, pool: &BufferPool) {
        pool.give_ranges(self.input_ranges);
        pool.give_allocated_operands(self.allocated_operands);
        pool.give_locations(self.result_locations);
        pool.give_locations(self.terminator_locations);
        pool.give_ranges(self.move_ranges);
        pool.give_moves(self.moves);
        pool.give_positions(self.available_gprs);
        pool.give_positions(self.available_vectors);
        pool.give_positions(self.input_next);
        pool.give_positions(self.first_next);
        pool.give_static_registers(self.preferences);
        pool.give_static_accesses(self.static_accesses);
        pool.give_block_ranges(self.static_access_ranges);
        pool.give_static_access_list(self.static_access_list);
        pool.give_block_ranges(self.live_in_ranges);
        pool.give_live_ins(self.live_ins);
        pool.give_spill_slots(self.spill_slots);
        pool.give_locations(self.current_locations);
        pool.give_positions(self.current_next_uses);
    }

    fn prepare<B: StateBindings>(
        superblock: &SuperBlock,
        layout: &Layout,
        bindings: &B,
        root: Option<ValueId>,
        config: CompileConfig,
        pool: &BufferPool,
    ) -> Result<Self, CompileError> {
        if superblock.value_count() > AllocatedOperand::VALUE_MASK as usize {
            return Err(CompileError::CodeTooLarge);
        }
        let representatives = layout.representatives();
        let retained_count = layout.instruction_count();
        let flags = bindings.flags();
        let fixed_gprs = bindings.fixed_gprs().with(flags.pf()).with(flags.af());
        let fixed_vectors = bindings.fixed_vectors();
        let root = root.map(|value| super::selection::representative(representatives, value));
        if let Some(root) = root {
            let ty = superblock
                .value(root)
                .map(|value| value.ty())
                .ok_or(CompileError::InvalidValue(root))?;
            if !GprClass::accepts(ty) {
                return Err(CompileError::UnsupportedType(ty));
            }
        }

        let OperandInfo {
            ranges,
            allocations,
            next,
            first_next,
            preferences,
            static_accesses,
            static_access_ranges,
            static_access_list,
            live_in_ranges,
            live_ins,
        } = OperandInfo::build(
            superblock,
            representatives,
            layout,
            bindings,
            root,
            config.precise_fault_flags,
            pool,
        )?;
        let value_count = superblock.value_count();
        let mut result_locations = pool.take_locations();
        result_locations.resize(value_count, PackedLocation::NONE);
        let mut terminator_locations = pool.take_locations();
        terminator_locations.resize(value_count, PackedLocation::NONE);
        let mut move_ranges = pool.take_ranges();
        move_ranges.resize(layout.instruction_count(), IndexRange::EMPTY);
        let mut moves = pool.take_moves();
        moves.clear();
        let mut available_gprs = pool.take_positions();
        available_gprs.resize(superblock.instruction_count(), 0);
        let mut available_vectors = pool.take_positions();
        available_vectors.resize(superblock.instruction_count(), 0);
        let mut allocation = Self {
            retained_count,
            gprs: RegisterFile::new(fixed_gprs, config),
            vectors: RegisterFile::new(fixed_vectors, config),
            input_ranges: Vec::new(),
            allocated_operands: Vec::new(),
            result_locations,
            terminator_locations,
            move_ranges,
            moves,
            available_gprs,
            available_vectors,
            spill_bytes: 0,
            input_next: next,
            first_next,
            preferences,
            static_accesses,
            static_access_ranges,
            static_access_list,
            live_in_ranges,
            live_ins,
            spill_slots: pool.take_spill_slots(),
            current_locations: pool.take_locations(),
            current_next_uses: pool.take_positions(),
            root,
        };
        allocation.spill_slots.clear();
        allocation
            .current_locations
            .resize(value_count, PackedLocation::NONE);
        allocation.current_next_uses.clear();
        allocation.current_next_uses.resize(value_count, 0);
        allocation.input_ranges = ranges;
        allocation.allocated_operands = allocations;
        Ok(allocation)
    }

    pub(super) fn allocate(
        &mut self,
        superblock: &SuperBlock,
        layout: &Layout,
        config: CompileConfig,
    ) -> Result<(), CompileError> {
        self.moves.clear();
        for &block in layout.blocks() {
            self.allocate_block(superblock, layout, config, block)?;
        }
        Ok(())
    }

    pub(super) fn allocate_block_local(
        &mut self,
        superblock: &SuperBlock,
        layout: &Layout,
        config: CompileConfig,
        block: BlockId,
    ) -> Result<(), CompileError> {
        self.moves.clear();
        self.allocate_block(superblock, layout, config, block)
    }

    fn allocate_block(
        &mut self,
        superblock: &SuperBlock,
        layout: &Layout,
        config: CompileConfig,
        block: BlockId,
    ) -> Result<(), CompileError> {
        let Self {
            gprs,
            vectors,
            input_ranges,
            allocated_operands,
            result_locations,
            terminator_locations,
            move_ranges,
            moves,
            available_gprs,
            available_vectors,
            spill_bytes,
            input_next,
            first_next,
            preferences,
            static_accesses,
            static_access_ranges,
            static_access_list,
            live_in_ranges,
            live_ins,
            spill_slots,
            current_locations,
            current_next_uses,
            root,
            retained_count: _,
        } = self;
        gprs.reset();
        vectors.reset();
        let (static_start, static_end) = static_access_ranges
            .get(block.index())
            .copied()
            .unwrap_or((0, 0));
        let block_static_accesses = &static_access_list[static_start as usize..static_end as usize];
        let (live_in_start, live_in_end) =
            live_in_ranges.get(block.index()).copied().unwrap_or((0, 0));
        let block_live_ins = &live_ins[live_in_start as usize..live_in_end as usize];
        BlockAllocator::new(
            superblock,
            layout,
            layout.representatives(),
            gprs,
            vectors,
            input_ranges,
            allocated_operands,
            input_next,
            first_next,
            block,
            *root,
            config,
            current_locations,
            current_next_uses,
            result_locations,
            terminator_locations,
            move_ranges,
            moves,
            available_gprs,
            available_vectors,
            spill_slots,
            spill_bytes,
            preferences,
            static_accesses,
            block_static_accesses,
            block_live_ins,
        )
        .run()
    }

    #[inline]
    pub(super) fn result_location(&self, value: ValueId) -> Option<Location> {
        self.result_locations
            .get(value.index())
            .copied()
            .and_then(PackedLocation::get)
    }

    pub(super) fn location(
        &self,
        superblock: &SuperBlock,
        representatives: &[ValueId],
        _block: BlockId,
        instruction: Option<(usize, aarch64_ir::InstId)>,
        value: ValueId,
    ) -> Option<Location> {
        let Some((position, inst)) = instruction else {
            let value = super::selection::read_view(superblock, value).ok()?;
            let value = super::selection::representative(representatives, value);
            return self
                .terminator_locations
                .get(value.index())
                .copied()
                .and_then(PackedLocation::get);
        };

        if matches!(
            superblock.value(value).map(|record| record.definition()),
            Some(ValueDef::Instruction { inst: owner, .. }) if owner == inst
        ) {
            return self
                .result_locations
                .get(value.index())
                .copied()
                .and_then(PackedLocation::get);
        }

        let value = super::selection::read_view(superblock, value).ok()?;
        let value = super::selection::representative(representatives, value);
        let (start, end) = self.input_ranges.get(position)?.indices();
        self.allocated_operands
            .get(start..end)?
            .iter()
            .position(|&input| input.value() == value)
            .and_then(|index| self.allocated_operands.get(start + index))
            .copied()
            .and_then(AllocatedOperand::register)
            .and_then(PhysicalRegister::get)
    }

    #[inline]
    pub(super) fn input_location(
        &self,
        representatives: &[ValueId],
        position: usize,
        value: ValueId,
        hint: usize,
    ) -> Option<(Option<Location>, usize)> {
        let (start, end) = self.input_ranges.get(position)?.indices();
        let allocated = self.allocated_operands.get(start..end)?;
        let value = super::selection::representative(representatives, value);
        if let Some(&operand) = allocated.get(hint)
            && operand.value() == value
        {
            return Some((self.operand_location(representatives, operand), hint + 1));
        }
        self.input_location_slow(representatives, allocated, value, hint)
    }

    #[cold]
    #[inline(never)]
    fn input_location_slow(
        &self,
        representatives: &[ValueId],
        allocated: &[AllocatedOperand],
        value: ValueId,
        hint: usize,
    ) -> Option<(Option<Location>, usize)> {
        let index = allocated
            .iter()
            .position(|operand| operand.value() == value)?;
        let operand = allocated[index];
        let next_hint = if index >= hint { index + 1 } else { hint };
        Some((self.operand_location(representatives, operand), next_hint))
    }

    fn operand_location(
        &self,
        representatives: &[ValueId],
        operand: AllocatedOperand,
    ) -> Option<Location> {
        operand
            .register()
            .and_then(PhysicalRegister::get)
            .or_else(|| {
                operand.is_recovery().then(|| {
                    let value = super::selection::representative(representatives, operand.value());
                    self.spill_slots
                        .get(value.index())
                        .copied()
                        .flatten()
                        .map(Location::Spill)
                })?
            })
    }

    pub(super) fn moves_before(
        &self,
        position: usize,
    ) -> impl Iterator<Item = AllocationMove> + '_ {
        let (start, end) = self.move_range(position);
        self.moves[start..end].iter().copied()
    }

    #[inline]
    pub(super) fn has_moves_before(&self, position: usize) -> bool {
        let (start, end) = self.move_range(position);
        start != end
    }

    #[inline]
    pub(super) fn is_redundant_state_access(&self, position: usize) -> bool {
        self.static_accesses
            .get(position)
            .is_some_and(Option::is_some)
    }

    #[inline]
    pub(super) fn move_range(&self, position: usize) -> (usize, usize) {
        self.move_ranges[position].indices()
    }

    #[inline]
    pub(super) fn move_at(&self, index: usize) -> AllocationMove {
        self.moves[index]
    }

    pub(super) const fn spill_bytes(&self) -> u32 {
        self.spill_bytes
    }

    pub(super) fn contains(
        &self,
        superblock: &SuperBlock,
        representatives: &[ValueId],
        value: ValueId,
    ) -> bool {
        let value = super::selection::representative(representatives, value);
        superblock.use_count(value).is_some_and(|uses| uses != 0)
    }

    pub(super) const fn retained_count(&self) -> usize {
        self.retained_count
    }

    #[inline]
    pub(super) fn scratch_gprs(
        &self,
        inst: aarch64_ir::InstId,
        config: CompileConfig,
    ) -> RegisterSet<GprClass> {
        let available = self
            .available_gprs
            .get(inst.index())
            .copied()
            .and_then(RegisterSet::from_bits)
            .unwrap_or(RegisterSet::EMPTY);
        config.gprs.scratch.union(available)
    }

    #[inline]
    pub(super) fn scratch_vectors(
        &self,
        inst: aarch64_ir::InstId,
        config: CompileConfig,
    ) -> RegisterSet<VectorClass> {
        let available = self
            .available_vectors
            .get(inst.index())
            .copied()
            .and_then(RegisterSet::from_bits)
            .unwrap_or(RegisterSet::EMPTY);
        config.vectors.scratch.union(available)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum AllocationError {
    InvalidValue(ValueId),
    InputPressure {
        inst: aarch64_ir::InstId,
        value: ValueId,
        recovery: bool,
    },
    SpillFrameOverflow,
}

trait AllocClass: RegisterClass {
    const SPILL_SIZE: u32;
    const SPILL_ALIGN: u32;

    fn accepts(ty: Type) -> bool;
    fn bank(config: CompileConfig) -> RegisterBank<Self>;
    fn register(location: Location) -> Option<Register<Self>>;
    fn static_register(register: StaticRegister) -> Option<Register<Self>>;
    fn location(register: Register<Self>) -> Location;
    fn protected(state: &AllocationState<'_>, register: Register<Self>) -> bool;
    fn protected_set(state: &AllocationState<'_>) -> RegisterSet<Self>;
}

impl AllocClass for GprClass {
    const SPILL_SIZE: u32 = 8;
    const SPILL_ALIGN: u32 = 8;

    fn accepts(ty: Type) -> bool {
        is_scalar(ty) || ty == Type::Flags
    }

    fn bank(config: CompileConfig) -> RegisterBank<Self> {
        config.gprs
    }

    fn register(location: Location) -> Option<Register<Self>> {
        match location {
            Location::Gpr(register) => Some(register),
            Location::Vector(_) | Location::Spill(_) => None,
        }
    }

    fn static_register(register: StaticRegister) -> Option<Register<Self>> {
        match register {
            StaticRegister::Gpr(register) => Some(register),
            StaticRegister::Vector(_) => None,
        }
    }

    fn location(register: Register<Self>) -> Location {
        Location::Gpr(register)
    }

    fn protected(state: &AllocationState<'_>, register: Register<Self>) -> bool {
        state.protected_gprs.contains(register)
    }

    fn protected_set(state: &AllocationState<'_>) -> RegisterSet<Self> {
        state.protected_gprs
    }
}

impl AllocClass for VectorClass {
    const SPILL_SIZE: u32 = 16;
    const SPILL_ALIGN: u32 = 16;

    fn accepts(ty: Type) -> bool {
        uses_vector_register(ty)
    }

    fn bank(config: CompileConfig) -> RegisterBank<Self> {
        config.vectors
    }

    fn register(location: Location) -> Option<Register<Self>> {
        match location {
            Location::Vector(register) => Some(register),
            Location::Gpr(_) | Location::Spill(_) => None,
        }
    }

    fn static_register(register: StaticRegister) -> Option<Register<Self>> {
        match register {
            StaticRegister::Vector(register) => Some(register),
            StaticRegister::Gpr(_) => None,
        }
    }

    fn location(register: Register<Self>) -> Location {
        Location::Vector(register)
    }

    fn protected(_state: &AllocationState<'_>, _register: Register<Self>) -> bool {
        false
    }

    fn protected_set(_state: &AllocationState<'_>) -> RegisterSet<Self> {
        RegisterSet::EMPTY
    }
}

struct AllocationState<'a> {
    superblock: &'a SuperBlock,
    layout: &'a Layout,
    representatives: &'a [ValueId],
    result: Option<(ValueId, Location)>,
    current_locations: &'a mut [PackedLocation],
    input_next: &'a mut Vec<u32>,
    first_next: &'a mut Vec<u32>,
    current_inst: Option<aarch64_ir::InstId>,
    current_position: usize,
    protected_gprs: RegisterSet<GprClass>,
    any_spilled: bool,
    input_start: usize,
    input_end: usize,
    next_uses: &'a mut Vec<u32>,
    allocated_operands: &'a mut [AllocatedOperand],
    result_locations: &'a mut [PackedLocation],
    terminator_locations: &'a mut [PackedLocation],
    move_ranges: &'a mut [IndexRange],
    moves: &'a mut Vec<AllocationMove>,
    spill_slots: &'a mut Vec<Option<SpillSlot>>,
    spill_bytes: &'a mut u32,
    preferences: &'a [Option<StaticRegister>],
    static_accesses: &'a mut [Option<StaticAccess>],
    block_static_accesses: &'a [(u32, StaticAccess)],
    fault_flag_gprs: RegisterSet<GprClass>,
}

const HAS_LOWERING_USE: u32 = 1 << 31;
const NEXT_USE_POSITION_MASK: u32 = !HAS_LOWERING_USE;

impl AllocationState<'_> {
    #[cfg(debug_assertions)]
    fn verify_inputs(&self) {
        verify_input_registers(
            &self.allocated_operands[self.input_start..self.input_end],
            self.representatives,
        );
    }

    fn value_type(&self, value: ValueId) -> Result<Type, CompileError> {
        self.superblock
            .value(value)
            .map(|value| value.ty())
            .ok_or(CompileError::InvalidValue(value))
    }

    fn state_access_is_redundant(&self, opcode: Opcode, access: StaticAccess) -> bool {
        let expected = match access.register {
            StaticRegister::Gpr(register) => Location::Gpr(register),
            StaticRegister::Vector(register) => Location::Vector(register),
        };
        let actual = match opcode {
            Opcode::ReadState | Opcode::LoadPf | Opcode::LoadAf => {
                self.current_locations[access.value.index()].get()
            }
            Opcode::WriteState | Opcode::StorePf | Opcode::StoreAf => self.allocated_operands
                [self.input_start..self.input_end]
                .iter()
                .find(|operand| operand.value() == access.value)
                .and_then(|operand| operand.register())
                .and_then(PhysicalRegister::get),
            _ => None,
        };
        actual == Some(expected)
    }

    fn allows_fault_flag_preference(&self, value: ValueId) -> bool {
        self.preferences
            .get(value.index())
            .copied()
            .flatten()
            .is_some_and(|register| match register {
                StaticRegister::Gpr(register) => self.fault_flag_gprs.contains(register),
                StaticRegister::Vector(_) => false,
            })
    }

    fn assign(&mut self, value: ValueId, location: Location) {
        self.set_location(value, location);
    }

    fn relocate(&mut self, value: ValueId, location: Location) {
        self.set_location(value, location);
    }

    fn set_location(&mut self, value: ValueId, location: Location) {
        self.any_spilled |= matches!(location, Location::Spill(_));
        self.current_locations[value.index()] = PackedLocation::new(location);
    }

    fn begin_instruction(
        &mut self,
        position: usize,
        inst: aarch64_ir::InstId,
        start: usize,
        end: usize,
        protected_gprs: RegisterSet<GprClass>,
    ) {
        self.current_position = position;
        self.current_inst = Some(inst);
        self.input_start = start;
        self.input_end = end;
        self.protected_gprs = protected_gprs;
    }

    fn next_static_register<C: AllocClass>(&self, value: ValueId) -> Option<Register<C>> {
        let current = self.current_position as u32;
        let start = self
            .block_static_accesses
            .partition_point(|&(pos, _)| pos <= current);
        let mut intervening = 0_u32;
        for &(_, access) in &self.block_static_accesses[start..] {
            let Some(register) = C::static_register(access.register) else {
                continue;
            };
            let bit = 1_u32 << register.index();
            if access.value == value {
                return (intervening & bit == 0).then_some(register);
            }
            intervening |= bit;
        }
        None
    }

    fn protects_input(&self, value: ValueId) -> bool {
        self.allocated_operands[self.input_start..self.input_end]
            .iter()
            .any(|operand| {
                (!operand.is_recovery() || operand.is_late()) && operand.value() == value
            })
    }

    fn is_current_result(&self, value: ValueId) -> bool {
        self.superblock
            .value(value)
            .is_some_and(|value| match value.definition() {
                ValueDef::Instruction { inst, .. } => Some(inst) == self.current_inst,
                ValueDef::Alias { .. } => false,
            })
    }

    fn current_result_is_static_read(&self, value: ValueId) -> bool {
        self.current_inst
            .and_then(|inst| self.superblock.instruction(inst))
            .is_some_and(|instruction| instruction.opcode() == Opcode::ReadState)
            && self
                .static_accesses
                .get(self.current_position)
                .copied()
                .flatten()
                .is_some_and(|access| access.value == value)
    }

    fn is_late_input(&self, value: ValueId) -> bool {
        self.allocated_operands[self.input_start..self.input_end]
            .iter()
            .any(|operand| operand.is_late() && operand.value() == value)
    }

    fn assign_input_alias(&mut self, value: ValueId, location: Location) -> bool {
        let Some(register) = PhysicalRegister::new(location) else {
            return false;
        };
        let mut assigned = false;
        for operand in &mut self.allocated_operands[self.input_start..self.input_end] {
            if !operand.is_recovery() && operand.value() == value {
                operand.assign(register);
                assigned = true;
            }
        }
        assigned
    }

    fn current_input_uses(&self, location: Location) -> bool {
        PhysicalRegister::new(location).is_some_and(|register| {
            self.allocated_operands[self.input_start..self.input_end]
                .iter()
                .any(|operand| {
                    (!operand.is_recovery() || operand.is_late())
                        && operand.register() == Some(register)
                })
        })
    }

    fn advance_next_uses(&mut self, start: usize, end: usize) {
        for index in start..end {
            let value = self.allocated_operands[index].value();
            self.next_uses[value.index()] = self.input_next[index];
        }
    }

    fn next_use(&self, value: ValueId) -> u32 {
        self.next_uses.get(value.index()).copied().unwrap_or(0) & NEXT_USE_POSITION_MASK
    }

    fn has_lowering_next_use(&self, value: ValueId) -> bool {
        self.next_uses
            .get(value.index())
            .is_some_and(|next| next & HAS_LOWERING_USE != 0)
    }

    fn current_source_has_pending_fault(&self) -> bool {
        // Results are speculative until every fault point belonging to the same
        // guest instruction retires. Layout precomputes this over each source run.
        self.layout.source_has_pending_fault(self.current_position)
    }

    #[inline]
    fn record_result(&mut self, result: ValueId) {
        let storage = super::selection::representative(self.representatives, result);
        if storage == result {
            self.next_uses[storage.index()] = self.first_next[storage.index()];
        }
        self.result_locations[result.index()] = self.current_locations[storage.index()];
    }

    fn record_terminator_value(&mut self, value: ValueId) {
        let value = super::selection::representative(self.representatives, value);
        self.terminator_locations[value.index()] = self.current_locations[value.index()];
    }

    #[cold]
    #[inline(never)]
    fn spill_slot<C: AllocClass>(&mut self, value: ValueId) -> Result<SpillSlot, AllocationError> {
        if self.spill_slots.len() < self.superblock.value_count() {
            self.spill_slots.resize(self.superblock.value_count(), None);
        }
        if let Some(slot) = self.spill_slots.get(value.index()).copied().flatten() {
            return Ok(slot);
        }
        let align_mask = C::SPILL_ALIGN - 1;
        let offset = self
            .spill_bytes
            .checked_add(align_mask)
            .map(|offset| offset & !align_mask)
            .ok_or(AllocationError::SpillFrameOverflow)?;
        *self.spill_bytes = offset
            .checked_add(C::SPILL_SIZE)
            .ok_or(AllocationError::SpillFrameOverflow)?;
        let slot = SpillSlot::new(offset);
        self.spill_slots[value.index()] = Some(slot);
        Ok(slot)
    }

    #[cold]
    #[inline(never)]
    fn spill_new<C: AllocClass>(&mut self, value: ValueId) -> Result<(), AllocationError> {
        if is_immediate(self.superblock, value) {
            self.current_locations[value.index()] = PackedLocation::NONE;
            return Ok(());
        }
        let slot = self.spill_slot::<C>(value)?;
        self.assign(value, Location::Spill(slot));
        Ok(())
    }
}

#[cfg(any(debug_assertions, test))]
fn verify_input_registers(inputs: &[AllocatedOperand], representatives: &[ValueId]) {
    for (index, lhs) in inputs.iter().copied().enumerate() {
        if lhs.is_recovery() {
            continue;
        }
        let Some(register) = lhs
            .register()
            .filter(|&register| register != PhysicalRegister::NONE)
        else {
            continue;
        };
        let lhs_value = super::selection::representative(representatives, lhs.value());
        for rhs in inputs[index + 1..].iter().copied() {
            if rhs.is_recovery() || rhs.register() != Some(register) {
                continue;
            }
            let rhs_value = super::selection::representative(representatives, rhs.value());
            assert_eq!(
                lhs_value, rhs_value,
                "distinct instruction inputs share {register:?}: {lhs_value:?} and {rhs_value:?}"
            );
        }
    }
}

struct BlockAllocator<'a> {
    superblock: &'a SuperBlock,
    layout: &'a Layout,
    input_ranges: &'a [IndexRange],
    block: BlockId,
    state: AllocationState<'a>,
    gprs: &'a mut RegisterFile<GprClass>,
    vectors: &'a mut RegisterFile<VectorClass>,
    native_flags: super::NativeFlags,
    available_gprs: &'a mut [u32],
    available_vectors: &'a mut [u32],
    live_ins: &'a [(StaticRegister, ValueId)],
}

impl<'a> BlockAllocator<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        superblock: &'a SuperBlock,
        layout: &'a Layout,
        representatives: &'a [ValueId],
        gprs: &'a mut RegisterFile<GprClass>,
        vectors: &'a mut RegisterFile<VectorClass>,
        input_ranges: &'a [IndexRange],
        allocated_operands: &'a mut [AllocatedOperand],
        input_next: &'a mut Vec<u32>,
        first_next: &'a mut Vec<u32>,
        block: BlockId,
        result: Option<ValueId>,
        config: CompileConfig,
        current_locations: &'a mut [PackedLocation],
        current_next_uses: &'a mut Vec<u32>,
        result_locations: &'a mut [PackedLocation],
        terminator_locations: &'a mut [PackedLocation],
        move_ranges: &'a mut [IndexRange],
        moves: &'a mut Vec<AllocationMove>,
        available_gprs: &'a mut [u32],
        available_vectors: &'a mut [u32],
        spill_slots: &'a mut Vec<Option<SpillSlot>>,
        spill_bytes: &'a mut u32,
        preferences: &'a [Option<StaticRegister>],
        static_accesses: &'a mut [Option<StaticAccess>],
        block_static_accesses: &'a [(u32, StaticAccess)],
        live_ins: &'a [(StaticRegister, ValueId)],
    ) -> Self {
        Self {
            superblock,
            layout,
            input_ranges,
            block,
            state: AllocationState {
                superblock,
                layout,
                representatives,
                result: result.map(|value| (value, Location::Gpr(config.result))),
                current_locations,
                input_next,
                first_next,
                current_inst: None,
                current_position: 0,
                protected_gprs: RegisterSet::EMPTY,
                any_spilled: false,
                input_start: 0,
                input_end: 0,
                next_uses: current_next_uses,
                allocated_operands,
                result_locations,
                terminator_locations,
                move_ranges,
                moves,
                spill_slots,
                spill_bytes,
                preferences,
                static_accesses,
                block_static_accesses,
                fault_flag_gprs: if config.precise_fault_flags {
                    RegisterSet::EMPTY
                } else {
                    RegisterSet::EMPTY
                        .with(config.flags().pf())
                        .with(config.flags().af())
                },
            },
            gprs,
            vectors,
            native_flags: config.flags(),
            available_gprs,
            available_vectors,
            live_ins,
        }
    }

    fn reserve_live_ins(&mut self) {
        for &(register, value) in self.live_ins {
            match register {
                StaticRegister::Gpr(reg) => self.gprs.reserve_live_in(reg, value),
                StaticRegister::Vector(reg) => self.vectors.reserve_live_in(reg, value),
            }
        }
    }

    #[inline(never)]
    fn run(mut self) -> Result<(), CompileError> {
        let (block_start, instructions) = self
            .layout
            .instruction_slice(self.block)
            .ok_or(CompileError::InvalidBlock(self.block))?;
        self.reserve_live_ins();
        let all_instructions = self.superblock.instruction_slice();
        let all_values = self.superblock.value_slice();
        if block_start + instructions.len() > self.state.static_accesses.len() {
            return Err(CompileError::CodeTooLarge);
        }
        for (offset, &inst) in instructions.iter().enumerate() {
            let position = block_start + offset;
            let instruction = *all_instructions
                .get(inst.index())
                .ok_or(CompileError::InvalidInstruction(inst))?;
            let move_start = self.state.moves.len();
            let (input_start, input_end) = self.input_range(position)?;
            let props = instruction.properties();
            let mut protected_gprs = RegisterSet::EMPTY;
            if props.contains(OpProperties::MAY_FAULT)
                && let Some(flags) = self.superblock.instruction_recovery_flags(instruction)
            {
                let native_mask = flags.native_mask();
                if native_mask.contains(FlagMask::PF) {
                    protected_gprs.insert(self.native_flags.pf());
                }
                if native_mask.contains(FlagMask::AF) {
                    protected_gprs.insert(self.native_flags.af());
                }
            }
            self.state
                .begin_instruction(position, inst, input_start, input_end, protected_gprs);
            let static_access = self.state.static_accesses[position];
            let fused_next_uses = static_access.is_none() && !self.state.any_spilled;
            if !fused_next_uses {
                self.state.advance_next_uses(input_start, input_end);
                if let Some(access) = static_access {
                    match access.register {
                        StaticRegister::Gpr(_) => {
                            self.gprs
                                .prepare_static_access(&mut self.state, access, inst)?;
                        }
                        StaticRegister::Vector(_) => {
                            self.vectors
                                .prepare_static_access(&mut self.state, access, inst)?;
                        }
                    }
                }
                if self.state.any_spilled {
                    for index in input_start..input_end {
                        let operand = self.state.allocated_operands[index];
                        if operand.is_recovery() {
                            continue;
                        }
                        let value = operand.value();
                        let ty = self
                            .superblock
                            .value(super::selection::representative(self.state.representatives, value))
                            .map(|value| value.ty())
                            .ok_or(CompileError::InvalidValue(value))?;
                        if GprClass::accepts(ty) {
                            self.gprs.fill_operand(&mut self.state, value, inst)?;
                        } else if VectorClass::accepts(ty) {
                            self.vectors.fill_operand(&mut self.state, value, inst)?;
                        }
                    }
                }
            }
            let occupied_gprs = self.gprs.occupied();
            let occupied_vectors = self.vectors.occupied();
            let may_have_late = instruction.opcode().late_uses() != 0
                || props.contains(OpProperties::FAULT_EARLY_CLOBBER);
            let mut releases_late = false;
            {
                let allocated = &mut self.state.allocated_operands[input_start..input_end];
                let input_next = &self.state.input_next[input_start..input_end];
                let current_locations = &*self.state.current_locations;
                let next_uses = &mut *self.state.next_uses;
                for index in 0..allocated.len() {
                    let allocation = allocated[index];
                    let value = allocation.value();
                    if fused_next_uses {
                        next_uses[value.index()] = input_next[index];
                    }
                    let packed = current_locations[value.index()];
                    let register = if let Some(register) = packed.physical_register() {
                        register
                    } else if (allocation.is_recovery() && packed.is_spill())
                        || all_values
                            .get(value.index())
                            .is_some_and(|record| record.is_immediate())
                    {
                        PhysicalRegister::NONE
                    } else {
                        return Err(CompileError::Allocation(AllocationError::InputPressure {
                            inst,
                            value,
                            recovery: allocation.is_recovery(),
                        }));
                    };
                    allocated[index].assign(register);
                    releases_late |= allocation.releases_late();
                    if allocation.kills()
                        && !allocation.is_late()
                        && (!may_have_late
                            || !allocated
                                .iter()
                                .any(|operand| operand.is_late() && operand.value() == value))
                    {
                        debug_assert_eq!(super::selection::representative(self.state.representatives, value), value);
                        release_value_packed(packed, self.gprs, self.vectors, value);
                    }
                }
            }
            #[cfg(debug_assertions)]
            {
                self.state.verify_inputs();
                self.gprs.verify(&self.state);
                self.vectors.verify(&self.state);
            }
            let result_count = instruction.result_count();
            if result_count == 1 {
                let value = ValueId::from_index(instruction.result_start() as usize)
                    .ok_or(CompileError::InvalidInstruction(inst))?;
                self.allocate_value(all_values, value, inst, instruction, 0)?;
                self.state.record_result(value);
            } else if result_count > 1 {
                let result_start = instruction.result_start() as usize;
                for result in 0..result_count {
                    let value = ValueId::from_index(result_start + usize::from(result))
                        .ok_or(CompileError::InvalidInstruction(inst))?;
                    self.allocate_value(all_values, value, inst, instruction, result)?;
                    self.state.record_result(value);
                }
            }
            if releases_late {
                self.release_late(input_start, input_end);
            }
            if let Some(access) = static_access {
                match (access.register, access.kind) {
                    (StaticRegister::Gpr(_), StaticAccessKind::Write) => {
                        self.gprs.commit_static_write(&mut self.state, access)?;
                    }
                    (StaticRegister::Vector(_), StaticAccessKind::Write) => {
                        self.vectors.commit_static_write(&mut self.state, access)?;
                    }
                    (StaticRegister::Gpr(_), StaticAccessKind::Read) => {
                        self.gprs.commit_static_access(access);
                    }
                    (StaticRegister::Vector(_), StaticAccessKind::Read) => {
                        self.vectors.commit_static_access(access);
                    }
                }
                let redundant = self
                    .state
                    .state_access_is_redundant(instruction.opcode(), access);
                self.state.static_accesses[position] = redundant.then_some(access);
            }
            self.available_gprs[inst.index()] = self.gprs.available_during(occupied_gprs).bits();
            self.available_vectors[inst.index()] =
                self.vectors.available_during(occupied_vectors).bits();
            let move_end = self.state.moves.len();
            if move_start != move_end {
                self.state.move_ranges[position] = IndexRange::new(move_start, move_end)?;
            } else {
                self.state.move_ranges[position] = IndexRange::EMPTY;
            }
            #[cfg(debug_assertions)]
            {
                self.gprs.verify(&self.state);
                self.vectors.verify(&self.state);
            }
        }
        self.record_terminator()?;
        Ok(())
    }

    fn record_terminator(&mut self) -> Result<(), CompileError> {
        for &value in self
            .layout
            .terminator_inputs(self.block)
            .ok_or(CompileError::InvalidBlock(self.block))?
        {
            self.state.record_terminator_value(value);
        }
        if let Some((root, _)) = self.state.result {
            self.state.record_terminator_value(root);
        }
        Ok(())
    }

    #[inline(always)]
    fn allocate_value(
        &mut self,
        all_values: &[aarch64_ir::Value],
        value: ValueId,
        inst: aarch64_ir::InstId,
        instruction: aarch64_ir::Instruction,
        result_index: u8,
    ) -> Result<(), CompileError> {
        let storage = super::selection::representative(self.state.representatives, value);
        let record = *all_values
            .get(storage.index())
            .ok_or(CompileError::InvalidValue(storage))?;
        let value_is_immediate = if storage == value {
            instruction.opcode() == Opcode::Immediate
        } else {
            record.is_immediate()
        };
        let ty = record.ty();
        if GprClass::accepts(ty) {
            self.gprs.allocate_value(
                &mut self.state,
                storage,
                inst,
                instruction,
                result_index,
                value_is_immediate,
            )
        } else if VectorClass::accepts(ty) {
            self.allocate_vector_value(storage, inst, instruction, result_index, value_is_immediate)
        } else {
            Ok(())
        }
    }

    #[inline(never)]
    fn allocate_vector_value(
        &mut self,
        storage: ValueId,
        inst: aarch64_ir::InstId,
        instruction: aarch64_ir::Instruction,
        result_index: u8,
        value_is_immediate: bool,
    ) -> Result<(), CompileError> {
        self.vectors.allocate_value(
            &mut self.state,
            storage,
            inst,
            instruction,
            result_index,
            value_is_immediate,
        )
    }

    fn input_range(&self, position: usize) -> Result<(usize, usize), CompileError> {
        self.input_ranges
            .get(position)
            .copied()
            .map(IndexRange::indices)
            .ok_or(CompileError::CodeTooLarge)
    }

    #[inline(always)]
    fn release_value(&mut self, value: ValueId) {
        debug_assert_eq!(super::selection::representative(self.state.representatives, value), value);
        release_value_packed(
            self.state.current_locations[value.index()],
            self.gprs,
            self.vectors,
            value,
        );
    }

    fn release_late(&mut self, start: usize, end: usize) {
        for index in start..end {
            if !self.state.allocated_operands[index].releases_late() {
                continue;
            }
            let value = self.state.allocated_operands[index].value();
            self.release_value(value);
        }
    }
}

#[inline(always)]
fn release_value_packed(
    packed: PackedLocation,
    gprs: &mut RegisterFile<GprClass>,
    vectors: &mut RegisterFile<VectorClass>,
    value: ValueId,
) {
    match packed.get() {
        Some(Location::Gpr(register)) => gprs.unassign(register, value),
        Some(Location::Vector(register)) => vectors.unassign(register, value),
        Some(Location::Spill(_)) | None => {}
    }
}

#[inline]
fn static_access<B: StateBindings>(
    all_values: &[aarch64_ir::Value],
    representatives: &[ValueId],
    bindings: &B,
    inst: aarch64_ir::InstId,
    instruction: aarch64_ir::Instruction,
    inputs: &[AllocatedOperand],
) -> Result<Option<StaticAccess>, CompileError> {
    let (value, kind) = match instruction.opcode() {
        Opcode::ReadState => {
            if instruction.result_count() == 0 {
                return Err(CompileError::InvalidInstruction(inst));
            }
            let result = ValueId::from_index(instruction.result_start() as usize)
                .ok_or(CompileError::InvalidInstruction(inst))?;
            (result, StaticAccessKind::Read)
        }
        Opcode::WriteState => (
            inputs
                .first()
                .copied()
                .map(AllocatedOperand::value)
                .ok_or(CompileError::InvalidInstruction(inst))?,
            StaticAccessKind::Write,
        ),
        _ => return Ok(None),
    };
    let value = super::selection::representative(representatives, value);
    let ty = all_values
        .get(value.index())
        .map(|value| value.ty())
        .ok_or(CompileError::InvalidValue(value))?;
    let slot =
        StateSlot::decode(instruction.aux()).ok_or(CompileError::InvalidInstruction(inst))?;
    let register = match ty {
        Type::V128 => match bindings.vector(slot, ty) {
            Some(super::StateBinding::Register(register)) => StaticRegister::Vector(register),
            Some(super::StateBinding::Memory(_)) | None => return Ok(None),
        },
        _ => match bindings.gpr(slot, ty) {
            Some(super::StateBinding::Register(register)) => StaticRegister::Gpr(register),
            Some(super::StateBinding::Memory(_)) | None => return Ok(None),
        },
    };
    Ok(Some(StaticAccess {
        value,
        register,
        kind,
    }))
}

const fn static_access_kind(opcode: Opcode) -> Option<StaticAccessKind> {
    match opcode {
        Opcode::ReadState => Some(StaticAccessKind::Read),
        Opcode::WriteState => Some(StaticAccessKind::Write),
        _ => None,
    }
}

const fn is_static_access(opcode: Opcode) -> bool {
    static_access_kind(opcode).is_some()
}

#[cold]
#[inline(never)]
fn break_static_preference(
    preferences: &mut [Option<StaticRegister>],
    gprs: &mut [Option<ValueId>; 32],
    vectors: &mut [Option<ValueId>; 32],
    register: StaticRegister,
) {
    let value = match register {
        StaticRegister::Gpr(register) => gprs[register.index() as usize].take(),
        StaticRegister::Vector(register) => vectors[register.index() as usize].take(),
    };
    if let Some(value) = value
        && preferences.get(value.index()).copied().flatten() == Some(register)
    {
        preferences[value.index()] = None;
    }
}

fn next_static(
    gprs: &[Option<ValueId>; 32],
    vectors: &[Option<ValueId>; 32],
    register: StaticRegister,
) -> Option<ValueId> {
    match register {
        StaticRegister::Gpr(register) => gprs[register.index() as usize],
        StaticRegister::Vector(register) => vectors[register.index() as usize],
    }
}

fn previous_real_instruction(
    superblock: &SuperBlock,
    instructions: &[aarch64_ir::InstId],
    index: usize,
) -> Option<aarch64_ir::InstId> {
    let mut index = index;
    while index != 0 {
        index -= 1;
        let inst = instructions[index];
        let opcode = superblock.instruction(inst)?.opcode();
        if opcode != Opcode::Nop {
            return Some(inst);
        }
    }
    None
}

#[inline]
fn is_immediate(superblock: &SuperBlock, value: ValueId) -> bool {
    superblock
        .value(value)
        .is_some_and(|record| record.is_immediate())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_register_access_is_explicit_state_only() {
        for &opcode in Opcode::ALL {
            assert_eq!(
                is_static_access(opcode),
                matches!(opcode, Opcode::ReadState | Opcode::WriteState),
                "{opcode:?} has an unexpected static register access classification"
            );
        }
    }

    #[test]
    #[should_panic(expected = "distinct instruction inputs share")]
    fn input_verifier_rejects_register_aliases_between_distinct_values() {
        let lhs = ValueId::from_index(0).unwrap_or_else(|| unreachable!());
        let rhs = ValueId::from_index(1).unwrap_or_else(|| unreachable!());
        let mut lhs_input = AllocatedOperand::pending(lhs, OperandRole::input(false));
        let mut rhs_input = AllocatedOperand::pending(rhs, OperandRole::input(false));
        lhs_input.assign(PhysicalRegister(1));
        rhs_input.assign(PhysicalRegister(1));

        verify_input_registers(&[lhs_input, rhs_input], &[lhs, rhs]);
    }

    #[test]
    fn input_verifier_allows_repeated_uses_of_one_value() {
        let value = ValueId::from_index(0).unwrap_or_else(|| unreachable!());
        let mut first = AllocatedOperand::pending(value, OperandRole::input(false));
        let mut second = AllocatedOperand::pending(value, OperandRole::input(false));
        first.assign(PhysicalRegister(1));
        second.assign(PhysicalRegister(1));

        verify_input_registers(&[first, second], &[value]);
    }

    #[test]
    fn recovery_operand_inherits_late_from_same_instruction_input() {
        let value = ValueId::from_index(0).unwrap_or_else(|| unreachable!());
        let mut allocations = Vec::new();
        let mut last_inputs = [(0_u32, 0_u32); 1];
        {
            let mut operands = InstructionOperands::new(&mut allocations, &mut last_inputs);
            operands.push(value, OperandRole::input(true));
            operands.push(value, OperandRole::recovery(false));
        }
        assert!(allocations[0].is_late());
        assert!(!allocations[0].kills());
        assert!(allocations[1].is_recovery());
        assert!(allocations[1].is_late());
        assert!(allocations[1].kills());
    }
}
