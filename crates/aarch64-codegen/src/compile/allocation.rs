use alloc::vec::Vec;

use aarch64_ir::{
    ArenaId, BlockId, FlagMask, OpProperties, Opcode, StateSlot, SuperBlock, Type, ValueDef,
    ValueId,
};

use crate::{Gpr, GprClass, Register, RegisterClass, RegisterSet, VectorClass, VectorRegister};

use super::layout::Layout;
use super::scratch::BufferPool;
use super::selection::{
    is_scalar, read_view, uses_vector_register, value_representatives, visit_inputs,
    visit_terminator_inputs,
};
use super::{CompileConfig, CompileError, RegisterBank, StateBindings};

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
    const KILL: u32 = 1 << 23;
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
    representatives: Vec<ValueId>,
    retained_count: usize,
    fixed_gprs: RegisterSet<GprClass>,
    fixed_vectors: RegisterSet<VectorClass>,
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

    /// Returns this allocation's buffers to the pool.
    pub(super) fn recycle(self, pool: &BufferPool) {
        pool.give_values(self.representatives);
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
        let representatives = value_representatives(superblock, pool.take_values());
        let retained_count = layout.instruction_count();
        let flags = bindings.flags();
        let fixed_gprs = bindings.fixed_gprs().with(flags.pf()).with(flags.af());
        let fixed_vectors = bindings.fixed_vectors();
        let root = root.map(|value| representatives[value.index()]);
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
        } = OperandInfo::build(
            superblock,
            &representatives,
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
            representatives,
            retained_count,
            fixed_gprs,
            fixed_vectors,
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
            representatives,
            fixed_gprs,
            fixed_vectors,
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
            spill_slots,
            current_locations,
            current_next_uses,
            root,
            retained_count: _,
        } = self;
        BlockAllocator::new(
            superblock,
            layout,
            representatives,
            *fixed_gprs,
            *fixed_vectors,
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
        )
        .run()
    }

    pub(super) fn location(
        &self,
        superblock: &SuperBlock,
        _block: BlockId,
        instruction: Option<(usize, aarch64_ir::InstId)>,
        value: ValueId,
    ) -> Option<Location> {
        let Some((position, inst)) = instruction else {
            let value = super::selection::read_view(superblock, value).ok()?;
            let value = self.representative(value);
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
        let value = self.representative(value);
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

    pub(super) fn input_location(
        &self,
        position: usize,
        value: ValueId,
        hint: usize,
    ) -> Option<(Option<Location>, usize)> {
        let (start, end) = self.input_ranges.get(position)?.indices();
        let allocated = self.allocated_operands.get(start..end)?;
        let value = self.representative(value);
        if let Some(operand) = allocated.get(hint)
            && operand.value() == value
        {
            return Some((self.operand_location(*operand), hint + 1));
        }
        let index = allocated
            .iter()
            .position(|operand| operand.value() == value)?;
        let operand = allocated[index];
        Some((self.operand_location(operand), index + 1))
    }

    fn operand_location(&self, operand: AllocatedOperand) -> Option<Location> {
        operand
            .register()
            .and_then(PhysicalRegister::get)
            .or_else(|| {
                operand.is_recovery().then(|| {
                    let value = self.representative(operand.value());
                    self.spill_slots
                        .get(value.index())
                        .copied()
                        .flatten()
                        .map(Location::Spill)
                })?
            })
    }

    pub(super) fn representative(&self, value: ValueId) -> ValueId {
        self.representatives[value.index()]
    }

    pub(super) fn moves_before(
        &self,
        position: usize,
    ) -> impl Iterator<Item = AllocationMove> + '_ {
        let (start, end) = self.move_range(position);
        self.moves[start..end].iter().copied()
    }

    pub(super) fn has_moves_before(&self, position: usize) -> bool {
        let (start, end) = self.move_range(position);
        start != end
    }

    pub(super) fn is_redundant_state_access(&self, position: usize) -> bool {
        self.static_accesses
            .get(position)
            .is_some_and(Option::is_some)
    }

    fn move_range(&self, position: usize) -> (usize, usize) {
        self.move_ranges[position].indices()
    }

    pub(super) const fn spill_bytes(&self) -> u32 {
        self.spill_bytes
    }

    pub(super) fn contains(&self, superblock: &SuperBlock, value: ValueId) -> bool {
        let value = self.representative(value);
        superblock.use_count(value).is_some_and(|uses| uses != 0)
    }

    pub(super) const fn retained_count(&self) -> usize {
        self.retained_count
    }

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

struct OperandInfo {
    ranges: Vec<IndexRange>,
    allocations: Vec<AllocatedOperand>,
    next: Vec<u32>,
    first_next: Vec<u32>,
    preferences: Vec<Option<StaticRegister>>,
    static_accesses: Vec<Option<StaticAccess>>,
}

impl OperandInfo {
    #[inline(never)]
    fn build<B: StateBindings>(
        superblock: &SuperBlock,
        representatives: &[ValueId],
        layout: &Layout,
        bindings: &B,
        root: Option<ValueId>,
        precise_fault_flags: bool,
        pool: &BufferPool,
    ) -> Result<Self, CompileError> {
        let mut info = Self {
            ranges: pool.take_ranges(),
            allocations: pool.take_allocated_operands(),
            next: pool.take_positions(),
            first_next: pool.take_positions(),
            preferences: pool.take_static_registers(),
            static_accesses: pool.take_static_accesses(),
        };
        info.ranges
            .resize(layout.instruction_count(), IndexRange::EMPTY);
        info.static_accesses
            .resize(layout.instruction_count(), None);
        info.next.clear();
        info.first_next.clear();
        info.first_next.resize(superblock.value_count(), 0);
        info.preferences.resize(superblock.value_count(), None);

        let root_block = root.and_then(|_| layout.blocks().last().copied());
        let mut last_inputs = pool.take_positions();
        last_inputs.clear();
        last_inputs.resize(superblock.value_count(), 0);
        let mut next_uses = pool.take_positions();
        next_uses.clear();
        next_uses.resize(superblock.value_count(), 0);
        for &block in layout.blocks() {
            let mut next_gpr = [None; 32];
            let mut next_vector = [None; 32];
            visit_terminator_inputs(superblock, block, |value| {
                let value = representatives[value.index()];
                let slot = last_inputs
                    .get_mut(value.index())
                    .ok_or(CompileError::InvalidValue(value))?;
                *slot = TERMINATOR_USE;
                next_uses[value.index()] = 1 | HAS_LOWERING_USE;
                Ok(())
            })?;
            if root_block == Some(block)
                && let Some(root) = root
            {
                let root = representatives[root.index()];
                last_inputs[root.index()] = TERMINATOR_USE;
                next_uses[root.index()] = 1 | HAS_LOWERING_USE;
            }
            let (block_start, instructions) = layout
                .instruction_slice(block)
                .ok_or(CompileError::InvalidBlock(block))?;
            let mut inherited_preference = None;
            let mut next_position = 2_u32;
            let mut instruction_index = instructions.len();
            while instruction_index != 0 {
                instruction_index -= 1;
                let position = block_start + instruction_index;
                let inst = instructions[instruction_index];
                let instruction = superblock
                    .instruction(inst)
                    .ok_or(CompileError::InvalidInstruction(inst))?;
                for result in 0..instruction.result_count() {
                    let value = superblock
                        .result_id(inst, u16::from(result))
                        .ok_or(CompileError::InvalidInstruction(inst))?;
                    let value = representatives[value.index()];
                    info.first_next[value.index()] = next_uses[value.index()];
                }
                let mut operands =
                    InstructionOperands::new(&mut info.allocations, &mut last_inputs);
                visit_inputs(superblock, representatives, inst, |value, late| {
                    operands.push(value, OperandRole::input(late));
                })?;
                let recovery_early_clobber = instruction
                    .properties()
                    .contains(OpProperties::FAULT_EARLY_CLOBBER);
                if let Some(flags) = superblock.recovery_flags(inst) {
                    let native = flags.native_mask();
                    if precise_fault_flags {
                        for register in [
                            native
                                .contains(FlagMask::PF)
                                .then(|| StaticRegister::Gpr(bindings.flags().pf())),
                            native
                                .contains(FlagMask::AF)
                                .then(|| StaticRegister::Gpr(bindings.flags().af())),
                        ]
                        .into_iter()
                        .flatten()
                        {
                            break_static_preference(
                                &mut info.preferences,
                                &mut next_gpr,
                                &mut next_vector,
                                register,
                            );
                            if inherited_preference
                                .is_some_and(|(_, _, inherited)| inherited == register)
                            {
                                inherited_preference = None;
                            }
                        }
                    }
                    for value in flags.values().into_iter().flatten() {
                        let value = read_view(superblock, value)?;
                        let value = representatives[value.index()];
                        // Recovery metadata can read a spill slot, so its extra
                        // operand never needs to reserve a register. If the same
                        // value is also consumed by the instruction, that normal
                        // operand carries the operation's late-use constraint.
                        operands.push(value, OperandRole::recovery(recovery_early_clobber));
                    }
                }
                for recovery in superblock.recovery_values(inst) {
                    let aarch64_ir::RecoverySource::Value(value) = recovery.source() else {
                        continue;
                    };
                    let value = read_view(superblock, value)?;
                    let value = representatives[value.index()];
                    operands.push(value, OperandRole::recovery(recovery_early_clobber));
                }
                let (input_start, input_end) = operands.finish();
                info.next.resize(input_end, 0);
                for input in (input_start..input_end).rev() {
                    let operand = info.allocations[input];
                    let value = operand.value();
                    info.next[input] = next_uses[value.index()];
                    let lowering = next_uses[value.index()] & HAS_LOWERING_USE
                        | if operand.is_recovery() {
                            0
                        } else {
                            HAS_LOWERING_USE
                        };
                    next_uses[value.index()] = next_position | lowering;
                }
                next_position = next_position.saturating_add(1);
                info.ranges[position] = IndexRange::new(input_start, input_end)?;
                if is_static_access(instruction.opcode()) {
                    info.static_accesses[position] = static_access(
                        superblock,
                        representatives,
                        bindings,
                        inst,
                        &info.allocations[input_start..input_end],
                    )?;
                }
                if let Some(access) = info.static_accesses[position] {
                    info.preferences[access.value.index()] = Some(access.register);
                    set_next_static(&mut next_gpr, &mut next_vector, access);
                }
                for result in 0..instruction.result_count() {
                    let value = superblock
                        .result_id(inst, u16::from(result))
                        .ok_or(CompileError::InvalidInstruction(inst))?;
                    let Some(preferred) = info.preferences[value.index()] else {
                        continue;
                    };
                    let inherited =
                        inherited_preference
                            .take()
                            .is_some_and(|(producer, input, register)| {
                                producer == inst && input == value && register == preferred
                            });
                    let vector_home = matches!(preferred, StaticRegister::Vector(_));
                    let later = next_static(&next_gpr, &next_vector, preferred);
                    let later_same_vector_home = vector_home
                        && later.is_some_and(|next| {
                            next != value
                                && info.preferences.get(next.index()).copied().flatten()
                                    == Some(preferred)
                        });
                    if later.is_some_and(|next| next != value)
                        && !inherited
                        && !later_same_vector_home
                    {
                        info.preferences[value.index()] = None;
                        continue;
                    }
                    // GPR chains stay one hop. Vector chains continue: AESENC
                    // is AESE+AESMC+XOR under one guest IP, and each step
                    // must claim the xmm SRA home.
                    if (!vector_home && inherited)
                        || instruction.result_count() != 1
                        || instruction.properties().contains(OpProperties::MAY_FAULT)
                    {
                        continue;
                    }
                    let producer = if vector_home {
                        previous_real_instruction(superblock, instructions, instruction_index)
                    } else {
                        instruction_index
                            .checked_sub(1)
                            .map(|index| instructions[index])
                    };
                    let Some(producer) = producer else {
                        continue;
                    };
                    let Some(operand) = instruction.opcode().coalesced_operand(result) else {
                        continue;
                    };
                    if instruction.opcode().late_uses() & (1_u16 << operand) != 0 {
                        continue;
                    }
                    let Some(input) = superblock
                        .operands(inst)
                        .and_then(|operands| operands.get(operand as usize))
                        .copied()
                        .map(|value| representatives[value.index()])
                    else {
                        continue;
                    };
                    let Some(ValueDef::Instruction {
                        inst: input_inst,
                        result: 0,
                    }) = superblock.value(input).map(|value| value.definition())
                    else {
                        continue;
                    };
                    let Some(producer_instruction) = superblock.instruction(producer) else {
                        continue;
                    };
                    if input_inst != producer
                        || producer_instruction.result_count() != 1
                        || producer_instruction
                            .properties()
                            .contains(OpProperties::MAY_FAULT)
                        || instruction.source().is_none()
                        || producer_instruction.source().is_none()
                        || (!vector_home && instruction.source() == producer_instruction.source())
                        || info.preferences[input.index()]
                            .is_some_and(|register| register != preferred)
                    {
                        continue;
                    }
                    info.preferences[input.index()] = Some(preferred);
                    inherited_preference = Some((producer, input, preferred));
                }
            }
        }
        pool.give_positions(last_inputs);
        pool.give_positions(next_uses);
        Ok(info)
    }
}

struct InstructionOperands<'a> {
    allocations: &'a mut Vec<AllocatedOperand>,
    last_inputs: &'a mut [u32],
    start: usize,
}

impl<'a> InstructionOperands<'a> {
    fn new(allocations: &'a mut Vec<AllocatedOperand>, last_inputs: &'a mut [u32]) -> Self {
        let start = allocations.len();
        Self {
            allocations,
            last_inputs,
            start,
        }
    }

    #[inline(always)]
    fn push(&mut self, value: ValueId, role: OperandRole) {
        if role.is_recovery()
            && let Some(operand) = self.allocations[self.start..]
                .iter_mut()
                .find(|operand| operand.is_recovery() && operand.value() == value)
        {
            if role.is_late() {
                operand.mark_late();
            }
            return;
        }

        let index = self.allocations.len();
        let last = self.last_inputs[value.index()];
        let mut operand = AllocatedOperand::pending(value, role);
        if last == 0 {
            operand.mark_kill();
        } else if last != TERMINATOR_USE
            && last as usize > self.start
            && self.allocations[last as usize - 1].kills()
        {
            // Keep late-use lifetime on the surviving kill. Recovery metadata
            // is appended after normal inputs; transferring the kill without
            // the late bit would free the register before the real use.
            let previous_late = self.allocations[last as usize - 1].is_late();
            self.allocations[last as usize - 1].clear_kill();
            operand.mark_kill();
            if previous_late {
                operand.mark_late();
            }
        }
        self.allocations.push(operand);
        self.last_inputs[value.index()] = u32::try_from(index + 1)
            .unwrap_or_else(|_| unreachable!("operand index is representable"));
    }

    fn finish(self) -> (usize, usize) {
        (self.start, self.allocations.len())
    }
}

const TERMINATOR_USE: u32 = u32::MAX;

trait AllocClass: RegisterClass {
    const SPILL_SIZE: u32;
    const SPILL_ALIGN: u32;

    fn accepts(ty: Type) -> bool;
    fn bank(config: CompileConfig) -> RegisterBank<Self>;
    fn register(location: Location) -> Option<Register<Self>>;
    fn static_register(register: StaticRegister) -> Option<Register<Self>>;
    fn location(register: Register<Self>) -> Location;
    fn protected(state: &AllocationState<'_>, register: Register<Self>) -> bool;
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
}

#[derive(Copy, Clone)]
struct ActiveValue {
    value: ValueId,
}

struct RegisterFile<C: RegisterClass> {
    fixed: RegisterSet<C>,
    allocatable: RegisterSet<C>,
    occupied: RegisterSet<C>,
    assigned: [Option<ActiveValue>; 32],
    static_values: [Option<ValueId>; 32],
    // Fixed homes read before their first block-local definition.
    live_in: [Option<ValueId>; 32],
}

impl<C: AllocClass> RegisterFile<C> {
    fn new(fixed: RegisterSet<C>, config: CompileConfig) -> Self {
        Self {
            fixed,
            allocatable: C::bank(config).allocatable,
            occupied: RegisterSet::EMPTY,
            assigned: [None; 32],
            static_values: [None; 32],
            live_in: [None; 32],
        }
    }

    fn occupied(&self) -> RegisterSet<C> {
        #[cfg(debug_assertions)]
        {
            let expected = self
                .allocatable
                .iter()
                .filter(|register| {
                    let index = register.index() as usize;
                    self.assigned[index].is_some() || self.live_in[index].is_some()
                })
                .fold(RegisterSet::EMPTY, RegisterSet::with);
            debug_assert_eq!(self.occupied, expected);
        }
        self.occupied
    }

    fn refresh_occupied(&mut self, register: Register<C>) {
        if !self.allocatable.contains(register) {
            return;
        }
        let index = register.index() as usize;
        self.occupied = if self.assigned[index].is_some() || self.live_in[index].is_some() {
            self.occupied.with(register)
        } else {
            self.occupied.without(register)
        };
    }

    fn available_during(&self, before: RegisterSet<C>) -> RegisterSet<C> {
        self.allocatable.difference(before.union(self.occupied()))
    }

    fn commit_static_access(&mut self, access: StaticAccess) {
        let Some(register) = C::static_register(access.register) else {
            return;
        };
        self.static_values[register.index() as usize] = Some(access.value);
        self.live_in[register.index() as usize] = None;
        self.refresh_occupied(register);
    }

    fn commit_static_write(
        &mut self,
        state: &mut AllocationState<'_>,
        access: StaticAccess,
    ) -> Result<(), CompileError> {
        let Some(register) = C::static_register(access.register) else {
            return Ok(());
        };
        let location = C::location(register);
        let current = state.current_locations[access.value.index()].get();
        if current.is_none() && is_immediate(state.superblock, access.value) {
            if state.has_lowering_next_use(access.value) {
                state.relocate(access.value, location);
            }
        } else if current != Some(location) {
            if let Some(old) = state.current_locations[access.value.index()]
                .get()
                .and_then(C::register)
            {
                // Moving the canonical SSA location must not invalidate an
                // older fixed state home that still holds guest-visible state.
                self.unassign(old, access.value);
            }
            state.relocate(access.value, location);
        }
        self.static_values[register.index() as usize] = Some(access.value);
        self.live_in[register.index() as usize] = None;
        self.refresh_occupied(register);
        Ok(())
    }

    fn track_static_access(
        &mut self,
        defined: &mut RegisterSet<C>,
        access: StaticAccess,
        kind: StaticAccessKind,
    ) {
        let Some(register) = C::static_register(access.register) else {
            return;
        };
        match kind {
            StaticAccessKind::Read if !defined.contains(register) => {
                self.live_in[register.index() as usize].get_or_insert(access.value);
                self.refresh_occupied(register);
            }
            StaticAccessKind::Write => defined.insert(register),
            StaticAccessKind::Read => {}
        }
    }

    fn allocate_value(
        &mut self,
        state: &mut AllocationState<'_>,
        value: ValueId,
        inst: Option<aarch64_ir::InstId>,
    ) -> Result<(), CompileError> {
        let value = state.representatives[value.index()];
        if state.layout.use_count(value) == 0 && state.result.is_none_or(|(root, _)| root != value)
        {
            if state
                .first_next
                .get(value.index())
                .is_some_and(|next| next & NEXT_USE_POSITION_MASK != 0)
            {
                state.spill_new::<C>(value)?;
            }
            return Ok(());
        }
        let ty = state
            .superblock
            .value(value)
            .map(|value| value.ty())
            .ok_or(CompileError::InvalidValue(value))?;
        if !C::accepts(ty) || state.current_locations[value.index()].get().is_some() {
            return Ok(());
        }
        let active = ActiveValue { value };
        if is_immediate(state.superblock, value) && state.layout.use_count(value) <= 1 {
            return Ok(());
        }
        self.allocate(state, active, inst)
    }

    fn prepare_static_access(
        &mut self,
        state: &mut AllocationState<'_>,
        access: StaticAccess,
        inst: aarch64_ir::InstId,
    ) -> Result<(), CompileError> {
        let Some(register) = C::static_register(access.register) else {
            return Ok(());
        };
        let index = register.index() as usize;
        let resident = self.assigned[index]
            .or_else(|| self.static_values[index].map(|value| ActiveValue { value }));
        let Some(resident) = resident else {
            return Ok(());
        };
        if resident.value == access.value {
            return Ok(());
        }
        self.evict_fixed(state, resident, register, Some(inst))
    }

    fn fill_operand(
        &mut self,
        state: &mut AllocationState<'_>,
        value: ValueId,
        inst: aarch64_ir::InstId,
    ) -> Result<(), CompileError> {
        let value = state.representatives[value.index()];
        let Some(Location::Spill(source)) = state.current_locations[value.index()].get() else {
            return Ok(());
        };
        let ty = state.value_type(value)?;
        if !C::accepts(ty) {
            return Ok(());
        }
        let active = ActiveValue { value };
        let register = self
            .preferred_register(state, value)
            .filter(|&register| self.register_is_free_for(register, value))
            .or_else(|| self.free_register(state, active));
        let register = if let Some(register) = register {
            register
        } else if let Some((register, resident)) = self.spill_candidate(state, active)? {
            self.unassign(register, resident.value);
            self.spill_resident(state, resident, register, Some(inst))?;
            register
        } else {
            return Err(CompileError::Allocation(AllocationError::InputPressure {
                inst,
                value,
                recovery: false,
            }));
        };
        let destination = C::location(register);
        state.moves.push(AllocationMove {
            source: Location::Spill(source),
            destination,
            ty,
        });
        state.relocate(value, destination);
        self.assigned[register.index() as usize] = Some(active);
        self.refresh_occupied(register);
        Ok(())
    }

    fn allocate(
        &mut self,
        state: &mut AllocationState<'_>,
        active: ActiveValue,
        inst: Option<aarch64_ir::InstId>,
    ) -> Result<(), CompileError> {
        let pending_same_source_fault = state.value_source_has_pending_fault(active.value);
        if !pending_same_source_fault
            && let Some(register) = self.preferred_register(state, active.value)
        {
            if self.register_is_free_for(register, active.value) {
                self.assign(state, active, register);
                return Ok(());
            }
            if !self.live_in_conflicts(register, active.value)
                && self.claim_preferred(state, active, register, inst)?
            {
                return Ok(());
            }
        }
        if !pending_same_source_fault && let Some(register) = self.coalesced_register(state, active)
        {
            self.assign(state, active, register);
            return Ok(());
        }
        if let Some(register) = self.free_register(state, active) {
            self.assign(state, active, register);
        } else if let Some((register, resident)) = self.spill_candidate(state, active)? {
            self.unassign(register, resident.value);
            self.spill_resident(state, resident, register, inst)?;
            self.assign(state, active, register);
        } else {
            state.spill_new::<C>(active.value)?;
        }
        Ok(())
    }

    fn claim_preferred(
        &mut self,
        state: &mut AllocationState<'_>,
        active: ActiveValue,
        register: Register<C>,
        inst: Option<aarch64_ir::InstId>,
    ) -> Result<bool, CompileError> {
        let index = register.index() as usize;
        let Some(resident) = self.assigned[index]
            .or_else(|| self.static_values[index].map(|value| ActiveValue { value }))
        else {
            return Ok(false);
        };
        if resident.value == active.value {
            return Ok(true);
        }
        if state.is_late_input(resident.value) {
            return Ok(false);
        }
        if self.assigned[index].is_none()
            && state.current_locations[resident.value.index()].get() != Some(C::location(register))
            && self.coalesced_input(state, active) == Some(resident.value)
            && state.assign_input_alias(resident.value, C::location(register))
        {
            self.static_values[index] = None;
            self.assign(state, active, register);
            return Ok(true);
        }

        self.evict_fixed(state, resident, register, inst)?;
        self.assign(state, active, register);
        Ok(true)
    }

    fn evict_fixed(
        &mut self,
        state: &mut AllocationState<'_>,
        resident: ActiveValue,
        register: Register<C>,
        inst: Option<aarch64_ir::InstId>,
    ) -> Result<(), CompileError> {
        self.unassign(register, resident.value);
        self.static_values[register.index() as usize] = None;
        if state.current_locations[resident.value.index()].get() != Some(C::location(register)) {
            return Ok(());
        }
        if state.next_use(resident.value) == 0 {
            state.current_locations[resident.value.index()] = PackedLocation::NONE;
            return Ok(());
        }
        self.relocate(state, resident, register, inst)
    }

    fn relocate(
        &mut self,
        state: &mut AllocationState<'_>,
        resident: ActiveValue,
        register: Register<C>,
        inst: Option<aarch64_ir::InstId>,
    ) -> Result<(), CompileError> {
        if inst.is_none() {
            state.spill_new::<C>(resident.value)?;
            return Ok(());
        }
        let ty = state.value_type(resident.value)?;
        let preferred = state
            .next_static_register::<C>(resident.value)
            .filter(|&candidate| {
                candidate != register
                    && !C::protected(state, candidate)
                    && !state.current_input_uses(C::location(candidate))
            });
        let destination = preferred
            .filter(|&candidate| {
                self.register_is_free(candidate)
                    || self.dead_static_resident(state, candidate).is_some()
            })
            .or_else(|| {
                self.allocatable.iter().find(|&candidate| {
                    self.register_is_free(candidate)
                        && !state.current_input_uses(C::location(candidate))
                })
            });
        let destination = if let Some(destination) = destination {
            if let Some(resident) = self.dead_static_resident(state, destination) {
                self.evict_fixed(state, resident, destination, inst)?;
            }
            self.assign(state, resident, destination);
            C::location(destination)
        } else {
            Location::Spill(state.spill_slot::<C>(resident.value)?)
        };
        state.moves.push(AllocationMove {
            source: C::location(register),
            destination,
            ty,
        });
        if matches!(destination, Location::Spill(_)) {
            state.relocate(resident.value, destination);
        }
        Ok(())
    }

    fn dead_static_resident(
        &self,
        state: &AllocationState<'_>,
        register: Register<C>,
    ) -> Option<ActiveValue> {
        let index = register.index() as usize;
        if self.assigned[index].is_some() {
            return None;
        }
        self.static_values[index]
            .map(|value| ActiveValue { value })
            .filter(|resident| {
                state.next_use(resident.value) == 0 && !state.protects_input(resident.value)
            })
    }

    fn spill_resident(
        &mut self,
        state: &mut AllocationState<'_>,
        resident: ActiveValue,
        register: Register<C>,
        inst: Option<aarch64_ir::InstId>,
    ) -> Result<(), CompileError> {
        if is_immediate(state.superblock, resident.value) {
            state.spill_new::<C>(resident.value)?;
            return Ok(());
        }
        if inst.is_none() {
            state.spill_new::<C>(resident.value)?;
            return Ok(());
        }
        let ty = state.value_type(resident.value)?;
        let destination = Location::Spill(state.spill_slot::<C>(resident.value)?);
        state.moves.push(AllocationMove {
            source: C::location(register),
            destination,
            ty,
        });
        state.relocate(resident.value, destination);
        Ok(())
    }

    fn preferred_register(
        &self,
        state: &AllocationState<'_>,
        value: ValueId,
    ) -> Option<Register<C>> {
        state
            .result
            .filter(|(preferred, _)| *preferred == value)
            .and_then(|(_, register)| C::register(register))
            .or_else(|| {
                state
                    .preferences
                    .get(value.index())
                    .copied()
                    .flatten()
                    .and_then(C::static_register)
            })
    }

    fn spill_candidate(
        &self,
        state: &mut AllocationState<'_>,
        active: ActiveValue,
    ) -> Result<Option<(Register<C>, ActiveValue)>, CompileError> {
        let mut best = None;
        let mut best_distance = u32::MAX;
        for register in self.allocatable.iter() {
            if self.preferred_conflicts(state, register, active) {
                continue;
            }
            let Some(resident) = self.assigned[register.index() as usize] else {
                continue;
            };
            if state
                .result
                .is_some_and(|(value, _)| resident.value == value)
                || state.is_current_result(resident.value)
                || state.protects_input(resident.value)
            {
                continue;
            }
            let mut distance = state.next_use(resident.value);
            if !is_immediate(state.superblock, resident.value) {
                distance = distance.saturating_add(100_000);
            }
            if distance < best_distance {
                best_distance = distance;
                best = Some((register, resident));
            }
        }
        Ok(best)
    }

    fn free_register(
        &self,
        state: &AllocationState<'_>,
        active: ActiveValue,
    ) -> Option<Register<C>> {
        self.allocatable.iter().find(|&register| {
            !self.preferred_conflicts(state, register, active) && self.register_is_free(register)
        })
    }

    fn coalesced_register(
        &self,
        state: &AllocationState<'_>,
        active: ActiveValue,
    ) -> Option<Register<C>> {
        let input = self.coalesced_input(state, active)?;
        let register = state.current_locations[input.index()]
            .get()
            .and_then(C::register)?;
        (self.allocatable.contains(register)
            && !self.preferred_conflicts(state, register, active)
            && self.register_is_free_for(register, active.value))
        .then_some(register)
    }

    fn coalesced_input(&self, state: &AllocationState<'_>, active: ActiveValue) -> Option<ValueId> {
        let ValueDef::Instruction { inst, result } =
            state.superblock.value(active.value)?.definition()
        else {
            return None;
        };
        let result = u8::try_from(result).ok()?;
        let instruction = state.superblock.instruction(inst)?;
        let operand = instruction.opcode().coalesced_operand(result).or_else(|| {
            matches!(
                instruction.opcode(),
                Opcode::Truncate | Opcode::ZeroExtend | Opcode::SignExtend | Opcode::Extract
            )
            .then_some(0)
        })?;
        let input = state
            .superblock
            .operands(inst)?
            .get(operand as usize)
            .copied()?;
        Some(state.representatives[input.index()])
    }

    fn preferred_conflicts(
        &self,
        state: &AllocationState<'_>,
        register: Register<C>,
        active: ActiveValue,
    ) -> bool {
        if C::protected(state, register) {
            return true;
        }
        if state.result.is_some_and(|(value, preferred)| {
            C::register(preferred) == Some(register) && value != active.value
        }) {
            return true;
        }
        self.fixed.contains(register)
            && self.preferred_register(state, active.value) != Some(register)
    }

    fn register_is_free(&self, register: Register<C>) -> bool {
        let index = register.index() as usize;
        self.assigned[index].is_none()
            && self.static_values[index].is_none()
            && self.live_in[index].is_none()
    }

    fn register_is_free_for(&self, register: Register<C>, value: ValueId) -> bool {
        let index = register.index() as usize;
        self.assigned[index].is_none()
            && self.static_values[index].is_none()
            && !self.live_in_conflicts(register, value)
    }

    fn live_in_conflicts(&self, register: Register<C>, value: ValueId) -> bool {
        self.live_in[register.index() as usize].is_some_and(|live_in| live_in != value)
    }

    #[cfg(debug_assertions)]
    fn verify(&self, state: &AllocationState<'_>) {
        for (index, resident) in self.assigned.iter().enumerate() {
            let Some(resident) = resident else {
                continue;
            };
            let register = Register::new(index as u8)
                .unwrap_or_else(|| unreachable!("physical register index"));
            assert_eq!(
                state.current_locations[resident.value.index()].get(),
                Some(C::location(register)),
                "register file and value location disagree for {:?}",
                resident.value,
            );
        }
    }

    fn assign(
        &mut self,
        state: &mut AllocationState<'_>,
        active: ActiveValue,
        register: Register<C>,
    ) {
        state.assign(active.value, C::location(register));
        let index = register.index() as usize;
        self.assigned[index] = Some(active);
        if self.live_in[index] == Some(active.value) {
            self.live_in[index] = None;
        }
        if self.fixed.contains(register) {
            self.static_values[index] = Some(active.value);
        }
        self.refresh_occupied(register);
    }

    fn unassign(&mut self, register: Register<C>, value: ValueId) {
        let resident = &mut self.assigned[register.index() as usize];
        if resident.is_some_and(|range| range.value == value) {
            *resident = None;
            self.refresh_occupied(register);
        }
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
    block: BlockId,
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
        let mut intervening = [false; 32];
        let instructions = self.layout.instructions(self.block)?;
        for (position, _) in instructions {
            if position <= self.current_position {
                continue;
            }
            let Some(access) = self.static_accesses.get(position).copied().flatten() else {
                continue;
            };
            let Some(register) = C::static_register(access.register) else {
                continue;
            };
            if access.value == value {
                return (!intervening[register.index() as usize]).then_some(register);
            }
            intervening[register.index() as usize] = true;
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

    fn value_source_has_pending_fault(&self, value: ValueId) -> bool {
        let Some(ValueDef::Instruction { inst: producer, .. }) =
            self.superblock.value(value).map(|value| value.definition())
        else {
            return false;
        };
        let Some(producer_source) = self
            .superblock
            .instruction(producer)
            .and_then(|instruction| instruction.source())
        else {
            return false;
        };
        let Some((block_start, instructions)) = self.layout.instruction_slice(self.block) else {
            return false;
        };
        let Some(next) = self
            .current_position
            .checked_sub(block_start)
            .and_then(|offset| offset.checked_add(1))
        else {
            return false;
        };
        // Values computed inside a faultable x86 instruction are speculative until
        // the source retires. Do not let register preferences place them in a
        // guest-visible state home before a same-source fault point; recovery must
        // still observe the pre-instruction state if that fault fires.
        for &inst in instructions.get(next..).unwrap_or_default() {
            let Some(instruction) = self.superblock.instruction(inst) else {
                return false;
            };
            if instruction.source() != Some(producer_source) {
                return false;
            }
            if instruction.properties().contains(OpProperties::MAY_FAULT) {
                return true;
            }
        }
        false
    }

    fn record_result(&mut self, result: ValueId) {
        let storage = self.representatives[result.index()];
        if storage == result {
            self.next_uses[storage.index()] = self.first_next[storage.index()];
        }
        self.result_locations[result.index()] = self.current_locations[storage.index()];
    }

    fn record_terminator_value(&mut self, value: ValueId) {
        let value = self.representatives[value.index()];
        self.terminator_locations[value.index()] = self.current_locations[value.index()];
    }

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

#[cfg(debug_assertions)]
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
        let lhs_value = representatives[lhs.value().index()];
        for rhs in inputs[index + 1..].iter().copied() {
            if rhs.is_recovery() || rhs.register() != Some(register) {
                continue;
            }
            let rhs_value = representatives[rhs.value().index()];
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
    gprs: RegisterFile<GprClass>,
    vectors: RegisterFile<VectorClass>,
    native_flags: super::NativeFlags,
    available_gprs: &'a mut [u32],
    available_vectors: &'a mut [u32],
}

impl<'a> BlockAllocator<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        superblock: &'a SuperBlock,
        layout: &'a Layout,
        representatives: &'a [ValueId],
        fixed_gprs: RegisterSet<GprClass>,
        fixed_vectors: RegisterSet<VectorClass>,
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
                block,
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
            },
            gprs: RegisterFile::new(fixed_gprs, config),
            vectors: RegisterFile::new(fixed_vectors, config),
            native_flags: config.flags(),
            available_gprs,
            available_vectors,
        }
    }

    fn reserve_live_ins(&mut self) -> Result<(), CompileError> {
        let (block_start, instructions) = self
            .layout
            .instruction_slice(self.block)
            .ok_or(CompileError::InvalidBlock(self.block))?;
        let mut defined_gprs = RegisterSet::EMPTY;
        let mut defined_vectors = RegisterSet::EMPTY;
        for (offset, &inst) in instructions.iter().enumerate() {
            let position = block_start + offset;
            let Some(access) = self.state.static_accesses.get(position).copied().flatten() else {
                continue;
            };
            let kind = self
                .superblock
                .instruction(inst)
                .and_then(|instruction| static_access_kind(instruction.opcode()))
                .ok_or(CompileError::InvalidInstruction(inst))?;
            match access.register {
                StaticRegister::Gpr(_) => {
                    self.gprs
                        .track_static_access(&mut defined_gprs, access, kind);
                }
                StaticRegister::Vector(_) => {
                    self.vectors
                        .track_static_access(&mut defined_vectors, access, kind);
                }
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn run(mut self) -> Result<(), CompileError> {
        self.reserve_live_ins()?;
        let instructions = self
            .layout
            .instructions(self.block)
            .ok_or(CompileError::InvalidBlock(self.block))?;
        for (position, inst) in instructions {
            let instruction = *self
                .superblock
                .instruction(inst)
                .ok_or(CompileError::InvalidInstruction(inst))?;
            let move_start = self.state.moves.len();
            let (input_start, input_end) = self.input_range(position)?;
            let native_mask = self
                .superblock
                .recovery_flags(inst)
                .map_or(FlagMask::NONE, aarch64_ir::FlagRecovery::native_mask);
            let mut protected_gprs = RegisterSet::EMPTY;
            if native_mask.contains(FlagMask::PF) {
                protected_gprs.insert(self.native_flags.pf());
            }
            if native_mask.contains(FlagMask::AF) {
                protected_gprs.insert(self.native_flags.af());
            }
            self.state
                .begin_instruction(position, inst, input_start, input_end, protected_gprs);
            self.state.advance_next_uses(input_start, input_end);
            let static_access = self.state.static_accesses.get(position).copied().flatten();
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
                        .value(self.state.representatives[value.index()])
                        .map(|value| value.ty())
                        .ok_or(CompileError::InvalidValue(value))?;
                    if GprClass::accepts(ty) {
                        self.gprs.fill_operand(&mut self.state, value, inst)?;
                    } else if VectorClass::accepts(ty) {
                        self.vectors.fill_operand(&mut self.state, value, inst)?;
                    }
                }
            }
            let occupied_gprs = self.gprs.occupied();
            let occupied_vectors = self.vectors.occupied();
            let mut releases_late = false;
            for index in input_start..input_end {
                let allocation = self.state.allocated_operands[index];
                let value = allocation.value();
                let location = self.state.current_locations[value.index()].get();
                let register = if allocation.is_recovery()
                    && matches!(location, Some(Location::Spill(_)))
                {
                    PhysicalRegister::NONE
                } else {
                    location
                        .and_then(PhysicalRegister::new)
                        .or_else(|| {
                            is_immediate(self.superblock, value).then_some(PhysicalRegister::NONE)
                        })
                        .ok_or(CompileError::Allocation(AllocationError::InputPressure {
                            inst,
                            value,
                            recovery: allocation.is_recovery(),
                        }))?
                };
                self.state.allocated_operands[index].assign(register);
                releases_late |= allocation.releases_late();
                if allocation.kills() && !allocation.is_late() && !self.state.is_late_input(value) {
                    self.release_value(value);
                }
            }
            #[cfg(debug_assertions)]
            {
                self.state.verify_inputs();
                self.gprs.verify(&self.state);
                self.vectors.verify(&self.state);
            }
            for result in 0..instruction.result_count() {
                let value = self
                    .superblock
                    .result_id(inst, u16::from(result))
                    .ok_or(CompileError::InvalidInstruction(inst))?;
                self.allocate_value(value, Some(inst))?;
                self.state.record_result(value);
            }
            if releases_late {
                self.release_late(input_start, input_end);
            }
            if let Some(access) = static_access {
                let kind = static_access_kind(instruction.opcode())
                    .ok_or(CompileError::InvalidInstruction(inst))?;
                match (access.register, kind) {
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
            self.state.move_ranges[position] = IndexRange::new(move_start, self.state.moves.len())?;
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
        visit_terminator_inputs(self.superblock, self.block, |value| {
            self.state.record_terminator_value(value);
            Ok(())
        })?;
        if let Some((root, _)) = self.state.result {
            self.state.record_terminator_value(root);
        }
        Ok(())
    }

    fn allocate_value(
        &mut self,
        value: ValueId,
        inst: Option<aarch64_ir::InstId>,
    ) -> Result<(), CompileError> {
        let ty = self
            .superblock
            .value(value)
            .map(|value| value.ty())
            .ok_or(CompileError::InvalidValue(value))?;
        if GprClass::accepts(ty) {
            self.gprs.allocate_value(&mut self.state, value, inst)
        } else if VectorClass::accepts(ty) {
            self.vectors.allocate_value(&mut self.state, value, inst)
        } else {
            Ok(())
        }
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
        let value = self.state.representatives[value.index()];
        match self.state.current_locations[value.index()].get() {
            Some(Location::Gpr(register)) => self.gprs.unassign(register, value),
            Some(Location::Vector(register)) => self.vectors.unassign(register, value),
            Some(Location::Spill(_)) | None => {}
        }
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

fn static_access<B: StateBindings>(
    superblock: &SuperBlock,
    representatives: &[ValueId],
    bindings: &B,
    inst: aarch64_ir::InstId,
    inputs: &[AllocatedOperand],
) -> Result<Option<StaticAccess>, CompileError> {
    let instruction = superblock
        .instruction(inst)
        .ok_or(CompileError::InvalidInstruction(inst))?;
    // PF/AF are implicit flag scratch homes. Several flag-producing lowerings
    // clobber them without explicit StorePf/StoreAf IR, so they must not become
    // canonical SSA locations through static coalescing.
    let value = match instruction.opcode() {
        Opcode::ReadState => superblock
            .result_id(inst, 0)
            .ok_or(CompileError::InvalidInstruction(inst))?,
        Opcode::WriteState => inputs
            .first()
            .copied()
            .map(AllocatedOperand::value)
            .ok_or(CompileError::InvalidInstruction(inst))?,
        _ => return Ok(None),
    };
    let value = representatives[value.index()];
    let ty = superblock
        .value(value)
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
    Ok(Some(StaticAccess { value, register }))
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

fn set_next_static(
    gprs: &mut [Option<ValueId>; 32],
    vectors: &mut [Option<ValueId>; 32],
    access: StaticAccess,
) {
    match access.register {
        StaticRegister::Gpr(register) => gprs[register.index() as usize] = Some(access.value),
        StaticRegister::Vector(register) => vectors[register.index() as usize] = Some(access.value),
    }
}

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

fn is_immediate(superblock: &SuperBlock, value: ValueId) -> bool {
    let Some(record) = superblock.value(value) else {
        return false;
    };
    let ValueDef::Instruction { inst, result: 0 } = record.definition() else {
        return false;
    };
    superblock
        .instruction(inst)
        .is_some_and(|instruction| instruction.opcode() == Opcode::Immediate)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let mut last_inputs = [0_u32; 1];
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
