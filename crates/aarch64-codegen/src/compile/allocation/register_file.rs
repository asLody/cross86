use super::*;

#[derive(Copy, Clone)]
struct ActiveValue {
    value: ValueId,
}

pub(super) struct RegisterFile<C: RegisterClass> {
    fixed: RegisterSet<C>,
    allocatable: RegisterSet<C>,
    occupied: RegisterSet<C>,
    static_occupied: RegisterSet<C>,
    live_in_mask: RegisterSet<C>,
    dirty: RegisterSet<C>,
    assigned: [Option<ActiveValue>; 32],
    static_values: [Option<ValueId>; 32],
    live_in: [Option<ValueId>; 32],
}

impl<C: AllocClass> RegisterFile<C> {
    pub(super) fn new(fixed: RegisterSet<C>, config: CompileConfig) -> Self {
        Self {
            fixed,
            allocatable: C::bank(config).allocatable,
            occupied: RegisterSet::EMPTY,
            static_occupied: RegisterSet::EMPTY,
            live_in_mask: RegisterSet::EMPTY,
            dirty: RegisterSet::EMPTY,
            assigned: [None; 32],
            static_values: [None; 32],
            live_in: [None; 32],
        }
    }

    pub(super) fn reset(&mut self) {
        let mut dirty = self.dirty.bits();
        while dirty != 0 {
            let index = dirty.trailing_zeros() as usize;
            dirty &= dirty - 1;
            self.assigned[index] = None;
            self.static_values[index] = None;
            self.live_in[index] = None;
        }
        self.occupied = RegisterSet::EMPTY;
        self.static_occupied = RegisterSet::EMPTY;
        self.live_in_mask = RegisterSet::EMPTY;
        self.dirty = RegisterSet::EMPTY;
        #[cfg(debug_assertions)]
        {
            debug_assert!(self.assigned.iter().all(Option::is_none));
            debug_assert!(self.static_values.iter().all(Option::is_none));
            debug_assert!(self.live_in.iter().all(Option::is_none));
        }
    }

    pub(super) fn occupied(&self) -> RegisterSet<C> {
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
        self.occupied = if self.assigned[index].is_some() || self.live_in_mask.contains(register) {
            self.occupied.with(register)
        } else {
            self.occupied.without(register)
        };
    }

    pub(super) fn available_during(&self, before: RegisterSet<C>) -> RegisterSet<C> {
        self.allocatable.difference(before.union(self.occupied()))
    }

    pub(super) fn commit_static_access(&mut self, access: StaticAccess) {
        let Some(register) = C::static_register(access.register) else {
            return;
        };
        self.static_values[register.index() as usize] = Some(access.value);
        self.static_occupied.insert(register);
        self.dirty.insert(register);
        self.live_in[register.index() as usize] = None;
        self.live_in_mask = self.live_in_mask.without(register);
        self.refresh_occupied(register);
    }

    #[inline(never)]
    pub(super) fn commit_static_write(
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
                self.unassign(old, access.value);
            }
            state.relocate(access.value, location);
        }
        self.static_values[register.index() as usize] = Some(access.value);
        self.static_occupied.insert(register);
        self.dirty.insert(register);
        self.live_in[register.index() as usize] = None;
        self.live_in_mask = self.live_in_mask.without(register);
        self.refresh_occupied(register);
        Ok(())
    }

    pub(super) fn reserve_live_in(&mut self, register: Register<C>, value: ValueId) {
        self.live_in[register.index() as usize] = Some(value);
        self.live_in_mask.insert(register);
        self.dirty.insert(register);
        self.refresh_occupied(register);
    }

    pub(super) fn allocate_value(
        &mut self,
        state: &mut AllocationState<'_>,
        value: ValueId,
        inst: aarch64_ir::InstId,
        instruction: aarch64_ir::Instruction,
        result_index: u8,
        value_is_immediate: bool,
    ) -> Result<(), CompileError> {
        let uses = state.layout.use_count(value);
        if uses == 0 && state.result.is_none_or(|(root, _)| root != value) {
            if state
                .first_next
                .get(value.index())
                .is_some_and(|next| next & NEXT_USE_POSITION_MASK != 0)
            {
                state.spill_new::<C>(value)?;
            }
            return Ok(());
        }
        if state.current_locations[value.index()] != PackedLocation::NONE {
            return Ok(());
        }
        if value_is_immediate && uses <= 1 {
            return Ok(());
        }
        let active = ActiveValue { value };
        self.allocate(state, active, inst, instruction, result_index)
    }

    #[inline(never)]
    pub(super) fn prepare_static_access(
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

    #[cold]
    #[inline(never)]
    pub(super) fn fill_operand(
        &mut self,
        state: &mut AllocationState<'_>,
        value: ValueId,
        inst: aarch64_ir::InstId,
    ) -> Result<(), CompileError> {
        let value = super::super::selection::representative(state.representatives, value);
        let Some(Location::Spill(source)) = state.current_locations[value.index()].get() else {
            return Ok(());
        };
        let ty = state.value_type(value)?;
        if !C::accepts(ty) {
            return Ok(());
        }
        let active = ActiveValue { value };
        let preferred = self.preferred_register(state, value);
        let register = preferred
            .filter(|&register| self.register_is_free_for(register, value))
            .or_else(|| self.free_register(state, active, preferred));
        let register = if let Some(register) = register {
            register
        } else if let Some((register, resident)) = self.spill_candidate(state, active, preferred)? {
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
        self.dirty.insert(register);
        self.refresh_occupied(register);
        Ok(())
    }

    fn allocate(
        &mut self,
        state: &mut AllocationState<'_>,
        active: ActiveValue,
        inst: aarch64_ir::InstId,
        instruction: aarch64_ir::Instruction,
        result_index: u8,
    ) -> Result<(), CompileError> {
        let pending_same_source_fault = state.current_source_has_pending_fault()
            && !state.current_result_is_static_read(active.value)
            && !state.allows_fault_flag_preference(active.value);
        let preferred = self.preferred_register(state, active.value);
        if !pending_same_source_fault && let Some(register) = preferred {
            if self.register_is_free_for(register, active.value) {
                self.assign(state, active, register);
                return Ok(());
            }
            if !self.live_in_conflicts(register, active.value)
                && self.claim_preferred(state, active, register, inst, instruction, result_index)?
            {
                return Ok(());
            }
        }
        if !pending_same_source_fault
            && let Some(register) =
                self.coalesced_register(state, active, preferred, instruction, result_index)
        {
            self.assign(state, active, register);
            return Ok(());
        }
        if let Some(register) = self.free_register(state, active, preferred) {
            self.assign(state, active, register);
        } else if let Some((register, resident)) = self.spill_candidate(state, active, preferred)? {
            self.unassign(register, resident.value);
            self.spill_resident(state, resident, register, Some(inst))?;
            self.assign(state, active, register);
        } else {
            state.spill_new::<C>(active.value)?;
        }
        Ok(())
    }

    #[inline(never)]
    fn claim_preferred(
        &mut self,
        state: &mut AllocationState<'_>,
        active: ActiveValue,
        register: Register<C>,
        inst: aarch64_ir::InstId,
        instruction: aarch64_ir::Instruction,
        result_index: u8,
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
        if state.is_current_result(resident.value) {
            return Ok(false);
        }
        if state.is_late_input(resident.value) {
            return Ok(false);
        }
        if self.assigned[index].is_none()
            && state.current_locations[resident.value.index()].get() != Some(C::location(register))
            && self.coalesced_input(state, active, instruction, result_index)
                == Some(resident.value)
            && state.assign_input_alias(resident.value, C::location(register))
        {
            self.static_values[index] = None;
            self.static_occupied = self.static_occupied.without(register);
            self.assign(state, active, register);
            return Ok(true);
        }

        self.evict_fixed(state, resident, register, Some(inst))?;
        self.assign(state, active, register);
        Ok(true)
    }

    #[inline(never)]
    fn evict_fixed(
        &mut self,
        state: &mut AllocationState<'_>,
        resident: ActiveValue,
        register: Register<C>,
        inst: Option<aarch64_ir::InstId>,
    ) -> Result<(), CompileError> {
        self.unassign(register, resident.value);
        self.static_values[register.index() as usize] = None;
        self.static_occupied = self.static_occupied.without(register);
        if state.current_locations[resident.value.index()].get() != Some(C::location(register)) {
            return Ok(());
        }
        if state.next_use(resident.value) == 0 {
            state.current_locations[resident.value.index()] = PackedLocation::NONE;
            return Ok(());
        }
        self.relocate(state, resident, register, inst)
    }

    #[inline(never)]
    fn relocate(
        &mut self,
        state: &mut AllocationState<'_>,
        resident: ActiveValue,
        register: Register<C>,
        inst: Option<aarch64_ir::InstId>,
    ) -> Result<(), CompileError> {
        if is_immediate(state.superblock, resident.value) || inst.is_none() {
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
                let mut input_used = RegisterSet::EMPTY;
                for &operand in &state.allocated_operands[state.input_start..state.input_end] {
                    if (!operand.is_recovery() || operand.is_late())
                        && let Some(reg) = operand
                            .register()
                            .and_then(PhysicalRegister::get)
                            .and_then(C::register)
                    {
                        input_used.insert(reg);
                    }
                }
                let candidate = self
                    .allocatable
                    .difference(
                        self.occupied
                            .union(self.static_occupied)
                            .union(C::protected_set(state))
                            .union(input_used),
                    )
                    .first();
                #[cfg(debug_assertions)]
                {
                    let expected = self.allocatable.iter().find(|&candidate| {
                        self.register_is_free(candidate)
                            && !C::protected(state, candidate)
                            && !state.current_input_uses(C::location(candidate))
                    });
                    debug_assert_eq!(candidate, expected);
                }
                candidate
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

    #[cold]
    #[inline(never)]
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

    #[inline(always)]
    fn preferred_register(
        &self,
        state: &AllocationState<'_>,
        value: ValueId,
    ) -> Option<Register<C>> {
        if let Some((preferred, register)) = state.result
            && preferred == value
        {
            return C::register(register);
        }
        state.preferences[value.index()].and_then(C::static_register)
    }

    #[cold]
    #[inline(never)]
    fn spill_candidate(
        &self,
        state: &mut AllocationState<'_>,
        active: ActiveValue,
        preferred: Option<Register<C>>,
    ) -> Result<Option<(Register<C>, ActiveValue)>, CompileError> {
        let mut best = None;
        let mut best_distance = u32::MAX;
        for register in self.allocatable.iter() {
            if self.preferred_conflicts(state, register, active, preferred) {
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
        preferred: Option<Register<C>>,
    ) -> Option<Register<C>> {
        let mut disallowed = self
            .occupied
            .union(self.static_occupied)
            .union(C::protected_set(state));
        if let Some((value, preferred_result)) = state.result
            && value != active.value
            && let Some(register) = C::register(preferred_result)
        {
            disallowed = disallowed.with(register);
        }
        let fixed = match preferred {
            Some(preferred) => self.fixed.without(preferred),
            None => self.fixed,
        };
        disallowed = disallowed.union(fixed);
        let candidate = self.allocatable.difference(disallowed).first();
        #[cfg(debug_assertions)]
        {
            let expected = self.allocatable.iter().find(|&register| {
                !self.preferred_conflicts(state, register, active, preferred)
                    && self.register_is_free(register)
            });
            debug_assert_eq!(candidate, expected);
        }
        candidate
    }

    fn coalesced_register(
        &self,
        state: &AllocationState<'_>,
        active: ActiveValue,
        preferred: Option<Register<C>>,
        instruction: aarch64_ir::Instruction,
        result_index: u8,
    ) -> Option<Register<C>> {
        let input = self.coalesced_input(state, active, instruction, result_index)?;
        let register = state.current_locations[input.index()]
            .get()
            .and_then(C::register)?;
        (self.allocatable.contains(register)
            && !self.preferred_conflicts(state, register, active, preferred)
            && self.register_is_free_for(register, active.value))
        .then_some(register)
    }

    fn coalesced_input(
        &self,
        state: &AllocationState<'_>,
        active: ActiveValue,
        instruction: aarch64_ir::Instruction,
        result_index: u8,
    ) -> Option<ValueId> {
        let (def_instruction, result) = if instruction.result_start() as usize
            + usize::from(result_index)
            == active.value.index()
        {
            (instruction, result_index)
        } else {
            let ValueDef::Instruction { inst, result } =
                state.superblock.value(active.value)?.definition()
            else {
                return None;
            };
            let result = u8::try_from(result).ok()?;
            let instruction = *state.superblock.instruction(inst)?;
            (instruction, result)
        };
        let operand = def_instruction
            .opcode()
            .coalesced_operand(result)
            .or_else(|| {
                matches!(
                    def_instruction.opcode(),
                    Opcode::Truncate | Opcode::ZeroExtend | Opcode::SignExtend | Opcode::Extract
                )
                .then_some(0)
            })?;
        let input = state
            .superblock
            .instruction_operands(&def_instruction)?
            .get(operand as usize)
            .copied()?;
        Some(super::super::selection::representative(state.representatives, input))
    }

    fn preferred_conflicts(
        &self,
        state: &AllocationState<'_>,
        register: Register<C>,
        active: ActiveValue,
        preferred: Option<Register<C>>,
    ) -> bool {
        if C::protected(state, register) {
            return true;
        }
        if state.result.is_some_and(|(value, preferred_result)| {
            C::register(preferred_result) == Some(register) && value != active.value
        }) {
            return true;
        }
        self.fixed.contains(register) && preferred != Some(register)
    }

    fn register_is_free(&self, register: Register<C>) -> bool {
        let index = register.index() as usize;
        self.assigned[index].is_none()
            && self.static_values[index].is_none()
            && self.live_in[index].is_none()
    }

    #[inline(always)]
    fn register_is_free_for(&self, register: Register<C>, value: ValueId) -> bool {
        if self.allocatable.contains(register)
            && !self.occupied.contains(register)
            && !self.static_occupied.contains(register)
        {
            return true;
        }
        let index = register.index() as usize;
        self.assigned[index].is_none()
            && self.static_values[index].is_none()
            && !self.live_in_conflicts(register, value)
    }

    fn live_in_conflicts(&self, register: Register<C>, value: ValueId) -> bool {
        self.live_in[register.index() as usize].is_some_and(|live_in| live_in != value)
    }

    #[cfg(debug_assertions)]
    pub(super) fn verify(&self, state: &AllocationState<'_>) {
        let mut expected_static = RegisterSet::EMPTY;
        for (index, slot) in self.static_values.iter().enumerate() {
            if slot.is_some()
                && let Some(register) = Register::new(index as u8)
            {
                expected_static.insert(register);
            }
        }
        debug_assert_eq!(self.static_occupied, expected_static);
        let mut expected_live_in = RegisterSet::EMPTY;
        for (index, slot) in self.live_in.iter().enumerate() {
            if slot.is_some()
                && let Some(register) = Register::new(index as u8)
            {
                expected_live_in.insert(register);
            }
        }
        debug_assert_eq!(self.live_in_mask, expected_live_in);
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
        self.dirty.insert(register);
        if self.live_in[index] == Some(active.value) {
            self.live_in[index] = None;
            self.live_in_mask = self.live_in_mask.without(register);
        }
        if self.fixed.contains(register) {
            self.static_values[index] = Some(active.value);
            self.static_occupied.insert(register);
        }
        if self.allocatable.contains(register) {
            self.occupied.insert(register);
        }
    }

    #[inline(always)]
    pub(super) fn unassign(&mut self, register: Register<C>, value: ValueId) {
        let resident = &mut self.assigned[register.index() as usize];
        if resident.is_some_and(|range| range.value == value) {
            *resident = None;
            if self.allocatable.contains(register) && !self.live_in_mask.contains(register) {
                self.occupied = self.occupied.without(register);
            }
        }
    }
}
