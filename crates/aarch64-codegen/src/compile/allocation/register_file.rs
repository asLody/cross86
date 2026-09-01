use super::*;

#[derive(Copy, Clone)]
struct ActiveValue {
    value: ValueId,
}

#[derive(Copy, Clone)]
struct CoalescedInput {
    value: ValueId,
    fault_safe: bool,
}

pub(super) struct RegisterFile<C: RegisterClass> {
    fixed: RegisterSet<C>,
    allocatable: RegisterSet<C>,
    writable_before_fault: RegisterSet<C>,
    occupied: RegisterSet<C>,
    assigned: [Option<ActiveValue>; 32],
    static_values: [Option<ValueId>; 32],
    // Fixed homes read before their first block-local definition.
    live_in: [Option<ValueId>; 32],
}

impl<C: AllocClass> RegisterFile<C> {
    pub(super) fn new(fixed: RegisterSet<C>, config: CompileConfig) -> Self {
        Self {
            fixed,
            allocatable: C::bank(config).allocatable,
            writable_before_fault: RegisterSet::EMPTY,
            occupied: RegisterSet::EMPTY,
            assigned: [None; 32],
            static_values: [None; 32],
            live_in: [None; 32],
        }
    }

    pub(super) fn allow_results_before_fault(mut self, registers: RegisterSet<C>) -> Self {
        self.writable_before_fault = registers;
        self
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
        self.occupied = if self.assigned[index].is_some() || self.live_in[index].is_some() {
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
        self.live_in[register.index() as usize] = None;
        self.refresh_occupied(register);
    }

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

    pub(super) fn track_static_access(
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

    pub(super) fn allocate_value(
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

    pub(super) fn fill_operand(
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
        let fault_requires_old_state = state.fault_requires_old_state(active.value);
        if let Some(register) = self.preferred_register(state, active.value)
            && (!fault_requires_old_state || self.writable_before_fault.contains(register))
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
        if let Some(register) = self.coalesced_register(state, active, fault_requires_old_state) {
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
        // Every result of one machine instruction must exist at the same time.
        // Relocating an earlier result here would emit its move before the
        // instruction has produced it.
        if state.is_current_result(resident.value) {
            return Ok(false);
        }
        if state.is_late_input(resident.value) {
            return Ok(false);
        }
        if self.assigned[index].is_none()
            && state.current_locations[resident.value.index()].get() != Some(C::location(register))
            && self
                .coalesced_input(state, active)
                .is_some_and(|input| input.value == resident.value)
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
        fault_requires_old_state: bool,
    ) -> Option<Register<C>> {
        let input = self.coalesced_input(state, active)?;
        if fault_requires_old_state && !input.fault_safe {
            return None;
        }
        let register = state.current_locations[input.value.index()]
            .get()
            .and_then(C::register)?;
        let index = register.index() as usize;
        let can_replace_live_input = input.fault_safe
            && self.assigned[index].is_some_and(|resident| resident.value == input.value)
            && self.static_values[index].is_none_or(|value| value == input.value)
            && state.next_use(input.value) == 0
            && !self.live_in_conflicts(register, active.value);
        let can_replace_static_input = self.assigned[index].is_none()
            && self.static_values[index] == Some(input.value)
            && !self.live_in_conflicts(register, active.value);
        let usable = self.allocatable.contains(register)
            || (self.fixed.contains(register)
                && self.preferred_register(state, active.value) == Some(register));
        (usable
            && !self.preferred_conflicts(state, register, active)
            && (self.register_is_free_for(register, active.value)
                || can_replace_live_input
                || can_replace_static_input))
            .then_some(register)
    }

    fn coalesced_input(
        &self,
        state: &AllocationState<'_>,
        active: ActiveValue,
    ) -> Option<CoalescedInput> {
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
        let fault_safe = instruction
            .properties()
            .contains(OpProperties::FAULT_SAFE_COALESCE);
        let input = state
            .superblock
            .operands(inst)?
            .get(operand as usize)
            .copied()?;
        Some(CoalescedInput {
            value: state.representatives[input.index()],
            fault_safe,
        })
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
    pub(super) fn verify(&self, state: &AllocationState<'_>) {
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

    pub(super) fn unassign(&mut self, register: Register<C>, value: ValueId) {
        let resident = &mut self.assigned[register.index() as usize];
        if resident.is_some_and(|range| range.value == value) {
            *resident = None;
            self.refresh_occupied(register);
        }
    }
}
