use super::*;

pub(super) struct OperandInfo {
    pub(super) ranges: Vec<IndexRange>,
    pub(super) allocations: Vec<AllocatedOperand>,
    pub(super) next: Vec<u32>,
    pub(super) first_next: Vec<u32>,
    pub(super) preferences: Vec<Option<StaticRegister>>,
    pub(super) static_accesses: Vec<Option<StaticAccess>>,
    pub(super) static_access_ranges: Vec<(u32, u32)>,
    pub(super) static_access_list: Vec<(u32, StaticAccess)>,
    pub(super) live_in_ranges: Vec<(u32, u32)>,
    pub(super) live_ins: Vec<(StaticRegister, ValueId)>,
}

impl OperandInfo {
    #[inline(never)]
    pub(super) fn build<B: StateBindings>(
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
            static_access_ranges: pool.take_block_ranges(),
            static_access_list: pool.take_static_access_list(),
            live_in_ranges: pool.take_block_ranges(),
            live_ins: pool.take_live_ins(),
        };
        let machine_inputs_len = layout.machine_inputs_len();
        info.ranges
            .resize(layout.instruction_count(), IndexRange::EMPTY);
        info.static_accesses
            .resize(layout.instruction_count(), None);
        info.static_access_ranges
            .resize(layout.blocks().len(), (0, 0));
        info.live_in_ranges.resize(layout.blocks().len(), (0, 0));
        info.allocations.reserve(machine_inputs_len);
        info.next.clear();
        info.next.reserve(machine_inputs_len);
        info.first_next.clear();
        info.first_next.resize(superblock.value_count(), 0);
        info.preferences.resize(superblock.value_count(), None);

        let all_instructions = superblock.instruction_slice();
        let all_values = superblock.value_slice();
        let has_alias = superblock.has_alias();
        let collect_rmw = !precise_fault_flags && superblock.has_aux_flag_store();
        let mut rmw_stores = pool.take_rmw_stores();
        let root_block = root.and_then(|_| layout.blocks().last().copied());
        let mut value_state = pool.take_block_ranges();
        value_state.resize(superblock.value_count(), (0, 0));
        let mut next_gpr = [None; 32];
        let mut next_vector = [None; 32];
        let mut live_in_gpr: [Option<ValueId>; 32] = [None; 32];
        let mut live_in_vector: [Option<ValueId>; 32] = [None; 32];
        let mut dirty_gpr = 0_u32;
        let mut dirty_vector = 0_u32;
        for &block in layout.blocks() {
            while dirty_gpr != 0 {
                let index = dirty_gpr.trailing_zeros() as usize;
                dirty_gpr &= dirty_gpr - 1;
                next_gpr[index] = None;
            }
            while dirty_vector != 0 {
                let index = dirty_vector.trailing_zeros() as usize;
                dirty_vector &= dirty_vector - 1;
                next_vector[index] = None;
            }
            let mut live_in_gpr_mask = 0_u32;
            let mut live_in_vector_mask = 0_u32;
            for &value in layout
                .terminator_inputs(block)
                .ok_or(CompileError::InvalidBlock(block))?
            {
                let slot = value_state
                    .get_mut(value.index())
                    .ok_or(CompileError::InvalidValue(value))?;
                *slot = (TERMINATOR_USE, 1 | HAS_LOWERING_USE);
            }
            if root_block == Some(block)
                && let Some(root) = root
            {
                let root = super::super::selection::representative(representatives, root);
                value_state[root.index()] = (TERMINATOR_USE, 1 | HAS_LOWERING_USE);
            }
            let (block_start, instructions) = layout
                .instruction_slice(block)
                .ok_or(CompileError::InvalidBlock(block))?;
            let block_static_start = info.static_access_list.len();
            let block_rmw_start = rmw_stores.len();
            let mut inherited_preference = None;
            let mut next_position = 2_u32;
            let mut instruction_index = instructions.len();
            while instruction_index != 0 {
                instruction_index -= 1;
                let position = block_start + instruction_index;
                let inst = instructions[instruction_index];
                let instruction = all_instructions
                    .get(inst.index())
                    .ok_or(CompileError::InvalidInstruction(inst))?;
                let opcode = instruction.opcode();
                if collect_rmw && matches!(opcode, Opcode::StoreAf | Opcode::StorePf) {
                    rmw_stores.push((block.index() as u32, instruction_index as u32, inst));
                }
                let result_count = instruction.result_count();
                let result_start = instruction.result_start() as usize;
                if result_count == 1 {
                    let idx = if has_alias {
                        representatives[result_start].index()
                    } else {
                        result_start
                    };
                    info.first_next[idx] = value_state[idx].1;
                } else if result_count != 0 {
                    for result in 0..result_count {
                        let idx = if has_alias {
                            representatives[result_start + usize::from(result)].index()
                        } else {
                            result_start + usize::from(result)
                        };
                        info.first_next[idx] = value_state[idx].1;
                    }
                }
                let props = opcode.properties();
                let recovery_early_clobber = props.contains(OpProperties::FAULT_EARLY_CLOBBER);
                if precise_fault_flags
                    && props.contains(OpProperties::MAY_FAULT)
                    && let Some(flags) = superblock.instruction_recovery_flags(*instruction)
                {
                    let native = flags.native_mask();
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
                let machine_inputs = layout
                    .machine_inputs(inst)
                    .ok_or(CompileError::InvalidInstruction(inst))?;
                let (input_start, input_end) = match machine_inputs {
                    [] => {
                        let start = info.allocations.len();
                        (start, start)
                    }
                    [input] => {
                        let role = match input.role {
                            MachineInputRole::Input { late } => OperandRole::input(late),
                            MachineInputRole::Recovery => {
                                OperandRole::recovery(recovery_early_clobber)
                            }
                        };
                        let start = info.allocations.len();
                        let slot = &mut value_state[input.value.index()];
                        let mut operand = AllocatedOperand::pending(input.value, role);
                        operand.mark_kill_if(slot.0 == 0);
                        info.allocations.push(operand);
                        slot.0 = (start + 1) as u32;
                        info.next.push(slot.1);
                        let lowering = (slot.1 & HAS_LOWERING_USE)
                            | if operand.is_recovery() {
                                0
                            } else {
                                HAS_LOWERING_USE
                            };
                        slot.1 = next_position | lowering;
                        (start, start + 1)
                    }
                    [i0, i1]
                        if i0.value != i1.value
                            && matches!(
                                (i0.role, i1.role),
                                (
                                    MachineInputRole::Input { .. },
                                    MachineInputRole::Input { .. }
                                )
                            ) =>
                    {
                        let MachineInputRole::Input { late: l0 } = i0.role else {
                            unreachable!()
                        };
                        let MachineInputRole::Input { late: l1 } = i1.role else {
                            unreachable!()
                        };
                        let start = info.allocations.len();
                        let s0 = &mut value_state[i0.value.index()];
                        let mut op0 = AllocatedOperand::pending(i0.value, OperandRole::input(l0));
                        op0.mark_kill_if(s0.0 == 0);
                        s0.0 = (start + 1) as u32;
                        info.next.push(s0.1);
                        s0.1 = next_position | HAS_LOWERING_USE;

                        let s1 = &mut value_state[i1.value.index()];
                        let mut op1 = AllocatedOperand::pending(i1.value, OperandRole::input(l1));
                        op1.mark_kill_if(s1.0 == 0);
                        s1.0 = (start + 2) as u32;
                        info.next.push(s1.1);
                        s1.1 = next_position | HAS_LOWERING_USE;

                        info.allocations.push(op0);
                        info.allocations.push(op1);
                        (start, start + 2)
                    }
                    _ => {
                        let mut operands =
                            InstructionOperands::new(&mut info.allocations, &mut value_state);
                        for input in machine_inputs {
                            let role = match input.role {
                                MachineInputRole::Input { late } => OperandRole::input(late),
                                MachineInputRole::Recovery => {
                                    if operands
                                        .dedup_recovery_ordered(input.value, recovery_early_clobber)
                                    {
                                        continue;
                                    }
                                    OperandRole::recovery(recovery_early_clobber)
                                }
                            };
                            operands.push_unique(input.value, role);
                        }
                        let (input_start, input_end) = operands.finish();
                        info.next.resize(input_end, 0);
                        let inst_allocs = &info.allocations[input_start..input_end];
                        let inst_next = &mut info.next[input_start..input_end];
                        for (&operand, next_slot) in
                            inst_allocs.iter().zip(inst_next.iter_mut()).rev()
                        {
                            let value = operand.value();
                            let next_use = &mut value_state[value.index()].1;
                            *next_slot = *next_use;
                            let lowering = (*next_use & HAS_LOWERING_USE)
                                | if operand.is_recovery() {
                                    0
                                } else {
                                    HAS_LOWERING_USE
                                };
                            *next_use = next_position | lowering;
                        }
                        (input_start, input_end)
                    }
                };
                next_position = next_position.saturating_add(1);
                if input_start != input_end {
                    info.ranges[position] = IndexRange::new(input_start, input_end)?;
                }
                if is_static_access(opcode) {
                    let access = static_access(
                        all_values,
                        representatives,
                        bindings,
                        inst,
                        *instruction,
                        &info.allocations[input_start..input_end],
                    )?;
                    info.static_accesses[position] = access;
                    if let Some(access) = access {
                        info.static_access_list.push((position as u32, access));
                        info.preferences[access.value.index()] = Some(access.register);
                        match access.register {
                            StaticRegister::Gpr(register) => {
                                let idx = register.index();
                                let bit = 1_u32 << idx;
                                next_gpr[idx as usize] = Some(access.value);
                                dirty_gpr |= bit;
                                match access.kind {
                                    StaticAccessKind::Read => {
                                        live_in_gpr[idx as usize] = Some(access.value);
                                        live_in_gpr_mask |= bit;
                                    }
                                    StaticAccessKind::Write => {
                                        live_in_gpr_mask &= !bit;
                                    }
                                }
                            }
                            StaticRegister::Vector(register) => {
                                let idx = register.index();
                                let bit = 1_u32 << idx;
                                next_vector[idx as usize] = Some(access.value);
                                dirty_vector |= bit;
                                match access.kind {
                                    StaticAccessKind::Read => {
                                        live_in_vector[idx as usize] = Some(access.value);
                                        live_in_vector_mask |= bit;
                                    }
                                    StaticAccessKind::Write => {
                                        live_in_vector_mask &= !bit;
                                    }
                                }
                            }
                        }
                    }
                }
                if result_count == 1 {
                    if let Some(preferred) = info.preferences[result_start] {
                        propagate_result_preference(
                            superblock,
                            representatives,
                            instructions,
                            instruction_index,
                            inst,
                            *instruction,
                            0,
                            result_start,
                            preferred,
                            &next_gpr,
                            &next_vector,
                            &mut info.preferences,
                            &mut inherited_preference,
                        )?;
                    }
                } else if result_count != 0 {
                    for result in 0..result_count {
                        let value_index = result_start + usize::from(result);
                        if let Some(preferred) = info.preferences[value_index] {
                            propagate_result_preference(
                                superblock,
                                representatives,
                                instructions,
                                instruction_index,
                                inst,
                                *instruction,
                                result,
                                value_index,
                                preferred,
                                &next_gpr,
                                &next_vector,
                                &mut info.preferences,
                                &mut inherited_preference,
                            )?;
                        }
                    }
                }
            }
            info.static_access_list[block_static_start..].reverse();
            info.static_access_ranges[block.index()] = (
                u32::try_from(block_static_start).map_err(|_| CompileError::CodeTooLarge)?,
                u32::try_from(info.static_access_list.len())
                    .map_err(|_| CompileError::CodeTooLarge)?,
            );
            if rmw_stores.len() - block_rmw_start > 1 {
                rmw_stores[block_rmw_start..].reverse();
            }
            let live_in_start =
                u32::try_from(info.live_ins.len()).map_err(|_| CompileError::CodeTooLarge)?;
            while live_in_gpr_mask != 0 {
                let index = live_in_gpr_mask.trailing_zeros() as usize;
                live_in_gpr_mask &= live_in_gpr_mask - 1;
                if let (Some(reg), Some(value)) = (Gpr::new(index as u8), live_in_gpr[index]) {
                    info.live_ins.push((StaticRegister::Gpr(reg), value));
                }
            }
            while live_in_vector_mask != 0 {
                let index = live_in_vector_mask.trailing_zeros() as usize;
                live_in_vector_mask &= live_in_vector_mask - 1;
                if let (Some(reg), Some(value)) =
                    (VectorRegister::new(index as u8), live_in_vector[index])
                {
                    info.live_ins.push((StaticRegister::Vector(reg), value));
                }
            }
            let live_in_end =
                u32::try_from(info.live_ins.len()).map_err(|_| CompileError::CodeTooLarge)?;
            info.live_in_ranges[block.index()] = (live_in_start, live_in_end);
        }
        debug_assert_eq!(info.next.len(), info.allocations.len());
        if !rmw_stores.is_empty() {
            prefer_rmw_flag_values(
                superblock,
                representatives,
                layout,
                bindings,
                root,
                root_block,
                &rmw_stores,
                &info.ranges,
                &info.allocations,
                &info.next,
                &mut info.preferences,
            )?;
        }
        pool.give_rmw_stores(rmw_stores);
        pool.give_block_ranges(value_state);
        Ok(info)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn propagate_result_preference(
    superblock: &SuperBlock,
    representatives: &[ValueId],
    instructions: &[aarch64_ir::InstId],
    instruction_index: usize,
    inst: aarch64_ir::InstId,
    instruction: aarch64_ir::Instruction,
    result: u8,
    value_index: usize,
    preferred: StaticRegister,
    next_gpr: &[Option<ValueId>; 32],
    next_vector: &[Option<ValueId>; 32],
    preferences: &mut [Option<StaticRegister>],
    inherited_preference: &mut Option<(aarch64_ir::InstId, ValueId, StaticRegister)>,
) -> Result<(), CompileError> {
    let value = ValueId::from_index(value_index).ok_or(CompileError::InvalidInstruction(inst))?;
    let inherited = inherited_preference
        .take()
        .is_some_and(|(producer, input, register)| {
            producer == inst && input == value && register == preferred
        });
    let vector_home = matches!(preferred, StaticRegister::Vector(_));
    let later = next_static(next_gpr, next_vector, preferred);
    let later_same_vector_home = vector_home
        && later.is_some_and(|next| {
            next != value && preferences.get(next.index()).copied().flatten() == Some(preferred)
        });
    if later.is_some_and(|next| next != value) && !inherited && !later_same_vector_home {
        preferences[value.index()] = None;
        return Ok(());
    }
    if (!vector_home && inherited)
        || instruction.result_count() != 1
        || instruction.properties().contains(OpProperties::MAY_FAULT)
    {
        return Ok(());
    }
    let producer = if vector_home {
        previous_real_instruction(superblock, instructions, instruction_index)
    } else {
        instruction_index
            .checked_sub(1)
            .map(|index| instructions[index])
    };
    let Some(producer) = producer else {
        return Ok(());
    };
    let Some(operand) = instruction.opcode().coalesced_operand(result) else {
        return Ok(());
    };
    if instruction.opcode().late_uses() & (1_u16 << operand) != 0 {
        return Ok(());
    }
    let Some(input) = superblock
        .instruction_operands(&instruction)
        .and_then(|operands| operands.get(operand as usize))
        .copied()
        .map(|value| super::super::selection::representative(representatives, value))
    else {
        return Ok(());
    };
    let Some(ValueDef::Instruction {
        inst: input_inst,
        result: 0,
    }) = superblock.value(input).map(|value| value.definition())
    else {
        return Ok(());
    };
    let Some(producer_instruction) = superblock.instruction(producer) else {
        return Ok(());
    };
    let boolean_truncate = instruction.opcode() == Opcode::Truncate
        && producer_instruction.opcode() == Opcode::NzcvSelect;
    if input_inst != producer
        || producer_instruction.result_count() != 1
        || producer_instruction
            .properties()
            .contains(OpProperties::MAY_FAULT)
        || instruction.source().is_none()
        || producer_instruction.source().is_none()
        || (!vector_home
            && instruction.source() == producer_instruction.source()
            && !boolean_truncate)
        || preferences[input.index()].is_some_and(|register| register != preferred)
    {
        return Ok(());
    }
    preferences[input.index()] = Some(preferred);
    *inherited_preference = Some((producer, input, preferred));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn prefer_rmw_flag_values<B: StateBindings>(
    superblock: &SuperBlock,
    representatives: &[ValueId],
    layout: &Layout,
    bindings: &B,
    root: Option<ValueId>,
    root_block: Option<BlockId>,
    rmw_stores: &[(u32, u32, aarch64_ir::InstId)],
    ranges: &[IndexRange],
    allocations: &[AllocatedOperand],
    next: &[u32],
    preferences: &mut [Option<StaticRegister>],
) -> Result<(), CompileError> {
    for &(block_idx, store_index, store) in rmw_stores {
        let block = BlockId::from_index(block_idx as usize).ok_or(CompileError::CodeTooLarge)?;
        let (block_start, instructions) = layout
            .instruction_slice(block)
            .ok_or(CompileError::InvalidBlock(block))?;
        let block_root = (root_block == Some(block)).then_some(root).flatten();
        let Some((value, stores_af)) = nearby_rmw_flag_value(
            superblock,
            representatives,
            layout,
            block,
            block_start,
            instructions,
            store_index as usize,
            store,
            block_root,
            ranges,
            allocations,
            next,
        ) else {
            continue;
        };
        if preferences[value.index()].is_some() {
            continue;
        }
        let register = if stores_af {
            bindings.flags().af()
        } else {
            bindings.flags().pf()
        };
        preferences[value.index()] = Some(StaticRegister::Gpr(register));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn nearby_rmw_flag_value(
    superblock: &SuperBlock,
    representatives: &[ValueId],
    layout: &Layout,
    block: BlockId,
    block_start: usize,
    instructions: &[aarch64_ir::InstId],
    store_index: usize,
    store: aarch64_ir::InstId,
    block_root: Option<ValueId>,
    ranges: &[IndexRange],
    allocations: &[AllocatedOperand],
    next: &[u32],
) -> Option<(ValueId, bool)> {
    let store_record = superblock.instruction(store)?;
    let stores_af = match store_record.opcode() {
        Opcode::StoreAf => true,
        Opcode::StorePf => false,
        _ => return None,
    };
    let (input_start, input_end) = ranges[block_start + store_index].indices();
    let value = allocations[input_start..input_end]
        .iter()
        .find(|operand| !operand.is_recovery())
        .map(|operand| operand.value())
        .or_else(|| {
            superblock
                .operands(store)
                .and_then(|operands| operands.first())
                .map(|&value| super::super::selection::representative(representatives, value))
        })?;
    let ValueDef::Instruction {
        inst: definition, ..
    } = superblock.value(value)?.definition()
    else {
        return None;
    };
    let window_start = store_index.saturating_sub(6);
    let definition_index = window_start
        + instructions[window_start..store_index]
            .iter()
            .position(|&inst| inst == definition)?;
    let definition_opcode = superblock.instruction(definition)?.opcode();
    let pure_af = stores_af && matches!(definition_opcode, Opcode::Xor | Opcode::Not);
    if (stores_af && definition_opcode != Opcode::LoadMem && !pure_af)
        || (!stores_af
            && !matches!(
                definition_opcode,
                Opcode::AddWithFlags | Opcode::SubWithFlags | Opcode::AndWithFlags
            ))
    {
        return None;
    }
    let source = store_record.source()?;
    let store_opcode = store_record.opcode();
    if !instructions[definition_index..=store_index]
        .iter()
        .enumerate()
        .all(|(offset, &inst)| {
            let is_store = definition_index + offset == store_index;
            superblock.instruction(inst).is_some_and(|record| {
                record.source() == Some(source)
                    && rmw_flag_opcode(record.opcode())
                    && (is_store || record.opcode() != store_opcode)
                    && (!pure_af || !record.properties().contains(OpProperties::MAY_FAULT))
            })
        })
    {
        return None;
    }
    let used_later = if block_root == Some(value) {
        instructions[store_index + 1..].iter().any(|&inst| {
            layout.machine_inputs(inst).is_some_and(|inputs| {
                inputs
                    .iter()
                    .any(|input| {
                        super::super::selection::representative(representatives, input.value)
                            == value
                    })
            })
        }) || layout.terminator_inputs(block).is_some_and(|inputs| {
            inputs.iter().any(|&input| {
                super::super::selection::representative(representatives, input) == value
            })
        })
    } else {
        allocations[input_start..input_end]
            .iter()
            .enumerate()
            .any(|(offset, operand)| operand.value() == value && next[input_start + offset] != 0)
    };
    (!used_later).then_some((value, stores_af))
}

const fn rmw_flag_opcode(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::Nop
            | Opcode::Immediate
            | Opcode::Truncate
            | Opcode::LoadMem
            | Opcode::StoreMem
            | Opcode::Xor
            | Opcode::Not
            | Opcode::Add
            | Opcode::Sub
            | Opcode::AddWithFlags
            | Opcode::SubWithFlags
            | Opcode::AndWithFlags
            | Opcode::AddNzcv
            | Opcode::SubNzcv
            | Opcode::StoreAf
            | Opcode::StorePf
    )
}

pub(super) struct InstructionOperands<'a> {
    allocations: &'a mut Vec<AllocatedOperand>,
    value_state: &'a mut [(u32, u32)],
    start: usize,
}

impl<'a> InstructionOperands<'a> {
    pub(super) fn new(
        allocations: &'a mut Vec<AllocatedOperand>,
        value_state: &'a mut [(u32, u32)],
    ) -> Self {
        let start = allocations.len();
        Self {
            allocations,
            value_state,
            start,
        }
    }

    #[cfg(test)]
    #[inline(always)]
    pub(super) fn push(&mut self, value: ValueId, role: OperandRole) {
        if let OperandRole::Recovery { early_clobber } = role
            && self.dedup_recovery(value, early_clobber)
        {
            return;
        }
        self.push_unique(value, role);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn dedup_recovery(&mut self, value: ValueId, early_clobber: bool) -> bool {
        if let Some(operand) = self.allocations[self.start..]
            .iter_mut()
            .find(|operand| operand.is_recovery() && operand.value() == value)
        {
            if early_clobber {
                operand.mark_late();
            }
            return true;
        }
        false
    }

    #[inline(always)]
    pub(super) fn dedup_recovery_ordered(&mut self, value: ValueId, early_clobber: bool) -> bool {
        let last = self.value_state[value.index()].0;
        let hit = if last != TERMINATOR_USE && (last as usize) > self.start {
            let prev = &mut self.allocations[last as usize - 1];
            if prev.is_recovery() {
                debug_assert_eq!(prev.value(), value);
                if early_clobber {
                    prev.mark_late();
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        debug_assert_eq!(
            hit,
            self.allocations[self.start..]
                .iter()
                .any(|operand| operand.is_recovery() && operand.value() == value)
        );
        hit
    }

    #[inline(always)]
    pub(super) fn push_unique(&mut self, value: ValueId, role: OperandRole) {
        let index = self.allocations.len();
        let last = self.value_state[value.index()].0;
        let mut operand = AllocatedOperand::pending(value, role);
        operand.mark_kill_if(last == 0);
        if (last != TERMINATOR_USE) & (last as usize > self.start) {
            let prev = &mut self.allocations[last as usize - 1];
            if prev.kills() {
                let previous_late = prev.is_late();
                prev.clear_kill();
                operand.mark_kill();
                if previous_late {
                    operand.mark_late();
                }
            }
        }
        self.allocations.push(operand);
        self.value_state[value.index()].0 = u32::try_from(index + 1)
            .unwrap_or_else(|_| unreachable!("operand index is representable"));
    }

    pub(super) fn finish(self) -> (usize, usize) {
        (self.start, self.allocations.len())
    }
}

const TERMINATOR_USE: u32 = u32::MAX;
