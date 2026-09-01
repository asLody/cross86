use super::*;

pub(super) struct OperandInfo {
    pub(super) ranges: Vec<IndexRange>,
    pub(super) allocations: Vec<AllocatedOperand>,
    pub(super) next: Vec<u32>,
    pub(super) first_next: Vec<u32>,
    pub(super) preferences: Vec<Option<StaticRegister>>,
    pub(super) static_accesses: Vec<Option<StaticAccess>>,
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
            for &value in layout
                .terminator_inputs(block)
                .ok_or(CompileError::InvalidBlock(block))?
            {
                let slot = last_inputs
                    .get_mut(value.index())
                    .ok_or(CompileError::InvalidValue(value))?;
                *slot = TERMINATOR_USE;
                next_uses[value.index()] = 1 | HAS_LOWERING_USE;
            }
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
                }
                for input in layout
                    .machine_inputs(inst)
                    .ok_or(CompileError::InvalidInstruction(inst))?
                {
                    let role = match input.role {
                        MachineInputRole::Input { late } => OperandRole::input(late),
                        // Recovery metadata can read a spill slot, so its extra
                        // operand never needs to reserve a register.
                        MachineInputRole::Recovery => OperandRole::recovery(recovery_early_clobber),
                    };
                    operands.push(input.value, role);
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
                    let preference = &mut info.preferences[access.value.index()];
                    if !matches!(instruction.opcode(), Opcode::StorePf | Opcode::StoreAf)
                        || preference.is_none()
                    {
                        *preference = Some(access.register);
                    }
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

pub(super) struct InstructionOperands<'a> {
    allocations: &'a mut Vec<AllocatedOperand>,
    last_inputs: &'a mut [u32],
    start: usize,
}

impl<'a> InstructionOperands<'a> {
    pub(super) fn new(
        allocations: &'a mut Vec<AllocatedOperand>,
        last_inputs: &'a mut [u32],
    ) -> Self {
        let start = allocations.len();
        Self {
            allocations,
            last_inputs,
            start,
        }
    }

    #[inline(always)]
    pub(super) fn push(&mut self, value: ValueId, role: OperandRole) {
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

    pub(super) fn finish(self) -> (usize, usize) {
        (self.start, self.allocations.len())
    }
}

const TERMINATOR_USE: u32 = u32::MAX;
