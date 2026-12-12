use alloc::vec::Vec;

use aarch64_asm::mov_imm_word_count;
use aarch64_ir::{
    ArenaId, BlockId, BranchTarget, InstId, OpProperties, Opcode, SuperBlock, TerminatorKind,
    ValueId,
};

use super::scratch::BufferPool;
use super::selection::{
    MachineInput, is_tombstone, representative, value_representatives, visit_machine_inputs,
    visit_terminator_inputs,
};
use super::{CallClobbers, CompileError};

/// Emission order and compact instruction ranges for one superblock.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Layout {
    representatives: Vec<ValueId>,
    blocks: Vec<BlockId>,
    instructions: Vec<InstId>,
    block_ranges: Vec<(u32, u32)>,
    machine_uses: Vec<u32>,
    terminator_input_ranges: Vec<(u32, u32)>,
    terminator_inputs: Vec<ValueId>,
    machine_input_ranges: Vec<(u32, u32)>,
    machine_inputs: Vec<MachineInput>,
    pending_source_faults: Vec<u8>,
    lowering_word_overhead: usize,
}

impl Layout {
    pub(super) fn recycle(self, pool: &BufferPool) {
        pool.give_values(self.representatives);
        pool.give_blocks(self.blocks);
        pool.give_insts(self.instructions);
        pool.give_block_ranges(self.block_ranges);
        pool.give_positions(self.machine_uses);
        pool.give_block_ranges(self.terminator_input_ranges);
        pool.give_values(self.terminator_inputs);
        pool.give_block_ranges(self.machine_input_ranges);
        pool.give_machine_inputs(self.machine_inputs);
        pool.give_bytes(self.pending_source_faults);
    }

    #[inline(never)]
    pub(super) fn new(
        superblock: &SuperBlock,
        call_clobbers: CallClobbers,
        software_denormal_checks: bool,
        pool: &BufferPool,
    ) -> Result<Self, CompileError> {
        let block_count = superblock.blocks().count();
        let representatives = value_representatives(superblock, pool.take_values());
        let mut uses = pool.take_positions();
        uses.resize(superblock.value_count(), 0);
        let mut terminator_input_ranges = pool.take_block_ranges();
        terminator_input_ranges.resize(block_count, (0, 0));
        let mut terminator_inputs = pool.take_values();
        for (block, _) in superblock.blocks() {
            let start =
                u32::try_from(terminator_inputs.len()).map_err(|_| CompileError::CodeTooLarge)?;
            visit_terminator_inputs(superblock, block, |value| {
                let value = representative(&representatives, value);
                uses[value.index()] = uses[value.index()].saturating_add(1);
                terminator_inputs.push(value);
                Ok(())
            })?;
            let end =
                u32::try_from(terminator_inputs.len()).map_err(|_| CompileError::CodeTooLarge)?;
            terminator_input_ranges[block.index()] = (start, end);
        }
        let mut machine_input_ranges = pool.take_block_ranges();
        machine_input_ranges.resize(superblock.instruction_count(), (0, 0));
        let mut machine_inputs = pool.take_machine_inputs();
        machine_inputs.reserve(superblock.instruction_count().saturating_mul(2));
        let mut lowering_word_overhead = 0_usize;
        let has_word_overhead = superblock.has_word_overhead();
        let has_signed_mul_rflags = superblock.has_signed_mul_rflags();
        let mut blocks = pool.take_blocks();
        blocks.reserve(block_count);
        blocks.extend(superblock.blocks().map(|(block, _)| block));
        rotate_entry_loop(superblock, &mut blocks);
        let mut instructions = pool.take_insts();
        instructions.reserve(superblock.instruction_count());
        let mut block_ranges = pool.take_block_ranges();
        block_ranges.resize(block_count, (0, 0));
        let mut pending_source_faults = pool.take_bytes();
        pending_source_faults.reserve(superblock.instruction_count());
        let all_values = superblock.value_slice();
        // SSA inputs belong to the same block and precede their users.
        // Count selected uses on the way back to each definition, including
        // inputs needed only for recovery or by the terminator.
        for &block in &blocks {
            let start =
                u32::try_from(instructions.len()).map_err(|_| CompileError::CodeTooLarge)?;
            let (first, block_instructions) = superblock
                .block_instruction_slice(block)
                .ok_or(CompileError::InvalidBlock(block))?;
            let mut load_idx_bloom = 0_u64;
            let mut store_idx_bloom = 0_u64;
            let mut mul_bloom = 0_u64;
            let mut smul_bloom = 0_u64;
            let mut fault_source = None;
            for (offset, instruction) in block_instructions.iter().enumerate().rev() {
                let opcode = instruction.opcode();
                if is_tombstone(opcode) {
                    continue;
                }
                let props = opcode.properties();
                if props.contains(OpProperties::PURE) && instruction.result_count() == 0 {
                    continue;
                }
                let inst = InstId::from_index(first + offset).ok_or(CompileError::CodeTooLarge)?;
                if software_denormal_checks && props.contains(OpProperties::FLOATING_POINT) {
                    // Under register pressure a denormal check can expand to
                    // eight instructions per active lane, up to four per input.
                    lowering_word_overhead = lowering_word_overhead
                        .saturating_add(32 * usize::from(instruction.operand_count()));
                }
                if has_word_overhead {
                    let overhead = super::lower::word_overhead(*instruction, call_clobbers);
                    if overhead != 0 {
                        lowering_word_overhead = lowering_word_overhead.saturating_add(overhead);
                    }
                }
                match opcode {
                    Opcode::LoadMem => {
                        if let Some(&operand) = superblock
                            .instruction_operands(instruction)
                            .and_then(|operands| operands.get(1))
                        {
                            load_idx_bloom |= 1_u64 << (operand.index() & 63);
                        }
                    }
                    Opcode::StoreMem => {
                        if let Some(&operand) = superblock
                            .instruction_operands(instruction)
                            .and_then(|operands| operands.get(2))
                        {
                            store_idx_bloom |= 1_u64 << (operand.index() & 63);
                        }
                    }
                    Opcode::Mul if has_signed_mul_rflags => {
                        if let Some([a, b, ..]) = superblock.instruction_operands(instruction) {
                            mul_bloom |= (1_u64 << (a.index() & 63)) | (1_u64 << (b.index() & 63));
                        }
                    }
                    Opcode::SignedMulRflags => {
                        if let Some([a, b, ..]) = superblock.instruction_operands(instruction) {
                            smul_bloom |= (1_u64 << (a.index() & 63)) | (1_u64 << (b.index() & 63));
                        }
                    }
                    _ => {}
                }
                let can_fault = props.contains(OpProperties::MAY_FAULT);
                if instruction.operand_count() != 0 || can_fault {
                    let input_start = machine_inputs.len() as u32;
                    visit_machine_inputs(
                        superblock,
                        &representatives,
                        inst,
                        *instruction,
                        |input| {
                            let count = &mut uses[input.value.index()];
                            *count = count.saturating_add(1);
                            machine_inputs.push(input);
                        },
                    )?;
                    machine_input_ranges[first + offset] =
                        (input_start, machine_inputs.len() as u32);
                }
                // An instruction always owns its results. Only its inputs
                // can refer to other values through aliases.
                let keep = match opcode {
                    Opcode::Immediate => {
                        let index = instruction.result_start() as usize;
                        let value = all_values[index];
                        value.use_count() >= 2
                            && reusable_immediate(
                                superblock,
                                block,
                                ValueId::from_index(index).ok_or(CompileError::CodeTooLarge)?,
                                value,
                                instruction,
                                load_idx_bloom & store_idx_bloom,
                                mul_bloom & smul_bloom,
                            )
                    }
                    Opcode::ReadState | Opcode::LoadPf | Opcode::LoadAf => {
                        uses[instruction.result_start() as usize] != 0
                    }
                    _ if props.contains(OpProperties::PURE) => {
                        let start = instruction.result_start() as usize;
                        let count = usize::from(instruction.result_count());
                        if count == 1 {
                            uses[start] != 0
                        } else {
                            uses[start..start + count].iter().any(|&n| n != 0)
                        }
                    }
                    _ => true,
                };
                if !keep {
                    continue;
                }
                // A result is speculative while another access for the
                // same guest instruction can still fault.
                let source = instruction.source();
                let pending = fault_source.is_some() && source == fault_source;
                fault_source = if can_fault || pending { source } else { None };
                instructions.push(inst);
                pending_source_faults.push(u8::from(pending));
            }
            instructions[start as usize..].reverse();
            pending_source_faults[start as usize..].reverse();
            let end = u32::try_from(instructions.len()).map_err(|_| CompileError::CodeTooLarge)?;
            block_ranges[block.index()] = (start, end);
        }
        if u32::try_from(machine_inputs.len()).is_err() {
            return Err(CompileError::CodeTooLarge);
        }

        let layout = Self {
            representatives,
            blocks,
            instructions,
            block_ranges,
            machine_uses: uses,
            terminator_input_ranges,
            terminator_inputs,
            machine_input_ranges,
            machine_inputs,
            pending_source_faults,
            lowering_word_overhead,
        };
        Ok(layout)
    }

    #[inline]
    pub(super) fn representatives(&self) -> &[ValueId] {
        &self.representatives
    }

    #[inline]
    pub(super) fn representative(&self, value: ValueId) -> ValueId {
        representative(&self.representatives, value)
    }

    pub(super) fn blocks(&self) -> &[BlockId] {
        &self.blocks
    }

    pub(super) fn instruction_count(&self) -> usize {
        self.instructions.len()
    }

    pub(super) fn instruction(&self, position: usize) -> Option<InstId> {
        self.instructions.get(position).copied()
    }

    pub(super) fn use_count(&self, value: ValueId) -> u32 {
        self.machine_uses.get(value.index()).copied().unwrap_or(0)
    }

    pub(super) fn machine_inputs(&self, inst: InstId) -> Option<&[MachineInput]> {
        let &(start, end) = self.machine_input_ranges.get(inst.index())?;
        self.machine_inputs.get(start as usize..end as usize)
    }

    pub(super) fn machine_inputs_len(&self) -> usize {
        self.machine_inputs.len()
    }

    pub(super) fn terminator_inputs(&self, block: BlockId) -> Option<&[ValueId]> {
        let &(start, end) = self.terminator_input_ranges.get(block.index())?;
        self.terminator_inputs.get(start as usize..end as usize)
    }

    pub(super) fn source_has_pending_fault(&self, position: usize) -> bool {
        self.pending_source_faults
            .get(position)
            .is_some_and(|pending| *pending != 0)
    }

    pub(super) const fn lowering_word_overhead(&self) -> usize {
        self.lowering_word_overhead
    }

    pub(super) fn instructions(
        &self,
        block: BlockId,
    ) -> Option<impl DoubleEndedIterator<Item = (usize, InstId)> + ExactSizeIterator + Clone + '_>
    {
        let (start, instructions) = self.instruction_slice(block)?;
        Some(
            instructions
                .iter()
                .copied()
                .enumerate()
                .map(move |(offset, inst)| (start + offset, inst)),
        )
    }

    pub(super) fn instruction_slice(&self, block: BlockId) -> Option<(usize, &[InstId])> {
        let &(start, end) = self.block_ranges.get(block.index())?;
        let start = start as usize;
        let end = end as usize;
        let instructions = self.instructions.get(start..end)?;
        Some((start, instructions))
    }
}

fn rotate_entry_loop(superblock: &SuperBlock, blocks: &mut [BlockId]) {
    let entry = superblock.entry();
    let Some(entry_index) = blocks.iter().position(|&block| block == entry) else {
        return;
    };
    let Some(&candidate) = blocks.get(entry_index + 1) else {
        return;
    };
    let Some(TerminatorKind::Branch { taken, skipped, .. }) = superblock
        .block(entry)
        .and_then(|block| block.terminator())
        .map(|terminator| terminator.kind())
    else {
        return;
    };
    if ![taken, skipped]
        .into_iter()
        .any(|target| matches!(target, BranchTarget::Block(edge) if edge.block() == candidate))
        || superblock.is_cfg_root(candidate)
    {
        return;
    }
    let Some(TerminatorKind::Jump(backedge)) = superblock
        .block(candidate)
        .and_then(|block| block.terminator())
        .map(|terminator| terminator.kind())
    else {
        return;
    };
    if backedge.block() == entry {
        blocks.swap(entry_index, entry_index + 1);
    }
}

#[inline(never)]
fn reusable_immediate(
    superblock: &SuperBlock,
    block: BlockId,
    result: ValueId,
    record: aarch64_ir::Value,
    instruction: &aarch64_ir::Instruction,
    mem_idx_bloom: u64,
    mul_reused_bloom: u64,
) -> bool {
    let Some(bits) = record.ty().bit_width() else {
        return false;
    };
    if !matches!(bits, 32 | 64) {
        return false;
    }
    let value = if bits == 64 {
        instruction.aux()
    } else {
        instruction.aux() & u64::from(u32::MAX)
    };
    let Ok(words) = mov_imm_word_count(bits == 64, value as i64) else {
        return false;
    };
    if words >= 2 {
        return true;
    }
    if words != 1 {
        return false;
    }
    let bit = 1_u64 << (result.index() & 63);
    ((mem_idx_bloom & bit) != 0
        && reused_memory_index(superblock, block, result, record.use_count()))
        || ((mul_reused_bloom & bit) != 0 && reused_multiply_input(superblock, block, result))
}

fn reused_memory_index(
    superblock: &SuperBlock,
    block: BlockId,
    value: ValueId,
    expected_uses: u32,
) -> bool {
    let mut loads = 0_u16;
    let mut stores = 0_u16;
    let Some((_, instructions)) = superblock.block_instruction_slice(block) else {
        return false;
    };
    for instruction in instructions {
        let Some(operands) = superblock.instruction_operands(instruction) else {
            return false;
        };
        for (index, &operand) in operands.iter().enumerate() {
            if operand != value {
                continue;
            }
            match (instruction.opcode(), index) {
                (Opcode::LoadMem, 1) => loads += 1,
                (Opcode::StoreMem, 2) => stores += 1,
                _ => return false,
            }
        }
    }
    loads != 0 && stores != 0 && u32::from(loads.saturating_add(stores)) == expected_uses
}

fn reused_multiply_input(superblock: &SuperBlock, block: BlockId, value: ValueId) -> bool {
    let mut multiply = false;
    let mut flags = false;
    let mut uses = 0_u16;
    let Some((_, instructions)) = superblock.block_instruction_slice(block) else {
        return false;
    };
    for instruction in instructions {
        let Some(operands) = superblock.instruction_operands(instruction) else {
            return false;
        };
        for (index, &operand) in operands.iter().enumerate() {
            if operand != value {
                continue;
            }
            match (instruction.opcode(), index) {
                (Opcode::Mul, 0 | 1) => multiply = true,
                (Opcode::SignedMulRflags, 0 | 1) => flags = true,
                _ => return false,
            }
            uses = uses.saturating_add(1);
        }
    }
    multiply && flags && uses >= 2
}

#[cfg(test)]
mod tests {
    use super::*;
    use aarch64_ir::{
        AccessSize, Alignment, ExitReason, ExitTarget, FaultMode, FlagRecovery, GuestMode,
        GuestSource, MemoryAccess, MemoryOffset, MemoryOperand, MemoryOrder, RecoveryFlags,
        RestartMode, StateSlot, SuperBlockBuilder, Type,
    };

    #[test]
    fn preserves_frontend_block_order() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let entry = builder.entry();
        let taken = builder
            .create_block()
            .unwrap_or_else(|error| panic!("taken block must build: {error:?}"));
        let skipped = builder
            .create_block()
            .unwrap_or_else(|error| panic!("skipped block must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must fit: {error:?}"));
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
        let condition = block
            .immediate(source, Type::I32, 1)
            .unwrap_or_else(|error| panic!("condition must build: {error:?}"));
        let taken_edge = block
            .edge(taken)
            .unwrap_or_else(|error| panic!("taken edge must build: {error:?}"));
        let skipped_edge = block
            .edge(skipped)
            .unwrap_or_else(|error| panic!("skipped edge must build: {error:?}"));
        block
            .branch(Some(source), condition, taken_edge, skipped_edge)
            .unwrap_or_else(|error| panic!("entry must close: {error:?}"));

        for (block_id, target) in [(taken, 0x2000), (skipped, 0x3000)] {
            builder
                .block(block_id)
                .unwrap_or_else(|error| panic!("exit must open: {error:?}"))
                .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(target))
                .unwrap_or_else(|error| panic!("exit must close: {error:?}"));
        }

        let superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("superblock must verify: {error:?}"));
        let layout = Layout::new(
            &superblock,
            CallClobbers::NONE,
            false,
            &BufferPool::default(),
        )
        .unwrap_or_else(|error| panic!("layout must build: {error:?}"));

        assert_eq!(layout.blocks(), &[entry, taken, skipped]);
    }

    #[test]
    fn places_an_unconditional_loop_edge_on_fallthrough() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let entry = builder.entry();
        let loop_head = builder
            .create_block()
            .unwrap_or_else(|error| panic!("loop head must build: {error:?}"));
        let exit = builder
            .create_block()
            .unwrap_or_else(|error| panic!("exit must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must fit: {error:?}"));
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
        let condition = block
            .immediate(source, Type::I32, 1)
            .unwrap_or_else(|error| panic!("condition must build: {error:?}"));
        let loop_edge = block
            .edge(loop_head)
            .unwrap_or_else(|error| panic!("loop edge must build: {error:?}"));
        let exit_edge = block
            .edge(exit)
            .unwrap_or_else(|error| panic!("exit edge must build: {error:?}"));
        block
            .branch(Some(source), condition, loop_edge, exit_edge)
            .unwrap_or_else(|error| panic!("entry must close: {error:?}"));

        let mut block = builder
            .block(loop_head)
            .unwrap_or_else(|error| panic!("loop head must open: {error:?}"));
        let backedge = block
            .edge(entry)
            .unwrap_or_else(|error| panic!("backedge must build: {error:?}"));
        block
            .jump(Some(source), backedge)
            .unwrap_or_else(|error| panic!("loop head must close: {error:?}"));
        builder
            .block(exit)
            .unwrap_or_else(|error| panic!("exit must open: {error:?}"))
            .exit(Some(source), ExitReason::Return, ExitTarget::None)
            .unwrap_or_else(|error| panic!("exit must close: {error:?}"));

        let superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("superblock must verify: {error:?}"));
        let layout = Layout::new(
            &superblock,
            CallClobbers::NONE,
            false,
            &BufferPool::default(),
        )
        .unwrap_or_else(|error| panic!("layout must build: {error:?}"));

        assert_eq!(layout.blocks(), &[loop_head, entry, exit]);
    }

    #[test]
    fn schedules_a_reused_two_word_immediate() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must fit: {error:?}"));
        let entry = builder.entry();
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
        let base = block
            .read_state(source, Type::I64, StateSlot::Gpr(0))
            .unwrap_or_else(|error| panic!("base must build: {error:?}"));
        let displacement = block
            .immediate(source, Type::I64, 0x1_4280)
            .unwrap_or_else(|error| panic!("immediate must build: {error:?}"));
        let first = block
            .add(source, base, displacement, Type::I64)
            .unwrap_or_else(|error| panic!("first use must build: {error:?}"));
        let second = block
            .sub(source, base, displacement, Type::I64)
            .unwrap_or_else(|error| panic!("second use must build: {error:?}"));
        block
            .write_state(source, first, StateSlot::Gpr(1))
            .unwrap_or_else(|error| panic!("first result must remain live: {error:?}"));
        block
            .write_state(source, second, StateSlot::Gpr(2))
            .unwrap_or_else(|error| panic!("second result must remain live: {error:?}"));
        block
            .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(0x2000))
            .unwrap_or_else(|error| panic!("entry must close: {error:?}"));

        let superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("superblock must verify: {error:?}"));
        let layout = Layout::new(
            &superblock,
            CallClobbers::NONE,
            false,
            &BufferPool::default(),
        )
        .unwrap_or_else(|error| panic!("layout must build: {error:?}"));
        let scheduled = layout
            .instructions(entry)
            .unwrap_or_else(|| panic!("entry instructions must exist"))
            .any(|(_, inst)| {
                superblock
                    .instruction(inst)
                    .is_some_and(|instruction| instruction.opcode() == Opcode::Immediate)
            });

        assert!(scheduled);
    }

    #[test]
    fn keeps_reused_indices_and_inputs_for_recovery_and_exit() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let previous = builder
            .add_source(GuestSource::new(0x0ffc))
            .unwrap_or_else(|error| panic!("previous source must fit: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must fit: {error:?}"));
        let entry = builder.entry();
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
        let target = block
            .read_state(previous, Type::I64, StateSlot::Gpr(1))
            .unwrap_or_else(|error| panic!("target must build: {error:?}"));
        let address = block
            .register_view(target, Type::Address64)
            .unwrap_or_else(|error| panic!("target alias must build: {error:?}"));
        let saved = block
            .read_state(previous, Type::I64, StateSlot::Gpr(2))
            .unwrap_or_else(|error| panic!("saved value must build: {error:?}"));
        let base = block
            .read_state(source, Type::I64, StateSlot::Gpr(0))
            .unwrap_or_else(|error| panic!("base must build: {error:?}"));
        let index = block
            .immediate(source, Type::I64, (-0x4b8_i64) as u64)
            .unwrap_or_else(|error| panic!("index must build: {error:?}"));
        let access = MemoryAccess::temporal(
            AccessSize::Dword,
            Alignment::Unknown,
            MemoryOrder::Relaxed,
            FaultMode::Infallible,
            RestartMode::None,
        )
        .unwrap_or_else(|error| panic!("memory access must build: {error:?}"));
        let access = block
            .add_memory(access)
            .unwrap_or_else(|error| panic!("memory access must intern: {error:?}"));
        let operand = MemoryOperand::new(access, MemoryOffset::Register { scaled: false });
        block
            .set_statepoint(
                source,
                FlagRecovery::new(
                    RecoveryFlags::Native {
                        carry_inverted: false,
                    },
                    false,
                ),
                [aarch64_ir::RecoveryValue::new(StateSlot::Gpr(3), saved)],
            )
            .unwrap_or_else(|error| panic!("statepoint must build: {error:?}"));
        let value = block
            .load_mem(source, base, index, Type::I32, operand)
            .unwrap_or_else(|error| panic!("load must build: {error:?}"));
        block
            .store_mem(source, value, base, index, operand)
            .unwrap_or_else(|error| panic!("store must build: {error:?}"));
        block
            .exit(
                Some(source),
                ExitReason::Indirect,
                ExitTarget::Value(address),
            )
            .unwrap_or_else(|error| panic!("entry must close: {error:?}"));

        let superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("superblock must verify: {error:?}"));
        let layout = Layout::new(
            &superblock,
            CallClobbers::NONE,
            false,
            &BufferPool::default(),
        )
        .unwrap_or_else(|error| panic!("layout must build: {error:?}"));
        let scheduled: Vec<_> = layout
            .instructions(entry)
            .unwrap_or_else(|| panic!("entry instructions must exist"))
            .map(|(pos, inst)| {
                let instruction = superblock
                    .instruction(inst)
                    .unwrap_or_else(|| panic!("scheduled instruction must exist"));
                (instruction.opcode(), layout.source_has_pending_fault(pos))
            })
            .collect();
        assert_eq!(
            scheduled,
            [
                (Opcode::ReadState, false),
                (Opcode::ReadState, false),
                (Opcode::ReadState, true),
                (Opcode::Immediate, true),
                (Opcode::LoadMem, true),
                (Opcode::StoreMem, false),
            ]
        );
        assert_eq!(layout.use_count(target), 1);
        assert_eq!(layout.use_count(saved), 2);
    }
}
