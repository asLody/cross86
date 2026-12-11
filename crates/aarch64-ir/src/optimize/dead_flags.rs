use crate::superblock::hints;
use crate::{
    ArenaId, BitRange, BlockId, BranchTarget, FlagMask, FlagRecovery, FlagValue, InstId,
    IntegerSize, NzcvCondition, Opcode, ParityControl, RecoveryFlags, RmifControl, SuperBlock,
    TerminatorKind, Type, ValueId, op::AuxValue, pool::BufferPool,
};

const NZCV: FlagMask = FlagMask::NZCV;

const FLAG_REMOVABLE: u8 = 1 << 0;
const FLAG_SPECIAL: u8 = 1 << 1;
const FLAG_INERT: u8 = 1 << 2;
const FLAG_REMOVABLE_VALUE: u8 = 1 << 3;
const FLAG_MAY_FAULT: u8 = 1 << 4;

#[derive(Copy, Clone)]
struct FlagInfo {
    read: FlagMask,
    write: FlagMask,
    replacement: Option<Opcode>,
    flags: u8,
}

impl FlagInfo {
    const EMPTY: Self = Self {
        read: FlagMask::NONE,
        write: FlagMask::NONE,
        replacement: None,
        flags: 0,
    };

    const INERT: Self = Self {
        flags: FLAG_INERT,
        ..Self::EMPTY
    };

    const fn read(read: FlagMask) -> Self {
        Self {
            read,
            ..Self::EMPTY
        }
    }

    const fn write(write: FlagMask) -> Self {
        Self {
            write,
            flags: FLAG_REMOVABLE,
            ..Self::EMPTY
        }
    }

    const fn replace(write: FlagMask, replacement: Opcode) -> Self {
        Self {
            write,
            replacement: Some(replacement),
            ..Self::EMPTY
        }
    }

    const fn special() -> Self {
        Self {
            flags: FLAG_SPECIAL,
            ..Self::EMPTY
        }
    }

    #[inline]
    const fn with_opcode_props(mut self, opcode: Opcode) -> Self {
        let props = opcode.properties();
        if props.contains(crate::OpProperties::PURE) || matches!(opcode, Opcode::ReadState) {
            self.flags |= FLAG_REMOVABLE_VALUE;
        }
        if props.contains(crate::OpProperties::MAY_FAULT) {
            self.flags |= FLAG_MAY_FAULT;
        }
        self
    }

    #[inline]
    const fn is_inert(self) -> bool {
        self.flags & FLAG_INERT != 0
    }

    #[inline]
    const fn is_removable(self) -> bool {
        self.flags & FLAG_REMOVABLE != 0
    }

    #[inline]
    const fn is_special(self) -> bool {
        self.flags & FLAG_SPECIAL != 0
    }

    #[inline]
    const fn is_removable_value(self) -> bool {
        self.flags & FLAG_REMOVABLE_VALUE != 0
    }

    #[inline]
    const fn may_fault(self) -> bool {
        self.flags & FLAG_MAY_FAULT != 0
    }
}

impl Default for FlagInfo {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// Eliminates architectural flag writes with no reachable reader.
///
/// Each block summarizes the flags required on entry. A reverse scan computes
/// the summary, and a predecessor worklist propagates changes through loops.
pub(super) fn eliminate(
    superblock: &mut SuperBlock,
    pool: &BufferPool,
    forward: bool,
    precise_fault_flags: bool,
) {
    let block_count = superblock.blocks().count();
    let mut live_in = pool.take_flag_masks();
    live_in.resize(block_count, FlagMask::ARITHMETIC);
    let mut has_parity = false;
    let mut predecessor_graph = None;
    let mut removed = None;

    if forward {
        let mut unused = [];
        for index in (0..block_count).rev() {
            let block = BlockId::from_index(index)
                .unwrap_or_else(|| unreachable!("block indices are representable"));
            let required = live_out(superblock, block, &live_in);
            live_in[index] = scan_block::<false>(
                superblock,
                block,
                required,
                &mut unused,
                &mut has_parity,
                precise_fault_flags,
            );
        }
    } else {
        let mut dead = pool.take_flags();
        dead.resize(superblock.instruction_count(), false);
        let (predecessor_offsets, predecessors) = build_predecessors(superblock, pool);
        let mut queued = pool.take_flags();
        queued.resize(block_count, true);
        let mut worklist = pool.take_blocks();
        worklist.extend((0..block_count).filter_map(BlockId::from_index));

        while let Some(block) = worklist.pop() {
            queued[block.index()] = false;
            let required = live_out(superblock, block, &live_in);
            let required = scan_block::<true>(
                superblock,
                block,
                required,
                &mut dead,
                &mut has_parity,
                precise_fault_flags,
            );
            if required == live_in[block.index()] {
                continue;
            }
            live_in[block.index()] = required;
            let start = predecessor_offsets[block.index()] as usize;
            let end = predecessor_offsets[block.index() + 1] as usize;
            for &predecessor in &predecessors[start..end] {
                if !queued[predecessor.index()] {
                    queued[predecessor.index()] = true;
                    worklist.push(predecessor);
                }
            }
        }
        pool.give_flags(queued);
        pool.give_blocks(worklist);
        predecessor_graph = Some((predecessor_offsets, predecessors));
        removed = Some(dead);
    }

    if superblock.has_hint(hints::BRANCH_EXIT) && superblock.has_hint(hints::CARRY_INVERT) {
        sink_exit_carry_inverts(superblock, &live_in, precise_fault_flags);
    }
    if superblock.has_hint(hints::MULTIPLY_RECOVERY) {
        use_native_multiply_recovery(superblock);
    }
    if superblock.has_hint(hints::BRANCH) {
        fold_branches(superblock, &live_in);
    }
    if has_parity {
        let (predecessor_offsets, predecessors) =
            predecessor_graph.get_or_insert_with(|| build_predecessors(superblock, pool));
        optimize_parity(superblock, predecessor_offsets, predecessors, pool);
    }
    if superblock.has_hint(hints::BRANCH) && superblock.has_hint(hints::AUX_FLAG_STORE) {
        sink_path_flag_stores(superblock, &live_in, precise_fault_flags);
    }
    if superblock.has_hint(hints::SIGNED_SHIFT_RIGHT) && superblock.has_hint(hints::ADD_SUB) {
        fold_abs(superblock, &live_in, precise_fault_flags);
    }
    if let Some(dead) = removed {
        pool.give_flags(dead);
    }
    pool.give_flag_masks(live_in);
    if let Some((predecessor_offsets, predecessors)) = predecessor_graph {
        pool.give_indices(predecessor_offsets);
        pool.give_blocks(predecessors);
    }
}

fn build_predecessors(
    superblock: &SuperBlock,
    pool: &BufferPool,
) -> (alloc::vec::Vec<u32>, alloc::vec::Vec<BlockId>) {
    let block_count = superblock.blocks().count();
    let mut predecessor_offsets = pool.take_indices();
    predecessor_offsets.resize(block_count.saturating_add(1), 0);
    for (_, data) in superblock.blocks() {
        let Some(terminator) = data.terminator() else {
            continue;
        };
        for edge in terminator.kind().edges() {
            predecessor_offsets[edge.block().index() + 1] += 1;
        }
    }
    for index in 1..predecessor_offsets.len() {
        predecessor_offsets[index] += predecessor_offsets[index - 1];
    }

    let mut predecessors = pool.take_blocks();
    let edge_count = predecessor_offsets.last().copied().unwrap_or(0) as usize;
    if edge_count != 0 {
        let first = BlockId::from_index(0)
            .unwrap_or_else(|| unreachable!("a CFG edge requires at least one block"));
        predecessors.resize(edge_count, first);
    }
    let mut cursors = pool.take_indices();
    cursors.extend_from_slice(&predecessor_offsets[..block_count]);
    for (block, data) in superblock.blocks() {
        let Some(terminator) = data.terminator() else {
            continue;
        };
        for edge in terminator.kind().edges() {
            let cursor = &mut cursors[edge.block().index()];
            predecessors[*cursor as usize] = block;
            *cursor += 1;
        }
    }
    pool.give_indices(cursors);
    (predecessor_offsets, predecessors)
}

fn scan_block<const REVISIT: bool>(
    superblock: &mut SuperBlock,
    block: BlockId,
    mut required: FlagMask,
    dead: &mut [bool],
    has_parity: &mut bool,
    precise_fault_flags: bool,
) -> FlagMask {
    let Some(range) = superblock.block_instruction_range(block) else {
        return required;
    };
    if range.end > superblock.instructions.len() {
        return required;
    }
    let dead = if REVISIT {
        if range.end > dead.len() {
            return required;
        }
        &mut dead[..range.end]
    } else {
        dead
    };

    for index in range.clone().rev() {
        if REVISIT && dead[index] {
            continue;
        }

        let mut instruction = superblock.instructions.as_slice()[index];
        let opcode = instruction.opcode();
        if opcode == Opcode::Nop {
            if REVISIT {
                dead[index] = true;
            }
            continue;
        }
        let info = FLAG_INFO[opcode as usize];
        if precise_fault_flags
            && info.may_fault()
            && let Some(flags) = superblock.instruction_recovery_flags(instruction)
        {
            required = required.union(flags.native_mask());
        }
        if info.is_inert() {
            if !info.is_removable_value() {
                if REVISIT && !info.may_fault() {
                    dead[index] = true;
                }
            } else if results_unused_instruction(superblock, instruction) {
                if REVISIT {
                    dead[index] = true;
                }
                let inst = InstId::from_index(index)
                    .unwrap_or_else(|| unreachable!("instruction indices are representable"));
                superblock.remove_instruction(inst);
            }
            continue;
        }
        let inst = InstId::from_index(index)
            .unwrap_or_else(|| unreachable!("instruction indices are representable"));
        let removable_value = if opcode == Opcode::SubNzcv {
            rewrite_narrow_zero_compare(superblock, &range, index, inst, required);
            widen_unsigned_compare(superblock, inst, required);
            instruction = superblock.instructions[inst];
            FLAG_INFO[instruction.opcode() as usize].is_removable_value()
        } else {
            info.is_removable_value()
        };
        let effects = classify_info(info, instruction.opcode(), instruction.aux());
        let unused_write = effects.write.intersect(required).is_empty();
        let removable_flags = unused_write && (effects.is_removable() || effects.replacement.is_some());
        let can_discard = !unused_write
            && matches!(
                instruction.opcode(),
                Opcode::AddWithFlags
                    | Opcode::SubWithFlags
                    | Opcode::AndWithFlags
                    | Opcode::AdcWithFlags
                    | Opcode::SbbWithFlags
            );
        let results_are_unused = (removable_value || removable_flags || can_discard)
            .then(|| results_unused_instruction(superblock, instruction));
        let result_is_dead =
            (removable_value || removable_flags) && results_are_unused == Some(true);
        if removable_value && result_is_dead {
            if REVISIT {
                dead[index] = true;
            }
            superblock.remove_instruction(inst);
            continue;
        }

        let mut current = instruction;
        if unused_write {
            if removable_flags && result_is_dead {
                superblock.remove_instruction(inst);
                if REVISIT {
                    dead[index] = true;
                }
                continue;
            } else if let Some(replacement) = effects.replacement {
                if !rewrite_carry_increment(
                    superblock,
                    &range,
                    index,
                    inst,
                    instruction,
                    precise_fault_flags,
                ) {
                    if replacement == Opcode::Sub
                        && let Some([lhs, rhs]) = superblock.operands(inst)
                        && superblock.resolve_alias(*lhs) == superblock.resolve_alias(*rhs)
                        && let Some(result) = superblock.result_id(inst, 0)
                        && superblock
                            .value(result)
                            .is_some_and(|value| value.ty().is_integer())
                    {
                        let (lhs, rhs) = (*lhs, *rhs);
                        superblock.release_value(lhs);
                        superblock.release_value(rhs);
                        superblock.instructions[inst].rewrite(Opcode::Immediate, 0, 0);
                        superblock.values[result].mark_immediate();
                    } else {
                        superblock.instructions[inst].replace_opcode(replacement, instruction.aux());
                    }
                }
                current = superblock.instructions[inst];
            }
        } else if can_discard && results_are_unused == Some(true) {
            discard_flag_result(superblock, inst, instruction);
            current = superblock.instructions[inst];
        }

        if (current.opcode() == Opcode::TestNz
            && required
                .intersect(FlagMask::SF.union(FlagMask::CF))
                .is_empty())
            || (REVISIT && current.opcode() == Opcode::TestZ)
        {
            rewrite_narrow_test(superblock, &range, index, inst, current);
            current = superblock.instructions[inst];
        }

        *has_parity |= current.opcode() == Opcode::Parity;

        if matches!(
            current.opcode(),
            Opcode::Icmp | Opcode::SelectCmp | Opcode::SelectTest
        ) && required.intersect(NZCV).is_empty()
            && let Some(control) = crate::NzcvControl::decode(current.aux())
        {
            superblock.instructions[inst]
                .replace_opcode(current.opcode(), control.discard_nzcv().encode());
        } else if current.opcode() == Opcode::UnsignedDivideWide {
            optimize_unsigned_divide_wide(superblock, inst, current, required);
        } else if current.opcode().is_ext80_discardable_nzcv()
            && required.intersect(NZCV).is_empty()
        {
            superblock.instructions[inst]
                .replace_opcode(current.opcode(), current.aux() | crate::EXT80_DISCARD_NZCV_BIT);
        }

        let definite_write = if current.opcode() == Opcode::WriteRflags {
            write_rflags_definite_write(superblock, inst, effects.write)
        } else {
            effects.write
        };
        required = required.without(definite_write).union(effects.read);
    }
    required
}

#[inline(never)]
fn rewrite_narrow_test(
    superblock: &mut SuperBlock,
    range: &core::ops::Range<usize>,
    index: usize,
    inst: InstId,
    current: crate::Instruction,
) {
    let Some(size) = IntegerSize::decode(current.aux()) else {
        return;
    };
    if size.bits() >= 32 {
        return;
    }
    if let Some([lhs, rhs]) = superblock
        .operands(inst)
        .and_then(|operands| <&[ValueId; 2]>::try_from(operands).ok())
        .copied()
        && let Some(resolved_lhs) = resolve_unwidened_alias(superblock, lhs, size.bits())
        && resolve_unwidened_alias(superblock, rhs, size.bits()) == Some(resolved_lhs)
        && let Some((and_lhs, and_rhs)) =
            match_single_use_narrow_and_imm(superblock, range, index, lhs, size.bits(), 2)
        && superblock.replace_operand(inst, 0, and_lhs)
        && !superblock.replace_operand(inst, 1, and_rhs)
    {
        let _ = superblock.replace_operand(inst, 0, lhs);
    }
    if current.opcode() == Opcode::TestNz {
        superblock.instructions[inst].replace_opcode(Opcode::TestZ, current.aux());
    }
}

#[inline(never)]
fn optimize_unsigned_divide_wide(
    superblock: &mut SuperBlock,
    inst: InstId,
    current: crate::Instruction,
    required: FlagMask,
) {
    let mut aux = current.aux();
    if required.intersect(NZCV).is_empty() {
        aux |= 1;
    }
    if superblock
        .operands(inst)
        .and_then(|ops| ops.get(1))
        .copied()
        .is_some_and(|high| is_known_zero_value(superblock, high))
    {
        aux |= 2;
    }
    if aux != current.aux() {
        superblock.instructions[inst].replace_opcode(Opcode::UnsignedDivideWide, aux);
    }
}

#[inline(never)]
fn write_rflags_definite_write(
    superblock: &SuperBlock,
    inst: InstId,
    write: FlagMask,
) -> FlagMask {
    let unconditional = superblock
        .operands(inst)
        .and_then(|ops| ops.get(1))
        .copied()
        .and_then(|condition| superblock.immediate_value(condition))
        .is_some_and(|value| value != 0);
    if unconditional {
        write
    } else {
        FlagMask::NONE
    }
}

fn is_known_zero_value(superblock: &SuperBlock, mut value: ValueId) -> bool {
    for _ in 0..8 {
        let Some(resolved) = superblock.resolve_alias(value) else {
            return false;
        };
        let Some((inst, 0)) = superblock.defining_instruction(resolved) else {
            return false;
        };
        let Some(instruction) = superblock.instruction(inst) else {
            return false;
        };
        match instruction.opcode() {
            Opcode::Immediate => return instruction.aux() == 0,
            Opcode::ZeroExtend | Opcode::SignExtend | Opcode::Truncate | Opcode::Copy => {
                let Some(&next) = superblock.operands(inst).and_then(|ops| ops.first()) else {
                    return false;
                };
                value = next;
            }
            Opcode::Sub | Opcode::SubWithFlags | Opcode::Xor => {
                let Some([lhs, rhs]) = superblock.operands(inst) else {
                    return false;
                };
                return superblock.resolve_alias(*lhs) == superblock.resolve_alias(*rhs);
            }
            _ => return false,
        }
    }
    false
}

#[inline(never)]
fn rewrite_carry_increment(
    superblock: &mut SuperBlock,
    range: &core::ops::Range<usize>,
    index: usize,
    inst: InstId,
    instruction: crate::Instruction,
    precise_fault_flags: bool,
) -> bool {
    let matches_rhs = match instruction.opcode() {
        Opcode::AdcWithFlags => false,
        Opcode::SbbWithFlags => true,
        _ => return false,
    };
    let Some([lhs, rhs]) = superblock.operands(inst) else {
        return false;
    };
    let Some(bits) = superblock
        .value(*lhs)
        .and_then(|value| value.ty().bit_width())
    else {
        return false;
    };
    if !matches!(bits, 32 | 64) {
        return false;
    }
    let mask = if bits == 64 { u64::MAX } else { u32::MAX as u64 };
    let Some(imm) = superblock.immediate_value(*rhs) else {
        return false;
    };
    let expected = if matches_rhs { mask } else { 0 };
    if (imm & mask) != expected {
        return false;
    }
    let mut previous = None;
    let mut cursor = index;
    while cursor > range.start {
        cursor -= 1;
        let Some(prev) = InstId::from_index(cursor) else {
            break;
        };
        let Some(prev_inst) = superblock.instruction(prev) else {
            break;
        };
        let prev_opcode = prev_inst.opcode();
        if prev_opcode == Opcode::CarryInvert {
            previous = Some(prev);
            break;
        }
        if prev_opcode == Opcode::Nop {
            continue;
        }
        let prev_info = FLAG_INFO[prev_opcode as usize];
        let prev_effects = classify_info(prev_info, prev_opcode, prev_inst.aux());
        if prev_info.may_fault()
            || !prev_effects.read.is_empty()
            || !prev_effects.write.is_empty()
        {
            break;
        }
    }
    if let Some(previous) = previous {
        if precise_fault_flags {
            return false;
        }
        superblock.remove_instruction(previous);
        superblock.instructions[inst].replace_opcode(
            Opcode::ConditionalIncrement,
            NzcvCondition::CarryClear.encode(),
        );
        return true;
    }
    superblock.instructions[inst].replace_opcode(
        Opcode::ConditionalIncrement,
        NzcvCondition::CarrySet.encode(),
    );
    true
}

#[inline(never)]
fn rewrite_narrow_zero_compare(
    superblock: &mut SuperBlock,
    range: &core::ops::Range<usize>,
    index: usize,
    inst: InstId,
    required: FlagMask,
) {
    let Some(instruction) = superblock.instruction(inst).copied() else {
        return;
    };
    if instruction.opcode() != Opcode::SubNzcv {
        return;
    }
    let Some(size) = IntegerSize::decode(instruction.aux()) else {
        return;
    };
    if size.bits() >= 32 || required.intersect(NZCV) != FlagMask::ZF {
        return;
    }
    let Some([lhs, rhs]) = superblock
        .operands(inst)
        .and_then(|operands| <&[ValueId; 2]>::try_from(operands).ok())
        .copied()
    else {
        return;
    };
    if superblock.immediate_value(rhs) != Some(0) {
        return;
    }
    if let Some((and_lhs, and_rhs)) =
        match_single_use_narrow_and_imm(superblock, range, index, lhs, size.bits(), 1)
    {
        if superblock.replace_operand(inst, 0, and_lhs)
            && superblock.replace_operand(inst, 1, and_rhs)
        {
            superblock.instructions[inst].replace_opcode(Opcode::TestZ, instruction.aux());
            return;
        }
    }
    if !superblock.replace_operand(inst, 1, lhs) {
        return;
    }
    superblock.instructions[inst].replace_opcode(Opcode::TestZ, instruction.aux());
}

fn resolve_unwidened_alias(
    superblock: &SuperBlock,
    mut value: ValueId,
    min_bits: u8,
) -> Option<ValueId> {
    let min_bits = u16::from(min_bits);
    for _ in 0..16 {
        let record = superblock.value(value)?;
        if record.ty().bit_width()? < min_bits {
            return None;
        }
        match record.definition() {
            crate::ValueDef::Alias { value: next } => value = next,
            crate::ValueDef::Instruction { .. } => return Some(value),
        }
    }
    None
}

fn match_single_use_narrow_and_imm(
    superblock: &SuperBlock,
    range: &core::ops::Range<usize>,
    index: usize,
    value: ValueId,
    bits: u8,
    expected_uses: u32,
) -> Option<(ValueId, ValueId)> {
    let mut cur = resolve_unwidened_alias(superblock, value, bits)?;
    if superblock.use_count(cur) != Some(expected_uses) {
        return None;
    }
    let (mut def_inst, 0) = superblock.defining_instruction(cur)? else {
        return None;
    };
    if !range.contains(&def_inst.index()) || def_inst.index() >= index {
        return None;
    }
    if superblock.instruction(def_inst)?.opcode() == Opcode::ZeroExtend {
        let [inner] = superblock.operands(def_inst)? else {
            return None;
        };
        if superblock.value(*inner)?.ty().bit_width()? != u16::from(bits) {
            return None;
        }
        cur = resolve_unwidened_alias(superblock, *inner, bits)?;
        if superblock.use_count(cur) != Some(1) {
            return None;
        }
        let (and_inst, 0) = superblock.defining_instruction(cur)? else {
            return None;
        };
        def_inst = and_inst;
        if !range.contains(&def_inst.index()) || def_inst.index() >= index {
            return None;
        }
    }
    if superblock.instruction(def_inst)?.opcode() != Opcode::And {
        return None;
    }
    if superblock.value(cur)?.ty().bit_width()? != u16::from(bits) {
        return None;
    }
    let [a, b] = superblock.operands(def_inst)? else {
        return None;
    };
    let (a, b) = (*a, *b);
    if superblock.immediate_value(b).is_some() {
        Some((a, b))
    } else if superblock.immediate_value(a).is_some() {
        Some((b, a))
    } else {
        None
    }
}

#[inline(never)]
fn widen_unsigned_compare(superblock: &mut SuperBlock, inst: InstId, required: FlagMask) {
    let instruction = superblock.instructions[inst];
    if instruction.opcode() != Opcode::SubNzcv
        || !required
            .intersect(FlagMask::SF.union(FlagMask::OF))
            .is_empty()
    {
        return;
    }
    let Some(size) = IntegerSize::decode(instruction.aux()).filter(|size| size.bits() < 32) else {
        return;
    };
    let Some(operands) = superblock.operands(inst) else {
        return;
    };
    if operands.iter().all(|&value| {
        superblock
            .value(value)
            .and_then(|record| record.ty().bit_width())
            .is_some_and(|bits| bits >= 32)
            && is_zero_extended_to_width(superblock, value, size.bits(), 0)
    }) {
        superblock.instructions[inst].replace_opcode(Opcode::SubNzcv, IntegerSize::I32.encode());
    }
}

#[inline(never)]
fn is_zero_extended_to_width(
    superblock: &SuperBlock,
    value: ValueId,
    bits: u8,
    depth: u8,
) -> bool {
    if depth >= 6 || bits >= 32 {
        return false;
    }
    let Some(resolved) = superblock.resolve_alias(value) else {
        return false;
    };
    let Some(resolved_bits) = superblock
        .value(resolved)
        .and_then(|record| record.ty().bit_width())
    else {
        return false;
    };
    let Some((definition, 0)) = superblock.defining_instruction(resolved) else {
        return false;
    };
    let Some(producer) = superblock.instruction(definition) else {
        return false;
    };
    let limit = 1_u64 << bits;
    let resolved_mask = if resolved_bits == 64 {
        u64::MAX
    } else {
        (1_u64 << resolved_bits) - 1
    };
    match producer.opcode() {
        Opcode::Immediate => (producer.aux() & resolved_mask) < limit,
        Opcode::LoadMem | Opcode::Extract | Opcode::Truncate => resolved_bits <= u16::from(bits),
        Opcode::Copy => superblock
            .operands(definition)
            .and_then(|ops| ops.first())
            .copied()
            .is_some_and(|src| is_zero_extended_to_width(superblock, src, bits, depth + 1)),
        Opcode::ExtractBits => {
            BitRange::decode(producer.aux()).is_some_and(|range| range.bits() <= bits)
        }
        Opcode::And => superblock.operands(definition).is_some_and(|ops| {
            ops.iter().any(|&op| {
                superblock
                    .immediate_value(op)
                    .is_some_and(|imm| (imm & resolved_mask) < limit)
            })
        }),
        Opcode::ShiftRight => {
            resolved_bits <= 32
                && superblock.operands(definition).is_some_and(|ops| {
                    ops.get(1)
                        .and_then(|&count| superblock.immediate_value(count))
                        .is_some_and(|count| {
                            count < u64::from(resolved_bits)
                                && resolved_bits - count as u16 <= u16::from(bits)
                        })
                })
        }
        Opcode::NzcvSelect | Opcode::Icmp => true,
        Opcode::Parity => ParityControl::decode(producer.aux())
            .is_some_and(|control| control.mask() && !control.boolean_input()),
        _ => false,
    }
}

fn discard_flag_result(superblock: &mut SuperBlock, inst: InstId, instruction: crate::Instruction) {
    let opcode = match instruction.opcode() {
        Opcode::AddWithFlags => Opcode::AddNzcv,
        Opcode::SubWithFlags => Opcode::SubNzcv,
        Opcode::AndWithFlags => Opcode::TestNz,
        Opcode::AdcWithFlags => Opcode::AdcNzcv,
        Opcode::SbbWithFlags => Opcode::SbbNzcv,
        _ => return,
    };
    let Some(lhs) = superblock
        .operands(inst)
        .and_then(|operands| operands.first())
        .copied()
    else {
        return;
    };
    let Some(size) = superblock
        .value(lhs)
        .and_then(|value| IntegerSize::from_type(value.ty()))
    else {
        return;
    };
    superblock.instructions[inst].discard_results(opcode, size.encode());
}

#[cold]
#[inline(never)]
fn sink_exit_carry_inverts(
    superblock: &mut SuperBlock,
    live_in: &[FlagMask],
    precise_fault_flags: bool,
) {
    for index in 0..superblock.blocks().count() {
        let block = BlockId::from_index(index)
            .unwrap_or_else(|| unreachable!("block indices are representable"));
        let Some(terminator) = superblock.block(block).and_then(|block| block.terminator()) else {
            continue;
        };
        let TerminatorKind::Branch {
            condition,
            taken,
            skipped,
        } = terminator.kind()
        else {
            continue;
        };
        if let crate::BranchCondition::Constant(value) = condition {
            let active = if value { taken } else { skipped };
            if !matches!(active, BranchTarget::Exit { .. }) {
                continue;
            }
        } else {
            if !matches!(taken, BranchTarget::Exit { .. })
                && !matches!(skipped, BranchTarget::Exit { .. })
            {
                continue;
            }
            let internal_flags =
                internal_target_flags(taken, live_in).union(internal_target_flags(skipped, live_in));
            if internal_flags.contains(FlagMask::CF)
                || matches!(
                    condition,
                    crate::BranchCondition::Nzcv(condition)
                        if condition.flag_mask().contains(FlagMask::CF)
                )
            {
                continue;
            }
        }

        let Some(range) = superblock.block_instruction_range(block) else {
            continue;
        };
        let candidate = range.rev().find_map(|index| {
            let inst = InstId::from_index(index)?;
            let instruction = superblock.instruction(inst)?;
            if precise_fault_flags
                && superblock
                    .recovery_flags(inst)
                    .is_some_and(|flags| flags.native_mask().contains(FlagMask::CF))
            {
                return Some((inst, instruction.opcode()));
            }
            let effects = classify(instruction.opcode(), instruction.aux());
            (!effects
                .read
                .union(effects.write)
                .intersect(FlagMask::CF)
                .is_empty())
            .then_some((inst, instruction.opcode()))
        });
        let Some((inst, Opcode::CarryInvert)) = candidate else {
            continue;
        };

        superblock.remove_instruction(inst);
        let Some(terminator) = superblock
            .blocks
            .get_mut(block)
            .and_then(|record| record.terminator.as_mut())
        else {
            continue;
        };
        terminator.invert_exit_carry();
    }
}

fn internal_target_flags(target: BranchTarget, live_in: &[FlagMask]) -> FlagMask {
    match target {
        BranchTarget::Block(edge) => live_in[edge.block().index()],
        BranchTarget::Exit { .. } => FlagMask::NONE,
    }
}

#[cold]
#[inline(never)]
fn sink_path_flag_stores(
    superblock: &mut SuperBlock,
    live_in: &[FlagMask],
    precise_fault_flags: bool,
) {
    for index in 0..superblock.blocks().count() {
        let block = BlockId::from_index(index)
            .unwrap_or_else(|| unreachable!("block indices are representable"));
        let Some(terminator) = superblock.block(block).and_then(|block| block.terminator()) else {
            continue;
        };
        let TerminatorKind::Branch {
            condition,
            taken,
            skipped,
        } = terminator.kind()
        else {
            continue;
        };
        if matches!(condition, crate::BranchCondition::Constant(_)) {
            continue;
        }
        let taken_is_backedge =
            matches!(taken, BranchTarget::Block(edge) if edge.block().index() <= block.index());
        let skipped_is_backedge =
            matches!(skipped, BranchTarget::Block(edge) if edge.block().index() <= block.index());
        let taken_flags = target_flags(taken, live_in);
        let skipped_flags = target_flags(skipped, live_in);
        let mut movable = FlagMask::NONE;
        for flag in [FlagMask::PF, FlagMask::AF] {
            let taken_needs = taken_flags.contains(flag);
            let skipped_needs = skipped_flags.contains(flag);
            if taken_needs == skipped_needs {
                continue;
            }
            if (taken_needs && taken_is_backedge) || (skipped_needs && skipped_is_backedge) {
                continue;
            }
            movable = movable.union(flag);
        }
        let Some(range) = superblock.block_instruction_range(block) else {
            continue;
        };
        for instruction_index in range.rev() {
            if movable.is_empty() {
                break;
            }
            let inst = InstId::from_index(instruction_index)
                .unwrap_or_else(|| unreachable!("instruction indices are representable"));
            let Some(instruction) = superblock.instruction(inst).copied() else {
                continue;
            };
            let flag = match instruction.opcode() {
                Opcode::StorePf if movable.contains(FlagMask::PF) => Some(FlagMask::PF),
                Opcode::StoreAf if movable.contains(FlagMask::AF) => Some(FlagMask::AF),
                _ => None,
            };
            if let Some(flag) = flag {
                let Some(value) = superblock
                    .operands(inst)
                    .and_then(|operands| operands.first())
                    .copied()
                else {
                    continue;
                };
                let (source, deferred) = branch_flag_value(superblock, flag, value);
                if taken_flags.contains(flag) {
                    retain_flag_value(superblock, source);
                    superblock.set_branch_flag(block, true, flag, source);
                }
                if skipped_flags.contains(flag) {
                    retain_flag_value(superblock, source);
                    superblock.set_branch_flag(block, false, flag, source);
                }
                superblock.remove_instruction(inst);
                if let Some(rewrite) = deferred
                    && results_unused(superblock, rewrite.instruction())
                {
                    match rewrite {
                        ProducerRewrite::Remove(producer) => {
                            superblock.remove_instruction(producer);
                        }
                        ProducerRewrite::DiscardResults {
                            instruction,
                            opcode,
                            aux,
                        } => {
                            superblock.instructions[instruction].discard_results(opcode, aux);
                        }
                    }
                }
                movable = movable.without(flag);
                continue;
            }

            let effects = classify(instruction.opcode(), instruction.aux());
            if precise_fault_flags
                && effects.may_fault()
                && let Some(flags) = superblock.instruction_recovery_flags(instruction)
            {
                movable = movable.without(flags.native_mask());
            }
            movable = movable.without(effects.read.union(effects.write));
        }
    }
}

fn branch_flag_value(
    superblock: &SuperBlock,
    flag: FlagMask,
    value: ValueId,
) -> (FlagValue, Option<ProducerRewrite>) {
    if superblock.use_count(value) != Some(1) {
        return (FlagValue::Value(value), None);
    }
    let Some((producer, result)) = superblock.defining_instruction(value) else {
        return (FlagValue::Value(value), None);
    };
    let Some(producer_value) = superblock.result_id(producer, result) else {
        return (FlagValue::Value(value), None);
    };
    let Some([lhs, rhs]) = superblock.operands(producer) else {
        return (FlagValue::Value(value), None);
    };
    let Some(instruction) = superblock.instruction(producer) else {
        return (FlagValue::Value(value), None);
    };
    let Some(size) = superblock
        .value(*lhs)
        .and_then(|value| IntegerSize::from_type(value.ty()))
    else {
        return (FlagValue::Value(value), None);
    };
    if result != 0 || superblock.use_count(producer_value) != Some(1) {
        return (FlagValue::Value(value), None);
    }
    match (flag, instruction.opcode()) {
        (FlagMask::AF, Opcode::Xor) => (
            FlagValue::Xor {
                lhs: *lhs,
                rhs: *rhs,
            },
            Some(ProducerRewrite::Remove(producer)),
        ),
        (FlagMask::PF, Opcode::AddWithFlags) => (
            FlagValue::Arithmetic {
                operation: crate::FlagArithmetic::Add,
                lhs: *lhs,
                rhs: *rhs,
            },
            Some(ProducerRewrite::DiscardResults {
                instruction: producer,
                opcode: Opcode::AddNzcv,
                aux: size as u64,
            }),
        ),
        (FlagMask::PF, Opcode::SubWithFlags) => (
            FlagValue::Arithmetic {
                operation: crate::FlagArithmetic::Sub,
                lhs: *lhs,
                rhs: *rhs,
            },
            Some(ProducerRewrite::DiscardResults {
                instruction: producer,
                opcode: Opcode::SubNzcv,
                aux: size as u64,
            }),
        ),
        _ => (FlagValue::Value(value), None),
    }
}

fn retain_flag_value(superblock: &mut SuperBlock, source: FlagValue) {
    for value in source.values().into_iter().flatten() {
        superblock.retain_value(value);
    }
}

#[derive(Copy, Clone)]
enum ProducerRewrite {
    Remove(InstId),
    DiscardResults {
        instruction: InstId,
        opcode: Opcode,
        aux: u64,
    },
}

impl ProducerRewrite {
    const fn instruction(self) -> InstId {
        match self {
            Self::Remove(instruction) | Self::DiscardResults { instruction, .. } => instruction,
        }
    }
}

#[cold]
#[inline(never)]
fn use_native_multiply_recovery(superblock: &mut SuperBlock) {
    for index in 0..superblock.recoveries.len() {
        let Some(recovery) = superblock.recoveries[index] else {
            continue;
        };
        let word = match recovery.recipe() {
            RecoveryFlags::SignedMultiply { word, .. }
            | RecoveryFlags::UnsignedMultiply { word, .. } => word,
            _ => continue,
        };
        let hot = superblock
            .defining_instruction(word)
            .and_then(|(inst, _)| superblock.instruction(inst))
            .is_some_and(|instruction| instruction.opcode() != Opcode::Nop);
        if hot {
            superblock.recoveries[index] = Some(FlagRecovery::new(
                RecoveryFlags::Native {
                    carry_inverted: true,
                },
                true,
            ));
        }
    }
}

/// Removes byte-parity reduction after PF has already been normalized to 0/1.
///
/// The block state is initialized conservatively so backedges retain the full
/// reduction. Forward acyclic paths can propagate the cheaper Boolean form.
#[cold]
#[inline(never)]
fn optimize_parity(
    superblock: &mut SuperBlock,
    predecessor_offsets: &[u32],
    predecessors: &[BlockId],
    pool: &BufferPool,
) {
    let block_count = superblock.blocks().count();
    let mut full = pool.take_flags();
    full.resize(block_count, true);

    for index in 0..block_count {
        let Some(block) = BlockId::from_index(index) else {
            continue;
        };
        let start = predecessor_offsets[index] as usize;
        let end = predecessor_offsets[index + 1] as usize;
        let mut has_full_byte = start == end
            || predecessors[start..end]
                .iter()
                .any(|predecessor| full[predecessor.index()]);

        let Some(range) = superblock.block_instruction_range(block) else {
            continue;
        };
        for instruction_index in range {
            let Some(inst) = InstId::from_index(instruction_index) else {
                continue;
            };
            let Some(instruction) = superblock.instruction(inst).copied() else {
                continue;
            };
            match instruction.opcode() {
                Opcode::StorePf => {
                    has_full_byte = superblock
                        .operands(inst)
                        .and_then(|operands| operands.first())
                        .and_then(|&value| superblock.defining_instruction(value))
                        .and_then(|(inst, _)| superblock.instruction(inst))
                        .is_none_or(|producer| producer.opcode() != Opcode::NzcvSelect);
                }
                Opcode::Parity if !has_full_byte => {
                    let Some(control) = ParityControl::decode(instruction.aux()) else {
                        continue;
                    };
                    superblock.instructions[inst]
                        .replace_opcode(Opcode::Parity, control.with_boolean_input().encode());
                }
                _ => {}
            }
        }
        full[index] = has_full_byte;
    }

    pool.give_flags(full);
}

#[inline(never)]
fn fold_branches(superblock: &mut SuperBlock, live_in: &[FlagMask]) {
    for index in 0..superblock.blocks().count() {
        let block = BlockId::from_index(index)
            .unwrap_or_else(|| unreachable!("block indices are representable"));
        let Some(terminator) = superblock.block(block).and_then(|block| block.terminator()) else {
            continue;
        };
        let TerminatorKind::Branch {
            condition: crate::BranchCondition::Nzcv(condition),
            taken,
            skipped,
        } = terminator.kind()
        else {
            continue;
        };
        let flags_out = target_flags(taken, live_in).union(target_flags(skipped, live_in));
        if !flags_out.intersect(NZCV).is_empty() {
            continue;
        }

        let Some(range) = superblock.block_instruction_range(block) else {
            continue;
        };
        let producer = range.rev().find_map(|index| {
            let inst = InstId::from_index(index)?;
            let opcode = superblock.instruction(inst)?.opcode();
            (!matches!(
                opcode,
                Opcode::Nop | Opcode::WriteState | Opcode::StorePf | Opcode::StoreAf
            ))
            .then_some(inst)
        });
        let Some(producer) = producer else {
            continue;
        };
        let Some(instruction) = superblock.instruction(producer) else {
            continue;
        };
        if instruction.opcode() == Opcode::AxFlag {
            let Some(condition) = fp_condition(condition) else {
                continue;
            };
            let Some(terminator) = superblock
                .blocks
                .get_mut(block)
                .and_then(|record| record.terminator.as_mut())
            else {
                continue;
            };
            let TerminatorKind::Branch {
                condition: branch_condition,
                ..
            } = terminator.kind_mut()
            else {
                continue;
            };
            *branch_condition = crate::BranchCondition::Nzcv(condition);
            superblock.remove_instruction(producer);
            continue;
        }
        if matches!(instruction.opcode(), Opcode::TestNz | Opcode::TestZ)
            && matches!(condition, NzcvCondition::Equal | NzcvCondition::NotEqual)
        {
            let Some([lhs, rhs]) = superblock.operands(producer) else {
                continue;
            };
            let (lhs, rhs) = (*lhs, *rhs);
            let Some(size) = IntegerSize::decode(instruction.aux()) else {
                continue;
            };
            let Some(lhs_ty) = superblock.value(lhs).map(|record| record.ty()) else {
                continue;
            };
            let lhs_bits = match lhs_ty {
                Type::I32 => 32_u8,
                Type::I64 => 64_u8,
                _ => continue,
            };
            let exact_zero_test = superblock.immediate_value(lhs).is_none()
                && superblock.resolve_alias(lhs).is_some()
                && superblock.resolve_alias(lhs) == superblock.resolve_alias(rhs)
                && (size.bits() == lhs_bits
                    || (size.bits() < 32
                        && lhs_ty == Type::I32
                        && is_zero_extended_to_width(superblock, lhs, size.bits(), 0)));
            let both_exits = matches!(taken, BranchTarget::Exit { .. })
                && matches!(skipped, BranchTarget::Exit { .. });
            let can_swap = condition == NzcvCondition::NotEqual
                || (superblock.branch_flags(block, true).next().is_none()
                    && superblock.branch_flags(block, false).next().is_none());
            if !exact_zero_test
                || !can_swap
                || (both_exits && !superblock.exit_state(block).is_empty())
            {
                continue;
            }
            superblock.retain_value(lhs);
            let Some(terminator) = superblock
                .blocks
                .get_mut(block)
                .and_then(|record| record.terminator.as_mut())
            else {
                continue;
            };
            let TerminatorKind::Branch {
                condition: branch_condition,
                taken: branch_taken,
                skipped: branch_skipped,
            } = terminator.kind_mut()
            else {
                continue;
            };
            if condition == NzcvCondition::Equal {
                core::mem::swap(branch_taken, branch_skipped);
            }
            *branch_condition = crate::BranchCondition::Value(lhs);
            superblock.remove_instruction(producer);
            continue;
        }
        if !matches!(instruction.opcode(), Opcode::SubWithFlags | Opcode::SubNzcv) {
            continue;
        }
        let Some([lhs, rhs]) = superblock.operands(producer) else {
            continue;
        };
        let (lhs, rhs) = (*lhs, *rhs);
        if instruction.opcode() == Opcode::SubNzcv {
            let Some(size) = IntegerSize::decode(instruction.aux()) else {
                continue;
            };
            let lhs_bits = superblock
                .value(lhs)
                .and_then(|record| record.ty().bit_width());
            if size.bits() < 32 && lhs_bits != Some(u16::from(size.bits())) {
                continue;
            }
        }
        if instruction.result_count() != 0 && !results_unused(superblock, producer) {
            continue;
        }

        superblock.retain_value(lhs);
        superblock.retain_value(rhs);
        let Some(terminator) = superblock
            .blocks
            .get_mut(block)
            .and_then(|record| record.terminator.as_mut())
        else {
            continue;
        };
        let TerminatorKind::Branch {
            condition: branch_condition,
            ..
        } = terminator.kind_mut()
        else {
            continue;
        };
        *branch_condition = crate::BranchCondition::Compare {
            lhs,
            rhs,
            condition,
        };
        superblock.remove_instruction(producer);
    }
}

const fn fp_condition(condition: NzcvCondition) -> Option<NzcvCondition> {
    match condition {
        NzcvCondition::CarrySet => Some(NzcvCondition::GreaterOrEqual),
        NzcvCondition::Higher => Some(NzcvCondition::Greater),
        NzcvCondition::CarryClear => Some(NzcvCondition::Less),
        NzcvCondition::LowerOrSame | NzcvCondition::LessOrEqual => Some(NzcvCondition::LessOrEqual),
        _ => None,
    }
}

fn live_out(superblock: &SuperBlock, block: BlockId, live_in: &[FlagMask]) -> FlagMask {
    let Some(terminator) = superblock.block(block).and_then(|block| block.terminator()) else {
        return FlagMask::ARITHMETIC;
    };
    match terminator.kind() {
        TerminatorKind::Jump(edge) => live_in[edge.block().index()],
        TerminatorKind::Branch {
            condition,
            taken,
            skipped,
        } => match condition {
            crate::BranchCondition::Constant(value) => {
                target_flags(if value { taken } else { skipped }, live_in)
            }
            crate::BranchCondition::Nzcv(condition) => target_flags(taken, live_in)
                .union(target_flags(skipped, live_in))
                .union(condition.flag_mask()),
            crate::BranchCondition::Value(_) => {
                target_flags(taken, live_in).union(target_flags(skipped, live_in))
            }
            crate::BranchCondition::Compare { .. } => {
                let flags = target_flags(taken, live_in).union(target_flags(skipped, live_in));
                if condition.clobbers_nzcv(superblock) {
                    flags.without(NZCV)
                } else {
                    flags
                }
            }
        },
        TerminatorKind::Call { .. } | TerminatorKind::Exit { .. } => FlagMask::ARITHMETIC,
    }
}

fn target_flags(target: BranchTarget, live_in: &[FlagMask]) -> FlagMask {
    match target {
        BranchTarget::Block(edge) => live_in[edge.block().index()],
        BranchTarget::Exit { .. } => FlagMask::ARITHMETIC,
    }
}

fn results_unused(superblock: &SuperBlock, inst: InstId) -> bool {
    superblock
        .instruction(inst)
        .is_some_and(|instruction| results_unused_instruction(superblock, *instruction))
}

#[inline]
fn results_unused_instruction(superblock: &SuperBlock, instruction: crate::Instruction) -> bool {
    let count = instruction.result_count() as usize;
    let start = instruction.result_start() as usize;
    let values = superblock.values.as_slice();
    if count == 1 {
        return values.get(start).is_some_and(|result| result.use_count() == 0);
    }
    if count == 0 {
        return true;
    }
    let Some(end) = start.checked_add(count) else {
        return false;
    };
    let Some(results) = values.get(start..end) else {
        return false;
    };
    results.iter().all(|result| result.use_count() == 0)
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;
    use crate::{
        AccessSize, Alignment, BranchCondition, ExitReason, ExitTarget, FaultMode, GuestMode,
        GuestSource, MemoryAccess, MemoryOffset, MemoryOperand, MemoryOrder, RestartMode,
        StateSlot, SuperBlockBuilder, Type, verify,
    };

    /// Whether a flag write that only a poll observes survives elimination.
    fn poll_keeps_dead_flag_write(precise_fault_flags: bool) -> bool {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let poll_source = builder.add_source(GuestSource::new(0x1004)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let lhs = block
            .read_state(source, Type::I64, StateSlot::Gpr(0))
            .unwrap();
        let rhs = block
            .read_state(source, Type::I64, StateSlot::Gpr(1))
            .unwrap();
        block.sub_nzcv(source, lhs, rhs, IntegerSize::I64).unwrap();
        block
            .set_statepoint(
                poll_source,
                FlagRecovery::new(
                    RecoveryFlags::Native {
                        carry_inverted: true,
                    },
                    true,
                ),
                [],
            )
            .unwrap();
        block.interrupt_poll(poll_source).unwrap();
        block.clear_statepoint();
        block
            .sub_nzcv(poll_source, rhs, lhs, IntegerSize::I64)
            .unwrap();
        block
            .exit(Some(poll_source), ExitReason::Return, ExitTarget::None)
            .unwrap();
        let mut ir = builder.finish().unwrap();
        let opcode = ir
            .instructions()
            .find(|(_, inst)| {
                inst.source() == Some(source) && !matches!(inst.opcode(), Opcode::ReadState)
            })
            .unwrap()
            .1
            .opcode();
        eliminate(&mut ir, &BufferPool::default(), true, precise_fault_flags);
        ir.instructions()
            .any(|(_, inst)| inst.source() == Some(source) && inst.opcode() == opcode)
    }

    #[test]
    fn precise_fault_policy_keeps_flags_observed_by_a_poll() {
        assert!(poll_keeps_dead_flag_write(true));
    }

    #[test]
    fn relaxed_fault_policy_lets_a_poll_drop_dead_flags() {
        assert!(!poll_keeps_dead_flag_write(false));
    }

    #[test]
    fn fault_flag_precision_controls_auxiliary_flag_liveness() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("builder must initialize: {error:?}"));
        let entry = builder.entry();
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let fault_source = builder
            .add_source(GuestSource::new(0x1001))
            .unwrap_or_else(|error| panic!("fault source must build: {error:?}"));
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry block must open: {error:?}"));
        let old = block
            .immediate(source, Type::I32, 0x12)
            .unwrap_or_else(|error| panic!("old flags must build: {error:?}"));
        block
            .store_af(source, old)
            .unwrap_or_else(|error| panic!("old AF must build: {error:?}"));
        block
            .store_pf(source, old)
            .unwrap_or_else(|error| panic!("old PF must build: {error:?}"));
        let address = block
            .immediate(source, Type::Address64, 0x1000)
            .unwrap_or_else(|error| panic!("address must build: {error:?}"));
        let access = MemoryAccess::temporal(
            AccessSize::Byte,
            Alignment::Unknown,
            MemoryOrder::Relaxed,
            FaultMode::Guest,
            RestartMode::Source,
        )
        .unwrap_or_else(|error| panic!("memory access must build: {error:?}"));
        let access = block
            .add_memory(access)
            .unwrap_or_else(|error| panic!("memory access must intern: {error:?}"));
        block
            .set_statepoint(
                fault_source,
                FlagRecovery::new(
                    RecoveryFlags::Native {
                        carry_inverted: false,
                    },
                    false,
                ),
                [],
            )
            .unwrap_or_else(|error| panic!("statepoint must build: {error:?}"));
        block
            .load_mem(
                fault_source,
                address,
                address,
                Type::I8,
                MemoryOperand::new(access, MemoryOffset::Base),
            )
            .unwrap_or_else(|error| panic!("faulting load must build: {error:?}"));
        block.clear_statepoint();
        let new = block
            .immediate(source, Type::I32, 0x34)
            .unwrap_or_else(|error| panic!("new flags must build: {error:?}"));
        block
            .store_af(source, new)
            .unwrap_or_else(|error| panic!("new AF must build: {error:?}"));
        block
            .store_pf(source, new)
            .unwrap_or_else(|error| panic!("new PF must build: {error:?}"));
        block
            .exit(Some(source), ExitReason::Return, ExitTarget::None)
            .unwrap_or_else(|error| panic!("exit must build: {error:?}"));

        let superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("input IR must verify: {error:?}"));
        let mut precise = superblock.clone();
        eliminate(&mut precise, &BufferPool::default(), true, true);
        let mut nzcv_only = superblock;
        eliminate(&mut nzcv_only, &BufferPool::default(), true, false);
        let auxiliary_stores = |superblock: &SuperBlock| {
            superblock
                .instructions()
                .filter(|(_, instruction)| {
                    matches!(instruction.opcode(), Opcode::StorePf | Opcode::StoreAf)
                })
                .count()
        };

        assert_eq!(auxiliary_stores(&precise), 4);
        assert_eq!(auxiliary_stores(&nzcv_only), 2);
    }

    #[test]
    fn fault_recovery_keeps_a_cold_arithmetic_recipe() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("builder must initialize: {error:?}"));
        let entry = builder.entry();
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let fault_source = builder
            .add_source(GuestSource::new(0x1004))
            .unwrap_or_else(|error| panic!("fault source must build: {error:?}"));
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry block must open: {error:?}"));
        let lhs = block
            .immediate(source, Type::I32, 7)
            .unwrap_or_else(|error| panic!("lhs must build: {error:?}"));
        let rhs = block
            .immediate(source, Type::I32, 3)
            .unwrap_or_else(|error| panic!("rhs must build: {error:?}"));
        let result = block
            .sub_with_flags(source, lhs, rhs)
            .unwrap_or_else(|error| panic!("subtraction must build: {error:?}"));
        let address = block
            .immediate(source, Type::Address64, 0x2000)
            .unwrap_or_else(|error| panic!("address must build: {error:?}"));
        let access = MemoryAccess::temporal(
            AccessSize::Byte,
            Alignment::Unknown,
            MemoryOrder::Relaxed,
            FaultMode::Guest,
            RestartMode::Source,
        )
        .unwrap_or_else(|error| panic!("memory access must build: {error:?}"));
        let access = block
            .add_memory(access)
            .unwrap_or_else(|error| panic!("memory access must intern: {error:?}"));
        block
            .set_statepoint(
                fault_source,
                FlagRecovery::new(
                    RecoveryFlags::Arithmetic {
                        operation: crate::FlagArithmetic::Sub,
                        result,
                        rhs,
                        bits: 32,
                        preserve: FlagMask::NONE,
                        native_carry_inverted: true,
                    },
                    true,
                ),
                [],
            )
            .unwrap_or_else(|error| panic!("statepoint must build: {error:?}"));
        block
            .load_mem(
                fault_source,
                address,
                address,
                Type::I8,
                MemoryOperand::new(access, MemoryOffset::Base),
            )
            .unwrap_or_else(|error| panic!("faulting load must build: {error:?}"));
        block.clear_statepoint();
        block
            .exit(Some(source), ExitReason::Return, ExitTarget::None)
            .unwrap_or_else(|error| panic!("exit must build: {error:?}"));

        let mut superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("input IR must verify: {error:?}"));
        eliminate(&mut superblock, &BufferPool::default(), true, false);

        assert!(
            superblock
                .source_recovery(fault_source)
                .is_some_and(|recovery| {
                    matches!(recovery.recipe(), RecoveryFlags::Arithmetic { .. })
                })
        );
    }

    #[test]
    fn fault_recovery_keeps_a_free_arithmetic_recipe() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("builder must initialize: {error:?}"));
        let entry = builder.entry();
        let source = builder
            .add_source(GuestSource::new(0x1100))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let fault_source = builder
            .add_source(GuestSource::new(0x1104))
            .unwrap_or_else(|error| panic!("fault source must build: {error:?}"));
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry block must open: {error:?}"));
        let lhs = block
            .immediate(source, Type::I64, 7)
            .unwrap_or_else(|error| panic!("lhs must build: {error:?}"));
        let rhs = block
            .immediate(source, Type::I64, 3)
            .unwrap_or_else(|error| panic!("rhs must build: {error:?}"));
        let result = block
            .add_with_flags(source, lhs, rhs)
            .unwrap_or_else(|error| panic!("addition must build: {error:?}"));
        block
            .write_state(source, result, StateSlot::Gpr(0))
            .unwrap_or_else(|error| panic!("architectural result must build: {error:?}"));
        let address = block
            .immediate(source, Type::Address64, 0x2000)
            .unwrap_or_else(|error| panic!("address must build: {error:?}"));
        let access = MemoryAccess::temporal(
            AccessSize::Byte,
            Alignment::Unknown,
            MemoryOrder::Relaxed,
            FaultMode::Guest,
            RestartMode::Source,
        )
        .unwrap_or_else(|error| panic!("memory access must build: {error:?}"));
        let access = block
            .add_memory(access)
            .unwrap_or_else(|error| panic!("memory access must intern: {error:?}"));
        block
            .set_statepoint(
                fault_source,
                FlagRecovery::new(
                    RecoveryFlags::Arithmetic {
                        operation: crate::FlagArithmetic::Add,
                        result,
                        rhs,
                        bits: 64,
                        preserve: FlagMask::NONE,
                        native_carry_inverted: false,
                    },
                    false,
                ),
                [],
            )
            .unwrap_or_else(|error| panic!("statepoint must build: {error:?}"));
        block
            .load_mem(
                fault_source,
                address,
                address,
                Type::I8,
                MemoryOperand::new(access, MemoryOffset::Base),
            )
            .unwrap_or_else(|error| panic!("faulting load must build: {error:?}"));
        block.clear_statepoint();
        let live = block
            .add(source, result, rhs, Type::I64)
            .unwrap_or_else(|error| panic!("live result must build: {error:?}"));
        block
            .sub_nzcv(source, live, rhs, IntegerSize::I64)
            .unwrap_or_else(|error| panic!("flag replacement must build: {error:?}"));
        block
            .exit(Some(source), ExitReason::Direct, ExitTarget::Value(live))
            .unwrap_or_else(|error| panic!("exit must build: {error:?}"));

        let mut superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("input IR must verify: {error:?}"));
        eliminate(&mut superblock, &BufferPool::default(), true, false);

        assert!(
            superblock
                .source_recovery(fault_source)
                .is_some_and(|recovery| {
                    matches!(recovery.recipe(), RecoveryFlags::Arithmetic { .. })
                })
        );
        assert!(
            superblock
                .instructions()
                .any(|(_, instruction)| instruction.opcode() == Opcode::Add)
        );
        assert!(
            superblock
                .instructions()
                .all(|(_, instruction)| instruction.opcode() != Opcode::AddWithFlags)
        );
    }

    #[test]
    fn unsigned_compare_widening_requires_bounded_operands_and_dead_signed_flags() {
        for size in [IntegerSize::I8, IntegerSize::I16] {
            let limit = 1_u64 << size.bits();
            for (lhs, rhs, required, widened) in [
                (limit - 1, 1, FlagMask::ZF, true),
                (1, limit - 1, FlagMask::CF, true),
                (limit / 2, 1, FlagMask::CF.union(FlagMask::ZF), true),
                (limit, 1, FlagMask::ZF, false),
                (1, limit, FlagMask::CF, false),
                (limit / 2, 1, FlagMask::SF, false),
                (limit / 2, 1, FlagMask::OF, false),
                (limit / 2, 1, FlagMask::ARITHMETIC, false),
            ] {
                let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
                let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
                let mut block = builder.block(builder.entry()).unwrap();
                let lhs = block.immediate(source, Type::I32, lhs).unwrap();
                let rhs = block.immediate(source, Type::I32, rhs).unwrap();
                block.sub_nzcv(source, lhs, rhs, size).unwrap();
                block
                    .exit(Some(source), ExitReason::Return, ExitTarget::None)
                    .unwrap();
                let mut ir = builder.finish().unwrap();
                let inst = ir
                    .instructions()
                    .find(|(_, instruction)| instruction.opcode() == Opcode::SubNzcv)
                    .unwrap()
                    .0;
                widen_unsigned_compare(&mut ir, inst, required);
                assert_eq!(
                    IntegerSize::decode(ir.instructions[inst].aux()),
                    Some(if widened { IntegerSize::I32 } else { size })
                );
                verify(&ir).unwrap();
            }
        }
    }

    #[test]
    fn narrow_zero_compare_uses_a_masked_zero_test_for_zf() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("builder must initialize: {error:?}"));
        let entry = builder.entry();
        let source = builder
            .add_source(GuestSource::new(0x1200))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry block must open: {error:?}"));
        let value = block
            .immediate(source, Type::I32, 0x5a)
            .unwrap_or_else(|error| panic!("value must build: {error:?}"));
        let zero = block
            .immediate(source, Type::I32, 0)
            .unwrap_or_else(|error| panic!("zero must build: {error:?}"));
        block
            .sub_nzcv(source, value, zero, IntegerSize::I8)
            .unwrap_or_else(|error| panic!("compare must build: {error:?}"));
        block
            .exit(Some(source), ExitReason::Return, ExitTarget::None)
            .unwrap_or_else(|error| panic!("exit must build: {error:?}"));
        let mut superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("input IR must verify: {error:?}"));

        let mut has_parity = false;
        scan_block::<false>(
            &mut superblock,
            entry,
            FlagMask::ZF,
            &mut [],
            &mut has_parity,
            false,
        );

        let (inst, _) = superblock
            .instructions()
            .find(|(_, instruction)| instruction.opcode() == Opcode::TestZ)
            .unwrap_or_else(|| panic!("narrow compare-zero should become TestZ"));
        assert_eq!(superblock.operands(inst), Some([value, value].as_slice()));
    }

    #[test]
    fn sinks_auxiliary_flags_to_only_observing_taken_edge() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("builder must initialize: {error:?}"));
        let loop_block = builder.entry();
        let hot_block = builder
            .create_block()
            .unwrap_or_else(|error| panic!("hot block must build: {error:?}"));
        let exit_block = builder
            .create_block()
            .unwrap_or_else(|error| panic!("exit block must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));

        let value = {
            let mut block = builder
                .block(loop_block)
                .unwrap_or_else(|error| panic!("loop block must open: {error:?}"));
            let value = block
                .immediate(source, Type::I32, 0x12)
                .unwrap_or_else(|error| panic!("flag value must build: {error:?}"));
            block
                .store_af(source, value)
                .unwrap_or_else(|error| panic!("AF store must build: {error:?}"));
            block
                .store_pf(source, value)
                .unwrap_or_else(|error| panic!("PF store must build: {error:?}"));
            let leave = block
                .edge(exit_block)
                .unwrap_or_else(|error| panic!("exit edge must build: {error:?}"));
            let repeat = block
                .edge(hot_block)
                .unwrap_or_else(|error| panic!("hot edge must build: {error:?}"));
            block
                .branch(
                    Some(source),
                    BranchCondition::Nzcv(NzcvCondition::NotEqual),
                    leave,
                    repeat,
                )
                .unwrap_or_else(|error| panic!("branch must build: {error:?}"));
            value
        };
        {
            let mut block = builder
                .block(hot_block)
                .unwrap_or_else(|error| panic!("hot block must open: {error:?}"));
            let replacement = block
                .immediate(source, Type::I32, 0x34)
                .unwrap_or_else(|error| panic!("replacement value must build: {error:?}"));
            block
                .store_af(source, replacement)
                .unwrap_or_else(|error| panic!("replacement AF must build: {error:?}"));
            block
                .store_pf(source, replacement)
                .unwrap_or_else(|error| panic!("replacement PF must build: {error:?}"));
            let leave = block
                .edge(exit_block)
                .unwrap_or_else(|error| panic!("exit edge must build: {error:?}"));
            block
                .jump(Some(source), leave)
                .unwrap_or_else(|error| panic!("hot jump must build: {error:?}"));
        }
        builder
            .block(exit_block)
            .unwrap_or_else(|error| panic!("exit block must open: {error:?}"))
            .exit(Some(source), ExitReason::Return, ExitTarget::None)
            .unwrap_or_else(|error| panic!("exit must build: {error:?}"));

        let mut superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("input IR must verify: {error:?}"));
        eliminate(&mut superblock, &BufferPool::default(), false, true);

        assert_eq!(
            superblock
                .instructions()
                .filter(|(_, instruction)| matches!(
                    instruction.opcode(),
                    Opcode::StorePf | Opcode::StoreAf
                ))
                .count(),
            2
        );
        assert_eq!(
            superblock
                .branch_flags(loop_block, true)
                .collect::<Vec<_>>(),
            [
                (FlagMask::PF, FlagValue::Value(value)),
                (FlagMask::AF, FlagValue::Value(value)),
            ]
        );
        assert!(superblock.branch_flags(loop_block, false).next().is_none());
        verify(&superblock).unwrap_or_else(|error| panic!("optimized IR must verify: {error:?}"));
    }

    #[test]
    fn defers_exit_only_auxiliary_expressions_to_branch_edge() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("builder must initialize: {error:?}"));
        let loop_block = builder.entry();
        let exit_block = builder
            .create_block()
            .unwrap_or_else(|error| panic!("exit block must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));

        let (lhs, rhs) = {
            let mut block = builder
                .block(loop_block)
                .unwrap_or_else(|error| panic!("loop block must open: {error:?}"));
            let lhs = block
                .immediate(source, Type::I32, 0x12)
                .unwrap_or_else(|error| panic!("lhs must build: {error:?}"));
            let rhs = block
                .immediate(source, Type::I32, 0x34)
                .unwrap_or_else(|error| panic!("rhs must build: {error:?}"));
            let af = block
                .xor(source, lhs, rhs, Type::I32)
                .unwrap_or_else(|error| panic!("AF expression must build: {error:?}"));
            let pf = block
                .sub_with_flags(source, lhs, rhs)
                .unwrap_or_else(|error| panic!("PF expression must build: {error:?}"));
            block
                .store_af(source, af)
                .unwrap_or_else(|error| panic!("AF store must build: {error:?}"));
            block
                .store_pf(source, pf)
                .unwrap_or_else(|error| panic!("PF store must build: {error:?}"));
            let repeat = block
                .edge(loop_block)
                .unwrap_or_else(|error| panic!("repeat edge must build: {error:?}"));
            let leave = block
                .edge(exit_block)
                .unwrap_or_else(|error| panic!("exit edge must build: {error:?}"));
            block
                .branch(
                    Some(source),
                    BranchCondition::Nzcv(NzcvCondition::NotEqual),
                    repeat,
                    leave,
                )
                .unwrap_or_else(|error| panic!("branch must build: {error:?}"));
            (lhs, rhs)
        };
        builder
            .block(exit_block)
            .unwrap_or_else(|error| panic!("exit block must open: {error:?}"))
            .exit(Some(source), ExitReason::Return, ExitTarget::None)
            .unwrap_or_else(|error| panic!("exit must build: {error:?}"));

        let mut superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("input IR must verify: {error:?}"));
        eliminate(&mut superblock, &BufferPool::default(), false, true);

        assert!(superblock.instructions().all(|(_, instruction)| !matches!(
            instruction.opcode(),
            Opcode::Xor | Opcode::SubWithFlags | Opcode::StorePf | Opcode::StoreAf
        )));
        assert!(
            superblock
                .instructions()
                .any(|(_, instruction)| instruction.opcode() == Opcode::SubNzcv)
        );
        assert_eq!(
            superblock
                .branch_flags(loop_block, false)
                .collect::<Vec<_>>(),
            [
                (
                    FlagMask::PF,
                    FlagValue::Arithmetic {
                        operation: crate::FlagArithmetic::Sub,
                        lhs,
                        rhs,
                    },
                ),
                (FlagMask::AF, FlagValue::Xor { lhs, rhs },),
            ]
        );
    }

    #[test]
    fn narrow_test_nz_folds_single_use_and_immediate() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("builder must initialize: {error:?}"));
        let entry = builder.entry();
        let source = builder
            .add_source(GuestSource::new(0x1300))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry block must open: {error:?}"));
        let wide_input = block
            .read_state(source, Type::I64, StateSlot::Gpr(0))
            .unwrap_or_else(|error| panic!("input must build: {error:?}"));
        let input = block
            .register_view(wide_input, Type::I8)
            .unwrap_or_else(|error| panic!("view must build: {error:?}"));
        let mask = block
            .immediate(source, Type::I8, 3)
            .unwrap_or_else(|error| panic!("mask must build: {error:?}"));
        let masked = block
            .and(source, input, mask, Type::I8)
            .unwrap_or_else(|error| panic!("and must build: {error:?}"));
        block
            .test_nz(source, masked, masked, IntegerSize::I8)
            .unwrap_or_else(|error| panic!("test_nz must build: {error:?}"));
        block
            .exit(Some(source), ExitReason::Return, ExitTarget::None)
            .unwrap_or_else(|error| panic!("exit must build: {error:?}"));
        let mut superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("input IR must verify: {error:?}"));

        let mut has_parity = false;
        scan_block::<false>(
            &mut superblock,
            entry,
            FlagMask::ZF,
            &mut [],
            &mut has_parity,
            false,
        );

        assert!(
            superblock
                .instructions()
                .all(|(_, instruction)| instruction.opcode() != Opcode::And)
        );
        let (inst, _) = superblock
            .instructions()
            .find(|(_, instruction)| instruction.opcode() == Opcode::TestZ)
            .unwrap_or_else(|| panic!("narrow test_nz should become TestZ"));
        assert_eq!(superblock.operands(inst), Some([input, mask].as_slice()));
    }

    #[test]
    fn sbb_minus_one_rewrites_to_conditional_increment() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("builder must initialize: {error:?}"));
        let entry = builder.entry();
        let source = builder
            .add_source(GuestSource::new(0x1400))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry block must open: {error:?}"));
        let lhs = block
            .read_state(source, Type::I64, StateSlot::Gpr(0))
            .unwrap_or_else(|error| panic!("lhs must build: {error:?}"));
        let neg1 = block
            .immediate(source, Type::I64, u64::MAX)
            .unwrap_or_else(|error| panic!("neg1 must build: {error:?}"));
        block
            .carry_invert(source)
            .unwrap_or_else(|error| panic!("carry_invert must build: {error:?}"));
        let res = block
            .sbb_with_flags(source, lhs, neg1)
            .unwrap_or_else(|error| panic!("sbb_with_flags must build: {error:?}"));
        block
            .write_state(source, res, StateSlot::Gpr(0))
            .unwrap_or_else(|error| panic!("write_state must build: {error:?}"));
        block
            .exit(Some(source), ExitReason::Return, ExitTarget::None)
            .unwrap_or_else(|error| panic!("exit must build: {error:?}"));
        let mut superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("input IR must verify: {error:?}"));

        let mut has_parity = false;
        scan_block::<false>(
            &mut superblock,
            entry,
            FlagMask::NONE,
            &mut [],
            &mut has_parity,
            false,
        );

        assert!(
            superblock
                .instructions()
                .any(|(_, instruction)| instruction.opcode() == Opcode::ConditionalIncrement)
        );
        assert!(superblock.instructions().all(|(_, instruction)| !matches!(
            instruction.opcode(),
            Opcode::SbbWithFlags | Opcode::Sbb | Opcode::CarryInvert
        )));
    }

    #[test]
    fn rewrites_adc_zero_across_intervening_af_computation() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("builder must initialize: {error:?}"));
        let entry = builder.entry();
        let source = builder
            .add_source(GuestSource::new(0x1420))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry block must open: {error:?}"));
        let lhs = block
            .read_state(source, Type::I64, StateSlot::Gpr(0))
            .unwrap_or_else(|error| panic!("lhs must build: {error:?}"));
        let zero = block
            .immediate(source, Type::I64, 0)
            .unwrap_or_else(|error| panic!("zero must build: {error:?}"));
        block
            .carry_invert(source)
            .unwrap_or_else(|error| panic!("carry_invert must build: {error:?}"));
        let af_xor = block
            .xor(source, lhs, zero, Type::I64)
            .unwrap_or_else(|error| panic!("xor must build: {error:?}"));
        let af_byte = block
            .truncate(source, af_xor, Type::I8)
            .unwrap_or_else(|error| panic!("truncate must build: {error:?}"));
        let res = block
            .adc_with_flags(source, lhs, zero)
            .unwrap_or_else(|error| panic!("adc_with_flags must build: {error:?}"));
        let pf_byte = block
            .truncate(source, res, Type::I8)
            .unwrap_or_else(|error| panic!("truncate must build: {error:?}"));
        block
            .store_af(source, af_byte)
            .unwrap_or_else(|error| panic!("store_af must build: {error:?}"));
        block
            .store_pf(source, pf_byte)
            .unwrap_or_else(|error| panic!("store_pf must build: {error:?}"));
        block
            .write_state(source, res, StateSlot::Gpr(0))
            .unwrap_or_else(|error| panic!("write_state must build: {error:?}"));
        block
            .exit(Some(source), ExitReason::Return, ExitTarget::None)
            .unwrap_or_else(|error| panic!("exit must build: {error:?}"));
        let mut superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("input IR must verify: {error:?}"));

        let mut has_parity = false;
        scan_block::<false>(
            &mut superblock,
            entry,
            FlagMask::NONE,
            &mut [],
            &mut has_parity,
            false,
        );

        assert!(superblock.instructions().any(|(_, instruction)| {
            instruction.opcode() == Opcode::ConditionalIncrement
                && instruction.aux() == NzcvCondition::CarryClear.encode()
        }));
        assert!(superblock.instructions().all(|(_, instruction)| !matches!(
            instruction.opcode(),
            Opcode::AdcWithFlags | Opcode::Adc | Opcode::CarryInvert
        )));
    }

    #[test]
    fn constant_branch_ignores_unreachable_exit_flags() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("builder must initialize: {error:?}"));
        let entry = builder.entry();
        let next = builder
            .create_block()
            .unwrap_or_else(|error| panic!("next block must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1500))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        {
            let mut block = builder
                .block(entry)
                .unwrap_or_else(|error| panic!("entry block must open: {error:?}"));
            let a = block
                .read_state(source, Type::I64, StateSlot::Gpr(0))
                .unwrap_or_else(|error| panic!("a must build: {error:?}"));
            let zero = block
                .immediate(source, Type::I64, 0)
                .unwrap_or_else(|error| panic!("zero must build: {error:?}"));
            let sub = block
                .sub_with_flags(source, a, zero)
                .unwrap_or_else(|error| panic!("sub_with_flags must build: {error:?}"));
            block
                .store_pf(source, sub)
                .unwrap_or_else(|error| panic!("store_pf must build: {error:?}"));
            block
                .store_af(source, sub)
                .unwrap_or_else(|error| panic!("store_af must build: {error:?}"));
            let edge = block
                .edge(next)
                .unwrap_or_else(|error| panic!("edge must build: {error:?}"));
            block
                .branch_targets(
                    Some(source),
                    zero,
                    BranchTarget::Exit {
                        reason: ExitReason::Direct,
                        target: ExitTarget::Guest(0x2000),
                    },
                    BranchTarget::Block(edge),
                )
                .unwrap_or_else(|error| panic!("branch must build: {error:?}"));
        }
        {
            let mut block = builder
                .block(next)
                .unwrap_or_else(|error| panic!("next block must open: {error:?}"));
            let a = block
                .read_state(source, Type::I64, StateSlot::Gpr(0))
                .unwrap_or_else(|error| panic!("a must build: {error:?}"));
            let b = block
                .immediate(source, Type::I64, 1)
                .unwrap_or_else(|error| panic!("b must build: {error:?}"));
            let s = block
                .sub_with_flags(source, a, b)
                .unwrap_or_else(|error| panic!("sub must build: {error:?}"));
            block
                .store_pf(source, s)
                .unwrap_or_else(|error| panic!("pf must build: {error:?}"));
            block
                .store_af(source, s)
                .unwrap_or_else(|error| panic!("af must build: {error:?}"));
            block
                .write_state(source, s, StateSlot::Gpr(0))
                .unwrap_or_else(|error| panic!("write must build: {error:?}"));
            block
                .exit(Some(source), ExitReason::Return, ExitTarget::None)
                .unwrap_or_else(|error| panic!("exit must build: {error:?}"));
        }
        let mut superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("input IR must verify: {error:?}"));
        eliminate(&mut superblock, &BufferPool::default(), true, false);

        let entry_range = superblock
            .block_instruction_range(entry)
            .unwrap_or_else(|| panic!("entry range must exist"));
        for idx in entry_range {
            let inst = InstId::from_index(idx).unwrap_or_else(|| panic!("valid inst"));
            let op = superblock.instructions[inst].opcode();
            assert!(!matches!(
                op,
                Opcode::SubWithFlags | Opcode::StorePf | Opcode::StoreAf
            ));
        }
    }

    #[test]
    fn unsigned_divide_wide_sets_discard_nzcv_and_high_zero_aux() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("builder must initialize: {error:?}"));
        let entry = builder.entry();
        let source = builder
            .add_source(GuestSource::new(0x1600))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry block must open: {error:?}"));
        let lo = block
            .read_state(source, Type::I64, StateSlot::Gpr(0))
            .unwrap_or_else(|error| panic!("lo must build: {error:?}"));
        let hi = block
            .immediate(source, Type::I64, 0)
            .unwrap_or_else(|error| panic!("hi must build: {error:?}"));
        let div = block
            .read_state(source, Type::I64, StateSlot::Gpr(1))
            .unwrap_or_else(|error| panic!("div must build: {error:?}"));
        let results = block
            .unsigned_divide_wide(source, lo, hi, div)
            .unwrap_or_else(|error| panic!("div must build: {error:?}"));
        let (q, r) = (results[0], results[1]);
        block
            .write_state(source, q, StateSlot::Gpr(0))
            .unwrap_or_else(|error| panic!("write q must build: {error:?}"));
        block
            .write_state(source, r, StateSlot::Gpr(2))
            .unwrap_or_else(|error| panic!("write r must build: {error:?}"));
        block
            .exit(Some(source), ExitReason::Return, ExitTarget::None)
            .unwrap_or_else(|error| panic!("exit must build: {error:?}"));
        let mut superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("input IR must verify: {error:?}"));

        let mut has_parity = false;
        scan_block::<false>(
            &mut superblock,
            entry,
            FlagMask::NONE,
            &mut [],
            &mut has_parity,
            false,
        );

        let (_, inst) = superblock
            .instructions()
            .find(|(_, instruction)| instruction.opcode() == Opcode::UnsignedDivideWide)
            .unwrap_or_else(|| panic!("divide must remain"));
        assert_eq!(inst.aux(), 3);
    }

    #[test]
    fn narrow_and_fold_rejects_narrower_view_before_zero_extend() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("builder must initialize: {error:?}"));
        let entry = builder.entry();
        let source = builder
            .add_source(GuestSource::new(0x1700))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry block must open: {error:?}"));
        let wide = block
            .read_state(source, Type::I64, StateSlot::Gpr(0))
            .unwrap_or_else(|error| panic!("wide must build: {error:?}"));
        let i16_in = block
            .register_view(wide, Type::I16)
            .unwrap_or_else(|error| panic!("i16 view must build: {error:?}"));
        let mask = block
            .immediate(source, Type::I16, 0x100)
            .unwrap_or_else(|error| panic!("mask must build: {error:?}"));
        let masked = block
            .and(source, i16_in, mask, Type::I16)
            .unwrap_or_else(|error| panic!("and must build: {error:?}"));
        let i8_view = block
            .register_view(masked, Type::I8)
            .unwrap_or_else(|error| panic!("i8 view must build: {error:?}"));
        let zext = block
            .zero_extend(source, i8_view, Type::I32)
            .unwrap_or_else(|error| panic!("zext must build: {error:?}"));
        let zero = block
            .immediate(source, Type::I32, 0)
            .unwrap_or_else(|error| panic!("zero must build: {error:?}"));
        block
            .sub_nzcv(source, zext, zero, IntegerSize::I16)
            .unwrap_or_else(|error| panic!("sub_nzcv must build: {error:?}"));
        block
            .exit(Some(source), ExitReason::Return, ExitTarget::None)
            .unwrap_or_else(|error| panic!("exit must build: {error:?}"));
        let mut superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("input IR must verify: {error:?}"));

        let mut has_parity = false;
        scan_block::<false>(
            &mut superblock,
            entry,
            FlagMask::ZF,
            &mut [],
            &mut has_parity,
            false,
        );

        let (inst, _) = superblock
            .instructions()
            .find(|(_, instruction)| instruction.opcode() == Opcode::TestZ)
            .unwrap_or_else(|| panic!("compare-zero should become TestZ"));
        assert_eq!(superblock.operands(inst), Some([zext, zext].as_slice()));
    }

    #[test]
    fn predicated_write_rflags_does_not_discard_preceding_divide_nzcv() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("builder must initialize: {error:?}"));
        let entry = builder.entry();
        let source = builder
            .add_source(GuestSource::new(0x1800))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry block must open: {error:?}"));
        let lo = block
            .read_state(source, Type::I64, StateSlot::Gpr(0))
            .unwrap_or_else(|error| panic!("lo must build: {error:?}"));
        let hi = block
            .immediate(source, Type::I64, 0)
            .unwrap_or_else(|error| panic!("hi must build: {error:?}"));
        let div = block
            .read_state(source, Type::I64, StateSlot::Gpr(1))
            .unwrap_or_else(|error| panic!("div must build: {error:?}"));
        let results = block
            .unsigned_divide_wide(source, lo, hi, div)
            .unwrap_or_else(|error| panic!("div must build: {error:?}"));
        let pred = block
            .register_view(div, Type::I32)
            .unwrap_or_else(|error| panic!("pred must build: {error:?}"));
        let val = block
            .register_view(lo, Type::I32)
            .unwrap_or_else(|error| panic!("val must build: {error:?}"));
        block
            .write_rflags(source, val, pred, FlagMask::ARITHMETIC)
            .unwrap_or_else(|error| panic!("write_rflags must build: {error:?}"));
        block
            .write_state(source, results[0], StateSlot::Gpr(0))
            .unwrap_or_else(|error| panic!("write q must build: {error:?}"));
        block
            .write_state(source, results[1], StateSlot::Gpr(2))
            .unwrap_or_else(|error| panic!("write r must build: {error:?}"));
        block
            .exit(Some(source), ExitReason::Return, ExitTarget::None)
            .unwrap_or_else(|error| panic!("exit must build: {error:?}"));
        let mut superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("input IR must verify: {error:?}"));

        let mut has_parity = false;
        scan_block::<false>(
            &mut superblock,
            entry,
            FlagMask::ARITHMETIC,
            &mut [],
            &mut has_parity,
            false,
        );

        let (_, inst) = superblock
            .instructions()
            .find(|(_, instruction)| instruction.opcode() == Opcode::UnsignedDivideWide)
            .unwrap_or_else(|| panic!("divide must remain"));
        assert_eq!(inst.aux(), 2);
    }

    #[test]
    fn widen_unsigned_compare_checks_shift_bounds_and_masks() {
        for (shift_count, widened) in [(24, true), (23, false), (32, false)] {
            let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
            let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
            let mut block = builder.block(builder.entry()).unwrap();
            let gpr = block
                .read_state(source, Type::I64, StateSlot::Gpr(0))
                .unwrap();
            let low32 = block.truncate(source, gpr, Type::I32).unwrap();
            let cnt = block.immediate(source, Type::I32, shift_count).unwrap();
            let shifted = block.shift_right(source, low32, cnt, Type::I32).unwrap();
            let rhs = block.immediate(source, Type::I32, 2).unwrap();
            block
                .sub_nzcv(source, shifted, rhs, IntegerSize::I8)
                .unwrap();
            block
                .exit(Some(source), ExitReason::Return, ExitTarget::None)
                .unwrap();
            let mut ir = builder.finish().unwrap();
            let inst = ir
                .instructions()
                .find(|(_, instruction)| instruction.opcode() == Opcode::SubNzcv)
                .unwrap()
                .0;
            widen_unsigned_compare(&mut ir, inst, FlagMask::ZF);
            assert_eq!(
                IntegerSize::decode(ir.instructions[inst].aux()),
                Some(if widened {
                    IntegerSize::I32
                } else {
                    IntegerSize::I8
                }),
                "shift_count={shift_count}"
            );
            verify(&ir).unwrap();
        }
    }

    #[test]
    fn fold_branches_folds_self_test_and_skips_immediate() {
        for (is_imm, cond, expect_value) in [
            (false, NzcvCondition::NotEqual, true),
            (false, NzcvCondition::Equal, true),
            (true, NzcvCondition::NotEqual, false),
        ] {
            let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
            let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
            let entry = builder.entry();
            let b_taken = builder.create_block().unwrap();
            let b_skipped = builder.create_block().unwrap();
            {
                let mut block = builder.block(entry).unwrap();
                let val = if is_imm {
                    block.immediate(source, Type::I32, 7).unwrap()
                } else {
                    let gpr = block
                        .read_state(source, Type::I64, StateSlot::Gpr(0))
                        .unwrap();
                    block.truncate(source, gpr, Type::I32).unwrap()
                };
                block.test_nz(source, val, val, IntegerSize::I32).unwrap();
                let e_t = block.edge(b_taken).unwrap();
                let e_s = block.edge(b_skipped).unwrap();
                block
                    .branch(
                        Some(source),
                        crate::BranchCondition::Nzcv(cond),
                        e_t,
                        e_s,
                    )
                    .unwrap();
            }
            for target_block in [b_taken, b_skipped] {
                let mut block = builder.block(target_block).unwrap();
                block
                    .invalidate_flags(source, FlagMask::ARITHMETIC)
                    .unwrap();
                block
                    .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(0x2000))
                    .unwrap();
            }
            let mut ir = builder.finish().unwrap();
            crate::optimize(&mut ir, false);
            verify(&ir).unwrap();
            let term = ir.block(entry).unwrap().terminator().unwrap();
            let TerminatorKind::Branch { condition, .. } = term.kind() else {
                panic!("expected branch");
            };
            assert_eq!(
                matches!(condition, crate::BranchCondition::Value(_)),
                expect_value,
                "is_imm={is_imm}, cond={cond:?}"
            );
        }
    }

    #[test]
    fn folds_abs_diff_and_rejects_intervening_nzcv_clobber() {
        for clobber in [false, true] {
            let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
            let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
            let mut block = builder.block(builder.entry()).unwrap();
            let a64 = block
                .read_state(source, Type::I64, StateSlot::Gpr(0))
                .unwrap();
            let b64 = block
                .read_state(source, Type::I64, StateSlot::Gpr(1))
                .unwrap();
            let a = block.truncate(source, a64, Type::I32).unwrap();
            let b = block.truncate(source, b64, Type::I32).unwrap();
            let diff = block.sub_with_flags(source, a, b).unwrap();
            let diff_view = block.register_view(diff, Type::I32).unwrap();
            let shift_amt = block.immediate(source, Type::I8, 31).unwrap();
            let mask = block
                .shift_right_signed(source, diff_view, shift_amt, Type::I32)
                .unwrap();
            let mask_view = block.register_view(mask, Type::I32).unwrap();
            if clobber {
                let cmp = block
                    .icmp(
                        source,
                        a,
                        b,
                        crate::NzcvControl::new(NzcvCondition::Equal),
                    )
                    .unwrap();
                let cmp64 = block.zero_extend(source, cmp, Type::I64).unwrap();
                block.write_state(source, cmp64, StateSlot::Gpr(3)).unwrap();
            }
            let xored = block.xor(source, diff_view, mask_view, Type::I32).unwrap();
            let xored_view = block.register_view(xored, Type::I32).unwrap();
            let abs = block.sub_with_flags(source, xored_view, mask_view).unwrap();
            let abs64 = block.zero_extend(source, abs, Type::I64).unwrap();
            block.write_state(source, abs64, StateSlot::Gpr(2)).unwrap();
            block
                .invalidate_flags(source, FlagMask::ARITHMETIC)
                .unwrap();
            block
                .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(0x2000))
                .unwrap();
            let mut ir = builder.finish().unwrap();
            let (diff_inst, _) = ir.defining_instruction(diff).unwrap();
            let (abs_inst, _) = ir.defining_instruction(abs).unwrap();
            crate::optimize(&mut ir, false);
            if clobber {
                assert_eq!(ir.instruction(diff_inst).unwrap().opcode(), Opcode::Sub);
                assert_eq!(ir.instruction(abs_inst).unwrap().opcode(), Opcode::Abs);
                assert_eq!(ir.instruction(abs_inst).unwrap().aux(), 1);
            } else {
                assert_eq!(
                    ir.instruction(diff_inst).unwrap().opcode(),
                    Opcode::SubWithFlags
                );
                assert_eq!(ir.instruction(abs_inst).unwrap().opcode(), Opcode::AbsNzcv);
            }
        }
    }

    #[test]
    fn rewrites_dead_flag_self_sub_to_immediate_zero() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let a64 = block
            .read_state(source, Type::I64, StateSlot::Gpr(0))
            .unwrap();
        let a = block.truncate(source, a64, Type::I32).unwrap();
        let zero = block.sub_with_flags(source, a, a).unwrap();
        let zero64 = block.zero_extend(source, zero, Type::I64).unwrap();
        block.write_state(source, zero64, StateSlot::Gpr(0)).unwrap();
        block
            .invalidate_flags(source, FlagMask::ARITHMETIC)
            .unwrap();
        block
            .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(0x2000))
            .unwrap();
        let mut ir = builder.finish().unwrap();
        let (zero_inst, _) = ir.defining_instruction(zero).unwrap();
        crate::optimize(&mut ir, false);
        assert_eq!(
            ir.instruction(zero_inst).unwrap().opcode(),
            Opcode::Immediate
        );
        assert_eq!(ir.immediate_value(zero), Some(0));
    }
}

const FLAG_INFO: [FlagInfo; Opcode::COUNT] = {
    let mut table = [FlagInfo::EMPTY; Opcode::COUNT];
    let mut index = 0;
    while index < Opcode::COUNT {
        let opcode = Opcode::ALL[index];
        table[opcode as usize] = classify_const(opcode).with_opcode_props(opcode);
        index += 1;
    }
    table
};

const fn classify_const(opcode: Opcode) -> FlagInfo {
    match opcode {
        Opcode::AddWithFlags => FlagInfo::replace(NZCV, Opcode::Add),
        Opcode::SubWithFlags => FlagInfo::replace(NZCV, Opcode::Sub),
        Opcode::AndWithFlags => FlagInfo::replace(NZCV, Opcode::And),
        Opcode::AdcWithFlags => FlagInfo {
            read: FlagMask::CF,
            write: NZCV,
            replacement: Some(Opcode::Adc),
            flags: 0,
        },
        Opcode::SbbWithFlags => FlagInfo {
            read: FlagMask::CF,
            write: NZCV,
            replacement: Some(Opcode::Sbb),
            flags: 0,
        },
        Opcode::AddNzcv
        | Opcode::SubNzcv
        | Opcode::TestNz
        | Opcode::TestZ
        | Opcode::FpCompare
        | Opcode::StoreNzcv => FlagInfo::write(NZCV),
        Opcode::AdcNzcv | Opcode::SbbNzcv => FlagInfo {
            read: FlagMask::CF,
            write: NZCV,
            replacement: None,
            flags: FLAG_REMOVABLE,
        },
        Opcode::NarrowAdcNzcv | Opcode::NarrowSbbNzcv => FlagInfo {
            read: FlagMask::CF,
            write: NZCV,
            replacement: None,
            flags: FLAG_REMOVABLE,
        },
        Opcode::NarrowAdc | Opcode::NarrowSbb => FlagInfo {
            read: FlagMask::CF,
            write: FlagMask::ARITHMETIC,
            replacement: None,
            flags: 0,
        },
        Opcode::Adc | Opcode::Sbb => FlagInfo::read(FlagMask::CF),
        Opcode::ShiftFlags => FlagInfo {
            read: FlagMask::CF
                .union(FlagMask::ZF)
                .union(FlagMask::SF)
                .union(FlagMask::OF)
                .union(FlagMask::PF),
            write: FlagMask::CF
                .union(FlagMask::ZF)
                .union(FlagMask::SF)
                .union(FlagMask::OF)
                .union(FlagMask::PF),
            replacement: None,
            flags: FLAG_REMOVABLE,
        },
        Opcode::RotateFlags => FlagInfo {
            read: FlagMask::CF.union(FlagMask::OF),
            write: FlagMask::CF.union(FlagMask::OF),
            replacement: None,
            flags: FLAG_REMOVABLE,
        },
        Opcode::LoadNzcv => FlagInfo::read(NZCV),
        Opcode::LoadPf => FlagInfo::read(FlagMask::PF),
        Opcode::LoadAf => FlagInfo::read(FlagMask::AF),
        Opcode::StorePf => FlagInfo::write(FlagMask::PF),
        Opcode::StoreAf => FlagInfo::write(FlagMask::AF),
        Opcode::CarryInvert => FlagInfo {
            read: FlagMask::CF,
            write: FlagMask::CF,
            replacement: None,
            flags: FLAG_REMOVABLE,
        },
        Opcode::SetSmallNzv => {
            FlagInfo::write(FlagMask::SF.union(FlagMask::ZF).union(FlagMask::OF))
        }
        Opcode::AxFlag => FlagInfo {
            read: FlagMask::CF.union(FlagMask::ZF).union(FlagMask::OF),
            write: NZCV,
            replacement: None,
            flags: FLAG_REMOVABLE,
        },
        Opcode::NzcvSelect
        | Opcode::SelectNzcv
        | Opcode::ConditionalIncrement
        | Opcode::RmifNzcv
        | Opcode::InvalidateFlags
        | Opcode::WriteRflags => FlagInfo::special(),
        Opcode::AbsNzcv => FlagInfo::read(FlagMask::SF),
        Opcode::Abs
        | Opcode::Parity
        | Opcode::Icmp
        | Opcode::SelectCmp
        | Opcode::SelectTest
        | Opcode::UnsignedDivideWide => FlagInfo::EMPTY,
        op if op.is_ext80_discardable_nzcv() => FlagInfo::EMPTY,
        _ => FlagInfo::INERT,
    }
}

fn fold_abs(superblock: &mut SuperBlock, live_in: &[FlagMask], precise_fault_flags: bool) {
    let block_count = superblock.blocks().count();
    for block_index in 0..block_count {
        let Some(block) = BlockId::from_index(block_index) else {
            continue;
        };
        let Some(range) = superblock.block_instruction_range(block) else {
            continue;
        };
        if range.end > superblock.instructions.len() {
            continue;
        }
        let mut required = live_out(superblock, block, live_in);
        for index in range.clone().rev() {
            let instruction = superblock.instructions.as_slice()[index];
            let opcode = instruction.opcode();
            if opcode == Opcode::Nop {
                continue;
            }
            let info = FLAG_INFO[opcode as usize];
            if precise_fault_flags
                && info.may_fault()
                && let Some(flags) = superblock.instruction_recovery_flags(instruction)
            {
                required = required.union(flags.native_mask());
            }
            if matches!(opcode, Opcode::Sub | Opcode::Xor)
                && required.intersect(NZCV).is_empty()
            {
                try_fold_abs_at(superblock, &range, index);
            }
            let current = superblock.instructions.as_slice()[index];
            let current_op = current.opcode();
            if current_op == Opcode::Nop {
                continue;
            }
            let effects = classify(current_op, current.aux());
            let definite_write = if current_op == Opcode::WriteRflags {
                let Some(inst) = InstId::from_index(index) else {
                    continue;
                };
                write_rflags_definite_write(superblock, inst, effects.write)
            } else {
                effects.write
            };
            required = required.without(definite_write).union(effects.read);
        }
    }
}

fn try_fold_abs_at(superblock: &mut SuperBlock, range: &core::ops::Range<usize>, index: usize) {
    let Some(inst) = InstId::from_index(index) else {
        return;
    };
    let Some(instruction) = superblock.instruction(inst).copied() else {
        return;
    };
    let Some(result) = superblock.result_id(inst, 0) else {
        return;
    };
    let Some(ty) = superblock.value(result).map(|value| value.ty()) else {
        return;
    };
    let bits = match ty {
        Type::I32 => 32_u64,
        Type::I64 => 64_u64,
        _ => return,
    };
    let Some([op0, op1]) = superblock.operands(inst) else {
        return;
    };
    let (op0, op1) = (*op0, *op1);
    let matched = match instruction.opcode() {
        Opcode::Sub => match_abs_pair(superblock, range, index, op0, op1, Opcode::Xor, ty, bits),
        Opcode::Xor => match_abs_pair(superblock, range, index, op0, op1, Opcode::Add, ty, bits)
            .or_else(|| match_abs_pair(superblock, range, index, op1, op0, Opcode::Add, ty, bits)),
        _ => None,
    };
    let Some((x, tmp_inst, mask_val, mask_inst)) = matched else {
        return;
    };
    let Some(x_resolved) = superblock.resolve_alias(x) else {
        return;
    };
    let mut fused_producer = None;
    if let Some((def_inst, 0)) = superblock.defining_instruction(x_resolved)
        && range.contains(&def_inst.index())
        && def_inst.index() < index
        && let Some(def_op) = superblock.instruction(def_inst).map(|i| i.opcode())
        && matches!(def_op, Opcode::Add | Opcode::Sub)
        && superblock.value(x_resolved).map(|v| v.ty()) == Some(ty)
    {
        let safe = ((def_inst.index() + 1)..index).all(|mid_index| {
            if mid_index == tmp_inst.index() {
                return true;
            }
            let mid = superblock.instructions.as_slice()[mid_index];
            let mid_op = mid.opcode();
            if mid_op == Opcode::Nop {
                return true;
            }
            let mid_info = classify(mid_op, mid.aux());
            mid_info.read.intersect(NZCV).is_empty()
                && mid_info.write.intersect(NZCV).is_empty()
                && !mid_info.may_fault()
                && !mid_op.is_ext80_discardable_nzcv()
                && !mid_op
                    .properties()
                    .contains(crate::OpProperties::IMPLICIT_NZCV_CLOBBER)
        });
        if safe {
            fused_producer = Some((
                def_inst,
                if def_op == Opcode::Sub {
                    Opcode::SubWithFlags
                } else {
                    Opcode::AddWithFlags
                },
            ));
        }
    }
    if let Some((def_inst, flagged_op)) = fused_producer {
        if !superblock.replace_operand(inst, 0, x) {
            return;
        }
        superblock.release_value(op1);
        superblock.instructions[def_inst].replace_opcode(flagged_op, 0);
        superblock.instructions[inst].rewrite(Opcode::AbsNzcv, 1, 0);
        superblock.remove_instruction(tmp_inst);
        if superblock.use_count(mask_val) == Some(0) {
            superblock.remove_instruction(mask_inst);
        }
    } else if superblock.use_count(mask_val) == Some(2) {
        if !superblock.replace_operand(inst, 0, x) {
            return;
        }
        superblock.release_value(op1);
        superblock.instructions[inst].rewrite(Opcode::Abs, 1, 1);
        superblock.remove_instruction(tmp_inst);
        if superblock.use_count(mask_val) == Some(0) {
            superblock.remove_instruction(mask_inst);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn match_abs_pair(
    superblock: &SuperBlock,
    range: &core::ops::Range<usize>,
    index: usize,
    tmp_val: ValueId,
    mask_val: ValueId,
    tmp_opcode: Opcode,
    ty: Type,
    bits: u64,
) -> Option<(ValueId, InstId, ValueId, InstId)> {
    let tmp_raw = superblock.resolve_alias(tmp_val)?;
    let mask_raw = superblock.resolve_alias(mask_val)?;
    if superblock.use_count(tmp_raw) != Some(1) {
        return None;
    }
    let (tmp_inst, 0) = superblock.defining_instruction(tmp_raw)? else {
        return None;
    };
    if !range.contains(&tmp_inst.index()) || tmp_inst.index() >= index {
        return None;
    }
    if superblock.instruction(tmp_inst)?.opcode() != tmp_opcode {
        return None;
    }
    let [t0, t1] = superblock.operands(tmp_inst)? else {
        return None;
    };
    let x = if superblock.resolve_alias(*t0) == Some(mask_raw) {
        *t1
    } else if superblock.resolve_alias(*t1) == Some(mask_raw) {
        *t0
    } else {
        return None;
    };
    if superblock.value(x)?.ty() != ty {
        return None;
    }
    let (mask_inst, 0) = superblock.defining_instruction(mask_raw)? else {
        return None;
    };
    if !range.contains(&mask_inst.index()) || mask_inst.index() >= tmp_inst.index() {
        return None;
    }
    if superblock.instruction(mask_inst)?.opcode() != Opcode::ShiftRightSigned {
        return None;
    }
    let [mx, mc] = superblock.operands(mask_inst)? else {
        return None;
    };
    if superblock.resolve_alias(*mx) != superblock.resolve_alias(x) {
        return None;
    }
    if superblock.value(*mx)?.ty() != ty {
        return None;
    }
    if superblock.immediate_value(*mc) != Some(bits - 1) {
        return None;
    }
    Some((x, tmp_inst, mask_raw, mask_inst))
}

#[inline]
fn classify(opcode: Opcode, aux: u64) -> FlagInfo {
    classify_info(FLAG_INFO[opcode as usize], opcode, aux)
}

#[inline]
fn classify_info(info: FlagInfo, opcode: Opcode, aux: u64) -> FlagInfo {
    if !info.is_special() {
        return info;
    }

    match opcode {
        Opcode::NzcvSelect | Opcode::SelectNzcv | Opcode::ConditionalIncrement => {
            NzcvCondition::decode(aux)
                .map(|condition| FlagInfo::read(condition.flag_mask()))
                .unwrap_or_default()
        }
        Opcode::RmifNzcv => RmifControl::decode(aux)
            .map(|control| FlagInfo::write(rmif_mask(control.mask())))
            .unwrap_or_default(),
        Opcode::InvalidateFlags | Opcode::WriteRflags => FlagMask::decode(aux)
            .map(FlagInfo::write)
            .unwrap_or_default(),
        _ => FlagInfo::EMPTY,
    }
}

const fn rmif_mask(mask: u8) -> FlagMask {
    let mut flags = FlagMask::NONE;
    if mask & 0b0001 != 0 {
        flags = flags.union(FlagMask::OF);
    }
    if mask & 0b0010 != 0 {
        flags = flags.union(FlagMask::CF);
    }
    if mask & 0b0100 != 0 {
        flags = flags.union(FlagMask::ZF);
    }
    if mask & 0b1000 != 0 {
        flags = flags.union(FlagMask::SF);
    }
    flags
}
