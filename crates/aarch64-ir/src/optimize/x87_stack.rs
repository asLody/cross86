use crate::op::AuxValue;
use crate::{
    ArenaId, BlockId, InstId, OpProperties, Opcode, SuperBlock, Value, ValueId, X87BinaryOp,
    X87PopCount, X87StackIndex,
};

#[derive(Copy, Clone)]
struct StackValue {
    value: ValueId,
    valid: ValueId,
    known_valid: bool,
    dirty: Option<InstId>,
}

/// Forwards logical x87 stack values within each basic block.
///
/// The x87 stack remains materialized at every externally observable boundary.
/// Between boundaries, arithmetic results stay in SSA values and only the last
/// producer for each logical stack slot commits to the runtime state.
#[cold]
#[inline(never)]
pub(super) fn forward(superblock: &mut SuperBlock) {
    let block_count = superblock.blocks().count();
    for index in 0..block_count {
        let block = BlockId::from_index(index)
            .unwrap_or_else(|| unreachable!("block indices are representable"));
        forward_block(superblock, block);
    }
    debug_assert!(crate::verify(superblock).map_or_else(
        |error| panic!("x87-forwarded IR must verify: {error:?}"),
        |()| true,
    ));
}

fn forward_block(superblock: &mut SuperBlock, block: BlockId) {
    let Some(range) = superblock.block_instruction_range(block) else {
        return;
    };
    let mut stack = [None; 8];

    for index in range {
        let Some(inst) = InstId::from_index(index) else {
            unreachable!("instruction indices are representable");
        };
        let Some(instruction) = superblock.instruction(inst).copied() else {
            continue;
        };
        match instruction.opcode() {
            Opcode::X87ReadStack => {
                let Some(slot) = X87StackIndex::decode(instruction.aux()) else {
                    invalidate(&mut stack, superblock);
                    continue;
                };
                let Some([value, valid]) = result_pair(superblock, inst) else {
                    invalidate(&mut stack, superblock);
                    continue;
                };
                if let Some(cached) = stack[slot.get() as usize] {
                    replace_after(superblock, block, inst, value, cached.value);
                    replace_after(superblock, block, inst, valid, cached.valid);
                    if superblock.use_count(value) == Some(0)
                        && superblock.use_count(valid) == Some(0)
                    {
                        alias_unused(superblock, value, cached.value);
                        alias_unused(superblock, valid, cached.valid);
                        superblock.instructions[inst].discard_results(Opcode::Nop, 0);
                    }
                } else {
                    stack[slot.get() as usize] = Some(StackValue {
                        value,
                        valid,
                        known_valid: false,
                        dirty: None,
                    });
                }
            }
            Opcode::X87BinaryValue => {
                let Some(mut operation) = X87BinaryOp::decode(instruction.aux()) else {
                    invalidate(&mut stack, superblock);
                    continue;
                };
                let Some([target, target_valid, source, source_valid]) = superblock
                    .operands(inst)
                    .and_then(|operands| <[ValueId; 4]>::try_from(operands).ok())
                else {
                    invalidate(&mut stack, superblock);
                    continue;
                };

                if operation.pop_count() != X87PopCount::None {
                    flush(&mut stack, superblock);
                    operation = operation.with_deferred_write(false);
                    superblock.instructions[inst]
                        .replace_opcode(Opcode::X87BinaryValue, operation.encode());
                    stack.fill(None);
                    continue;
                }

                let target_slot = operation.target().get() as usize;
                let target_known = stack[target_slot].is_some_and(|entry| {
                    entry.value == target && entry.valid == target_valid && entry.known_valid
                });
                let source_known = operation.source_is_valid()
                    || stack.iter().flatten().any(|entry| {
                        entry.value == source && entry.valid == source_valid && entry.known_valid
                    });
                operation = operation
                    .with_known_validity(target_known, source_known)
                    .with_deferred_write(true);
                superblock.instructions[inst]
                    .replace_opcode(Opcode::X87BinaryValue, operation.encode());

                let Some(result) = superblock.result_id(inst, 0) else {
                    invalidate(&mut stack, superblock);
                    continue;
                };
                stack[target_slot] = Some(StackValue {
                    value: result,
                    valid: target_valid,
                    known_valid: true,
                    dirty: Some(inst),
                });
            }
            Opcode::Nop => {}
            opcode if is_x87_or_mmx(opcode) => invalidate(&mut stack, superblock),
            _ if instruction
                .properties()
                .intersects(OpProperties::MAY_FAULT.union(OpProperties::BARRIER)) =>
            {
                flush(&mut stack, superblock);
            }
            _ => {}
        }
    }
    flush(&mut stack, superblock);
}

fn alias_unused(superblock: &mut SuperBlock, value: ValueId, replacement: ValueId) {
    debug_assert_eq!(superblock.use_count(value), Some(0));
    let ty = superblock.values[value].ty();
    debug_assert_eq!(superblock.values[replacement].ty(), ty);
    superblock.values[value] = Value::alias(replacement, ty);
    superblock.hints |= crate::superblock::hints::ALIAS;
}

fn result_pair(superblock: &SuperBlock, inst: InstId) -> Option<[ValueId; 2]> {
    Some([
        superblock.result_id(inst, 0)?,
        superblock.result_id(inst, 1)?,
    ])
}

fn replace_after(
    superblock: &mut SuperBlock,
    block: BlockId,
    producer: InstId,
    previous: ValueId,
    replacement: ValueId,
) {
    if previous == replacement {
        return;
    }
    let Some(range) = superblock.block_instruction_range(block) else {
        return;
    };
    for index in range.skip_while(|&index| index <= producer.index()) {
        let Some(inst) = InstId::from_index(index) else {
            unreachable!("instruction indices are representable");
        };
        let count = superblock
            .instruction(inst)
            .map_or(0, |instruction| instruction.operand_count() as usize);
        for operand in 0..count {
            if superblock
                .operands(inst)
                .and_then(|values| values.get(operand))
                == Some(&previous)
            {
                let replaced = superblock.replace_operand(inst, operand, replacement);
                debug_assert!(replaced);
            }
        }
    }
}

fn flush(stack: &mut [Option<StackValue>; 8], superblock: &mut SuperBlock) {
    for entry in stack.iter_mut().flatten() {
        let Some(producer) = entry.dirty.take() else {
            continue;
        };
        let Some(instruction) = superblock.instruction(producer).copied() else {
            continue;
        };
        let Some(operation) = X87BinaryOp::decode(instruction.aux()) else {
            continue;
        };
        superblock.instructions[producer].replace_opcode(
            Opcode::X87BinaryValue,
            operation.with_deferred_write(false).encode(),
        );
    }
}

fn invalidate(stack: &mut [Option<StackValue>; 8], superblock: &mut SuperBlock) {
    flush(stack, superblock);
    stack.fill(None);
}

const fn is_x87_or_mmx(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::X87Push
            | Opcode::X87PushConstant
            | Opcode::X87CopyPush
            | Opcode::X87BinaryValue
            | Opcode::X87BinaryInteger
            | Opcode::X87CompareStack
            | Opcode::X87CompareValue
            | Opcode::X87CompareInteger
            | Opcode::X87SetCondition
            | Opcode::X87StoreStack
            | Opcode::X87LoadEnvironment
            | Opcode::X87StoreMemory
            | Opcode::X87LoadExtended
            | Opcode::X87LoadPackedBcd
            | Opcode::X87StoreExtended
            | Opcode::X87StorePackedBcd
            | Opcode::X87LoadInteger
            | Opcode::X87StoreInteger
            | Opcode::X87Stack
            | Opcode::X87ClearTags
            | Opcode::MmxRead
            | Opcode::MmxWrite
            | Opcode::X87ReadStatus
            | Opcode::X87ReadTagWord
            | Opcode::X87WriteControl
            | Opcode::X87CheckExceptions
            | Opcode::X87ClearExceptions
            | Opcode::X87Initialize
            | Opcode::X87ConditionalMove
            | Opcode::X87Unary
            | Opcode::X87Test
            | Opcode::X87Complex
            | Opcode::ScalarF64Compare
            | Opcode::X87WindowGuard
            | Opcode::X87ReadRelative
            | Opcode::X87WriteRelative
            | Opcode::X87CommitMeta
            | Opcode::X87ReadRelativeExt80
            | Opcode::X87WriteRelativeExt80
            | Opcode::Ext80Compare
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ExitReason, ExitTarget, GuestMode, GuestSource, SuperBlockBuilder, Type, X87BinaryKind,
    };

    #[test]
    fn forwards_arithmetic_stack_values_and_commits_only_the_last_result() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("builder must initialize: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let entry = builder.entry();
        let (first, initial_source, initial_source_valid) = {
            let mut block = builder
                .block(entry)
                .unwrap_or_else(|error| panic!("entry block must open: {error:?}"));
            let [target, target_valid] = block
                .x87_read_stack(source, X87StackIndex::ST1)
                .unwrap_or_else(|error| panic!("target read must build: {error:?}"))
                .into_array();
            let [value, valid] = block
                .x87_read_stack(source, X87StackIndex::TOP)
                .unwrap_or_else(|error| panic!("source read must build: {error:?}"))
                .into_array();
            let initial_source = value;
            let initial_source_valid = valid;
            let first = block
                .x87_binary_value(
                    source,
                    target,
                    target_valid,
                    value,
                    valid,
                    X87BinaryOp::new(
                        X87BinaryKind::Add,
                        X87StackIndex::ST1,
                        false,
                        X87PopCount::None,
                    ),
                )
                .unwrap_or_else(|error| panic!("first binary must build: {error:?}"));
            let [target, target_valid] = block
                .x87_read_stack(source, X87StackIndex::ST1)
                .unwrap_or_else(|error| panic!("repeated target read must build: {error:?}"))
                .into_array();
            let [value, valid] = block
                .x87_read_stack(source, X87StackIndex::TOP)
                .unwrap_or_else(|error| panic!("repeated source read must build: {error:?}"))
                .into_array();
            block
                .x87_binary_value(
                    source,
                    target,
                    target_valid,
                    value,
                    valid,
                    X87BinaryOp::new(
                        X87BinaryKind::Subtract,
                        X87StackIndex::ST1,
                        false,
                        X87PopCount::None,
                    ),
                )
                .unwrap_or_else(|error| panic!("second binary must build: {error:?}"));
            block
                .exit(Some(source), ExitReason::Return, ExitTarget::None)
                .unwrap_or_else(|error| panic!("entry exit must build: {error:?}"));
            (first, initial_source, initial_source_valid)
        };
        let mut superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("input IR must verify: {error:?}"));

        forward(&mut superblock);

        let binaries = superblock
            .instructions()
            .filter(|(_, instruction)| instruction.opcode() == Opcode::X87BinaryValue)
            .map(|(inst, instruction)| (inst, X87BinaryOp::decode(instruction.aux()).unwrap()))
            .collect::<alloc::vec::Vec<_>>();
        assert_eq!(binaries.len(), 2);
        assert!(binaries[0].1.defers_write());
        assert!(!binaries[1].1.defers_write());
        assert!(binaries[1].1.target_is_valid());
        assert!(!binaries[1].1.source_is_valid());
        assert_eq!(
            superblock.operands(binaries[1].0),
            Some(
                &[
                    first,
                    superblock.operands(binaries[0].0).unwrap()[1],
                    initial_source,
                    initial_source_valid,
                ][..]
            )
        );
        assert_eq!(
            superblock
                .instructions()
                .filter(|(_, instruction)| instruction.opcode() == Opcode::X87ReadStack)
                .count(),
            2
        );
        crate::verify(&superblock)
            .unwrap_or_else(|error| panic!("forwarded IR must verify: {error:?}"));
        assert_eq!(
            superblock.value(first).map(|value| value.ty()),
            Some(Type::F64)
        );
    }
}
