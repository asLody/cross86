use crate::{
    AccessSize, ArenaId, BlockId, CachePolicy, FaultMode, InstId, MemoryOffset, MemoryOperand,
    MemoryOrder, OpProperties, Opcode, SuperBlock, Type, ValueId,
};

#[derive(Copy, Clone)]
struct ForwardSlot {
    base: ValueId,
    offset: i32,
    size: i32,
    value: ValueId,
    ty: Type,
    order: MemoryOrder,
    from_store: bool,
}

const MAX_SLOTS: usize = 8;

pub(super) fn forward(superblock: &mut SuperBlock) {
    let allow_acqrel_store_to_load = !superblock_has_scalar_relaxed_store(superblock);
    let block_count = superblock.blocks().count();
    for block_index in 0..block_count {
        let Some(block) = BlockId::from_index(block_index) else {
            continue;
        };
        forward_block(superblock, block, allow_acqrel_store_to_load);
    }
}

fn superblock_has_scalar_relaxed_store(superblock: &SuperBlock) -> bool {
    let block_count = superblock.blocks().count();
    for block_index in 0..block_count {
        let Some(block) = BlockId::from_index(block_index) else {
            continue;
        };
        let Some(range) = superblock.block_instruction_range(block) else {
            continue;
        };
        for index in range {
            let Some(inst) = InstId::from_index(index) else {
                continue;
            };
            let Some(instruction) = superblock.instruction(inst) else {
                continue;
            };
            if instruction.opcode() != Opcode::StoreMem {
                continue;
            }
            let Some(operand) = MemoryOperand::decode(instruction.aux()) else {
                return true;
            };
            let Some(access) = superblock.memory_access(operand.access()) else {
                return true;
            };
            if access.order() == MemoryOrder::Relaxed && access.size() != AccessSize::Vec128 {
                return true;
            }
        }
    }
    false
}

fn invalidate_all_slots(slots: &mut [Option<ForwardSlot>; MAX_SLOTS]) {
    slots.fill(None);
}

fn can_forward(
    entry: ForwardSlot,
    load_order: MemoryOrder,
    allow_acqrel_store_to_load: bool,
) -> bool {
    match load_order {
        MemoryOrder::Relaxed => matches!(entry.order, MemoryOrder::Relaxed | MemoryOrder::AcqRel),
        MemoryOrder::AcqRel => {
            entry.order == MemoryOrder::AcqRel && (!entry.from_store || allow_acqrel_store_to_load)
        }
        MemoryOrder::Barriered => false,
    }
}

fn forward_block(superblock: &mut SuperBlock, block: BlockId, allow_acqrel_store_to_load: bool) {
    let Some(range) = superblock.block_instruction_range(block) else {
        return;
    };
    let mut slots: [Option<ForwardSlot>; MAX_SLOTS] = [None; MAX_SLOTS];
    let mut cursor = 0_usize;

    for index in range {
        let Some(inst) = InstId::from_index(index) else {
            continue;
        };
        let Some(instruction) = superblock.instruction(inst).copied() else {
            continue;
        };
        match instruction.opcode() {
            Opcode::Nop
            | Opcode::ReadState
            | Opcode::WriteState
            | Opcode::AlignmentCheck
            | Opcode::Prefetch => {}
            Opcode::LoadSignedMem
            | Opcode::LoadMemPair
            | Opcode::LoadVectorElement
            | Opcode::Pop => {
                invalidate_all_slots(&mut slots);
            }
            Opcode::StoreMem => {
                let Some(operand) = MemoryOperand::decode(instruction.aux()) else {
                    slots.fill(None);
                    continue;
                };
                let Some(access) = superblock.memory_access(operand.access()).copied() else {
                    slots.fill(None);
                    continue;
                };
                let Some(offset) = const_byte_offset(operand.offset(), access.size()) else {
                    slots.fill(None);
                    continue;
                };
                let Some([val, base, _]) = superblock
                    .operands(inst)
                    .and_then(|ops| <[ValueId; 3]>::try_from(ops).ok())
                else {
                    slots.fill(None);
                    continue;
                };
                let Some(resolved_base) = superblock.resolve_alias(base) else {
                    slots.fill(None);
                    continue;
                };
                let size = i32::from(access.size().bytes());
                for slot in &mut slots {
                    if let Some(entry) = *slot
                        && (entry.base != resolved_base
                            || ranges_overlap(entry.offset, entry.size, offset, size))
                    {
                        *slot = None;
                    }
                }
                if !matches!(access.order(), MemoryOrder::Relaxed | MemoryOrder::AcqRel)
                    || access.cache() != CachePolicy::Temporal
                    || access.fault() != FaultMode::Guest
                {
                    continue;
                }
                let Some(resolved_val) = superblock.resolve_alias(val) else {
                    continue;
                };
                let Some(ty) = superblock.value(resolved_val).map(|v| v.ty()) else {
                    continue;
                };
                if !type_matches_access_size(ty, access.size()) {
                    continue;
                }
                insert_slot(
                    &mut slots,
                    &mut cursor,
                    ForwardSlot {
                        base: resolved_base,
                        offset,
                        size,
                        value: resolved_val,
                        ty,
                        order: access.order(),
                        from_store: true,
                    },
                );
            }
            Opcode::LoadMem => {
                let Some(operand) = MemoryOperand::decode(instruction.aux()) else {
                    invalidate_all_slots(&mut slots);
                    continue;
                };
                let Some(access) = superblock.memory_access(operand.access()).copied() else {
                    invalidate_all_slots(&mut slots);
                    continue;
                };
                if !matches!(access.order(), MemoryOrder::Relaxed | MemoryOrder::AcqRel)
                    || access.cache() != CachePolicy::Temporal
                    || access.fault() != FaultMode::Guest
                {
                    invalidate_all_slots(&mut slots);
                    continue;
                }
                let Some(offset) = const_byte_offset(operand.offset(), access.size()) else {
                    invalidate_all_slots(&mut slots);
                    continue;
                };
                let Some([base, _]) = superblock
                    .operands(inst)
                    .and_then(|ops| <[ValueId; 2]>::try_from(ops).ok())
                else {
                    invalidate_all_slots(&mut slots);
                    continue;
                };
                let Some(resolved_base) = superblock.resolve_alias(base) else {
                    invalidate_all_slots(&mut slots);
                    continue;
                };
                let Some(result) = superblock.result_id(inst, 0) else {
                    invalidate_all_slots(&mut slots);
                    continue;
                };
                let Some(ty) = superblock.value(result).map(|v| v.ty()) else {
                    invalidate_all_slots(&mut slots);
                    continue;
                };
                if !type_matches_access_size(ty, access.size()) {
                    invalidate_all_slots(&mut slots);
                    continue;
                }
                let size = i32::from(access.size().bytes());
                if let Some(hit) = slots.iter().flatten().find(|entry| {
                    entry.base == resolved_base
                        && entry.offset == offset
                        && entry.size == size
                        && entry.ty == ty
                        && can_forward(**entry, access.order(), allow_acqrel_store_to_load)
                }) {
                    let replacement = hit.value;
                    superblock.remove_instruction(inst);
                    for _ in 0..superblock.values[result].use_count() {
                        superblock.retain_value(replacement);
                    }
                    superblock.values[result].set_alias(replacement);
                    superblock.hints |= crate::superblock::hints::ALIAS;
                    superblock.instructions[inst].discard_results(Opcode::Nop, 0);
                } else {
                    invalidate_all_slots(&mut slots);
                    insert_slot(
                        &mut slots,
                        &mut cursor,
                        ForwardSlot {
                            base: resolved_base,
                            offset,
                            size,
                            value: result,
                            ty,
                            order: access.order(),
                            from_store: false,
                        },
                    );
                }
            }
            _ => {
                if !instruction.properties().contains(OpProperties::PURE) {
                    slots.fill(None);
                }
            }
        }
    }
}

fn insert_slot(slots: &mut [Option<ForwardSlot>; MAX_SLOTS], cursor: &mut usize, entry: ForwardSlot) {
    for slot in slots.iter_mut() {
        if slot.is_none() {
            *slot = Some(entry);
            return;
        }
    }
    slots[*cursor % MAX_SLOTS] = Some(entry);
    *cursor = cursor.wrapping_add(1);
}

const fn const_byte_offset(offset: MemoryOffset, size: AccessSize) -> Option<i32> {
    match offset {
        MemoryOffset::Base => Some(0),
        MemoryOffset::Scaled(n) => Some(n as i32 * size.bytes() as i32),
        MemoryOffset::Unscaled(n) => Some(n as i32),
        MemoryOffset::Register { .. } | MemoryOffset::RegisterSigned32 { .. } => None,
    }
}

const fn ranges_overlap(a_start: i32, a_size: i32, b_start: i32, b_size: i32) -> bool {
    let a_end = a_start.saturating_add(a_size);
    let b_end = b_start.saturating_add(b_size);
    a_start < b_end && b_start < a_end
}

const fn type_matches_access_size(ty: Type, size: AccessSize) -> bool {
    matches!(
        (ty, size),
        (Type::I8, AccessSize::Byte)
            | (Type::I16, AccessSize::Word)
            | (Type::I32 | Type::F32, AccessSize::Dword)
            | (Type::I64 | Type::F64, AccessSize::Qword)
            | (Type::V128, AccessSize::Vec128)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Alignment, BlockBuilder, ExitReason, ExitTarget, FenceKind, FlagRecovery, GuestMode,
        GuestSource, MemoryAccess, MemoryId, Open, RecoveryFlags, RestartMode, SourceId, StateSlot,
        SuperBlockBuilder,
    };

    fn build_and_forward(build: impl FnOnce(BlockBuilder<'_, Open>, SourceId)) -> SuperBlock {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let entry = builder.entry();
        {
            let mut block = builder
                .block(entry)
                .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
            block
                .set_statepoint(
                    source,
                    FlagRecovery::new(
                        RecoveryFlags::Native {
                            carry_inverted: true,
                        },
                        true,
                    ),
                    [],
                )
                .unwrap_or_else(|error| panic!("statepoint must set: {error:?}"));
            build(block, source);
        }
        let mut superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("superblock must finish: {error:?}"));
        forward(&mut superblock);
        assert!(crate::verify(&superblock).is_ok());
        superblock
    }

    fn count_loads(superblock: &SuperBlock) -> usize {
        superblock
            .instructions()
            .filter(|(_, inst)| inst.opcode() == Opcode::LoadMem)
            .count()
    }

    fn make_access(block: &mut BlockBuilder<'_, Open>, order: MemoryOrder) -> MemoryId {
        let access = MemoryAccess::temporal(
            AccessSize::Qword,
            Alignment::Unknown,
            order,
            FaultMode::Guest,
            RestartMode::Source,
        )
        .unwrap_or_else(|error| panic!("memory access must build: {error:?}"));
        block
            .add_memory(access)
            .unwrap_or_else(|error| panic!("memory access must register: {error:?}"))
    }

    #[test]
    fn forwards_immediate_acqrel_store_to_acqrel_load() {
        let superblock = build_and_forward(|mut b, src| {
            let base = b
                .read_state(src, Type::I64, StateSlot::Gpr(4))
                .unwrap_or_else(|e| panic!("{e:?}"));
            let value = b
                .immediate(src, Type::I64, 42)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let access = make_access(&mut b, MemoryOrder::AcqRel);
            let off0 = MemoryOperand::new(access, MemoryOffset::Base);
            b.store_mem(src, value, base, base, off0)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let reloaded = b
                .load_mem(src, base, base, Type::I64, off0)
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.write_state(src, reloaded, StateSlot::Gpr(0))
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.exit(Some(src), ExitReason::Return, ExitTarget::None)
                .unwrap_or_else(|e| panic!("{e:?}"));
        });
        assert_eq!(count_loads(&superblock), 0);
    }

    #[test]
    fn preserves_acqrel_store_to_load_across_intervening_acqrel_load() {
        let superblock = build_and_forward(|mut b, src| {
            let base = b
                .read_state(src, Type::I64, StateSlot::Gpr(4))
                .unwrap_or_else(|e| panic!("{e:?}"));
            let value = b
                .immediate(src, Type::I64, 1)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let access = make_access(&mut b, MemoryOrder::AcqRel);
            let off0 = MemoryOperand::new(access, MemoryOffset::Base);
            let off8 = MemoryOperand::new(access, MemoryOffset::Scaled(1));
            b.store_mem(src, value, base, base, off0)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let ready = b
                .load_mem(src, base, base, Type::I64, off8)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let reloaded = b
                .load_mem(src, base, base, Type::I64, off0)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let sum = b
                .add(src, ready, reloaded, Type::I64)
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.write_state(src, sum, StateSlot::Gpr(0))
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.exit(Some(src), ExitReason::Return, ExitTarget::None)
                .unwrap_or_else(|e| panic!("{e:?}"));
        });
        assert_eq!(count_loads(&superblock), 2);
    }

    #[test]
    fn coalesces_back_to_back_acqrel_loads_same_address() {
        let superblock = build_and_forward(|mut b, src| {
            let base = b
                .read_state(src, Type::I64, StateSlot::Gpr(4))
                .unwrap_or_else(|e| panic!("{e:?}"));
            let access = make_access(&mut b, MemoryOrder::AcqRel);
            let off0 = MemoryOperand::new(access, MemoryOffset::Base);
            let first = b
                .load_mem(src, base, base, Type::I64, off0)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let doubled = b
                .add(src, first, first, Type::I64)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let second = b
                .load_mem(src, base, base, Type::I64, off0)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let sum = b
                .add(src, doubled, second, Type::I64)
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.write_state(src, sum, StateSlot::Gpr(0))
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.exit(Some(src), ExitReason::Return, ExitTarget::None)
                .unwrap_or_else(|e| panic!("{e:?}"));
        });
        assert_eq!(count_loads(&superblock), 1);
    }

    #[test]
    fn preserves_acqrel_load_across_intervening_acqrel_load() {
        let superblock = build_and_forward(|mut b, src| {
            let base = b
                .read_state(src, Type::I64, StateSlot::Gpr(4))
                .unwrap_or_else(|e| panic!("{e:?}"));
            let access = make_access(&mut b, MemoryOrder::AcqRel);
            let off0 = MemoryOperand::new(access, MemoryOffset::Base);
            let off8 = MemoryOperand::new(access, MemoryOffset::Scaled(1));
            let first = b
                .load_mem(src, base, base, Type::I64, off0)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let other = b
                .load_mem(src, base, base, Type::I64, off8)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let second = b
                .load_mem(src, base, base, Type::I64, off0)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let tmp = b
                .add(src, first, other, Type::I64)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let sum = b
                .add(src, tmp, second, Type::I64)
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.write_state(src, sum, StateSlot::Gpr(0))
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.exit(Some(src), ExitReason::Return, ExitTarget::None)
                .unwrap_or_else(|e| panic!("{e:?}"));
        });
        assert_eq!(count_loads(&superblock), 3);
    }

    #[test]
    fn preserves_acqrel_store_to_load_when_scalar_relaxed_store_exists() {
        let superblock = build_and_forward(|mut b, src| {
            let base = b
                .read_state(src, Type::I64, StateSlot::Gpr(4))
                .unwrap_or_else(|e| panic!("{e:?}"));
            let value = b
                .immediate(src, Type::I64, 7)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let acqrel = make_access(&mut b, MemoryOrder::AcqRel);
            let relaxed = make_access(&mut b, MemoryOrder::Relaxed);
            let off0 = MemoryOperand::new(acqrel, MemoryOffset::Base);
            let off8 = MemoryOperand::new(relaxed, MemoryOffset::Scaled(1));
            b.store_mem(src, value, base, base, off0)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let reloaded = b
                .load_mem(src, base, base, Type::I64, off0)
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.store_mem(src, reloaded, base, base, off8)
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.exit(Some(src), ExitReason::Return, ExitTarget::None)
                .unwrap_or_else(|e| panic!("{e:?}"));
        });
        assert_eq!(count_loads(&superblock), 1);
    }

    #[test]
    fn invalidates_acqrel_store_slot_on_fence() {
        let superblock = build_and_forward(|mut b, src| {
            let base = b
                .read_state(src, Type::I64, StateSlot::Gpr(4))
                .unwrap_or_else(|e| panic!("{e:?}"));
            let value = b
                .immediate(src, Type::I64, 9)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let access = make_access(&mut b, MemoryOrder::AcqRel);
            let off0 = MemoryOperand::new(access, MemoryOffset::Base);
            b.store_mem(src, value, base, base, off0)
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.fence(src, FenceKind::Full)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let reloaded = b
                .load_mem(src, base, base, Type::I64, off0)
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.write_state(src, reloaded, StateSlot::Gpr(0))
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.exit(Some(src), ExitReason::Return, ExitTarget::None)
                .unwrap_or_else(|e| panic!("{e:?}"));
        });
        assert_eq!(count_loads(&superblock), 1);
    }

    #[test]
    fn preserves_relaxed_store_to_load_across_intervening_relaxed_load() {
        let superblock = build_and_forward(|mut b, src| {
            let base = b
                .read_state(src, Type::I64, StateSlot::Gpr(4))
                .unwrap_or_else(|e| panic!("{e:?}"));
            let value = b
                .immediate(src, Type::I64, 1)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let access = make_access(&mut b, MemoryOrder::Relaxed);
            let off0 = MemoryOperand::new(access, MemoryOffset::Base);
            let off8 = MemoryOperand::new(access, MemoryOffset::Scaled(1));
            b.store_mem(src, value, base, base, off0)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let ready = b
                .load_mem(src, base, base, Type::I64, off8)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let reloaded = b
                .load_mem(src, base, base, Type::I64, off0)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let sum = b
                .add(src, ready, reloaded, Type::I64)
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.write_state(src, sum, StateSlot::Gpr(0))
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.exit(Some(src), ExitReason::Return, ExitTarget::None)
                .unwrap_or_else(|e| panic!("{e:?}"));
        });
        assert_eq!(count_loads(&superblock), 2);
    }

    #[test]
    fn preserves_relaxed_load_across_intervening_relaxed_load() {
        let superblock = build_and_forward(|mut b, src| {
            let base = b
                .read_state(src, Type::I64, StateSlot::Gpr(4))
                .unwrap_or_else(|e| panic!("{e:?}"));
            let access = make_access(&mut b, MemoryOrder::Relaxed);
            let off0 = MemoryOperand::new(access, MemoryOffset::Base);
            let off8 = MemoryOperand::new(access, MemoryOffset::Scaled(1));
            let first = b
                .load_mem(src, base, base, Type::I64, off0)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let other = b
                .load_mem(src, base, base, Type::I64, off8)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let second = b
                .load_mem(src, base, base, Type::I64, off0)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let tmp = b
                .add(src, first, other, Type::I64)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let sum = b
                .add(src, tmp, second, Type::I64)
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.write_state(src, sum, StateSlot::Gpr(0))
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.exit(Some(src), ExitReason::Return, ExitTarget::None)
                .unwrap_or_else(|e| panic!("{e:?}"));
        });
        assert_eq!(count_loads(&superblock), 3);
    }

    #[test]
    fn forwards_immediate_relaxed_store_to_relaxed_load() {
        let superblock = build_and_forward(|mut b, src| {
            let base = b
                .read_state(src, Type::I64, StateSlot::Gpr(4))
                .unwrap_or_else(|e| panic!("{e:?}"));
            let value = b
                .immediate(src, Type::I64, 42)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let access = make_access(&mut b, MemoryOrder::Relaxed);
            let off0 = MemoryOperand::new(access, MemoryOffset::Base);
            b.store_mem(src, value, base, base, off0)
                .unwrap_or_else(|e| panic!("{e:?}"));
            let reloaded = b
                .load_mem(src, base, base, Type::I64, off0)
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.write_state(src, reloaded, StateSlot::Gpr(0))
                .unwrap_or_else(|e| panic!("{e:?}"));
            b.exit(Some(src), ExitReason::Return, ExitTarget::None)
                .unwrap_or_else(|e| panic!("{e:?}"));
        });
        assert_eq!(count_loads(&superblock), 0);
    }
}
