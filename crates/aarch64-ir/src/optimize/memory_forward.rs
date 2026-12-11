use alloc::vec;
use alloc::vec::Vec;

use crate::{
    AccessSize, ArenaId, BlockId, CachePolicy, FaultMode, InstId, Instruction, MemoryId,
    MemoryOffset, MemoryOperand, MemoryOrder, OpProperties, Opcode, SuperBlock, Type, ValueId,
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
    if superblock.memory.is_empty() {
        return;
    }
    let mut order = None;
    for index in 0..superblock.blocks.len() {
        if let Some(block) = BlockId::from_index(index) {
            forward_block(superblock, block, &mut order);
        }
    }
}

// Only a matching release store and acquire load need to know whether
// a later relaxed store could lose its ordering. Forwarding removes
// loads only, so the store analysis remains valid throughout this pass.
struct RelaxedStores {
    last: Vec<Option<usize>>,
    reachable: Vec<bool>,
}

impl RelaxedStores {
    fn allows(&self, superblock: &SuperBlock, block: BlockId, index: usize) -> bool {
        self.last[block.index()].is_none_or(|last| last < index)
            && !superblock
                .block(block)
                .and_then(|b| b.terminator())
                .is_some_and(|term| {
                    term.kind()
                        .edges()
                        .any(|edge| self.reachable[edge.block().index()])
                })
    }
}

fn relaxed_stores(superblock: &SuperBlock) -> RelaxedStores {
    let block_count = superblock.blocks.len();
    let mut last_relaxed: Vec<Option<usize>> = Vec::with_capacity(block_count);
    let mut reaches_relaxed = vec![false; block_count];
    for block_index in 0..block_count {
        let last = BlockId::from_index(block_index)
            .and_then(|block| last_relaxed_store_in_block(superblock, block));
        reaches_relaxed[block_index] = last.is_some();
        last_relaxed.push(last);
    }
    loop {
        let mut changed = false;
        for block_index in (0..block_count).rev() {
            if reaches_relaxed[block_index] {
                continue;
            }
            let Some(block) = BlockId::from_index(block_index) else {
                continue;
            };
            let Some(terminator) = superblock.block(block).and_then(|b| b.terminator()) else {
                continue;
            };
            if terminator
                .kind()
                .edges()
                .any(|edge| reaches_relaxed[edge.block().index()])
            {
                reaches_relaxed[block_index] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    RelaxedStores {
        last: last_relaxed,
        reachable: reaches_relaxed,
    }
}

fn is_relaxed_store(superblock: &SuperBlock, instruction: Instruction) -> bool {
    if !instruction.properties().contains(OpProperties::WRITES_MEMORY) {
        return false;
    }
    match instruction.opcode() {
        Opcode::StoreMem
        | Opcode::StoreMemPair
        | Opcode::StoreMemIf
        | Opcode::StoreVectorMasked => {
            let Some(operand) = MemoryOperand::decode(instruction.aux()) else {
                return true;
            };
            let Some(access) = superblock.memory_access(operand.access()) else {
                return true;
            };
            access.order() == MemoryOrder::Relaxed
        }
        Opcode::Push | Opcode::StringStore | Opcode::StringCopy => {
            let Some(id) = usize::try_from(instruction.aux())
                .ok()
                .and_then(MemoryId::from_index)
            else {
                return true;
            };
            let Some(access) = superblock.memory_access(id) else {
                return true;
            };
            access.order() == MemoryOrder::Relaxed
        }
        Opcode::AtomicAddMem
        | Opcode::AtomicSubMem
        | Opcode::AtomicAndMem
        | Opcode::AtomicOrMem
        | Opcode::AtomicXorMem
        | Opcode::AtomicNegMem
        | Opcode::AtomicExchangeMem
        | Opcode::AtomicCompareExchangeMem
        | Opcode::AtomicCompareExchangePairMem => false,
        _ => true,
    }
}

fn last_relaxed_store_in_block(superblock: &SuperBlock, block: BlockId) -> Option<usize> {
    let range = superblock.block_instruction_range(block)?;
    let mut last = None;
    for index in range {
        let Some(inst) = InstId::from_index(index) else {
            continue;
        };
        let Some(instruction) = superblock.instruction(inst).copied() else {
            continue;
        };
        if is_relaxed_store(superblock, instruction) {
            last = Some(index);
        }
    }
    last
}

fn invalidate_all_slots(slots: &mut [Option<ForwardSlot>; MAX_SLOTS]) {
    slots.fill(None);
}

fn can_forward(
    entry: ForwardSlot,
    load_order: MemoryOrder,
    allow_acqrel_store_to_load: impl FnOnce() -> bool,
) -> bool {
    match load_order {
        MemoryOrder::Relaxed => matches!(entry.order, MemoryOrder::Relaxed | MemoryOrder::AcqRel),
        MemoryOrder::AcqRel => {
            entry.order == MemoryOrder::AcqRel
                && (!entry.from_store || allow_acqrel_store_to_load())
        }
        MemoryOrder::Barriered => false,
    }
}

fn forward_block(superblock: &mut SuperBlock, block: BlockId, order: &mut Option<RelaxedStores>) {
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
            | Opcode::Prefetch
            | Opcode::X87WindowGuard
            | Opcode::X87ReadRelative
            | Opcode::X87WriteRelative
            | Opcode::X87CommitMeta
            | Opcode::X87ReadRelativeExt80
            | Opcode::X87WriteRelativeExt80
            | Opcode::ScalarF64Compare
            | Opcode::Ext80Compare
            | Opcode::X87SetCondition => {}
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
                        && can_forward(**entry, access.order(), || {
                            order
                                .get_or_insert_with(|| relaxed_stores(superblock))
                                .allows(superblock, block, index)
                        })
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
                if instruction.properties().intersects(
                    OpProperties::READS_MEMORY
                        .union(OpProperties::WRITES_MEMORY)
                        .union(OpProperties::BARRIER)
                        .union(OpProperties::MAY_FAULT)
                        .union(OpProperties::STATE),
                ) {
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

    #[test]
    fn preserves_acqrel_store_to_load_when_successor_block_has_relaxed_store() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let src = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let entry = builder.entry();
        let succ = builder
            .create_block()
            .unwrap_or_else(|error| panic!("succ must build: {error:?}"));
        let flags = FlagRecovery::new(
            RecoveryFlags::Native {
                carry_inverted: true,
            },
            true,
        );
        {
            let mut b = builder.block(entry).unwrap();
            b.set_statepoint(src, flags, []).unwrap();
            let base = b.read_state(src, Type::I64, StateSlot::Gpr(4)).unwrap();
            let value = b.immediate(src, Type::I64, 7).unwrap();
            let acqrel = make_access(&mut b, MemoryOrder::AcqRel);
            let off0 = MemoryOperand::new(acqrel, MemoryOffset::Base);
            b.store_mem(src, value, base, base, off0).unwrap();
            let reloaded = b.load_mem(src, base, base, Type::I64, off0).unwrap();
            b.write_state(src, reloaded, StateSlot::Gpr(0)).unwrap();
            b.jump(Some(src), crate::Edge::new(succ)).unwrap();
        }
        {
            let mut b = builder.block(succ).unwrap();
            b.set_statepoint(src, flags, []).unwrap();
            let base = b.read_state(src, Type::I64, StateSlot::Gpr(4)).unwrap();
            let val = b.read_state(src, Type::I64, StateSlot::Gpr(0)).unwrap();
            let relaxed = make_access(&mut b, MemoryOrder::Relaxed);
            let off8 = MemoryOperand::new(relaxed, MemoryOffset::Scaled(1));
            b.store_mem(src, val, base, base, off8).unwrap();
            b.exit(Some(src), ExitReason::Return, ExitTarget::None)
                .unwrap();
        }
        let mut superblock = builder.finish().unwrap();
        forward(&mut superblock);
        assert!(crate::verify(&superblock).is_ok());
        assert_eq!(count_loads(&superblock), 1);
    }

    #[test]
    fn preserves_acqrel_store_to_load_on_self_loop_with_earlier_relaxed_store() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let src = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let entry = builder.entry();
        let loop_blk = builder
            .create_block()
            .unwrap_or_else(|error| panic!("loop must build: {error:?}"));
        let flags = FlagRecovery::new(
            RecoveryFlags::Native {
                carry_inverted: true,
            },
            true,
        );
        {
            let mut b = builder.block(entry).unwrap();
            b.set_statepoint(src, flags, []).unwrap();
            b.jump(Some(src), crate::Edge::new(loop_blk)).unwrap();
        }
        {
            let mut b = builder.block(loop_blk).unwrap();
            b.set_statepoint(src, flags, []).unwrap();
            let base = b.read_state(src, Type::I64, StateSlot::Gpr(4)).unwrap();
            let cond = b.read_state(src, Type::I64, StateSlot::Gpr(1)).unwrap();
            let value = b.immediate(src, Type::I64, 5).unwrap();
            let relaxed = make_access(&mut b, MemoryOrder::Relaxed);
            let acqrel = make_access(&mut b, MemoryOrder::AcqRel);
            let off8 = MemoryOperand::new(relaxed, MemoryOffset::Scaled(1));
            let off0 = MemoryOperand::new(acqrel, MemoryOffset::Base);
            b.store_mem(src, value, base, base, off8).unwrap();
            b.store_mem(src, value, base, base, off0).unwrap();
            let reloaded = b.load_mem(src, base, base, Type::I64, off0).unwrap();
            b.write_state(src, reloaded, StateSlot::Gpr(0)).unwrap();
            b.branch_targets(
                Some(src),
                crate::BranchCondition::Value(cond),
                crate::BranchTarget::Block(crate::Edge::new(loop_blk)),
                crate::BranchTarget::Exit {
                    reason: ExitReason::Return,
                    target: ExitTarget::None,
                },
            )
            .unwrap();
        }
        let mut superblock = builder.finish().unwrap();
        forward(&mut superblock);
        assert!(crate::verify(&superblock).is_ok());
        assert_eq!(count_loads(&superblock), 1);
    }

    #[test]
    fn preserves_acqrel_store_to_load_before_relaxed_push_or_vec128_store() {
        let superblock = build_and_forward(|mut b, src| {
            let base = b.read_state(src, Type::I64, StateSlot::Gpr(4)).unwrap();
            let value = b.immediate(src, Type::I64, 11).unwrap();
            let acqrel = make_access(&mut b, MemoryOrder::AcqRel);
            let relaxed = make_access(&mut b, MemoryOrder::Relaxed);
            let off0 = MemoryOperand::new(acqrel, MemoryOffset::Base);
            b.store_mem(src, value, base, base, off0).unwrap();
            let reloaded = b.load_mem(src, base, base, Type::I64, off0).unwrap();
            let _ = b.push(src, reloaded, base, relaxed).unwrap();
            b.exit(Some(src), ExitReason::Return, ExitTarget::None)
                .unwrap();
        });
        assert_eq!(count_loads(&superblock), 1);

        let superblock_vec = build_and_forward(|mut b, src| {
            let base = b.read_state(src, Type::I64, StateSlot::Gpr(4)).unwrap();
            let value = b.immediate(src, Type::I64, 11).unwrap();
            let vec_val = b.read_state(src, Type::V128, StateSlot::Vector(0)).unwrap();
            let acqrel = make_access(&mut b, MemoryOrder::AcqRel);
            let vec_relaxed = b
                .add_memory(
                    MemoryAccess::temporal(
                        AccessSize::Vec128,
                        Alignment::Unknown,
                        MemoryOrder::Relaxed,
                        FaultMode::Guest,
                        RestartMode::Source,
                    )
                    .unwrap(),
                )
                .unwrap();
            let off0 = MemoryOperand::new(acqrel, MemoryOffset::Base);
            let off16 = MemoryOperand::new(vec_relaxed, MemoryOffset::Scaled(1));
            b.store_mem(src, value, base, base, off0).unwrap();
            let reloaded = b.load_mem(src, base, base, Type::I64, off0).unwrap();
            b.write_state(src, reloaded, StateSlot::Gpr(0)).unwrap();
            b.store_mem(src, vec_val, base, base, off16).unwrap();
            b.exit(Some(src), ExitReason::Return, ExitTarget::None)
                .unwrap();
        });
        assert_eq!(count_loads(&superblock_vec), 1);
    }
}
