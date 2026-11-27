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
}

const MAX_SLOTS: usize = 8;

pub(super) fn forward(superblock: &mut SuperBlock) {
    let block_count = superblock.blocks().count();
    for block_index in 0..block_count {
        let Some(block) = BlockId::from_index(block_index) else {
            continue;
        };
        forward_block(superblock, block);
    }
}

fn forward_block(superblock: &mut SuperBlock, block: BlockId) {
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
            | Opcode::LoadSignedMem
            | Opcode::LoadMemPair
            | Opcode::LoadVectorElement
            | Opcode::Pop => {}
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
                if access.order() != MemoryOrder::Relaxed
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
                    },
                );
            }
            Opcode::LoadMem => {
                let Some(operand) = MemoryOperand::decode(instruction.aux()) else {
                    continue;
                };
                let Some(access) = superblock.memory_access(operand.access()).copied() else {
                    continue;
                };
                if access.order() != MemoryOrder::Relaxed
                    || access.cache() != CachePolicy::Temporal
                    || access.fault() != FaultMode::Guest
                {
                    continue;
                }
                let Some(offset) = const_byte_offset(operand.offset(), access.size()) else {
                    continue;
                };
                let Some([base, _]) = superblock
                    .operands(inst)
                    .and_then(|ops| <[ValueId; 2]>::try_from(ops).ok())
                else {
                    continue;
                };
                let Some(resolved_base) = superblock.resolve_alias(base) else {
                    continue;
                };
                let Some(result) = superblock.result_id(inst, 0) else {
                    continue;
                };
                let Some(ty) = superblock.value(result).map(|v| v.ty()) else {
                    continue;
                };
                if !type_matches_access_size(ty, access.size()) {
                    continue;
                }
                let size = i32::from(access.size().bytes());
                if let Some(hit) = slots.iter().flatten().find(|entry| {
                    entry.base == resolved_base
                        && entry.offset == offset
                        && entry.size == size
                        && entry.ty == ty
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
                    insert_slot(
                        &mut slots,
                        &mut cursor,
                        ForwardSlot {
                            base: resolved_base,
                            offset,
                            size,
                            value: result,
                            ty,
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
