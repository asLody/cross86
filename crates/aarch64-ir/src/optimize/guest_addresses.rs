use aarch64_asm::mov_imm_word_count;

use crate::superblock::hints;
use crate::{
    ArenaId, BlockId, CachePolicy, InstId, Instruction, MemoryOffset, MemoryOperand, MemoryOrder,
    Opcode, SuperBlock,
};

/// Reuses nearby fixed guest addresses within each block.
///
/// Call only for code that will not be relocated to another guest image base.
/// Run before dead-operation removal, while the input verifier applies.
pub fn reuse_guest_addresses(superblock: &mut SuperBlock) {
    if !superblock.has_hint(hints::GUEST_ADDRESS) {
        return;
    }
    const INLINE_ADDRESSES: usize = 32;
    let mut inline_buf = [(0_u32, 0_u32); INLINE_ADDRESSES];
    let mut inline_len = 0_usize;
    let mut overflow = alloc::vec::Vec::new();
    let block_count = superblock.blocks().count();
    for block_index in 0..block_count {
        let Some(block) = BlockId::from_index(block_index) else {
            continue;
        };
        let Some(range) = superblock.block_instruction_range(block) else {
            continue;
        };
        for index in range {
            let instruction = superblock.instructions.as_slice()[index];
            match instruction.opcode() {
                Opcode::GuestAddress => {
                    let entry = (block_index as u32, index as u32);
                    if inline_len < INLINE_ADDRESSES {
                        inline_buf[inline_len] = entry;
                        inline_len += 1;
                    } else {
                        if overflow.is_empty() {
                            overflow.reserve(INLINE_ADDRESSES * 2);
                            overflow.extend_from_slice(&inline_buf);
                        }
                        overflow.push(entry);
                    }
                }
                Opcode::LoadMem | Opcode::StoreMem => {
                    if let Some(inst) = InstId::from_index(index) {
                        fold_memory_offset(superblock, inst, instruction);
                    }
                }
                _ => {}
            }
        }
    }
    let addresses: &[(u32, u32)] = if overflow.is_empty() {
        &inline_buf[..inline_len]
    } else {
        &overflow
    };
    const MAX_ANCHORS: usize = 4;
    let mut current_block = u32::MAX;
    let mut anchors: [Option<(crate::ValueId, u64)>; MAX_ANCHORS] = [None; MAX_ANCHORS];
    let mut next_anchor = 0_usize;
    for &(block_index, index) in addresses {
        if block_index != current_block {
            current_block = block_index;
            anchors = [None; MAX_ANCHORS];
            next_anchor = 0;
        }
        let Some(inst) = InstId::from_index(index as usize) else {
            continue;
        };
        let instruction = superblock.instructions[inst];
        if instruction.opcode() != Opcode::GuestAddress {
            continue;
        }
        let Some(result) = superblock.result_id(inst, 0) else {
            continue;
        };
        if superblock.is_state_bound(result) || superblock.use_count(result) == Some(0) {
            continue;
        }
        let address = instruction.aux();
        let mut matched = None;
        for &(base, base_address) in anchors.iter().flatten() {
            let offset = address.wrapping_sub(base_address) as i64;
            let magnitude = offset.unsigned_abs();
            if magnitude <= 0xfff || magnitude & 0xfff == 0 && magnitude >> 12 <= 0xfff {
                matched = Some((base, offset));
                break;
            }
        }
        if let Some((base, offset)) = matched {
            if offset == 0 {
                superblock.replace_with_alias(inst, result, base);
                continue;
            }
            superblock.retain_value(base);
            superblock.values[result].clear_opcode_flags();
            superblock.instructions[inst] = Instruction::new(
                Opcode::AddConstant,
                &[base],
                1,
                0,
                result.index() as u32,
                instruction.source(),
                offset as u64,
            );
            continue;
        }
        anchors[next_anchor] = Some((result, address));
        next_anchor = (next_anchor + 1) % MAX_ANCHORS;
    }
    debug_assert!(
        crate::verify(superblock).is_ok(),
        "{:?}",
        crate::verify(superblock)
    );
}

fn fold_memory_offset(superblock: &mut SuperBlock, inst: InstId, instruction: Instruction) {
    let base = match (
        instruction.opcode(),
        superblock.instruction_operands(&instruction),
    ) {
        (Opcode::LoadMem, Some([base, index])) | (Opcode::StoreMem, Some([_, base, index]))
            if base == index =>
        {
            *base
        }
        _ => return,
    };
    let Some(record) = superblock.value(base) else {
        return;
    };
    if !record.is_guest_address() || record.use_count() != 2 || record.is_state_bound() {
        return;
    }
    let crate::ValueDef::Instruction {
        inst: address_inst,
        result: 0,
    } = record.definition()
    else {
        return;
    };
    let Some(address_instruction) = superblock.instruction(address_inst) else {
        return;
    };
    if address_instruction.opcode() != Opcode::GuestAddress {
        return;
    }
    let address = address_instruction.aux();
    let Some(operand) = MemoryOperand::decode(instruction.aux()) else {
        return;
    };
    let Some(access) = superblock.memory_access(operand.access()) else {
        return;
    };
    let bytes = u64::from(access.size().bytes());
    if bytes > 16
        || access.order() != MemoryOrder::Relaxed
        || access.cache() != CachePolicy::Temporal
    {
        return;
    }
    let offset = match operand.offset() {
        MemoryOffset::Base => 0,
        MemoryOffset::Scaled(offset) => u64::from(offset) * bytes,
        MemoryOffset::Unscaled(offset) => i64::from(offset) as u64,
        _ => return,
    };
    let effective = address.wrapping_add(offset);
    let aligned = effective & !0xffff;
    let displacement = effective & 0xffff;
    let offset = if displacement % bytes == 0 && displacement / bytes < 4096 {
        MemoryOffset::Scaled((displacement / bytes) as u16)
    } else if displacement < 256 {
        MemoryOffset::Unscaled(displacement as i16)
    } else {
        return;
    };
    let (Ok(before), Ok(after)) = (
        mov_imm_word_count(true, address as i64),
        mov_imm_word_count(true, aligned as i64),
    ) else {
        return;
    };
    if after >= before {
        return;
    }
    superblock.instructions[address_inst].replace_opcode(Opcode::GuestAddress, aligned);
    superblock.instructions[inst].replace_opcode(
        instruction.opcode(),
        MemoryOperand::new(operand.access(), offset).encode(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AccessSize, Alignment, ExitReason, ExitTarget, FaultMode, FlagRecovery, GuestMode,
        GuestSource, MemoryAccess, RecoveryFlags, RestartMode, StateSlot, SuperBlockBuilder, Type,
    };

    fn memory_address(
        address: u64,
        size: AccessSize,
        offset: MemoryOffset,
        order: MemoryOrder,
        state_use: bool,
        store: bool,
    ) -> (u64, MemoryOffset) {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let base = block.guest_address(source, address).unwrap();
        if state_use {
            block.write_state(source, base, StateSlot::Gpr(0)).unwrap();
        }
        let access = block
            .add_memory(
                MemoryAccess::temporal(
                    size,
                    Alignment::Unknown,
                    order,
                    FaultMode::Infallible,
                    RestartMode::None,
                )
                .unwrap(),
            )
            .unwrap();
        let ty = match size {
            AccessSize::Byte => Type::I8,
            AccessSize::Word => Type::I16,
            AccessSize::Dword => Type::I32,
            AccessSize::Qword => Type::I64,
            _ => unreachable!(),
        };
        let memory = MemoryOperand::new(access, offset);
        block
            .set_statepoint(
                source,
                FlagRecovery::new(
                    RecoveryFlags::Native {
                        carry_inverted: false,
                    },
                    false,
                ),
                [],
            )
            .unwrap();
        if store {
            let value = block.immediate(source, ty, 42).unwrap();
            block.store_mem(source, value, base, base, memory).unwrap();
        } else {
            block.load_mem(source, base, base, ty, memory).unwrap();
        }
        block
            .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(0x2000))
            .unwrap();
        let mut ir = builder.finish().unwrap();
        reuse_guest_addresses(&mut ir);
        crate::verify(&ir).unwrap();
        let (address_inst, _) = ir.defining_instruction(base).unwrap();
        let memory = ir
            .instructions()
            .find(|(_, instruction)| {
                matches!(instruction.opcode(), Opcode::LoadMem | Opcode::StoreMem)
            })
            .unwrap()
            .1;
        (
            ir.instruction(address_inst).unwrap().aux(),
            MemoryOperand::decode(memory.aux()).unwrap().offset(),
        )
    }

    #[test]
    fn fixed_memory_addresses_use_the_load_store_displacement() {
        for store in [false, true] {
            for (size, address, offset, expected) in [
                (
                    AccessSize::Byte,
                    0x5558_b5e6_0123,
                    MemoryOffset::Base,
                    MemoryOffset::Scaled(0x123),
                ),
                (
                    AccessSize::Word,
                    0x5558_b5e6_0122,
                    MemoryOffset::Scaled(1),
                    MemoryOffset::Scaled(0x92),
                ),
                (
                    AccessSize::Dword,
                    0x5558_b5e6_2000,
                    MemoryOffset::Unscaled(-4),
                    MemoryOffset::Scaled(0x7ff),
                ),
                (
                    AccessSize::Qword,
                    0x5558_b5e6_41e8,
                    MemoryOffset::Base,
                    MemoryOffset::Scaled(0x83d),
                ),
                (
                    AccessSize::Qword,
                    0x5558_b5e6_00ff,
                    MemoryOffset::Base,
                    MemoryOffset::Unscaled(255),
                ),
                (
                    AccessSize::Qword,
                    0x5558_b5e5_fff8,
                    MemoryOffset::Scaled(2),
                    MemoryOffset::Scaled(1),
                ),
            ] {
                assert_eq!(
                    memory_address(address, size, offset, MemoryOrder::Relaxed, false, store),
                    (0x5558_b5e6_0000, expected)
                );
            }
        }
    }

    #[test]
    fn fixed_memory_address_folding_keeps_other_users_and_ordering() {
        let address = 0x5558_b5e6_41e8;
        for (order, state_use) in [(MemoryOrder::AcqRel, false), (MemoryOrder::Relaxed, true)] {
            assert_eq!(
                memory_address(
                    address,
                    AccessSize::Qword,
                    MemoryOffset::Base,
                    order,
                    state_use,
                    false
                ),
                (address, MemoryOffset::Base)
            );
        }
    }

    #[test]
    fn fixed_memory_address_folding_requires_a_cheaper_encodable_base() {
        for address in [
            0x1234,
            0x5558_b5e6_8000,
            0x5558_b5e6_0123,
            0x00ff_00ff_00ff_00ff,
        ] {
            assert_eq!(
                memory_address(
                    address,
                    AccessSize::Qword,
                    MemoryOffset::Base,
                    MemoryOrder::Relaxed,
                    false,
                    false
                ),
                (address, MemoryOffset::Base)
            );
        }
    }

    #[test]
    fn repeated_addresses_observe_intervening_memory_operations() -> Result<(), crate::BuildError> {
        for (between, order, forwarded) in [
            (Opcode::Nop, MemoryOrder::Relaxed, true),
            (Opcode::Nop, MemoryOrder::AcqRel, true),
            (Opcode::Nop, MemoryOrder::Barriered, false),
            (Opcode::Fence, MemoryOrder::AcqRel, false),
            (Opcode::AtomicAddMem, MemoryOrder::AcqRel, false),
            (Opcode::StoreMem, MemoryOrder::Relaxed, false),
        ] {
            let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)?;
            let source = builder.add_source(GuestSource::new(0x1000))?;
            let mut b = builder.block(builder.entry())?;
            b.set_statepoint(
                source,
                FlagRecovery::new(
                    RecoveryFlags::Native {
                        carry_inverted: false,
                    },
                    false,
                ),
                [],
            )?;
            let access = MemoryAccess::temporal(
                AccessSize::Qword,
                Alignment::Unknown,
                order,
                FaultMode::Guest,
                RestartMode::Source,
            )
            .unwrap_or_else(|err| panic!("memory access must build: {err:?}"));
            let id = b.add_memory(access)?;
            let memory = MemoryOperand::new(id, MemoryOffset::Base);
            let first = b.guest_address(source, 0x20_0000)?;
            let stored = b.immediate(source, Type::I64, 42)?;
            b.store_mem(source, stored, first, first, memory)?;
            match between {
                Opcode::Fence => b.fence(source, crate::FenceKind::Full)?,
                Opcode::AtomicAddMem => {
                    b.atomic_add_mem(source, stored, first, first, Type::I64, memory)?;
                }
                Opcode::StoreMem => {
                    let overlap = MemoryOperand::new(id, MemoryOffset::Unscaled(4));
                    b.store_mem(source, stored, first, first, overlap)?;
                }
                _ => {}
            }
            let again = b.guest_address(source, 0x20_0000)?;
            let loaded = b.load_mem(source, again, again, Type::I64, memory)?;
            b.write_state(source, loaded, StateSlot::Gpr(0))?;
            b.exit(Some(source), ExitReason::Return, ExitTarget::None)?;
            let mut ir = builder.finish()?;
            reuse_guest_addresses(&mut ir);
            assert_eq!(ir.resolve_alias(again), Some(first));
            super::super::memory_forward::forward(&mut ir);
            assert_eq!(
                ir.resolve_alias(loaded) == Some(stored),
                forwarded,
                "{between:?} {order:?}"
            );
            assert!(crate::verify(&ir).is_ok());
        }
        Ok(())
    }

    #[test]
    fn nearby_addresses_share_a_base_without_crossing_blocks() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let second = builder.create_block().unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let mut values = alloc::vec::Vec::new();
        for (index, address) in [
            0x5562c5d62370,
            0x5562c5d62394,
            0x5562c5d6234c,
            0x5562c5d62370,
            0x5562c5e62370,
            0x5562c5e63371,
        ]
        .into_iter()
        .enumerate()
        {
            let value = block.guest_address(source, address).unwrap();
            let copied = block.add_constant(source, value, 1).unwrap();
            block
                .write_state(source, copied, StateSlot::Gpr(index as u8))
                .unwrap();
            values.push(value);
        }
        let edge = block.edge(second).unwrap();
        block.jump(Some(source), edge).unwrap();
        let mut block = builder.block(second).unwrap();
        let last = block.guest_address(source, 0x5562c5e63375).unwrap();
        block
            .exit(Some(source), ExitReason::Direct, ExitTarget::Value(last))
            .unwrap();
        let mut ir = builder.finish().unwrap();
        reuse_guest_addresses(&mut ir);
        assert_eq!(ir.resolve_alias(values[3]), Some(values[0]));
        assert_eq!(ir.use_count(values[0]), Some(5));
        for (index, offset) in [(1, 0x24), (2, -0x24), (4, 0x100000)] {
            let (inst, _) = ir.defining_instruction(values[index]).unwrap();
            let instruction = ir.instruction(inst).unwrap();
            assert_eq!(instruction.opcode(), Opcode::AddConstant);
            assert_eq!(ir.operands(inst), Some(&[values[0]][..]));
            assert_eq!(instruction.aux() as i64, offset);
        }
        for value in [values[0], values[5], last] {
            let (inst, _) = ir.defining_instruction(value).unwrap();
            assert_eq!(ir.instruction(inst).unwrap().opcode(), Opcode::GuestAddress);
        }
        crate::verify(&ir).unwrap();
    }
}
