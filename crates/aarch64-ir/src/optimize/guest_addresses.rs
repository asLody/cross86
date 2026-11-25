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
    for index in 0..superblock.instruction_count() {
        let opcode = superblock.instructions.as_slice()[index].opcode();
        if !matches!(opcode, Opcode::LoadMem | Opcode::StoreMem) {
            continue;
        }
        if let Some(inst) = InstId::from_index(index) {
            fold_memory_offset(superblock, inst);
        }
    }
    for block_index in 0..superblock.blocks().count() {
        let Some(block) = BlockId::from_index(block_index) else {
            continue;
        };
        let Some(range) = superblock.block_instruction_range(block) else {
            continue;
        };
        let mut anchor = None;
        for index in range {
            if superblock.instructions.as_slice()[index].opcode() != Opcode::GuestAddress {
                continue;
            }
            let Some(inst) = InstId::from_index(index) else {
                continue;
            };
            let instruction = superblock.instructions[inst];
            let Some(result) = superblock.result_id(inst, 0) else {
                continue;
            };
            if superblock.is_state_bound(result) || superblock.use_count(result) == Some(0) {
                continue;
            }
            let address = instruction.aux();
            if let Some((base, base_address)) = anchor {
                let offset = address.wrapping_sub(base_address) as i64;
                let magnitude = offset.unsigned_abs();
                if magnitude <= 0xfff || magnitude & 0xfff == 0 && magnitude >> 12 <= 0xfff {
                    superblock.retain_value(base);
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
            }
            // Keep one shared base rather than serializing every address ADD.
            anchor = Some((result, address));
        }
    }
    debug_assert!(
        crate::verify(superblock).is_ok(),
        "{:?}",
        crate::verify(superblock)
    );
}

fn fold_memory_offset(superblock: &mut SuperBlock, inst: InstId) {
    let Some(instruction) = superblock.instruction(inst).copied() else {
        return;
    };
    let base = match (instruction.opcode(), superblock.operands(inst)) {
        (Opcode::LoadMem, Some([base, index])) | (Opcode::StoreMem, Some([_, base, index]))
            if base == index =>
        {
            *base
        }
        _ => return,
    };
    // Both address operands must be the only users of the unaliased value.
    if superblock.resolve_alias(base) != Some(base)
        || superblock.use_count(base) != Some(2)
        || superblock.is_state_bound(base)
    {
        return;
    }
    let Some((address_inst, 0)) = superblock.defining_instruction(base) else {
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
    if bytes > 8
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
        for index in 1..5 {
            let (inst, _) = ir.defining_instruction(values[index]).unwrap();
            let instruction = ir.instruction(inst).unwrap();
            assert_eq!(instruction.opcode(), Opcode::AddConstant);
            assert_eq!(ir.operands(inst), Some(&[values[0]][..]));
            assert_eq!(
                instruction.aux() as i64,
                [0x24, -0x24, 0, 0x100000][index - 1]
            );
        }
        for value in [values[0], values[5], last] {
            let (inst, _) = ir.defining_instruction(value).unwrap();
            assert_eq!(ir.instruction(inst).unwrap().opcode(), Opcode::GuestAddress);
        }
        crate::verify(&ir).unwrap();
    }
}
