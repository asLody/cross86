use crate::{ArenaId, BlockId, InstId, Instruction, Opcode, SuperBlock};

/// Reuses nearby fixed guest addresses within each block.
///
/// Call only for code that will not be relocated to another guest image base.
/// Run before dead-operation removal, while the input verifier applies.
pub fn reuse_guest_addresses(superblock: &mut SuperBlock) {
    for block_index in 0..superblock.blocks().count() {
        let Some(block) = BlockId::from_index(block_index) else {
            continue;
        };
        let Some(range) = superblock.block_instruction_range(block) else {
            continue;
        };
        let mut anchor = None;
        for index in range {
            let Some(inst) = InstId::from_index(index) else {
                continue;
            };
            let Some(instruction) = superblock.instruction(inst).copied() else {
                continue;
            };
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExitReason, ExitTarget, GuestMode, GuestSource, StateSlot, SuperBlockBuilder};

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
