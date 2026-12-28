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

/// Redirects provably read-only constant loads from the Windows `KUSER_SHARED_DATA`
/// page (`0x7ffe_0000..0x7ffe_1000`) to a caller-supplied host mirror page starting
/// at `mirror_base`.
///
/// A 64-bit `Immediate` or `GuestAddress` constant is rewritten only when every use
/// of its canonical SSA value (including through zero-code aliases) across all
/// instructions, terminators, exit state writes, flag recoveries, and branch flags
/// is a `LoadMem` or `LoadSignedMem` with `base == index` whose effective access
/// range lies strictly within `0x7ffe_0000..=0x7ffe_1000`. Redirected definitions
/// are rewritten unconditionally to `Opcode::Immediate` so host mirror addresses
/// are never emitted as relocatable guest-image pointers. 32-bit `GuestMode::X86`
/// accesses and shared constants escaping via `exit_state_writes` or other uses
/// are conservatively left unrewritten.
///
/// Returns immediately if `mirror_base` is zero, is not 4 KiB-aligned, would
/// overflow, or would overlap the canonical `KUSER_SHARED_DATA` page.
pub fn redirect_kuser_shared_data(superblock: &mut SuperBlock, mirror_base: u64) {
    const KUSER_START: u64 = 0x7ffe_0000;
    const KUSER_SIZE: u64 = 0x1000;
    const KUSER_END: u64 = KUSER_START + KUSER_SIZE;

    if mirror_base == 0 || !mirror_base.is_multiple_of(KUSER_SIZE) {
        return;
    }
    let Some(mirror_end) = mirror_base.checked_add(KUSER_SIZE) else {
        return;
    };
    if mirror_base < KUSER_END && mirror_end > KUSER_START {
        return;
    }

    let valid_kuser_load =
        |instruction: &Instruction| -> Option<(InstId, crate::ValueId, u64)> {
            if !matches!(instruction.opcode(), Opcode::LoadMem | Opcode::LoadSignedMem) {
                return None;
            }
            let [base, index] = superblock.instruction_operands(instruction)? else {
                return None;
            };
            if base != index {
                return None;
            }
            let operand = MemoryOperand::decode(instruction.aux())?;
            let access = superblock.memory_access(operand.access())?;
            let bytes = u64::from(access.size().bytes());
            let canonical = superblock.resolve_alias(*base)?;
            if superblock.is_state_bound(canonical) {
                return None;
            }
            let (def_inst, 0) = superblock.defining_instruction(canonical)? else {
                return None;
            };
            let def_instruction = superblock.instruction(def_inst)?;
            if !matches!(
                def_instruction.opcode(),
                Opcode::Immediate | Opcode::GuestAddress
            ) {
                return None;
            }
            let val = superblock.value(canonical)?;
            if !matches!(val.ty(), crate::Type::I64 | crate::Type::Address64) {
                return None;
            }
            let base_addr = def_instruction.aux();
            if !(KUSER_START..KUSER_END).contains(&base_addr) {
                return None;
            }
            let effective = match operand.offset() {
                MemoryOffset::Base => base_addr,
                MemoryOffset::Scaled(off) => {
                    base_addr.checked_add(u64::from(off).checked_mul(bytes)?)?
                }
                MemoryOffset::Unscaled(off) => base_addr.checked_add_signed(i64::from(off))?,
                _ => return None,
            };
            if effective < KUSER_START || effective.checked_add(bytes)? > KUSER_END {
                return None;
            }
            Some((def_inst, canonical, base_addr))
        };

    let mut candidates: alloc::vec::Vec<(InstId, crate::ValueId, u64)> = alloc::vec::Vec::new();
    for instruction in superblock.instructions.as_slice() {
        if let Some(cand) = valid_kuser_load(instruction)
            && !candidates.iter().any(|(_, val, _)| *val == cand.1)
        {
            candidates.push(cand);
        }
    }
    if candidates.is_empty() {
        return;
    }

    // Disqualify any candidate whose canonical value (or any alias of it) is
    // referenced by any non-LoadMem/LoadSignedMem instruction, out-of-range load,
    // terminator, exit state write, fault recovery, or auxiliary branch flag.
    let mut disqualified = alloc::vec![false; candidates.len()];
    let mut disqualify = |value: crate::ValueId| {
        if let Some(canonical) = superblock.resolve_alias(value) {
            for (idx, (_, cand_val, _)) in candidates.iter().enumerate() {
                if *cand_val == canonical {
                    disqualified[idx] = true;
                }
            }
        }
    };

    for write in &superblock.exit_state_writes {
        disqualify(write.value());
    }

    for recovery_value in &superblock.recovery_values {
        if let Some(value) = recovery_value.source().as_value() {
            disqualify(value);
        }
    }

    for recovery in superblock.recoveries.iter().flatten() {
        recovery.visit_values(&mut disqualify);
    }

    for block in superblock.blocks.as_slice() {
        if let Some(term) = block.terminator.as_ref() {
            for v in term.kind().values() {
                disqualify(v);
            }
        }
        for flag in [block.taken_pf, block.taken_af, block.skipped_pf, block.skipped_af]
            .into_iter()
            .flatten()
        {
            for value in flag.values().into_iter().flatten() {
                disqualify(value);
            }
        }
    }

    for instruction in superblock.instructions.as_slice() {
        let valid_load_val = valid_kuser_load(instruction).map(|(_, val, _)| val);
        if let Some(operands) = superblock.instruction_operands(instruction) {
            for &op in operands {
                let Some(canonical) = superblock.resolve_alias(op) else {
                    continue;
                };
                if valid_load_val == Some(canonical) {
                    continue;
                }
                for (idx, (_, cand_val, _)) in candidates.iter().enumerate() {
                    if *cand_val == canonical {
                        disqualified[idx] = true;
                    }
                }
            }
        }
    }

    for ((def_inst, canonical, base_addr), bad) in candidates.into_iter().zip(disqualified) {
        if !bad {
            superblock.instructions[def_inst].replace_opcode(
                Opcode::Immediate,
                mirror_base + (base_addr - KUSER_START),
            );
            superblock.values[canonical].mark_immediate();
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

    #[test]
    fn redirects_readonly_kuser_shared_data_loads_and_signed_loads() {
        const MIRROR: u64 = 0x1_7ffe_0000;
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let byte_access = block
            .add_memory(
                MemoryAccess::temporal(
                    AccessSize::Byte,
                    Alignment::Unknown,
                    MemoryOrder::Relaxed,
                    FaultMode::Guest,
                    RestartMode::Source,
                )
                .unwrap(),
            )
            .unwrap();
        let dword_access = block
            .add_memory(
                MemoryAccess::temporal(
                    AccessSize::Dword,
                    Alignment::Unknown,
                    MemoryOrder::Relaxed,
                    FaultMode::Guest,
                    RestartMode::Source,
                )
                .unwrap(),
            )
            .unwrap();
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

        let imm_raw = block.immediate(source, Type::I64, 0x7ffe_0308).unwrap();
        let imm_addr = block
            .int_to_address(source, imm_raw, Type::Address64)
            .unwrap();
        let loaded_imm = block
            .load_mem(
                source,
                imm_addr,
                imm_addr,
                Type::I8,
                MemoryOperand::new(byte_access, MemoryOffset::Base),
            )
            .unwrap();

        let guest_base = block.guest_address(source, 0x7ffe_0000).unwrap();
        let guest_addr = block
            .int_to_address(source, guest_base, Type::Address64)
            .unwrap();
        let loaded_scaled = block
            .load_mem(
                source,
                guest_addr,
                guest_addr,
                Type::I32,
                MemoryOperand::new(dword_access, MemoryOffset::Scaled(0x0c0)),
            )
            .unwrap();

        let signed_raw = block.immediate(source, Type::I64, 0x7ffe_0ffc).unwrap();
        let signed_addr = block
            .int_to_address(source, signed_raw, Type::Address64)
            .unwrap();
        let loaded_signed = block
            .load_mem(
                source,
                signed_addr,
                signed_addr,
                Type::I32,
                MemoryOperand::new(dword_access, MemoryOffset::Base),
            )
            .unwrap();

        let unscaled_raw = block.immediate(source, Type::I64, 0x7ffe_0004).unwrap();
        let unscaled_addr = block
            .int_to_address(source, unscaled_raw, Type::Address64)
            .unwrap();
        let loaded_unscaled = block
            .load_mem(
                source,
                unscaled_addr,
                unscaled_addr,
                Type::I8,
                MemoryOperand::new(byte_access, MemoryOffset::Unscaled(-4)),
            )
            .unwrap();

        let widened_imm = block.zero_extend(source, loaded_imm, Type::I64).unwrap();
        let widened_scaled = block.zero_extend(source, loaded_scaled, Type::I64).unwrap();
        let widened_signed = block.sign_extend(source, loaded_signed, Type::I64).unwrap();
        let widened_unscaled = block
            .zero_extend(source, loaded_unscaled, Type::I64)
            .unwrap();
        block
            .write_state(source, widened_imm, StateSlot::Gpr(0))
            .unwrap();
        block
            .write_state(source, widened_scaled, StateSlot::Gpr(1))
            .unwrap();
        block
            .write_state(source, widened_signed, StateSlot::Gpr(2))
            .unwrap();
        block
            .write_state(source, widened_unscaled, StateSlot::Gpr(3))
            .unwrap();
        let next = block.guest_address(source, 0x1008).unwrap();
        block
            .exit(Some(source), ExitReason::Direct, ExitTarget::Value(next))
            .unwrap();

        let mut ir = builder.finish().unwrap();
        super::super::signed_loads::combine(&mut ir);
        let (signed_load_inst, _) = ir.defining_instruction(loaded_signed).unwrap();
        assert_eq!(
            ir.instruction(signed_load_inst).unwrap().opcode(),
            Opcode::LoadSignedMem
        );
        crate::verify(&ir).unwrap();

        redirect_kuser_shared_data(&mut ir, MIRROR);
        let (imm_inst, _) = ir.defining_instruction(imm_raw).unwrap();
        let (guest_inst, _) = ir.defining_instruction(guest_base).unwrap();
        let (signed_inst, _) = ir.defining_instruction(signed_raw).unwrap();
        let (unscaled_inst, _) = ir.defining_instruction(unscaled_raw).unwrap();
        let (next_inst, _) = ir.defining_instruction(next).unwrap();
        assert_eq!(ir.instruction(imm_inst).unwrap().aux(), MIRROR + 0x308);
        assert_eq!(ir.instruction(guest_inst).unwrap().opcode(), Opcode::Immediate);
        assert_eq!(ir.instruction(guest_inst).unwrap().aux(), MIRROR);
        let guest_val = ir.value(guest_base).unwrap();
        assert!(guest_val.is_immediate());
        assert!(!guest_val.is_guest_address());
        assert_eq!(ir.instruction(signed_inst).unwrap().aux(), MIRROR + 0xffc);
        assert_eq!(ir.instruction(unscaled_inst).unwrap().aux(), MIRROR + 0x4);
        assert_eq!(ir.instruction(next_inst).unwrap().opcode(), Opcode::GuestAddress);
        assert_eq!(ir.instruction(next_inst).unwrap().aux(), 0x1008);
        crate::verify(&ir).unwrap();

        // Running the pass a second time must be idempotent.
        redirect_kuser_shared_data(&mut ir, MIRROR);
        assert_eq!(ir.instruction(imm_inst).unwrap().aux(), MIRROR + 0x308);
        assert_eq!(ir.instruction(guest_inst).unwrap().aux(), MIRROR);
        crate::verify(&ir).unwrap();
    }

    #[test]
    fn does_not_redirect_kuser_shared_data_store_or_live_pointer() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let raw_store = block.immediate(source, Type::I64, 0x7ffe_0308).unwrap();
        let addr_store = block
            .int_to_address(source, raw_store, Type::Address64)
            .unwrap();
        let raw_stored_ptr = block.immediate(source, Type::I64, 0x7ffe_0320).unwrap();
        let addr_stored_ptr = block
            .int_to_address(source, raw_stored_ptr, Type::Address64)
            .unwrap();
        let val = block.immediate(source, Type::I8, 1).unwrap();
        let access = block
            .add_memory(
                MemoryAccess::temporal(
                    AccessSize::Byte,
                    Alignment::Unknown,
                    MemoryOrder::Relaxed,
                    FaultMode::Guest,
                    RestartMode::Source,
                )
                .unwrap(),
            )
            .unwrap();
        let qword_access = block
            .add_memory(
                MemoryAccess::temporal(
                    AccessSize::Qword,
                    Alignment::Unknown,
                    MemoryOrder::Relaxed,
                    FaultMode::Guest,
                    RestartMode::Source,
                )
                .unwrap(),
            )
            .unwrap();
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
        block
            .store_mem(
                source,
                val,
                addr_store,
                addr_store,
                MemoryOperand::new(access, MemoryOffset::Base),
            )
            .unwrap();
        let _loaded_ptr = block
            .load_mem(
                source,
                addr_stored_ptr,
                addr_stored_ptr,
                Type::I8,
                MemoryOperand::new(access, MemoryOffset::Base),
            )
            .unwrap();
        let other = block.guest_address(source, 0x2000).unwrap();
        let other_addr = block.int_to_address(source, other, Type::Address64).unwrap();
        block
            .store_mem(
                source,
                raw_stored_ptr,
                other_addr,
                other_addr,
                MemoryOperand::new(qword_access, MemoryOffset::Base),
            )
            .unwrap();
        let raw_live = block.immediate(source, Type::I64, 0x7ffe_0000).unwrap();
        let addr_live = block
            .int_to_address(source, raw_live, Type::Address64)
            .unwrap();
        let _loaded = block
            .load_mem(
                source,
                addr_live,
                addr_live,
                Type::I8,
                MemoryOperand::new(access, MemoryOffset::Scaled(0x308)),
            )
            .unwrap();
        block
            .write_state(source, raw_live, StateSlot::Gpr(1))
            .unwrap();
        let next = block.guest_address(source, 0x1010).unwrap();
        block
            .exit(Some(source), ExitReason::Direct, ExitTarget::Value(next))
            .unwrap();
        let mut ir = builder.finish().unwrap();
        redirect_kuser_shared_data(&mut ir, 0x1_7ffe_0000);
        let (store_inst, _) = ir.defining_instruction(raw_store).unwrap();
        let (stored_ptr_inst, _) = ir.defining_instruction(raw_stored_ptr).unwrap();
        let (live_inst, _) = ir.defining_instruction(raw_live).unwrap();
        assert_eq!(ir.instruction(store_inst).unwrap().aux(), 0x7ffe_0308);
        assert_eq!(ir.instruction(stored_ptr_inst).unwrap().aux(), 0x7ffe_0320);
        assert_eq!(ir.instruction(live_inst).unwrap().aux(), 0x7ffe_0000);
        crate::verify(&ir).unwrap();
    }

    #[test]
    fn does_not_redirect_out_of_range_or_non_kuser_loads() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let byte_access = block
            .add_memory(
                MemoryAccess::temporal(
                    AccessSize::Byte,
                    Alignment::Unknown,
                    MemoryOrder::Relaxed,
                    FaultMode::Guest,
                    RestartMode::Source,
                )
                .unwrap(),
            )
            .unwrap();
        let dword_access = block
            .add_memory(
                MemoryAccess::temporal(
                    AccessSize::Dword,
                    Alignment::Unknown,
                    MemoryOrder::Relaxed,
                    FaultMode::Guest,
                    RestartMode::Source,
                )
                .unwrap(),
            )
            .unwrap();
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

        let non_kuser = block.immediate(source, Type::I64, 0x7fff_0308).unwrap();
        let non_kuser_addr = block
            .int_to_address(source, non_kuser, Type::Address64)
            .unwrap();
        let _ = block
            .load_mem(
                source,
                non_kuser_addr,
                non_kuser_addr,
                Type::I8,
                MemoryOperand::new(byte_access, MemoryOffset::Base),
            )
            .unwrap();

        let straddle = block.immediate(source, Type::I64, 0x7ffe_0ffe).unwrap();
        let straddle_addr = block
            .int_to_address(source, straddle, Type::Address64)
            .unwrap();
        let _ = block
            .load_mem(
                source,
                straddle_addr,
                straddle_addr,
                Type::I32,
                MemoryOperand::new(dword_access, MemoryOffset::Base),
            )
            .unwrap();

        let underflow = block.immediate(source, Type::I64, 0x7ffe_0000).unwrap();
        let underflow_addr = block
            .int_to_address(source, underflow, Type::Address64)
            .unwrap();
        let _ = block
            .load_mem(
                source,
                underflow_addr,
                underflow_addr,
                Type::I8,
                MemoryOperand::new(byte_access, MemoryOffset::Unscaled(-1)),
            )
            .unwrap();

        // Mixed in-range and out-of-range loads sharing one base must not redirect.
        let mixed = block.immediate(source, Type::I64, 0x7ffe_0000).unwrap();
        let mixed_addr = block
            .int_to_address(source, mixed, Type::Address64)
            .unwrap();
        let _ = block
            .load_mem(
                source,
                mixed_addr,
                mixed_addr,
                Type::I32,
                MemoryOperand::new(dword_access, MemoryOffset::Scaled(0x001)),
            )
            .unwrap();
        let _ = block
            .load_mem(
                source,
                mixed_addr,
                mixed_addr,
                Type::I32,
                MemoryOperand::new(dword_access, MemoryOffset::Scaled(0x400)),
            )
            .unwrap();

        block
            .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(0x2000))
            .unwrap();
        let mut ir = builder.finish().unwrap();
        redirect_kuser_shared_data(&mut ir, 0x1_7ffe_0000);
        for value in [non_kuser, straddle, underflow, mixed] {
            let (inst, _) = ir.defining_instruction(value).unwrap();
            let expected = match value {
                v if v == non_kuser => 0x7fff_0308,
                v if v == straddle => 0x7ffe_0ffe,
                _ => 0x7ffe_0000,
            };
            assert_eq!(ir.instruction(inst).unwrap().aux(), expected);
        }
        crate::verify(&ir).unwrap();
    }

    #[test]
    fn does_not_redirect_when_value_escapes_via_recovery_or_terminator() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let byte_access = block
            .add_memory(
                MemoryAccess::temporal(
                    AccessSize::Byte,
                    Alignment::Unknown,
                    MemoryOrder::Relaxed,
                    FaultMode::Guest,
                    RestartMode::Source,
                )
                .unwrap(),
            )
            .unwrap();
        let escaped_recovery = block.immediate(source, Type::I64, 0x7ffe_0308).unwrap();
        let escaped_recovery_addr = block
            .int_to_address(source, escaped_recovery, Type::Address64)
            .unwrap();
        let escaped_term = block.immediate(source, Type::I64, 0x7ffe_0310).unwrap();
        let escaped_term_addr = block
            .int_to_address(source, escaped_term, Type::Address64)
            .unwrap();
        block
            .set_statepoint(
                source,
                FlagRecovery::new(
                    RecoveryFlags::Native {
                        carry_inverted: false,
                    },
                    false,
                ),
                [crate::RecoveryValue::new(
                    StateSlot::Gpr(0),
                    escaped_recovery,
                )],
            )
            .unwrap();
        let _ = block
            .load_mem(
                source,
                escaped_recovery_addr,
                escaped_recovery_addr,
                Type::I8,
                MemoryOperand::new(byte_access, MemoryOffset::Base),
            )
            .unwrap();
        let _ = block
            .load_mem(
                source,
                escaped_term_addr,
                escaped_term_addr,
                Type::I8,
                MemoryOperand::new(byte_access, MemoryOffset::Base),
            )
            .unwrap();
        block
            .exit(
                Some(source),
                ExitReason::Direct,
                ExitTarget::Value(escaped_term),
            )
            .unwrap();
        let mut ir = builder.finish().unwrap();
        redirect_kuser_shared_data(&mut ir, 0x1_7ffe_0000);
        let (rec_inst, _) = ir.defining_instruction(escaped_recovery).unwrap();
        let (term_inst, _) = ir.defining_instruction(escaped_term).unwrap();
        assert_eq!(ir.instruction(rec_inst).unwrap().aux(), 0x7ffe_0308);
        assert_eq!(ir.instruction(term_inst).unwrap().aux(), 0x7ffe_0310);
        crate::verify(&ir).unwrap();
    }

    #[test]
    fn rejects_overlapping_or_overflowing_mirror_base() {
        for invalid_mirror in [
            0,
            0x1_7ffe_0001,
            0x1_7ffe_0004,
            0x1_7ffe_0fff,
            0x7ffe_0000,
            0x7ffe_0800,
            0x7ffd_f800,
            u64::MAX - 0xfff,
            u64::MAX - 0x100,
        ] {
            let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
            let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
            let mut block = builder.block(builder.entry()).unwrap();
            let access = block
                .add_memory(
                    MemoryAccess::temporal(
                        AccessSize::Byte,
                        Alignment::Unknown,
                        MemoryOrder::Relaxed,
                        FaultMode::Guest,
                        RestartMode::Source,
                    )
                    .unwrap(),
                )
                .unwrap();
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
            let raw = block.immediate(source, Type::I64, 0x7ffe_0308).unwrap();
            let addr = block.int_to_address(source, raw, Type::Address64).unwrap();
            let _ = block
                .load_mem(
                    source,
                    addr,
                    addr,
                    Type::I8,
                    MemoryOperand::new(access, MemoryOffset::Base),
                )
                .unwrap();
            block
                .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(0x2000))
                .unwrap();
            let mut ir = builder.finish().unwrap();
            redirect_kuser_shared_data(&mut ir, invalid_mirror);
            let (raw_inst, _) = ir.defining_instruction(raw).unwrap();
            assert_eq!(
                ir.instruction(raw_inst).unwrap().aux(),
                0x7ffe_0308,
                "invalid mirror {invalid_mirror:#x} must be ignored"
            );
            crate::verify(&ir).unwrap();
        }
    }
}
