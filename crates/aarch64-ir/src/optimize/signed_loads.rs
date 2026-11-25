use crate::{ArenaId, InstId, MemoryOperand, MemoryOrder, Opcode, SuperBlock, Type, ValueDef};

pub(super) fn combine(superblock: &mut SuperBlock) {
    for index in 0..superblock.instruction_count() {
        if superblock.instructions.as_slice()[index].opcode() != Opcode::SignExtend {
            continue;
        }
        let Some(inst) = InstId::from_index(index) else {
            continue;
        };
        let Some(&input) = superblock.operands(inst).and_then(|values| values.first()) else {
            continue;
        };
        let Some(value) = superblock.value(input).copied() else {
            continue;
        };
        if value.use_count() != 1 || value.is_state_bound() {
            continue;
        }
        let ValueDef::Instruction {
            inst: load,
            result: 0,
        } = value.definition()
        else {
            continue;
        };
        let instruction = superblock.instructions[load];
        if instruction.opcode() != Opcode::LoadMem {
            continue;
        }
        let Some(access) = MemoryOperand::decode(instruction.aux())
            .and_then(|operand| superblock.memory_access(operand.access()))
        else {
            continue;
        };
        if access.order() != MemoryOrder::Relaxed {
            continue;
        }
        let Some(result) = superblock.result_id(inst, 0) else {
            continue;
        };
        let Some(ty @ (Type::I32 | Type::I64)) = superblock.value(result).map(|value| value.ty())
        else {
            continue;
        };
        // Keep the faulting operation and its recovery state at the original
        // position. Only the otherwise unobserved load result changes width.
        superblock.values[input].set_type(ty);
        superblock.instructions[load].replace_opcode(Opcode::LoadSignedMem, instruction.aux());
        superblock.remove_instruction(inst);
        for _ in 0..superblock.values[result].use_count() {
            superblock.retain_value(input);
        }
        superblock.values[result].set_alias(input);
        superblock.instructions[inst].discard_results(Opcode::Nop, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AccessSize, Alignment, ExitReason, ExitTarget, FaultMode, FlagRecovery, GuestMode,
        GuestSource, MemoryAccess, MemoryOffset, RecoveryFlags, RestartMode, StateSlot,
        SuperBlockBuilder,
    };

    #[test]
    fn combines_only_unobserved_relaxed_load_results() {
        for (size, input_ty, result_ty) in [
            (AccessSize::Byte, Type::I8, Type::I32),
            (AccessSize::Byte, Type::I8, Type::I64),
            (AccessSize::Word, Type::I16, Type::I32),
            (AccessSize::Word, Type::I16, Type::I64),
            (AccessSize::Dword, Type::I32, Type::I64),
        ] {
            for order in [
                MemoryOrder::Relaxed,
                MemoryOrder::AcqRel,
                MemoryOrder::Barriered,
            ] {
                for extra_use in [false, true] {
                    let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
                    let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
                    let mut block = builder.block(builder.entry()).unwrap();
                    let base = block
                        .read_state(source, Type::I64, StateSlot::Gpr(0))
                        .unwrap();
                    let memory = block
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
                    let input = block
                        .load_mem(
                            source,
                            base,
                            base,
                            input_ty,
                            MemoryOperand::new(memory, MemoryOffset::Base),
                        )
                        .unwrap();
                    let extended = block.sign_extend(source, input, result_ty).unwrap();
                    let view = block.register_view(extended, Type::I64).unwrap();
                    block.write_state(source, view, StateSlot::Gpr(1)).unwrap();
                    if extra_use {
                        block.add(source, input, input, input_ty).unwrap();
                    }
                    block
                        .exit(Some(source), ExitReason::Return, ExitTarget::None)
                        .unwrap();
                    let mut ir = builder.finish().unwrap();
                    let (load, _) = ir.defining_instruction(input).unwrap();
                    let (extend, _) = ir.defining_instruction(extended).unwrap();
                    let recovery = ir.recovery_flags(load);
                    combine(&mut ir);
                    crate::verify(&ir).unwrap();
                    let combined = order == MemoryOrder::Relaxed && !extra_use;
                    assert_eq!(
                        ir.instruction(load).unwrap().opcode(),
                        if combined {
                            Opcode::LoadSignedMem
                        } else {
                            Opcode::LoadMem
                        }
                    );
                    assert_eq!(
                        ir.instruction(extend).unwrap().opcode(),
                        if combined {
                            Opcode::Nop
                        } else {
                            Opcode::SignExtend
                        }
                    );
                    assert_eq!(ir.recovery_flags(load), recovery);
                    assert_eq!(ir.instruction(load).unwrap().source(), Some(source));
                    if combined {
                        assert_eq!(ir.resolve_alias(extended), Some(input));
                        assert_eq!(ir.resolve_alias(view), Some(input));
                        assert_eq!(ir.use_count(input), ir.use_count(extended));
                    }
                }
            }
        }
    }
}
