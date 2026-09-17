use alloc::vec;

use crate::SuperBlock;

impl SuperBlock {
    /// Counts SSA uses from other blocks, including recovery and cold exits.
    /// This diagnostic does not replace validation of block-local IR.
    pub fn cross_block_use_count(&self) -> u64 {
        let mut owners = vec![None; self.instruction_count()];
        for (block, _) in self.blocks() {
            if let Some(instructions) = self.block_instructions(block) {
                for inst in instructions {
                    owners[inst.index()] = Some(block);
                }
            }
        }
        let mut count = 0;
        for (block, data) in self.blocks() {
            let Some(instructions) = self.block_instructions(block) else {
                continue;
            };
            let mut count_value = |value| {
                count += self
                    .defining_instruction(value)
                    .and_then(|(inst, _)| owners.get(inst.index()).copied().flatten())
                    .is_some_and(|owner| owner != block) as u64;
            };
            for inst in instructions {
                for &value in self.operands(inst).unwrap_or(&[]) {
                    count_value(value);
                }
                for value in self.recovery_inputs(inst) {
                    count_value(value);
                }
            }
            if let Some(terminator) = data.terminator() {
                for value in terminator.kind().values() {
                    count_value(value);
                }
            }
            for write in self.exit_state(block) {
                count_value(write.value());
            }
            for taken in [true, false] {
                for (_, source) in self.branch_flags(block, taken) {
                    for value in source.values().into_iter().flatten() {
                        count_value(value);
                    }
                }
            }
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use crate::StateSlot;
    #[test]
    fn cross_block_statistics_include_recovery_values_and_aliases() {
        use crate::{
            ExitTarget, FlagRecovery, GuestMode, GuestSource, RecoveryFlags, RecoveryValue,
            SuperBlockBuilder, Type,
        };
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let first = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let second = builder.add_source(GuestSource::new(0x1004)).unwrap();
        let next = builder.create_block().unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let value = block
            .read_state(first, Type::I64, StateSlot::Gpr(0))
            .unwrap();
        let edge = block.edge(next).unwrap();
        block.jump(Some(first), edge).unwrap();
        let mut block = builder.block(next).unwrap();
        let alias = block.register_view(value, Type::I64).unwrap();
        block
            .set_statepoint(
                second,
                FlagRecovery::new(
                    RecoveryFlags::Logic {
                        value: alias,
                        bits: 64,
                    },
                    false,
                ),
                [
                    RecoveryValue::new(StateSlot::Gpr(0), alias),
                    RecoveryValue::new(StateSlot::Gpr(1), value),
                    RecoveryValue::from_state(StateSlot::Gpr(2), StateSlot::Gpr(3)),
                ],
            )
            .unwrap();
        block.interrupt_poll(second).unwrap();
        let local = block
            .read_state(second, Type::I64, StateSlot::Gpr(4))
            .unwrap();
        block
            .call(Some(second), ExitTarget::Value(alias), local)
            .unwrap();
        // Deliberately cross block boundaries to exercise the diagnostic.
        let mut ir = builder.finish_unchecked().unwrap();
        assert_eq!(ir.cross_block_use_count(), 4);
        assert!(crate::verify(&ir).is_err());
        ir.exit_state_writes
            .push(crate::StateWrite::new(StateSlot::Gpr(5), alias));
        ir.exit_state_ranges[next.index()] = crate::state::StateWriteRange::new(0, 1).unwrap();
        assert_eq!(ir.cross_block_use_count(), 5);
        ir.blocks[next].taken_pf = Some(crate::FlagValue::Value(alias));
        ir.blocks[next].skipped_af = Some(crate::FlagValue::Xor {
            lhs: value,
            rhs: local,
        });
        assert_eq!(ir.cross_block_use_count(), 7);
    }

    #[test]
    fn block_local_uses_are_not_counted() {
        use crate::{ExitTarget, GuestMode, GuestSource, SuperBlockBuilder, Type};
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let value = block.immediate(source, Type::I64, 0x2000).unwrap();
        let alias = block.register_view(value, Type::I64).unwrap();
        block
            .call(Some(source), ExitTarget::Value(alias), value)
            .unwrap();
        let ir = builder.finish().unwrap();
        assert_eq!(ir.cross_block_use_count(), 0);
    }
}
