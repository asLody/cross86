use alloc::vec;
use alloc::vec::Vec;

use super::{Ownership, VerifyError};
use crate::{
    ArenaId, BlockId, InstId, MemoryId, OpProperties, Opcode, StateSlot, SuperBlock, ValueDef,
    ValueId,
};

pub(super) fn verify(superblock: &SuperBlock) -> Result<Ownership, VerifyError> {
    verify_entry(superblock)?;

    let mut inst_blocks = vec![None; superblock.instructions.len()];
    let mut value_blocks = vec![None; superblock.values.len()];
    for (block_id, block) in superblock.blocks.iter_enumerated() {
        let Some(terminator) = block.terminator else {
            return Err(VerifyError::UnsealedBlock(block_id));
        };
        verify_source(superblock, terminator.source(), block_id)?;

        let insts = checked_range(
            block.first_inst,
            block.inst_count,
            superblock.instructions.len(),
        )
        .ok_or(VerifyError::BadInstructionRange(block_id))?;
        for index in insts {
            let Some(inst) = InstId::from_index(index) else {
                return Err(VerifyError::BadInstructionRange(block_id));
            };
            if inst_blocks[index].replace(block_id).is_some() {
                return Err(VerifyError::DuplicateInstruction(inst));
            }
        }
    }

    for (inst, instruction) in superblock.instructions.iter_enumerated() {
        let Some(block) = inst_blocks[inst.index()] else {
            return Err(VerifyError::OrphanInstruction(inst));
        };
        if !instruction
            .opcode()
            .signature()
            .accepts(instruction.operand_count(), instruction.result_count())
        {
            return Err(VerifyError::BadOpcodeArity(inst, instruction.opcode()));
        }
        if let Some(source) = instruction.source()
            && superblock.sources.get(source).is_none()
        {
            return Err(VerifyError::InvalidInstruction(inst));
        }

        let operands = superblock
            .operands(inst)
            .ok_or(VerifyError::BadOperandRange(inst))?;
        for &value in operands {
            if superblock.values.get(value).is_none() {
                return Err(VerifyError::InvalidValue(value));
            }
        }

        let results = checked_range(
            instruction.result_start(),
            instruction.result_count() as u32,
            superblock.values.len(),
        )
        .ok_or(VerifyError::BadResultRange(inst))?;
        for (result, index) in results.enumerate() {
            let Some(value) = ValueId::from_index(index) else {
                return Err(VerifyError::BadResultRange(inst));
            };
            let record = superblock.values[value];
            if record.definition()
                != (ValueDef::Instruction {
                    inst,
                    result: result as u16,
                })
            {
                return Err(VerifyError::BadResultRange(inst));
            }
            let opcode = instruction.opcode();
            let is_view_op = result == 0
                && matches!(
                    opcode,
                    Opcode::Copy
                        | Opcode::Truncate
                        | Opcode::Extract
                        | Opcode::ZeroExtend
                        | Opcode::SignExtend
                );
            if record.is_immediate() != (result == 0 && opcode == Opcode::Immediate)
                || record.is_guest_address() != (result == 0 && opcode == Opcode::GuestAddress)
                || record.is_view_op() != is_view_op
                || record.needs_read_view()
                    != (is_view_op && matches!(record.ty(), crate::Type::I32 | crate::Type::Address32))
            {
                return Err(VerifyError::BadResultRange(inst));
            }
            mark_value(&mut value_blocks, value, block)?;
        }
        verify_aux(superblock, inst)?;
    }
    for (value, record) in superblock.values.iter_enumerated() {
        let ValueDef::Alias { value: source } = record.definition() else {
            continue;
        };
        if record.is_immediate()
            || record.is_guest_address()
            || record.needs_read_view()
            || record.is_view_op()
        {
            return Err(VerifyError::InvalidValue(value));
        }
        let Some(block) = value_blocks.get(source.index()).copied().flatten() else {
            return Err(VerifyError::InvalidValue(source));
        };
        mark_value(&mut value_blocks, value, block)?;
    }
    verify_recoveries(superblock)?;
    verify_exit_state(superblock)?;
    verify_use_counts(superblock)?;

    let inst_blocks = collect_ids(inst_blocks, VerifyError::OrphanInstruction)?;
    let value_blocks = collect_ids(value_blocks, VerifyError::OrphanValue)?;
    Ok(Ownership {
        inst_blocks,
        value_blocks,
    })
}

fn verify_use_counts(superblock: &SuperBlock) -> Result<(), VerifyError> {
    let mut uses = vec![0_u32; superblock.value_count()];
    let mut retain = |mut value: ValueId| -> Result<(), VerifyError> {
        loop {
            let Some(count) = uses.get_mut(value.index()) else {
                return Err(VerifyError::InvalidValue(value));
            };
            *count += 1;
            let ValueDef::Alias { value: source } = superblock.values[value].definition() else {
                return Ok(());
            };
            value = source;
        }
    };

    for (inst, _) in superblock.instructions() {
        for &value in superblock
            .operands(inst)
            .ok_or(VerifyError::BadOperandRange(inst))?
        {
            retain(value)?;
        }
        for value in superblock.recovery_inputs(inst) {
            retain(value)?;
        }
    }
    for (block_id, block) in superblock.blocks() {
        let Some(terminator) = block.terminator() else {
            continue;
        };
        for value in terminator.kind().values() {
            retain(value)?;
        }
        for write in superblock.exit_state(block_id) {
            retain(write.value())?;
        }
        for taken in [true, false] {
            for (_, source) in superblock.branch_flags(block_id, taken) {
                for value in source.values().into_iter().flatten() {
                    retain(value)?;
                }
            }
        }
    }
    for (value, record) in superblock.values.iter_enumerated() {
        if u32::from(record.use_count()) != uses[value.index()] {
            return Err(VerifyError::BadUseCount(value));
        }
    }
    Ok(())
}

fn verify_exit_state(superblock: &SuperBlock) -> Result<(), VerifyError> {
    if superblock.exit_state_ranges.len() != superblock.blocks.len() {
        return Err(VerifyError::BadExitState);
    }
    let mut expected = 0;
    for range in &superblock.exit_state_ranges {
        let Some((start, end)) = range.indices() else {
            return Err(VerifyError::BadExitState);
        };
        if start == end {
            continue;
        }
        if start != expected || end > superblock.exit_state_writes.len() {
            return Err(VerifyError::BadExitState);
        }
        for write in &superblock.exit_state_writes[start..end] {
            if superblock.value(write.value()).is_none() {
                return Err(VerifyError::BadExitState);
            }
        }
        expected = end;
    }
    if expected != superblock.exit_state_writes.len() {
        return Err(VerifyError::BadExitState);
    }
    Ok(())
}

fn verify_recoveries(superblock: &SuperBlock) -> Result<(), VerifyError> {
    if superblock.recoveries.len() != superblock.sources.len()
        || superblock.recovery_ranges.len() != superblock.sources.len()
    {
        return Err(VerifyError::BadRecoveryTable);
    }
    for (inst, instruction) in superblock.instructions.iter_enumerated() {
        if instruction.properties().contains(OpProperties::MAY_FAULT) {
            if superblock.recovery_flags(inst).is_none() {
                return Err(VerifyError::MissingRecovery(inst));
            }
        } else if superblock.recovery_flags(inst).is_some() {
            return Err(VerifyError::UnexpectedRecovery(inst));
        }
        for recovery in superblock.recovery_values(inst) {
            match (recovery.slot(), recovery.source()) {
                (
                    crate::StateSlot::Gpr(0..=15),
                    crate::RecoverySource::State(crate::StateSlot::Gpr(0..=15)),
                ) => {}
                (crate::StateSlot::Gpr(0..=15), crate::RecoverySource::Value(value))
                    if superblock.value(value).is_some() => {}
                (crate::StateSlot::YmmHigh(0..=15), crate::RecoverySource::Value(value))
                    if superblock
                        .value(value)
                        .is_some_and(|value| value.ty() == crate::Type::V128) => {}
                (crate::StateSlot::X87Slot(0..=7), crate::RecoverySource::Value(value))
                    if superblock
                        .value(value)
                        .is_some_and(|value| value.ty() == crate::Type::F64) => {}
                (crate::StateSlot::X87Ext80Slot(0..=7), crate::RecoverySource::Value(value))
                    if superblock
                        .value(value)
                        .is_some_and(|value| value.ty() == crate::Type::V128) => {}
                (
                    crate::StateSlot::X87Meta,
                    crate::RecoverySource::Immediate {
                        value,
                        ty: crate::Type::I64,
                    },
                ) if crate::X87CommitMetaOp::decode(value).is_some() => {}
                _ => return Err(VerifyError::BadRecoveryTable),
            }
        }
    }
    Ok(())
}

fn verify_entry(superblock: &SuperBlock) -> Result<(), VerifyError> {
    if superblock.blocks.get(superblock.entry).is_none() {
        return Err(VerifyError::InvalidEntry(superblock.entry));
    }
    Ok(())
}

fn verify_aux(superblock: &SuperBlock, inst: InstId) -> Result<(), VerifyError> {
    let instruction = superblock.instructions[inst];
    let valid = match instruction.opcode() {
        Opcode::StringLoad | Opcode::StringStore | Opcode::StringCopy => {
            { aux_id::<MemoryId>(instruction.aux()) }
                .is_some_and(|id| superblock.memory.get(id).is_some())
        }
        Opcode::ReadState | Opcode::WriteState => StateSlot::decode(instruction.aux()).is_some(),
        Opcode::AddShift
        | Opcode::SubShift
        | Opcode::AndShift
        | Opcode::OrShift
        | Opcode::XorShift => crate::Shift::decode(instruction.aux()).is_some(),
        Opcode::Fence => crate::FenceKind::decode(instruction.aux()).is_some(),
        Opcode::AlignmentCheck => matches!(
            crate::Alignment::decode(instruction.aux()),
            Some(crate::Alignment::Known(_))
        ),
        Opcode::AddSigned32 | Opcode::SubSigned32 => instruction.aux() <= 4,
        Opcode::Abs => instruction.aux() <= 1,
        Opcode::UnsignedDivideWide => instruction.aux() <= 3,
        _ => true,
    };
    if valid {
        Ok(())
    } else {
        Err(VerifyError::BadAux(inst))
    }
}

fn verify_source(
    superblock: &SuperBlock,
    source: Option<crate::SourceId>,
    block: BlockId,
) -> Result<(), VerifyError> {
    if let Some(source) = source
        && superblock.sources.get(source).is_none()
    {
        return Err(VerifyError::BadTerminator(block));
    }
    Ok(())
}

fn mark_value(
    owners: &mut [Option<BlockId>],
    value: ValueId,
    block: BlockId,
) -> Result<(), VerifyError> {
    let Some(owner) = owners.get_mut(value.index()) else {
        return Err(VerifyError::InvalidValue(value));
    };
    if owner.replace(block).is_some() {
        Err(VerifyError::DuplicateValue(value))
    } else {
        Ok(())
    }
}

fn collect_ids<I: ArenaId, E>(
    values: Vec<Option<BlockId>>,
    error: impl Fn(I) -> E,
) -> Result<Vec<BlockId>, E> {
    values
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            let Some(id) = I::from_index(index) else {
                unreachable!("arena indices are representable");
            };
            value.ok_or_else(|| error(id))
        })
        .collect()
}

fn checked_range(start: u32, len: u32, total: usize) -> Option<core::ops::Range<usize>> {
    let start = start as usize;
    let end = start.checked_add(len as usize)?;
    (end <= total).then_some(start..end)
}

pub(super) fn aux_id<I: ArenaId>(aux: u64) -> Option<I> {
    let raw = u32::try_from(aux).ok()?;
    let index = raw.checked_sub(1)? as usize;
    I::from_index(index)
}
