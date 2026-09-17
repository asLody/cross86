use crate::{
    MemoryAccess, MemoryOffset, MemoryOrder, Opcode, Shift, ShiftType, SuperBlock, Type, ValueDef,
    ValueId,
};

pub(super) fn select_memory(
    superblock: &SuperBlock,
    address: ValueId,
    access: MemoryAccess,
) -> (ValueId, ValueId, MemoryOffset) {
    let fallback = || (address, address, MemoryOffset::Base);
    let Some(ty) = superblock.value(address).map(|value| value.ty()) else {
        return fallback();
    };
    let address = storage_value(superblock, address);
    let fallback = || (address, address, MemoryOffset::Base);
    if superblock.is_state_bound(address) || !matches!(ty, Type::I64 | Type::Address64) {
        return fallback();
    }

    let Some(record) = superblock.value(address) else {
        return fallback();
    };
    let ValueDef::Instruction { inst, result: 0 } = record.definition() else {
        return fallback();
    };
    let Some(instruction) = superblock.instruction(inst) else {
        return fallback();
    };
    if !matches!(
        instruction.opcode(),
        Opcode::Add | Opcode::AddShift | Opcode::AddressAdd
    ) {
        return fallback();
    }
    let Some([lhs, rhs]) = superblock.operands(inst) else {
        return fallback();
    };
    let shift = match instruction.opcode() {
        Opcode::Add | Opcode::AddressAdd => None,
        Opcode::AddShift => Shift::decode(instruction.aux()),
        _ => unreachable!(),
    };

    if let Some(mut displacement) = immediate(superblock, *rhs) {
        if let Some(shift) = shift {
            let amount = u32::from(shift.amount());
            displacement = match shift.ty() {
                ShiftType::Lsl => displacement.wrapping_shl(amount),
                ShiftType::Lsr => ((displacement as u64) >> amount) as i64,
                ShiftType::Asr => displacement >> amount,
                ShiftType::Ror => (displacement as u64).rotate_right(amount) as i64,
            };
        }
        if let Some(offset) = memory_offset(displacement, access.size().bytes()) {
            let base = storage_value(superblock, *lhs);
            return (base, base, offset);
        }
        let magnitude = displacement.unsigned_abs();
        if access.order() == MemoryOrder::AcqRel
            && access.size().bytes() <= 8
            && shift.is_none()
            && (magnitude <= 0xfff || magnitude & 0xfff == 0 && magnitude >> 12 <= 0xfff)
        {
            // Ordered scalar accesses need an address register. Keep the ADD/SUB
            // immediate instead of loading a constant for a register offset.
            return fallback();
        }
    }

    let Some(scaled) = register_offset(shift, access.size().bytes()) else {
        return fallback();
    };
    (
        storage_value(superblock, *lhs),
        storage_value(superblock, *rhs),
        MemoryOffset::Register { scaled },
    )
}

fn register_offset(shift: Option<Shift>, access_bytes: u16) -> Option<bool> {
    let shift = match shift {
        None => 0,
        Some(shift) if shift.ty() == ShiftType::Lsl => shift.amount(),
        Some(_) => return None,
    };
    let access_shift = access_bytes.trailing_zeros() as u8;
    (shift == 0 || shift == access_shift).then_some(shift != 0)
}

fn memory_offset(displacement: i64, bytes: u16) -> Option<MemoryOffset> {
    let bytes = i64::from(bytes);
    if displacement >= 0 && displacement % bytes == 0 {
        let scaled = displacement / bytes;
        if scaled <= 4_095 {
            return Some(MemoryOffset::Scaled(scaled as u16));
        }
    }
    i16::try_from(displacement)
        .ok()
        .filter(|offset| (-256..=255).contains(offset))
        .map(MemoryOffset::Unscaled)
}

fn immediate(superblock: &SuperBlock, value: ValueId) -> Option<i64> {
    let record = superblock.value(value)?;
    let ValueDef::Instruction { inst, result: 0 } = record.definition() else {
        return None;
    };
    let instruction = superblock.instruction(inst)?;
    if instruction.opcode() != Opcode::Immediate {
        return None;
    }
    let bits = record.ty().bit_width()?;
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    };
    Some((instruction.aux() & mask) as i64)
}

fn storage_value(superblock: &SuperBlock, mut value: ValueId) -> ValueId {
    while let Some(next) = storage_alias(superblock, value) {
        value = next;
    }
    value
}

fn storage_alias(superblock: &SuperBlock, value: ValueId) -> Option<ValueId> {
    let record = superblock.value(value)?;
    let ValueDef::Instruction { inst, result: 0 } = record.definition() else {
        return None;
    };
    let instruction = superblock.instruction(inst)?;
    let input = superblock.operands(inst)?.first().copied()?;
    match instruction.opcode() {
        Opcode::Copy | Opcode::IntToAddress | Opcode::AddressToInt => Some(input),
        Opcode::Truncate if record.ty() == Type::I32 => Some(input),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn displacement_encoding_boundaries() {
        for bytes in [1, 2, 4, 8, 16] {
            let limit = 4095 * i64::from(bytes);
            for (displacement, expected) in [
                (i64::MIN, None),
                (-257, None),
                (-256, Some(MemoryOffset::Unscaled(-256))),
                (-1, Some(MemoryOffset::Unscaled(-1))),
                (0, Some(MemoryOffset::Scaled(0))),
                (limit, Some(MemoryOffset::Scaled(4095))),
                (limit + i64::from(bytes), None),
                (i64::MAX, None),
            ] {
                assert_eq!(memory_offset(displacement, bytes), expected);
            }
            if bytes > 1 {
                assert_eq!(memory_offset(255, bytes), Some(MemoryOffset::Unscaled(255)));
                assert_eq!(memory_offset(257, bytes), None);
            }
        }
    }

    #[test]
    fn register_offsets_accept_only_encodable_shifts() {
        for bytes in [1_u16, 2, 4, 8, 16] {
            assert_eq!(register_offset(None, bytes), Some(false));
            for amount in 0..64 {
                for ty in [
                    ShiftType::Lsl,
                    ShiftType::Lsr,
                    ShiftType::Asr,
                    ShiftType::Ror,
                ] {
                    let shift = Shift::new(ty, amount).unwrap();
                    let expected = if ty == ShiftType::Lsl
                        && (amount == 0 || u32::from(amount) == bytes.trailing_zeros())
                    {
                        Some(amount != 0)
                    } else {
                        None
                    };
                    assert_eq!(register_offset(Some(shift), bytes), expected);
                }
            }
        }
    }
}
