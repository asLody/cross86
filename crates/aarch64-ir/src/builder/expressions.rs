use alloc::collections::BTreeMap;

use crate::{ArenaId, BlockId, InstId, Opcode, SuperBlock, Type, ValueId};

pub(super) const IMMEDIATE_CACHE_SLOTS: usize = 8;
const INDEX_MIN_INSTRUCTIONS: usize = 64;

#[derive(Default)]
pub(super) struct ExpressionCache {
    immediates: [Option<ImmediateEntry>; IMMEDIATE_CACHE_SLOTS],
    index: Option<BTreeMap<ExpressionKey, ValueId>>,
}

#[derive(Copy, Clone)]
struct ImmediateEntry {
    value: ValueId,
    ty: Type,
    bits: u64,
}

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd)]
struct ExpressionKey {
    opcode: u16,
    ty: u8,
    aux: u64,
    operands: [Option<ValueId>; 2],
}

impl ExpressionKey {
    fn new(opcode: Opcode, operands: &[ValueId], ty: Type, aux: u64) -> Option<Self> {
        if !matches!(
            opcode,
            Opcode::Immediate | Opcode::Add | Opcode::AddShift | Opcode::VectorExtend
        ) || operands.len() > 2
        {
            return None;
        }
        Some(Self {
            opcode: opcode as u16,
            ty: ty as u8,
            aux,
            operands: [operands.first().copied(), operands.get(1).copied()],
        })
    }
}

impl ExpressionCache {
    #[cfg(test)]
    pub(super) fn is_indexed(&self) -> bool {
        self.index.is_some()
    }

    pub(super) fn find(
        &mut self,
        ir: &SuperBlock,
        block: BlockId,
        opcode: Opcode,
        operands: &[ValueId],
        ty: Type,
        aux: u64,
    ) -> Option<ValueId> {
        if self.index.is_none() && (ir.block(block)?.inst_count as usize) < INDEX_MIN_INSTRUCTIONS {
            return Self::find_linear(ir, block, opcode, operands, ty, aux);
        }
        let Some(key) = ExpressionKey::new(opcode, operands, ty, aux) else {
            return Self::find_linear(ir, block, opcode, operands, ty, aux);
        };
        if self.index.is_none() {
            let mut index = BTreeMap::new();
            // Insert oldest to newest so duplicates match reverse lookup.
            for position in ir.block(block)?.first_inst as usize..ir.instructions.len() {
                let inst = InstId::from_index(position)?;
                let instruction = ir.instruction(inst)?;
                if instruction.result_count() != 1 {
                    continue;
                }
                let value = ir.result_id(inst, 0)?;
                if let Some(key) = ExpressionKey::new(
                    instruction.opcode(),
                    ir.operands(inst)?,
                    ir.values.get(value)?.ty(),
                    instruction.aux(),
                ) {
                    index.insert(key, value);
                }
            }
            self.index = Some(index);
        }
        self.index.as_ref()?.get(&key).copied()
    }

    pub(super) fn find_linear(
        ir: &SuperBlock,
        block: BlockId,
        opcode: Opcode,
        operands: &[ValueId],
        ty: Type,
        aux: u64,
    ) -> Option<ValueId> {
        for position in (ir.block(block)?.first_inst as usize..ir.instructions.len()).rev() {
            let inst = InstId::from_index(position)?;
            let instruction = ir.instruction(inst)?;
            if instruction.opcode() != opcode
                || instruction.aux() != aux
                || instruction.result_count() != 1
                || ir.operands(inst)? != operands
            {
                continue;
            }
            let value = ir.result_id(inst, 0)?;
            if ir.values.get(value).map(|value| value.ty()) == Some(ty) {
                return Some(value);
            }
        }
        None
    }

    pub(super) fn immediate(
        &mut self,
        ir: &SuperBlock,
        block: BlockId,
        ty: Type,
        bits: u64,
    ) -> Option<ValueId> {
        let slot = immediate_slot(ty, bits);
        if let Some(entry) = self.immediates[slot]
            && entry.ty == ty
            && entry.bits == bits
        {
            return Some(entry.value);
        }
        let value = self.find(ir, block, Opcode::Immediate, &[], ty, bits)?;
        self.immediates[slot] = Some(ImmediateEntry { value, ty, bits });
        Some(value)
    }

    pub(super) fn record(
        &mut self,
        opcode: Opcode,
        operands: &[ValueId],
        ty: Type,
        aux: u64,
        value: ValueId,
    ) {
        if opcode == Opcode::Immediate {
            self.immediates[immediate_slot(ty, aux)] = Some(ImmediateEntry {
                value,
                ty,
                bits: aux,
            });
        }
        if let Some(index) = self.index.as_mut()
            && let Some(key) = ExpressionKey::new(opcode, operands, ty, aux)
        {
            index.insert(key, value);
        }
    }
}

const fn immediate_slot(ty: Type, bits: u64) -> usize {
    ((bits as usize) ^ ((bits >> 32) as usize) ^ ty as usize) & (IMMEDIATE_CACHE_SLOTS - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_keep_operand_order_type_and_auxiliary_bits() {
        let a = ValueId::from_index(0).unwrap();
        let b = ValueId::from_index(1).unwrap();
        let key = ExpressionKey::new(Opcode::Add, &[a, b], Type::I64, 0).unwrap();
        for other in [
            ExpressionKey::new(Opcode::Add, &[b, a], Type::I64, 0),
            ExpressionKey::new(Opcode::Add, &[a, b], Type::I32, 0),
            ExpressionKey::new(Opcode::Add, &[a, b], Type::I64, 1),
            ExpressionKey::new(Opcode::AddShift, &[a, b], Type::I64, 0),
        ] {
            assert!(Some(key) != other);
        }
    }

    #[test]
    fn unsupported_expressions_stay_out_of_the_index() {
        let value = ValueId::from_index(0).unwrap();
        assert!(ExpressionKey::new(Opcode::LoadMem, &[value, value], Type::I64, 0).is_none());
        assert!(ExpressionKey::new(Opcode::Add, &[value; 3], Type::I64, 0).is_none());
    }

    #[test]
    fn recording_does_not_allocate_an_index() {
        let mut cache = ExpressionCache::default();
        for index in 0..128 {
            let value = ValueId::from_index(index).unwrap();
            cache.record(Opcode::Immediate, &[], Type::I64, index as u64, value);
            let entry = cache.immediates[immediate_slot(Type::I64, index as u64)].unwrap();
            assert_eq!(entry.value, value);
            assert_eq!(entry.bits, index as u64);
        }
        assert!(!cache.is_indexed());
    }
}
