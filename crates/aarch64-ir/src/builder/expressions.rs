use alloc::vec;
use alloc::vec::Vec;

use crate::{ArenaId, BlockId, Opcode, SuperBlock, Type, ValueId};

pub(super) const IMMEDIATE_CACHE_SLOTS: usize = 16;
const INDEX_MIN_INSTRUCTIONS: usize = 64;
const INDEX_INITIAL_CAPACITY: usize = 128;

const EXTEND_CACHE_SLOTS: usize = 4;
const EXPR_CACHE_SLOTS: usize = 8;

#[derive(Copy, Clone, Debug)]
pub(crate) struct ExpressionIndexSlot {
    key: ExpressionKey,
    value: ValueId,
    stamp: u32,
}

impl ExpressionIndexSlot {
    const EMPTY: Self = Self {
        key: ExpressionKey {
            opcode: 0,
            ty: 0,
            aux: 0,
            operands: [None, None],
        },
        value: ValueId::from_raw(core::num::NonZeroU32::MIN),
        stamp: 0,
    };
}

pub(super) struct ExpressionCache {
    immediates: [Option<ImmediateEntry>; IMMEDIATE_CACHE_SLOTS],
    extends: [ExtendEntry; EXTEND_CACHE_SLOTS],
    exprs: [ExprEntry; EXPR_CACHE_SLOTS],
    imm_bloom: u64,
    expr_bloom: u64,
    immediate_valid: u16,
    extend_valid: u8,
    expr_valid: u8,
    recorded_mask: u8,
    indexed: bool,
    index_len: usize,
    index_stamp: u32,
    index_slots: Vec<ExpressionIndexSlot>,
}

impl Default for ExpressionCache {
    fn default() -> Self {
        Self::with_slots(Vec::new(), 1)
    }
}

impl ExpressionCache {
    pub(super) fn with_slots(index_slots: Vec<ExpressionIndexSlot>, index_stamp: u32) -> Self {
        debug_assert!(index_slots.is_empty() || index_slots.len().is_power_of_two());
        debug_assert!(index_stamp != 0);
        Self {
            immediates: [None; IMMEDIATE_CACHE_SLOTS],
            extends: [ExtendEntry::default(); EXTEND_CACHE_SLOTS],
            exprs: [ExprEntry::default(); EXPR_CACHE_SLOTS],
            imm_bloom: 0,
            expr_bloom: 0,
            immediate_valid: 0,
            extend_valid: 0,
            expr_valid: 0,
            recorded_mask: 0,
            indexed: false,
            index_len: 0,
            index_stamp,
            index_slots,
        }
    }

    pub(super) fn into_slots(mut self) -> (Vec<ExpressionIndexSlot>, u32) {
        if self.indexed {
            self.index_stamp = self.index_stamp.wrapping_add(1);
            if self.index_stamp == 0 {
                self.index_stamp = 1;
                for slot in &mut self.index_slots {
                    slot.stamp = 0;
                }
            }
        }
        (self.index_slots, self.index_stamp)
    }
}

const fn opcode_mask_bit(opcode: Opcode) -> u8 {
    match opcode {
        Opcode::Immediate => 1 << 0,
        Opcode::Add => 1 << 1,
        Opcode::AddShift => 1 << 2,
        Opcode::VectorExtend => 1 << 3,
        _ => 1 << 4,
    }
}

#[derive(Copy, Clone)]
struct ImmediateEntry {
    value: ValueId,
    ty: Type,
    bits: u64,
}

#[derive(Copy, Clone)]
struct ExtendEntry {
    opcode: Opcode,
    ty: Type,
    input: ValueId,
    value: ValueId,
}

impl Default for ExtendEntry {
    fn default() -> Self {
        Self {
            opcode: Opcode::Nop,
            ty: Type::I8,
            input: ValueId::from_index(0).unwrap_or_else(|| unreachable!()),
            value: ValueId::from_index(0).unwrap_or_else(|| unreachable!()),
        }
    }
}

#[derive(Copy, Clone)]
struct ExprEntry {
    opcode: Opcode,
    ty: Type,
    op_len: u8,
    op0: ValueId,
    op1: ValueId,
    value: ValueId,
    aux: u64,
}

impl Default for ExprEntry {
    fn default() -> Self {
        let zero = ValueId::from_index(0).unwrap_or_else(|| unreachable!());
        Self {
            opcode: Opcode::Nop,
            ty: Type::I8,
            op_len: 0,
            op0: zero,
            op1: zero,
            value: zero,
            aux: 0,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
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

    #[inline]
    const fn hash(self) -> u64 {
        let op0 = match self.operands[0] {
            Some(v) => v.raw().get() as u64,
            None => 0,
        };
        let op1 = match self.operands[1] {
            Some(v) => v.raw().get() as u64,
            None => 0,
        };
        let mut h = ((self.opcode as u64) << 8) | (self.ty as u64);
        h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ op0;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ op1;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb) ^ self.aux;
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^ (h >> 31)
    }
}

impl ExpressionCache {
    pub(super) fn reset(&mut self) {
        let mut valid = self.immediate_valid;
        while valid != 0 {
            let slot = valid.trailing_zeros() as usize;
            valid &= valid - 1;
            self.immediates[slot] = None;
        }
        self.immediate_valid = 0;
        self.extend_valid = 0;
        self.expr_valid = 0;
        self.imm_bloom = 0;
        self.expr_bloom = 0;
        self.recorded_mask = 0;
        if self.indexed {
            self.indexed = false;
            self.index_len = 0;
            self.index_stamp = self.index_stamp.wrapping_add(1);
            if self.index_stamp == 0 {
                self.index_stamp = 1;
                for slot in &mut self.index_slots {
                    slot.stamp = 0;
                }
            }
        }
    }

    #[cfg(test)]
    pub(super) fn is_indexed(&self) -> bool {
        self.indexed
    }

    fn index_insert(&mut self, key: ExpressionKey, value: ValueId) {
        if self.index_slots.is_empty() {
            self.index_slots
                .resize(INDEX_INITIAL_CAPACITY, ExpressionIndexSlot::EMPTY);
        } else if (self.index_len + 1) * 4 >= self.index_slots.len() * 3 {
            let new_cap = self.index_slots.len() * 2;
            let mut new_slots = vec![ExpressionIndexSlot::EMPTY; new_cap];
            let new_mask = new_cap - 1;
            let stamp = self.index_stamp;
            for slot in &self.index_slots {
                if slot.stamp != stamp {
                    continue;
                }
                let mut pos = (slot.key.hash() as usize) & new_mask;
                while new_slots[pos].stamp == stamp {
                    pos = (pos + 1) & new_mask;
                }
                new_slots[pos] = *slot;
            }
            self.index_slots = new_slots;
        }
        let mask = self.index_slots.len() - 1;
        let stamp = self.index_stamp;
        let mut pos = (key.hash() as usize) & mask;
        loop {
            let slot = &mut self.index_slots[pos];
            if slot.stamp != stamp {
                slot.stamp = stamp;
                slot.key = key;
                slot.value = value;
                self.index_len += 1;
                return;
            }
            if slot.key == key {
                slot.value = value;
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn index_get(&self, key: ExpressionKey) -> Option<ValueId> {
        if self.index_slots.is_empty() {
            return None;
        }
        let mask = self.index_slots.len() - 1;
        let stamp = self.index_stamp;
        let mut pos = (key.hash() as usize) & mask;
        loop {
            let slot = self.index_slots[pos];
            if slot.stamp != stamp {
                return None;
            }
            if slot.key == key {
                return Some(slot.value);
            }
            pos = (pos + 1) & mask;
        }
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
        if self.recorded_mask & opcode_mask_bit(opcode) == 0 {
            return None;
        }
        if matches!(
            opcode,
            Opcode::Add | Opcode::AddShift | Opcode::VectorExtend
        ) && operands.len() <= 2
        {
            let hash = expr_hash(opcode, operands, ty, aux);
            let bloom = bloom_mask(hash);
            if self.expr_bloom & bloom != bloom {
                return None;
            }
            let slot = (hash as usize) & (EXPR_CACHE_SLOTS - 1);
            if self.expr_valid & (1_u8 << slot) != 0 {
                let entry = self.exprs[slot];
                if entry.opcode == opcode
                    && entry.ty == ty
                    && entry.aux == aux
                    && usize::from(entry.op_len) == operands.len()
                    && (operands.is_empty() || entry.op0 == operands[0])
                    && (operands.len() < 2 || entry.op1 == operands[1])
                {
                    return Some(entry.value);
                }
            }
        }
        if !self.indexed && (ir.block(block)?.inst_count as usize) < INDEX_MIN_INSTRUCTIONS {
            return Self::find_linear(ir, block, opcode, operands, ty, aux);
        }
        let Some(key) = ExpressionKey::new(opcode, operands, ty, aux) else {
            return Self::find_linear(ir, block, opcode, operands, ty, aux);
        };
        if !self.indexed {
            let first = ir.block(block)?.first_inst as usize;
            let instructions = ir.instructions.as_slice();
            let values = ir.values.as_slice();
            for position in first..instructions.len() {
                let instruction = &instructions[position];
                if instruction.result_count() != 1 {
                    continue;
                }
                let inst_opcode = instruction.opcode();
                if !matches!(
                    inst_opcode,
                    Opcode::Immediate | Opcode::Add | Opcode::AddShift | Opcode::VectorExtend
                ) {
                    continue;
                }
                let result_index = instruction.result_start() as usize;
                let value = ValueId::from_index(result_index)?;
                let ty = values.get(result_index)?.ty();
                let ops = instruction.operands(&ir.operands)?;
                if let Some(entry_key) = ExpressionKey::new(inst_opcode, ops, ty, instruction.aux())
                {
                    self.index_insert(entry_key, value);
                }
            }
            self.indexed = true;
        }
        self.index_get(key)
    }

    pub(super) fn find_linear(
        ir: &SuperBlock,
        block: BlockId,
        opcode: Opcode,
        operands: &[ValueId],
        ty: Type,
        aux: u64,
    ) -> Option<ValueId> {
        let first = ir.block(block)?.first_inst as usize;
        let instructions = ir.instructions.as_slice();
        let all_operands = &ir.operands;
        let values = ir.values.as_slice();
        for position in (first..instructions.len()).rev() {
            let instruction = &instructions[position];
            if instruction.opcode() != opcode
                || instruction.aux() != aux
                || instruction.result_count() != 1
            {
                continue;
            }
            if instruction.operands(all_operands)? != operands {
                continue;
            }
            let result_index = instruction.result_start() as usize;
            if values.get(result_index).map(|value| value.ty()) == Some(ty) {
                return ValueId::from_index(result_index);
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
        if self.recorded_mask & opcode_mask_bit(Opcode::Immediate) == 0 {
            return None;
        }
        let bloom = bloom_mask(immediate_hash(ty, bits));
        if self.imm_bloom & bloom != bloom {
            return None;
        }
        let slot = immediate_slot(ty, bits);
        if self.immediate_valid & (1_u16 << slot) != 0
            && let Some(entry) = self.immediates[slot]
            && entry.ty == ty
            && entry.bits == bits
        {
            return Some(entry.value);
        }
        let value = self.find(ir, block, Opcode::Immediate, &[], ty, bits)?;
        self.immediates[slot] = Some(ImmediateEntry { value, ty, bits });
        self.immediate_valid |= 1_u16 << slot;
        Some(value)
    }

    #[inline]
    pub(super) fn extend(&self, opcode: Opcode, input: ValueId, ty: Type) -> Option<ValueId> {
        if self.extend_valid == 0 {
            return None;
        }
        let slot = extend_slot(opcode, input, ty);
        if self.extend_valid & (1_u8 << slot) != 0 {
            let entry = self.extends[slot];
            if entry.opcode == opcode && entry.input == input && entry.ty == ty {
                return Some(entry.value);
            }
        }
        None
    }

    #[inline]
    pub(super) fn record_extend(
        &mut self,
        opcode: Opcode,
        input: ValueId,
        ty: Type,
        value: ValueId,
    ) {
        let slot = extend_slot(opcode, input, ty);
        self.extends[slot] = ExtendEntry {
            opcode,
            ty,
            input,
            value,
        };
        self.extend_valid |= 1_u8 << slot;
    }

    pub(super) fn record(
        &mut self,
        opcode: Opcode,
        operands: &[ValueId],
        ty: Type,
        aux: u64,
        value: ValueId,
    ) {
        self.recorded_mask |= opcode_mask_bit(opcode);
        if opcode == Opcode::Immediate {
            self.imm_bloom |= bloom_mask(immediate_hash(ty, aux));
            let slot = immediate_slot(ty, aux);
            self.immediates[slot] = Some(ImmediateEntry {
                value,
                ty,
                bits: aux,
            });
            self.immediate_valid |= 1_u16 << slot;
        } else if matches!(
            opcode,
            Opcode::Add | Opcode::AddShift | Opcode::VectorExtend
        ) && operands.len() <= 2
        {
            let hash = expr_hash(opcode, operands, ty, aux);
            self.expr_bloom |= bloom_mask(hash);
            let slot = (hash as usize) & (EXPR_CACHE_SLOTS - 1);
            let zero = ValueId::from_index(0).unwrap_or_else(|| unreachable!());
            self.exprs[slot] = ExprEntry {
                opcode,
                ty,
                op_len: operands.len() as u8,
                op0: operands.first().copied().unwrap_or(zero),
                op1: operands.get(1).copied().unwrap_or(zero),
                value,
                aux,
            };
            self.expr_valid |= 1_u8 << slot;
        }
        if self.indexed
            && let Some(key) = ExpressionKey::new(opcode, operands, ty, aux)
        {
            self.index_insert(key, value);
        }
    }
}

const fn bloom_mask(hash: u64) -> u64 {
    (1_u64 << (hash & 63)) | (1_u64 << ((hash >> 6) & 63))
}

const fn immediate_hash(ty: Type, bits: u64) -> u64 {
    let mixed = bits.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ ((ty as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    mixed ^ (mixed >> 32)
}

const fn expr_hash(opcode: Opcode, operands: &[ValueId], ty: Type, aux: u64) -> u64 {
    let op0 = if !operands.is_empty() {
        operands[0].raw().get() as u64
    } else {
        0
    };
    let op1 = if operands.len() >= 2 {
        operands[1].raw().get() as u64
    } else {
        0
    };
    let mut h = ((opcode as u64) << 8) | (ty as u64);
    h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ op0;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ op1;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb) ^ aux;
    h ^ (h >> 29)
}

const fn extend_slot(opcode: Opcode, input: ValueId, ty: Type) -> usize {
    (input.index() ^ (opcode as usize) ^ (ty as usize)) & (EXTEND_CACHE_SLOTS - 1)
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

    #[test]
    fn open_addressed_index_grows_overwrites_and_resets() {
        let mut cache = ExpressionCache::default();
        cache.indexed = true;
        for index in 0..256 {
            let value = ValueId::from_index(index).unwrap();
            let key = ExpressionKey::new(Opcode::Immediate, &[], Type::I64, index as u64).unwrap();
            cache.index_insert(key, value);
        }
        for index in 0..256 {
            let key = ExpressionKey::new(Opcode::Immediate, &[], Type::I64, index as u64).unwrap();
            assert_eq!(cache.index_get(key), ValueId::from_index(index));
        }
        let replacement = ValueId::from_index(999).unwrap();
        let key0 = ExpressionKey::new(Opcode::Immediate, &[], Type::I64, 0).unwrap();
        cache.index_insert(key0, replacement);
        assert_eq!(cache.index_get(key0), Some(replacement));

        cache.reset();
        assert!(!cache.is_indexed());
        assert_eq!(cache.index_get(key0), None);
        cache.indexed = true;
        cache.index_insert(key0, ValueId::from_index(42).unwrap());
        assert_eq!(cache.index_get(key0), ValueId::from_index(42));

        let (slots, stamp) = cache.into_slots();
        let saved_len = slots.len();
        assert!(saved_len >= 512);
        let mut reused = ExpressionCache::with_slots(slots, stamp);
        assert_eq!(reused.index_get(key0), None);
        reused.indexed = true;
        let mut buckets = alloc::collections::BTreeSet::new();
        for index in 0..128_u64 {
            let key = ExpressionKey::new(Opcode::Immediate, &[], Type::I64, index << 42).unwrap();
            buckets.insert((key.hash() as usize) & (saved_len - 1));
            reused.index_insert(key, ValueId::from_index(index as usize).unwrap());
        }
        assert!(buckets.len() > 64);
        assert_eq!(reused.index_slots.len(), saved_len);
    }
}
