use crate::{FlagMask, ShiftType, StateSlot, Type, ValueId};

/// Source used to reconstruct guest state after a fault.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RecoverySource {
    Value(ValueId),
    State(StateSlot),
    Immediate { value: u64, ty: Type },
}

impl RecoverySource {
    #[must_use]
    pub const fn value(value: ValueId) -> Self {
        Self::Value(value)
    }

    #[must_use]
    pub const fn state(slot: StateSlot) -> Self {
        Self::State(slot)
    }

    #[must_use]
    pub const fn immediate(value: u64, ty: Type) -> Self {
        Self::Immediate { value, ty }
    }

    #[must_use]
    pub const fn as_value(self) -> Option<ValueId> {
        match self {
            Self::Value(value) => Some(value),
            Self::State(_) | Self::Immediate { .. } => None,
        }
    }
}

/// Guest state value reconstructed after a fault.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct RecoveryValue {
    slot: StateSlot,
    source: RecoverySource,
}

impl RecoveryValue {
    #[must_use]
    pub const fn new(slot: StateSlot, value: ValueId) -> Self {
        Self {
            slot,
            source: RecoverySource::Value(value),
        }
    }

    #[must_use]
    pub const fn from_state(slot: StateSlot, source: StateSlot) -> Self {
        Self {
            slot,
            source: RecoverySource::State(source),
        }
    }

    #[must_use]
    pub const fn from_immediate(slot: StateSlot, value: u64, ty: Type) -> Self {
        Self {
            slot,
            source: RecoverySource::Immediate { value, ty },
        }
    }

    #[must_use]
    pub const fn slot(self) -> StateSlot {
        self.slot
    }

    #[must_use]
    pub const fn source(self) -> RecoverySource {
        self.source
    }
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct RecoveryRange {
    start: u32,
    len: u16,
}

impl RecoveryRange {
    pub(crate) fn new(start: usize, len: usize) -> Option<Self> {
        Some(Self {
            start: u32::try_from(start).ok()?,
            len: u16::try_from(len).ok()?,
        })
    }

    pub(crate) fn indices(self) -> Option<(usize, usize)> {
        let start = self.start as usize;
        Some((start, start.checked_add(self.len as usize)?))
    }
}

/// Arithmetic operation used to reconstruct x86 flags after a host fault.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum FlagArithmetic {
    Add,
    Sub,
}

/// Cold-path computation for the arithmetic flags visible at a statepoint.
///
/// Values referenced here are allocation uses, but this computation emits no
/// host instructions. The signal path evaluates it only when a fault occurs.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RecoveryFlags {
    Native {
        carry_inverted: bool,
    },
    Arithmetic {
        operation: FlagArithmetic,
        result: ValueId,
        rhs: ValueId,
        bits: u8,
        preserve: FlagMask,
        native_carry_inverted: bool,
    },
    ArithmeticOperands {
        operation: FlagArithmetic,
        lhs: RecoverySource,
        rhs: RecoverySource,
        bits: u8,
    },
    Neg {
        result: ValueId,
        bits: u8,
    },
    Logic {
        value: ValueId,
        bits: u8,
    },
    Bzhi {
        result: ValueId,
        index: ValueId,
        bits: u8,
    },
    SignedMultiply {
        word: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        bits: u8,
    },
    UnsignedMultiply {
        word: ValueId,
        high: ValueId,
    },
    Shift {
        input: ValueId,
        result: ValueId,
        count: ValueId,
        bits: u8,
        shift: ShiftType,
        native_carry_inverted: bool,
    },
}

/// Flag state visible at one guest instruction boundary.
///
/// `recipe` reconstructs the complete architectural flag word on the cold
/// fault path without imposing extra PSTATE work on normal execution.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct FlagRecovery {
    recipe: RecoveryFlags,
    carry_inverted: bool,
}

impl FlagRecovery {
    #[must_use]
    pub const fn new(recipe: RecoveryFlags, carry_inverted: bool) -> Self {
        Self {
            recipe,
            carry_inverted,
        }
    }

    #[must_use]
    pub const fn recipe(self) -> RecoveryFlags {
        self.recipe
    }

    #[must_use]
    pub const fn carry_inverted(self) -> bool {
        self.carry_inverted
    }

    #[must_use]
    pub const fn native_mask(self) -> FlagMask {
        self.recipe.native_mask()
    }

    pub fn visit_values(self, visit: impl FnMut(ValueId)) {
        self.recipe.visit_values(visit);
    }

    #[must_use]
    pub const fn values(self) -> [Option<ValueId>; 3] {
        self.recipe.values()
    }
}

impl RecoveryFlags {
    #[must_use]
    pub const fn native_mask(self) -> FlagMask {
        match self {
            Self::Native { .. } => FlagMask::ARITHMETIC,
            Self::Arithmetic { preserve, .. } => preserve,
            Self::ArithmeticOperands { .. } => FlagMask::NONE,
            Self::Neg { .. } => FlagMask::NONE,
            Self::Logic { .. } => FlagMask::NONE,
            Self::Bzhi { .. } => FlagMask::NONE,
            // The remaining arithmetic flags are architecturally undefined.
            Self::SignedMultiply { .. } | Self::UnsignedMultiply { .. } => FlagMask::NONE,
            // A variable count of zero preserves every arithmetic flag. The
            // optimizer moves this dependency before the shift producer.
            Self::Shift { .. } => FlagMask::ARITHMETIC,
        }
    }

    pub fn visit_values(self, visit: impl FnMut(ValueId)) {
        self.values().into_iter().flatten().for_each(visit);
    }

    #[must_use]
    pub const fn values(self) -> [Option<ValueId>; 3] {
        match self {
            Self::Native { .. } => [None, None, None],
            Self::Arithmetic { result, rhs, .. } => [Some(result), Some(rhs), None],
            Self::ArithmeticOperands { lhs, rhs, .. } => [lhs.as_value(), rhs.as_value(), None],
            Self::Neg { result, .. } => [Some(result), None, None],
            Self::Logic { value, .. } => [Some(value), None, None],
            Self::Bzhi { result, index, .. } => [Some(result), Some(index), None],
            Self::SignedMultiply { lhs, rhs, .. } => [Some(lhs), Some(rhs), None],
            Self::UnsignedMultiply { high, .. } => [Some(high), None, None],
            Self::Shift {
                input,
                result,
                count,
                ..
            } => [Some(input), Some(result), Some(count)],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ArenaId;
    use alloc::vec::Vec;

    fn check_values(recipe: RecoveryFlags, expected: &[ValueId]) {
        assert_eq!(
            recipe.values().into_iter().flatten().collect::<Vec<_>>(),
            expected
        );
        let mut visited = Vec::new();
        recipe.visit_values(|value| visited.push(value));
        assert_eq!(visited, expected);
        for carry_inverted in [false, true] {
            let flags = FlagRecovery::new(recipe, carry_inverted);
            assert_eq!(
                flags.values().into_iter().flatten().collect::<Vec<_>>(),
                expected
            );
            visited.clear();
            flags.visit_values(|value| visited.push(value));
            assert_eq!(visited, expected);
        }
    }

    #[test]
    fn flag_recipes_keep_exact_input_order_and_repeated_uses() {
        let a = ValueId::from_index(0).unwrap();
        let b = ValueId::from_index(1).unwrap();
        let c = ValueId::from_index(2).unwrap();
        for (recipe, expected) in [
            (
                RecoveryFlags::Native {
                    carry_inverted: false,
                },
                &[][..],
            ),
            (
                RecoveryFlags::Arithmetic {
                    operation: FlagArithmetic::Add,
                    result: a,
                    rhs: b,
                    bits: 64,
                    preserve: FlagMask::NONE,
                    native_carry_inverted: false,
                },
                &[a, b][..],
            ),
            (
                RecoveryFlags::Neg {
                    result: a,
                    bits: 64,
                },
                &[a][..],
            ),
            (RecoveryFlags::Logic { value: a, bits: 64 }, &[a][..]),
            (
                RecoveryFlags::Bzhi {
                    result: a,
                    index: a,
                    bits: 64,
                },
                &[a, a][..],
            ),
            (
                RecoveryFlags::SignedMultiply {
                    word: c,
                    lhs: a,
                    rhs: b,
                    bits: 64,
                },
                &[a, b][..],
            ),
            (
                RecoveryFlags::UnsignedMultiply { word: c, high: b },
                &[b][..],
            ),
            (
                RecoveryFlags::Shift {
                    input: a,
                    result: b,
                    count: c,
                    bits: 64,
                    shift: ShiftType::Lsl,
                    native_carry_inverted: false,
                },
                &[a, b, c][..],
            ),
        ] {
            check_values(recipe, expected);
        }
    }

    #[test]
    fn arithmetic_sources_include_only_ssa_values() {
        let a = ValueId::from_index(0).unwrap();
        let b = ValueId::from_index(1).unwrap();
        let sources = [
            (RecoverySource::value(a), Some(a)),
            (RecoverySource::value(b), Some(b)),
            (RecoverySource::state(StateSlot::Gpr(0)), None),
            (RecoverySource::immediate(42, Type::I64), None),
        ];
        for operation in [FlagArithmetic::Add, FlagArithmetic::Sub] {
            for (lhs, left) in sources {
                for (rhs, right) in sources {
                    let expected: Vec<_> = [left, right].into_iter().flatten().collect();
                    check_values(
                        RecoveryFlags::ArithmeticOperands {
                            operation,
                            lhs,
                            rhs,
                            bits: 64,
                        },
                        &expected,
                    );
                }
            }
        }
    }
}
