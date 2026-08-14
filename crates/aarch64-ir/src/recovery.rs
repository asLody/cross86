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
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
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
/// `recipe` reconstructs the complete architectural flag word. When an
/// optimization proves that PSTATE still contains the same guest NZCV, the
/// recovery can use that value directly and stop retaining recipe operands.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct FlagRecovery {
    recipe: RecoveryFlags,
    carry_inverted: bool,
    pstate_nzcv: bool,
}

impl FlagRecovery {
    #[must_use]
    pub const fn new(recipe: RecoveryFlags, carry_inverted: bool) -> Self {
        Self {
            recipe,
            carry_inverted,
            pstate_nzcv: false,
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
    pub const fn uses_pstate_nzcv(self) -> bool {
        self.pstate_nzcv
    }

    #[must_use]
    pub(crate) const fn with_pstate_nzcv(mut self) -> Self {
        self.pstate_nzcv = true;
        self
    }

    #[must_use]
    pub const fn native_mask(self) -> FlagMask {
        if self.pstate_nzcv {
            FlagMask::NZCV
        } else {
            self.recipe.native_mask()
        }
    }

    pub fn visit_values(self, visit: impl FnMut(ValueId)) {
        if !self.pstate_nzcv {
            self.recipe.visit_values(visit);
        }
    }

    #[must_use]
    pub const fn values(self) -> [Option<ValueId>; 3] {
        if self.pstate_nzcv {
            [None; 3]
        } else {
            self.recipe.values()
        }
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
            // The remaining arithmetic flags are architecturally undefined.
            Self::SignedMultiply { .. } | Self::UnsignedMultiply { .. } => FlagMask::NONE,
            // A variable count of zero preserves every arithmetic flag. The
            // optimizer moves this dependency before the shift producer.
            Self::Shift { .. } => FlagMask::ARITHMETIC,
        }
    }

    pub fn visit_values(self, mut visit: impl FnMut(ValueId)) {
        match self {
            Self::Native { .. } => {}
            Self::Arithmetic { result, rhs, .. } => {
                visit(result);
                visit(rhs);
            }
            Self::ArithmeticOperands { lhs, rhs, .. } => {
                if let Some(value) = lhs.as_value() {
                    visit(value);
                }
                if let Some(value) = rhs.as_value() {
                    visit(value);
                }
            }
            Self::Neg { result, .. } => visit(result),
            Self::Logic { value, .. } => visit(value),
            Self::SignedMultiply { lhs, rhs, .. } => {
                visit(lhs);
                visit(rhs);
            }
            Self::UnsignedMultiply { high, .. } => visit(high),
            Self::Shift {
                input,
                result,
                count,
                ..
            } => {
                visit(input);
                visit(result);
                visit(count);
            }
        }
    }

    #[must_use]
    pub const fn values(self) -> [Option<ValueId>; 3] {
        match self {
            Self::Native { .. } => [None, None, None],
            Self::Arithmetic { result, rhs, .. } => [Some(result), Some(rhs), None],
            Self::ArithmeticOperands { lhs, rhs, .. } => [lhs.as_value(), rhs.as_value(), None],
            Self::Neg { result, .. } => [Some(result), None, None],
            Self::Logic { value, .. } => [Some(value), None, None],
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
