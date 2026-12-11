use crate::{FlagArithmetic, ValueId};

/// Value used to publish one auxiliary arithmetic flag on a conditional edge.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum FlagValue {
    Value(ValueId),
    Xor {
        lhs: ValueId,
        rhs: ValueId,
    },
    Arithmetic {
        operation: FlagArithmetic,
        lhs: ValueId,
        rhs: ValueId,
    },
}

impl FlagValue {
    #[must_use]
    pub const fn values(self) -> [Option<ValueId>; 2] {
        match self {
            Self::Value(value) => [Some(value), None],
            Self::Xor { lhs, rhs } | Self::Arithmetic { lhs, rhs, .. } => [Some(lhs), Some(rhs)],
        }
    }
}

/// Architecturally visible guest state location.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum StateSlot {
    Gpr(u8),
    Vector(u8),
    YmmHigh(u8),
    Flags,
    Mxcsr,
    X87Control,
    FsBase,
    GsBase,
    Es,
    Cs,
    Ss,
    Ds,
    Fs,
    Gs,
    SegmentBaseDirty,
    DirectionFlag,
    DirectionStep,
    RflagsSystem,
    InstructionPointer,
    X87Slot(u8),
    X87Meta,
    X87Ext80Slot(u8),
}

/// Guest-state assignment executed only when a conditional branch leaves the superblock.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct StateWrite {
    slot: StateSlot,
    value: ValueId,
}

impl StateWrite {
    #[must_use]
    pub const fn new(slot: StateSlot, value: ValueId) -> Self {
        Self { slot, value }
    }

    #[must_use]
    pub const fn slot(self) -> StateSlot {
        self.slot
    }

    #[must_use]
    pub const fn value(self) -> ValueId {
        self.value
    }
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
#[doc(hidden)]
pub struct StateWriteRange {
    start: u32,
    len: u16,
}

impl StateWriteRange {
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

impl StateSlot {
    /// Number of architecturally supported state-slot classes and indices.
    pub const COUNT: usize = 64;

    #[must_use]
    pub(crate) const fn encoding(self) -> u16 {
        match self {
            Self::Gpr(index) => index as u16,
            Self::Vector(index) => 0x100 | index as u16,
            Self::YmmHigh(index) => 0x200 | index as u16,
            Self::Flags => 0x300,
            Self::Mxcsr => 0x301,
            Self::X87Control => 0x302,
            Self::FsBase => 0x303,
            Self::GsBase => 0x304,
            Self::Es => 0x305,
            Self::Cs => 0x306,
            Self::Ss => 0x307,
            Self::Ds => 0x308,
            Self::Fs => 0x309,
            Self::Gs => 0x30a,
            Self::SegmentBaseDirty => 0x30b,
            Self::DirectionFlag => 0x30c,
            Self::DirectionStep => 0x30d,
            Self::RflagsSystem => 0x30e,
            Self::InstructionPointer => 0x30f,
            Self::X87Slot(index) => 0x400 | index as u16,
            Self::X87Meta => 0x408,
            Self::X87Ext80Slot(index) => 0x410 | index as u16,
        }
    }

    #[must_use]
    /// Dense index used by compiler-side state tables.
    pub const fn index(self) -> usize {
        match self {
            Self::Gpr(index) => index as usize,
            Self::Vector(index) => 16 + index as usize,
            Self::YmmHigh(index) => 32 + index as usize,
            Self::Flags => 48,
            Self::Mxcsr => 49,
            Self::X87Control => 50,
            Self::FsBase => 51,
            Self::GsBase => 52,
            Self::Es => 53,
            Self::Cs => 54,
            Self::Ss => 55,
            Self::Ds => 56,
            Self::Fs => 57,
            Self::Gs => 58,
            Self::SegmentBaseDirty => 59,
            Self::DirectionFlag => 60,
            Self::DirectionStep => 61,
            Self::RflagsSystem => 62,
            Self::InstructionPointer => 63,
            Self::X87Slot(index) => 64 + index as usize,
            Self::X87Meta => 72,
            Self::X87Ext80Slot(index) => 73 + index as usize,
        }
    }

    #[must_use]
    pub const fn from_index(index: usize) -> Option<Self> {
        match index {
            0..=15 => Some(Self::Gpr(index as u8)),
            16..=31 => Some(Self::Vector((index - 16) as u8)),
            32..=47 => Some(Self::YmmHigh((index - 32) as u8)),
            48 => Some(Self::Flags),
            49 => Some(Self::Mxcsr),
            50 => Some(Self::X87Control),
            51 => Some(Self::FsBase),
            52 => Some(Self::GsBase),
            53 => Some(Self::Es),
            54 => Some(Self::Cs),
            55 => Some(Self::Ss),
            56 => Some(Self::Ds),
            57 => Some(Self::Fs),
            58 => Some(Self::Gs),
            59 => Some(Self::SegmentBaseDirty),
            60 => Some(Self::DirectionFlag),
            61 => Some(Self::DirectionStep),
            62 => Some(Self::RflagsSystem),
            63 => Some(Self::InstructionPointer),
            64..=71 => Some(Self::X87Slot((index - 64) as u8)),
            72 => Some(Self::X87Meta),
            73..=80 => Some(Self::X87Ext80Slot((index - 73) as u8)),
            _ => None,
        }
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0x000..=0x00f => Some(Self::Gpr(encoded as u8)),
            0x100..=0x10f => Some(Self::Vector(encoded as u8)),
            0x200..=0x20f => Some(Self::YmmHigh(encoded as u8)),
            0x300 => Some(Self::Flags),
            0x301 => Some(Self::Mxcsr),
            0x302 => Some(Self::X87Control),
            0x303 => Some(Self::FsBase),
            0x304 => Some(Self::GsBase),
            0x305 => Some(Self::Es),
            0x306 => Some(Self::Cs),
            0x307 => Some(Self::Ss),
            0x308 => Some(Self::Ds),
            0x309 => Some(Self::Fs),
            0x30a => Some(Self::Gs),
            0x30b => Some(Self::SegmentBaseDirty),
            0x30c => Some(Self::DirectionFlag),
            0x30d => Some(Self::DirectionStep),
            0x30e => Some(Self::RflagsSystem),
            0x30f => Some(Self::InstructionPointer),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::StateSlot;

    #[test]
    fn decode_rejects_register_indices_outside_the_guest_state() {
        assert_eq!(StateSlot::decode(0x00f), Some(StateSlot::Gpr(15)));
        assert_eq!(StateSlot::decode(0x010), None);
        assert_eq!(StateSlot::decode(0x10f), Some(StateSlot::Vector(15)));
        assert_eq!(StateSlot::decode(0x110), None);
        assert_eq!(StateSlot::decode(0x20f), Some(StateSlot::YmmHigh(15)));
        assert_eq!(StateSlot::decode(0x210), None);
    }
}
