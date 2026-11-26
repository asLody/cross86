/// Guest execution mode.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum GuestMode {
    X86,
    X86_64,
}

/// Signed interpretation of an integer operation.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum Signedness {
    Unsigned,
    Signed,
}

/// Semantic value type.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum Type {
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
    F80,
    V128,
    Flags,
    Address32,
    Address64,
}

impl Type {
    #[must_use]
    pub const fn is_integer(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    #[must_use]
    pub const fn is_address(self) -> bool {
        matches!(self, Self::Address32 | Self::Address64)
    }

    #[must_use]
    pub const fn bit_width(self) -> Option<u16> {
        match self {
            Self::I8 => Some(8),
            Self::I16 => Some(16),
            Self::I32 | Self::F32 | Self::Address32 => Some(32),
            Self::I64 | Self::F64 | Self::Address64 => Some(64),
            Self::F80 => Some(80),
            Self::V128 => Some(128),
            Self::Flags => None,
        }
    }

    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::I8),
            1 => Some(Self::I16),
            2 => Some(Self::I32),
            3 => Some(Self::I64),
            4 => Some(Self::F32),
            5 => Some(Self::F64),
            6 => Some(Self::F80),
            7 => Some(Self::V128),
            8 => Some(Self::Flags),
            9 => Some(Self::Address32),
            10 => Some(Self::Address64),
            _ => None,
        }
    }
}

/// Guest memory ordering selected for a translated access.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum MemoryOrder {
    /// Relaxed host access with no additional ordering.
    Relaxed,
    /// Acquire load or release store, with an unaligned recovery site when required.
    AcqRel,
    /// Relaxed load followed by `dmb ishld`, or `dmb ish` followed by a relaxed store.
    Barriered,
}

impl MemoryOrder {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::Relaxed),
            1 => Some(Self::AcqRel),
            2 => Some(Self::Barriered),
            _ => None,
        }
    }
}
