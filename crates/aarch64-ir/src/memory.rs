use core::num::NonZeroU32;

use crate::{MemoryId, MemoryOrder, VectorLane};

/// Addressing form consumed directly by AArch64 load/store lowering.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
pub enum MemoryOffset {
    Base,
    Scaled(u16),
    Unscaled(i16),
    Register { scaled: bool },
    RegisterSigned32 { scaled: bool },
}

/// Memory access and selected AArch64 addressing form stored in an IR op.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
pub struct MemoryOperand {
    access: MemoryId,
    offset: MemoryOffset,
}

impl MemoryOperand {
    const KIND_SHIFT: u32 = 32;
    const PAYLOAD_SHIFT: u32 = 35;
    const KIND_MASK: u64 = 0b111;
    const ENCODED_BITS: u32 = 51;
    const ENCODED_MASK: u64 = (1_u64 << Self::ENCODED_BITS) - 1;

    #[must_use]
    pub const fn new(access: MemoryId, offset: MemoryOffset) -> Self {
        Self { access, offset }
    }

    #[must_use]
    pub const fn access(self) -> MemoryId {
        self.access
    }

    #[must_use]
    pub const fn offset(self) -> MemoryOffset {
        self.offset
    }

    #[must_use]
    pub const fn encode(self) -> u64 {
        let (kind, payload) = match self.offset {
            MemoryOffset::Base => (0_u64, 0_u16),
            MemoryOffset::Scaled(offset) => (1, offset),
            MemoryOffset::Unscaled(offset) => (2, offset as u16),
            MemoryOffset::Register { scaled: false } => (3, 0),
            MemoryOffset::Register { scaled: true } => (4, 0),
            MemoryOffset::RegisterSigned32 { scaled: false } => (5, 0),
            MemoryOffset::RegisterSigned32 { scaled: true } => (6, 0),
        };
        self.access.raw().get() as u64
            | (kind << Self::KIND_SHIFT)
            | ((payload as u64) << Self::PAYLOAD_SHIFT)
    }

    #[must_use]
    pub fn decode(raw: u64) -> Option<Self> {
        let access = u32::try_from(raw & u64::from(u32::MAX))
            .ok()
            .and_then(NonZeroU32::new)
            .map(MemoryId::from_raw)?;
        let payload = ((raw >> Self::PAYLOAD_SHIFT) & u64::from(u16::MAX)) as u16;
        let offset = match (raw >> Self::KIND_SHIFT) & Self::KIND_MASK {
            0 => MemoryOffset::Base,
            1 => MemoryOffset::Scaled(payload),
            2 => MemoryOffset::Unscaled(payload as i16),
            3 => MemoryOffset::Register { scaled: false },
            4 => MemoryOffset::Register { scaled: true },
            5 => MemoryOffset::RegisterSigned32 { scaled: false },
            6 => MemoryOffset::RegisterSigned32 { scaled: true },
            _ => return None,
        };
        Some(Self { access, offset })
    }
}

/// A scalar memory access selected directly into one vector element.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
pub struct VectorElementMemory {
    address: MemoryOperand,
    lane: VectorLane,
}

impl VectorElementMemory {
    const LANE_SHIFT: u32 = MemoryOperand::ENCODED_BITS;
    const ENCODED_BITS: u32 = Self::LANE_SHIFT + 6;

    #[must_use]
    pub const fn new(address: MemoryOperand, lane: VectorLane) -> Self {
        Self { address, lane }
    }

    #[must_use]
    pub const fn address(self) -> MemoryOperand {
        self.address
    }

    #[must_use]
    pub const fn lane(self) -> VectorLane {
        self.lane
    }

    #[must_use]
    pub fn encode(self) -> u64 {
        self.address.encode() | (self.lane.encode() << Self::LANE_SHIFT)
    }

    #[must_use]
    pub fn decode(raw: u64) -> Option<Self> {
        if raw >> Self::ENCODED_BITS != 0 {
            return None;
        }
        Some(Self {
            address: MemoryOperand::decode(raw & MemoryOperand::ENCODED_MASK)?,
            lane: VectorLane::decode(raw >> Self::LANE_SHIFT)?,
        })
    }
}

/// AArch64-oriented cache hint selected for a guest prefetch operation.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum PrefetchKind {
    LoadL1Keep = 0,
    LoadL1Stream = 1,
    LoadL2Keep = 2,
    LoadL3Keep = 4,
    InstructionL1Keep = 8,
    InstructionL2Keep = 10,
    StoreL1Keep = 16,
    StoreL2Keep = 18,
}

impl PrefetchKind {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::LoadL1Keep),
            1 => Some(Self::LoadL1Stream),
            2 => Some(Self::LoadL2Keep),
            4 => Some(Self::LoadL3Keep),
            8 => Some(Self::InstructionL1Keep),
            10 => Some(Self::InstructionL2Keep),
            16 => Some(Self::StoreL1Keep),
            18 => Some(Self::StoreL2Keep),
            _ => None,
        }
    }
}

/// Memory accesses ordered by a fence.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum FenceKind {
    Load,
    Store,
    Full,
}

impl FenceKind {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::Load),
            1 => Some(Self::Store),
            2 => Some(Self::Full),
            _ => None,
        }
    }
}

/// Cache-line maintenance requested by the guest.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum CacheLineOp {
    Clean,
    CleanInvalidate,
    CleanInvalidateSync,
}

impl CacheLineOp {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::Clean),
            1 => Some(Self::CleanInvalidate),
            2 => Some(Self::CleanInvalidateSync),
            _ => None,
        }
    }
}

/// Cache-line operation paired with its guest-visible memory access.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
pub struct CacheLineAccess {
    memory: MemoryId,
    operation: CacheLineOp,
}

impl CacheLineAccess {
    const OPERATION_SHIFT: u32 = 32;

    #[must_use]
    pub const fn new(memory: MemoryId, operation: CacheLineOp) -> Self {
        Self { memory, operation }
    }

    #[must_use]
    pub const fn memory(self) -> MemoryId {
        self.memory
    }

    #[must_use]
    pub const fn operation(self) -> CacheLineOp {
        self.operation
    }

    #[must_use]
    pub const fn encode(self) -> u64 {
        self.memory.raw().get() as u64 | ((self.operation as u64) << Self::OPERATION_SHIFT)
    }

    #[must_use]
    pub fn decode(encoded: u64) -> Option<Self> {
        let memory = u32::try_from(encoded & u64::from(u32::MAX))
            .ok()
            .and_then(NonZeroU32::new)
            .map(MemoryId::from_raw)?;
        let operation = CacheLineOp::decode(encoded >> Self::OPERATION_SHIFT)?;
        Some(Self { memory, operation })
    }
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum StringRepeat {
    None,
    WhileEqual,
    WhileNotEqual,
}

impl StringRepeat {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::None),
            1 => Some(Self::WhileEqual),
            2 => Some(Self::WhileNotEqual),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
pub struct StringScanAccess {
    memory: MemoryId,
    repeat: StringRepeat,
}

impl StringScanAccess {
    const REPEAT_SHIFT: u32 = 32;

    #[must_use]
    pub const fn new(memory: MemoryId, repeat: StringRepeat) -> Self {
        Self { memory, repeat }
    }

    #[must_use]
    pub const fn memory(self) -> MemoryId {
        self.memory
    }

    #[must_use]
    pub const fn repeat(self) -> StringRepeat {
        self.repeat
    }

    #[must_use]
    pub const fn encode(self) -> u64 {
        self.memory.raw().get() as u64 | ((self.repeat as u64) << Self::REPEAT_SHIFT)
    }

    #[must_use]
    pub fn decode(encoded: u64) -> Option<Self> {
        let memory = u32::try_from(encoded & u64::from(u32::MAX))
            .ok()
            .and_then(NonZeroU32::new)
            .map(MemoryId::from_raw)?;
        let repeat = StringRepeat::decode(encoded >> Self::REPEAT_SHIFT)?;
        Some(Self { memory, repeat })
    }
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
pub struct StringCompareAccess {
    memory: MemoryId,
    repeat: StringRepeat,
}

impl StringCompareAccess {
    const REPEAT_SHIFT: u32 = 32;

    #[must_use]
    pub const fn new(memory: MemoryId, repeat: StringRepeat) -> Self {
        Self { memory, repeat }
    }

    #[must_use]
    pub const fn memory(self) -> MemoryId {
        self.memory
    }

    #[must_use]
    pub const fn repeat(self) -> StringRepeat {
        self.repeat
    }

    #[must_use]
    pub const fn encode(self) -> u64 {
        self.memory.raw().get() as u64 | ((self.repeat as u64) << Self::REPEAT_SHIFT)
    }

    #[must_use]
    pub fn decode(encoded: u64) -> Option<Self> {
        let memory = u32::try_from(encoded & u64::from(u32::MAX))
            .ok()
            .and_then(NonZeroU32::new)
            .map(MemoryId::from_raw)?;
        let repeat = StringRepeat::decode(encoded >> Self::REPEAT_SHIFT)?;
        Some(Self { memory, repeat })
    }
}

/// Width of a semantic memory access.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum AccessSize {
    Byte,
    Word,
    Dword,
    Qword,
    Vec128,
    Vec256,
}

impl AccessSize {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::Byte),
            1 => Some(Self::Word),
            2 => Some(Self::Dword),
            3 => Some(Self::Qword),
            4 => Some(Self::Vec128),
            5 => Some(Self::Vec256),
            _ => None,
        }
    }

    #[must_use]
    pub const fn bytes(self) -> u16 {
        match self {
            Self::Byte => 1,
            Self::Word => 2,
            Self::Dword => 4,
            Self::Qword => 8,
            Self::Vec128 => 16,
            Self::Vec256 => 32,
        }
    }
}

/// Alignment known while translating an access.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Alignment {
    Unknown,
    Known(u8),
}

impl Alignment {
    #[must_use]
    pub const fn encode(self) -> u64 {
        match self {
            Self::Unknown => 0,
            Self::Known(log2) => log2 as u64 + 1,
        }
    }

    #[must_use]
    pub const fn decode(raw: u64) -> Option<Self> {
        match raw {
            0 => Some(Self::Unknown),
            1..=6 => Some(Self::Known((raw - 1) as u8)),
            _ => None,
        }
    }
}

/// Fault delivery required by a memory access.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum FaultMode {
    Infallible,
    Guest,
}

/// Restart point used if a memory access faults.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum RestartMode {
    None,
    Source,
}

/// Cache allocation policy requested by a memory operation.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum CachePolicy {
    Temporal,
    NonTemporal,
}

/// Complete semantic contract for one load or store.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemoryAccess {
    size: AccessSize,
    alignment: Alignment,
    order: MemoryOrder,
    cache: CachePolicy,
    fault: FaultMode,
    restart: RestartMode,
}

impl MemoryAccess {
    pub fn temporal(
        size: AccessSize,
        alignment: Alignment,
        order: MemoryOrder,
        fault: FaultMode,
        restart: RestartMode,
    ) -> Result<Self, MemoryError> {
        Self::with_cache(
            size,
            alignment,
            order,
            CachePolicy::Temporal,
            fault,
            restart,
        )
    }

    pub fn non_temporal(
        size: AccessSize,
        alignment: Alignment,
        order: MemoryOrder,
        fault: FaultMode,
        restart: RestartMode,
    ) -> Result<Self, MemoryError> {
        Self::with_cache(
            size,
            alignment,
            order,
            CachePolicy::NonTemporal,
            fault,
            restart,
        )
    }

    fn with_cache(
        size: AccessSize,
        alignment: Alignment,
        order: MemoryOrder,
        cache: CachePolicy,
        fault: FaultMode,
        restart: RestartMode,
    ) -> Result<Self, MemoryError> {
        if matches!(fault, FaultMode::Infallible) != matches!(restart, RestartMode::None) {
            return Err(MemoryError::InvalidRestart);
        }
        if let Alignment::Known(log2) = alignment
            && log2 > 5
        {
            return Err(MemoryError::InvalidAlignment);
        }
        Ok(Self {
            size,
            alignment,
            order,
            cache,
            fault,
            restart,
        })
    }

    #[must_use]
    pub const fn size(self) -> AccessSize {
        self.size
    }

    #[must_use]
    pub const fn alignment(self) -> Alignment {
        self.alignment
    }

    #[must_use]
    pub const fn order(self) -> MemoryOrder {
        self.order
    }

    #[must_use]
    pub const fn cache(self) -> CachePolicy {
        self.cache
    }

    #[must_use]
    pub const fn fault(self) -> FaultMode {
        self.fault
    }

    #[must_use]
    pub const fn restart(self) -> RestartMode {
        self.restart
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum MemoryError {
    InvalidAlignment,
    InvalidRestart,
}
