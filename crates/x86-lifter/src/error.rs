use aarch64_ir::{BuildError, MemoryError, StateSlot, Type};
use iced_x86::Code;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum LiftError {
    EmptyBlock,
    InvalidInstruction { ip: u64 },
    NonTerminalControlFlow { ip: u64, code: Code },
    SourceGap { expected: u64, actual: u64 },
    DuplicateBlock { ip: u64 },
    UnsortedBlocks,
    UnsupportedInstruction { ip: u64, code: Code },
    UnsupportedOperand { ip: u64, operand: u32 },
    UnsupportedType(Type),
    MissingTransferValue,
    StateInvariant(StateSlot),
    Build(BuildError),
    Memory(MemoryError),
}

impl LiftError {
    #[must_use]
    pub const fn ip(self) -> Option<u64> {
        match self {
            Self::InvalidInstruction { ip }
            | Self::NonTerminalControlFlow { ip, .. }
            | Self::SourceGap { actual: ip, .. }
            | Self::DuplicateBlock { ip }
            | Self::UnsupportedInstruction { ip, .. }
            | Self::UnsupportedOperand { ip, .. } => Some(ip),
            Self::EmptyBlock
            | Self::UnsortedBlocks
            | Self::UnsupportedType(_)
            | Self::MissingTransferValue
            | Self::StateInvariant(_)
            | Self::Build(_)
            | Self::Memory(_) => None,
        }
    }
}

impl From<BuildError> for LiftError {
    fn from(value: BuildError) -> Self {
        Self::Build(value)
    }
}

impl From<MemoryError> for LiftError {
    fn from(value: MemoryError) -> Self {
        Self::Memory(value)
    }
}
