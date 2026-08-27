use aarch64_ir::MemoryOrder;
use iced_x86::{Instruction, OpKind};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum BlockEntry {
    Internal,
    Primary,
    Alternate,
}

impl BlockEntry {
    #[must_use]
    pub const fn is_entrypoint(self) -> bool {
        !matches!(self, Self::Internal)
    }
}

#[derive(Copy, Clone)]
pub struct DecodedBlock<'a> {
    instructions: &'a [Instruction],
    memory_orders: &'a [MemoryOrder],
    entry: BlockEntry,
}

pub(super) const fn is_near_branch(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
    )
}

impl<'a> DecodedBlock<'a> {
    #[must_use]
    pub const fn new(instructions: &'a [Instruction], entry: BlockEntry) -> Self {
        Self {
            instructions,
            memory_orders: &[],
            entry,
        }
    }

    #[must_use]
    pub const fn with_memory_orders(
        instructions: &'a [Instruction],
        memory_orders: &'a [MemoryOrder],
        entry: BlockEntry,
    ) -> Self {
        Self {
            instructions,
            memory_orders,
            entry,
        }
    }

    #[must_use]
    pub const fn instructions(self) -> &'a [Instruction] {
        self.instructions
    }

    #[must_use]
    pub fn memory_order(self, index: usize, fallback: MemoryOrder) -> MemoryOrder {
        self.memory_orders.get(index).copied().unwrap_or(fallback)
    }

    #[must_use]
    pub const fn is_entrypoint(self) -> bool {
        self.entry.is_entrypoint()
    }

    #[must_use]
    pub const fn is_primary(self) -> bool {
        matches!(self.entry, BlockEntry::Primary)
    }

    #[must_use]
    pub fn start(self) -> Option<u64> {
        self.instructions.first().map(Instruction::ip)
    }
}
