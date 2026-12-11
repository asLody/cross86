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
pub struct InlinedCall<'a> {
    instructions: &'a [Instruction],
    memory_orders: &'a [MemoryOrder],
}

impl<'a> InlinedCall<'a> {
    #[must_use]
    pub const fn new(instructions: &'a [Instruction], memory_orders: &'a [MemoryOrder]) -> Self {
        Self {
            instructions,
            memory_orders,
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
}

#[derive(Copy, Clone)]
pub struct DecodedBlock<'a> {
    instructions: &'a [Instruction],
    memory_orders: &'a [MemoryOrder],
    inlined_call: Option<&'a InlinedCall<'a>>,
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
            inlined_call: None,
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
            inlined_call: None,
            entry,
        }
    }

    #[must_use]
    pub const fn with_inlined_call(mut self, inlined_call: Option<&'a InlinedCall<'a>>) -> Self {
        self.inlined_call = inlined_call;
        self
    }

    #[must_use]
    pub const fn inlined_call(self) -> Option<InlinedCall<'a>> {
        match self.inlined_call {
            Some(call) => Some(*call),
            None => None,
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

    pub(super) fn has_acq_rel(&self) -> bool {
        self.memory_orders.contains(&MemoryOrder::AcqRel)
            || self
                .inlined_call
                .is_some_and(|call| call.memory_orders.contains(&MemoryOrder::AcqRel))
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
