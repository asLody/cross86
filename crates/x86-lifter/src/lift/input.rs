use iced_x86::{Instruction, OpKind};

#[derive(Copy, Clone)]
pub struct DecodedBlock<'a> {
    instructions: &'a [Instruction],
    entrypoint: bool,
}

pub(super) const fn is_near_branch(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
    )
}

impl<'a> DecodedBlock<'a> {
    #[must_use]
    pub const fn new(instructions: &'a [Instruction], entrypoint: bool) -> Self {
        Self {
            instructions,
            entrypoint,
        }
    }

    #[must_use]
    pub const fn instructions(self) -> &'a [Instruction] {
        self.instructions
    }

    #[must_use]
    pub const fn is_entrypoint(self) -> bool {
        self.entrypoint
    }

    #[must_use]
    pub fn start(self) -> Option<u64> {
        self.instructions.first().map(Instruction::ip)
    }
}
