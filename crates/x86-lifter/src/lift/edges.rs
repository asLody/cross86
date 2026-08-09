use aarch64_ir::{BlockId, ExitReason};

use super::cfg::{ExitValue, Flow, Target as CfgTarget, Transfer};

#[derive(Copy, Clone)]
pub(super) enum Destination {
    Block(BlockId),
    Exit {
        reason: ExitReason,
        value: ExitValue,
    },
}

#[derive(Copy, Clone)]
pub(super) enum Terminator {
    Jump {
        target: Destination,
        transfer: Transfer,
    },
    Branch {
        taken: Destination,
        skipped: Destination,
    },
}

pub(super) fn resolve_flow(body_blocks: &[BlockId], flow: Flow) -> Terminator {
    match flow {
        Flow::Jump { target, transfer } => Terminator::Jump {
            target: resolve_target(body_blocks, target),
            transfer,
        },
        Flow::Branch { taken, skipped } => Terminator::Branch {
            taken: resolve_target(body_blocks, taken),
            skipped: resolve_target(body_blocks, skipped),
        },
    }
}

fn resolve_target(body_blocks: &[BlockId], target: CfgTarget) -> Destination {
    match target {
        CfgTarget::Block(index) => Destination::Block(body_blocks[index]),
        CfgTarget::Exit { reason, value } => Destination::Exit { reason, value },
    }
}
