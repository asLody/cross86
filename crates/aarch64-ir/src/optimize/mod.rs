mod alignment_checks;
mod dead_flags;
mod dead_state;
mod x87_stack;

use crate::{BlockId, BranchTarget, SuperBlock, TerminatorKind};

use crate::pool::BufferPool;
/// Canonicalizes and removes dead operations in place.
pub fn optimize(
    superblock: &mut SuperBlock,
    precise_fault_flags: bool,
    defer_path_flag_stores: bool,
) {
    optimize_pooled(
        superblock,
        &BufferPool::default(),
        precise_fault_flags,
        defer_path_flag_stores,
    )
}

/// Canonicalizes and removes dead operations, taking temporary storage from `pool`.
pub fn optimize_pooled(
    superblock: &mut SuperBlock,
    pool: &BufferPool,
    precise_fault_flags: bool,
    defer_path_flag_stores: bool,
) {
    debug_assert!(crate::verify(superblock).is_ok());
    let forward = has_only_forward_edges(superblock);
    alignment_checks::eliminate(superblock, pool);
    x87_stack::forward(superblock);
    dead_flags::eliminate(
        superblock,
        pool,
        forward,
        precise_fault_flags,
        defer_path_flag_stores,
    );
    dead_state::eliminate(superblock, pool, forward);
}

fn has_only_forward_edges(superblock: &SuperBlock) -> bool {
    superblock.blocks().all(|(block, data)| {
        let mut forward = true;
        if let Some(terminator) = data.terminator() {
            visit_successors(terminator.kind(), |successor| {
                forward &= successor.index() > block.index();
            });
        }
        forward
    })
}

fn visit_successors(kind: TerminatorKind, mut visit: impl FnMut(BlockId)) {
    match kind {
        TerminatorKind::Jump(edge) => visit(edge.block()),
        TerminatorKind::Branch { taken, skipped, .. } => {
            if let BranchTarget::Block(edge) = taken {
                visit(edge.block());
            }
            if let BranchTarget::Block(edge) = skipped {
                visit(edge.block());
            }
        }
        TerminatorKind::Call { .. } | TerminatorKind::Exit { .. } => {}
    }
}
