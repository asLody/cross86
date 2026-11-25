mod alignment_checks;
mod constant_offsets;
mod dead_flags;
mod dead_state;
mod extract_bits;
mod guest_addresses;
mod signed_loads;
mod vector_zero;
mod x87_stack;

use crate::SuperBlock;

use crate::pool::BufferPool;
use crate::superblock::hints;
pub use guest_addresses::reuse_guest_addresses;
/// Canonicalizes and removes dead operations in place.
pub fn optimize(superblock: &mut SuperBlock, precise_fault_flags: bool) {
    optimize_pooled(superblock, &BufferPool::default(), precise_fault_flags)
}

/// Canonicalizes and removes dead operations, taking temporary storage from `pool`.
pub fn optimize_pooled(superblock: &mut SuperBlock, pool: &BufferPool, precise_fault_flags: bool) {
    debug_assert!(crate::verify(superblock).is_ok());
    let forward = has_only_forward_edges(superblock);
    if superblock.has_hint(hints::ALIGNMENT_CHECK) {
        alignment_checks::eliminate(superblock, pool);
    }
    if superblock.has_hint(hints::X87) {
        x87_stack::forward(superblock);
    }
    if superblock.has_hint(hints::YMM_HIGH) {
        vector_zero::forward(superblock, pool);
    }
    dead_flags::eliminate(superblock, pool, forward, precise_fault_flags);
    if superblock.has_hint(hints::AND) {
        extract_bits::combine(superblock);
    }
    if superblock.has_hint(hints::BRANCH_EXIT) {
        dead_state::eliminate(superblock, pool, forward);
    }
    if superblock.has_hint(hints::ADD_SUB) {
        constant_offsets::combine(superblock);
    }
    if superblock.has_hint(hints::SIGN_EXTEND) {
        signed_loads::combine(superblock);
    }
}

fn has_only_forward_edges(superblock: &SuperBlock) -> bool {
    superblock.blocks().all(|(block, data)| {
        let mut forward = true;
        if let Some(terminator) = data.terminator() {
            forward = terminator
                .kind()
                .edges()
                .all(|edge| edge.block().index() > block.index());
        }
        forward
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExitReason, ExitTarget, GuestMode, SuperBlockBuilder};

    #[test]
    fn forward_edge_check_rejects_loops() {
        for (self_loop, back_edge) in [(false, false), (true, false), (false, true)] {
            let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
            let entry = builder.entry();
            let next = builder.create_block().unwrap();
            let mut block = builder.block(entry).unwrap();
            let edge = block.edge(if self_loop { entry } else { next }).unwrap();
            block.jump(None, edge).unwrap();
            let mut block = builder.block(next).unwrap();
            if back_edge {
                let edge = block.edge(entry).unwrap();
                block.jump(None, edge).unwrap();
            } else {
                block
                    .exit(None, ExitReason::Direct, ExitTarget::Guest(0x1000))
                    .unwrap();
            }
            let ir = builder.finish_unchecked().unwrap();
            assert_eq!(has_only_forward_edges(&ir), !self_loop && !back_edge);
        }
    }
}
