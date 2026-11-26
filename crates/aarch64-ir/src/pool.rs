use alloc::vec::Vec;
use core::cell::RefCell;

use crate::builder::ExpressionIndexSlot;
use crate::recovery::RecoveryRange;
use crate::state::StateWriteRange;
use crate::superblock::Block;
use crate::{
    BlockId, FlagMask, FlagRecovery, GuestSource, InstId, Instruction, MemoryAccess, RecoveryValue,
    StateWrite, Value, ValueId,
};

const BUFFER_POOL_LIMIT: usize = 8;

/// Buffers recycled across IR constructions.
///
/// Compiled units are small enough that their arena allocations dominate.
/// A pool hands buffers back instead of returning them to the allocator.
///
/// `take` always yields an empty vector, because `give` clears before pooling.
/// A site that takes and resizes therefore behaves exactly as if it had built a
/// fresh vector, and a site that forgets to give one back only loses the reuse.
macro_rules! pools {
    ($(($field:ident, $take:ident, $give:ident, $ty:ty)),* $(,)?) => {
        #[derive(Debug, Default)]
        pub struct BufferPool {
            $($field: RefCell<Vec<Vec<$ty>>>,)*
            expression_slots: RefCell<Vec<(Vec<ExpressionIndexSlot>, u32)>>,
        }

        impl BufferPool {
            $(
                #[must_use]
                pub fn $take(&self) -> Vec<$ty> {
                    self.$field.borrow_mut().pop().unwrap_or_default()
                }

                pub fn $give(&self, mut buffer: Vec<$ty>) {
                    buffer.clear();
                    let mut buffers = self.$field.borrow_mut();
                    if buffers.len() < BUFFER_POOL_LIMIT {
                        buffers.push(buffer);
                    }
                }
            )*

            #[must_use]
            pub(crate) fn take_expression_slots(&self) -> (Vec<ExpressionIndexSlot>, u32) {
                self.expression_slots
                    .borrow_mut()
                    .pop()
                    .unwrap_or_else(|| (Vec::new(), 1))
            }

            pub(crate) fn give_expression_slots(
                &self,
                buffer: Vec<ExpressionIndexSlot>,
                stamp: u32,
            ) {
                if buffer.is_empty() || !buffer.len().is_power_of_two() || stamp == 0 {
                    return;
                }
                let mut buffers = self.expression_slots.borrow_mut();
                if buffers.len() < BUFFER_POOL_LIMIT {
                    buffers.push((buffer, stamp));
                }
            }

            /// Drops every pooled buffer.
            pub fn clear(&self) {
                $(self.$field.borrow_mut().clear();)*
                self.expression_slots.borrow_mut().clear();
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::{BUFFER_POOL_LIMIT, BufferPool};
    use alloc::vec::Vec;

    #[test]
    fn each_buffer_class_has_a_fixed_limit() {
        let pool = BufferPool::default();
        for _ in 0..BUFFER_POOL_LIMIT + 1 {
            pool.give_bytes(Vec::with_capacity(1));
        }
        for _ in 0..BUFFER_POOL_LIMIT {
            assert!(pool.take_bytes().capacity() >= 1);
        }
        assert_eq!(pool.take_bytes().capacity(), 0);
    }
}

pools! {
    (blocks, take_blocks, give_blocks, BlockId),
    (insts, take_insts, give_insts, InstId),
    (flag_masks, take_flag_masks, give_flag_masks, FlagMask),
    (value_slots, take_value_slots, give_value_slots, Option<ValueId>),
    (values, take_values, give_values, ValueId),
    (indices, take_indices, give_indices, u32),
    (shorts, take_shorts, give_shorts, u16),
    (bytes, take_bytes, give_bytes, u8),
    (words, take_words, give_words, usize),
    (flags, take_flags, give_flags, bool),
    (block_slots, take_block_slots, give_block_slots, Option<BlockId>),
    (ir_blocks, take_ir_blocks, give_ir_blocks, Block),
    (ir_instructions, take_ir_instructions, give_ir_instructions, Instruction),
    (ir_recoveries, take_ir_recoveries, give_ir_recoveries, Option<FlagRecovery>),
    (ir_recovery_ranges, take_ir_recovery_ranges, give_ir_recovery_ranges, RecoveryRange),
    (ir_recovery_values, take_ir_recovery_values, give_ir_recovery_values, RecoveryValue),
    (ir_exit_state_ranges, take_ir_exit_state_ranges, give_ir_exit_state_ranges, StateWriteRange),
    (ir_exit_state_writes, take_ir_exit_state_writes, give_ir_exit_state_writes, StateWrite),
    (ir_values, take_ir_values, give_ir_values, Value),
    (ir_sources, take_ir_sources, give_ir_sources, GuestSource),
    (ir_memory, take_ir_memory, give_ir_memory, MemoryAccess),
}
