use alloc::vec::Vec;
use core::cell::RefCell;

use crate::recovery::RecoveryRange;
use crate::state::StateWriteRange;
use crate::superblock::Block;
use crate::{
    BlockId, FlagMask, GuestSource, InstId, Instruction, MemoryAccess, RecoveryFlags,
    RecoveryValue, StateWrite, Value, ValueId,
};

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
        }

        impl BufferPool {
            $(
                #[must_use]
                pub fn $take(&self) -> Vec<$ty> {
                    self.$field.borrow_mut().pop().unwrap_or_default()
                }

                pub fn $give(&self, mut buffer: Vec<$ty>) {
                    buffer.clear();
                    self.$field.borrow_mut().push(buffer);
                }
            )*

            /// Drops every pooled buffer.
            pub fn clear(&self) {
                $(self.$field.borrow_mut().clear();)*
            }
        }
    };
}

pools! {
    (blocks, take_blocks, give_blocks, BlockId),
    (insts, take_insts, give_insts, InstId),
    (flag_masks, take_flag_masks, give_flag_masks, FlagMask),
    (value_slots, take_value_slots, give_value_slots, Option<ValueId>),
    (values, take_values, give_values, ValueId),
    (indices, take_indices, give_indices, u32),
    (bytes, take_bytes, give_bytes, u8),
    (words, take_words, give_words, usize),
    (flags, take_flags, give_flags, bool),
    (block_slots, take_block_slots, give_block_slots, Option<BlockId>),
    (ir_blocks, take_ir_blocks, give_ir_blocks, Block),
    (ir_instructions, take_ir_instructions, give_ir_instructions, Instruction),
    (ir_recoveries, take_ir_recoveries, give_ir_recoveries, Option<RecoveryFlags>),
    (ir_recovery_ranges, take_ir_recovery_ranges, give_ir_recovery_ranges, RecoveryRange),
    (ir_recovery_values, take_ir_recovery_values, give_ir_recovery_values, RecoveryValue),
    (ir_exit_state_ranges, take_ir_exit_state_ranges, give_ir_exit_state_ranges, StateWriteRange),
    (ir_exit_state_writes, take_ir_exit_state_writes, give_ir_exit_state_writes, StateWrite),
    (ir_values, take_ir_values, give_ir_values, Value),
    (ir_sources, take_ir_sources, give_ir_sources, GuestSource),
    (ir_memory, take_ir_memory, give_ir_memory, MemoryAccess),
}
