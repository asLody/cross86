use alloc::vec::Vec;
use core::cell::RefCell;

use aarch64_ir::{BlockId, InstId, ValueId};

use super::allocation::{
    AllocatedOperand, AllocationMove, IndexRange, PackedLocation, SpillSlot, StaticAccess,
    StaticRegister,
};
use super::lower::control::{EdgeStub, ExitStub, Fixup};
use super::selection::MachineInput;

/// Buffers recycled across compilations.
///
/// Compiling one unit allocates a few hundred short-lived vectors, and units
/// are small, so the allocator dominates compile time. A pool hands those
/// vectors back instead of returning them to the allocator.
///
/// `take` always yields an empty vector, because `give` clears before pooling.
/// A site that takes and resizes therefore behaves exactly as if it had built a
/// fresh vector, and a site that forgets to give one back only loses the reuse.
/// Pools are held behind `RefCell` so a shared reference threads through the
/// pipeline without competing with the borrows the analyses already hold.
macro_rules! pools {
    ($(($field:ident, $take:ident, $give:ident, $ty:ty)),* $(,)?) => {
        #[derive(Debug, Default)]
        pub struct BufferPool {
            $($field: RefCell<Vec<Vec<$ty>>>,)*
            code: RefCell<Vec<u32>>,
        }

        impl BufferPool {
            $(
                pub(super) fn $take(&self) -> Vec<$ty> {
                    self.$field
                        .borrow_mut()
                        .pop()
                        .unwrap_or_default()
                }

                pub(super) fn $give(&self, mut buffer: Vec<$ty>) {
                    buffer.clear();
                    self.$field.borrow_mut().push(buffer);
                }
            )*
        }
    };
}

pools! {
    (positions, take_positions, give_positions, u32),
    (bytes, take_bytes, give_bytes, u8),
    (blocks, take_blocks, give_blocks, BlockId),
    (insts, take_insts, give_insts, InstId),
    (block_ranges, take_block_ranges, give_block_ranges, (u32, u32)),
    (values, take_values, give_values, ValueId),
    (machine_inputs, take_machine_inputs, give_machine_inputs, MachineInput),
    (locations, take_locations, give_locations, PackedLocation),
    (ranges, take_ranges, give_ranges, IndexRange),
    (
        allocated_operands,
        take_allocated_operands,
        give_allocated_operands,
        AllocatedOperand
    ),
    (spill_slots, take_spill_slots, give_spill_slots, Option<SpillSlot>),
    (
        static_registers,
        take_static_registers,
        give_static_registers,
        Option<StaticRegister>
    ),
    (
        static_accesses,
        take_static_accesses,
        give_static_accesses,
        Option<StaticAccess>
    ),
    (live_ins, take_live_ins, give_live_ins, (StaticRegister, ValueId)),
    (moves, take_moves, give_moves, AllocationMove),
    (edge_stubs, take_edge_stubs, give_edge_stubs, EdgeStub),
    (exit_stubs, take_exit_stubs, give_exit_stubs, ExitStub),
    (fixups, take_fixups, give_fixups, Fixup),
}

impl BufferPool {
    /// Scratch the emitter writes machine words into.
    ///
    /// Unlike the pools above this one keeps its length rather than being
    /// cleared, because the emitter needs an initialized slice to write over.
    /// Holding the high-water length means a reuse costs neither an allocation
    /// nor a zero fill; only a unit larger than every unit before it grows it.
    pub(super) fn take_code(&self, len: usize) -> Vec<u32> {
        let mut code = core::mem::take(&mut *self.code.borrow_mut());
        if code.len() < len {
            code.resize(len, 0);
        }
        code
    }

    pub fn recycle_code(&self, code: Vec<u32>) {
        *self.code.borrow_mut() = code;
    }

    /// Drops every pooled buffer.
    ///
    /// Pools grow to the largest unit compiled so far and stay there, so a
    /// long-lived backend can release them when it no longer expects to
    /// compile.
    pub fn clear(&self) {
        self.code.borrow_mut().clear();
        self.code.borrow_mut().shrink_to_fit();
        self.positions.borrow_mut().clear();
        self.bytes.borrow_mut().clear();
        self.blocks.borrow_mut().clear();
        self.insts.borrow_mut().clear();
        self.block_ranges.borrow_mut().clear();
        self.values.borrow_mut().clear();
        self.machine_inputs.borrow_mut().clear();
        self.locations.borrow_mut().clear();
        self.ranges.borrow_mut().clear();
        self.allocated_operands.borrow_mut().clear();
        self.spill_slots.borrow_mut().clear();
        self.static_registers.borrow_mut().clear();
        self.static_accesses.borrow_mut().clear();
        self.live_ins.borrow_mut().clear();
        self.moves.borrow_mut().clear();
        self.edge_stubs.borrow_mut().clear();
        self.exit_stubs.borrow_mut().clear();
        self.fixups.borrow_mut().clear();
    }
}
