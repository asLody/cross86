use alloc::vec::Vec;
use core::cell::RefCell;

use aarch64_ir::{BlockId, InstId, ValueId};

use super::allocation::{
    AllocatedOperand, AllocationMove, IndexRange, PackedLocation, SpillSlot, StaticAccess,
    StaticRegister,
};
use super::lower::control::{EdgeStub, ExitStub, Fixup};
use super::output::{
    CompiledFault, CompiledFlags, CompiledRecoveryValue, CompiledStatepoint, RecoveryImmediate,
};
use super::selection::MachineInput;

const MAX_POOLED_BYTES: usize = 128 * 1024;
const MAX_POOLED_CODE_WORDS: usize = 65_536;
const MAX_POOLED_VEC_DEPTH: usize = 4;

macro_rules! pools {
    ($(($field:ident, $take:ident, $give:ident, $ty:ty)),* $(,)?) => {
        #[derive(Debug, Default)]
        pub struct BufferPool {
            $($field: RefCell<Vec<Vec<$ty>>>,)*
            code: RefCell<Vec<u32>>,
            faults: RefCell<Vec<CompiledFault>>,
            statepoints: RefCell<Vec<CompiledStatepoint>>,
            recovery_values: RefCell<Vec<CompiledRecoveryValue>>,
            flag_recipes: RefCell<Vec<CompiledFlags>>,
            recovery_immediates: RefCell<Vec<RecoveryImmediate>>,
            source_map_entries: RefCell<Vec<u32>>,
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
                    let bytes = buffer.capacity().saturating_mul(core::mem::size_of::<$ty>());
                    if bytes == 0 || bytes > MAX_POOLED_BYTES {
                        return;
                    }
                    let mut pool = self.$field.borrow_mut();
                    if pool.len() >= MAX_POOLED_VEC_DEPTH {
                        return;
                    }
                    buffer.clear();
                    pool.push(buffer);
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
    (
        static_access_list,
        take_static_access_list,
        give_static_access_list,
        (u32, StaticAccess)
    ),
    (
        rmw_stores,
        take_rmw_stores,
        give_rmw_stores,
        (u32, u32, InstId)
    ),
    (live_ins, take_live_ins, give_live_ins, (StaticRegister, ValueId)),
    (moves, take_moves, give_moves, AllocationMove),
    (edge_stubs, take_edge_stubs, give_edge_stubs, EdgeStub),
    (exit_stubs, take_exit_stubs, give_exit_stubs, ExitStub),
    (fixups, take_fixups, give_fixups, Fixup),
}

impl BufferPool {
    pub(super) fn take_code(&self, len: usize) -> Vec<u32> {
        let mut code = core::mem::take(&mut *self.code.borrow_mut());
        if code.len() < len {
            code.resize(len, 0);
        }
        code
    }

    pub fn recycle_code(&self, code: Vec<u32>) {
        if code.capacity() <= MAX_POOLED_CODE_WORDS {
            *self.code.borrow_mut() = code;
        }
    }

    pub(super) fn take_faults(&self) -> Vec<CompiledFault> {
        let mut buf = core::mem::take(&mut *self.faults.borrow_mut());
        buf.clear();
        buf
    }

    pub(super) fn take_statepoints(&self) -> Vec<CompiledStatepoint> {
        let mut buf = core::mem::take(&mut *self.statepoints.borrow_mut());
        buf.clear();
        buf
    }

    pub(super) fn take_recovery_values(&self) -> Vec<CompiledRecoveryValue> {
        let mut buf = core::mem::take(&mut *self.recovery_values.borrow_mut());
        buf.clear();
        buf
    }

    pub(super) fn take_flag_recipes(&self) -> Vec<CompiledFlags> {
        let mut buf = core::mem::take(&mut *self.flag_recipes.borrow_mut());
        buf.clear();
        buf
    }

    pub(super) fn take_recovery_immediates(&self) -> Vec<RecoveryImmediate> {
        let mut buf = core::mem::take(&mut *self.recovery_immediates.borrow_mut());
        buf.clear();
        buf
    }

    pub(super) fn take_source_map_entries(&self) -> Vec<u32> {
        let mut buf = core::mem::take(&mut *self.source_map_entries.borrow_mut());
        buf.clear();
        buf
    }

    pub fn recycle_metadata(
        &self,
        mut faults: Vec<CompiledFault>,
        mut statepoints: Vec<CompiledStatepoint>,
        mut recovery_values: Vec<CompiledRecoveryValue>,
        mut flag_recipes: Vec<CompiledFlags>,
        mut recovery_immediates: Vec<RecoveryImmediate>,
        mut source_map_entries: Vec<u32>,
    ) {
        if faults.capacity() != 0
            && faults
                .capacity()
                .saturating_mul(core::mem::size_of::<CompiledFault>())
                <= MAX_POOLED_BYTES
        {
            faults.clear();
            *self.faults.borrow_mut() = faults;
        }
        if statepoints.capacity() != 0
            && statepoints
                .capacity()
                .saturating_mul(core::mem::size_of::<CompiledStatepoint>())
                <= MAX_POOLED_BYTES
        {
            statepoints.clear();
            *self.statepoints.borrow_mut() = statepoints;
        }
        if recovery_values.capacity() != 0
            && recovery_values
                .capacity()
                .saturating_mul(core::mem::size_of::<CompiledRecoveryValue>())
                <= MAX_POOLED_BYTES
        {
            recovery_values.clear();
            *self.recovery_values.borrow_mut() = recovery_values;
        }
        if flag_recipes.capacity() != 0
            && flag_recipes
                .capacity()
                .saturating_mul(core::mem::size_of::<CompiledFlags>())
                <= MAX_POOLED_BYTES
        {
            flag_recipes.clear();
            *self.flag_recipes.borrow_mut() = flag_recipes;
        }
        if recovery_immediates.capacity() != 0
            && recovery_immediates
                .capacity()
                .saturating_mul(core::mem::size_of::<RecoveryImmediate>())
                <= MAX_POOLED_BYTES
        {
            recovery_immediates.clear();
            *self.recovery_immediates.borrow_mut() = recovery_immediates;
        }
        if source_map_entries.capacity() != 0
            && source_map_entries
                .capacity()
                .saturating_mul(core::mem::size_of::<u32>())
                <= MAX_POOLED_BYTES
        {
            source_map_entries.clear();
            *self.source_map_entries.borrow_mut() = source_map_entries;
        }
    }

    pub fn clear(&self) {
        self.code.borrow_mut().clear();
        self.code.borrow_mut().shrink_to_fit();
        self.faults.borrow_mut().clear();
        self.faults.borrow_mut().shrink_to_fit();
        self.statepoints.borrow_mut().clear();
        self.statepoints.borrow_mut().shrink_to_fit();
        self.recovery_values.borrow_mut().clear();
        self.recovery_values.borrow_mut().shrink_to_fit();
        self.flag_recipes.borrow_mut().clear();
        self.flag_recipes.borrow_mut().shrink_to_fit();
        self.recovery_immediates.borrow_mut().clear();
        self.recovery_immediates.borrow_mut().shrink_to_fit();
        self.source_map_entries.borrow_mut().clear();
        self.source_map_entries.borrow_mut().shrink_to_fit();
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
        self.static_access_list.borrow_mut().clear();
        self.rmw_stores.borrow_mut().clear();
        self.live_ins.borrow_mut().clear();
        self.moves.borrow_mut().clear();
        self.edge_stubs.borrow_mut().clear();
        self.exit_stubs.borrow_mut().clear();
        self.fixups.borrow_mut().clear();
    }
}
