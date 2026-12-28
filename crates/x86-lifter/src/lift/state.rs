use aarch64_ir::{
    FlagMask, GuestMode, RecoveryFlags, RecoverySource, RecoveryValue, Shift, ShiftType, SourceId,
    StateSlot, Type, ValueId, VectorConstantKind,
};
use iced_x86::Register;

use crate::LiftError;

pub(super) const FS_BASE_DIRTY: u64 = 1 << 0;
pub(super) const GS_BASE_DIRTY: u64 = 1 << 1;
use crate::gpr::{GprView, GprWrite};
use crate::lift::flags::FlagState;
use crate::lift::x87_window::{X87SlotVal, X87VirtualStack};
use crate::vector::VectorView;

use super::BlockBuilder;

#[derive(Copy, Clone)]
pub(super) struct GuestStateLayout {
    gpr_ty: Type,
    address_ty: Type,
}

impl GuestStateLayout {
    pub(super) const fn new(mode: GuestMode) -> Self {
        let (gpr_ty, address_ty) = match mode {
            GuestMode::X86 => (Type::I32, Type::Address32),
            GuestMode::X86_64 => (Type::I64, Type::Address64),
        };
        Self { gpr_ty, address_ty }
    }

    const fn type_of(self, slot: StateSlot) -> Type {
        match slot {
            StateSlot::Gpr(_) => self.gpr_ty,
            StateSlot::Vector(_) | StateSlot::YmmHigh(_) => Type::V128,
            StateSlot::Flags => Type::Flags,
            StateSlot::Mxcsr => Type::I32,
            StateSlot::X87Control
            | StateSlot::Es
            | StateSlot::Cs
            | StateSlot::Ss
            | StateSlot::Ds
            | StateSlot::Fs
            | StateSlot::Gs => Type::I16,
            StateSlot::FsBase | StateSlot::GsBase | StateSlot::InstructionPointer => {
                self.address_ty
            }
            StateSlot::SegmentBaseDirty | StateSlot::DirectionFlag => Type::I8,
            StateSlot::DirectionStep => Type::I32,
            StateSlot::RflagsSystem => Type::I64,
            StateSlot::X87Slot(_) => Type::F64,
            StateSlot::X87Ext80Slot(_) => Type::V128,
            StateSlot::X87Meta => Type::I64,
        }
    }
}

type SibCacheEntry = (ValueId, ValueId, u8, ValueId, u32);

pub(super) struct GuestState {
    layout: GuestStateLayout,
    source: Option<SourceId>,
    dirty: u64,
    gprs_mask: u16,
    subregisters_mask: u16,
    value_homes_mask: u32,
    vectors_mask: u16,
    ymm_high_mask: u16,
    vector_constants_mask: u16,
    pending: [Option<ValueId>; StateSlot::COUNT],
    gprs: [Option<ValueId>; 16],
    value_homes: [Option<(ValueId, u8)>; 32],
    subregisters: [[Option<ValueId>; 4]; 16],
    written_subregisters: u64,
    vectors: [Option<ValueId>; 16],
    ymm_high: [Option<ValueId>; 16],
    ymm_high_known_zero: u16,
    stack_derived: u16,
    zero_vector: Option<ValueId>,
    vector_constants: [Option<ValueId>; VectorConstantKind::COUNT],
    flags: FlagState,
    mxcsr: Option<ValueId>,
    x87_control: Option<ValueId>,
    previous_x87_status: Option<ValueId>,
    next_x87_status: Option<ValueId>,
    fs_base: Option<ValueId>,
    gs_base: Option<ValueId>,
    direction_flag: Option<ValueId>,
    direction_step: Option<ValueId>,
    rflags_system: Option<ValueId>,
    sib_cache: [Option<SibCacheEntry>; 2],
    sib_cursor: u8,
    sib_epoch: u32,
    x87_stack: X87VirtualStack,
}

impl GuestState {
    pub(super) const fn new(layout: GuestStateLayout, flags: FlagState) -> Self {
        Self {
            layout,
            source: None,
            dirty: 0,
            gprs_mask: 0,
            subregisters_mask: 0,
            value_homes_mask: 0,
            vectors_mask: 0,
            ymm_high_mask: 0,
            vector_constants_mask: 0,
            pending: [None; StateSlot::COUNT],
            gprs: [None; 16],
            value_homes: [None; 32],
            subregisters: [[None; 4]; 16],
            written_subregisters: 0,
            vectors: [None; 16],
            ymm_high: [None; 16],
            ymm_high_known_zero: 0,
            stack_derived: 1_u16 << 4,
            zero_vector: None,
            vector_constants: [None; VectorConstantKind::COUNT],
            flags,
            mxcsr: None,
            x87_control: None,
            previous_x87_status: None,
            next_x87_status: None,
            fs_base: None,
            gs_base: None,
            direction_flag: None,
            direction_step: None,
            rflags_system: None,
            sib_cache: [None; 2],
            sib_cursor: 0,
            sib_epoch: 0,
            x87_stack: X87VirtualStack::new(),
        }
    }

    pub(super) fn set_flags(&mut self, flags: FlagState) {
        self.flags = flags;
    }

    pub(super) fn reset(&mut self, flags: FlagState) {
        while self.dirty != 0 {
            let index = self.dirty.trailing_zeros() as usize;
            self.dirty &= self.dirty - 1;
            self.pending[index] = None;
        }
        while self.gprs_mask != 0 {
            let index = self.gprs_mask.trailing_zeros() as usize;
            self.gprs_mask &= self.gprs_mask - 1;
            self.gprs[index] = None;
        }
        while self.subregisters_mask != 0 {
            let index = self.subregisters_mask.trailing_zeros() as usize;
            self.subregisters_mask &= self.subregisters_mask - 1;
            self.subregisters[index] = [None; 4];
        }
        while self.value_homes_mask != 0 {
            let index = self.value_homes_mask.trailing_zeros() as usize;
            self.value_homes_mask &= self.value_homes_mask - 1;
            self.value_homes[index] = None;
        }
        while self.vectors_mask != 0 {
            let index = self.vectors_mask.trailing_zeros() as usize;
            self.vectors_mask &= self.vectors_mask - 1;
            self.vectors[index] = None;
        }
        while self.ymm_high_mask != 0 {
            let index = self.ymm_high_mask.trailing_zeros() as usize;
            self.ymm_high_mask &= self.ymm_high_mask - 1;
            self.ymm_high[index] = None;
        }
        while self.vector_constants_mask != 0 {
            let index = self.vector_constants_mask.trailing_zeros() as usize;
            self.vector_constants_mask &= self.vector_constants_mask - 1;
            self.vector_constants[index] = None;
        }
        self.source = None;
        self.written_subregisters = 0;
        self.ymm_high_known_zero = 0;
        self.stack_derived = 1_u16 << 4;
        self.zero_vector = None;
        self.flags = flags;
        self.mxcsr = None;
        self.x87_control = None;
        self.previous_x87_status = None;
        self.next_x87_status = None;
        self.fs_base = None;
        self.gs_base = None;
        self.direction_flag = None;
        self.direction_step = None;
        self.rflags_system = None;
        self.sib_cache = [None; 2];
        self.sib_cursor = 0;
        self.sib_epoch = 0;
        self.x87_stack.reset();
        #[cfg(debug_assertions)]
        {
            debug_assert!(self.pending.iter().all(Option::is_none));
            debug_assert!(self.gprs.iter().all(Option::is_none));
            debug_assert!(
                self.subregisters
                    .iter()
                    .all(|slots| slots.iter().all(Option::is_none))
            );
            debug_assert!(self.value_homes.iter().all(Option::is_none));
            debug_assert!(self.vectors.iter().all(Option::is_none));
            debug_assert!(self.ymm_high.iter().all(Option::is_none));
            debug_assert!(self.vector_constants.iter().all(Option::is_none));
        }
    }

    pub(super) fn begin_instruction(&mut self, source: SourceId) {
        self.source = Some(source);
        self.previous_x87_status = self.next_x87_status.take();
    }

    pub(super) const fn flags_mut(&mut self) -> &mut FlagState {
        &mut self.flags
    }

    pub(super) const fn x87_stack(&self) -> &X87VirtualStack {
        &self.x87_stack
    }

    pub(super) const fn x87_stack_mut(&mut self) -> &mut X87VirtualStack {
        &mut self.x87_stack
    }

    pub(super) fn commit_x87(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
    ) -> Result<(), LiftError> {
        self.x87_stack.commit(block, source)
    }

    pub(super) const fn stack_derived_mask(&self) -> u16 {
        self.stack_derived
    }

    pub(super) fn seed_stack_derived(&mut self, mask: u16) {
        self.stack_derived = mask | (1_u16 << 4);
    }

    pub(super) const fn is_stack_derived(&self, index: u8) -> bool {
        self.stack_derived & (1_u16 << index) != 0
    }

    pub(super) fn mark_stack_derived(&mut self, index: u8) {
        self.stack_derived |= 1_u16 << index;
    }

    pub(super) fn edge_flags(&self, block: &BlockBuilder<'_>) -> Option<FlagState> {
        let recovery = match self.flags.recovery_recipe() {
            RecoveryFlags::Arithmetic {
                operation,
                result,
                rhs,
                bits,
                preserve,
                ..
            } => {
                if preserve != FlagMask::NONE {
                    return None;
                }
                let [lhs, defined_rhs] = block.defining_operands(result)? else {
                    return None;
                };
                if *defined_rhs != rhs {
                    return None;
                }
                RecoveryFlags::ArithmeticOperands {
                    operation,
                    lhs: self.recovery_source(block, *lhs)?,
                    rhs: self.recovery_source(block, rhs)?,
                    bits,
                }
            }
            RecoveryFlags::ArithmeticOperands {
                operation,
                lhs,
                rhs,
                bits,
            } => RecoveryFlags::ArithmeticOperands {
                operation,
                lhs: self.edge_recovery_source(block, lhs)?,
                rhs: self.edge_recovery_source(block, rhs)?,
                bits,
            },
            _ => return None,
        };
        Some(self.flags.with_recovery(recovery))
    }

    fn edge_recovery_source(
        &self,
        block: &BlockBuilder<'_>,
        source: RecoverySource,
    ) -> Option<RecoverySource> {
        match source {
            RecoverySource::Value(value) => self.recovery_source(block, value),
            RecoverySource::State(_) | RecoverySource::Immediate { .. } => Some(source),
        }
    }

    fn recovery_source(&self, block: &BlockBuilder<'_>, value: ValueId) -> Option<RecoverySource> {
        if let Some(index) = self
            .gprs
            .iter()
            .position(|&candidate| candidate == Some(value))
        {
            return Some(RecoverySource::state(StateSlot::Gpr(index as u8)));
        }
        if let Some(index) = self.subregisters.iter().position(|views| {
            views[0] == Some(value) || views[2] == Some(value) || views[3] == Some(value)
        }) {
            return Some(RecoverySource::state(StateSlot::Gpr(index as u8)));
        }
        Some(RecoverySource::immediate(
            block.immediate_value(value)?,
            block.value_type(value)?,
        ))
    }

    fn write_state(
        &mut self,
        block: &mut BlockBuilder<'_>,
        slot: StateSlot,
        value: ValueId,
    ) -> Result<(), LiftError> {
        self.source.ok_or(LiftError::StateInvariant(slot))?;
        block.mark_state_bound(value)?;
        self.dirty |= 1_u64 << slot.index();
        self.pending[slot.index()] = Some(value);
        Ok(())
    }

    pub(super) fn flush(&mut self, block: &mut BlockBuilder<'_>) -> Result<(), LiftError> {
        if self.x87_stack.is_active() {
            let source = self
                .source
                .ok_or(LiftError::StateInvariant(StateSlot::InstructionPointer))?;
            self.x87_stack.commit(block, source)?;
        }
        self.flush_mask(block, self.dirty)
    }

    pub(super) fn flush_rsp(&mut self, block: &mut BlockBuilder<'_>) -> Result<(), LiftError> {
        self.flush_mask(block, self.dirty & (1_u64 << StateSlot::Gpr(4).index()))
    }

    pub(super) fn set_empty_statepoint(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
    ) -> Result<(), LiftError> {
        let flags = aarch64_ir::FlagRecovery::new(
            RecoveryFlags::Native {
                carry_inverted: false,
            },
            false,
        );
        if self.x87_stack.needs_recovery() {
            let x87_dirty_mask = self.x87_stack.dirty_value_mask();
            let x87_values = *self.x87_stack.values();
            let meta = self.x87_stack.commit_meta_op();
            let x87_meta = (!meta.is_noop()).then_some(meta.encode_u64());
            struct X87OnlyRecovery {
                x87_dirty_mask: u8,
                x87_values: [Option<X87SlotVal>; 8],
                x87_meta: Option<u64>,
            }
            impl Iterator for X87OnlyRecovery {
                type Item = RecoveryValue;

                #[inline]
                fn next(&mut self) -> Option<RecoveryValue> {
                    while self.x87_dirty_mask != 0 {
                        let rel = self.x87_dirty_mask.trailing_zeros() as u8;
                        self.x87_dirty_mask &= self.x87_dirty_mask - 1;
                        if let Some(slot) = self.x87_values[rel as usize] {
                            return Some(match slot {
                                X87SlotVal::F64 { value, .. } => {
                                    RecoveryValue::new(StateSlot::X87Slot(rel), value)
                                }
                                X87SlotVal::Ext80(value) => {
                                    RecoveryValue::new(StateSlot::X87Ext80Slot(rel), value)
                                }
                            });
                        }
                    }
                    self.x87_meta.take().map(|encoded| {
                        RecoveryValue::from_immediate(StateSlot::X87Meta, encoded, Type::I64)
                    })
                }
            }
            block.set_statepoint(
                source,
                flags,
                X87OnlyRecovery {
                    x87_dirty_mask,
                    x87_values,
                    x87_meta,
                },
            )?;
        } else {
            block.set_statepoint(source, flags, core::iter::empty())?;
        }
        Ok(())
    }

    pub(super) fn set_statepoint(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
    ) -> Result<(), LiftError> {
        let mut dirty = self.dirty;
        let x87_needs = self.x87_stack.needs_recovery();
        if dirty == 0 && !x87_needs {
            let flags = self.flags.recovery();
            block.set_statepoint(source, flags, core::iter::empty())?;
            return Ok(());
        }
        let mut gpr_sources = [0_u8; 16];
        let mut gpr_alias_mask = 0_u16;
        let mut ymm_high_mask = 0_u16;
        while dirty != 0 {
            let index = dirty.trailing_zeros() as usize;
            let bit = 1_u64 << index;
            dirty &= !bit;
            if index < 16
                && let Some(src) = self.clean_gpr_alias(index)
            {
                gpr_sources[index] = src;
                gpr_alias_mask |= 1_u16 << index;
            } else if (32..48).contains(&index) {
                ymm_high_mask |= 1_u16 << (index - 32);
            } else {
                self.flush_slot(block, index)?;
            }
        }
        let flags = self.flags.recovery();
        if (gpr_alias_mask | ymm_high_mask) != 0 || x87_needs {
            let x87_dirty_mask = if x87_needs {
                self.x87_stack.dirty_value_mask()
            } else {
                0
            };
            let x87_values = if x87_needs {
                *self.x87_stack.values()
            } else {
                [None; 8]
            };
            let x87_meta = if x87_needs {
                let meta = self.x87_stack.commit_meta_op();
                (!meta.is_noop()).then_some(meta.encode_u64())
            } else {
                None
            };
            struct StatepointRecovery<'a> {
                gpr_alias_mask: u16,
                ymm_high_mask: u16,
                gpr_sources: [u8; 16],
                pending: &'a [Option<ValueId>],
                x87_dirty_mask: u8,
                x87_values: [Option<X87SlotVal>; 8],
                x87_meta: Option<u64>,
            }
            impl Iterator for StatepointRecovery<'_> {
                type Item = RecoveryValue;

                #[inline]
                fn next(&mut self) -> Option<RecoveryValue> {
                    if self.gpr_alias_mask != 0 {
                        let index = self.gpr_alias_mask.trailing_zeros() as usize;
                        self.gpr_alias_mask &= self.gpr_alias_mask - 1;
                        return Some(RecoveryValue::from_state(
                            StateSlot::Gpr(index as u8),
                            StateSlot::Gpr(self.gpr_sources[index]),
                        ));
                    }
                    while self.ymm_high_mask != 0 {
                        let index = self.ymm_high_mask.trailing_zeros() as usize;
                        self.ymm_high_mask &= self.ymm_high_mask - 1;
                        if let Some(value) = self.pending[32 + index] {
                            return Some(RecoveryValue::new(
                                StateSlot::YmmHigh(index as u8),
                                value,
                            ));
                        }
                    }
                    while self.x87_dirty_mask != 0 {
                        let rel = self.x87_dirty_mask.trailing_zeros() as u8;
                        self.x87_dirty_mask &= self.x87_dirty_mask - 1;
                        if let Some(slot) = self.x87_values[rel as usize] {
                            return Some(match slot {
                                X87SlotVal::F64 { value, .. } => {
                                    RecoveryValue::new(StateSlot::X87Slot(rel), value)
                                }
                                X87SlotVal::Ext80(value) => {
                                    RecoveryValue::new(StateSlot::X87Ext80Slot(rel), value)
                                }
                            });
                        }
                    }
                    self.x87_meta.take().map(|encoded| {
                        RecoveryValue::from_immediate(StateSlot::X87Meta, encoded, Type::I64)
                    })
                }
            }
            let values = StatepointRecovery {
                gpr_alias_mask,
                ymm_high_mask,
                gpr_sources,
                pending: &self.pending,
                x87_dirty_mask,
                x87_values,
                x87_meta,
            };
            block.set_statepoint(source, flags, values)?;
        } else {
            block.set_statepoint(source, flags, core::iter::empty())?;
        }
        Ok(())
    }

    fn clean_gpr_alias(&mut self, index: usize) -> Option<u8> {
        let value = self.pending[index]?;
        let source = self.value_home(value)?;
        let valid = usize::from(source) != index
            && self.dirty & (1_u64 << source) == 0
            && self.gprs[usize::from(source)] == Some(value);
        if valid {
            Some(source)
        } else {
            self.forget_home(value);
            None
        }
    }

    fn flush_mask(&mut self, block: &mut BlockBuilder<'_>, mut mask: u64) -> Result<(), LiftError> {
        while mask != 0 {
            let index = mask.trailing_zeros() as usize;
            mask &= !(1_u64 << index);
            self.flush_slot(block, index)?;
        }
        Ok(())
    }

    fn flush_slot(&mut self, block: &mut BlockBuilder<'_>, index: usize) -> Result<(), LiftError> {
        let source = self
            .source
            .ok_or(LiftError::StateInvariant(StateSlot::InstructionPointer))?;
        self.dirty &= !(1_u64 << index);
        let value = self.pending[index]
            .take()
            .unwrap_or_else(|| unreachable!("dirty state has a pending value"));
        let slot = StateSlot::from_index(index)
            .unwrap_or_else(|| unreachable!("pending state index is valid"));
        block.write_state(source, value, slot)?;
        if let StateSlot::Gpr(index) = slot {
            self.remember_home(value, index);
        }
        Ok(())
    }

    fn read_state(
        &mut self,
        block: &mut BlockBuilder<'_>,
        slot: StateSlot,
    ) -> Result<ValueId, LiftError> {
        let source = self.source.ok_or(LiftError::StateInvariant(slot))?;
        let value = block.read_state(source, self.layout.type_of(slot), slot)?;
        Ok(value)
    }

    pub(super) fn read_gpr(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        view: GprView,
    ) -> Result<ValueId, LiftError> {
        let full = self.full_gpr(block, source, view)?;
        if view.ty() == view.state_ty() {
            return Ok(full);
        }
        let Some(subregister) = view.subregister() else {
            return Err(LiftError::StateInvariant(StateSlot::Gpr(view.index())));
        };
        let index = usize::from(view.index());
        let written = 1_u64 << (index * 4 + subregister);
        if self.written_subregisters & written == 0
            && let Some(value) = self.subregisters[index][subregister]
        {
            return Ok(value);
        }
        let value = if view.high_byte() {
            block.extract(source, full, view.ty(), 1)?
        } else {
            block.register_view(full, view.ty())?
        };
        self.subregisters[index][subregister] = Some(value);
        self.subregisters_mask |= 1 << index;
        self.written_subregisters &= !written;
        Ok(value)
    }

    pub(super) fn read_recent_gpr_write(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        view: GprView,
    ) -> Result<ValueId, LiftError> {
        if let Some(subregister) = view.subregister() {
            let index = usize::from(view.index());
            let written = 1_u64 << (index * 4 + subregister);
            if self.written_subregisters & written != 0
                && let Some(value) = self.subregisters[index][subregister]
            {
                return block.register_view(value, view.ty()).map_err(Into::into);
            }
        }
        self.read_gpr(block, source, view)
    }

    #[must_use]
    pub(super) fn current_gpr(&self, index: usize) -> Option<ValueId> {
        self.gprs[index]
    }

    #[must_use]
    pub(super) fn is_rsp_dirty(&self) -> bool {
        (self.dirty & (1_u64 << StateSlot::Gpr(4).index())) != 0
    }

    pub(super) fn advance_sib_epoch(&mut self) {
        self.sib_epoch = self.sib_epoch.wrapping_add(1);
    }

    pub(super) fn sib_address(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        base: ValueId,
        index: ValueId,
        scale: u32,
    ) -> Result<ValueId, LiftError> {
        let shift = scale.trailing_zeros() as u8;
        let epoch = self.sib_epoch;
        for entry in self.sib_cache.iter().flatten() {
            if epoch.wrapping_sub(entry.4) <= 3
                && entry.2 == shift
                && ((entry.0 == base && entry.1 == index)
                    || (shift == 0 && entry.0 == index && entry.1 == base))
            {
                return Ok(entry.3);
            }
        }
        let sum = if shift == 0 {
            block.add(source, base, index, Type::I64)?
        } else {
            let s = Shift::new(ShiftType::Lsl, shift)
                .unwrap_or_else(|| unreachable!("x86 address scales fit AArch64 shifts"));
            block.add_shift(source, base, index, Type::I64, s)?
        };
        let slot = (self.sib_cursor as usize) & 1;
        self.sib_cache[slot] = Some((base, index, shift, sum, epoch));
        self.sib_cursor = self.sib_cursor.wrapping_add(1);
        Ok(sum)
    }

    pub(super) fn write_gpr(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        view: GprView,
        value: ValueId,
    ) -> Result<(), LiftError> {
        let cached = view.subregister().map(|subregister| (subregister, value));
        let full = match view.write() {
            GprWrite::Replace => value,
            GprWrite::ZeroExtend if block.is_zero_extended(value) => {
                block.register_view(value, view.state_ty())?
            }
            GprWrite::ZeroExtend => block.zero_extend(source, value, view.state_ty())?,
            GprWrite::Insert(index) => {
                if index == 0 {
                    let full = self.full_gpr(block, source, view)?;
                    if block.is_known_zero(full) {
                        if block.is_zero_extended(value) {
                            block.register_view(value, view.state_ty())?
                        } else {
                            block.zero_extend(source, value, view.state_ty())?
                        }
                    } else {
                        block.insert(source, full, value, view.state_ty(), u64::from(index))?
                    }
                } else {
                    let full = self.full_gpr(block, source, view)?;
                    block.insert(source, full, value, view.state_ty(), u64::from(index))?
                }
            }
        };
        self.commit_gpr(block, source, view, full)?;
        if let Some((subregister, value)) = cached {
            let index = usize::from(view.index());
            self.subregisters[index][subregister] = Some(value);
            self.subregisters_mask |= 1 << index;
            self.written_subregisters |= 1_u64 << (index * 4 + subregister);
        }
        Ok(())
    }

    pub(super) fn write_gpr_if(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        view: GprView,
        condition: ValueId,
        value: ValueId,
    ) -> Result<(), LiftError> {
        let previous = self.full_gpr(block, source, view)?;
        let written = match view.write() {
            GprWrite::Replace => value,
            GprWrite::ZeroExtend if block.is_zero_extended(value) => {
                block.register_view(value, view.state_ty())?
            }
            GprWrite::ZeroExtend => block.zero_extend(source, value, view.state_ty())?,
            GprWrite::Insert(index) => {
                block.insert(source, previous, value, view.state_ty(), u64::from(index))?
            }
        };
        let value = block.select(source, condition, written, previous, view.state_ty())?;
        self.commit_gpr(block, source, view, value)
    }

    fn commit_gpr(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        view: GprView,
        value: ValueId,
    ) -> Result<(), LiftError> {
        if self.flags.uses_gpr(view.index()) {
            let previous = self.full_gpr(block, source, view.full())?;
            self.flags.capture_gpr(view.index(), previous);
        }
        let index = view.index() as usize;
        let sub_bit = 1_u16 << index;
        if self.subregisters_mask & sub_bit != 0 {
            self.subregisters[index] = [None; 4];
            self.subregisters_mask &= !sub_bit;
            self.written_subregisters &= !(0xf_u64 << (index * 4));
        }
        self.gprs[index] = Some(value);
        self.gprs_mask |= sub_bit;
        if view.index() != 4 {
            self.stack_derived &= !sub_bit;
        }
        self.write_state(block, StateSlot::Gpr(view.index()), value)
    }

    fn value_home(&self, value: ValueId) -> Option<u8> {
        self.value_homes[value.index() & (self.value_homes.len() - 1)]
            .filter(|&(candidate, _)| candidate == value)
            .map(|(_, home)| home)
    }

    fn remember_home(&mut self, value: ValueId, home: u8) {
        let index = value.index() & (self.value_homes.len() - 1);
        self.value_homes[index] = Some((value, home));
        self.value_homes_mask |= 1_u32 << index;
    }

    fn forget_home(&mut self, value: ValueId) {
        let index = value.index() & (self.value_homes.len() - 1);
        if self.value_homes[index].is_some_and(|(candidate, _)| candidate == value) {
            self.value_homes[index] = None;
        }
    }

    fn full_gpr(
        &mut self,
        block: &mut BlockBuilder<'_>,
        _source: SourceId,
        view: GprView,
    ) -> Result<ValueId, LiftError> {
        let index = view.index() as usize;
        if let Some(value) = self.gprs[index] {
            return Ok(value);
        }
        let value = self.read_state(block, StateSlot::Gpr(view.index()))?;
        self.gprs[index] = Some(value);
        self.gprs_mask |= 1_u16 << index;
        self.remember_home(value, view.index());
        Ok(value)
    }

    pub(super) fn read_vector(
        &mut self,
        block: &mut BlockBuilder<'_>,
        view: VectorView,
    ) -> Result<ValueId, LiftError> {
        let index = view.index() as usize;
        if let Some(value) = self.vectors[index] {
            return Ok(value);
        }
        let value = self.read_state(block, StateSlot::Vector(view.index()))?;
        self.vectors[index] = Some(value);
        self.vectors_mask |= 1_u16 << index;
        Ok(value)
    }

    pub(super) fn write_vector(
        &mut self,
        block: &mut BlockBuilder<'_>,
        view: VectorView,
        value: ValueId,
    ) -> Result<(), LiftError> {
        let index = view.index() as usize;
        self.vectors[index] = Some(value);
        self.vectors_mask |= 1_u16 << index;
        self.write_state(block, StateSlot::Vector(view.index()), value)
    }

    pub(super) fn write_ymm_high(
        &mut self,
        block: &mut BlockBuilder<'_>,
        view: VectorView,
        value: ValueId,
    ) -> Result<(), LiftError> {
        let index = view.index() as usize;
        if self.ymm_high[index] == Some(value) {
            return Ok(());
        }
        if self.ymm_high_is_zero(index) && self.zero_vector == Some(value) {
            self.ymm_high[index] = Some(value);
            self.ymm_high_mask |= 1_u16 << index;
            return Ok(());
        }
        self.ymm_high[index] = Some(value);
        self.ymm_high_mask |= 1_u16 << index;
        if self.zero_vector == Some(value) {
            self.ymm_high_known_zero |= 1 << index;
        } else {
            self.ymm_high_known_zero &= !(1 << index);
        }
        self.write_state(block, StateSlot::YmmHigh(view.index()), value)
    }

    pub(super) fn read_ymm_high(
        &mut self,
        block: &mut BlockBuilder<'_>,
        view: VectorView,
    ) -> Result<ValueId, LiftError> {
        let index = view.index() as usize;
        if let Some(value) = self.ymm_high[index] {
            return Ok(value);
        }
        if self.ymm_high_is_zero(index) {
            let source = self
                .source
                .ok_or(LiftError::StateInvariant(StateSlot::YmmHigh(view.index())))?;
            let value = self.zero_vector(block, source)?;
            self.ymm_high[index] = Some(value);
            self.ymm_high_mask |= 1_u16 << index;
            return Ok(value);
        }
        let value = self.read_state(block, StateSlot::YmmHigh(view.index()))?;
        self.ymm_high[index] = Some(value);
        self.ymm_high_mask |= 1_u16 << index;
        Ok(value)
    }

    pub(super) fn zero_ymm_high(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        view: VectorView,
    ) -> Result<(), LiftError> {
        if self.ymm_high_is_zero(view.index() as usize) {
            return Ok(());
        }
        let zero = self.zero_vector(block, source)?;
        self.write_ymm_high(block, view, zero)
    }

    pub(super) fn write_zero_ymm_high(
        &mut self,
        block: &mut BlockBuilder<'_>,
        view: VectorView,
        zero: ValueId,
    ) -> Result<(), LiftError> {
        let index = view.index() as usize;
        if self.ymm_high_is_zero(index) {
            return Ok(());
        }
        self.ymm_high[index] = Some(zero);
        self.ymm_high_mask |= 1_u16 << index;
        self.ymm_high_known_zero |= 1 << index;
        self.write_state(block, StateSlot::YmmHigh(view.index()), zero)
    }

    /// Marks YMM high halves as already zero in context without publishing.
    ///
    /// Used when a unique forward predecessor flushed those zeros, so this
    /// block must not store them again.
    pub(super) fn seed_ymm_high_zeros(&mut self, mask: u16) {
        self.ymm_high_known_zero |= mask;
    }

    #[must_use]
    pub(super) fn ymm_high_zero_mask(&self) -> u16 {
        let mut mask = self.ymm_high_known_zero;
        if let Some(zero) = self.zero_vector {
            for (index, &entry) in self.ymm_high.iter().enumerate() {
                if entry == Some(zero) {
                    mask |= 1 << index;
                }
            }
        }
        mask
    }

    #[must_use]
    fn ymm_high_is_zero(&self, index: usize) -> bool {
        self.ymm_high_known_zero & (1 << index) != 0
            || self
                .zero_vector
                .is_some_and(|zero| self.ymm_high[index] == Some(zero))
    }

    pub(super) fn zero_vector(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
    ) -> Result<ValueId, LiftError> {
        Ok(match self.zero_vector {
            Some(zero) => zero,
            None => {
                let zero = block.vector_zero(source, Type::V128)?;
                self.zero_vector = Some(zero);
                zero
            }
        })
    }

    pub(super) fn vector_constant(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        kind: VectorConstantKind,
    ) -> Result<ValueId, LiftError> {
        let kind_index = kind.index();
        let slot = &mut self.vector_constants[kind_index];
        Ok(match *slot {
            Some(value) => value,
            None => {
                let value = block.vector_constant(source, kind)?;
                *slot = Some(value);
                self.vector_constants_mask |= 1_u16 << kind_index;
                value
            }
        })
    }

    pub(super) fn clear_ymm_highs(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        count: usize,
    ) -> Result<(), LiftError> {
        let zero = self.zero_vector(block, source)?;
        for index in 0..count {
            self.ymm_high_mask |= 1_u16 << index;
            if self.ymm_high_is_zero(index) {
                self.ymm_high[index] = Some(zero);
                continue;
            }
            self.ymm_high[index] = Some(zero);
            self.ymm_high_known_zero |= 1 << index;
            self.write_state(block, StateSlot::YmmHigh(index as u8), zero)?;
        }
        Ok(())
    }

    pub(super) fn clear_vectors(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        count: usize,
    ) -> Result<(), LiftError> {
        let zero = self.zero_vector(block, source)?;
        for index in 0..count {
            let bit = 1_u16 << index;
            if self.vectors[index] != Some(zero) {
                self.vectors[index] = Some(zero);
                self.vectors_mask |= bit;
                self.write_state(block, StateSlot::Vector(index as u8), zero)?;
            }
            self.ymm_high_mask |= bit;
            if self.ymm_high_is_zero(index) {
                self.ymm_high[index] = Some(zero);
            } else {
                self.ymm_high[index] = Some(zero);
                self.ymm_high_known_zero |= bit;
                self.write_state(block, StateSlot::YmmHigh(index as u8), zero)?;
            }
        }
        Ok(())
    }

    pub(super) fn x87_control(
        &mut self,
        block: &mut BlockBuilder<'_>,
    ) -> Result<ValueId, LiftError> {
        if let Some(control) = self.x87_control {
            return Ok(control);
        }
        let control = self.read_state(block, StateSlot::X87Control)?;
        self.x87_control = Some(control);
        Ok(control)
    }

    pub(super) fn remember_x87_status(&mut self, status: ValueId) {
        self.next_x87_status = Some(status);
    }

    pub(super) fn take_previous_x87_status(&mut self) -> Option<ValueId> {
        self.previous_x87_status.take()
    }

    pub(super) fn mxcsr(&mut self, block: &mut BlockBuilder<'_>) -> Result<ValueId, LiftError> {
        if let Some(mxcsr) = self.mxcsr {
            return Ok(mxcsr);
        }
        let mxcsr = self.read_state(block, StateSlot::Mxcsr)?;
        self.mxcsr = Some(mxcsr);
        Ok(mxcsr)
    }

    pub(super) fn direction_step(
        &mut self,
        block: &mut BlockBuilder<'_>,
    ) -> Result<ValueId, LiftError> {
        if let Some(step) = self.direction_step {
            return Ok(step);
        }
        let step = self.read_state(block, StateSlot::DirectionStep)?;
        self.direction_step = Some(step);
        Ok(step)
    }

    pub(super) fn direction_flag(
        &mut self,
        block: &mut BlockBuilder<'_>,
    ) -> Result<ValueId, LiftError> {
        if let Some(direction) = self.direction_flag {
            return Ok(direction);
        }
        let direction = self.read_state(block, StateSlot::DirectionFlag)?;
        self.direction_flag = Some(direction);
        Ok(direction)
    }

    pub(super) fn rflags_system(
        &mut self,
        block: &mut BlockBuilder<'_>,
    ) -> Result<ValueId, LiftError> {
        if let Some(system) = self.rflags_system {
            return Ok(system);
        }
        let system = self.read_state(block, StateSlot::RflagsSystem)?;
        self.rflags_system = Some(system);
        Ok(system)
    }

    pub(super) fn segment_base(
        &mut self,
        block: &mut BlockBuilder<'_>,
        _source: SourceId,
        slot: StateSlot,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        let cached = match slot {
            StateSlot::FsBase => self.fs_base,
            StateSlot::GsBase => self.gs_base,
            _ => return Err(LiftError::StateInvariant(slot)),
        };
        if let Some(value) = cached {
            return Ok(value);
        }
        if ty != self.layout.address_ty {
            return Err(LiftError::StateInvariant(slot));
        }
        let value = self.read_state(block, slot)?;
        match slot {
            StateSlot::FsBase => self.fs_base = Some(value),
            StateSlot::GsBase => self.gs_base = Some(value),
            _ => unreachable!("segment slot was checked above"),
        }
        Ok(value)
    }

    pub(super) fn set_committed_x87_control(&mut self, control: ValueId) {
        let index = StateSlot::X87Control.index();
        self.x87_control = Some(control);
        self.dirty &= !(1_u64 << index);
        self.pending[index] = None;
    }

    pub(super) fn set_segment_base(
        &mut self,
        block: &mut BlockBuilder<'_>,
        slot: StateSlot,
        value: ValueId,
    ) -> Result<(), LiftError> {
        match slot {
            StateSlot::FsBase => self.fs_base = Some(value),
            StateSlot::GsBase => self.gs_base = Some(value),
            _ => return Err(LiftError::StateInvariant(slot)),
        }
        self.write_state(block, slot, value)
    }

    pub(super) fn segment_selector(
        &mut self,
        block: &mut BlockBuilder<'_>,
        slot: StateSlot,
    ) -> Result<ValueId, LiftError> {
        if !is_segment_selector(slot) {
            return Err(LiftError::StateInvariant(slot));
        }
        self.read_state(block, slot)
    }

    pub(super) fn set_segment_selector(
        &mut self,
        block: &mut BlockBuilder<'_>,
        slot: StateSlot,
        value: ValueId,
    ) -> Result<(), LiftError> {
        if !is_segment_selector(slot) {
            return Err(LiftError::StateInvariant(slot));
        }
        self.write_state(block, slot, value)
    }

    pub(super) fn set_segment_base_dirty(
        &mut self,
        block: &mut BlockBuilder<'_>,
        value: ValueId,
    ) -> Result<(), LiftError> {
        self.write_state(block, StateSlot::SegmentBaseDirty, value)
    }

    pub(super) fn set_mxcsr(
        &mut self,
        block: &mut BlockBuilder<'_>,
        mxcsr: ValueId,
    ) -> Result<(), LiftError> {
        self.mxcsr = Some(mxcsr);
        self.write_state(block, StateSlot::Mxcsr, mxcsr)
    }

    pub(super) fn set_direction(
        &mut self,
        block: &mut BlockBuilder<'_>,
        direction: ValueId,
        step: ValueId,
    ) -> Result<(), LiftError> {
        self.direction_flag = Some(direction);
        self.direction_step = Some(step);
        self.write_state(block, StateSlot::DirectionFlag, direction)?;
        self.write_state(block, StateSlot::DirectionStep, step)?;
        Ok(())
    }

    pub(super) fn set_rflags_system(
        &mut self,
        block: &mut BlockBuilder<'_>,
        value: ValueId,
    ) -> Result<(), LiftError> {
        self.rflags_system = Some(value);
        self.write_state(block, StateSlot::RflagsSystem, value)
    }
}

const fn is_segment_selector(slot: StateSlot) -> bool {
    matches!(
        slot,
        StateSlot::Es
            | StateSlot::Cs
            | StateSlot::Ss
            | StateSlot::Ds
            | StateSlot::Fs
            | StateSlot::Gs
    )
}

pub(super) const fn segment_slot(register: Register) -> Option<StateSlot> {
    match register {
        Register::ES => Some(StateSlot::Es),
        Register::CS => Some(StateSlot::Cs),
        Register::SS => Some(StateSlot::Ss),
        Register::DS => Some(StateSlot::Ds),
        Register::FS => Some(StateSlot::Fs),
        Register::GS => Some(StateSlot::Gs),
        _ => None,
    }
}
