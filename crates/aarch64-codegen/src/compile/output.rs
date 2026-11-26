use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use aarch64_ir::{ExitReason, FlagArithmetic, FlagMask, MemoryAccess, ShiftType, StateSlot, Type};

use super::source_map::CompiledSourceMap;
use crate::Gpr;

/// Native code and runtime metadata produced for one superblock.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompiledCode {
    pub(super) words: Vec<u32>,
    pub(super) storage: CodeBufferState,
    pub(super) code_word_offset: usize,
    pub(super) body_word_offset: usize,
    pub(super) spill_bytes: u32,
    pub(super) literal_pool_offset: Option<u32>,
    pub(super) block_entries: Vec<CompiledBlockEntry>,
    pub(super) exits: Vec<CompiledExit>,
    pub(super) faults: Vec<CompiledFault>,
    pub(super) atomic_slow_paths: Vec<CompiledAtomicSlowPath>,
    pub(super) tso_patches: Vec<CompiledTsoPatch>,
    pub(super) statepoints: Vec<CompiledStatepoint>,
    pub(super) recovery_values: Vec<CompiledRecoveryValue>,
    pub(super) flag_recipes: Vec<CompiledFlags>,
    pub(super) recovery_immediates: Vec<RecoveryImmediate>,
    pub(super) guest_address_slots: Vec<GuestAddressSlot>,
    pub(super) source_map: CompiledSourceMap,
    pub(super) timing: Option<CodegenTiming>,
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct CodegenTiming {
    pub schedule: u64,
    pub allocation: u64,
    pub emission: u64,
    pub retained_instructions: u64,
}

impl CompiledCode {
    #[must_use]
    pub fn words(&self) -> &[u32] {
        &self.words[self.code_word_offset + self.body_word_offset..]
    }

    #[must_use]
    pub const fn spill_bytes(&self) -> u32 {
        self.spill_bytes
    }

    #[must_use]
    pub fn block_entries(&self) -> &[CompiledBlockEntry] {
        &self.block_entries
    }

    #[must_use]
    pub fn exits(&self) -> &[CompiledExit] {
        &self.exits
    }

    #[must_use]
    pub fn faults(&self) -> &[CompiledFault] {
        &self.faults
    }

    #[must_use]
    pub fn tso_patches(&self) -> &[CompiledTsoPatch] {
        &self.tso_patches
    }

    #[must_use]
    pub fn statepoints(&self) -> &[CompiledStatepoint] {
        &self.statepoints
    }

    #[must_use]
    pub fn recovery_values(&self) -> &[CompiledRecoveryValue] {
        &self.recovery_values
    }

    #[must_use]
    pub fn flag_recipes(&self) -> &[CompiledFlags] {
        &self.flag_recipes
    }

    #[must_use]
    pub fn recovery_immediates(&self) -> &[RecoveryImmediate] {
        &self.recovery_immediates
    }

    #[must_use]
    pub fn source_map(&self) -> &CompiledSourceMap {
        &self.source_map
    }

    #[must_use]
    pub const fn timing(&self) -> Option<CodegenTiming> {
        self.timing
    }

    #[must_use]
    pub fn into_parts(self) -> CompiledCodeParts {
        CompiledCodeParts {
            words: self.words,
            storage: self.storage,
            code_word_offset: self.code_word_offset,
            body_word_offset: self.body_word_offset,
            spill_bytes: self.spill_bytes,
            literal_pool_offset: self.literal_pool_offset,
            block_entries: self.block_entries,
            exits: self.exits,
            faults: self.faults,
            atomic_slow_paths: self.atomic_slow_paths,
            tso_patches: self.tso_patches,
            statepoints: self.statepoints,
            recovery_values: self.recovery_values,
            flag_recipes: self.flag_recipes,
            recovery_immediates: self.recovery_immediates,
            guest_address_slots: self.guest_address_slots,
            source_map: self.source_map,
        }
    }
}

/// Owned code-generation result used by runtime ABI adapters.
pub struct CompiledCodeParts {
    pub words: Vec<u32>,
    pub storage: CodeBufferState,
    pub code_word_offset: usize,
    pub body_word_offset: usize,
    pub spill_bytes: u32,
    pub literal_pool_offset: Option<u32>,
    pub block_entries: Vec<CompiledBlockEntry>,
    pub exits: Vec<CompiledExit>,
    pub faults: Vec<CompiledFault>,
    pub atomic_slow_paths: Vec<CompiledAtomicSlowPath>,
    pub tso_patches: Vec<CompiledTsoPatch>,
    pub statepoints: Vec<CompiledStatepoint>,
    pub recovery_values: Vec<CompiledRecoveryValue>,
    pub flag_recipes: Vec<CompiledFlags>,
    pub recovery_immediates: Vec<RecoveryImmediate>,
    pub guest_address_slots: Vec<GuestAddressSlot>,
    pub source_map: CompiledSourceMap,
}

/// Fixed move-wide sequence that carries an address from the guest image.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct GuestAddressSlot {
    pub word_offset: u32,
    pub register: u8,
    pub guest_address: u64,
}

/// Initialized storage retained behind a truncated machine-code vector.
///
/// Emission writes into a pre-sized buffer and then exposes only the generated
/// prefix. Since machine words are `Copy`, the truncated suffix remains valid
/// initialized storage and can be restored when the buffer returns to its
/// pool. The allocation identity prevents cloned or reallocated vectors from
/// claiming storage initialized by another allocation.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CodeBufferState {
    initialized_words: usize,
    allocation: usize,
}

impl CodeBufferState {
    fn new(words: &[u32]) -> Self {
        Self {
            initialized_words: words.len(),
            allocation: words.as_ptr() as usize,
        }
    }

    #[must_use]
    pub fn for_loaded_code(words: &[u32]) -> Self {
        Self::new(words)
    }

    pub fn update(&mut self, words: &[u32]) {
        let allocation = words.as_ptr() as usize;
        if self.allocation == allocation {
            self.initialized_words = self.initialized_words.max(words.len());
        } else {
            self.initialized_words = words.len();
            self.allocation = allocation;
        }
    }

    pub fn reusable_len(self, words: &[u32], capacity: usize) -> usize {
        if self.allocation == words.as_ptr() as usize
            && self.initialized_words > words.len()
            && self.initialized_words <= capacity
        {
            self.initialized_words
        } else {
            words.len()
        }
    }
}

/// A guest basic block whose live-ins occupy canonical state registers.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CompiledBlockEntry {
    guest_ip: u64,
    prefix_word_offset: u32,
    word_offset: u32,
}

impl CompiledBlockEntry {
    #[must_use]
    pub const fn new(guest_ip: u64, prefix_word_offset: u32, word_offset: u32) -> Self {
        Self {
            guest_ip,
            prefix_word_offset,
            word_offset,
        }
    }

    #[must_use]
    pub const fn guest_ip(self) -> u64 {
        self.guest_ip
    }

    /// First reserved word in the externally addressable entry prefix.
    #[must_use]
    pub const fn prefix_word_offset(self) -> u32 {
        self.prefix_word_offset
    }

    /// First instruction after the reserved prefix.
    #[must_use]
    pub const fn word_offset(self) -> u32 {
        self.word_offset
    }
}

/// Precise guest instruction boundary in generated code.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CompiledStatepoint {
    pub(super) guest_ip: u64,
    pub(super) word_offset: u32,
    flags: CompiledFlagRef,
}

impl CompiledStatepoint {
    pub(super) const fn at(self, word_offset: u32) -> Self {
        Self {
            word_offset,
            ..self
        }
    }

    pub(super) const fn at_native(self, word_offset: u32, nzcv_only: bool) -> Self {
        Self {
            word_offset,
            flags: if nzcv_only {
                CompiledFlagRef::nzcv(true)
            } else {
                CompiledFlagRef::native(true)
            },
            ..self
        }
    }

    pub(super) fn new(
        word_offset: u32,
        guest_ip: u64,
        flags: CompiledFlags,
        recipes: &mut Vec<CompiledFlags>,
    ) -> Result<Self, ()> {
        let flags = match flags {
            CompiledFlags::Native { carry_inverted } => CompiledFlagRef::native(carry_inverted),
            CompiledFlags::Nzcv { carry_inverted } => CompiledFlagRef::nzcv(carry_inverted),
            recipe => {
                let index = match recipes.iter().rposition(|&candidate| candidate == recipe) {
                    Some(index) => index,
                    None => {
                        recipes.push(recipe);
                        recipes.len() - 1
                    }
                };
                let index = u32::try_from(index).map_err(|_| ())?;
                let flags = CompiledFlagRef::recipe(index).ok_or(())?;
                flags
            }
        };
        Ok(Self {
            guest_ip,
            word_offset,
            flags,
        })
    }

    #[must_use]
    pub const fn word_offset(self) -> u32 {
        self.word_offset
    }

    #[must_use]
    pub const fn guest_ip(self) -> u64 {
        self.guest_ip
    }

    pub fn rebase_guest(&mut self, old_base: u64, new_base: u64) -> bool {
        let Some(offset) = self.guest_ip.checked_sub(old_base) else {
            return false;
        };
        let Some(guest_ip) = new_base.checked_add(offset) else {
            return false;
        };
        self.guest_ip = guest_ip;
        true
    }

    #[must_use]
    pub fn flags(self, recipes: &[CompiledFlags]) -> Option<CompiledFlags> {
        self.flags.resolve(recipes)
    }

    #[must_use]
    pub const fn flag_ref(self) -> CompiledFlagRef {
        self.flags
    }
}

/// Allocated guest state value associated with one precise statepoint.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CompiledRecoveryValue {
    word_offset: u32,
    slot: StateSlot,
    value: RecoveryScalar,
}

impl CompiledRecoveryValue {
    #[must_use]
    pub const fn new(word_offset: u32, slot: StateSlot, value: RecoveryScalar) -> Self {
        Self {
            word_offset,
            slot,
            value,
        }
    }

    #[must_use]
    pub const fn word_offset(self) -> u32 {
        self.word_offset
    }

    #[must_use]
    pub const fn slot(self) -> StateSlot {
        self.slot
    }

    #[must_use]
    pub const fn value(self) -> RecoveryScalar {
        self.value
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[repr(transparent)]
pub struct CompiledFlagRef(u32);

impl CompiledFlagRef {
    const NATIVE: u32 = 1 << 31;
    const CARRY_INVERTED: u32 = 1 << 30;
    const NZCV_ONLY: u32 = 1 << 29;
    const RECIPE_MASK: u32 = Self::NZCV_ONLY - 1;

    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        if raw & Self::NATIVE != 0 {
            if raw & !(Self::NATIVE | Self::CARRY_INVERTED | Self::NZCV_ONLY) != 0 {
                return None;
            }
        } else if raw > Self::RECIPE_MASK {
            return None;
        }
        Some(Self(raw))
    }

    const fn native(carry_inverted: bool) -> Self {
        Self(
            Self::NATIVE
                | if carry_inverted {
                    Self::CARRY_INVERTED
                } else {
                    0
                },
        )
    }

    const fn nzcv(carry_inverted: bool) -> Self {
        Self(
            Self::NATIVE
                | Self::NZCV_ONLY
                | if carry_inverted {
                    Self::CARRY_INVERTED
                } else {
                    0
                },
        )
    }

    const fn recipe(index: u32) -> Option<Self> {
        if index <= Self::RECIPE_MASK {
            Some(Self(index))
        } else {
            None
        }
    }

    pub fn resolve(self, recipes: &[CompiledFlags]) -> Option<CompiledFlags> {
        self.resolve_with(|index| recipes.get(index).copied())
    }

    /// Like `resolve`, taking the unit's recipe at an index from `recipe`.
    pub fn resolve_with(
        self,
        recipe: impl FnOnce(usize) -> Option<CompiledFlags>,
    ) -> Option<CompiledFlags> {
        if self.0 & Self::NATIVE != 0 {
            let carry_inverted = self.0 & Self::CARRY_INVERTED != 0;
            return Some(if self.0 & Self::NZCV_ONLY != 0 {
                CompiledFlags::Nzcv { carry_inverted }
            } else {
                CompiledFlags::Native { carry_inverted }
            });
        }
        recipe((self.0 & Self::RECIPE_MASK) as usize)
    }
}

/// Scalar source read from a signal frame or the compiled spill area.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[repr(transparent)]
pub struct RecoveryScalar(u64);

#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RecoveryImmediate {
    value: u64,
    ty: Type,
}

impl RecoveryImmediate {
    #[must_use]
    pub const fn new(value: u64, ty: Type) -> Self {
        Self { value, ty }
    }

    #[must_use]
    pub const fn value(self) -> u64 {
        self.value
    }

    #[must_use]
    pub const fn ty(self) -> Type {
        self.ty
    }
}

impl RecoveryScalar {
    const KIND_SHIFT: u32 = 62;
    const KIND_MASK: u64 = 3 << Self::KIND_SHIFT;
    const REGISTER: u64 = 0 << Self::KIND_SHIFT;
    const SPILL: u64 = 1 << Self::KIND_SHIFT;
    const IMMEDIATE: u64 = 2 << Self::KIND_SHIFT;
    const GUEST_GPR: u64 = 3 << Self::KIND_SHIFT;
    const PAYLOAD_MASK: u64 = (1 << Self::KIND_SHIFT) - 1;
    const VECTOR_BITS: u8 = 128;

    pub(super) const fn register(register: Gpr, lsb: u8, bits: u8) -> Self {
        Self(Self::REGISTER | register.index() as u64 | (lsb as u64) << 8 | (bits as u64) << 16)
    }

    #[must_use]
    pub const fn vector_register(index: u8) -> Self {
        Self(Self::REGISTER | index as u64 | (Self::VECTOR_BITS as u64) << 16)
    }

    pub(super) const fn spill(offset: u32, lsb: u8, bits: u8) -> Self {
        Self(Self::SPILL | offset as u64 | (lsb as u64) << 32 | (bits as u64) << 40)
    }

    #[must_use]
    pub const fn vector_spill(offset: u32) -> Self {
        Self(Self::SPILL | offset as u64 | (Self::VECTOR_BITS as u64) << 40)
    }

    pub(super) fn immediate(
        value: u64,
        ty: Type,
        immediates: &mut Vec<RecoveryImmediate>,
    ) -> Result<Self, ()> {
        let index = match immediates
            .iter()
            .rposition(|&candidate| candidate == RecoveryImmediate { value, ty })
        {
            Some(index) => index,
            None => {
                immediates.push(RecoveryImmediate { value, ty });
                immediates.len() - 1
            }
        };
        let index = u64::try_from(index).map_err(|_| ())?;
        if index > Self::PAYLOAD_MASK {
            return Err(());
        }
        Ok(Self(Self::IMMEDIATE | index))
    }

    pub const fn guest_gpr(index: u8) -> Self {
        Self(Self::GUEST_GPR | index as u64)
    }

    #[must_use]
    pub fn as_register(self) -> Option<(Gpr, u8, u8)> {
        if self.0 & Self::KIND_MASK != Self::REGISTER {
            return None;
        }
        let bits = (self.0 >> 16) as u8;
        if bits == Self::VECTOR_BITS {
            return None;
        }
        let register = Gpr::new((self.0 & 0x1f) as u8)
            .unwrap_or_else(|| unreachable!("encoded recovery register is valid"));
        Some((register, (self.0 >> 8) as u8, bits))
    }

    #[must_use]
    pub const fn as_vector_register(self) -> Option<u8> {
        if self.0 & Self::KIND_MASK == Self::REGISTER && (self.0 >> 16) as u8 == Self::VECTOR_BITS {
            Some((self.0 & 0x1f) as u8)
        } else {
            None
        }
    }

    #[must_use]
    pub const fn as_spill(self) -> Option<(u32, u8, u8)> {
        if self.0 & Self::KIND_MASK == Self::SPILL && (self.0 >> 40) as u8 != Self::VECTOR_BITS {
            Some((self.0 as u32, (self.0 >> 32) as u8, (self.0 >> 40) as u8))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn as_vector_spill(self) -> Option<u32> {
        if self.0 & Self::KIND_MASK == Self::SPILL && (self.0 >> 40) as u8 == Self::VECTOR_BITS {
            Some(self.0 as u32)
        } else {
            None
        }
    }

    #[must_use]
    pub fn as_immediate(self, immediates: &[RecoveryImmediate]) -> Option<(u64, Type)> {
        if self.0 & Self::KIND_MASK != Self::IMMEDIATE {
            return None;
        }
        let immediate = immediates.get((self.0 & Self::PAYLOAD_MASK) as usize)?;
        Some((immediate.value, immediate.ty))
    }

    #[must_use]
    pub const fn immediate_index(self) -> Option<usize> {
        if self.0 & Self::KIND_MASK != Self::IMMEDIATE {
            return None;
        }
        Some((self.0 & Self::PAYLOAD_MASK) as usize)
    }

    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[must_use]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    #[must_use]
    pub const fn as_guest_gpr(self) -> Option<u8> {
        if self.0 & Self::KIND_MASK == Self::GUEST_GPR {
            Some(self.0 as u8)
        } else {
            None
        }
    }
}

/// Cold-path arithmetic flag computation for one precise statepoint.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub enum CompiledFlags {
    Native {
        carry_inverted: bool,
    },
    Nzcv {
        carry_inverted: bool,
    },
    Arithmetic {
        operation: FlagArithmetic,
        result: RecoveryScalar,
        rhs: RecoveryScalar,
        bits: u8,
        preserve: FlagMask,
        native_carry_inverted: bool,
    },
    ArithmeticOperands {
        operation: FlagArithmetic,
        lhs: RecoveryScalar,
        rhs: RecoveryScalar,
        bits: u8,
    },
    Neg {
        result: RecoveryScalar,
        bits: u8,
    },
    Logic {
        value: RecoveryScalar,
        bits: u8,
    },
    Bzhi {
        result: RecoveryScalar,
        index: RecoveryScalar,
        bits: u8,
    },
    SignedMultiply {
        lhs: RecoveryScalar,
        rhs: RecoveryScalar,
        bits: u8,
    },
    UnsignedMultiply {
        high: RecoveryScalar,
    },
    Shift {
        input: RecoveryScalar,
        result: RecoveryScalar,
        count: RecoveryScalar,
        bits: u8,
        shift: ShiftType,
        native_carry_inverted: bool,
    },
}

/// Native arithmetic flags saved before a multi-step faultable instruction.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[repr(transparent)]
pub struct CompiledFlagSnapshot(u8);

impl CompiledFlagSnapshot {
    const REGISTER_MASK: u8 = 0x1f;

    pub(super) const fn new(register: u8) -> Option<Self> {
        if register > Self::REGISTER_MASK {
            return None;
        }
        Some(Self(register))
    }

    #[must_use]
    pub const fn register(self) -> u8 {
        self.0 & Self::REGISTER_MASK
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CompiledExit {
    pub(super) word_offset: u32,
    pub(super) patch_words: u8,
    pub(super) guest_ip: Option<u64>,
    pub(super) reason: ExitReason,
    pub(super) target: CompiledExitTarget,
    pub(super) return_address: Option<Gpr>,
    pub(super) callret_prediction: bool,
}

impl CompiledExit {
    #[must_use]
    pub const fn word_offset(self) -> u32 {
        self.word_offset
    }

    #[must_use]
    pub const fn patch_words(self) -> u8 {
        self.patch_words
    }

    #[must_use]
    pub const fn guest_ip(self) -> Option<u64> {
        self.guest_ip
    }

    #[must_use]
    pub const fn reason(self) -> ExitReason {
        self.reason
    }

    #[must_use]
    pub const fn target(self) -> CompiledExitTarget {
        self.target
    }

    #[must_use]
    pub const fn return_address(self) -> Option<Gpr> {
        self.return_address
    }

    #[must_use]
    pub const fn uses_callret_prediction(self) -> bool {
        self.callret_prediction
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CompiledExitTarget {
    None,
    Guest(u64),
    Register(Gpr),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CompiledFault {
    pub(super) word_offset: u32,
    pub(super) guest_ip: u64,
    pub(super) kind: CompiledFaultKind,
}

impl CompiledFault {
    #[must_use]
    pub const fn word_offset(self) -> u32 {
        self.word_offset
    }

    #[must_use]
    pub const fn guest_ip(self) -> u64 {
        self.guest_ip
    }

    pub fn rebase_guest(&mut self, old_base: u64, new_base: u64) -> bool {
        let Some(offset) = self.guest_ip.checked_sub(old_base) else {
            return false;
        };
        let Some(guest_ip) = new_base.checked_add(offset) else {
            return false;
        };
        self.guest_ip = guest_ip;
        true
    }

    #[must_use]
    pub const fn kind(self) -> CompiledFaultKind {
        self.kind
    }

    #[must_use]
    pub const fn memory(self) -> Option<(MemoryAccessKind, MemoryAccess)> {
        match self.kind {
            CompiledFaultKind::Memory(memory) => Some((memory.operation(), memory.access())),
            CompiledFaultKind::FloatingPoint { .. }
            | CompiledFaultKind::X87FloatingPoint { .. }
            | CompiledFaultKind::Trap(_) => None,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CompiledFaultKind {
    Memory(CompiledMemoryFault),
    FloatingPoint { active: Gpr },
    X87FloatingPoint { active: Gpr },
    Trap(aarch64_ir::TrapKind),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CompiledMemoryFault {
    access: MemoryAccess,
    attributes: u8,
}

impl CompiledMemoryFault {
    const STORE: u8 = 1;
    const SNAPSHOT_PRESENT: u8 = 2;
    const SNAPSHOT_SHIFT: u32 = 2;

    pub(super) const fn new(
        operation: MemoryAccessKind,
        access: MemoryAccess,
        flag_snapshot: Option<CompiledFlagSnapshot>,
    ) -> Self {
        let mut attributes = match operation {
            MemoryAccessKind::Load => 0,
            MemoryAccessKind::Store => Self::STORE,
        };
        if let Some(snapshot) = flag_snapshot {
            attributes |= Self::SNAPSHOT_PRESENT | snapshot.register() << Self::SNAPSHOT_SHIFT;
        }
        Self { access, attributes }
    }

    #[must_use]
    pub const fn operation(self) -> MemoryAccessKind {
        if self.attributes & Self::STORE != 0 {
            MemoryAccessKind::Store
        } else {
            MemoryAccessKind::Load
        }
    }

    #[must_use]
    pub const fn access(self) -> MemoryAccess {
        self.access
    }

    #[must_use]
    pub const fn saved_flag_register(self) -> Option<u8> {
        if self.attributes & 2 == 0 {
            None
        } else {
            Some(self.attributes >> 2)
        }
    }

    #[must_use]
    pub const fn flag_snapshot(self) -> Option<CompiledFlagSnapshot> {
        if self.attributes & Self::SNAPSHOT_PRESENT == 0 {
            return None;
        }
        CompiledFlagSnapshot::new(self.attributes >> Self::SNAPSHOT_SHIFT)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum MemoryAccessKind {
    Load,
    Store,
}

/// Cold path used when a host atomic rejects an unaligned x86 LOCK operand.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CompiledAtomicSlowPath {
    fault_word_offset: u32,
    entry_word_offset: u32,
    retry_word_offset: u32,
}

impl CompiledAtomicSlowPath {
    #[must_use]
    pub const fn new(
        fault_word_offset: u32,
        entry_word_offset: u32,
        retry_word_offset: u32,
    ) -> Self {
        Self {
            fault_word_offset,
            entry_word_offset,
            retry_word_offset,
        }
    }

    #[must_use]
    pub const fn fault_word_offset(self) -> u32 {
        self.fault_word_offset
    }

    #[must_use]
    pub const fn entry_word_offset(self) -> u32 {
        self.entry_word_offset
    }

    #[must_use]
    pub const fn retry_word_offset(self) -> u32 {
        self.retry_word_offset
    }
}

/// Runtime rewrite required when an acquire/release access is not naturally aligned.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CompiledTsoPatch {
    Load {
        fault_word_offset: u32,
        resume_word_offset: u32,
        relaxed_word: u32,
    },
    Store {
        fault_word_offset: u32,
        resume_word_offset: u32,
        relaxed_word: u32,
    },
}

impl CompiledTsoPatch {
    #[must_use]
    pub const fn fault_word_offset(self) -> u32 {
        match self {
            Self::Load {
                fault_word_offset, ..
            }
            | Self::Store {
                fault_word_offset, ..
            } => fault_word_offset,
        }
    }
}

pub(super) struct Emission {
    pub(super) words: usize,
    pub(super) literal_pool_offset: Option<u32>,
    pub(super) block_entries: Vec<CompiledBlockEntry>,
    pub(super) exits: Vec<CompiledExit>,
    pub(super) faults: Vec<CompiledFault>,
    pub(super) atomic_slow_paths: Vec<CompiledAtomicSlowPath>,
    pub(super) tso_patches: Vec<CompiledTsoPatch>,
    pub(super) statepoints: Vec<CompiledStatepoint>,
    pub(super) recovery_values: Vec<CompiledRecoveryValue>,
    pub(super) flag_recipes: Vec<CompiledFlags>,
    pub(super) recovery_immediates: Vec<RecoveryImmediate>,
    pub(super) guest_address_slots: Vec<GuestAddressSlot>,
    pub(super) source_map: CompiledSourceMap,
}

impl Emission {
    pub(super) fn into_code(
        self,
        mut words: Vec<u32>,
        code_word_offset: usize,
        body_word_offset: usize,
        spill_bytes: u32,
        timing: Option<CodegenTiming>,
    ) -> CompiledCode {
        let storage = CodeBufferState::new(&words);
        words.truncate(
            code_word_offset
                .saturating_add(body_word_offset)
                .saturating_add(self.words),
        );
        CompiledCode {
            words,
            storage,
            code_word_offset,
            body_word_offset,
            spill_bytes,
            literal_pool_offset: self.literal_pool_offset,
            block_entries: self.block_entries,
            exits: self.exits,
            faults: self.faults,
            atomic_slow_paths: self.atomic_slow_paths,
            tso_patches: self.tso_patches,
            statepoints: self.statepoints,
            recovery_values: self.recovery_values,
            flag_recipes: self.flag_recipes,
            recovery_immediates: self.recovery_immediates,
            guest_address_slots: self.guest_address_slots,
            source_map: self.source_map,
            timing,
        }
    }
}
