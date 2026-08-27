use alloc::vec::Vec;

use aarch64_codegen::{
    CodeBufferState, CompiledFault, CompiledFlags, CompiledRecoveryValue, CompiledSourceMap,
    CompiledStatepoint, RecoveryImmediate,
};

use runtime::code::{CodeVersion, EntrypointTemplate};
use runtime::compile::CompileOutput;
use runtime::memory::GuestRange;

use crate::link::PendingLink;

use super::atomic::AtomicSlowPath;
use super::tso::TsoPatch;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Aarch64CompileOutput {
    pub(crate) code_words: Vec<u32>,
    pub(crate) code_storage: CodeBufferState,
    pub(crate) code_word_offset: usize,
    pub guest_start: u64,
    pub(crate) guest_base: u64,
    pub guest_end: u64,
    pub instruction_count: u16,
    pub(crate) exit_count: u16,
    pub cut_at_budget: bool,
    pub(crate) covered_ranges: Vec<GuestRange>,
    pub(crate) epilogue_offset: u32,
    pub(crate) entrypoints: Vec<EntrypointTemplate>,
    pub(crate) body_word_offset: u32,
    pub(crate) literal_pool_offset: Option<u32>,
    pub(crate) frame_bytes: u32,
    pub(crate) faults: Vec<CompiledFault>,
    pub(crate) atomic_slow_paths: Vec<AtomicSlowPath>,
    pub(crate) tso_patches: Vec<TsoPatch>,
    pub(crate) statepoints: Vec<CompiledStatepoint>,
    pub(crate) recovery_values: Vec<CompiledRecoveryValue>,
    pub(crate) flag_recipes: Vec<CompiledFlags>,
    pub(crate) recovery_immediates: Vec<RecoveryImmediate>,
    pub(crate) source_map: CompiledSourceMap,
    pub(crate) pending_links: Vec<PendingLink>,
    pub(crate) guest_address_relocations: Vec<GuestAddressRelocation>,
    pub(crate) code_version: Option<CodeVersion>,
}

impl Aarch64CompileOutput {
    #[must_use]
    pub fn code_words(&self) -> &[u32] {
        &self.code_words[self.code_word_offset..]
    }

    #[must_use]
    pub fn source_map(&self) -> &CompiledSourceMap {
        &self.source_map
    }

    #[must_use]
    pub fn source_map_bytes(&self) -> usize {
        self.source_map.encoded_bytes()
    }

    #[must_use]
    pub fn recovery_metadata_size(&self) -> RecoveryMetadataSize {
        RecoveryMetadataSize {
            faults: core::mem::size_of_val(self.faults.as_slice()),
            atomic_slow_paths: core::mem::size_of_val(self.atomic_slow_paths.as_slice()),
            tso_patches: core::mem::size_of_val(self.tso_patches.as_slice()),
            statepoints: core::mem::size_of_val(self.statepoints.as_slice()),
            values: core::mem::size_of_val(self.recovery_values.as_slice()),
            flag_recipes: core::mem::size_of_val(self.flag_recipes.as_slice()),
            immediates: core::mem::size_of_val(self.recovery_immediates.as_slice()),
            source_map: self.source_map_bytes(),
        }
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
    pub const fn epilogue_offset(&self) -> u32 {
        self.epilogue_offset
    }

    /// Word offset where the guest instruction bodies start, i.e. the size of
    /// the entry prologue. Tools use it to account emitted code as prologue,
    /// body, and exit glue.
    #[must_use]
    pub const fn body_word_offset(&self) -> u32 {
        self.body_word_offset
    }

    #[must_use]
    pub const fn exit_count(&self) -> u16 {
        self.exit_count
    }

    /// Byte offset where fault-only atomic fallback code starts.
    ///
    /// Atomic fallbacks are emitted after all normal control-flow blocks. Tools
    /// can use this boundary to keep cold correctness code out of hot-path
    /// instruction-count comparisons.
    #[must_use]
    pub fn atomic_fallback_offset(&self) -> Option<u32> {
        self.atomic_slow_paths
            .iter()
            .filter_map(|path| match path.fallback {
                super::atomic::AtomicFallback::Redirect { entry_offset, .. } => Some(entry_offset),
                super::atomic::AtomicFallback::Emulate { .. } => None,
            })
            .min()
    }

    /// Byte offset where the cold constant pool starts, if one was emitted.
    ///
    /// Pooled immediates are data, not executed instructions. Tools should keep
    /// them out of hot-path instruction-count comparisons.
    #[must_use]
    pub const fn literal_pool_offset(&self) -> Option<u32> {
        self.literal_pool_offset
    }

    #[must_use]
    pub fn guest_address_relocations(&self) -> &[GuestAddressRelocation] {
        &self.guest_address_relocations
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct GuestAddressRelocation {
    pub word_offset: u32,
    pub register: u8,
    pub guest_address: u64,
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct RecoveryMetadataSize {
    pub faults: usize,
    pub atomic_slow_paths: usize,
    pub tso_patches: usize,
    pub statepoints: usize,
    pub values: usize,
    pub flag_recipes: usize,
    pub immediates: usize,
    pub source_map: usize,
}

impl RecoveryMetadataSize {
    #[must_use]
    pub fn total(self) -> usize {
        self.faults
            .saturating_add(self.atomic_slow_paths)
            .saturating_add(self.tso_patches)
            .saturating_add(self.statepoints)
            .saturating_add(self.values)
            .saturating_add(self.flag_recipes)
            .saturating_add(self.immediates)
            .saturating_add(self.source_map)
    }
}

impl CompileOutput for Aarch64CompileOutput {
    #[inline]
    fn code_words(&self) -> &[u32] {
        self.code_words()
    }

    #[inline]
    fn guest_start(&self) -> u64 {
        self.guest_start
    }

    #[inline]
    fn guest_end(&self) -> u64 {
        self.guest_end
    }

    #[inline]
    fn instruction_count(&self) -> u16 {
        self.instruction_count
    }

    #[inline]
    fn cut_at_budget(&self) -> bool {
        self.cut_at_budget
    }

    #[inline]
    fn entrypoints(&self) -> &[EntrypointTemplate] {
        &self.entrypoints
    }

    #[inline]
    fn code_version(&self) -> Option<&CodeVersion> {
        self.code_version.as_ref()
    }

    #[inline]
    fn covered_ranges(&self) -> &[GuestRange] {
        &self.covered_ranges
    }

    #[inline]
    fn epilogue_offset(&self) -> u32 {
        self.epilogue_offset
    }
}
