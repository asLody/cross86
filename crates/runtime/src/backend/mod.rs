use alloc::vec::Vec;

use crate::block::{
    BlockBudget, CodeVersion, CompiledBlock, ExitTag, GuestRange, PublishedCodeLayout,
};
use crate::code_heap::CodeRegionStubPool;
use crate::code_owner::MappedCode;
use crate::context::GuestContext;
use crate::fault::ExecutionFault;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Default)]
#[repr(transparent)]
pub struct EnvironmentId(u32);

impl EnvironmentId {
    pub const UNSPECIFIED: Self = Self(0);

    #[must_use]
    #[inline]
    pub const fn from_tag(tag: [u8; 4]) -> Self {
        Self(u32::from_le_bytes(tag))
    }

    #[must_use]
    #[inline]
    pub const fn value(self) -> u32 {
        self.0
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Default)]
#[repr(u8)]
pub enum GuestMode {
    #[default]
    X86_64 = 0,
    X86 = 1,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(transparent)]
pub struct SegmentDescriptor(u64);

impl SegmentDescriptor {
    #[must_use]
    #[inline]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    #[must_use]
    pub const fn flat_user_code(long_mode: bool) -> Self {
        let mode = if long_mode { 1 << 53 } else { 1 << 54 };
        Self(
            0xffff
                | (0xb << 40)
                | (1 << 44)
                | (3 << 45)
                | (1 << 47)
                | (0xf << 48)
                | mode
                | (1 << 55),
        )
    }

    #[must_use]
    pub const fn flat_user_data() -> Self {
        Self(
            0xffff
                | (0x3 << 40)
                | (1 << 44)
                | (3 << 45)
                | (1 << 47)
                | (0xf << 48)
                | (1 << 54)
                | (1 << 55),
        )
    }

    #[must_use]
    pub const fn limit(self, selector: u16, cpl: u8) -> Option<u32> {
        if selector & !0x3 == 0 {
            return None;
        }

        let raw = self.0;
        let descriptor_type = ((raw >> 40) & 0xf) as u8;
        let code_or_data = raw & (1 << 44) != 0;
        let code = code_or_data && descriptor_type & 0x8 != 0;
        let conforming = code && descriptor_type & 0x4 != 0;
        let readable_code = code && descriptor_type & 0x2 != 0;
        let valid_type = if code_or_data {
            !code || readable_code || conforming
        } else {
            matches!(descriptor_type, 0x1 | 0x2 | 0x3 | 0x9 | 0xb)
        };
        if !valid_type {
            return None;
        }

        let dpl = ((raw >> 45) & 0x3) as u8;
        let rpl = (selector & 0x3) as u8;
        if !conforming && (cpl > dpl || rpl > dpl) {
            return None;
        }

        let encoded = ((raw & 0xffff) | (((raw >> 48) & 0xf) << 16)) as u32;
        Some(if raw & (1 << 55) != 0 {
            (encoded << 12) | 0xfff
        } else {
            encoded
        })
    }
}

/// Guest execution extent represented by one cached translation.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Default)]
#[repr(u8)]
pub enum ExecutionExtent {
    #[default]
    Block = 0,
    Instruction = 1,
}

/// Source-code validation required before entering a cached translation.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Default)]
#[repr(u8)]
pub enum CodeValidation {
    #[default]
    None = 0,
    Entry = 1,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Default)]
pub struct CacheDomain {
    pub environment: EnvironmentId,
    pub guest_mode: GuestMode,
    pub extent: ExecutionExtent,
    pub backend_profile: u64,
    pub guest_profile: u64,
}

/// Backend-defined execution state that changes generated code semantics.
///
/// The runtime treats this as an opaque cache discriminator. Zero is the
/// baseline context and preserves the existing cache domain.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(transparent)]
pub struct TranslationContext(u64);

impl TranslationContext {
    pub const BASELINE: Self = Self(0);

    #[must_use]
    #[inline]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    #[must_use]
    #[inline]
    pub const fn value(self) -> u64 {
        self.0
    }
}

impl CacheDomain {
    #[must_use]
    #[inline]
    pub const fn new(
        environment: EnvironmentId,
        guest_mode: GuestMode,
        backend_profile: u64,
        guest_profile: u64,
    ) -> Self {
        Self {
            environment,
            guest_mode,
            extent: ExecutionExtent::Block,
            backend_profile,
            guest_profile,
        }
    }

    #[must_use]
    #[inline]
    pub const fn with_extent(mut self, extent: ExecutionExtent) -> Self {
        self.extent = extent;
        self
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CompileRequest {
    pub guest_rip: u64,
    pub instruction_limit: u16,
    pub block_limit: u16,
    pub guest_mode: GuestMode,
    pub single_instruction: bool,
    pub record_source_map: bool,
    pub code_validation: CodeValidation,
}

impl CompileRequest {
    #[must_use]
    #[inline]
    pub const fn new(guest_rip: u64) -> Self {
        Self {
            guest_rip,
            instruction_limit: BlockBudget::DEFAULT.instruction_limit,
            block_limit: BlockBudget::DEFAULT.block_limit,
            guest_mode: GuestMode::X86_64,
            single_instruction: false,
            record_source_map: false,
            code_validation: CodeValidation::None,
        }
    }

    #[must_use]
    #[inline]
    pub const fn with_budget(mut self, budget: BlockBudget) -> Self {
        self.instruction_limit = budget.instruction_limit;
        self.block_limit = budget.block_limit;
        self
    }

    #[must_use]
    #[inline]
    pub const fn with_single_instruction(mut self) -> Self {
        self.instruction_limit = 1;
        self.block_limit = 1;
        self.single_instruction = true;
        self
    }

    #[must_use]
    #[inline]
    pub const fn with_guest_mode(mut self, guest_mode: GuestMode) -> Self {
        self.guest_mode = guest_mode;
        self
    }

    #[must_use]
    #[inline]
    pub const fn with_code_validation(mut self, validation: CodeValidation) -> Self {
        self.code_validation = validation;
        self
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum EntrypointAccess {
    /// Internal metadata label only; runtime lookup must not resume here.
    Internal,
    /// Primary lookup may resume here through the cache/dispatcher ABI.
    PrimaryCache,
    /// Primary lookup may resume here and JIT blocks may direct-link here.
    PrimaryDirect,
}

impl EntrypointAccess {
    #[must_use]
    #[inline]
    pub const fn primary(direct_link: bool) -> Self {
        if direct_link {
            Self::PrimaryDirect
        } else {
            Self::PrimaryCache
        }
    }

    #[must_use]
    #[inline]
    pub const fn is_primary(self) -> bool {
        matches!(self, Self::PrimaryCache | Self::PrimaryDirect)
    }

    #[must_use]
    #[inline]
    pub const fn allow_direct_link(self) -> bool {
        matches!(self, Self::PrimaryDirect)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntrypointTemplate {
    pub guest_rip: u64,
    pub dispatcher_offset: u32,
    pub linked_offset: u32,
    pub cache_offset: u32,
    pub access: EntrypointAccess,
}

impl EntrypointTemplate {
    #[must_use]
    #[inline]
    pub const fn primary_direct(
        guest_rip: u64,
        dispatcher_offset: u32,
        linked_offset: u32,
        cache_offset: u32,
    ) -> Self {
        Self {
            guest_rip,
            dispatcher_offset,
            linked_offset,
            cache_offset,
            access: EntrypointAccess::PrimaryDirect,
        }
    }

    #[must_use]
    #[inline]
    pub const fn primary_cache(
        guest_rip: u64,
        dispatcher_offset: u32,
        linked_offset: u32,
        cache_offset: u32,
    ) -> Self {
        Self {
            guest_rip,
            dispatcher_offset,
            linked_offset,
            cache_offset,
            access: EntrypointAccess::PrimaryCache,
        }
    }

    #[must_use]
    #[inline]
    pub const fn internal(
        guest_rip: u64,
        dispatcher_offset: u32,
        linked_offset: u32,
        cache_offset: u32,
    ) -> Self {
        Self {
            guest_rip,
            dispatcher_offset,
            linked_offset,
            cache_offset,
            access: EntrypointAccess::Internal,
        }
    }

    #[must_use]
    #[inline]
    pub const fn primary(
        guest_rip: u64,
        dispatcher_offset: u32,
        linked_offset: u32,
        cache_offset: u32,
        direct_link: bool,
    ) -> Self {
        Self {
            guest_rip,
            dispatcher_offset,
            linked_offset,
            cache_offset,
            access: EntrypointAccess::primary(direct_link),
        }
    }

    #[must_use]
    #[inline]
    pub const fn is_primary(self) -> bool {
        self.access.is_primary()
    }

    #[must_use]
    #[inline]
    pub const fn allow_direct_link(self) -> bool {
        self.access.allow_direct_link()
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ExecutableRange {
    pub start: u64,
    pub end: u64,
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct CodeImageId([u8; Self::LEN]);

impl CodeImageId {
    pub const LEN: usize = 32;

    #[must_use]
    pub const fn new(bytes: [u8; Self::LEN]) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; Self::LEN] {
        &self.0
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CodeImage {
    pub id: CodeImageId,
    pub base: u64,
    pub end: u64,
}

impl CodeImage {
    #[must_use]
    pub const fn new(id: CodeImageId, base: u64, end: u64) -> Option<Self> {
        if base < end {
            Some(Self { id, base, end })
        } else {
            None
        }
    }

    #[must_use]
    pub const fn contains(self, address: u64) -> bool {
        address >= self.base && address < self.end
    }

    #[must_use]
    pub const fn rva(self, address: u64) -> Option<u64> {
        if self.contains(address) {
            Some(address - self.base)
        } else {
            None
        }
    }
}

impl ExecutableRange {
    #[must_use]
    #[inline]
    pub const fn contains(self, guest_rip: u64) -> bool {
        guest_rip >= self.start && guest_rip < self.end
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum FrontendMemoryError {
    Unmapped,
    NotExecutable,
    Fault,
}

/// Execution domain selected for a statically known control-flow target.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum StaticTarget {
    #[default]
    Translated,
    Native,
}

/// Per-instruction override supplied by guest image metadata.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
#[repr(u8)]
pub enum MemoryOrderOverride {
    /// Use the translation profile's default ordering.
    #[default]
    Inherit = 0,
    /// The instruction is covered by metadata and needs no software TSO ordering.
    Relaxed = 1,
    /// The instruction is listed as a volatile access and must remain ordered.
    Ordered = 2,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct NativeTransfer {
    pub cache_entry: u64,
    pub resume_entry: u64,
    pub resume_value: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default)]
pub struct MemoryPerms(u8);

impl MemoryPerms {
    pub const READ: Self = Self(1 << 0);
    pub const WRITE: Self = Self(1 << 1);
    pub const EXEC: Self = Self(1 << 2);

    #[must_use]
    #[inline]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[must_use]
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl BitOr for MemoryPerms {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for MemoryPerms {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for MemoryPerms {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for MemoryPerms {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SmcWriteAlias {
    pub write_start: u64,
    pub write_end: u64,
    pub exec_start: u64,
    pub exec_end: u64,
    pub write_perms: MemoryPerms,
}

/// Read-only guest code view consumed by the translation pipeline.
///
/// Compilation must not depend on runtime memory management, fault delivery,
/// debugging, or self-modifying-code policy. Frontends expose those services
/// separately through [`Frontend`].
pub trait CodeSource: Sync {
    /// Prefer an external guest branch at an existing reusable entry.
    /// This is a compile-time hint, not a promise that the target stays cached.
    #[inline]
    fn may_reuse_translation_in(&self, _start: u64, _end: u64) -> bool {
        true
    }

    fn reuse_translation_at(&self, _guest_rip: u64) -> bool {
        false
    }

    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError>;

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError>;

    /// Whether [`Self::static_executable_range`] can return a range.
    #[inline]
    fn supplies_static_executable_ranges(&self) -> bool {
        false
    }

    /// Contiguous executable range backed by a static image mapping.
    /// Anonymous JIT mappings should return `None`.
    #[inline]
    fn static_executable_range(&self, _guest_address: u64) -> Option<ExecutableRange> {
        None
    }

    /// Stable content identity and mapping base for a cacheable executable image.
    /// Returning `None` keeps compilation process-local.
    #[inline]
    fn code_image(&self, _guest_address: u64) -> Option<CodeImage> {
        None
    }

    /// Stable frontend policy affecting generated code for this image.
    /// Returning `None` keeps compilation process-local until the policy is stable.
    #[inline]
    fn cache_guest_profile(&self, _image: CodeImage) -> Option<u64> {
        Some(0)
    }

    /// Return whether the image digest covers every executable byte.
    #[inline]
    fn cache_image_covers_source(&self, _image: CodeImage) -> bool {
        false
    }

    /// Return whether every decoded guest-code range can be reused in another
    /// process that maps the same image at a different address.
    ///
    /// Frontends override this for loader-relocated or otherwise process-local
    /// instruction bytes. The runtime checks both imported and newly compiled
    /// artifacts, after the backend has reported the complete covered ranges.
    #[inline]
    fn cache_artifact_ranges_are_portable(
        &self,
        _image: CodeImage,
        _ranges: &[GuestRange],
    ) -> bool {
        true
    }

    /// Classify a statically known control-flow target.
    ///
    /// Most frontends translate every guest target. Hybrid frontends can mark
    /// targets that must leave translated execution and resume native code.
    #[inline]
    fn classify_static_target(&self, _guest_rip: u64) -> StaticTarget {
        StaticTarget::Translated
    }

    /// Whether per-instruction memory-order queries can differ from `Inherit`.
    #[inline]
    fn has_memory_order_overrides(&self) -> bool {
        false
    }

    /// Override memory ordering for one decoded guest instruction.
    ///
    /// Image metadata may relax instructions inside a complete valid range while
    /// retaining ordering for explicitly listed volatile accesses.
    #[inline]
    fn memory_order_override(&self, _guest_rip: u64) -> MemoryOrderOverride {
        MemoryOrderOverride::Inherit
    }

    #[inline]
    fn fill_memory_order_overrides(&self, guest_rips: &[u64], out: &mut [MemoryOrderOverride]) {
        for (&guest_rip, slot) in guest_rips.iter().zip(out.iter_mut()) {
            *slot = self.memory_order_override(guest_rip);
        }
    }

    #[inline]
    fn has_read_only_data(&self) -> bool {
        false
    }

    #[inline]
    fn is_read_only_data(&self, _guest_address: u64) -> bool {
        false
    }

    #[inline]
    fn target_requires_code_validation(&self, _guest_rip: u64) -> bool {
        false
    }
}

/// Process-wide services required by the runtime.
pub trait Frontend: CodeSource {
    #[inline]
    fn read_memory(&self, guest_addr: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        self.read_code(guest_addr, dst)
    }

    #[inline]
    fn query_memory_perms(&self, _guest_addr: u64) -> Result<MemoryPerms, FrontendMemoryError> {
        Ok(MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC)
    }

    /// Whether direct translations starting at `guest_rip` must validate their
    /// source bytes on every entry. Frontends should answer from the same
    /// mapping metadata used by `query_executable_range` rather than issuing a
    /// second memory query.
    #[inline]
    fn requires_code_validation(&self, _guest_rip: u64) -> bool {
        false
    }

    #[inline]
    fn smc_write_aliases(&self, _range: GuestRange) -> Vec<SmcWriteAlias> {
        Vec::new()
    }

    #[inline]
    fn debug_breakpoint_at(&self, _guest_rip: u64) -> bool {
        false
    }

    #[inline]
    fn has_debug_breakpoints(&self) -> bool {
        false
    }
}

pub trait FrontendThread {
    /// Marks the exact interval in which host execution is running translated
    /// guest code rather than frontend/runtime code.
    #[inline]
    fn enter_translated_code(&self) {}

    #[inline]
    fn leave_translated_code(&self) {}

    /// Select the decode mode for the current architectural context.
    ///
    /// Most frontends run a single mode per process and should use
    /// `default_mode`. Mixed-mode frontends such as Linux WoW64 can inspect
    /// segment state and return `GuestMode::X86` for compatibility-mode code.
    #[inline]
    fn guest_mode_for_context(
        &self,
        _guest_context: &GuestContext,
        default_mode: GuestMode,
    ) -> GuestMode {
        default_mode
    }

    #[inline]
    fn segment_descriptor(&self, _selector: u16) -> Option<SegmentDescriptor> {
        None
    }

    /// Refresh effective FS/GS bases after guest code modified their visible
    /// selectors and terminated the current block.
    ///
    /// `dirty_mask` contains [`crate::context::SEGMENT_BASE_DIRTY_FS`] and/or
    /// [`crate::context::SEGMENT_BASE_DIRTY_GS`]. Implementations should update
    /// `guest_context.fs_base` / `gs_base` for the bits they handle and return
    /// the subset they resolved.
    fn refresh_segment_bases(&self, _guest_context: &mut GuestContext, _dirty_mask: u8) -> u8 {
        0
    }

    /// Apply frontend-managed thread state to the guest context before
    /// entering translated code.
    #[inline]
    fn prepare_guest_context(&self, guest_context: &mut GuestContext) {
        let dirty = guest_context.segment_base_dirty;
        if dirty != 0 {
            let handled = self.refresh_segment_bases(guest_context, dirty);
            guest_context.segment_base_dirty &= !handled;
        }
    }

    /// Apply frontend-managed thread state for the mode selected for this
    /// entry. Mixed-mode frontends can use `guest_mode` to keep long-mode and
    /// compat-mode segment semantics separate.
    #[inline]
    fn prepare_guest_context_for_mode(
        &self,
        guest_context: &mut GuestContext,
        _guest_mode: GuestMode,
    ) {
        self.prepare_guest_context(guest_context);
    }

    /// Whether translated code may transfer directly to another compiled block
    /// without returning through the frontend thread boundary.
    ///
    /// Frontends with mode-dependent thread state can return `false` when a
    /// linked transfer would skip state preparation required by the target.
    #[inline]
    fn can_link_transfer(
        &self,
        _guest_context: &GuestContext,
        _default_mode: GuestMode,
        _target_mode: GuestMode,
    ) -> bool {
        true
    }

    /// Resolve a frontend entry received from native code.
    #[inline]
    fn resolve_entry_target(&mut self, guest_rip: u64) -> u64 {
        guest_rip
    }

    /// Resolve a dynamic control-flow target before cache lookup or compilation.
    /// Frontends should only rewrite addresses confirmed by an earlier native entry.
    #[inline]
    fn canonicalize_transfer_target(&mut self, guest_rip: u64) -> u64 {
        guest_rip
    }

    /// Resolve a dynamic guest target to a frontend-owned native fast path.
    ///
    /// The runtime still compiles the guest entry before calling this hook so
    /// normal code invalidation continues to clear the corresponding cache.
    #[inline]
    fn resolve_native_transfer(
        &self,
        _guest_rip: u64,
        _direct_call: bool,
    ) -> Option<NativeTransfer> {
        None
    }
}

pub trait CompileOutput {
    fn code_words(&self) -> &[u32];
    fn guest_start(&self) -> u64;
    fn guest_end(&self) -> u64;
    fn instruction_count(&self) -> u16;
    fn cut_at_budget(&self) -> bool;
    fn entrypoints(&self) -> &[EntrypointTemplate];

    #[inline]
    fn cache_exportable(&self) -> bool {
        true
    }

    /// Whether a call of this unit pushes a host return address into its own
    /// code onto the call/return stack. Retiring a unit that pushes none
    /// cannot leave a stale return target there. Unknown means it may.
    #[inline]
    fn pushes_callret(&self) -> bool {
        true
    }

    #[inline]
    fn code_version(&self) -> Option<&CodeVersion> {
        None
    }

    #[inline]
    fn primary_entrypoint(&self) -> Option<EntrypointTemplate> {
        self.entrypoints().first().copied().filter(|entrypoint| {
            entrypoint.guest_rip == self.guest_start()
                && entrypoint.dispatcher_offset == 0
                && entrypoint.is_primary()
        })
    }

    #[inline]
    fn primary_direct_link_entrypoint(&self) -> Option<EntrypointTemplate> {
        self.primary_entrypoint()
            .filter(|entrypoint| entrypoint.allow_direct_link())
    }

    #[inline]
    fn primary_entrypoint_count(&self) -> u16 {
        u16::try_from(
            self.entrypoints()
                .iter()
                .filter(|entrypoint| entrypoint.is_primary())
                .count(),
        )
        .unwrap_or(u16::MAX)
    }

    #[inline]
    fn direct_link_entrypoint_count(&self) -> u16 {
        u16::try_from(
            self.entrypoints()
                .iter()
                .filter(|entrypoint| entrypoint.allow_direct_link())
                .count(),
        )
        .unwrap_or(u16::MAX)
    }

    #[inline]
    fn covered_ranges(&self) -> &[GuestRange] {
        &[]
    }

    #[inline]
    fn epilogue_offset(&self) -> u32 {
        0
    }

    #[inline]
    fn split_code_offset(&self) -> Option<u32> {
        None
    }

    #[inline]
    fn relocate_split_code(
        &self,
        _hot_dst: &mut [u32],
        _cold_dst: &mut [u32],
        _gap_bytes: u32,
    ) -> bool {
        false
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct LinkExit {
    pub target_rip: u64,
    pub exit_rip: u64,
    pub exit_tag: ExitTag,
}

/// Compilation-only view of a backend.
///
/// Tools that never publish or execute code can depend on this contract without
/// coupling to runtime linking, invalidation, or guest-entry services.
pub trait Compiler: Sync {
    type Error;
    type Output: CompileOutput;

    fn compile(
        &self,
        request: CompileRequest,
        code: &dyn CodeSource,
    ) -> Result<Self::Output, Self::Error>;

    /// Compile under backend-defined execution state. Compilers that specialize
    /// code by architectural state override this together with [`Compiler::context`].
    #[inline]
    fn compile_in(
        &self,
        request: CompileRequest,
        code: &dyn CodeSource,
        _context: TranslationContext,
    ) -> Result<Self::Output, Self::Error> {
        self.compile(request, code)
    }

    /// Compile an output whose process-dependent addresses are described by
    /// backend relocation metadata. Backends without a portable form retain
    /// the normal compilation path and can decline export after compilation.
    #[inline]
    fn compile_cacheable_in(
        &self,
        request: CompileRequest,
        code: &dyn CodeSource,
        context: TranslationContext,
        _requirements: crate::artifact_cache::ArtifactRequirements,
    ) -> Result<Self::Output, Self::Error> {
        self.compile_in(request, code, context)
    }

    /// Compatibility namespace for portable artifacts produced by this backend.
    #[inline]
    fn cache_namespace(
        &self,
        _guest_mode: GuestMode,
        _context: TranslationContext,
    ) -> Option<code_cache::ArtifactNamespace> {
        None
    }

    #[inline]
    fn export_cache_artifact(
        &self,
        _output: &Self::Output,
        _image: CodeImage,
        _guest_code: &[code_cache::GuestCodeRange],
    ) -> Option<code_cache::PortableArtifact> {
        None
    }

    /// Reconstruct an output for this process from a portable artifact.
    #[inline]
    fn decode_cache_artifact(&self, _artifact: &[u8], _image: CodeImage) -> Option<Self::Output> {
        None
    }

    /// Reconstruct metadata for code already present in an executable mapping.
    #[inline]
    fn decode_mapped_cache_artifact(
        &self,
        _code: MappedCode,
        _metadata: &[u8],
        _image: CodeImage,
    ) -> Option<Self::Output> {
        None
    }

    /// Classify guest state that affects generated code but is not part of the
    /// frontend guest mode.
    #[inline]
    fn context(&self, _guest_context: &GuestContext) -> TranslationContext {
        TranslationContext::BASELINE
    }

    /// Convert a compilation failure caused by guest execution into an
    /// architectural exception. Internal compiler failures return `None`.
    #[inline]
    fn execution_fault(&self, _error: &Self::Error) -> Option<ExecutionFault> {
        None
    }
}

pub trait Backend: Compiler {
    /// Backend code shared by every compiled unit in this engine.
    #[inline]
    fn shared_code(&self) -> &[u32] {
        &[]
    }

    /// Publish metadata required to execute code safely before any cache entry
    /// or direct link can make that code visible to another thread.
    #[inline]
    fn on_code_region_published(&self, _pool: CodeRegionStubPool) {}

    #[inline]
    fn on_code_published(&self, _output: &mut Self::Output, _entry_addr: u64) {}

    #[inline]
    fn on_code_published_layout(&self, output: &mut Self::Output, layout: PublishedCodeLayout) {
        self.on_code_published(output, layout.hot_base.get());
    }

    #[inline]
    fn on_block_published(&self, _output: Self::Output, _entry_addr: u64) {}

    /// Called when a compiled block is published for ephemeral execution
    /// (for example single-step mode) and therefore must not participate in
    /// cache/link registration. Backends can still use this to register fault
    /// metadata required to recover host faults back into guest traps.
    #[inline]
    fn on_ephemeral_block_published(&self, _output: Self::Output, _entry_addr: u64) {}

    /// Called when a compiled block is invalidated from the cache. Backends can
    /// use the guest range to unlink incoming edges and the host entry address
    /// to drop fault/patch metadata.
    #[inline]
    fn on_block_invalidated(&self, _block: CompiledBlock) {}

    /// Called before a previously invalidated block is made visible again.
    #[inline]
    fn on_block_republished(&self, _block: CompiledBlock) {}

    /// Reports a cold transfer before its target is resolved and linked.
    #[inline]
    fn on_transfer_miss(
        &self,
        _source_rip: u64,
        _target_rip: u64,
        _exit_tag: ExitTag,
        _context: &GuestContext,
    ) {
    }

    #[inline]
    fn patch_direct_call_site(
        &self,
        _link_site: u64,
        _linked_target_addr: u64,
        _cache_target_addr: u64,
    ) -> bool {
        false
    }

    #[inline]
    fn link_exit(&self, _link_site: u64) -> Option<LinkExit> {
        None
    }

    #[inline]
    fn runtime_linking_enabled(&self) -> bool {
        true
    }

    /// Refresh backend-owned JIT entry addresses before translated code runs.
    #[inline]
    fn prepare_guest_context(&self, _guest_context: &mut GuestContext, _shared_code_entry: u64) {}
}

impl<B> Compiler for alloc::sync::Arc<B>
where
    B: Compiler + ?Sized + Send + Sync,
{
    type Error = B::Error;
    type Output = B::Output;

    #[inline]
    fn compile(
        &self,
        request: CompileRequest,
        code: &dyn CodeSource,
    ) -> Result<Self::Output, Self::Error> {
        B::compile(self.as_ref(), request, code)
    }

    #[inline]
    fn compile_in(
        &self,
        request: CompileRequest,
        code: &dyn CodeSource,
        context: TranslationContext,
    ) -> Result<Self::Output, Self::Error> {
        B::compile_in(self.as_ref(), request, code, context)
    }

    #[inline]
    fn compile_cacheable_in(
        &self,
        request: CompileRequest,
        code: &dyn CodeSource,
        context: TranslationContext,
        requirements: crate::artifact_cache::ArtifactRequirements,
    ) -> Result<Self::Output, Self::Error> {
        B::compile_cacheable_in(self.as_ref(), request, code, context, requirements)
    }

    #[inline]
    fn cache_namespace(
        &self,
        guest_mode: GuestMode,
        context: TranslationContext,
    ) -> Option<code_cache::ArtifactNamespace> {
        B::cache_namespace(self.as_ref(), guest_mode, context)
    }

    #[inline]
    fn export_cache_artifact(
        &self,
        output: &Self::Output,
        image: CodeImage,
        guest_code: &[code_cache::GuestCodeRange],
    ) -> Option<code_cache::PortableArtifact> {
        B::export_cache_artifact(self.as_ref(), output, image, guest_code)
    }

    #[inline]
    fn decode_cache_artifact(&self, artifact: &[u8], image: CodeImage) -> Option<Self::Output> {
        B::decode_cache_artifact(self.as_ref(), artifact, image)
    }

    #[inline]
    fn decode_mapped_cache_artifact(
        &self,
        code: MappedCode,
        metadata: &[u8],
        image: CodeImage,
    ) -> Option<Self::Output> {
        B::decode_mapped_cache_artifact(self.as_ref(), code, metadata, image)
    }

    #[inline]
    fn context(&self, guest_context: &GuestContext) -> TranslationContext {
        B::context(self.as_ref(), guest_context)
    }

    #[inline]
    fn execution_fault(&self, error: &Self::Error) -> Option<ExecutionFault> {
        B::execution_fault(self.as_ref(), error)
    }
}

impl<B> Backend for alloc::sync::Arc<B>
where
    B: Backend + ?Sized + Send + Sync,
{
    #[inline]
    fn shared_code(&self) -> &[u32] {
        B::shared_code(self.as_ref())
    }

    #[inline]
    fn on_code_region_published(&self, pool: CodeRegionStubPool) {
        B::on_code_region_published(self.as_ref(), pool);
    }

    #[inline]
    fn on_code_published(&self, output: &mut Self::Output, entry_addr: u64) {
        B::on_code_published(self.as_ref(), output, entry_addr);
    }

    #[inline]
    fn on_code_published_layout(&self, output: &mut Self::Output, layout: PublishedCodeLayout) {
        B::on_code_published_layout(self.as_ref(), output, layout);
    }

    #[inline]
    fn on_block_published(&self, output: Self::Output, entry_addr: u64) {
        B::on_block_published(self.as_ref(), output, entry_addr);
    }

    #[inline]
    fn on_ephemeral_block_published(&self, output: Self::Output, entry_addr: u64) {
        B::on_ephemeral_block_published(self.as_ref(), output, entry_addr);
    }

    #[inline]
    fn on_block_invalidated(&self, block: CompiledBlock) {
        B::on_block_invalidated(self.as_ref(), block);
    }

    #[inline]
    fn on_block_republished(&self, block: CompiledBlock) {
        B::on_block_republished(self.as_ref(), block);
    }

    #[inline]
    fn on_transfer_miss(
        &self,
        source_rip: u64,
        target_rip: u64,
        exit_tag: ExitTag,
        context: &GuestContext,
    ) {
        B::on_transfer_miss(self.as_ref(), source_rip, target_rip, exit_tag, context);
    }

    #[inline]
    fn patch_direct_call_site(
        &self,
        link_site: u64,
        linked_target_addr: u64,
        cache_target_addr: u64,
    ) -> bool {
        B::patch_direct_call_site(
            self.as_ref(),
            link_site,
            linked_target_addr,
            cache_target_addr,
        )
    }

    #[inline]
    fn link_exit(&self, link_site: u64) -> Option<LinkExit> {
        B::link_exit(self.as_ref(), link_site)
    }

    #[inline]
    fn runtime_linking_enabled(&self) -> bool {
        B::runtime_linking_enabled(self.as_ref())
    }

    #[inline]
    fn prepare_guest_context(&self, guest_context: &mut GuestContext, shared_code_entry: u64) {
        B::prepare_guest_context(self.as_ref(), guest_context, shared_code_entry);
    }
}

#[cfg(test)]
mod tests {
    use super::{CodeImage, CodeImageId, SegmentDescriptor};

    #[test]
    fn code_image_rva_is_bounded_by_mapping() {
        let image = CodeImage::new(CodeImageId::new([7; CodeImageId::LEN]), 0x1000, 0x3000)
            .unwrap_or_else(|| unreachable!("test mapping is valid"));
        assert_eq!(image.rva(0x1000), Some(0));
        assert_eq!(image.rva(0x2fff), Some(0x1fff));
        assert_eq!(image.rva(0x3000), None);
        assert_eq!(CodeImage::new(image.id, 0x3000, 0x3000), None);
    }

    #[test]
    fn segment_limit_expands_page_granularity() {
        let raw = 0x3456 | (0x7 << 48) | (0x3 << 40) | (1 << 44) | (3 << 45) | (1 << 55);
        assert_eq!(
            SegmentDescriptor::from_raw(raw).limit(0x2b, 3),
            Some(0x7345_6fff)
        );
    }

    #[test]
    fn segment_limit_rejects_inaccessible_descriptor() {
        let raw = 0xffff | (0x3 << 40) | (1 << 44) | (1 << 45);
        assert_eq!(SegmentDescriptor::from_raw(raw).limit(0x2b, 3), None);
    }

    #[test]
    fn segment_limit_accepts_conforming_code_across_privilege_levels() {
        let raw = 0xffff | (0xe << 40) | (1 << 44);
        assert_eq!(
            SegmentDescriptor::from_raw(raw).limit(0x2b, 3),
            Some(0xffff)
        );
    }
}
