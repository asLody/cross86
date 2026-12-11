mod allocation;
mod condition;
mod layout;
mod lower;
mod output;
mod scratch;
mod selection;
mod source_map;


use aarch64_asm::AssembleError;
use aarch64_ir::{
    BlockId, InstId, Opcode, StateSlot, SuperBlock, Type, ValueDef, ValueId, VectorConstantKind,
    X87ComplexOp, X87PopCount,
};

use crate::{Gpr, GprClass, RegisterClass, RegisterSet, VectorClass, VectorRegister};

use self::allocation::Allocation;
use self::layout::Layout;
pub use self::output::{
    CodeBufferState, CodegenTiming, CompiledBlockEntry, CompiledCode, CompiledCodeParts,
    CompiledExit, CompiledExitTarget, CompiledFault, CompiledFaultKind, CompiledFlagRef,
    CompiledFlagSnapshot, CompiledFlags, CompiledMemoryFault, CompiledRecoveryValue,
    CompiledStatepoint, CompiledTsoPatch, GuestAddressSlot, MemoryAccessKind, RecoveryImmediate,
    RecoveryScalar,
};
pub use self::source_map::{
    CompiledSourceMap, CompiledSourceMapEntry, SourceMapHeader, SourceMapView,
};

pub use self::allocation::{AllocationError, SpillSlot};
pub use self::scratch::BufferPool;

/// Registers available to one physical register class.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct RegisterBank<C> {
    pub(super) allocatable: RegisterSet<C>,
    pub(super) scratch: RegisterSet<C>,
}

impl<C: RegisterClass> RegisterBank<C> {
    #[must_use]
    pub const fn new(allocatable: RegisterSet<C>, scratch: RegisterSet<C>) -> Option<Self> {
        if allocatable.bits() & scratch.bits() == 0 {
            Some(Self {
                allocatable,
                scratch,
            })
        } else {
            None
        }
    }
}

/// Byte offset of a guest-state value from the configured state base.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct StateOffset(u32);

impl StateOffset {
    #[must_use]
    pub const fn new(offset: u32) -> Self {
        Self(offset)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Runtime interrupt poll emitted at selected translated control-flow boundaries.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct InterruptPoll {
    doorbell: StateOffset,
    trap: u16,
}

impl InterruptPoll {
    #[must_use]
    pub const fn new(doorbell: StateOffset, trap: u16) -> Self {
        Self { doorbell, trap }
    }

    #[must_use]
    pub const fn doorbell(self) -> StateOffset {
        self.doorbell
    }

    #[must_use]
    pub const fn trap(self) -> u16 {
        self.trap
    }
}

/// Memory layout required by stateful x87 stack operations.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct X87StateBinding {
    stack: StateOffset,
    metadata: StateOffset,
    status: StateOffset,
    control: StateOffset,
    precise_signexp: StateOffset,
    precise_signif: StateOffset,
    ext80_reg_entry: Option<StateOffset>,
    ext80_spill: Option<StateOffset>,
}

impl X87StateBinding {
    #[must_use]
    pub const fn new(
        stack: StateOffset,
        metadata: StateOffset,
        status: StateOffset,
        control: StateOffset,
        precise_signexp: StateOffset,
        precise_signif: StateOffset,
    ) -> Self {
        Self {
            stack,
            metadata,
            status,
            control,
            precise_signexp,
            precise_signif,
            ext80_reg_entry: None,
            ext80_spill: None,
        }
    }

    #[must_use]
    pub const fn with_ext80_reg_entry(mut self, entry: StateOffset) -> Self {
        self.ext80_reg_entry = Some(entry);
        self
    }

    #[must_use]
    pub const fn ext80_reg_entry(self) -> Option<StateOffset> {
        self.ext80_reg_entry
    }

    #[must_use]
    pub const fn with_ext80_spill(mut self, spill: StateOffset) -> Self {
        self.ext80_spill = Some(spill);
        self
    }

    #[must_use]
    pub const fn ext80_spill(self) -> Option<StateOffset> {
        self.ext80_spill
    }

    #[must_use]
    pub const fn stack(self) -> StateOffset {
        self.stack
    }

    #[must_use]
    pub const fn metadata(self) -> StateOffset {
        self.metadata
    }

    #[must_use]
    pub const fn status(self) -> StateOffset {
        self.status
    }

    #[must_use]
    pub const fn control(self) -> StateOffset {
        self.control
    }

    #[must_use]
    pub const fn precise_signexp(self) -> StateOffset {
        self.precise_signexp
    }

    #[must_use]
    pub const fn precise_signif(self) -> StateOffset {
        self.precise_signif
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct HelperBinding {
    table: StateOffset,
    entry: StateOffset,
    argument: u64,
    context_arguments: [Option<StateOffset>; 3],
    preserving_entry: Option<StateOffset>,
    direct_jit_entry: Option<StateOffset>,
}

/// Runtime helper and state slot used when native random instructions are unavailable.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct RandomFallbackBinding {
    helper: HelperBinding,
    result: StateOffset,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct RuntimeCallBinding {
    table: StateOffset,
    gate: StateOffset,
    context: StateOffset,
    entry: StateOffset,
}

impl RuntimeCallBinding {
    #[must_use]
    pub const fn new(
        table: StateOffset,
        gate: StateOffset,
        context: StateOffset,
        entry: StateOffset,
    ) -> Self {
        Self {
            table,
            gate,
            context,
            entry,
        }
    }

    #[must_use]
    pub const fn table(self) -> StateOffset {
        self.table
    }

    #[must_use]
    pub const fn gate(self) -> StateOffset {
        self.gate
    }

    #[must_use]
    pub const fn context(self) -> StateOffset {
        self.context
    }

    #[must_use]
    pub const fn entry(self) -> StateOffset {
        self.entry
    }
}

impl HelperBinding {
    #[must_use]
    pub const fn new(table: StateOffset, entry: StateOffset, argument: u64) -> Self {
        Self {
            table,
            entry,
            argument,
            context_arguments: [None; 3],
            preserving_entry: None,
            direct_jit_entry: None,
        }
    }

    #[must_use]
    pub const fn with_context_argument(mut self, index: usize, slot: StateOffset) -> Self {
        assert!(index < self.context_arguments.len());
        self.context_arguments[index] = Some(slot);
        self
    }

    #[must_use]
    pub const fn with_preserving_entry(mut self, entry: StateOffset) -> Self {
        self.preserving_entry = Some(entry);
        self
    }

    #[must_use]
    pub const fn table(self) -> StateOffset {
        self.table
    }

    #[must_use]
    pub const fn entry(self) -> StateOffset {
        self.entry
    }

    #[must_use]
    pub const fn argument(self) -> u64 {
        self.argument
    }

    #[must_use]
    pub const fn context_argument(self, index: usize) -> Option<StateOffset> {
        self.context_arguments[index]
    }

    #[must_use]
    pub const fn preserving_entry(self) -> Option<StateOffset> {
        self.preserving_entry
    }

    #[must_use]
    pub const fn with_direct_jit_entry(mut self, entry: StateOffset) -> Self {
        self.direct_jit_entry = Some(entry);
        self
    }

    #[must_use]
    pub const fn direct_jit_entry(self) -> Option<StateOffset> {
        self.direct_jit_entry
    }
}

impl RandomFallbackBinding {
    #[must_use]
    pub const fn new(helper: HelperBinding, result: StateOffset) -> Self {
        Self { helper, result }
    }

    #[must_use]
    pub const fn helper(self) -> HelperBinding {
        self.helper
    }

    #[must_use]
    pub const fn result(self) -> StateOffset {
        self.result
    }
}

/// Convert FPSR to the six x86 exception bits, consuming the input register.
/// IOC stays at bit 0, IDC moves from bit 7 to bit 1, and DZC through IXC
/// move up one bit. The SIMD saturation flag is unrelated to FP exceptions.
pub(crate) fn emit_x86_fp_status(
    writer: &mut aarch64_asm::CodeWriter<'_>,
    fpsr: u8,
    flags: u8,
) -> Result<(), AssembleError> {
    debug_assert_ne!(fpsr, flags);
    aarch64_asm::jit!(writer;
        ubfx W(flags), W(fpsr), #7, #1;
        lsl W(flags), W(flags), #1;
        bfi W(flags), W(fpsr), #0, #1;
        ubfx W(fpsr), W(fpsr), #1, #4;
        orr W(flags), W(flags), W(fpsr), lsl #2
    )
}

/// Merge pending exceptions without clearing previously loaded status. DAZ
/// suppresses new denormal exceptions, including those from host FZ mode.
pub fn emit_mxcsr(
    writer: &mut aarch64_asm::CodeWriter<'_>,
    mxcsr: u8,
    fpsr: u8,
    flags: u8,
    dst: u8,
) -> Result<(), AssembleError> {
    debug_assert_ne!(mxcsr, fpsr);
    debug_assert_ne!(mxcsr, flags);
    emit_x86_fp_status(writer, fpsr, flags)?;
    aarch64_asm::jit!(writer;
        ubfx W(fpsr), W(mxcsr), #6, #1;
        bic W(flags), W(flags), W(fpsr), lsl #1;
        orr W(dst), W(mxcsr), W(flags)
    )
}

pub fn emit_preserving_call_stub(
    writer: &mut aarch64_asm::CodeWriter<'_>,
    clobbers: CallClobbers,
) -> Result<(), CompileError> {
    lower::emit_preserving_stub(writer, clobbers)
}

pub fn emit_preserving_gpr_call_stub(
    writer: &mut aarch64_asm::CodeWriter<'_>,
    gprs: RegisterSet<GprClass>,
) -> Result<(), CompileError> {
    lower::emit_preserving_gpr_stub(writer, gprs)
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum X87Helper {
    Complex(X87ComplexOp),
    InvalidResult,
    InvalidExchange,
    PushOverflow,
    EmptyCopyPush,
    InvalidStackStore,
    LoadExtended,
    LoadPackedBcd,
    LoadEnvironment {
        field_size: aarch64_ir::AccessSize,
    },
    LoadInteger64,
    StoreExtended,
    StorePackedBcd,
    StoreInteger,
    StoreFloat {
        size: aarch64_ir::AccessSize,
        pop_count: X87PopCount,
    },
    BinaryExt80,
    CompareExt80,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum AtomicHelper {
    Add { size: aarch64_ir::AccessSize },
    Sub { size: aarch64_ir::AccessSize },
    And { size: aarch64_ir::AccessSize },
    Or { size: aarch64_ir::AccessSize },
    Xor { size: aarch64_ir::AccessSize },
    Neg { size: aarch64_ir::AccessSize },
    Swap { size: aarch64_ir::AccessSize },
    CompareExchange { size: aarch64_ir::AccessSize },
}

impl AtomicHelper {
    #[must_use]
    pub const fn operation(self) -> u64 {
        let (op, size) = match self {
            Self::Add { size } => (0, size),
            Self::Sub { size } => (1, size),
            Self::And { size } => (2, size),
            Self::Or { size } => (3, size),
            Self::Xor { size } => (4, size),
            Self::Neg { size } => (5, size),
            Self::Swap { size } => (6, size),
            Self::CompareExchange { size } => (7, size),
        };
        let size = match size {
            aarch64_ir::AccessSize::Byte => 0,
            aarch64_ir::AccessSize::Word => 1,
            aarch64_ir::AccessSize::Dword => 2,
            aarch64_ir::AccessSize::Qword => 3,
            _ => 0,
        };
        size | (op << 8)
    }
}

/// Storage assigned to one guest-state value at compilation boundaries.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum StateBinding<R> {
    Register(R),
    Memory(StateOffset),
}

/// Native auxiliary flag state kept live across compiled-code transfers.
///
/// NZCV remains exclusively in PSTATE. PF and AF retain their raw producer
/// bytes in distinct fixed registers.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct NativeFlags {
    pf: Gpr,
    af: Gpr,
}

impl NativeFlags {
    #[must_use]
    pub const fn new(pf: Gpr, af: Gpr) -> Option<Self> {
        if pf.index() == af.index() {
            None
        } else {
            Some(Self { pf, af })
        }
    }

    #[must_use]
    pub const fn pf(self) -> Gpr {
        self.pf
    }

    #[must_use]
    pub const fn af(self) -> Gpr {
        self.af
    }
}

/// Compile-time guest-state layout.
///
/// Register bindings remain live across compiled code. Memory bindings are loaded on first use
/// and published only at exits, so internal code uses the normal SSA register allocator.
pub trait StateBindings {
    fn fixed_gprs(&self) -> RegisterSet<GprClass>;

    fn fixed_vectors(&self) -> RegisterSet<VectorClass>;

    fn flags(&self) -> NativeFlags;

    fn gpr(&self, slot: StateSlot, ty: Type) -> Option<StateBinding<Gpr>>;

    fn vector(&self, slot: StateSlot, ty: Type) -> Option<StateBinding<VectorRegister>>;

    fn vector_zero_status(&self, _slot: StateSlot) -> Option<(StateOffset, u8)> {
        None
    }

    fn vector_constant(&self, _kind: VectorConstantKind) -> Option<StateOffset> {
        None
    }

    fn xcr0(&self) -> Option<StateOffset> {
        None
    }

    fn x87(&self) -> Option<X87StateBinding> {
        None
    }

    fn x87_helper(&self, _helper: X87Helper) -> Option<HelperBinding> {
        None
    }

    fn atomic_helper(&self, _helper: AtomicHelper) -> Option<HelperBinding> {
        None
    }

    fn random_fallback(&self) -> Option<RandomFallbackBinding> {
        None
    }

    fn segment_limit(&self) -> Option<RuntimeCallBinding> {
        None
    }
}

#[derive(Copy, Clone, Debug)]
struct AtomicLockLayout {
    table: StateOffset,
    active: StateOffset,
    mask: u64,
}

/// Register assignment, state layout, and AArch64 ISA features for one compilation.
#[derive(Copy, Clone, Debug)]
pub struct CompileConfig {
    gprs: RegisterBank<GprClass>,
    vectors: RegisterBank<VectorClass>,
    result: Gpr,
    state_base: Gpr,
    spill_offset: u32,
    features: Aarch64Features,
    counter_scale: CounterScale,
    deadline_scale: CounterScale,
    source_map: bool,
    timer: Option<fn() -> u64>,
    interrupt_poll: Option<InterruptPoll>,
    block_entry_words: u8,
    indirect_exit_patch_words: u8,
    direct_call_exit_patch_words: u8,
    call_exit_patch_words: u8,
    return_exit_patch_words: u8,
    prologue_words: Option<fn(u32) -> Option<usize>>,
    prologue_extra_words: usize,
    native_flags: Option<NativeFlags>,
    call_clobbers: CallClobbers,
    host_page_size: u64,
    string_fault_semantics: StringFaultSemantics,
    x87_precision: X87Precision,
    track_x87_exception_status: bool,
    fuse_memory_across_instructions: bool,
    atomic_locks: Option<AtomicLockLayout>,
    dynamic_unaligned_tso_patches: bool,
    eager_tso_fallbacks: bool,
    precise_fault_flags: bool,
    simd_denormal_exceptions: bool,
    guest_address_slots: bool,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum StringFaultSemantics {
    Architectural,
    Windows,
}

impl StringFaultSemantics {
    #[must_use]
    pub const fn reflect_name(self) -> &'static str {
        match self {
            Self::Architectural => "Architectural",
            Self::Windows => "Windows",
        }
    }
}

/// Precision retained by the register-resident x87 stack.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum X87Precision {
    /// Preserve guest-visible 80-bit values in the precise sidecar.
    Extended,
    /// Execute and retain x87 values as native IEEE-754 binary64.
    Double,
}

impl X87Precision {
    #[must_use]
    pub const fn reflect_name(self) -> &'static str {
        match self {
            Self::Extended => "Extended",
            Self::Double => "Double",
        }
    }

    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        if name.eq_ignore_ascii_case("extended") {
            Some(Self::Extended)
        } else if name.eq_ignore_ascii_case("double") {
            Some(Self::Double)
        } else {
            None
        }
    }
}

/// JIT values carried in registers that a native helper call may overwrite.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CallClobbers {
    gprs: RegisterSet<GprClass>,
    vectors: RegisterSet<VectorClass>,
}

impl CallClobbers {
    pub const NONE: Self = Self {
        gprs: RegisterSet::EMPTY,
        vectors: RegisterSet::EMPTY,
    };

    #[must_use]
    pub const fn new(gprs: RegisterSet<GprClass>, vectors: RegisterSet<VectorClass>) -> Self {
        Self { gprs, vectors }
    }

    #[must_use]
    pub const fn gprs(self) -> RegisterSet<GprClass> {
        self.gprs
    }

    #[must_use]
    const fn union(self, other: Self) -> Self {
        Self {
            gprs: self.gprs.union(other.gprs),
            vectors: self.vectors.union(other.vectors),
        }
    }
}

/// Fixed-point conversion from the host architectural counter to guest ticks.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CounterScale {
    multiplier: u64,
    shift: u8,
}

impl CounterScale {
    pub const IDENTITY: Self = Self::new(1, 0);

    #[must_use]
    pub const fn new(multiplier: u64, shift: u8) -> Self {
        assert!(multiplier != 0, "counter multiplier must be non-zero");
        assert!(shift < 64, "counter shift must fit a 128-bit extract");
        Self { multiplier, shift }
    }

    #[must_use]
    const fn is_identity(self) -> bool {
        self.multiplier == 1 && self.shift == 0
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(transparent)]
pub struct Aarch64Features(u16);

impl Aarch64Features {
    pub const BASELINE: Self = Self::LSE;
    pub const RCPC: Self = Self(1 << 0);
    pub const RCPC2: Self = Self(1 << 1);
    pub const LSE: Self = Self(1 << 2);
    pub const FRINTTS: Self = Self(1 << 3);
    pub const AFP: Self = Self(1 << 4);
    pub const FLAGM: Self = Self(1 << 5);
    pub const FLAGM2: Self = Self(1 << 6);
    pub const RNG: Self = Self(1 << 7);
    pub const CACHE_MAINTENANCE: Self = Self(1 << 8);
    pub const CRC32: Self = Self(1 << 9);
    pub const RPRES: Self = Self(1 << 10);
    pub const FP16: Self = Self(1 << 11);
    pub const FCMA: Self = Self(1 << 12);
    pub const WFXT: Self = Self(1 << 13);
    pub const AVOID_LDAPUR: Self = Self(1 << 14);
    pub const LSE2: Self = Self(1 << 15);

    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl CompileConfig {
    #[must_use]
    pub const fn new(
        gprs: RegisterBank<GprClass>,
        vectors: RegisterBank<VectorClass>,
        result: Gpr,
        state_base: Gpr,
    ) -> Option<Self> {
        if !gprs.scratch.contains(result)
            || result.index() == state_base.index()
            || gprs.allocatable.contains(state_base)
            || gprs.scratch.contains(state_base)
        {
            None
        } else {
            Some(Self {
                gprs,
                vectors,
                result,
                state_base,
                spill_offset: 0,
                features: Aarch64Features::BASELINE,
                counter_scale: CounterScale::IDENTITY,
                deadline_scale: CounterScale::IDENTITY,
                source_map: false,
                timer: None,
                interrupt_poll: None,
                block_entry_words: 0,
                indirect_exit_patch_words: 1,
                direct_call_exit_patch_words: 1,
                call_exit_patch_words: 1,
                return_exit_patch_words: 1,
                prologue_words: None,
                prologue_extra_words: 0,
                native_flags: None,
                call_clobbers: CallClobbers::NONE,
                host_page_size: 4096,
                string_fault_semantics: StringFaultSemantics::Architectural,
                x87_precision: X87Precision::Extended,
                track_x87_exception_status: true,
                fuse_memory_across_instructions: false,
                atomic_locks: None,
                dynamic_unaligned_tso_patches: true,
                eager_tso_fallbacks: false,
                precise_fault_flags: true,
                simd_denormal_exceptions: false,
                guest_address_slots: false,
            })
        }
    }

    #[must_use]
    pub const fn with_features(mut self, features: Aarch64Features) -> Self {
        self.features = features;
        self
    }

    #[must_use]
    pub const fn with_call_clobbers(mut self, clobbers: CallClobbers) -> Self {
        self.call_clobbers = self.call_clobbers.union(clobbers);
        self
    }

    #[must_use]
    pub const fn with_host_page_size(mut self, size: u64) -> Self {
        assert!(
            size.is_power_of_two(),
            "host page size must be a power of two"
        );
        self.host_page_size = size;
        self
    }

    #[must_use]
    pub const fn with_string_fault_semantics(mut self, semantics: StringFaultSemantics) -> Self {
        self.string_fault_semantics = semantics;
        self
    }

    #[must_use]
    pub const fn with_cross_instruction_memory_fusion(mut self, enabled: bool) -> Self {
        self.fuse_memory_across_instructions = enabled;
        self
    }

    /// The table uses the masked operand address as a byte offset. The active
    /// slot lets fault recovery release the lock if control leaves the block.
    #[must_use]
    pub const fn with_atomic_locks(
        mut self,
        table: StateOffset,
        active: StateOffset,
        mask: u64,
    ) -> Self {
        self.atomic_locks = Some(AtomicLockLayout {
            table,
            active,
            mask,
        });
        self
    }

    #[must_use]
    pub const fn with_dynamic_unaligned_tso_patches(mut self, enabled: bool) -> Self {
        self.dynamic_unaligned_tso_patches = enabled;
        self
    }

    #[must_use]
    pub const fn with_eager_tso_fallbacks(mut self, enabled: bool) -> Self {
        self.eager_tso_fallbacks = enabled;
        self
    }

    #[must_use]
    pub const fn with_simd_denormal_exceptions(mut self, enabled: bool) -> Self {
        self.simd_denormal_exceptions = enabled;
        self
    }

    fn software_denormal_checks(&self) -> bool {
        self.simd_denormal_exceptions && !self.features.contains(Aarch64Features::AFP)
    }

    #[must_use]
    pub const fn with_precise_fault_flags(mut self, enabled: bool) -> Self {
        self.precise_fault_flags = enabled;
        self
    }

    #[must_use]
    pub const fn with_guest_address_slots(mut self, enabled: bool) -> Self {
        self.guest_address_slots = enabled;
        self
    }

    #[must_use]
    pub const fn with_x87_precision(mut self, precision: X87Precision) -> Self {
        self.x87_precision = precision;
        self
    }

    #[must_use]
    pub const fn with_x87_exception_status(mut self, enabled: bool) -> Self {
        self.track_x87_exception_status = enabled;
        self
    }

    pub(super) const fn preserves_extended_x87(self) -> bool {
        matches!(self.x87_precision, X87Precision::Extended)
    }

    pub(super) const fn tracks_x87_exception_status(self) -> bool {
        self.track_x87_exception_status
    }

    fn bind_state<B: StateBindings>(
        mut self,
        bindings: &B,
        reserve_result: bool,
    ) -> Result<Self, CompileError> {
        let native_flags = bindings.flags();
        let fixed_gprs = bindings
            .fixed_gprs()
            .with(native_flags.pf())
            .with(native_flags.af());
        let mut unavailable_gprs = self.gprs.scratch.with(self.state_base);
        if reserve_result {
            unavailable_gprs.insert(self.result);
        }
        let fixed_vectors = bindings.fixed_vectors();
        if fixed_gprs.bits() & unavailable_gprs.bits() != 0
            || fixed_vectors.bits() & self.vectors.scratch.bits() != 0
        {
            return Err(CompileError::InvalidStateRegisters);
        }
        self.gprs.allocatable = self.gprs.allocatable.difference(fixed_gprs);
        self.vectors.allocatable = self.vectors.allocatable.difference(fixed_vectors);
        self.call_clobbers = self.call_clobbers.union(CallClobbers::new(
            fixed_gprs
                .union(self.gprs.allocatable)
                .union(self.gprs.scratch)
                .with(self.state_base)
                .with(self.result),
            fixed_vectors
                .union(self.vectors.allocatable)
                .union(self.vectors.scratch),
        ));
        self.native_flags = Some(native_flags);
        Ok(self)
    }

    fn flags(self) -> NativeFlags {
        self.native_flags
            .unwrap_or_else(|| unreachable!("state bindings must be applied before lowering"))
    }

    const fn call_clobbers(self) -> CallClobbers {
        self.call_clobbers
    }

    #[must_use]
    pub const fn with_counter_scale(mut self, scale: CounterScale) -> Self {
        self.counter_scale = scale;
        self
    }

    #[must_use]
    pub const fn with_deadline_scale(mut self, scale: CounterScale) -> Self {
        self.deadline_scale = scale;
        self
    }

    #[must_use]
    pub const fn with_source_map(mut self, enabled: bool) -> Self {
        self.source_map = enabled;
        self
    }

    #[must_use]
    pub const fn with_timer(mut self, timer: Option<fn() -> u64>) -> Self {
        self.timer = timer;
        self
    }

    #[must_use]
    pub const fn with_interrupt_poll(mut self, poll: InterruptPoll) -> Self {
        self.interrupt_poll = Some(poll);
        self
    }

    /// Reserves code immediately before externally addressable block entries.
    ///
    /// Internal CFG edges target the block body after this prefix.
    #[must_use]
    pub const fn with_block_entry_words(mut self, words: u8) -> Self {
        self.block_entry_words = words;
        self
    }

    pub(super) const fn block_entry_words(self) -> usize {
        self.block_entry_words as usize
    }

    #[must_use]
    pub const fn with_indirect_exit_patch_words(mut self, words: u8) -> Self {
        assert!(
            words != 0,
            "an exit patchpoint must contain at least one word"
        );
        self.indirect_exit_patch_words = words;
        self
    }

    #[must_use]
    pub const fn with_direct_call_exit_patch_words(mut self, words: u8) -> Self {
        assert!(words != 0, "a call site must contain at least one word");
        self.direct_call_exit_patch_words = words;
        self
    }

    #[must_use]
    pub const fn with_call_exit_patch_words(mut self, words: u8) -> Self {
        assert!(
            words != 0,
            "an exit patchpoint must contain at least one word"
        );
        self.call_exit_patch_words = words;
        self
    }

    #[must_use]
    pub const fn with_return_exit_patch_words(mut self, words: u8) -> Self {
        assert!(
            words != 0,
            "an exit patchpoint must contain at least one word"
        );
        self.return_exit_patch_words = words;
        self
    }

    /// Reserves the exact ABI prologue size after register allocation has
    /// determined the spill frame. The backend fills this prefix in place.
    #[must_use]
    pub const fn with_prologue_words(mut self, words: fn(u32) -> Option<usize>) -> Self {
        self.prologue_words = Some(words);
        self
    }

    #[must_use]
    pub const fn with_prologue_extra_words(mut self, words: usize) -> Self {
        self.prologue_extra_words = words;
        self
    }

    fn required_prologue_words(self, spill_bytes: u32) -> Result<usize, CompileError> {
        self.prologue_words
            .map_or(Some(0), |words| words(spill_bytes))
            .and_then(|words| words.checked_add(self.prologue_extra_words))
            .ok_or(CompileError::CodeTooLarge)
    }

    fn with_spill_frame(mut self, spill_bytes: u32) -> Result<Self, CompileError> {
        let frame_words = self
            .required_prologue_words(spill_bytes)?
            .checked_sub(self.required_prologue_words(0)?)
            .ok_or(CompileError::CodeTooLarge)?;
        let frame_words = u8::try_from(frame_words).map_err(|_| CompileError::CodeTooLarge)?;
        for words in [
            &mut self.indirect_exit_patch_words,
            &mut self.direct_call_exit_patch_words,
            &mut self.call_exit_patch_words,
            &mut self.return_exit_patch_words,
        ] {
            if *words > 1 {
                *words = words
                    .checked_add(frame_words)
                    .ok_or(CompileError::CodeTooLarge)?;
            }
        }
        Ok(self)
    }
}

#[derive(Debug, Eq, PartialEq)]
pub enum LoweringSite {
    Instruction { inst: InstId, opcode: Opcode },
    Terminator(BlockId),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum ScratchRequest {
    Register = 1,
    Pair,
    AlignedPair,
}

#[derive(Debug, Eq, PartialEq)]
pub enum CompileError {
    CodeTooLarge,
    InvalidBlock(BlockId),
    InvalidValue(ValueId),
    InvalidValueAt {
        value: ValueId,
        site: LoweringSite,
    },
    InvalidInstruction(InstId),
    DeadValue(ValueId),
    MissingLocation {
        value: ValueId,
        storage: ValueId,
        block: Option<BlockId>,
        site: Option<LoweringSite>,
        definition: Option<ValueDef>,
        ty: Option<Type>,
        opcode: Option<Opcode>,
        scheduled: bool,
    },
    CyclicValue(ValueId),
    UnsupportedFlags(ValueId),
    UnsupportedType(Type),
    UnsupportedOpcode(Opcode),
    MissingHostFeature(Aarch64Features),
    InvalidStateRegisters,
    MissingX87StateBinding,
    MissingStateBinding {
        slot: StateSlot,
        ty: Type,
    },
    StateOffsetOutOfRange {
        offset: StateOffset,
        ty: Type,
    },
    InsufficientScratch {
        site: Option<LoweringSite>,
        request: ScratchRequest,
        available: u32,
    },
    SpillFrameTooLarge(SpillSlot),
    Allocation(AllocationError),
    Assemble(AssembleError),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum CompileErrorKind {
    CodeTooLarge = 1,
    InvalidBlock,
    InvalidValue,
    InvalidValueAt,
    InvalidInstruction,
    DeadValue,
    MissingLocation,
    CyclicValue,
    UnsupportedFlags,
    UnsupportedType,
    UnsupportedOpcode,
    MissingHostFeature,
    InvalidStateRegisters,
    MissingX87StateBinding,
    MissingStateBinding,
    StateOffsetOutOfRange,
    InsufficientScratch,
    SpillFrameTooLarge,
    AllocationInvalidValue,
    AllocationInputPressure,
    AllocationSpillFrameOverflow,
    Assemble,
}

impl CompileError {
    #[must_use]
    pub const fn kind(&self) -> CompileErrorKind {
        match self {
            Self::CodeTooLarge => CompileErrorKind::CodeTooLarge,
            Self::InvalidBlock(_) => CompileErrorKind::InvalidBlock,
            Self::InvalidValue(_) => CompileErrorKind::InvalidValue,
            Self::InvalidValueAt { .. } => CompileErrorKind::InvalidValueAt,
            Self::InvalidInstruction(_) => CompileErrorKind::InvalidInstruction,
            Self::DeadValue(_) => CompileErrorKind::DeadValue,
            Self::MissingLocation { .. } => CompileErrorKind::MissingLocation,
            Self::CyclicValue(_) => CompileErrorKind::CyclicValue,
            Self::UnsupportedFlags(_) => CompileErrorKind::UnsupportedFlags,
            Self::UnsupportedType(_) => CompileErrorKind::UnsupportedType,
            Self::UnsupportedOpcode(_) => CompileErrorKind::UnsupportedOpcode,
            Self::MissingHostFeature(_) => CompileErrorKind::MissingHostFeature,
            Self::InvalidStateRegisters => CompileErrorKind::InvalidStateRegisters,
            Self::MissingX87StateBinding => CompileErrorKind::MissingX87StateBinding,
            Self::MissingStateBinding { .. } => CompileErrorKind::MissingStateBinding,
            Self::StateOffsetOutOfRange { .. } => CompileErrorKind::StateOffsetOutOfRange,
            Self::InsufficientScratch { .. } => CompileErrorKind::InsufficientScratch,
            Self::SpillFrameTooLarge(_) => CompileErrorKind::SpillFrameTooLarge,
            Self::Allocation(AllocationError::InvalidValue(_)) => {
                CompileErrorKind::AllocationInvalidValue
            }
            Self::Allocation(AllocationError::InputPressure { .. }) => {
                CompileErrorKind::AllocationInputPressure
            }
            Self::Allocation(AllocationError::SpillFrameOverflow) => {
                CompileErrorKind::AllocationSpillFrameOverflow
            }
            Self::Assemble(_) => CompileErrorKind::Assemble,
        }
    }

    #[must_use]
    pub fn diagnostic(&self) -> [u64; 6] {
        let site = match self {
            Self::InvalidValueAt { site, .. }
            | Self::InsufficientScratch {
                site: Some(site), ..
            }
            | Self::MissingLocation {
                site: Some(site), ..
            } => Some(site),
            _ => None,
        };
        let mut diagnostic = match site {
            Some(LoweringSite::Instruction { inst, opcode }) => {
                [1, inst.index() as u64, *opcode as u64, 0, 0, 0]
            }
            Some(LoweringSite::Terminator(block)) => [2, block.index() as u64, 0, 0, 0, 0],
            None => [0; 6],
        };
        if let Self::InsufficientScratch {
            request, available, ..
        } = self
        {
            diagnostic[4] = *request as u64;
            diagnostic[5] = u64::from(*available);
        }
        diagnostic
    }

    pub(crate) const fn insufficient_scratch() -> Self {
        Self::insufficient_scratch_for(ScratchRequest::Register, 0)
    }

    pub(crate) const fn insufficient_scratch_for(request: ScratchRequest, available: u32) -> Self {
        Self::InsufficientScratch {
            site: None,
            request,
            available,
        }
    }

    pub(crate) fn at(self, site: LoweringSite) -> Self {
        match self {
            Self::InvalidValue(value) => Self::InvalidValueAt { value, site },
            Self::MissingLocation {
                value,
                storage,
                block,
                site: None,
                definition,
                ty,
                opcode,
                scheduled,
            } => Self::MissingLocation {
                value,
                storage,
                block,
                site: Some(site),
                definition,
                ty,
                opcode,
                scheduled,
            },
            Self::InsufficientScratch {
                site: None,
                request,
                available,
            } => Self::InsufficientScratch {
                site: Some(site),
                request,
                available,
            },
            error => error,
        }
    }
}

impl From<AllocationError> for CompileError {
    fn from(value: AllocationError) -> Self {
        Self::Allocation(value)
    }
}

impl From<AssembleError> for CompileError {
    fn from(value: AssembleError) -> Self {
        Self::Assemble(value)
    }
}

pub fn compile<B: StateBindings>(
    superblock: &SuperBlock,
    bindings: &B,
    config: CompileConfig,
) -> Result<CompiledCode, CompileError> {
    compile_with(superblock, bindings, config, &BufferPool::default())
}

pub fn compile_with<B: StateBindings>(
    superblock: &SuperBlock,
    bindings: &B,
    config: CompileConfig,
    pool: &BufferPool,
) -> Result<CompiledCode, CompileError> {
    let config = config.bind_state(bindings, true)?;
    let started = read_counter(config.timer);
    let layout = Layout::new(
        superblock,
        config.call_clobbers(),
        config.software_denormal_checks(),
        pool,
    )?;
    let scheduled_at = read_counter(config.timer);
    let mut allocation = Allocation::for_superblock(superblock, &layout, bindings, config, pool)?;
    let allocated_at = read_counter(config.timer);
    let retained = allocation.retained_count();
    let maximum_spill_bytes = u32::try_from(superblock.value_count())
        .ok()
        .and_then(|count| count.checked_mul(16))
        .ok_or(CompileError::CodeTooLarge)?;
    let reserved_body_word_offset = config.required_prologue_words(maximum_spill_bytes)?;
    let lowering_words = layout.lowering_word_overhead();
    let capacity = reserved_body_word_offset
        .saturating_add(
            retained
                .saturating_mul(16)
                .saturating_add(superblock.value_count().saturating_mul(8))
                .saturating_add(layout.blocks().len().saturating_mul(8))
                .saturating_add(lowering_words)
                .saturating_add(16),
        )
        .max(1);
    let mut words = pool.take_code(capacity);
    let fast_config = config.with_spill_frame(0)?.with_block_entry_words(0);
    let emission = lower::Emitter::new(
        superblock,
        &layout,
        &mut allocation,
        fast_config,
        &mut words[reserved_body_word_offset..capacity],
        lower::AllocationMode::BlockLocal,
        Some(pool),
    )
    .compile_superblock(bindings, pool)?;
    let spill_bytes = allocation.spill_bytes();
    let (emission, allocation, config) = if spill_bytes == 0 {
        (emission, allocation, fast_config)
    } else {
        pool.recycle_metadata(
            emission.faults,
            emission.statepoints,
            emission.recovery_values,
            emission.flag_recipes,
            emission.recovery_immediates,
            emission.source_map.into_entries(),
        );
        allocation.recycle(pool);
        let mut allocation =
            Allocation::for_superblock(superblock, &layout, bindings, config, pool)?;
        allocation.allocate(superblock, &layout, config)?;
        let spill_bytes = allocation.spill_bytes();
        let config = config.with_spill_frame(spill_bytes)?;
        let emission = lower::Emitter::new(
            superblock,
            &layout,
            &mut allocation,
            config,
            &mut words[reserved_body_word_offset..capacity],
            lower::AllocationMode::Ready,
            Some(pool),
        )
        .compile_superblock(bindings, pool)?;
        (emission, allocation, config)
    };
    let emitted_at = read_counter(config.timer);
    let spill_bytes = allocation.spill_bytes();
    let body_word_offset = config.required_prologue_words(spill_bytes)?;
    let code_word_offset = reserved_body_word_offset
        .checked_sub(body_word_offset)
        .ok_or(CompileError::CodeTooLarge)?;
    let timing = config.timer.map(|_| CodegenTiming {
        schedule: scheduled_at.wrapping_sub(started),
        allocation: allocated_at.wrapping_sub(scheduled_at),
        emission: emitted_at.wrapping_sub(allocated_at),
        retained_instructions: retained as u64,
    });
    let code = emission.into_code(
        words,
        code_word_offset,
        body_word_offset,
        spill_bytes,
        timing,
    );
    allocation.recycle(pool);
    layout.recycle(pool);
    Ok(code)
}

#[inline]
fn read_counter(timer: Option<fn() -> u64>) -> u64 {
    timer.map_or(0, |timer| timer())
}
