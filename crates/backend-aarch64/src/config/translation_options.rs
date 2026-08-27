macro_rules! define_reflective_enum {
    (
        $(#[$enum_meta:meta])*
        $vis:vis enum $name:ident {
            $(
                $(#[$variant_meta:meta])*
                $variant:ident = $value:expr
            ),+ $(,)?
        }
    ) => {
        $(#[$enum_meta])*
        $vis enum $name {
            $(
                $(#[$variant_meta])*
                $variant = $value,
            )+
        }

        impl $name {
            #[must_use]
            #[inline]
            pub const fn reflect_name(self) -> &'static str {
                match self {
                    $( Self::$variant => stringify!($variant), )+
                }
            }

            /// Look up a variant by name (case-insensitive).
            #[must_use]
            pub fn from_name(name: &str) -> Option<Self> {
                $(
                    if name.eq_ignore_ascii_case(stringify!($variant)) {
                        return Some(Self::$variant);
                    }
                )+
                None
            }
        }
    };
}

pub use aarch64_codegen::{StringFaultSemantics, X87Precision};

define_reflective_enum! {
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    #[repr(u8)]
    pub enum TsoMode {
        Barriered = 0,
        AcqRel = 1,
        Relaxed = 2,
    }
}

define_reflective_enum! {
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    #[repr(u8)]
    pub enum PauseMode {
        Ignore = 0,
        Yield = 1,
        Wfi = 2,
        SevlWfe = 3,
    }
}

define_reflective_enum! {
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    #[repr(u8)]
    pub enum VectorTsoMode {
        Relaxed = 0,
        MatchTso = 1,
    }
}

define_reflective_enum! {
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    #[repr(u8)]
    pub enum FpAccuracy {
        Exact = 0,
        Fast = 1,
    }
}

define_reflective_enum! {
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    #[repr(u8)]
    pub enum SoftwareInterruptAbi {
        Linux = 0,
        Windows = 1,
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TscRatio {
    pub multiplier: u64,
    pub shift: u8,
}

impl TscRatio {
    pub const IDENTITY: Self = Self {
        multiplier: 1,
        shift: 0,
    };

    #[must_use]
    #[inline]
    pub const fn is_identity(self) -> bool {
        self.multiplier == 1 && self.shift == 0
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TscClock {
    pub counter_hz: u32,
    pub guest_hz: u32,
    pub cpuid_denominator: u32,
    pub cpuid_numerator: u32,
    pub counter_to_guest: TscRatio,
    pub guest_to_counter: TscRatio,
    pub aux: u32,
}

impl TscClock {
    pub const DEFAULT_GUEST_HZ: u32 = 1_000_000_000;

    #[must_use]
    #[inline]
    pub const fn raw() -> Self {
        Self {
            counter_hz: 0,
            guest_hz: 0,
            cpuid_denominator: 1,
            cpuid_numerator: 1,
            counter_to_guest: TscRatio::IDENTITY,
            guest_to_counter: TscRatio::IDENTITY,
            aux: 0,
        }
    }

    #[must_use]
    #[inline]
    pub fn calibrated(counter_hz: u32, guest_hz: u32) -> Self {
        if counter_hz == 0 || guest_hz == 0 {
            return Self::raw();
        }
        Self::from_cpuid_ratio(counter_hz, counter_hz, guest_hz)
    }

    /// Uses a power-of-two multiplier so the JIT can scale with one shift.
    #[must_use]
    pub fn scaled_minimum(counter_hz: u32, minimum_hz: u32) -> Self {
        if counter_hz == 0 || minimum_hz == 0 {
            return Self::raw();
        }
        let mut scale = 1_u32;
        let mut guest_hz = counter_hz;
        while guest_hz < minimum_hz && scale <= u32::MAX / 2 && guest_hz <= u32::MAX / 2 {
            scale <<= 1;
            guest_hz <<= 1;
        }
        Self::from_cpuid_ratio(counter_hz, 1, scale)
    }

    #[must_use]
    pub fn from_cpuid_ratio(counter_hz: u32, denominator: u32, numerator: u32) -> Self {
        if counter_hz == 0 || denominator == 0 || numerator == 0 {
            return Self::raw();
        }

        let divisor = gcd_u32(denominator, numerator);
        let cpuid_denominator = denominator / divisor;
        let cpuid_numerator = numerator / divisor;
        let guest_hz = ((counter_hz as u128 * cpuid_numerator as u128) / cpuid_denominator as u128)
            .min(u32::MAX as u128) as u32;

        Self {
            counter_hz,
            guest_hz,
            cpuid_denominator,
            cpuid_numerator,
            counter_to_guest: fixed_ratio(cpuid_numerator, cpuid_denominator),
            guest_to_counter: fixed_ratio(cpuid_denominator, cpuid_numerator),
            aux: 0,
        }
    }

    #[must_use]
    #[inline]
    pub const fn with_aux(mut self, aux: u32) -> Self {
        self.aux = aux;
        self
    }

    #[must_use]
    #[inline]
    pub const fn has_cpuid_leaf(self) -> bool {
        self.counter_hz != 0 && self.cpuid_denominator != 0 && self.cpuid_numerator != 0
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SemanticPolicy {
    /// Preserve the complete guest state expected at synchronous fault boundaries.
    pub precise_faults: bool,
    /// Publish the parity flag observed on current x86 hardware after IMUL.
    /// The architecture documents PF as undefined, so performance profiles may omit it.
    pub observed_imul_parity: bool,
    /// Deliver deferred x87 exceptions before x87 instructions with wait semantics.
    pub deliver_pending_x87_exceptions: bool,
    /// Track arithmetic exception flags in the guest x87 status word.
    pub track_x87_exception_status: bool,
    /// Scale low-frequency architectural counters to at least a conventional guest TSC rate.
    pub scale_small_tsc: bool,
    /// Defer auxiliary flag publication onto only the branch paths that consume it.
    pub defer_path_flag_stores: bool,
    /// Allow memory operations from adjacent guest instructions to share one host access.
    pub fuse_memory_across_instructions: bool,
}

impl SemanticPolicy {
    #[must_use]
    #[inline]
    pub const fn default() -> Self {
        Self {
            precise_faults: false,
            observed_imul_parity: false,
            deliver_pending_x87_exceptions: true,
            track_x87_exception_status: true,
            scale_small_tsc: true,
            defer_path_flag_stores: true,
            fuse_memory_across_instructions: false,
        }
    }

    #[must_use]
    #[inline]
    pub const fn precise() -> Self {
        Self {
            precise_faults: true,
            observed_imul_parity: true,
            deliver_pending_x87_exceptions: true,
            track_x87_exception_status: true,
            scale_small_tsc: true,
            defer_path_flag_stores: true,
            fuse_memory_across_instructions: false,
        }
    }

    #[must_use]
    #[inline]
    pub const fn performance() -> Self {
        Self {
            precise_faults: false,
            observed_imul_parity: false,
            deliver_pending_x87_exceptions: false,
            track_x87_exception_status: false,
            scale_small_tsc: true,
            defer_path_flag_stores: true,
            fuse_memory_across_instructions: false,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TranslationOptions {
    /// Software memory-ordering strategy used when host hardware TSO is unavailable or disabled.
    pub tso_mode: TsoMode,
    /// Prefer host hardware TSO when the frontend can enable it for this process.
    pub use_hardware_tso: bool,
    /// Vector memory ops need their own switch so experiments can decouple
    /// bulk SSE memory traffic from scalar memory ordering. The correctness
    /// default still follows x86 TSO: vector stores inside a critical section
    /// must become visible before the scalar unlock/release store.
    pub vector_tso_mode: VectorTsoMode,
    /// Floating-point compatibility level. Exact preserves guest-visible
    /// MXCSR behavior; Fast permits host-native handling of uncommon modes.
    pub fp_accuracy: FpAccuracy,
    /// Precision retained by x87 stack operations. Double is an explicit
    /// compatibility/performance tradeoff and may change numerical results.
    pub x87_precision: X87Precision,
    pub pause_mode: PauseMode,
    /// Mapping between the ARM generic timer counter and the guest-visible x86
    /// TSC. Loader frontends should calibrate this from CNTFRQ_EL0 so RDTSC and
    /// CPUID leaf 0x15 describe the same clock.
    pub tsc: TscClock,
    /// Diagnostic mode: make RDTSC/RDTSCP deterministic so loader startup
    /// traces can be compared across translation modes without random seed
    /// drift from timestamp reads.
    pub fixed_tsc: bool,
    /// Diagnostic mode: preserve x86 MOVAPS/VMOVAPS alignment faults. Normal
    /// translation follows common DBT practice and assumes aligned SIMD memory
    /// operands are actually aligned, avoiding a branch-heavy check in hot
    /// memcpy/memset loops.
    pub strict_simd_alignment: bool,
    /// The runtime provides a guard page below each call/return stack, so the
    /// generated push path can recover stack exhaustion through the host fault
    /// handler instead of checking its lower bound on every guest call.
    pub callret_guard_pages: bool,
    /// Let scalar AcqRel accesses with unknown runtime alignment start on the
    /// acquire/release fast path and patch themselves after a host alignment
    /// fault. Frontends without a generated-code host-fault path must disable
    /// this and emit the barriered sequence up front.
    pub dynamic_unaligned_tso_patches: bool,
    /// Emit cooperative interrupt polls at externally visible entries and
    /// control-flow backedges.
    pub interrupt_polling: bool,
    /// Operating-system ABI assigned to legacy software-interrupt syscall
    /// entry points such as Linux `int 0x80` and Windows `int 0x2e`.
    pub software_interrupt_abi: SoftwareInterruptAbi,
    /// Guest-visible progress published when a REP string operation faults.
    pub string_fault_semantics: StringFaultSemantics,
    pub semantics: SemanticPolicy,
}

macro_rules! impl_option_scalars {
    ($type:ident { $( $field:ident ),+ $(,)? }) => {
        impl $type {
            #[inline]
            pub fn each_scalar<F>(&self, mut visit: F)
            where
                F: FnMut(&'static str, &'static str),
            {
                $(
                    visit(stringify!($field), self.$field.reflect_name());
                )+
            }
        }
    };
}

impl_option_scalars!(TranslationOptions {
    tso_mode,
    vector_tso_mode,
    pause_mode,
    fp_accuracy,
    x87_precision,
    software_interrupt_abi
});

impl TranslationOptions {
    #[must_use]
    #[inline]
    pub const fn default() -> Self {
        Self {
            // x86 guests assume total store ordering; AcqRel is the default
            // software fallback when hardware TSO cannot be enabled.
            tso_mode: TsoMode::AcqRel,
            use_hardware_tso: true,
            vector_tso_mode: VectorTsoMode::MatchTso,
            fp_accuracy: FpAccuracy::Fast,
            x87_precision: X87Precision::Extended,
            pause_mode: PauseMode::Ignore,
            tsc: TscClock::raw(),
            fixed_tsc: false,
            strict_simd_alignment: false,
            callret_guard_pages: false,
            dynamic_unaligned_tso_patches: true,
            interrupt_polling: false,
            software_interrupt_abi: SoftwareInterruptAbi::Linux,
            string_fault_semantics: StringFaultSemantics::Architectural,
            semantics: SemanticPolicy::default(),
        }
    }

    /// Applies the result of frontend-specific host TSO negotiation.
    #[must_use]
    #[inline]
    pub const fn with_hardware_tso_enabled(mut self, enabled: bool) -> Self {
        if self.use_hardware_tso && enabled {
            self.tso_mode = TsoMode::Relaxed;
        }
        self
    }
}

#[inline]
fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let next = a % b;
        a = b;
        b = next;
    }
    a.max(1)
}

fn fixed_ratio(numerator: u32, denominator: u32) -> TscRatio {
    if numerator == denominator {
        return TscRatio::IDENTITY;
    }
    if numerator % denominator == 0 {
        return TscRatio {
            multiplier: u64::from(numerator / denominator),
            shift: 0,
        };
    }
    for shift in (0..=32_u8).rev() {
        let rounded =
            (((numerator as u128) << shift) + (denominator as u128 / 2)) / denominator as u128;
        if rounded != 0 && rounded <= i64::MAX as u128 {
            return TscRatio {
                multiplier: rounded as u64,
                shift,
            };
        }
    }
    TscRatio::IDENTITY
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_vector_memory_order_matches_scalar_tso() {
        assert_eq!(
            TranslationOptions::default().vector_tso_mode,
            VectorTsoMode::MatchTso
        );
    }

    #[test]
    fn hardware_tso_overrides_the_software_fallback() {
        for tso_mode in [TsoMode::Relaxed, TsoMode::AcqRel, TsoMode::Barriered] {
            let options = TranslationOptions {
                tso_mode,
                ..TranslationOptions::default()
            }
            .with_hardware_tso_enabled(true);
            assert_eq!(options.tso_mode, TsoMode::Relaxed);
        }
    }

    #[test]
    fn hardware_tso_can_be_disabled() {
        let options = TranslationOptions {
            tso_mode: TsoMode::Barriered,
            use_hardware_tso: false,
            ..TranslationOptions::default()
        }
        .with_hardware_tso_enabled(true);
        assert_eq!(options.tso_mode, TsoMode::Barriered);
    }

    #[test]
    fn performance_does_not_fuse_guest_memory_boundaries() {
        assert!(!SemanticPolicy::performance().fuse_memory_across_instructions);
    }

    #[test]
    fn performance_defers_path_local_flag_stores() {
        assert!(SemanticPolicy::performance().defer_path_flag_stores);
    }

    #[test]
    fn tsc_clock_calibration_reports_reduced_cpuid_ratio() {
        let tsc = TscClock::calibrated(24_000_000, TscClock::DEFAULT_GUEST_HZ);
        assert_eq!(tsc.counter_hz, 24_000_000);
        assert_eq!(tsc.guest_hz, TscClock::DEFAULT_GUEST_HZ);
        assert_eq!(tsc.cpuid_denominator, 3);
        assert_eq!(tsc.cpuid_numerator, 125);
        assert!(!tsc.counter_to_guest.is_identity());
        assert!(!tsc.guest_to_counter.is_identity());
    }

    #[test]
    fn small_counter_scales_by_a_power_of_two() {
        let tsc = TscClock::scaled_minimum(24_000_000, TscClock::DEFAULT_GUEST_HZ);
        assert_eq!(tsc.counter_hz, 24_000_000);
        assert_eq!(tsc.guest_hz, 1_536_000_000);
        assert_eq!(tsc.cpuid_denominator, 1);
        assert_eq!(tsc.cpuid_numerator, 64);
        assert_eq!(tsc.counter_to_guest.multiplier, 64);
        assert_eq!(tsc.counter_to_guest.shift, 0);
    }
}
