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
    pub enum X87ExceptionMode {
        Precise = 0,
        StatusOnly = 1,
        Ignore = 2,
    }
}

impl X87ExceptionMode {
    #[must_use]
    pub fn parse_name(name: &str) -> Option<Self> {
        if name.eq_ignore_ascii_case("status") {
            return Some(Self::StatusOnly);
        }
        Self::from_name(name)
    }

    #[must_use]
    #[inline]
    pub const fn delivers_pending(self) -> bool {
        matches!(self, Self::Precise)
    }

    #[must_use]
    #[inline]
    pub const fn tracks_status(self) -> bool {
        !matches!(self, Self::Ignore)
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
    pub fn for_host_counter(
        counter_hz: u32,
        scale_small: bool,
        expose_unscaled_cpuid: bool,
    ) -> Self {
        if scale_small {
            Self::scaled_minimum(counter_hz, Self::DEFAULT_GUEST_HZ)
        } else if expose_unscaled_cpuid {
            Self::calibrated(counter_hz, counter_hz)
        } else {
            Self::raw()
        }
    }

    #[must_use]
    #[inline]
    pub fn read_host_counter_hz() -> u32 {
        #[cfg(target_arch = "aarch64")]
        {
            let value: u64;
            unsafe {
                core::arch::asm!(
                    "mrs {value}, cntfrq_el0",
                    value = out(reg) value,
                    options(nomem, nostack, preserves_flags),
                );
            }
            value.min(u32::MAX as u64) as u32
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            0
        }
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
    /// Reproduce the de-facto parity flag produced by x86 hardware after IMUL.
    /// The architecture documents PF as undefined, so performance profiles may omit it.
    pub reproduce_imul_parity: bool,
    /// Guest-visible x87 exception tracking and deferred-delivery behavior.
    pub x87_exceptions: X87ExceptionMode,
}

impl SemanticPolicy {
    #[must_use]
    #[inline]
    pub const fn default() -> Self {
        Self::performance()
    }

    #[must_use]
    #[inline]
    pub const fn precise() -> Self {
        Self {
            precise_faults: true,
            reproduce_imul_parity: true,
            x87_exceptions: X87ExceptionMode::Precise,
        }
    }

    #[must_use]
    #[inline]
    pub const fn performance() -> Self {
        Self {
            precise_faults: false,
            reproduce_imul_parity: false,
            x87_exceptions: X87ExceptionMode::Ignore,
        }
    }

    #[must_use]
    #[inline]
    pub const fn relaxes_stack_memory(self) -> bool {
        !self.precise_faults
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ExperimentalCodegenOptions {
    /// Allow memory operations from adjacent guest instructions to share one host access.
    pub cross_instruction_memory_fusion: bool,
}

impl ExperimentalCodegenOptions {
    #[must_use]
    #[inline]
    pub const fn default() -> Self {
        Self {
            cross_instruction_memory_fusion: false,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct RuntimeCapabilities {
    /// The runtime provides a guard page below each call/return stack.
    pub callret_guard_pages: bool,
    /// Generated AcqRel accesses may patch alignment faults into cold fallbacks.
    pub dynamic_unaligned_tso_patches: bool,
    /// The runtime consumes cooperative interrupt polls at what closes a loop.
    pub interrupt_polling: bool,
    /// Optional base address of a readable host mirror for `KUSER_SHARED_DATA`
    /// (`0x7ffe_0000..0x7ffe_1000`).
    ///
    /// Defaults to `None`, leaving accesses at `0x7ffe_0000..0x7ffe_1000`
    /// untouched. Only set this when the host runtime guarantees the entire
    /// 4 KiB mirror page is mapped and readable (never on native Windows ARM64
    /// or Linux).
    pub kuser_shared_data_mirror: Option<u64>,
}

impl RuntimeCapabilities {
    #[must_use]
    #[inline]
    pub const fn default() -> Self {
        Self {
            callret_guard_pages: false,
            dynamic_unaligned_tso_patches: true,
            interrupt_polling: false,
            kuser_shared_data_mirror: None,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct GuestAbiOptions {
    /// ABI assigned to legacy software-interrupt syscall entry points.
    pub software_interrupt: SoftwareInterruptAbi,
    /// Guest-visible progress published when a REP string operation faults.
    pub string_faults: StringFaultSemantics,
}

impl GuestAbiOptions {
    #[must_use]
    #[inline]
    pub const fn default() -> Self {
        Self {
            software_interrupt: SoftwareInterruptAbi::Linux,
            string_faults: StringFaultSemantics::Architectural,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TranslationOptions {
    /// Software memory-ordering strategy used when host hardware TSO is unavailable or disabled.
    pub tso_mode: TsoMode,
    /// Prefer host hardware TSO when the frontend can enable it for this process.
    pub use_hardware_tso: bool,
    /// Prefer Apple Silicon hardware AF/PF (ACTLR_EL1[4] / APFLG) when runtime
    /// four-gate probing confirms hardware support and signal preservation.
    pub use_hardware_apflg: bool,
    /// Allow the Linux loader to start with private memory. The active
    /// ordering is part of the translation context for each compiled unit.
    pub adaptive_tso: bool,
    /// Vector memory ops need their own switch so experiments can decouple
    /// bulk SSE memory traffic from scalar memory ordering. The correctness
    /// default still follows x86 TSO: vector stores inside a critical section
    /// must become visible before the scalar unlock/release store.
    pub vector_tso_mode: VectorTsoMode,
    /// Precision retained by x87 stack operations. Double is an explicit
    /// compatibility/performance tradeoff and may change numerical results.
    pub x87_precision: X87Precision,
    pub tsc: TscClock,
    /// Diagnostic mode: preserve x86 MOVAPS/VMOVAPS alignment faults. Normal
    /// translation follows common DBT practice and assumes aligned SIMD memory
    /// operands are actually aligned, avoiding a branch-heavy check in hot
    /// memcpy/memset loops.
    pub strict_simd_alignment: bool,
    /// Check SIMD operands in software for MXCSR.DE on hosts without AFP.
    pub simd_denormal_exceptions: bool,
    /// Stop peer Linux guest threads while committing a split LOCK.
    /// This changes fault handling only, so compiled code can be shared.
    pub sync_split_locks: bool,
    pub guest_abi: GuestAbiOptions,
    pub runtime_capabilities: RuntimeCapabilities,
    pub experimental_codegen: ExperimentalCodegenOptions,
    pub semantics: SemanticPolicy,
}

impl TranslationOptions {
    #[inline]
    pub fn each_scalar<F>(&self, mut visit: F)
    where
        F: FnMut(&'static str, &'static str),
    {
        visit("tso_mode", self.tso_mode.reflect_name());
        visit("use_hardware_tso", bool_name(self.use_hardware_tso));
        visit("use_hardware_apflg", bool_name(self.use_hardware_apflg));
        visit("adaptive_tso", bool_name(self.adaptive_tso));
        visit("vector_tso_mode", self.vector_tso_mode.reflect_name());
        visit("x87_precision", self.x87_precision.reflect_name());
        visit(
            "strict_simd_alignment",
            bool_name(self.strict_simd_alignment),
        );
        visit(
            "simd_denormal_exceptions",
            bool_name(self.simd_denormal_exceptions),
        );
        visit("sync_split_locks", bool_name(self.sync_split_locks));
        visit("precise_faults", bool_name(self.semantics.precise_faults));
        visit(
            "reproduce_imul_parity",
            bool_name(self.semantics.reproduce_imul_parity),
        );
        visit(
            "x87_exceptions",
            self.semantics.x87_exceptions.reflect_name(),
        );
        visit(
            "cross_instruction_memory_fusion",
            bool_name(self.experimental_codegen.cross_instruction_memory_fusion),
        );
        visit(
            "software_interrupt_abi",
            self.guest_abi.software_interrupt.reflect_name(),
        );
        visit("string_faults", self.guest_abi.string_faults.reflect_name());
    }

    #[must_use]
    pub fn encode_cache_key(&self) -> [u8; 48] {
        let mut bytes = [0_u8; 48];
        bytes[0..6].copy_from_slice(b"c86op3");
        bytes[6] = self.tso_mode as u8;
        bytes[7] = u8::from(self.use_hardware_tso) | (u8::from(self.use_hardware_apflg) << 1);
        bytes[8] = self.vector_tso_mode as u8;
        bytes[9] = self.x87_precision as u8;
        bytes[10..18].copy_from_slice(&self.tsc.counter_to_guest.multiplier.to_le_bytes());
        bytes[18] = self.tsc.counter_to_guest.shift;
        bytes[19..27].copy_from_slice(&self.tsc.guest_to_counter.multiplier.to_le_bytes());
        bytes[27] = self.tsc.guest_to_counter.shift;
        bytes[28..32].copy_from_slice(&self.tsc.aux.to_le_bytes());
        bytes[32] =
            u8::from(self.strict_simd_alignment) | (u8::from(self.simd_denormal_exceptions) << 1);
        bytes[33] = self.guest_abi.software_interrupt as u8;
        bytes[34] = self.guest_abi.string_faults as u8;
        bytes[35] = u8::from(self.runtime_capabilities.callret_guard_pages)
            | (u8::from(self.runtime_capabilities.dynamic_unaligned_tso_patches) << 1)
            | (u8::from(self.runtime_capabilities.interrupt_polling) << 2)
            | (u8::from(self.runtime_capabilities.kuser_shared_data_mirror.is_some()) << 3);
        bytes[36] = u8::from(self.experimental_codegen.cross_instruction_memory_fusion);
        bytes[37] = u8::from(self.semantics.precise_faults);
        bytes[38] = u8::from(self.semantics.reproduce_imul_parity);
        bytes[39] = self.semantics.x87_exceptions as u8;
        bytes[40..48].copy_from_slice(
            &self
                .runtime_capabilities
                .kuser_shared_data_mirror
                .unwrap_or(0)
                .to_le_bytes(),
        );
        bytes
    }

    #[must_use]
    #[inline]
    pub const fn default() -> Self {
        Self {
            tso_mode: TsoMode::AcqRel,
            use_hardware_tso: true,
            use_hardware_apflg: true,
            adaptive_tso: true,
            vector_tso_mode: VectorTsoMode::MatchTso,
            x87_precision: X87Precision::Extended,
            tsc: TscClock::raw(),
            strict_simd_alignment: false,
            simd_denormal_exceptions: false,
            sync_split_locks: true,
            guest_abi: GuestAbiOptions::default(),
            runtime_capabilities: RuntimeCapabilities::default(),
            experimental_codegen: ExperimentalCodegenOptions::default(),
            semantics: SemanticPolicy::default(),
        }
    }

    /// Applies the result of frontend-specific host TSO negotiation.
    #[must_use]
    #[inline]
    pub const fn with_hardware_tso_enabled(mut self, enabled: bool) -> Self {
        self.use_hardware_tso = self.use_hardware_tso && enabled;
        if self.use_hardware_tso {
            self.tso_mode = TsoMode::Relaxed;
        }
        self
    }

    /// Applies the result of frontend-specific Apple Silicon APFLG negotiation.
    #[must_use]
    #[inline]
    pub const fn with_hardware_apflg_enabled(mut self, enabled: bool) -> Self {
        self.use_hardware_apflg = self.use_hardware_apflg && enabled;
        self
    }
}

#[inline]
const fn bool_name(value: bool) -> &'static str {
    if value { "true" } else { "false" }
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
    if numerator.is_multiple_of(denominator) {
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
    fn default_semantics_are_the_performance_profile() {
        assert_eq!(SemanticPolicy::default(), SemanticPolicy::performance());
        assert_eq!(
            TranslationOptions::default().semantics,
            SemanticPolicy::performance()
        );
    }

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
            assert!(options.use_hardware_tso);
        }
    }

    #[test]
    fn unavailable_hardware_tso_records_the_negotiated_state() {
        let options = TranslationOptions {
            tso_mode: TsoMode::Relaxed,
            ..TranslationOptions::default()
        }
        .with_hardware_tso_enabled(false);

        assert_eq!(options.tso_mode, TsoMode::Relaxed);
        assert!(!options.use_hardware_tso);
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
        assert!(!options.use_hardware_tso);
    }

    #[test]
    fn experimental_codegen_defaults_to_no_cross_instruction_fusion() {
        assert!(
            !TranslationOptions::default()
                .experimental_codegen
                .cross_instruction_memory_fusion
        );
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

    #[test]
    fn stack_memory_relaxation_only_depends_on_precise_faults() {
        let mut policy = SemanticPolicy::performance();
        policy.reproduce_imul_parity = true;
        policy.x87_exceptions = X87ExceptionMode::StatusOnly;
        assert!(policy.relaxes_stack_memory());

        policy.precise_faults = true;
        assert!(!policy.relaxes_stack_memory());
    }

    #[test]
    fn x87_exception_mode_accepts_status_alias() {
        assert_eq!(
            X87ExceptionMode::parse_name("status"),
            Some(X87ExceptionMode::StatusOnly)
        );
        assert_eq!(
            X87ExceptionMode::parse_name("StatusOnly"),
            Some(X87ExceptionMode::StatusOnly)
        );
    }

    #[test]
    fn host_counter_tsc_helper_distinguishes_unscaled_cpuid_policy() {
        let calibrated = TscClock::for_host_counter(24_000_000, false, true);
        assert!(calibrated.has_cpuid_leaf());
        assert_eq!(calibrated.guest_hz, 24_000_000);

        let raw = TscClock::for_host_counter(24_000_000, false, false);
        assert_eq!(raw, TscClock::raw());
        assert!(!raw.has_cpuid_leaf());
    }

    #[test]
    fn kuser_shared_data_mirror_defaults_to_none_and_updates_cache_key() {
        let default = TranslationOptions::default();
        assert_eq!(RuntimeCapabilities::default().kuser_shared_data_mirror, None);
        assert_eq!(default.runtime_capabilities.kuser_shared_data_mirror, None);

        let mut mirror_a = default;
        mirror_a.runtime_capabilities.kuser_shared_data_mirror = Some(0x1_7ffe_0000);
        let mut mirror_b = default;
        mirror_b.runtime_capabilities.kuser_shared_data_mirror = Some(0x2_7ffe_0000);

        assert_ne!(default.encode_cache_key(), mirror_a.encode_cache_key());
        assert_ne!(mirror_a.encode_cache_key(), mirror_b.encode_cache_key());
    }
}
