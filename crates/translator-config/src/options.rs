use alloc::string::String;

use backend_aarch64::{
    PauseMode, TranslationOptions, TsoMode, VectorTsoMode, X87ExceptionMode, X87Precision,
};
use runtime::code::{BlockBudget, CodeHeapConfig};
use runtime::execution::EngineConfig;
use serde::Deserialize;

/// Fully resolved process configuration, before frontend capability negotiation.
#[derive(Clone, Debug, PartialEq)]
pub struct ProcessConfig {
    /// Guest instruction translation policy.
    pub translation: TranslationOptions,
    /// Runtime cache, linking, and superblock policy.
    pub engine: EngineConfig,
    /// Generated-code allocation policy.
    pub code_heap: CodeHeapConfig,
    /// Optional diagnostics that do not affect guest semantics.
    pub diagnostics: DiagnosticsConfig,
    /// Scale unusually slow host counters to the standard guest TSC floor.
    pub scale_small_tsc: bool,
    /// Enable the cross-process code cache service.
    pub shared_code_cache: bool,
}

impl Default for ProcessConfig {
    fn default() -> Self {
        Self {
            translation: TranslationOptions::default(),
            engine: EngineConfig::default(),
            code_heap: CodeHeapConfig::default(),
            diagnostics: DiagnosticsConfig::default(),
            scale_small_tsc: true,
            shared_code_cache: false,
        }
    }
}

impl ProcessConfig {
    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        let budget = self.engine.block_budget();
        if budget.instruction_limit == 0 || budget.block_limit == 0 {
            return Err("block limits must be greater than zero");
        }
        if self.engine.max_cached_units() == Some(0) {
            return Err("max_cached_units must be greater than zero");
        }
        if self.code_heap.initial_capacity_bytes == 0
            || self.code_heap.initial_capacity_bytes > self.code_heap.max_capacity_bytes
        {
            return Err(
                "code heap initial capacity must be non-zero and no larger than its maximum",
            );
        }
        if self.translation.semantics.precise_faults
            && self
                .translation
                .experimental_codegen
                .cross_instruction_memory_fusion
        {
            return Err("cross-instruction memory fusion requires imprecise fault state");
        }
        Ok(())
    }
}

/// Process-wide compiler and runtime diagnostics.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DiagnosticsConfig {
    /// Dump each completed compilation.
    pub dump_compiles: bool,
    /// Accumulate compilation statistics.
    pub compile_stats: bool,
    /// Publish translated blocks in a perf-compatible JIT map.
    pub jit_map: bool,
    /// Publish the ARM64EC perf map.
    pub perf_map: bool,
    /// Record ARM64EC native/translated transfers.
    pub transfer_log: bool,
    /// Publish runtime telemetry counters.
    pub telemetry: bool,
    /// Destination for structured translation traces.
    pub translation_trace: Option<String>,
}

/// A composable override. Missing fields leave lower configuration layers intact.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ProcessConfigPatch {
    /// Translation option overrides.
    pub translation: TranslationOptionsPatch,
    /// Runtime engine overrides.
    pub engine: EngineConfigPatch,
    /// Code heap overrides.
    pub code_heap: CodeHeapConfigPatch,
    /// Diagnostics overrides.
    pub diagnostics: DiagnosticsConfigPatch,
    /// Optional TSC scaling override.
    pub scale_small_tsc: Option<bool>,
    /// Optional cross-process code cache override.
    pub shared_code_cache: Option<bool>,
}

impl ProcessConfigPatch {
    /// Merge this patch into a resolved process configuration.
    pub fn apply(&self, config: &mut ProcessConfig) {
        self.translation.apply(&mut config.translation);
        self.engine.apply(&mut config.engine);
        self.code_heap.apply(&mut config.code_heap);
        self.diagnostics.apply(&mut config.diagnostics);
        assign(&mut config.scale_small_tsc, self.scale_small_tsc);
        assign(&mut config.shared_code_cache, self.shared_code_cache);
    }
}

/// Configurable subset of [`TranslationOptions`].
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct TranslationOptionsPatch {
    /// Scalar memory ordering fallback.
    #[serde(deserialize_with = "named::optional")]
    pub tso_mode: Option<TsoMode>,
    /// Prefer hardware TSO when the frontend can enable it.
    pub use_hardware_tso: Option<bool>,
    /// Vector memory ordering policy.
    #[serde(deserialize_with = "named::optional")]
    pub vector_tso_mode: Option<VectorTsoMode>,
    /// Precision retained by x87 operations.
    #[serde(deserialize_with = "named::optional")]
    pub x87_precision: Option<X87Precision>,
    /// Guest PAUSE lowering policy.
    #[serde(deserialize_with = "named::optional")]
    pub pause_mode: Option<PauseMode>,
    /// Preserve architecturally visible aligned-SIMD faults.
    pub strict_simd_alignment: Option<bool>,
    /// Guest-visible semantic precision overrides.
    pub semantics: SemanticPolicyPatch,
    /// Permit memory fusion across guest instruction boundaries.
    pub cross_instruction_memory_fusion: Option<bool>,
}

impl TranslationOptionsPatch {
    fn apply(&self, options: &mut TranslationOptions) {
        assign(&mut options.tso_mode, self.tso_mode);
        assign(&mut options.use_hardware_tso, self.use_hardware_tso);
        assign(&mut options.vector_tso_mode, self.vector_tso_mode);
        assign(&mut options.x87_precision, self.x87_precision);
        assign(&mut options.pause_mode, self.pause_mode);
        assign(
            &mut options.strict_simd_alignment,
            self.strict_simd_alignment,
        );
        self.semantics.apply(options);
        assign(
            &mut options.experimental_codegen.cross_instruction_memory_fusion,
            self.cross_instruction_memory_fusion,
        );
    }
}

/// Guest-visible semantic precision overrides.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct SemanticPolicyPatch {
    /// Preserve complete state at synchronous fault boundaries.
    pub precise_faults: Option<bool>,
    /// Reproduce de-facto hardware parity after IMUL.
    pub reproduce_imul_parity: Option<bool>,
    /// x87 status tracking and deferred exception delivery policy.
    #[serde(deserialize_with = "named::optional")]
    pub x87_exceptions: Option<X87ExceptionMode>,
}

impl SemanticPolicyPatch {
    fn apply(&self, options: &mut TranslationOptions) {
        assign(&mut options.semantics.precise_faults, self.precise_faults);
        assign(
            &mut options.semantics.reproduce_imul_parity,
            self.reproduce_imul_parity,
        );
        assign(&mut options.semantics.x87_exceptions, self.x87_exceptions);
    }
}

/// Runtime engine overrides.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct EngineConfigPatch {
    /// Maximum guest instructions decoded into one superblock.
    pub block_instruction_limit: Option<u16>,
    /// Maximum guest basic blocks decoded into one superblock.
    pub block_limit: Option<u16>,
    /// Enable direct translated-block linking.
    pub block_linking: Option<bool>,
    /// Reduce cold translation expansion in very large executable mappings
    /// after interior entries are observed across many pages.
    pub large_executable_entry_budget: Option<bool>,
    /// Maximum number of cached translation units, or `"unlimited"`.
    #[serde(deserialize_with = "cache_limit::optional")]
    pub max_cached_units: Option<CacheLimit>,
}

impl EngineConfigPatch {
    fn apply(&self, config: &mut EngineConfig) {
        let current = config.block_budget();
        let budget = BlockBudget {
            instruction_limit: self
                .block_instruction_limit
                .unwrap_or(current.instruction_limit),
            block_limit: self.block_limit.unwrap_or(current.block_limit),
        };
        let max_cached_units = match self.max_cached_units {
            Some(CacheLimit::Unlimited) => None,
            Some(CacheLimit::Units(units)) => Some(units),
            None => config.max_cached_units(),
        };
        *config = config
            .with_block_budget(budget)
            .with_block_linking(self.block_linking.unwrap_or(config.block_linking()))
            .with_large_executable_entry_budget(
                self.large_executable_entry_budget
                    .unwrap_or(config.large_executable_entry_budget()),
            )
            .with_max_cached_units(max_cached_units);
    }
}

/// Configured upper bound for cached translation units.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CacheLimit {
    /// Do not impose a frontend cache-unit limit.
    Unlimited,
    /// Retain at most this many translation units.
    Units(usize),
}

/// Generated-code heap capacity overrides.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct CodeHeapConfigPatch {
    /// Initial code heap region capacity.
    pub initial_capacity_bytes: Option<usize>,
    /// Maximum code heap region capacity.
    pub max_capacity_bytes: Option<usize>,
}

impl CodeHeapConfigPatch {
    fn apply(&self, config: &mut CodeHeapConfig) {
        assign(
            &mut config.initial_capacity_bytes,
            self.initial_capacity_bytes,
        );
        assign(&mut config.max_capacity_bytes, self.max_capacity_bytes);
    }
}

/// Diagnostics overrides.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct DiagnosticsConfigPatch {
    /// Enable compilation dumps.
    pub dump_compiles: Option<bool>,
    /// Enable compiler statistics.
    pub compile_stats: Option<bool>,
    /// Enable perf-compatible JIT map publication.
    pub jit_map: Option<bool>,
    /// Enable ARM64EC perf map publication.
    pub perf_map: Option<bool>,
    /// Enable ARM64EC native/translated transfer logging.
    pub transfer_log: Option<bool>,
    /// Enable runtime telemetry publication.
    pub telemetry: Option<bool>,
    /// Set the structured translation trace destination.
    pub translation_trace: Option<String>,
}

impl DiagnosticsConfigPatch {
    fn apply(&self, config: &mut DiagnosticsConfig) {
        assign(&mut config.dump_compiles, self.dump_compiles);
        assign(&mut config.compile_stats, self.compile_stats);
        assign(&mut config.jit_map, self.jit_map);
        assign(&mut config.perf_map, self.perf_map);
        assign(&mut config.transfer_log, self.transfer_log);
        assign(&mut config.telemetry, self.telemetry);
        if let Some(path) = &self.translation_trace {
            config.translation_trace = Some(path.clone());
        }
    }
}

fn assign<T: Copy>(target: &mut T, value: Option<T>) {
    if let Some(value) = value {
        *target = value;
    }
}

mod named {
    use alloc::string::String;

    use backend_aarch64::{PauseMode, TsoMode, VectorTsoMode, X87ExceptionMode, X87Precision};
    use serde::{Deserialize, Deserializer, de};

    pub(super) fn optional<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
    where
        D: Deserializer<'de>,
        T: NamedValue,
    {
        let value = Option::<String>::deserialize(deserializer)?;
        value
            .map(|value| {
                T::from_name(&value).ok_or_else(|| {
                    de::Error::custom(alloc::format!(
                        "unknown value '{value}', expected {}",
                        T::EXPECTED
                    ))
                })
            })
            .transpose()
    }

    pub(super) trait NamedValue: Sized {
        const EXPECTED: &'static str;
        fn from_name(name: &str) -> Option<Self>;
    }

    macro_rules! named_value {
        ($ty:ty, $expected:literal) => {
            impl NamedValue for $ty {
                const EXPECTED: &'static str = $expected;

                fn from_name(name: &str) -> Option<Self> {
                    <$ty>::from_name(name)
                }
            }
        };
    }

    named_value!(TsoMode, "Barriered, AcqRel, or Relaxed");
    named_value!(VectorTsoMode, "Relaxed or MatchTso");
    named_value!(X87Precision, "Extended or Double");
    named_value!(PauseMode, "Ignore, Yield, Wfi, or SevlWfe");
    named_value!(X87ExceptionMode, "Precise, StatusOnly, or Ignore");
}

mod cache_limit {
    use alloc::string::String;

    use serde::{Deserialize, Deserializer, de};

    use super::CacheLimit;

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum CacheLimitValue {
        Units(usize),
        Name(String),
    }

    pub(super) fn optional<'de, D>(deserializer: D) -> Result<Option<CacheLimit>, D::Error>
    where
        D: Deserializer<'de>,
    {
        Option::<CacheLimitValue>::deserialize(deserializer)?
            .map(|value| match value {
                CacheLimitValue::Units(units) => Ok(CacheLimit::Units(units)),
                CacheLimitValue::Name(name) if name.eq_ignore_ascii_case("unlimited") => {
                    Ok(CacheLimit::Unlimited)
                }
                CacheLimitValue::Name(_) => Err(de::Error::custom(
                    "expected a positive integer or 'unlimited'",
                )),
            })
            .transpose()
    }
}
