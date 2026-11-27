use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use backend_aarch64::cpuid::CpuidFeatureOverrides;
use backend_aarch64::{
    PauseMode, SemanticPolicy, TranslationOptions, TsoMode, VectorTsoMode, X87ExceptionMode,
    X87Precision,
};
use runtime::code::{BlockBudget, CodeHeapConfig};
use runtime::execution::EngineConfig;
use serde_json::{Map, Value};

use crate::{ConfigError, ConfigWarning};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ConfigPreset {
    Default,
    Performance,
    Compat,
    Strict,
}

impl ConfigPreset {
    #[must_use]
    pub fn parse_name(name: &str) -> Option<Self> {
        if name.eq_ignore_ascii_case("default") || name.eq_ignore_ascii_case("balanced") {
            Some(Self::Default)
        } else if name.eq_ignore_ascii_case("performance") || name.eq_ignore_ascii_case("fast") {
            Some(Self::Performance)
        } else if name.eq_ignore_ascii_case("compat")
            || name.eq_ignore_ascii_case("compatibility")
            || name.eq_ignore_ascii_case("safe")
        {
            Some(Self::Compat)
        } else if name.eq_ignore_ascii_case("strict") || name.eq_ignore_ascii_case("precise") {
            Some(Self::Strict)
        } else {
            None
        }
    }

    #[must_use]
    pub const fn reflect_name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Performance => "performance",
            Self::Compat => "compat",
            Self::Strict => "strict",
        }
    }

    pub fn apply(self, options: &mut TranslationOptions) {
        match self {
            Self::Default => {
                options.tso_mode = TsoMode::AcqRel;
                options.use_hardware_tso = true;
                options.vector_tso_mode = VectorTsoMode::MatchTso;
                options.x87_precision = X87Precision::Extended;
                options.pause_mode = PauseMode::Ignore;
                options.strict_simd_alignment = false;
                options.semantics = SemanticPolicy::performance();
                options.experimental_codegen.cross_instruction_memory_fusion = false;
            }
            Self::Performance => {
                options.tso_mode = TsoMode::AcqRel;
                options.use_hardware_tso = true;
                options.vector_tso_mode = VectorTsoMode::Relaxed;
                options.x87_precision = X87Precision::Double;
                options.pause_mode = PauseMode::Ignore;
                options.strict_simd_alignment = false;
                options.semantics = SemanticPolicy::performance();
                options.experimental_codegen.cross_instruction_memory_fusion = false;
            }
            Self::Compat => {
                options.tso_mode = TsoMode::AcqRel;
                options.use_hardware_tso = true;
                options.vector_tso_mode = VectorTsoMode::MatchTso;
                options.x87_precision = X87Precision::Extended;
                options.pause_mode = PauseMode::Ignore;
                options.strict_simd_alignment = false;
                options.semantics = SemanticPolicy {
                    precise_faults: false,
                    reproduce_imul_parity: true,
                    x87_exceptions: X87ExceptionMode::StatusOnly,
                };
                options.experimental_codegen.cross_instruction_memory_fusion = false;
            }
            Self::Strict => {
                options.tso_mode = TsoMode::Barriered;
                options.use_hardware_tso = false;
                options.vector_tso_mode = VectorTsoMode::MatchTso;
                options.x87_precision = X87Precision::Extended;
                options.pause_mode = PauseMode::Ignore;
                options.strict_simd_alignment = true;
                options.semantics = SemanticPolicy::precise();
                options.experimental_codegen.cross_instruction_memory_fusion = false;
            }
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct FrontendCapabilities {
    pub name: &'static str,
    pub shared_code_cache: bool,
    pub dump_compiles: bool,
    pub compile_stats: bool,
    pub jit_map: bool,
    pub perf_map: bool,
    pub transfer_log: bool,
    pub telemetry: bool,
    pub translation_trace: bool,
}

impl FrontendCapabilities {
    pub const LINUX: Self = Self {
        name: "Linux",
        shared_code_cache: true,
        dump_compiles: true,
        compile_stats: true,
        jit_map: true,
        perf_map: false,
        transfer_log: false,
        telemetry: false,
        translation_trace: true,
    };

    pub const ARM64EC: Self = Self {
        name: "ARM64EC",
        shared_code_cache: true,
        dump_compiles: false,
        compile_stats: false,
        jit_map: false,
        perf_map: true,
        transfer_log: true,
        telemetry: true,
        translation_trace: false,
    };

    pub const WOW64: Self = Self {
        name: "WOW64",
        shared_code_cache: false,
        dump_compiles: false,
        compile_stats: false,
        jit_map: false,
        perf_map: false,
        transfer_log: false,
        telemetry: false,
        translation_trace: false,
    };

    pub fn reconcile(&self, config: &mut ProcessConfig, warnings: &mut Vec<ConfigWarning>) {
        if config.shared_code_cache && !self.shared_code_cache {
            config.shared_code_cache = false;
            warnings.push(ConfigWarning::UnsupportedCapability {
                frontend: self.name,
                option: "shared_code_cache",
            });
        }
        reconcile_flag(
            &mut config.diagnostics.dump_compiles,
            self.dump_compiles,
            self.name,
            "diagnostics.dump_compiles",
            warnings,
        );
        reconcile_flag(
            &mut config.diagnostics.compile_stats,
            self.compile_stats,
            self.name,
            "diagnostics.compile_stats",
            warnings,
        );
        reconcile_flag(
            &mut config.diagnostics.jit_map,
            self.jit_map,
            self.name,
            "diagnostics.jit_map",
            warnings,
        );
        reconcile_flag(
            &mut config.diagnostics.perf_map,
            self.perf_map,
            self.name,
            "diagnostics.perf_map",
            warnings,
        );
        reconcile_flag(
            &mut config.diagnostics.transfer_log,
            self.transfer_log,
            self.name,
            "diagnostics.transfer_log",
            warnings,
        );
        reconcile_flag(
            &mut config.diagnostics.telemetry,
            self.telemetry,
            self.name,
            "diagnostics.telemetry",
            warnings,
        );
        if config.diagnostics.translation_trace.is_some() && !self.translation_trace {
            config.diagnostics.translation_trace = None;
            warnings.push(ConfigWarning::UnsupportedCapability {
                frontend: self.name,
                option: "diagnostics.translation_trace",
            });
        }
    }
}

fn reconcile_flag(
    value: &mut bool,
    supported: bool,
    frontend: &'static str,
    option: &'static str,
    warnings: &mut Vec<ConfigWarning>,
) {
    if *value && !supported {
        *value = false;
        warnings.push(ConfigWarning::UnsupportedCapability { frontend, option });
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ProcessConfig {
    pub translation: TranslationOptions,
    pub guest_features: CpuidFeatureOverrides,
    pub engine: EngineConfig,
    pub code_heap: CodeHeapConfig,
    pub diagnostics: DiagnosticsConfig,
    pub scale_small_tsc: bool,
    pub shared_code_cache: bool,
}

impl Default for ProcessConfig {
    fn default() -> Self {
        Self {
            translation: TranslationOptions::default(),
            guest_features: CpuidFeatureOverrides::none(),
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
        if self
            .diagnostics
            .translation_trace
            .as_deref()
            .is_some_and(str::is_empty)
        {
            return Err("translation_trace path must not be empty");
        }
        Ok(())
    }

    #[must_use]
    pub fn format_summary(&self, frontend: &str, program: &str) -> String {
        let options = &self.translation;
        let budget = self.engine.block_budget();
        format!(
            "{frontend} config: program={program} x87={:?} tso={:?} hardware_tso={} vector={:?} \
             instructions={} blocks={} linking={} heap={}/{} tsc={}/{} shared_cache={}",
            options.x87_precision,
            options.tso_mode,
            options.use_hardware_tso,
            options.vector_tso_mode,
            budget.instruction_limit,
            budget.block_limit,
            self.engine.block_linking(),
            self.code_heap.initial_capacity_bytes,
            self.code_heap.max_capacity_bytes,
            options.tsc.guest_hz,
            options.tsc.counter_hz,
            self.shared_code_cache,
        )
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DiagnosticsConfig {
    pub dump_compiles: bool,
    pub compile_stats: bool,
    pub jit_map: bool,
    pub perf_map: bool,
    pub transfer_log: bool,
    pub telemetry: bool,
    pub translation_trace: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProcessConfigPatch {
    pub preset: Option<ConfigPreset>,
    pub translation: TranslationOptionsPatch,
    pub guest_features: Option<CpuidFeatureOverrides>,
    pub engine: EngineConfigPatch,
    pub code_heap: CodeHeapConfigPatch,
    pub diagnostics: DiagnosticsConfigPatch,
    pub scale_small_tsc: Option<bool>,
    pub shared_code_cache: Option<bool>,
}

impl ProcessConfigPatch {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.preset.is_none()
            && self.translation.is_empty()
            && self.guest_features.is_none()
            && self.engine.is_empty()
            && self.code_heap.is_empty()
            && self.diagnostics.is_empty()
            && self.scale_small_tsc.is_none()
            && self.shared_code_cache.is_none()
    }

    pub fn apply(&self, config: &mut ProcessConfig) {
        if let Some(preset) = self.preset {
            preset.apply(&mut config.translation);
        }
        self.translation.apply(&mut config.translation);
        assign(&mut config.guest_features, self.guest_features);
        self.engine.apply(&mut config.engine);
        self.code_heap.apply(&mut config.code_heap);
        self.diagnostics.apply(&mut config.diagnostics);
        assign(&mut config.scale_small_tsc, self.scale_small_tsc);
        assign(&mut config.shared_code_cache, self.shared_code_cache);
    }

    pub(crate) fn parse_object(
        source: &str,
        path: &str,
        object: &Map<String, Value>,
        warnings: &mut Vec<ConfigWarning>,
    ) -> Result<Self, ConfigError> {
        let mut patch = Self::default();
        for (key, value) in object {
            if value.is_null() {
                continue;
            }
            match key.as_str() {
                "preset" => {
                    let raw = expect_string(path, key, value)?;
                    patch.preset = Some(ConfigPreset::parse_name(raw).ok_or_else(|| {
                        ConfigError::InvalidJson(format!(
                            "{path}.{key}: unknown value '{raw}', expected default, performance, compat, or strict"
                        ))
                    })?);
                }
                "translation" => {
                    let map = expect_object(path, key, value)?;
                    let sub_path = format!("{path}.translation");
                    patch.translation =
                        TranslationOptionsPatch::parse_object(source, &sub_path, map, warnings)?;
                }
                "guest_features" => {
                    let raw = expect_string(path, key, value)?;
                    let overrides = CpuidFeatureOverrides::parse(raw.as_bytes())
                        .map_err(|err| ConfigError::InvalidJson(format!("{path}.{key}: {err}")))?;
                    patch.guest_features = Some(overrides);
                }
                "engine" => {
                    let map = expect_object(path, key, value)?;
                    let sub_path = format!("{path}.engine");
                    patch.engine =
                        EngineConfigPatch::parse_object(source, &sub_path, map, warnings)?;
                }
                "code_heap" => {
                    let map = expect_object(path, key, value)?;
                    let sub_path = format!("{path}.code_heap");
                    patch.code_heap =
                        CodeHeapConfigPatch::parse_object(source, &sub_path, map, warnings)?;
                }
                "diagnostics" => {
                    let map = expect_object(path, key, value)?;
                    let sub_path = format!("{path}.diagnostics");
                    patch.diagnostics =
                        DiagnosticsConfigPatch::parse_object(source, &sub_path, map, warnings)?;
                }
                "scale_small_tsc" => {
                    patch.scale_small_tsc = Some(expect_bool(path, key, value)?);
                }
                "shared_code_cache" => {
                    patch.shared_code_cache = Some(expect_bool(path, key, value)?);
                }
                _ => {
                    warnings.push(ConfigWarning::UnknownField {
                        source: source.to_string(),
                        path: path.to_string(),
                        field: key.clone(),
                    });
                }
            }
        }
        Ok(patch)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TranslationOptionsPatch {
    pub tso_mode: Option<TsoMode>,
    pub use_hardware_tso: Option<bool>,
    pub vector_tso_mode: Option<VectorTsoMode>,
    pub x87_precision: Option<X87Precision>,
    pub pause_mode: Option<PauseMode>,
    pub strict_simd_alignment: Option<bool>,
    pub semantics: SemanticPolicyPatch,
    pub experimental: ExperimentalCodegenPatch,
    pub cross_instruction_memory_fusion: Option<bool>,
}

impl TranslationOptionsPatch {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tso_mode.is_none()
            && self.use_hardware_tso.is_none()
            && self.vector_tso_mode.is_none()
            && self.x87_precision.is_none()
            && self.pause_mode.is_none()
            && self.strict_simd_alignment.is_none()
            && self.semantics.is_empty()
            && self.experimental.is_empty()
            && self.cross_instruction_memory_fusion.is_none()
    }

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
        self.experimental.apply(options);
    }

    fn parse_object(
        source: &str,
        path: &str,
        object: &Map<String, Value>,
        warnings: &mut Vec<ConfigWarning>,
    ) -> Result<Self, ConfigError> {
        let mut patch = Self::default();
        for (key, value) in object {
            if value.is_null() {
                continue;
            }
            match key.as_str() {
                "tso_mode" => {
                    patch.tso_mode = Some(parse_named(
                        path,
                        key,
                        value,
                        TsoMode::from_name,
                        "Barriered, AcqRel, or Relaxed",
                    )?);
                }
                "use_hardware_tso" => {
                    patch.use_hardware_tso = Some(expect_bool(path, key, value)?);
                }
                "vector_tso_mode" => {
                    patch.vector_tso_mode = Some(parse_named(
                        path,
                        key,
                        value,
                        VectorTsoMode::from_name,
                        "Relaxed or MatchTso",
                    )?);
                }
                "x87_precision" => {
                    patch.x87_precision = Some(parse_named(
                        path,
                        key,
                        value,
                        X87Precision::from_name,
                        "Extended or Double",
                    )?);
                }
                "pause_mode" => {
                    patch.pause_mode = Some(parse_named(
                        path,
                        key,
                        value,
                        PauseMode::from_name,
                        "Ignore, Yield, Wfi, or SevlWfe",
                    )?);
                }
                "strict_simd_alignment" => {
                    patch.strict_simd_alignment = Some(expect_bool(path, key, value)?);
                }
                "semantics" => {
                    let map = expect_object(path, key, value)?;
                    let sub_path = format!("{path}.semantics");
                    patch.semantics =
                        SemanticPolicyPatch::parse_object(source, &sub_path, map, warnings)?;
                }
                "experimental" => {
                    let map = expect_object(path, key, value)?;
                    let sub_path = format!("{path}.experimental");
                    patch.experimental =
                        ExperimentalCodegenPatch::parse_object(source, &sub_path, map, warnings)?;
                }
                "cross_instruction_memory_fusion" => {
                    patch.cross_instruction_memory_fusion = Some(expect_bool(path, key, value)?);
                }
                _ => {
                    warnings.push(ConfigWarning::UnknownField {
                        source: source.to_string(),
                        path: path.to_string(),
                        field: key.clone(),
                    });
                }
            }
        }
        Ok(patch)
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SemanticPolicyPatch {
    pub precise_faults: Option<bool>,
    pub reproduce_imul_parity: Option<bool>,
    pub x87_exceptions: Option<X87ExceptionMode>,
}

impl SemanticPolicyPatch {
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.precise_faults.is_none()
            && self.reproduce_imul_parity.is_none()
            && self.x87_exceptions.is_none()
    }

    fn apply(&self, options: &mut TranslationOptions) {
        assign(&mut options.semantics.precise_faults, self.precise_faults);
        assign(
            &mut options.semantics.reproduce_imul_parity,
            self.reproduce_imul_parity,
        );
        assign(&mut options.semantics.x87_exceptions, self.x87_exceptions);
    }

    fn parse_object(
        source: &str,
        path: &str,
        object: &Map<String, Value>,
        warnings: &mut Vec<ConfigWarning>,
    ) -> Result<Self, ConfigError> {
        let mut patch = Self::default();
        for (key, value) in object {
            if value.is_null() {
                continue;
            }
            match key.as_str() {
                "precise_faults" => {
                    patch.precise_faults = Some(expect_bool(path, key, value)?);
                }
                "reproduce_imul_parity" => {
                    patch.reproduce_imul_parity = Some(expect_bool(path, key, value)?);
                }
                "x87_exceptions" => {
                    patch.x87_exceptions = Some(parse_named(
                        path,
                        key,
                        value,
                        X87ExceptionMode::parse_name,
                        "Precise, StatusOnly, Status, or Ignore",
                    )?);
                }
                _ => {
                    warnings.push(ConfigWarning::UnknownField {
                        source: source.to_string(),
                        path: path.to_string(),
                        field: key.clone(),
                    });
                }
            }
        }
        Ok(patch)
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ExperimentalCodegenPatch {
    pub cross_instruction_memory_fusion: Option<bool>,
}

impl ExperimentalCodegenPatch {
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.cross_instruction_memory_fusion.is_none()
    }

    fn apply(&self, options: &mut TranslationOptions) {
        assign(
            &mut options.experimental_codegen.cross_instruction_memory_fusion,
            self.cross_instruction_memory_fusion,
        );
    }

    fn parse_object(
        source: &str,
        path: &str,
        object: &Map<String, Value>,
        warnings: &mut Vec<ConfigWarning>,
    ) -> Result<Self, ConfigError> {
        let mut patch = Self::default();
        for (key, value) in object {
            if value.is_null() {
                continue;
            }
            match key.as_str() {
                "cross_instruction_memory_fusion" => {
                    patch.cross_instruction_memory_fusion = Some(expect_bool(path, key, value)?);
                }
                _ => {
                    warnings.push(ConfigWarning::UnknownField {
                        source: source.to_string(),
                        path: path.to_string(),
                        field: key.clone(),
                    });
                }
            }
        }
        Ok(patch)
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct EngineConfigPatch {
    pub block_instruction_limit: Option<u16>,
    pub block_limit: Option<u16>,
    pub block_linking: Option<bool>,
    pub large_executable_entry_budget: Option<bool>,
    pub max_cached_units: Option<CacheLimit>,
}

impl EngineConfigPatch {
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.block_instruction_limit.is_none()
            && self.block_limit.is_none()
            && self.block_linking.is_none()
            && self.large_executable_entry_budget.is_none()
            && self.max_cached_units.is_none()
    }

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

    fn parse_object(
        source: &str,
        path: &str,
        object: &Map<String, Value>,
        warnings: &mut Vec<ConfigWarning>,
    ) -> Result<Self, ConfigError> {
        let mut patch = Self::default();
        for (key, value) in object {
            if value.is_null() {
                continue;
            }
            match key.as_str() {
                "block_instruction_limit" => {
                    patch.block_instruction_limit = Some(expect_u16(path, key, value)?);
                }
                "block_limit" => {
                    patch.block_limit = Some(expect_u16(path, key, value)?);
                }
                "block_linking" => {
                    patch.block_linking = Some(expect_bool(path, key, value)?);
                }
                "large_executable_entry_budget" => {
                    patch.large_executable_entry_budget = Some(expect_bool(path, key, value)?);
                }
                "max_cached_units" => {
                    patch.max_cached_units = Some(parse_cache_limit(path, key, value)?);
                }
                _ => {
                    warnings.push(ConfigWarning::UnknownField {
                        source: source.to_string(),
                        path: path.to_string(),
                        field: key.clone(),
                    });
                }
            }
        }
        Ok(patch)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CacheLimit {
    Unlimited,
    Units(usize),
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CodeHeapConfigPatch {
    pub initial_capacity_bytes: Option<usize>,
    pub max_capacity_bytes: Option<usize>,
}

impl CodeHeapConfigPatch {
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.initial_capacity_bytes.is_none() && self.max_capacity_bytes.is_none()
    }

    fn apply(&self, config: &mut CodeHeapConfig) {
        assign(
            &mut config.initial_capacity_bytes,
            self.initial_capacity_bytes,
        );
        assign(&mut config.max_capacity_bytes, self.max_capacity_bytes);
    }

    fn parse_object(
        source: &str,
        path: &str,
        object: &Map<String, Value>,
        warnings: &mut Vec<ConfigWarning>,
    ) -> Result<Self, ConfigError> {
        let mut patch = Self::default();
        for (key, value) in object {
            if value.is_null() {
                continue;
            }
            match key.as_str() {
                "initial_capacity_bytes" => {
                    patch.initial_capacity_bytes = Some(expect_usize(path, key, value)?);
                }
                "max_capacity_bytes" => {
                    patch.max_capacity_bytes = Some(expect_usize(path, key, value)?);
                }
                _ => {
                    warnings.push(ConfigWarning::UnknownField {
                        source: source.to_string(),
                        path: path.to_string(),
                        field: key.clone(),
                    });
                }
            }
        }
        Ok(patch)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TraceTarget {
    Disabled,
    Path(String),
}

impl TraceTarget {
    #[must_use]
    pub fn parse_str(value: &str) -> Self {
        if value.is_empty()
            || value.eq_ignore_ascii_case("none")
            || value.eq_ignore_ascii_case("off")
            || value.eq_ignore_ascii_case("false")
            || value == "0"
        {
            Self::Disabled
        } else {
            Self::Path(value.to_string())
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DiagnosticsConfigPatch {
    pub dump_compiles: Option<bool>,
    pub compile_stats: Option<bool>,
    pub jit_map: Option<bool>,
    pub perf_map: Option<bool>,
    pub transfer_log: Option<bool>,
    pub telemetry: Option<bool>,
    pub translation_trace: Option<TraceTarget>,
}

impl DiagnosticsConfigPatch {
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.dump_compiles.is_none()
            && self.compile_stats.is_none()
            && self.jit_map.is_none()
            && self.perf_map.is_none()
            && self.transfer_log.is_none()
            && self.telemetry.is_none()
            && self.translation_trace.is_none()
    }

    fn apply(&self, config: &mut DiagnosticsConfig) {
        assign(&mut config.dump_compiles, self.dump_compiles);
        assign(&mut config.compile_stats, self.compile_stats);
        assign(&mut config.jit_map, self.jit_map);
        assign(&mut config.perf_map, self.perf_map);
        assign(&mut config.transfer_log, self.transfer_log);
        assign(&mut config.telemetry, self.telemetry);
        match &self.translation_trace {
            Some(TraceTarget::Disabled) => config.translation_trace = None,
            Some(TraceTarget::Path(path)) => config.translation_trace = Some(path.clone()),
            None => {}
        }
    }

    fn parse_object(
        source: &str,
        path: &str,
        object: &Map<String, Value>,
        warnings: &mut Vec<ConfigWarning>,
    ) -> Result<Self, ConfigError> {
        let mut patch = Self::default();
        for (key, value) in object {
            if value.is_null() {
                continue;
            }
            match key.as_str() {
                "dump_compiles" => {
                    patch.dump_compiles = Some(expect_bool(path, key, value)?);
                }
                "compile_stats" => {
                    patch.compile_stats = Some(expect_bool(path, key, value)?);
                }
                "jit_map" => {
                    patch.jit_map = Some(expect_bool(path, key, value)?);
                }
                "perf_map" => {
                    patch.perf_map = Some(expect_bool(path, key, value)?);
                }
                "transfer_log" => {
                    patch.transfer_log = Some(expect_bool(path, key, value)?);
                }
                "telemetry" => {
                    patch.telemetry = Some(expect_bool(path, key, value)?);
                }
                "translation_trace" => {
                    patch.translation_trace = Some(parse_trace_target(path, key, value)?);
                }
                _ => {
                    warnings.push(ConfigWarning::UnknownField {
                        source: source.to_string(),
                        path: path.to_string(),
                        field: key.clone(),
                    });
                }
            }
        }
        Ok(patch)
    }
}

fn assign<T: Copy>(target: &mut T, value: Option<T>) {
    if let Some(value) = value {
        *target = value;
    }
}

fn expect_bool(path: &str, key: &str, value: &Value) -> Result<bool, ConfigError> {
    value
        .as_bool()
        .ok_or_else(|| ConfigError::InvalidJson(format!("{path}.{key}: expected boolean")))
}

fn expect_string<'a>(path: &str, key: &str, value: &'a Value) -> Result<&'a str, ConfigError> {
    value
        .as_str()
        .ok_or_else(|| ConfigError::InvalidJson(format!("{path}.{key}: expected string")))
}

fn expect_object<'a>(
    path: &str,
    key: &str,
    value: &'a Value,
) -> Result<&'a Map<String, Value>, ConfigError> {
    value
        .as_object()
        .ok_or_else(|| ConfigError::InvalidJson(format!("{path}.{key}: expected object")))
}

fn expect_u16(path: &str, key: &str, value: &Value) -> Result<u16, ConfigError> {
    value
        .as_u64()
        .and_then(|v| u16::try_from(v).ok())
        .ok_or_else(|| {
            ConfigError::InvalidJson(format!("{path}.{key}: expected unsigned 16-bit integer"))
        })
}

fn expect_usize(path: &str, key: &str, value: &Value) -> Result<usize, ConfigError> {
    value
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| ConfigError::InvalidJson(format!("{path}.{key}: expected unsigned integer")))
}

fn parse_named<T>(
    path: &str,
    key: &str,
    value: &Value,
    parse: impl FnOnce(&str) -> Option<T>,
    expected: &'static str,
) -> Result<T, ConfigError> {
    let raw = expect_string(path, key, value)?;
    parse(raw).ok_or_else(|| {
        ConfigError::InvalidJson(format!(
            "{path}.{key}: unknown value '{raw}', expected {expected}"
        ))
    })
}

fn parse_cache_limit(path: &str, key: &str, value: &Value) -> Result<CacheLimit, ConfigError> {
    if let Some(units) = value.as_u64().and_then(|v| usize::try_from(v).ok()) {
        return Ok(CacheLimit::Units(units));
    }
    if let Some(name) = value.as_str()
        && name.eq_ignore_ascii_case("unlimited")
    {
        return Ok(CacheLimit::Unlimited);
    }
    Err(ConfigError::InvalidJson(format!(
        "{path}.{key}: expected a positive integer or 'unlimited'"
    )))
}

fn parse_trace_target(path: &str, key: &str, value: &Value) -> Result<TraceTarget, ConfigError> {
    if let Some(false) = value.as_bool() {
        return Ok(TraceTarget::Disabled);
    }
    if let Some(text) = value.as_str() {
        return Ok(TraceTarget::parse_str(text));
    }
    Err(ConfigError::InvalidJson(format!(
        "{path}.{key}: expected a file path string or false"
    )))
}
