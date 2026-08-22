use alloc::borrow::ToOwned;
use alloc::string::String;
use alloc::vec::Vec;

use backend_aarch64::{
    FpAccuracy, HostFeatures, SemanticPolicy, TranslationOptions, TscClock, TsoMode, VectorTsoMode,
    cpuid::CpuidFeatureOverrides,
};
use runtime::code::CodeHeapConfig;
use runtime::execution::EngineConfig;

use crate::{LinuxHostEnvironment, host_features_from_env};

#[derive(Clone, Debug)]
pub struct LinuxLaunchConfig {
    pub host_features: Option<HostFeatures>,
    pub cpuid_overrides: CpuidFeatureOverrides,
    pub translation_options: TranslationOptions,
    pub(crate) tso_mode_from_env: bool,
    pub(crate) guest_root_prefix: Option<Vec<u8>>,
    pub block_link_enabled: bool,
    pub engine_config: EngineConfig,
    pub code_heap_config: CodeHeapConfig,
    pub(crate) dump_compiles: bool,
    pub(crate) compile_stats: bool,
    pub(crate) jit_map: bool,
    pub(crate) translation_trace: Option<Vec<u8>>,
    gdb_runtime_breaks: bool,
}

impl Default for LinuxLaunchConfig {
    fn default() -> Self {
        Self {
            host_features: None,
            cpuid_overrides: CpuidFeatureOverrides::none(),
            translation_options: TranslationOptions {
                semantics: SemanticPolicy::performance(),
                ..TranslationOptions::default()
            },
            tso_mode_from_env: false,
            guest_root_prefix: None,
            block_link_enabled: true,
            engine_config: EngineConfig::default(),
            code_heap_config: CodeHeapConfig::default(),
            dump_compiles: false,
            compile_stats: false,
            jit_map: false,
            translation_trace: None,
            gdb_runtime_breaks: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_defaults_to_explicit_performance_semantics() {
        assert_eq!(
            LinuxLaunchConfig::default().translation_options.semantics,
            SemanticPolicy::performance()
        );
    }

    #[test]
    fn environment_overrides_x87_exception_semantics() {
        let environment = LinuxHostEnvironment::new(
            [b"loader"],
            [
                b"CROSS86_DELIVER_PENDING_X87_EXCEPTIONS=1".as_slice(),
                b"CROSS86_TRACK_X87_EXCEPTION_STATUS=1".as_slice(),
            ],
        );
        let config = LinuxLaunchConfig {
            host_features: Some(HostFeatures::empty()),
            ..LinuxLaunchConfig::default()
        }
        .apply_environment(&environment)
        .expect("valid boolean overrides must parse");

        assert!(
            config
                .translation_options
                .semantics
                .deliver_pending_x87_exceptions
        );
        assert!(
            config
                .translation_options
                .semantics
                .track_x87_exception_status
        );
    }
}

impl LinuxLaunchConfig {
    #[must_use]
    pub(crate) const fn with_gdb_runtime_breaks(mut self) -> Self {
        self.gdb_runtime_breaks = true;
        self
    }

    pub(crate) fn apply_environment(
        mut self,
        environment: &LinuxHostEnvironment,
    ) -> Result<Self, String> {
        if self.host_features.is_none() {
            self.host_features = Some(host_features_from_env(environment)?);
        }
        if let Some(value) = env_value(environment, b"CROSS86_GUEST_FEATURES") {
            self.cpuid_overrides = CpuidFeatureOverrides::parse(value)?;
        }
        if let Some(value) = env_value(environment, b"CROSS86_ROOTFS") {
            let Some(root_prefix) = crate::guest_path::guest_root_prefix_from_path(value) else {
                return Err("CROSS86_ROOTFS must name an absolute Linux rootfs".to_owned());
            };
            self.guest_root_prefix = Some(root_prefix);
        }

        if let Some(enabled) = env_bool(environment, b"CROSS86_BLOCK_LINK")? {
            self.block_link_enabled = enabled;
        }
        self.engine_config = self
            .engine_config
            .with_block_linking(self.block_link_enabled);
        if let Some(enabled) = env_bool(environment, b"CROSS86_FIXED_TSC")? {
            self.translation_options.fixed_tsc = enabled;
        }
        if let Some(enabled) = env_bool(environment, b"CROSS86_STRICT_SIMD_ALIGNMENT")? {
            self.translation_options.strict_simd_alignment = enabled;
        }
        if let Some(enabled) = env_bool(environment, b"CROSS86_PRECISE_FAULTS")? {
            self.translation_options.semantics.precise_faults = enabled;
        }
        if let Some(enabled) = env_bool(environment, b"CROSS86_DELIVER_PENDING_X87_EXCEPTIONS")? {
            self.translation_options
                .semantics
                .deliver_pending_x87_exceptions = enabled;
        }
        if let Some(enabled) = env_bool(environment, b"CROSS86_TRACK_X87_EXCEPTION_STATUS")? {
            self.translation_options
                .semantics
                .track_x87_exception_status = enabled;
        }
        if let Some(enabled) = env_bool(environment, b"CROSS86_UNALIGNED_ATOMIC_FALLBACKS")? {
            self.translation_options
                .semantics
                .unaligned_atomic_fallbacks = enabled;
        }
        if let Some(enabled) = env_bool(environment, b"CROSS86_PRECISE_UNALIGNED_ATOMICS")? {
            self.translation_options.semantics.precise_unaligned_atomics = enabled;
        }
        if let Some(enabled) = env_bool(environment, b"CROSS86_SCALE_SMALL_TSC")? {
            self.translation_options.semantics.scale_small_tsc = enabled;
        }
        if let Some(enabled) = env_bool(environment, b"CROSS86_DEFER_PATH_FLAG_STORES")? {
            self.translation_options.semantics.defer_path_flag_stores = enabled;
        }
        if let Some(enabled) = env_bool(environment, b"CROSS86_FUSE_MEMORY_ACROSS_INSTRUCTIONS")? {
            self.translation_options
                .semantics
                .fuse_memory_across_instructions = enabled;
        }
        if let Some(enabled) = env_bool(environment, b"CROSS86_DUMP_COMPILES")? {
            self.dump_compiles = enabled;
        }
        if let Some(enabled) = env_bool(environment, b"CROSS86_COMPILE_STATS")? {
            self.compile_stats = enabled;
        }
        if let Some(enabled) = env_bool(environment, b"CROSS86_JIT_MAP")? {
            self.jit_map = enabled;
        }
        if let Some(path) = env_value(environment, b"CROSS86_TRANSLATION_TRACE")
            && !path.is_empty()
        {
            self.translation_trace = Some(path.to_vec());
        }
        self.translation_options.tsc =
            configured_tsc_clock(self.translation_options.semantics.scale_small_tsc);
        if let Some(tso_mode) = env_value(environment, b"CROSS86_TSO_MODE")
            .map(parse_env_tso_mode)
            .transpose()?
        {
            self.translation_options.tso_mode = tso_mode;
            self.tso_mode_from_env = true;
        }
        if let Some(vector_tso_mode) = env_value(environment, b"CROSS86_VECTOR_TSO_MODE")
            .map(parse_env_vector_tso_mode)
            .transpose()?
        {
            self.translation_options.vector_tso_mode = vector_tso_mode;
        }
        if let Some(fp_accuracy) = env_value(environment, b"CROSS86_FP_ACCURACY")
            .map(parse_env_fp_accuracy)
            .transpose()?
        {
            self.translation_options.fp_accuracy = fp_accuracy;
        }
        if let Some(x87_precision) = env_value(environment, b"CROSS86_X87_PRECISION")
            .map(parse_env_x87_precision)
            .transpose()?
        {
            self.translation_options.x87_precision = x87_precision;
        }
        if self.translation_options.semantics.precise_faults
            && self
                .translation_options
                .semantics
                .fuse_memory_across_instructions
        {
            return Err(
                "cross-instruction memory fusion requires imprecise fault state".to_owned(),
            );
        }

        apply_block_budget_env_overrides(environment, &mut self)?;
        if self.gdb_runtime_breaks {
            self.disable_hot_linking();
        }
        Ok(self)
    }

    fn disable_hot_linking(&mut self) {
        self.block_link_enabled = false;
        self.engine_config = self.engine_config.with_block_linking(false);
    }
}

fn env_value<'a>(environment: &'a LinuxHostEnvironment, key: &[u8]) -> Option<&'a [u8]> {
    environment
        .envp()
        .iter()
        .find_map(|entry| split_env(entry, key))
}

fn env_bool(environment: &LinuxHostEnvironment, key: &[u8]) -> Result<Option<bool>, String> {
    env_value(environment, key).map(parse_env_bool).transpose()
}

fn split_env<'a>(entry: &'a [u8], key: &[u8]) -> Option<&'a [u8]> {
    let value = entry.strip_prefix(key)?;
    value.strip_prefix(b"=")
}

fn parse_env_bool(value: &[u8]) -> Result<bool, String> {
    match value {
        b"1" | b"true" | b"TRUE" | b"yes" | b"YES" | b"on" | b"ON" => Ok(true),
        b"0" | b"false" | b"FALSE" | b"no" | b"NO" | b"off" | b"OFF" => Ok(false),
        _ => Err("expected 0/1/true/false".to_owned()),
    }
}

fn parse_env_tso_mode(value: &[u8]) -> Result<TsoMode, String> {
    let mode = core::str::from_utf8(value).map_err(|_| "expected utf-8 tso mode".to_owned())?;
    TsoMode::from_name(mode).ok_or_else(|| "expected Barriered/AcqRel/Relaxed".to_owned())
}

fn parse_env_vector_tso_mode(value: &[u8]) -> Result<VectorTsoMode, String> {
    let mode =
        core::str::from_utf8(value).map_err(|_| "expected utf-8 vector tso mode".to_owned())?;
    VectorTsoMode::from_name(mode).ok_or_else(|| "expected Relaxed/MatchTso".to_owned())
}

fn parse_env_fp_accuracy(value: &[u8]) -> Result<FpAccuracy, String> {
    let mode = core::str::from_utf8(value).map_err(|_| "expected utf-8 fp accuracy".to_owned())?;
    FpAccuracy::from_name(mode).ok_or_else(|| "expected Exact/Fast".to_owned())
}

fn parse_env_x87_precision(value: &[u8]) -> Result<backend_aarch64::X87Precision, String> {
    let mode =
        core::str::from_utf8(value).map_err(|_| "expected utf-8 x87 precision".to_owned())?;
    backend_aarch64::X87Precision::from_name(mode)
        .ok_or_else(|| "expected Extended/Double".to_owned())
}

fn parse_env_u16(value: &[u8]) -> Result<u16, String> {
    let text = core::str::from_utf8(value).map_err(|_| "expected utf-8 integer".to_owned())?;
    text.parse::<u16>()
        .map_err(|_| "expected unsigned 16-bit integer".to_owned())
}

fn configured_tsc_clock(scale_small: bool) -> TscClock {
    let counter_hz = read_host_counter_hz();
    if scale_small {
        TscClock::scaled_minimum(counter_hz, TscClock::DEFAULT_GUEST_HZ)
    } else {
        TscClock::calibrated(counter_hz, counter_hz)
    }
}

#[cfg(target_arch = "aarch64")]
fn read_host_counter_hz() -> u32 {
    let value: u64;
    unsafe {
        core::arch::asm!("mrs {out}, cntfrq_el0", out = out(reg) value, options(nomem, nostack, preserves_flags));
    }
    value.min(u32::MAX as u64) as u32
}

#[cfg(not(target_arch = "aarch64"))]
fn read_host_counter_hz() -> u32 {
    0
}

fn apply_block_budget_env_overrides(
    environment: &LinuxHostEnvironment,
    config: &mut LinuxLaunchConfig,
) -> Result<(), String> {
    let mut budget = config.engine_config.block_budget();

    if let Some(value) = env_value(environment, b"CROSS86_BLOCK_INSTRUCTION_LIMIT")
        .map(parse_env_u16)
        .transpose()?
    {
        budget.instruction_limit = value.max(1);
    }
    if let Some(value) = env_value(environment, b"CROSS86_BLOCK_LIMIT")
        .map(parse_env_u16)
        .transpose()?
    {
        budget.block_limit = value.max(1);
    }
    config.engine_config = config.engine_config.with_block_budget(budget);

    Ok(())
}
