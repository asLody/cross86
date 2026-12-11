use alloc::format;
use alloc::string::{String, ToString};

use backend_aarch64::cpuid::CpuidFeatureOverrides;
use backend_aarch64::{TsoMode, VectorTsoMode, X87ExceptionMode, X87Precision};

use crate::{CacheLimit, ConfigError, ConfigPreset, ProcessConfigPatch};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct EnvironmentOverrides {
    pub patch: ProcessConfigPatch,
    pub strict: Option<bool>,
}

macro_rules! define_env_schema {
    ($( $name:literal => |$overrides:ident, $value:ident| $handler:expr ),+ $(,)?) => {
        pub const ENV_VAR_NAMES: &[&str] = &[
            $( $name ),+
        ];

        fn apply_env_raw(
            key: &str,
            raw_value: &str,
            target: &mut EnvironmentOverrides,
        ) -> Result<(), String> {
            match key {
                $(
                    $name => {
                        let $overrides = target;
                        let $value = raw_value;
                        $handler
                    }
                )+
                _ => Ok(()),
            }
        }

        fn apply_env_entry(
            key: &str,
            raw_value: &str,
            target: &mut EnvironmentOverrides,
        ) -> Result<(), ConfigError> {
            apply_env_raw(key, raw_value, target).map_err(|reason| {
                ConfigError::InvalidEnvironment {
                    variable: key.to_string(),
                    reason,
                }
            })
        }
    };
}

define_env_schema! {
    "CROSS86_CONFIG_STRICT" => |overrides, value| {
        overrides.strict = Some(parse_bool(value)?);
        Ok(())
    },
    "CROSS86_PRESET" => |overrides, value| {
        overrides.patch.preset = Some(parse_named(
            value,
            ConfigPreset::parse_name,
            "default, performance, compat, or strict",
        )?);
        Ok(())
    },
    "CROSS86_BLOCK_LINK" => |overrides, value| {
        overrides.patch.engine.block_linking = Some(parse_bool(value)?);
        Ok(())
    },
    "CROSS86_BLOCK_INSTRUCTION_LIMIT" => |overrides, value| {
        overrides.patch.engine.block_instruction_limit = Some(parse_u16(value)?);
        Ok(())
    },
    "CROSS86_BLOCK_LIMIT" => |overrides, value| {
        overrides.patch.engine.block_limit = Some(parse_u16(value)?);
        Ok(())
    },
    "CROSS86_LARGE_EXECUTABLE_ENTRY_BUDGET" => |overrides, value| {
        overrides.patch.engine.large_executable_entry_budget = Some(parse_bool(value)?);
        Ok(())
    },
    "CROSS86_MAX_CACHED_UNITS" => |overrides, value| {
        overrides.patch.engine.max_cached_units = Some(if value.eq_ignore_ascii_case("unlimited") {
            CacheLimit::Unlimited
        } else {
            CacheLimit::Units(parse_usize(value)?)
        });
        Ok(())
    },
    "CROSS86_CODE_HEAP_INITIAL_BYTES" => |overrides, value| {
        overrides.patch.code_heap.initial_capacity_bytes = Some(parse_usize(value)?);
        Ok(())
    },
    "CROSS86_CODE_HEAP_MAX_BYTES" => |overrides, value| {
        overrides.patch.code_heap.max_capacity_bytes = Some(parse_usize(value)?);
        Ok(())
    },
    "CROSS86_SHARED_CODE_CACHE" => |overrides, value| {
        overrides.patch.shared_code_cache = Some(parse_bool(value)?);
        Ok(())
    },
    "CROSS86_SCALE_SMALL_TSC" => |overrides, value| {
        overrides.patch.scale_small_tsc = Some(parse_bool(value)?);
        Ok(())
    },
    "CROSS86_GUEST_FEATURES" => |overrides, value| {
        overrides.patch.guest_features = Some(CpuidFeatureOverrides::parse(value.as_bytes())?);
        Ok(())
    },
    "CROSS86_SYNC_SPLIT_LOCKS" => |overrides, value| {
        overrides.patch.translation.sync_split_locks = Some(parse_bool(value)?);
        Ok(())
    },
    "CROSS86_SIMD_DENORMAL_EXCEPTIONS" => |overrides, value| {
        overrides.patch.translation.simd_denormal_exceptions = Some(parse_bool(value)?);
        Ok(())
    },
    "CROSS86_STRICT_SIMD_ALIGNMENT" => |overrides, value| {
        overrides.patch.translation.strict_simd_alignment = Some(parse_bool(value)?);
        Ok(())
    },
    "CROSS86_PRECISE_FAULTS" => |overrides, value| {
        overrides.patch.translation.semantics.precise_faults = Some(parse_bool(value)?);
        Ok(())
    },
    "CROSS86_REPRODUCE_IMUL_PARITY" => |overrides, value| {
        overrides.patch.translation.semantics.reproduce_imul_parity = Some(parse_bool(value)?);
        Ok(())
    },
    "CROSS86_X87_EXCEPTIONS" => |overrides, value| {
        overrides.patch.translation.semantics.x87_exceptions = Some(parse_named(
            value,
            X87ExceptionMode::parse_name,
            "Precise, StatusOnly, Status, or Ignore",
        )?);
        Ok(())
    },
    "CROSS86_FUSE_MEMORY_ACROSS_INSTRUCTIONS" => |overrides, value| {
        overrides.patch.translation.experimental.cross_instruction_memory_fusion =
            Some(parse_bool(value)?);
        Ok(())
    },
    "CROSS86_TSO_MODE" => |overrides, value| {
        overrides.patch.translation.tso_mode = Some(parse_named(
            value,
            TsoMode::from_name,
            "Barriered, AcqRel, or Relaxed",
        )?);
        Ok(())
    },
    "CROSS86_ADAPTIVE_TSO" => |overrides, value| {
        overrides.patch.translation.adaptive_tso = Some(parse_bool(value)?);
        Ok(())
    },
    "CROSS86_USE_HARDWARE_TSO" => |overrides, value| {
        overrides.patch.translation.use_hardware_tso = Some(parse_bool(value)?);
        Ok(())
    },
    "CROSS86_VECTOR_TSO_MODE" => |overrides, value| {
        overrides.patch.translation.vector_tso_mode = Some(parse_named(
            value,
            VectorTsoMode::from_name,
            "Relaxed or MatchTso",
        )?);
        Ok(())
    },
    "CROSS86_X87_PRECISION" => |overrides, value| {
        overrides.patch.translation.x87_precision = Some(parse_named(
            value,
            X87Precision::from_name,
            "Extended or Double",
        )?);
        Ok(())
    },
    "CROSS86_DUMP_COMPILES" => |overrides, value| {
        overrides.patch.diagnostics.dump_compiles = Some(parse_bool(value)?);
        Ok(())
    },
    "CROSS86_COMPILE_STATS" => |overrides, value| {
        overrides.patch.diagnostics.compile_stats = Some(parse_bool(value)?);
        Ok(())
    },
    "CROSS86_JIT_MAP" => |overrides, value| {
        overrides.patch.diagnostics.jit_map = Some(parse_bool(value)?);
        Ok(())
    },
    "CROSS86_PERF_MAP" => |overrides, value| {
        overrides.patch.diagnostics.perf_map = Some(parse_bool(value)?);
        Ok(())
    },
    "CROSS86_TRANSFER_LOG" => |overrides, value| {
        overrides.patch.diagnostics.transfer_log = Some(parse_bool(value)?);
        Ok(())
    },
    "CROSS86_TELEMETRY" => |overrides, value| {
        overrides.patch.diagnostics.telemetry = Some(parse_bool(value)?);
        Ok(())
    },
}

#[must_use]
pub fn is_config_env_entry(entry: &[u8]) -> bool {
    let Some(separator) = entry.iter().position(|byte| *byte == b'=') else {
        return false;
    };
    let Ok(name) = core::str::from_utf8(&entry[..separator]) else {
        return false;
    };
    name == "CROSS86_CONFIG" || name == "CROSS86_PROFILE" || ENV_VAR_NAMES.contains(&name)
}

pub fn parse_env_pairs<'a, I>(entries: I) -> Result<EnvironmentOverrides, ConfigError>
where
    I: IntoIterator<Item = (&'a [u8], &'a [u8])>,
{
    let mut overrides = EnvironmentOverrides::default();
    for (raw_key, raw_value) in entries {
        let Ok(key) = core::str::from_utf8(raw_key) else {
            continue;
        };
        if !ENV_VAR_NAMES.contains(&key) {
            continue;
        }
        let value =
            core::str::from_utf8(raw_value).map_err(|_| ConfigError::InvalidEnvironment {
                variable: key.to_string(),
                reason: "expected UTF-8 value".to_string(),
            })?;
        apply_env_entry(key, value, &mut overrides)?;
    }
    Ok(overrides)
}

pub fn parse_env_lookup<F>(mut lookup: F) -> Result<EnvironmentOverrides, ConfigError>
where
    F: FnMut(&str) -> Result<Option<String>, String>,
{
    let mut overrides = EnvironmentOverrides::default();
    for &key in ENV_VAR_NAMES {
        let value = lookup(key).map_err(|reason| ConfigError::InvalidEnvironment {
            variable: key.to_string(),
            reason,
        })?;
        if let Some(value) = value {
            apply_env_entry(key, &value, &mut overrides)?;
        }
    }
    Ok(overrides)
}

fn parse_bool(value: &str) -> Result<bool, String> {
    if matches!(value, "1")
        || value.eq_ignore_ascii_case("true")
        || value.eq_ignore_ascii_case("yes")
        || value.eq_ignore_ascii_case("on")
    {
        Ok(true)
    } else if matches!(value, "0")
        || value.eq_ignore_ascii_case("false")
        || value.eq_ignore_ascii_case("no")
        || value.eq_ignore_ascii_case("off")
    {
        Ok(false)
    } else {
        Err("expected 0/1/true/false/yes/no/on/off".to_string())
    }
}

fn parse_named<T>(
    value: &str,
    parse: impl FnOnce(&str) -> Option<T>,
    expected: &'static str,
) -> Result<T, String> {
    parse(value).ok_or_else(|| format!("unknown value '{value}', expected {expected}"))
}

fn parse_u16(value: &str) -> Result<u16, String> {
    value
        .parse::<u16>()
        .map_err(|_| "expected unsigned 16-bit integer".to_string())
}

fn parse_usize(value: &str) -> Result<usize, String> {
    value
        .parse::<usize>()
        .map_err(|_| "expected unsigned integer".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_memory_order_and_compatibility_presets_disable_adaptive_tso() {
        let mut config = crate::ProcessConfig::default();
        assert!(config.translation.adaptive_tso);
        for (key, value) in [
            ("CROSS86_TSO_MODE", "AcqRel"),
            ("CROSS86_VECTOR_TSO_MODE", "MatchTso"),
            ("CROSS86_PRESET", "compat"),
            ("CROSS86_PRESET", "strict"),
            ("CROSS86_ADAPTIVE_TSO", "0"),
        ] {
            ConfigPreset::Default.apply(&mut config.translation);
            let overrides = parse_env_pairs([(key.as_bytes(), value.as_bytes())])
                .unwrap_or_else(|err| panic!("parse {key}: {err:?}"));
            overrides.patch.apply(&mut config);
            assert!(!config.translation.adaptive_tso, "{key}={value}");
        }
        ConfigPreset::Performance.apply(&mut config.translation);
        assert!(config.translation.adaptive_tso);
    }

    #[test]
    fn performance_preset_can_restore_split_lock_exclusion_independently() {
        let mut options = backend_aarch64::TranslationOptions::default();
        assert!(options.sync_split_locks);
        ConfigPreset::Performance.apply(&mut options);
        assert!(!options.sync_split_locks);
        assert!(!options.simd_denormal_exceptions);
        let parsed = parse_env_pairs([(b"CROSS86_SYNC_SPLIT_LOCKS".as_slice(), b"1".as_slice())])
            .unwrap_or_else(|err| panic!("split lock setting: {err:?}"));
        assert_eq!(parsed.patch.translation.sync_split_locks, Some(true));
        ConfigPreset::Compat.apply(&mut options);
        assert!(options.sync_split_locks && options.simd_denormal_exceptions);
    }

    #[test]
    fn parses_all_key_env_overrides_and_reports_variable_name_on_error() {
        let parsed = match parse_env_pairs([
            (b"CROSS86_PRESET".as_slice(), b"compat".as_slice()),
            (b"CROSS86_TSO_MODE".as_slice(), b"relaxed".as_slice()),
            (b"CROSS86_X87_EXCEPTIONS".as_slice(), b"status".as_slice()),
            (b"CROSS86_TELEMETRY".as_slice(), b"0".as_slice()),
            (
                b"CROSS86_SIMD_DENORMAL_EXCEPTIONS".as_slice(),
                b"1".as_slice(),
            ),
            (
                b"CROSS86_GUEST_FEATURES".as_slice(),
                b"-AVX,-FMA3".as_slice(),
            ),
            (b"CROSS86_CONFIG_STRICT".as_slice(), b"true".as_slice()),
        ]) {
            Ok(parsed) => parsed,
            Err(error) => panic!("failed to parse valid env pairs: {error}"),
        };

        assert_eq!(parsed.strict, Some(true));
        assert_eq!(parsed.patch.preset, Some(ConfigPreset::Compat));
        assert_eq!(parsed.patch.translation.tso_mode, Some(TsoMode::Relaxed));
        assert_eq!(
            parsed.patch.translation.semantics.x87_exceptions,
            Some(X87ExceptionMode::StatusOnly)
        );
        assert_eq!(parsed.patch.diagnostics.telemetry, Some(false));
        assert_eq!(
            parsed.patch.translation.simd_denormal_exceptions,
            Some(true)
        );
        assert_eq!(
            parsed.patch.guest_features,
            CpuidFeatureOverrides::parse(b"-AVX,-FMA3").ok()
        );

        let err = parse_env_pairs([(b"CROSS86_TSO_MODE".as_slice(), b"bogus".as_slice())]);
        assert!(matches!(
            err,
            Err(ConfigError::InvalidEnvironment { variable, .. }) if variable == "CROSS86_TSO_MODE"
        ));
    }

    #[test]
    fn recognizes_config_entries_for_child_propagation() {
        assert!(is_config_env_entry(b"CROSS86_TSO_MODE=AcqRel"));
        assert!(is_config_env_entry(b"CROSS86_PRESET=compat"));
        assert!(is_config_env_entry(b"CROSS86_CONFIG=/etc/cross86.json"));
        assert!(is_config_env_entry(b"CROSS86_PROFILE=game"));
        assert!(is_config_env_entry(b"CROSS86_GUEST_FEATURES=-AVX"));
        assert!(!is_config_env_entry(b"CROSS86_GDB_ONCE=127.0.0.1:1234"));
        assert!(!is_config_env_entry(b"PATH=/usr/bin"));
    }
}
