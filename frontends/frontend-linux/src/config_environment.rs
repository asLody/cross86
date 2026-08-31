use alloc::string::{String, ToString};
use alloc::vec::Vec;

use backend_aarch64::{PauseMode, TsoMode, VectorTsoMode, X87ExceptionMode, X87Precision};
use translator_config::{CacheLimit, ProcessConfigPatch};

use crate::LinuxHostEnvironment;

pub(crate) fn process_overrides(
    environment: &LinuxHostEnvironment,
) -> Result<ProcessConfigPatch, String> {
    let mut patch = ProcessConfigPatch::default();
    for entry in environment.envp() {
        let Some((key, value)) = split_entry(entry) else {
            continue;
        };
        match key {
            b"CROSS86_BLOCK_LINK" => patch.engine.block_linking = Some(parse_bool(value)?),
            b"CROSS86_BLOCK_INSTRUCTION_LIMIT" => {
                patch.engine.block_instruction_limit = Some(parse_u16(value)?)
            }
            b"CROSS86_BLOCK_LIMIT" => patch.engine.block_limit = Some(parse_u16(value)?),
            b"CROSS86_LARGE_EXECUTABLE_ENTRY_BUDGET" => {
                patch.engine.large_executable_entry_budget = Some(parse_bool(value)?)
            }
            b"CROSS86_MAX_CACHED_UNITS" => {
                patch.engine.max_cached_units = Some(if value.eq_ignore_ascii_case(b"unlimited") {
                    CacheLimit::Unlimited
                } else {
                    CacheLimit::Units(parse_usize(value)?)
                })
            }
            b"CROSS86_SHARED_CODE_CACHE" => patch.shared_code_cache = Some(parse_bool(value)?),
            b"CROSS86_STRICT_SIMD_ALIGNMENT" => {
                patch.translation.strict_simd_alignment = Some(parse_bool(value)?)
            }
            b"CROSS86_PRECISE_FAULTS" => {
                patch.translation.semantics.precise_faults = Some(parse_bool(value)?)
            }
            b"CROSS86_REPRODUCE_IMUL_PARITY" => {
                patch.translation.semantics.reproduce_imul_parity = Some(parse_bool(value)?)
            }
            b"CROSS86_X87_EXCEPTIONS" => {
                patch.translation.semantics.x87_exceptions = Some(parse_x87_exceptions(value)?)
            }
            b"CROSS86_FUSE_MEMORY_ACROSS_INSTRUCTIONS" => {
                patch.translation.cross_instruction_memory_fusion = Some(parse_bool(value)?)
            }
            b"CROSS86_SCALE_SMALL_TSC" => patch.scale_small_tsc = Some(parse_bool(value)?),
            b"CROSS86_TSO_MODE" => {
                patch.translation.tso_mode = Some(parse_named(
                    value,
                    TsoMode::from_name,
                    "Barriered/AcqRel/Relaxed",
                )?)
            }
            b"CROSS86_USE_HARDWARE_TSO" => {
                patch.translation.use_hardware_tso = Some(parse_bool(value)?)
            }
            b"CROSS86_VECTOR_TSO_MODE" => {
                patch.translation.vector_tso_mode = Some(parse_named(
                    value,
                    VectorTsoMode::from_name,
                    "Relaxed/MatchTso",
                )?)
            }
            b"CROSS86_X87_PRECISION" => {
                patch.translation.x87_precision = Some(parse_named(
                    value,
                    X87Precision::from_name,
                    "Extended/Double",
                )?)
            }
            b"CROSS86_PAUSE_MODE" => {
                patch.translation.pause_mode = Some(parse_named(
                    value,
                    PauseMode::from_name,
                    "Ignore/Yield/Wfi/SevlWfe",
                )?)
            }
            b"CROSS86_DUMP_COMPILES" => patch.diagnostics.dump_compiles = Some(parse_bool(value)?),
            b"CROSS86_COMPILE_STATS" => patch.diagnostics.compile_stats = Some(parse_bool(value)?),
            b"CROSS86_JIT_MAP" => patch.diagnostics.jit_map = Some(parse_bool(value)?),
            b"CROSS86_TRANSLATION_TRACE" if !value.is_empty() => {
                patch.diagnostics.translation_trace = Some(parse_utf8(value)?.to_string())
            }
            _ => {}
        }
    }
    Ok(patch)
}

pub(crate) fn value<'a>(environment: &'a LinuxHostEnvironment, key: &[u8]) -> Option<&'a [u8]> {
    value_in(environment.envp(), key)
}

pub(crate) fn value_in<'a>(entries: &'a [Vec<u8>], key: &[u8]) -> Option<&'a [u8]> {
    entries
        .iter()
        .find_map(|entry| split_entry(entry).filter(|(name, _)| *name == key))
        .map(|(_, value)| value)
}

fn split_entry(entry: &[u8]) -> Option<(&[u8], &[u8])> {
    let separator = entry.iter().position(|byte| *byte == b'=')?;
    Some((&entry[..separator], &entry[separator + 1..]))
}

fn parse_bool(value: &[u8]) -> Result<bool, String> {
    match value {
        b"1" | b"true" | b"TRUE" | b"yes" | b"YES" | b"on" | b"ON" => Ok(true),
        b"0" | b"false" | b"FALSE" | b"no" | b"NO" | b"off" | b"OFF" => Ok(false),
        _ => Err("expected 0/1/true/false".to_string()),
    }
}

fn parse_named<T>(
    value: &[u8],
    parse: impl FnOnce(&str) -> Option<T>,
    expected: &'static str,
) -> Result<T, String> {
    parse(parse_utf8(value)?).ok_or_else(|| alloc::format!("expected {expected}"))
}

fn parse_x87_exceptions(value: &[u8]) -> Result<X87ExceptionMode, String> {
    let value = parse_utf8(value)?;
    if value.eq_ignore_ascii_case("status") {
        return Ok(X87ExceptionMode::StatusOnly);
    }
    X87ExceptionMode::from_name(value).ok_or_else(|| "expected Precise/Status/Ignore".to_string())
}

fn parse_u16(value: &[u8]) -> Result<u16, String> {
    parse_utf8(value)?
        .parse::<u16>()
        .map_err(|_| "expected unsigned 16-bit integer".to_string())
}

fn parse_usize(value: &[u8]) -> Result<usize, String> {
    parse_utf8(value)?
        .parse::<usize>()
        .map_err(|_| "expected unsigned integer".to_string())
}

fn parse_utf8(value: &[u8]) -> Result<&str, String> {
    core::str::from_utf8(value).map_err(|_| "expected UTF-8 value".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_environment_builds_one_typed_patch() {
        let environment = LinuxHostEnvironment::new(
            [b"loader"],
            [
                b"CROSS86_TSO_MODE=relaxed".as_slice(),
                b"CROSS86_BLOCK_LIMIT=12".as_slice(),
                b"CROSS86_MAX_CACHED_UNITS=unlimited".as_slice(),
                b"CROSS86_SHARED_CODE_CACHE=1".as_slice(),
                b"CROSS86_LARGE_EXECUTABLE_ENTRY_BUDGET=0".as_slice(),
            ],
        );
        let patch = match process_overrides(&environment) {
            Ok(patch) => patch,
            Err(error) => panic!("failed to parse legacy environment: {error}"),
        };
        assert_eq!(patch.translation.tso_mode, Some(TsoMode::Relaxed));
        assert_eq!(patch.engine.block_limit, Some(12));
        assert_eq!(patch.engine.max_cached_units, Some(CacheLimit::Unlimited));
        assert_eq!(patch.engine.large_executable_entry_budget, Some(false));
        assert_eq!(patch.shared_code_cache, Some(true));
    }
}
