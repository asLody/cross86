use alloc::string::{String, ToString};
use alloc::vec::Vec;

use translator_config::{EnvironmentOverrides, parse_env_pairs};

use crate::LinuxHostEnvironment;

pub(crate) fn process_overrides(
    environment: &LinuxHostEnvironment,
) -> Result<EnvironmentOverrides, String> {
    let entries = environment
        .envp()
        .iter()
        .filter_map(|entry| split_entry(entry));
    parse_env_pairs(entries).map_err(|error| error.to_string())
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

#[cfg(test)]
mod tests {
    use backend_aarch64::TsoMode;
    use translator_config::CacheLimit;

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
        let overrides = match process_overrides(&environment) {
            Ok(overrides) => overrides,
            Err(error) => panic!("failed to parse legacy environment: {error}"),
        };
        assert_eq!(overrides.patch.translation.tso_mode, Some(TsoMode::Relaxed));
        assert_eq!(overrides.patch.engine.block_limit, Some(12));
        assert_eq!(
            overrides.patch.engine.max_cached_units,
            Some(CacheLimit::Unlimited)
        );
        assert_eq!(
            overrides.patch.engine.large_executable_entry_budget,
            Some(false)
        );
        assert_eq!(overrides.patch.shared_code_cache, Some(true));
    }
}
