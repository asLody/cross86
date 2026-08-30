use alloc::string::{String, ToString};

use serde::Deserialize;

/// Host environment in which the guest process is being translated.
#[derive(Copy, Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ProgramPlatform {
    /// Native Linux frontend.
    Linux,
    /// Native Windows ARM64EC frontend.
    Windows,
    /// ARM64EC frontend hosted by Wine.
    Wine,
}

impl ProgramPlatform {
    const fn path_is_case_insensitive(self) -> bool {
        matches!(self, Self::Windows | Self::Wine)
    }
}

/// Stable program used to select process configuration profiles.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProgramDescriptor {
    /// Basename of the actual guest executable.
    pub executable: String,
    /// Full guest-visible executable path.
    pub path: String,
    /// Steam application identifier, when supplied by the launcher.
    pub steam_app_id: Option<String>,
    /// Environment hosting the translated process.
    pub platform: ProgramPlatform,
}

impl ProgramDescriptor {
    /// Construct an program and derive its executable basename from a path.
    #[must_use]
    pub fn from_path(path: impl Into<String>, platform: ProgramPlatform) -> Self {
        let path = path.into();
        let executable = path
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(path.as_str())
            .to_string();
        Self {
            executable,
            path,
            steam_app_id: None,
            platform,
        }
    }

    /// Attach an optional Steam application identifier.
    #[must_use]
    pub fn with_steam_app_id(mut self, steam_app_id: impl Into<String>) -> Self {
        self.steam_app_id = Some(steam_app_id.into());
        self
    }
}

/// All populated selector fields must match a process program.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ProgramSelector {
    /// ASCII wildcard pattern matched against the executable basename.
    pub executable: Option<String>,
    /// ASCII wildcard pattern matched against the complete executable path.
    pub path: Option<String>,
    /// Exact Steam application identifier.
    pub steam_app_id: Option<String>,
    /// Required host environment.
    pub platform: Option<ProgramPlatform>,
}

impl ProgramSelector {
    /// Return whether this selector imposes no constraints.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.executable.is_none()
            && self.path.is_none()
            && self.steam_app_id.is_none()
            && self.platform.is_none()
    }

    /// Return whether all populated fields match an program.
    #[must_use]
    pub fn matches(&self, program: &ProgramDescriptor) -> bool {
        let ignore_case = program.platform.path_is_case_insensitive();
        self.platform
            .is_none_or(|platform| platform == program.platform)
            && self
                .executable
                .as_ref()
                .is_none_or(|pattern| wildcard_matches(pattern, &program.executable, ignore_case))
            && self
                .path
                .as_ref()
                .is_none_or(|pattern| wildcard_matches(pattern, &program.path, ignore_case))
            && self.steam_app_id.as_ref().is_none_or(|expected| {
                program
                    .steam_app_id
                    .as_ref()
                    .is_some_and(|actual| actual == expected)
            })
    }

    pub(crate) fn specificity(&self) -> (u8, usize) {
        let patterns = [
            self.executable.as_deref(),
            self.path.as_deref(),
            self.steam_app_id.as_deref(),
        ];
        let fields = patterns.iter().flatten().count() + usize::from(self.platform.is_some());
        let literal_bytes = patterns
            .iter()
            .flatten()
            .map(|pattern| {
                pattern
                    .bytes()
                    .filter(|byte| !matches!(byte, b'*' | b'?'))
                    .count()
            })
            .sum();
        (fields as u8, literal_bytes)
    }
}

fn wildcard_matches(pattern: &str, value: &str, ignore_ascii_case: bool) -> bool {
    let pattern = pattern.as_bytes();
    let value = value.as_bytes();
    let mut pattern_index = 0;
    let mut value_index = 0;
    let mut star = None;
    let mut star_value_index = 0;

    while value_index < value.len() {
        if pattern_index < pattern.len()
            && (pattern[pattern_index] == b'?'
                || bytes_equal(
                    pattern[pattern_index],
                    value[value_index],
                    ignore_ascii_case,
                ))
        {
            pattern_index += 1;
            value_index += 1;
        } else if pattern.get(pattern_index) == Some(&b'*') {
            star = Some(pattern_index);
            pattern_index += 1;
            star_value_index = value_index;
        } else if let Some(star_index) = star {
            star_value_index += 1;
            value_index = star_value_index;
            pattern_index = star_index + 1;
        } else {
            return false;
        }
    }

    while pattern.get(pattern_index) == Some(&b'*') {
        pattern_index += 1;
    }
    pattern_index == pattern.len()
}

fn bytes_equal(left: u8, right: u8, ignore_ascii_case: bool) -> bool {
    left == right || (ignore_ascii_case && left.eq_ignore_ascii_case(&right))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_matching_is_ascii_case_insensitive() {
        let program = ProgramDescriptor::from_path(
            r"C:\\Games\\B1-Win64-Shipping.exe",
            ProgramPlatform::Wine,
        );
        let selector = ProgramSelector {
            executable: Some("b1-*.EXE".to_string()),
            ..ProgramSelector::default()
        };
        assert!(selector.matches(&program));
    }

    #[test]
    fn every_populated_field_must_match() {
        let program = ProgramDescriptor::from_path("/games/demo", ProgramPlatform::Linux)
            .with_steam_app_id("123");
        let selector = ProgramSelector {
            executable: Some("demo".to_string()),
            steam_app_id: Some("456".to_string()),
            ..ProgramSelector::default()
        };
        assert!(!selector.matches(&program));
    }
}
