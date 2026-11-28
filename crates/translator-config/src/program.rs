use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use serde_json::{Map, Value};

use crate::{ConfigError, ConfigWarning};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ProgramPlatform {
    Linux,
    Windows,
    Wine,
}

impl ProgramPlatform {
    #[must_use]
    pub fn parse_name(name: &str) -> Option<Self> {
        if name.eq_ignore_ascii_case("linux") {
            Some(Self::Linux)
        } else if name.eq_ignore_ascii_case("windows") {
            Some(Self::Windows)
        } else if name.eq_ignore_ascii_case("wine") {
            Some(Self::Wine)
        } else {
            None
        }
    }

    #[must_use]
    pub const fn reflect_name(self) -> &'static str {
        match self {
            Self::Linux => "linux",
            Self::Windows => "windows",
            Self::Wine => "wine",
        }
    }

    const fn path_is_case_insensitive(self) -> bool {
        matches!(self, Self::Windows | Self::Wine)
    }

    const fn supports_backslash_separator(self) -> bool {
        matches!(self, Self::Windows | Self::Wine)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ProgramArch {
    X86,
    X86_64,
}

impl ProgramArch {
    #[must_use]
    pub fn parse_name(name: &str) -> Option<Self> {
        if name.eq_ignore_ascii_case("x86")
            || name.eq_ignore_ascii_case("i386")
            || name.eq_ignore_ascii_case("32")
        {
            Some(Self::X86)
        } else if name.eq_ignore_ascii_case("x86_64")
            || name.eq_ignore_ascii_case("x64")
            || name.eq_ignore_ascii_case("amd64")
            || name.eq_ignore_ascii_case("64")
        {
            Some(Self::X86_64)
        } else {
            None
        }
    }

    #[must_use]
    pub const fn reflect_name(self) -> &'static str {
        match self {
            Self::X86 => "x86",
            Self::X86_64 => "x86_64",
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ProgramFrontend {
    Linux,
    Arm64ec,
    Wow64,
}

impl ProgramFrontend {
    #[must_use]
    pub fn parse_name(name: &str) -> Option<Self> {
        if name.eq_ignore_ascii_case("linux") {
            Some(Self::Linux)
        } else if name.eq_ignore_ascii_case("arm64ec") {
            Some(Self::Arm64ec)
        } else if name.eq_ignore_ascii_case("wow64") {
            Some(Self::Wow64)
        } else {
            None
        }
    }

    #[must_use]
    pub const fn reflect_name(self) -> &'static str {
        match self {
            Self::Linux => "linux",
            Self::Arm64ec => "arm64ec",
            Self::Wow64 => "wow64",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProgramDescriptor {
    pub executable: String,
    pub path: String,
    pub steam_app_id: Option<String>,
    pub platform: ProgramPlatform,
    pub arch: Option<ProgramArch>,
    pub frontend: Option<ProgramFrontend>,
}

impl ProgramDescriptor {
    #[must_use]
    pub fn from_path(path: impl Into<String>, platform: ProgramPlatform) -> Self {
        let path = path.into();
        let executable = if platform.supports_backslash_separator() {
            path.rsplit(['/', '\\']).next()
        } else {
            path.rsplit('/').next()
        }
        .unwrap_or(path.as_str())
        .to_string();
        Self {
            executable,
            path,
            steam_app_id: None,
            platform,
            arch: None,
            frontend: None,
        }
    }

    #[must_use]
    pub fn with_steam_app_id(mut self, steam_app_id: impl Into<String>) -> Self {
        self.steam_app_id = Some(steam_app_id.into());
        self
    }

    #[must_use]
    pub const fn with_arch(mut self, arch: ProgramArch) -> Self {
        self.arch = Some(arch);
        self
    }

    #[must_use]
    pub const fn with_frontend(mut self, frontend: ProgramFrontend) -> Self {
        self.frontend = Some(frontend);
        self
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ProgramSelector {
    pub executable: Option<String>,
    pub path: Option<String>,
    pub steam_app_id: Option<String>,
    pub platform: Option<ProgramPlatform>,
    pub arch: Option<ProgramArch>,
    pub frontend: Option<ProgramFrontend>,
}

impl ProgramSelector {
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.executable.is_none()
            && self.path.is_none()
            && self.steam_app_id.is_none()
            && self.platform.is_none()
            && self.arch.is_none()
            && self.frontend.is_none()
    }

    #[must_use]
    pub fn matches(&self, program: &ProgramDescriptor) -> bool {
        let ignore_case = program.platform.path_is_case_insensitive();
        self.platform
            .is_none_or(|platform| platform == program.platform)
            && self.arch.is_none_or(|arch| program.arch == Some(arch))
            && self
                .frontend
                .is_none_or(|frontend| program.frontend == Some(frontend))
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
        let fields = patterns.iter().flatten().count()
            + usize::from(self.platform.is_some())
            + usize::from(self.arch.is_some())
            + usize::from(self.frontend.is_some());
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

    pub(crate) fn parse_object(
        source: &str,
        path: &str,
        object: &Map<String, Value>,
        warnings: &mut Vec<ConfigWarning>,
    ) -> Result<Self, ConfigError> {
        let mut selector = Self::default();
        for (key, value) in object {
            if value.is_null() {
                continue;
            }
            match key.as_str() {
                "executable" => {
                    selector.executable = Some(expect_string(path, key, value)?.to_string());
                }
                "path" => {
                    selector.path = Some(expect_string(path, key, value)?.to_string());
                }
                "steam_app_id" => {
                    selector.steam_app_id = Some(expect_string(path, key, value)?.to_string());
                }
                "platform" => {
                    let raw = expect_string(path, key, value)?;
                    selector.platform = Some(ProgramPlatform::parse_name(raw).ok_or_else(|| {
                        ConfigError::InvalidJson(format!(
                            "{path}.{key}: unknown value '{raw}', expected linux, windows, or wine"
                        ))
                    })?);
                }
                "arch" => {
                    let raw = expect_string(path, key, value)?;
                    selector.arch = Some(ProgramArch::parse_name(raw).ok_or_else(|| {
                        ConfigError::InvalidJson(format!(
                            "{path}.{key}: unknown value '{raw}', expected x86 or x86_64"
                        ))
                    })?);
                }
                "frontend" => {
                    let raw = expect_string(path, key, value)?;
                    selector.frontend = Some(ProgramFrontend::parse_name(raw).ok_or_else(|| {
                        ConfigError::InvalidJson(format!(
                            "{path}.{key}: unknown value '{raw}', expected linux, arm64ec, or wow64"
                        ))
                    })?);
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
        Ok(selector)
    }
}

fn expect_string<'a>(path: &str, key: &str, value: &'a Value) -> Result<&'a str, ConfigError> {
    value
        .as_str()
        .ok_or_else(|| ConfigError::InvalidJson(format!("{path}.{key}: expected string")))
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
            .with_steam_app_id("123")
            .with_arch(ProgramArch::X86_64)
            .with_frontend(ProgramFrontend::Linux);
        let selector = ProgramSelector {
            executable: Some("demo".to_string()),
            steam_app_id: Some("456".to_string()),
            ..ProgramSelector::default()
        };
        assert!(!selector.matches(&program));

        let arch_match = ProgramSelector {
            executable: Some("demo".to_string()),
            arch: Some(ProgramArch::X86_64),
            frontend: Some(ProgramFrontend::Linux),
            ..ProgramSelector::default()
        };
        assert!(arch_match.matches(&program));

        let arch_mismatch = ProgramSelector {
            arch: Some(ProgramArch::X86),
            ..ProgramSelector::default()
        };
        assert!(!arch_mismatch.matches(&program));
    }

    #[test]
    fn backslash_is_literal_on_linux_and_separator_on_windows_and_wine() {
        let sample = r"/games/a\demo";
        let selector = ProgramSelector {
            executable: Some("demo".to_string()),
            ..ProgramSelector::default()
        };

        let linux = ProgramDescriptor::from_path(sample, ProgramPlatform::Linux);
        assert_eq!(linux.executable, r"a\demo");
        assert!(!selector.matches(&linux));

        let windows = ProgramDescriptor::from_path(sample, ProgramPlatform::Windows);
        assert_eq!(windows.executable, "demo");
        assert!(selector.matches(&windows));

        let wine = ProgramDescriptor::from_path(sample, ProgramPlatform::Wine);
        assert_eq!(wine.executable, "demo");
        assert!(selector.matches(&wine));
    }
}
