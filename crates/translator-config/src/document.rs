use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use serde::{Deserialize, Deserializer, de};
use serde_json::{Map, Value};

use crate::{ProcessConfigPatch, ProgramSelector};

pub const CONFIG_VERSION: u32 = 1;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ConfigWarning {
    UnknownField {
        source: String,
        path: String,
        field: String,
    },
    UnsupportedCapability {
        frontend: &'static str,
        option: &'static str,
    },
}

impl fmt::Display for ConfigWarning {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownField {
                source,
                path,
                field,
            } => {
                if source.is_empty() {
                    write!(formatter, "unknown field '{field}' in {path}")
                } else {
                    write!(formatter, "{source}: unknown field '{field}' in {path}")
                }
            }
            Self::UnsupportedCapability { frontend, option } => {
                write!(
                    formatter,
                    "{option} is not supported by the {frontend} frontend and was ignored"
                )
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConfigDocument {
    pub version: u32,
    pub strict: bool,
    pub defaults: ProcessConfigPatch,
    pub profiles: Vec<ProfileRule>,
    pub warnings: Vec<ConfigWarning>,
}

impl ConfigDocument {
    pub fn from_json(bytes: &[u8]) -> Result<Self, ConfigError> {
        Self::from_json_with_source("", bytes)
    }

    pub fn from_json_with_source(source: &str, bytes: &[u8]) -> Result<Self, ConfigError> {
        let value = serde_json::from_slice::<Value>(bytes)
            .map_err(|error| ConfigError::InvalidJson(error.to_string()))?;
        Self::from_value(source, &value)
    }

    pub(crate) fn from_value(source: &str, value: &Value) -> Result<Self, ConfigError> {
        let Some(object) = value.as_object() else {
            return Err(ConfigError::InvalidJson(
                "configuration root must be a JSON object".to_string(),
            ));
        };
        let mut version = None;
        let mut strict = false;
        let mut defaults = ProcessConfigPatch::default();
        let mut profiles = Vec::new();
        let mut warnings = Vec::new();

        for (key, item) in object {
            match key.as_str() {
                "version" => {
                    let parsed = item
                        .as_u64()
                        .and_then(|v| u32::try_from(v).ok())
                        .ok_or_else(|| {
                            ConfigError::InvalidJson("version: expected unsigned integer".into())
                        })?;
                    version = Some(parsed);
                }
                "strict" => {
                    if !item.is_null() {
                        strict = item.as_bool().ok_or_else(|| {
                            ConfigError::InvalidJson("strict: expected boolean".into())
                        })?;
                    }
                }
                "defaults" => {
                    if !item.is_null() {
                        let map = item.as_object().ok_or_else(|| {
                            ConfigError::InvalidJson("defaults: expected object".into())
                        })?;
                        defaults = ProcessConfigPatch::parse_object(
                            source,
                            "defaults",
                            map,
                            &mut warnings,
                        )?;
                    }
                }
                "profiles" => {
                    if !item.is_null() {
                        let list = item.as_array().ok_or_else(|| {
                            ConfigError::InvalidJson("profiles: expected array".into())
                        })?;
                        profiles.reserve(list.len());
                        for (index, entry) in list.iter().enumerate() {
                            let path = format!("profiles[{index}]");
                            let map = entry.as_object().ok_or_else(|| {
                                ConfigError::InvalidJson(format!("{path}: expected object"))
                            })?;
                            profiles.push(ProfileRule::parse_object(
                                source,
                                &path,
                                map,
                                &mut warnings,
                            )?);
                        }
                    }
                }
                _ => {
                    warnings.push(ConfigWarning::UnknownField {
                        source: source.to_string(),
                        path: "root".to_string(),
                        field: key.clone(),
                    });
                }
            }
        }

        let Some(version) = version else {
            return Err(ConfigError::InvalidJson(
                "missing required field 'version'".to_string(),
            ));
        };
        let document = Self {
            version,
            strict,
            defaults,
            profiles,
            warnings,
        };
        document.validate()?;
        Ok(document)
    }

    pub(crate) fn validate(&self) -> Result<(), ConfigError> {
        if self.version != CONFIG_VERSION {
            return Err(ConfigError::UnsupportedVersion(self.version));
        }
        for (index, profile) in self.profiles.iter().enumerate() {
            if profile
                .name
                .as_ref()
                .is_some_and(|name| name.trim().is_empty())
            {
                return Err(ConfigError::InvalidProfile {
                    index,
                    reason: "profile name must not be empty",
                });
            }
            if profile.name.is_none() && profile.selector.is_empty() {
                return Err(ConfigError::InvalidProfile {
                    index,
                    reason: "profile requires a name, a match selector, or both",
                });
            }
            if let Some(name) = &profile.name
                && self.profiles[..index]
                    .iter()
                    .any(|previous| previous.name.as_ref() == Some(name))
            {
                return Err(ConfigError::InvalidProfile {
                    index,
                    reason: "profile names must be unique within a document",
                });
            }
        }
        Ok(())
    }
}

impl<'de> Deserialize<'de> for ConfigDocument {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        Self::from_value("", &value).map_err(de::Error::custom)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProfileRule {
    pub name: Option<String>,
    pub priority: i32,
    pub selector: ProgramSelector,
    pub options: ProcessConfigPatch,
}

impl ProfileRule {
    fn parse_object(
        source: &str,
        path: &str,
        object: &Map<String, Value>,
        warnings: &mut Vec<ConfigWarning>,
    ) -> Result<Self, ConfigError> {
        let mut rule = Self::default();
        for (key, value) in object {
            if value.is_null() {
                continue;
            }
            match key.as_str() {
                "name" => {
                    let name = value.as_str().ok_or_else(|| {
                        ConfigError::InvalidJson(format!("{path}.name: expected string"))
                    })?;
                    rule.name = Some(name.to_string());
                }
                "priority" => {
                    let priority = value
                        .as_i64()
                        .and_then(|v| i32::try_from(v).ok())
                        .ok_or_else(|| {
                            ConfigError::InvalidJson(format!(
                                "{path}.priority: expected 32-bit signed integer"
                            ))
                        })?;
                    rule.priority = priority;
                }
                "match" => {
                    let map = value.as_object().ok_or_else(|| {
                        ConfigError::InvalidJson(format!("{path}.match: expected object"))
                    })?;
                    let sub_path = format!("{path}.match");
                    rule.selector =
                        ProgramSelector::parse_object(source, &sub_path, map, warnings)?;
                }
                "options" => {
                    let map = value.as_object().ok_or_else(|| {
                        ConfigError::InvalidJson(format!("{path}.options: expected object"))
                    })?;
                    let sub_path = format!("{path}.options");
                    rule.options =
                        ProcessConfigPatch::parse_object(source, &sub_path, map, warnings)?;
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
        Ok(rule)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ConfigError {
    InvalidJson(String),
    UnsupportedVersion(u32),
    InvalidProfile { index: usize, reason: &'static str },
    UnknownProfile(String),
    InvalidEnvironment { variable: String, reason: String },
    InvalidResolvedConfig(&'static str),
    StrictWarning(ConfigWarning),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson(error) => write!(formatter, "invalid configuration JSON: {error}"),
            Self::UnsupportedVersion(version) => {
                write!(formatter, "unsupported configuration version {version}")
            }
            Self::InvalidProfile { index, reason } => {
                write!(formatter, "invalid profile {index}: {reason}")
            }
            Self::UnknownProfile(profile) => write!(formatter, "unknown profile '{profile}'"),
            Self::InvalidEnvironment { variable, reason } => {
                write!(formatter, "invalid {variable}: {reason}")
            }
            Self::InvalidResolvedConfig(reason) => {
                write!(formatter, "invalid resolved configuration: {reason}")
            }
            Self::StrictWarning(warning) => {
                write!(formatter, "strict configuration error: {warning}")
            }
        }
    }
}
