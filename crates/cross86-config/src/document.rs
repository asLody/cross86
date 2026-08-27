use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use serde::Deserialize;

use crate::{ProcessConfigPatch, ProgramSelector};

pub const CONFIG_VERSION: u32 = 1;

/// One strict, versioned configuration document.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ConfigDocument {
    /// Schema version. Only [`CONFIG_VERSION`] is accepted.
    pub version: u32,
    /// Overrides applied before any profile in this document.
    #[serde(default)]
    pub defaults: ProcessConfigPatch,
    /// Named and automatically matched process profiles.
    #[serde(default)]
    pub profiles: Vec<ProfileRule>,
}

impl ConfigDocument {
    /// Parse and validate one strict JSON configuration document.
    pub fn from_json(bytes: &[u8]) -> Result<Self, ConfigError> {
        let document = serde_json::from_slice::<Self>(bytes)
            .map_err(|error| ConfigError::InvalidJson(error.to_string()))?;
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

/// A named and/or automatically selected process configuration rule.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ProfileRule {
    /// Optional name used by an explicit profile selection.
    pub name: Option<String>,
    /// Higher-priority matching rules are applied later.
    pub priority: i32,
    /// Process attributes required for automatic selection.
    #[serde(rename = "match")]
    pub selector: ProgramSelector,
    /// Configuration changes contributed by this rule.
    pub options: ProcessConfigPatch,
}

/// Configuration parsing, schema, or resolution failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ConfigError {
    /// The document was not valid JSON or did not match the strict schema.
    InvalidJson(String),
    /// The document uses an unsupported schema version.
    UnsupportedVersion(u32),
    /// A profile was structurally invalid.
    InvalidProfile {
        /// Zero-based profile index.
        index: usize,
        /// Stable validation explanation.
        reason: &'static str,
    },
    /// An explicitly requested profile did not exist in any layer.
    UnknownProfile(String),
    /// Merged options violate a cross-option invariant.
    InvalidResolvedConfig(&'static str),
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
            Self::InvalidResolvedConfig(reason) => {
                write!(formatter, "invalid resolved configuration: {reason}")
            }
        }
    }
}
