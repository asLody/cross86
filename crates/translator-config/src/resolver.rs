use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::{ConfigDocument, ConfigError, ProcessConfig, ProcessConfigPatch, ProgramDescriptor};

struct ConfigLayer {
    name: String,
    document: ConfigDocument,
}

/// Ordered collection of system, user, and launcher configuration documents.
pub struct ConfigResolver {
    base: ProcessConfig,
    layers: Vec<ConfigLayer>,
}

impl ConfigResolver {
    /// Start a resolver from frontend-selected platform defaults.
    #[must_use]
    pub const fn new(base: ProcessConfig) -> Self {
        Self {
            base,
            layers: Vec::new(),
        }
    }

    /// Parse and append a higher-precedence JSON layer.
    pub fn push_json(&mut self, name: impl Into<String>, bytes: &[u8]) -> Result<(), ConfigError> {
        self.push_document(name, ConfigDocument::from_json(bytes)?)
    }

    /// Append an already parsed higher-precedence layer.
    pub fn push_document(
        &mut self,
        name: impl Into<String>,
        document: ConfigDocument,
    ) -> Result<(), ConfigError> {
        document.validate()?;
        self.layers.push(ConfigLayer {
            name: name.into(),
            document,
        });
        Ok(())
    }

    /// Resolve all automatic profiles, an optional named profile, and final overrides.
    pub fn resolve(
        &self,
        program: &ProgramDescriptor,
        forced_profile: Option<&str>,
        overrides: &[(&str, &ProcessConfigPatch)],
    ) -> Result<ResolvedProcessConfig, ConfigError> {
        let mut config = self.base.clone();
        let mut applied = Vec::new();
        for layer in &self.layers {
            layer.document.defaults.apply(&mut config);
            applied.push(AppliedConfig {
                layer: layer.name.clone(),
                profile: None,
                rule_index: None,
            });

            let mut matching = layer
                .document
                .profiles
                .iter()
                .enumerate()
                .filter(|(_, profile)| {
                    !profile.selector.is_empty() && profile.selector.matches(program)
                })
                .collect::<Vec<_>>();
            matching.sort_by_key(|(index, profile)| {
                (profile.priority, profile.selector.specificity(), *index)
            });
            for (rule_index, profile) in matching {
                profile.options.apply(&mut config);
                applied.push(AppliedConfig {
                    layer: layer.name.clone(),
                    profile: profile.name.clone(),
                    rule_index: Some(rule_index),
                });
            }
        }

        if let Some(profile_name) = forced_profile {
            let mut found = false;
            for layer in &self.layers {
                for (rule_index, profile) in layer.document.profiles.iter().enumerate() {
                    if profile.name.as_deref() != Some(profile_name) {
                        continue;
                    }
                    found = true;
                    if !profile.selector.is_empty() && profile.selector.matches(program) {
                        continue;
                    }
                    profile.options.apply(&mut config);
                    applied.push(AppliedConfig {
                        layer: layer.name.clone(),
                        profile: profile.name.clone(),
                        rule_index: Some(rule_index),
                    });
                }
            }
            if !found {
                return Err(ConfigError::UnknownProfile(profile_name.to_string()));
            }
        }

        for (source, patch) in overrides {
            patch.apply(&mut config);
            applied.push(AppliedConfig {
                layer: (*source).to_string(),
                profile: None,
                rule_index: None,
            });
        }

        config
            .validate()
            .map_err(ConfigError::InvalidResolvedConfig)?;
        Ok(ResolvedProcessConfig { config, applied })
    }
}

/// One layer or profile that contributed to the resolved configuration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AppliedConfig {
    /// Human-readable source layer.
    pub layer: String,
    /// Profile name, when the contribution came from a named rule.
    pub profile: Option<String>,
    /// Rule index inside the source document.
    pub rule_index: Option<usize>,
}

/// Immutable process configuration and its ordered provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedProcessConfig {
    /// Fully merged and validated process configuration.
    pub config: ProcessConfig,
    /// Contributions in the order in which they were applied.
    pub applied: Vec<AppliedConfig>,
}

#[cfg(test)]
mod tests {
    use backend_aarch64::{TsoMode, VectorTsoMode};

    use super::*;
    use crate::ProgramPlatform;

    fn document(json: &[u8]) -> ConfigDocument {
        match ConfigDocument::from_json(json) {
            Ok(document) => document,
            Err(error) => panic!("failed to parse test configuration: {error}"),
        }
    }

    #[test]
    fn layers_and_matching_profiles_merge_from_broad_to_specific() {
        let mut resolver = ConfigResolver::new(ProcessConfig::default());
        let pushed = resolver.push_document(
            "user",
            document(
                br#"{
                    "version": 1,
                    "defaults": {
                        "translation": { "tso_mode": "Barriered" },
                        "shared_code_cache": true
                    },
                    "profiles": [
                        {
                            "priority": 0,
                            "match": { "executable": "*.exe" },
                            "options": {
                                "translation": { "vector_tso_mode": "Relaxed" },
                                "engine": { "block_limit": 8 }
                            }
                        },
                        {
                            "name": "black-myth",
                            "priority": 0,
                            "match": { "executable": "b1-Win64-Shipping.exe" },
                            "options": {
                                "translation": { "tso_mode": "AcqRel" },
                                "engine": { "block_instruction_limit": 256 }
                            }
                        }
                    ]
                }"#,
            ),
        );
        assert!(pushed.is_ok());
        let program = ProgramDescriptor::from_path(
            r"V:\\BlackMythWukong\\b1-Win64-Shipping.exe",
            ProgramPlatform::Wine,
        );
        let resolved = match resolver.resolve(&program, None, &[]) {
            Ok(resolved) => resolved,
            Err(error) => panic!("failed to resolve test configuration: {error}"),
        };
        assert_eq!(resolved.config.translation.tso_mode, TsoMode::AcqRel);
        assert_eq!(
            resolved.config.translation.vector_tso_mode,
            VectorTsoMode::Relaxed
        );
        assert_eq!(resolved.config.engine.block_budget().block_limit, 8);
        assert_eq!(resolved.config.engine.block_budget().instruction_limit, 256);
        assert!(resolved.config.shared_code_cache);
    }

    #[test]
    fn named_profile_can_be_forced_without_matching_the_program() {
        let mut resolver = ConfigResolver::new(ProcessConfig::default());
        let pushed = resolver.push_document(
            "user",
            document(
                br#"{
                    "version": 1,
                    "profiles": [{
                        "name": "diagnostic",
                        "options": { "translation": { "strict_simd_alignment": true } }
                    }]
                }"#,
            ),
        );
        assert!(pushed.is_ok());
        let program = ProgramDescriptor::from_path("/bin/demo", ProgramPlatform::Linux);
        let resolved = match resolver.resolve(&program, Some("diagnostic"), &[]) {
            Ok(resolved) => resolved,
            Err(error) => panic!("failed to resolve named profile: {error}"),
        };
        assert!(resolved.config.translation.strict_simd_alignment);
    }

    #[test]
    fn unknown_fields_and_invalid_option_combinations_are_rejected() {
        assert!(matches!(
            ConfigDocument::from_json(br#"{"version":1,"bogus":true}"#),
            Err(ConfigError::InvalidJson(_))
        ));

        let base = ProcessConfig::default();
        let mut resolver = ConfigResolver::new(base);
        let pushed = resolver.push_document(
            "invalid",
            document(
                br#"{
                    "version": 1,
                    "defaults": {
                        "translation": {
                            "semantics": { "precise_faults": true },
                            "cross_instruction_memory_fusion": true
                        }
                    }
                }"#,
            ),
        );
        assert!(pushed.is_ok());
        let program = ProgramDescriptor::from_path("/bin/demo", ProgramPlatform::Linux);
        assert!(matches!(
            resolver.resolve(&program, None, &[]),
            Err(ConfigError::InvalidResolvedConfig(_))
        ));
    }

    #[test]
    fn specificity_beats_declaration_order_and_limits_can_be_cleared() {
        let mut base = ProcessConfig::default();
        base.engine = base.engine.with_max_cached_units(Some(32));
        let mut resolver = ConfigResolver::new(base);
        let pushed = resolver.push_document(
            "user",
            document(
                br#"{
                    "version": 1,
                    "defaults": { "engine": { "max_cached_units": "unlimited" } },
                    "profiles": [
                        {
                            "match": { "executable": "demo.exe" },
                            "options": { "engine": { "block_limit": 7 } }
                        },
                        {
                            "match": { "executable": "*.exe" },
                            "options": { "engine": { "block_limit": 3 } }
                        }
                    ]
                }"#,
            ),
        );
        assert!(pushed.is_ok());
        let program = ProgramDescriptor::from_path("demo.exe", ProgramPlatform::Wine);
        let resolved = match resolver.resolve(&program, None, &[]) {
            Ok(resolved) => resolved,
            Err(error) => panic!("failed to resolve specificity test: {error}"),
        };
        assert_eq!(resolved.config.engine.block_budget().block_limit, 7);
        assert_eq!(resolved.config.engine.max_cached_units(), None);
    }
}
