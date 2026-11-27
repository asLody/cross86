use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::{
    ConfigDocument, ConfigError, ConfigWarning, FrontendCapabilities, ProcessConfig,
    ProcessConfigPatch, ProgramDescriptor,
};

struct ConfigLayer {
    name: String,
    document: ConfigDocument,
}

pub struct ConfigResolver {
    base: ProcessConfig,
    layers: Vec<ConfigLayer>,
}

impl ConfigResolver {
    #[must_use]
    pub const fn new(base: ProcessConfig) -> Self {
        Self {
            base,
            layers: Vec::new(),
        }
    }

    pub fn push_json(&mut self, name: impl Into<String>, bytes: &[u8]) -> Result<(), ConfigError> {
        let name = name.into();
        let document = ConfigDocument::from_json_with_source(&name, bytes)?;
        self.push_document(name, document)
    }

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

    pub fn resolve(
        &self,
        program: &ProgramDescriptor,
        forced_profile: Option<&str>,
        overrides: &[(&str, &ProcessConfigPatch)],
    ) -> Result<ResolvedProcessConfig, ConfigError> {
        self.resolve_for_frontend(program, forced_profile, overrides, None, None)
    }

    pub fn resolve_for_frontend(
        &self,
        program: &ProgramDescriptor,
        forced_profile: Option<&str>,
        overrides: &[(&str, &ProcessConfigPatch)],
        capabilities: Option<FrontendCapabilities>,
        strict_override: Option<bool>,
    ) -> Result<ResolvedProcessConfig, ConfigError> {
        let mut config = self.base.clone();
        let mut applied = Vec::new();
        let mut warnings = Vec::new();

        for layer in &self.layers {
            for warning in &layer.document.warnings {
                warnings.push(attach_source(warning, &layer.name));
            }
            if !layer.document.defaults.is_empty() {
                layer.document.defaults.apply(&mut config);
                applied.push(AppliedConfig {
                    layer: layer.name.clone(),
                    profile: None,
                    rule_index: None,
                });
            }
        }

        let mut matching = Vec::new();
        for (layer_index, layer) in self.layers.iter().enumerate() {
            for (rule_index, profile) in layer.document.profiles.iter().enumerate() {
                if !profile.selector.is_empty() && profile.selector.matches(program) {
                    matching.push((layer_index, rule_index, profile));
                }
            }
        }
        matching.sort_by_key(|(layer_index, rule_index, profile)| {
            (
                profile.priority,
                *layer_index,
                profile.selector.specificity(),
                *rule_index,
            )
        });
        for (layer_index, rule_index, profile) in matching {
            profile.options.apply(&mut config);
            applied.push(AppliedConfig {
                layer: self.layers[layer_index].name.clone(),
                profile: profile.name.clone(),
                rule_index: Some(rule_index),
            });
        }

        if let Some(profile_name) = forced_profile {
            let mut found = false;
            for layer in &self.layers {
                for (rule_index, profile) in layer.document.profiles.iter().enumerate() {
                    if profile.name.as_deref() != Some(profile_name) {
                        continue;
                    }
                    found = true;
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
            if !patch.is_empty() {
                patch.apply(&mut config);
                applied.push(AppliedConfig {
                    layer: (*source).to_string(),
                    profile: None,
                    rule_index: None,
                });
            }
        }

        if let Some(capabilities) = capabilities {
            capabilities.reconcile(&mut config, &mut warnings);
        }

        let strict = strict_override
            .unwrap_or_else(|| self.layers.iter().any(|layer| layer.document.strict));
        if strict && let Some(warning) = warnings.first() {
            return Err(ConfigError::StrictWarning(warning.clone()));
        }

        config
            .validate()
            .map_err(ConfigError::InvalidResolvedConfig)?;
        Ok(ResolvedProcessConfig {
            config,
            applied,
            warnings,
        })
    }
}

fn attach_source(warning: &ConfigWarning, layer_name: &str) -> ConfigWarning {
    match warning {
        ConfigWarning::UnknownField {
            source,
            path,
            field,
        } if source.is_empty() => ConfigWarning::UnknownField {
            source: layer_name.to_string(),
            path: path.clone(),
            field: field.clone(),
        },
        other => other.clone(),
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AppliedConfig {
    pub layer: String,
    pub profile: Option<String>,
    pub rule_index: Option<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedProcessConfig {
    pub config: ProcessConfig,
    pub applied: Vec<AppliedConfig>,
    pub warnings: Vec<ConfigWarning>,
}

impl ResolvedProcessConfig {
    #[must_use]
    pub fn format_summary(&self, frontend: &str, program_path: &str) -> String {
        self.config.format_summary(frontend, program_path)
    }
}

#[cfg(test)]
mod tests {
    use backend_aarch64::{TsoMode, VectorTsoMode, X87ExceptionMode, X87Precision};

    use super::*;
    use crate::{ProgramArch, ProgramFrontend, ProgramPlatform};

    fn document(json: &[u8]) -> ConfigDocument {
        match ConfigDocument::from_json(json) {
            Ok(document) => document,
            Err(error) => panic!("failed to parse test configuration: {error}"),
        }
    }

    #[test]
    fn layers_and_matching_profiles_merge_from_broad_to_specific() {
        let mut resolver = ConfigResolver::new(ProcessConfig::default());
        assert!(
            resolver
                .push_document(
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
                )
                .is_ok()
        );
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
    fn higher_layer_defaults_do_not_clobber_lower_layer_program_profiles() {
        let mut resolver = ConfigResolver::new(ProcessConfig::default());
        assert!(
            resolver
                .push_json(
                    "system",
                    br#"{
                        "version": 1,
                        "profiles": [{
                            "name": "game-compat",
                            "match": { "executable": "game.exe" },
                            "options": { "translation": { "tso_mode": "Barriered" } }
                        }]
                    }"#,
                )
                .is_ok()
        );
        assert!(
            resolver
                .push_json(
                    "user",
                    br#"{
                        "version": 1,
                        "defaults": { "translation": { "tso_mode": "Relaxed" } }
                    }"#,
                )
                .is_ok()
        );
        let program = ProgramDescriptor::from_path(r"C:\game.exe", ProgramPlatform::Wine);
        let resolved = match resolver.resolve(&program, None, &[]) {
            Ok(resolved) => resolved,
            Err(error) => panic!("failed to resolve layered defaults: {error}"),
        };
        assert_eq!(resolved.config.translation.tso_mode, TsoMode::Barriered);
    }

    #[test]
    fn forced_profile_overrides_higher_priority_auto_matched_profiles() {
        let mut resolver = ConfigResolver::new(ProcessConfig::default());
        assert!(
            resolver
                .push_json(
                    "user",
                    br#"{
                        "version": 1,
                        "profiles": [
                            {
                                "name": "target",
                                "priority": 0,
                                "match": { "executable": "demo.exe" },
                                "options": { "engine": { "block_limit": 3 } }
                            },
                            {
                                "priority": 50,
                                "match": { "executable": "demo.exe" },
                                "options": { "engine": { "block_limit": 99 } }
                            }
                        ]
                    }"#,
                )
                .is_ok()
        );
        let program = ProgramDescriptor::from_path("demo.exe", ProgramPlatform::Wine);
        let resolved = match resolver.resolve(&program, Some("target"), &[]) {
            Ok(resolved) => resolved,
            Err(error) => panic!("failed to resolve forced profile: {error}"),
        };
        assert_eq!(resolved.config.engine.block_budget().block_limit, 3);
    }

    #[test]
    fn unknown_fields_warn_by_default_and_fail_in_strict_mode() {
        let mut resolver = ConfigResolver::new(ProcessConfig::default());
        assert!(
            resolver
                .push_json(
                    "user",
                    br#"{"version":1,"bogus":true,"defaults":{"future_flag":1}}"#
                )
                .is_ok()
        );
        let program = ProgramDescriptor::from_path("/bin/demo", ProgramPlatform::Linux);
        let relaxed = match resolver.resolve_for_frontend(&program, None, &[], None, None) {
            Ok(resolved) => resolved,
            Err(error) => panic!("unexpected failure in non-strict mode: {error}"),
        };
        assert_eq!(relaxed.warnings.len(), 2);

        let strict = resolver.resolve_for_frontend(&program, None, &[], None, Some(true));
        assert!(matches!(strict, Err(ConfigError::StrictWarning(_))));
    }

    #[test]
    fn unsupported_frontend_capabilities_degrade_with_warnings_unless_strict() {
        let mut resolver = ConfigResolver::new(ProcessConfig::default());
        assert!(
            resolver
                .push_json(
                    "shared",
                    br#"{
                        "version": 1,
                        "defaults": {
                            "shared_code_cache": true,
                            "diagnostics": { "telemetry": true }
                        }
                    }"#,
                )
                .is_ok()
        );
        let program = ProgramDescriptor::from_path("C:\\helper.exe", ProgramPlatform::Wine)
            .with_arch(ProgramArch::X86)
            .with_frontend(ProgramFrontend::Wow64);
        let resolved = match resolver.resolve_for_frontend(
            &program,
            None,
            &[],
            Some(FrontendCapabilities::WOW64),
            None,
        ) {
            Ok(resolved) => resolved,
            Err(error) => panic!("expected graceful degradation: {error}"),
        };
        assert!(!resolved.config.shared_code_cache);
        assert!(!resolved.config.diagnostics.telemetry);
        assert_eq!(resolved.warnings.len(), 2);

        let strict = resolver.resolve_for_frontend(
            &program,
            None,
            &[],
            Some(FrontendCapabilities::WOW64),
            Some(true),
        );
        assert!(matches!(strict, Err(ConfigError::StrictWarning(_))));
    }

    #[test]
    fn preset_applies_before_explicit_fields_and_trace_can_be_cleared() {
        let mut resolver = ConfigResolver::new(ProcessConfig::default());
        assert!(
            resolver
                .push_json(
                    "system",
                    br#"{
                        "version": 1,
                        "defaults": {
                            "diagnostics": { "translation_trace": "/tmp/a.trace" }
                        }
                    }"#,
                )
                .is_ok()
        );
        assert!(
            resolver
                .push_json(
                    "user",
                    br#"{
                        "version": 1,
                        "defaults": {
                            "preset": "compat",
                            "translation": {
                                "x87_precision": "Double",
                                "experimental": { "cross_instruction_memory_fusion": false }
                            },
                            "diagnostics": { "translation_trace": false }
                        }
                    }"#,
                )
                .is_ok()
        );
        let program = ProgramDescriptor::from_path("/bin/demo", ProgramPlatform::Linux);
        let resolved = match resolver.resolve(&program, None, &[]) {
            Ok(resolved) => resolved,
            Err(error) => panic!("failed to resolve preset test: {error}"),
        };
        assert_eq!(
            resolved.config.translation.x87_precision,
            X87Precision::Double
        );
        assert!(resolved.config.translation.semantics.reproduce_imul_parity);
        assert_eq!(
            resolved.config.translation.semantics.x87_exceptions,
            X87ExceptionMode::StatusOnly
        );
        assert_eq!(resolved.config.diagnostics.translation_trace, None);
    }

    #[test]
    fn invalid_option_combinations_are_rejected() {
        let mut resolver = ConfigResolver::new(ProcessConfig::default());
        assert!(
            resolver
                .push_json(
                    "invalid",
                    br#"{
                        "version": 1,
                        "defaults": {
                            "translation": {
                                "semantics": { "precise_faults": true },
                                "experimental": { "cross_instruction_memory_fusion": true }
                            }
                        }
                    }"#,
                )
                .is_ok()
        );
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
        assert!(
            resolver
                .push_json(
                    "user",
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
                )
                .is_ok()
        );
        let program = ProgramDescriptor::from_path("demo.exe", ProgramPlatform::Wine);
        let resolved = match resolver.resolve(&program, None, &[]) {
            Ok(resolved) => resolved,
            Err(error) => panic!("failed to resolve specificity test: {error}"),
        };
        assert_eq!(resolved.config.engine.block_budget().block_limit, 7);
        assert_eq!(resolved.config.engine.max_cached_units(), None);
    }
}
