use alloc::string::{String, ToString};
use alloc::vec::Vec;

use backend_aarch64::{HostFeatures, TscClock, cpuid::CpuidFeatureOverrides};
use translator_config::{
    ConfigDocument, ConfigResolver, EnvironmentOverrides, FrontendCapabilities, ProcessConfig,
    ProcessConfigPatch, ProgramDescriptor, ResolvedProcessConfig,
};

use crate::config_file::LoadedConfigLayer;
use crate::{LinuxHostEnvironment, config_environment, config_file, host_features_from_env};

#[derive(Clone, Debug)]
pub struct LinuxLaunchConfig {
    pub host_features: Option<HostFeatures>,
    pub cpuid_overrides: CpuidFeatureOverrides,
    pub process_config: ProcessConfig,
    pub(crate) guest_root_prefix: Option<Vec<u8>>,
    config_layers: Vec<LoadedConfigLayer>,
    forced_profile: Option<String>,
    environment_overrides: EnvironmentOverrides,
    gdb_runtime_breaks: bool,
}

impl Default for LinuxLaunchConfig {
    fn default() -> Self {
        Self {
            host_features: None,
            cpuid_overrides: CpuidFeatureOverrides::none(),
            process_config: ProcessConfig::default(),
            guest_root_prefix: None,
            config_layers: Vec::new(),
            forced_profile: None,
            environment_overrides: EnvironmentOverrides::default(),
            gdb_runtime_breaks: false,
        }
    }
}

impl LinuxLaunchConfig {
    pub fn add_config_document(&mut self, source: impl Into<String>, document: ConfigDocument) {
        self.config_layers.push(LoadedConfigLayer {
            source: source.into(),
            document,
        });
    }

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
        if let Some(value) = config_environment::value(environment, b"CROSS86_ROOTFS") {
            let Some(root_prefix) = crate::guest_path::guest_root_prefix_from_path(value) else {
                return Err("CROSS86_ROOTFS must name an absolute Linux rootfs".to_string());
            };
            self.guest_root_prefix = Some(root_prefix);
        }

        self.config_layers = config_file::load(environment)?;
        self.forced_profile = config_environment::value(environment, b"CROSS86_PROFILE")
            .map(|value| {
                core::str::from_utf8(value)
                    .map(String::from)
                    .map_err(|_| "CROSS86_PROFILE must be UTF-8".to_string())
            })
            .transpose()?
            .filter(|profile| !profile.is_empty());
        self.environment_overrides = config_environment::process_overrides(environment)?;
        if let Some(guest_features) = self.environment_overrides.patch.guest_features {
            self.cpuid_overrides = guest_features;
        }
        Ok(self)
    }

    pub(crate) fn resolve_process_config(
        &self,
        program: &ProgramDescriptor,
    ) -> Result<ResolvedProcessConfig, String> {
        let mut base = self.process_config.clone();
        if base.guest_features.is_empty() && !self.cpuid_overrides.is_empty() {
            base.guest_features = self.cpuid_overrides;
        }
        let mut resolver = ConfigResolver::new(base);
        for layer in &self.config_layers {
            resolver
                .push_document(layer.source.clone(), layer.document.clone())
                .map_err(|error| error.to_string())?;
        }

        let mut debugger_override = ProcessConfigPatch::default();
        debugger_override.engine.block_linking = self.gdb_runtime_breaks.then_some(false);
        let mut overrides = Vec::with_capacity(2);
        overrides.push(("environment", &self.environment_overrides.patch));
        if self.gdb_runtime_breaks {
            overrides.push(("debugger", &debugger_override));
        }
        let mut resolved = resolver
            .resolve_for_frontend(
                program,
                self.forced_profile.as_deref(),
                &overrides,
                Some(FrontendCapabilities::LINUX),
                self.environment_overrides.strict,
            )
            .map_err(|error| error.to_string())?;
        resolved.config.translation.tsc = TscClock::for_host_counter(
            TscClock::read_host_counter_hz(),
            resolved.config.scale_small_tsc,
            true,
        );
        Ok(resolved)
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use backend_aarch64::{SemanticPolicy, X87ExceptionMode};
    use translator_config::{ProgramArch, ProgramDescriptor, ProgramFrontend, ProgramPlatform};

    use super::*;

    #[test]
    fn linux_uses_default_performance_semantics() {
        assert_eq!(
            LinuxLaunchConfig::default()
                .process_config
                .translation
                .semantics,
            SemanticPolicy::performance()
        );
    }

    #[test]
    fn environment_selects_coherent_x87_exception_mode() {
        let environment =
            LinuxHostEnvironment::new([b"loader"], [b"CROSS86_X87_EXCEPTIONS=status".as_slice()]);
        let config = LinuxLaunchConfig {
            host_features: Some(HostFeatures::empty()),
            ..LinuxLaunchConfig::default()
        }
        .apply_environment(&environment);
        let config = match config {
            Ok(config) => config,
            Err(error) => panic!("failed to apply environment: {error}"),
        };
        let program = ProgramDescriptor::from_path("/bin/demo", ProgramPlatform::Linux)
            .with_arch(ProgramArch::X86_64)
            .with_frontend(ProgramFrontend::Linux);
        let resolved = match config.resolve_process_config(&program) {
            Ok(resolved) => resolved,
            Err(error) => panic!("failed to resolve process config: {error}"),
        };

        assert_eq!(
            resolved.config.translation.semantics.x87_exceptions,
            X87ExceptionMode::StatusOnly
        );
    }

    #[test]
    fn external_config_selects_program_profile_before_environment_override() {
        let path = alloc::format!("/tmp/cross86-config-test-{}.json", std::process::id());
        let json = br#"{
            "version": 1,
            "profiles": [{
                "match": { "executable": "demo" },
                "options": { "engine": { "block_limit": 9 } }
            }]
        }"#;
        if let Err(error) = std::fs::write(&path, json) {
            panic!("failed to write temporary config: {error}");
        }
        let environment = LinuxHostEnvironment::new(
            [b"loader"],
            vec![
                alloc::format!("CROSS86_CONFIG={path}").into_bytes(),
                b"CROSS86_BLOCK_LIMIT=5".to_vec(),
            ],
        );
        let config = LinuxLaunchConfig {
            host_features: Some(HostFeatures::empty()),
            ..LinuxLaunchConfig::default()
        }
        .apply_environment(&environment);
        let _ = std::fs::remove_file(&path);
        let config = match config {
            Ok(config) => config,
            Err(error) => panic!("failed to load temporary config: {error}"),
        };
        let program = ProgramDescriptor::from_path("/games/demo", ProgramPlatform::Linux)
            .with_arch(ProgramArch::X86_64)
            .with_frontend(ProgramFrontend::Linux);
        let resolved = match config.resolve_process_config(&program) {
            Ok(resolved) => resolved,
            Err(error) => panic!("failed to resolve temporary config: {error}"),
        };
        assert_eq!(resolved.config.engine.block_budget().block_limit, 5);
        assert!(
            resolved
                .applied
                .iter()
                .any(|source| source.rule_index.is_some())
        );
        assert!(
            resolved
                .applied
                .iter()
                .any(|source| source.layer == "environment")
        );
    }

    #[test]
    fn unsupported_windows_diagnostics_warn_on_linux_without_failing() {
        let mut config = LinuxLaunchConfig {
            host_features: Some(HostFeatures::empty()),
            ..LinuxLaunchConfig::default()
        };
        let document = match ConfigDocument::from_json(
            br#"{"version":1,"defaults":{"diagnostics":{"telemetry":true}}}"#,
        ) {
            Ok(document) => document,
            Err(error) => panic!("failed to parse config: {error}"),
        };
        config.add_config_document("shared", document);
        let program = ProgramDescriptor::from_path("/bin/demo", ProgramPlatform::Linux)
            .with_arch(ProgramArch::X86_64)
            .with_frontend(ProgramFrontend::Linux);
        let resolved = match config.resolve_process_config(&program) {
            Ok(resolved) => resolved,
            Err(error) => panic!("expected graceful degradation on Linux: {error}"),
        };
        assert!(!resolved.config.diagnostics.telemetry);
        assert_eq!(resolved.warnings.len(), 1);
    }
}
