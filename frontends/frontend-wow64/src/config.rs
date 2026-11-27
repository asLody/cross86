use alloc::string::String;

use backend_aarch64::{SoftwareInterruptAbi, StringFaultSemantics, TranslationOptions};
use translator_config::{
    FrontendCapabilities, ProcessConfig, ProgramArch, ProgramFrontend, ResolvedProcessConfig,
};
use windows_aarch64::config::{self as config_file, WindowsResolveRequest};

use crate::ntdll;

pub(crate) fn resolve() -> Result<ResolvedProcessConfig, String> {
    let path = config_file::main_module_path()
        .ok_or_else(|| String::from("failed to identify the process main module"))?;
    let mut resolved = config_file::resolve_process_config(WindowsResolveRequest {
        base: platform_defaults(),
        main_module_path: &path,
        is_wine: ntdll::unix_call_dispatcher().is_some(),
        arch: ProgramArch::X86,
        frontend: ProgramFrontend::Wow64,
        capabilities: FrontendCapabilities::WOW64,
        expose_unscaled_tsc_cpuid: false,
        enable_hardware_tso: ntdll::enable_hardware_tso,
    })?;
    resolved.config.engine = resolved
        .config
        .engine
        .with_smc_platform(ntdll::smc_platform());
    config_file::log_resolved_config("WOW64", &path, &resolved, ntdll::debug_print);
    Ok(resolved)
}

fn platform_defaults() -> ProcessConfig {
    ProcessConfig {
        translation: TranslationOptions {
            vector_tso_mode: backend_aarch64::VectorTsoMode::Relaxed,
            runtime_capabilities: backend_aarch64::RuntimeCapabilities {
                dynamic_unaligned_tso_patches: true,
                interrupt_polling: true,
                ..backend_aarch64::RuntimeCapabilities::default()
            },
            guest_abi: backend_aarch64::GuestAbiOptions {
                software_interrupt: SoftwareInterruptAbi::Windows,
                string_faults: StringFaultSemantics::Windows,
            },
            ..TranslationOptions::default()
        },
        scale_small_tsc: false,
        ..ProcessConfig::default()
    }
}

#[cfg(test)]
mod tests {
    use backend_aarch64::{
        SoftwareInterruptAbi, StringFaultSemantics, TscClock, TsoMode, X87Precision,
    };
    use runtime::code::CodeHeapConfig;
    use translator_config::{
        ConfigError, ConfigResolver, FrontendCapabilities, ProgramArch, ProgramDescriptor,
        ProgramFrontend, ProgramPlatform,
    };

    use super::platform_defaults;

    #[test]
    fn absent_configuration_preserves_wow64_defaults() {
        let config = platform_defaults();
        assert_eq!(config.translation.x87_precision, X87Precision::Extended);
        assert_eq!(
            config.translation.guest_abi.string_faults,
            StringFaultSemantics::Windows
        );
        assert_eq!(config.code_heap, CodeHeapConfig::default());
        assert!(!config.scale_small_tsc);
    }

    #[test]
    fn game_profile_changes_policy_without_overriding_frontend_abi() {
        let mut resolver = ConfigResolver::new(platform_defaults());
        assert!(
            resolver
                .push_json(
                    "launcher",
                    br#"{
            "version": 1,
            "profiles": [{"name":"performance", "options": {
                "translation":{"x87_precision":"Double", "tso_mode":"AcqRel"},
                "engine":{"block_instruction_limit":5000,"block_limit":1},
                "scale_small_tsc":true
            }}]
        }"#
                )
                .is_ok()
        );
        let program = ProgramDescriptor::from_path("C:\\Terraria.exe", ProgramPlatform::Wine)
            .with_arch(ProgramArch::X86)
            .with_frontend(ProgramFrontend::Wow64);
        let resolved = match resolver.resolve_for_frontend(
            &program,
            Some("performance"),
            &[],
            Some(FrontendCapabilities::WOW64),
            None,
        ) {
            Ok(resolved) => resolved,
            Err(error) => panic!("failed to resolve profile: {error}"),
        };
        let options = resolved.config.translation;
        assert_eq!(options.x87_precision, X87Precision::Double);
        assert_eq!(options.tso_mode, TsoMode::AcqRel);
        assert_eq!(
            options.guest_abi.software_interrupt,
            SoftwareInterruptAbi::Windows
        );
        assert_eq!(
            options.guest_abi.string_faults,
            StringFaultSemantics::Windows
        );
        assert!(options.runtime_capabilities.dynamic_unaligned_tso_patches);
        assert!(options.runtime_capabilities.interrupt_polling);
        assert!(!options.runtime_capabilities.callret_guard_pages);
        assert_eq!(
            resolved.config.engine.block_budget().instruction_limit,
            5000
        );
        assert_eq!(resolved.config.engine.block_budget().block_limit, 1);
    }

    #[test]
    fn unsupported_features_degrade_with_warnings_and_fail_in_strict_mode() {
        for bytes in [
            br#"{"shared_code_cache":true}"#.as_slice(),
            br#"{"diagnostics":{"perf_map":true}}"#,
            br#"{"diagnostics":{"transfer_log":true}}"#,
            br#"{"diagnostics":{"telemetry":true}}"#,
            br#"{"diagnostics":{"translation_trace":"trace.json"}}"#,
        ] {
            let mut resolver = ConfigResolver::new(platform_defaults());
            let mut document = alloc::vec::Vec::from(&b"{\"version\":1,\"defaults\":"[..]);
            document.extend_from_slice(bytes);
            document.extend_from_slice(b"}");
            assert!(resolver.push_json("unsupported", &document).is_ok());
            let program = ProgramDescriptor::from_path("C:\\test.exe", ProgramPlatform::Wine)
                .with_arch(ProgramArch::X86)
                .with_frontend(ProgramFrontend::Wow64);

            let relaxed = match resolver.resolve_for_frontend(
                &program,
                None,
                &[],
                Some(FrontendCapabilities::WOW64),
                None,
            ) {
                Ok(resolved) => resolved,
                Err(error) => panic!("expected graceful degradation: {error}"),
            };
            assert!(!relaxed.config.shared_code_cache);
            assert!(!relaxed.config.diagnostics.telemetry);
            assert!(!relaxed.config.diagnostics.perf_map);
            assert!(!relaxed.config.diagnostics.transfer_log);
            assert!(relaxed.config.diagnostics.translation_trace.is_none());
            assert_eq!(relaxed.warnings.len(), 1);

            let strict = resolver.resolve_for_frontend(
                &program,
                None,
                &[],
                Some(FrontendCapabilities::WOW64),
                Some(true),
            );
            assert!(matches!(strict, Err(ConfigError::StrictWarning(_))));
        }
    }

    #[test]
    fn small_counter_scaling_can_be_enabled_and_disabled() {
        let scaled = TscClock::for_host_counter(24_000_000, true, false);
        assert!(scaled.guest_hz >= 1_000_000_000);
        assert!(!scaled.counter_to_guest.is_identity());
        let unscaled = TscClock::for_host_counter(24_000_000, false, false);
        assert!(unscaled.counter_to_guest.is_identity());
        assert_eq!(unscaled, TscClock::raw());
    }
}
