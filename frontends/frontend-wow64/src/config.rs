use alloc::string::{String, ToString};

use backend_aarch64::{SoftwareInterruptAbi, TranslationOptions, TscClock};
use translator_config::{
    ConfigResolver, ProcessConfig, ProcessConfigPatch, ProgramDescriptor, ProgramPlatform,
    ResolvedProcessConfig,
};
use windows_aarch64::config as config_file;

use crate::ntdll;

pub(crate) fn resolve() -> Result<ResolvedProcessConfig, String> {
    // BTCpuProcessInit runs before the guest loader. Use the native process
    // parameters to identify the game rather than an entry from the PEB32 LDR.
    let path = config_file::main_module_path()
        .ok_or_else(|| String::from("failed to identify the process main module"))?;
    let mut program = ProgramDescriptor::from_path(
        String::from_utf16_lossy(&path),
        if ntdll::unix_call_dispatcher().is_some() {
            ProgramPlatform::Wine
        } else {
            ProgramPlatform::Windows
        },
    );
    if let Some(app_id) = config_file::environment_variable_ascii(b"SteamAppId") {
        program = program.with_steam_app_id(String::from_utf16_lossy(&app_id));
    }

    let mut resolver = ConfigResolver::new(platform_defaults());
    for layer in config_file::load()? {
        resolver
            .push_document(layer.source, layer.document)
            .map_err(|error| error.to_string())?;
    }
    let mut environment = ProcessConfigPatch::default();
    environment.diagnostics.perf_map =
        config_file::environment_variable_is_one_ascii(b"CROSS86_PERF_MAP").then_some(true);
    environment.diagnostics.transfer_log =
        config_file::environment_variable_is_one_ascii(b"CROSS86_TRANSFER_LOG").then_some(true);
    environment.diagnostics.telemetry =
        config_file::environment_variable_is_one_ascii(b"CROSS86_TELEMETRY").then_some(true);
    let mut resolved = resolver
        .resolve(
            &program,
            config_file::forced_profile()?.as_deref(),
            &[("environment", &environment)],
        )
        .map_err(|error| error.to_string())?;
    validate_capabilities(&resolved.config)?;

    let hardware_tso = resolved.config.translation.use_hardware_tso && ntdll::enable_hardware_tso();
    resolved.config.translation = resolved
        .config
        .translation
        .with_hardware_tso_enabled(hardware_tso);
    resolved.config.translation.tsc =
        configured_tsc_clock(resolved.config.scale_small_tsc, read_host_counter_hz());
    resolved.config.engine = resolved
        .config
        .engine
        .with_smc_platform(ntdll::smc_platform());

    let config = &resolved.config;
    let options = &config.translation;
    let budget = config.engine.block_budget();
    ntdll::debug_print(&alloc::format!(
        "WOW64 config: program={} x87={:?} tso={:?} hardware_tso={} vector={:?} \
         instructions={} blocks={} linking={} heap={}/{} tsc={}/{}",
        String::from_utf16_lossy(&path),
        options.x87_precision,
        options.tso_mode,
        options.use_hardware_tso,
        options.vector_tso_mode,
        budget.instruction_limit,
        budget.block_limit,
        config.engine.block_linking(),
        config.code_heap.initial_capacity_bytes,
        config.code_heap.max_capacity_bytes,
        options.tsc.guest_hz,
        options.tsc.counter_hz,
    ));
    for applied in &resolved.applied {
        if applied.layer != "environment" {
            ntdll::debug_print(&alloc::format!(
                "WOW64 config source: {} profile={}",
                applied.layer,
                applied.profile.as_deref().unwrap_or("<defaults>"),
            ));
        }
    }
    Ok(resolved)
}

fn platform_defaults() -> ProcessConfig {
    ProcessConfig {
        translation: TranslationOptions {
            runtime_capabilities: backend_aarch64::RuntimeCapabilities {
                dynamic_unaligned_tso_patches: true,
                interrupt_polling: true,
                ..backend_aarch64::RuntimeCapabilities::default()
            },
            guest_abi: backend_aarch64::GuestAbiOptions {
                software_interrupt: SoftwareInterruptAbi::Windows,
                ..backend_aarch64::GuestAbiOptions::default()
            },
            ..TranslationOptions::default()
        },
        // Preserve WOW64's existing unscaled counter when no file is selected.
        // The shared JSON presets explicitly enable scale_small_tsc.
        scale_small_tsc: false,
        ..ProcessConfig::default()
    }
}

fn validate_capabilities(config: &ProcessConfig) -> Result<(), String> {
    if config.shared_code_cache {
        return Err("shared_code_cache is not supported by the WOW64 frontend".into());
    }
    let diagnostics = &config.diagnostics;
    if diagnostics.dump_compiles
        || diagnostics.compile_stats
        || diagnostics.jit_map
        || diagnostics.perf_map
        || diagnostics.transfer_log
        || diagnostics.telemetry
        || diagnostics.translation_trace.is_some()
    {
        return Err("selected diagnostics are not supported by the WOW64 frontend".into());
    }
    Ok(())
}

fn configured_tsc_clock(scale_small: bool, counter_hz: u32) -> TscClock {
    if scale_small {
        TscClock::scaled_minimum(counter_hz, TscClock::DEFAULT_GUEST_HZ)
    } else {
        TscClock::raw()
    }
}

fn read_host_counter_hz() -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        let value: u64;
        unsafe {
            core::arch::asm!("mrs {value}, cntfrq_el0", value = out(reg) value,
                options(nomem, nostack, preserves_flags));
        }
        value.min(u32::MAX as u64) as u32
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        0
    }
}

#[cfg(test)]
mod tests {
    use backend_aarch64::{SoftwareInterruptAbi, TsoMode, X87Precision};
    use runtime::code::CodeHeapConfig;
    use translator_config::{
        ConfigResolver, ProcessConfigPatch, ProgramDescriptor, ProgramPlatform,
    };

    use super::{configured_tsc_clock, platform_defaults, validate_capabilities};

    #[test]
    fn absent_configuration_preserves_wow64_defaults() {
        let config = platform_defaults();
        assert_eq!(config.translation.x87_precision, X87Precision::Extended);
        assert_eq!(config.code_heap, CodeHeapConfig::default());
        assert!(!config.scale_small_tsc);
        assert!(validate_capabilities(&config).is_ok());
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
        let program = ProgramDescriptor::from_path("C:\\Terraria.exe", ProgramPlatform::Wine);
        let result = resolver.resolve(&program, Some("performance"), &[]);
        assert!(result.is_ok());
        let Ok(resolved) = result else {
            return;
        };
        let options = resolved.config.translation;
        assert_eq!(options.x87_precision, X87Precision::Double);
        assert_eq!(options.tso_mode, TsoMode::AcqRel);
        assert_eq!(
            options.guest_abi.software_interrupt,
            SoftwareInterruptAbi::Windows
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
    fn unsupported_features_are_rejected_instead_of_silently_ignored() {
        for bytes in [
            br#"{"shared_code_cache":true}"#.as_slice(),
            br#"{"diagnostics":{"perf_map":true}}"#,
            br#"{"diagnostics":{"transfer_log":true}}"#,
            br#"{"diagnostics":{"telemetry":true}}"#,
            br#"{"diagnostics":{"translation_trace":"trace.json"}}"#,
        ] {
            let mut config = platform_defaults();
            let mut resolver = ConfigResolver::new(config.clone());
            let mut document = alloc::vec::Vec::from(&b"{\"version\":1,\"defaults\":"[..]);
            document.extend_from_slice(bytes);
            document.extend_from_slice(b"}");
            assert!(resolver.push_json("unsupported", &document).is_ok());
            let program = ProgramDescriptor::from_path("C:\\test.exe", ProgramPlatform::Wine);
            let result = resolver.resolve(&program, None, &[]);
            assert!(result.is_ok());
            if let Ok(resolved) = result {
                config = resolved.config;
            }
            assert!(validate_capabilities(&config).is_err());
        }
        // An explicit disabled diagnostic remains a valid shared JSON field.
        let mut config = platform_defaults();
        ProcessConfigPatch::default().apply(&mut config);
        assert!(validate_capabilities(&config).is_ok());
    }

    #[test]
    fn small_counter_scaling_can_be_enabled_and_disabled() {
        let scaled = configured_tsc_clock(true, 24_000_000);
        assert!(scaled.guest_hz >= 1_000_000_000);
        assert!(!scaled.counter_to_guest.is_identity());
        assert!(
            configured_tsc_clock(false, 24_000_000)
                .counter_to_guest
                .is_identity()
        );
        assert_eq!(
            configured_tsc_clock(false, 24_000_000),
            backend_aarch64::TscClock::raw()
        );
    }
}
