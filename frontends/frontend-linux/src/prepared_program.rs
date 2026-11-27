use alloc::string::String;
use alloc::vec::Vec;

use backend_aarch64::BackendError;
use runtime::frontend::GuestMode;
use translator_config::{
    AppliedConfig, ConfigWarning, ProgramArch, ProgramDescriptor, ProgramFrontend, ProgramPlatform,
    is_config_env_entry,
};

use crate::launch::{
    LinuxPrepareError, LinuxRunnableProgram, LinuxSharedProgram, LinuxSharedRuntime,
};
use crate::launch_config::LinuxLaunchConfig;
use crate::{
    LinuxHostEnvironment, LinuxInvocation, LinuxMainThread, LinuxProcess, LinuxProcessLoadError,
    LinuxProcessRunner, LinuxProgram, LinuxProgramLoadInfo, LinuxRunError, LinuxRunState,
    LinuxRuntime, guest_mode_for_program_path_bytes, host_path, hostcalls, linux_host_features,
    script, snap,
};

#[derive(Debug)]
pub struct LinuxPreparedProgram {
    runtime: LinuxRuntime,
    load_info: LinuxProgramLoadInfo,
    invocation: LinuxInvocation,
    applied_config: Vec<AppliedConfig>,
    config_warnings: Vec<ConfigWarning>,
}

impl LinuxPreparedProgram {
    pub fn from_environment(
        environment: &LinuxHostEnvironment,
        frontend_argv_len: usize,
        config: LinuxLaunchConfig,
    ) -> Result<Self, LinuxPrepareError> {
        let loader_env = loader_env_from_host(environment.envp());
        let config = config
            .apply_environment(environment)
            .map_err(LinuxPrepareError::HostFeatures)?;
        let invocation = environment
            .invocation_after_frontend(frontend_argv_len)
            .map_err(LinuxPrepareError::HostEnvironment)?;
        Self::from_invocation_with_loader_env(invocation, config, loader_env)
    }

    pub fn from_invocation(
        invocation: LinuxInvocation,
        config: LinuxLaunchConfig,
    ) -> Result<Self, LinuxPrepareError> {
        Self::from_invocation_with_loader_env(invocation, config, Vec::new())
    }

    fn from_invocation_with_loader_env(
        mut invocation: LinuxInvocation,
        config: LinuxLaunchConfig,
        loader_env: Vec<Vec<u8>>,
    ) -> Result<Self, LinuxPrepareError> {
        let (resolved_invocation, guest_mode) = resolve_initial_program(invocation)?;
        invocation = resolved_invocation;
        let program = program_descriptor(&invocation, guest_mode);
        let resolved_config = config
            .resolve_process_config(&program)
            .map_err(LinuxPrepareError::Config)?;
        for warning in &resolved_config.warnings {
            let line = alloc::format!("cross86: config warning: {warning}\n");
            let _ = hostcalls::write(2, line.as_bytes());
        }
        let process_config = resolved_config.config;
        let requested_cache_endpoint =
            crate::config_environment::value_in(&loader_env, b"CROSS86_CACHE_SOCKET")
                .filter(|path| !path.is_empty())
                .map(|path| path.to_vec());
        let trace_shared = snap::install_env(&mut invocation);
        let process = LinuxProcess::with_default_address_space(guest_mode)
            .map_err(LinuxPrepareError::AddressSpace)?;
        process.set_guest_root_prefix(config.guest_root_prefix.clone());
        process.set_loader_env(loader_env);
        process.set_trace_shared(trace_shared);
        let load_info = match process.load_program_path_bytes(invocation.program_path()) {
            Ok(load_info) => load_info,
            Err(crate::LinuxProcessLoadError::CommittedFault(signal)) => {
                let _ = hostcalls::tgkill(hostcalls::getpid(), hostcalls::gettid(), signal);
                hostcalls::exit_group(128 + signal);
            }
            Err(err) => return Err(LinuxPrepareError::Load(err)),
        };
        // Hardware TSO is an optional promotion over the configured software
        // fallback. The process records whether negotiation actually succeeded.
        let mut translation_options = process_config.translation;
        let host_tso_enabled =
            crate::host_tso::configure_for_guest(guest_mode, &mut translation_options);
        process.set_host_tso_enabled(host_tso_enabled);
        let diagnostics = process_config.diagnostics;
        let observer = (diagnostics.dump_compiles
            || diagnostics.compile_stats
            || diagnostics.jit_map
            || diagnostics.translation_trace.is_some())
        .then(|| {
            crate::compiler_observer::new(
                process.clone(),
                diagnostics.dump_compiles,
                diagnostics.compile_stats,
                diagnostics.jit_map,
                diagnostics.translation_trace.map(String::into_bytes),
            )
        });
        let cache_endpoint = process_config
            .shared_code_cache
            .then(|| requested_cache_endpoint.or_else(|| cache_endpoint(invocation.envp())))
            .flatten();
        let runtime = LinuxRuntime::new_with_observer(
            process,
            config.host_features.unwrap_or_else(linux_host_features),
            process_config.guest_features,
            translation_options,
            process_config.engine,
            process_config.code_heap,
            observer,
            cache_endpoint,
        );

        Ok(Self {
            runtime,
            load_info,
            invocation,
            applied_config: resolved_config.applied,
            config_warnings: resolved_config.warnings,
        })
    }

    #[must_use]
    pub fn runtime(&self) -> &LinuxRuntime {
        &self.runtime
    }

    #[must_use]
    pub fn load_info(&self) -> &LinuxProgramLoadInfo {
        &self.load_info
    }

    #[must_use]
    pub fn program(&self) -> &LinuxInvocation {
        &self.invocation
    }

    #[must_use]
    pub fn invocation(&self) -> &LinuxInvocation {
        &self.invocation
    }

    #[must_use]
    pub fn applied_config(&self) -> &[AppliedConfig] {
        &self.applied_config
    }

    #[must_use]
    pub fn config_warnings(&self) -> &[ConfigWarning] {
        &self.config_warnings
    }

    pub fn new_main_thread(&self) -> Result<LinuxMainThread<'_>, LinuxRunError<BackendError>> {
        LinuxRunnableProgram::new_main_thread(self)
    }

    pub fn boot_main(
        &self,
    ) -> Result<
        (
            LinuxProcessRunner<'_, crate::LinuxBackend>,
            runtime::context::GuestContext,
            crate::LinuxInitialStack,
        ),
        LinuxRunError<BackendError>,
    > {
        LinuxRunnableProgram::boot_main(self)
    }

    pub fn run_until_block(
        &self,
    ) -> Result<
        (
            LinuxRunState,
            runtime::context::GuestContext,
            crate::LinuxInitialStack,
        ),
        LinuxRunError<BackendError>,
    > {
        LinuxRunnableProgram::run_until_block(self)
    }

    #[must_use]
    pub fn into_runtime(self) -> LinuxRuntime {
        self.runtime
    }

    #[must_use]
    pub fn into_shared(self) -> LinuxSharedProgram {
        LinuxSharedProgram::new(
            LinuxSharedRuntime::new(self.runtime),
            self.load_info,
            self.invocation,
        )
    }
}

fn resolve_initial_program(
    mut invocation: LinuxInvocation,
) -> Result<(LinuxInvocation, runtime::frontend::GuestMode), LinuxPrepareError> {
    let exec_path = invocation.exec_path().to_vec();
    let mut script_depth = 0;

    loop {
        match guest_mode_for_program_path_bytes(invocation.program_path()) {
            Ok(guest_mode) => return Ok((invocation, guest_mode)),
            Err(err) if !can_probe_script(&err) => return Err(LinuxPrepareError::Load(err)),
            Err(load_err) => {
                let prefix = script::read_exec_prefix(invocation.program_path())
                    .map_err(LinuxPrepareError::Script)?;
                if prefix.borrowed_read && prefix.bytes.starts_with(b"#!") {
                    return Err(LinuxPrepareError::Script(crate::abi::EACCES));
                }
                let Some(script_header) =
                    script::parse_header(&prefix.bytes).map_err(LinuxPrepareError::Script)?
                else {
                    return Err(LinuxPrepareError::Load(load_err));
                };
                if script_depth >= script::SCRIPT_RECURSION_LIMIT {
                    return Err(LinuxPrepareError::Script(crate::abi::ELOOP));
                }

                let interpreter_path =
                    resolve_initial_script_interpreter_path(&script_header.interpreter_path)
                        .map_err(LinuxPrepareError::Script)?;
                let argv = script::build_argv(
                    script_header,
                    exec_path.clone(),
                    invocation.argv().to_vec(),
                );
                let envp = invocation.envp().to_vec();
                invocation =
                    LinuxInvocation::new(&interpreter_path, argv, envp).with_exec_path(&exec_path);
                script_depth += 1;
            }
        }
    }
}

fn program_descriptor(invocation: &LinuxInvocation, guest_mode: GuestMode) -> ProgramDescriptor {
    let path = String::from_utf8_lossy(invocation.program_path()).into_owned();
    let arch = match guest_mode {
        GuestMode::X86 => ProgramArch::X86,
        GuestMode::X86_64 => ProgramArch::X86_64,
    };
    let mut program = ProgramDescriptor::from_path(path, ProgramPlatform::Linux)
        .with_arch(arch)
        .with_frontend(ProgramFrontend::Linux);
    if let Some(steam_app_id) =
        crate::config_environment::value_in(invocation.envp(), b"SteamAppId")
            .and_then(|value| core::str::from_utf8(value).ok())
    {
        program = program.with_steam_app_id(steam_app_id);
    }
    program
}

fn can_probe_script(err: &LinuxProcessLoadError) -> bool {
    matches!(
        err,
        LinuxProcessLoadError::Elf(crate::ElfParseError::Object(_))
            | LinuxProcessLoadError::HostIo {
                source: crate::HostError {
                    context: "short read linux image",
                    ..
                },
                ..
            }
    )
}

fn resolve_initial_script_interpreter_path(path: &[u8]) -> Result<Vec<u8>, i32> {
    host_path::resolve_direct_path(path).map_err(|err| err.errno)
}

fn loader_env_from_host(envp: &[Vec<u8>]) -> Vec<Vec<u8>> {
    envp.iter()
        .filter(|entry| is_loader_env(entry))
        .cloned()
        .collect()
}

fn cache_endpoint(env: &[Vec<u8>]) -> Option<Vec<u8>> {
    if let Some(path) = crate::config_environment::value_in(env, b"CROSS86_CACHE_SOCKET") {
        return (!path.is_empty()).then(|| path.to_vec());
    }

    let filename = alloc::format!("code-cache-v{}.sock", code_cache::PROTOCOL_VERSION);
    if let Some(runtime) = crate::config_environment::value_in(env, b"XDG_RUNTIME_DIR")
        && !runtime.is_empty()
    {
        let mut path = runtime.to_vec();
        path.extend_from_slice(b"/cross86/");
        path.extend_from_slice(filename.as_bytes());
        return Some(path);
    }

    let user = crate::config_environment::value_in(env, b"USER").unwrap_or(b"unknown");
    let mut path = b"/tmp/cross86-".to_vec();
    path.extend(user.iter().map(|byte| {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_') {
            *byte
        } else {
            b'_'
        }
    }));
    path.push(b'/');
    path.extend_from_slice(filename.as_bytes());
    Some(path)
}

fn is_loader_env(entry: &[u8]) -> bool {
    const PREFIXES: &[&[u8]] = &[
        b"CROSS86_HOST_FEATURES=",
        b"CROSS86_ROOTFS=",
        b"CROSS86_CACHE_SOCKET=",
        b"CROSS86_GDB=",
        b"CROSS86_GDB_CHILD=",
        b"CROSS86_GDB_CHILD_MATCH=",
    ];

    is_config_env_entry(entry) || PREFIXES.iter().any(|prefix| entry.starts_with(prefix))
}

impl LinuxProgram for LinuxPreparedProgram {
    fn program_path(&self) -> &[u8] {
        self.invocation.program_path()
    }

    fn exec_path(&self) -> &[u8] {
        self.invocation.exec_path()
    }

    fn argv(&self) -> &[Vec<u8>] {
        self.invocation.argv()
    }

    fn envp(&self) -> &[Vec<u8>] {
        self.invocation.envp()
    }
}

impl LinuxRunnableProgram for LinuxPreparedProgram {
    fn runtime(&self) -> &LinuxRuntime {
        &self.runtime
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LinuxProgramHeadersInfo;
    use crate::elf::ElfImageKind;
    use crate::elf::test_support::build_test_elf64;
    use std::format;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::time::{SystemTime, UNIX_EPOCH};
    use std::vec;

    #[test]
    fn loader_env_from_host_keeps_only_loader_controls() {
        let env = loader_env_from_host(&[
            b"PATH=/usr/bin".to_vec(),
            b"CROSS86_HOST_FEATURES=+AVX,-SVE256".to_vec(),
            b"CROSS86_GUEST_FEATURES=-FMA3".to_vec(),
            b"CROSS86_ROOTFS=/opt/x86-root".to_vec(),
            b"CROSS86_BLOCK_LINK=0".to_vec(),
            b"CROSS86_BLOCK_INSTRUCTION_LIMIT=512".to_vec(),
            b"CROSS86_BLOCK_LIMIT=4".to_vec(),
            b"CROSS86_SHARED_CODE_CACHE=1".to_vec(),
            b"CROSS86_CACHE_SOCKET=/tmp/cross86-cache.sock".to_vec(),
            b"CROSS86_GDB=127.0.0.1:31337".to_vec(),
            b"CROSS86_GDB_CHILD=127.0.0.1:31338".to_vec(),
            b"CROSS86_GDB_CHILD_MATCH=vc_redist.x86.exe".to_vec(),
            b"CROSS86_DUMP_COMPILES=1".to_vec(),
            b"CROSS86_COMPILE_STATS=1".to_vec(),
            b"CROSS86_JIT_MAP=1".to_vec(),
            b"CROSS86_TRANSLATION_TRACE=/tmp/cross86.trace".to_vec(),
            b"CROSS86_PRESET=compat".to_vec(),
            b"CROSS86_TSO_MODE=AcqRel".to_vec(),
            b"CROSS86_GDB_ONCE=127.0.0.1:31339".to_vec(),
            b"CROSS86_GUEST_PATH=/bin/echo".to_vec(),
            b"CROSS86_GUEST_EXEC_PATH=/bin/echo".to_vec(),
        ]);

        assert_eq!(
            env,
            vec![
                b"CROSS86_HOST_FEATURES=+AVX,-SVE256".to_vec(),
                b"CROSS86_GUEST_FEATURES=-FMA3".to_vec(),
                b"CROSS86_ROOTFS=/opt/x86-root".to_vec(),
                b"CROSS86_BLOCK_LINK=0".to_vec(),
                b"CROSS86_BLOCK_INSTRUCTION_LIMIT=512".to_vec(),
                b"CROSS86_BLOCK_LIMIT=4".to_vec(),
                b"CROSS86_SHARED_CODE_CACHE=1".to_vec(),
                b"CROSS86_CACHE_SOCKET=/tmp/cross86-cache.sock".to_vec(),
                b"CROSS86_GDB=127.0.0.1:31337".to_vec(),
                b"CROSS86_GDB_CHILD=127.0.0.1:31338".to_vec(),
                b"CROSS86_GDB_CHILD_MATCH=vc_redist.x86.exe".to_vec(),
                b"CROSS86_DUMP_COMPILES=1".to_vec(),
                b"CROSS86_COMPILE_STATS=1".to_vec(),
                b"CROSS86_JIT_MAP=1".to_vec(),
                b"CROSS86_TRANSLATION_TRACE=/tmp/cross86.trace".to_vec(),
                b"CROSS86_PRESET=compat".to_vec(),
                b"CROSS86_TSO_MODE=AcqRel".to_vec(),
            ]
        );
    }

    #[test]
    fn prepares_program_from_invocation() {
        if !cfg!(target_os = "linux") {
            return;
        }

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_else(|err| panic!("clock failed: {err}"))
            .as_nanos();
        let temp_dir = std::env::temp_dir().join(format!("cross86-loader-linux-launch-{stamp}"));
        fs::create_dir_all(&temp_dir).unwrap_or_else(|err| panic!("temp dir create failed: {err}"));

        let interpreter_path = temp_dir.join("ld-linux-test.so");
        let main_path = temp_dir.join("guest-prog");
        let interpreter_text = interpreter_path.to_string_lossy().into_owned();
        fs::write(
            &interpreter_path,
            build_test_elf64(ElfImageKind::Dynamic, 0, None),
        )
        .unwrap_or_else(|err| panic!("interpreter write failed: {err}"));
        fs::write(
            &main_path,
            build_test_elf64(ElfImageKind::Dynamic, 0, Some(interpreter_text.as_str())),
        )
        .unwrap_or_else(|err| panic!("main write failed: {err}"));

        let main_path_bytes = main_path.to_string_lossy().into_owned().into_bytes();
        let invocation = LinuxInvocation::new(
            &main_path_bytes,
            [main_path_bytes.as_slice(), b"--flag".as_slice()],
            [b"A=B".as_slice()],
        );
        let prepared =
            LinuxPreparedProgram::from_invocation(invocation, LinuxLaunchConfig::default())
                .unwrap_or_else(|err| panic!("prepare failed: {err:?}"));

        assert_eq!(
            prepared.load_info().main_image.program_headers,
            Some(LinuxProgramHeadersInfo {
                guest_addr: prepared.load_info().main_image.load_bias + 0x40,
                entry_size: 56,
                entry_count: 5,
            })
        );
        assert_eq!(prepared.program().argv()[1], b"--flag".to_vec());
        assert_eq!(
            prepared.runtime().process().startup_entry_point(),
            Some(prepared.load_info().startup_entry_point)
        );

        fs::remove_dir_all(&temp_dir)
            .unwrap_or_else(|err| panic!("temp dir cleanup failed: {err}"));
    }

    #[test]
    fn prepares_initial_script_from_invocation() {
        if !cfg!(target_os = "linux") {
            return;
        }

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_else(|err| panic!("clock failed: {err}"))
            .as_nanos();
        let temp_dir =
            std::env::temp_dir().join(format!("cross86-loader-linux-script-launch-{stamp}"));
        fs::create_dir_all(&temp_dir).unwrap_or_else(|err| panic!("temp dir create failed: {err}"));

        let interpreter_path = temp_dir.join("guest-interpreter");
        let script_path = temp_dir.join("run-steam-like-script");
        fs::write(
            &interpreter_path,
            build_test_elf64(ElfImageKind::Dynamic, 0, None),
        )
        .unwrap_or_else(|err| panic!("interpreter write failed: {err}"));
        fs::set_permissions(&interpreter_path, fs::Permissions::from_mode(0o755))
            .unwrap_or_else(|err| panic!("interpreter chmod failed: {err}"));

        let interpreter_text = interpreter_path.to_string_lossy();
        fs::write(
            &script_path,
            format!("#!{interpreter_text} --script-mode\n"),
        )
        .unwrap_or_else(|err| panic!("script write failed: {err}"));
        fs::set_permissions(&script_path, fs::Permissions::from_mode(0o755))
            .unwrap_or_else(|err| panic!("script chmod failed: {err}"));

        let interpreter_bytes = interpreter_path.to_string_lossy().into_owned().into_bytes();
        let script_bytes = script_path.to_string_lossy().into_owned().into_bytes();
        let prepared = LinuxPreparedProgram::from_invocation(
            LinuxInvocation::new(
                &script_bytes,
                [script_bytes.as_slice(), b"--flag".as_slice()],
                [b"A=B".as_slice()],
            ),
            LinuxLaunchConfig::default(),
        )
        .unwrap_or_else(|err| panic!("prepare failed: {err:?}"));

        assert_eq!(prepared.program().program_path(), interpreter_bytes);
        assert_eq!(prepared.program().exec_path(), script_bytes);
        assert_eq!(
            prepared.program().argv(),
            &[
                interpreter_bytes,
                b"--script-mode".to_vec(),
                script_bytes,
                b"--flag".to_vec(),
            ]
        );

        fs::remove_dir_all(&temp_dir)
            .unwrap_or_else(|err| panic!("temp dir cleanup failed: {err}"));
    }

    #[test]
    fn prepared_program_into_shared_preserves_program_descriptor() {
        if !cfg!(target_os = "linux") {
            return;
        }

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_else(|err| panic!("clock failed: {err}"))
            .as_nanos();
        let temp_dir =
            std::env::temp_dir().join(format!("cross86-loader-linux-shared-launch-{stamp}"));
        fs::create_dir_all(&temp_dir).unwrap_or_else(|err| panic!("temp dir create failed: {err}"));

        let main_path = temp_dir.join("guest-prog");
        // ET_EXEC images map at their literal vaddrs under the program
        // address model, so the base must be a mappable user address.
        fs::write(
            &main_path,
            build_test_elf64(ElfImageKind::Executable, 0x40_0000, None),
        )
        .unwrap_or_else(|err| panic!("main write failed: {err}"));

        let main_path_bytes = main_path.to_string_lossy().into_owned().into_bytes();
        let prepared = LinuxPreparedProgram::from_invocation(
            LinuxInvocation::new(
                &main_path_bytes,
                [main_path_bytes.as_slice(), b"--flag".as_slice()],
                [b"A=B".as_slice()],
            ),
            LinuxLaunchConfig::default(),
        )
        .unwrap_or_else(|err| panic!("prepare failed: {err:?}"));

        let shared = prepared.into_shared();

        assert_eq!(shared.program().program_path(), main_path_bytes.as_slice());
        assert_eq!(shared.program().argv()[1], b"--flag".to_vec());
        assert_eq!(
            shared.load_info().program_path.as_deref(),
            main_path.to_str()
        );

        fs::remove_dir_all(&temp_dir)
            .unwrap_or_else(|err| panic!("temp dir cleanup failed: {err}"));
    }
}
