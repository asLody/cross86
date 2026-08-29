use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use backend_aarch64::{
    Aarch64Backend, BackendError, CompileObserver, HostFeatures, TranslationOptions,
    cpuid::{CpuidFeatureOverrides, CpuidTable, cross86_cpuid_helper},
};
use runtime::code::{CodeHeap, CodeHeapConfig};
use runtime::compile::{Compiler, TranslationContext};
use runtime::context::GuestContext;
use runtime::execution::{Engine, EngineConfig};
use runtime::frontend::EnvironmentId;

use crate::{
    LinuxFrontend, LinuxInitialStack, LinuxProcess, LinuxProcessRunner, LinuxProgram,
    LinuxRunError, LinuxRunState, jit::linux_smc_platform, linux_code_heap_platform,
};

pub type LinuxBackend = Arc<Aarch64Backend>;
pub type LinuxEngine = Engine<LinuxBackend, LinuxFrontend>;
const LINUX_ENVIRONMENT: EnvironmentId = EnvironmentId::from_tag(*b"LNX\0");

#[derive(Debug)]
pub struct LinuxRuntime {
    process: LinuxProcess,
    host_features: HostFeatures,
    cpuid_overrides: CpuidFeatureOverrides,
    translation_options: TranslationOptions,
    engine_config: EngineConfig,
    code_heap_config: CodeHeapConfig,
    observer: Option<Arc<dyn CompileObserver>>,
    cache_endpoint: Option<Vec<u8>>,
    code_cache: Option<Arc<crate::code_cache::LinuxCodeCache>>,
    backend: LinuxBackend,
    cpuid_table: Box<CpuidTable>,
    engine: LinuxEngine,
}

#[derive(Debug)]
pub struct LinuxMainThread<'a> {
    runner: LinuxProcessRunner<'a, LinuxBackend>,
    guest_context: GuestContext,
    stack: LinuxInitialStack,
}

impl LinuxRuntime {
    pub fn new(
        process: LinuxProcess,
        host_features: HostFeatures,
        translation_options: TranslationOptions,
        engine_config: EngineConfig,
        code_heap_config: CodeHeapConfig,
    ) -> Self {
        Self::new_with_cpuid_overrides(
            process,
            host_features,
            CpuidFeatureOverrides::none(),
            translation_options,
            engine_config,
            code_heap_config,
        )
    }

    pub fn new_with_cpuid_overrides(
        process: LinuxProcess,
        host_features: HostFeatures,
        cpuid_overrides: CpuidFeatureOverrides,
        translation_options: TranslationOptions,
        engine_config: EngineConfig,
        code_heap_config: CodeHeapConfig,
    ) -> Self {
        Self::new_with_observer(
            process,
            host_features,
            cpuid_overrides,
            translation_options,
            engine_config,
            code_heap_config,
            None,
            None,
        )
    }

    pub(crate) fn new_with_observer(
        process: LinuxProcess,
        host_features: HostFeatures,
        cpuid_overrides: CpuidFeatureOverrides,
        mut translation_options: TranslationOptions,
        engine_config: EngineConfig,
        code_heap_config: CodeHeapConfig,
        observer: Option<Arc<dyn CompileObserver>>,
        cache_endpoint: Option<Vec<u8>>,
    ) -> Self {
        translation_options.runtime_capabilities.callret_guard_pages = true;
        let platform = linux_code_heap_platform();
        let mut backend = Aarch64Backend::new(host_features, translation_options, platform);
        if let Some(observer) = observer.as_ref() {
            backend = backend.with_compile_observer(Arc::clone(observer));
        }
        let backend = Arc::new(backend);
        let cpuid_table = Box::new(CpuidTable::new_with_overrides(
            host_features,
            cpuid_overrides,
            1,
            translation_options.tsc,
        ));
        let frontend = process.frontend();
        let code_heap = CodeHeap::new(code_heap_config, platform);
        let mut engine = Engine::new(
            Arc::clone(&backend),
            frontend,
            engine_config_for_process(&process, engine_config),
            code_heap,
        );
        let code_cache = if cache_endpoint.is_some()
            && backend
                .cache_namespace(process.guest_mode(), TranslationContext::BASELINE)
                .is_some()
        {
            cache_endpoint
                .as_ref()
                .and_then(|endpoint| crate::code_cache::LinuxCodeCache::new(endpoint.clone()))
                .map(Arc::new)
        } else {
            None
        };
        if let Some(cache) = code_cache.as_ref() {
            engine = engine.with_artifact_cache(
                Arc::clone(cache) as Arc<dyn runtime::artifact_cache::ArtifactCache>
            );
        }
        engine.set_cpuid_helper(cross86_cpuid_helper);
        engine.set_environment_call_handler(crate::vdso_host::linux_vdso);
        process.set_cpuid_table_ptr((&*cpuid_table) as *const CpuidTable as u64);
        Self {
            process,
            host_features,
            cpuid_overrides,
            translation_options,
            engine_config,
            code_heap_config,
            observer,
            cache_endpoint,
            code_cache,
            backend,
            cpuid_table,
            engine,
        }
    }

    #[must_use]
    pub fn process(&self) -> &LinuxProcess {
        &self.process
    }

    #[must_use]
    pub fn backend(&self) -> &LinuxBackend {
        &self.backend
    }

    #[must_use]
    pub fn engine(&self) -> &LinuxEngine {
        &self.engine
    }

    #[must_use]
    pub fn cpuid_table(&self) -> &CpuidTable {
        &self.cpuid_table
    }

    pub fn recreate_for_process_clone(&self) -> Self {
        Self::new_with_observer(
            self.process.clone(),
            self.host_features,
            self.cpuid_overrides,
            self.translation_options,
            self.engine_config,
            self.code_heap_config,
            self.observer
                .as_ref()
                .and_then(|observer| observer.recreate_for_process()),
            self.cache_endpoint.clone(),
        )
    }

    pub(crate) fn shutdown_code_cache(&self) {
        if let Some(cache) = self.code_cache.as_ref() {
            cache.shutdown();
        }
    }

    #[must_use]
    pub fn new_runner(&self) -> LinuxProcessRunner<'_, LinuxBackend> {
        LinuxProcessRunner::new(&self.engine, self.backend.as_ref(), self.process.clone())
    }

    #[must_use]
    pub fn new_runner_for_thread(
        &self,
        thread: crate::LinuxThread,
    ) -> LinuxProcessRunner<'_, LinuxBackend> {
        LinuxProcessRunner::with_thread(
            &self.engine,
            self.backend.as_ref(),
            self.process.clone(),
            thread,
        )
    }

    pub fn new_main_thread<P>(
        &self,
        program: &P,
    ) -> Result<LinuxMainThread<'_>, LinuxRunError<BackendError>>
    where
        P: LinuxProgram + ?Sized,
    {
        let mut runner = self.new_runner();
        let mut guest_context = GuestContext::default();
        let stack = runner.build_and_seed_main_thread(&mut guest_context, program)?;
        Ok(LinuxMainThread {
            runner,
            guest_context,
            stack,
        })
    }

    pub fn boot_main<P>(
        &self,
        program: &P,
    ) -> Result<
        (
            LinuxProcessRunner<'_, LinuxBackend>,
            GuestContext,
            LinuxInitialStack,
        ),
        LinuxRunError<BackendError>,
    >
    where
        P: LinuxProgram + ?Sized,
    {
        let mut runner = self.new_runner();
        let mut guest_context = GuestContext::default();
        let stack = runner.build_and_seed_main_thread(&mut guest_context, program)?;
        Ok((runner, guest_context, stack))
    }

    pub fn run_main_until_block<P>(
        &self,
        program: &P,
    ) -> Result<(LinuxRunState, GuestContext, LinuxInitialStack), LinuxRunError<BackendError>>
    where
        P: LinuxProgram + ?Sized,
    {
        let mut main_thread = self.new_main_thread(program)?;
        let state = main_thread.run_until_block()?;
        Ok((state, main_thread.guest_context, main_thread.stack))
    }
}

impl<'a> LinuxMainThread<'a> {
    #[must_use]
    pub fn runner(&self) -> &LinuxProcessRunner<'a, LinuxBackend> {
        &self.runner
    }

    pub fn runner_mut(&mut self) -> &mut LinuxProcessRunner<'a, LinuxBackend> {
        &mut self.runner
    }

    #[must_use]
    pub fn guest_context(&self) -> &GuestContext {
        &self.guest_context
    }

    pub fn guest_context_mut(&mut self) -> &mut GuestContext {
        &mut self.guest_context
    }

    #[must_use]
    pub const fn stack(&self) -> LinuxInitialStack {
        self.stack
    }

    pub fn run_until_event(&mut self) -> Result<LinuxRunState, LinuxRunError<BackendError>> {
        self.runner.run_until_event(&mut self.guest_context)
    }

    pub fn run_until_block(&mut self) -> Result<LinuxRunState, LinuxRunError<BackendError>> {
        self.runner.run_until_block(&mut self.guest_context)
    }
}

fn engine_config_for_process(process: &LinuxProcess, engine_config: EngineConfig) -> EngineConfig {
    let mut domain = engine_config.domain();
    domain.environment = LINUX_ENVIRONMENT;
    domain.guest_mode = process.guest_mode();
    engine_config
        .with_domain(domain)
        .with_smc_platform(linux_smc_platform())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LinuxInvocation, LinuxMainImageInfo, LinuxRunState, MappingPerms};
    use alloc::borrow::ToOwned;
    use alloc::vec::Vec;
    use backend_aarch64::TsoMode;
    use runtime::compile::CompileRequest;
    use runtime::frontend::GuestMode;

    fn main_thread_test_lock() -> &'static std::sync::Mutex<()> {
        static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| std::sync::Mutex::new(()))
    }

    #[test]
    fn runtime_sets_linux_domain_and_execution_policy() {
        let process = LinuxProcess::new(GuestMode::X86);
        let runtime = LinuxRuntime::new(
            process.clone(),
            HostFeatures::default(),
            TranslationOptions::default(),
            EngineConfig::default(),
            CodeHeapConfig::default(),
        );

        assert_eq!(
            runtime.engine().config().domain().environment,
            LINUX_ENVIRONMENT
        );
        assert_eq!(
            runtime.engine().config().domain().guest_mode,
            process.guest_mode()
        );
        assert!(runtime.engine().config().smc_platform().is_some());
        assert_eq!(
            runtime.backend().translation_options().tso_mode,
            TsoMode::AcqRel
        );
        assert_ne!(
            runtime.engine().cpuid_helper_addr(),
            runtime::helpers::cross86_cpuid_noop as *const () as usize
        );
        assert_ne!(runtime.process().cpuid_table_ptr(), 0);
        assert_eq!(
            runtime.process().cpuid_table_ptr(),
            runtime.cpuid_table() as *const _ as u64
        );
    }

    #[test]
    fn runner_reuses_runtime_process() {
        let process = LinuxProcess::new(GuestMode::X86_64);
        let runtime = LinuxRuntime::new(
            process.clone(),
            HostFeatures::default(),
            TranslationOptions::default(),
            EngineConfig::default(),
            CodeHeapConfig::default(),
        );

        let runner = runtime.new_runner();
        assert_eq!(runner.process().guest_mode(), process.guest_mode());
        assert_eq!(
            runtime.backend().translation_options().tso_mode,
            TsoMode::AcqRel
        );
    }

    #[test]
    fn runtime_preserves_requested_tso_mode() {
        let process = LinuxProcess::new(GuestMode::X86_64);
        let mut options = TranslationOptions::default();
        options.tso_mode = TsoMode::Barriered;
        let runtime = LinuxRuntime::new(
            process,
            HostFeatures::default(),
            options,
            EngineConfig::default(),
            CodeHeapConfig::default(),
        );

        assert_eq!(
            runtime.backend().translation_options().tso_mode,
            TsoMode::Barriered
        );
    }

    #[test]
    fn main_thread_bootstrap_seeds_stack_pointer() {
        let _guard = main_thread_test_lock()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let process = LinuxProcess::new(GuestMode::X86_64);
                process.set_startup_entry_point(Some(0x401000));
                process.set_main_image_info(crate::LinuxMainImageInfo {
                    load_bias: 0,
                    entry_point: 0x401000,
                    brk_base: 0x500000,
                    program_headers: None,
                    tls_image: None,
                });

                let runtime = LinuxRuntime::new(
                    process,
                    HostFeatures::default(),
                    TranslationOptions::default(),
                    EngineConfig::default(),
                    CodeHeapConfig::default(),
                );
                let program = LinuxInvocation::new(
                    b"/guest-bin",
                    [b"guest-bin".as_slice()],
                    [b"KEY=VALUE".as_slice()],
                );

                let main_thread = runtime
                    .new_main_thread(&program)
                    .unwrap_or_else(|err| panic!("main thread creation failed: {err}"));

                assert_eq!(
                    main_thread.guest_context().gpr[runtime::context::Gpr::Rsp.index()],
                    main_thread.stack().initial_rsp
                );
                assert_eq!(main_thread.guest_context().rip, 0x401000);
                assert_eq!(
                    runtime.backend().translation_options().tso_mode,
                    TsoMode::AcqRel
                );
            })
            .unwrap_or_else(|err| panic!("test thread spawn failed: {err}"))
            .join()
            .unwrap_or_else(|payload| panic!("test thread panicked: {payload:?}"));
    }

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[test]
    fn conditional_fastlink_to_syscall_target_survives_runner_path() {
        let _guard = main_thread_test_lock()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
                    .unwrap_or_else(|err| panic!("process creation failed: {err}"));

                let source_rip = 0x4a00_0000_u64;
                let taken_rip = source_rip + 0x80;
                let fallthrough_rip = source_rip + 0x100;

                let source = [
                    0xBF, 0xFF, 0xFE, 0xFF, 0x6F, // mov edi, 0x6ffffeff
                    0x48, 0x29, 0xC7, // sub rdi, rax
                    0x48, 0x83, 0xFF, 0x0A, // cmp rdi, 0xa
                    0x0F, 0x87, 0x6E, 0x00, 0x00, 0x00, // ja taken_rip
                ];
                let syscall_target = [
                    0x31, 0xFF, // xor edi, edi
                    0xBE, 0x00, 0x10, 0x00, 0x00, // mov esi, 0x1000
                    0xBA, 0x03, 0x00, 0x00, 0x00, // mov edx, 3
                    0x41, 0xBA, 0x22, 0x00, 0x00, 0x00, // mov r10d, 0x22
                    0x49, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF, // mov r8, -1
                    0x45, 0x31, 0xC9, // xor r9d, r9d
                    0xB8, 0x09, 0x00, 0x00, 0x00, // mov eax, 9
                    0x0F, 0x05, // syscall
                    0xF4, // hlt
                ];

                process
                    .map_anonymous(
                        Some(source_rip),
                        0x3000,
                        MappingPerms::READ | MappingPerms::WRITE | MappingPerms::EXEC,
                        Some("test-code".to_owned()),
                    )
                    .unwrap_or_else(|err| panic!("map code failed: {err}"));

                for (addr, bytes) in [
                    (source_rip, source.as_slice()),
                    (taken_rip, syscall_target.as_slice()),
                    (fallthrough_rip, syscall_target.as_slice()),
                ] {
                    process
                        .write_memory(addr, bytes)
                        .unwrap_or_else(|err| panic!("write code failed at {addr:#x}: {err}"));
                }

                process.set_startup_entry_point(Some(source_rip));
                process.set_main_image_info(LinuxMainImageInfo {
                    load_bias: 0,
                    entry_point: source_rip,
                    brk_base: 0x500000,
                    program_headers: None,
                    tls_image: None,
                });

                let runtime = LinuxRuntime::new(
                    process.clone(),
                    HostFeatures::default(),
                    TranslationOptions::default(),
                    EngineConfig::default(),
                    CodeHeapConfig::default(),
                );

                for rip in [taken_rip, fallthrough_rip] {
                    runtime
                        .engine()
                        .resolve_block(CompileRequest::new(rip))
                        .unwrap_or_else(|err| panic!("precompile target {rip:#x} failed: {err:?}"));
                }

                let program = LinuxInvocation::new(
                    b"/guest-bin",
                    [b"guest-bin".as_slice()],
                    [b"KEY=VALUE".as_slice()],
                );

                let mut main_thread = runtime
                    .new_main_thread(&program)
                    .unwrap_or_else(|err| panic!("main thread creation failed: {err}"));
                main_thread.guest_context_mut().gpr[runtime::context::Gpr::Rax.index()] = 0xE;
                let state = main_thread
                    .run_until_block()
                    .unwrap_or_else(|err| panic!("run_until_block failed: {err:?}"));
                assert!(
                    matches!(state, LinuxRunState::Fault(_)),
                    "expected trap after syscall target, got {state:?}"
                );
            })
            .unwrap_or_else(|err| panic!("spawn runtime test thread failed: {err}"))
            .join()
            .unwrap_or_else(|payload| panic!("runtime test thread panicked: {payload:?}"));
    }

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[test]
    fn conditional_fastlink_syscall_loop_survives_runner_path() {
        let _guard = main_thread_test_lock()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
                    .unwrap_or_else(|err| panic!("process creation failed: {err}"));

                let source_rip = process
                    .map_anonymous(
                        None,
                        0x3000,
                        MappingPerms::READ | MappingPerms::WRITE | MappingPerms::EXEC,
                        Some("test-cond-loop".to_owned()),
                    )
                    .unwrap_or_else(|err| panic!("map code failed: {err}"));
                let fallthrough_rip = source_rip + 10;
                let taken_rip = source_rip + 0x80;
                let done_rip = source_rip + 0x180;

                fn near_disp32(from_next_rip: u64, target_rip: u64) -> [u8; 4] {
                    (((target_rip as i64) - (from_next_rip as i64)) as i32).to_le_bytes()
                }

                let mut source = Vec::from([
                    0x48, 0x83, 0xF8, 0x0A, // cmp rax, 0xa
                    0x0F, 0x87, // ja taken_rip
                ]);
                source.extend_from_slice(&near_disp32(source_rip + 10, taken_rip));

                let mut fallthrough = Vec::from([
                    0x49, 0xFF, 0xCC, // dec r12
                    0x0F, 0x84, // jz done_rip
                ]);
                fallthrough.extend_from_slice(&near_disp32(fallthrough_rip + 9, done_rip));
                fallthrough.extend_from_slice(&[
                    0x31, 0xFF, // xor edi, edi
                    0xBE, 0x00, 0x10, 0x00, 0x00, // mov esi, 0x1000
                    0xBA, 0x03, 0x00, 0x00, 0x00, // mov edx, 3
                    0x41, 0xBA, 0x22, 0x00, 0x00, 0x00, // mov r10d, 0x22
                    0x49, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF, // mov r8, -1
                    0x45, 0x31, 0xC9, // xor r9d, r9d
                    0xB8, 0x09, 0x00, 0x00, 0x00, // mov eax, 9
                    0x0F, 0x05, // syscall
                    0xB8, 0x20, 0x00, 0x00, 0x00, // mov eax, 0x20
                    0xE9, // jmp source
                ]);
                let fallthrough_jmp_off = fallthrough_rip + fallthrough.len() as u64 + 4;
                fallthrough.extend_from_slice(&near_disp32(fallthrough_jmp_off, source_rip));

                let mut taken = Vec::from([
                    0x49, 0xFF, 0xCC, // dec r12
                    0x0F, 0x84, // jz done_rip
                ]);
                taken.extend_from_slice(&near_disp32(taken_rip + 9, done_rip));
                taken.extend_from_slice(&[
                    0x31, 0xFF, // xor edi, edi
                    0xBE, 0x00, 0x10, 0x00, 0x00, // mov esi, 0x1000
                    0xBA, 0x03, 0x00, 0x00, 0x00, // mov edx, 3
                    0x41, 0xBA, 0x22, 0x00, 0x00, 0x00, // mov r10d, 0x22
                    0x49, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF, // mov r8, -1
                    0x45, 0x31, 0xC9, // xor r9d, r9d
                    0xB8, 0x09, 0x00, 0x00, 0x00, // mov eax, 9
                    0x0F, 0x05, // syscall
                    0x31, 0xC0, // xor eax, eax
                    0xE9, // jmp source
                ]);
                let taken_jmp_off = taken_rip + taken.len() as u64 + 4;
                taken.extend_from_slice(&near_disp32(taken_jmp_off, source_rip));

                for (addr, bytes) in [
                    (source_rip, source.as_slice()),
                    (fallthrough_rip, fallthrough.as_slice()),
                    (taken_rip, taken.as_slice()),
                    (done_rip, &[0xF4][..]),
                ] {
                    process
                        .write_memory(addr, bytes)
                        .unwrap_or_else(|err| panic!("write code failed at {addr:#x}: {err}"));
                }

                process.set_startup_entry_point(Some(source_rip));
                process.set_main_image_info(LinuxMainImageInfo {
                    load_bias: 0,
                    entry_point: source_rip,
                    brk_base: 0x500000,
                    program_headers: None,
                    tls_image: None,
                });

                let runtime = LinuxRuntime::new(
                    process.clone(),
                    HostFeatures::default(),
                    TranslationOptions::default(),
                    EngineConfig::default(),
                    CodeHeapConfig::default(),
                );

                for rip in [taken_rip, fallthrough_rip] {
                    runtime
                        .engine()
                        .resolve_block(CompileRequest::new(rip))
                        .unwrap_or_else(|err| panic!("precompile target {rip:#x} failed: {err:?}"));
                }

                let program = LinuxInvocation::new(
                    b"/guest-bin",
                    [b"guest-bin".as_slice()],
                    [b"KEY=VALUE".as_slice()],
                );

                let mut main_thread = runtime
                    .new_main_thread(&program)
                    .unwrap_or_else(|err| panic!("main thread creation failed: {err}"));
                main_thread.guest_context_mut().gpr[runtime::context::Gpr::Rax.index()] = 0xE;
                main_thread.guest_context_mut().gpr[runtime::context::Gpr::R12.index()] = 4;
                let state = main_thread
                    .run_until_block()
                    .unwrap_or_else(|err| panic!("run_until_block failed: {err:?}"));
                assert!(
                    matches!(state, LinuxRunState::Fault(_)),
                    "expected hlt trap after syscall loop, got {state:?}"
                );
                assert_eq!(main_thread.guest_context().rip, done_rip);
            })
            .unwrap_or_else(|err| panic!("spawn runtime loop test thread failed: {err}"))
            .join()
            .unwrap_or_else(|payload| panic!("runtime loop test thread panicked: {payload:?}"));
    }
}
