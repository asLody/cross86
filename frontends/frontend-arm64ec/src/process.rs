use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use backend_aarch64::cpuid::{CpuidTable, cross86_cpuid_helper};
use backend_aarch64::{
    Aarch64Backend, HostFeatures, SoftwareInterruptAbi, StringFaultSemantics, TranslationOptions,
    TscClock,
};
use runtime::code::{BlockBudget, CodeHeap, CodeHeapConfig};
use runtime::compile::TranslationContext;
use runtime::frontend::GuestMode;
use runtime::{Engine, EngineConfig};
use spin::{Mutex, Once};
use translator_config::{
    ConfigResolver, ProcessConfig, ProcessConfigPatch, ProgramDescriptor, ProgramPlatform,
};

use crate::cpu::{ProcessorInfo, host_features};
use crate::deferred_invalidation::{
    InvalidationKind, MetadataUpdateKind, PendingInvalidationAction, PendingInvalidations,
};
use crate::memory::Arm64EcFrontend;
use crate::{config_file, failure, ntdll};

const ARM64EC_WINE_INITIAL_CODE_HEAP_REGION_BYTES: usize = 4 * 1024 * 1024;
const ARM64EC_WINE_MAX_CODE_HEAP_REGION_BYTES: usize = 64 * 1024 * 1024;
const ARM64EC_WINE_BLOCK_BUDGET: BlockBudget = BlockBudget {
    instruction_limit: 256,
    block_limit: 64,
};

pub type Backend = Arc<Aarch64Backend>;
pub type ProcessEngine = Engine<Backend, Arm64EcFrontend>;

pub struct Process {
    pub backend: Backend,
    pub engine: ProcessEngine,
    pub cpuid: CpuidTable,
    pub processor_info: ProcessorInfo,
    pub exception_dispatcher: usize,
    pub telemetry_enabled: bool,
    /// Translated code omits ordering barriers and relies on hardware TSO.
    /// Darwin enables TSO per thread, so every guest thread must enable it.
    pub hardware_tso: bool,
    continue_handler: AtomicUsize,
    pending_invalidations: PendingInvalidations,
    terminating: AtomicBool,
    threads: Mutex<Vec<ThreadRecord>>,
}

#[derive(Copy, Clone)]
struct ThreadRecord {
    id: usize,
    state: usize,
}

pub enum ThreadRemoval {
    Missing,
    Removed,
    StateMismatch,
}

static PROCESS: Once<Process> = Once::new();

pub fn initialize() -> &'static Process {
    PROCESS.call_once(|| {
        let platform = ntdll::code_heap_platform();
        let is_wine = ntdll::uses_wine_synchronous_notifications();
        let features = host_features(is_wine);
        crate::sha256::set_hardware_sha2(features.contains(HostFeatures::SHA));
        let resolved =
            resolve_process_config(is_wine).unwrap_or_else(|error| failure::configuration(&error));
        let config = resolved.config;
        let options = config.translation;
        if is_wine && !options.use_hardware_tso {
            ntdll::set_unix_env_if_unset(c"tu_override_uncached_as_cache_coherent", c"true");
        }
        let perf_map = config.diagnostics.perf_map;
        let transfer_log = config.diagnostics.transfer_log;
        let mut backend = Aarch64Backend::new(features, options, platform);
        if (perf_map || transfer_log)
            && let Some(observer) = crate::perf_map::initialize(perf_map, transfer_log)
        {
            backend = backend.with_compile_observer(observer);
        }
        let backend = Arc::new(backend);
        let artifact_cache = config
            .shared_code_cache
            .then(|| backend.cache_namespace(GuestMode::X86_64, TranslationContext::BASELINE))
            .flatten()
            .and_then(|_| crate::cache_service::connect(Arc::clone(&backend)));
        let code_heap = CodeHeap::new(config.code_heap, platform);
        let mut engine = Engine::new(
            Arc::clone(&backend),
            Arm64EcFrontend,
            config.engine,
            code_heap,
        );
        if let Some(cache) = artifact_cache {
            engine = engine.with_artifact_cache(Arc::new(cache));
        }
        engine.set_cpuid_helper(cross86_cpuid_helper);
        let cpuid = CpuidTable::new(features, 1, options.tsc);
        let processor_info = ProcessorInfo::from_cpuid(&cpuid);
        let exception_dispatcher =
            crate::call_checker::native_ntdll_export(b"KiUserExceptionDispatcher").unwrap_or(0);
        let continue_handler = crate::exception::install_continue_handler();
        Process {
            backend,
            engine,
            cpuid,
            processor_info,
            exception_dispatcher,
            telemetry_enabled: config.diagnostics.telemetry,
            hardware_tso: options.use_hardware_tso,
            continue_handler: AtomicUsize::new(continue_handler),
            pending_invalidations: PendingInvalidations::new_process(),
            terminating: AtomicBool::new(false),
            threads: Mutex::new(Vec::with_capacity(256)),
        }
    })
}

pub fn get() -> Option<&'static Process> {
    PROCESS.get()
}

impl Process {
    pub(crate) fn defer_code_invalidation(&self, start: u64, end: u64) {
        self.pending_invalidations
            .record_range(start, end, InvalidationKind::Code);
    }

    pub(crate) fn defer_code_invalidation_reusable(&self, start: u64, end: u64) {
        self.pending_invalidations
            .record_range(start, end, InvalidationKind::ReusableCode);
    }

    pub(crate) fn defer_code_invalidation_reusable_preserving_images(&self, start: u64, end: u64) {
        self.pending_invalidations.record_range(
            start,
            end,
            InvalidationKind::ReusableCodePreservingImages,
        );
    }

    pub(crate) fn defer_engine_invalidation(&self, start: u64, end: u64) {
        self.pending_invalidations
            .record_range(start, end, InvalidationKind::Engine);
    }

    pub(crate) fn defer_all_invalidation(&self) {
        self.pending_invalidations.record_all();
    }

    pub(crate) fn defer_metadata_update(&self, start: u64, end: u64, kind: MetadataUpdateKind) {
        self.pending_invalidations.record_metadata(start, end, kind);
    }

    pub(crate) fn defer_all_metadata_updates(&self, kind: MetadataUpdateKind) {
        self.pending_invalidations.record_all_metadata(kind);
    }

    pub(crate) fn process_pending_invalidations(&self) {
        self.pending_invalidations.drain(|action| match action {
            PendingInvalidationAction::All => {
                crate::memory::invalidate_code_range_cache(None);
                self.engine.invalidate_all();
            }
            PendingInvalidationAction::Ranges(ranges) => {
                for range in ranges {
                    if range.kind.invalidates_frontend_cache() {
                        if range.kind.invalidates_image_identity() {
                            crate::memory::invalidate_code_range_cache(Some((
                                range.start,
                                range.end,
                            )));
                        } else {
                            crate::memory::invalidate_code_range_cache_preserving_images(Some((
                                range.start,
                                range.end,
                            )));
                        }
                    }
                    if range.kind.reusable() {
                        self.engine
                            .invalidate_guest_range_reusable(range.start, range.end);
                    } else {
                        self.engine.invalidate_guest_range(range.start, range.end);
                    }
                }
            }
            PendingInvalidationAction::MetadataAll(kind) => {
                self.apply_metadata_update(kind, None);
            }
            PendingInvalidationAction::MetadataUpdates(updates) => {
                for update in updates {
                    self.apply_metadata_update(
                        update.kind,
                        Some(crate::volatile_metadata::AddressRange {
                            start: update.start,
                            end: update.end,
                        }),
                    );
                }
            }
        });
    }

    pub(crate) fn invalidate_code(&self, start: u64, end: u64) -> usize {
        crate::memory::invalidate_code_range_cache(Some((start, end)));
        self.engine.invalidate_guest_range(start, end)
    }

    pub(crate) fn invalidate_code_reusable(&self, start: u64, end: u64) -> usize {
        crate::memory::invalidate_code_range_cache(Some((start, end)));
        self.engine.invalidate_guest_range_reusable(start, end)
    }

    pub(crate) fn invalidate_code_reusable_preserving_images(&self, start: u64, end: u64) -> usize {
        crate::memory::invalidate_code_range_cache_preserving_images(Some((start, end)));
        self.engine.invalidate_guest_range_reusable(start, end)
    }

    pub fn register_thread(&self, id: usize, state: *mut core::ffi::c_void) -> bool {
        let mut threads = self.threads.lock();
        if self.terminating.load(Ordering::Acquire) || threads.iter().any(|thread| thread.id == id)
        {
            return false;
        }
        threads.push(ThreadRecord {
            id,
            state: state as usize,
        });
        true
    }

    pub fn remove_thread(&self, id: usize, state: *mut core::ffi::c_void) -> ThreadRemoval {
        let mut threads = self.threads.lock();
        let Some(index) = threads.iter().position(|thread| thread.id == id) else {
            return ThreadRemoval::Missing;
        };
        if threads[index].state != state as usize {
            return ThreadRemoval::StateMismatch;
        }
        threads.swap_remove(index);
        ThreadRemoval::Removed
    }

    pub fn begin_termination(&self) {
        let _threads = self.threads.lock();
        self.terminating.store(true, Ordering::Release);
    }

    pub fn finish_termination(&self) {
        self.begin_termination();
        self.engine.invalidate_all();
        let handler = self.continue_handler.swap(0, Ordering::AcqRel);
        crate::exception::remove_continue_handler(handler);
    }
    fn apply_metadata_update(
        &self,
        kind: MetadataUpdateKind,
        range: Option<crate::volatile_metadata::AddressRange>,
    ) {
        match kind {
            MetadataUpdateKind::Remove => crate::volatile_metadata::remove_mapping(range),
            MetadataUpdateKind::Poison => {
                for mapping in crate::volatile_metadata::poison(range) {
                    self.invalidate_code_reusable(mapping.start, mapping.end);
                }
            }
        }
    }
}

fn code_heap_config_for_platform(is_wine: bool) -> CodeHeapConfig {
    if is_wine {
        // Wine tracks committed executable-code VADs in the same address-space
        // queries guest runtimes use for VirtualQuery. Start small to avoid
        // overcommitting tiny programs, then grow slabs so large games do not
        // create thousands of code VADs during cold-start compilation.
        CodeHeapConfig {
            initial_capacity_bytes: ARM64EC_WINE_INITIAL_CODE_HEAP_REGION_BYTES,
            max_capacity_bytes: ARM64EC_WINE_MAX_CODE_HEAP_REGION_BYTES,
            entry_align_bytes: CodeHeapConfig::default().entry_align_bytes,
        }
    } else {
        CodeHeapConfig::default()
    }
}

const fn block_budget_for_platform(is_wine: bool) -> BlockBudget {
    if is_wine {
        ARM64EC_WINE_BLOCK_BUDGET
    } else {
        BlockBudget::DEFAULT
    }
}

fn resolve_process_config(
    is_wine: bool,
) -> Result<translator_config::ResolvedProcessConfig, String> {
    let base = platform_process_config(is_wine);
    let path = ntdll::main_module_path()
        .ok_or_else(|| String::from("failed to identify the process main module"))?;
    let mut program = ProgramDescriptor::from_path(
        String::from_utf16_lossy(&path),
        if is_wine {
            ProgramPlatform::Wine
        } else {
            ProgramPlatform::Windows
        },
    );
    if let Some(steam_app_id) = ntdll::environment_variable_ascii(b"SteamAppId") {
        program = program.with_steam_app_id(String::from_utf16_lossy(&steam_app_id));
    }

    let mut resolver = ConfigResolver::new(base);
    for layer in config_file::load()? {
        resolver
            .push_document(layer.source, layer.document)
            .map_err(|error| error.to_string())?;
    }
    let mut environment = ProcessConfigPatch::default();
    environment.diagnostics.perf_map =
        ntdll::environment_variable_is_one_ascii(b"CROSS86_PERF_MAP").then_some(true);
    environment.diagnostics.transfer_log =
        ntdll::environment_variable_is_one_ascii(b"CROSS86_TRANSFER_LOG").then_some(true);
    environment.diagnostics.telemetry =
        ntdll::environment_variable_is_one_ascii(b"CROSS86_TELEMETRY").then_some(true);
    let mut resolved = resolver
        .resolve(
            &program,
            config_file::forced_profile()?.as_deref(),
            &[("environment", &environment)],
        )
        .map_err(|error| error.to_string())?;
    if resolved.config.diagnostics.dump_compiles
        || resolved.config.diagnostics.compile_stats
        || resolved.config.diagnostics.jit_map
        || resolved.config.diagnostics.translation_trace.is_some()
    {
        return Err("selected diagnostics are not supported by the ARM64EC frontend".into());
    }
    resolved.config.translation.tsc = configured_tsc_clock(resolved.config.scale_small_tsc);
    let hardware_tso = resolved.config.translation.use_hardware_tso && ntdll::enable_hardware_tso();
    resolved.config.translation = resolved
        .config
        .translation
        .with_hardware_tso_enabled(hardware_tso);
    resolved.config.engine = resolved
        .config
        .engine
        .with_smc_platform(ntdll::smc_platform());
    Ok(resolved)
}

fn platform_process_config(is_wine: bool) -> ProcessConfig {
    ProcessConfig {
        translation: TranslationOptions {
            vector_tso_mode: backend_aarch64::VectorTsoMode::Relaxed,
            tsc: TscClock::raw(),
            runtime_capabilities: backend_aarch64::RuntimeCapabilities {
                callret_guard_pages: true,
                interrupt_polling: true,
                ..backend_aarch64::RuntimeCapabilities::default()
            },
            guest_abi: backend_aarch64::GuestAbiOptions {
                software_interrupt: SoftwareInterruptAbi::Windows,
                string_faults: StringFaultSemantics::Windows,
            },
            ..TranslationOptions::default()
        },
        engine: EngineConfig::default().with_block_budget(block_budget_for_platform(is_wine)),
        code_heap: code_heap_config_for_platform(is_wine),
        ..ProcessConfig::default()
    }
}

fn configured_tsc_clock(scale_small: bool) -> TscClock {
    let counter_hz = read_host_counter_hz();
    if scale_small {
        TscClock::scaled_minimum(counter_hz, TscClock::DEFAULT_GUEST_HZ)
    } else {
        TscClock::calibrated(counter_hz, counter_hz)
    }
}

#[inline]
fn read_host_counter_hz() -> u32 {
    let value: u64;
    unsafe {
        core::arch::asm!(
            "mrs {value}, cntfrq_el0",
            value = out(reg) value,
            options(nomem, nostack, preserves_flags),
        );
    }
    value.min(u32::MAX as u64) as u32
}

#[cfg(test)]
mod tests {
    use backend_aarch64::{SoftwareInterruptAbi, StringFaultSemantics};
    use runtime::code::{BlockBudget, CodeHeapConfig};

    use super::{
        ARM64EC_WINE_INITIAL_CODE_HEAP_REGION_BYTES, ARM64EC_WINE_MAX_CODE_HEAP_REGION_BYTES,
        block_budget_for_platform, code_heap_config_for_platform, platform_process_config,
    };

    #[test]
    fn wine_code_heap_starts_small_and_grows() {
        let config = code_heap_config_for_platform(true);
        assert_eq!(
            config.initial_capacity_bytes,
            ARM64EC_WINE_INITIAL_CODE_HEAP_REGION_BYTES
        );
        assert_eq!(
            config.max_capacity_bytes,
            ARM64EC_WINE_MAX_CODE_HEAP_REGION_BYTES
        );
    }

    #[test]
    fn native_windows_keeps_default_code_heap_regions() {
        assert_eq!(
            code_heap_config_for_platform(false),
            CodeHeapConfig::default()
        );
    }

    #[test]
    fn platform_base_owns_abi_and_runtime_capabilities() {
        let config = platform_process_config(true);
        assert_eq!(
            config.translation.guest_abi.software_interrupt,
            SoftwareInterruptAbi::Windows
        );
        assert_eq!(
            config.translation.guest_abi.string_faults,
            StringFaultSemantics::Windows
        );
        assert!(config.translation.runtime_capabilities.callret_guard_pages);
        assert!(config.translation.runtime_capabilities.interrupt_polling);
    }

    #[test]
    fn wine_uses_bounded_cold_translation_units() {
        assert_eq!(
            block_budget_for_platform(true),
            BlockBudget {
                instruction_limit: 256,
                block_limit: 64,
            }
        );
        assert_eq!(block_budget_for_platform(false), BlockBudget::DEFAULT);
    }
}
