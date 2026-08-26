use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use backend_aarch64::cpuid::{CpuidTable, cross86_cpuid_helper};
use backend_aarch64::{
    Aarch64Backend, SoftwareInterruptAbi, StringFaultSemantics, TranslationOptions, TscClock,
    TsoMode,
};
use runtime::code::{BlockBudget, CodeHeap, CodeHeapConfig};
use runtime::{Engine, EngineConfig};
use spin::{Mutex, Once};

use crate::cpu::{ProcessorInfo, host_features};
use crate::deferred_invalidation::{
    InvalidationKind, PendingInvalidationAction, PendingInvalidations,
};
use crate::memory::Arm64EcFrontend;
use crate::ntdll;

const CROSS86_PERF_MAP_ENV: [u16; 16] = [
    b'C' as u16,
    b'R' as u16,
    b'O' as u16,
    b'S' as u16,
    b'S' as u16,
    b'8' as u16,
    b'6' as u16,
    b'_' as u16,
    b'P' as u16,
    b'E' as u16,
    b'R' as u16,
    b'F' as u16,
    b'_' as u16,
    b'M' as u16,
    b'A' as u16,
    b'P' as u16,
];
const CROSS86_TRANSFER_LOG_ENV: [u16; 20] = [
    b'C' as u16,
    b'R' as u16,
    b'O' as u16,
    b'S' as u16,
    b'S' as u16,
    b'8' as u16,
    b'6' as u16,
    b'_' as u16,
    b'T' as u16,
    b'R' as u16,
    b'A' as u16,
    b'N' as u16,
    b'S' as u16,
    b'F' as u16,
    b'E' as u16,
    b'R' as u16,
    b'_' as u16,
    b'L' as u16,
    b'O' as u16,
    b'G' as u16,
];
const ARM64EC_WINE_INITIAL_CODE_HEAP_REGION_BYTES: usize = 4 * 1024 * 1024;
const ARM64EC_WINE_MAX_CODE_HEAP_REGION_BYTES: usize = 64 * 1024 * 1024;
const ARM64EC_WINE_MAX_CACHED_UNITS: usize = 256 * 1024;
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
        let features = host_features();
        let platform = ntdll::code_heap_platform();
        let is_wine = ntdll::uses_wine_synchronous_notifications();
        let options = translation_options(is_wine);
        let perf_map = ntdll::environment_variable_is_one(&CROSS86_PERF_MAP_ENV);
        let transfer_log = ntdll::environment_variable_is_one(&CROSS86_TRANSFER_LOG_ENV);
        let mut backend = Aarch64Backend::new(features, options, platform);
        if (perf_map || transfer_log)
            && let Some(observer) = crate::perf_map::initialize(perf_map, transfer_log)
        {
            backend = backend.with_compile_observer(observer);
        }
        let backend = Arc::new(backend);
        let code_heap = CodeHeap::new(code_heap_config_for_platform(is_wine), platform);
        let engine_config = EngineConfig::default()
            .with_block_budget(block_budget_for_platform(is_wine))
            .with_max_cached_units(max_cached_units_for_platform(is_wine))
            .with_smc_platform(ntdll::smc_platform());
        let mut engine = Engine::new(
            Arc::clone(&backend),
            Arm64EcFrontend,
            engine_config,
            code_heap,
        );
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
            continue_handler: AtomicUsize::new(continue_handler),
            pending_invalidations: PendingInvalidations::new(),
            terminating: AtomicBool::new(false),
            threads: Mutex::new(Vec::new()),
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

    pub(crate) fn defer_engine_invalidation(&self, start: u64, end: u64) {
        self.pending_invalidations
            .record_range(start, end, InvalidationKind::Engine);
    }

    pub(crate) fn defer_all_invalidation(&self) {
        self.pending_invalidations.record_all();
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
                        crate::memory::invalidate_code_range_cache(Some((range.start, range.end)));
                    }
                    if range.kind.reusable() {
                        self.engine
                            .invalidate_guest_range_reusable(range.start, range.end);
                    } else {
                        self.engine.invalidate_guest_range(range.start, range.end);
                    }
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

const fn max_cached_units_for_platform(is_wine: bool) -> Option<usize> {
    if is_wine {
        Some(ARM64EC_WINE_MAX_CACHED_UNITS)
    } else {
        None
    }
}

fn translation_options(is_wine: bool) -> TranslationOptions {
    let semantics = semantic_policy_for_platform(is_wine);
    TranslationOptions {
        tso_mode: configured_tso_mode(is_wine),
        tsc: configured_tsc_clock(semantics.scale_small_tsc),
        interrupt_polling: true,
        software_interrupt_abi: SoftwareInterruptAbi::Windows,
        string_fault_semantics: StringFaultSemantics::Windows,
        callret_guard_pages: true,
        dynamic_unaligned_tso_patches: false,
        semantics,
        ..TranslationOptions::default()
    }
}

const fn semantic_policy_for_platform(is_wine: bool) -> backend_aarch64::SemanticPolicy {
    backend_aarch64::SemanticPolicy {
        deliver_pending_x87_exceptions: false,
        track_x87_exception_status: false,
        // Wine ARM64EC passes native AArch64 pointers through x64 code. Those
        // pointers are host-addressable but need not obey x86-64 canonicality.
        fault_noncanonical_addresses: !is_wine,
        ..backend_aarch64::SemanticPolicy::precise()
    }
}

fn configured_tso_mode(is_wine: bool) -> TsoMode {
    // Native Windows owns the process memory model. Wine exposes an explicit
    // negotiation API, so relaxed accesses are valid only when it succeeds.
    let hardware_tso = is_wine && ntdll::enable_wine_hardware_tso();
    tso_mode_for_platform(is_wine, hardware_tso)
}

const fn tso_mode_for_platform(is_wine: bool, hardware_tso: bool) -> TsoMode {
    if is_wine && !hardware_tso {
        TsoMode::AcqRel
    } else {
        TsoMode::Relaxed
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
    use backend_aarch64::TsoMode;
    use runtime::code::{BlockBudget, CodeHeapConfig};

    use super::{
        ARM64EC_WINE_INITIAL_CODE_HEAP_REGION_BYTES, ARM64EC_WINE_MAX_CODE_HEAP_REGION_BYTES,
        block_budget_for_platform, code_heap_config_for_platform, semantic_policy_for_platform,
        tso_mode_for_platform,
    };

    #[test]
    fn wine_requires_tso_emulation_without_host_support() {
        assert_eq!(tso_mode_for_platform(true, false), TsoMode::AcqRel);
    }

    #[test]
    fn hardware_tso_keeps_relaxed_memory_operations() {
        assert_eq!(tso_mode_for_platform(true, true), TsoMode::Relaxed);
    }

    #[test]
    fn native_windows_uses_its_process_memory_model() {
        assert_eq!(tso_mode_for_platform(false, false), TsoMode::Relaxed);
    }

    #[test]
    fn wine_accepts_host_addressable_hybrid_pointers() {
        assert!(!semantic_policy_for_platform(true).fault_noncanonical_addresses);
        assert!(semantic_policy_for_platform(false).fault_noncanonical_addresses);
    }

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
