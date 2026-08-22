use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use backend_aarch64::cpuid::{CpuidTable, cross86_cpuid_helper};
use backend_aarch64::{
    Aarch64Backend, SoftwareInterruptAbi, StringFaultSemantics, TranslationOptions, TscClock,
    TsoMode,
};
use runtime::code::{CodeHeap, CodeHeapConfig};
use runtime::{Engine, EngineConfig};
use spin::{Mutex, Once};

use crate::cpu::{ProcessorInfo, host_features};
use crate::deferred_invalidation::{
    InvalidationKind, PendingInvalidationAction, PendingInvalidations,
};
use crate::memory::Arm64EcFrontend;
use crate::ntdll;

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
        let options = translation_options();
        let backend = Arc::new(Aarch64Backend::new(features, options, platform));
        let code_heap = CodeHeap::new(CodeHeapConfig::default(), platform);
        let mut engine = Engine::new(
            Arc::clone(&backend),
            Arm64EcFrontend,
            EngineConfig::default().with_smc_platform(ntdll::smc_platform()),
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
        match self.pending_invalidations.take() {
            Some(PendingInvalidationAction::All) => {
                crate::memory::invalidate_code_range_cache(None);
                self.engine.invalidate_all();
            }
            Some(PendingInvalidationAction::Ranges(ranges)) => {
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
            None => {}
        }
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

fn translation_options() -> TranslationOptions {
    let semantics = backend_aarch64::SemanticPolicy {
        deliver_pending_x87_exceptions: false,
        track_x87_exception_status: false,
        ..backend_aarch64::SemanticPolicy::precise()
    };
    TranslationOptions {
        tso_mode: TsoMode::Relaxed,
        tsc: configured_tsc_clock(semantics.scale_small_tsc),
        interrupt_polling: true,
        software_interrupt_abi: SoftwareInterruptAbi::Windows,
        string_fault_semantics: StringFaultSemantics::Windows,
        callret_guard_pages: true,
        semantics,
        ..TranslationOptions::default()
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
