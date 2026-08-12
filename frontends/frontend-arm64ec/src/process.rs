use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use backend_aarch64::cpuid::{CpuidTable, cross86_cpuid_helper};
use backend_aarch64::{
    Aarch64Backend, SoftwareInterruptAbi, TranslationOptions, TscClock, TsoMode,
};
use runtime::code::{CodeHeap, CodeHeapConfig};
use runtime::{Engine, EngineConfig};
use spin::{Mutex, Once};

use crate::cpu::{ProcessorInfo, host_features};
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
    code_epoch: CodeEpoch,
    terminating: AtomicBool,
    threads: Mutex<Vec<ThreadRecord>>,
}

#[repr(C)]
pub(crate) struct CodeEpoch {
    sequence: AtomicU64,
    active_events: AtomicU64,
}

impl CodeEpoch {
    const fn new() -> Self {
        Self {
            sequence: AtomicU64::new(0),
            active_events: AtomicU64::new(0),
        }
    }

    fn begin(&self) {
        self.active_events.fetch_add(1, Ordering::AcqRel);
        self.sequence.fetch_add(1, Ordering::Release);
    }

    fn end(&self) {
        let previous = self.active_events.fetch_sub(1, Ordering::Release);
        debug_assert!(previous != 0);
    }

    pub(crate) fn snapshot(&self) -> Option<u64> {
        if self.active_events.load(Ordering::Acquire) != 0 {
            return None;
        }
        let sequence = self.sequence.load(Ordering::Acquire);
        (self.active_events.load(Ordering::Acquire) == 0).then_some(sequence)
    }
}

const _: () = {
    use core::mem::offset_of;

    assert!(offset_of!(CodeEpoch, sequence) == 0);
    assert!(offset_of!(CodeEpoch, active_events) == 8);
};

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
        let backend = Arc::new(Aarch64Backend::new(
            features,
            translation_options(),
            platform,
        ));
        let code_heap = CodeHeap::new(CodeHeapConfig::default(), platform);
        let mut engine = Engine::new(
            Arc::clone(&backend),
            Arm64EcFrontend,
            EngineConfig::default().with_smc_platform(ntdll::smc_platform()),
            code_heap,
        );
        engine.set_cpuid_helper(cross86_cpuid_helper);
        let cpuid = CpuidTable::new(features, 1, TscClock::raw());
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
            code_epoch: CodeEpoch::new(),
            terminating: AtomicBool::new(false),
            threads: Mutex::new(Vec::new()),
        }
    })
}

pub fn get() -> Option<&'static Process> {
    PROCESS.get()
}

impl Process {
    pub(crate) const fn code_epoch(&self) -> &CodeEpoch {
        &self.code_epoch
    }

    pub(crate) fn begin_code_event(&self) {
        self.code_epoch.begin();
    }

    pub(crate) fn end_code_event(&self) {
        self.code_epoch.end();
    }

    pub(crate) fn invalidate_code(&self, start: u64, end: u64) -> usize {
        self.begin_code_event();
        crate::memory::invalidate_code_range_cache(Some((start, end)));
        let removed = self.engine.invalidate_guest_range(start, end);
        self.end_code_event();
        removed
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
        self.begin_code_event();
        self.engine.invalidate_all();
        self.end_code_event();
        let handler = self.continue_handler.swap(0, Ordering::AcqRel);
        crate::exception::remove_continue_handler(handler);
    }
}

fn translation_options() -> TranslationOptions {
    let mut options = TranslationOptions {
        interrupt_polling: true,
        software_interrupt_abi: SoftwareInterruptAbi::Windows,
        ..TranslationOptions::default()
    };
    if ntdll::enable_hardware_tso() {
        options.tso_mode = TsoMode::Relaxed;
    }
    options
}
