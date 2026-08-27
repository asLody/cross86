use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use backend_aarch64::cpuid::{CpuidTable, cross86_cpuid_helper};
use backend_aarch64::{Aarch64Backend, SoftwareInterruptAbi, TranslationOptions, TscClock};
use runtime::code::{CodeHeap, CodeHeapConfig};
use runtime::frontend::{CacheDomain, EnvironmentId, GuestMode};
use runtime::{Engine, EngineConfig};
use spin::{Mutex, Once};

use crate::cpu::{ProcessorInfo, host_features};
use crate::memory::Wow64Frontend;
use crate::ntdll;
use crate::thread::ThreadControl;

pub type Backend = Arc<Aarch64Backend>;
pub type ProcessEngine = Engine<Backend, Wow64Frontend>;

pub struct Process {
    pub backend: Backend,
    pub engine: ProcessEngine,
    pub cpuid: CpuidTable,
    pub processor_info: ProcessorInfo,
    pub syscall_bop: u64,
    pub unix_bop: u64,
    pub unix_dispatcher: Option<unsafe extern "C" fn(u64, u32, *mut core::ffi::c_void) -> u64>,
    terminating: AtomicBool,
    threads: Mutex<Vec<ThreadRecord>>,
}

struct ThreadRecord {
    id: usize,
    control: Arc<ThreadControl>,
}

static PROCESS: Once<Process> = Once::new();

pub fn initialize() -> &'static Process {
    PROCESS.call_once(|| {
        let features = host_features();
        let platform = ntdll::code_heap_platform();
        let options = translation_options();
        let backend = Arc::new(Aarch64Backend::new(features, options, platform));
        let code_heap = CodeHeap::new(CodeHeapConfig::default(), platform);
        let domain = CacheDomain::new(EnvironmentId::from_tag(*b"WOW4"), GuestMode::X86, 0, 0);
        let mut engine = Engine::new(
            Arc::clone(&backend),
            Wow64Frontend,
            EngineConfig::default()
                .with_domain(domain)
                .with_smc_platform(ntdll::smc_platform()),
            code_heap,
        );
        engine.set_cpuid_helper(cross86_cpuid_helper);

        let bop = ntdll::allocate_bop()
            .unwrap_or_else(|| panic!("WoW64 could not allocate its low-address syscall bridge"));
        unsafe {
            (bop as *mut u32).write_unaligned(0x2ecd_2ecd);
        }
        ntdll::flush_instruction_cache(bop, 4);

        let cpuid = CpuidTable::new(features, 1, TscClock::raw());
        let processor_info = ProcessorInfo::from_cpuid(&cpuid);
        Process {
            backend,
            engine,
            cpuid,
            processor_info,
            syscall_bop: bop as u64,
            unix_bop: bop as u64 + 2,
            unix_dispatcher: ntdll::unix_call_dispatcher(),
            terminating: AtomicBool::new(false),
            threads: Mutex::new(Vec::new()),
        }
    })
}

pub fn get() -> Option<&'static Process> {
    PROCESS.get()
}

impl Process {
    pub fn register_thread(&self, id: usize, control: Arc<ThreadControl>) -> bool {
        let mut threads = self.threads.lock();
        if self.terminating.load(Ordering::Acquire) || threads.iter().any(|thread| thread.id == id)
        {
            return false;
        }
        threads.push(ThreadRecord { id, control });
        true
    }

    pub fn remove_thread(&self, id: usize) {
        let mut threads = self.threads.lock();
        if let Some(index) = threads.iter().position(|thread| thread.id == id) {
            threads.swap_remove(index);
        }
    }

    pub fn with_thread<R>(
        &self,
        id: usize,
        operation: impl FnOnce(&ThreadControl) -> R,
    ) -> Option<R> {
        let threads = self.threads.lock();
        let thread = threads.iter().find(|thread| thread.id == id)?;
        Some(operation(&thread.control))
    }

    pub fn begin_termination(&self) {
        let _threads = self.threads.lock();
        self.terminating.store(true, Ordering::Release);
    }

    pub fn finish_termination(&self) {
        self.begin_termination();
        self.engine.invalidate_all();
    }

    #[must_use]
    pub fn accepting_threads(&self) -> bool {
        !self.terminating.load(Ordering::Acquire)
    }
}

fn translation_options() -> TranslationOptions {
    let options = TranslationOptions {
        runtime_capabilities: backend_aarch64::RuntimeCapabilities {
            dynamic_unaligned_tso_patches: false,
            interrupt_polling: true,
            ..backend_aarch64::RuntimeCapabilities::default()
        },
        guest_abi: backend_aarch64::GuestAbiOptions {
            software_interrupt: SoftwareInterruptAbi::Windows,
            ..backend_aarch64::GuestAbiOptions::default()
        },
        semantics: backend_aarch64::SemanticPolicy::precise(),
        ..TranslationOptions::default()
    };
    let hardware_tso = options.use_hardware_tso && ntdll::enable_hardware_tso();
    options.with_hardware_tso_enabled(hardware_tso)
}
