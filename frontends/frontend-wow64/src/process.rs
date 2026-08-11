use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, Ordering};

use backend_aarch64::cpuid::{CpuidTable, cross86_cpuid_helper};
use backend_aarch64::{
    Aarch64Backend, HostFeatures, SoftwareInterruptAbi, TranslationOptions, TscClock, TsoMode,
};
use runtime::code::{CodeHeap, CodeHeapConfig};
use runtime::frontend::{CacheDomain, EnvironmentId, GuestMode};
use runtime::{Engine, EngineConfig};
use spin::Once;

use crate::memory::Wow64Frontend;
use crate::ntdll;

pub type Backend = Arc<Aarch64Backend>;
pub type ProcessEngine = Engine<Backend, Wow64Frontend>;

pub struct Process {
    pub backend: Backend,
    pub engine: ProcessEngine,
    pub cpuid: CpuidTable,
    pub syscall_bop: u64,
    pub unix_bop: u64,
    pub unix_dispatcher: Option<unsafe extern "C" fn(u64, u32, *mut core::ffi::c_void) -> u64>,
    terminating: AtomicBool,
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

        Process {
            backend,
            engine,
            cpuid: CpuidTable::new(features, 1, TscClock::raw()),
            syscall_bop: bop as u64,
            unix_bop: bop as u64 + 2,
            unix_dispatcher: ntdll::unix_call_dispatcher(),
            terminating: AtomicBool::new(false),
        }
    })
}

pub fn get() -> Option<&'static Process> {
    PROCESS.get()
}

impl Process {
    pub fn begin_termination(&self) {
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

fn host_features() -> HostFeatures {
    // WoW64 deliberately exposes a conservative x86 profile. Host instruction
    // selection remains baseline-safe until native feature probing is shared
    // with the other Windows frontend.
    HostFeatures::empty()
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
