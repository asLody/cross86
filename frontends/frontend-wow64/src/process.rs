use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use backend_aarch64::Aarch64Backend;
use backend_aarch64::cpuid::CpuidTable;
use runtime::Engine;
use runtime::code::CodeHeap;
use runtime::frontend::{CacheDomain, EnvironmentId, GuestMode};
use spin::{Mutex, Once};

use crate::bnet::BnetForceX86;
use crate::cpu::{ProcessorInfo, host_features};
use crate::memory::Wow64Frontend;
use crate::ntdll;
use crate::thread::{ThreadControl, ThreadState};

pub type Backend = Arc<Aarch64Backend>;
pub type ProcessEngine = Engine<Backend, Wow64Frontend>;

pub struct Process {
    pub backend: Backend,
    pub engine: ProcessEngine,
    pub cpuid: CpuidTable,
    pub processor_info: ProcessorInfo,
    pub syscall_bop: u64,
    pub unix_bop: u64,
    pub query_virtual_memory_id: Option<u32>,
    pub unix_dispatcher: Option<unsafe extern "C" fn(u64, u32, *mut core::ffi::c_void) -> u64>,
    pub bnet_force_x86: BnetForceX86,
    terminating: AtomicBool,
    threads: Mutex<Vec<ThreadRecord>>,
}

struct ThreadRecord {
    id: usize,
    control: Arc<ThreadControl>,
    state: usize,
}

static PROCESS: Once<Process> = Once::new();

pub fn initialize() -> &'static Process {
    PROCESS.call_once(|| {
        let features = host_features();
        let platform = ntdll::code_heap_platform();
        let resolved = crate::config::resolve().unwrap_or_else(|error| {
            ntdll::debug_print(&alloc::format!("WOW64 configuration error: {error}"));
            ntdll::terminate_process(0xe086_0001)
        });
        let config = resolved.config;
        let options = config.translation;
        if ntdll::unix_call_dispatcher().is_some() && !options.use_hardware_tso {
            ntdll::set_unix_env_if_unset(c"tu_override_uncached_as_cache_coherent", c"true");
        }
        let backend = Arc::new(Aarch64Backend::new(features, options, platform));
        let code_heap = CodeHeap::new(config.code_heap, platform);
        let domain = CacheDomain::new(EnvironmentId::from_tag(*b"WOW4"), GuestMode::X86, 0, 0);
        let engine = Engine::new(
            Arc::clone(&backend),
            Wow64Frontend,
            config.engine.with_domain(domain),
            code_heap,
        );

        let bop = ntdll::allocate_bop()
            .unwrap_or_else(|| panic!("WoW64 could not allocate its low-address syscall bridge"));
        unsafe {
            (bop as *mut u32).write_unaligned(0x2ecd_2ecd);
        }
        ntdll::flush_instruction_cache(bop, 4);

        let cpuid = CpuidTable::new_with_overrides(features, config.guest_features, 1, options.tsc);
        let processor_info = ProcessorInfo::from_cpuid(&cpuid);
        let bnet_force_x86 = BnetForceX86::initialize();
        Process {
            backend,
            engine,
            cpuid,
            processor_info,
            syscall_bop: bop as u64,
            unix_bop: bop as u64 + 2,
            query_virtual_memory_id: crate::bnet::resolve_x86_syscall_id(
                ntdll::ntdll_x86_module(),
                c"NtQueryVirtualMemory",
            ),
            unix_dispatcher: ntdll::unix_call_dispatcher(),
            bnet_force_x86,
            terminating: AtomicBool::new(false),
            threads: Mutex::new(Vec::new()),
        }
    })
}

pub fn get() -> Option<&'static Process> {
    PROCESS.get()
}

impl Process {
    pub fn register_thread(
        &self,
        id: usize,
        control: Arc<ThreadControl>,
        state: *mut ThreadState,
    ) -> bool {
        self.reap_threads();
        let mut threads = self.threads.lock();
        if self.terminating.load(Ordering::Acquire) || threads.iter().any(|thread| thread.id == id)
        {
            return false;
        }
        threads.push(ThreadRecord {
            id,
            control,
            state: state as usize,
        });
        true
    }

    pub fn reap_threads(&self) {
        let mut exited = Vec::new();
        {
            let mut threads = self.threads.lock();
            let mut index = 0;
            while index < threads.len() {
                if threads[index].control.has_exited(0) {
                    exited.push(threads.swap_remove(index));
                } else {
                    index += 1;
                }
            }
        }
        for thread in exited {
            // The native thread object is signaled after its last frame exits.
            unsafe {
                drop(alloc::boxed::Box::from_raw(
                    thread.state as *mut ThreadState,
                ))
            };
        }
    }

    pub fn thread_control(&self, id: usize) -> Option<Arc<ThreadControl>> {
        let threads = self.threads.lock();
        threads
            .iter()
            .find(|thread| thread.id == id)
            .map(|thread| Arc::clone(&thread.control))
    }

    pub fn begin_termination(&self) {
        let _threads = self.threads.lock();
        self.terminating.store(true, Ordering::Release);
    }

    pub fn finish_termination(&self) {
        self.begin_termination();
        self.reap_threads();
        self.engine.invalidate_all();
    }

    #[must_use]
    pub fn accepting_threads(&self) -> bool {
        !self.terminating.load(Ordering::Acquire)
    }
}
