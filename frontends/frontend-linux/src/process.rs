use alloc::borrow::ToOwned;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::ffi::CString;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp;
use core::sync::atomic::{AtomicU64, Ordering};
use runtime::sync::ParkingMutex;

use runtime::compile::{CodeImage, CodeSource};
use runtime::memory::{ExecutableRange, GuestRange, MemoryPerms};

use runtime::frontend::{Frontend, GuestMode};
use runtime::memory::FrontendMemoryError;

use crate::abi::{self, GuestSigAction};
use crate::elf::{MappedElf, ParsedElf, ParsedElfLayout};
use crate::guest_path::{
    infer_guest_root_prefix_from_host_path, resolve_guest_linux_path_bytes_with_prefix,
};
use crate::host_path;
use crate::hostcalls;
use crate::image_load::{LinuxProcessLoadError, open_image_read_fd, read_image_bytes};
use crate::memory::{
    BrkState, FdMapping, FileIdentity, FileImage, GuestHostSegment, GuestMemoryMap, HostError,
    MappingPerms, MemoryMapError, MemoryOpError, MemoryRegionInfo, MremapFlags,
};
use crate::seccomp::SeccompThreadStateHandle;
use crate::snap::TraceShared;
use crate::stack::AuxvEntry;
use crate::thread::LinuxThread;

const RLIMIT_DATA_RESOURCE: u32 = 2;
const RLIMIT_AS_RESOURCE: u32 = 9;

#[derive(Clone, Debug)]
pub struct LinuxProcess {
    inner: Arc<ParkingMutex<LinuxProcessInner>>,
    debug_interrupt_epoch: Arc<AtomicU64>,
    guest_mode: GuestMode,
    host_page_size: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum GuestMemoryAccessError {
    Unmapped,
    Protection,
}

#[derive(Debug)]
pub(crate) struct DebugBreakpointPause {
    process: LinuxProcess,
    guest_rip: u64,
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct PendingModuleBreakpoint {
    pub module: String,
    pub rva: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ResolvedModuleAddress {
    pub addr: u64,
    pub base: u64,
    pub name: String,
    pub mapping_count: usize,
}

#[derive(Clone, Debug)]
pub struct LinuxFrontend {
    process: LinuxProcess,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct LinuxProgramHeadersInfo {
    pub guest_addr: u64,
    pub entry_size: u64,
    pub entry_count: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct LinuxTlsImageInfo {
    pub guest_addr: u64,
    pub mem_size: u64,
    pub file_size: u64,
    pub align: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct LinuxMainImageInfo {
    pub load_bias: u64,
    pub entry_point: u64,
    pub brk_base: u64,
    pub program_headers: Option<LinuxProgramHeadersInfo>,
    pub tls_image: Option<LinuxTlsImageInfo>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LinuxInterpreterInfo {
    pub path: String,
    pub load_bias: u64,
    pub entry_point: u64,
    pub tls_image: Option<LinuxTlsImageInfo>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LinuxProgramLoadInfo {
    pub program_path: Option<String>,
    pub main_image: LinuxMainImageInfo,
    pub interpreter: Option<LinuxInterpreterInfo>,
    pub startup_entry_point: u64,
}

struct OpenElfImage {
    fd: i32,
    display_path: String,
    layout: ParsedElfLayout,
}

impl Drop for OpenElfImage {
    fn drop(&mut self) {
        hostcalls::close_quietly(self.fd);
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct LinuxThreadRegistryEntry {
    pub robust_list_head: Option<u64>,
    pub robust_list_len: u64,
    pub seccomp: SeccompThreadStateHandle,
}

#[derive(Debug)]
struct LinuxProcessInner {
    main_image: Option<LinuxMainImageInfo>,
    interpreter: Option<LinuxInterpreterInfo>,
    program_path: Option<String>,
    guest_root_prefix: Option<Vec<u8>>,
    loader_env: Vec<Vec<u8>>,
    trace_shared: Option<Arc<TraceShared>>,
    host_tso_enabled: bool,
    startup_entry_point: Option<u64>,
    cpuid_table_ptr: u64,
    initial_auxv: Vec<AuxvEntry>,
    cmdline: Vec<Vec<u8>>,
    shm_attachments: BTreeMap<u64, u64>,
    debug_breakpoints: BTreeSet<u64>,
    pending_module_breakpoints: BTreeSet<PendingModuleBreakpoint>,
    paused_debug_breakpoints: BTreeSet<u64>,
    debug_breakpoint_generation: u64,
    signal_actions: BTreeMap<i32, GuestSigAction>,
    threads: BTreeMap<u64, LinuxThreadRegistryEntry>,
    rlimit_data: Option<abi::HostRlimit>,
    rlimit_as: Option<abi::HostRlimit>,
    memory: GuestMemoryMap,
}

impl LinuxProcess {
    #[must_use]
    pub fn new(guest_mode: GuestMode) -> Self {
        let memory = GuestMemoryMap::new(guest_mode);
        #[cfg(test)]
        let memory = {
            let mut memory = memory;
            memory.isolate_dynamic_mappings();
            memory
        };

        let host_page_size = memory.host_page_size();
        Self {
            debug_interrupt_epoch: Arc::new(AtomicU64::new(0)),
            guest_mode,
            host_page_size,
            inner: Arc::new(ParkingMutex::new(LinuxProcessInner {
                main_image: None,
                interpreter: None,
                program_path: None,
                guest_root_prefix: None,
                loader_env: Vec::new(),
                trace_shared: None,
                host_tso_enabled: false,
                startup_entry_point: None,
                cpuid_table_ptr: 0,
                initial_auxv: Vec::new(),
                cmdline: Vec::new(),
                shm_attachments: BTreeMap::new(),
                debug_breakpoints: BTreeSet::new(),
                pending_module_breakpoints: BTreeSet::new(),
                paused_debug_breakpoints: BTreeSet::new(),
                debug_breakpoint_generation: 0,
                signal_actions: BTreeMap::new(),
                threads: BTreeMap::new(),
                rlimit_data: None,
                rlimit_as: None,
                memory,
            })),
        }
    }

    pub fn with_default_address_space(guest_mode: GuestMode) -> Result<Self, HostError> {
        Ok(Self::new(guest_mode))
    }

    #[must_use]
    pub fn frontend(&self) -> LinuxFrontend {
        LinuxFrontend {
            process: self.clone(),
        }
    }

    pub(crate) fn unlock_after_fork_child(&self) {
        unsafe {
            self.inner.force_unlock_after_fork();
        }
    }

    #[must_use]
    pub fn new_thread(&self) -> LinuxThread {
        LinuxThread::new()
    }

    #[must_use]
    #[inline]
    pub fn guest_mode(&self) -> GuestMode {
        self.guest_mode
    }

    #[must_use]
    #[inline]
    pub fn host_page_size(&self) -> u64 {
        self.host_page_size
    }

    #[must_use]
    pub fn mapped_bytes(&self) -> u64 {
        self.inner.lock().memory.mapped_bytes()
    }

    pub fn find_free_guest_range_below(
        &self,
        upper_bound: u64,
        guest_len: u64,
    ) -> Result<u64, MemoryOpError> {
        self.inner
            .lock()
            .memory
            .find_free_guest_range_below(upper_bound, guest_len)
    }

    pub fn getrlimit(&self, resource: u32) -> Result<abi::HostRlimit, i32> {
        let cached = {
            let inner = self.inner.lock();
            match resource {
                RLIMIT_DATA_RESOURCE => inner.rlimit_data,
                RLIMIT_AS_RESOURCE => inner.rlimit_as,
                _ => None,
            }
        };
        if let Some(limit) = cached {
            return Ok(limit);
        }

        let mut limit = abi::HostRlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        hostcalls::getrlimit(resource, &mut limit)?;
        Ok(limit)
    }

    pub fn setrlimit(&self, resource: u32, limit: abi::HostRlimit) -> Result<(), i32> {
        if limit.rlim_cur > limit.rlim_max {
            return Err(abi::EINVAL);
        }

        match resource {
            RLIMIT_DATA_RESOURCE => {
                self.inner.lock().rlimit_data = Some(limit);
                Ok(())
            }
            RLIMIT_AS_RESOURCE => {
                self.inner.lock().rlimit_as = Some(limit);
                Ok(())
            }
            _ => hostcalls::setrlimit(resource, &limit),
        }
    }

    pub fn prlimit64(
        &self,
        pid: i32,
        resource: u32,
        new_limit: Option<abi::HostRlimit>,
        old_limit: Option<&mut abi::HostRlimit>,
    ) -> Result<(), i32> {
        let current_pid = hostcalls::getpid() as i32;
        let current_tid = hostcalls::gettid() as i32;
        let targets_current = pid == 0 || pid == current_pid || pid == current_tid;
        if targets_current && matches!(resource, RLIMIT_DATA_RESOURCE | RLIMIT_AS_RESOURCE) {
            if let Some(old) = old_limit {
                *old = self.getrlimit(resource)?;
            }
            if let Some(limit) = new_limit {
                self.setrlimit(resource, limit)?;
            }
            return Ok(());
        }

        hostcalls::prlimit64(pid, resource, new_limit.as_ref(), old_limit)
    }

    pub(crate) fn set_main_image_info(&self, image: LinuxMainImageInfo) {
        self.inner.lock().main_image = Some(image);
    }

    #[must_use]
    pub fn main_image(&self) -> Option<LinuxMainImageInfo> {
        self.inner.lock().main_image
    }

    pub(crate) fn set_interpreter(&self, interpreter: Option<LinuxInterpreterInfo>) {
        self.inner.lock().interpreter = interpreter;
    }

    #[must_use]
    pub fn interpreter(&self) -> Option<LinuxInterpreterInfo> {
        self.inner.lock().interpreter.clone()
    }

    pub(crate) fn set_program_path(&self, program_path: Option<String>) {
        self.inner.lock().program_path = program_path;
    }

    #[must_use]
    pub fn program_path(&self) -> Option<String> {
        self.inner.lock().program_path.clone()
    }

    pub(crate) fn set_guest_root_prefix(&self, guest_root_prefix: Option<Vec<u8>>) {
        self.inner.lock().guest_root_prefix = guest_root_prefix;
    }

    #[must_use]
    pub(crate) fn guest_root_prefix(&self) -> Option<Vec<u8>> {
        self.inner.lock().guest_root_prefix.clone()
    }

    #[must_use]
    pub(crate) fn resolve_guest_linux_path_bytes(&self, path: &[u8]) -> Vec<u8> {
        resolve_guest_linux_path_bytes_with_prefix(
            self.guest_mode(),
            self.guest_root_prefix().as_deref(),
            path,
        )
    }

    pub(crate) fn set_trace_shared(&self, trace_shared: Option<Arc<TraceShared>>) {
        self.inner.lock().trace_shared = trace_shared;
    }

    pub(crate) fn set_loader_env(&self, env: Vec<Vec<u8>>) {
        self.inner.lock().loader_env = env;
    }

    #[must_use]
    pub(crate) fn loader_env(&self) -> Vec<Vec<u8>> {
        self.inner.lock().loader_env.clone()
    }

    #[must_use]
    pub(crate) fn trace_shared(&self) -> Option<Arc<TraceShared>> {
        self.inner.lock().trace_shared.clone()
    }

    pub(crate) fn set_host_tso_enabled(&self, enabled: bool) {
        self.inner.lock().host_tso_enabled = enabled;
    }

    #[must_use]
    pub(crate) fn host_tso_enabled(&self) -> bool {
        self.inner.lock().host_tso_enabled
    }

    pub(crate) fn set_startup_entry_point(&self, startup_entry_point: Option<u64>) {
        self.inner.lock().startup_entry_point = startup_entry_point;
    }

    #[must_use]
    pub fn startup_entry_point(&self) -> Option<u64> {
        self.inner.lock().startup_entry_point
    }

    pub(crate) fn set_cpuid_table_ptr(&self, cpuid_table_ptr: u64) {
        self.inner.lock().cpuid_table_ptr = cpuid_table_ptr;
    }

    #[must_use]
    pub fn cpuid_table_ptr(&self) -> u64 {
        self.inner.lock().cpuid_table_ptr
    }

    pub(crate) fn set_initial_auxv(&self, auxv: Vec<AuxvEntry>) {
        self.inner.lock().initial_auxv = auxv;
    }

    #[must_use]
    pub(crate) fn initial_auxv(&self) -> Vec<AuxvEntry> {
        self.inner.lock().initial_auxv.clone()
    }

    pub(crate) fn set_cmdline(&self, argv: Vec<Vec<u8>>) {
        self.inner.lock().cmdline = argv;
    }

    #[must_use]
    pub(crate) fn cmdline(&self) -> Vec<Vec<u8>> {
        self.inner.lock().cmdline.clone()
    }

    pub(crate) fn signal_action(&self, signal: i32) -> Option<GuestSigAction> {
        self.inner.lock().signal_actions.get(&signal).copied()
    }

    pub(crate) fn set_signal_action(&self, signal: i32, action: GuestSigAction) {
        self.inner.lock().signal_actions.insert(signal, action);
    }

    pub(crate) fn register_thread(&self, thread: &LinuxThread) {
        let identity = thread.identity();
        self.inner.lock().threads.insert(
            identity.tid,
            LinuxThreadRegistryEntry {
                robust_list_head: thread.robust_list_head(),
                robust_list_len: thread.robust_list_len(),
                seccomp: thread.seccomp(),
            },
        );
    }

    pub(crate) fn reset_threads_after_fork_child(&self, thread: &LinuxThread) {
        let identity = thread.identity();
        let mut inner = self.inner.lock();
        inner.threads.clear();
        inner.threads.insert(
            identity.tid,
            LinuxThreadRegistryEntry {
                robust_list_head: thread.robust_list_head(),
                robust_list_len: thread.robust_list_len(),
                seccomp: thread.seccomp(),
            },
        );
    }

    pub(crate) fn unregister_thread(&self, tid: u64) {
        self.inner.lock().threads.remove(&tid);
    }

    #[must_use]
    pub(crate) fn has_registered_threads(&self) -> bool {
        !self.inner.lock().threads.is_empty()
    }

    #[must_use]
    pub(crate) fn thread_ids(&self) -> Vec<u64> {
        self.inner.lock().threads.keys().copied().collect()
    }

    #[must_use]
    pub(crate) fn has_thread(&self, tid: u64) -> bool {
        self.inner.lock().threads.contains_key(&tid)
    }

    pub(crate) fn update_thread_robust_list(&self, tid: u64, head: Option<u64>, len: u64) {
        let mut inner = self.inner.lock();
        let existing = inner.threads.get(&tid);
        let seccomp = existing
            .map(|entry| entry.seccomp.clone())
            .unwrap_or_default();
        inner.threads.insert(
            tid,
            LinuxThreadRegistryEntry {
                robust_list_head: head,
                robust_list_len: len,
                seccomp,
            },
        );
    }

    pub(crate) fn request_debug_interrupt(&self) {
        self.debug_interrupt_epoch.fetch_add(1, Ordering::AcqRel);
    }

    pub(crate) fn debug_interrupt_pending(&self) -> bool {
        self.debug_interrupt_epoch.load(Ordering::Acquire) != 0
    }

    pub(crate) fn take_debug_interrupt(&self) -> bool {
        self.debug_interrupt_epoch.swap(0, Ordering::AcqRel) != 0
    }

    #[must_use]
    pub(crate) fn debug_breakpoint_generation(&self) -> u64 {
        self.inner.lock().debug_breakpoint_generation
    }

    pub(crate) fn set_debug_breakpoint(&self, guest_rip: u64) -> bool {
        let mut inner = self.inner.lock();
        let changed = inner.debug_breakpoints.insert(guest_rip);
        if changed {
            inner.debug_breakpoint_generation = inner.debug_breakpoint_generation.wrapping_add(1);
        }
        changed
    }

    pub(crate) fn clear_debug_breakpoint(&self, guest_rip: u64) -> bool {
        let mut inner = self.inner.lock();
        let changed = inner.debug_breakpoints.remove(&guest_rip);
        if changed {
            inner.paused_debug_breakpoints.remove(&guest_rip);
            inner.debug_breakpoint_generation = inner.debug_breakpoint_generation.wrapping_add(1);
        }
        changed
    }

    pub(crate) fn clear_debug_breakpoints(&self) -> bool {
        let mut inner = self.inner.lock();
        if inner.debug_breakpoints.is_empty()
            && inner.pending_module_breakpoints.is_empty()
            && inner.paused_debug_breakpoints.is_empty()
        {
            return false;
        }
        inner.debug_breakpoints.clear();
        inner.pending_module_breakpoints.clear();
        inner.paused_debug_breakpoints.clear();
        inner.debug_breakpoint_generation = inner.debug_breakpoint_generation.wrapping_add(1);
        true
    }

    #[must_use]
    pub(crate) fn has_debug_breakpoint(&self, guest_rip: u64) -> bool {
        self.inner.lock().debug_breakpoints.contains(&guest_rip)
    }

    #[must_use]
    pub(crate) fn debug_breakpoints(&self) -> Vec<u64> {
        self.inner
            .lock()
            .debug_breakpoints
            .iter()
            .copied()
            .collect()
    }

    #[must_use]
    pub(crate) fn pending_module_breakpoints(&self) -> Vec<PendingModuleBreakpoint> {
        self.inner
            .lock()
            .pending_module_breakpoints
            .iter()
            .cloned()
            .collect()
    }

    pub(crate) fn set_pending_module_breakpoint(&self, module: String, rva: u64) -> bool {
        let mut inner = self.inner.lock();
        let changed = inner
            .pending_module_breakpoints
            .insert(PendingModuleBreakpoint { module, rva });
        if changed {
            inner.debug_breakpoint_generation = inner.debug_breakpoint_generation.wrapping_add(1);
        }
        changed
    }

    #[must_use]
    pub(crate) fn resolve_module_rva(
        &self,
        module: &str,
        rva: u64,
    ) -> Option<ResolvedModuleAddress> {
        let inner = self.inner.lock();
        let regions = inner.memory.regions();
        resolve_module_rva_in_regions(&regions, module, rva)
    }

    pub(crate) fn pause_debug_breakpoint(&self, guest_rip: u64) -> Option<DebugBreakpointPause> {
        let mut inner = self.inner.lock();
        if !inner.debug_breakpoints.contains(&guest_rip) {
            return None;
        }
        inner.paused_debug_breakpoints.insert(guest_rip);
        Some(DebugBreakpointPause {
            process: self.clone(),
            guest_rip,
        })
    }

    fn resume_debug_breakpoint(&self, guest_rip: u64) {
        self.inner
            .lock()
            .paused_debug_breakpoints
            .remove(&guest_rip);
    }

    pub(crate) fn thread_registry_entry(&self, tid: u64) -> Option<LinuxThreadRegistryEntry> {
        self.inner.lock().threads.get(&tid).cloned()
    }

    pub(crate) fn seccomp_thread_states(&self) -> Vec<(u64, SeccompThreadStateHandle)> {
        self.inner
            .lock()
            .threads
            .iter()
            .map(|(tid, entry)| (*tid, entry.seccomp.clone()))
            .collect()
    }

    pub(crate) fn record_shm_attachment(&self, guest_addr: u64, guest_len: u64) {
        self.inner
            .lock()
            .shm_attachments
            .insert(guest_addr, guest_len);
    }

    pub(crate) fn shm_attachment_len(&self, guest_addr: u64) -> Option<u64> {
        self.inner.lock().shm_attachments.get(&guest_addr).copied()
    }

    pub(crate) fn remove_shm_attachment(&self, guest_addr: u64) -> Option<u64> {
        self.inner.lock().shm_attachments.remove(&guest_addr)
    }

    #[must_use]
    pub fn entry_point(&self) -> Option<u64> {
        self.startup_entry_point()
    }

    #[must_use]
    pub fn interpreter_base(&self) -> u64 {
        self.interpreter().map_or(0, |image| image.load_bias)
    }

    #[must_use]
    pub fn brk_state(&self) -> Option<BrkState> {
        self.inner.lock().memory.brk_state()
    }

    pub fn initialize_brk(&self, guest_addr: u64) -> Result<(), MemoryOpError> {
        self.inner.lock().memory.initialize_brk(guest_addr)
    }

    pub fn set_brk(&self, new_end: u64) -> Result<u64, MemoryOpError> {
        self.inner.lock().memory.set_brk(new_end)
    }

    pub fn map_owned_region(
        &self,
        guest_start: u64,
        guest_len: u64,
        perms: MappingPerms,
        data: Arc<[u8]>,
        name: Option<String>,
    ) -> Result<(), MemoryMapError> {
        self.inner
            .lock()
            .memory
            .register_owned_region(guest_start, guest_len, perms, data, name)
    }

    /// # Safety
    ///
    /// `host_base..host_base + guest_len` must be a live host mapping that
    /// matches `perms` and outlives the registration.
    pub unsafe fn map_host_region(
        &self,
        guest_start: u64,
        guest_len: u64,
        perms: MappingPerms,
        host_base: usize,
        name: Option<String>,
    ) -> Result<(), MemoryMapError> {
        unsafe {
            // SAFETY: the caller promises the host mapping stays live for the lifetime
            // of the registered guest region.
            self.inner.lock().memory.register_host_region(
                guest_start,
                guest_len,
                perms,
                host_base,
                name,
            )
        }
    }

    pub fn map_anonymous(
        &self,
        guest_start: Option<u64>,
        guest_len: u64,
        perms: MappingPerms,
        name: Option<String>,
    ) -> Result<u64, MemoryOpError> {
        self.map_anonymous_with_sharing(guest_start, guest_len, perms, false, name)
    }

    pub(crate) fn map_anonymous_with_sharing(
        &self,
        guest_start: Option<u64>,
        guest_len: u64,
        perms: MappingPerms,
        shared: bool,
        name: Option<String>,
    ) -> Result<u64, MemoryOpError> {
        self.inner.lock().memory.map_anonymous_with_sharing(
            guest_start,
            guest_len,
            perms,
            shared,
            name,
        )
    }

    pub(crate) fn map_anonymous_prefer(
        &self,
        preferred_start: Option<u64>,
        guest_len: u64,
        perms: MappingPerms,
        shared: bool,
        name: Option<String>,
    ) -> Result<u64, MemoryOpError> {
        self.inner.lock().memory.map_anonymous_prefer(
            preferred_start,
            guest_len,
            perms,
            shared,
            name,
        )
    }

    pub(crate) fn replace_anon(
        &self,
        guest_start: u64,
        guest_len: u64,
        perms: MappingPerms,
        shared: bool,
        name: Option<String>,
    ) -> Result<u64, MemoryOpError> {
        self.inner
            .lock()
            .memory
            .replace_anon(guest_start, guest_len, perms, shared, name)
    }

    pub fn map_file_backed(
        &self,
        guest_start: Option<u64>,
        guest_len: u64,
        file_backed_len: u64,
        perms: MappingPerms,
        data: Arc<[u8]>,
        name: Option<String>,
    ) -> Result<u64, MemoryOpError> {
        self.inner.lock().memory.map_file_backed(
            guest_start,
            guest_len,
            file_backed_len,
            perms,
            data,
            name,
        )
    }

    pub(crate) fn register_managed_region(
        &self,
        guest_start: u64,
        guest_len: u64,
        file_backed_len: u64,
        perms: MappingPerms,
        shared: bool,
        name: Option<String>,
    ) -> Result<(), MemoryMapError> {
        self.inner.lock().memory.register_managed_region(
            guest_start,
            guest_len,
            file_backed_len,
            perms,
            shared,
            name,
        )
    }

    pub(crate) fn ensure_unmapped_range(
        &self,
        guest_start: u64,
        guest_len: u64,
    ) -> Result<(), MemoryMapError> {
        self.inner
            .lock()
            .memory
            .ensure_unmapped_range(guest_start, guest_len)
    }

    pub(crate) fn forget_range(
        &self,
        guest_start: u64,
        guest_len: u64,
    ) -> Result<(), MemoryOpError> {
        self.inner
            .lock()
            .memory
            .forget_range(guest_start, guest_len)
    }

    pub(crate) fn map_file_backed_fd_with_sharing(
        &self,
        guest_start: Option<u64>,
        guest_len: u64,
        mapping: FdMapping,
    ) -> Result<u64, MemoryOpError> {
        self.inner
            .lock()
            .memory
            .map_file_backed_fd_with_sharing(guest_start, guest_len, mapping)
    }

    pub(crate) fn map_file_backed_fd_prefer(
        &self,
        preferred_start: Option<u64>,
        guest_len: u64,
        mapping: FdMapping,
    ) -> Result<u64, MemoryOpError> {
        self.inner
            .lock()
            .memory
            .map_file_backed_fd_prefer(preferred_start, guest_len, mapping)
    }

    pub(crate) fn replace_file_fd(
        &self,
        guest_start: u64,
        guest_len: u64,
        mapping: FdMapping,
    ) -> Result<u64, MemoryOpError> {
        self.inner
            .lock()
            .memory
            .replace_file_fd(guest_start, guest_len, mapping)
    }

    pub fn unmap(&self, guest_start: u64, guest_len: u64) -> Result<(), MemoryOpError> {
        self.inner.lock().memory.unmap(guest_start, guest_len)
    }

    pub fn unmap_overlaps(&self, guest_start: u64, guest_len: u64) -> Result<(), MemoryOpError> {
        self.inner
            .lock()
            .memory
            .unmap_overlaps(guest_start, guest_len)
    }

    pub fn protect(
        &self,
        guest_start: u64,
        guest_len: u64,
        perms: MappingPerms,
    ) -> Result<(), MemoryOpError> {
        self.inner
            .lock()
            .memory
            .protect(guest_start, guest_len, perms)
    }

    pub fn remap(
        &self,
        old_guest_start: u64,
        old_guest_len: u64,
        new_guest_len: u64,
        flags: MremapFlags,
        new_guest_start: Option<u64>,
    ) -> Result<u64, MemoryOpError> {
        self.inner.lock().memory.remap(
            old_guest_start,
            old_guest_len,
            new_guest_len,
            flags,
            new_guest_start,
        )
    }

    pub fn read_memory(&self, guest_addr: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        self.inner.lock().memory.read_memory(guest_addr, dst)
    }

    pub fn write_memory(&self, guest_addr: u64, src: &[u8]) -> Result<(), MemoryOpError> {
        self.inner.lock().memory.write_memory(guest_addr, src)
    }

    pub fn ensure_mapped_range(
        &self,
        guest_addr: u64,
        guest_len: u64,
    ) -> Result<(), MemoryOpError> {
        self.inner
            .lock()
            .memory
            .ensure_mapped_range(guest_addr, guest_len)
    }

    pub fn load_elf_bytes(&self, bytes: &[u8]) -> Result<ParsedElf, LinuxProcessLoadError> {
        let image = ParsedElf::parse(bytes)?;
        self.ensure_image_mode(&image)?;

        let main_image = self.load_image(&image, None, "main", None)?;
        let load_info = LinuxProgramLoadInfo {
            program_path: None,
            main_image: main_image.into_main_image(),
            interpreter: None,
            startup_entry_point: main_image.entry_point,
        };
        self.record_loaded_program(load_info)?;
        Ok(image)
    }

    pub fn load_program_path(
        &self,
        program_path: &str,
    ) -> Result<LinuxProgramLoadInfo, LinuxProcessLoadError> {
        self.load_program_path_bytes_owned(program_path.as_bytes())
    }

    pub fn load_program_path_bytes(
        &self,
        program_path: impl AsRef<[u8]>,
    ) -> Result<LinuxProgramLoadInfo, LinuxProcessLoadError> {
        let program_path = program_path.as_ref();
        let guest_root_prefix = self
            .guest_root_prefix()
            .or_else(|| infer_guest_root_prefix_from_host_path(program_path));
        let main_image = open_elf_image(program_path)?;
        self.ensure_image_layout_mode(&main_image.layout)?;
        if let Some(signal) = main_image.layout.committed_fault_signal() {
            return Err(LinuxProcessLoadError::CommittedFault(signal));
        }
        let interpreter =
            self.load_interpreter_if_present_fd(&main_image.layout, guest_root_prefix.as_deref())?;

        let main_bias_hint = if main_image.layout.is_dynamic() && interpreter.is_some() {
            Some(self.fex_main_image_layout_load_bias(&main_image.layout)?)
        } else {
            None
        };
        let loaded_main = self.load_image_fd(&main_image, main_bias_hint, "main")?;
        let startup_entry_point = interpreter
            .as_ref()
            .map_or(loaded_main.entry_point, |interp| interp.entry_point);

        let load_info = LinuxProgramLoadInfo {
            program_path: Some(main_image.display_path.clone()),
            main_image: loaded_main.into_main_image(),
            interpreter,
            startup_entry_point,
        };
        self.record_loaded_program(load_info.clone())?;
        self.set_guest_root_prefix(guest_root_prefix);
        Ok(load_info)
    }

    fn load_program_path_bytes_owned(
        &self,
        program_path: impl AsRef<[u8]>,
    ) -> Result<LinuxProgramLoadInfo, LinuxProcessLoadError> {
        let program_path = program_path.as_ref();
        let guest_root_prefix = self
            .guest_root_prefix()
            .or_else(|| infer_guest_root_prefix_from_host_path(program_path));
        let main_bytes = read_image_bytes(program_path)?;
        let main_image = ParsedElf::parse(&main_bytes)?;
        self.ensure_image_mode(&main_image)?;
        if let Some(signal) = main_image.committed_fault_signal() {
            return Err(LinuxProcessLoadError::CommittedFault(signal));
        }
        let interpreter =
            self.load_interpreter_if_present_owned(&main_image, guest_root_prefix.as_deref())?;

        let main_bias_hint = if main_image.is_dynamic() && interpreter.is_some() {
            Some(self.fex_main_image_load_bias(&main_image)?)
        } else {
            None
        };
        let main_name = String::from_utf8_lossy(program_path).into_owned();
        let loaded_main = self.load_image(&main_image, main_bias_hint, "main", Some(&main_name))?;
        let startup_entry_point = interpreter
            .as_ref()
            .map_or(loaded_main.entry_point, |interp| interp.entry_point);

        let load_info = LinuxProgramLoadInfo {
            program_path: Some(main_name),
            main_image: loaded_main.into_main_image(),
            interpreter,
            startup_entry_point,
        };
        self.record_loaded_program(load_info.clone())?;
        self.set_guest_root_prefix(guest_root_prefix);
        Ok(load_info)
    }

    fn load_interpreter_if_present_owned(
        &self,
        main_image: &ParsedElf,
        guest_root_prefix: Option<&[u8]>,
    ) -> Result<Option<LinuxInterpreterInfo>, LinuxProcessLoadError> {
        let Some(interpreter_path) = &main_image.interpreter else {
            return Ok(None);
        };
        let resolved_interp_path = if interpreter_path.starts_with('/') {
            resolve_guest_linux_path_bytes_with_prefix(
                main_image.guest_mode,
                guest_root_prefix,
                interpreter_path.as_bytes(),
            )
        } else {
            host_path::resolve_direct_path(interpreter_path.as_bytes()).map_err(|source| {
                LinuxProcessLoadError::HostIo {
                    path: interpreter_path.clone(),
                    source,
                }
            })?
        };
        let interp_bytes = read_image_bytes(&resolved_interp_path)?;
        let interp_image = ParsedElf::parse(&interp_bytes)?;
        self.ensure_image_mode(&interp_image)?;
        let resolved_interp_name = String::from_utf8_lossy(&resolved_interp_path).into_owned();
        let loaded = self.load_image(&interp_image, None, "interp", Some(&resolved_interp_name))?;
        Ok(Some(LinuxInterpreterInfo {
            path: resolved_interp_name,
            load_bias: loaded.load_bias,
            entry_point: loaded.entry_point,
            tls_image: loaded.tls_image,
        }))
    }

    fn load_interpreter_if_present_fd(
        &self,
        main_image: &ParsedElfLayout,
        guest_root_prefix: Option<&[u8]>,
    ) -> Result<Option<LinuxInterpreterInfo>, LinuxProcessLoadError> {
        let Some(interpreter_path) = &main_image.interpreter else {
            return Ok(None);
        };
        let resolved_interp_path = if interpreter_path.starts_with('/') {
            resolve_guest_linux_path_bytes_with_prefix(
                main_image.guest_mode,
                guest_root_prefix,
                interpreter_path.as_bytes(),
            )
        } else {
            host_path::resolve_direct_path(interpreter_path.as_bytes()).map_err(|source| {
                LinuxProcessLoadError::HostIo {
                    path: interpreter_path.clone(),
                    source,
                }
            })?
        };
        let interp_image = open_elf_image(&resolved_interp_path)?;
        self.ensure_image_layout_mode(&interp_image.layout)?;
        let loaded = self.load_image_fd(&interp_image, None, "interp")?;
        Ok(Some(LinuxInterpreterInfo {
            path: interp_image.display_path.clone(),
            load_bias: loaded.load_bias,
            entry_point: loaded.entry_point,
            tls_image: loaded.tls_image,
        }))
    }

    #[must_use]
    pub fn regions(&self) -> Vec<MemoryRegionInfo> {
        self.inner.lock().memory.regions()
    }

    pub(crate) fn range_has_perms(
        &self,
        guest_start: u64,
        guest_len: u64,
        required: MappingPerms,
    ) -> bool {
        self.inner
            .lock()
            .memory
            .range_has_perms(guest_start, guest_len, required)
    }

    pub(crate) fn with_host_memory_range<R>(
        &self,
        guest_addr: u64,
        guest_len: u64,
        required: MappingPerms,
        access: impl FnOnce(u64) -> R,
    ) -> Result<R, GuestMemoryAccessError> {
        let inner = self.inner.lock();
        inner
            .memory
            .ensure_mapped_range(guest_addr, guest_len)
            .map_err(|_| GuestMemoryAccessError::Unmapped)?;
        if !inner
            .memory
            .range_has_perms(guest_addr, guest_len, required)
        {
            return Err(GuestMemoryAccessError::Protection);
        }
        let host_addr = inner
            .memory
            .host_address_for_guest_range(guest_addr, guest_len)
            .ok_or(GuestMemoryAccessError::Unmapped)?;
        let result = access(host_addr);
        drop(inner);
        Ok(result)
    }

    pub(crate) fn with_guest_state_range<R>(
        &self,
        guest_addr: u64,
        guest_len: u64,
        write: bool,
        read_ranges: &[(usize, usize)],
        write_ranges: &[(usize, usize)],
        access: impl FnOnce(u64) -> (R, bool),
    ) -> Result<R, (GuestMemoryAccessError, bool)> {
        let inner = self.inner.lock();
        inner
            .memory
            .ensure_mapped_range(guest_addr, guest_len)
            .map_err(|_| (GuestMemoryAccessError::Unmapped, write))?;
        if write
            && !inner
                .memory
                .range_has_perms(guest_addr, guest_len, MappingPerms::WRITE)
        {
            return Err((GuestMemoryAccessError::Protection, true));
        }
        for &(start, end) in read_ranges {
            let Some(range_addr) = guest_addr.checked_add(start as u64) else {
                return Err((GuestMemoryAccessError::Unmapped, false));
            };
            let range_len = end.saturating_sub(start) as u64;
            if range_len != 0
                && !inner
                    .memory
                    .range_has_perms(range_addr, range_len, MappingPerms::READ)
            {
                return Err((GuestMemoryAccessError::Protection, false));
            }
        }
        if let Some(host_addr) = inner
            .memory
            .host_address_for_guest_range(guest_addr, guest_len)
        {
            let (result, _) = access(host_addr);
            drop(inner);
            return Ok(result);
        }

        let guest_end = guest_addr
            .checked_add(guest_len)
            .ok_or((GuestMemoryAccessError::Unmapped, write))?;
        let segments = inner
            .memory
            .guest_host_segments(guest_addr, guest_end)
            .ok_or((GuestMemoryAccessError::Unmapped, write))?;
        let len =
            usize::try_from(guest_len).map_err(|_| (GuestMemoryAccessError::Unmapped, write))?;

        #[repr(C, align(64))]
        struct AlignedScratch([u8; 1024]);

        if len > 1024 {
            return Err((GuestMemoryAccessError::Unmapped, write));
        }
        let mut scratch = AlignedScratch([0_u8; 1024]);
        for &(r_start, r_end) in read_ranges {
            let r_end = r_end.min(len);
            let mut offset = 0usize;
            for seg in &segments {
                let seg_len = seg.len as usize;
                let seg_end = offset + seg_len;
                let copy_start = r_start.max(offset);
                let copy_end = r_end.min(seg_end);
                if copy_start < copy_end {
                    let seg_off = copy_start - offset;
                    let copy_len = copy_end - copy_start;
                    let src = unsafe {
                        core::slice::from_raw_parts(
                            (seg.host_addr as usize as *const u8).add(seg_off),
                            copy_len,
                        )
                    };
                    scratch.0[copy_start..copy_end].copy_from_slice(src);
                }
                offset = seg_end;
            }
        }
        let (result, commit) = access(scratch.0.as_mut_ptr() as u64);
        if write && commit {
            for &(w_start, w_end) in write_ranges {
                let w_end = w_end.min(len);
                let mut offset = 0usize;
                for seg in &segments {
                    let seg_len = seg.len as usize;
                    let seg_end = offset + seg_len;
                    let copy_start = w_start.max(offset);
                    let copy_end = w_end.min(seg_end);
                    if copy_start < copy_end {
                        let seg_off = copy_start - offset;
                        let copy_len = copy_end - copy_start;
                        let dst = unsafe {
                            core::slice::from_raw_parts_mut(
                                (seg.host_addr as usize as *mut u8).add(seg_off),
                                copy_len,
                            )
                        };
                        dst.copy_from_slice(&scratch.0[copy_start..copy_end]);
                    }
                    offset = seg_end;
                }
            }
        }
        drop(inner);
        Ok(result)
    }

    /// Perms check plus host address translation under a single lock
    /// acquisition, for hot paths (futex, output buffers) that need both.
    /// `None` means either "not writable" or "not host-mapped".
    #[must_use]
    pub(crate) fn writable_host_address_for_guest_range(
        &self,
        guest_addr: u64,
        guest_len: u64,
    ) -> Option<u64> {
        let inner = self.inner.lock();
        if !inner
            .memory
            .range_has_perms(guest_addr, guest_len, MappingPerms::WRITE)
        {
            return None;
        }
        inner
            .memory
            .host_address_for_guest_range(guest_addr, guest_len)
    }

    pub(crate) fn range_overlap_with_perms(
        &self,
        guest_start: u64,
        guest_end: u64,
        required: MappingPerms,
    ) -> Option<(u64, u64)> {
        self.inner
            .lock()
            .memory
            .range_overlap_with_perms(guest_start, guest_end, required)
    }

    pub(crate) fn guest_host_segments(
        &self,
        guest_start: u64,
        guest_end: u64,
    ) -> Option<Vec<GuestHostSegment>> {
        self.inner
            .lock()
            .memory
            .guest_host_segments(guest_start, guest_end)
    }

    pub(crate) fn shared_executable_mirror_intersects(
        &self,
        guest_start: u64,
        guest_len: u64,
    ) -> bool {
        self.inner
            .lock()
            .memory
            .shared_executable_mirror_intersects(guest_start, guest_len)
    }

    pub(crate) fn smc_write_aliases_for_exec_range(
        &self,
        exec: runtime::memory::GuestRange,
    ) -> Vec<runtime::memory::SmcWriteAlias> {
        self.inner
            .lock()
            .memory
            .smc_write_aliases_for_exec_range(exec)
    }

    #[must_use]
    pub fn host_address_for_guest(&self, guest_addr: u64) -> Option<u64> {
        self.inner.lock().memory.host_address_for_guest(guest_addr)
    }

    #[must_use]
    pub fn host_address_for_guest_range(&self, guest_addr: u64, guest_len: u64) -> Option<u64> {
        self.inner
            .lock()
            .memory
            .host_address_for_guest_range(guest_addr, guest_len)
    }

    #[must_use]
    pub fn memory_perms(&self, guest_addr: u64) -> Option<MemoryPerms> {
        self.inner
            .lock()
            .memory
            .perms_at(guest_addr)
            .map(memory_perms)
    }

    pub(crate) fn map_file_backed_region(
        &self,
        guest_start: u64,
        guest_len: u64,
        image: FileImage,
    ) -> Result<(), MemoryOpError> {
        self.inner
            .lock()
            .memory
            .map_file_backed_region(guest_start, guest_len, image)
    }

    fn ensure_image_mode(&self, image: &ParsedElf) -> Result<(), LinuxProcessLoadError> {
        if image.guest_mode != self.guest_mode() {
            return Err(LinuxProcessLoadError::GuestModeMismatch {
                process_mode: self.guest_mode(),
                image_mode: image.guest_mode,
            });
        }
        Ok(())
    }

    fn ensure_image_layout_mode(
        &self,
        image: &ParsedElfLayout,
    ) -> Result<(), LinuxProcessLoadError> {
        if image.guest_mode != self.guest_mode() {
            return Err(LinuxProcessLoadError::GuestModeMismatch {
                process_mode: self.guest_mode(),
                image_mode: image.guest_mode,
            });
        }
        Ok(())
    }

    fn load_image(
        &self,
        image: &ParsedElf,
        preferred_load_bias: Option<u64>,
        name_prefix: &str,
        image_name: Option<&str>,
    ) -> Result<MappedElf, LinuxProcessLoadError> {
        let load_bias = if image.is_dynamic() {
            self.inner.lock().memory.choose_dynamic_load_base(
                image.image_guest_start,
                image.image_guest_len,
                preferred_load_bias,
            )?
        } else {
            0
        };
        image
            .map_into(self, load_bias, name_prefix, image_name)
            .map_err(Into::into)
    }

    fn load_image_fd(
        &self,
        image: &OpenElfImage,
        preferred_load_bias: Option<u64>,
        name_prefix: &str,
    ) -> Result<MappedElf, LinuxProcessLoadError> {
        let layout = &image.layout;
        let load_bias = if layout.is_dynamic() {
            self.inner.lock().memory.choose_dynamic_load_base(
                layout.image_guest_start,
                layout.image_guest_len,
                preferred_load_bias,
            )?
        } else {
            0
        };
        self.map_image_layout_fd(image, load_bias, name_prefix)
            .map_err(Into::into)
    }

    fn map_image_layout_fd(
        &self,
        image: &OpenElfImage,
        load_bias: u64,
        name_prefix: &str,
    ) -> Result<MappedElf, MemoryOpError> {
        for (segment_index, segment) in image.layout.segments.iter().enumerate() {
            let guest_addr = checked_bias_add_local(segment.guest_addr, load_bias)?;
            self.unmap_overlaps(guest_addr, segment.mem_size)?;

            let file_map_len =
                align_up_local(segment.file_size, self.host_page_size())?.min(segment.mem_size);
            if file_map_len != 0 {
                self.map_file_backed_fd_with_sharing(
                    Some(guest_addr),
                    file_map_len,
                    FdMapping {
                        file_backed_len: file_map_len,
                        perms: segment.perms,
                        shared: false,
                        fd: image.fd,
                        file_identity: file_identity_for_fd(image.fd)?,
                        file_offset: i64::try_from(segment.file_offset)
                            .map_err(|_| MemoryOpError::AddressOverflow)?,
                        name: Some(format!("{name_prefix}[{segment_index}]")),
                    },
                )?;
            }

            if segment.mem_size > file_map_len {
                self.map_anonymous(
                    Some(guest_addr + file_map_len),
                    segment.mem_size - file_map_len,
                    segment.perms,
                    Some(format!("{name_prefix}[{segment_index}]:bss")),
                )?;
            }

            if segment.mem_size > segment.file_size
                && segment.perms.contains(MappingPerms::WRITE)
                && segment.file_size < file_map_len
            {
                let clear_start = guest_addr + segment.file_size;
                let clear_len = file_map_len - segment.file_size;
                zero_guest_range(self, clear_start, clear_len)?;
            }
        }

        Ok(MappedElf {
            load_bias,
            entry_point: image.layout.relocated_entry_point(load_bias)?,
            brk_base: image.layout.relocated_brk_base(load_bias)?,
            program_headers: image.layout.relocated_program_headers(load_bias)?,
            tls_image: image.layout.relocated_tls_image(load_bias)?,
        })
    }

    fn record_loaded_program(
        &self,
        load_info: LinuxProgramLoadInfo,
    ) -> Result<(), LinuxProcessLoadError> {
        self.set_main_image_info(load_info.main_image);
        self.set_interpreter(load_info.interpreter.clone());
        self.set_program_path(load_info.program_path.clone());
        self.set_startup_entry_point(Some(load_info.startup_entry_point));
        self.initialize_brk(load_info.main_image.brk_base)?;
        Ok(())
    }

    fn fex_main_image_load_bias(&self, image: &ParsedElf) -> Result<u64, MemoryOpError> {
        let address_limit = match self.guest_mode() {
            GuestMode::X86 => 1_u64 << 32,
            GuestMode::X86_64 => 1_u64 << 47,
        };
        let mut load_hint = address_limit / 3 * 2;
        load_hint = load_hint
            .checked_add(aslr_load_offset(self.guest_mode(), self.host_page_size()))
            .ok_or(MemoryOpError::AddressOverflow)?;
        load_hint = align_down(load_hint, self.host_page_size());
        Ok(load_hint.saturating_sub(image.image_guest_start))
    }

    fn fex_main_image_layout_load_bias(
        &self,
        image: &ParsedElfLayout,
    ) -> Result<u64, MemoryOpError> {
        let address_limit = match self.guest_mode() {
            GuestMode::X86 => 1_u64 << 32,
            GuestMode::X86_64 => 1_u64 << 47,
        };
        let mut load_hint = address_limit / 3 * 2;
        load_hint = load_hint
            .checked_add(aslr_load_offset(self.guest_mode(), self.host_page_size()))
            .ok_or(MemoryOpError::AddressOverflow)?;
        load_hint = align_down(load_hint, self.host_page_size());
        Ok(load_hint.saturating_sub(image.image_guest_start))
    }
}

fn open_elf_image(path: &[u8]) -> Result<OpenElfImage, LinuxProcessLoadError> {
    let c_path = CString::new(path)
        .map_err(|_| LinuxProcessLoadError::InvalidPath("path contains interior NUL"))?;
    let display_path = String::from_utf8_lossy(path).into_owned();
    let fd = open_image_read_fd(&c_path).map_err(|errno| LinuxProcessLoadError::HostIo {
        path: display_path.clone(),
        source: HostError {
            errno,
            context: "open linux image",
        },
    })?;

    let result = read_elf_parse_prefix(fd, &display_path).and_then(|parse_bytes| {
        ParsedElfLayout::parse(&parse_bytes)
            .map(|layout| OpenElfImage {
                fd,
                display_path,
                layout,
            })
            .map_err(Into::into)
    });

    match result {
        Ok(image) => Ok(image),
        Err(err) => {
            hostcalls::close_quietly(fd);
            Err(err)
        }
    }
}

fn checked_bias_add_local(value: u64, load_bias: u64) -> Result<u64, MemoryOpError> {
    value
        .checked_add(load_bias)
        .ok_or(MemoryOpError::AddressOverflow)
}

fn align_up_local(value: u64, align: u64) -> Result<u64, MemoryOpError> {
    let addend = align.checked_sub(1).ok_or(MemoryOpError::AddressOverflow)?;
    value
        .checked_add(addend)
        .map(|rounded| rounded & !addend)
        .ok_or(MemoryOpError::AddressOverflow)
}

fn zero_guest_range(
    process: &LinuxProcess,
    mut guest_addr: u64,
    mut len: u64,
) -> Result<(), MemoryOpError> {
    const ZERO_CHUNK: usize = 4096;
    let zeros = [0_u8; ZERO_CHUNK];
    while len != 0 {
        let chunk = usize::try_from(len.min(ZERO_CHUNK as u64))
            .map_err(|_| MemoryOpError::AddressOverflow)?;
        process.write_memory(guest_addr, &zeros[..chunk])?;
        guest_addr = guest_addr
            .checked_add(chunk as u64)
            .ok_or(MemoryOpError::AddressOverflow)?;
        len -= chunk as u64;
    }
    Ok(())
}

fn read_elf_parse_prefix(fd: i32, display_path: &str) -> Result<Vec<u8>, LinuxProcessLoadError> {
    let mut header = vec![0_u8; 64];
    read_exact_at(fd, &mut header, 0, display_path)?;
    let ph_end = elf_program_header_end(&header)?;
    let mut bytes = vec![0_u8; ph_end];
    bytes[..header.len()].copy_from_slice(&header);
    read_exact_at(
        fd,
        &mut bytes[header.len()..],
        header.len() as i64,
        display_path,
    )?;

    let needed = elf_parse_prefix_len_with_program_headers(&bytes)?;
    if needed > bytes.len() {
        let old_len = bytes.len();
        bytes.resize(needed, 0);
        read_exact_at(fd, &mut bytes[old_len..], old_len as i64, display_path)?;
    }
    Ok(bytes)
}

fn read_exact_at(
    fd: i32,
    mut dst: &mut [u8],
    mut offset: i64,
    display_path: &str,
) -> Result<(), LinuxProcessLoadError> {
    while !dst.is_empty() {
        match hostcalls::pread(fd, dst, offset) {
            Ok(0) => {
                return Err(LinuxProcessLoadError::HostIo {
                    path: display_path.to_owned(),
                    source: HostError {
                        errno: abi::EINVAL,
                        context: "short read linux image",
                    },
                });
            }
            Ok(count) => {
                let (_, rest) = dst.split_at_mut(count);
                dst = rest;
                offset = offset
                    .checked_add(count as i64)
                    .ok_or(LinuxProcessLoadError::HostIo {
                        path: display_path.to_owned(),
                        source: HostError {
                            errno: abi::EOVERFLOW,
                            context: "read offset overflow",
                        },
                    })?;
            }
            Err(errno) if errno == abi::EINTR => {}
            Err(errno) => {
                return Err(LinuxProcessLoadError::HostIo {
                    path: display_path.to_owned(),
                    source: HostError {
                        errno,
                        context: "pread linux image",
                    },
                });
            }
        }
    }
    Ok(())
}

fn elf_program_header_end(header: &[u8]) -> Result<usize, LinuxProcessLoadError> {
    if header.len() < 64 || &header[..4] != b"\x7fELF" {
        return Err(ParsedElfLayout::parse(header)
            .map(|_| unreachable!())
            .unwrap_err()
            .into());
    }

    let class = header[4];
    let data = header[5];
    let le = match data {
        1 => true,
        2 => false,
        _ => {
            return Err(ParsedElfLayout::parse(header)
                .map(|_| unreachable!())
                .unwrap_err()
                .into());
        }
    };
    let read_u16 = |offset: usize| -> u16 {
        let bytes = [header[offset], header[offset + 1]];
        if le {
            u16::from_le_bytes(bytes)
        } else {
            u16::from_be_bytes(bytes)
        }
    };
    let read_u32 = |offset: usize| -> u32 {
        let bytes = [
            header[offset],
            header[offset + 1],
            header[offset + 2],
            header[offset + 3],
        ];
        if le {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        }
    };
    let read_u64 = |offset: usize| -> u64 {
        let bytes = [
            header[offset],
            header[offset + 1],
            header[offset + 2],
            header[offset + 3],
            header[offset + 4],
            header[offset + 5],
            header[offset + 6],
            header[offset + 7],
        ];
        if le {
            u64::from_le_bytes(bytes)
        } else {
            u64::from_be_bytes(bytes)
        }
    };

    let (phoff, phentsize, phnum) = match class {
        1 => (
            u64::from(read_u32(28)),
            u64::from(read_u16(42)),
            u64::from(read_u16(44)),
        ),
        2 => (
            read_u64(32),
            u64::from(read_u16(54)),
            u64::from(read_u16(56)),
        ),
        _ => {
            return Err(ParsedElfLayout::parse(header)
                .map(|_| unreachable!())
                .unwrap_err()
                .into());
        }
    };
    let ph_len = phentsize
        .checked_mul(phnum)
        .and_then(|len| phoff.checked_add(len))
        .ok_or(LinuxProcessLoadError::Elf(
            crate::elf::ElfParseError::InvalidProgramHeaderRange {
                offset: phoff,
                size: phentsize.saturating_mul(phnum),
            },
        ))?;
    usize::try_from(cmp::max(ph_len, header.len() as u64)).map_err(|_| {
        LinuxProcessLoadError::Elf(crate::elf::ElfParseError::InvalidProgramHeaderRange {
            offset: phoff,
            size: phentsize.saturating_mul(phnum),
        })
    })
}

fn elf_parse_prefix_len_with_program_headers(bytes: &[u8]) -> Result<usize, LinuxProcessLoadError> {
    let base = elf_program_header_end(bytes)?;
    let class = bytes[4];
    let le = bytes[5] == 1;
    let read_u16 = |offset: usize| -> u16 {
        let raw = [bytes[offset], bytes[offset + 1]];
        if le {
            u16::from_le_bytes(raw)
        } else {
            u16::from_be_bytes(raw)
        }
    };
    let read_u32 = |offset: usize| -> u32 {
        let raw = [
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ];
        if le {
            u32::from_le_bytes(raw)
        } else {
            u32::from_be_bytes(raw)
        }
    };
    let read_u64 = |offset: usize| -> u64 {
        let raw = [
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ];
        if le {
            u64::from_le_bytes(raw)
        } else {
            u64::from_be_bytes(raw)
        }
    };
    let (phoff, phentsize, phnum) = match class {
        1 => (
            u64::from(read_u32(28)),
            u64::from(read_u16(42)),
            u64::from(read_u16(44)),
        ),
        2 => (
            read_u64(32),
            u64::from(read_u16(54)),
            u64::from(read_u16(56)),
        ),
        _ => return Ok(base),
    };

    let mut needed = base as u64;
    for index in 0..phnum {
        let off = phoff + index * phentsize;
        let off = usize::try_from(off).map_err(|_| {
            LinuxProcessLoadError::Elf(crate::elf::ElfParseError::InvalidProgramHeaderRange {
                offset: phoff,
                size: phentsize.saturating_mul(phnum),
            })
        })?;
        let p_type = read_u32(off);
        if p_type != object::elf::PT_INTERP {
            continue;
        }
        let (file_offset, file_size) = if class == 1 {
            (u64::from(read_u32(off + 4)), u64::from(read_u32(off + 16)))
        } else {
            (read_u64(off + 8), read_u64(off + 32))
        };
        needed = needed.max(file_offset.saturating_add(file_size));
    }
    usize::try_from(needed).map_err(|_| {
        LinuxProcessLoadError::Elf(crate::elf::ElfParseError::InvalidProgramHeaderRange {
            offset: needed,
            size: 0,
        })
    })
}

impl CodeSource for LinuxFrontend {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        self.process
            .inner
            .lock()
            .memory
            .query_executable_range(guest_rip)
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        self.read_memory(guest_rip, dst)
    }

    fn code_image(&self, guest_address: u64) -> Option<CodeImage> {
        self.process.inner.lock().memory.code_image(guest_address)
    }

    fn cache_artifact_ranges_are_portable(&self, image: CodeImage, ranges: &[GuestRange]) -> bool {
        ranges.iter().all(|range| {
            range.start >= image.base && range.start < range.end && range.end <= image.end
        })
    }
}

impl Frontend for LinuxFrontend {
    fn read_memory(&self, guest_addr: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        let guard = self.process.inner.lock();
        guard.memory.read_memory(guest_addr, dst)
    }

    fn query_memory_perms(&self, guest_addr: u64) -> Result<MemoryPerms, FrontendMemoryError> {
        self.process
            .memory_perms(guest_addr)
            .ok_or(FrontendMemoryError::Unmapped)
    }

    fn smc_write_aliases(
        &self,
        range: runtime::memory::GuestRange,
    ) -> Vec<runtime::memory::SmcWriteAlias> {
        self.process.smc_write_aliases_for_exec_range(range)
    }

    fn debug_breakpoint_at(&self, guest_rip: u64) -> bool {
        let mut inner = self.process.inner.lock();
        resolve_pending_debug_breakpoints_locked(&mut inner);
        inner.debug_breakpoints.contains(&guest_rip)
            && !inner.paused_debug_breakpoints.contains(&guest_rip)
    }

    fn has_debug_breakpoints(&self) -> bool {
        let mut inner = self.process.inner.lock();
        resolve_pending_debug_breakpoints_locked(&mut inner);
        inner
            .debug_breakpoints
            .iter()
            .any(|rip| !inner.paused_debug_breakpoints.contains(rip))
    }
}

impl Drop for DebugBreakpointPause {
    fn drop(&mut self) {
        self.process.resume_debug_breakpoint(self.guest_rip);
    }
}

fn memory_perms(perms: MappingPerms) -> MemoryPerms {
    let mut out = MemoryPerms::empty();
    for (guest, host) in [
        (MappingPerms::READ, MemoryPerms::READ),
        (MappingPerms::WRITE, MemoryPerms::WRITE),
        (MappingPerms::EXEC, MemoryPerms::EXEC),
    ] {
        if perms.contains(guest) {
            out |= host;
        }
    }
    out
}

fn resolve_pending_debug_breakpoints_locked(inner: &mut LinuxProcessInner) {
    if inner.pending_module_breakpoints.is_empty() {
        return;
    }

    let regions = inner.memory.regions();
    let pending: Vec<_> = inner.pending_module_breakpoints.iter().cloned().collect();
    let mut changed = false;
    for breakpoint in pending {
        let Some(resolved) =
            resolve_module_rva_in_regions(&regions, breakpoint.module.as_str(), breakpoint.rva)
        else {
            continue;
        };
        changed |= inner.debug_breakpoints.insert(resolved.addr);
    }

    if changed {
        inner.debug_breakpoint_generation = inner.debug_breakpoint_generation.wrapping_add(1);
    }
}

fn resolve_module_rva_in_regions(
    regions: &[MemoryRegionInfo],
    module: &str,
    rva: u64,
) -> Option<ResolvedModuleAddress> {
    let range = module_range_in_regions(regions, module)?;
    let addr = range.base.checked_add(rva)?;
    Some(ResolvedModuleAddress {
        addr,
        base: range.base,
        name: range.name,
        mapping_count: range.mapping_count,
    })
}

struct ModuleRange {
    base: u64,
    name: String,
    mapping_count: usize,
}

fn module_range_in_regions(regions: &[MemoryRegionInfo], module: &str) -> Option<ModuleRange> {
    let mut base = u64::MAX;
    let mut name = None;
    let mut mapping_count = 0_usize;
    for region in regions {
        let Some(region_name) = region.name.as_deref() else {
            continue;
        };
        if !module_matches(region_name, module) {
            continue;
        }
        base = base.min(region.guest_start);
        name.get_or_insert_with(|| region_name.to_owned());
        mapping_count += 1;
    }
    (mapping_count != 0).then(|| ModuleRange {
        base,
        name: name.unwrap_or_else(|| module.to_owned()),
        mapping_count,
    })
}

fn module_matches(region_name: &str, module: &str) -> bool {
    path_basename(region_name).eq_ignore_ascii_case(module) || ascii_contains(region_name, module)
}

fn path_basename(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

fn ascii_contains(haystack: &str, needle: &str) -> bool {
    haystack
        .to_ascii_lowercase()
        .contains(needle.to_ascii_lowercase().as_str())
}

pub(crate) fn file_identity_for_fd(fd: i32) -> Result<FileIdentity, MemoryOpError> {
    let stat = hostcalls::fstat(fd).map_err(|errno| {
        MemoryOpError::Host(HostError {
            errno,
            context: "fstat",
        })
    })?;
    let size = u64::try_from(stat.st_size).map_err(|_| {
        MemoryOpError::Host(HostError {
            errno: abi::EINVAL,
            context: "file size is negative",
        })
    })?;
    Ok(FileIdentity {
        dev: stat.st_dev,
        ino: stat.st_ino,
        size,
        modified_sec: stat.st_mtime,
        modified_nsec: stat.st_mtime_nsec,
    })
}

fn aslr_load_offset(guest_mode: GuestMode, page_size: u64) -> u64 {
    let mut random_bytes = [0_u8; 8];
    if fill_random(&mut random_bytes).is_err() {
        return 0;
    }
    let random = u64::from_ne_bytes(random_bytes);

    let masked = match guest_mode {
        GuestMode::X86 => random & ((1_u64 << 8) - 1),
        GuestMode::X86_64 => random & ((1_u64 << 28) - 1),
    };
    masked << page_size.trailing_zeros()
}

fn fill_random(bytes: &mut [u8]) -> Result<(), HostError> {
    hostcalls::fill_random(bytes).map_err(|errno| host_error("getrandom", errno))
}

fn align_down(value: u64, align: u64) -> u64 {
    value & !(align - 1)
}

fn host_error(context: &'static str, errno: i32) -> HostError {
    HostError { errno, context }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elf::ElfImageKind;
    use alloc::borrow::ToOwned;
    use std::format;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn frontend_reads_owned_executable_region() {
        let process = LinuxProcess::new(GuestMode::X86_64);
        process
            .map_owned_region(
                0x4000,
                0x1000,
                MappingPerms::READ | MappingPerms::EXEC,
                Arc::<[u8]>::from([0x90, 0xC3].as_slice()),
                Some("text".to_owned()),
            )
            .unwrap_or_else(|err| panic!("map failed: {err}"));

        let frontend = process.frontend();
        let range = frontend
            .query_executable_range(0x4001)
            .unwrap_or_else(|err| panic!("query failed: {err:?}"));
        assert_eq!(range.start, 0x4000);
        assert_eq!(range.end, 0x5000);

        let mut bytes = [0_u8; 4];
        frontend
            .read_code(0x4000, &mut bytes)
            .unwrap_or_else(|err| panic!("read failed: {err:?}"));
        assert_eq!(bytes, [0x90, 0xC3, 0, 0]);
    }

    #[test]
    fn loads_dynamic_program_and_interpreter_from_paths() {
        if !cfg!(target_os = "linux") {
            return;
        }

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_else(|err| panic!("clock failed: {err}"))
            .as_nanos();
        let temp_dir = std::env::temp_dir().join(format!("cross86-loader-linux-{stamp}"));
        fs::create_dir_all(&temp_dir).unwrap_or_else(|err| panic!("temp dir create failed: {err}"));

        let interpreter_path = temp_dir.join("ld-linux-test.so");
        let main_path = temp_dir.join("guest-prog");
        let interpreter_text = interpreter_path.to_string_lossy().into_owned();
        fs::write(
            &interpreter_path,
            crate::elf::test_support::build_test_elf64_with_tls(
                ElfImageKind::Dynamic,
                0,
                None,
                Some((0x18, 0x30, 0x20)),
            ),
        )
        .unwrap_or_else(|err| panic!("interpreter write failed: {err}"));
        fs::write(
            &main_path,
            crate::elf::test_support::build_test_elf64_with_tls(
                ElfImageKind::Dynamic,
                0,
                Some(interpreter_text.as_str()),
                Some((0x20, 0x40, 0x40)),
            ),
        )
        .unwrap_or_else(|err| panic!("main write failed: {err}"));

        let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        let main_path_text = main_path.to_string_lossy().into_owned();
        let loaded = process
            .load_program_path(&main_path_text)
            .unwrap_or_else(|err| panic!("load failed: {err}"));

        assert_eq!(loaded.program_path, Some(main_path_text));
        assert!(loaded.main_image.load_bias != 0);
        assert_eq!(
            loaded.main_image.program_headers,
            Some(LinuxProgramHeadersInfo {
                guest_addr: loaded.main_image.load_bias + 0x40,
                entry_size: 56,
                entry_count: 6,
            })
        );
        assert_eq!(
            loaded.main_image.tls_image,
            Some(LinuxTlsImageInfo {
                guest_addr: loaded.main_image.load_bias + 0x2040,
                mem_size: 0x40,
                file_size: 0x20,
                align: 0x40,
            })
        );
        let interpreter = loaded
            .interpreter
            .clone()
            .unwrap_or_else(|| panic!("missing interpreter info"));
        assert_eq!(interpreter.path, interpreter_text);
        assert!(interpreter.load_bias != 0);
        assert_eq!(loaded.startup_entry_point, interpreter.entry_point);
        assert_eq!(process.startup_entry_point(), Some(interpreter.entry_point));
        assert_eq!(process.interpreter_base(), interpreter.load_bias);
        assert_eq!(
            interpreter.tls_image,
            Some(LinuxTlsImageInfo {
                guest_addr: interpreter.load_bias + 0x2040,
                mem_size: 0x30,
                file_size: 0x18,
                align: 0x20,
            })
        );

        fs::remove_dir_all(&temp_dir)
            .unwrap_or_else(|err| panic!("temp dir cleanup failed: {err}"));
    }

    #[test]
    fn configured_root_prefix_resolves_external_program_interpreter() {
        if !cfg!(target_os = "linux") {
            return;
        }

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_else(|err| panic!("clock failed: {err}"))
            .as_nanos();
        let temp_dir = std::env::temp_dir().join(format!("cross86-loader-linux-rootfs-{stamp}"));
        let root_dir = temp_dir.join("rootfs");
        let main_path = temp_dir.join("external-guest");
        let interpreter_path = root_dir.join("lib64/ld-linux-test.so");
        fs::create_dir_all(root_dir.join("etc"))
            .unwrap_or_else(|err| panic!("root etc create failed: {err}"));
        fs::create_dir_all(root_dir.join("usr/bin"))
            .unwrap_or_else(|err| panic!("root usr create failed: {err}"));
        fs::create_dir_all(root_dir.join("lib64"))
            .unwrap_or_else(|err| panic!("root lib create failed: {err}"));
        fs::write(
            &interpreter_path,
            crate::elf::test_support::build_test_elf64(ElfImageKind::Dynamic, 0, None),
        )
        .unwrap_or_else(|err| panic!("interpreter write failed: {err}"));
        fs::write(
            &main_path,
            crate::elf::test_support::build_test_elf64(
                ElfImageKind::Dynamic,
                0,
                Some("/lib64/ld-linux-test.so"),
            ),
        )
        .unwrap_or_else(|err| panic!("main write failed: {err}"));

        let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        let root_prefix = root_dir.to_string_lossy().into_owned().into_bytes();
        process.set_guest_root_prefix(Some(root_prefix.clone()));
        let loaded = process
            .load_program_path(&main_path.to_string_lossy())
            .unwrap_or_else(|err| panic!("load failed: {err}"));

        let interpreter = loaded
            .interpreter
            .unwrap_or_else(|| panic!("missing interpreter info"));
        assert_eq!(
            interpreter.path,
            interpreter_path.to_string_lossy().into_owned()
        );
        assert_eq!(process.guest_root_prefix(), Some(root_prefix));

        fs::remove_dir_all(&temp_dir)
            .unwrap_or_else(|err| panic!("temp dir cleanup failed: {err}"));
    }
}
