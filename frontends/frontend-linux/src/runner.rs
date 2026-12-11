use alloc::borrow::ToOwned;
use alloc::vec;
use alloc::vec::Vec;
use core::error::Error;
use core::ffi::c_void;
use core::fmt;
use core::mem;

use backend_aarch64::{
    Aarch64Backend,
    cpuid::{CpuidTable, cross86_cpuid_helper},
};
use runtime::context::{Gpr, GuestContext, RFLAGS_TF};
use runtime::execution::{
    Backend, Engine, EngineError, EngineThread, ExecutionResult, ExitRecord, ExitTag,
    IntegerDivide, LegacyStateFormat,
};
use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};
use runtime::frontend::{FrontendThread, GuestMode};
use runtime::helpers::{
    XSAVE_AREA_ALIGNMENT, XstateByteRanges, integer_divide, legacy_state_written_ranges,
    restore_extended_state, restore_legacy_state, save_extended_state, save_legacy_state,
    xsave_area_size, xsave_read_ranges, xsave_written_ranges_in_mode,
};

use crate::{
    LinuxBackend, LinuxCloneRequest, LinuxCloneTlsMode, LinuxFrontend, LinuxInitialStack,
    LinuxInitialStackBuilder, LinuxProcess, LinuxProgram, LinuxSyscallDispatcher,
    LinuxSyscallOutcome, LinuxThread, LinuxTlsImageInfo, MappingPerms, MemoryOpError, abi,
    callret::guarded_callret_stack,
    fault::{LinuxHostFaultError, LinuxHostFaultThread},
    host_abi as libc,
    process::{GuestMemoryAccessError, StateReads},
    signal, snap,
    syscall::{
        CacheInvalidation, CapturedX64SyscallArgs, CapturedX86SyscallArgs, X64Sysno, X86Sysno,
    },
};

const PR_SET_NAME: i32 = 15;
const TASK_COMM_LEN: usize = 16;
const X64_TLS_TCB_OFFSET: u64 = 0x200;
const X64_TLS_DTV_SLOT_SIZE: u64 = 16;
const X64_TLS_TCB_CANARY_OFFSET: u64 = 0x28;
const X64_TLS_TCB_POINTER_GUARD_OFFSET: u64 = 0x30;
const X64_MAP_FIXED: u64 = 0x10;
const X64_MREMAP_FIXED: u64 = 0x2;

#[derive(Copy, Clone, Debug)]
struct LinuxTlsModule {
    image: LinuxTlsImageInfo,
}

#[derive(Debug)]
pub enum LinuxRunError<E> {
    MissingEntryPoint,
    Engine(EngineError<E>),
    HostFault { context: &'static str, errno: i32 },
    Stack(MemoryOpError),
}

impl<E> fmt::Display for LinuxRunError<E>
where
    E: fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingEntryPoint => write!(f, "process has no ELF entry point"),
            Self::Engine(err) => write!(f, "{err}"),
            Self::HostFault { context, errno } => write!(f, "{context}: errno {errno}"),
            Self::Stack(err) => write!(f, "{err}"),
        }
    }
}

impl<E> Error for LinuxRunError<E> where E: fmt::Debug + fmt::Display + 'static {}

impl<E> From<EngineError<E>> for LinuxRunError<E> {
    fn from(value: EngineError<E>) -> Self {
        Self::Engine(value)
    }
}

impl<E> From<MemoryOpError> for LinuxRunError<E> {
    fn from(value: MemoryOpError) -> Self {
        Self::Stack(value)
    }
}

impl<E> From<LinuxHostFaultError> for LinuxRunError<E> {
    fn from(value: LinuxHostFaultError) -> Self {
        let (context, errno) = match value {
            LinuxHostFaultError::Install { errno, .. } => {
                ("host rt_sigaction install failed", errno)
            }
            LinuxHostFaultError::StackLayoutUnavailable => {
                ("host signal stack layout unavailable", 0)
            }
            LinuxHostFaultError::StackMap { errno } => ("host signal stack mmap failed", errno),
            LinuxHostFaultError::StackProtect { errno } => {
                ("host signal stack guard-page setup failed", errno)
            }
            LinuxHostFaultError::StackRegister { errno } => {
                ("host sigaltstack registration failed", errno)
            }
        };
        Self::HostFault { context, errno }
    }
}

#[derive(Debug)]
pub enum LinuxRunState {
    ProcessExited(i32),
    ThreadExited(i32),
    Fault(ExecutionResult),
    Stopped(ExecutionResult),
    Clone {
        request: LinuxCloneRequest,
        orig_rax: u64,
        execution: ExecutionResult,
    },
    UnhandledSyscall {
        number: u64,
        execution: ExecutionResult,
    },
}

#[derive(Clone, Debug)]
pub struct LinuxCloneChild {
    request: LinuxCloneRequest,
    thread: LinuxThread,
    guest_context: GuestContext,
}

#[derive(Debug)]
pub struct LinuxProcessRunner<'a, B>
where
    B: Backend,
{
    process: LinuxProcess,
    backend: &'a Aarch64Backend,
    thread_engine: EngineThread<'a, B, LinuxFrontend, LinuxThread>,
    syscall_dispatcher: LinuxSyscallDispatcher,
    host_fault_thread: LinuxHostFaultThread,
    /// Immutable per-process values cached at construction so the hot loop
    /// does not take the process lock every block/syscall.
    cpuid_table_ptr: u64,
    xcr0: u64,
    guest_mode: GuestMode,
    trace_shared: Option<alloc::sync::Arc<snap::TraceShared>>,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum GuestExecution {
    Block,
    Instruction,
    CodeWriteRetry,
}

impl<'a, B> LinuxProcessRunner<'a, B>
where
    B: Backend,
{
    fn initialize_main_thread_tls(
        &mut self,
        guest_context: &mut GuestContext,
    ) -> Result<(), LinuxRunError<B::Error>> {
        if self.process.guest_mode() != runtime::frontend::GuestMode::X86_64
            || self.thread().fs_base() != 0
        {
            return Ok(());
        }

        let mut modules = Vec::new();
        if let Some(image) = self.process.main_image().and_then(|image| image.tls_image) {
            modules.push(LinuxTlsModule { image });
        }
        if let Some(image) = self.process.interpreter().and_then(|image| image.tls_image) {
            modules.push(LinuxTlsModule { image });
        }
        if modules.is_empty() {
            return Ok(());
        }

        let fs_base = initialize_x86_64_static_tls(&self.process, &modules)?;
        self.thread_mut().set_fs_base(fs_base);
        guest_context.fs_base = fs_base;
        Ok(())
    }

    fn sync_thread_segment_bases(&mut self, guest_context: &GuestContext) {
        let guest_mode = self
            .thread()
            .guest_mode_for_context(guest_context, self.process.guest_mode());
        self.thread_engine
            .frontend_thread_mut()
            .sync_segment_bases_from_guest_for_mode(guest_context, guest_mode);
    }

    #[must_use]
    pub fn process(&self) -> &LinuxProcess {
        &self.process
    }

    #[must_use]
    pub fn thread(&self) -> &LinuxThread {
        self.thread_engine.frontend_thread()
    }

    pub fn thread_mut(&mut self) -> &mut LinuxThread {
        self.thread_engine.frontend_thread_mut()
    }

    pub(crate) fn invalidate_debug_code(&mut self) -> usize {
        self.thread_engine.shared().invalidate_all()
    }

    pub fn seed_main_thread(
        &mut self,
        guest_context: &mut GuestContext,
        guest_rsp: u64,
    ) -> Result<(), LinuxRunError<B::Error>> {
        let entry = self
            .process
            .startup_entry_point()
            .ok_or(LinuxRunError::MissingEntryPoint)?;
        guest_context.rip = entry;
        guest_context.gpr[Gpr::Rsp.index()] = guest_rsp;
        Ok(())
    }

    pub fn seed_main_thread_from_stack(
        &mut self,
        guest_context: &mut GuestContext,
        stack: LinuxInitialStack,
    ) -> Result<(), LinuxRunError<B::Error>> {
        self.seed_main_thread(guest_context, stack.initial_rsp)
    }

    pub fn build_main_thread_stack<P>(
        &self,
        program: &P,
    ) -> Result<LinuxInitialStack, LinuxRunError<B::Error>>
    where
        P: LinuxProgram + ?Sized,
    {
        self.process.set_cmdline(program.argv().to_vec());
        set_initial_thread_name(program.exec_path());
        let stack = LinuxInitialStackBuilder::new(self.process.guest_mode())
            .argv(program.argv().iter().map(|value| value.as_slice()))
            .envp(program.envp().iter().map(|value| value.as_slice()))
            .with_process_auxv(&self.process, program.exec_path())?
            .build(&self.process)
            .map_err(LinuxRunError::from)?;
        Ok(stack)
    }

    pub fn build_and_seed_main_thread<P>(
        &mut self,
        guest_context: &mut GuestContext,
        program: &P,
    ) -> Result<LinuxInitialStack, LinuxRunError<B::Error>>
    where
        P: LinuxProgram + ?Sized,
    {
        let stack = self.build_main_thread_stack(program)?;
        self.initialize_main_thread_tls(guest_context)?;
        self.seed_main_thread_from_stack(guest_context, stack)?;
        Ok(stack)
    }

    pub fn setup_clone_child(
        &self,
        parent_guest_context: &GuestContext,
        request: LinuxCloneRequest,
    ) -> Result<LinuxCloneChild, i32> {
        let mut child_thread = self.thread().clone_for_guest_clone(&request);
        let mut child_guest_context =
            child_thread.clone_child_guest_context(parent_guest_context, &request);
        self.apply_clone_tls(request, &mut child_thread, &mut child_guest_context)?;
        Ok(LinuxCloneChild {
            request,
            thread: child_thread,
            guest_context: child_guest_context,
        })
    }

    fn apply_clone_tls(
        &self,
        request: LinuxCloneRequest,
        child_thread: &mut LinuxThread,
        child_guest_context: &mut GuestContext,
    ) -> Result<(), i32> {
        if !request.sets_tls() {
            return Ok(());
        }

        match request.tls_mode {
            LinuxCloneTlsMode::FsBase => {
                child_thread.set_fs_base(request.tls);
                child_guest_context.fs_base = request.tls;
                child_guest_context.segment_base_dirty &= !runtime::context::SEGMENT_BASE_DIRTY_FS;
                Ok(())
            }
            LinuxCloneTlsMode::UserDesc => crate::tls32::set_thread_area(
                &self.process,
                child_thread,
                child_guest_context,
                request.tls,
            ),
        }
    }
}

fn initialize_x86_64_static_tls(
    process: &LinuxProcess,
    modules: &[LinuxTlsModule],
) -> Result<u64, MemoryOpError> {
    let mut total_tls_data = 0_u64;
    let mut module_offsets = Vec::with_capacity(modules.len());
    for module in modules {
        let align = module.image.align.max(1).max(16);
        total_tls_data = align_up_u64(total_tls_data, align)?;
        total_tls_data = total_tls_data
            .checked_add(module.image.mem_size)
            .ok_or(MemoryOpError::AddressOverflow)?;
        module_offsets.push(total_tls_data);
    }

    let dtv_bytes = (modules.len() as u64)
        .checked_mul(X64_TLS_DTV_SLOT_SIZE)
        .ok_or(MemoryOpError::AddressOverflow)?;
    let total_bytes = total_tls_data
        .checked_add(X64_TLS_TCB_OFFSET)
        .and_then(|v| v.checked_add(dtv_bytes))
        .ok_or(MemoryOpError::AddressOverflow)?;
    let alloc_len = align_up_u64(total_bytes, process.host_page_size())?;
    let alloc_base = process.map_anonymous(
        None,
        alloc_len,
        MappingPerms::READ | MappingPerms::WRITE,
        Some("guest-tls".to_owned()),
    )?;
    let thread_pointer = alloc_base
        .checked_add(total_tls_data)
        .ok_or(MemoryOpError::AddressOverflow)?;
    let dtv_base = thread_pointer
        .checked_add(X64_TLS_TCB_OFFSET)
        .ok_or(MemoryOpError::AddressOverflow)?;

    for (module_index, module) in modules.iter().enumerate() {
        let offset = module_offsets[module_index];
        let block_base = thread_pointer
            .checked_sub(offset)
            .ok_or(MemoryOpError::AddressOverflow)?;
        if module.image.file_size != 0 {
            let mut template = vec![0_u8; module.image.file_size as usize];
            process
                .read_memory(module.image.guest_addr, &mut template)
                .map_err(|err| match err {
                    runtime::memory::FrontendMemoryError::Unmapped => {
                        MemoryOpError::UnmappedRange {
                            guest_start: module.image.guest_addr,
                            guest_end: module.image.guest_addr + module.image.file_size,
                        }
                    }
                    runtime::memory::FrontendMemoryError::NotExecutable => {
                        MemoryOpError::Host(crate::HostError {
                            errno: crate::abi::EFAULT,
                            context: "read guest TLS image",
                        })
                    }
                    runtime::memory::FrontendMemoryError::Fault => {
                        MemoryOpError::Host(crate::HostError {
                            errno: crate::abi::EFAULT,
                            context: "read guest TLS image",
                        })
                    }
                })?;
            process.write_memory(block_base, &template)?;
        }

        let dtv_entry_addr = dtv_base
            .checked_add((module_index as u64) * X64_TLS_DTV_SLOT_SIZE)
            .ok_or(MemoryOpError::AddressOverflow)?;
        process.write_memory(dtv_entry_addr, &block_base.to_le_bytes())?;
        process.write_memory(dtv_entry_addr + 8, &(module_index as u64).to_le_bytes())?;
    }

    process.write_memory(thread_pointer, &thread_pointer.to_le_bytes())?;
    process.write_memory(thread_pointer + 8, &dtv_base.to_le_bytes())?;
    process.write_memory(thread_pointer + 16, &thread_pointer.to_le_bytes())?;

    let mut guards = [0_u8; 16];
    let _ = crate::hostcalls::fill_random(&mut guards);
    process.write_memory(thread_pointer + X64_TLS_TCB_CANARY_OFFSET, &guards[..8])?;
    process.write_memory(
        thread_pointer + X64_TLS_TCB_POINTER_GUARD_OFFSET,
        &guards[8..16],
    )?;

    Ok(thread_pointer)
}

fn align_up_u64(value: u64, align: u64) -> Result<u64, MemoryOpError> {
    let align = align.max(1);
    let rounded = value
        .checked_add(align - 1)
        .ok_or(MemoryOpError::AddressOverflow)?;
    Ok(rounded & !(align - 1))
}

impl<'a> LinuxProcessRunner<'a, LinuxBackend> {
    #[must_use]
    pub fn new(
        engine: &'a Engine<LinuxBackend, LinuxFrontend>,
        backend: &'a Aarch64Backend,
        process: LinuxProcess,
    ) -> Self {
        let thread = process.new_thread();
        Self::with_thread(engine, backend, process, thread)
    }

    #[must_use]
    pub fn with_thread(
        engine: &'a Engine<LinuxBackend, LinuxFrontend>,
        backend: &'a Aarch64Backend,
        process: LinuxProcess,
        thread: LinuxThread,
    ) -> Self {
        let cpuid_table_ptr = process.cpuid_table_ptr();
        let xcr0 = unsafe { &*(cpuid_table_ptr as *const CpuidTable) }.xgetbv_xcr0();
        let guest_mode = process.guest_mode();
        let trace_shared = process.trace_shared();
        Self {
            syscall_dispatcher: LinuxSyscallDispatcher::new(process.clone()),
            process,
            backend,
            thread_engine: engine.new_thread_with_callret(thread, guarded_callret_stack()),
            host_fault_thread: LinuxHostFaultThread::default(),
            cpuid_table_ptr,
            xcr0,
            guest_mode,
            trace_shared,
        }
    }

    fn apply_pre_syscall_cache_invalidation(
        &mut self,
        guest_mode: GuestMode,
        guest_context: &GuestContext,
    ) {
        let invalidation = match guest_mode {
            GuestMode::X86_64 => self
                .pre_x64_syscall_cache_invalidation(CapturedX64SyscallArgs::capture(guest_context)),
            GuestMode::X86 => self
                .pre_x86_syscall_cache_invalidation(CapturedX86SyscallArgs::capture(guest_context)),
        };
        self.apply_cache_invalidation_request(invalidation);
    }

    fn pre_x64_syscall_cache_invalidation(
        &self,
        args: CapturedX64SyscallArgs,
    ) -> CacheInvalidation {
        let Some(syscall) = X64Sysno::from_nr(args.number()) else {
            return CacheInvalidation::Clean;
        };
        match syscall {
            X64Sysno::munmap | X64Sysno::mprotect | X64Sysno::pkey_mprotect => {
                self.pre_mapping_change_invalidation(args.arg0(), args.arg1())
            }
            X64Sysno::mmap if (args.arg3() & X64_MAP_FIXED) != 0 => {
                self.pre_mapping_change_invalidation(args.arg0(), args.arg1())
            }
            X64Sysno::mremap => {
                let mut invalidation =
                    self.pre_mapping_change_invalidation(args.arg0(), args.arg1());
                if (args.arg3() & X64_MREMAP_FIXED) != 0 {
                    let target = self.pre_mapping_change_invalidation(args.arg4(), args.arg2());
                    invalidation = merge_cache_invalidation(invalidation, target);
                }
                invalidation
            }
            _ => CacheInvalidation::Clean,
        }
    }

    fn pre_x86_syscall_cache_invalidation(
        &self,
        args: CapturedX86SyscallArgs,
    ) -> CacheInvalidation {
        let Some(syscall) = X86Sysno::from_nr(args.number()) else {
            return CacheInvalidation::Clean;
        };
        match syscall {
            X86Sysno::munmap | X86Sysno::mprotect => {
                self.pre_mapping_change_invalidation(args.arg0(), args.arg1())
            }
            X86Sysno::mmap => CacheInvalidation::All,
            X86Sysno::mmap2 if (args.arg3() & X64_MAP_FIXED) != 0 => {
                self.pre_mapping_change_invalidation(args.arg0(), args.arg1())
            }
            X86Sysno::mremap => {
                let mut invalidation =
                    self.pre_mapping_change_invalidation(args.arg0(), args.arg1());
                if (args.arg3() & X64_MREMAP_FIXED) != 0 {
                    let target = self.pre_mapping_change_invalidation(args.arg4(), args.arg2());
                    invalidation = merge_cache_invalidation(invalidation, target);
                }
                invalidation
            }
            _ => CacheInvalidation::Clean,
        }
    }

    fn pre_mapping_change_invalidation(&self, start: u64, len: u64) -> CacheInvalidation {
        if len == 0 {
            return CacheInvalidation::Clean;
        }
        if self.process.shared_executable_mirror_intersects(start, len) {
            return CacheInvalidation::All;
        }
        match self.executable_overlap(start, len) {
            Some((start, end)) => CacheInvalidation::Range { start, end },
            None => CacheInvalidation::Clean,
        }
    }

    fn executable_overlap(&self, start: u64, len: u64) -> Option<(u64, u64)> {
        if len == 0 {
            return None;
        }
        let (start, end) = self.affected_page_range(start, len)?;
        self.process
            .range_overlap_with_perms(start, end, MappingPerms::EXEC)
    }

    fn affected_page_range(&self, start: u64, len: u64) -> Option<(u64, u64)> {
        let page_size = self.process.host_page_size();
        let page_mask = !(page_size - 1);
        let end = start.checked_add(len)?;
        let end = end.checked_add(page_size - 1)? & page_mask;
        Some((start & page_mask, end))
    }

    fn apply_cache_invalidation(&mut self) {
        self.apply_cache_invalidation_request(self.syscall_dispatcher.take_cache_invalidation());
    }

    fn apply_cache_invalidation_request(&mut self, invalidation: CacheInvalidation) {
        match invalidation {
            CacheInvalidation::Clean => {}
            CacheInvalidation::All => {
                self.thread_engine.shared().invalidate_all();
            }
            CacheInvalidation::Range { start, end } => {
                self.thread_engine
                    .shared()
                    .invalidate_guest_range(start, end);
            }
        }
    }

    fn restart_syscall_after_signal(
        &self,
        guest_context: &mut GuestContext,
        syscall_rip: u64,
        orig_rax: u64,
        compat_int80: bool,
    ) -> bool {
        let Some(syscall) = X64Sysno::from_nr(orig_rax) else {
            return false;
        };
        if compat_int80
            || !syscall_restarts_after_signal(syscall)
            || guest_context.gpr[Gpr::Rax.index()] != (-(abi::EINTR as i64)) as u64
        {
            return false;
        }

        let pending = self.host_fault_thread.pending_async_signal_mask();
        if pending == 0 {
            return false;
        }
        let signal = pending.trailing_zeros() as i32 + 1;
        if !self
            .process
            .signal_action(signal)
            .is_some_and(|action| action.flags & libc::SA_RESTART as u64 != 0)
        {
            return false;
        }

        guest_context.gpr[Gpr::Rax.index()] = orig_rax;
        guest_context.rip = syscall_rip;
        true
    }

    pub(crate) fn prepare_vfork(&mut self) {
        self.syscall_dispatcher.prepare_vfork();
    }

    pub(crate) fn after_vfork_exec(&mut self) {
        self.host_fault_thread.after_vfork_exec();
    }

    pub(crate) fn after_process_clone_child(&mut self) {
        self.host_fault_thread.after_process_clone_child();
    }

    pub(crate) fn take_host_fault_thread(&mut self) -> LinuxHostFaultThread {
        mem::take(&mut self.host_fault_thread)
    }

    pub(crate) fn set_host_fault_thread(&mut self, host_fault_thread: LinuxHostFaultThread) {
        self.host_fault_thread = host_fault_thread;
    }

    pub(crate) fn bind_async_driver(
        &mut self,
        driver: *mut c_void,
        entry: unsafe extern "C" fn(*mut c_void, *mut GuestContext) -> !,
        group: Option<&alloc::sync::Arc<crate::fault::SplitLocks>>,
    ) {
        let id = self.thread().identity();
        let activity =
            self.host_fault_thread
                .bind_async_driver(driver, entry as usize as u64, group, id);
        self.thread_mut().activity = Some(activity);
    }

    fn run_guest_block(
        &mut self,
        guest_context: &mut GuestContext,
        execution: GuestExecution,
    ) -> Result<ExecutionResult, LinuxRunError<<LinuxBackend as runtime::compile::Compiler>::Error>>
    {
        let result = match execution {
            GuestExecution::Block => self.thread_engine.run_block(guest_context),
            GuestExecution::Instruction => self.thread_engine.run_block_single_step(guest_context),
            GuestExecution::CodeWriteRetry => self.thread_engine.retry_code_write(guest_context),
        };
        result.map_err(LinuxRunError::from)
    }

    pub fn run_until_event(
        &mut self,
        guest_context: &mut GuestContext,
    ) -> Result<LinuxRunState, LinuxRunError<<LinuxBackend as runtime::compile::Compiler>::Error>>
    {
        self.run_until_event_inner(guest_context, false)
    }

    pub(crate) fn run_debug_single_step(
        &mut self,
        guest_context: &mut GuestContext,
    ) -> Result<LinuxRunState, LinuxRunError<<LinuxBackend as runtime::compile::Compiler>::Error>>
    {
        self.run_until_event_inner(guest_context, true)
    }

    fn run_until_event_inner(
        &mut self,
        guest_context: &mut GuestContext,
        debug_single_step: bool,
    ) -> Result<LinuxRunState, LinuxRunError<<LinuxBackend as runtime::compile::Compiler>::Error>>
    {
        loop {
            self.sync_thread_segment_bases(guest_context);
            let code_write_retry = self.thread_engine.code_write_retry_pending();
            if !code_write_retry
                && let Some(pending) = self.host_fault_thread.take_pending_async_signal()
            {
                let process = self.process.clone();
                match signal::deliver_user_signal(
                    &process,
                    self.thread_engine.frontend_thread_mut(),
                    guest_context,
                    guest_context.rip,
                    pending.signal,
                    pending.siginfo,
                    pending.host_continuation,
                ) {
                    Ok(signal::FaultDelivery::Delivered) => continue,
                    Ok(signal::FaultDelivery::DefaultTerminate(signal)) => {
                        return Ok(LinuxRunState::ProcessExited(128 + signal));
                    }
                    Err(_) => {
                        return Err(LinuxRunError::HostFault {
                            context: "guest async signal delivery failed",
                            errno: 0,
                        });
                    }
                }
            }
            guest_context.runtime.cpuid_table_ptr = self.cpuid_table_ptr;
            guest_context.backend.xcr0 = self.xcr0;
            let fault_scope = self
                .host_fault_thread
                .enter_guest_execution_scope(
                    self.backend,
                    &self.process,
                    guest_context as *mut GuestContext,
                    self.guest_mode,
                )
                .map_err(LinuxRunError::from)?;
            let trap_flag_single_step = (guest_context.rflags_system & RFLAGS_TF) != 0;
            let execution_kind = if code_write_retry {
                GuestExecution::CodeWriteRetry
            } else if trap_flag_single_step || debug_single_step {
                GuestExecution::Instruction
            } else {
                GuestExecution::Block
            };
            let execution = self.run_guest_block(guest_context, execution_kind);
            drop(fault_scope);
            let mut execution = match execution {
                Ok(execution) => execution,
                Err(error) => {
                    if code_write_retry {
                        self.thread_engine
                            .pending_code_write()
                            .complete_instruction_retry();
                    }
                    return Err(error);
                }
            };
            self.sync_thread_segment_bases(guest_context);
            let Some(mut exit_tag) = execution.exit_record.exit_tag() else {
                if code_write_retry {
                    self.thread_engine
                        .pending_code_write()
                        .complete_instruction_retry();
                }
                return Ok(LinuxRunState::Stopped(execution));
            };
            if exit_tag == ExitTag::WriteFault {
                if self
                    .thread_engine
                    .handle_smc_fault(execution.exit_record.arg0)
                {
                    guest_context.runtime.fault = SynchronousFault::default();
                    continue;
                }

                let fault = mem::take(&mut guest_context.runtime.fault);
                if !fault.is_generated() {
                    return Err(LinuxRunError::from(EngineError::MissingSynchronousFault));
                }
                execution.exit_record.tag = ExitTag::Trap as u8;
                execution.synchronous_fault = Some(fault);
                exit_tag = ExitTag::Trap;
            }
            if code_write_retry {
                self.thread_engine
                    .pending_code_write()
                    .complete_instruction_retry();
            }

            if self.process.take_debug_interrupt() {
                return Ok(LinuxRunState::Stopped(debug_step_execution(
                    execution,
                    guest_context.rip,
                )));
            }
            match exit_tag {
                ExitTag::Cpuid => {
                    unsafe {
                        // SAFETY: the runner owns the context and installs the
                        // process CPUID table before every translated entry.
                        cross86_cpuid_helper(guest_context, 0);
                    }
                }
                ExitTag::Xsave | ExitTag::Xrstor | ExitTag::StateSave | ExitTag::StateRestore => {
                    let address = execution.exit_record.arg1;
                    let guest_mode = self
                        .thread()
                        .guest_mode_for_context(guest_context, self.guest_mode);
                    let fault = if matches!(exit_tag, ExitTag::Xsave | ExitTag::Xrstor) {
                        let write = exit_tag == ExitTag::Xsave;
                        let compact = write && execution.exit_record.reserved != 0;
                        execute_xstate(
                            &self.process,
                            guest_context,
                            guest_mode,
                            address,
                            write,
                            compact,
                        )
                    } else {
                        let format = LegacyStateFormat::decode(execution.exit_record.reserved)
                            .unwrap_or_else(|| {
                                unreachable!("backend emitted a valid state format")
                            });
                        execute_legacy_state(
                            &self.process,
                            guest_context,
                            guest_mode,
                            address,
                            exit_tag == ExitTag::StateSave,
                            format,
                        )
                    };
                    if let Some((fault, fault_addr)) = fault {
                        guest_context.rip = execution.exit_record.rip;
                        execution.exit_record =
                            ExitRecord::with_tag_rip(ExitTag::Trap, guest_context.rip);
                        execution.exit_record.arg0 = fault_addr;
                        execution.synchronous_fault = Some(fault);
                        return Ok(LinuxRunState::Fault(execution));
                    }
                }
                ExitTag::EnvironmentCall => {
                    unsafe {
                        // SAFETY: the runner owns a valid guest context and the
                        // bundled thunk ID is checked by the vDSO dispatcher.
                        crate::vdso_host::linux_vdso(
                            guest_context,
                            u64::from(execution.exit_record.reserved),
                        );
                    }
                }
                ExitTag::IntegerDivide => {
                    let operation = IntegerDivide::decode(execution.exit_record.reserved)
                        .unwrap_or_else(|| unreachable!("backend emitted a valid divide exit"));
                    unsafe {
                        // SAFETY: the runner owns a valid guest context.
                        integer_divide(guest_context, execution.exit_record.arg1, operation);
                    }
                    let fault = mem::take(&mut guest_context.runtime.fault);
                    if fault.is_generated() {
                        guest_context.rip = execution.exit_record.rip;
                        execution.exit_record =
                            ExitRecord::with_tag_rip(ExitTag::Trap, guest_context.rip);
                        execution.synchronous_fault = Some(fault);
                        return Ok(LinuxRunState::Fault(execution));
                    }
                }
                ExitTag::Syscall => {
                    // x86-64 SYSCALL stores the resume RIP in RCX. INT 0x80
                    // exits through a resolved Syscall record with RIP already
                    // set to the following instruction and must not clobber RCX.
                    let orig_rax = guest_context.gpr[Gpr::Rax.index()];
                    let compat_int80 = execution.exit_record.next_rip_in_arg0();
                    let next_rip = if compat_int80 {
                        guest_context.rip
                    } else {
                        guest_context.gpr[Gpr::Rcx.index()]
                    };
                    if compat_int80 {
                        // Entry stops must see and re-enter at the interrupt
                        // instruction. Normal dispatch below resumes at next_rip.
                        guest_context.rip = execution.exit_record.rip;
                    }
                    if snap::stop_on_syscall_entry(
                        self.trace_shared.as_ref(),
                        &self.process,
                        self.thread().identity().pid,
                        guest_context,
                        orig_rax,
                    ) {
                        continue;
                    }
                    if compat_int80 {
                        guest_context.rip = next_rip;
                    }
                    if snap::consume_sysemu_skip(
                        self.trace_shared.as_ref(),
                        self.thread().identity().pid,
                    ) {
                        snap::sync_after_host_stop(
                            &self.process,
                            self.thread().identity().pid,
                            guest_context,
                        );
                        guest_context.rip = next_rip;
                        continue;
                    }
                    let syscall_mode = if compat_int80 {
                        GuestMode::X86
                    } else {
                        self.guest_mode
                    };
                    if !compat_int80
                        && syscall_mode == GuestMode::X86_64
                        && self
                            .syscall_dispatcher
                            .dispatch_x86_64_cached_identity(self.thread(), guest_context)
                    {
                        if self.restart_syscall_after_signal(
                            guest_context,
                            execution.exit_record.rip,
                            orig_rax,
                            compat_int80,
                        ) {
                            continue;
                        }
                        guest_context.rip = next_rip;
                        if snap::stop_on_syscall_exit(
                            self.trace_shared.as_ref(),
                            &self.process,
                            self.thread().identity().pid,
                            guest_context,
                            orig_rax,
                        ) {
                            continue;
                        }
                        if debug_single_step {
                            return Ok(LinuxRunState::Stopped(debug_step_execution(
                                execution,
                                guest_context.rip,
                            )));
                        }
                        continue;
                    }
                    self.apply_pre_syscall_cache_invalidation(syscall_mode, guest_context);
                    let syscall_outcome = self.syscall_dispatcher.dispatch(
                        syscall_mode,
                        self.thread_engine.frontend_thread_mut(),
                        guest_context,
                    );
                    self.apply_cache_invalidation();
                    match syscall_outcome {
                        LinuxSyscallOutcome::Continue => {
                            if self.restart_syscall_after_signal(
                                guest_context,
                                execution.exit_record.rip,
                                orig_rax,
                                compat_int80,
                            ) {
                                continue;
                            }
                            guest_context.rip = next_rip;
                            if snap::stop_on_syscall_exit(
                                self.trace_shared.as_ref(),
                                &self.process,
                                self.thread().identity().pid,
                                guest_context,
                                orig_rax,
                            ) {
                                continue;
                            }
                            if debug_single_step {
                                return Ok(LinuxRunState::Stopped(debug_step_execution(
                                    execution,
                                    guest_context.rip,
                                )));
                            }
                            continue;
                        }
                        LinuxSyscallOutcome::RestoreContext => {
                            continue;
                        }
                        LinuxSyscallOutcome::ResumeHost {
                            continuation,
                            resume_host,
                        } => {
                            if continuation == 0 {
                                continue;
                            }
                            let host_signal_mask =
                                crate::signal::host_signal_mask(self.thread().signal_mask());
                            self.host_fault_thread.resume_host_signal(
                                continuation,
                                resume_host,
                                guest_context,
                                host_signal_mask,
                            );
                        }
                        LinuxSyscallOutcome::ProcessExit(code) => {
                            return Ok(LinuxRunState::ProcessExited(code));
                        }
                        LinuxSyscallOutcome::ThreadExit(code) => {
                            return Ok(LinuxRunState::ThreadExited(code));
                        }
                        LinuxSyscallOutcome::CloneRequested(request) => {
                            // The parent and the new task must both start in
                            // the shared domain before either can reenter JIT code.
                            if request.shares_vm() {
                                crate::host_tso::share_memory(guest_context);
                            }
                            snap::resume_at_syscall_exit(
                                &self.process,
                                self.thread().identity().pid,
                            );
                            guest_context.rip = next_rip;
                            return Ok(LinuxRunState::Clone {
                                request,
                                orig_rax,
                                execution,
                            });
                        }
                        LinuxSyscallOutcome::Unhandled(number) => {
                            return Ok(LinuxRunState::UnhandledSyscall { number, execution });
                        }
                    }
                }
                ExitTag::Trap => return Ok(LinuxRunState::Fault(execution)),
                ExitTag::WriteFault => {
                    unreachable!("write faults are classified before guest events")
                }
                ExitTag::StateChange => {}
                _ if !trap_flag_single_step && !debug_single_step => {
                    return Ok(LinuxRunState::Stopped(execution));
                }
                _ => {}
            }
            // Helpers above finish the current instruction. Deliver a step
            // only after they have committed state and ruled out a fault.
            if trap_flag_single_step {
                execution.exit_record = ExitRecord::with_tag_rip(ExitTag::Trap, guest_context.rip);
                execution.synchronous_fault = Some(SynchronousFault::with_cause(
                    TrapVector::Db,
                    ExceptionCause::DebugSingleStep,
                    0,
                ));
                return Ok(LinuxRunState::Fault(execution));
            }
            if debug_single_step {
                return Ok(LinuxRunState::Stopped(debug_step_execution(
                    execution,
                    guest_context.rip,
                )));
            }
        }
    }

    pub fn run_until_block(
        &mut self,
        guest_context: &mut GuestContext,
    ) -> Result<LinuxRunState, LinuxRunError<<LinuxBackend as runtime::compile::Compiler>::Error>>
    {
        loop {
            match self.run_until_event(guest_context)? {
                LinuxRunState::Stopped(execution)
                    if execution.exit_record.exit_tag() == Some(ExitTag::Debug) =>
                {
                    return Ok(LinuxRunState::Stopped(execution));
                }
                LinuxRunState::Stopped(_) => continue,
                state => return Ok(state),
            }
        }
    }
}

fn debug_step_execution(mut execution: ExecutionResult, guest_rip: u64) -> ExecutionResult {
    execution.exit_record = ExitRecord::with_tag_rip(ExitTag::Debug, guest_rip);
    execution.synchronous_fault = None;
    execution
}

fn syscall_restarts_after_signal(syscall: X64Sysno) -> bool {
    matches!(
        syscall,
        // Linux SA_RESTART applies to blocking file/socket I/O and wait-style
        // operations. Keep poll/select/ppoll/pselect/epoll/nanosleep out of
        // this list; Linux exposes EINTR for those even when SA_RESTART is set.
        X64Sysno::read
            | X64Sysno::write
            | X64Sysno::readv
            | X64Sysno::writev
            | X64Sysno::pread64
            | X64Sysno::pwrite64
            | X64Sysno::preadv
            | X64Sysno::pwritev
            | X64Sysno::preadv2
            | X64Sysno::pwritev2
            | X64Sysno::sendfile
            | X64Sysno::open
            | X64Sysno::openat
            | X64Sysno::openat2
            | X64Sysno::creat
            | X64Sysno::ioctl
            | X64Sysno::wait4
            | X64Sysno::waitid
            | X64Sysno::accept
            | X64Sysno::accept4
            | X64Sysno::connect
            | X64Sysno::sendto
            | X64Sysno::recvfrom
            | X64Sysno::sendmsg
            | X64Sysno::recvmsg
            | X64Sysno::sendmmsg
            | X64Sysno::recvmmsg
            | X64Sysno::futex
            | X64Sysno::futex_wait
            | X64Sysno::futex_waitv
    )
}

fn merge_cache_invalidation(
    left: CacheInvalidation,
    right: CacheInvalidation,
) -> CacheInvalidation {
    match (left, right) {
        (CacheInvalidation::All, _) | (_, CacheInvalidation::All) => CacheInvalidation::All,
        (CacheInvalidation::Clean, other) | (other, CacheInvalidation::Clean) => other,
        (
            CacheInvalidation::Range {
                start: left_start,
                end: left_end,
            },
            CacheInvalidation::Range {
                start: right_start,
                end: right_end,
            },
        ) => CacheInvalidation::Range {
            start: left_start.min(right_start),
            end: left_end.max(right_end),
        },
    }
}

fn execute_xstate(
    process: &LinuxProcess,
    guest_context: &mut GuestContext,
    guest_mode: GuestMode,
    guest_addr: u64,
    write: bool,
    compact: bool,
) -> Option<(SynchronousFault, u64)> {
    if guest_addr & (XSAVE_AREA_ALIGNMENT - 1) != 0 {
        return Some((SynchronousFault::exception(TrapVector::Gp), 0));
    }

    let area_size = xsave_area_size(guest_context);
    let read_ranges = if write {
        StateReads::Fixed(xsave_read_ranges(compact))
    } else {
        StateReads::Xrstor(guest_mode)
    };
    let write_ranges = if write {
        xsave_written_ranges_in_mode(guest_context, compact, guest_mode)
    } else {
        XstateByteRanges::empty()
    };
    let access = process.with_guest_state_range(
        guest_addr,
        area_size,
        guest_context,
        read_ranges,
        write_ranges,
        |guest_context, host_addr| unsafe {
            if write {
                save_extended_state(guest_context, host_addr, compact, guest_mode);
            } else {
                restore_extended_state(guest_context, host_addr, guest_mode);
            }
        },
    );
    state_fault(guest_context, access)
}

fn execute_legacy_state(
    process: &LinuxProcess,
    guest_context: &mut GuestContext,
    guest_mode: GuestMode,
    guest_addr: u64,
    write: bool,
    format: LegacyStateFormat,
) -> Option<(SynchronousFault, u64)> {
    if format == LegacyStateFormat::Fx && guest_addr & 15 != 0 {
        return Some((SynchronousFault::exception(TrapVector::Gp), 0));
    }

    let xmm_count = match guest_mode {
        GuestMode::X86 => 8,
        GuestMode::X86_64 => 16,
    };
    let ranges = legacy_state_written_ranges(format, xmm_count);
    let (read_ranges, write_ranges) = if write {
        (StateReads::Fixed(XstateByteRanges::empty()), ranges)
    } else {
        (StateReads::Fixed(ranges), XstateByteRanges::empty())
    };
    let access = process.with_guest_state_range(
        guest_addr,
        format.size(),
        guest_context,
        read_ranges,
        write_ranges,
        |guest_context, host_addr| unsafe {
            if write {
                save_legacy_state(guest_context, host_addr, format, xmm_count);
            } else {
                restore_legacy_state(guest_context, host_addr, format, xmm_count);
            }
        },
    );
    state_fault(guest_context, access)
}

fn state_fault(
    guest_context: &mut GuestContext,
    access: Result<(), (GuestMemoryAccessError, bool, u64)>,
) -> Option<(SynchronousFault, u64)> {
    if let Err((error, fault_write, addr)) = access {
        let present = error == GuestMemoryAccessError::Protection;
        let error_code = u16::from(present) | (u16::from(fault_write) << 1) | (1 << 2);
        let cause = if present {
            ExceptionCause::MemoryProtection
        } else {
            ExceptionCause::MemoryUnmapped
        };
        return Some((
            SynchronousFault::with_cause(TrapVector::Pf, cause, error_code),
            addr,
        ));
    }

    let fault = mem::take(&mut guest_context.runtime.fault);
    fault.is_generated().then_some((fault, 0))
}

impl LinuxCloneChild {
    #[must_use]
    pub fn request(&self) -> LinuxCloneRequest {
        self.request
    }

    #[must_use]
    pub fn thread(&self) -> &LinuxThread {
        &self.thread
    }

    #[must_use]
    pub fn guest_context(&self) -> &GuestContext {
        &self.guest_context
    }

    #[must_use]
    pub fn into_parts(self) -> (LinuxCloneRequest, LinuxThread, GuestContext) {
        (self.request, self.thread, self.guest_context)
    }
}

fn set_initial_thread_name(exec_path: &[u8]) {
    let Some(name) = exec_basename(exec_path) else {
        return;
    };
    let mut task_name = [0_u8; TASK_COMM_LEN];
    let copy_len = name.len().min(TASK_COMM_LEN - 1);
    task_name[..copy_len].copy_from_slice(&name[..copy_len]);
    let _ = crate::hostcalls::prctl(PR_SET_NAME, task_name.as_ptr() as usize, 0, 0, 0);
}

fn exec_basename(path: &[u8]) -> Option<&[u8]> {
    if path.is_empty() {
        return None;
    }
    Some(path.rsplit(|byte| *byte == b'/').next().unwrap_or(path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{FdMapping, FileIdentity};
    use crate::{
        LinuxCloneFlags, LinuxInvocation, LinuxMainImageInfo, LinuxRuntime, LinuxTlsImageInfo,
        SegmentBaseRegister,
    };
    use alloc::ffi::CString;
    use backend_aarch64::{HostFeatures, TranslationOptions};
    use runtime::code::CodeHeapConfig;
    use runtime::execution::EngineConfig;
    use runtime::frontend::GuestMode;

    fn test_runtime(process: LinuxProcess) -> LinuxRuntime {
        LinuxRuntime::new(
            process.clone(),
            HostFeatures::default(),
            TranslationOptions::default(),
            EngineConfig::default(),
            CodeHeapConfig::default(),
        )
    }

    fn test_runner<'a>(
        runtime: &'a LinuxRuntime,
        process: LinuxProcess,
    ) -> LinuxProcessRunner<'a, LinuxBackend> {
        LinuxProcessRunner::new(runtime.engine(), runtime.backend().as_ref(), process)
    }

    #[test]
    fn single_step_completes_helpers_and_preserves_faults() {
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let process = LinuxProcess::new(GuestMode::X86_64);
                let rip = process
                    .map_anonymous(
                        None,
                        process.host_page_size(),
                        MappingPerms::READ | MappingPerms::WRITE | MappingPerms::EXEC,
                        None,
                    )
                    .unwrap_or_else(|err| panic!("map code: {err}"));
                // CPUID, FXSAVE [RDI], NOP, HLT.
                process
                    .write_memory(rip, &[0x0f, 0xa2, 0x0f, 0xae, 0x07, 0x90, 0xf4])
                    .unwrap_or_else(|err| panic!("write code: {err}"));
                let data = process
                    .map_anonymous(
                        None,
                        process.host_page_size(),
                        MappingPerms::READ | MappingPerms::WRITE,
                        None,
                    )
                    .unwrap_or_else(|err| panic!("map data: {err}"));
                let runtime = test_runtime(process.clone());
                let mut runner = test_runner(&runtime, process);
                for tf in [false, true] {
                    let mut guest = GuestContext::default();
                    guest.rip = rip;
                    guest.gpr[Gpr::Rdi.index()] = data;
                    if tf {
                        guest.set_rflags(0x302);
                    }
                    for expected in [rip + 2, rip + 5] {
                        let state = runner
                            .run_until_event_inner(&mut guest, !tf)
                            .unwrap_or_else(|err| panic!("single step: {err:?}"));
                        match state {
                            LinuxRunState::Fault(result) if tf => assert_eq!(
                                result.synchronous_fault.and_then(|f| f.trap_vector()),
                                Some(TrapVector::Db)
                            ),
                            LinuxRunState::Stopped(result) if !tf => {
                                assert_eq!(result.exit_record.exit_tag(), Some(ExitTag::Debug))
                            }
                            other => panic!("unexpected step: {other:?}"),
                        }
                        assert_eq!(guest.rip, expected);
                    }
                    guest.rip = rip + 2;
                    guest.gpr[Gpr::Rdi.index()] = data + 1;
                    let state = runner
                        .run_until_event_inner(&mut guest, !tf)
                        .unwrap_or_else(|err| panic!("step fault: {err:?}"));
                    let LinuxRunState::Fault(result) = state else {
                        panic!("expected #GP")
                    };
                    assert_eq!(
                        result.synchronous_fault.and_then(|f| f.trap_vector()),
                        Some(TrapVector::Gp)
                    );
                    assert_eq!(guest.rip, rip + 2);
                }
            })
            .unwrap_or_else(|err| panic!("spawn: {err}"))
            .join()
            .unwrap_or_else(|err| std::panic::resume_unwind(err));
    }

    #[test]
    fn clone_switches_both_tasks_before_sharing_the_vm() {
        let process = LinuxProcess::new(GuestMode::X86_64);
        let rip = process
            .map_anonymous(
                None,
                process.host_page_size(),
                MappingPerms::READ | MappingPerms::WRITE | MappingPerms::EXEC,
                None,
            )
            .unwrap_or_else(|err| panic!("map syscall: {err}"));
        process
            .write_memory(rip, &[0x0f, 0x05, 0xf4])
            .unwrap_or_else(|err| panic!("write syscall: {err}"));
        let runtime = test_runtime(process.clone());
        let mut runner = test_runner(&runtime, process);
        for (flags, private) in [(17, true), (0x4111, false), (0x10900, false)] {
            let mut guest = GuestContext::default();
            guest.backend.private_memory = true;
            guest.rip = rip;
            guest.gpr[Gpr::Rax.index()] = X64Sysno::clone.nr();
            guest.gpr[Gpr::Rdi.index()] = flags;
            let state = runner
                .run_until_event(&mut guest)
                .unwrap_or_else(|err| panic!("clone dispatch: {err:?}"));
            let LinuxRunState::Clone { request, .. } = state else {
                panic!("missing clone request: {state:?}");
            };
            let child = runner
                .setup_clone_child(&guest, request)
                .unwrap_or_else(|err| panic!("clone child: {err}"));
            assert_eq!(guest.backend.private_memory, private);
            assert_eq!(child.guest_context().backend.private_memory, private);
        }
    }

    #[test]
    fn pre_syscall_invalidation_covers_mprotect_page() {
        let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        process
            .map_anonymous(
                Some(0x7000_0000),
                0x2000,
                MappingPerms::READ | MappingPerms::EXEC,
                Some("jit-code".to_owned()),
            )
            .unwrap_or_else(|err| panic!("exec mapping failed: {err}"));

        let runtime = test_runtime(process.clone());
        let runner = test_runner(&runtime, process);
        let args =
            CapturedX64SyscallArgs::new_for_test(X64Sysno::mprotect.nr(), 0x7000_0123, 1, 0, 0, 0);

        assert_eq!(
            runner.pre_x64_syscall_cache_invalidation(args),
            CacheInvalidation::Range {
                start: 0x7000_0000,
                end: 0x7000_1000,
            }
        );
    }

    #[test]
    fn pre_syscall_invalidation_covers_mremap_fixed_source_and_target() {
        let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        for (addr, name) in [(0x7100_0000, "jit-source"), (0x7200_0000, "jit-target")] {
            process
                .map_anonymous(
                    Some(addr),
                    0x1000,
                    MappingPerms::READ | MappingPerms::EXEC,
                    Some(name.to_owned()),
                )
                .unwrap_or_else(|err| panic!("exec mapping failed: {err}"));
        }

        let runtime = test_runtime(process.clone());
        let runner = test_runner(&runtime, process);
        let args = CapturedX64SyscallArgs::new_for_test(
            X64Sysno::mremap.nr(),
            0x7100_0000,
            0x1000,
            0x1000,
            X64_MREMAP_FIXED,
            0x7200_0000,
        );

        assert_eq!(
            runner.pre_x64_syscall_cache_invalidation(args),
            CacheInvalidation::Range {
                start: 0x7100_0000,
                end: 0x7200_1000,
            }
        );
    }

    #[test]
    fn pre_syscall_invalidation_covers_i386_mmap2_fixed_page() {
        let process = LinuxProcess::with_default_address_space(GuestMode::X86)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        process
            .map_anonymous(
                Some(0x7600_0000),
                0x2000,
                MappingPerms::READ | MappingPerms::EXEC,
                Some("jit-code".to_owned()),
            )
            .unwrap_or_else(|err| panic!("exec mapping failed: {err}"));

        let runtime = test_runtime(process.clone());
        let runner = test_runner(&runtime, process);
        let args = CapturedX86SyscallArgs::new_for_test(
            X86Sysno::mmap2.nr(),
            0x7600_0123,
            1,
            0,
            X64_MAP_FIXED,
            0,
            0,
        );

        assert_eq!(
            runner.pre_x86_syscall_cache_invalidation(args),
            CacheInvalidation::Range {
                start: 0x7600_0000,
                end: 0x7600_1000,
            }
        );
    }

    #[test]
    fn x64_clone_settls_sets_child_fs_base() {
        let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        let runtime = test_runtime(process.clone());
        let runner = test_runner(&runtime, process);
        let mut parent_guest = GuestContext::default();
        parent_guest.cs = 0x23;
        parent_guest.fs = 0x63;
        parent_guest.fs_base = 0x7000;
        parent_guest.segment_base_dirty = runtime::context::SEGMENT_BASE_DIRTY_FS;
        let request = LinuxCloneRequest {
            source: crate::LinuxCloneSource::Clone,
            raw_flags: LinuxCloneFlags::SETTLS.bits(),
            flags: LinuxCloneFlags::SETTLS,
            exit_signal: 0,
            child_stack: 0,
            stack_size: 0,
            parent_tid: 0,
            child_tid: 0,
            tls: 0x1234_5000,
            tls_mode: LinuxCloneTlsMode::FsBase,
            pidfd: 0,
            set_tid: 0,
            set_tid_size: 0,
            cgroup: 0,
            resume_rip: 0x401000,
        };

        let child = runner
            .setup_clone_child(&parent_guest, request)
            .unwrap_or_else(|errno| panic!("clone setup failed: {errno}"));

        assert_eq!(child.thread().fs_base(), 0x1234_5000);
        assert_eq!(child.guest_context().fs_base, 0x1234_5000);
        assert_eq!(
            child.guest_context().segment_base_dirty & runtime::context::SEGMENT_BASE_DIRTY_FS,
            0
        );
    }

    #[test]
    fn compat_clone_settls_installs_user_desc_in_x64_process() {
        let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        let desc_addr = process
            .map_anonymous(
                Some(0x3600_0000),
                0x1000,
                MappingPerms::READ | MappingPerms::WRITE,
                None,
            )
            .unwrap_or_else(|err| panic!("tls desc map failed: {err}"));
        let desc = crate::tls32::UserDesc {
            entry_number: 12,
            base_addr: 0x2468_9000,
            limit: 0x000f_ffff,
            flags: crate::tls32::UserDesc::SEG_32BIT
                | crate::tls32::UserDesc::LIMIT_IN_PAGES
                | crate::tls32::UserDesc::USEABLE,
        };
        crate::tls32::write_user_desc(&process, desc_addr, desc)
            .unwrap_or_else(|errno| panic!("tls desc write failed: {errno}"));

        let runtime = test_runtime(process.clone());
        let runner = test_runner(&runtime, process);
        let selector = desc.selector();
        let mut parent_guest = GuestContext::default();
        parent_guest.cs = 0x23;
        parent_guest.fs = selector;
        let request = LinuxCloneRequest {
            source: crate::LinuxCloneSource::Clone,
            raw_flags: LinuxCloneFlags::SETTLS.bits(),
            flags: LinuxCloneFlags::SETTLS,
            exit_signal: 0,
            child_stack: 0,
            stack_size: 0,
            parent_tid: 0,
            child_tid: 0,
            tls: desc_addr,
            tls_mode: LinuxCloneTlsMode::UserDesc,
            pidfd: 0,
            set_tid: 0,
            set_tid_size: 0,
            cgroup: 0,
            resume_rip: 0x401000,
        };

        let child = runner
            .setup_clone_child(&parent_guest, request)
            .unwrap_or_else(|errno| panic!("clone setup failed: {errno}"));

        assert_eq!(
            child
                .thread()
                .segment_selector_base(SegmentBaseRegister::Fs, selector),
            Some(0x2468_9000)
        );
        let mut guest = child.guest_context().clone();
        child
            .thread()
            .prepare_guest_context_for_mode(&mut guest, GuestMode::X86);
        assert_eq!(guest.fs_base, 0x2468_9000);
    }

    #[test]
    fn x86_clone_settls_installs_user_desc() {
        let process = LinuxProcess::with_default_address_space(GuestMode::X86)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        let desc_addr = process
            .map_anonymous(
                Some(0x45a0_0000),
                0x1000,
                MappingPerms::READ | MappingPerms::WRITE,
                None,
            )
            .unwrap_or_else(|err| panic!("tls desc map failed: {err}"));
        let desc = crate::tls32::UserDesc {
            entry_number: 12,
            base_addr: 0x1357_9000,
            limit: 0x000f_ffff,
            flags: crate::tls32::UserDesc::SEG_32BIT
                | crate::tls32::UserDesc::LIMIT_IN_PAGES
                | crate::tls32::UserDesc::USEABLE,
        };
        crate::tls32::write_user_desc(&process, desc_addr, desc)
            .unwrap_or_else(|errno| panic!("tls desc write failed: {errno}"));

        let runtime = test_runtime(process.clone());
        let runner = test_runner(&runtime, process);
        let selector = desc.selector();
        let mut parent_guest = GuestContext::default();
        parent_guest.fs = selector;
        let request = LinuxCloneRequest {
            source: crate::LinuxCloneSource::Clone,
            raw_flags: LinuxCloneFlags::SETTLS.bits(),
            flags: LinuxCloneFlags::SETTLS,
            exit_signal: 0,
            child_stack: 0,
            stack_size: 0,
            parent_tid: 0,
            child_tid: 0,
            tls: desc_addr,
            tls_mode: LinuxCloneTlsMode::UserDesc,
            pidfd: 0,
            set_tid: 0,
            set_tid_size: 0,
            cgroup: 0,
            resume_rip: 0x401000,
        };

        let child = runner
            .setup_clone_child(&parent_guest, request)
            .unwrap_or_else(|errno| panic!("clone setup failed: {errno}"));

        assert_eq!(
            child
                .thread()
                .segment_selector_base(SegmentBaseRegister::Fs, selector),
            Some(0x1357_9000)
        );
        let mut guest = child.guest_context().clone();
        child
            .thread()
            .prepare_guest_context_for_mode(&mut guest, GuestMode::X86);
        assert_eq!(guest.fs_base, 0x1357_9000);
    }

    #[test]
    fn pre_syscall_invalidation_handles_shared_executable_mirror() {
        let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        let fd = shared_test_memfd();
        let identity = file_identity(fd);
        process
            .map_file_backed_fd_with_sharing(
                Some(0x7300_0000),
                0x1000,
                FdMapping {
                    file_backed_len: 0x1000,
                    perms: MappingPerms::READ | MappingPerms::EXEC,
                    shared: true,
                    fd,
                    file_identity: identity,
                    file_offset: 0,
                    name: Some("jit-rx".to_owned()),
                },
            )
            .unwrap_or_else(|err| panic!("rx mapping failed: {err}"));
        process
            .map_file_backed_fd_with_sharing(
                Some(0x7400_0000),
                0x1000,
                FdMapping {
                    file_backed_len: 0x1000,
                    perms: MappingPerms::READ | MappingPerms::WRITE,
                    shared: true,
                    fd,
                    file_identity: identity,
                    file_offset: 0,
                    name: Some("jit-rw".to_owned()),
                },
            )
            .unwrap_or_else(|err| panic!("rw mapping failed: {err}"));

        let runtime = test_runtime(process.clone());
        let runner = test_runner(&runtime, process);
        let args =
            CapturedX64SyscallArgs::new_for_test(X64Sysno::mprotect.nr(), 0x7400_0000, 1, 0, 0, 0);

        assert_eq!(
            runner.pre_x64_syscall_cache_invalidation(args),
            CacheInvalidation::All,
        );
    }

    fn shared_test_memfd() -> i32 {
        let name = CString::new("cross86-runner-shared-mirror")
            .unwrap_or_else(|err| panic!("cstring failed: {err}"));
        let fd = crate::hostcalls::memfd_create(&name, 0)
            .unwrap_or_else(|errno| panic!("memfd_create failed: {errno}"));
        crate::hostcalls::ftruncate(fd, 0x1000)
            .unwrap_or_else(|errno| panic!("ftruncate failed: {errno}"));
        fd
    }

    fn file_identity(fd: i32) -> FileIdentity {
        let stat =
            crate::hostcalls::fstat(fd).unwrap_or_else(|errno| panic!("fstat failed: {errno}"));
        FileIdentity {
            dev: stat.st_dev,
            ino: stat.st_ino,
            size: u64::try_from(stat.st_size).unwrap_or_else(|_| panic!("file size is negative")),
            modified_sec: stat.st_mtime,
            modified_nsec: stat.st_mtime_nsec,
        }
    }

    #[test]
    fn new_main_thread_initializes_static_tls_and_fs_base() {
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
                    .unwrap_or_else(|err| panic!("process creation failed: {err}"));
                process.set_startup_entry_point(Some(0x401000));

                let tls_template_addr = process
                    .map_anonymous(
                        Some(0x6000_0000),
                        0x1000,
                        MappingPerms::READ | MappingPerms::WRITE,
                        Some("tls-template".to_owned()),
                    )
                    .unwrap_or_else(|err| panic!("tls template map failed: {err}"));
                process
                    .write_memory(tls_template_addr, &[1, 2, 3, 4])
                    .unwrap_or_else(|err| panic!("tls template write failed: {err}"));
                process.set_main_image_info(LinuxMainImageInfo {
                    load_bias: 0,
                    entry_point: 0x401000,
                    brk_base: 0x500000,
                    program_headers: None,
                    tls_image: Some(LinuxTlsImageInfo {
                        guest_addr: tls_template_addr,
                        mem_size: 0x20,
                        file_size: 0x4,
                        align: 0x10,
                    }),
                });

                let runtime = LinuxRuntime::new(
                    process.clone(),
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

                let fs_base = main_thread.runner().thread().fs_base();
                assert_ne!(fs_base, 0);
                assert_eq!(main_thread.guest_context().fs_base, fs_base);

                let mut tls_bytes = [0_u8; 0x20];
                process
                    .read_memory(fs_base - 0x20, &mut tls_bytes)
                    .unwrap_or_else(|err| panic!("tls bytes read failed: {err:?}"));
                assert_eq!(&tls_bytes[..4], &[1, 2, 3, 4]);
                assert!(tls_bytes[4..].iter().all(|byte| *byte == 0));

                let mut word = [0_u8; 8];
                process
                    .read_memory(fs_base, &mut word)
                    .unwrap_or_else(|err| panic!("tcb read failed: {err:?}"));
                assert_eq!(u64::from_le_bytes(word), fs_base);

                process
                    .read_memory(fs_base + 8, &mut word)
                    .unwrap_or_else(|err| panic!("dtv ptr read failed: {err:?}"));
                let dtv_base = u64::from_le_bytes(word);
                assert_eq!(dtv_base, fs_base + X64_TLS_TCB_OFFSET);

                process
                    .read_memory(fs_base + 16, &mut word)
                    .unwrap_or_else(|err| panic!("self read failed: {err:?}"));
                assert_eq!(u64::from_le_bytes(word), fs_base);

                process
                    .read_memory(dtv_base, &mut word)
                    .unwrap_or_else(|err| panic!("dtv[0] ptr read failed: {err:?}"));
                assert_eq!(u64::from_le_bytes(word), fs_base - 0x20);
            })
            .unwrap_or_else(|err| panic!("spawn test thread failed: {err}"))
            .join()
            .unwrap_or_else(|payload| panic!("tls test thread panicked: {payload:?}"));
    }

    #[test]
    fn xrstor_only_reads_present_components_across_pages() {
        let process = LinuxProcess::new(GuestMode::X86_64);
        let page = process.host_page_size();
        let base = process
            .map_anonymous(
                None,
                2 * page,
                MappingPerms::READ | MappingPerms::WRITE,
                None,
            )
            .unwrap_or_else(|err| panic!("map state: {err}"));
        let addr = base + page - 576;
        process
            .protect(base + page, page, MappingPerms::empty())
            .unwrap_or_else(|err| panic!("protect AVX area: {err}"));
        let mut ctx = GuestContext::default();
        ctx.backend.xcr0 = 7;
        ctx.gpr[Gpr::Rax.index()] = 4;
        ctx.set_ymm_hi_values([[1; 16]; 16]);
        assert!(
            execute_xstate(&process, &mut ctx, GuestMode::X86_64, addr, false, false).is_none()
        );
        assert_eq!(ctx.ymm_hi_values(), [[0; 16]; 16]);
        process
            .write_memory(addr + 512, &4u64.to_le_bytes())
            .unwrap_or_else(|err| panic!("write header: {err}"));
        let (fault, address) =
            execute_xstate(&process, &mut ctx, GuestMode::X86_64, addr, false, false)
                .unwrap_or_else(|| panic!("missing AVX fault"));
        assert_eq!(fault.trap_vector(), Some(TrapVector::Pf));
        assert_eq!(address, base + page);
    }

    #[test]
    fn cross_mapping_fxsave_and_xsave_preserve_unwritten_regions() {
        let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        let page_size = process.host_page_size();
        let page1 = process
            .map_anonymous(
                Some(0x4800_0000),
                page_size,
                MappingPerms::READ | MappingPerms::WRITE,
                None,
            )
            .unwrap_or_else(|err| panic!("map page1 failed: {err}"));
        let page2 = process
            .map_anonymous(
                Some(page1 + page_size),
                page_size,
                MappingPerms::READ | MappingPerms::WRITE,
                None,
            )
            .unwrap_or_else(|err| panic!("map page2 failed: {err}"));
        assert_eq!(page2, page1 + page_size);

        let guest_addr = page2 - 0x100;
        let sentinel = [0x5a_u8; 512];
        process
            .write_memory(guest_addr, &sentinel)
            .unwrap_or_else(|err| panic!("sentinel write failed: {err}"));
        process
            .protect(page2, page_size, MappingPerms::WRITE)
            .unwrap_or_else(|err| panic!("protect page2 write-only failed: {err}"));

        let mut ctx = GuestContext::default();
        ctx.fp_control = 0x037f;
        ctx.xmm[0] = [0x11_u8; 16];
        ctx.xmm[15] = [0xee_u8; 16];

        let fault = execute_legacy_state(
            &process,
            &mut ctx,
            GuestMode::X86_64,
            guest_addr,
            true,
            LegacyStateFormat::Fx,
        );
        assert!(fault.is_none());

        process
            .protect(page2, page_size, MappingPerms::READ | MappingPerms::WRITE)
            .unwrap_or_else(|err| panic!("restore page2 rw failed: {err}"));
        let mut saved = [0_u8; 512];
        process
            .read_memory(guest_addr, &mut saved)
            .unwrap_or_else(|err| panic!("read saved fxsave failed: {err:?}"));
        assert_eq!(&saved[0xa0..0xb0], &[0x11_u8; 16]);
        assert_eq!(&saved[0x190..0x1a0], &[0xee_u8; 16]);
        assert!(saved[464..512].iter().all(|&b| b == 0x5a));

        let xsave_addr = page2 - 0x180;
        let xsave_sentinel = [0x6b_u8; 0x340];
        process
            .write_memory(xsave_addr, &xsave_sentinel)
            .unwrap_or_else(|err| panic!("xsave sentinel write failed: {err}"));
        process
            .write_memory(xsave_addr + 0x200, &0x6_u64.to_le_bytes())
            .unwrap_or_else(|err| panic!("xstate_bv write failed: {err}"));

        ctx.backend.xcr0 = 0x7;
        ctx.gpr[Gpr::Rax.index()] = 0x1;
        ctx.gpr[Gpr::Rdx.index()] = 0;
        ctx.x87_tag_abridged = 1;
        let xsave_fault = execute_xstate(
            &process,
            &mut ctx,
            GuestMode::X86_64,
            xsave_addr,
            true,
            false,
        );
        assert!(xsave_fault.is_none());

        let mut xsave_out = [0_u8; 0x340];
        process
            .read_memory(xsave_addr, &mut xsave_out)
            .unwrap_or_else(|err| panic!("read xsave failed: {err:?}"));
        assert_eq!(
            u64::from_le_bytes(
                xsave_out[0x200..0x208]
                    .try_into()
                    .unwrap_or_else(|_| unreachable!())
            ),
            0x7
        );
        assert!(xsave_out[0xa0..0x1a0].iter().all(|&b| b == 0x6b));
        assert!(xsave_out[0x1a0..0x200].iter().all(|&b| b == 0x6b));
        assert!(xsave_out[0x208..0x240].iter().all(|&b| b == 0x6b));

        process
            .protect(page2, page_size, MappingPerms::READ)
            .unwrap_or_else(|err| panic!("protect page2 ro failed: {err}"));
        let ro_fault = execute_legacy_state(
            &process,
            &mut ctx,
            GuestMode::X86_64,
            guest_addr,
            true,
            LegacyStateFormat::Fx,
        );
        let (ro_fault, addr) =
            ro_fault.unwrap_or_else(|| panic!("expected write protection fault"));
        assert_eq!(addr, page2);
        assert_eq!(ro_fault.trap_vector(), Some(TrapVector::Pf));
        assert_eq!(ro_fault.error_code, 0b111);

        process
            .protect(page2, page_size, MappingPerms::WRITE)
            .unwrap_or_else(|err| panic!("protect page2 wo failed: {err}"));
        let wo_fault = execute_legacy_state(
            &process,
            &mut ctx,
            GuestMode::X86_64,
            guest_addr,
            false,
            LegacyStateFormat::Fx,
        );
        let (wo_fault, addr) = wo_fault.unwrap_or_else(|| panic!("expected read protection fault"));
        assert_eq!(addr, page2);
        assert_eq!(wo_fault.trap_vector(), Some(TrapVector::Pf));
        assert_eq!(wo_fault.error_code, 0b101);
    }
}
