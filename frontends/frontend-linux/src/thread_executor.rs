use alloc::boxed::Box;
use core::ffi::c_void;

use backend_aarch64::BackendError;
use runtime::context::GuestContext;
use runtime::execution::{EngineError, ExitTag};
use runtime::memory::FrontendMemoryError;

use crate::{
    LinuxBackend, LinuxCloneFlags, LinuxCloneRequest, LinuxProcess, LinuxProcessRunner,
    LinuxRunError, LinuxRunState, LinuxSharedRuntime, abi, allocator,
    debugger::{DebugSession, DebuggerResume, DebuggerStop},
    fault, hostcalls, signal, snap,
};

const EXIT_RUNTIME_FAILURE: i32 = 126;
const EXIT_GUEST_FAULT: i32 = 125;
const EXIT_UNHANDLED_SYSCALL: i32 = 38;
const HOST_THREAD_STACK_BYTES: usize = 2 * 1024 * 1024;
const HOST_THREAD_GUARD_BYTES: usize = 4096;
const BASE_HOST_THREAD_CLONE_FLAGS: usize = abi::CLONE_VM
    | abi::CLONE_FS
    | abi::CLONE_FILES
    | abi::CLONE_SIGHAND
    | abi::CLONE_SYSVSEM
    | abi::CLONE_THREAD;
const VFORK_BLOCK_MASK: u64 = !0;

struct ThreadStart {
    runtime: LinuxSharedRuntime,
    thread: crate::LinuxThread,
    guest: GuestContext,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct PendingDebugStep {
    skip_breakpoint_at: Option<u64>,
    stop_after: bool,
}

pub(crate) struct LinuxThreadExecutor<'a> {
    runtime: &'a LinuxSharedRuntime,
    runner: LinuxProcessRunner<'a, LinuxBackend>,
    guest: GuestContext,
    debugger: Option<DebugSession>,
    pending_debug_step: Option<PendingDebugStep>,
    next_debug_stop: Option<DebuggerStop>,
}

unsafe extern "C" fn async_signal_driver(driver: *mut c_void, guest: *mut GuestContext) -> ! {
    let executor = unsafe {
        // SAFETY: run() publishes its stable executor address for this host
        // thread and remains suspended while the signal driver is active.
        &mut *driver.cast::<LinuxThreadExecutor<'static>>()
    };
    debug_assert_eq!(guest, &mut executor.guest as *mut GuestContext);
    executor.drive()
}

impl<'a> LinuxThreadExecutor<'a> {
    pub(crate) fn new(
        runtime: &'a LinuxSharedRuntime,
        runner: LinuxProcessRunner<'a, LinuxBackend>,
        guest: GuestContext,
    ) -> Self {
        Self {
            runtime,
            runner,
            guest,
            debugger: None,
            pending_debug_step: None,
            next_debug_stop: None,
        }
    }

    pub(crate) fn with_debugger(mut self, debugger: Option<DebugSession>) -> Self {
        self.debugger = debugger;
        self
    }

    pub(crate) fn run(mut self) -> ! {
        self.init_thread();
        let driver = (&mut self as *mut Self).cast::<c_void>();
        self.runner.bind_async_driver(driver, async_signal_driver);
        let resume = self.debugger_stop(DebuggerStop::Entry);
        self.apply_debugger_resume(DebuggerStop::Entry, resume);

        self.drive()
    }

    fn drive(&mut self) -> ! {
        loop {
            match self.next_run_state() {
                Ok(LinuxRunState::ProcessExited(code)) => self.finish_process(code),
                Ok(LinuxRunState::ThreadExited(code)) => self.finish_thread(code),
                Ok(LinuxRunState::Clone {
                    request, orig_rax, ..
                }) => {
                    if let Err(errno) = self.clone_spawner().spawn(request) {
                        request.apply_parent_result(&mut self.guest, guest_errno(errno));
                    }
                    if snap::stop_on_syscall_exit(
                        self.runner.process().trace_shared().as_ref(),
                        self.runner.process(),
                        self.runner.thread().identity().pid,
                        &mut self.guest,
                        orig_rax,
                    ) {
                        continue;
                    }
                }
                Ok(LinuxRunState::UnhandledSyscall { .. }) => {
                    hostcalls::exit_group(EXIT_UNHANDLED_SYSCALL);
                }
                Ok(LinuxRunState::Fault(execution)) => {
                    let process = self.runner.process().clone();
                    let identity = self.runner.thread().identity();
                    if let Some(fault) = execution.synchronous_fault
                        && let Some(signal) = crate::guest_exception::signal(fault)
                    {
                        self.debugger_stop(DebuggerStop::Signal(signal));
                    }
                    if snap::is_traced(&process, identity.pid)
                        && execution.synchronous_fault.is_some_and(|fault| {
                            crate::guest_exception::signal(fault)
                                == Some(crate::guest_exception::SIGTRAP)
                                && fault.trap_number == runtime::fault::TrapVector::Bp as u8
                        })
                    {
                        let mut stopped = self.guest.clone();
                        stopped.rip = stopped.rip.saturating_add(1);
                        snap::write_signal_stop(&process, identity.pid, &stopped, 0, abi::SIGTRAP);
                        let _ = hostcalls::tgkill(identity.pid, identity.tid, abi::SIGTRAP);
                        snap::sync_after_host_stop(&process, identity.pid, &mut self.guest);
                        continue;
                    }
                    match signal::deliver_fault(
                        &process,
                        self.runner.thread_mut(),
                        &mut self.guest,
                        &execution,
                    ) {
                        Ok(signal::FaultDelivery::Delivered) => continue,
                        Ok(signal::FaultDelivery::DefaultTerminate(signal)) => {
                            terminate_by_host_signal(signal);
                        }
                        Err(_) => {
                            hostcalls::exit_group(EXIT_GUEST_FAULT);
                        }
                    }
                }
                Ok(LinuxRunState::Stopped(execution)) => {
                    if execution.exit_record.exit_tag() == Some(ExitTag::Debug)
                        && self.debugger.is_some()
                    {
                        let stop = self
                            .next_debug_stop
                            .take()
                            .unwrap_or(DebuggerStop::Breakpoint);
                        let resume = self.debugger_stop(stop);
                        self.apply_debugger_resume(stop, resume);
                        continue;
                    }
                    hostcalls::exit_group(EXIT_RUNTIME_FAILURE);
                }
                Err(err) => {
                    let diagnostic = alloc::format!("cross86: {err}\n");
                    let _ = hostcalls::write(2, diagnostic.as_bytes());
                    if let Some(signal) = guest_terminate_signal_for_error(&err) {
                        terminate_by_host_signal(signal);
                    }
                    hostcalls::exit_group(EXIT_RUNTIME_FAILURE);
                }
            }
        }
    }

    fn init_thread(&mut self) {
        let process = self.runner.process().clone();
        self.runner.thread_mut().refresh_identity_from_host();
        process.register_thread(self.runner.thread());
        self.runner.thread().write_child_tid_on_start(&process);
        let identity = self.runner.thread().identity();
        if identity.pid == identity.tid {
            snap::register_process(&process, identity.pid);
            snap::write_maps(&process, identity.pid);
        }
    }

    fn next_run_state(&mut self) -> Result<LinuxRunState, LinuxRunError<BackendError>> {
        loop {
            let Some(step) = self.pending_debug_step.take() else {
                return self.runner.run_until_block(&mut self.guest);
            };
            let state = self.run_debug_step(step)?;
            if step.stop_after && is_debug_stop(&state) {
                self.next_debug_stop = Some(DebuggerStop::SingleStep);
            }
            if !step.stop_after && is_debug_stop(&state) {
                continue;
            }
            return Ok(state);
        }
    }

    fn run_debug_step(
        &mut self,
        step: PendingDebugStep,
    ) -> Result<LinuxRunState, LinuxRunError<BackendError>> {
        let process = self.runner.process().clone();
        let _pause = step
            .skip_breakpoint_at
            .and_then(|rip| process.pause_debug_breakpoint(rip));
        self.runner.run_debug_single_step(&mut self.guest)
    }

    fn debugger_stop(&mut self, stop: DebuggerStop) -> DebuggerResume {
        let process = self.runner.process().clone();
        let tid = self.runner.thread().identity().tid;
        let generation = process.debug_breakpoint_generation();
        let Some(debugger) = self.debugger.as_mut() else {
            return DebuggerResume::Continue;
        };
        let resume = debugger.stop(&process, &mut self.guest, tid, stop);
        if matches!(resume, DebuggerResume::Detach | DebuggerResume::Kill) {
            process.clear_debug_breakpoints();
        }
        if process.debug_breakpoint_generation() != generation {
            self.runner.invalidate_debug_code();
        }
        match resume {
            DebuggerResume::Continue | DebuggerResume::Step => {}
            DebuggerResume::Detach => self.debugger = None,
            DebuggerResume::Kill => hostcalls::exit_group(128 + abi::SIGTRAP),
        }
        resume
    }

    fn apply_debugger_resume(&mut self, stop: DebuggerStop, resume: DebuggerResume) {
        match resume {
            DebuggerResume::Step => {
                let rip = self.guest.rip;
                let skip_breakpoint_at = self
                    .runner
                    .process()
                    .has_debug_breakpoint(rip)
                    .then_some(rip);
                self.pending_debug_step = Some(PendingDebugStep {
                    skip_breakpoint_at,
                    stop_after: true,
                });
            }
            DebuggerResume::Continue if stop == DebuggerStop::Breakpoint => {
                let rip = self.guest.rip;
                if self.runner.process().has_debug_breakpoint(rip) {
                    self.pending_debug_step = Some(PendingDebugStep {
                        skip_breakpoint_at: Some(rip),
                        stop_after: false,
                    });
                }
            }
            DebuggerResume::Continue | DebuggerResume::Detach | DebuggerResume::Kill => {}
        }
    }

    fn finish_process(&mut self, code: i32) -> ! {
        let process = self.runner.process().clone();
        let thread = self.runner.thread().clone();
        crate::robust::cleanup_exiting_thread(&process, &thread);
        process.unregister_thread(thread.identity().tid);
        self.runtime.runtime().shutdown_code_cache();
        if thread.identity().pid == thread.identity().tid {
            snap::unregister_process(&process, thread.identity().pid);
        }
        thread.clear_child_tid_on_exit(&process);
        hostcalls::exit_group(code);
    }

    fn finish_thread(&mut self, code: i32) -> ! {
        let process = self.runner.process().clone();
        let thread = self.runner.thread().clone();
        crate::robust::cleanup_exiting_thread(&process, &thread);
        process.unregister_thread(thread.identity().tid);
        if !process.has_registered_threads() {
            self.runtime.runtime().shutdown_code_cache();
        }
        thread.clear_child_tid_on_exit(&process);
        hostcalls::exit_thread(code);
    }

    fn clone_spawner(&mut self) -> CloneSpawner<'a, '_> {
        CloneSpawner::new(self.runtime, &mut self.runner, &mut self.guest)
    }
}

fn is_debug_stop(state: &LinuxRunState) -> bool {
    matches!(
        state,
        LinuxRunState::Stopped(execution)
            if execution.exit_record.exit_tag() == Some(ExitTag::Debug)
    )
}

fn terminate_by_host_signal(signal: i32) -> ! {
    let action = abi::HostKernelSigAction::default();
    let _ = hostcalls::rt_sigaction(signal, Some(&action), None);
    let mut host_mask = 0_u64;
    let _ = hostcalls::rt_sigprocmask(
        crate::abi::SIG_SETMASK,
        core::ptr::null(),
        &mut host_mask as *mut u64,
        core::mem::size_of::<u64>(),
    );
    if (1..=64).contains(&signal) {
        host_mask &= !(1_u64 << (signal - 1));
        let _ = hostcalls::rt_sigprocmask(
            crate::abi::SIG_SETMASK,
            &host_mask as *const u64,
            core::ptr::null_mut(),
            core::mem::size_of::<u64>(),
        );
    }
    let _ = hostcalls::tgkill(hostcalls::getpid(), hostcalls::gettid(), signal);
    hostcalls::exit_group(128 + signal);
}

fn guest_terminate_signal_for_error(
    err: &crate::runner::LinuxRunError<BackendError>,
) -> Option<i32> {
    match err {
        crate::runner::LinuxRunError::Engine(EngineError::Backend(BackendError::Frontend {
            error: FrontendMemoryError::NotExecutable,
            ..
        })) => Some(abi::SIGSEGV),
        _ => None,
    }
}

struct CloneSpawner<'rt, 'run> {
    runtime: &'rt LinuxSharedRuntime,
    runner: &'run mut LinuxProcessRunner<'rt, LinuxBackend>,
    guest: &'run mut GuestContext,
}

impl<'rt, 'run> CloneSpawner<'rt, 'run> {
    fn new(
        runtime: &'rt LinuxSharedRuntime,
        runner: &'run mut LinuxProcessRunner<'rt, LinuxBackend>,
        guest: &'run mut GuestContext,
    ) -> Self {
        Self {
            runtime,
            runner,
            guest,
        }
    }

    fn spawn(&mut self, request: LinuxCloneRequest) -> Result<(), i32> {
        let process = self.runner.process().clone();
        if let Err(errno) = self.validate(&process, request) {
            return Err(errno);
        }

        let clone_child = self.runner.setup_clone_child(self.guest, request)?;
        let (_, thread, child_guest) = clone_child.into_parts();

        if !request.is_thread() {
            return self.spawn_process_clone(process, request, thread, child_guest);
        }

        let start = Box::new(ThreadStart {
            runtime: self.runtime.clone(),
            thread,
            guest: child_guest,
        });

        let parent_tid = guest_tid_slot_ptr(&process, request.parent_tid);
        let child_tid_slot = guest_tid_slot_ptr(&process, request.child_tid);
        let (stack_base, stack_len, stack_top) = alloc_stack()?;
        let start_ptr = Box::into_raw(start).cast::<c_void>();
        let child_tid = match unsafe {
            hostcalls::spawn_host_thread(
                host_thread_clone_flags(request),
                stack_top,
                parent_tid,
                child_tid_slot,
                thread_entry,
                start_ptr,
            )
        } {
            Ok(child_tid) => child_tid,
            Err(errno) => {
                unsafe {
                    drop(Box::from_raw(start_ptr.cast::<ThreadStart>()));
                }
                let _ = hostcalls::munmap(stack_base, stack_len);
                return Err(errno);
            }
        };

        if request.writes_parent_tid() {
            write_tid(&process, request.parent_tid, child_tid)?;
        }
        request.apply_parent_result(self.guest, child_tid);
        Ok(())
    }

    fn spawn_process_clone(
        &mut self,
        process: LinuxProcess,
        request: LinuxCloneRequest,
        child_thread: crate::LinuxThread,
        child_guest: GuestContext,
    ) -> Result<(), i32> {
        let parent_tid = guest_tid_slot_ptr(&process, request.parent_tid);
        let child_tid = guest_tid_slot_ptr(&process, request.child_tid);
        let vfork_barrier = request.is_vfork().then(create_vfork_barrier).transpose()?;

        if request.uses_shared_host_vm() {
            return self.spawn_shared_vm_process_clone(
                request,
                parent_tid,
                child_tid,
                vfork_barrier,
                child_thread,
                child_guest,
            );
        }

        let flag_recipes_guard = backend_aarch64::lock_flag_recipe_pool_for_fork();
        let clone_result = unsafe {
            hostcalls::spawn_host_process(
                request.host_process_clone_flags(),
                core::ptr::null_mut(),
                parent_tid,
                core::ptr::null_mut(),
                child_tid,
            )
        };
        match clone_result {
            Ok(hostcalls::HostCloneProcessResult::Parent(child_pid)) => {
                drop(flag_recipes_guard);
                if let Some(option) = ptrace_clone_option(request) {
                    snap::inherit_ptrace_state(&process, hostcalls::getpid(), child_pid, option);
                }
                if let Some((read_fd, write_fd)) = vfork_barrier {
                    hostcalls::close_quietly(write_fd);
                    wait_for_vfork_child(read_fd);
                }
                request.apply_parent_result(self.guest, child_pid);
                Ok(())
            }
            Ok(hostcalls::HostCloneProcessResult::Child) => {
                unsafe { flag_recipes_guard.unlock_after_fork_child() };
                if let Some((read_fd, _)) = vfork_barrier {
                    hostcalls::close_quietly(read_fd);
                }
                allocator::reset_global_allocator_after_process_clone();
                fault::reset_after_process_clone();
                process.unlock_after_fork_child();
                self.runner.after_process_clone_child();
                let fault_thread = self.runner.take_host_fault_thread();
                let child_runtime = self.runtime.recreate_for_process_clone();
                resume_process_clone_child(child_runtime, child_thread, child_guest, fault_thread)
            }
            Err(errno) => {
                drop(flag_recipes_guard);
                if let Some((read_fd, write_fd)) = vfork_barrier {
                    hostcalls::close_quietly(read_fd);
                    hostcalls::close_quietly(write_fd);
                }
                Err(errno)
            }
        }
    }

    fn spawn_shared_vm_process_clone(
        &mut self,
        request: LinuxCloneRequest,
        parent_tid: *mut u32,
        child_tid: *mut u32,
        vfork_barrier: Option<(i32, i32)>,
        child_thread: crate::LinuxThread,
        child_guest: GuestContext,
    ) -> Result<(), i32> {
        let start = Box::new(ThreadStart {
            runtime: self.runtime.clone(),
            thread: child_thread,
            guest: child_guest,
        });
        let (stack_base, stack_len, stack_top) = alloc_stack()?;
        let start_ptr = Box::into_raw(start).cast::<c_void>();

        match unsafe {
            hostcalls::spawn_host_process_on_stack(
                request.host_process_clone_flags(),
                stack_top,
                parent_tid,
                child_tid,
                process_clone_entry,
                start_ptr,
            )
        } {
            Ok(child_pid) => {
                if let Some(option) = ptrace_clone_option(request) {
                    snap::inherit_ptrace_state(
                        self.runner.process(),
                        hostcalls::getpid(),
                        child_pid,
                        option,
                    );
                }
                if let Some((read_fd, write_fd)) = vfork_barrier {
                    hostcalls::close_quietly(write_fd);
                    wait_for_vfork_child(read_fd);
                }
                request.apply_parent_result(self.guest, child_pid);
                Ok(())
            }
            Err(errno) => {
                if let Some((read_fd, write_fd)) = vfork_barrier {
                    hostcalls::close_quietly(read_fd);
                    hostcalls::close_quietly(write_fd);
                }
                unsafe {
                    drop(Box::from_raw(start_ptr.cast::<ThreadStart>()));
                }
                let _ = hostcalls::munmap(stack_base, stack_len);
                Err(errno)
            }
        }
    }

    fn validate(&self, process: &LinuxProcess, request: LinuxCloneRequest) -> Result<(), i32> {
        if request.requests_pidfd()
            || request.set_tid != 0
            || request.set_tid_size != 0
            || request.cgroup != 0
        {
            return Err(abi::EOPNOTSUPP);
        }
        if request.is_thread() && !request.shares_vm() {
            return Err(abi::ENOSYS);
        }
        if request.is_thread() {
            self.validate_thread_clone(process, request)
        } else {
            self.validate_process_clone(process, request)
        }
    }

    fn validate_thread_clone(
        &self,
        process: &LinuxProcess,
        request: LinuxCloneRequest,
    ) -> Result<(), i32> {
        if request.sets_tls() && !is_valid_guest_tls(request.tls) {
            return Err(abi::EPERM);
        }
        if request.writes_parent_tid() {
            check_tid_slot(process, request.parent_tid)?;
        }
        if request.writes_child_tid() || request.clears_child_tid() {
            check_tid_slot(process, request.child_tid)?;
        }
        Ok(())
    }

    fn validate_process_clone(
        &self,
        process: &LinuxProcess,
        request: LinuxCloneRequest,
    ) -> Result<(), i32> {
        if request.is_thread() || request.flags.contains(LinuxCloneFlags::THREAD) {
            return Err(abi::ENOSYS);
        }
        if request.sets_tls() && !is_valid_guest_tls(request.tls) {
            return Err(abi::EPERM);
        }
        if request.writes_parent_tid() {
            check_tid_slot(process, request.parent_tid)?;
        }
        if request.writes_child_tid() || request.clears_child_tid() {
            check_tid_slot(process, request.child_tid)?;
        }
        Ok(())
    }
}

fn host_thread_clone_flags(request: LinuxCloneRequest) -> usize {
    let mut flags = BASE_HOST_THREAD_CLONE_FLAGS;
    if request.writes_parent_tid() {
        flags |= LinuxCloneFlags::PARENT_SETTID.bits() as usize;
    }
    if request.writes_child_tid() {
        flags |= LinuxCloneFlags::CHILD_SETTID.bits() as usize;
    }
    if request.clears_child_tid() {
        flags |= LinuxCloneFlags::CHILD_CLEARTID.bits() as usize;
    }
    flags
}

fn ptrace_clone_option(request: LinuxCloneRequest) -> Option<u64> {
    if request.flags.contains(LinuxCloneFlags::UNTRACED) {
        return None;
    }
    if request.is_vfork() {
        return Some(abi::PTRACE_O_TRACEVFORK);
    }
    if request.shares_vm() {
        return Some(abi::PTRACE_O_TRACECLONE);
    }
    Some(abi::PTRACE_O_TRACEFORK)
}

fn create_vfork_barrier() -> Result<(i32, i32), i32> {
    let mut fds = [-1_i32; 2];
    hostcalls::pipe2(&mut fds, abi::O_CLOEXEC)?;
    Ok((fds[0], fds[1]))
}

fn wait_for_vfork_child(read_fd: i32) {
    let mut poll_fd = abi::HostPollFd {
        fd: read_fd,
        events: abi::POLLIN
            | abi::POLLOUT
            | abi::POLLRDHUP
            | abi::POLLERR
            | abi::POLLHUP
            | abi::POLLNVAL,
        revents: 0,
    };
    loop {
        match hostcalls::ppoll(
            &mut poll_fd,
            1,
            core::ptr::null(),
            &VFORK_BLOCK_MASK,
            core::mem::size_of::<u64>(),
        ) {
            Ok(_) => break,
            Err(abi::EINTR) => continue,
            Err(_) => break,
        }
    }
    hostcalls::close_quietly(read_fd);
}

unsafe extern "C" fn thread_entry(arg: *mut c_void) -> ! {
    let start = unsafe { Box::from_raw(arg.cast::<ThreadStart>()) };
    let ThreadStart {
        runtime,
        thread,
        guest,
    } = *start;
    let runner = runtime.new_runner_for_thread(thread);
    LinuxThreadExecutor::new(&runtime, runner, guest).run()
}

unsafe extern "C" fn process_clone_entry(arg: *mut c_void) -> ! {
    let start = unsafe { Box::from_raw(arg.cast::<ThreadStart>()) };
    let ThreadStart {
        runtime,
        thread,
        guest,
    } = *start;
    resume_shared_vm_clone_child(runtime, thread, guest)
}

fn resume_process_clone_child(
    runtime: LinuxSharedRuntime,
    thread: crate::LinuxThread,
    guest: GuestContext,
    fault_thread: crate::fault::LinuxHostFaultThread,
) -> ! {
    let process = runtime.runtime().process().clone();
    let mut runner = runtime.new_runner_for_thread(thread);
    runner.set_host_fault_thread(fault_thread);
    runner.thread_mut().refresh_identity_from_host();
    process.reset_threads_after_fork_child(runner.thread());
    runner.thread().write_child_tid_on_start(&process);
    LinuxThreadExecutor::new(&runtime, runner, guest).run()
}

fn resume_shared_vm_clone_child(
    runtime: LinuxSharedRuntime,
    thread: crate::LinuxThread,
    guest: GuestContext,
) -> ! {
    let runner = runtime.new_runner_for_thread(thread);
    LinuxThreadExecutor::new(&runtime, runner, guest).run()
}

fn check_tid_slot(process: &LinuxProcess, guest_addr: u64) -> Result<(), i32> {
    if guest_addr == 0 {
        return Ok(());
    }
    if process
        .host_address_for_guest_range(guest_addr, 4)
        .is_none()
    {
        return Err(abi::EFAULT);
    }
    Ok(())
}

fn guest_tid_slot_ptr(process: &LinuxProcess, guest_addr: u64) -> *mut u32 {
    process
        .host_address_for_guest_range(guest_addr, 4)
        .map_or(core::ptr::null_mut(), |addr| addr as usize as *mut u32)
}

fn is_valid_guest_tls(tls: u64) -> bool {
    tls < (1_u64 << 47)
}

fn write_tid(process: &LinuxProcess, guest_addr: u64, tid: u64) -> Result<(), i32> {
    if guest_addr == 0 {
        return Err(abi::EFAULT);
    }
    process
        .write_memory(guest_addr, &(tid as u32).to_le_bytes())
        .map_err(|_| abi::EFAULT)
}

fn guest_errno(errno: i32) -> u64 {
    (-(errno as i64)) as u64
}

fn alloc_stack() -> Result<(*mut c_void, usize, *mut c_void), i32> {
    let stack_len = HOST_THREAD_GUARD_BYTES + HOST_THREAD_STACK_BYTES;
    let stack_base = hostcalls::mmap(
        core::ptr::null_mut(),
        stack_len,
        abi::PROT_READ | abi::PROT_WRITE,
        abi::MAP_PRIVATE | abi::MAP_ANON,
        -1,
        0,
    )?;
    if let Err(errno) = hostcalls::mprotect(stack_base, HOST_THREAD_GUARD_BYTES, abi::PROT_NONE) {
        let _ = hostcalls::munmap(stack_base, stack_len);
        return Err(errno);
    }
    let stack_top = (stack_base as usize + stack_len) as *mut c_void;
    Ok((stack_base, stack_len, stack_top))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LinuxCloneTlsMode;

    #[test]
    fn host_thread_clone_flags_forward_tid_slots_without_guest_tls() {
        let request = LinuxCloneRequest::from_clone_syscall(
            (LinuxCloneFlags::VM
                | LinuxCloneFlags::THREAD
                | LinuxCloneFlags::SETTLS
                | LinuxCloneFlags::PARENT_SETTID
                | LinuxCloneFlags::CHILD_SETTID
                | LinuxCloneFlags::CHILD_CLEARTID)
                .bits(),
            0x7000_0000,
            0x7100_0000,
            0x7200_0000,
            0x7300_0000,
            LinuxCloneTlsMode::FsBase,
            0x401234,
        );

        let flags = host_thread_clone_flags(request);

        assert_eq!(
            flags & BASE_HOST_THREAD_CLONE_FLAGS,
            BASE_HOST_THREAD_CLONE_FLAGS
        );
        assert_ne!(flags & LinuxCloneFlags::PARENT_SETTID.bits() as usize, 0);
        assert_ne!(flags & LinuxCloneFlags::CHILD_SETTID.bits() as usize, 0);
        assert_ne!(flags & LinuxCloneFlags::CHILD_CLEARTID.bits() as usize, 0);
        assert_eq!(flags & LinuxCloneFlags::SETTLS.bits() as usize, 0);
    }
}
