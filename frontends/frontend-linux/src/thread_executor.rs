use alloc::boxed::Box;
use core::ffi::c_void;
use core::mem::ManuallyDrop;
use core::ptr::NonNull;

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
const BASE_HOST_THREAD_CLONE_FLAGS: usize = abi::CLONE_VM
    | abi::CLONE_FS
    | abi::CLONE_FILES
    | abi::CLONE_SIGHAND
    | abi::CLONE_SYSVSEM
    | abi::CLONE_THREAD;
const VFORK_BLOCK_MASK: u64 = !0;

struct HostStack {
    base: *mut c_void,
    len: usize,
}

impl HostStack {
    fn top(&self) -> *mut c_void {
        self.base.wrapping_byte_add(self.len)
    }
}

struct CloneResources {
    runtime: LinuxSharedRuntime,
    stack: HostStack,
}

struct ThreadStart {
    resources: CloneResources,
    thread: crate::LinuxThread,
    guest: GuestContext,
}

enum GuestExit {
    Thread(i32),
    Group(i32),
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
    clone_resources: Option<NonNull<CloneResources>>,
}

unsafe extern "C" fn async_signal_driver(driver: *mut c_void, guest: *mut GuestContext) -> ! {
    // SAFETY: run() keeps this slot on the suspended host stack. The signal
    // driver either resumes the interrupted code or takes the same exit path.
    let slot = unsafe { &mut *driver.cast::<Option<LinuxThreadExecutor<'static>>>() };
    debug_assert_eq!(Some(guest), slot.as_mut().map(|exec| &raw mut exec.guest));
    LinuxThreadExecutor::drive_to_exit(slot)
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
            clone_resources: None,
        }
    }

    pub(crate) fn with_debugger(mut self, debugger: Option<DebugSession>) -> Self {
        self.debugger = debugger;
        self
    }

    pub(crate) fn run(mut self) -> ! {
        self.init_thread();
        let resume = self.debugger_stop(DebuggerStop::Entry);
        self.apply_debugger_resume(DebuggerStop::Entry, resume);

        let mut slot = Some(self);
        let driver = (&raw mut slot).cast::<c_void>();
        let executor = slot.as_ref().unwrap_or_else(|| unreachable!());
        executor
            .runner
            .bind_async_driver(driver, async_signal_driver);
        Self::drive_to_exit(&mut slot)
    }

    fn drive_to_exit(slot: &mut Option<Self>) -> ! {
        let executor = slot.as_mut().unwrap_or_else(|| unreachable!());
        let exit = executor.drive();
        let mask = u64::MAX;
        if hostcalls::rt_sigprocmask(
            abi::SIG_SETMASK,
            &mask,
            core::ptr::null_mut(),
            size_of::<u64>(),
        )
        .is_err()
        {
            hostcalls::exit_group(EXIT_RUNTIME_FAILURE);
        }
        // Once host signals are blocked, no new driver can borrow the runner
        // or use the signal stack while its owner is being destroyed.
        let executor = slot.take().unwrap_or_else(|| unreachable!());
        executor.finish(exit)
    }

    fn drive(&mut self) -> GuestExit {
        loop {
            match self.next_run_state() {
                Ok(LinuxRunState::ProcessExited(code)) => return GuestExit::Group(code),
                Ok(LinuxRunState::ThreadExited(code)) => return GuestExit::Thread(code),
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

    fn finish(self, exit: GuestExit) -> ! {
        let (code, group) = match exit {
            GuestExit::Thread(code) => (code, false),
            GuestExit::Group(code) => (code, true),
        };
        let process = self.runner.process();
        let thread = self.runner.thread();
        let identity = thread.identity();
        crate::robust::cleanup_exiting_thread(process, thread);
        process.unregister_thread(identity.tid);
        if group || !process.has_registered_threads() {
            self.runtime.runtime().shutdown_code_cache();
        }
        if group && identity.pid == identity.tid {
            snap::unregister_process(process, identity.pid);
        }
        // The guest can replace or cancel CLONE_CHILD_CLEARTID. Let the
        // kernel clear the final slot once, after the stack has gone away.
        let clear_tid = thread
            .clear_child_tid()
            .map_or(core::ptr::null_mut(), |addr| {
                guest_tid_slot_ptr(process, addr)
            });
        if hostcalls::set_tid_address(clear_tid).is_err() {
            thread.clear_child_tid_on_exit(process);
        }
        let resources = self.clone_resources;
        drop(self);

        let stack = resources.map(|resources| {
            // SAFETY: thread_entry keeps the owner in ManuallyDrop on this
            // stack. The runner is gone and this path never resumes it.
            let CloneResources { runtime, stack } = unsafe { resources.read() };
            drop(runtime);
            stack
        });
        allocator::release_thread_cache();
        if let Some(stack) = stack {
            // SAFETY: only cloned tasks own such a mapping. No further Rust
            // code, signal handlers or destructors can run on this stack.
            unsafe { hostcalls::unmap_stack_and_exit(stack.base, stack.len, code, group) }
        }
        if group {
            hostcalls::exit_group(code)
        }
        hostcalls::exit_thread(code)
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

        if !request.is_thread() && !request.uses_shared_host_vm() {
            return self.spawn_process_clone(process, request, thread, child_guest);
        }

        let flags = if request.is_thread() {
            host_thread_clone_flags(request)
        } else {
            request.host_process_clone_flags()
        };
        let stack = alloc_stack()?;
        let stack_top = stack.top();
        let start = Box::new(ThreadStart {
            resources: CloneResources {
                runtime: self.runtime.clone(),
                stack,
            },
            thread,
            guest: child_guest,
        });

        let parent_tid = guest_tid_slot_ptr(&process, request.parent_tid);
        let child_tid_slot = guest_tid_slot_ptr(&process, request.child_tid);
        let start_ptr = Box::into_raw(start).cast::<c_void>();
        let child_tid = match unsafe {
            hostcalls::spawn_host_thread(
                flags,
                stack_top,
                parent_tid,
                child_tid_slot,
                thread_entry,
                start_ptr,
            )
        } {
            Ok(child_tid) => child_tid,
            Err(errno) => {
                // No child took ownership of the allocation or the stack.
                let start = unsafe { Box::from_raw(start_ptr.cast::<ThreadStart>()) };
                let stack = &start.resources.stack;
                let _ = hostcalls::munmap(stack.base, stack.len);
                return Err(errno);
            }
        };

        // CLONE_PARENT_SETTID already published the TID before the child
        // started. A second write could race a fast child's exit and undo
        // the kernel's clear when both flags refer to the same address.
        if !request.is_thread()
            && let Some(option) = ptrace_clone_option(request)
        {
            snap::inherit_ptrace_state(&process, hostcalls::getpid(), child_tid, option);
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
            process
                .with_host_memory_range(request.parent_tid, 4, crate::MappingPerms::WRITE, |_| ())
                .map_err(|_| abi::EFAULT)?;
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
    // SAFETY: successful clone transfers the start allocation to this task.
    let ThreadStart {
        resources,
        thread,
        guest,
    } = unsafe { *Box::from_raw(arg.cast::<ThreadStart>()) };
    let mut resources = ManuallyDrop::new(resources);
    let owner = NonNull::from(&mut *resources);
    let runtime = &resources.runtime;
    let runner = runtime.new_runner_for_thread(thread);
    let mut executor = LinuxThreadExecutor::new(runtime, runner, guest);
    executor.clone_resources = Some(owner);
    executor.run()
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

fn guest_errno(errno: i32) -> u64 {
    (-(errno as i64)) as u64
}

fn alloc_stack() -> Result<HostStack, i32> {
    let guard = hostcalls::page_size() as usize;
    let stack_len = guard + HOST_THREAD_STACK_BYTES;
    let stack_base = hostcalls::mmap(
        core::ptr::null_mut(),
        stack_len,
        abi::PROT_READ | abi::PROT_WRITE,
        abi::MAP_PRIVATE | abi::MAP_ANON,
        -1,
        0,
    )?;
    if let Err(errno) = hostcalls::mprotect(stack_base, guard, abi::PROT_NONE) {
        let _ = hostcalls::munmap(stack_base, stack_len);
        return Err(errno);
    }
    Ok(HostStack {
        base: stack_base,
        len: stack_len,
    })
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
