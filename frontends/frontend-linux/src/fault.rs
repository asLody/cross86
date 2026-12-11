use alloc::boxed::Box;
use alloc::sync::Arc;
use core::arch::global_asm;
use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::fmt;
use core::mem::{MaybeUninit, size_of};
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU64, Ordering};

use backend_aarch64::{
    Aarch64Backend, CALLRET_SP, FaultAction, FaultKind, FaultSite, HostFaultKind, MachineState,
};
use runtime::context::GuestContext;
use runtime::execution::{EXIT_RECORD_VALID, ExitRecord, ExitTag};
use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};
use runtime::frontend::GuestMode;
use runtime::sync::SpinMutex;

use crate::{LinuxProcess, abi, host_abi as libc, hostcalls};

mod split;
pub(crate) use split::SplitLocks;

const HOST_SIGNAL_STACK_MULTIPLIER: usize = 16;
const HOST_SIGNAL_STACK_COOKIE_BYTES: usize = size_of::<*const LinuxHostFaultThreadState>();
const FAULT_RESOLUTION_SPINS: usize = 1 << 20;

static SIGNAL_INSTALL_LOCK: SpinMutex<()> = SpinMutex::new(());
static SIGNALS_INSTALLED: AtomicBool = AtomicBool::new(false);
static PREVIOUS_SIGILL_ACTION: StoredSigAction = StoredSigAction::uninit();
static PREVIOUS_SIGBUS_ACTION: StoredSigAction = StoredSigAction::uninit();
static PREVIOUS_SIGSEGV_ACTION: StoredSigAction = StoredSigAction::uninit();

struct StoredSigAction(UnsafeCell<MaybeUninit<abi::HostKernelSigAction>>);

unsafe impl Sync for StoredSigAction {}

impl StoredSigAction {
    const fn uninit() -> Self {
        Self(UnsafeCell::new(MaybeUninit::uninit()))
    }

    unsafe fn write(&self, value: abi::HostKernelSigAction) {
        unsafe {
            // SAFETY: caller guarantees one-time initialization before publication.
            (*self.0.get()).write(value);
        }
    }

    unsafe fn as_ptr(&self) -> *const abi::HostKernelSigAction {
        unsafe {
            // SAFETY: caller guarantees the slot was initialized before use.
            (*self.0.get()).as_ptr()
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct HostCtxHeader {
    magic: u32,
    size: u32,
}

#[repr(align(16))]
struct HostMContextReserved([u8; 4096]);

#[repr(C, align(16))]
struct HostMContextLayout {
    fault_address: u64,
    regs: [u64; 31],
    sp: u64,
    pc: u64,
    pstate: u64,
    reserved: HostMContextReserved,
}

#[repr(C)]
struct HostKernelSigSet {
    sig: [u64; 1],
}

const HOST_KERNEL_SIGSET_BYTES: usize = core::mem::size_of::<HostKernelSigSet>();
const HOST_GLIBC_SIGSET_BYTES: usize = core::mem::size_of::<libc::sigset_t>();
const HOST_SIGNAL_FRAME_SIGSET_PADDING_BYTES: usize =
    HOST_GLIBC_SIGSET_BYTES - HOST_KERNEL_SIGSET_BYTES;

const _: () = assert!(core::mem::offset_of!(HostMContextLayout, reserved) == 0x120);
const _: () =
    assert!(core::mem::offset_of!(HostMContextLayout, reserved) == libc::MCONTEXT_RESERVED_OFFSET);

#[repr(C)]
struct HostUContextLayout {
    uc_flags: u64,
    uc_link: *mut HostUContextLayout,
    uc_stack: libc::stack_t,
    // Linux/aarch64 signal frames use the kernel's `struct ucontext`, not
    // glibc's public `ucontext_t`. The kernel packs a one-word sigset here and
    // pads up to glibc's 1024-bit sigset size before `uc_mcontext`.
    uc_sigmask: HostKernelSigSet,
    __unused: [u8; HOST_SIGNAL_FRAME_SIGSET_PADDING_BYTES],
    uc_mcontext: HostMContextLayout,
}

const FPSIMD_MAGIC: u32 = 0x4650_8001;
const HOST_CONTINUATION_MAGIC: u64 = 0x6372_6f73_7338_3668;

#[derive(Clone, Copy)]
#[repr(C)]
struct HostFpsimdState {
    head: HostCtxHeader,
    fpsr: u32,
    fpcr: u32,
    vregs: [[u8; 16]; 32],
}

#[repr(C, align(16))]
struct HostContinuation {
    magic: u64,
    previous: *mut HostContinuation,
    signal_return: u64,
    signal_return_sp: u64,
    guest_context: GuestContext,
    frame: HostSigreturnFrame,
}

#[repr(C, align(16))]
struct HostSigreturnFrame {
    info: libc::siginfo_t,
    context: libc::ucontext_t,
}

const ASYNC_SLOT_EMPTY: u8 = 0;
const ASYNC_SLOT_WRITING: u8 = 1;
const ASYNC_SLOT_READY: u8 = 2;
const ASYNC_SLOT_TAKING: u8 = 3;

#[derive(Debug)]
struct AsyncSignalSlot {
    state: AtomicU8,
    siginfo: UnsafeCell<MaybeUninit<abi::GuestSigInfo>>,
    continuation: AtomicU64,
}

impl Default for AsyncSignalSlot {
    fn default() -> Self {
        Self {
            state: AtomicU8::new(ASYNC_SLOT_EMPTY),
            siginfo: UnsafeCell::new(MaybeUninit::uninit()),
            continuation: AtomicU64::new(0),
        }
    }
}

unsafe impl Sync for AsyncSignalSlot {}

global_asm!(
    ".global cross86_host_rt_sigreturn",
    ".type cross86_host_rt_sigreturn, %function",
    "cross86_host_rt_sigreturn:",
    "mov sp, x0",
    "mov x8, #139",
    "svc #0",
    "brk #0",
    ".size cross86_host_rt_sigreturn, .-cross86_host_rt_sigreturn",
);

unsafe extern "C" {
    fn cross86_host_rt_sigreturn(frame: *const HostSigreturnFrame) -> !;
}

#[derive(Debug, Default)]
pub(crate) struct GuestActivity {
    context: AtomicPtr<GuestContext>,
    requested: AtomicBool,
    paused: AtomicBool,
    pending_async_mask: AtomicU64,
}

impl GuestActivity {
    pub(crate) fn interrupt_pending(&self) -> bool {
        self.pending_async_mask.load(Ordering::Acquire) != 0
    }
}

#[derive(Debug)]
struct LinuxHostFaultThreadState {
    active_backend: AtomicPtr<Aarch64Backend>,
    execution: Arc<GuestActivity>,
    split_locks: Option<Arc<SplitLocks>>,
    active_process: AtomicPtr<LinuxProcess>,
    active_guest_mode: AtomicU64,
    async_driver: AtomicPtr<c_void>,
    async_driver_entry: AtomicU64,
    host_continuation: AtomicPtr<HostContinuation>,
    async_signals: [AsyncSignalSlot; 64],
}

unsafe impl Sync for LinuxHostFaultThreadState {}

impl Default for LinuxHostFaultThreadState {
    fn default() -> Self {
        Self {
            active_backend: AtomicPtr::default(),
            execution: Arc::default(),
            split_locks: None,
            active_process: AtomicPtr::default(),
            active_guest_mode: AtomicU64::new(0),
            async_driver: AtomicPtr::default(),
            async_driver_entry: AtomicU64::new(0),
            host_continuation: AtomicPtr::default(),
            async_signals: core::array::from_fn(|_| AsyncSignalSlot::default()),
        }
    }
}

#[derive(Debug)]
struct LinuxHostSignalStack {
    mapping: *mut c_void,
    mapping_len: usize,
}

impl LinuxHostSignalStack {
    fn install(
        thread_state: *const LinuxHostFaultThreadState,
    ) -> Result<Self, LinuxHostFaultError> {
        let page_size = host_page_size();
        let mapping_len = signal_stack_mapping_len(page_size)
            .ok_or(LinuxHostFaultError::StackLayoutUnavailable)?;
        let mapping = hostcalls::mmap(
            ptr::null_mut(),
            mapping_len,
            abi::PROT_READ | abi::PROT_WRITE,
            abi::MAP_PRIVATE | abi::MAP_ANON,
            -1,
            0,
        )
        .map_err(|errno| LinuxHostFaultError::StackMap { errno })?;

        unsafe {
            // SAFETY: the mapping is writable and large enough for the stored pointer.
            mapping
                .cast::<*const LinuxHostFaultThreadState>()
                .write(thread_state);
        }

        if let Err(errno) = hostcalls::mprotect(mapping, page_size, abi::PROT_READ) {
            let _ = hostcalls::munmap(mapping, mapping_len);
            return Err(LinuxHostFaultError::StackProtect { errno });
        }

        let signal_stack = abi::HostSignalStack {
            ss_sp: (mapping as usize + HOST_SIGNAL_STACK_COOKIE_BYTES) as *mut c_void,
            ss_flags: 0,
            ss_size: mapping_len - HOST_SIGNAL_STACK_COOKIE_BYTES,
        };
        if let Err(errno) = hostcalls::sigaltstack(Some(&signal_stack), None) {
            let _ = hostcalls::munmap(mapping, mapping_len);
            return Err(LinuxHostFaultError::StackRegister { errno });
        }

        Ok(Self {
            mapping,
            mapping_len,
        })
    }
}

impl Drop for LinuxHostSignalStack {
    fn drop(&mut self) {
        let _ = hostcalls::munmap(self.mapping, self.mapping_len);
    }
}

#[derive(Debug, Default)]
pub(crate) struct LinuxHostFaultThread {
    thread_state: Box<LinuxHostFaultThreadState>,
    signal_stack: Option<LinuxHostSignalStack>,
    /// The engine/backend/process/mode pointers are process invariants and
    /// stay published once bound; only `execution.context` marks the
    /// per-block guest-execution window. Reset on fork-child reset.
    scope_bound: bool,
}

impl Drop for LinuxHostFaultThread {
    fn drop(&mut self) {
        if self.signal_stack.is_some() {
            let disabled = abi::HostSignalStack {
                ss_sp: ptr::null_mut(),
                ss_flags: abi::SS_DISABLE,
                ss_size: 0,
            };
            let _ = hostcalls::sigaltstack(Some(&disabled), None);
        }
    }
}

pub(crate) fn reset_after_process_clone() {
    unsafe {
        SIGNAL_INSTALL_LOCK.force_unlock_after_fork();
        runtime::helpers::atomic::reset_atomic_locks_after_fork();
    }
}

impl LinuxHostFaultThread {
    pub(crate) fn after_vfork_exec(&mut self) {
        // Exec discarded the child's signal stack. Only unmap its backing
        // storage here, leaving the parent's sigaltstack installed.
        self.signal_stack = None;
    }

    pub(crate) fn after_process_clone_child(&mut self) {
        self.scope_bound = false;
        // The child has its own address space and a fresh registry. Never
        // acquire a registry lock copied from another thread during fork.
        self.thread_state.split_locks = None;
        self.thread_state.execution = Arc::default();
        let thread_state = self.thread_state.as_ref();
        thread_state
            .active_backend
            .store(ptr::null_mut(), Ordering::Relaxed);
        thread_state
            .active_process
            .store(ptr::null_mut(), Ordering::Relaxed);
        thread_state.active_guest_mode.store(0, Ordering::Relaxed);
        thread_state
            .async_driver
            .store(ptr::null_mut(), Ordering::Relaxed);
        thread_state.async_driver_entry.store(0, Ordering::Relaxed);
        thread_state
            .host_continuation
            .store(ptr::null_mut(), Ordering::Relaxed);
        thread_state.clear_async_signals();
    }

    pub(crate) fn enter_guest_execution_scope(
        &mut self,
        backend: &Aarch64Backend,
        process: &LinuxProcess,
        guest_context: *mut GuestContext,
        guest_mode: GuestMode,
    ) -> Result<LinuxHostFaultScope, LinuxHostFaultError> {
        ensure_signal_handlers_installed()?;
        if self.signal_stack.is_none() {
            self.signal_stack = Some(LinuxHostSignalStack::install(self.thread_state.as_ref())?);
        }

        let thread_state = self.thread_state.as_ref();
        if !self.scope_bound {
            // Process invariants: publish once per thread instead of every
            // block. The per-block guest-execution window is marked solely by
            // execution.context, and fault recovery gates on it.
            thread_state
                .active_backend
                .store(backend as *const _ as *mut _, Ordering::Release);
            thread_state
                .active_process
                .store(process as *const _ as *mut _, Ordering::Release);
            thread_state.active_guest_mode.store(
                match guest_mode {
                    GuestMode::X86 => 32,
                    GuestMode::X86_64 => 64,
                },
                Ordering::Release,
            );
            self.scope_bound = true;
        }
        thread_state.enter(guest_context);
        Ok(LinuxHostFaultScope {
            thread_state: self.thread_state.as_ref() as *const LinuxHostFaultThreadState,
        })
    }
}

pub(crate) struct LinuxHostFaultScope {
    thread_state: *const LinuxHostFaultThreadState,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PendingAsyncSignal {
    pub signal: i32,
    pub siginfo: abi::GuestSigInfo,
    pub host_continuation: u64,
}

impl Drop for LinuxHostFaultScope {
    fn drop(&mut self) {
        let thread_state = unsafe {
            // SAFETY: the scope never outlives the owning LinuxHostFaultThread.
            &*self.thread_state
        };
        thread_state.execution.leave();
    }
}

impl Drop for LinuxHostFaultThreadState {
    fn drop(&mut self) {
        if let Some(group) = &self.split_locks {
            self.execution.leave();
            group.unregister(&self.execution);
        }
    }
}

impl LinuxHostFaultThreadState {
    #[inline]
    fn enter(&self, context: *mut GuestContext) {
        if self.split_locks.is_some() {
            self.execution.enter(context);
        } else {
            self.execution.context.store(context, Ordering::Release);
        }
    }

    fn clear_async_signals(&self) {
        self.execution
            .pending_async_mask
            .store(0, Ordering::Relaxed);
        for slot in &self.async_signals {
            slot.continuation.store(0, Ordering::Relaxed);
            slot.state.store(ASYNC_SLOT_EMPTY, Ordering::Relaxed);
        }
    }

    fn queue_async_signal(
        &self,
        signal: i32,
        siginfo: abi::GuestSigInfo,
        capture: impl FnOnce() -> Option<u64>,
    ) {
        if !(1..=64).contains(&signal) {
            return;
        }

        // This queue records signals that the host kernel has already
        // delivered to our handler. Do not re-filter them with the later guest
        // mask; pselect/ppoll-style temporary masks may have allowed the
        // delivery even though the persistent mask is restored before the
        // runner builds the guest signal frame.
        let index = (signal - 1) as usize;
        let bit = 1_u64 << index;
        let slot = &self.async_signals[index];

        match slot.state.compare_exchange(
            ASYNC_SLOT_EMPTY,
            ASYNC_SLOT_WRITING,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                let continuation = capture().unwrap_or(0);
                unsafe {
                    // SAFETY: WRITING gives this handler exclusive access to the slot.
                    *slot.siginfo.get() = MaybeUninit::new(siginfo);
                }
                slot.continuation.store(continuation, Ordering::Relaxed);
                slot.state.store(ASYNC_SLOT_READY, Ordering::Release);
                self.execution
                    .pending_async_mask
                    .fetch_or(bit, Ordering::Release);
            }
            Err(ASYNC_SLOT_READY) => {
                if slot.continuation.load(Ordering::Acquire) != 0
                    || slot
                        .state
                        .compare_exchange(
                            ASYNC_SLOT_READY,
                            ASYNC_SLOT_WRITING,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_err()
                {
                    return;
                }

                if let Some(continuation) = capture() {
                    slot.continuation.store(continuation, Ordering::Relaxed);
                }
                slot.state.store(ASYNC_SLOT_READY, Ordering::Release);
            }
            Err(_) => {}
        }
    }

    fn take_pending_async_signal(&self) -> Option<PendingAsyncSignal> {
        let mut current = self.execution.pending_async_mask.load(Ordering::Acquire);
        loop {
            if current == 0 {
                return None;
            }
            let index = current.trailing_zeros() as usize;
            let bit = 1_u64 << index;
            let slot = &self.async_signals[index];
            match slot.state.compare_exchange(
                ASYNC_SLOT_READY,
                ASYNC_SLOT_TAKING,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    let siginfo = unsafe {
                        // SAFETY: READY publishes the initialized slot and TAKING owns it.
                        (*slot.siginfo.get()).assume_init()
                    };
                    let host_continuation = slot.continuation.load(Ordering::Acquire);
                    self.execution
                        .pending_async_mask
                        .fetch_and(!bit, Ordering::AcqRel);
                    slot.continuation.store(0, Ordering::Relaxed);
                    slot.state.store(ASYNC_SLOT_EMPTY, Ordering::Release);
                    return Some(PendingAsyncSignal {
                        signal: (index + 1) as i32,
                        siginfo,
                        host_continuation,
                    });
                }
                Err(_) => {
                    core::hint::spin_loop();
                    current = self.execution.pending_async_mask.load(Ordering::Acquire);
                }
            }
        }
    }
}

impl LinuxHostFaultThread {
    pub(crate) fn bind_async_driver(
        &mut self,
        driver: *mut c_void,
        entry: u64,
        group: Option<&Arc<SplitLocks>>,
        id: crate::thread::LinuxThreadIdentity,
    ) -> Arc<GuestActivity> {
        if let Some(group) = group {
            group.register(id, &self.thread_state.execution);
            self.thread_state.split_locks = Some(Arc::clone(group));
        }
        self.thread_state
            .async_driver
            .store(driver, Ordering::Release);
        self.thread_state
            .async_driver_entry
            .store(entry, Ordering::Release);
        Arc::clone(&self.thread_state.execution)
    }

    pub(crate) fn resume_host_signal(
        &self,
        token: u64,
        resume_host: bool,
        guest: &mut GuestContext,
        host_signal_mask: u64,
    ) -> ! {
        let continuation = token as *mut HostContinuation;
        let top = self.thread_state.host_continuation.load(Ordering::Acquire);
        if continuation.is_null()
            || continuation != top
            || unsafe { (*continuation).magic } != HOST_CONTINUATION_MAGIC
        {
            hostcalls::exit_group(127);
        }

        let continuation = unsafe { &mut *continuation };
        // A handler may have created a thread or exposed shared memory.
        // Such a return must resume through the current translation domain.
        if resume_host
            && guest.backend.private_memory == continuation.guest_context.backend.private_memory
        {
            *guest = continuation.guest_context.clone();
        } else {
            guest.runtime.exit = ExitRecord::with_tag_rip(ExitTag::InstructionBudget, guest.rip);
            guest.runtime.fault = SynchronousFault::default();
            continuation.frame.context.uc_mcontext.sp = continuation.signal_return_sp;
            continuation.frame.context.uc_mcontext.pc = continuation.signal_return;
        }

        continuation.frame.context.uc_sigmask.__val[0] = host_signal_mask;
        self.thread_state
            .host_continuation
            .store(continuation.previous, Ordering::Release);
        // The signal handler's syscall closed its own execution scope.
        // The suspended outer scope is about to run translated code again.
        self.thread_state.enter(guest);
        unsafe {
            // SAFETY: frame matches Linux/aarch64 rt_sigframe's siginfo and
            // ucontext prefix and remains live on the suspended host stack.
            cross86_host_rt_sigreturn(&continuation.frame);
        }
    }

    pub(crate) fn pending_async_signal_mask(&self) -> u64 {
        self.thread_state
            .execution
            .pending_async_mask
            .load(Ordering::Acquire)
    }

    pub(crate) fn take_pending_async_signal(&self) -> Option<PendingAsyncSignal> {
        self.thread_state.take_pending_async_signal()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LinuxHostFaultError {
    Install { signal: i32, errno: i32 },
    StackLayoutUnavailable,
    StackMap { errno: i32 },
    StackProtect { errno: i32 },
    StackRegister { errno: i32 },
}

impl fmt::Display for LinuxHostFaultError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Install { signal, errno } => {
                write!(
                    f,
                    "host rt_sigaction install failed for signal {signal}: errno {errno}"
                )
            }
            Self::StackLayoutUnavailable => {
                write!(f, "host signal stack layout could not be derived")
            }
            Self::StackMap { errno } => {
                write!(f, "host signal stack mmap failed: errno {errno}")
            }
            Self::StackProtect { errno } => {
                write!(
                    f,
                    "host signal stack guard-page setup failed: errno {errno}"
                )
            }
            Self::StackRegister { errno } => {
                write!(f, "host sigaltstack registration failed: errno {errno}")
            }
        }
    }
}

fn ensure_signal_handlers_installed() -> Result<(), LinuxHostFaultError> {
    if SIGNALS_INSTALLED.load(Ordering::Acquire) {
        return Ok(());
    }

    let _install_lock = SIGNAL_INSTALL_LOCK.lock();
    if SIGNALS_INSTALLED.load(Ordering::Acquire) {
        return Ok(());
    }

    let action = abi::HostKernelSigAction {
        sa_sigaction: unified_fault_handler as *const () as usize,
        sa_flags: libc::SA_SIGINFO as u64 | abi::SA_ONSTACK,
        sa_restorer: 0,
        // Deliver asynchronous signals at the interrupted JIT PC instead
        // of queuing them at a host PC inside alignment emulation.
        sa_mask: abi::HostKernelSigSet {
            sig: [crate::signal::host_signal_mask(u64::MAX)],
        },
    };

    let mut previous_sigill = abi::HostKernelSigAction::default();
    hostcalls::rt_sigaction(libc::SIGILL, Some(&action), Some(&mut previous_sigill)).map_err(
        |errno| LinuxHostFaultError::Install {
            signal: libc::SIGILL,
            errno,
        },
    )?;

    let mut previous_sigbus = abi::HostKernelSigAction::default();
    hostcalls::rt_sigaction(libc::SIGBUS, Some(&action), Some(&mut previous_sigbus)).map_err(
        |errno| LinuxHostFaultError::Install {
            signal: libc::SIGBUS,
            errno,
        },
    )?;

    let mut previous_sigsegv = abi::HostKernelSigAction::default();
    if let Err(errno) =
        hostcalls::rt_sigaction(libc::SIGSEGV, Some(&action), Some(&mut previous_sigsegv))
    {
        let _ = hostcalls::rt_sigaction(libc::SIGBUS, Some(&previous_sigbus), None);
        let _ = hostcalls::rt_sigaction(libc::SIGILL, Some(&previous_sigill), None);
        return Err(LinuxHostFaultError::Install {
            signal: libc::SIGSEGV,
            errno,
        });
    }

    unsafe {
        // SAFETY: the install lock guarantees one-time initialization before publication.
        PREVIOUS_SIGILL_ACTION.write(previous_sigill);
        PREVIOUS_SIGBUS_ACTION.write(previous_sigbus);
        PREVIOUS_SIGSEGV_ACTION.write(previous_sigsegv);
    }
    SIGNALS_INSTALLED.store(true, Ordering::Release);
    Ok(())
}

fn host_page_size() -> usize {
    usize::try_from(hostcalls::page_size())
        .ok()
        .filter(|value| *value != 0)
        .unwrap_or(4096)
}

fn signal_stack_mapping_len(page_size: usize) -> Option<usize> {
    let base = libc::SIGSTKSZ.checked_mul(HOST_SIGNAL_STACK_MULTIPLIER)?;
    align_up(base.max(page_size.saturating_mul(2)), page_size)
}

fn align_up(value: usize, align: usize) -> Option<usize> {
    let addend = align.checked_sub(1)?;
    value.checked_add(addend).map(|aligned| aligned & !addend)
}

unsafe extern "C" fn unified_fault_handler(
    signum: i32,
    info: *mut libc::siginfo_t,
    ucontext: *mut c_void,
) {
    let ucontext = ucontext.cast::<libc::ucontext_t>();
    let Some(thread_state) = thread_state_from_ucontext(ucontext) else {
        forward_unhandled_signal(signum);
    };

    if signum == libc::SIGSEGV
        && read_si_code_from_siginfo(info) == split::STOP
        && read_si_addr_from_siginfo(info) == Arc::as_ptr(&thread_state.execution) as u64
    {
        thread_state.execution.pause_if_requested();
        return;
    }

    if signum == libc::SIGBUS
        && read_si_code_from_siginfo(info) <= 0
        && debug_interrupt_pending(thread_state)
    {
        let _ = redirect_debug_interrupt(thread_state, ucontext);
        return;
    }

    if matches!(signum, libc::SIGBUS | libc::SIGSEGV) && read_si_code_from_siginfo(info) <= 0 {
        thread_state.queue_async_signal(
            signum,
            build_guest_siginfo_from_host(signum, info),
            || capture_jit_continuation(thread_state, ucontext),
        );
        return;
    }

    if try_callret_stack_recovery(signum, info, thread_state, ucontext) {
        return;
    }

    let host_fault_kind = classify_backend_fault(signum, info);
    if matches!(signum, libc::SIGBUS | libc::SIGSEGV)
        && redirect_generated_fault(thread_state, ucontext, host_fault_kind)
    {
        return;
    }

    if try_write_fault_recovery(signum, thread_state, info, ucontext) {
        return;
    }

    if matches!(signum, libc::SIGBUS | libc::SIGSEGV)
        && resolve_generated_fault(thread_state, ucontext, host_fault_kind)
    {
        return;
    }

    if try_jit_fault_recovery(signum, info, thread_state, ucontext) {
        return;
    }

    forward_unhandled_signal(signum);
}

fn debug_interrupt_pending(thread_state: &LinuxHostFaultThreadState) -> bool {
    if thread_state
        .execution
        .context
        .load(Ordering::Acquire)
        .is_null()
    {
        return false;
    }
    let process_ptr = thread_state.active_process.load(Ordering::Acquire);
    if process_ptr.is_null() {
        return false;
    }
    unsafe {
        // SAFETY: active_process is published for the process lifetime.
        (*process_ptr).debug_interrupt_pending()
    }
}

fn try_callret_stack_recovery(
    signum: i32,
    info: *mut libc::siginfo_t,
    thread_state: &LinuxHostFaultThreadState,
    ucontext: *mut libc::ucontext_t,
) -> bool {
    if !matches!(signum, libc::SIGBUS | libc::SIGSEGV) {
        return false;
    }

    let ctx_ptr = thread_state.execution.context.load(Ordering::Acquire);
    if ctx_ptr.is_null() {
        return false;
    }

    let (guard_start, stack_base, stack_end) = unsafe {
        // SAFETY: execution.context is published by LinuxHostFaultScope.
        let context = &*ctx_ptr;
        (
            context.runtime.callret_stack_guard_start,
            context.runtime.callret_stack_base,
            context.runtime.callret_stack_end,
        )
    };
    let fault_addr = read_si_addr_from_siginfo(info);
    if !callret_guard_contains(guard_start, stack_base, stack_end, fault_addr) {
        return false;
    }

    reset_callret_sp(ucontext, stack_end);
    true
}

#[inline]
const fn callret_guard_contains(
    guard_start: u64,
    stack_base: u64,
    stack_end: u64,
    addr: u64,
) -> bool {
    guard_start != 0
        && guard_start < stack_base
        && stack_base <= stack_end
        && guard_start <= addr
        && addr < stack_base
}

pub(crate) extern "C" fn host_async_signal_handler(
    signum: i32,
    info: *mut libc::siginfo_t,
    ucontext: *mut c_void,
) {
    let ucontext = ucontext.cast::<libc::ucontext_t>();
    let Some(thread_state) = thread_state_from_ucontext(ucontext) else {
        return;
    };
    thread_state.queue_async_signal(signum, build_guest_siginfo_from_host(signum, info), || {
        capture_jit_continuation(thread_state, ucontext)
    });
}

fn thread_state_from_ucontext(
    ucontext: *mut libc::ucontext_t,
) -> Option<&'static LinuxHostFaultThreadState> {
    if ucontext.is_null() {
        return None;
    }
    let alt_stack = unsafe {
        // SAFETY: the kernel populated ucontext_t for this signal frame.
        (*ucontext).uc_stack
    };
    if alt_stack.ss_sp.is_null() {
        return None;
    }
    let slot_addr = (alt_stack.ss_sp as usize).checked_sub(HOST_SIGNAL_STACK_COOKIE_BYTES)?;
    let thread_state_ptr = unsafe {
        // SAFETY: the altstack installation wrote the pointer into the cookie slot.
        (slot_addr as *const *const LinuxHostFaultThreadState).read()
    };
    if thread_state_ptr.is_null() {
        return None;
    }
    Some(unsafe {
        // SAFETY: the cookie slot stores a valid pointer to the long-lived thread state box.
        &*thread_state_ptr
    })
}

fn try_write_fault_recovery(
    signum: i32,
    thread_state: &LinuxHostFaultThreadState,
    info: *mut libc::siginfo_t,
    ucontext: *mut libc::ucontext_t,
) -> bool {
    if !matches!(signum, libc::SIGBUS | libc::SIGSEGV) {
        return false;
    }
    // Only faults inside the guest-execution window can be translated stores.
    // Native faults forward untouched.
    if thread_state
        .execution
        .context
        .load(Ordering::Acquire)
        .is_null()
    {
        return false;
    }

    let host_fault_addr = read_si_addr_from_siginfo(info);
    if host_fault_addr == 0 {
        return false;
    }
    let guest_fault_addr = translate_fault_addr_for_guest(thread_state, host_fault_addr);
    let Some(fault_pc) = read_pc_from_ucontext(ucontext) else {
        return false;
    };
    let Some(site) = resolve_fault_site(thread_state, fault_pc) else {
        return false;
    };
    if !matches!(site.kind, FaultKind::Memory { write: true, .. }) {
        return false;
    }

    clear_current_callret_ucontext(thread_state, ucontext);
    redirect_write_fault(signum, info, thread_state, ucontext, site, guest_fault_addr)
}

fn clear_current_callret_ucontext(
    thread_state: &LinuxHostFaultThreadState,
    ucontext: *mut libc::ucontext_t,
) {
    let ctx_ptr = thread_state.execution.context.load(Ordering::Acquire);
    if ctx_ptr.is_null() {
        return;
    }
    let stack_end = unsafe {
        // SAFETY: execution.context is published by LinuxHostFaultScope.
        (*ctx_ptr).runtime.callret_stack_end
    };
    reset_callret_sp(ucontext, stack_end);
}

#[inline]
fn reset_callret_sp(ucontext: *mut libc::ucontext_t, stack_end: u64) {
    if stack_end != 0 {
        write_reg_to_ucontext(ucontext, usize::from(CALLRET_SP), stack_end);
    }
}

fn resolve_fault_site(
    thread_state: &LinuxHostFaultThreadState,
    fault_pc: u64,
) -> Option<FaultSite> {
    let backend_ptr = thread_state.active_backend.load(Ordering::Acquire);
    if backend_ptr.is_null() {
        return None;
    }
    let backend = unsafe {
        // SAFETY: the active backend pointer is published by LinuxHostFaultScope.
        &*backend_ptr
    };
    backend.fault_site(fault_pc)
}

fn recover_active_guest(
    thread_state: &LinuxHostFaultThreadState,
    ucontext: *mut libc::ucontext_t,
) -> Option<FaultSite> {
    let backend_ptr = thread_state.active_backend.load(Ordering::Acquire);
    let context_ptr = thread_state.execution.context.load(Ordering::Acquire);
    let host_pc = read_pc_from_ucontext(ucontext)?;
    if backend_ptr.is_null() || context_ptr.is_null() {
        return None;
    }
    let backend = unsafe {
        // SAFETY: both pointers remain published throughout guest execution.
        &*backend_ptr
    };
    let context = unsafe {
        // SAFETY: this signal handler exclusively owns the interrupted thread state.
        &mut *context_ptr
    };
    let machine = SignalMachineState::new(ucontext);
    backend
        .recover_fault(host_pc, &machine, context)
        .ok()
        .flatten()
}

fn capture_jit_continuation(
    thread_state: &LinuxHostFaultThreadState,
    ucontext: *mut libc::ucontext_t,
) -> Option<u64> {
    let host_pc = read_pc_from_ucontext(ucontext)?;
    let backend_ptr = thread_state.active_backend.load(Ordering::Acquire);
    let context_ptr = thread_state.execution.context.load(Ordering::Acquire);
    let driver = thread_state.async_driver.load(Ordering::Acquire);
    let driver_entry = thread_state.async_driver_entry.load(Ordering::Acquire);
    if backend_ptr.is_null() || context_ptr.is_null() || driver.is_null() || driver_entry == 0 {
        return None;
    }

    let interrupted_sp = read_sp_from_ucontext(ucontext)? as usize;
    let continuation_addr = interrupted_sp.checked_sub(size_of::<HostContinuation>())? & !15usize;
    let continuation = continuation_addr as *mut HostContinuation;
    let previous = thread_state.host_continuation.load(Ordering::Acquire);
    let context = unsafe {
        // SAFETY: execution.context is owned by this interrupted host thread.
        &mut *context_ptr
    };
    let saved_context = context.clone();
    let machine = SignalMachineState::new(ucontext);
    let stack_adjust = unsafe {
        // SAFETY: active_backend remains published for the execution scope.
        (&*backend_ptr).recover_signal(host_pc, &machine, context)
    }
    .ok()
    .flatten();
    let Some(signal_site) = stack_adjust else {
        *context = saved_context;
        return None;
    };
    if context.runtime.jit_recovery_entry == 0 {
        *context = saved_context;
        return None;
    }
    let Some(signal_return_sp) = interrupted_sp.checked_add(signal_site.frame_bytes as usize)
    else {
        *context = saved_context;
        return None;
    };

    unsafe {
        // SAFETY: AArch64 stacks grow down. The continuation is reserved below
        // the interrupted SP before execution is redirected to the driver.
        ptr::addr_of_mut!((*continuation).magic).write(HOST_CONTINUATION_MAGIC);
        ptr::addr_of_mut!((*continuation).previous).write(previous);
        ptr::addr_of_mut!((*continuation).signal_return).write(context.runtime.jit_recovery_entry);
        ptr::addr_of_mut!((*continuation).signal_return_sp).write(signal_return_sp as u64);
        ptr::addr_of_mut!((*continuation).guest_context).write(saved_context);
        ptr::addr_of_mut!((*continuation).frame.info).write_bytes(0, 1);
        ptr::addr_of_mut!((*continuation).frame.context).write(ucontext.read());
    }
    thread_state
        .host_continuation
        .store(continuation, Ordering::Release);

    context.runtime.exit = ExitRecord::default();
    context.runtime.fault = SynchronousFault::default();
    write_reg_to_ucontext(ucontext, 0, driver as u64);
    write_reg_to_ucontext(ucontext, 1, context_ptr as u64);
    write_reg_to_ucontext(ucontext, 30, 0);
    write_sp_to_ucontext(ucontext, continuation_addr as u64);
    write_pc_to_ucontext(ucontext, driver_entry).then_some(continuation_addr as u64)
}

fn read_fpsimd_from_ucontext(ucontext: *mut libc::ucontext_t) -> Option<HostFpsimdState> {
    if ucontext.is_null() {
        return None;
    }
    let reserved = unsafe {
        // SAFETY: HostUContextLayout mirrors Linux/aarch64 ucontext_t.
        &(*(ucontext.cast::<HostUContextLayout>()))
            .uc_mcontext
            .reserved
            .0
    };
    let mut offset = 0usize;
    while offset + size_of::<HostCtxHeader>() <= reserved.len() {
        let header = unsafe { &*(reserved.as_ptr().add(offset).cast::<HostCtxHeader>()) };
        if header.size == 0 {
            return None;
        }
        if header.magic == FPSIMD_MAGIC && header.size as usize >= size_of::<HostFpsimdState>() {
            return Some(unsafe {
                // SAFETY: the kernel record advertises a complete FPSIMD context.
                *(reserved.as_ptr().add(offset).cast::<HostFpsimdState>())
            });
        }
        offset = offset.checked_add(header.size as usize)?;
    }
    None
}

struct SignalMachineState {
    ucontext: *mut libc::ucontext_t,
    fpsimd: Option<HostFpsimdState>,
}

impl SignalMachineState {
    fn new(ucontext: *mut libc::ucontext_t) -> Self {
        Self {
            ucontext,
            fpsimd: read_fpsimd_from_ucontext(ucontext),
        }
    }
}

impl MachineState for SignalMachineState {
    fn with_split_lock(&self, commit: &mut dyn FnMut() -> Option<u64>) -> Option<u64> {
        let state = thread_state_from_ucontext(self.ucontext)?;
        match &state.split_locks {
            Some(group) => group.exclusive(&state.execution, commit),
            None => commit(),
        }
    }

    fn gpr(&self, index: u8) -> Option<u64> {
        read_reg_from_ucontext(self.ucontext, usize::from(index))
    }

    fn pstate(&self) -> Option<u64> {
        read_pstate_from_ucontext(self.ucontext)
    }

    fn fpsr(&self) -> Option<u32> {
        Some(self.fpsimd?.fpsr)
    }

    fn stack_pointer(&self) -> Option<u64> {
        read_sp_from_ucontext(self.ucontext)
    }

    fn vector(&self, index: u8) -> Option<[u8; 16]> {
        self.fpsimd?.vregs.get(usize::from(index)).copied()
    }

    fn memory_u64(&self, address: u64) -> Option<u64> {
        let address = usize::try_from(address).ok()?;
        (address != 0).then(|| unsafe {
            // SAFETY: recovery only requests slots within the active JIT spill frame.
            (address as *const u64).read_unaligned()
        })
    }
}

fn redirect_debug_interrupt(
    thread_state: &LinuxHostFaultThreadState,
    ucontext: *mut libc::ucontext_t,
) -> bool {
    let Some(site) = recover_active_guest(thread_state, ucontext) else {
        return false;
    };
    let ctx_ptr = thread_state.execution.context.load(Ordering::Acquire);
    if ctx_ptr.is_null() {
        return false;
    }
    let ctx = unsafe { &mut *ctx_ptr };
    ctx.runtime.exit = ExitRecord::with_tag_rip(ExitTag::InstructionBudget, site.guest_ip);
    ctx.runtime.fault = SynchronousFault::default();
    write_pc_to_ucontext(ucontext, site.host_return)
}

fn redirect_write_fault(
    signum: i32,
    info: *mut libc::siginfo_t,
    thread_state: &LinuxHostFaultThreadState,
    ucontext: *mut libc::ucontext_t,
    site: FaultSite,
    fault_addr: u64,
) -> bool {
    let Some(recovered) = recover_active_guest(thread_state, ucontext) else {
        return false;
    };
    if recovered != site {
        return false;
    }
    let ctx_ptr = thread_state.execution.context.load(Ordering::Acquire);
    if ctx_ptr.is_null() {
        return false;
    }
    let ctx = unsafe {
        // SAFETY: the active guest context pointer is published by LinuxHostFaultScope.
        &mut *ctx_ptr
    };

    ctx.runtime.exit = ExitRecord::with_tag_rip(ExitTag::WriteFault, site.guest_ip);
    ctx.runtime.exit.arg0 = fault_addr;
    ctx.runtime.fault = classify_host_fault(signum, info, site.kind);

    write_pc_to_ucontext(ucontext, site.host_return)
}

fn try_jit_fault_recovery(
    signum: i32,
    info: *mut libc::siginfo_t,
    thread_state: &LinuxHostFaultThreadState,
    ucontext: *mut libc::ucontext_t,
) -> bool {
    let ctx_ptr = thread_state.execution.context.load(Ordering::Acquire);
    if ctx_ptr.is_null() {
        return false;
    }
    let backend_ptr = thread_state.active_backend.load(Ordering::Acquire);
    if backend_ptr.is_null() {
        return false;
    }
    let backend = unsafe {
        // SAFETY: the active backend pointer is published by LinuxHostFaultScope.
        &*backend_ptr
    };

    let Some(fault_pc) = read_pc_from_ucontext(ucontext) else {
        return false;
    };
    let host_fault_addr = read_si_addr_from_siginfo(info);
    let ctx = unsafe {
        // SAFETY: the active guest context pointer is published by LinuxHostFaultScope.
        &mut *ctx_ptr
    };
    let machine = SignalMachineState::new(ucontext);
    let site = match backend.recover_fault(fault_pc, &machine, ctx) {
        Ok(Some(site)) => site,
        Ok(None) | Err(_) => return false,
    };
    if let FaultKind::Trap(fault) = site.kind {
        ctx.runtime.exit.tag = ExitTag::Trap as u8;
        ctx.runtime.exit.flags = EXIT_RECORD_VALID;
        ctx.runtime.exit.reserved = 0;
        ctx.runtime.exit.rip = site.guest_ip;
        ctx.runtime.exit.arg0 = 0;
        ctx.runtime.exit.arg1 = 0;
        ctx.runtime.fault = fault;
        return write_pc_to_ucontext(ucontext, site.host_return);
    }

    let guest_fault_addr = translate_fault_addr_for_guest(thread_state, host_fault_addr);
    ctx.runtime.exit.tag = ExitTag::Trap as u8;
    ctx.runtime.exit.flags = EXIT_RECORD_VALID;
    ctx.runtime.exit.reserved = 0;
    ctx.runtime.exit.rip = site.guest_ip;
    ctx.runtime.exit.arg0 = guest_fault_addr;
    ctx.runtime.exit.arg1 = 0;

    ctx.runtime.fault = classify_host_fault(signum, info, site.kind);

    write_pc_to_ucontext(ucontext, site.host_return)
}

fn resolve_generated_fault(
    thread_state: &LinuxHostFaultThreadState,
    ucontext: *mut libc::ucontext_t,
    kind: HostFaultKind,
) -> bool {
    let Some(action) = generated_fault_action(thread_state, ucontext, kind) else {
        return false;
    };
    match action {
        FaultAction::Redirect { host_pc } => write_pc_to_ucontext(ucontext, host_pc),
        FaultAction::Emulated {
            host_pc,
            register,
            value,
        } => {
            if register < 31 {
                write_reg_to_ucontext(ucontext, usize::from(register), value);
            }
            write_pc_to_ucontext(ucontext, host_pc)
        }
        FaultAction::Recover { state_pc } => {
            let _ = write_pc_to_ucontext(ucontext, state_pc);
            false
        }
        FaultAction::Busy | FaultAction::Unhandled => false,
    }
}

fn redirect_generated_fault(
    thread_state: &LinuxHostFaultThreadState,
    ucontext: *mut libc::ucontext_t,
    kind: HostFaultKind,
) -> bool {
    match generated_fault_action(thread_state, ucontext, kind) {
        Some(FaultAction::Redirect { host_pc }) => write_pc_to_ucontext(ucontext, host_pc),
        Some(FaultAction::Emulated {
            host_pc,
            register,
            value,
        }) => {
            if register < 31 {
                write_reg_to_ucontext(ucontext, usize::from(register), value);
            }
            write_pc_to_ucontext(ucontext, host_pc)
        }
        _ => false,
    }
}

fn generated_fault_action(
    thread_state: &LinuxHostFaultThreadState,
    ucontext: *mut libc::ucontext_t,
    kind: HostFaultKind,
) -> Option<FaultAction> {
    let backend_ptr = thread_state.active_backend.load(Ordering::Acquire);
    if backend_ptr.is_null() {
        return None;
    }
    let Some(fault_pc) = read_pc_from_ucontext(ucontext) else {
        return None;
    };
    let action = unsafe {
        // SAFETY: the active backend pointer is published by LinuxHostFaultScope.
        let backend = &*backend_ptr;
        let machine = SignalMachineState::new(ucontext);
        let mut spins = 0usize;
        loop {
            match backend.resolve_fault(fault_pc, kind, &machine) {
                action @ (FaultAction::Redirect { .. }
                | FaultAction::Emulated { .. }
                | FaultAction::Recover { .. }) => {
                    break action;
                }
                FaultAction::Unhandled => return None,
                FaultAction::Busy => {}
            }
            spins = spins.wrapping_add(1);
            if spins >= FAULT_RESOLUTION_SPINS {
                return None;
            }
            core::hint::spin_loop();
        }
    };
    Some(action)
}

fn classify_backend_fault(signum: i32, info: *mut libc::siginfo_t) -> HostFaultKind {
    const BUS_ADRALN: i32 = 1;
    if signum == libc::SIGBUS && read_si_code_from_siginfo(info) == BUS_ADRALN {
        HostFaultKind::Alignment
    } else {
        HostFaultKind::Access
    }
}

fn translate_fault_addr_for_guest(
    thread_state: &LinuxHostFaultThreadState,
    host_fault_addr: u64,
) -> u64 {
    let _ = thread_state;
    host_fault_addr
}

fn classify_host_fault(
    signum: i32,
    info: *mut libc::siginfo_t,
    kind: FaultKind,
) -> SynchronousFault {
    const BUS_ADRALN: i32 = 1;
    const BUS_ADRERR: i32 = 2;
    const BUS_OBJERR: i32 = 3;
    const SEGV_ACCERR: i32 = 2;

    let si_code = read_si_code_from_siginfo(info);
    if signum == libc::SIGSEGV {
        let write = matches!(kind, FaultKind::Memory { write: true, .. });
        let present = si_code == SEGV_ACCERR;
        let error_code = u16::from(present) | (u16::from(write) << 1) | (1 << 2);
        let cause = if present {
            ExceptionCause::MemoryProtection
        } else {
            ExceptionCause::MemoryUnmapped
        };
        SynchronousFault::with_cause(TrapVector::Pf, cause, error_code)
    } else if signum == libc::SIGBUS {
        match si_code {
            BUS_ADRALN => {
                SynchronousFault::with_cause(TrapVector::Ac, ExceptionCause::MemoryAlignment, 0)
            }
            BUS_OBJERR => {
                SynchronousFault::with_cause(TrapVector::Pf, ExceptionCause::MemoryObject, 0)
            }
            BUS_ADRERR => {
                SynchronousFault::with_cause(TrapVector::Pf, ExceptionCause::MemoryAddress, 0)
            }
            _ => SynchronousFault::with_cause(TrapVector::Pf, ExceptionCause::MemoryAddress, 0),
        }
    } else {
        SynchronousFault::exception(TrapVector::Gp)
    }
}

fn forward_unhandled_signal(signum: i32) -> ! {
    let previous = previous_signal_action(signum).copied().unwrap_or_default();
    let _ = hostcalls::rt_sigaction(signum, Some(&previous), None);
    let _ = hostcalls::tgkill(hostcalls::getpid(), hostcalls::gettid(), signum);
    hostcalls::exit_group(128 + signum)
}

fn previous_signal_action(signum: i32) -> Option<&'static abi::HostKernelSigAction> {
    if !SIGNALS_INSTALLED.load(Ordering::Acquire) {
        return None;
    }

    unsafe {
        // SAFETY: previous actions are written once before publication and remain immutable.
        match signum {
            libc::SIGILL => Some(&*PREVIOUS_SIGILL_ACTION.as_ptr()),
            libc::SIGBUS => Some(&*PREVIOUS_SIGBUS_ACTION.as_ptr()),
            libc::SIGSEGV => Some(&*PREVIOUS_SIGSEGV_ACTION.as_ptr()),
            _ => None,
        }
    }
}

fn read_si_addr_from_siginfo(info: *mut libc::siginfo_t) -> u64 {
    if info.is_null() {
        return 0;
    }
    unsafe {
        // SAFETY: the kernel populated siginfo_t for this signal frame.
        (*info).si_addr() as u64
    }
}

fn read_si_code_from_siginfo(info: *mut libc::siginfo_t) -> i32 {
    if info.is_null() {
        return 0;
    }
    unsafe {
        // SAFETY: the kernel populated siginfo_t for this signal frame.
        (*info).si_code
    }
}

fn build_guest_siginfo_from_host(signum: i32, info: *mut libc::siginfo_t) -> abi::GuestSigInfo {
    let mut siginfo = abi::GuestSigInfo {
        si_signo: signum as u32,
        si_errno: 0,
        si_code: read_si_code_from_siginfo(info) as u32,
        pad0: 0,
        pad: [0; 28],
    };

    if !info.is_null() {
        unsafe {
            // SAFETY: the kernel populated siginfo_t for this signal frame.
            siginfo.si_errno = (*info).si_errno as u32;
        }
    }

    siginfo
}

fn read_pc_from_ucontext(ucontext: *mut libc::ucontext_t) -> Option<u64> {
    if ucontext.is_null() {
        return None;
    }
    Some(unsafe {
        // SAFETY: HostUContextLayout mirrors the kernel signal frame layout on Linux/aarch64.
        (*(ucontext.cast::<HostUContextLayout>())).uc_mcontext.pc
    })
}

fn read_pstate_from_ucontext(ucontext: *mut libc::ucontext_t) -> Option<u64> {
    if ucontext.is_null() {
        return None;
    }
    Some(unsafe {
        // SAFETY: HostUContextLayout mirrors the kernel signal frame layout on Linux/aarch64.
        (*(ucontext.cast::<HostUContextLayout>()))
            .uc_mcontext
            .pstate
    })
}

fn read_sp_from_ucontext(ucontext: *mut libc::ucontext_t) -> Option<u64> {
    if ucontext.is_null() {
        return None;
    }
    Some(unsafe {
        // SAFETY: HostUContextLayout mirrors the kernel signal frame layout on Linux/aarch64.
        (*(ucontext.cast::<HostUContextLayout>())).uc_mcontext.sp
    })
}

fn write_pc_to_ucontext(ucontext: *mut libc::ucontext_t, pc: u64) -> bool {
    if ucontext.is_null() {
        return false;
    }
    unsafe {
        // SAFETY: HostUContextLayout mirrors the kernel signal frame layout on Linux/aarch64.
        (*(ucontext.cast::<HostUContextLayout>())).uc_mcontext.pc = pc;
    }
    true
}

fn write_sp_to_ucontext(ucontext: *mut libc::ucontext_t, sp: u64) {
    if ucontext.is_null() {
        return;
    }
    unsafe {
        // SAFETY: HostUContextLayout mirrors the kernel signal frame layout on Linux/aarch64.
        (*(ucontext.cast::<HostUContextLayout>())).uc_mcontext.sp = sp;
    }
}

fn write_reg_to_ucontext(ucontext: *mut libc::ucontext_t, index: usize, value: u64) {
    if ucontext.is_null() || index > 30 {
        return;
    }
    unsafe {
        // SAFETY: HostUContextLayout mirrors the kernel signal frame layout on Linux/aarch64.
        (*(ucontext.cast::<HostUContextLayout>())).uc_mcontext.regs[index] = value;
    }
}

fn read_reg_from_ucontext(ucontext: *mut libc::ucontext_t, index: usize) -> Option<u64> {
    if ucontext.is_null() || index > 30 {
        return None;
    }
    Some(unsafe {
        // SAFETY: HostUContextLayout mirrors the kernel signal frame layout on Linux/aarch64.
        (*(ucontext.cast::<HostUContextLayout>())).uc_mcontext.regs[index]
    })
}

#[cfg(test)]
mod tests {
    use super::{
        HostKernelSigSet, HostMContextLayout, HostUContextLayout, LinuxHostFaultThreadState,
        callret_guard_contains, clear_current_callret_ucontext, libc, signal_stack_mapping_len,
    };
    use crate::abi;
    use backend_aarch64::CALLRET_SP;
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    use core::mem::{align_of, size_of};
    use core::sync::atomic::Ordering;
    use runtime::context::GuestContext;

    #[test]
    fn signal_stack_layout_is_page_aligned() {
        let page_size = 4096;
        let len = signal_stack_mapping_len(page_size)
            .unwrap_or_else(|| panic!("signal stack mapping length unavailable"));
        assert_eq!(len % page_size, 0);
        assert!(len >= page_size * 2);
    }

    #[test]
    fn coalesced_signal_does_not_capture_another_continuation() {
        let state = LinuxHostFaultThreadState::default();
        state.queue_async_signal(14, abi::GuestSigInfo::default(), || Some(0x1111));

        let mut recaptured = false;
        state.queue_async_signal(14, abi::GuestSigInfo::default(), || {
            recaptured = true;
            Some(0x2222)
        });

        assert!(!recaptured);
        let pending = state
            .take_pending_async_signal()
            .expect("first signal remains pending");
        assert_eq!(pending.signal, 14);
        assert_eq!(pending.host_continuation, 0x1111);
        assert!(state.take_pending_async_signal().is_none());
    }

    #[test]
    fn pending_runtime_signal_upgrades_to_jit_continuation() {
        let state = LinuxHostFaultThreadState::default();
        let mut first = abi::GuestSigInfo::default();
        first.si_code = 11;
        state.queue_async_signal(14, first, || None);

        let mut second = abi::GuestSigInfo::default();
        second.si_code = 22;
        let mut captured = false;
        state.queue_async_signal(14, second, || {
            captured = true;
            Some(0x2222)
        });

        assert!(captured);
        let pending = state
            .take_pending_async_signal()
            .expect("runtime signal remains pending");
        assert_eq!(pending.signal, 14);
        assert_eq!(pending.siginfo.si_code, 11);
        assert_eq!(pending.host_continuation, 0x2222);
        assert!(state.take_pending_async_signal().is_none());
    }

    #[test]
    fn callret_guard_only_accepts_the_private_lower_page() {
        let guard_start = 0x1000;
        let stack_base = 0x2000;
        let stack_end = 0x20_000;
        assert!(callret_guard_contains(
            guard_start,
            stack_base,
            stack_end,
            0x1000
        ));
        assert!(callret_guard_contains(
            guard_start,
            stack_base,
            stack_end,
            0x1fff
        ));
        assert!(!callret_guard_contains(
            guard_start,
            stack_base,
            stack_end,
            0x0fff
        ));
        assert!(!callret_guard_contains(
            guard_start,
            stack_base,
            stack_end,
            0x2000
        ));
    }

    #[test]
    fn smc_reset_writes_only_backend_callret_sp() {
        let state = LinuxHostFaultThreadState::default();
        let mut guest = GuestContext::default();
        guest.runtime.callret_stack_end = 0x1234_5678_9abc_def0;
        state.execution.context.store(&mut guest, Ordering::Release);

        let mut host: HostUContextLayout = unsafe {
            // SAFETY: zero is a valid inert value for this private signal-frame mirror.
            core::mem::zeroed()
        };
        for (index, register) in host.uc_mcontext.regs.iter_mut().enumerate() {
            *register = 0x1000 + index as u64;
        }
        let before = host.uc_mcontext.regs;

        clear_current_callret_ucontext(&state, (&raw mut host).cast::<libc::ucontext_t>());

        let callret_sp = usize::from(CALLRET_SP);
        assert!(callret_sp < host.uc_mcontext.regs.len());
        for (index, register) in host.uc_mcontext.regs.iter().copied().enumerate() {
            let expected = if index == callret_sp {
                guest.runtime.callret_stack_end
            } else {
                before[index]
            };
            assert_eq!(register, expected, "unexpected write to x{index}");
        }
    }

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[test]
    fn linux_signal_frame_mcontext_stays_16_byte_aligned() {
        assert_eq!(align_of::<HostMContextLayout>(), 16);
        assert_eq!(size_of::<HostKernelSigSet>(), 8);
        assert_eq!(size_of::<libc::sigset_t>(), 128);
    }
}
