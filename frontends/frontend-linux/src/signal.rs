use core::fmt;
use core::mem::{MaybeUninit, size_of};
use core::slice;

use runtime::execution::ExecutionResult;

use runtime::frontend::GuestMode;
use runtime::memory::FrontendMemoryError;

use runtime::context::{
    Gpr, GuestContext, GuestState, SEGMENT_BASE_DIRTY_FS, SEGMENT_BASE_DIRTY_GS,
};

use crate::abi::{
    FP_XSTATE_MAGIC1, FP_XSTATE_MAGIC2, GUEST_X64_REG_CR2, GUEST_X64_REG_CSGSFS, GUEST_X64_REG_EFL,
    GUEST_X64_REG_ERR, GUEST_X64_REG_OLDMASK, GUEST_X64_REG_R8, GUEST_X64_REG_R9,
    GUEST_X64_REG_R10, GUEST_X64_REG_R11, GUEST_X64_REG_R12, GUEST_X64_REG_R13, GUEST_X64_REG_R14,
    GUEST_X64_REG_R15, GUEST_X64_REG_RAX, GUEST_X64_REG_RBP, GUEST_X64_REG_RBX, GUEST_X64_REG_RCX,
    GUEST_X64_REG_RDI, GUEST_X64_REG_RDX, GUEST_X64_REG_RIP, GUEST_X64_REG_RSI, GUEST_X64_REG_RSP,
    GUEST_X64_REG_TRAPNO, GUEST_X64_XFEATURE_MASK, GUEST_X64_XFEATURE_YMM, GUEST_X64_XSTATE_ALIGN,
    GUEST_X86_REG_CS, GUEST_X86_REG_DS, GUEST_X86_REG_EAX, GUEST_X86_REG_EBP, GUEST_X86_REG_EBX,
    GUEST_X86_REG_ECX, GUEST_X86_REG_EDI, GUEST_X86_REG_EDX, GUEST_X86_REG_EFL, GUEST_X86_REG_EIP,
    GUEST_X86_REG_ERR, GUEST_X86_REG_ES, GUEST_X86_REG_ESI, GUEST_X86_REG_ESP, GUEST_X86_REG_FS,
    GUEST_X86_REG_GS, GUEST_X86_REG_SS, GUEST_X86_REG_TRAPNO, GUEST_X86_REG_UESP, GuestSigInfo,
    GuestX64LibcFpState, GuestX64SigSet, GuestX64Stack, GuestX64UContext, GuestX64XState,
    GuestX86Fsave, GuestX86SigInfo, GuestX86SigSet, GuestX86Stack, GuestX86UContext, UC_FP_XSTATE,
    UC_SIGCONTEXT_SS, UC_STRICT_RESTORE_SS,
};
use crate::guest_exception;
use crate::{LinuxProcess, LinuxThread, MemoryOpError, host_abi as libc};

const GUEST_SIG_IGN: u64 = 1;
const XSTATE_BYTES: u64 = size_of::<GuestX64XState>() as u64;
const XSTATE_WITH_MAGIC: u64 = XSTATE_BYTES + size_of::<u32>() as u64;
const FSAVE_BYTES: u64 = size_of::<GuestX86Fsave>() as u64;
const SIGNAL_REDZONE_BYTES: u64 = 128;
const SIGNAL_PRIVATE_RECORD_MAGIC: u64 = 0x6372_6f73_7338_3673;
const X64_PRIVATE_RECORD_SLOT: usize = 0;
const X86_SIGNAL_FRAME_FROM_RESTORER_SP: [u64; 5] = [12, 8, 4, 0, 16];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FaultDelivery {
    Delivered,
    DefaultTerminate(i32),
}

#[derive(Debug)]
pub(crate) enum SignalFrameError {
    MissingFault,
    MissingRestorer { signal: i32 },
    InvalidFrame,
    MemoryRead(FrontendMemoryError),
    MemoryWrite(MemoryOpError),
    HostSigprocmask(i32),
}

impl fmt::Display for SignalFrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingFault => write!(f, "signal delivery requested without fault metadata"),
            Self::MissingRestorer { signal } => {
                write!(f, "guest signal {signal} is missing SA_RESTORER restorer")
            }
            Self::InvalidFrame => write!(f, "guest rt_sigreturn frame is invalid"),
            Self::MemoryRead(err) => write!(f, "failed to read guest signal frame: {err:?}"),
            Self::MemoryWrite(err) => write!(f, "failed to write guest signal frame: {err}"),
            Self::HostSigprocmask(errno) => {
                write!(
                    f,
                    "host rt_sigprocmask failed during signal handling: errno {errno}"
                )
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct SavedSignalFrame {
    pub(crate) cookie: u64,
    pub(crate) saved_altstack_active: bool,
    pub(crate) ucontext_addr: u64,
    pub(crate) host_continuation: u64,
    pub(crate) saved_guest_state: GuestState,
}

impl SavedSignalFrame {
    fn new(
        saved_altstack_active: bool,
        ucontext_addr: u64,
        host_continuation: u64,
        saved_guest_state: &GuestState,
    ) -> Self {
        Self {
            cookie: 0,
            saved_altstack_active,
            ucontext_addr,
            host_continuation,
            saved_guest_state: saved_guest_state.clone(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(C)]
struct SignalFrameCookie32 {
    magic: u64,
    cookie: u64,
    ucontext_addr: u64,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct SignalRestore {
    pub(crate) host_continuation: u64,
    pub(crate) resume_host: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct X64SignalFrameLayout {
    return_addr: u64,
    ucontext_addr: u64,
    siginfo_addr: u64,
    fpstate_addr: u64,
}

impl X64SignalFrameLayout {
    fn new(handler_rsp: u64) -> Self {
        let stack_top = align_down(handler_rsp.saturating_sub(SIGNAL_REDZONE_BYTES), 16);
        let fpstate_addr = align_down(
            stack_top.saturating_sub(XSTATE_WITH_MAGIC),
            GUEST_X64_XSTATE_ALIGN,
        );
        let siginfo_addr = align_down(
            fpstate_addr.saturating_sub(size_of::<GuestSigInfo>() as u64),
            16,
        );
        let ucontext_addr = align_down(
            siginfo_addr.saturating_sub(size_of::<GuestX64UContext>() as u64),
            16,
        );
        let return_addr = ucontext_addr.saturating_sub(size_of::<u64>() as u64);
        Self {
            return_addr,
            ucontext_addr,
            siginfo_addr,
            fpstate_addr,
        }
    }
}

pub(crate) fn deliver_fault(
    process: &LinuxProcess,
    thread: &mut LinuxThread,
    guest: &mut GuestContext,
    execution: &ExecutionResult,
) -> Result<FaultDelivery, SignalFrameError> {
    let fault = execution
        .synchronous_fault
        .ok_or(SignalFrameError::MissingFault)?;
    let signal = fault_signal_number(fault).ok_or(SignalFrameError::MissingFault)?;
    if execution
        .synchronous_fault
        .is_some_and(|fault| guest_exception::signal(fault) == Some(guest_exception::SIGTRAP))
    {
        let mut trap_byte = [0_u8; 1];
        if process.read_memory(guest.rip, &mut trap_byte).is_ok()
            && matches!(trap_byte[0], 0xCC | 0xF1)
        {
            guest.rip = guest.rip.saturating_add(1);
        }
    }
    let siginfo = build_siginfo(signal, execution);
    enter_guest_signal_handler(
        process,
        thread,
        guest,
        SignalDelivery {
            signal,
            siginfo,
            error_code: execution
                .synchronous_fault
                .map_or(0, |fault| u64::from(fault.error_code)),
            trap_number: execution
                .synchronous_fault
                .map_or(0, |fault| u64::from(fault.trap_number)),
            cr2: execution.exit_record.arg0,
            host_continuation: 0,
        },
    )
}

pub(crate) fn deliver_user_signal(
    process: &LinuxProcess,
    thread: &mut LinuxThread,
    guest: &mut GuestContext,
    next_rip: u64,
    signal: i32,
    siginfo: GuestSigInfo,
    host_continuation: u64,
) -> Result<FaultDelivery, SignalFrameError> {
    guest.rip = next_rip;
    enter_guest_signal_handler(
        process,
        thread,
        guest,
        SignalDelivery {
            signal,
            siginfo,
            error_code: 0,
            trap_number: 0,
            cr2: 0,
            host_continuation,
        },
    )
}

pub(crate) fn restore_from_rt_sigreturn(
    process: &LinuxProcess,
    thread: &mut LinuxThread,
    guest: &mut GuestContext,
) -> Result<SignalRestore, SignalFrameError> {
    let ucontext_addr = guest.gpr[Gpr::Rsp.index()];
    let ucontext: GuestX64UContext = read_guest_value(process, ucontext_addr)?;
    let cookie = ucontext.uc_mcontext.reserved[X64_PRIVATE_RECORD_SLOT];
    let record = thread
        .take_signal_frame(cookie)
        .ok_or(SignalFrameError::InvalidFrame)?;
    let mut restored = GuestContext::default();
    restored.guest = record.saved_guest_state.clone();
    apply_ucontext(&mut restored, &ucontext);
    apply_fpstate(
        process,
        &mut restored,
        ucontext.uc_mcontext.fpregs,
        GuestMode::X86_64,
    )?;
    let mut saved_view = GuestContext::default();
    saved_view.guest = record.saved_guest_state;
    let signal_mask = ucontext.uc_sigmask.val[0];
    thread.set_guest_signal_stack_active(record.saved_altstack_active);
    let resume_host =
        record.host_continuation != 0 && same_host_state(&restored, &saved_view);
    if resume_host {
        thread.restore_signal_mask(signal_mask, host_signal_mask(signal_mask));
    } else {
        set_thread_signal_mask(thread, signal_mask).map_err(SignalFrameError::HostSigprocmask)?;
    }

    guest.guest = restored.guest;
    guest.runtime.exit = Default::default();
    guest.runtime.fault = Default::default();
    Ok(SignalRestore {
        host_continuation: record.host_continuation,
        resume_host,
    })
}

pub(crate) fn restore_from_sigreturn32(
    process: &LinuxProcess,
    thread: &mut LinuxThread,
    guest: &mut GuestContext,
) -> Result<SignalRestore, SignalFrameError> {
    let token = read_sigreturn32_cookie(process, guest.gpr[Gpr::Rsp.index()])?;
    let frame = thread
        .take_signal_frame(token.cookie)
        .ok_or(SignalFrameError::InvalidFrame)?;
    let ucontext: GuestX86UContext = read_guest_value(process, frame.ucontext_addr)?;

    let signal_mask = x86_sigmask_to_u64(&ucontext.uc_sigmask);
    thread.set_guest_signal_stack_active(frame.saved_altstack_active);
    let mut restored = GuestContext::default();
    restored.guest = frame.saved_guest_state.clone();
    apply_ucontext32(&mut restored, &ucontext);
    apply_fpstate(
        process,
        &mut restored,
        u64::from(ucontext.uc_mcontext.fpregs),
        GuestMode::X86,
    )?;
    let mut saved_view = GuestContext::default();
    saved_view.guest = frame.saved_guest_state;
    let resume_host =
        frame.host_continuation != 0 && same_host_state(&restored, &saved_view);
    if resume_host {
        thread.restore_signal_mask(signal_mask, host_signal_mask(signal_mask));
    } else {
        set_thread_signal_mask(thread, signal_mask).map_err(SignalFrameError::HostSigprocmask)?;
    }
    guest.guest = restored.guest;
    guest.runtime.exit = Default::default();
    guest.runtime.fault = Default::default();
    Ok(SignalRestore {
        host_continuation: frame.host_continuation,
        resume_host,
    })
}

fn read_sigreturn32_cookie(
    process: &LinuxProcess,
    restorer_sp: u64,
) -> Result<SignalFrameCookie32, SignalFrameError> {
    let mut saw_memory_error = None;
    for offset in X86_SIGNAL_FRAME_FROM_RESTORER_SP {
        match read_guest_value::<SignalFrameCookie32>(process, restorer_sp.saturating_add(offset)) {
            Ok(token) if token.magic == SIGNAL_PRIVATE_RECORD_MAGIC => return Ok(token),
            Ok(_) => {}
            Err(err) => saw_memory_error = Some(err),
        }
    }
    Err(saw_memory_error.unwrap_or(SignalFrameError::InvalidFrame))
}

fn build_siginfo(signal: i32, execution: &ExecutionResult) -> GuestSigInfo {
    let mut siginfo = GuestSigInfo {
        si_signo: signal as u32,
        si_errno: 0,
        si_code: execution
            .synchronous_fault
            .map_or(0, |fault| u32::from(guest_exception::si_code(fault))),
        pad0: 0,
        pad: [0; 28],
    };
    siginfo.set_sigfault_addr(execution.exit_record.arg0);
    siginfo
}

fn build_ucontext_from_state(
    thread: &LinuxThread,
    guest: &GuestContext,
    error_code: u64,
    trap_number: u64,
    cr2: u64,
    fpstate_addr: u64,
    private_addr: u64,
) -> GuestX64UContext {
    let mut ucontext = GuestX64UContext {
        uc_flags: UC_FP_XSTATE | UC_SIGCONTEXT_SS | UC_STRICT_RESTORE_SS,
        uc_link: 0,
        uc_stack: current_guest_signal_stack(thread, guest.gpr[Gpr::Rsp.index()]),
        uc_mcontext: Default::default(),
        uc_sigmask: GuestX64SigSet::default(),
    };

    ucontext.uc_sigmask.val[0] = thread.signal_mask();
    ucontext.uc_mcontext.fpregs = fpstate_addr;
    ucontext.uc_mcontext.reserved[X64_PRIVATE_RECORD_SLOT] = private_addr;
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_R8] = guest.gpr[Gpr::R8.index()];
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_R9] = guest.gpr[Gpr::R9.index()];
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_R10] = guest.gpr[Gpr::R10.index()];
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_R11] = guest.gpr[Gpr::R11.index()];
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_R12] = guest.gpr[Gpr::R12.index()];
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_R13] = guest.gpr[Gpr::R13.index()];
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_R14] = guest.gpr[Gpr::R14.index()];
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_R15] = guest.gpr[Gpr::R15.index()];
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_RDI] = guest.gpr[Gpr::Rdi.index()];
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_RSI] = guest.gpr[Gpr::Rsi.index()];
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_RBP] = guest.gpr[Gpr::Rbp.index()];
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_RBX] = guest.gpr[Gpr::Rbx.index()];
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_RDX] = guest.gpr[Gpr::Rdx.index()];
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_RAX] = guest.gpr[Gpr::Rax.index()];
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_RCX] = guest.gpr[Gpr::Rcx.index()];
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_RSP] = guest.gpr[Gpr::Rsp.index()];
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_RIP] = guest.rip;
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_EFL] = guest.reconstruct_rflags();
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_CSGSFS] = pack_segment_selectors(guest);
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_ERR] = error_code;
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_TRAPNO] = trap_number;
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_OLDMASK] = thread.signal_mask();
    ucontext.uc_mcontext.gregs[GUEST_X64_REG_CR2] = cr2;
    ucontext
}

fn build_ucontext32_from_state(
    thread: &LinuxThread,
    guest: &GuestContext,
    error_code: u64,
    trap_number: u64,
    cr2: u64,
    fpstate_addr: u64,
) -> GuestX86UContext {
    let mut ucontext = GuestX86UContext {
        uc_flags: UC_FP_XSTATE as u32,
        uc_link: 0,
        uc_stack: current_guest_signal_stack32(thread, guest.gpr[Gpr::Rsp.index()]),
        uc_mcontext: Default::default(),
        uc_sigmask: GuestX86SigSet::default(),
    };

    write_x86_sigmask(&mut ucontext.uc_sigmask, thread.signal_mask());
    ucontext.uc_mcontext.fpregs = fpstate_addr as u32;
    ucontext.uc_mcontext.oldmask = thread.signal_mask() as u32;
    ucontext.uc_mcontext.cr2 = cr2 as u32;
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_GS] = u32::from(guest.gs);
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_FS] = u32::from(guest.fs);
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_ES] = u32::from(guest.es);
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_DS] = u32::from(guest.ds);
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_EDI] = guest.gpr[Gpr::Rdi.index()] as u32;
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_ESI] = guest.gpr[Gpr::Rsi.index()] as u32;
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_EBP] = guest.gpr[Gpr::Rbp.index()] as u32;
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_ESP] = guest.gpr[Gpr::Rsp.index()] as u32;
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_EBX] = guest.gpr[Gpr::Rbx.index()] as u32;
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_EDX] = guest.gpr[Gpr::Rdx.index()] as u32;
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_ECX] = guest.gpr[Gpr::Rcx.index()] as u32;
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_EAX] = guest.gpr[Gpr::Rax.index()] as u32;
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_TRAPNO] = trap_number as u32;
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_ERR] = error_code as u32;
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_EIP] = guest.rip as u32;
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_CS] = u32::from(guest.cs);
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_EFL] = guest.reconstruct_rflags() as u32;
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_UESP] = guest.gpr[Gpr::Rsp.index()] as u32;
    ucontext.uc_mcontext.gregs[GUEST_X86_REG_SS] = u32::from(guest.ss);
    ucontext
}

fn apply_ucontext(guest: &mut GuestContext, ucontext: &GuestX64UContext) {
    guest.gpr[Gpr::R8.index()] = ucontext.uc_mcontext.gregs[GUEST_X64_REG_R8];
    guest.gpr[Gpr::R9.index()] = ucontext.uc_mcontext.gregs[GUEST_X64_REG_R9];
    guest.gpr[Gpr::R10.index()] = ucontext.uc_mcontext.gregs[GUEST_X64_REG_R10];
    guest.gpr[Gpr::R11.index()] = ucontext.uc_mcontext.gregs[GUEST_X64_REG_R11];
    guest.gpr[Gpr::R12.index()] = ucontext.uc_mcontext.gregs[GUEST_X64_REG_R12];
    guest.gpr[Gpr::R13.index()] = ucontext.uc_mcontext.gregs[GUEST_X64_REG_R13];
    guest.gpr[Gpr::R14.index()] = ucontext.uc_mcontext.gregs[GUEST_X64_REG_R14];
    guest.gpr[Gpr::R15.index()] = ucontext.uc_mcontext.gregs[GUEST_X64_REG_R15];
    guest.gpr[Gpr::Rdi.index()] = ucontext.uc_mcontext.gregs[GUEST_X64_REG_RDI];
    guest.gpr[Gpr::Rsi.index()] = ucontext.uc_mcontext.gregs[GUEST_X64_REG_RSI];
    guest.gpr[Gpr::Rbp.index()] = ucontext.uc_mcontext.gregs[GUEST_X64_REG_RBP];
    guest.gpr[Gpr::Rbx.index()] = ucontext.uc_mcontext.gregs[GUEST_X64_REG_RBX];
    guest.gpr[Gpr::Rdx.index()] = ucontext.uc_mcontext.gregs[GUEST_X64_REG_RDX];
    guest.gpr[Gpr::Rax.index()] = ucontext.uc_mcontext.gregs[GUEST_X64_REG_RAX];
    guest.gpr[Gpr::Rcx.index()] = ucontext.uc_mcontext.gregs[GUEST_X64_REG_RCX];
    guest.gpr[Gpr::Rsp.index()] = ucontext.uc_mcontext.gregs[GUEST_X64_REG_RSP];
    guest.rip = ucontext.uc_mcontext.gregs[GUEST_X64_REG_RIP];
    guest.set_rflags(ucontext.uc_mcontext.gregs[GUEST_X64_REG_EFL]);
    unpack_segment_selectors(guest, ucontext.uc_mcontext.gregs[GUEST_X64_REG_CSGSFS]);
}

fn apply_ucontext32(guest: &mut GuestContext, ucontext: &GuestX86UContext) {
    let gregs = &ucontext.uc_mcontext.gregs;
    guest.gpr[Gpr::Rdi.index()] = u64::from(gregs[GUEST_X86_REG_EDI]);
    guest.gpr[Gpr::Rsi.index()] = u64::from(gregs[GUEST_X86_REG_ESI]);
    guest.gpr[Gpr::Rbp.index()] = u64::from(gregs[GUEST_X86_REG_EBP]);
    guest.gpr[Gpr::Rsp.index()] = u64::from(gregs[GUEST_X86_REG_ESP]);
    guest.gpr[Gpr::Rbx.index()] = u64::from(gregs[GUEST_X86_REG_EBX]);
    guest.gpr[Gpr::Rdx.index()] = u64::from(gregs[GUEST_X86_REG_EDX]);
    guest.gpr[Gpr::Rcx.index()] = u64::from(gregs[GUEST_X86_REG_ECX]);
    guest.gpr[Gpr::Rax.index()] = u64::from(gregs[GUEST_X86_REG_EAX]);
    guest.rip = u64::from(gregs[GUEST_X86_REG_EIP]);
    guest.set_rflags(u64::from(gregs[GUEST_X86_REG_EFL]));
    guest.gs = gregs[GUEST_X86_REG_GS] as u16;
    guest.fs = gregs[GUEST_X86_REG_FS] as u16;
    guest.es = gregs[GUEST_X86_REG_ES] as u16;
    guest.ds = gregs[GUEST_X86_REG_DS] as u16;
    guest.cs = gregs[GUEST_X86_REG_CS] as u16;
    guest.ss = gregs[GUEST_X86_REG_SS] as u16;
}

fn build_xstate(guest: &mut GuestContext, mode: GuestMode) -> GuestX64XState {
    let mut xstate = GuestX64XState::default();
    xstate.fpstate.fcw = guest.fp_control;
    xstate.fpstate.fsw = (guest.fp_status & 0xC7FF) | ((u16::from(guest.x87_top) & 7) << 11);
    xstate.fpstate.mxcsr = guest.mxcsr;
    xstate.fpstate.mxcsr_mask = 0x0000_FFFF;
    unsafe {
        runtime::helpers::cross86_x87_fxsave_legacy(
            guest as *mut GuestContext,
            (&mut xstate.fpstate as *mut GuestX64LibcFpState) as u64,
        );
    }
    let count = if mode == GuestMode::X86 { 8 } else { 16 };
    xstate.fpstate.xmm[..count].copy_from_slice(&guest.xmm[..count]);
    xstate.fpstate.sw_reserved.magic1 = FP_XSTATE_MAGIC1;
    xstate.fpstate.sw_reserved.extended_size = (XSTATE_WITH_MAGIC
        + if mode == GuestMode::X86 {
            FSAVE_BYTES
        } else {
            0
        }) as u32;
    xstate.fpstate.sw_reserved.xfeatures = GUEST_X64_XFEATURE_MASK;
    xstate.fpstate.sw_reserved.xstate_size = size_of::<GuestX64XState>() as u32;
    xstate.xstate_hdr.xfeatures = GUEST_X64_XFEATURE_MASK;
    xstate.ymmh.ymmh_space[..count].copy_from_slice(&guest.ymm_hi_values()[..count]);
    xstate
}

fn build_fsave(guest: &GuestContext, fp: &GuestX64LibcFpState) -> GuestX86Fsave {
    let mut legacy = GuestX86Fsave {
        control: 0xffff_0000 | u32::from(fp.fcw),
        status: 0xffff_0000 | u32::from(fp.fsw),
        tag: 0xffff_0000 | u32::from(runtime::helpers::x87_full_tag_word(guest)),
        ip: fp.fip as u32,
        cs: u32::from(guest.cs) | (u32::from(fp.fop) << 16),
        data: fp.fdp as u32,
        ds: u32::from(guest.ds),
        saved_status: fp.fsw,
        ..Default::default()
    };
    for (dst, src) in legacy.st.iter_mut().zip(&fp.st) {
        dst.copy_from_slice(&src[..10]);
    }
    legacy
}

fn write_xstate(
    process: &LinuxProcess,
    addr: u64,
    state: &GuestX64XState,
) -> Result<(), SignalFrameError> {
    write_guest_value(process, addr, state)?;
    write_guest_value(process, addr + XSTATE_BYTES, &FP_XSTATE_MAGIC2)
}

fn apply_fpstate(
    process: &LinuxProcess,
    guest: &mut GuestContext,
    fpstate_addr: u64,
    mode: GuestMode,
) -> Result<(), SignalFrameError> {
    if fpstate_addr == 0 {
        return Ok(());
    }
    let compat = mode == GuestMode::X86;
    let addr = fpstate_addr
        .checked_add(if compat { FSAVE_BYTES } else { 0 })
        .ok_or(SignalFrameError::InvalidFrame)?;
    let mut fpstate: GuestX64LibcFpState = read_guest_value(process, addr)?;
    if (fpstate.mxcsr & !0x0000_FFFF) != 0 {
        return Err(SignalFrameError::InvalidFrame);
    }
    // Linux i386 restores x87 from the leading FSAVE image, and SSE/AVX
    // from the following aligned extended state.
    if compat {
        let legacy: GuestX86Fsave = read_guest_value(process, fpstate_addr)?;
        fpstate.fcw = legacy.control as u16;
        fpstate.fsw = legacy.status as u16;
        fpstate.ftw = 0;
        for (i, (dst, src)) in fpstate.st.iter_mut().zip(&legacy.st).enumerate() {
            if (legacy.tag >> (2 * i)) & 3 != 3 {
                fpstate.ftw |= 1 << i;
            }
            dst[..10].copy_from_slice(src);
        }
    }
    guest.fp_control = fpstate.fcw;
    guest.fp_status = fpstate.fsw;
    unsafe {
        runtime::helpers::cross86_x87_fxrstor_legacy(guest, (&raw const fpstate) as u64);
    }
    guest.set_mxcsr(fpstate.mxcsr);
    let count = if compat { 8 } else { 16 };
    guest.xmm[..count].copy_from_slice(&fpstate.xmm[..count]);
    let mut upper = guest.ymm_hi_values();
    upper[..count].fill([0; 16]);
    let sw = fpstate.sw_reserved;
    if sw.magic1 == FP_XSTATE_MAGIC1
        && sw.xfeatures & GUEST_X64_XFEATURE_YMM != 0
        && u64::from(sw.xstate_size) == XSTATE_BYTES
        && u64::from(sw.extended_size) >= XSTATE_WITH_MAGIC
        && read_guest_value::<u32>(
            process,
            addr.checked_add(XSTATE_BYTES)
                .ok_or(SignalFrameError::InvalidFrame)?,
        )? == FP_XSTATE_MAGIC2
    {
        let xstate: GuestX64XState = read_guest_value(process, addr)?;
        if xstate.xstate_hdr.xfeatures & GUEST_X64_XFEATURE_YMM != 0 {
            upper[..count].copy_from_slice(&xstate.ymmh.ymmh_space[..count]);
        }
    }
    guest.set_ymm_hi_values(upper);
    Ok(())
}

fn same_host_state(current: &GuestContext, saved: &GuestContext) -> bool {
    let x87_same = current.x87_top == saved.x87_top
        && current.x87_tag_abridged == saved.x87_tag_abridged
        && (0..8).all(|slot| {
            ((saved.x87_tag_abridged >> slot) & 1) == 0
                || (current.x87_stack[slot] == saved.x87_stack[slot]
                    && (current.x87_precise_valid ^ saved.x87_precise_valid) & (1 << slot) == 0
                    && (saved.x87_precise_valid & (1 << slot) == 0
                        || (current.x87_precise_signif[slot] == saved.x87_precise_signif[slot]
                            && current.x87_precise_signexp[slot]
                                == saved.x87_precise_signexp[slot])))
        });
    current.gpr == saved.gpr
        && current.rip == saved.rip
        && current.reconstruct_rflags() == saved.reconstruct_rflags()
        && current.es == saved.es
        && current.cs == saved.cs
        && current.ss == saved.ss
        && current.ds == saved.ds
        && current.fs == saved.fs
        && current.gs == saved.gs
        && current.fp_status == saved.fp_status
        && current.fp_control == saved.fp_control
        && x87_same
        && current.mxcsr == saved.mxcsr
        && current.xmm == saved.xmm
        && current.ymm_hi_values() == saved.ymm_hi_values()
}

fn reset_guest_fp_state_for_signal_handler(guest: &mut GuestContext) {
    guest.fp_control = 0x037F;
    guest.fp_status = 0;
    guest.x87_top = 0;
    guest.x87_tag_abridged = 0;
    guest.x87_precise_valid = 0;
    guest.x87_stack = [0; 8];
    guest.x87_precise_signexp = [0; 8];
    guest.x87_precise_signif = [0; 8];
    guest.set_mxcsr(0x1F80);
    guest.xmm = [[0; 16]; 16];
    guest.set_ymm_hi_values([[0; 16]; 16]);
}

fn current_guest_signal_stack(thread: &LinuxThread, guest_rsp: u64) -> GuestX64Stack {
    let mut stack = thread.guest_signal_stack();
    if thread.guest_signal_stack_in_use(guest_rsp) {
        stack.ss_flags |= libc::SS_ONSTACK;
    } else if stack.ss_size == 0 {
        stack.ss_flags = crate::abi::SS_DISABLE;
    }
    stack
}

fn current_guest_signal_stack32(thread: &LinuxThread, guest_rsp: u64) -> GuestX86Stack {
    let stack = current_guest_signal_stack(thread, guest_rsp);
    GuestX86Stack {
        ss_sp: stack.ss_sp as u32,
        ss_flags: stack.ss_flags,
        ss_size: stack.ss_size as u32,
    }
}

fn write_x86_sigmask(sigmask: &mut GuestX86SigSet, mask: u64) {
    sigmask.val[0] = mask as u32;
    sigmask.val[1] = (mask >> 32) as u32;
}

fn x86_sigmask_to_u64(sigmask: &GuestX86SigSet) -> u64 {
    u64::from(sigmask.val[0]) | (u64::from(sigmask.val[1]) << 32)
}

fn signal_handler_stack_pointer(
    thread: &LinuxThread,
    guest: &GuestContext,
    sa_flags: u64,
) -> (u64, bool) {
    let saved_rsp = guest.gpr[Gpr::Rsp.index()];
    if (sa_flags & crate::abi::SA_ONSTACK) == 0 || thread.guest_signal_stack_in_use(saved_rsp) {
        return (saved_rsp, false);
    }

    let stack = thread.guest_signal_stack();
    if (stack.ss_flags & crate::abi::SS_DISABLE) != 0 || stack.ss_size == 0 {
        return (saved_rsp, false);
    }
    (stack.ss_sp.saturating_add(stack.ss_size), true)
}

fn pack_segment_selectors(guest: &GuestContext) -> u64 {
    (u64::from(guest.ss) << 48)
        | (u64::from(guest.fs) << 32)
        | (u64::from(guest.gs) << 16)
        | u64::from(guest.cs)
}

fn unpack_segment_selectors(guest: &mut GuestContext, packed: u64) {
    guest.cs = (packed & 0xFFFF) as u16;
    guest.gs = ((packed >> 16) & 0xFFFF) as u16;
    guest.fs = ((packed >> 32) & 0xFFFF) as u16;
    guest.ss = ((packed >> 48) & 0xFFFF) as u16;
}

fn fault_signal_number(fault: runtime::fault::SynchronousFault) -> Option<i32> {
    guest_exception::signal(fault).map(i32::from)
}

/// What one guest signal delivery carries into the handler frame.
struct SignalDelivery {
    signal: i32,
    siginfo: GuestSigInfo,
    error_code: u64,
    trap_number: u64,
    cr2: u64,
    host_continuation: u64,
}

fn enter_guest_signal_handler(
    process: &LinuxProcess,
    thread: &mut LinuxThread,
    guest: &mut GuestContext,
    delivery: SignalDelivery,
) -> Result<FaultDelivery, SignalFrameError> {
    let SignalDelivery {
        signal,
        siginfo,
        error_code,
        trap_number,
        cr2,
        host_continuation,
    } = delivery;
    let action = process.signal_action(signal).unwrap_or_default();
    if action.handler <= GUEST_SIG_IGN {
        return Ok(FaultDelivery::DefaultTerminate(signal));
    }
    if action.restorer == 0 {
        return Err(SignalFrameError::MissingRestorer { signal });
    }
    let mut interrupted = guest.clone();
    let frame_mode = signal_frame_mode(process, thread, &interrupted);
    let saved_rsp = interrupted.gpr[Gpr::Rsp.index()];
    let saved_altstack_active = thread.guest_signal_stack_in_use(saved_rsp);
    let (handler_rsp, activated_altstack) =
        signal_handler_stack_pointer(thread, &interrupted, action.flags);
    let xstate = build_xstate(&mut interrupted, frame_mode);

    let (return_addr, siginfo_addr, ucontext_addr, saved_frame) = match frame_mode {
        GuestMode::X86_64 => {
            let layout = X64SignalFrameLayout::new(handler_rsp);
            let record = SavedSignalFrame::new(
                saved_altstack_active,
                layout.ucontext_addr,
                host_continuation,
                &interrupted.guest,
            );
            let cookie = thread.push_signal_frame(record);
            let ucontext = build_ucontext_from_state(
                thread,
                &interrupted,
                error_code,
                trap_number,
                cr2,
                layout.fpstate_addr,
                cookie,
            );

            let write_result = (|| -> Result<(), SignalFrameError> {
                write_guest_value(process, layout.return_addr, &action.restorer)?;
                write_guest_value(process, layout.ucontext_addr, &ucontext)?;
                write_guest_value(process, layout.siginfo_addr, &siginfo)?;
                write_xstate(process, layout.fpstate_addr, &xstate)?;
                Ok(())
            })();
            if let Err(err) = write_result {
                let _ = thread.take_signal_frame(cookie);
                return Err(err);
            }

            (
                layout.return_addr,
                layout.siginfo_addr,
                layout.ucontext_addr,
                cookie,
            )
        }
        GuestMode::X86 => {
            let stack_cursor = align_down(handler_rsp.saturating_sub(SIGNAL_REDZONE_BYTES), 16);
            let fx_addr = align_down(
                stack_cursor.saturating_sub(XSTATE_WITH_MAGIC),
                GUEST_X64_XSTATE_ALIGN,
            );
            let fpstate_addr = fx_addr.saturating_sub(FSAVE_BYTES);
            let siginfo_addr = align_down(
                fpstate_addr.saturating_sub(size_of::<GuestX86SigInfo>() as u64),
                16,
            );
            let ucontext_addr = align_down(
                siginfo_addr.saturating_sub(size_of::<GuestX86UContext>() as u64),
                16,
            );
            let frame_addr = align_down(
                ucontext_addr.saturating_sub(size_of::<SignalFrameCookie32>() as u64),
                16,
            );
            let return_addr = frame_addr.saturating_sub(16);
            let record = SavedSignalFrame::new(
                saved_altstack_active,
                ucontext_addr,
                host_continuation,
                &interrupted.guest,
            );
            let cookie = thread.push_signal_frame(record);
            let token = SignalFrameCookie32 {
                magic: SIGNAL_PRIVATE_RECORD_MAGIC,
                cookie,
                ucontext_addr,
            };
            let ucontext = build_ucontext32_from_state(
                thread,
                &interrupted,
                error_code,
                trap_number,
                cr2,
                fpstate_addr,
            );

            let write_result = (|| -> Result<(), SignalFrameError> {
                write_guest_value(process, return_addr, &(action.restorer as u32))?;
                write_guest_value(process, return_addr + 4, &(signal as u32))?;
                write_guest_value(process, return_addr + 8, &(siginfo_addr as u32))?;
                write_guest_value(process, return_addr + 12, &(ucontext_addr as u32))?;
                write_guest_value(process, frame_addr, &token)?;
                write_guest_value(process, ucontext_addr, &ucontext)?;
                write_guest_value(process, siginfo_addr, &GuestX86SigInfo::from(siginfo))?;
                write_guest_value(
                    process,
                    fpstate_addr,
                    &build_fsave(&interrupted, &xstate.fpstate),
                )?;
                write_xstate(process, fx_addr, &xstate)?;
                Ok(())
            })();
            if let Err(err) = write_result {
                let _ = thread.take_signal_frame(cookie);
                return Err(err);
            }

            (return_addr, siginfo_addr, ucontext_addr, cookie)
        }
    };

    let mut handler_mask = thread.signal_mask() | action.mask.value;
    if action.flags & libc::SA_NODEFER as u64 == 0 {
        handler_mask |= 1_u64 << (signal - 1);
    }
    if let Err(errno) = set_thread_signal_mask(thread, handler_mask) {
        let _ = thread.take_signal_frame(saved_frame);
        return Err(SignalFrameError::HostSigprocmask(errno));
    }
    if activated_altstack {
        thread.set_guest_signal_stack_active(true);
    }

    let mut handler_rflags = interrupted.reconstruct_rflags();
    handler_rflags &= !(1_u64 << 8);
    handler_rflags &= !(1_u64 << 10);
    guest.set_rflags(handler_rflags);
    guest.gpr[Gpr::Rsp.index()] = return_addr;
    guest.gpr[Gpr::Rax.index()] = 0;
    if frame_mode == GuestMode::X86_64 {
        guest.cs = 0x33;
        guest.ss = 0x2b;
        guest.fs = 0;
        guest.gs = 0;
        guest.fs_base = thread.fs_base();
        guest.gs_base = thread.gs_base();
        guest.segment_base_dirty &= !(SEGMENT_BASE_DIRTY_FS | SEGMENT_BASE_DIRTY_GS);
        guest.gpr[Gpr::Rdi.index()] = signal as u64;
        guest.gpr[Gpr::Rsi.index()] = siginfo_addr;
        guest.gpr[Gpr::Rdx.index()] = ucontext_addr;
    }
    guest.rip = action.handler;
    guest.runtime.exit = Default::default();
    guest.runtime.fault = Default::default();
    reset_guest_fp_state_for_signal_handler(guest);
    Ok(FaultDelivery::Delivered)
}

fn signal_frame_mode(
    process: &LinuxProcess,
    _thread: &LinuxThread,
    guest: &GuestContext,
) -> GuestMode {
    let _ = guest;
    process.guest_mode()
}

fn set_thread_signal_mask(thread: &mut LinuxThread, new_mask: u64) -> Result<(), i32> {
    let host_mask = host_signal_mask(new_mask);
    thread.set_signal_mask_with_host_sync(new_mask, host_mask)
}

pub(crate) fn host_signal_mask(mask: u64) -> u64 {
    let reserved = (1_u64 << (crate::abi::SIGBUS - 1)) | (1_u64 << (crate::abi::SIGSEGV - 1));
    mask & !reserved
}

fn align_down(value: u64, align: u64) -> u64 {
    value & !(align - 1)
}

fn read_guest_value<T>(process: &LinuxProcess, guest_addr: u64) -> Result<T, SignalFrameError> {
    let mut value = MaybeUninit::<T>::uninit();
    let bytes =
        unsafe { slice::from_raw_parts_mut(value.as_mut_ptr().cast::<u8>(), size_of::<T>()) };
    process
        .read_memory(guest_addr, bytes)
        .map_err(SignalFrameError::MemoryRead)?;
    Ok(unsafe { value.assume_init() })
}

fn write_guest_value<T>(
    process: &LinuxProcess,
    guest_addr: u64,
    value: &T,
) -> Result<(), SignalFrameError>
where
    T: Sized,
{
    let bytes = unsafe { slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>()) };
    process
        .write_memory(guest_addr, bytes)
        .map_err(SignalFrameError::MemoryWrite)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_resume_requires_unchanged_guest_registers() {
        let mut saved = GuestContext::default();
        saved.set_rflags(0xA53);

        let mut restored = saved.clone();
        restored.set_rflags(saved.reconstruct_rflags());
        assert!(same_host_state(&restored, &saved));

        restored.gpr[Gpr::Rax.index()] = 1;
        assert!(!same_host_state(&restored, &saved));
    }

    #[test]
    fn host_resume_detects_changes_below_double_precision() {
        let mut saved = GuestContext::default();
        saved.x87_tag_abridged = 1;
        saved.x87_precise_valid = 1;
        saved.x87_stack[0] = 1.0f64.to_bits();
        saved.x87_precise_signif[0] = 1 << 63;
        saved.x87_precise_signexp[0] = 0x3fff;
        let mut restored = saved.clone();
        restored.x87_precise_signif[0] |= 1;
        assert!(!same_host_state(&restored, &saved));
        restored.x87_precise_signif[0] &= !1;
        restored.x87_precise_signif[1] = 1;
        assert!(same_host_state(&restored, &saved));
    }

    #[test]
    fn compat_fpstate_uses_fsave_for_x87_and_fxsave_for_xmm() {
        let process = LinuxProcess::new(GuestMode::X86);
        let base = process
            .map_anonymous(
                None,
                process.host_page_size(),
                crate::MappingPerms::READ | crate::MappingPerms::WRITE,
                None,
            )
            .unwrap_or_else(|err| panic!("map frame: {err}"))
            + 16;
        let mut guest = GuestContext::default();
        guest.x87_top = 7;
        guest.x87_tag_abridged = 0x80;
        guest.x87_stack[7] = 1.0f64.to_bits();
        guest.xmm[0][0] = 1;
        guest.xmm[7][0] = 7;
        let state = build_xstate(&mut guest, GuestMode::X86);
        let mut legacy = build_fsave(&guest, &state.fpstate);
        legacy.st[0][0] = 1;
        write_guest_value(&process, base, &legacy).unwrap_or_else(|e| panic!("{e}"));
        write_xstate(&process, base + 112, &state).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            read_guest_value::<u32>(&process, base + 576).ok(),
            Some(FP_XSTATE_MAGIC1)
        );
        assert_eq!(
            read_guest_value::<u32>(&process, base + 580).ok(),
            Some(948)
        );
        assert_eq!(
            read_guest_value::<u32>(&process, base + 944).ok(),
            Some(FP_XSTATE_MAGIC2)
        );
        write_guest_value(&process, base + 272, &42u32).unwrap_or_else(|e| panic!("{e}"));
        apply_fpstate(&process, &mut guest, base, GuestMode::X86).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(guest.xmm[0][0], 42);
        assert_eq!(guest.xmm[7][0], 7);
        assert_eq!(guest.x87_precise_signif[7], (1 << 63) | 1);
    }

    #[test]
    fn x64_frame_identifies_its_private_cookie() {
        let mut thread = LinuxThread::default();
        let guest = GuestContext::default();
        let current = X64SignalFrameLayout::new(0x7fff_ffff_dfc0);
        let cookie1 = thread.push_signal_frame(SavedSignalFrame::new(
            false,
            current.ucontext_addr,
            0,
            &guest.guest,
        ));
        let cookie2 = thread.push_signal_frame(SavedSignalFrame::new(
            false,
            current.ucontext_addr,
            0,
            &guest.guest,
        ));
        assert_ne!(cookie1, 0);
        assert_ne!(cookie1, cookie2);

        let ucontext = build_ucontext_from_state(
            &thread,
            &guest,
            0,
            0,
            0,
            current.fpstate_addr,
            cookie2,
        );
        assert_eq!(
            ucontext.uc_mcontext.reserved[X64_PRIVATE_RECORD_SLOT],
            cookie2
        );
        assert!(thread.take_signal_frame(cookie2).is_some());
        assert!(thread.take_signal_frame(cookie2).is_none());
        assert!(thread.take_signal_frame(cookie1).is_some());
    }

    #[test]
    fn xstate_roundtrip_preserves_x87_stack_and_validates_mxcsr() {
        let mut guest = GuestContext::default();
        guest.fp_control = 0x037F;
        guest.x87_top = 6;
        guest.x87_tag_abridged = (1 << 6) | (1 << 7);
        guest.x87_stack[6] = 3.5_f64.to_bits();
        guest.x87_stack[7] = (-7.25_f64).to_bits();
        guest.fp_status = (6_u16 << 11) | 0x0001;
        guest.set_mxcsr(0x3F80);

        let xstate = build_xstate(&mut guest, GuestMode::X86_64);
        assert_eq!(xstate.fpstate.sw_reserved.extended_size, 836);
        assert_eq!(xstate.fpstate.sw_reserved.xstate_size, 832);
        assert_eq!(xstate.fpstate.ftw as u8, guest.x87_tag_abridged);
        assert_eq!((xstate.fpstate.fsw >> 11) & 7, 6);

        let mut restored = GuestContext::default();
        restored.fp_control = xstate.fpstate.fcw;
        restored.fp_status = xstate.fpstate.fsw;
        unsafe {
            runtime::helpers::cross86_x87_fxrstor_legacy(
                &mut restored as *mut GuestContext,
                (&xstate.fpstate as *const GuestX64LibcFpState) as u64,
            );
        }
        assert_eq!(restored.x87_top, 6);
        assert_eq!(restored.x87_tag_abridged, guest.x87_tag_abridged);
        assert_eq!(f64::from_bits(restored.x87_stack[6]), 3.5);
        assert_eq!(f64::from_bits(restored.x87_stack[7]), -7.25);
    }

    #[test]
    fn ucontext32_roundtrip_preserves_handler_edits() {
        let mut thread = LinuxThread::default();
        thread.set_signal_mask((1_u64 << 4) | (1_u64 << 40));

        let mut guest = GuestContext::default();
        guest.rip = 0x804_1000;
        guest.es = 0x23;
        guest.cs = 0x1b;
        guest.ss = 0x23;
        guest.ds = 0x23;
        guest.fs = 0x33;
        guest.gs = 0x43;
        guest.gpr[Gpr::Rax.index()] = 0x1111_2222;
        guest.gpr[Gpr::Rbx.index()] = 0x3333_4444;
        guest.gpr[Gpr::Rcx.index()] = 0x5555_6666;
        guest.gpr[Gpr::Rdx.index()] = 0x7777_8888;
        guest.gpr[Gpr::Rsi.index()] = 0x9999_AAAA;
        guest.gpr[Gpr::Rdi.index()] = 0xBBBB_CCCC;
        guest.gpr[Gpr::Rbp.index()] = 0xBFFF_1000;
        guest.gpr[Gpr::Rsp.index()] = 0xBFFF_2000;
        guest.set_rflags(0x246);

        let mut ucontext = build_ucontext32_from_state(&thread, &guest, 0x55, 0x66, 0xDEAD_BEEF, 0);
        assert_eq!(
            x86_sigmask_to_u64(&ucontext.uc_sigmask),
            thread.signal_mask()
        );
        assert_eq!(ucontext.uc_mcontext.gregs[GUEST_X86_REG_EIP], 0x804_1000);
        assert_eq!(ucontext.uc_mcontext.gregs[GUEST_X86_REG_EAX], 0x1111_2222);
        assert_eq!(ucontext.uc_mcontext.gregs[GUEST_X86_REG_EFL], 0x246);

        ucontext.uc_mcontext.gregs[GUEST_X86_REG_EIP] = 0x804_2000;
        ucontext.uc_mcontext.gregs[GUEST_X86_REG_EAX] = 0xABCD_EF01;
        ucontext.uc_mcontext.gregs[GUEST_X86_REG_ESP] = 0xBFFF_3000;
        ucontext.uc_mcontext.gregs[GUEST_X86_REG_EFL] = 0x202;

        let mut restored = guest.clone();
        apply_ucontext32(&mut restored, &ucontext);

        assert_eq!(restored.rip, 0x804_2000);
        assert_eq!(restored.gpr[Gpr::Rax.index()], 0xABCD_EF01);
        assert_eq!(restored.gpr[Gpr::Rsp.index()], 0xBFFF_3000);
        assert_eq!(restored.reconstruct_rflags() & 0xFFF, 0x202);
        assert_eq!(restored.fs, 0x33);
        assert_eq!(restored.gs, 0x43);
    }

    #[test]
    fn signal_frame_mode_follows_process_abi() {
        let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        let thread = LinuxThread::default();
        let mut guest = GuestContext::default();

        guest.cs = 0x33;
        assert_eq!(
            signal_frame_mode(&process, &thread, &guest),
            GuestMode::X86_64
        );

        guest.cs = 0x23;
        assert_eq!(
            signal_frame_mode(&process, &thread, &guest),
            GuestMode::X86_64
        );

        let process = LinuxProcess::with_default_address_space(GuestMode::X86)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        assert_eq!(signal_frame_mode(&process, &thread, &guest), GuestMode::X86);
    }

    #[test]
    fn x64_signal_layout_keeps_linux_abi_prefix() {
        let top = 0x7fff_ffff_f000_u64;
        let layout = X64SignalFrameLayout::new(top);

        assert_eq!(layout.return_addr % 16, 8);
        assert_eq!(layout.ucontext_addr, layout.return_addr + 8);
        assert!(layout.ucontext_addr < layout.siginfo_addr);
        assert!(layout.siginfo_addr < layout.fpstate_addr);
        assert_eq!(layout.fpstate_addr % GUEST_X64_XSTATE_ALIGN, 0);
        assert!(top - layout.return_addr <= crate::abi::GUEST_X86_MINSIGSTKSZ);
    }

    #[test]
    fn altstack_use_follows_current_rsp() {
        let mut thread = LinuxThread::default();
        thread.set_guest_signal_stack(GuestX64Stack {
            ss_sp: 0x7000,
            ss_flags: 0,
            _pad: 0,
            ss_size: 0x1000,
        });
        thread.set_guest_signal_stack_active(true);

        let mut guest = GuestContext::default();
        guest.gpr[Gpr::Rsp.index()] = 0x4000;
        let (handler_rsp, activated) =
            signal_handler_stack_pointer(&thread, &guest, crate::abi::SA_ONSTACK);
        assert_eq!(handler_rsp, 0x8000);
        assert!(activated);
        assert_eq!(
            current_guest_signal_stack(&thread, guest.gpr[Gpr::Rsp.index()]).ss_flags
                & libc::SS_ONSTACK,
            0
        );

        guest.gpr[Gpr::Rsp.index()] = 0x7800;
        let (handler_rsp, activated) =
            signal_handler_stack_pointer(&thread, &guest, crate::abi::SA_ONSTACK);
        assert_eq!(handler_rsp, 0x7800);
        assert!(!activated);
        assert_ne!(
            current_guest_signal_stack(&thread, guest.gpr[Gpr::Rsp.index()]).ss_flags
                & libc::SS_ONSTACK,
            0
        );
    }
}
