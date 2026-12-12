use alloc::format;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::hint::spin_loop;
use core::mem::size_of;
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use runtime::context::{Gpr, GuestContext};

use crate::{LinuxProcess, abi, hostcalls, procfs};

const ENV_PREFIX: &[u8] = b"CROSS86_TRACE_FD=";
const TRACE_MAGIC: u64 = 0x4352_4f53_5338_3654;
const TRACE_VERSION: u32 = 3;
const TRACE_SLOT_COUNT: usize = 64;
const TRACE_MAP_BYTES: usize = 64 * 1024;
// Zero marks the end of the initialized prefix. A reaped child leaves a
// reusable slot without hiding any later processes from lookup.
const VACANT_PID: u32 = u32::MAX;
const REAPING_PID: u32 = u32::MAX - 1;

const STOP_NONE: u32 = 0;
const STOP_SIGNAL: u32 = 1;
const STOP_SYSCALL_ENTER: u32 = 2;
const STOP_SYSCALL_EXIT: u32 = 3;

const RESUME_CONTINUE: u32 = 0;
const RESUME_SYSCALL_ENTER: u32 = 1;
const RESUME_SYSCALL_EXIT: u32 = 2;
const RESUME_SYSEMU_ENTER: u32 = 3;
const RESUME_SYSEMU_SKIP: u32 = 4;
const RESUME_FORCE_RETURN: u32 = 5;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct X64UserRegs {
    pub r15: u64,
    pub r14: u64,
    pub r13: u64,
    pub r12: u64,
    pub rbp: u64,
    pub rbx: u64,
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rax: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub orig_rax: u64,
    pub rip: u64,
    pub cs: u64,
    pub eflags: u64,
    pub rsp: u64,
    pub ss: u64,
    pub fs_base: u64,
    pub gs_base: u64,
    pub ds: u64,
    pub es: u64,
    pub fs: u64,
    pub gs: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct X86UserRegs {
    pub ebx: u32,
    pub ecx: u32,
    pub edx: u32,
    pub esi: u32,
    pub edi: u32,
    pub ebp: u32,
    pub eax: u32,
    pub xds: u32,
    pub xes: u32,
    pub xfs: u32,
    pub xgs: u32,
    pub orig_eax: u32,
    pub eip: u32,
    pub xcs: u32,
    pub eflags: u32,
    pub esp: u32,
    pub xss: u32,
}

const _: () = assert!(core::mem::size_of::<X86UserRegs>() == 68);

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TraceStopSnapshot {
    pub kind: u32,
    pub options: u64,
    pub siginfo: abi::GuestSigInfo,
}

#[repr(C)]
struct TraceSlot {
    seq: AtomicU32,
    pid: AtomicU32,
    traced: AtomicU32,
    resume_mode: AtomicU32,
    stop_kind: AtomicU32,
    stop_signal: AtomicU32,
    maps_len: AtomicU32,
    _pad: AtomicU32,
    options: AtomicU64,
    last_wait_status: AtomicU32,
    tracer_pid: AtomicU32,
    regs: X64UserRegs,
    siginfo: abi::GuestSigInfo,
    maps: [u8; TRACE_MAP_BYTES],
}

#[repr(C)]
struct TraceTable {
    magic: AtomicU64,
    version: AtomicU32,
    _pad: AtomicU32,
    slots: [TraceSlot; TRACE_SLOT_COUNT],
}

#[derive(Debug)]
pub(crate) struct TraceShared {
    fd: i32,
    table: NonNull<TraceTable>,
    len: usize,
}

unsafe impl Send for TraceShared {}
unsafe impl Sync for TraceShared {}

impl Drop for TraceShared {
    fn drop(&mut self) {
        let _ = hostcalls::munmap(self.table.as_ptr().cast(), self.len);
        crate::internal_fd::close_internal(self.fd);
    }
}

pub(crate) fn install(trace_fd: Option<i32>) -> Option<Arc<TraceShared>> {
    if let Some(fd) = trace_fd {
        // The previous loader already moved this fd out of the guest's way.
        crate::internal_fd::register(fd);
        match unsafe { TraceShared::attach(fd) } {
            Some(shared) => return Some(Arc::new(shared)),
            None => {
                crate::internal_fd::close_internal(fd);
                return None;
            }
        }
    }

    let fd = elevate_trace_fd(hostcalls::memfd_create(c"cross86-trace", 0).ok()?)?;
    let len = size_of::<TraceTable>();
    if hostcalls::ftruncate(fd, len as i64).is_err() {
        crate::internal_fd::close_internal(fd);
        return None;
    }

    let Some(shared) = (unsafe { TraceShared::attach(fd) }) else {
        crate::internal_fd::close_internal(fd);
        return None;
    };
    shared.initialize_new();
    Some(Arc::new(shared))
}

pub(crate) fn trace_env_entry(process: &LinuxProcess) -> Option<Vec<u8>> {
    let shared = process.trace_shared()?;
    Some(format!("{ENV_PREFIX_STR}{}", shared.fd()).into_bytes())
}

pub(crate) fn register_process(process: &LinuxProcess, pid: u64) {
    let Some(shared) = process.trace_shared() else {
        return;
    };
    let Some(slot) = shared.claim_slot(pid) else {
        return;
    };
    let traced = slot.traced.load(Ordering::Acquire);
    let tracer_pid = slot.tracer_pid.load(Ordering::Acquire);
    let options = slot.options.load(Ordering::Acquire);
    shared.clear_slot(slot);
    slot.pid.store(pid as u32, Ordering::Release);
    slot.traced.store(traced, Ordering::Release);
    slot.tracer_pid.store(tracer_pid, Ordering::Release);
    slot.options.store(options, Ordering::Release);
}

pub(crate) fn unregister_process(process: &LinuxProcess, pid: u64) {
    let Some(shared) = process.trace_shared() else {
        return;
    };
    let Some(slot) = shared.find_slot(pid) else {
        return;
    };
    shared.clear_slot(slot);
}

pub(crate) fn reap_process(process: &LinuxProcess, pid: u64) {
    let Some(shared) = process.trace_shared() else {
        return;
    };
    if let Some(slot) = shared.find_slot(pid) {
        shared.release_reaped(slot, pid);
    }
}

pub(crate) fn enable_traceme(process: &LinuxProcess, pid: u64) {
    let Some(shared) = process.trace_shared() else {
        return;
    };
    let Some(slot) = shared.claim_slot(pid) else {
        return;
    };
    slot.traced.store(1, Ordering::Release);
    slot.tracer_pid
        .store(hostcalls::getppid() as u32, Ordering::Release);
    slot.resume_mode.store(RESUME_CONTINUE, Ordering::Release);
}

pub(crate) fn mark_attached(process: &LinuxProcess, pid: u64) {
    let Some(shared) = process.trace_shared() else {
        return;
    };
    let Some(slot) = shared.claim_slot(pid) else {
        return;
    };
    slot.traced.store(1, Ordering::Release);
    slot.tracer_pid
        .store(hostcalls::getpid() as u32, Ordering::Release);
}

pub(crate) fn mark_detached(process: &LinuxProcess, pid: u64) {
    let Some(shared) = process.trace_shared() else {
        return;
    };
    let Some(slot) = shared.find_slot(pid) else {
        return;
    };
    slot.traced.store(0, Ordering::Release);
    slot.tracer_pid.store(0, Ordering::Release);
    if !matches!(
        slot.resume_mode.load(Ordering::Acquire),
        RESUME_SYSEMU_SKIP | RESUME_FORCE_RETURN
    ) {
        slot.resume_mode.store(RESUME_CONTINUE, Ordering::Release);
    }
    slot.stop_kind.store(STOP_NONE, Ordering::Release);
    slot.stop_signal.store(0, Ordering::Release);
}

pub(crate) fn is_traced(process: &LinuxProcess, pid: u64) -> bool {
    let Some(shared) = process.trace_shared() else {
        return false;
    };
    let Some(slot) = shared.find_slot(pid) else {
        return false;
    };
    slot.traced.load(Ordering::Acquire) != 0
}

pub(crate) fn tracer_pid(process: &LinuxProcess, pid: u64) -> Option<u64> {
    let shared = process.trace_shared()?;
    let slot = shared.find_slot(pid)?;
    let tracer_pid = slot.tracer_pid.load(Ordering::Acquire);
    (tracer_pid != 0).then_some(tracer_pid as u64)
}

pub(crate) fn inherit_ptrace_state(
    process: &LinuxProcess,
    parent_pid: u64,
    child_pid: u64,
    option: u64,
) {
    let Some(shared) = process.trace_shared() else {
        return;
    };
    let Some(parent) = shared.find_slot(parent_pid) else {
        return;
    };
    if parent.traced.load(Ordering::Acquire) == 0 {
        return;
    }
    let parent_options = parent.options.load(Ordering::Acquire);
    if (parent_options & option) == 0 {
        return;
    }
    let tracer_pid = parent.tracer_pid.load(Ordering::Acquire);
    if tracer_pid == 0 {
        return;
    }
    let Some(child) = shared.claim_slot(child_pid) else {
        return;
    };
    child.traced.store(1, Ordering::Release);
    child.tracer_pid.store(tracer_pid, Ordering::Release);
    child.options.store(parent_options, Ordering::Release);
    child.resume_mode.store(RESUME_CONTINUE, Ordering::Release);
}

pub(crate) fn write_maps(process: &LinuxProcess, pid: u64) {
    let Some(shared) = process.trace_shared() else {
        return;
    };
    let Some(slot) = shared.claim_slot(pid) else {
        return;
    };
    let maps = procfs::build_proc_self_maps(process);
    shared.write_maps(slot, maps.as_bytes());
}

pub(crate) fn read_maps(process: &LinuxProcess, pid: u64) -> Option<Vec<u8>> {
    let shared = process.trace_shared()?;
    let slot = shared.find_slot(pid)?;
    let maps = shared.read_maps(slot)?;
    (slot.pid.load(Ordering::Acquire) == pid as u32).then_some(maps)
}

pub(crate) fn read_regs(process: &LinuxProcess, pid: u64) -> Option<X64UserRegs> {
    let shared = process.trace_shared()?;
    let slot = shared.find_slot(pid)?;
    shared.read_regs(slot)
}

pub(crate) fn has_process(process: &LinuxProcess, pid: u64) -> bool {
    let Some(shared) = process.trace_shared() else {
        return false;
    };
    shared.find_slot(pid).is_some()
}

pub(crate) fn set_regs(process: &LinuxProcess, pid: u64, regs: &X64UserRegs) -> bool {
    let Some(shared) = process.trace_shared() else {
        return false;
    };
    let Some(slot) = shared.find_slot(pid) else {
        return false;
    };
    shared.write_regs(
        slot,
        regs,
        slot.stop_kind.load(Ordering::Acquire),
        slot.stop_signal.load(Ordering::Acquire) as i32,
        &shared.read_siginfo(slot).unwrap_or_default(),
    );
    true
}

pub(crate) fn set_ptrace_options(process: &LinuxProcess, pid: u64, options: u64) {
    let Some(shared) = process.trace_shared() else {
        return;
    };
    let Some(slot) = shared.claim_slot(pid) else {
        return;
    };
    slot.traced.store(1, Ordering::Release);
    slot.tracer_pid
        .store(hostcalls::getpid() as u32, Ordering::Release);
    slot.options.store(options, Ordering::Release);
}

pub(crate) fn ptrace_options(process: &LinuxProcess, pid: u64) -> Option<u64> {
    let shared = process.trace_shared()?;
    let slot = shared.find_slot(pid)?;
    Some(slot.options.load(Ordering::Acquire))
}

pub(crate) fn read_stop(process: &LinuxProcess, pid: u64) -> Option<TraceStopSnapshot> {
    let shared = process.trace_shared()?;
    let slot = shared.find_slot(pid)?;
    shared.read_stop(slot)
}

pub(crate) fn stash_wait_status(process: &LinuxProcess, pid: u64, status: i32) {
    let Some(shared) = process.trace_shared() else {
        return;
    };
    let Some(slot) = shared.find_slot(pid) else {
        return;
    };
    slot.last_wait_status
        .store((status as u32).wrapping_add(1), Ordering::Release);
}

pub(crate) fn take_wait_status(process: &LinuxProcess, pid: u64) -> Option<i32> {
    let shared = process.trace_shared()?;
    let slot = shared.find_slot(pid)?;
    let encoded = slot.last_wait_status.swap(0, Ordering::AcqRel);
    if encoded == 0 {
        return None;
    }
    shared.release_reaped(slot, pid);
    Some(encoded.wrapping_sub(1) as i32)
}

pub(crate) fn promote_interrupted_pause_exit(
    process: &LinuxProcess,
    pid: u64,
    signal: i32,
) -> bool {
    let Some(shared) = process.trace_shared() else {
        return false;
    };
    let Some(slot) = shared.find_slot(pid) else {
        return false;
    };
    if slot.traced.load(Ordering::Acquire) == 0
        || slot.resume_mode.load(Ordering::Acquire) != RESUME_SYSCALL_EXIT
    {
        return false;
    }
    let Some(mut regs) = shared.read_regs(slot) else {
        return false;
    };
    if regs.orig_rax != 34 {
        return false;
    }
    regs.rax = (-514_i64) as u64;
    let siginfo = abi::GuestSigInfo {
        si_signo: abi::SIGTRAP as u32,
        si_errno: signal as u32,
        si_code: abi::SIGTRAP as u32,
        pad0: 0,
        pad: [0; 28],
    };
    shared.write_regs(slot, &regs, STOP_SYSCALL_EXIT, abi::SIGTRAP, &siginfo);
    true
}

pub(crate) fn detach_signal(process: &LinuxProcess, pid: u64) -> Option<u64> {
    let stop = read_stop(process, pid)?;
    if stop.kind != STOP_SYSCALL_EXIT || stop.siginfo.si_errno == 0 {
        return None;
    }
    let regs = read_regs(process, pid)?;
    if regs.orig_rax != 34 {
        return None;
    }
    let shared = process.trace_shared()?;
    let slot = shared.find_slot(pid)?;
    slot.resume_mode
        .store(RESUME_FORCE_RETURN, Ordering::Release);
    Some(stop.siginfo.si_errno as u64)
}

pub(crate) fn consume_forced_pause_result(process: &LinuxProcess, pid: u64) -> Option<u64> {
    let shared = process.trace_shared()?;
    let slot = shared.find_slot(pid)?;
    slot.resume_mode
        .compare_exchange(
            RESUME_FORCE_RETURN,
            RESUME_CONTINUE,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .ok()?;
    shared.read_regs(slot).map(|regs| regs.rax)
}

pub(crate) fn request_resume_continue(process: &LinuxProcess, pid: u64) -> bool {
    let Some(shared) = process.trace_shared() else {
        return false;
    };
    let Some(slot) = shared.find_slot(pid) else {
        return false;
    };
    if slot.traced.load(Ordering::Acquire) == 0 {
        return false;
    }
    slot.resume_mode.store(RESUME_CONTINUE, Ordering::Release);
    true
}

pub(crate) fn request_resume_syscall(process: &LinuxProcess, pid: u64) -> bool {
    let Some(shared) = process.trace_shared() else {
        return false;
    };
    let Some(slot) = shared.find_slot(pid) else {
        return false;
    };
    if slot.traced.load(Ordering::Acquire) == 0 {
        return false;
    }
    let stop_kind = slot.stop_kind.load(Ordering::Acquire);
    let resume_mode = slot.resume_mode.load(Ordering::Acquire);
    let next = match stop_kind {
        STOP_SYSCALL_ENTER => RESUME_SYSCALL_EXIT,
        STOP_SYSCALL_EXIT => RESUME_SYSCALL_ENTER,
        _ => match resume_mode {
            RESUME_SYSCALL_EXIT => RESUME_SYSCALL_EXIT,
            RESUME_SYSEMU_ENTER => RESUME_SYSEMU_ENTER,
            _ => RESUME_SYSCALL_ENTER,
        },
    };
    slot.resume_mode.store(next, Ordering::Release);
    true
}

pub(crate) fn request_resume_sysemu(process: &LinuxProcess, pid: u64) -> bool {
    let Some(shared) = process.trace_shared() else {
        return false;
    };
    let Some(slot) = shared.find_slot(pid) else {
        return false;
    };
    if slot.traced.load(Ordering::Acquire) == 0 {
        return false;
    }
    slot.resume_mode
        .store(RESUME_SYSEMU_ENTER, Ordering::Release);
    true
}

pub(crate) fn resume_at_syscall_exit(process: &LinuxProcess, pid: u64) {
    let Some(shared) = process.trace_shared() else {
        return;
    };
    let Some(slot) = shared.find_slot(pid) else {
        return;
    };
    if slot.traced.load(Ordering::Acquire) == 0 {
        return;
    }
    slot.resume_mode
        .store(RESUME_SYSCALL_EXIT, Ordering::Release);
}

pub(crate) fn prepare_sysemu_detach(process: &LinuxProcess, pid: u64) {
    let Some(shared) = process.trace_shared() else {
        return;
    };
    let Some(slot) = shared.find_slot(pid) else {
        return;
    };
    if slot.resume_mode.load(Ordering::Acquire) == RESUME_SYSEMU_ENTER {
        slot.resume_mode
            .store(RESUME_SYSEMU_SKIP, Ordering::Release);
    }
}

pub(crate) fn consume_sysemu_skip(trace_shared: Option<&Arc<TraceShared>>, pid: u64) -> bool {
    let Some(shared) = trace_shared else {
        return false;
    };
    let Some(slot) = shared.find_slot(pid) else {
        return false;
    };
    slot.resume_mode
        .compare_exchange(
            RESUME_SYSEMU_SKIP,
            RESUME_CONTINUE,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .is_ok()
}

pub(crate) fn sync_after_host_stop(process: &LinuxProcess, pid: u64, guest: &mut GuestContext) {
    let Some(shared) = process.trace_shared() else {
        return;
    };
    let Some(slot) = shared.find_slot(pid) else {
        return;
    };
    let stop_kind = slot.stop_kind.load(Ordering::Acquire);
    let Some(regs) = shared.read_regs(slot) else {
        return;
    };
    apply_regs_to_guest(guest, &regs);
    if stop_kind == STOP_SYSCALL_ENTER {
        guest.gpr[Gpr::Rax.index()] = regs.orig_rax;
    }
    slot.stop_kind.store(STOP_NONE, Ordering::Release);
    slot.stop_signal.store(0, Ordering::Release);
}

pub(crate) fn stop_on_syscall_entry(
    trace_shared: Option<&Arc<TraceShared>>,
    process: &LinuxProcess,
    pid: u64,
    guest: &mut GuestContext,
    orig_rax: u64,
) -> bool {
    stop_on_guest_event(
        trace_shared,
        process,
        pid,
        guest,
        orig_rax,
        STOP_SYSCALL_ENTER,
        abi::SIGTRAP,
    )
}

pub(crate) fn stop_on_syscall_exit(
    trace_shared: Option<&Arc<TraceShared>>,
    process: &LinuxProcess,
    pid: u64,
    guest: &mut GuestContext,
    orig_rax: u64,
) -> bool {
    stop_on_guest_event(
        trace_shared,
        process,
        pid,
        guest,
        orig_rax,
        STOP_SYSCALL_EXIT,
        abi::SIGTRAP,
    )
}

pub(crate) fn write_signal_stop(
    process: &LinuxProcess,
    pid: u64,
    guest: &GuestContext,
    orig_rax: u64,
    signal: i32,
) {
    let Some(shared) = process.trace_shared() else {
        return;
    };
    let Some(slot) = shared.claim_slot(pid) else {
        return;
    };
    let regs = regs_from_guest(guest, orig_rax);
    let siginfo = abi::GuestSigInfo {
        si_signo: signal as u32,
        si_errno: 0,
        si_code: 0,
        pad0: 0,
        pad: [0; 28],
    };
    shared.write_regs(slot, &regs, STOP_SIGNAL, signal, &siginfo);
}

const ENV_PREFIX_STR: &str = "CROSS86_TRACE_FD=";

fn stop_on_guest_event(
    trace_shared: Option<&Arc<TraceShared>>,
    process: &LinuxProcess,
    pid: u64,
    guest: &mut GuestContext,
    orig_rax: u64,
    stop_kind: u32,
    signal: i32,
) -> bool {
    let Some(shared) = trace_shared else {
        return false;
    };
    let Some(slot) = shared.find_slot(pid) else {
        return false;
    };
    if slot.traced.load(Ordering::Acquire) == 0 {
        return false;
    }

    let expected_mode = match stop_kind {
        STOP_SYSCALL_ENTER => {
            let mode = slot.resume_mode.load(Ordering::Acquire);
            if matches!(mode, RESUME_SYSCALL_ENTER | RESUME_SYSEMU_ENTER) {
                mode
            } else {
                return false;
            }
        }
        STOP_SYSCALL_EXIT => RESUME_SYSCALL_EXIT,
        _ => return false,
    };
    if slot.resume_mode.load(Ordering::Acquire) != expected_mode {
        return false;
    }

    let mut regs = regs_from_guest(guest, orig_rax);
    if stop_kind == STOP_SYSCALL_ENTER {
        regs.rax = (-abi::ENOSYS as i64) as u64;
    }
    let siginfo = abi::GuestSigInfo {
        si_signo: signal as u32,
        si_errno: 0,
        si_code: abi::SIGTRAP as u32,
        pad0: 0,
        pad: [0; 28],
    };
    shared.write_regs(slot, &regs, stop_kind, signal, &siginfo);
    let _ = hostcalls::tgkill(hostcalls::getpid(), hostcalls::gettid(), signal);
    sync_after_host_stop(process, pid, guest);
    true
}

pub(crate) fn trace_fd_from_env(envp: &[Vec<u8>]) -> Option<i32> {
    // The loader appends its descriptor after the guest's environment.
    let value = envp
        .iter()
        .rev()
        .find_map(|entry| entry.strip_prefix(ENV_PREFIX))?;
    let text = core::str::from_utf8(value).ok()?;
    let fd = text.parse::<i32>().ok().filter(|fd| *fd >= 0)?;
    // A stale environment entry must never take ownership of an unrelated fd.
    if hostcalls::fstat(fd).ok()?.st_size != size_of::<TraceTable>() as i64 {
        return None;
    }
    let mut header = [0; 12];
    (hostcalls::pread(fd, &mut header, 0).ok()? == header.len()
        && header[..8] == TRACE_MAGIC.to_ne_bytes()
        && header[8..] == TRACE_VERSION.to_ne_bytes())
    .then_some(fd)
}

fn elevate_trace_fd(fd: i32) -> Option<i32> {
    crate::internal_fd::adopt(fd, false).ok()
}

impl TraceShared {
    pub(crate) fn fd(&self) -> i32 {
        self.fd
    }

    unsafe fn attach(fd: i32) -> Option<Self> {
        let len = size_of::<TraceTable>();
        let ptr = hostcalls::mmap(
            ptr::null_mut(),
            len,
            abi::PROT_READ | abi::PROT_WRITE,
            abi::MAP_SHARED,
            fd,
            0,
        )
        .ok()?;
        let table = NonNull::new(ptr.cast::<TraceTable>())?;
        Some(Self { fd, table, len })
    }

    fn initialize_new(&self) {
        // A fresh memfd extended by ftruncate is already zero-filled. Avoid
        // faulting every per-process maps buffer into RSS before ptrace uses it.
        debug_assert_eq!(self.magic(), 0);
        self.table().magic.store(TRACE_MAGIC, Ordering::Release);
        self.table().version.store(TRACE_VERSION, Ordering::Release);
    }

    fn magic(&self) -> u64 {
        self.table().magic.load(Ordering::Acquire)
    }

    fn table(&self) -> &TraceTable {
        unsafe { self.table.as_ref() }
    }

    fn slots(&self) -> &[TraceSlot; TRACE_SLOT_COUNT] {
        &self.table().slots
    }

    fn claim_slot(&self, pid: u64) -> Option<&TraceSlot> {
        let pid = u32::try_from(pid).ok()?;
        if pid == 0 || pid > i32::MAX as u32 {
            return None;
        }
        loop {
            let mut free = None;
            for slot in self.slots() {
                let owner = slot.pid.load(Ordering::Acquire);
                if owner == pid {
                    return Some(slot);
                }
                if matches!(owner, 0 | VACANT_PID) && free.is_none() {
                    free = Some((slot, owner));
                }
                if owner == 0 {
                    break;
                }
            }
            let (slot, owner) = free?;
            if slot
                .pid
                .compare_exchange(owner, pid, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Some(slot);
            }
        }
    }

    fn find_slot(&self, pid: u64) -> Option<&TraceSlot> {
        let pid = u32::try_from(pid).ok()?;
        if pid == 0 || pid > i32::MAX as u32 {
            return None;
        }
        for slot in self.slots() {
            let owner = slot.pid.load(Ordering::Acquire);
            if owner == 0 {
                break;
            }
            if owner == pid {
                return Some(slot);
            }
        }
        None
    }

    fn release_reaped(&self, slot: &TraceSlot, pid: u64) {
        // A tracer may consume the host exit before the parent takes the
        // saved status. Both readers must finish before the slot is reused.
        if slot.traced.load(Ordering::Acquire) != 0
            || slot.last_wait_status.load(Ordering::Acquire) != 0
            || slot
                .pid
                .compare_exchange(pid as u32, REAPING_PID, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            return;
        }
        self.clear_slot(slot);
        slot.pid.store(VACANT_PID, Ordering::Release);
    }

    fn clear_slot(&self, slot: &TraceSlot) {
        // A terminated writer may have left the sequence odd.
        slot.seq.fetch_or(1, Ordering::AcqRel);
        unsafe {
            let base = slot as *const TraceSlot as *mut TraceSlot;
            (*base).regs = X64UserRegs::default();
            (*base).siginfo = abi::GuestSigInfo::default();
        }
        Self::replace_maps(slot, &[]);
        slot.traced.store(0, Ordering::Relaxed);
        slot.resume_mode.store(RESUME_CONTINUE, Ordering::Relaxed);
        slot.stop_kind.store(STOP_NONE, Ordering::Relaxed);
        slot.stop_signal.store(0, Ordering::Relaxed);
        slot.options.store(0, Ordering::Relaxed);
        slot.last_wait_status.store(0, Ordering::Relaxed);
        slot.tracer_pid.store(0, Ordering::Relaxed);
        self.end_write(slot);
    }

    fn write_regs(
        &self,
        slot: &TraceSlot,
        regs: &X64UserRegs,
        stop_kind: u32,
        stop_signal: i32,
        siginfo: &abi::GuestSigInfo,
    ) {
        self.begin_write(slot);
        unsafe {
            let base = slot as *const TraceSlot as *mut TraceSlot;
            (*base).regs = *regs;
            (*base).siginfo = *siginfo;
        }
        slot.stop_kind.store(stop_kind, Ordering::Relaxed);
        slot.stop_signal
            .store(stop_signal.max(0) as u32, Ordering::Relaxed);
        self.end_write(slot);
    }

    fn read_regs(&self, slot: &TraceSlot) -> Option<X64UserRegs> {
        self.read_copy(slot, |slot_ptr| unsafe { (*slot_ptr).regs })
    }

    fn read_siginfo(&self, slot: &TraceSlot) -> Option<abi::GuestSigInfo> {
        self.read_copy(slot, |slot_ptr| unsafe { (*slot_ptr).siginfo })
    }

    fn read_stop(&self, slot: &TraceSlot) -> Option<TraceStopSnapshot> {
        self.read_copy(slot, |slot_ptr| unsafe {
            TraceStopSnapshot {
                kind: (*slot_ptr).stop_kind.load(Ordering::Relaxed),
                options: (*slot_ptr).options.load(Ordering::Relaxed),
                siginfo: (*slot_ptr).siginfo,
            }
        })
    }

    fn write_maps(&self, slot: &TraceSlot, bytes: &[u8]) {
        self.begin_write(slot);
        Self::replace_maps(slot, bytes);
        self.end_write(slot);
    }

    fn replace_maps(slot: &TraceSlot, bytes: &[u8]) {
        let len = bytes.len().min(TRACE_MAP_BYTES);
        let previous = (slot.maps_len.load(Ordering::Relaxed) as usize).min(TRACE_MAP_BYTES);
        unsafe {
            let base = slot as *const TraceSlot as *mut TraceSlot;
            ptr::copy_nonoverlapping(bytes.as_ptr(), (*base).maps.as_mut_ptr(), len);
            // Fresh pages are already zero. Erase only the old, now unused tail.
            if len < previous {
                ptr::write_bytes((*base).maps.as_mut_ptr().add(len), 0, previous - len);
            }
        }
        slot.maps_len.store(len as u32, Ordering::Relaxed);
    }

    fn read_maps(&self, slot: &TraceSlot) -> Option<Vec<u8>> {
        let slot_ptr = slot as *const TraceSlot;
        loop {
            let start = slot.seq.load(Ordering::Acquire);
            if (start & 1) != 0 {
                spin_loop();
                continue;
            }

            let bytes = unsafe {
                let len = (*slot_ptr).maps_len.load(Ordering::Relaxed) as usize;
                let len = len.min(TRACE_MAP_BYTES);
                let maps = core::slice::from_raw_parts((*slot_ptr).maps.as_ptr(), len);
                maps.to_vec()
            };

            let end = slot.seq.load(Ordering::Acquire);
            if start == end {
                return Some(bytes);
            }
        }
    }

    fn begin_write(&self, slot: &TraceSlot) {
        slot.seq.fetch_add(1, Ordering::AcqRel);
    }

    fn end_write(&self, slot: &TraceSlot) {
        slot.seq.fetch_add(1, Ordering::Release);
    }

    fn read_copy<T: Copy>(
        &self,
        slot: &TraceSlot,
        mut f: impl FnMut(*const TraceSlot) -> T,
    ) -> Option<T> {
        let slot_ptr = slot as *const TraceSlot;
        loop {
            let start = slot.seq.load(Ordering::Acquire);
            if (start & 1) != 0 {
                spin_loop();
                continue;
            }

            let value = f(slot_ptr);

            let end = slot.seq.load(Ordering::Acquire);
            if start == end {
                return Some(value);
            }
        }
    }
}

fn regs_from_guest(guest: &GuestContext, orig_rax: u64) -> X64UserRegs {
    X64UserRegs {
        r15: guest.gpr[Gpr::R15.index()],
        r14: guest.gpr[Gpr::R14.index()],
        r13: guest.gpr[Gpr::R13.index()],
        r12: guest.gpr[Gpr::R12.index()],
        rbp: guest.gpr[Gpr::Rbp.index()],
        rbx: guest.gpr[Gpr::Rbx.index()],
        r11: guest.gpr[Gpr::R11.index()],
        r10: guest.gpr[Gpr::R10.index()],
        r9: guest.gpr[Gpr::R9.index()],
        r8: guest.gpr[Gpr::R8.index()],
        rax: guest.gpr[Gpr::Rax.index()],
        rcx: guest.gpr[Gpr::Rcx.index()],
        rdx: guest.gpr[Gpr::Rdx.index()],
        rsi: guest.gpr[Gpr::Rsi.index()],
        rdi: guest.gpr[Gpr::Rdi.index()],
        orig_rax,
        rip: guest.rip,
        cs: guest.cs as u64,
        eflags: guest.reconstruct_rflags(),
        rsp: guest.gpr[Gpr::Rsp.index()],
        ss: guest.ss as u64,
        fs_base: guest.fs_base,
        gs_base: guest.gs_base,
        ds: guest.ds as u64,
        es: guest.es as u64,
        fs: guest.fs as u64,
        gs: guest.gs as u64,
    }
}

fn apply_regs_to_guest(guest: &mut GuestContext, regs: &X64UserRegs) {
    guest.gpr[Gpr::R15.index()] = regs.r15;
    guest.gpr[Gpr::R14.index()] = regs.r14;
    guest.gpr[Gpr::R13.index()] = regs.r13;
    guest.gpr[Gpr::R12.index()] = regs.r12;
    guest.gpr[Gpr::Rbp.index()] = regs.rbp;
    guest.gpr[Gpr::Rbx.index()] = regs.rbx;
    guest.gpr[Gpr::R11.index()] = regs.r11;
    guest.gpr[Gpr::R10.index()] = regs.r10;
    guest.gpr[Gpr::R9.index()] = regs.r9;
    guest.gpr[Gpr::R8.index()] = regs.r8;
    guest.gpr[Gpr::Rax.index()] = regs.rax;
    guest.gpr[Gpr::Rcx.index()] = regs.rcx;
    guest.gpr[Gpr::Rdx.index()] = regs.rdx;
    guest.gpr[Gpr::Rsi.index()] = regs.rsi;
    guest.gpr[Gpr::Rdi.index()] = regs.rdi;
    guest.gpr[Gpr::Rsp.index()] = regs.rsp;
    guest.rip = regs.rip;
    guest.set_rflags(regs.eflags);
    guest.cs = regs.cs as u16;
    guest.ss = regs.ss as u16;
    guest.ds = regs.ds as u16;
    guest.es = regs.es as u16;
    guest.fs = regs.fs as u16;
    guest.gs = regs.gs as u16;
    guest.fs_base = regs.fs_base;
    guest.gs_base = regs.gs_base;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reaped_slots_can_be_reused_without_hiding_later_processes() {
        let shared = install(None).unwrap_or_else(|| panic!("create trace table"));
        let first = shared.claim_slot(1).unwrap_or_else(|| panic!("first"));
        let next = shared.claim_slot(2).unwrap_or_else(|| panic!("next"));
        shared.write_maps(first, b"longer");
        shared.write_maps(first, b"new");
        assert_eq!(&first.maps[..6], b"new\0\0\0");
        shared.write_maps(next, b"other");
        shared.release_reaped(first, 1);
        assert!(shared.find_slot(1).is_none());
        assert!(shared.find_slot(0).is_none());
        assert!(shared.find_slot(u64::from(VACANT_PID)).is_none());
        assert!(core::ptr::eq(
            shared.claim_slot(2).unwrap_or_else(|| panic!("next")),
            next
        ));
        for pid in 3..(TRACE_SLOT_COUNT as u64 * 3) {
            let slot = shared
                .claim_slot(pid)
                .unwrap_or_else(|| panic!("claim {pid}"));
            assert!(core::ptr::eq(slot, first));
            assert_eq!(slot.maps_len.load(Ordering::Relaxed), 0);
            assert_eq!(&slot.maps[..6], &[0; 6]);
            shared.release_reaped(slot, pid);
        }
        assert_eq!(shared.read_maps(next).as_deref(), Some(b"other".as_slice()));
    }

    #[test]
    fn wait_status_keeps_the_slot_until_the_parent_consumes_it() {
        let process = LinuxProcess::new(runtime::frontend::GuestMode::X86_64);
        process.set_trace_shared(install(None));
        register_process(&process, 42);
        mark_attached(&process, 42);
        reap_process(&process, 42);
        assert!(is_traced(&process, 42));
        stash_wait_status(&process, 42, 7 << 8);
        mark_detached(&process, 42);
        reap_process(&process, 42);
        assert!(has_process(&process, 42));
        assert_eq!(take_wait_status(&process, 42), Some(7 << 8));
        assert!(!has_process(&process, 42));
    }

    #[test]
    fn only_reuse_an_initialized_trace_table() {
        let fd = hostcalls::memfd_create(c"cross86-test-header", 0)
            .unwrap_or_else(|errno| panic!("memfd_create: {errno}"));
        let env = [format!("{ENV_PREFIX_STR}{fd}").into_bytes()];
        assert_eq!(trace_fd_from_env(&env), None);
        hostcalls::ftruncate(fd, size_of::<TraceTable>() as i64)
            .unwrap_or_else(|errno| panic!("ftruncate: {errno}"));
        assert_eq!(trace_fd_from_env(&env), None);
        hostcalls::close(fd).unwrap_or_else(|errno| panic!("close: {errno}"));

        let shared = install(None).unwrap_or_else(|| panic!("create trace table"));
        let env = [
            b"CROSS86_TRACE_FD=invalid".to_vec(),
            format!("{ENV_PREFIX_STR}{}", shared.fd()).into_bytes(),
        ];
        assert_eq!(trace_fd_from_env(&env), Some(shared.fd()));
    }
}
