use core::{mem::size_of, slice};

use crate::host_abi as libc;

pub const AT_FDCWD: i32 = -100;
pub const AT_SYMLINK_NOFOLLOW: i32 = 0x100;
pub const AT_REMOVEDIR: i32 = 0x200;
pub const UTIME_NOW: i64 = 1_073_741_823;
pub const UTIME_OMIT: i64 = 1_073_741_822;
pub const SIG_SETMASK: i32 = 2;
pub const SIGBUS: i32 = 7;
pub const SIGKILL: i32 = 9;
pub const SIGSEGV: i32 = 11;
pub const SIGTRAP: i32 = 5;
pub const SIGCHLD: i32 = 17;
pub const SIGSTOP: i32 = 19;
pub const SIGSYS: i32 = 31;
pub const PTRACE_TRACEME: u64 = 0;
pub const PTRACE_PEEKUSER: u64 = 3;
pub const PTRACE_POKETEXT: u64 = 4;
pub const PTRACE_POKEDATA: u64 = 5;
pub const PTRACE_POKEUSER: u64 = 6;
pub const PTRACE_CONT: u64 = 7;
pub const PTRACE_GETREGS: u64 = 12;
pub const PTRACE_SETREGS: u64 = 13;
pub const PTRACE_ATTACH: u64 = 16;
pub const PTRACE_DETACH: u64 = 17;
pub const PTRACE_SYSCALL: u64 = 24;
pub const PTRACE_SYSEMU: u64 = 31;
pub const PTRACE_SETOPTIONS: u64 = 0x4200;
pub const PTRACE_GETEVENTMSG: u64 = 0x4201;
pub const PTRACE_GETSIGINFO: u64 = 0x4202;
pub const PTRACE_SETSIGINFO: u64 = 0x4203;
pub const PTRACE_GETREGSET: u64 = 0x4204;
pub const PTRACE_SETREGSET: u64 = 0x4205;
pub const PTRACE_SEIZE: u64 = 0x4206;
pub const PTRACE_GETSIGMASK: u64 = 0x420a;
pub const PTRACE_SETSIGMASK: u64 = 0x420b;
pub const PTRACE_O_TRACESYSGOOD: u64 = 0x0000_0001;
pub const PTRACE_O_TRACEFORK: u64 = 0x0000_0002;
pub const PTRACE_O_TRACEVFORK: u64 = 0x0000_0004;
pub const PTRACE_O_TRACECLONE: u64 = 0x0000_0008;
pub const NT_PRSTATUS: u64 = 1;

pub const O_RDONLY: i32 = 0;
pub const O_CLOEXEC: i32 = 0o2000000;
pub const POLLIN: i16 = 0x0001;
pub const POLLPRI: i16 = 0x0002;
pub const POLLERR: i16 = 0x0008;
pub const POLLHUP: i16 = 0x0010;
pub const POLLNVAL: i16 = 0x0020;
pub const SA_ONSTACK: u64 = 0x0800_0000;
pub const SS_DISABLE: i32 = 2;
pub const SS_AUTODISARM: i32 = 1 << 31;
pub const UC_FP_XSTATE: u64 = 1 << 0;
pub const UC_SIGCONTEXT_SS: u64 = 1 << 1;
pub const UC_STRICT_RESTORE_SS: u64 = 1 << 2;

pub const GUEST_X64_XFEATURE_FP: u64 = 1 << 0;
pub const GUEST_X64_XFEATURE_SSE: u64 = 1 << 1;
pub const GUEST_X64_XFEATURE_YMM: u64 = 1 << 2;
pub const GUEST_X64_XFEATURE_MASK: u64 =
    GUEST_X64_XFEATURE_FP | GUEST_X64_XFEATURE_SSE | GUEST_X64_XFEATURE_YMM;
pub const GUEST_X64_XSTATE_ALIGN: u64 = 64;
pub const FP_XSTATE_MAGIC1: u32 = 0x4650_5853;
pub const FP_XSTATE_MAGIC2: u32 = 0x4650_5845;

pub const PROT_NONE: i32 = 0;
pub const PROT_READ: i32 = 0x1;
pub const PROT_WRITE: i32 = 0x2;
pub const PROT_EXEC: i32 = 0x4;

pub const MAP_PRIVATE: i32 = 0x02;
pub const MAP_SHARED: i32 = 0x01;
pub const MAP_ANON: i32 = 0x20;
pub const MAP_FIXED: i32 = 0x10;
pub const MAP_FIXED_NOREPLACE: i32 = 0x100000;
pub const MADV_DONTNEED: i32 = 4;
pub const MADV_HUGEPAGE: i32 = 14;
pub const MADV_COLLAPSE: i32 = 25;
pub const SHM_RDONLY: i32 = 0o10000;
pub const SHM_RND: i32 = 0o20000;
pub const SHM_REMAP: i32 = 0o40000;
pub const SHM_EXEC: i32 = 0o100000;
pub const IPC_RMID: i32 = 0;
pub const IPC_SET: i32 = 1;
pub const IPC_STAT: i32 = 2;
pub const IPC_INFO: i32 = 3;
pub const IPC_64: i32 = 0x100;
pub const SHM_LOCK: i32 = 11;
pub const SHM_UNLOCK: i32 = 12;
pub const SHM_STAT: i32 = 13;
pub const SHM_INFO: i32 = 14;
pub const SHM_STAT_ANY: i32 = 15;
pub const SEM_STAT: i32 = 18;
pub const SEM_STAT_ANY: i32 = 20;
pub const GUEST_X86_MINSIGSTKSZ: u64 = 2_048;

pub const EIO: i32 = 5;
pub const EBADF: i32 = 9;
pub const EPERM: i32 = 1;
pub const ESRCH: i32 = 3;
pub const EINTR: i32 = 4;
pub const ENOENT: i32 = 2;
pub const EACCES: i32 = 13;
pub const EFAULT: i32 = 14;
pub const ENOMEM: i32 = 12;
pub const EEXIST: i32 = 17;
pub const ENOTDIR: i32 = 20;
pub const EINVAL: i32 = 22;
pub const EMFILE: i32 = 24;
pub const ENAMETOOLONG: i32 = 36;
pub const ELOOP: i32 = 40;
pub const ENOSYS: i32 = 38;
pub const EOVERFLOW: i32 = 75;
pub const ELIBBAD: i32 = 80;
pub const EADDRINUSE: i32 = 98;
pub const EOPNOTSUPP: i32 = 95;

pub const CLONE_VM: usize = 0x0000_0100;
pub const CLONE_FS: usize = 0x0000_0200;
pub const CLONE_FILES: usize = 0x0000_0400;
pub const CLONE_SIGHAND: usize = 0x0000_0800;
pub const CLONE_THREAD: usize = 0x0001_0000;
pub const CLONE_SYSVSEM: usize = 0x0004_0000;
pub const CLONE_SETTLS: usize = 0x0008_0000;

pub type HostRlimit = libc::rlimit;
pub type HostRusage = libc::rusage;
pub type HostStat = libc::stat;
pub type HostStatfs = libc::statfs;
pub type HostStatx = libc::statx;
pub type HostSysinfo = libc::sysinfo;
pub type HostShmidDs = libc::shmid_ds;
pub type HostSchedParam = libc::sched_param;
pub type HostItimerspec = libc::itimerspec;
pub type HostTms = libc::tms;
pub type HostUtsname = libc::utsname;
pub type GuestStatfs = libc::statfs;
pub type GuestShmidDs = libc::shmid_ds;
pub type GuestSchedParam = libc::sched_param;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HostSemid64Ds {
    pub sem_perm: libc::ipc_perm,
    pub sem_otime: i64,
    pub sem_ctime: i64,
    pub sem_nsems: u64,
    pub __unused3: u64,
    pub __unused4: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestSemid64Ds {
    pub sem_perm: libc::ipc_perm,
    pub sem_otime: i64,
    pub __unused1: u64,
    pub sem_ctime: i64,
    pub __unused2: u64,
    pub sem_nsems: u64,
    pub __unused3: u64,
    pub __unused4: u64,
}

impl GuestSemid64Ds {
    #[must_use]
    pub fn from_host(host: HostSemid64Ds) -> Self {
        Self {
            sem_perm: host.sem_perm,
            sem_otime: host.sem_otime,
            __unused1: 0,
            sem_ctime: host.sem_ctime,
            __unused2: 0,
            sem_nsems: host.sem_nsems,
            __unused3: host.__unused3,
            __unused4: host.__unused4,
        }
    }

    #[must_use]
    pub fn to_host(self) -> HostSemid64Ds {
        HostSemid64Ds {
            sem_perm: self.sem_perm,
            sem_otime: self.sem_otime,
            sem_ctime: self.sem_ctime,
            sem_nsems: self.sem_nsems,
            __unused3: self.__unused3,
            __unused4: self.__unused4,
        }
    }
}

pub const LINUX_CAPABILITY_VERSION_1: u32 = 0x1998_0330;
pub const LINUX_CAPABILITY_VERSION_2: u32 = 0x2007_1026;
pub const LINUX_CAPABILITY_VERSION_3: u32 = 0x2008_0522;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HostIovec {
    pub iov_base: *mut core::ffi::c_void,
    pub iov_len: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HostPollFd {
    pub fd: i32,
    pub events: i16,
    pub revents: i16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HostOpenHow {
    pub flags: u64,
    pub mode: u64,
    pub resolve: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HostKernelSigSet {
    pub sig: [u64; 1],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HostKernelSigAction {
    pub sa_sigaction: usize,
    pub sa_flags: u64,
    pub sa_restorer: usize,
    pub sa_mask: HostKernelSigSet,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HostSignalStack {
    pub ss_sp: *mut core::ffi::c_void,
    pub ss_flags: i32,
    pub ss_size: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HostTimespec {
    pub tv_sec: i64,
    pub tv_nsec: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HostShminfo64 {
    pub shmmax: u64,
    pub shmmin: u64,
    pub shmmni: u64,
    pub shmseg: u64,
    pub shmall: u64,
    pub __unused1: u64,
    pub __unused2: u64,
    pub __unused3: u64,
    pub __unused4: u64,
}

pub type GuestShminfo64 = HostShminfo64;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HostShmInfo {
    pub used_ids: i32,
    pub __pad: i32,
    pub shm_tot: u64,
    pub shm_rss: u64,
    pub shm_swp: u64,
    pub swap_attempts: u64,
    pub swap_successes: u64,
}

pub type GuestShmInfo = HostShmInfo;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LinuxTermios {
    pub c_iflag: u32,
    pub c_oflag: u32,
    pub c_cflag: u32,
    pub c_lflag: u32,
    pub c_line: u8,
    pub c_cc: [u8; 32],
    pub c_ispeed: u32,
    pub c_ospeed: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LinuxWinsize {
    pub ws_row: u16,
    pub ws_col: u16,
    pub ws_xpixel: u16,
    pub ws_ypixel: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LinuxTermio {
    pub c_iflag: u16,
    pub c_oflag: u16,
    pub c_cflag: u16,
    pub c_lflag: u16,
    pub c_line: u8,
    pub c_cc: [u8; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestIfConf {
    pub ifc_len: i32,
    pub ifc_buf: u64,
}

pub const GUEST_IFREQ_SIZE: usize = 40;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestSaMask {
    pub value: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestSigAction {
    pub handler: u64,
    pub flags: u64,
    pub restorer: u64,
    pub mask: GuestSaMask,
}

pub const GUEST_X64_UCONTEXT_GREGS: usize = 23;
pub const GUEST_X64_SIGSET_WORDS: usize = 16;

pub const GUEST_X64_REG_R8: usize = 0;
pub const GUEST_X64_REG_R9: usize = 1;
pub const GUEST_X64_REG_R10: usize = 2;
pub const GUEST_X64_REG_R11: usize = 3;
pub const GUEST_X64_REG_R12: usize = 4;
pub const GUEST_X64_REG_R13: usize = 5;
pub const GUEST_X64_REG_R14: usize = 6;
pub const GUEST_X64_REG_R15: usize = 7;
pub const GUEST_X64_REG_RDI: usize = 8;
pub const GUEST_X64_REG_RSI: usize = 9;
pub const GUEST_X64_REG_RBP: usize = 10;
pub const GUEST_X64_REG_RBX: usize = 11;
pub const GUEST_X64_REG_RDX: usize = 12;
pub const GUEST_X64_REG_RAX: usize = 13;
pub const GUEST_X64_REG_RCX: usize = 14;
pub const GUEST_X64_REG_RSP: usize = 15;
pub const GUEST_X64_REG_RIP: usize = 16;
pub const GUEST_X64_REG_EFL: usize = 17;
pub const GUEST_X64_REG_CSGSFS: usize = 18;
pub const GUEST_X64_REG_ERR: usize = 19;
pub const GUEST_X64_REG_TRAPNO: usize = 20;
pub const GUEST_X64_REG_OLDMASK: usize = 21;
pub const GUEST_X64_REG_CR2: usize = 22;

pub const GUEST_X86_UCONTEXT_GREGS: usize = 19;
pub const GUEST_X86_SIGSET_WORDS: usize = 32;
pub const GUEST_X86_REG_GS: usize = 0;
pub const GUEST_X86_REG_FS: usize = 1;
pub const GUEST_X86_REG_ES: usize = 2;
pub const GUEST_X86_REG_DS: usize = 3;
pub const GUEST_X86_REG_EDI: usize = 4;
pub const GUEST_X86_REG_ESI: usize = 5;
pub const GUEST_X86_REG_EBP: usize = 6;
pub const GUEST_X86_REG_ESP: usize = 7;
pub const GUEST_X86_REG_EBX: usize = 8;
pub const GUEST_X86_REG_EDX: usize = 9;
pub const GUEST_X86_REG_ECX: usize = 10;
pub const GUEST_X86_REG_EAX: usize = 11;
pub const GUEST_X86_REG_TRAPNO: usize = 12;
pub const GUEST_X86_REG_ERR: usize = 13;
pub const GUEST_X86_REG_EIP: usize = 14;
pub const GUEST_X86_REG_CS: usize = 15;
pub const GUEST_X86_REG_EFL: usize = 16;
pub const GUEST_X86_REG_UESP: usize = 17;
pub const GUEST_X86_REG_SS: usize = 18;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestX64Stack {
    pub ss_sp: u64,
    pub ss_flags: i32,
    pub _pad: i32,
    pub ss_size: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestX64MContext {
    pub gregs: [u64; GUEST_X64_UCONTEXT_GREGS],
    pub fpregs: u64,
    pub reserved: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestX64SigSet {
    pub val: [u64; GUEST_X64_SIGSET_WORDS],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestX64UContext {
    pub uc_flags: u64,
    pub uc_link: u64,
    pub uc_stack: GuestX64Stack,
    pub uc_mcontext: GuestX64MContext,
    pub uc_sigmask: GuestX64SigSet,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestX86Stack {
    pub ss_sp: u32,
    pub ss_flags: i32,
    pub ss_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestX86MContext {
    pub gregs: [u32; GUEST_X86_UCONTEXT_GREGS],
    pub fpregs: u32,
    pub oldmask: u32,
    pub cr2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestX86SigSet {
    pub val: [u32; GUEST_X86_SIGSET_WORDS],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestX86UContext {
    pub uc_flags: u32,
    pub uc_link: u32,
    pub uc_stack: GuestX86Stack,
    pub uc_mcontext: GuestX86MContext,
    pub uc_sigmask: GuestX86SigSet,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestX64FpXSwBytes {
    pub magic1: u32,
    pub extended_size: u32,
    pub xfeatures: u64,
    pub xstate_size: u32,
    pub padding: [u32; 7],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
pub struct GuestX64LibcFpState {
    pub fcw: u16,
    pub fsw: u16,
    pub ftw: u16,
    pub fop: u16,
    pub fip: u64,
    pub fdp: u64,
    pub mxcsr: u32,
    pub mxcsr_mask: u32,
    pub st: [[u8; 16]; 8],
    pub xmm: [[u8; 16]; 16],
    pub reserved0: [u32; 12],
    pub sw_reserved: GuestX64FpXSwBytes,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestX64XStateHeader {
    pub xfeatures: u64,
    pub reserved1: [u64; 2],
    pub reserved2: [u64; 5],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestX64YmmHiState {
    pub ymmh_space: [[u8; 16]; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestX86Fsave {
    pub control: u32,
    pub status: u32,
    pub tag: u32,
    pub ip: u32,
    pub cs: u32,
    pub data: u32,
    pub ds: u32,
    pub st: [[u8; 10]; 8],
    pub saved_status: u16,
    pub magic: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestX64XState {
    pub fpstate: GuestX64LibcFpState,
    pub xstate_hdr: GuestX64XStateHeader,
    pub ymmh: GuestX64YmmHiState,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestSigInfo {
    pub si_signo: u32,
    pub si_errno: u32,
    pub si_code: u32,
    pub pad0: u32,
    pub pad: [u32; 28],
}

impl GuestSigInfo {
    pub fn set_sigfault_addr(&mut self, addr: u64) {
        self.pad[0] = addr as u32;
        self.pad[1] = (addr >> 32) as u32;
    }

    pub fn set_kill_sender(&mut self, pid: i32, uid: i32) {
        self.pad[0] = pid as u32;
        self.pad[1] = uid as u32;
    }

    pub fn set_sigsys(&mut self, call_addr: u64, syscall: u32, arch: u32) {
        self.pad[0] = call_addr as u32;
        self.pad[1] = (call_addr >> 32) as u32;
        self.pad[2] = syscall;
        self.pad[3] = arch;
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GuestX86SigInfo {
    pub si_signo: u32,
    pub si_errno: u32,
    pub si_code: u32,
    pub payload: [u32; 29],
}

impl From<GuestSigInfo> for GuestX86SigInfo {
    fn from(info: GuestSigInfo) -> Self {
        let mut payload = [0; 29];
        payload[..info.pad.len()].copy_from_slice(&info.pad);
        Self {
            si_signo: info.si_signo,
            si_errno: info.si_errno,
            si_code: info.si_code,
            payload,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestRlimit64 {
    pub current: u64,
    pub maximum: u64,
}

impl GuestRlimit64 {
    #[must_use]
    pub fn from_host(limit: HostRlimit) -> Self {
        Self {
            current: limit.rlim_cur,
            maximum: limit.rlim_max,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestRlimit32 {
    pub current: u32,
    pub maximum: u32,
}

impl GuestRlimit32 {
    #[must_use]
    pub fn from_host(limit: HostRlimit, maximum: u32) -> Self {
        Self {
            current: limit.rlim_cur.min(u64::from(maximum)) as u32,
            maximum: limit.rlim_max.min(u64::from(maximum)) as u32,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestTimespec {
    pub tv_sec: i64,
    pub tv_nsec: i64,
}

impl GuestTimespec {
    #[must_use]
    pub fn from_host(timespec: HostTimespec) -> Self {
        Self {
            tv_sec: timespec.tv_sec,
            tv_nsec: timespec.tv_nsec,
        }
    }

    #[must_use]
    pub fn to_host(self) -> HostTimespec {
        HostTimespec {
            tv_sec: self.tv_sec,
            tv_nsec: self.tv_nsec,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestTimespec32 {
    pub tv_sec: i32,
    pub tv_nsec: i32,
}

impl GuestTimespec32 {
    #[must_use]
    pub fn from_host(timespec: HostTimespec) -> Self {
        Self {
            tv_sec: clamp_i64_to_i32(timespec.tv_sec),
            tv_nsec: clamp_i64_to_i32(timespec.tv_nsec),
        }
    }

    #[must_use]
    pub fn to_host(self) -> HostTimespec {
        HostTimespec {
            tv_sec: i64::from(self.tv_sec),
            tv_nsec: i64::from(self.tv_nsec),
        }
    }
}

const fn clamp_i64_to_i32(value: i64) -> i32 {
    if value < i32::MIN as i64 {
        i32::MIN
    } else if value > i32::MAX as i64 {
        i32::MAX
    } else {
        value as i32
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestItimerspec {
    pub it_interval: GuestTimespec,
    pub it_value: GuestTimespec,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestItimerspec32 {
    pub it_interval: GuestTimespec32,
    pub it_value: GuestTimespec32,
}

impl GuestItimerspec {
    #[must_use]
    pub fn from_host(value: HostItimerspec) -> Self {
        Self {
            it_interval: GuestTimespec::from_host(HostTimespec {
                tv_sec: value.it_interval.tv_sec,
                tv_nsec: value.it_interval.tv_nsec,
            }),
            it_value: GuestTimespec::from_host(HostTimespec {
                tv_sec: value.it_value.tv_sec,
                tv_nsec: value.it_value.tv_nsec,
            }),
        }
    }

    #[must_use]
    pub fn to_host(self) -> HostItimerspec {
        HostItimerspec {
            it_interval: libc::timespec {
                tv_sec: self.it_interval.tv_sec,
                tv_nsec: self.it_interval.tv_nsec,
            },
            it_value: libc::timespec {
                tv_sec: self.it_value.tv_sec,
                tv_nsec: self.it_value.tv_nsec,
            },
        }
    }
}

impl GuestItimerspec32 {
    #[must_use]
    pub fn from_host(value: HostItimerspec) -> Self {
        Self {
            it_interval: GuestTimespec32::from_host(HostTimespec {
                tv_sec: value.it_interval.tv_sec,
                tv_nsec: value.it_interval.tv_nsec,
            }),
            it_value: GuestTimespec32::from_host(HostTimespec {
                tv_sec: value.it_value.tv_sec,
                tv_nsec: value.it_value.tv_nsec,
            }),
        }
    }

    #[must_use]
    pub fn to_host(self) -> HostItimerspec {
        let interval = self.it_interval.to_host();
        let value = self.it_value.to_host();
        HostItimerspec {
            it_interval: libc::timespec {
                tv_sec: interval.tv_sec,
                tv_nsec: interval.tv_nsec,
            },
            it_value: libc::timespec {
                tv_sec: value.tv_sec,
                tv_nsec: value.tv_nsec,
            },
        }
    }
}

const _: () = assert!(core::mem::size_of::<GuestItimerspec32>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestTimeval {
    pub tv_sec: i64,
    pub tv_usec: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HostTimeval {
    pub tv_sec: i64,
    pub tv_usec: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HostItimerval {
    pub it_interval: HostTimeval,
    pub it_value: HostTimeval,
}

impl GuestTimeval {
    #[must_use]
    pub fn from_host_realtime(timespec: HostTimespec) -> Self {
        Self {
            tv_sec: timespec.tv_sec,
            tv_usec: timespec.tv_nsec / 1_000,
        }
    }

    #[must_use]
    pub fn from_host(timeval: HostTimeval) -> Self {
        Self {
            tv_sec: timeval.tv_sec,
            tv_usec: timeval.tv_usec,
        }
    }

    #[must_use]
    pub fn to_host(self) -> HostTimeval {
        HostTimeval {
            tv_sec: self.tv_sec,
            tv_usec: self.tv_usec,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestItimerval {
    pub it_interval: GuestTimeval,
    pub it_value: GuestTimeval,
}

impl GuestItimerval {
    #[must_use]
    pub fn from_host(value: HostItimerval) -> Self {
        Self {
            it_interval: GuestTimeval::from_host(value.it_interval),
            it_value: GuestTimeval::from_host(value.it_value),
        }
    }

    #[must_use]
    pub fn to_host(self) -> HostItimerval {
        HostItimerval {
            it_interval: self.it_interval.to_host(),
            it_value: self.it_value.to_host(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestTimezone {
    pub tz_minuteswest: i32,
    pub tz_dsttime: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestIovec32 {
    pub iov_base: u32,
    pub iov_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestIovec64 {
    pub iov_base: u64,
    pub iov_len: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestPollFd {
    pub fd: i32,
    pub events: i16,
    pub revents: i16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestOpenHow {
    pub flags: u64,
    pub mode: u64,
    pub resolve: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestMsgHdr32 {
    pub msg_name: u32,
    pub msg_namelen: u32,
    pub msg_iov: u32,
    pub msg_iovlen: u32,
    pub msg_control: u32,
    pub msg_controllen: u32,
    pub msg_flags: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestMsgHdr64 {
    pub msg_name: u64,
    pub msg_namelen: u32,
    pub _pad0: u32,
    pub msg_iov: u64,
    pub msg_iovlen: u64,
    pub msg_control: u64,
    pub msg_controllen: u64,
    pub msg_flags: i32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestMMsgHdr32 {
    pub msg_hdr: GuestMsgHdr32,
    pub msg_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestMMsgHdr64 {
    pub msg_hdr: GuestMsgHdr64,
    pub msg_len: u32,
    pub _pad0: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestEpollEvent {
    pub events: u32,
    pub data: u64,
}

impl GuestEpollEvent {
    #[must_use]
    pub fn from_host(host: libc::epoll_event) -> Self {
        Self {
            events: host.events,
            data: host.u64,
        }
    }

    #[must_use]
    pub fn to_host(self) -> libc::epoll_event {
        libc::epoll_event {
            events: self.events,
            u64: self.data,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestCapabilityHeader {
    pub version: u32,
    pub pid: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestCapabilityData {
    pub effective: u32,
    pub permitted: u32,
    pub inheritable: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GuestStat {
    pub st_dev: u64,
    pub st_ino: u64,
    pub st_nlink: u64,
    pub st_mode: u32,
    pub st_uid: u32,
    pub st_gid: u32,
    pub pad0: u32,
    pub st_rdev: u64,
    pub st_size: i64,
    pub st_blksize: i64,
    pub st_blocks: i64,
    pub st_atime: u64,
    pub st_atime_nsec: u64,
    pub st_mtime: u64,
    pub st_mtime_nsec: u64,
    pub st_ctime: u64,
    pub st_ctime_nsec: u64,
    pub unused: [i64; 3],
}

impl GuestStat {
    #[must_use]
    pub fn from_host(stat: HostStat) -> Self {
        Self {
            st_dev: stat.st_dev,
            st_ino: stat.st_ino,
            st_nlink: stat.st_nlink as u64,
            st_mode: stat.st_mode,
            st_uid: stat.st_uid,
            st_gid: stat.st_gid,
            pad0: 0,
            st_rdev: stat.st_rdev,
            st_size: stat.st_size,
            st_blksize: stat.st_blksize as i64,
            st_blocks: stat.st_blocks,
            st_atime: stat.st_atime as u64,
            st_atime_nsec: stat.st_atime_nsec as u64,
            st_mtime: stat.st_mtime as u64,
            st_mtime_nsec: stat.st_mtime_nsec as u64,
            st_ctime: stat.st_ctime as u64,
            st_ctime_nsec: stat.st_ctime_nsec as u64,
            unused: [0; 3],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GuestUtsname {
    pub sysname: [u8; 65],
    pub nodename: [u8; 65],
    pub release: [u8; 65],
    pub version: [u8; 65],
    pub machine: [u8; 65],
    pub domainname: [u8; 65],
}

impl Default for GuestUtsname {
    fn default() -> Self {
        Self {
            sysname: [0; 65],
            nodename: [0; 65],
            release: [0; 65],
            version: [0; 65],
            machine: [0; 65],
            domainname: [0; 65],
        }
    }
}

impl GuestUtsname {
    #[must_use]
    pub fn from_host(host: &HostUtsname, machine: &[u8]) -> Self {
        let mut guest = Self::default();
        copy_c_char_field(&mut guest.sysname, bytes_of_c_char_array(&host.sysname));
        copy_c_char_field(&mut guest.nodename, bytes_of_c_char_array(&host.nodename));
        copy_c_char_field(&mut guest.release, bytes_of_c_char_array(&host.release));
        copy_c_char_field(&mut guest.version, bytes_of_c_char_array(&host.version));
        copy_c_char_field(
            &mut guest.domainname,
            bytes_of_c_char_array(&host.domainname),
        );
        copy_c_char_field(&mut guest.machine, machine);
        if guest.sysname[0] == 0 {
            copy_c_char_field(&mut guest.sysname, b"Linux");
        }
        guest
    }
}

fn bytes_of_c_char_array<const N: usize>(value: &[core::ffi::c_char; N]) -> &[u8] {
    unsafe {
        // SAFETY: `c_char` is a one-byte integer on Linux, so the byte view is layout-compatible.
        slice::from_raw_parts(value.as_ptr().cast::<u8>(), N)
    }
}

fn copy_c_char_field<const N: usize>(dst: &mut [u8; N], src: &[u8]) {
    let copied = src.iter().position(|byte| *byte == 0).unwrap_or(src.len());
    let copied = copied.min(N.saturating_sub(1));
    dst[..copied].copy_from_slice(&src[..copied]);
    dst[copied] = 0;
}

const _: () = assert!(size_of::<GuestSigAction>() == 32);
const _: () = assert!(size_of::<GuestX64Stack>() == 24);
const _: () = assert!(size_of::<GuestX64MContext>() == 256);
const _: () = assert!(size_of::<GuestX64SigSet>() == 128);
const _: () = assert!(size_of::<GuestX64UContext>() == 424);
const _: () = assert!(size_of::<GuestX86Stack>() == 12);
const _: () = assert!(size_of::<GuestX86MContext>() == 88);
const _: () = assert!(size_of::<GuestX86SigSet>() == 128);
const _: () = assert!(size_of::<GuestX86UContext>() == 236);
const _: () = assert!(size_of::<GuestX64FpXSwBytes>() == 48);
const _: () = assert!(size_of::<GuestX64LibcFpState>() == 512);
const _: () = assert!(size_of::<GuestX64XStateHeader>() == 64);
const _: () = assert!(size_of::<GuestX64YmmHiState>() == 256);
const _: () = assert!(size_of::<GuestX64XState>() == 832);
const _: () = assert!(size_of::<GuestX86Fsave>() == 112);
const _: () = assert!(size_of::<GuestSigInfo>() == 128);
const _: () = assert!(size_of::<GuestRlimit64>() == 16);
const _: () = assert!(size_of::<GuestTimespec>() == 16);
const _: () = assert!(size_of::<GuestTimespec32>() == 8);
const _: () = assert!(size_of::<GuestX86SigInfo>() == 128);
const _: () = assert!(size_of::<GuestTimeval>() == 16);
const _: () = assert!(size_of::<LinuxTermio>() == 18);
const _: () = assert!(size_of::<GuestIfConf>() == 16);
const _: () = assert!(size_of::<GuestTimezone>() == 8);
const _: () = assert!(size_of::<GuestIovec32>() == 8);
const _: () = assert!(size_of::<GuestIovec64>() == 16);
const _: () = assert!(size_of::<GuestPollFd>() == 8);
const _: () = assert!(size_of::<GuestOpenHow>() == 24);
const _: () = assert!(size_of::<GuestMsgHdr32>() == 28);
const _: () = assert!(size_of::<GuestMsgHdr64>() == 56);
const _: () = assert!(size_of::<GuestMMsgHdr32>() == 32);
const _: () = assert!(size_of::<GuestMMsgHdr64>() == 64);
const _: () = assert!(size_of::<GuestEpollEvent>() == 12);
const _: () = assert!(size_of::<GuestCapabilityHeader>() == 8);
const _: () = assert!(size_of::<GuestCapabilityData>() == 12);
const _: () = assert!(size_of::<GuestStat>() == 144);
const _: () = assert!(size_of::<GuestUtsname>() == 390);
const _: () = assert!(size_of::<LinuxTermios>() == 60);
const _: () = assert!(size_of::<LinuxWinsize>() == 8);
const _: () = assert!(size_of::<HostSemid64Ds>() == 88);
const _: () = assert!(size_of::<GuestSemid64Ds>() == 104);
