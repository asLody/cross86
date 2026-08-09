mod exec;
mod fd;
mod fs;
mod io;
mod memory;
mod net;
mod numbers;
mod path;
#[cfg(test)]
mod tests;
mod time;
mod x64;
mod x86;
mod xattr;

use alloc::borrow::ToOwned;
use alloc::ffi::CString;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
use core::ffi::{c_char, c_void};
use core::mem::{MaybeUninit, size_of};
use core::ptr;
use core::slice;

use runtime::frontend::GuestMode;
use runtime::memory::FrontendMemoryError;

use runtime::context::{Gpr, GuestContext};

use crate::abi;
use crate::abi::{
    GUEST_IFREQ_SIZE, GuestCapabilityData, GuestCapabilityHeader, GuestEpollEvent, GuestIfConf,
    GuestIovec32, GuestIovec64, GuestItimerspec, GuestItimerval, GuestMMsgHdr32, GuestMMsgHdr64,
    GuestMsgHdr32, GuestMsgHdr64, GuestOpenHow, GuestPollFd, GuestRlimit32, GuestRlimit64,
    GuestSaMask, GuestSchedParam, GuestShmInfo, GuestShmidDs, GuestShminfo64, GuestSigAction,
    GuestSigInfo, GuestStat, GuestStatfs, GuestTimespec, GuestTimespec32, GuestTimeval,
    GuestTimezone, GuestUtsname, GuestX64Stack, HostIovec, HostItimerspec, HostKernelSigAction,
    HostKernelSigSet, HostOpenHow, HostPollFd, HostRlimit, HostRusage, HostSchedParam, HostShmInfo,
    HostShmidDs, HostShminfo64, HostStatx, HostSysinfo, HostTimespec, HostTms, LinuxTermio,
    LinuxTermios, LinuxWinsize,
};
use crate::host_abi as libc;
use crate::seccomp::{self, SeccompData, SeccompDecision, SockFilter};
use crate::signal;
use crate::tls32::UserDesc;
use crate::{
    GuestClone3Args, LinuxCloneRequest, LinuxCloneTlsMode, LinuxProcess, LinuxThread, MappingPerms,
    MemoryOpError, MremapFlags, hostcalls, procfs,
    robust::GuestRobustListAbi,
    snap,
    thread::{LDT_ENTRY_COUNT, LDT_ENTRY_SIZE},
};
pub(crate) use numbers::{X64Sysno, X86Sysno};
pub(crate) use x64::X64SyscallArgs as CapturedX64SyscallArgs;
pub(crate) use x86::X86SyscallArgs as CapturedX86SyscallArgs;

const ARCH_SET_GS: u64 = 0x1001;
const ARCH_SET_FS: u64 = 0x1002;
const ARCH_GET_FS: u64 = 0x1003;
const ARCH_GET_GS: u64 = 0x1004;
const MODIFY_LDT_READ: u64 = 0;
const MODIFY_LDT_WRITE_LEGACY: u64 = 1;
const MODIFY_LDT_READ_DEFAULT: u64 = 2;
const MODIFY_LDT_WRITE: u64 = 0x11;
const PR_SET_PDEATHSIG: i32 = 1;
const PR_GET_PDEATHSIG: i32 = 2;
const PR_SET_NAME: i32 = 15;
const PR_GET_NAME: i32 = 16;
const PR_GET_MEM_MODEL: i32 = libc::PR_GET_MEM_MODEL;
const PR_SET_MEM_MODEL: i32 = libc::PR_SET_MEM_MODEL;
const PR_SET_VMA: i32 = 0x5356_4d41;
const PER_LINUX32: u32 = 0x0008;
const RLIMIT_DATA_RESOURCE: u32 = 2;
const RLIMIT_AS_RESOURCE: u32 = 9;
const RLIM_INFINITY: u64 = !0;
const AT_EMPTY_PATH: i32 = 0x1000;

const PROT_READ: u64 = 0x1;
const PROT_WRITE: u64 = 0x2;
const PROT_EXEC: u64 = 0x4;

const MAP_SHARED: u64 = 0x01;
const MAP_PRIVATE: u64 = 0x02;
const MAP_FIXED: u64 = 0x10;
const MAP_ANONYMOUS: u64 = 0x20;
const MAP_32BIT: u64 = 0x40;
const MAP_FIXED_NOREPLACE: u64 = abi::MAP_FIXED_NOREPLACE as u64;
const TASK_SIZE_X64: u64 = 1_u64 << 47;
const TASK_SIZE_X86: u64 = 1_u64 << 32;
const EPOLL_STACK_EVENTS: usize = 16;

const X64_O_DIRECT: i32 = 0o040000;
const X64_O_CREAT: i32 = 0o000100;
const X64_O_TRUNC: i32 = 0o001000;
const X64_O_WRONLY: i32 = 0o000001;
const X64_O_LARGEFILE: i32 = 0o100000;
const X64_O_DIRECTORY: i32 = 0o200000;
const X64_O_NOFOLLOW: i32 = 0o400000;
#[cfg(test)]
const X64_O_NONBLOCK: i32 = 0o004000;
const X64_GRND_NONBLOCK: u64 = 0x0001;
const X64_GRND_RANDOM: u64 = 0x0002;
const X64_GRND_INSECURE: u64 = 0x0004;
const X64_GETRANDOM_SUPPORTED_FLAGS: u64 = X64_GRND_NONBLOCK | X64_GRND_RANDOM | X64_GRND_INSECURE;
const X64_RWF_SUPPORTED_MASK: i32 = 0x1f;
const HOST_O_PATH: i32 = 0o10000000;
const HOST_S_IFMT: u32 = 0o170000;
const HOST_S_IFDIR: u32 = 0o040000;
const HOST_S_IFLNK: u32 = 0o120000;

const AARCH64_O_DIRECTORY: i32 = 0o040000;
const AARCH64_O_NOFOLLOW: i32 = 0o100000;
const AARCH64_O_DIRECT: i32 = 0o200000;
const AARCH64_O_LARGEFILE: i32 = 0o400000;

const X64_F_DUPFD: i32 = 0;
const X64_F_GETFD: i32 = 1;
const X64_F_SETFD: i32 = 2;
const X64_F_GETFL: i32 = 3;
const X64_F_SETFL: i32 = 4;
const X64_F_GETLK: i32 = 5;
const X64_F_SETLK: i32 = 6;
const X64_F_SETLKW: i32 = 7;
const X64_F_GETLK64: i32 = 12;
const X64_F_SETLK64: i32 = 13;
const X64_F_SETLKW64: i32 = 14;
const X64_F_OFD_GETLK: i32 = 36;
const X64_F_OFD_SETLK: i32 = 37;
const X64_F_OFD_SETLKW: i32 = 38;
const X64_F_ADD_SEALS: i32 = 1033;
const X64_F_GET_SEALS: i32 = 1034;
const X64_F_DUPFD_CLOEXEC: i32 = 1030;
const X64_FD_CLOEXEC: i32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct GuestFlock64 {
    l_type: i16,
    l_whence: i16,
    l_start: i64,
    l_len: i64,
    l_pid: i32,
    _pad: i32,
}

const _: () = assert!(size_of::<GuestFlock64>() == 32);

const SIG_BLOCK: u64 = 0;
const SIG_UNBLOCK: u64 = 1;
const SIG_SETMASK: u64 = 2;
const GUEST_SIG_DFL: u64 = 0;
const GUEST_SIG_IGN: u64 = 1;
const FUTEX_CMD_MASK: u32 = 0x7f;
const FUTEX_WAIT: u32 = 0;
const FUTEX_REQUEUE: u32 = 3;
const FUTEX_CMP_REQUEUE: u32 = 4;
const FUTEX_WAKE_OP: u32 = 5;
const FUTEX_LOCK_PI: u32 = 6;
const FUTEX_WAIT_BITSET: u32 = 9;
const FUTEX_WAIT_REQUEUE_PI: u32 = 11;
const FUTEX_CMP_REQUEUE_PI: u32 = 12;
const FUTEX_LOCK_PI2: u32 = 13;

const GUEST_SIGSET_SIZE_X64: usize = 8;
const GUEST_SIGSET_SIZE_X86: usize = 8;
const GUEST_IOV_MAX: usize = 1024;

fn host_signal_mask(mask: u64) -> u64 {
    let reserved = (1_u64 << (crate::abi::SIGBUS - 1)) | (1_u64 << (crate::abi::SIGSEGV - 1));
    mask & !reserved
}

fn guest_signal_mask(mask: u64) -> u64 {
    let unmaskable = (1_u64 << (crate::abi::SIGKILL - 1)) | (1_u64 << (crate::abi::SIGSTOP - 1));
    mask & !unmaskable
}
const GUEST_PATH_MAX: usize = 4096;

const IOC_NRBITS: u32 = 8;
const IOC_TYPEBITS: u32 = 8;
const IOC_SIZEBITS: u32 = 14;
const IOC_NRSHIFT: u32 = 0;
const IOC_TYPESHIFT: u32 = IOC_NRSHIFT + IOC_NRBITS;
const IOC_SIZESHIFT: u32 = IOC_TYPESHIFT + IOC_TYPEBITS;
const IOC_DIRSHIFT: u32 = IOC_SIZESHIFT + IOC_SIZEBITS;
const IOC_SIZEMASK: u64 = (1_u64 << IOC_SIZEBITS) - 1;
const IOC_DIRMASK: u64 = 0x3;
const IOC_WRITE: u32 = 0x1;
const IOC_READ: u32 = 0x2;

const X64_IOCTL_TCGETS: u64 = 0x5401;
const X64_IOCTL_TCSETS: u64 = 0x5402;
const X64_IOCTL_TCSETSW: u64 = 0x5403;
const X64_IOCTL_TCSETSF: u64 = 0x5404;
const X64_IOCTL_TCGETA: u64 = 0x5405;
const X64_IOCTL_TCSETA: u64 = 0x5406;
const X64_IOCTL_TCSETAW: u64 = 0x5407;
const X64_IOCTL_TCSETAF: u64 = 0x5408;
const X64_IOCTL_TIOCGPGRP: u64 = 0x540F;
const X64_IOCTL_TIOCSPGRP: u64 = 0x5410;
const X64_IOCTL_TIOCOUTQ: u64 = 0x5411;
const X64_IOCTL_TIOCSTI: u64 = 0x5412;
const X64_IOCTL_TIOCGWINSZ: u64 = 0x5413;
const X64_IOCTL_TIOCSWINSZ: u64 = 0x5414;
const X64_IOCTL_TIOCMGET: u64 = 0x5415;
const X64_IOCTL_TIOCMBIS: u64 = 0x5416;
const X64_IOCTL_TIOCMBIC: u64 = 0x5417;
const X64_IOCTL_TIOCMSET: u64 = 0x5418;
const X64_IOCTL_TIOCGSOFTCAR: u64 = 0x5419;
const X64_IOCTL_FIONREAD: u64 = 0x541B;
const X64_IOCTL_FIONBIO: u64 = 0x5421;
const X64_IOCTL_TIOCPKT: u64 = 0x5420;
const X64_IOCTL_TIOCSETD: u64 = 0x5423;
const X64_IOCTL_TIOCGETD: u64 = 0x5424;
const X64_IOCTL_TIOCGSID: u64 = 0x5429;
const X64_IOCTL_FIOASYNC: u64 = 0x5452;
const X64_IOCTL_FIOQSIZE: u64 = 0x5460;
const X64_IOCTL_FIOSETOWN: u64 = 0x8901;
const X64_IOCTL_SIOCSPGRP: u64 = 0x8902;
const X64_IOCTL_FIOGETOWN: u64 = 0x8903;
const X64_IOCTL_SIOCGPGRP: u64 = 0x8904;
const X64_IOCTL_SIOCATMARK: u64 = 0x8905;
const X64_IOCTL_SIOCGSTAMP_OLD: u64 = 0x8906;
const X64_IOCTL_SIOCGSTAMPNS_OLD: u64 = 0x8907;
const X64_IOCTL_SIOCGIFNAME: u64 = 0x8910;
const X64_IOCTL_SIOCSIFLINK: u64 = 0x8911;
const X64_IOCTL_SIOCGIFCONF: u64 = 0x8912;
const X64_IOCTL_SIOCGIFFLAGS: u64 = 0x8913;
const X64_IOCTL_SIOCSIFFLAGS: u64 = 0x8914;
const X64_IOCTL_SIOCGIFADDR: u64 = 0x8915;
const X64_IOCTL_SIOCSIFADDR: u64 = 0x8916;
const X64_IOCTL_SIOCGIFDSTADDR: u64 = 0x8917;
const X64_IOCTL_SIOCSIFDSTADDR: u64 = 0x8918;
const X64_IOCTL_SIOCGIFBRDADDR: u64 = 0x8919;
const X64_IOCTL_SIOCSIFBRDADDR: u64 = 0x891A;
const X64_IOCTL_SIOCGIFNETMASK: u64 = 0x891B;
const X64_IOCTL_SIOCSIFNETMASK: u64 = 0x891C;
const X64_IOCTL_SIOCGIFMETRIC: u64 = 0x891D;
const X64_IOCTL_SIOCSIFMETRIC: u64 = 0x891E;
const X64_IOCTL_SIOCGIFMEM: u64 = 0x891F;
const X64_IOCTL_SIOCSIFMEM: u64 = 0x8920;
const X64_IOCTL_SIOCGIFMTU: u64 = 0x8921;
const X64_IOCTL_SIOCSIFMTU: u64 = 0x8922;
const X64_IOCTL_SIOCSIFNAME: u64 = 0x8923;
const X64_IOCTL_SIOCSIFHWADDR: u64 = 0x8924;
const X64_IOCTL_SIOCGIFENCAP: u64 = 0x8925;
const X64_IOCTL_SIOCSIFENCAP: u64 = 0x8926;
const X64_IOCTL_SIOCGIFHWADDR: u64 = 0x8927;
const X64_IOCTL_SIOCGIFSLAVE: u64 = 0x8929;
const X64_IOCTL_SIOCSIFSLAVE: u64 = 0x8930;
const X64_IOCTL_SIOCADDMULTI: u64 = 0x8931;
const X64_IOCTL_SIOCDELMULTI: u64 = 0x8932;
const X64_IOCTL_SIOCGIFINDEX: u64 = 0x8933;
const X64_IOCTL_SIOCSIFPFLAGS: u64 = 0x8934;
const X64_IOCTL_SIOCGIFPFLAGS: u64 = 0x8935;
const X64_IOCTL_SIOCDIFADDR: u64 = 0x8936;
const X64_IOCTL_SIOCSIFHWBROADCAST: u64 = 0x8937;
const X64_IOCTL_SIOCGIFTXQLEN: u64 = 0x8942;
const X64_IOCTL_SIOCSIFTXQLEN: u64 = 0x8943;
const X64_IOCTL_SIOCOUTQNSD: u64 = 0x894B;
const X64_IOCTL_SIOCGSKNS: u64 = 0x894C;
const X64_IOCTL_SIOCGIFMAP: u64 = 0x8970;
const X64_IOCTL_SIOCSIFMAP: u64 = 0x8971;

const ERRNO_EBADF: i32 = crate::abi::EBADF;
const ERRNO_EFAULT: i32 = 14;
const ERRNO_EINVAL: i32 = 22;
const ERRNO_ENAMETOOLONG: i32 = crate::abi::ENAMETOOLONG;
const ERRNO_ENOEXEC: i32 = 8;
const ERRNO_ENOMEM: i32 = 12;
const ERRNO_ENOSYS: i32 = 38;
const ERRNO_EOPNOTSUPP: i32 = 95;
const ERRNO_EPERM: i32 = crate::abi::EPERM;
const ERRNO_ESRCH: i32 = 3;
const GUEST_CAPABILITY_DATA_MAX: usize = 2;

#[derive(Clone, Copy)]
enum GuestPointerWidth {
    U32,
    U64,
}

impl GuestPointerWidth {
    const fn stride(self) -> u64 {
        match self {
            Self::U32 => 4,
            Self::U64 => 8,
        }
    }

    fn read(self, process: &LinuxProcess, guest_addr: u64) -> Result<u64, i32> {
        match self {
            Self::U32 => read_guest_pod::<u32>(process, guest_addr).map(u64::from),
            Self::U64 => read_guest_pod::<u64>(process, guest_addr),
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum LinuxSyscallOutcome {
    Continue,
    RestoreContext,
    ResumeHost {
        continuation: u64,
        resume_host: bool,
    },
    ProcessExit(i32),
    ThreadExit(i32),
    CloneRequested(LinuxCloneRequest),
    Unhandled(u64),
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct GuestSockFprog {
    len: u16,
    _pad: [u8; 6],
    filter: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct GuestSeccompNotifSizes {
    seccomp_notif: u16,
    seccomp_notif_resp: u16,
    seccomp_data: u16,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum CacheInvalidation {
    Clean,
    All,
    Range { start: u64, end: u64 },
}

#[derive(Clone, Debug)]
pub struct LinuxSyscallDispatcher {
    process: LinuxProcess,
    cache_invalidation: Cell<CacheInvalidation>,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct IoctlDescriptor {
    host_request: u64,
    size: usize,
    copy_in: bool,
    copy_out: bool,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum FutexTimeoutAbi {
    Native,
    I386,
}

#[repr(C)]
struct GuestLinuxDirent64 {
    d_ino: u64,
    d_off: u64,
    d_reclen: u16,
    d_name: [u8; 0],
}

#[repr(C)]
struct GuestLinuxDirent32 {
    d_ino: u32,
    d_off: u32,
    d_reclen: u16,
    d_name: [u8; 0],
}

#[repr(C, packed)]
struct HostLinuxDirent64 {
    d_ino: u64,
    d_off: u64,
    d_reclen: u16,
    d_type: u8,
    d_name: [u8; 0],
}

const GUEST_LINUX_DIRENT64_NAME_OFFSET: usize = core::mem::offset_of!(GuestLinuxDirent64, d_name);
const GUEST_LINUX_DIRENT32_RECLEN_OFFSET: usize =
    core::mem::offset_of!(GuestLinuxDirent32, d_reclen);
const GUEST_LINUX_DIRENT32_NAME_OFFSET: usize = core::mem::offset_of!(GuestLinuxDirent32, d_name);
const HOST_LINUX_DIRENT64_INO_OFFSET: usize = core::mem::offset_of!(HostLinuxDirent64, d_ino);
const HOST_LINUX_DIRENT64_OFF_OFFSET: usize = core::mem::offset_of!(HostLinuxDirent64, d_off);
const HOST_LINUX_DIRENT64_RECLEN_OFFSET: usize = core::mem::offset_of!(HostLinuxDirent64, d_reclen);
const HOST_LINUX_DIRENT64_TYPE_OFFSET: usize = core::mem::offset_of!(HostLinuxDirent64, d_type);
const HOST_LINUX_DIRENT64_NAME_OFFSET: usize = core::mem::offset_of!(HostLinuxDirent64, d_name);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct BrkResult {
    current: u64,
}

enum GuestOutputBuffer {
    Empty,
    Direct { ptr: *mut u8 },
    Copied { guest_addr: u64, buffer: Vec<u8> },
}

enum GuestPselectFdSet {
    Empty,
    Direct { ptr: *mut u8 },
    Copied { guest_addr: u64, buffer: Vec<u8> },
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
struct GuestPselectSigmaskArg {
    sigmask_addr: u64,
    sigset_size: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
struct GuestPselectSigmaskArg32 {
    sigmask_addr: u32,
    sigset_size: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct HostPselectSigmaskArg {
    sigmask: *const c_void,
    sigset_size: usize,
}

fn guest_range_has_perms(
    process: &LinuxProcess,
    guest_addr: u64,
    guest_len: u64,
    required: MappingPerms,
) -> bool {
    process.range_has_perms(guest_addr, guest_len, required)
}

fn host_output_address_for_guest_range(
    process: &LinuxProcess,
    guest_addr: u64,
    guest_len: u64,
) -> Result<Option<u64>, i32> {
    if guest_len == 0 {
        return Ok(None);
    }
    match process.writable_host_address_for_guest_range(guest_addr, guest_len) {
        Some(host_addr) => Ok(Some(host_addr)),
        // Distinguish unwritable (EFAULT) from host-unmapped (Ok(None)); only
        // the failure paths pay the second lock.
        None => {
            if process.range_has_perms(guest_addr, guest_len, MappingPerms::WRITE) {
                Ok(None)
            } else {
                Err(ERRNO_EFAULT)
            }
        }
    }
}

impl GuestOutputBuffer {
    fn new(process: &LinuxProcess, guest_addr: u64, guest_len: u64) -> Result<Self, i32> {
        let len = guest_len_usize(guest_len)?;
        if len == 0 || guest_addr == 0 {
            return Ok(Self::Empty);
        }

        if let Some(host_addr) =
            host_output_address_for_guest_range(process, guest_addr, guest_len)?
        {
            return Ok(Self::Direct {
                ptr: host_addr as *mut u8,
            });
        }

        if !guest_range_has_perms(process, guest_addr, guest_len, MappingPerms::WRITE) {
            return Err(ERRNO_EFAULT);
        }
        Ok(Self::Copied {
            guest_addr,
            buffer: vec![0_u8; len],
        })
    }

    fn as_mut_ptr(&mut self) -> *mut c_void {
        match self {
            Self::Empty => ptr::null_mut(),
            Self::Direct { ptr, .. } => ptr.cast(),
            Self::Copied { buffer, .. } => buffer.as_mut_ptr().cast(),
        }
    }

    fn commit(&self, process: &LinuxProcess, written_len: usize) -> Result<(), i32> {
        match self {
            Self::Empty | Self::Direct { .. } => Ok(()),
            Self::Copied { guest_addr, buffer } => process
                .write_memory(*guest_addr, &buffer[..buffer.len().min(written_len)])
                .map_err(map_memory_error_for_guest),
        }
    }
}

impl GuestPselectFdSet {
    fn new(process: &LinuxProcess, guest_addr: u64, guest_len: u64) -> Result<Self, i32> {
        let len = guest_len_usize(guest_len)?;
        if len == 0 || guest_addr == 0 {
            return Ok(Self::Empty);
        }

        if guest_range_has_perms(
            process,
            guest_addr,
            guest_len,
            MappingPerms::READ | MappingPerms::WRITE,
        ) && let Some(host_addr) = process.host_address_for_guest_range(guest_addr, guest_len)
        {
            return Ok(Self::Direct {
                ptr: host_addr as *mut u8,
            });
        }

        let mut buffer = vec![0_u8; len];
        process
            .read_memory(guest_addr, &mut buffer)
            .map_err(map_frontend_memory_error)?;
        Ok(Self::Copied { guest_addr, buffer })
    }

    fn as_mut_ptr(&mut self) -> *mut c_void {
        match self {
            Self::Empty => ptr::null_mut(),
            Self::Direct { ptr } => ptr.cast(),
            Self::Copied { buffer, .. } => buffer.as_mut_ptr().cast(),
        }
    }

    fn commit(&self, process: &LinuxProcess) -> Result<(), i32> {
        match self {
            Self::Empty | Self::Direct { .. } => Ok(()),
            Self::Copied { guest_addr, buffer } => process
                .write_memory(*guest_addr, buffer)
                .map_err(map_memory_error_for_guest),
        }
    }
}

trait GuestIovec {
    fn base(&self) -> u64;
    fn len(&self) -> u64;
}

impl GuestIovec for GuestIovec32 {
    fn base(&self) -> u64 {
        u64::from(self.iov_base)
    }

    fn len(&self) -> u64 {
        u64::from(self.iov_len)
    }
}

impl GuestIovec for GuestIovec64 {
    fn base(&self) -> u64 {
        self.iov_base
    }

    fn len(&self) -> u64 {
        self.iov_len
    }
}

struct GuestInputIovecs<Iov> {
    host_iovecs: Vec<HostIovec>,
    _copied_buffers: Vec<Vec<u8>>,
    _marker: core::marker::PhantomData<Iov>,
}

impl<Iov: GuestIovec + Copy> GuestInputIovecs<Iov> {
    fn new(process: &LinuxProcess, guest_iov_addr: u64, guest_iov_count: u64) -> Result<Self, i32> {
        let guest_iovecs = read_guest_iovecs_as::<Iov>(process, guest_iov_addr, guest_iov_count)?;
        let mut copied_buffers = Vec::new();
        let mut host_iovecs = Vec::with_capacity(guest_iovecs.len());

        for guest_iov in guest_iovecs {
            let len = guest_len_usize(guest_iov.len())?;
            if len == 0 {
                ensure_guest_iov_base(process, guest_iov.base())?;
                host_iovecs.push(HostIovec::default());
                continue;
            }

            if let Some(host_addr) =
                process.host_address_for_guest_range(guest_iov.base(), guest_iov.len())
            {
                host_iovecs.push(HostIovec {
                    iov_base: host_addr as usize as *mut c_void,
                    iov_len: len,
                });
                continue;
            }

            let mut buffer = vec![0_u8; len];
            process
                .read_memory(guest_iov.base(), &mut buffer)
                .map_err(map_frontend_memory_error)?;
            host_iovecs.push(HostIovec {
                iov_base: buffer.as_mut_ptr().cast(),
                iov_len: len,
            });
            copied_buffers.push(buffer);
        }

        Ok(Self {
            host_iovecs,
            _copied_buffers: copied_buffers,
            _marker: core::marker::PhantomData,
        })
    }

    fn as_mut_ptr(&mut self) -> *mut libc::iovec {
        self.host_iovecs.as_mut_ptr().cast()
    }

    fn len(&self) -> usize {
        self.host_iovecs.len()
    }
}

struct GuestOutputIovecs<Iov> {
    guest_iovecs: Vec<Iov>,
    copied_buffers: Vec<Vec<u8>>,
    copied_indices: Vec<Option<usize>>,
    host_iovecs: Vec<HostIovec>,
}

impl<Iov: GuestIovec + Copy> GuestOutputIovecs<Iov> {
    fn new(process: &LinuxProcess, guest_iov_addr: u64, guest_iov_count: u64) -> Result<Self, i32> {
        let guest_iovecs = read_guest_iovecs_as::<Iov>(process, guest_iov_addr, guest_iov_count)?;
        let mut copied_buffers = Vec::new();
        let mut copied_indices = Vec::with_capacity(guest_iovecs.len());
        let mut host_iovecs = Vec::with_capacity(guest_iovecs.len());

        for guest_iov in &guest_iovecs {
            let len = guest_len_usize(guest_iov.len())?;
            if len == 0 {
                ensure_guest_iov_base(process, guest_iov.base())?;
                host_iovecs.push(HostIovec::default());
                copied_indices.push(None);
                continue;
            }

            if let Some(host_addr) =
                host_output_address_for_guest_range(process, guest_iov.base(), guest_iov.len())?
            {
                host_iovecs.push(HostIovec {
                    iov_base: host_addr as usize as *mut c_void,
                    iov_len: len,
                });
                copied_indices.push(None);
                continue;
            }

            if !guest_range_has_perms(
                process,
                guest_iov.base(),
                guest_iov.len(),
                MappingPerms::WRITE,
            ) {
                return Err(ERRNO_EFAULT);
            }
            copied_buffers.push(vec![0_u8; len]);
            let copied_index = copied_buffers.len() - 1;
            host_iovecs.push(HostIovec {
                iov_base: copied_buffers[copied_index].as_mut_ptr().cast(),
                iov_len: len,
            });
            copied_indices.push(Some(copied_index));
        }

        Ok(Self {
            guest_iovecs,
            copied_buffers,
            copied_indices,
            host_iovecs,
        })
    }

    fn as_mut_ptr(&mut self) -> *mut libc::iovec {
        self.host_iovecs.as_mut_ptr().cast()
    }

    fn len(&self) -> usize {
        self.host_iovecs.len()
    }

    fn commit(&self, process: &LinuxProcess, produced: usize) -> Result<(), i32> {
        if produced == 0 {
            return Ok(());
        }

        let mut remaining = produced;
        for (guest_iov, copied_index) in self.guest_iovecs.iter().zip(self.copied_indices.iter()) {
            if remaining == 0 {
                break;
            }

            let copy_len = guest_len_usize(guest_iov.len())?.min(remaining);
            if let Some(copied_index) = copied_index {
                process
                    .write_memory(
                        guest_iov.base(),
                        &self.copied_buffers[*copied_index][..copy_len],
                    )
                    .map_err(map_memory_error_for_guest)?;
            }
            remaining -= copy_len;
        }

        Ok(())
    }
}

impl IoctlDescriptor {
    const fn new(host_request: u64, size: usize, copy_in: bool, copy_out: bool) -> Self {
        Self {
            host_request,
            size,
            copy_in,
            copy_out,
        }
    }

    const fn read_only(host_request: u64, size: usize) -> Self {
        Self::new(host_request, size, false, true)
    }

    const fn write_only(host_request: u64, size: usize) -> Self {
        Self::new(host_request, size, true, false)
    }

    const fn read_write(host_request: u64, size: usize) -> Self {
        Self::new(host_request, size, true, true)
    }

    const fn from_encoded_request(request: u64) -> Self {
        let dir = ((request >> IOC_DIRSHIFT) & IOC_DIRMASK) as u32;
        let size = ((request >> IOC_SIZESHIFT) & IOC_SIZEMASK) as usize;
        Self {
            host_request: request,
            size,
            copy_in: (dir & IOC_WRITE) != 0,
            copy_out: (dir & IOC_READ) != 0,
        }
    }
}

impl LinuxSyscallDispatcher {
    #[must_use]
    pub fn new(process: LinuxProcess) -> Self {
        Self {
            process,
            cache_invalidation: Cell::new(CacheInvalidation::Clean),
        }
    }

    #[must_use]
    pub fn process(&self) -> &LinuxProcess {
        &self.process
    }

    pub fn dispatch(
        &self,
        guest_mode: GuestMode,
        thread: &mut LinuxThread,
        guest: &mut GuestContext,
    ) -> LinuxSyscallOutcome {
        self.cache_invalidation.set(CacheInvalidation::Clean);
        match guest_mode {
            GuestMode::X86_64 => self.dispatch_x86_64(thread, guest),
            GuestMode::X86 => self.dispatch_x86(thread, guest),
        }
    }

    #[must_use]
    pub fn take_cache_dirty(&self) -> bool {
        !matches!(self.take_cache_invalidation(), CacheInvalidation::Clean)
    }

    #[must_use]
    pub(crate) fn take_cache_invalidation(&self) -> CacheInvalidation {
        self.cache_invalidation.replace(CacheInvalidation::Clean)
    }

    fn note_cache_range(&self, start: u64, end: u64) {
        if start >= end {
            return;
        }

        match self.cache_invalidation.get() {
            CacheInvalidation::Clean => {
                self.cache_invalidation
                    .set(CacheInvalidation::Range { start, end });
            }
            CacheInvalidation::All => {}
            CacheInvalidation::Range {
                start: current_start,
                end: current_end,
            } => {
                self.cache_invalidation.set(CacheInvalidation::Range {
                    start: current_start.min(start),
                    end: current_end.max(end),
                });
            }
        }
    }

    fn note_cache_all(&self) {
        self.cache_invalidation.set(CacheInvalidation::All);
    }

    fn note_cache_range_if_executable(&self, start: u64, end: u64) {
        if start >= end || !self.range_intersects_executable_mapping(start, end) {
            return;
        }
        self.note_cache_range(start, end);
    }

    fn note_code_mapping_change(&self, start: u64, len: u64) {
        if len == 0 {
            return;
        }
        if self.shared_executable_mirror_intersects(start, len) {
            self.note_cache_all();
            return;
        }
        self.note_cache_range_if_executable(start, start.saturating_add(len));
    }

    fn range_intersects_executable_mapping(&self, start: u64, end: u64) -> bool {
        self.process
            .range_overlap_with_perms(start, end, MappingPerms::EXEC)
            .is_some()
    }

    fn shared_executable_mirror_intersects(&self, start: u64, len: u64) -> bool {
        self.process.shared_executable_mirror_intersects(start, len)
    }

    fn handle_poll(&self, guest_fds_addr: u64, guest_nfds: u64, timeout: i32) -> Result<i32, i32> {
        let nfds = guest_iov_count_usize(guest_nfds)?;
        if nfds == 0 {
            return hostcalls::poll(ptr::null_mut(), 0, timeout);
        }

        self.with_guest_inout_buffer(
            guest_fds_addr,
            (nfds * size_of::<GuestPollFd>()) as u64,
            |buffer| {
                let fds = unsafe {
                    slice::from_raw_parts_mut(buffer.as_mut_ptr().cast::<HostPollFd>(), nfds)
                };
                hostcalls::poll(fds.as_mut_ptr(), fds.len(), timeout)
            },
        )
    }

    fn handle_ppoll(
        &self,
        guest_fds_addr: u64,
        guest_nfds: u64,
        timeout_addr: u64,
        sigmask_addr: u64,
        sigset_size: u64,
    ) -> Result<i32, i32> {
        let nfds = guest_iov_count_usize(guest_nfds)?;
        let timeout = if timeout_addr == 0 {
            None
        } else {
            Some(read_guest_pod::<GuestTimespec>(&self.process, timeout_addr)?.to_host())
        };
        let sigmask = if sigmask_addr == 0 {
            None
        } else {
            Some(read_guest_pod::<u64>(&self.process, sigmask_addr)?)
        };

        let issue = |fds: *mut HostPollFd| {
            hostcalls::ppoll(
                fds,
                nfds,
                timeout
                    .as_ref()
                    .map_or(ptr::null(), |value| value as *const HostTimespec),
                sigmask
                    .as_ref()
                    .map_or(ptr::null(), |value| value as *const u64),
                guest_len_usize(sigset_size)?,
            )
        };

        if nfds == 0 {
            return issue(ptr::null_mut());
        }

        self.with_guest_inout_buffer(
            guest_fds_addr,
            (nfds * size_of::<GuestPollFd>()) as u64,
            |buffer| {
                let fds = unsafe {
                    slice::from_raw_parts_mut(buffer.as_mut_ptr().cast::<HostPollFd>(), nfds)
                };
                issue(fds.as_mut_ptr())
            },
        )
    }

    fn handle_ppoll32(
        &self,
        guest_fds_addr: u64,
        guest_nfds: u64,
        timeout_addr: u64,
        sigmask_addr: u64,
        sigset_size: u64,
    ) -> Result<i32, i32> {
        let nfds = guest_iov_count_usize(guest_nfds)?;
        let timeout = if timeout_addr == 0 {
            None
        } else {
            Some(read_guest_pod::<GuestTimespec32>(&self.process, timeout_addr)?.to_host())
        };
        let sigmask = if sigmask_addr == 0 {
            None
        } else {
            Some(read_guest_pod::<u64>(&self.process, sigmask_addr)?)
        };

        let issue = |fds: *mut HostPollFd| {
            hostcalls::ppoll(
                fds,
                nfds,
                timeout
                    .as_ref()
                    .map_or(ptr::null(), |value| value as *const HostTimespec),
                sigmask
                    .as_ref()
                    .map_or(ptr::null(), |value| value as *const u64),
                guest_len_usize(sigset_size)?,
            )
        };

        if nfds == 0 {
            return issue(ptr::null_mut());
        }

        self.with_guest_inout_buffer(
            guest_fds_addr,
            (nfds * size_of::<GuestPollFd>()) as u64,
            |buffer| {
                let fds = unsafe {
                    slice::from_raw_parts_mut(buffer.as_mut_ptr().cast::<HostPollFd>(), nfds)
                };
                issue(fds.as_mut_ptr())
            },
        )
    }

    fn handle_pselect6(
        &self,
        nfds: i32,
        readfds_addr: u64,
        writefds_addr: u64,
        exceptfds_addr: u64,
        timeout_addr: u64,
        sigmask_arg_addr: u64,
    ) -> Result<i32, i32> {
        let fdset_len = guest_fdset_bytes_len(nfds)?;
        let fdset_len = fdset_len as u64;
        let mut readfds = GuestPselectFdSet::new(&self.process, readfds_addr, fdset_len)?;
        let mut writefds = GuestPselectFdSet::new(&self.process, writefds_addr, fdset_len)?;
        let mut exceptfds = GuestPselectFdSet::new(&self.process, exceptfds_addr, fdset_len)?;
        let mut timeout = if timeout_addr == 0 {
            None
        } else {
            Some(read_guest_pod::<GuestTimespec>(&self.process, timeout_addr)?.to_host())
        };
        let sigmask = if sigmask_arg_addr == 0 {
            None
        } else {
            let arg = read_guest_pod::<GuestPselectSigmaskArg>(&self.process, sigmask_arg_addr)?;
            if guest_len_usize(arg.sigset_size)? != GUEST_SIGSET_SIZE_X64 {
                return Err(ERRNO_EINVAL);
            }
            if arg.sigmask_addr == 0 {
                None
            } else {
                Some(read_guest_pod::<u64>(&self.process, arg.sigmask_addr)?)
            }
        };
        let sigmask_arg = sigmask.as_ref().map(|mask| HostPselectSigmaskArg {
            sigmask: (mask as *const u64).cast(),
            sigset_size: GUEST_SIGSET_SIZE_X64,
        });

        let result = hostcalls::pselect6(
            nfds,
            readfds.as_mut_ptr(),
            writefds.as_mut_ptr(),
            exceptfds.as_mut_ptr(),
            timeout
                .as_mut()
                .map_or(ptr::null_mut(), |value| value as *mut HostTimespec),
            sigmask_arg.as_ref().map_or(ptr::null(), |value| {
                (value as *const HostPselectSigmaskArg).cast()
            }),
        );

        readfds.commit(&self.process)?;
        writefds.commit(&self.process)?;
        exceptfds.commit(&self.process)?;
        if let Some(timeout) = timeout {
            write_guest_pod(
                &self.process,
                timeout_addr,
                &GuestTimespec::from_host(timeout),
            )?;
        }

        result
    }

    fn handle_pselect6_32(
        &self,
        nfds: i32,
        readfds_addr: u64,
        writefds_addr: u64,
        exceptfds_addr: u64,
        timeout_addr: u64,
        sigmask_arg_addr: u64,
    ) -> Result<i32, i32> {
        let guest_fdset_len = guest_fdset_bytes_len32(nfds)?;
        let host_fdset_len = host_fdset_bytes_len(nfds)?;
        let mut readfds = self.read_pselect_fdset(readfds_addr, guest_fdset_len, host_fdset_len)?;
        let mut writefds =
            self.read_pselect_fdset(writefds_addr, guest_fdset_len, host_fdset_len)?;
        let mut exceptfds =
            self.read_pselect_fdset(exceptfds_addr, guest_fdset_len, host_fdset_len)?;
        let mut timeout = if timeout_addr == 0 {
            None
        } else {
            Some(read_guest_pod::<GuestTimespec32>(&self.process, timeout_addr)?.to_host())
        };
        let sigmask = if sigmask_arg_addr == 0 {
            None
        } else {
            let arg = read_guest_pod::<GuestPselectSigmaskArg32>(&self.process, sigmask_arg_addr)?;
            if guest_len_usize(u64::from(arg.sigset_size))? != GUEST_SIGSET_SIZE_X86 {
                return Err(ERRNO_EINVAL);
            }
            if arg.sigmask_addr == 0 {
                None
            } else {
                Some(read_guest_pod::<u64>(
                    &self.process,
                    u64::from(arg.sigmask_addr),
                )?)
            }
        };
        let sigmask_arg = sigmask.as_ref().map(|mask| HostPselectSigmaskArg {
            sigmask: (mask as *const u64).cast(),
            sigset_size: GUEST_SIGSET_SIZE_X86,
        });

        let result = hostcalls::pselect6(
            nfds,
            readfds
                .as_mut()
                .map_or(ptr::null_mut(), |value| value.as_mut_ptr().cast()),
            writefds
                .as_mut()
                .map_or(ptr::null_mut(), |value| value.as_mut_ptr().cast()),
            exceptfds
                .as_mut()
                .map_or(ptr::null_mut(), |value| value.as_mut_ptr().cast()),
            timeout
                .as_mut()
                .map_or(ptr::null_mut(), |value| value as *mut HostTimespec),
            sigmask_arg.as_ref().map_or(ptr::null(), |value| {
                (value as *const HostPselectSigmaskArg).cast()
            }),
        );

        if let Some(buffer) = &readfds {
            self.write_pselect_fdset(readfds_addr, buffer, guest_fdset_len)?;
        }
        if let Some(buffer) = &writefds {
            self.write_pselect_fdset(writefds_addr, buffer, guest_fdset_len)?;
        }
        if let Some(buffer) = &exceptfds {
            self.write_pselect_fdset(exceptfds_addr, buffer, guest_fdset_len)?;
        }
        if let Some(timeout) = timeout {
            write_guest_pod(
                &self.process,
                timeout_addr,
                &GuestTimespec32::from_host(timeout),
            )?;
        }

        result
    }

    fn read_pselect_fdset(
        &self,
        guest_addr: u64,
        guest_len: usize,
        host_len: usize,
    ) -> Result<Option<Vec<u8>>, i32> {
        if guest_addr == 0 || guest_len == 0 {
            return Ok(None);
        }
        let guest = self.read_guest_optional_bytes(guest_addr, guest_len as u64)?;
        let mut host = vec![0_u8; host_len];
        host[..guest.len()].copy_from_slice(&guest);
        Ok(Some(host))
    }

    fn write_pselect_fdset(
        &self,
        guest_addr: u64,
        buffer: &[u8],
        guest_len: usize,
    ) -> Result<(), i32> {
        self.process
            .write_memory(guest_addr, &buffer[..guest_len])
            .map_err(map_memory_error_for_guest)
    }

    fn handle_signalfd4(
        &self,
        fd: i32,
        mask_addr: u64,
        sigset_size: u64,
        flags: i32,
    ) -> Result<i32, i32> {
        let sigset_size = guest_len_usize(sigset_size)?;
        if mask_addr == 0 {
            return Err(ERRNO_EFAULT);
        }
        let mask = read_guest_pod::<u64>(&self.process, mask_addr)?;
        hostcalls::signalfd4(fd, &mask, sigset_size, flags)
    }

    fn handle_epoll_ctl(&self, epfd: i32, op: i32, fd: i32, event_addr: u64) -> Result<(), i32> {
        let mut host_event = (event_addr != 0)
            .then(|| {
                read_guest_pod::<GuestEpollEvent>(&self.process, event_addr)
                    .map(GuestEpollEvent::to_host)
            })
            .transpose()?;
        hostcalls::epoll_ctl(
            epfd,
            op,
            fd,
            host_event
                .as_mut()
                .map_or(ptr::null_mut(), |value| value as *mut libc::epoll_event),
        )
    }

    fn handle_epoll_pwait(
        &self,
        epfd: i32,
        events_addr: u64,
        maxevents: i32,
        timeout: i32,
        sigmask_addr: u64,
        sigset_size: u64,
    ) -> Result<i32, i32> {
        if maxevents < 0 {
            return Err(ERRNO_EINVAL);
        }
        let sigmask = if sigmask_addr == 0 {
            None
        } else {
            Some(read_guest_pod::<u64>(&self.process, sigmask_addr)?)
        };
        self.with_host_epoll_events(events_addr, maxevents, |events, maxevents| {
            hostcalls::epoll_pwait(
                epfd,
                events,
                maxevents,
                timeout,
                sigmask
                    .as_ref()
                    .map_or(ptr::null(), |value| value as *const u64),
                guest_len_usize(sigset_size)?,
            )
        })
    }

    fn handle_epoll_pwait2(
        &self,
        epfd: i32,
        events_addr: u64,
        maxevents: i32,
        timeout_addr: u64,
        sigmask_addr: u64,
        sigset_size: u64,
    ) -> Result<i32, i32> {
        if maxevents < 0 {
            return Err(ERRNO_EINVAL);
        }
        let timeout = if timeout_addr == 0 {
            None
        } else {
            Some(read_guest_pod::<GuestTimespec>(&self.process, timeout_addr)?.to_host())
        };
        let sigmask = if sigmask_addr == 0 {
            None
        } else {
            Some(read_guest_pod::<u64>(&self.process, sigmask_addr)?)
        };
        self.with_host_epoll_events(events_addr, maxevents, |events, maxevents| {
            hostcalls::epoll_pwait2(
                epfd,
                events,
                maxevents,
                timeout
                    .as_ref()
                    .map_or(ptr::null(), |value| value as *const HostTimespec),
                sigmask
                    .as_ref()
                    .map_or(ptr::null(), |value| value as *const u64),
                guest_len_usize(sigset_size)?,
            )
        })
    }

    fn with_host_epoll_events(
        &self,
        events_addr: u64,
        maxevents: i32,
        poll: impl FnOnce(*mut libc::epoll_event, i32) -> Result<i32, i32>,
    ) -> Result<i32, i32> {
        if maxevents < 0 {
            return Err(ERRNO_EINVAL);
        }

        let maxevents = maxevents as usize;
        if maxevents <= EPOLL_STACK_EVENTS {
            let mut events = [libc::epoll_event { events: 0, u64: 0 }; EPOLL_STACK_EVENTS];
            let count =
                checked_epoll_count(poll(events.as_mut_ptr(), maxevents as i32)?, maxevents)?;
            self.write_guest_epoll_events(events_addr, &events[..count])?;
            return Ok(count as i32);
        }

        let mut events = vec![libc::epoll_event { events: 0, u64: 0 }; maxevents];
        let count = checked_epoll_count(poll(events.as_mut_ptr(), maxevents as i32)?, maxevents)?;
        self.write_guest_epoll_events(events_addr, &events[..count])?;
        Ok(count as i32)
    }

    fn write_guest_epoll_events(
        &self,
        events_addr: u64,
        events: &[libc::epoll_event],
    ) -> Result<(), i32> {
        for (index, event) in events.iter().enumerate() {
            let guest_event = GuestEpollEvent::from_host(*event);
            write_guest_pod(
                &self.process,
                events_addr + (index * size_of::<GuestEpollEvent>()) as u64,
                &guest_event,
            )?;
        }
        Ok(())
    }

    fn handle_shmget(&self, key: i32, size: u64, shmflg: i32) -> Result<i32, i32> {
        hostcalls::shmget(key, guest_len_usize(size)?, shmflg)
    }

    fn handle_ioctl(&self, fd: i32, guest_request: u64, guest_arg: u64) -> Result<i32, i32> {
        if guest_request == X64_IOCTL_SIOCGIFCONF {
            return self.handle_ioctl_siocgifconf(fd, guest_arg);
        }

        let descriptor = x64_ioctl_descriptor(guest_request);
        if descriptor.size == 0 {
            return hostcalls::ioctl(fd, descriptor.host_request, guest_arg as usize);
        }

        self.with_guest_ioctl_buffer(guest_arg, descriptor, |host_arg| {
            hostcalls::ioctl(fd, descriptor.host_request, host_arg as usize)
        })
    }

    fn handle_ioctl_siocgifconf(&self, fd: i32, guest_arg: u64) -> Result<i32, i32> {
        let mut guest_ifconf = read_guest_pod::<GuestIfConf>(&self.process, guest_arg)?;
        let guest_len = u64::try_from(guest_ifconf.ifc_len).map_err(|_| ERRNO_EINVAL)?;
        let mut ifreqs = GuestOutputBuffer::new(&self.process, guest_ifconf.ifc_buf, guest_len)?;
        let mut host_ifconf = guest_ifconf;
        host_ifconf.ifc_buf = ifreqs.as_mut_ptr() as usize as u64;

        let result = hostcalls::ioctl(
            fd,
            X64_IOCTL_SIOCGIFCONF,
            (&mut host_ifconf as *mut GuestIfConf) as usize,
        )?;

        guest_ifconf.ifc_len = host_ifconf.ifc_len;
        write_guest_pod(&self.process, guest_arg, &guest_ifconf)?;
        let written = usize::try_from(host_ifconf.ifc_len.max(0)).map_err(|_| ERRNO_EINVAL)?;
        ifreqs.commit(&self.process, written)?;
        Ok(result)
    }

    fn handle_shmat(&self, shmid: i32, shmaddr: u64, shmflg: i32) -> Result<u64, i32> {
        self.handle_shmat_below(shmid, shmaddr, shmflg, TASK_SIZE_X64)
    }

    fn handle_shmat_below(
        &self,
        shmid: i32,
        shmaddr: u64,
        shmflg: i32,
        task_size: u64,
    ) -> Result<u64, i32> {
        let mut stat = unsafe { MaybeUninit::<HostShmidDs>::zeroed().assume_init() };
        hostcalls::shmctl(shmid, abi::IPC_STAT, &mut stat as *mut HostShmidDs)?;
        let guest_len =
            memory::checked_mapping_len(self.process.host_page_size(), stat.shm_segsz as u64)?;

        let attach_guest = if shmaddr == 0 {
            self.process
                .find_free_guest_range_below(task_size, guest_len)
                .map_err(errno_from_memory_op)?
        } else {
            let rounded = if (shmflg & abi::SHM_RND) != 0 {
                shmaddr & !(self.process.host_page_size() - 1)
            } else {
                shmaddr
            };
            self.process
                .ensure_unmapped_range(rounded, guest_len)
                .map_err(|_| ERRNO_ENOMEM)?;
            rounded
        };

        let host_attach = attach_guest;
        let host_flags = shmflg | abi::SHM_REMAP;
        let host_ptr = hostcalls::shmat(shmid, host_attach as usize as *const c_void, host_flags)?;
        let guest_addr = host_ptr as usize as u64;

        let mut perms = MappingPerms::READ;
        if (shmflg & abi::SHM_RDONLY) == 0 {
            perms |= MappingPerms::WRITE;
        }
        if (shmflg & abi::SHM_EXEC) != 0 {
            perms |= MappingPerms::EXEC;
        }

        self.process
            .register_managed_region(
                guest_addr,
                guest_len,
                0,
                perms,
                true,
                Some("[shm]".to_owned()),
            )
            .map_err(|_| {
                let _ = hostcalls::shmdt(host_ptr);
                ERRNO_ENOMEM
            })?;
        self.process.record_shm_attachment(guest_addr, guest_len);
        if perms.contains(MappingPerms::EXEC) {
            self.note_cache_range(guest_addr, guest_addr.saturating_add(guest_len));
        }
        Ok(guest_addr)
    }

    fn handle_shmdt(&self, shmaddr: u64) -> Result<(), i32> {
        let guest_len = self
            .process
            .shm_attachment_len(shmaddr)
            .ok_or(ERRNO_EINVAL)?;
        let invalidate = self.range_intersects_executable_mapping(shmaddr, shmaddr + guest_len);
        let host_addr = shmaddr;
        hostcalls::shmdt(host_addr as usize as *const c_void)?;
        self.process
            .forget_range(shmaddr, guest_len)
            .map_err(errno_from_memory_op)?;
        self.process.remove_shm_attachment(shmaddr);
        if invalidate {
            self.note_cache_range(shmaddr, shmaddr.saturating_add(guest_len));
        }
        Ok(())
    }

    fn handle_shmctl(&self, shmid: i32, cmd: i32, buf_addr: u64) -> Result<i32, i32> {
        match cmd {
            abi::IPC_STAT | abi::SHM_STAT | abi::SHM_STAT_ANY => self
                .with_guest_out_pod::<GuestShmidDs, _, _>(buf_addr, |buf| {
                    hostcalls::shmctl(shmid, cmd, buf)
                }),
            abi::IPC_SET => self
                .with_guest_optional_inout_pod::<GuestShmidDs, _, _>(buf_addr, |buf| {
                    hostcalls::shmctl(shmid, cmd, buf)
                }),
            abi::IPC_INFO => self.with_guest_out_pod::<GuestShminfo64, _, _>(buf_addr, |buf| {
                hostcalls::shmctl::<HostShminfo64>(shmid, cmd, buf.cast())
            }),
            abi::SHM_INFO => self.with_guest_out_pod::<GuestShmInfo, _, _>(buf_addr, |buf| {
                hostcalls::shmctl::<HostShmInfo>(shmid, cmd, buf.cast())
            }),
            abi::IPC_RMID | abi::SHM_LOCK | abi::SHM_UNLOCK => {
                hostcalls::shmctl::<HostShmidDs>(shmid, cmd, ptr::null_mut())
            }
            _ => Err(ERRNO_EINVAL),
        }
    }

    fn handle_wait4(
        &self,
        pid: i32,
        status_addr: u64,
        options: i32,
        rusage_addr: u64,
    ) -> Result<i32, i32> {
        self.with_guest_out_pod::<i32, _, _>(status_addr, |status| {
            self.with_guest_out_pod::<HostRusage, _, _>(rusage_addr, |rusage| {
                let mut local_status = 0_i32;
                let status = if status.is_null() {
                    &mut local_status as *mut i32
                } else {
                    status
                };
                let waiter_pid = hostcalls::getpid();
                if pid > 0 && !snap::is_traced(&self.process, pid as u64) {
                    if let Some(stashed) = snap::take_wait_status(&self.process, pid as u64) {
                        unsafe {
                            *status = stashed;
                        }
                        return Ok(pid);
                    }
                }
                loop {
                    let waited = hostcalls::wait4(pid, status, options, rusage)?;
                    if waited <= 0 {
                        return Ok(waited);
                    }
                    let raw_status = unsafe { *status };
                    if libc::WIFSTOPPED(raw_status)
                        && libc::WSTOPSIG(raw_status) != abi::SIGTRAP
                        && snap::promote_interrupted_pause_exit(
                            &self.process,
                            waited as u64,
                            libc::WSTOPSIG(raw_status),
                        )
                    {
                        unsafe {
                            *status =
                                rewritten_wait_status(&self.process, waited as u64, raw_status);
                        }
                        return Ok(waited);
                    }
                    if should_hide_wait_status(&self.process, waiter_pid, waited as u64) {
                        if should_defer_wait_exit_status(
                            &self.process,
                            waiter_pid,
                            waited as u64,
                            raw_status,
                        ) {
                            snap::stash_wait_status(&self.process, waited as u64, raw_status);
                            if (options & libc::WNOHANG) != 0 {
                                unsafe {
                                    *status = 0;
                                }
                                return Ok(0);
                            }
                            while snap::is_traced(&self.process, waited as u64) {
                                let _ = hostcalls::sched_yield();
                            }
                            unsafe {
                                *status = snap::take_wait_status(&self.process, waited as u64)
                                    .unwrap_or(raw_status);
                            }
                            return Ok(waited);
                        }
                        if (options & libc::WNOHANG) != 0 {
                            unsafe {
                                *status = 0;
                            }
                            return Ok(0);
                        }
                        continue;
                    }
                    unsafe {
                        *status = rewritten_wait_status(&self.process, waited as u64, raw_status);
                    }
                    if should_release_tracee_exit(
                        &self.process,
                        waiter_pid,
                        waited as u64,
                        raw_status,
                    ) {
                        snap::mark_detached(&self.process, waited as u64);
                    }
                    return Ok(waited);
                }
            })
        })
    }

    fn handle_waitid(
        &self,
        idtype: u32,
        id: u64,
        info_addr: u64,
        options: i32,
        rusage_addr: u64,
    ) -> Result<u64, i32> {
        let mut host_info = MaybeUninit::<libc::siginfo_t>::zeroed();
        self.with_guest_out_pod::<HostRusage, _, _>(rusage_addr, |rusage| {
            hostcalls::waitid(idtype, id, host_info.as_mut_ptr(), options, rusage)
        })?;

        if info_addr != 0 {
            let guest_info = guest_siginfo_from_host(unsafe {
                // SAFETY: waitid succeeded and filled siginfo_t.
                host_info.assume_init()
            });
            write_guest_pod(&self.process, info_addr, &guest_info)?;
        }
        Ok(0)
    }

    fn handle_futex(
        &self,
        guest_uaddr: u64,
        op: u32,
        val: u32,
        timeout_addr: u64,
        guest_uaddr2: u64,
        val3: u32,
    ) -> Result<i32, i32> {
        self.handle_futex_with_timeout(
            guest_uaddr,
            op,
            val,
            timeout_addr,
            guest_uaddr2,
            val3,
            FutexTimeoutAbi::Native,
        )
    }

    fn handle_futex32(
        &self,
        guest_uaddr: u64,
        op: u32,
        val: u32,
        timeout_addr: u64,
        guest_uaddr2: u64,
        val3: u32,
    ) -> Result<i32, i32> {
        self.handle_futex_with_timeout(
            guest_uaddr,
            op,
            val,
            timeout_addr,
            guest_uaddr2,
            val3,
            FutexTimeoutAbi::I386,
        )
    }

    fn handle_futex_with_timeout(
        &self,
        guest_uaddr: u64,
        op: u32,
        val: u32,
        timeout_addr: u64,
        guest_uaddr2: u64,
        val3: u32,
        timeout_abi: FutexTimeoutAbi,
    ) -> Result<i32, i32> {
        let host_uaddr = guest_u32_ptr(&self.process, guest_uaddr)?;
        let futex_cmd = op & FUTEX_CMD_MASK;
        let timeout_storage = if futex_arg4_is_timeout(futex_cmd) && timeout_addr != 0 {
            Some(self.read_futex_timeout(timeout_addr, timeout_abi)?)
        } else {
            None
        };
        let arg4 = match futex_cmd {
            FUTEX_REQUEUE | FUTEX_CMP_REQUEUE | FUTEX_WAKE_OP | FUTEX_CMP_REQUEUE_PI => {
                timeout_addr as usize
            }
            _ => timeout_storage
                .as_ref()
                .map_or(0, |timeout| timeout as *const HostTimespec as usize),
        };
        let host_uaddr2 = if futex_uses_uaddr2(futex_cmd) {
            guest_u32_ptr(&self.process, guest_uaddr2)?
        } else {
            ptr::null_mut()
        };

        hostcalls::futex(host_uaddr, op, val, arg4, host_uaddr2, val3)
    }

    fn read_futex_timeout(
        &self,
        timeout_addr: u64,
        timeout_abi: FutexTimeoutAbi,
    ) -> Result<HostTimespec, i32> {
        match timeout_abi {
            FutexTimeoutAbi::Native => read_guest_pod::<GuestTimespec>(&self.process, timeout_addr)
                .map(GuestTimespec::to_host),
            FutexTimeoutAbi::I386 => read_guest_pod::<GuestTimespec32>(&self.process, timeout_addr)
                .map(GuestTimespec32::to_host),
        }
    }

    fn handle_rt_sigprocmask(
        &self,
        thread: &mut LinuxThread,
        how: u64,
        set_addr: u64,
        oldset_addr: u64,
        sigset_size: u64,
    ) -> Result<(), i32> {
        if sigset_size as usize != GUEST_SIGSET_SIZE_X64 {
            return Err(ERRNO_EINVAL);
        }

        let current_mask = thread.signal_mask();
        let requested_set = if set_addr == 0 {
            None
        } else {
            Some(read_guest_pod::<GuestSaMask>(&self.process, set_addr)?.value)
        };

        let next_mask = if let Some(set) = requested_set {
            let set = guest_signal_mask(set);
            match how {
                SIG_BLOCK => current_mask | set,
                SIG_UNBLOCK => current_mask & !set,
                SIG_SETMASK => set,
                _ => return Err(ERRNO_EINVAL),
            }
        } else {
            current_mask
        };

        if oldset_addr != 0 {
            let current = GuestSaMask {
                value: current_mask,
            };
            write_guest_pod(&self.process, oldset_addr, &current)?;
        }

        if requested_set.is_some() {
            let host_set = host_signal_mask(next_mask);
            thread.set_signal_mask_with_host_sync(next_mask, host_set)?;
        }
        Ok(())
    }

    fn handle_rt_sigtimedwait(
        &self,
        set_addr: u64,
        info_addr: u64,
        timeout_addr: u64,
        sigset_size: u64,
    ) -> Result<i32, i32> {
        if sigset_size as usize != GUEST_SIGSET_SIZE_X64 {
            return Err(ERRNO_EINVAL);
        }
        if set_addr == 0 {
            return Err(ERRNO_EFAULT);
        }

        let set = read_guest_pod::<u64>(&self.process, set_addr)?;
        let timeout = if timeout_addr == 0 {
            None
        } else {
            Some(read_guest_pod::<GuestTimespec>(&self.process, timeout_addr)?.to_host())
        };
        let mut info = MaybeUninit::<libc::siginfo_t>::zeroed();
        let signo = hostcalls::rt_sigtimedwait(
            &set as *const u64,
            if info_addr == 0 {
                ptr::null_mut()
            } else {
                info.as_mut_ptr()
            },
            timeout
                .as_ref()
                .map_or(ptr::null(), |value| value as *const HostTimespec),
            GUEST_SIGSET_SIZE_X64,
        )?;
        if info_addr != 0 {
            let bytes = unsafe {
                slice::from_raw_parts(info.as_ptr().cast::<u8>(), size_of::<libc::siginfo_t>())
            };
            self.process
                .write_memory(info_addr, bytes)
                .map_err(map_memory_error_for_guest)?;
        }
        Ok(signo)
    }

    fn handle_rt_sigsuspend(&self, set_addr: u64, sigset_size: u64) -> Result<(), i32> {
        if sigset_size as usize != GUEST_SIGSET_SIZE_X64 {
            return Err(ERRNO_EINVAL);
        }
        if set_addr == 0 {
            return Err(ERRNO_EFAULT);
        }

        let mask = read_guest_pod::<GuestSaMask>(&self.process, set_addr)?.value;
        let host_mask = host_signal_mask(guest_signal_mask(mask));
        hostcalls::rt_sigsuspend(&host_mask as *const u64, GUEST_SIGSET_SIZE_X64)
    }

    fn handle_rt_sigqueueinfo(&self, tgid: i32, signal: i32, info_addr: u64) -> Result<(), i32> {
        let info = self.read_guest_queue_siginfo(signal, info_addr)?;
        let host_info = host_siginfo_from_guest(&info);
        hostcalls::rt_sigqueueinfo(tgid, signal, (&host_info as *const libc::siginfo_t).cast())
    }

    fn handle_rt_tgsigqueueinfo(
        &self,
        tgid: i32,
        tid: i32,
        signal: i32,
        info_addr: u64,
    ) -> Result<(), i32> {
        let info = self.read_guest_queue_siginfo(signal, info_addr)?;
        let host_info = host_siginfo_from_guest(&info);
        hostcalls::rt_tgsigqueueinfo(
            tgid,
            tid,
            signal,
            (&host_info as *const libc::siginfo_t).cast(),
        )
    }

    fn handle_pidfd_send_signal(
        &self,
        pidfd: i32,
        signal: i32,
        info_addr: u64,
        flags: u32,
    ) -> Result<(), i32> {
        if info_addr == 0 {
            return hostcalls::pidfd_send_signal(pidfd, signal, ptr::null(), flags);
        }
        let info = self.read_guest_queue_siginfo(signal, info_addr)?;
        let host_info = host_siginfo_from_guest(&info);
        hostcalls::pidfd_send_signal(
            pidfd,
            signal,
            (&host_info as *const libc::siginfo_t).cast(),
            flags,
        )
    }

    fn read_guest_queue_siginfo(&self, signal: i32, info_addr: u64) -> Result<GuestSigInfo, i32> {
        let mut info = read_guest_pod::<GuestSigInfo>(&self.process, info_addr)?;
        info.si_signo = signal as u32;
        Ok(info)
    }

    fn handle_rt_sigaction(
        &self,
        signal: i32,
        act_addr: u64,
        oldact_addr: u64,
        sigset_size: u64,
    ) -> Result<(), i32> {
        if signal <= 0 {
            return Err(ERRNO_EINVAL);
        }
        if sigset_size as usize != GUEST_SIGSET_SIZE_X64 {
            return Err(ERRNO_EINVAL);
        }

        if oldact_addr != 0 {
            let old = self.current_guest_signal_action(signal)?;
            write_guest_pod(&self.process, oldact_addr, &old)?;
        }

        if act_addr != 0 {
            let action = read_guest_pod::<GuestSigAction>(&self.process, act_addr)?;
            self.sync_host_signal_action(signal, action)?;
            self.process.set_signal_action(signal, action);
        }
        Ok(())
    }

    fn sync_host_signal_action(
        &self,
        signal: i32,
        guest_action: GuestSigAction,
    ) -> Result<(), i32> {
        if matches!(signal, libc::SIGBUS | libc::SIGSEGV) {
            return Ok(());
        }

        let sa_sigaction = match guest_action.handler {
            GUEST_SIG_DFL => libc::SIG_DFL,
            GUEST_SIG_IGN => libc::SIG_IGN,
            _ => crate::fault::host_async_signal_handler as *const () as usize,
        } as usize;
        let mut sa_flags = 0_u64;
        if guest_action.handler > GUEST_SIG_IGN {
            // Host syscalls must break out on guest-delivered signals so the
            // runner can build the guest signal frame. Guest SA_RESTART is
            // handled after delivery by re-entering restartable syscalls.
            sa_flags |= libc::SA_SIGINFO as u64 | crate::abi::SA_ONSTACK;
        }
        let host_action = HostKernelSigAction {
            sa_sigaction,
            sa_flags,
            sa_restorer: 0,
            sa_mask: HostKernelSigSet {
                sig: [guest_action.mask.value],
            },
        };
        hostcalls::rt_sigaction(signal, Some(&host_action), None)
    }

    fn current_guest_signal_action(&self, signal: i32) -> Result<GuestSigAction, i32> {
        if let Some(action) = self.process.signal_action(signal) {
            return Ok(action);
        }

        let mut host_action = HostKernelSigAction::default();
        hostcalls::rt_sigaction(signal, None, Some(&mut host_action))?;
        let handler = match host_action.sa_sigaction {
            value if value == libc::SIG_DFL => GUEST_SIG_DFL,
            value if value == libc::SIG_IGN => GUEST_SIG_IGN,
            _ => GUEST_SIG_DFL,
        };
        let flags = if host_action.sa_flags & libc::SA_RESTART as u64 != 0 {
            libc::SA_RESTART as u64
        } else {
            0
        };
        Ok(GuestSigAction {
            handler,
            flags,
            restorer: 0,
            mask: GuestSaMask {
                value: host_action.sa_mask.sig[0],
            },
        })
    }

    fn handle_rt_sigreturn(
        &self,
        thread: &mut LinuxThread,
        guest: &mut GuestContext,
    ) -> Result<signal::SignalRestore, i32> {
        let result = signal::restore_from_rt_sigreturn(&self.process, thread, guest).map_err(
            |err| match err {
                signal::SignalFrameError::MemoryRead(_)
                | signal::SignalFrameError::InvalidFrame => ERRNO_EFAULT,
                signal::SignalFrameError::HostSigprocmask(errno) => errno,
                signal::SignalFrameError::MemoryWrite(_)
                | signal::SignalFrameError::MissingFault
                | signal::SignalFrameError::MissingRestorer { .. } => ERRNO_EINVAL,
            },
        );
        result
    }

    fn dispatch_kill(
        &self,
        thread: &mut LinuxThread,
        guest: &mut GuestContext,
        next_rip: u64,
        pid: i32,
        signal_number: i32,
    ) -> LinuxSyscallOutcome {
        if signal_number < 0 {
            write_guest_result(guest, Err::<u64, _>(ERRNO_EINVAL));
            return LinuxSyscallOutcome::Continue;
        }

        let identity = thread.identity();
        if pid as u64 == identity.pid
            && !snap::is_traced(&self.process, identity.pid)
            && self.can_deliver_guest_signal(thread, signal_number)
        {
            return self.dispatch_guest_self_signal(thread, guest, next_rip, signal_number, 0);
        }

        if pid as u64 == identity.pid && signal_number == crate::abi::SIGSTOP {
            let mut stopped = guest.clone();
            stopped.rip = next_rip;
            stopped.gpr[Gpr::Rax.index()] = 0;
            snap::write_signal_stop(
                &self.process,
                identity.pid,
                &stopped,
                X64Sysno::kill.nr(),
                signal_number,
            );
        }

        match hostcalls::kill(pid, signal_number).map(|()| 0_u64) {
            Ok(value) => {
                guest.gpr[Gpr::Rax.index()] = value;
                if pid as u64 == identity.pid && signal_number == crate::abi::SIGSTOP {
                    snap::sync_after_host_stop(&self.process, identity.pid, guest);
                    LinuxSyscallOutcome::RestoreContext
                } else {
                    LinuxSyscallOutcome::Continue
                }
            }
            Err(errno) => {
                write_guest_result(guest, Err::<u64, _>(errno));
                LinuxSyscallOutcome::Continue
            }
        }
    }

    fn dispatch_tgkill(
        &self,
        thread: &mut LinuxThread,
        guest: &mut GuestContext,
        next_rip: u64,
        tgid: i32,
        tid: i32,
        signal_number: i32,
    ) -> LinuxSyscallOutcome {
        if signal_number < 0 {
            write_guest_result(guest, Err::<u64, _>(ERRNO_EINVAL));
            return LinuxSyscallOutcome::Continue;
        }

        let identity = thread.identity();
        if tgid as u64 == identity.pid
            && tid as u64 == identity.tid
            && !snap::is_traced(&self.process, identity.pid)
            && self.can_deliver_guest_signal(thread, signal_number)
        {
            return self.dispatch_guest_self_signal(thread, guest, next_rip, signal_number, -6);
        }

        write_guest_result(
            guest,
            hostcalls::tgkill(tgid as u64, tid as u64, signal_number).map(|()| 0_u64),
        );
        LinuxSyscallOutcome::Continue
    }

    fn dispatch_tkill(
        &self,
        thread: &mut LinuxThread,
        guest: &mut GuestContext,
        next_rip: u64,
        tid: i32,
        signal_number: i32,
    ) -> LinuxSyscallOutcome {
        if signal_number < 0 {
            write_guest_result(guest, Err::<u64, _>(ERRNO_EINVAL));
            return LinuxSyscallOutcome::Continue;
        }

        let identity = thread.identity();
        if tid as u64 == identity.tid
            && !snap::is_traced(&self.process, identity.pid)
            && self.can_deliver_guest_signal(thread, signal_number)
        {
            return self.dispatch_guest_self_signal(thread, guest, next_rip, signal_number, -6);
        }

        write_guest_result(
            guest,
            hostcalls::tkill(tid as u64, signal_number).map(|()| 0_u64),
        );
        LinuxSyscallOutcome::Continue
    }

    fn dispatch_rt_sigqueueinfo(
        &self,
        thread: &mut LinuxThread,
        guest: &mut GuestContext,
        next_rip: u64,
        tgid: i32,
        signal_number: i32,
        info_addr: u64,
    ) -> LinuxSyscallOutcome {
        if signal_number < 0 {
            write_guest_result(guest, Err::<u64, _>(ERRNO_EINVAL));
            return LinuxSyscallOutcome::Continue;
        }

        let info = match self.read_guest_queue_siginfo(signal_number, info_addr) {
            Ok(info) => info,
            Err(errno) => {
                write_guest_result(guest, Err::<u64, _>(errno));
                return LinuxSyscallOutcome::Continue;
            }
        };

        let identity = thread.identity();
        if tgid as u64 == identity.pid && !snap::is_traced(&self.process, identity.pid) {
            return self.dispatch_guest_self_signal_info(
                thread,
                guest,
                next_rip,
                signal_number,
                info,
            );
        }

        let host_info = host_siginfo_from_guest(&info);
        write_guest_result(
            guest,
            hostcalls::rt_sigqueueinfo(
                tgid,
                signal_number,
                (&host_info as *const libc::siginfo_t).cast(),
            )
            .map(|()| 0_u64),
        );
        LinuxSyscallOutcome::Continue
    }

    fn dispatch_rt_tgsigqueueinfo(
        &self,
        thread: &mut LinuxThread,
        guest: &mut GuestContext,
        next_rip: u64,
        tgid: i32,
        tid: i32,
        signal_number: i32,
        info_addr: u64,
    ) -> LinuxSyscallOutcome {
        if signal_number < 0 {
            write_guest_result(guest, Err::<u64, _>(ERRNO_EINVAL));
            return LinuxSyscallOutcome::Continue;
        }

        let info = match self.read_guest_queue_siginfo(signal_number, info_addr) {
            Ok(info) => info,
            Err(errno) => {
                write_guest_result(guest, Err::<u64, _>(errno));
                return LinuxSyscallOutcome::Continue;
            }
        };

        let identity = thread.identity();
        if tgid as u64 == identity.pid
            && tid as u64 == identity.tid
            && !snap::is_traced(&self.process, identity.pid)
        {
            return self.dispatch_guest_self_signal_info(
                thread,
                guest,
                next_rip,
                signal_number,
                info,
            );
        }

        let host_info = host_siginfo_from_guest(&info);
        write_guest_result(
            guest,
            hostcalls::rt_tgsigqueueinfo(
                tgid,
                tid,
                signal_number,
                (&host_info as *const libc::siginfo_t).cast(),
            )
            .map(|()| 0_u64),
        );
        LinuxSyscallOutcome::Continue
    }

    fn can_deliver_guest_signal(&self, thread: &LinuxThread, signal_number: i32) -> bool {
        if signal_number <= 0
            || signal_number > 64
            || matches!(signal_number, libc::SIGKILL | libc::SIGSTOP)
        {
            return false;
        }

        if (thread.signal_mask() & (1_u64 << (signal_number - 1))) != 0 {
            return false;
        }

        self.process
            .signal_action(signal_number)
            .is_some_and(|action| action.handler > GUEST_SIG_IGN)
    }

    fn dispatch_guest_self_signal(
        &self,
        thread: &mut LinuxThread,
        guest: &mut GuestContext,
        next_rip: u64,
        signal_number: i32,
        si_code: i32,
    ) -> LinuxSyscallOutcome {
        let sender = thread.identity();
        let mut siginfo = GuestSigInfo {
            si_signo: signal_number as u32,
            si_errno: 0,
            si_code: si_code as u32,
            pad0: 0,
            pad: [0; 28],
        };
        siginfo.set_kill_sender(sender.pid as i32, hostcalls::getuid() as i32);
        self.dispatch_guest_self_signal_info(thread, guest, next_rip, signal_number, siginfo)
    }

    fn dispatch_guest_self_signal_info(
        &self,
        thread: &mut LinuxThread,
        guest: &mut GuestContext,
        next_rip: u64,
        signal_number: i32,
        siginfo: GuestSigInfo,
    ) -> LinuxSyscallOutcome {
        write_guest_result(guest, Ok::<u64, i32>(0));

        if signal_number == 0 {
            return LinuxSyscallOutcome::Continue;
        }

        if signal_number <= 0 || signal_number > 64 {
            write_guest_result(guest, Err::<u64, _>(ERRNO_EINVAL));
            return LinuxSyscallOutcome::Continue;
        }

        if (thread.signal_mask() & (1_u64 << (signal_number - 1))) != 0 {
            return LinuxSyscallOutcome::Continue;
        }

        if let Some(action) = self.process.signal_action(signal_number) {
            if action.handler == GUEST_SIG_IGN {
                return LinuxSyscallOutcome::Continue;
            }
            if action.handler <= GUEST_SIG_IGN {
                return LinuxSyscallOutcome::ProcessExit(128 + signal_number);
            }
        } else {
            return LinuxSyscallOutcome::ProcessExit(128 + signal_number);
        }

        match signal::deliver_user_signal(
            &self.process,
            thread,
            guest,
            next_rip,
            signal_number,
            siginfo,
            0,
        ) {
            Ok(signal::FaultDelivery::Delivered) => LinuxSyscallOutcome::RestoreContext,
            Ok(signal::FaultDelivery::DefaultTerminate(signal)) => {
                LinuxSyscallOutcome::ProcessExit(128 + signal)
            }
            Err(_) => {
                write_guest_result(guest, Err::<u64, _>(ERRNO_EINVAL));
                LinuxSyscallOutcome::Continue
            }
        }
    }

    fn dispatch_seccomp_filter(
        &self,
        thread: &mut LinuxThread,
        guest: &mut GuestContext,
        next_rip: u64,
        data: SeccompData,
    ) -> Option<LinuxSyscallOutcome> {
        match thread.seccomp_ref().evaluate(data) {
            SeccompDecision::Allow => None,
            SeccompDecision::Errno(errno) => {
                write_guest_result(guest, Err::<u64, _>(errno));
                Some(LinuxSyscallOutcome::Continue)
            }
            SeccompDecision::TraceNoTracer => {
                write_guest_result(guest, Err::<u64, _>(ERRNO_ENOSYS));
                Some(LinuxSyscallOutcome::Continue)
            }
            SeccompDecision::Trap { data: errno } => {
                let mut siginfo = GuestSigInfo {
                    si_signo: abi::SIGSYS as u32,
                    si_errno: errno as u32,
                    si_code: seccomp::SYS_SECCOMP as u32,
                    pad0: 0,
                    pad: [0; 28],
                };
                siginfo.set_sigsys(data.instruction_pointer, data.nr, data.arch);
                let outcome = match signal::deliver_user_signal(
                    &self.process,
                    thread,
                    guest,
                    next_rip,
                    abi::SIGSYS,
                    siginfo,
                    0,
                ) {
                    Ok(signal::FaultDelivery::Delivered) => LinuxSyscallOutcome::RestoreContext,
                    Ok(signal::FaultDelivery::DefaultTerminate(signal)) => {
                        LinuxSyscallOutcome::ProcessExit(128 + signal)
                    }
                    Err(_) => {
                        write_guest_result(guest, Err::<u64, _>(ERRNO_EINVAL));
                        LinuxSyscallOutcome::Continue
                    }
                };
                Some(outcome)
            }
            SeccompDecision::KillThread => Some(LinuxSyscallOutcome::ThreadExit(128 + abi::SIGSYS)),
            SeccompDecision::KillProcess => {
                Some(LinuxSyscallOutcome::ProcessExit(128 + abi::SIGSYS))
            }
        }
    }

    fn handle_set_robust_list(
        &self,
        thread: &mut LinuxThread,
        abi: GuestRobustListAbi,
        head_addr: u64,
        len: u64,
    ) -> Result<(), i32> {
        if len != abi.head_len() {
            return Err(ERRNO_EINVAL);
        }

        let host_head = if head_addr == 0 {
            ptr::null_mut()
        } else {
            self.process
                .host_address_for_guest_range(head_addr, len)
                .ok_or(ERRNO_EFAULT)? as usize as *mut c_void
        };

        if abi.uses_host_layout() {
            hostcalls::set_robust_list(host_head, guest_len_usize(len)?)?;
        }

        let guest_head = (head_addr != 0).then_some(head_addr);
        thread.set_robust_list(guest_head, len);
        self.process
            .update_thread_robust_list(thread.identity().tid, guest_head, len);
        Ok(())
    }

    fn handle_get_robust_list(
        &self,
        thread: &LinuxThread,
        pid: i32,
        head_addr: u64,
        len_addr: u64,
    ) -> Result<(), i32> {
        let target_tid = if pid == 0 {
            thread.identity().tid
        } else {
            pid as u64
        };
        let entry = if target_tid == thread.identity().tid {
            Some(crate::process::LinuxThreadRegistryEntry {
                robust_list_head: thread.robust_list_head(),
                robust_list_len: thread.robust_list_len(),
                seccomp: thread.seccomp(),
            })
        } else {
            self.process.thread_registry_entry(target_tid)
        }
        .ok_or(ERRNO_ESRCH)?;

        let head = entry.robust_list_head.unwrap_or(0);
        write_guest_pod(&self.process, head_addr, &head)?;
        write_guest_pod(&self.process, len_addr, &entry.robust_list_len)?;
        Ok(())
    }

    fn handle_clone(
        &self,
        raw_flags: u64,
        child_stack: u64,
        parent_tid: u64,
        child_tid: u64,
        tls: u64,
        tls_mode: LinuxCloneTlsMode,
        resume_rip: u64,
    ) -> Result<LinuxCloneRequest, i32> {
        Ok(LinuxCloneRequest::from_clone_syscall(
            raw_flags,
            child_stack,
            parent_tid,
            child_tid,
            tls,
            tls_mode,
            resume_rip,
        ))
    }

    fn handle_fork(&self, resume_rip: u64) -> LinuxCloneRequest {
        LinuxCloneRequest::from_fork(resume_rip)
    }

    fn handle_vfork(&self, resume_rip: u64) -> LinuxCloneRequest {
        LinuxCloneRequest::from_vfork(resume_rip)
    }

    fn handle_clone3(
        &self,
        args_addr: u64,
        args_size: u64,
        tls_mode: LinuxCloneTlsMode,
        resume_rip: u64,
    ) -> Result<LinuxCloneRequest, i32> {
        let args = self.read_clone3_args(args_addr, args_size)?;
        Ok(LinuxCloneRequest::from_clone3_args(
            args, tls_mode, resume_rip,
        ))
    }

    fn handle_execve(
        &self,
        pointers: GuestPointerWidth,
        path_addr: u64,
        argv_addr: u64,
        envp_addr: u64,
    ) -> Result<u64, i32> {
        self.handle_execveat(
            pointers,
            crate::abi::AT_FDCWD,
            path_addr,
            argv_addr,
            envp_addr,
            0,
        )
    }

    fn handle_execveat(
        &self,
        pointers: GuestPointerWidth,
        dirfd: i32,
        path_addr: u64,
        argv_addr: u64,
        envp_addr: u64,
        flags: i32,
    ) -> Result<u64, i32> {
        let raw_path = read_guest_c_string(&self.process, path_addr)?;
        let guest_argv = guest_c_string_array(&self.process, argv_addr, pointers)?;
        let guest_envp = guest_c_string_array(&self.process, envp_addr, pointers)?;
        match exec::resolve_guest_exec_request(
            &self.process,
            dirfd,
            raw_path,
            flags,
            guest_argv,
            &guest_envp,
        )? {
            exec::ExecPlan::ReenterLoader(request) => {
                let mut loader_env = self.process.loader_env();
                if let Some(debug_env) = exec::child_debug_env(&loader_env, &request) {
                    loader_env.push(debug_env);
                }
                let resolved_program =
                    CString::new(request.load_path.clone()).map_err(|_| ERRNO_EINVAL)?;
                let loader_path =
                    CString::new(b"/proc/self/exe".as_slice()).map_err(|_| ERRNO_EINVAL)?;
                let mut loader_argv = bytes_to_c_strings(request.argv)?;
                if loader_argv.is_empty() {
                    loader_argv.push(CString::new(Vec::<u8>::new()).map_err(|_| ERRNO_EINVAL)?);
                }

                let mut loader_envp =
                    bytes_to_c_strings(compose_exec_env(&loader_env, &guest_envp))?;
                loader_envp.push(guest_path_override_env(resolved_program.to_bytes())?);
                loader_envp.push(guest_exec_path_override_env(&request.exec_path)?);
                if let Some(trace_env) = snap::trace_env_entry(&self.process) {
                    loader_envp.push(CString::new(trace_env).map_err(|_| ERRNO_EINVAL)?);
                }
                if snap::is_traced(&self.process, hostcalls::getpid()) {
                    let exec_regs = snap::X64UserRegs {
                        cs: 0x33,
                        ss: 0x2b,
                        ..Default::default()
                    };
                    let _ = snap::set_regs(&self.process, hostcalls::getpid(), &exec_regs);
                }

                let argv = c_string_ptrs(&loader_argv);
                let envp = c_string_ptrs(&loader_envp);
                match hostcalls::execveat(
                    crate::abi::AT_FDCWD,
                    &loader_path,
                    argv.as_ptr(),
                    envp.as_ptr(),
                    0,
                ) {
                    Ok(()) => hostcalls::exit_group(127),
                    Err(errno) => {
                        if let Some(fd) = request.preserved_fd {
                            hostcalls::close_quietly(fd);
                        }
                        Err(errno)
                    }
                }
            }
            exec::ExecPlan::Native(request) => {
                let argv = bytes_to_c_strings(request.argv)?;
                let loader_env = self.process.loader_env();
                let envp = bytes_to_c_strings(compose_exec_env(&loader_env, &guest_envp))?;
                let argv = c_string_ptrs(&argv);
                let envp = c_string_ptrs(&envp);
                match hostcalls::execveat(
                    request.dirfd,
                    &request.path,
                    argv.as_ptr(),
                    envp.as_ptr(),
                    request.flags,
                ) {
                    Ok(()) => hostcalls::exit_group(127),
                    Err(errno) => Err(errno),
                }
            }
        }
    }

    fn handle_sigaltstack(
        &self,
        thread: &mut LinuxThread,
        new_stack_addr: u64,
        old_stack_addr: u64,
        guest_rsp: u64,
    ) -> Result<(), i32> {
        let current = thread.guest_signal_stack();
        let using_alt_stack = thread.guest_signal_stack_in_use(guest_rsp);

        if old_stack_addr != 0 {
            let mut old_stack = current;
            if using_alt_stack {
                old_stack.ss_flags |= libc::SS_ONSTACK;
            } else if old_stack.ss_size == 0 {
                old_stack.ss_flags = crate::abi::SS_DISABLE;
            }
            write_guest_pod(&self.process, old_stack_addr, &old_stack)?;
        }

        if new_stack_addr == 0 {
            return Ok(());
        }

        if using_alt_stack {
            return Err(ERRNO_EPERM);
        }

        let mut new_stack = read_guest_pod::<GuestX64Stack>(&self.process, new_stack_addr)?;
        let effective_flags = new_stack.ss_flags & !libc::SS_ONSTACK;
        if effective_flags & !(crate::abi::SS_DISABLE | crate::abi::SS_AUTODISARM) != 0 {
            return Err(ERRNO_EINVAL);
        }
        if (effective_flags & crate::abi::SS_DISABLE) != 0 {
            new_stack = GuestX64Stack {
                ss_sp: 0,
                ss_flags: crate::abi::SS_DISABLE,
                _pad: 0,
                ss_size: 0,
            };
        } else if new_stack.ss_size < libc::MINSIGSTKSZ as u64 {
            return Err(ERRNO_ENOMEM);
        }

        thread.set_guest_signal_stack(new_stack);
        if (new_stack.ss_flags & crate::abi::SS_DISABLE) != 0 || new_stack.ss_size == 0 {
            thread.set_guest_signal_stack_active(false);
        }
        Ok(())
    }

    fn read_clone3_args(&self, args_addr: u64, args_size: u64) -> Result<GuestClone3Args, i32> {
        if args_addr == 0 {
            return Err(ERRNO_EFAULT);
        }

        let args_size = guest_len_usize(args_size)?;
        if args_size == 0 {
            return Err(ERRNO_EINVAL);
        }

        let mut args = GuestClone3Args::default();
        let copy_len = args_size.min(size_of::<GuestClone3Args>());
        let buffer = unsafe {
            // SAFETY: `args` is a stack-allocated POD struct and we only write a prefix of it.
            slice::from_raw_parts_mut((&mut args as *mut GuestClone3Args).cast::<u8>(), copy_len)
        };
        self.process
            .read_memory(args_addr, buffer)
            .map_err(map_frontend_memory_error)?;
        Ok(args)
    }

    fn handle_arch_prctl(
        &self,
        thread: &mut LinuxThread,
        guest: &mut GuestContext,
        code: u64,
        arg: u64,
    ) -> Result<(), i32> {
        match code {
            ARCH_SET_FS => {
                if !is_valid_arch_prctl_base(arg) {
                    return Err(ERRNO_EPERM);
                }
                thread.set_fs_base(arg);
                guest.fs_base = arg;
                Ok(())
            }
            ARCH_SET_GS => {
                if !is_valid_arch_prctl_base(arg) {
                    return Err(ERRNO_EPERM);
                }
                thread.set_gs_base(arg);
                guest.gs_base = arg;
                Ok(())
            }
            ARCH_GET_FS => self
                .process
                .write_memory(arg, &thread.fs_base().to_le_bytes())
                .map_err(map_memory_error_for_guest),
            ARCH_GET_GS => self
                .process
                .write_memory(arg, &thread.gs_base().to_le_bytes())
                .map_err(map_memory_error_for_guest),
            _ => Err(ERRNO_EINVAL),
        }
    }

    fn handle_modify_ldt(
        &self,
        thread: &mut LinuxThread,
        func: u64,
        ptr: u64,
        bytecount: u64,
    ) -> Result<u64, i32> {
        match func {
            MODIFY_LDT_READ => self.handle_modify_ldt_read(thread, ptr, bytecount),
            MODIFY_LDT_WRITE_LEGACY => self.handle_modify_ldt_write(thread, ptr, bytecount, true),
            MODIFY_LDT_READ_DEFAULT => self.handle_modify_ldt_read_default(ptr, bytecount),
            MODIFY_LDT_WRITE => self.handle_modify_ldt_write(thread, ptr, bytecount, false),
            _ => Err(ERRNO_ENOSYS),
        }
    }

    fn handle_modify_ldt_read(
        &self,
        thread: &LinuxThread,
        ptr: u64,
        bytecount: u64,
    ) -> Result<u64, i32> {
        let bytecount = guest_len_usize(bytecount)?.min(LDT_ENTRY_COUNT * LDT_ENTRY_SIZE);
        if thread.ldt_entries().is_empty() {
            return Ok(0);
        }

        let mut bytes = vec![0_u8; bytecount];
        let entries_to_copy_size = bytecount.min(thread.ldt_entries().len() * LDT_ENTRY_SIZE);
        for (index, descriptor) in thread.ldt_entries().iter().enumerate() {
            let start = index * LDT_ENTRY_SIZE;
            if start >= entries_to_copy_size {
                break;
            }
            let end = (start + LDT_ENTRY_SIZE).min(entries_to_copy_size);
            bytes[start..end].copy_from_slice(&descriptor.to_le_bytes()[..end - start]);
        }

        self.process
            .write_memory(ptr, &bytes)
            .map_err(map_memory_error_for_guest)?;
        Ok(bytecount as u64)
    }

    fn handle_modify_ldt_read_default(&self, ptr: u64, bytecount: u64) -> Result<u64, i32> {
        let bytecount = guest_len_usize(bytecount)?.min(128);
        let bytes = vec![0_u8; bytecount];
        self.process
            .write_memory(ptr, &bytes)
            .map_err(map_memory_error_for_guest)?;
        Ok(bytecount as u64)
    }

    fn handle_modify_ldt_write(
        &self,
        thread: &mut LinuxThread,
        ptr: u64,
        bytecount: u64,
        legacy: bool,
    ) -> Result<u64, i32> {
        if bytecount != size_of::<UserDesc>() as u64 {
            return Err(ERRNO_EINVAL);
        }

        let desc = read_guest_pod::<UserDesc>(&self.process, ptr)?;
        let entry_number = usize::try_from(desc.entry_number).map_err(|_| ERRNO_EINVAL)?;
        if entry_number >= LDT_ENTRY_COUNT {
            return Err(ERRNO_EINVAL);
        }

        thread.write_ldt_entry(entry_number, desc.to_descriptor(legacy)?);
        Ok(0)
    }

    fn handle_setuid(&self, uid: u64) -> Result<(), i32> {
        hostcalls::setuid(u32::try_from(uid).map_err(|_| ERRNO_EINVAL)?)
    }

    fn handle_setgid(&self, gid: u64) -> Result<(), i32> {
        hostcalls::setgid(u32::try_from(gid).map_err(|_| ERRNO_EINVAL)?)
    }

    fn handle_getrlimit(&self, resource: u32, old_addr: u64) -> Result<(), i32> {
        let old_limit = self.process.getrlimit(resource)?;
        let guest_old = GuestRlimit64::from_host(old_limit);
        write_guest_pod(&self.process, old_addr, &guest_old)
    }

    fn handle_getrlimit32(&self, resource: u32, old_addr: u64, signed: bool) -> Result<(), i32> {
        let old_limit = self.process.getrlimit(resource)?;
        let maximum = if signed { i32::MAX as u32 } else { u32::MAX };
        let guest_old = GuestRlimit32::from_host(old_limit, maximum);
        write_guest_pod(&self.process, old_addr, &guest_old)
    }

    fn handle_setrlimit(&self, resource: u32, new_addr: u64) -> Result<(), i32> {
        let guest = read_guest_pod::<GuestRlimit64>(&self.process, new_addr)?;
        let limit = HostRlimit {
            rlim_cur: guest.current,
            rlim_max: guest.maximum,
        };
        self.process.setrlimit(resource, limit)
    }

    fn handle_getgroups(&self, size: u64, list_addr: u64) -> Result<i32, i32> {
        let size = usize::try_from(i32::try_from(size).map_err(|_| ERRNO_EINVAL)?)
            .map_err(|_| ERRNO_EINVAL)?;
        if size == 0 {
            return hostcalls::getgroups(0, ptr::null_mut());
        }
        self.fill_guest_output_buffer(list_addr, (size * size_of::<u32>()) as u64, |buffer| {
            hostcalls::getgroups(size, buffer.as_mut_ptr().cast()).map(|count| count as usize)
        })
        .map(|count| count as i32)
    }

    fn handle_setgroups(&self, size: u64, list_addr: u64) -> Result<(), i32> {
        let size = guest_len_usize(size)?;
        self.with_guest_input_buffer(list_addr, (size * size_of::<u32>()) as u64, |buffer| {
            hostcalls::setgroups(size, buffer.as_ptr().cast())
        })
    }

    fn handle_getresuid(&self, ruid_addr: u64, euid_addr: u64, suid_addr: u64) -> Result<(), i32> {
        let mut ruid = 0_u32;
        let mut euid = 0_u32;
        let mut suid = 0_u32;
        hostcalls::getresuid(&mut ruid, &mut euid, &mut suid)?;
        write_guest_pod(&self.process, ruid_addr, &ruid)?;
        write_guest_pod(&self.process, euid_addr, &euid)?;
        write_guest_pod(&self.process, suid_addr, &suid)
    }

    fn handle_getresgid(&self, rgid_addr: u64, egid_addr: u64, sgid_addr: u64) -> Result<(), i32> {
        let mut rgid = 0_u32;
        let mut egid = 0_u32;
        let mut sgid = 0_u32;
        hostcalls::getresgid(&mut rgid, &mut egid, &mut sgid)?;
        write_guest_pod(&self.process, rgid_addr, &rgid)?;
        write_guest_pod(&self.process, egid_addr, &egid)?;
        write_guest_pod(&self.process, sgid_addr, &sgid)
    }

    fn handle_getpriority(&self, which: i32, who: u64) -> Result<i32, i32> {
        hostcalls::getpriority(which, u32::try_from(who).map_err(|_| ERRNO_EINVAL)?)
    }

    fn handle_setpriority(&self, which: i32, who: u64, prio: i32) -> Result<(), i32> {
        hostcalls::setpriority(which, u32::try_from(who).map_err(|_| ERRNO_EINVAL)?, prio)
    }

    fn handle_sched_getparam(&self, pid: i32, param_addr: u64) -> Result<(), i32> {
        self.with_guest_out_pod::<GuestSchedParam, _, _>(param_addr, |param| {
            hostcalls::sched_getparam(pid, param.cast::<HostSchedParam>())
        })
    }

    fn handle_sched_setparam(&self, pid: i32, param_addr: u64) -> Result<(), i32> {
        let param = read_guest_pod::<GuestSchedParam>(&self.process, param_addr)?;
        hostcalls::sched_setparam(pid, &param as *const GuestSchedParam as *const _)
    }

    fn handle_sched_setscheduler(&self, pid: i32, policy: i32, param_addr: u64) -> Result<(), i32> {
        let param = read_guest_pod::<GuestSchedParam>(&self.process, param_addr)?;
        hostcalls::sched_setscheduler(pid, policy, &param as *const GuestSchedParam as *const _)
    }

    fn handle_sched_getscheduler(&self, pid: i32) -> Result<i32, i32> {
        hostcalls::sched_getscheduler(pid)
    }

    fn handle_sched_getaffinity(&self, pid: i32, size: u64, mask_addr: u64) -> Result<i32, i32> {
        self.fill_guest_output_buffer(mask_addr, size, |buffer| {
            hostcalls::sched_getaffinity(pid, buffer.len(), buffer.as_mut_ptr().cast())
                .map(|count| count as usize)
        })
        .map(|count| count as i32)
    }

    fn handle_sched_setaffinity(&self, pid: i32, size: u64, mask_addr: u64) -> Result<(), i32> {
        self.with_guest_input_buffer(mask_addr, size, |buffer| {
            hostcalls::sched_setaffinity(pid, buffer.len(), buffer.as_ptr().cast())
        })
    }

    fn handle_sched_rr_get_interval(&self, pid: i32, interval_addr: u64) -> Result<(), i32> {
        let mut interval = MaybeUninit::<HostTimespec>::zeroed();
        hostcalls::sched_rr_get_interval(pid, interval.as_mut_ptr())?;
        let guest_interval = GuestTimespec::from_host(unsafe {
            // SAFETY: the successful host syscall initialized the interval.
            interval.assume_init()
        });
        write_guest_pod(&self.process, interval_addr, &guest_interval)
    }

    fn handle_time(&self, guest_addr: u64) -> Result<i64, i32> {
        let seconds = hostcalls::clock_gettime(0)?.tv_sec;
        if guest_addr != 0 {
            write_guest_pod(&self.process, guest_addr, &seconds)?;
        }
        Ok(seconds)
    }

    fn handle_prctl(
        &self,
        thread: &mut LinuxThread,
        option: i32,
        arg2: u64,
        arg3: u64,
        arg4: u64,
        arg5: u64,
    ) -> Result<i32, i32> {
        match option {
            PR_SET_PDEATHSIG => hostcalls::prctl(PR_SET_PDEATHSIG, arg2 as usize, 0, 0, 0),
            PR_GET_PDEATHSIG => {
                let mut signal_number = 0_i32;
                let result = hostcalls::prctl(
                    PR_GET_PDEATHSIG,
                    (&mut signal_number as *mut i32).cast::<u8>() as usize,
                    0,
                    0,
                    0,
                )?;
                write_guest_pod(&self.process, arg2, &signal_number)?;
                Ok(result)
            }
            PR_SET_NAME => {
                let guest_name = read_guest_fixed_c_string::<16>(&self.process, arg2)?;
                hostcalls::prctl(PR_SET_NAME, guest_name.as_ptr() as usize, 0, 0, 0)
            }
            PR_GET_NAME => {
                let mut guest_name = [0_u8; 16];
                let result =
                    hostcalls::prctl(PR_GET_NAME, guest_name.as_mut_ptr() as usize, 0, 0, 0)?;
                self.process
                    .write_memory(arg2, &guest_name)
                    .map_err(map_memory_error_for_guest)?;
                Ok(result)
            }
            PR_GET_MEM_MODEL => Ok(if self.process.host_tso_enabled() {
                libc::PR_SET_MEM_MODEL_TSO
            } else {
                libc::PR_SET_MEM_MODEL_DEFAULT
            }),
            PR_SET_MEM_MODEL => match arg2 as i32 {
                libc::PR_SET_MEM_MODEL_DEFAULT if !self.process.host_tso_enabled() => Ok(0),
                libc::PR_SET_MEM_MODEL_TSO if self.process.host_tso_enabled() => Ok(0),
                _ => Err(abi::EINVAL),
            },
            seccomp::PR_SET_NO_NEW_PRIVS => {
                if arg2 != 1 || arg3 != 0 || arg4 != 0 || arg5 != 0 {
                    return Err(ERRNO_EINVAL);
                }
                hostcalls::prctl(seccomp::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)?;
                thread.seccomp().set_no_new_privs();
                Ok(0)
            }
            seccomp::PR_GET_NO_NEW_PRIVS => {
                if arg2 != 0 || arg3 != 0 || arg4 != 0 || arg5 != 0 {
                    return Err(ERRNO_EINVAL);
                }
                Ok(i32::from(thread.seccomp().no_new_privs()))
            }
            seccomp::PR_GET_SECCOMP => {
                if arg2 != 0 || arg3 != 0 || arg4 != 0 || arg5 != 0 {
                    return Err(ERRNO_EINVAL);
                }
                Ok(thread.seccomp().mode() as i32)
            }
            seccomp::PR_SET_SECCOMP => match arg2 as u32 {
                seccomp::MODE_STRICT => {
                    self.handle_seccomp(thread, seccomp::OP_SET_MODE_STRICT, 0, arg3)
                }
                seccomp::MODE_FILTER => {
                    self.handle_seccomp(thread, seccomp::OP_SET_MODE_FILTER, 0, arg3)
                }
                _ => Err(ERRNO_EINVAL),
            },
            PR_SET_VMA => Ok(0),
            _ => hostcalls::prctl(
                option,
                arg2 as usize,
                arg3 as usize,
                arg4 as usize,
                arg5 as usize,
            ),
        }
    }

    fn handle_seccomp(
        &self,
        thread: &mut LinuxThread,
        op: u32,
        flags: u32,
        args: u64,
    ) -> Result<i32, i32> {
        match op {
            seccomp::OP_SET_MODE_STRICT => self.handle_seccomp_strict(thread, flags, args),
            seccomp::OP_SET_MODE_FILTER => self.handle_seccomp_filter(thread, flags, args),
            seccomp::OP_GET_ACTION_AVAIL => self.handle_seccomp_get_action(flags, args),
            seccomp::OP_GET_NOTIF_SIZES => self.handle_seccomp_get_notif_sizes(flags, args),
            _ => Err(ERRNO_EINVAL),
        }
    }

    fn handle_seccomp_strict(
        &self,
        thread: &mut LinuxThread,
        flags: u32,
        args: u64,
    ) -> Result<i32, i32> {
        if flags != 0 || args != 0 {
            return Err(ERRNO_EINVAL);
        }
        if thread.seccomp().mode() == seccomp::MODE_FILTER {
            return Err(ERRNO_EINVAL);
        }
        let program = seccomp::strict_x86_64_filter();
        thread.seccomp().install_filter(0, program)?;
        thread.seccomp().set_mode_strict();
        Ok(0)
    }

    fn handle_seccomp_filter(
        &self,
        thread: &mut LinuxThread,
        flags: u32,
        args: u64,
    ) -> Result<i32, i32> {
        seccomp::validate_flags(flags)?;
        if args == 0 {
            return Err(ERRNO_EFAULT);
        }
        let program = self.read_seccomp_filter(args)?;
        seccomp::validate_program(&program)?;

        if flags & seccomp::FILTER_FLAG_TSYNC != 0 {
            if let Some(tid) = self.first_seccomp_tsync_mismatch(thread) {
                return if flags & seccomp::FILTER_FLAG_TSYNC_ESRCH != 0 {
                    Err(ERRNO_ESRCH)
                } else {
                    Ok(tid as i32)
                };
            }
        }

        let installed = thread.seccomp().install_filter(flags, program)?;
        if flags & seccomp::FILTER_FLAG_TSYNC != 0 {
            self.tsync_seccomp(thread, &installed);
        }
        Ok(0)
    }

    fn handle_seccomp_get_action(&self, flags: u32, args: u64) -> Result<i32, i32> {
        if flags != 0 {
            return Err(ERRNO_EINVAL);
        }
        if args == 0 {
            return Err(ERRNO_EFAULT);
        }
        let action = read_guest_pod::<u32>(&self.process, args)?;
        seccomp::action_available(action)?;
        Ok(0)
    }

    fn handle_seccomp_get_notif_sizes(&self, flags: u32, args: u64) -> Result<i32, i32> {
        if flags != 0 {
            return Err(ERRNO_EINVAL);
        }
        if args == 0 {
            return Err(ERRNO_EFAULT);
        }
        let sizes = GuestSeccompNotifSizes {
            seccomp_notif: 80,
            seccomp_notif_resp: 24,
            seccomp_data: 64,
        };
        write_guest_pod(&self.process, args, &sizes)?;
        Ok(0)
    }

    fn read_seccomp_filter(&self, prog_addr: u64) -> Result<Vec<SockFilter>, i32> {
        let prog = read_guest_pod::<GuestSockFprog>(&self.process, prog_addr)?;
        if prog.filter == 0 {
            return Err(ERRNO_EFAULT);
        }
        let len = usize::from(prog.len);
        let byte_len = len.checked_mul(8).ok_or(ERRNO_EINVAL)?;
        let mut bytes = vec![0_u8; byte_len];
        self.process
            .read_memory(prog.filter, &mut bytes)
            .map_err(map_frontend_memory_error)?;

        let mut program = Vec::with_capacity(len);
        for instruction in bytes.chunks_exact(8) {
            program.push(SockFilter {
                code: u16::from_le_bytes([instruction[0], instruction[1]]),
                jt: instruction[2],
                jf: instruction[3],
                k: u32::from_le_bytes([
                    instruction[4],
                    instruction[5],
                    instruction[6],
                    instruction[7],
                ]),
            });
        }
        Ok(program)
    }

    fn first_seccomp_tsync_mismatch(&self, thread: &LinuxThread) -> Option<u64> {
        let current = thread.seccomp().snapshot();
        let current_tid = thread.identity().tid;
        for (tid, state) in self.process.seccomp_thread_states() {
            if tid == current_tid {
                continue;
            }
            if !state.snapshot().tsync_compatible_with(&current) {
                return Some(tid);
            }
        }
        None
    }

    fn tsync_seccomp(&self, thread: &LinuxThread, state: &seccomp::SeccompThreadState) {
        let current_tid = thread.identity().tid;
        for (tid, handle) in self.process.seccomp_thread_states() {
            if tid != current_tid {
                handle.replace_with(state);
            }
        }
    }

    fn handle_unshare(&self, flags: u64) -> Result<(), i32> {
        hostcalls::unshare(flags as usize)
    }

    fn handle_personality(&self, thread: &mut LinuxThread, persona: u64) -> Result<u64, i32> {
        let persona = persona as u32;
        if persona == u32::MAX {
            return Ok(u64::from(thread.personality()));
        }

        let host_persona = persona & !PER_LINUX32;
        hostcalls::personality(host_persona)?;
        let previous = thread.personality();
        thread.set_personality(persona);
        Ok(u64::from(previous))
    }

    fn handle_ptrace(
        &self,
        guest_mode: GuestMode,
        request: u64,
        pid: u64,
        addr: u64,
        data: u64,
    ) -> Result<u64, i32> {
        match request {
            crate::abi::PTRACE_GETREGS => self.handle_ptrace_getregs(guest_mode, pid, data),
            crate::abi::PTRACE_SETREGS => self.handle_ptrace_setregs(guest_mode, pid, data),
            crate::abi::PTRACE_GETREGSET => self.handle_ptrace_getregset(pid, addr, data),
            crate::abi::PTRACE_SETREGSET => self.handle_ptrace_setregset(pid, addr, data),
            crate::abi::PTRACE_SETOPTIONS => self.handle_ptrace_setoptions(pid, data),
            crate::abi::PTRACE_GETSIGINFO => self.handle_ptrace_getsiginfo(pid, data),
            crate::abi::PTRACE_SETSIGINFO => self.handle_ptrace_setsiginfo(pid, data),
            crate::abi::PTRACE_GETSIGMASK => self.handle_ptrace_getsigmask(pid, addr, data),
            crate::abi::PTRACE_SETSIGMASK => self.handle_ptrace_setsigmask(pid, addr, data),
            crate::abi::PTRACE_GETEVENTMSG => self.handle_ptrace_geteventmsg(pid, data),
            crate::abi::PTRACE_PEEKUSER => self.handle_ptrace_peekuser(pid, addr, data),
            crate::abi::PTRACE_POKEUSER => self.handle_ptrace_pokeuser(pid, addr, data),
            crate::abi::PTRACE_TRACEME => self.handle_ptrace_traceme(),
            crate::abi::PTRACE_CONT => self.handle_ptrace_resume(pid, data, false),
            crate::abi::PTRACE_SYSCALL => self.handle_ptrace_resume(pid, data, true),
            crate::abi::PTRACE_SYSEMU => self.handle_ptrace_sysemu(pid, data),
            crate::abi::PTRACE_ATTACH
            | crate::abi::PTRACE_SEIZE
            | crate::abi::PTRACE_DETACH
            | crate::abi::PTRACE_POKETEXT
            | crate::abi::PTRACE_POKEDATA => {
                if request == crate::abi::PTRACE_DETACH {
                    snap::prepare_sysemu_detach(&self.process, pid);
                }
                let synthetic_detach_signal = (request == crate::abi::PTRACE_DETACH && data == 0)
                    .then(|| snap::detach_signal(&self.process, pid))
                    .flatten();
                let detach_signal = synthetic_detach_signal.unwrap_or(data);
                hostcalls::ptrace(
                    request as usize,
                    pid as i32,
                    addr as usize,
                    detach_signal as usize,
                )
                .map(|value| {
                    if request == crate::abi::PTRACE_DETACH {
                        if let Some(signal) = synthetic_detach_signal {
                            let _ = hostcalls::kill(pid as i32, signal as i32);
                            let _ = hostcalls::kill(pid as i32, libc::SIGCONT);
                        }
                    }
                    if matches!(
                        request,
                        crate::abi::PTRACE_ATTACH | crate::abi::PTRACE_SEIZE
                    ) {
                        snap::mark_attached(&self.process, pid);
                    } else if request == crate::abi::PTRACE_DETACH {
                        snap::mark_detached(&self.process, pid);
                    }
                    value as u64
                })
            }
            _ => hostcalls::ptrace(request as usize, pid as i32, addr as usize, data as usize)
                .map(|value| value as u64),
        }
    }

    fn handle_ptrace_traceme(&self) -> Result<u64, i32> {
        let pid = hostcalls::getpid();
        snap::enable_traceme(&self.process, pid);
        hostcalls::ptrace(crate::abi::PTRACE_TRACEME as usize, 0, 0, 0).map(|value| value as u64)
    }

    fn handle_ptrace_getregset(&self, pid: u64, addr: u64, data: u64) -> Result<u64, i32> {
        if addr != crate::abi::NT_PRSTATUS {
            return Err(ERRNO_EPERM);
        }
        let Some(regs) = snap::read_regs(&self.process, pid) else {
            return hostcalls::ptrace(
                crate::abi::PTRACE_GETREGSET as usize,
                pid as i32,
                addr as usize,
                data as usize,
            )
            .map(|value| value as u64);
        };

        let mut iov = read_guest_pod::<GuestIovec64>(&self.process, data)?;
        let regs_len = size_of::<snap::X64UserRegs>() as u64;
        let write_len = iov.iov_len.min(regs_len);
        let bytes = unsafe {
            slice::from_raw_parts(
                (&regs as *const snap::X64UserRegs).cast::<u8>(),
                write_len as usize,
            )
        };
        self.process
            .write_memory(iov.iov_base, bytes)
            .map_err(map_memory_error_for_guest)?;
        iov.iov_len = regs_len;
        write_guest_pod(&self.process, data, &iov)?;
        Ok(0)
    }

    fn handle_ptrace_getregs(
        &self,
        guest_mode: GuestMode,
        pid: u64,
        data: u64,
    ) -> Result<u64, i32> {
        match guest_mode {
            GuestMode::X86 => {
                let regs = snap::read_regs(&self.process, pid)
                    .filter(|regs| !x64_user_regs_empty(regs))
                    .map(x86_user_regs_from_x64)
                    .unwrap_or_else(default_x86_user_regs);
                write_guest_pod(&self.process, data, &regs)?;
            }
            GuestMode::X86_64 => {
                let regs = snap::read_regs(&self.process, pid)
                    .filter(|regs| !x64_user_regs_empty(regs))
                    .unwrap_or_else(default_x64_user_regs);
                write_guest_pod(&self.process, data, &regs)?;
            }
        }
        Ok(0)
    }

    fn handle_ptrace_setregset(&self, pid: u64, addr: u64, data: u64) -> Result<u64, i32> {
        if addr != crate::abi::NT_PRSTATUS {
            return Err(ERRNO_EPERM);
        }

        let iov = read_guest_pod::<GuestIovec64>(&self.process, data)?;
        if iov.iov_len < size_of::<snap::X64UserRegs>() as u64 {
            return Err(ERRNO_EINVAL);
        }

        let mut regs = snap::read_regs(&self.process, pid).unwrap_or_default();
        let bytes = unsafe {
            slice::from_raw_parts_mut(
                (&mut regs as *mut snap::X64UserRegs).cast::<u8>(),
                size_of::<snap::X64UserRegs>(),
            )
        };
        self.process
            .read_memory(iov.iov_base, bytes)
            .map_err(map_frontend_memory_error)?;
        if snap::set_regs(&self.process, pid, &regs) {
            Ok(0)
        } else {
            hostcalls::ptrace(
                crate::abi::PTRACE_SETREGSET as usize,
                pid as i32,
                addr as usize,
                data as usize,
            )
            .map(|value| value as u64)
        }
    }

    fn handle_ptrace_setregs(
        &self,
        guest_mode: GuestMode,
        pid: u64,
        data: u64,
    ) -> Result<u64, i32> {
        let regs = match guest_mode {
            GuestMode::X86 => {
                let regs = read_guest_pod::<snap::X86UserRegs>(&self.process, data)?;
                x64_user_regs_from_x86(
                    snap::read_regs(&self.process, pid).unwrap_or_default(),
                    regs,
                )
            }
            GuestMode::X86_64 => read_guest_pod::<snap::X64UserRegs>(&self.process, data)?,
        };
        if snap::set_regs(&self.process, pid, &regs) {
            Ok(0)
        } else {
            hostcalls::ptrace(
                crate::abi::PTRACE_SETREGS as usize,
                pid as i32,
                0,
                data as usize,
            )
            .map(|value| value as u64)
        }
    }

    fn handle_ptrace_setoptions(&self, pid: u64, data: u64) -> Result<u64, i32> {
        hostcalls::ptrace(
            crate::abi::PTRACE_SETOPTIONS as usize,
            pid as i32,
            0,
            data as usize,
        )?;
        snap::set_ptrace_options(&self.process, pid, data);
        Ok(0)
    }

    fn handle_ptrace_getsiginfo(&self, pid: u64, data: u64) -> Result<u64, i32> {
        if let Some(stop) = snap::read_stop(&self.process, pid) {
            if matches!(stop.kind, 2 | 3) {
                write_guest_pod(&self.process, data, &stop.siginfo)?;
                return Ok(0);
            }
        }
        let mut siginfo = MaybeUninit::<libc::siginfo_t>::zeroed();
        hostcalls::ptrace(
            crate::abi::PTRACE_GETSIGINFO as usize,
            pid as i32,
            0,
            siginfo.as_mut_ptr() as usize,
        )?;
        write_guest_pod(
            &self.process,
            data,
            &guest_siginfo_from_host(unsafe { siginfo.assume_init() }),
        )?;
        Ok(0)
    }

    fn handle_ptrace_setsiginfo(&self, pid: u64, data: u64) -> Result<u64, i32> {
        let guest = read_guest_pod::<GuestSigInfo>(&self.process, data)?;
        let mut host = host_siginfo_from_guest(&guest);
        hostcalls::ptrace(
            crate::abi::PTRACE_SETSIGINFO as usize,
            pid as i32,
            0,
            (&mut host as *mut libc::siginfo_t) as usize,
        )?;
        Ok(0)
    }

    fn handle_ptrace_getsigmask(&self, pid: u64, addr: u64, data: u64) -> Result<u64, i32> {
        let mut mask = 0_u64;
        hostcalls::ptrace(
            crate::abi::PTRACE_GETSIGMASK as usize,
            pid as i32,
            addr as usize,
            (&mut mask as *mut u64) as usize,
        )?;
        write_guest_pod(&self.process, data, &mask)?;
        Ok(0)
    }

    fn handle_ptrace_setsigmask(&self, pid: u64, addr: u64, data: u64) -> Result<u64, i32> {
        let mask = read_guest_pod::<u64>(&self.process, data)?;
        hostcalls::ptrace(
            crate::abi::PTRACE_SETSIGMASK as usize,
            pid as i32,
            addr as usize,
            (&mask as *const u64) as usize,
        )?;
        Ok(0)
    }

    fn handle_ptrace_geteventmsg(&self, pid: u64, data: u64) -> Result<u64, i32> {
        let mut eventmsg = 0_u64;
        hostcalls::ptrace(
            crate::abi::PTRACE_GETEVENTMSG as usize,
            pid as i32,
            0,
            (&mut eventmsg as *mut u64) as usize,
        )?;
        if eventmsg != 0 {
            if let Some(options) = snap::ptrace_options(&self.process, pid) {
                let _ = hostcalls::ptrace(
                    crate::abi::PTRACE_SETOPTIONS as usize,
                    eventmsg as i32,
                    0,
                    options as usize,
                );
                snap::set_ptrace_options(&self.process, eventmsg, options);
            }
        }
        write_guest_pod(&self.process, data, &eventmsg)?;
        Ok(0)
    }

    fn handle_ptrace_peekuser(&self, pid: u64, addr: u64, data: u64) -> Result<u64, i32> {
        let Some(mut regs) = snap::read_regs(&self.process, pid) else {
            let offset = usize::try_from(addr).map_err(|_| abi::EIO)?;
            let default = default_x64_user_regs();
            let bytes = unsafe {
                slice::from_raw_parts(
                    (&default as *const snap::X64UserRegs).cast::<u8>(),
                    size_of::<snap::X64UserRegs>(),
                )
            };
            let field = bytes
                .get(offset..offset.saturating_add(size_of::<u64>()))
                .ok_or(abi::EIO)?;
            let mut raw = [0_u8; size_of::<u64>()];
            raw.copy_from_slice(field);
            let value = u64::from_le_bytes(raw);
            if data != 0 {
                write_guest_pod(&self.process, data, &value)?;
                return Ok(0);
            }
            return Ok(value);
        };
        if regs.cs == 0 && regs.ss == 0 && regs.rip == 0 && regs.rsp == 0 {
            regs = default_x64_user_regs();
        }
        let offset = usize::try_from(addr).map_err(|_| abi::EIO)?;
        if offset == core::mem::offset_of!(snap::X64UserRegs, cs) {
            let value = match regs.cs {
                0 | 0xffff_ffff_ffff_ffff => default_x64_user_regs().cs,
                value if value > 0xffff => default_x64_user_regs().cs,
                value => value,
            };
            if data != 0 {
                write_guest_pod(&self.process, data, &value)?;
                return Ok(0);
            }
            return Ok(value);
        }
        if offset == core::mem::offset_of!(snap::X64UserRegs, ss) {
            let value = match regs.ss {
                0 | 0xffff_ffff_ffff_ffff => default_x64_user_regs().ss,
                value if value > 0xffff => default_x64_user_regs().ss,
                value => value,
            };
            if data != 0 {
                write_guest_pod(&self.process, data, &value)?;
                return Ok(0);
            }
            return Ok(value);
        }
        if offset == core::mem::offset_of!(snap::X64UserRegs, orig_rax) {
            if data != 0 {
                write_guest_pod(&self.process, data, &regs.orig_rax)?;
                return Ok(0);
            }
            return Ok(regs.orig_rax);
        }
        if offset == core::mem::offset_of!(snap::X64UserRegs, rax) {
            if data != 0 {
                write_guest_pod(&self.process, data, &regs.rax)?;
                return Ok(0);
            }
            return Ok(regs.rax);
        }
        let bytes = unsafe {
            slice::from_raw_parts(
                (&regs as *const snap::X64UserRegs).cast::<u8>(),
                size_of::<snap::X64UserRegs>(),
            )
        };
        let field = bytes
            .get(offset..offset.saturating_add(size_of::<u64>()))
            .ok_or(abi::EIO)?;
        let mut raw = [0_u8; size_of::<u64>()];
        raw.copy_from_slice(field);
        let value = u64::from_le_bytes(raw);
        if data != 0 {
            write_guest_pod(&self.process, data, &value)?;
            return Ok(0);
        }
        Ok(value)
    }

    fn handle_ptrace_pokeuser(&self, pid: u64, addr: u64, data: u64) -> Result<u64, i32> {
        let Some(mut regs) = snap::read_regs(&self.process, pid) else {
            return hostcalls::ptrace(
                crate::abi::PTRACE_POKEUSER as usize,
                pid as i32,
                addr as usize,
                data as usize,
            )
            .map(|value| value as u64);
        };
        let offset = usize::try_from(addr).map_err(|_| abi::EIO)?;
        let bytes = unsafe {
            slice::from_raw_parts_mut(
                (&mut regs as *mut snap::X64UserRegs).cast::<u8>(),
                size_of::<snap::X64UserRegs>(),
            )
        };
        let field = bytes
            .get_mut(offset..offset.saturating_add(size_of::<u64>()))
            .ok_or(abi::EIO)?;
        field.copy_from_slice(&data.to_le_bytes());
        if snap::set_regs(&self.process, pid, &regs) {
            Ok(0)
        } else {
            hostcalls::ptrace(
                crate::abi::PTRACE_POKEUSER as usize,
                pid as i32,
                addr as usize,
                data as usize,
            )
            .map(|value| value as u64)
        }
    }

    fn handle_ptrace_resume(&self, pid: u64, data: u64, syscall_stop: bool) -> Result<u64, i32> {
        let synthetic = if syscall_stop {
            snap::request_resume_syscall(&self.process, pid)
        } else {
            snap::request_resume_continue(&self.process, pid)
        };
        let host_request = crate::abi::PTRACE_CONT as usize;
        if synthetic {
            hostcalls::ptrace(host_request, pid as i32, 0, data as usize).map(|value| value as u64)
        } else {
            let request = if syscall_stop {
                crate::abi::PTRACE_SYSCALL
            } else {
                crate::abi::PTRACE_CONT
            };
            hostcalls::ptrace(request as usize, pid as i32, 0, data as usize)
                .map(|value| value as u64)
        }
    }

    fn handle_ptrace_sysemu(&self, pid: u64, data: u64) -> Result<u64, i32> {
        let synthetic = snap::request_resume_sysemu(&self.process, pid);
        let host_request = crate::abi::PTRACE_CONT as usize;
        if synthetic {
            hostcalls::ptrace(host_request, pid as i32, 0, data as usize).map(|value| value as u64)
        } else {
            hostcalls::ptrace(
                crate::abi::PTRACE_SYSEMU as usize,
                pid as i32,
                0,
                data as usize,
            )
            .map(|value| value as u64)
        }
    }

    fn handle_capget(&self, header_addr: u64, data_addr: u64) -> Result<(), i32> {
        let mut header = read_guest_pod::<GuestCapabilityHeader>(&self.process, header_addr)?;
        let mut data = [GuestCapabilityData::default(); GUEST_CAPABILITY_DATA_MAX];
        let data_ptr = if data_addr == 0 {
            core::ptr::null_mut()
        } else {
            data.as_mut_ptr()
        };
        let result = hostcalls::capget(&mut header, data_ptr);
        write_guest_pod(&self.process, header_addr, &header)?;
        result?;

        if data_addr != 0 {
            let data_len = capability_data_count(header.version) * size_of::<GuestCapabilityData>();
            let bytes = unsafe {
                // SAFETY: `data` is a fixed-size POD array and we only expose the initialized prefix.
                slice::from_raw_parts(data.as_ptr().cast::<u8>(), data_len)
            };
            self.process
                .write_memory(data_addr, bytes)
                .map_err(map_memory_error_for_guest)?;
        }

        Ok(())
    }

    fn handle_capset(&self, header_addr: u64, data_addr: u64) -> Result<(), i32> {
        let header = read_guest_pod::<GuestCapabilityHeader>(&self.process, header_addr)?;
        if data_addr == 0 {
            return Err(ERRNO_EFAULT);
        }

        let data_len = capability_data_count(header.version) * size_of::<GuestCapabilityData>();
        let mut data = [GuestCapabilityData::default(); GUEST_CAPABILITY_DATA_MAX];
        let bytes = unsafe {
            // SAFETY: `data` is a fixed-size POD array and we expose only the initialized prefix.
            slice::from_raw_parts_mut(data.as_mut_ptr().cast::<u8>(), data_len)
        };
        self.process
            .read_memory(data_addr, bytes)
            .map_err(map_frontend_memory_error)?;
        hostcalls::capset(&header, data.as_ptr())
    }

    fn handle_umask(&self, mask: u64) -> u32 {
        hostcalls::umask(mask as u32)
    }

    fn handle_getrandom(&self, guest_addr: u64, guest_len: u64, flags: u64) -> Result<usize, i32> {
        if flags & !X64_GETRANDOM_SUPPORTED_FLAGS != 0 {
            return Err(ERRNO_EOPNOTSUPP);
        }

        self.fill_guest_output_buffer(guest_addr, guest_len, |buffer| {
            hostcalls::getrandom(buffer, flags as u32)
        })
    }

    fn handle_statx(
        &self,
        dirfd: i32,
        path_addr: u64,
        flags: i32,
        mask: u32,
        statx_addr: u64,
    ) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        let mut statx = MaybeUninit::<HostStatx>::uninit();
        hostcalls::statx(dirfd, &path, flags, mask, statx.as_mut_ptr())?;
        let bytes =
            unsafe { slice::from_raw_parts(statx.as_ptr().cast::<u8>(), size_of::<HostStatx>()) };
        self.process
            .write_memory(statx_addr, bytes)
            .map_err(map_memory_error_for_guest)
    }

    fn handle_prlimit64(
        &self,
        pid: i32,
        resource: u32,
        new_addr: u64,
        old_addr: u64,
    ) -> Result<(), i32> {
        let new_limit = if new_addr == 0 {
            None
        } else {
            let guest = read_guest_pod::<GuestRlimit64>(&self.process, new_addr)?;
            Some(HostRlimit {
                rlim_cur: guest.current,
                rlim_max: guest.maximum,
            })
        };

        let mut old_limit = HostRlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        self.process.prlimit64(
            pid,
            resource,
            new_limit,
            (old_addr != 0).then_some(&mut old_limit),
        )?;

        if old_addr != 0 {
            let guest_old = GuestRlimit64::from_host(old_limit);
            write_guest_pod(&self.process, old_addr, &guest_old)?;
        }

        Ok(())
    }

    fn with_guest_in_ptr<T, F>(&self, guest_addr: u64, guest_len: u64, consume: F) -> Result<T, i32>
    where
        F: FnOnce(*const c_void, u32) -> Result<T, i32>,
    {
        if guest_len == 0 {
            return consume(ptr::null(), 0);
        }

        self.with_guest_input_buffer(guest_addr, guest_len, |buffer| {
            let len = u32::try_from(buffer.len()).map_err(|_| ERRNO_EINVAL)?;
            consume(buffer.as_ptr().cast(), len)
        })
    }

    fn with_guest_out_len_buf<T, F>(
        &self,
        guest_addr: u64,
        guest_len_addr: u64,
        fill: F,
    ) -> Result<T, i32>
    where
        F: FnOnce(*mut c_void, *mut i32) -> Result<T, i32>,
    {
        if guest_addr == 0 && guest_len_addr == 0 {
            return fill(ptr::null_mut(), ptr::null_mut());
        }
        if guest_len_addr == 0 {
            return Err(ERRNO_EFAULT);
        }

        // The raw Linux socket syscalls take an `int __user *` length pointer.
        // Negative guest lengths must fail with EINVAL before any address-range checks.
        let mut host_len = read_guest_pod::<i32>(&self.process, guest_len_addr)?;
        if host_len < 0 {
            return Err(ERRNO_EINVAL);
        }
        if guest_addr == 0 || host_len == 0 {
            let result = fill(ptr::null_mut(), &mut host_len)?;
            write_guest_pod(&self.process, guest_len_addr, &host_len)?;
            return Ok(result);
        }

        let guest_len = host_len as u64;
        if let Some(host_addr) =
            host_output_address_for_guest_range(&self.process, guest_addr, guest_len)?
        {
            let result = fill(host_addr as *mut c_void, &mut host_len)?;
            write_guest_pod(&self.process, guest_len_addr, &host_len)?;
            return Ok(result);
        }

        self.ensure_guest_output_range(guest_addr, guest_len)?;
        let mut buffer = vec![0_u8; host_len as usize];
        let result = fill(buffer.as_mut_ptr().cast(), &mut host_len)?;
        let copy_len = buffer.len().min(host_len as usize);
        self.process
            .write_memory(guest_addr, &buffer[..copy_len])
            .map_err(map_memory_error_for_guest)?;
        write_guest_pod(&self.process, guest_len_addr, &host_len)?;
        Ok(result)
    }

    fn with_guest_input_buffer<T, F>(
        &self,
        guest_addr: u64,
        guest_len: u64,
        consume: F,
    ) -> Result<T, i32>
    where
        F: FnOnce(&[u8]) -> Result<T, i32>,
    {
        let len = guest_len_usize(guest_len)?;
        if len == 0 {
            return consume(&[]);
        }

        if let Some(host_addr) = self
            .process
            .host_address_for_guest_range(guest_addr, guest_len)
        {
            let slice = unsafe {
                // SAFETY: the process confirmed the guest range is fully backed by one contiguous host mapping.
                slice::from_raw_parts(host_addr as *const u8, len)
            };
            return consume(slice);
        }

        let mut buffer = vec![0_u8; len];
        self.process
            .read_memory(guest_addr, &mut buffer)
            .map_err(map_frontend_memory_error)?;
        consume(&buffer)
    }

    fn with_guest_inout_buffer<T, F>(
        &self,
        guest_addr: u64,
        guest_len: u64,
        consume: F,
    ) -> Result<T, i32>
    where
        F: FnOnce(&mut [u8]) -> Result<T, i32>,
    {
        let len = guest_len_usize(guest_len)?;
        if len == 0 {
            return consume(&mut []);
        }

        if let Some(host_addr) =
            host_output_address_for_guest_range(&self.process, guest_addr, guest_len)?
        {
            let slice = unsafe { slice::from_raw_parts_mut(host_addr as *mut u8, len) };
            return consume(slice);
        }

        self.ensure_guest_output_range(guest_addr, guest_len)?;
        let mut buffer = vec![0_u8; len];
        self.process
            .read_memory(guest_addr, &mut buffer)
            .map_err(map_frontend_memory_error)?;
        let result = consume(&mut buffer)?;
        self.process
            .write_memory(guest_addr, &buffer)
            .map_err(map_memory_error_for_guest)?;
        Ok(result)
    }

    fn read_guest_optional_bytes(&self, guest_addr: u64, guest_len: u64) -> Result<Vec<u8>, i32> {
        if guest_addr == 0 || guest_len == 0 {
            return Ok(Vec::new());
        }
        self.with_guest_input_buffer(guest_addr, guest_len, |buffer| Ok(buffer.to_vec()))
    }

    fn with_guest_out_pod<T, R, F>(&self, guest_addr: u64, fill: F) -> Result<R, i32>
    where
        T: Copy,
        F: FnOnce(*mut T) -> Result<R, i32>,
    {
        if guest_addr == 0 {
            return fill(ptr::null_mut());
        }

        let guest_len = size_of::<T>() as u64;
        if let Some(host_addr) =
            host_output_address_for_guest_range(&self.process, guest_addr, guest_len)?
        {
            return fill(host_addr as *mut T);
        }

        self.ensure_guest_output_range(guest_addr, guest_len)?;
        let mut value = MaybeUninit::<T>::zeroed();
        let result = fill(value.as_mut_ptr())?;
        let value = unsafe {
            // SAFETY: a successful host syscall filled the output object.
            value.assume_init()
        };
        write_guest_pod(&self.process, guest_addr, &value)?;
        Ok(result)
    }

    fn with_guest_optional_inout_pod<T, R, F>(&self, guest_addr: u64, edit: F) -> Result<R, i32>
    where
        T: Copy,
        F: FnOnce(*mut T) -> Result<R, i32>,
    {
        if guest_addr == 0 {
            return edit(ptr::null_mut());
        }

        let guest_len = size_of::<T>() as u64;
        if let Some(host_addr) =
            host_output_address_for_guest_range(&self.process, guest_addr, guest_len)?
        {
            return edit(host_addr as *mut T);
        }

        let mut value = read_guest_pod::<T>(&self.process, guest_addr)?;
        let result = edit(&mut value as *mut T)?;
        write_guest_pod(&self.process, guest_addr, &value)?;
        Ok(result)
    }

    fn with_guest_input_iovecs<T, F>(
        &self,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        consume: F,
    ) -> Result<T, i32>
    where
        F: FnOnce(&[HostIovec]) -> Result<T, i32>,
    {
        self.with_guest_input_iovecs_as::<GuestIovec64, _, _>(
            guest_iov_addr,
            guest_iov_count,
            consume,
        )
    }

    fn with_guest_input_iovecs32<T, F>(
        &self,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        consume: F,
    ) -> Result<T, i32>
    where
        F: FnOnce(&[HostIovec]) -> Result<T, i32>,
    {
        self.with_guest_input_iovecs_as::<GuestIovec32, _, _>(
            guest_iov_addr,
            guest_iov_count,
            consume,
        )
    }

    fn with_guest_input_iovecs_as<Iov, T, F>(
        &self,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        consume: F,
    ) -> Result<T, i32>
    where
        Iov: GuestIovec + Copy,
        F: FnOnce(&[HostIovec]) -> Result<T, i32>,
    {
        let iovecs = GuestInputIovecs::<Iov>::new(&self.process, guest_iov_addr, guest_iov_count)?;
        consume(&iovecs.host_iovecs)
    }

    fn fill_guest_output_buffer<F>(
        &self,
        guest_addr: u64,
        guest_len: u64,
        fill: F,
    ) -> Result<usize, i32>
    where
        F: FnOnce(&mut [u8]) -> Result<usize, i32>,
    {
        let len = guest_len_usize(guest_len)?;
        if len == 0 {
            return Ok(0);
        }

        if let Some(host_addr) =
            host_output_address_for_guest_range(&self.process, guest_addr, guest_len)?
        {
            let slice = unsafe {
                // SAFETY: the process confirmed the guest range is fully backed by one contiguous host mapping.
                slice::from_raw_parts_mut(host_addr as *mut u8, len)
            };
            return fill(slice);
        }

        self.ensure_guest_output_range(guest_addr, guest_len)?;
        let mut buffer = vec![0_u8; len];
        let count = fill(&mut buffer)?;
        self.process
            .write_memory(guest_addr, &buffer[..count])
            .map_err(map_memory_error_for_guest)?;
        Ok(count)
    }

    fn fill_guest_output_prefix_buffer<F>(
        &self,
        guest_addr: u64,
        guest_len: u64,
        fill: F,
    ) -> Result<usize, i32>
    where
        F: FnOnce(&mut [u8]) -> Result<usize, i32>,
    {
        let len = self.guest_writable_prefix_len(guest_addr, guest_len)?;
        if len == 0 {
            return Ok(0);
        }

        if let Some(host_addr) =
            host_output_address_for_guest_range(&self.process, guest_addr, len as u64)?
        {
            let slice = unsafe {
                // SAFETY: the process confirmed the guest prefix is fully backed by one contiguous host mapping.
                slice::from_raw_parts_mut(host_addr as *mut u8, len)
            };
            return fill(slice);
        }

        let mut buffer = vec![0_u8; len];
        let count = fill(&mut buffer)?;
        self.process
            .write_memory(guest_addr, &buffer[..count])
            .map_err(map_memory_error_for_guest)?;
        Ok(count)
    }

    fn fill_guest_output_iovecs<F>(
        &self,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        fill: F,
    ) -> Result<usize, i32>
    where
        F: FnOnce(&mut [HostIovec]) -> Result<usize, i32>,
    {
        self.fill_guest_output_iovecs_as::<GuestIovec64, _>(guest_iov_addr, guest_iov_count, fill)
    }

    fn fill_guest_output_iovecs32<F>(
        &self,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        fill: F,
    ) -> Result<usize, i32>
    where
        F: FnOnce(&mut [HostIovec]) -> Result<usize, i32>,
    {
        self.fill_guest_output_iovecs_as::<GuestIovec32, _>(guest_iov_addr, guest_iov_count, fill)
    }

    fn fill_guest_output_iovecs_as<Iov, F>(
        &self,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        fill: F,
    ) -> Result<usize, i32>
    where
        Iov: GuestIovec + Copy,
        F: FnOnce(&mut [HostIovec]) -> Result<usize, i32>,
    {
        let mut iovecs =
            GuestOutputIovecs::<Iov>::new(&self.process, guest_iov_addr, guest_iov_count)?;
        let count = fill(&mut iovecs.host_iovecs)?;
        iovecs.commit(&self.process, count)?;
        Ok(count)
    }

    fn ensure_guest_output_range(&self, guest_addr: u64, guest_len: u64) -> Result<(), i32> {
        guest_range_has_perms(&self.process, guest_addr, guest_len, MappingPerms::WRITE)
            .then_some(())
            .ok_or(ERRNO_EFAULT)
    }

    fn guest_writable_prefix_len(&self, guest_addr: u64, guest_len: u64) -> Result<usize, i32> {
        let requested = guest_len_usize(guest_len)?;
        if requested == 0 {
            return Ok(0);
        }

        let guest_end = guest_addr.checked_add(guest_len).ok_or(ERRNO_EINVAL)?;
        let mut cursor = guest_addr;
        let mut prefix = 0_u64;

        for region in self.process.regions() {
            if region.guest_end <= cursor {
                continue;
            }
            if region.guest_start > cursor || !region.perms.contains(MappingPerms::WRITE) {
                break;
            }

            let chunk_end = guest_end.min(region.guest_end);
            prefix = prefix.checked_add(chunk_end - cursor).ok_or(ERRNO_EINVAL)?;
            cursor = chunk_end;
            if cursor == guest_end {
                break;
            }
        }

        if prefix == 0 {
            return Err(ERRNO_EFAULT);
        }
        usize::try_from(prefix).map_err(|_| ERRNO_EINVAL)
    }

    fn with_guest_ioctl_buffer<T, F>(
        &self,
        guest_addr: u64,
        descriptor: IoctlDescriptor,
        issue: F,
    ) -> Result<T, i32>
    where
        F: FnOnce(*mut c_void) -> Result<T, i32>,
    {
        if guest_addr == 0 {
            return issue(core::ptr::null_mut());
        }

        let guest_len = descriptor.size as u64;
        if let Some(host_addr) = self
            .process
            .host_address_for_guest_range(guest_addr, guest_len)
        {
            return issue(host_addr as usize as *mut c_void);
        }

        let mut buffer = vec![0_u8; descriptor.size];
        if descriptor.copy_in {
            self.process
                .read_memory(guest_addr, &mut buffer)
                .map_err(map_frontend_memory_error)?;
        }

        let result = issue(buffer.as_mut_ptr().cast())?;
        if descriptor.copy_out {
            self.process
                .write_memory(guest_addr, &buffer)
                .map_err(map_memory_error_for_guest)?;
        }
        Ok(result)
    }

    fn write_guest_output_prefix(
        &self,
        guest_addr: u64,
        guest_len: u64,
        bytes: &[u8],
    ) -> Result<usize, i32> {
        let len = guest_len_usize(guest_len)?;
        let count = bytes.len().min(len);
        self.process
            .write_memory(guest_addr, &bytes[..count])
            .map_err(map_memory_error_for_guest)?;
        Ok(count)
    }
}

fn checked_epoll_count(count: i32, maxevents: usize) -> Result<usize, i32> {
    let count = usize::try_from(count).map_err(|_| ERRNO_EINVAL)?;
    if count > maxevents {
        return Err(ERRNO_EINVAL);
    }
    Ok(count)
}

fn ensure_guest_iov_base(_process: &LinuxProcess, guest_addr: u64) -> Result<(), i32> {
    if guest_addr < TASK_SIZE_X64 {
        Ok(())
    } else {
        Err(ERRNO_EFAULT)
    }
}

fn read_guest_iovecs_as<Iov: Copy>(
    process: &LinuxProcess,
    guest_iov_addr: u64,
    guest_iov_count: u64,
) -> Result<Vec<Iov>, i32> {
    let count = guest_iov_count_usize(guest_iov_count)?;
    let mut iovecs = Vec::with_capacity(count);
    for index in 0..count {
        let offset = (index as u64)
            .checked_mul(size_of::<Iov>() as u64)
            .ok_or(ERRNO_EINVAL)?;
        iovecs.push(read_guest_pod::<Iov>(
            process,
            guest_iov_addr.checked_add(offset).ok_or(ERRNO_EINVAL)?,
        )?);
    }
    Ok(iovecs)
}

fn guest_path_cstring(process: &LinuxProcess, guest_addr: u64) -> Result<CString, i32> {
    guest_path_cstring_from_bytes(process, read_guest_c_string(process, guest_addr)?)
}

fn guest_path_cstring_from_bytes(process: &LinuxProcess, path: Vec<u8>) -> Result<CString, i32> {
    let path = rewrite_special_guest_path(process, path);
    CString::new(path).map_err(|_| ERRNO_EINVAL)
}

fn rewrite_special_guest_path(process: &LinuxProcess, path: Vec<u8>) -> Vec<u8> {
    if let Some(Ok(program_path)) = procfs::readlink_special_path(process, &path) {
        return program_path;
    }
    process.resolve_guest_linux_path_bytes(&path)
}

fn guest_c_string_array(
    process: &LinuxProcess,
    guest_addr: u64,
    pointers: GuestPointerWidth,
) -> Result<Vec<Vec<u8>>, i32> {
    let mut values = Vec::new();
    if guest_addr == 0 {
        return Ok(values);
    }

    let mut cursor = guest_addr;
    loop {
        let entry = pointers.read(process, cursor)?;
        if entry == 0 {
            return Ok(values);
        }
        values.push(read_guest_c_string(process, entry)?);
        cursor = cursor.saturating_add(pointers.stride());
    }
}

fn bytes_to_c_strings(values: Vec<Vec<u8>>) -> Result<Vec<CString>, i32> {
    values
        .into_iter()
        .map(|value| CString::new(value).map_err(|_| ERRNO_EINVAL))
        .collect()
}

fn filter_loader_private_env(values: &[Vec<u8>]) -> Vec<Vec<u8>> {
    values
        .iter()
        .filter(|entry| !entry.starts_with(b"CROSS86_GDB_ONCE="))
        .cloned()
        .collect()
}

fn compose_exec_env(loader_env: &[Vec<u8>], guest_envp: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut values = Vec::with_capacity(loader_env.len() + guest_envp.len());
    values.extend(loader_env.iter().cloned());
    values.extend(filter_loader_private_env(guest_envp));
    values
}

fn guest_path_override_env(path: &[u8]) -> Result<CString, i32> {
    let mut value = Vec::with_capacity(path.len() + 19);
    value.extend_from_slice(b"CROSS86_GUEST_PATH=");
    value.extend_from_slice(path);
    CString::new(value).map_err(|_| ERRNO_EINVAL)
}

fn guest_exec_path_override_env(path: &[u8]) -> Result<CString, i32> {
    let mut value = Vec::with_capacity(path.len() + 24);
    value.extend_from_slice(b"CROSS86_GUEST_EXEC_PATH=");
    value.extend_from_slice(path);
    CString::new(value).map_err(|_| ERRNO_EINVAL)
}

fn c_string_ptrs(values: &[CString]) -> Vec<*const c_char> {
    let mut ptrs = Vec::with_capacity(values.len() + 1);
    ptrs.extend(values.iter().map(|value| value.as_ptr()));
    ptrs.push(ptr::null());
    ptrs
}

fn read_guest_c_string(process: &LinuxProcess, guest_addr: u64) -> Result<Vec<u8>, i32> {
    if guest_addr == 0 {
        return Err(ERRNO_EFAULT);
    }

    // Read in bounded chunks so strings near the end of a mapping don't spuriously
    // fail with EFAULT from an over-read into the next unmapped page.
    const CHUNK: usize = 128;
    let mut bytes = Vec::with_capacity(CHUNK);
    let mut cursor = guest_addr;
    while bytes.len() < GUEST_PATH_MAX {
        let remaining = GUEST_PATH_MAX - bytes.len();
        let chunk =
            guest_c_string_chunk(process, cursor, remaining.min(CHUNK)).ok_or(ERRNO_EFAULT)?;
        let read_len = chunk.len();
        if let Some(nul_pos) = chunk.iter().position(|&b| b == 0) {
            bytes.extend_from_slice(&chunk[..nul_pos]);
            return Ok(bytes);
        }
        bytes.extend_from_slice(chunk);
        cursor = cursor
            .checked_add(read_len as u64)
            .ok_or(ERRNO_ENAMETOOLONG)?;
    }

    Err(ERRNO_ENAMETOOLONG)
}

fn guest_c_string_chunk(process: &LinuxProcess, guest_addr: u64, max_len: usize) -> Option<&[u8]> {
    if max_len == 0 {
        return None;
    }

    let mut len = max_len;
    while len != 0 {
        if let Some(host_addr) = process.host_address_for_guest_range(guest_addr, len as u64) {
            return Some(unsafe {
                // SAFETY: host_address_for_guest_range proved the entire guest range
                // has a direct host backing for this process mapping.
                core::slice::from_raw_parts(host_addr as *const u8, len)
            });
        }
        len /= 2;
    }
    None
}

fn read_guest_pod<T: Copy>(process: &LinuxProcess, guest_addr: u64) -> Result<T, i32> {
    let mut value = MaybeUninit::<T>::uninit();
    let buffer = unsafe {
        // SAFETY: `value` is a properly aligned stack allocation and we only expose its byte view.
        slice::from_raw_parts_mut(value.as_mut_ptr().cast::<u8>(), size_of::<T>())
    };
    process
        .read_memory(guest_addr, buffer)
        .map_err(map_frontend_memory_error)?;
    unsafe {
        // SAFETY: the guest memory copy initialized the entire object byte-for-byte.
        Ok(value.assume_init())
    }
}

fn write_guest_pod<T: Copy>(process: &LinuxProcess, guest_addr: u64, value: &T) -> Result<(), i32> {
    let bytes = unsafe {
        // SAFETY: `value` is a valid POD object whose byte representation may be copied out.
        slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>())
    };
    process
        .write_memory(guest_addr, bytes)
        .map_err(map_memory_error_for_guest)
}

fn guest_syscall_ptr_mut<T>(guest_addr: u64) -> *mut T {
    guest_addr as usize as *mut T
}

fn guest_syscall_ptr<T>(guest_addr: u64) -> *const T {
    guest_addr as usize as *const T
}

fn guest_u32_ptr(process: &LinuxProcess, guest_addr: u64) -> Result<*mut u32, i32> {
    if guest_addr == 0 {
        return Ok(ptr::null_mut());
    }
    host_output_address_for_guest_range(process, guest_addr, 4)?
        .map(|addr| addr as usize as *mut u32)
        .ok_or(ERRNO_EFAULT)
}

fn read_guest_fixed_c_string<const N: usize>(
    process: &LinuxProcess,
    guest_addr: u64,
) -> Result<[u8; N], i32> {
    if guest_addr == 0 {
        return Err(ERRNO_EFAULT);
    }
    let mut value = [0_u8; N];
    process
        .read_memory(guest_addr, &mut value)
        .map_err(map_frontend_memory_error)?;
    // Ensure NUL-termination within the buffer.
    if let Some(nul_pos) = value.iter().position(|&b| b == 0) {
        value[nul_pos..].fill(0);
    }
    Ok(value)
}

fn guest_len_usize(guest_len: u64) -> Result<usize, i32> {
    usize::try_from(guest_len).map_err(|_| ERRNO_EINVAL)
}

fn guest_fdset_bytes_len(nfds: i32) -> Result<usize, i32> {
    host_fdset_bytes_len(nfds)
}

fn host_fdset_bytes_len(nfds: i32) -> Result<usize, i32> {
    if nfds < 0 {
        return Err(ERRNO_EINVAL);
    }
    let nfds = nfds as usize;
    if nfds == 0 {
        return Ok(0);
    }
    let bits_per_word = u64::BITS as usize;
    let words = nfds.checked_add(bits_per_word - 1).ok_or(ERRNO_EINVAL)? / bits_per_word;
    words.checked_mul(size_of::<u64>()).ok_or(ERRNO_EINVAL)
}

fn guest_fdset_bytes_len32(nfds: i32) -> Result<usize, i32> {
    if nfds < 0 {
        return Err(ERRNO_EINVAL);
    }
    let nfds = nfds as usize;
    if nfds == 0 {
        return Ok(0);
    }
    let bits_per_word = u32::BITS as usize;
    let words = nfds.checked_add(bits_per_word - 1).ok_or(ERRNO_EINVAL)? / bits_per_word;
    words.checked_mul(size_of::<u32>()).ok_or(ERRNO_EINVAL)
}

fn rewrite_linux_dirents(buffer: &mut [u8]) -> Result<(), i32> {
    let mut offset = 0_usize;
    while offset < buffer.len() {
        let remaining = &mut buffer[offset..];
        if remaining.len() < HOST_LINUX_DIRENT64_NAME_OFFSET {
            return Err(ERRNO_EINVAL);
        }

        let reclen_bytes: [u8; 2] = remaining[HOST_LINUX_DIRENT64_RECLEN_OFFSET
            ..HOST_LINUX_DIRENT64_RECLEN_OFFSET + size_of::<u16>()]
            .try_into()
            .map_err(|_| ERRNO_EINVAL)?;
        let reclen = u16::from_le_bytes(reclen_bytes) as usize;
        if reclen < HOST_LINUX_DIRENT64_NAME_OFFSET || reclen > remaining.len() {
            return Err(ERRNO_EINVAL);
        }

        let d_type = remaining[HOST_LINUX_DIRENT64_TYPE_OFFSET];
        remaining.copy_within(
            HOST_LINUX_DIRENT64_NAME_OFFSET..reclen,
            GUEST_LINUX_DIRENT64_NAME_OFFSET,
        );
        remaining[reclen - 1] = d_type;
        offset += reclen;
    }
    Ok(())
}

fn rewrite_linux_dirents32(buffer: &mut [u8], count: usize) -> Result<usize, i32> {
    let mut src = 0_usize;
    let mut dst = 0_usize;
    while src < count {
        let remaining = &buffer[src..count];
        if remaining.len() < HOST_LINUX_DIRENT64_NAME_OFFSET {
            return Err(ERRNO_EINVAL);
        }

        let host_reclen = read_u16_at(remaining, HOST_LINUX_DIRENT64_RECLEN_OFFSET)? as usize;
        if host_reclen < HOST_LINUX_DIRENT64_NAME_OFFSET || host_reclen > remaining.len() {
            return Err(ERRNO_EINVAL);
        }

        let host_record = &buffer[src..src + host_reclen];
        let name_area = &host_record[HOST_LINUX_DIRENT64_NAME_OFFSET..];
        let name_len = name_area
            .iter()
            .position(|byte| *byte == 0)
            .map(|len| len + 1)
            .ok_or(ERRNO_EINVAL)?;
        let guest_reclen = align_usize(GUEST_LINUX_DIRENT32_NAME_OFFSET + name_len + 1, 4)?;
        if dst.checked_add(guest_reclen).ok_or(ERRNO_EINVAL)? > buffer.len() {
            return Err(ERRNO_EINVAL);
        }
        if guest_reclen > u16::MAX as usize {
            return Err(ERRNO_EINVAL);
        }

        let ino = read_u64_at(host_record, HOST_LINUX_DIRENT64_INO_OFFSET)? as u32;
        let off = read_u64_at(host_record, HOST_LINUX_DIRENT64_OFF_OFFSET)? as u32;
        let d_type = host_record[HOST_LINUX_DIRENT64_TYPE_OFFSET];
        buffer[dst..dst + size_of::<u32>()].copy_from_slice(&ino.to_le_bytes());
        buffer[dst + 4..dst + 8].copy_from_slice(&off.to_le_bytes());
        buffer[dst + GUEST_LINUX_DIRENT32_RECLEN_OFFSET
            ..dst + GUEST_LINUX_DIRENT32_RECLEN_OFFSET + size_of::<u16>()]
            .copy_from_slice(&(guest_reclen as u16).to_le_bytes());
        buffer.copy_within(
            src + HOST_LINUX_DIRENT64_NAME_OFFSET..src + HOST_LINUX_DIRENT64_NAME_OFFSET + name_len,
            dst + GUEST_LINUX_DIRENT32_NAME_OFFSET,
        );
        buffer[dst + GUEST_LINUX_DIRENT32_NAME_OFFSET + name_len..dst + guest_reclen].fill(0);
        buffer[dst + guest_reclen - 1] = d_type;

        src += host_reclen;
        dst += guest_reclen;
    }
    Ok(dst)
}

fn read_u16_at(bytes: &[u8], offset: usize) -> Result<u16, i32> {
    let bytes: [u8; 2] = bytes
        .get(offset..offset + size_of::<u16>())
        .ok_or(ERRNO_EINVAL)?
        .try_into()
        .map_err(|_| ERRNO_EINVAL)?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_u64_at(bytes: &[u8], offset: usize) -> Result<u64, i32> {
    let bytes: [u8; 8] = bytes
        .get(offset..offset + size_of::<u64>())
        .ok_or(ERRNO_EINVAL)?
        .try_into()
        .map_err(|_| ERRNO_EINVAL)?;
    Ok(u64::from_le_bytes(bytes))
}

fn align_usize(value: usize, align: usize) -> Result<usize, i32> {
    if !align.is_power_of_two() {
        return Err(ERRNO_EINVAL);
    }
    value
        .checked_add(align - 1)
        .map(|value| value & !(align - 1))
        .ok_or(ERRNO_EINVAL)
}

fn is_valid_arch_prctl_base(addr: u64) -> bool {
    addr < (1_u64 << 47)
}

fn guest_iov_count_usize(guest_iov_count: u64) -> Result<usize, i32> {
    let count = usize::try_from(guest_iov_count).map_err(|_| ERRNO_EINVAL)?;
    if count > GUEST_IOV_MAX {
        return Err(ERRNO_EINVAL);
    }
    Ok(count)
}

fn host_iov_count_i32(guest_iov_count: u64) -> Result<i32, i32> {
    i32::try_from(guest_iov_count_usize(guest_iov_count)?).map_err(|_| ERRNO_EINVAL)
}

fn join_x64_offset(low: u64, high: u64) -> i64 {
    (((high & 0xffff_ffff) << 32) | (low & 0xffff_ffff)) as i64
}

fn join_x64_preadv_offset(low: u64, high: u64, preserve_negative_low: bool) -> i64 {
    if preserve_negative_low && high == 0 && (low as i64) < 0 {
        low as i64
    } else {
        join_x64_offset(low, high)
    }
}

fn capability_data_count(version: u32) -> usize {
    match version {
        crate::abi::LINUX_CAPABILITY_VERSION_1 => 1,
        crate::abi::LINUX_CAPABILITY_VERSION_2 | crate::abi::LINUX_CAPABILITY_VERSION_3 => 2,
        _ => GUEST_CAPABILITY_DATA_MAX,
    }
}

trait GuestSyscallValue: Copy {
    fn into_guest_value(self) -> u64;
}

macro_rules! impl_guest_syscall_value {
    ($($ty:ty => $body:expr),* $(,)?) => {
        $(
            impl GuestSyscallValue for $ty {
                fn into_guest_value(self) -> u64 {
                    $body(self)
                }
            }
        )*
    };
}

impl_guest_syscall_value! {
    () => |_| 0,
    BrkResult => |value: BrkResult| value.current,
    u32 => |value: u32| value as u64,
    u64 => |value: u64| value,
    usize => |value: usize| value as u64,
    i64 => |value: i64| value as u64,
    i32 => |value: i32| value as u64,
}

fn write_guest_value<T: GuestSyscallValue>(guest: &mut GuestContext, value: T) {
    guest.gpr[Gpr::Rax.index()] = value.into_guest_value();
}

fn write_guest_result<T: GuestSyscallValue>(guest: &mut GuestContext, result: Result<T, i32>) {
    guest.gpr[Gpr::Rax.index()] = match result {
        Ok(value) => value.into_guest_value(),
        Err(errno) => errno_result(errno),
    };
}

fn errno_result(errno: i32) -> u64 {
    (-(errno as i64)) as u64
}

fn align_guest_len_up(value: u64, align: u64) -> Result<u64, i32> {
    if !align.is_power_of_two() {
        return Err(ERRNO_EINVAL);
    }

    let rounded = value.checked_add(align - 1).ok_or(ERRNO_EINVAL)?;
    Ok(rounded & !(align - 1))
}

const fn futex_arg4_is_timeout(cmd: u32) -> bool {
    matches!(
        cmd,
        FUTEX_WAIT | FUTEX_LOCK_PI | FUTEX_WAIT_BITSET | FUTEX_WAIT_REQUEUE_PI | FUTEX_LOCK_PI2
    )
}

const fn futex_uses_uaddr2(cmd: u32) -> bool {
    matches!(
        cmd,
        FUTEX_REQUEUE
            | FUTEX_CMP_REQUEUE
            | FUTEX_WAKE_OP
            | FUTEX_WAIT_REQUEUE_PI
            | FUTEX_CMP_REQUEUE_PI
    )
}

fn x64_ioctl_descriptor(request: u64) -> IoctlDescriptor {
    const READ_TERMIOS_IOCTLS: &[u64] = &[X64_IOCTL_TCGETS];
    const WRITE_TERMIOS_IOCTLS: &[u64] = &[X64_IOCTL_TCSETS, X64_IOCTL_TCSETSW, X64_IOCTL_TCSETSF];
    const READ_TERMIO_IOCTLS: &[u64] = &[X64_IOCTL_TCGETA];
    const WRITE_TERMIO_IOCTLS: &[u64] = &[X64_IOCTL_TCSETA, X64_IOCTL_TCSETAW, X64_IOCTL_TCSETAF];
    const READ_WINSIZE_IOCTLS: &[u64] = &[X64_IOCTL_TIOCGWINSZ];
    const WRITE_WINSIZE_IOCTLS: &[u64] = &[X64_IOCTL_TIOCSWINSZ];
    const READ_I32_IOCTLS: &[u64] = &[
        X64_IOCTL_TIOCGPGRP,
        X64_IOCTL_TIOCOUTQ,
        X64_IOCTL_TIOCMGET,
        X64_IOCTL_TIOCGSOFTCAR,
        X64_IOCTL_FIONREAD,
        X64_IOCTL_TIOCGETD,
        X64_IOCTL_TIOCGSID,
        X64_IOCTL_FIOGETOWN,
        X64_IOCTL_SIOCGPGRP,
        X64_IOCTL_SIOCATMARK,
        X64_IOCTL_SIOCOUTQNSD,
        X64_IOCTL_SIOCGSKNS,
    ];
    const WRITE_I32_IOCTLS: &[u64] = &[
        X64_IOCTL_TIOCSPGRP,
        X64_IOCTL_TIOCMBIS,
        X64_IOCTL_TIOCMBIC,
        X64_IOCTL_TIOCMSET,
        X64_IOCTL_FIONBIO,
        X64_IOCTL_TIOCPKT,
        X64_IOCTL_TIOCSETD,
        X64_IOCTL_FIOASYNC,
        X64_IOCTL_FIOSETOWN,
        X64_IOCTL_SIOCSPGRP,
    ];
    const WRITE_U8_IOCTLS: &[u64] = &[X64_IOCTL_TIOCSTI];
    const READ_I64_IOCTLS: &[u64] = &[X64_IOCTL_FIOQSIZE];
    const READ_TIMEVAL_IOCTLS: &[u64] = &[X64_IOCTL_SIOCGSTAMP_OLD];
    const READ_TIMESPEC_IOCTLS: &[u64] = &[X64_IOCTL_SIOCGSTAMPNS_OLD];
    const READ_WRITE_IFREQ_IOCTLS: &[u64] = &[
        X64_IOCTL_SIOCGIFNAME,
        X64_IOCTL_SIOCSIFLINK,
        X64_IOCTL_SIOCGIFFLAGS,
        X64_IOCTL_SIOCSIFFLAGS,
        X64_IOCTL_SIOCGIFADDR,
        X64_IOCTL_SIOCSIFADDR,
        X64_IOCTL_SIOCGIFDSTADDR,
        X64_IOCTL_SIOCSIFDSTADDR,
        X64_IOCTL_SIOCGIFBRDADDR,
        X64_IOCTL_SIOCSIFBRDADDR,
        X64_IOCTL_SIOCGIFNETMASK,
        X64_IOCTL_SIOCSIFNETMASK,
        X64_IOCTL_SIOCGIFMETRIC,
        X64_IOCTL_SIOCSIFMETRIC,
        X64_IOCTL_SIOCGIFMEM,
        X64_IOCTL_SIOCSIFMEM,
        X64_IOCTL_SIOCGIFMTU,
        X64_IOCTL_SIOCSIFMTU,
        X64_IOCTL_SIOCSIFNAME,
        X64_IOCTL_SIOCSIFHWADDR,
        X64_IOCTL_SIOCGIFENCAP,
        X64_IOCTL_SIOCSIFENCAP,
        X64_IOCTL_SIOCGIFHWADDR,
        X64_IOCTL_SIOCGIFSLAVE,
        X64_IOCTL_SIOCSIFSLAVE,
        X64_IOCTL_SIOCADDMULTI,
        X64_IOCTL_SIOCDELMULTI,
        X64_IOCTL_SIOCGIFINDEX,
        X64_IOCTL_SIOCSIFPFLAGS,
        X64_IOCTL_SIOCGIFPFLAGS,
        X64_IOCTL_SIOCDIFADDR,
        X64_IOCTL_SIOCSIFHWBROADCAST,
        X64_IOCTL_SIOCGIFTXQLEN,
        X64_IOCTL_SIOCSIFTXQLEN,
        X64_IOCTL_SIOCGIFMAP,
        X64_IOCTL_SIOCSIFMAP,
    ];

    for &req in READ_TERMIOS_IOCTLS {
        if request == req {
            return IoctlDescriptor::read_only(req, size_of::<LinuxTermios>());
        }
    }
    for &req in WRITE_TERMIOS_IOCTLS {
        if request == req {
            return IoctlDescriptor::write_only(req, size_of::<LinuxTermios>());
        }
    }
    for &req in READ_TERMIO_IOCTLS {
        if request == req {
            return IoctlDescriptor::read_only(req, size_of::<LinuxTermio>());
        }
    }
    for &req in WRITE_TERMIO_IOCTLS {
        if request == req {
            return IoctlDescriptor::write_only(req, size_of::<LinuxTermio>());
        }
    }
    for &req in READ_WINSIZE_IOCTLS {
        if request == req {
            return IoctlDescriptor::read_only(req, size_of::<LinuxWinsize>());
        }
    }
    for &req in WRITE_WINSIZE_IOCTLS {
        if request == req {
            return IoctlDescriptor::write_only(req, size_of::<LinuxWinsize>());
        }
    }
    for &req in READ_I32_IOCTLS {
        if request == req {
            return IoctlDescriptor::read_only(req, size_of::<i32>());
        }
    }
    for &req in WRITE_I32_IOCTLS {
        if request == req {
            return IoctlDescriptor::write_only(req, size_of::<i32>());
        }
    }
    for &req in WRITE_U8_IOCTLS {
        if request == req {
            return IoctlDescriptor::write_only(req, size_of::<u8>());
        }
    }
    for &req in READ_I64_IOCTLS {
        if request == req {
            return IoctlDescriptor::read_only(req, size_of::<i64>());
        }
    }
    for &req in READ_TIMEVAL_IOCTLS {
        if request == req {
            return IoctlDescriptor::read_only(req, size_of::<GuestTimeval>());
        }
    }
    for &req in READ_TIMESPEC_IOCTLS {
        if request == req {
            return IoctlDescriptor::read_only(req, size_of::<GuestTimespec>());
        }
    }
    for &req in READ_WRITE_IFREQ_IOCTLS {
        if request == req {
            return IoctlDescriptor::read_write(req, GUEST_IFREQ_SIZE);
        }
    }
    if request == X64_IOCTL_SIOCGIFCONF {
        return IoctlDescriptor::read_write(request, size_of::<GuestIfConf>());
    }

    IoctlDescriptor::from_encoded_request(request)
}

/// Remap flag bits between x86-64 and aarch64 open(2) conventions.
///
/// x86-64 and aarch64 share most O_* values, but O_DIRECTORY, O_NOFOLLOW,
/// O_DIRECT, and O_LARGEFILE differ. This table-driven approach handles
/// both directions and is reused for dup3/pipe flags.
const OPEN_FLAG_REMAP_TABLE: &[(i32, i32)] = &[
    (X64_O_DIRECT, AARCH64_O_DIRECT),
    (X64_O_LARGEFILE, AARCH64_O_LARGEFILE),
    (X64_O_DIRECTORY, AARCH64_O_DIRECTORY),
    (X64_O_NOFOLLOW, AARCH64_O_NOFOLLOW),
];

fn remap_flags(mut flags: i32, table: &[(i32, i32)]) -> i32 {
    let original = flags;
    let mut remapped = 0;
    let mut cleared = 0;
    for &(from, to) in table {
        if original & from != 0 {
            cleared |= from;
            remapped |= to;
        }
    }
    flags &= !cleared;
    flags | remapped
}

fn remap_open_flags_from_x86_64(flags: i32) -> i32 {
    remap_flags(flags, OPEN_FLAG_REMAP_TABLE)
}

fn remap_open_flags_to_x86_64(flags: i32) -> i32 {
    // Reverse direction: swap (from, to) pairs.
    let reversed: Vec<(i32, i32)> = OPEN_FLAG_REMAP_TABLE.iter().map(|&(a, b)| (b, a)).collect();
    remap_flags(flags, &reversed)
}

fn remap_fd_flags_from_x86_64(flags: i32) -> i32 {
    flags & X64_FD_CLOEXEC
}

fn errno_from_memory_op(err: MemoryOpError) -> i32 {
    match err {
        MemoryOpError::Overlap(_) => ERRNO_ENOMEM,
        MemoryOpError::ZeroLength
        | MemoryOpError::AddressOverflow
        | MemoryOpError::AddressNotRepresentable { .. }
        | MemoryOpError::InvalidRemap(_) => ERRNO_EINVAL,
        MemoryOpError::UnmappedRange { .. } => ERRNO_ENOMEM,
        MemoryOpError::Unsupported(_) => ERRNO_ENOSYS,
        MemoryOpError::Host(host_err) => host_err.errno,
    }
}

fn map_memory_error_for_guest(err: MemoryOpError) -> i32 {
    match err {
        MemoryOpError::UnmappedRange { .. }
        | MemoryOpError::AddressOverflow
        | MemoryOpError::AddressNotRepresentable { .. } => ERRNO_EFAULT,
        other => errno_from_memory_op(other),
    }
}

fn map_frontend_memory_error(err: FrontendMemoryError) -> i32 {
    match err {
        FrontendMemoryError::Unmapped | FrontendMemoryError::Fault => ERRNO_EFAULT,
        FrontendMemoryError::NotExecutable => ERRNO_EINVAL,
    }
}

fn guest_siginfo_from_host(host: libc::siginfo_t) -> GuestSigInfo {
    let mut guest = GuestSigInfo {
        si_signo: 0,
        si_errno: 0,
        si_code: 0,
        pad0: 0,
        pad: [0; 28],
    };
    let copy_len = size_of::<GuestSigInfo>().min(size_of::<libc::siginfo_t>());
    unsafe {
        core::ptr::copy_nonoverlapping(
            (&host as *const libc::siginfo_t).cast::<u8>(),
            (&mut guest as *mut GuestSigInfo).cast::<u8>(),
            copy_len,
        );
    }
    guest
}

fn host_siginfo_from_guest(guest: &GuestSigInfo) -> libc::siginfo_t {
    let mut host = unsafe { MaybeUninit::<libc::siginfo_t>::zeroed().assume_init() };
    let copy_len = size_of::<GuestSigInfo>().min(size_of::<libc::siginfo_t>());
    unsafe {
        core::ptr::copy_nonoverlapping(
            (guest as *const GuestSigInfo).cast::<u8>(),
            (&mut host as *mut libc::siginfo_t).cast::<u8>(),
            copy_len,
        );
    }
    host
}

fn rewritten_wait_status(process: &LinuxProcess, pid: u64, status: i32) -> i32 {
    let Some(stop) = snap::read_stop(process, pid) else {
        return status;
    };
    if !matches!(stop.kind, 2 | 3) || (status & 0xff) != 0x7f || ((status as u32) >> 16) != 0 {
        return status;
    }
    let signal = if (stop.options & crate::abi::PTRACE_O_TRACESYSGOOD) != 0 {
        crate::abi::SIGTRAP | 0x80
    } else {
        crate::abi::SIGTRAP
    };
    ((signal & 0xff) << 8) | 0x7f
}

fn should_hide_wait_status(process: &LinuxProcess, waiter_pid: u64, waited_pid: u64) -> bool {
    if !snap::is_traced(process, waited_pid) {
        return false;
    }
    snap::tracer_pid(process, waited_pid).is_some_and(|tracer_pid| tracer_pid != waiter_pid)
}

fn should_defer_wait_exit_status(
    process: &LinuxProcess,
    waiter_pid: u64,
    waited_pid: u64,
    status: i32,
) -> bool {
    should_hide_wait_status(process, waiter_pid, waited_pid)
        && (libc::WIFEXITED(status) || libc::WIFSIGNALED(status))
}

fn should_release_tracee_exit(
    process: &LinuxProcess,
    waiter_pid: u64,
    waited_pid: u64,
    status: i32,
) -> bool {
    snap::tracer_pid(process, waited_pid).is_some_and(|tracer_pid| tracer_pid == waiter_pid)
        && (libc::WIFEXITED(status) || libc::WIFSIGNALED(status))
}

fn syscall_result_from_rax(result: u64) -> Result<(), i32> {
    let signed = result as i64;
    if signed >= 0 {
        Ok(())
    } else {
        Err((-signed) as i32)
    }
}

fn default_x64_user_regs() -> snap::X64UserRegs {
    snap::X64UserRegs {
        cs: 0x33,
        ss: 0x2b,
        ..Default::default()
    }
}

fn default_x86_user_regs() -> snap::X86UserRegs {
    snap::X86UserRegs {
        xds: 0x2b,
        xes: 0x2b,
        xcs: 0x23,
        eflags: 0x202,
        xss: 0x2b,
        ..Default::default()
    }
}

fn x64_user_regs_empty(regs: &snap::X64UserRegs) -> bool {
    regs.cs == 0 && regs.ss == 0 && regs.rip == 0 && regs.rsp == 0
}

fn x86_user_regs_from_x64(regs: snap::X64UserRegs) -> snap::X86UserRegs {
    snap::X86UserRegs {
        ebx: regs.rbx as u32,
        ecx: regs.rcx as u32,
        edx: regs.rdx as u32,
        esi: regs.rsi as u32,
        edi: regs.rdi as u32,
        ebp: regs.rbp as u32,
        eax: regs.rax as u32,
        xds: x86_selector(regs.ds, 0x2b),
        xes: x86_selector(regs.es, 0x2b),
        xfs: x86_selector(regs.fs, 0),
        xgs: x86_selector(regs.gs, 0),
        orig_eax: regs.orig_rax as u32,
        eip: regs.rip as u32,
        xcs: x86_selector(regs.cs, 0x23),
        eflags: regs.eflags as u32,
        esp: regs.rsp as u32,
        xss: x86_selector(regs.ss, 0x2b),
    }
}

fn x64_user_regs_from_x86(
    mut current: snap::X64UserRegs,
    regs: snap::X86UserRegs,
) -> snap::X64UserRegs {
    current.rbx = u64::from(regs.ebx);
    current.rcx = u64::from(regs.ecx);
    current.rdx = u64::from(regs.edx);
    current.rsi = u64::from(regs.esi);
    current.rdi = u64::from(regs.edi);
    current.rbp = u64::from(regs.ebp);
    current.rax = u64::from(regs.eax);
    current.ds = u64::from(regs.xds);
    current.es = u64::from(regs.xes);
    current.fs = u64::from(regs.xfs);
    current.gs = u64::from(regs.xgs);
    current.orig_rax = u64::from(regs.orig_eax);
    current.rip = u64::from(regs.eip);
    current.cs = u64::from(regs.xcs);
    current.eflags = u64::from(regs.eflags);
    current.rsp = u64::from(regs.esp);
    current.ss = u64::from(regs.xss);
    current
}

fn x86_selector(value: u64, fallback: u32) -> u32 {
    let value = value as u32;
    match value {
        0 | u32::MAX => fallback,
        value => value,
    }
}
