use core::arch::asm;
use core::ffi::{CStr, c_char, c_void};
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::abi::{
    self, GuestCapabilityData, GuestCapabilityHeader, HostIovec, HostOpenHow, HostPollFd,
    HostRlimit, HostRusage, HostStat, HostStatfs, HostStatx, HostSysinfo, HostTimespec, HostTms,
    HostUtsname,
};
use crate::host_abi as libc;

const AUXV_AT_PAGESZ: usize = 6;
const AUXV_AT_CLKTCK: usize = 17;
const AUXV_PATH: &[u8] = b"/proc/self/auxv\0";
const AUXV_ENTRY_LEN: usize = core::mem::size_of::<usize>() * 2;
const FALLBACK_PAGE_SIZE: u64 = 4096;
const FALLBACK_CLOCK_TICKS: u64 = 100;
const FUTEX_WAKE: u32 = 1;
static PAGE_SIZE_CACHE: AtomicU64 = AtomicU64::new(0);
static CLOCK_TICKS_CACHE: AtomicU64 = AtomicU64::new(0);

type HostThreadEntry = unsafe extern "C" fn(*mut c_void) -> !;

macro_rules! define_host_raw_value_syscalls {
    ($($name:ident => $sysno:ident),* $(,)?) => {
        $(
            pub fn $name() -> u64 {
                unsafe { rawsys_linux::raw_syscall!(rawsys_linux::Sysno::$sysno) as u64 }
            }
        )*
    };
}

macro_rules! define_host_raw_unit_syscalls {
    ($(
        fn $name:ident($($arg:ident : $arg_ty:ty),* $(,)?) => $sysno:ident;
    )*) => {
        $(
            define_host_raw_unit_syscalls!(@impl fn $name($($arg : $arg_ty),*) => $sysno;);
        )*
    };
    (@impl fn $name:ident() => $sysno:ident;) => {
        pub fn $name() -> Result<(), i32> {
            unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::$sysno) }
                .map(|_| ())
                .map_err(rawsys_errno)
        }
    };
    (@impl fn $name:ident($($arg:ident : $arg_ty:ty),+ $(,)?) => $sysno:ident;) => {
        pub fn $name($($arg: $arg_ty),*) -> Result<(), i32> {
            unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::$sysno, $($arg),*) }
                .map(|_| ())
                .map_err(rawsys_errno)
        }
    };
}

macro_rules! define_host_raw_result_syscalls {
    ($(
        fn $name:ident($($arg:ident : $arg_ty:ty),* $(,)?) -> $ret:ty => $sysno:ident;
    )*) => {
        $(
            pub fn $name($($arg: $arg_ty),*) -> Result<$ret, i32> {
                unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::$sysno, $($arg),*) }
                    .map(|result| result as $ret)
                    .map_err(rawsys_errno)
            }
        )*
    };
}

macro_rules! define_host_passthrough_syscalls {
    ($(
        fn $name:ident($($arg:ident),* $(,)?) => $sysno:ident;
    )*) => {
        $(
            define_host_passthrough_syscalls!(@impl fn $name($($arg),*) => $sysno;);
        )*
    };
    (@impl fn $name:ident() => $sysno:ident;) => {
        pub fn $name() -> Result<u64, i32> {
            unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::$sysno) }
                .map(|result| result as u64)
                .map_err(rawsys_errno)
        }
    };
    (@impl fn $name:ident($($arg:ident),+ $(,)?) => $sysno:ident;) => {
        pub fn $name($($arg: u64),+) -> Result<u64, i32> {
            unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::$sysno, $($arg),+) }
                .map(|result| result as u64)
                .map_err(rawsys_errno)
        }
    };
}

pub fn mmap(
    addr: *mut c_void,
    len: usize,
    prot: i32,
    flags: i32,
    fd: i32,
    offset: i64,
) -> Result<*mut c_void, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::mmap,
            addr,
            len,
            prot,
            flags,
            fd,
            offset
        )
    }
    .map(|ptr| ptr as usize as *mut c_void)
    .map_err(rawsys_errno)
}

pub fn munmap(addr: *mut c_void, len: usize) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::munmap, addr, len) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::mprotect, addr, len, prot) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn mremap(
    old_addr: *mut c_void,
    old_len: usize,
    new_len: usize,
    flags: usize,
    new_addr: *mut c_void,
) -> Result<*mut c_void, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::mremap,
            old_addr,
            old_len,
            new_len,
            flags,
            new_addr
        )
    }
    .map(|ptr| ptr as usize as *mut c_void)
    .map_err(rawsys_errno)
}

pub fn madvise(addr: *mut c_void, len: usize, advice: i32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::madvise, addr, len, advice) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn mincore(addr: *mut c_void, len: usize, vec: *mut u8) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::mincore, addr, len, vec) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn mlock(addr: *const c_void, len: usize) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::mlock, addr, len) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn membarrier(cmd: i32, flags: u32, cpu_id: i32) -> Result<i32, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::membarrier, cmd, flags, cpu_id) }
        .map(|result| result as i32)
        .map_err(rawsys_errno)
}

pub fn get_mempolicy(
    mode: *mut i32,
    nodemask: *mut u64,
    maxnode: usize,
    addr: *mut c_void,
    flags: usize,
) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::get_mempolicy,
            mode,
            nodemask,
            maxnode,
            addr,
            flags
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn set_mempolicy(mode: i32, nodemask: *const u64, maxnode: usize) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::set_mempolicy, mode, nodemask, maxnode) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn mbind(
    addr: *mut c_void,
    len: usize,
    mode: i32,
    nodemask: *const u64,
    maxnode: usize,
    flags: usize,
) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::mbind,
            addr,
            len,
            mode,
            nodemask,
            maxnode,
            flags
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn open(path: &CStr, flags: i32, mode: u32) -> Result<i32, i32> {
    openat(abi::AT_FDCWD, path, flags, mode)
}

pub fn memfd_create(name: &CStr, flags: u32) -> Result<i32, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::memfd_create, name.as_ptr(), flags) }
        .map(|fd| fd as i32)
        .map_err(rawsys_errno)
}

pub fn shmget(key: i32, size: usize, shmflg: i32) -> Result<i32, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::shmget, key, size, shmflg) }
        .map(|id| id as i32)
        .map_err(rawsys_errno)
}

pub fn shmat(shmid: i32, shmaddr: *const c_void, shmflg: i32) -> Result<*mut c_void, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::shmat, shmid, shmaddr, shmflg) }
        .map(|ptr| ptr as usize as *mut c_void)
        .map_err(rawsys_errno)
}

pub fn shmdt(shmaddr: *const c_void) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::shmdt, shmaddr) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn shmctl<T>(shmid: i32, cmd: i32, buf: *mut T) -> Result<i32, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::shmctl, shmid, cmd, buf) }
        .map(|result| result as i32)
        .map_err(rawsys_errno)
}

pub fn openat(dirfd: i32, path: &CStr, flags: i32, mode: u32) -> Result<i32, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::openat,
            dirfd,
            path.as_ptr(),
            flags,
            mode
        )
    }
    .map(|fd| fd as i32)
    .map_err(rawsys_errno)
}

pub fn chdir(path: &CStr) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::chdir, path.as_ptr()) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn fchdir(fd: i32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::fchdir, fd) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn close(fd: i32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::close, fd) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn wait4(
    pid: i32,
    status: *mut i32,
    options: i32,
    rusage: *mut HostRusage,
) -> Result<i32, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::wait4, pid, status, options, rusage) }
        .map(|waited| waited as i32)
        .map_err(rawsys_errno)
}

pub fn waitid(
    idtype: u32,
    id: u64,
    info: *mut libc::siginfo_t,
    options: i32,
    rusage: *mut HostRusage,
) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::waitid,
            idtype,
            id,
            info,
            options,
            rusage
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn setxattr(
    path: &CStr,
    name: &CStr,
    value: *const c_void,
    size: usize,
    flags: i32,
) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::setxattr,
            path.as_ptr(),
            name.as_ptr(),
            value,
            size,
            flags
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn lsetxattr(
    path: &CStr,
    name: &CStr,
    value: *const c_void,
    size: usize,
    flags: i32,
) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::lsetxattr,
            path.as_ptr(),
            name.as_ptr(),
            value,
            size,
            flags
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn fsetxattr(
    fd: i32,
    name: &CStr,
    value: *const c_void,
    size: usize,
    flags: i32,
) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::fsetxattr,
            fd,
            name.as_ptr(),
            value,
            size,
            flags
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn getxattr(path: &CStr, name: &CStr, value: *mut c_void, size: usize) -> Result<usize, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::getxattr,
            path.as_ptr(),
            name.as_ptr(),
            value,
            size
        )
    }
    .map(|count| count as usize)
    .map_err(rawsys_errno)
}

pub fn lgetxattr(path: &CStr, name: &CStr, value: *mut c_void, size: usize) -> Result<usize, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::lgetxattr,
            path.as_ptr(),
            name.as_ptr(),
            value,
            size
        )
    }
    .map(|count| count as usize)
    .map_err(rawsys_errno)
}

pub fn fgetxattr(fd: i32, name: &CStr, value: *mut c_void, size: usize) -> Result<usize, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::fgetxattr,
            fd,
            name.as_ptr(),
            value,
            size
        )
    }
    .map(|count| count as usize)
    .map_err(rawsys_errno)
}

pub fn listxattr(path: &CStr, list: *mut c_void, size: usize) -> Result<usize, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::listxattr, path.as_ptr(), list, size) }
        .map(|count| count as usize)
        .map_err(rawsys_errno)
}

pub fn llistxattr(path: &CStr, list: *mut c_void, size: usize) -> Result<usize, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::llistxattr, path.as_ptr(), list, size) }
        .map(|count| count as usize)
        .map_err(rawsys_errno)
}

pub fn flistxattr(fd: i32, list: *mut c_void, size: usize) -> Result<usize, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::flistxattr, fd, list, size) }
        .map(|count| count as usize)
        .map_err(rawsys_errno)
}

pub fn removexattr(path: &CStr, name: &CStr) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::removexattr,
            path.as_ptr(),
            name.as_ptr()
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn lremovexattr(path: &CStr, name: &CStr) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::lremovexattr,
            path.as_ptr(),
            name.as_ptr()
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn fremovexattr(fd: i32, name: &CStr) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::fremovexattr, fd, name.as_ptr()) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn ptrace(request: usize, pid: i32, addr: usize, data: usize) -> Result<i64, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::ptrace, request, pid, addr, data) }
        .map(|result| result as i64)
        .map_err(rawsys_errno)
}

pub fn socket(domain: i32, kind: i32, protocol: i32) -> Result<i32, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::socket, domain, kind, protocol) }
        .map(|fd| fd as i32)
        .map_err(rawsys_errno)
}

pub fn connect(fd: i32, addr: *const c_void, addrlen: u32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::connect, fd, addr, addrlen) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn accept(fd: i32, addr: *mut c_void, addrlen: *mut i32) -> Result<i32, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::accept, fd, addr, addrlen) }
        .map(|new_fd| new_fd as i32)
        .map_err(rawsys_errno)
}

pub fn accept4(fd: i32, addr: *mut c_void, addrlen: *mut i32, flags: i32) -> Result<i32, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::accept4, fd, addr, addrlen, flags) }
        .map(|new_fd| new_fd as i32)
        .map_err(rawsys_errno)
}

pub fn shutdown(fd: i32, how: i32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::shutdown, fd, how) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn bind(fd: i32, addr: *const c_void, addrlen: u32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::bind, fd, addr, addrlen) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn listen(fd: i32, backlog: i32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::listen, fd, backlog) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn getsockname(fd: i32, addr: *mut c_void, addrlen: *mut i32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::getsockname, fd, addr, addrlen) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn getpeername(fd: i32, addr: *mut c_void, addrlen: *mut i32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::getpeername, fd, addr, addrlen) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn socketpair(domain: i32, kind: i32, protocol: i32, sv: &mut [i32; 2]) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::socketpair,
            domain,
            kind,
            protocol,
            sv.as_mut_ptr()
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn sendmsg(fd: i32, msg: *const libc::msghdr, flags: i32) -> Result<usize, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::sendmsg, fd, msg, flags) }
        .map(|count| count as usize)
        .map_err(rawsys_errno)
}

pub fn recvmsg(fd: i32, msg: *mut libc::msghdr, flags: i32) -> Result<usize, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::recvmsg, fd, msg, flags) }
        .map(|count| count as usize)
        .map_err(rawsys_errno)
}

pub fn sendmmsg(fd: i32, msgvec: *mut libc::mmsghdr, vlen: u32, flags: i32) -> Result<usize, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::sendmmsg, fd, msgvec, vlen, flags) }
        .map(|count| count as usize)
        .map_err(rawsys_errno)
}

pub fn recvmmsg(
    fd: i32,
    msgvec: *mut libc::mmsghdr,
    vlen: u32,
    flags: i32,
    timeout: *mut libc::timespec,
) -> Result<usize, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::recvmmsg,
            fd,
            msgvec,
            vlen,
            flags,
            timeout
        )
    }
    .map(|count| count as usize)
    .map_err(rawsys_errno)
}

pub fn setsockopt(
    fd: i32,
    level: i32,
    name: i32,
    value: *const c_void,
    value_len: u32,
) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::setsockopt,
            fd,
            level,
            name,
            value,
            value_len
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn getsockopt(
    fd: i32,
    level: i32,
    name: i32,
    value: *mut c_void,
    value_len: *mut i32,
) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::getsockopt,
            fd,
            level,
            name,
            value,
            value_len
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn rt_sigqueueinfo(tgid: i32, signal: i32, info: *const c_void) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::rt_sigqueueinfo, tgid, signal, info) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn rt_tgsigqueueinfo(tgid: i32, tid: i32, signal: i32, info: *const c_void) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::rt_tgsigqueueinfo,
            tgid,
            tid,
            signal,
            info
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn pidfd_send_signal(
    pidfd: i32,
    signal: i32,
    info: *const c_void,
    flags: u32,
) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::pidfd_send_signal,
            pidfd,
            signal,
            info,
            flags
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn close_quietly(fd: i32) {
    let _ = close(fd);
}

pub fn read(fd: i32, buf: &mut [u8]) -> Result<usize, i32> {
    if buf.is_empty() {
        return Ok(0);
    }

    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::read, fd, buf.as_mut_ptr(), buf.len()) }
        .map(|count| count as usize)
        .map_err(rawsys_errno)
}

pub fn pread(fd: i32, buf: &mut [u8], offset: i64) -> Result<usize, i32> {
    if buf.is_empty() {
        return Ok(0);
    }

    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::pread64,
            fd,
            buf.as_mut_ptr(),
            buf.len(),
            offset
        )
    }
    .map(|count| count as usize)
    .map_err(rawsys_errno)
}

pub fn pwrite(fd: i32, buf: &[u8], offset: i64) -> Result<usize, i32> {
    if buf.is_empty() {
        return Ok(0);
    }

    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::pwrite64,
            fd,
            buf.as_ptr(),
            buf.len(),
            offset
        )
    }
    .map(|count| count as usize)
    .map_err(rawsys_errno)
}

pub fn readv(fd: i32, iovecs: &mut [HostIovec]) -> Result<usize, i32> {
    if iovecs.is_empty() {
        return Ok(0);
    }

    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::readv,
            fd,
            iovecs.as_mut_ptr(),
            iovecs.len()
        )
    }
    .map(|count| count as usize)
    .map_err(rawsys_errno)
}

pub fn getdents64(fd: i32, buf: &mut [u8]) -> Result<usize, i32> {
    if buf.is_empty() {
        return Ok(0);
    }

    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::getdents64,
            fd,
            buf.as_mut_ptr(),
            buf.len()
        )
    }
    .map(|count| count as usize)
    .map_err(rawsys_errno)
}

pub fn write(fd: i32, buf: &[u8]) -> Result<usize, i32> {
    if buf.is_empty() {
        return Ok(0);
    }

    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::write, fd, buf.as_ptr(), buf.len()) }
        .map(|count| count as usize)
        .map_err(rawsys_errno)
}

pub fn sendto(
    fd: i32,
    buf: *const u8,
    len: usize,
    flags: i32,
    addr: *const c_void,
    addrlen: u32,
) -> Result<usize, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::sendto,
            fd,
            buf,
            len,
            flags,
            addr,
            addrlen
        )
    }
    .map(|count| count as usize)
    .map_err(rawsys_errno)
}

pub fn recvfrom(
    fd: i32,
    buf: *mut u8,
    len: usize,
    flags: i32,
    addr: *mut c_void,
    addrlen: *mut i32,
) -> Result<usize, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::recvfrom,
            fd,
            buf,
            len,
            flags,
            addr,
            addrlen
        )
    }
    .map(|count| count as usize)
    .map_err(rawsys_errno)
}

pub fn poll(fds: *mut HostPollFd, nfds: usize, timeout: i32) -> Result<i32, i32> {
    let timeout_storage = if timeout >= 0 {
        Some(HostTimespec {
            tv_sec: i64::from(timeout / 1000),
            tv_nsec: i64::from(timeout % 1000) * 1_000_000,
        })
    } else {
        None
    };
    let timeout_ptr = timeout_storage
        .as_ref()
        .map_or(core::ptr::null(), |value| value as *const HostTimespec);
    ppoll(fds, nfds, timeout_ptr, core::ptr::null(), 0)
}

pub fn ppoll(
    fds: *mut HostPollFd,
    nfds: usize,
    timeout: *const HostTimespec,
    sigmask: *const u64,
    sigsetsize: usize,
) -> Result<i32, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::ppoll,
            fds,
            nfds,
            timeout,
            sigmask,
            sigsetsize
        )
    }
    .map(|count| count as i32)
    .map_err(rawsys_errno)
}

pub fn pselect6(
    nfds: i32,
    readfds: *mut c_void,
    writefds: *mut c_void,
    exceptfds: *mut c_void,
    timeout: *mut HostTimespec,
    sigmask: *const c_void,
) -> Result<i32, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::pselect6,
            nfds,
            readfds,
            writefds,
            exceptfds,
            timeout,
            sigmask
        )
    }
    .map(|count| count as i32)
    .map_err(rawsys_errno)
}

pub fn writev(fd: i32, iovecs: &[HostIovec]) -> Result<usize, i32> {
    if iovecs.is_empty() {
        return Ok(0);
    }

    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::writev,
            fd,
            iovecs.as_ptr(),
            iovecs.len()
        )
    }
    .map(|count| count as usize)
    .map_err(rawsys_errno)
}

pub fn write_all(fd: i32, mut buf: &[u8]) -> Result<(), i32> {
    while !buf.is_empty() {
        match write(fd, buf) {
            Ok(0) => return Err(abi::EIO),
            Ok(count) => buf = &buf[count..],
            Err(errno) if errno == abi::EINTR => {}
            Err(errno) => return Err(errno),
        }
    }
    Ok(())
}

pub fn getcwd(buf: &mut [u8]) -> Result<usize, i32> {
    if buf.is_empty() {
        return Err(abi::EINVAL);
    }

    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::getcwd, buf.as_mut_ptr(), buf.len()) }
        .map(|count| count as usize)
        .map_err(rawsys_errno)
}

pub fn lseek(fd: i32, offset: i64, whence: i32) -> Result<i64, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::lseek, fd, offset, whence) }
        .map(|result| result as i64)
        .map_err(rawsys_errno)
}

pub fn truncate(path: &CStr, length: i64) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::truncate, path.as_ptr(), length) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn ftruncate(fd: i32, length: i64) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::ftruncate, fd, length) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn fstat(fd: i32) -> Result<HostStat, i32> {
    let mut stat = MaybeUninit::<HostStat>::uninit();
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::fstat, fd, stat.as_mut_ptr()) }
        .map_err(rawsys_errno)?;

    unsafe {
        // SAFETY: the successful syscall initialized the struct.
        Ok(stat.assume_init())
    }
}

pub fn statfs(path: &CStr) -> Result<HostStatfs, i32> {
    let mut stat = MaybeUninit::<HostStatfs>::uninit();
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::statfs,
            path.as_ptr(),
            stat.as_mut_ptr()
        )
    }
    .map_err(rawsys_errno)?;

    unsafe {
        // SAFETY: the successful syscall initialized the struct.
        Ok(stat.assume_init())
    }
}

pub fn fstatfs(fd: i32) -> Result<HostStatfs, i32> {
    let mut stat = MaybeUninit::<HostStatfs>::uninit();
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::fstatfs, fd, stat.as_mut_ptr()) }
        .map_err(rawsys_errno)?;

    unsafe {
        // SAFETY: the successful syscall initialized the struct.
        Ok(stat.assume_init())
    }
}

pub fn quotactl(
    cmd: usize,
    special: *const c_char,
    id: i32,
    addr: *mut c_void,
) -> Result<u64, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::quotactl, cmd, special, id, addr) }
        .map(|value| value as u64)
        .map_err(rawsys_errno)
}

pub fn fstatat(dirfd: i32, path: &CStr, flags: i32) -> Result<HostStat, i32> {
    let mut stat = MaybeUninit::<HostStat>::uninit();
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::fstatat,
            dirfd,
            path.as_ptr(),
            stat.as_mut_ptr(),
            flags
        )
    }
    .map_err(rawsys_errno)?;

    unsafe {
        // SAFETY: the successful syscall initialized the struct.
        Ok(stat.assume_init())
    }
}

pub fn readlinkat(dirfd: i32, path: &CStr, buf: &mut [u8]) -> Result<usize, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::readlinkat,
            dirfd,
            path.as_ptr(),
            buf.as_mut_ptr(),
            buf.len()
        )
    }
    .map(|count| count as usize)
    .map_err(rawsys_errno)
}

pub fn renameat(olddirfd: i32, oldpath: &CStr, newdirfd: i32, newpath: &CStr) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::renameat,
            olddirfd,
            oldpath.as_ptr(),
            newdirfd,
            newpath.as_ptr()
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn renameat2(
    olddirfd: i32,
    oldpath: &CStr,
    newdirfd: i32,
    newpath: &CStr,
    flags: u32,
) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::renameat2,
            olddirfd,
            oldpath.as_ptr(),
            newdirfd,
            newpath.as_ptr(),
            flags
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn mkdirat(dirfd: i32, path: &CStr, mode: u32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::mkdirat, dirfd, path.as_ptr(), mode) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn linkat(
    olddirfd: i32,
    oldpath: &CStr,
    newdirfd: i32,
    newpath: &CStr,
    flags: i32,
) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::linkat,
            olddirfd,
            oldpath.as_ptr(),
            newdirfd,
            newpath.as_ptr(),
            flags
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn symlinkat(target: &CStr, newdirfd: i32, linkpath: &CStr) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::symlinkat,
            target.as_ptr(),
            newdirfd,
            linkpath.as_ptr()
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn unlinkat(dirfd: i32, path: &CStr, flags: i32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::unlinkat, dirfd, path.as_ptr(), flags) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn faccessat(dirfd: i32, path: &CStr, mode: i32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::faccessat, dirfd, path.as_ptr(), mode) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn faccessat2(dirfd: i32, path: &CStr, mode: i32, flags: i32) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::faccessat2,
            dirfd,
            path.as_ptr(),
            mode,
            flags
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn fchmodat(dirfd: i32, path: &CStr, mode: u32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::fchmodat, dirfd, path.as_ptr(), mode) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn fchmodat2(dirfd: i32, path: &CStr, mode: u32, flags: i32) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::fchmodat2,
            dirfd,
            path.as_ptr(),
            mode,
            flags
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn fchmod(fd: i32, mode: u32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::fchmod, fd, mode) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn chown(path: &CStr, owner: u32, group: u32) -> Result<(), i32> {
    fchownat(abi::AT_FDCWD, path, owner, group, 0)
}

pub fn lchown(path: &CStr, owner: u32, group: u32) -> Result<(), i32> {
    fchownat(abi::AT_FDCWD, path, owner, group, abi::AT_SYMLINK_NOFOLLOW)
}

pub fn mknod(path: &CStr, mode: u32, dev: u64) -> Result<(), i32> {
    mknodat(abi::AT_FDCWD, path, mode, dev)
}

pub fn mknodat(dirfd: i32, path: &CStr, mode: u32, dev: u64) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::mknodat,
            dirfd,
            path.as_ptr(),
            mode,
            dev
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn fchownat(dirfd: i32, path: &CStr, owner: u32, group: u32, flags: i32) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::fchownat,
            dirfd,
            path.as_ptr(),
            owner,
            group,
            flags
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn openat2(dirfd: i32, path: &CStr, how: &HostOpenHow) -> Result<i32, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::openat2,
            dirfd,
            path.as_ptr(),
            how as *const HostOpenHow,
            core::mem::size_of::<HostOpenHow>()
        )
    }
    .map(|fd| fd as i32)
    .map_err(rawsys_errno)
}

pub fn statx(
    dirfd: i32,
    path: &CStr,
    flags: i32,
    mask: u32,
    statx: *mut HostStatx,
) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::statx,
            dirfd,
            path.as_ptr(),
            flags,
            mask,
            statx
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

define_host_raw_value_syscalls! {
    getuid => getuid,
    getpid => getpid,
    gettid => gettid,
    geteuid => geteuid,
    getgid => getgid,
    getegid => getegid,
    getppid => getppid,
}

define_host_raw_unit_syscalls! {
    fn setuid(uid: u32) => setuid;
    fn setgid(gid: u32) => setgid;
    fn fchown(fd: i32, owner: u32, group: u32) => fchown;
    fn setreuid(ruid: u32, euid: u32) => setreuid;
    fn setregid(rgid: u32, egid: u32) => setregid;
    fn setresuid(ruid: u32, euid: u32, suid: u32) => setresuid;
    fn setresgid(rgid: u32, egid: u32, sgid: u32) => setresgid;
    fn setgroups(size: usize, list: *const u32) => setgroups;
    fn fsync(fd: i32) => fsync;
    fn fdatasync(fd: i32) => fdatasync;
    fn sched_yield() => sched_yield;
    fn sched_setparam(pid: i32, param: *const abi::HostSchedParam) => sched_setparam;
    fn sched_setscheduler(pid: i32, policy: i32, param: *const abi::HostSchedParam) => sched_setscheduler;
    fn sched_rr_get_interval(pid: i32, interval: *mut HostTimespec) => sched_rr_get_interval;
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const c_void) => sched_setaffinity;
    fn sync() => sync;
    fn syncfs(fd: i32) => syncfs;
    fn unshare(flags: usize) => unshare;
    fn msync(addr: *mut c_void, len: usize, flags: i32) => msync;
    fn munlock(addr: *const c_void, len: usize) => munlock;
    fn mlockall(flags: i32) => mlockall;
    fn munlockall() => munlockall;
    fn mlock2(addr: *const c_void, len: usize, flags: i32) => mlock2;
    fn flock(fd: i32, operation: i32) => flock;
    fn setrlimit(resource: u32, limit: *const HostRlimit) => setrlimit;
    fn setpriority(which: i32, who: u32, prio: i32) => setpriority;
    fn setpgid(pid: i32, pgid: i32) => setpgid;
    fn chroot(path: *const i8) => chroot;
    fn sched_getparam(pid: i32, param: *mut abi::HostSchedParam) => sched_getparam;
    fn readahead(fd: i32, offset: i64, count: usize) => readahead;
    fn fadvise64(fd: i32, offset: i64, len: i64, advice: i32) => fadvise64;
    fn fallocate(fd: i32, mode: i32, offset: i64, len: i64) => fallocate;
    fn sync_file_range(fd: i32, offset: i64, nbytes: i64, flags: u32) => sync_file_range;
    fn inotify_rm_watch(fd: i32, wd: i32) => inotify_rm_watch;
    fn close_range(first: u32, last: u32, flags: u32) => close_range;
}

define_host_raw_result_syscalls! {
    fn fcntl(fd: i32, cmd: i32, arg: usize) -> i32 => fcntl;
    fn getpgid(pid: i32) -> i32 => getpgid;
    fn getsid(pid: i32) -> i32 => getsid;
    fn getpriority(which: i32, who: u32) -> i32 => getpriority;
    fn sched_getscheduler(pid: i32) -> i32 => sched_getscheduler;
    fn sched_get_priority_max(policy: i32) -> i32 => sched_get_priority_max;
    fn sched_get_priority_min(policy: i32) -> i32 => sched_get_priority_min;
    fn setfsuid(uid: u32) -> i32 => setfsuid;
    fn setfsgid(gid: u32) -> i32 => setfsgid;
    fn getgroups(size: usize, list: *mut u32) -> i32 => getgroups;
    fn inotify_init1(flags: i32) -> i32 => inotify_init1;
    fn inotify_add_watch(fd: i32, path: *const i8, mask: u32) -> i32 => inotify_add_watch;
    fn signalfd4(fd: i32, mask: *const u64, sigsetsize: usize, flags: i32) -> i32 => signalfd4;
    fn epoll_create1(flags: i32) -> i32 => epoll_create1;
    fn times(buf: *mut HostTms) -> i64 => times;
    fn sendfile(out_fd: i32, in_fd: i32, offset: *mut i64, count: usize) -> usize => sendfile;
    fn preadv(fd: i32, iovecs: *mut HostIovec, iovcnt: i32, offset: i64) -> usize => preadv;
    fn pwritev(fd: i32, iovecs: *const HostIovec, iovcnt: i32, offset: i64) -> usize => pwritev;
    fn copy_file_range(fd_in: i32, off_in: *mut i64, fd_out: i32, off_out: *mut i64, len: usize, flags: u32) -> usize => copy_file_range;
    fn personality(persona: u32) -> i32 => personality;
}

define_host_passthrough_syscalls! {
    fn semget(a0, a1, a2) => semget;
    fn semop(a0, a1, a2) => semop;
    fn semctl(a0, a1, a2, a3) => semctl;
    fn msgget(a0, a1) => msgget;
    fn msgsnd(a0, a1, a2, a3) => msgsnd;
    fn msgrcv(a0, a1, a2, a3, a4) => msgrcv;
    fn msgctl(a0, a1, a2) => msgctl;
    fn syslog(a0, a1, a2) => syslog;
    fn pivot_root(a0, a1) => pivot_root;
    fn adjtimex(a0) => adjtimex;
    fn acct(a0) => acct;
    fn settimeofday(a0, a1) => settimeofday;
    fn mount(a0, a1, a2, a3, a4) => mount;
    fn umount2(a0, a1) => umount2;
    fn swapon(a0, a1) => swapon;
    fn swapoff(a0) => swapoff;
    fn io_setup(a0, a1) => io_setup;
    fn io_destroy(a0) => io_destroy;
    fn io_getevents(a0, a1, a2, a3, a4) => io_getevents;
    fn io_submit(a0, a1, a2) => io_submit;
    fn io_cancel(a0, a1, a2) => io_cancel;
    fn remap_file_pages(a0, a1, a2, a3, a4) => remap_file_pages;
    fn semtimedop(a0, a1, a2, a3) => semtimedop;
    fn timer_create(a0, a1, a2) => timer_create;
    fn timer_settime(a0, a1, a2, a3) => timer_settime;
    fn timer_gettime(a0, a1) => timer_gettime;
    fn timer_getoverrun(a0) => timer_getoverrun;
    fn timer_delete(a0) => timer_delete;
    fn clock_settime(a0, a1) => clock_settime;
    fn mq_open(a0, a1, a2, a3) => mq_open;
    fn mq_unlink(a0) => mq_unlink;
    fn mq_timedsend(a0, a1, a2, a3, a4) => mq_timedsend;
    fn mq_timedreceive(a0, a1, a2, a3, a4) => mq_timedreceive;
    fn mq_notify(a0, a1) => mq_notify;
    fn mq_getsetattr(a0, a1, a2) => mq_getsetattr;
    fn add_key(a0, a1, a2, a3, a4) => add_key;
    fn request_key(a0, a1, a2, a3) => request_key;
    fn keyctl(a0, a1, a2, a3, a4) => keyctl;
    fn ioprio_set(a0, a1) => ioprio_set;
    fn ioprio_get(a0, a1, a2) => ioprio_get;
    fn migrate_pages(a0, a1, a2, a3) => migrate_pages;
    fn splice(a0, a1, a2, a3, a4, a5) => splice;
    fn tee(a0, a1, a2, a3) => tee;
    fn vmsplice(a0, a1, a2, a3) => vmsplice;
    fn move_pages(a0, a1, a2, a3, a4, a5) => move_pages;
    fn fanotify_init(a0, a1) => fanotify_init;
    fn fanotify_mark(a0, a1, a2, a3, a4) => fanotify_mark;
    fn name_to_handle_at(a0, a1, a2, a3, a4) => name_to_handle_at;
    fn open_by_handle_at(a0, a1, a2) => open_by_handle_at;
    fn clock_adjtime(a0, a1) => clock_adjtime;
    fn setns(a0, a1) => setns;
    fn process_vm_readv(a0, a1, a2, a3, a4, a5) => process_vm_readv;
    fn process_vm_writev(a0, a1, a2, a3, a4, a5) => process_vm_writev;
    fn kcmp(a0, a1, a2, a3, a4) => kcmp;
    fn sched_setattr(a0, a1, a2) => sched_setattr;
    fn sched_getattr(a0, a1, a2, a3) => sched_getattr;
    fn pkey_alloc(a0, a1) => pkey_alloc;
    fn pkey_free(a0) => pkey_free;
    fn io_pgetevents(a0, a1, a2, a3, a4, a5) => io_pgetevents;
    fn open_tree(a0, a1, a2) => open_tree;
    fn move_mount(a0, a1, a2, a3, a4) => move_mount;
    fn fsopen(a0, a1, a2) => fsopen;
    fn fsconfig(a0, a1, a2, a3, a4) => fsconfig;
    fn fsmount(a0, a1, a2) => fsmount;
    fn fspick(a0, a1, a2) => fspick;
    fn pidfd_open(a0, a1) => pidfd_open;
    fn pidfd_getfd(a0, a1, a2) => pidfd_getfd;
    fn process_madvise(a0, a1, a2, a3, a4) => process_madvise;
    fn mount_setattr(a0, a1, a2, a3, a4) => mount_setattr;
    fn quotactl_fd(a0, a1, a2, a3) => quotactl_fd;
    fn landlock_create_ruleset(a0, a1, a2) => landlock_create_ruleset;
    fn landlock_add_rule(a0, a1, a2, a3) => landlock_add_rule;
    fn landlock_restrict_self(a0, a1) => landlock_restrict_self;
    fn memfd_secret(a0) => memfd_secret;
    fn process_mrelease(a0, a1) => process_mrelease;
    fn futex_waitv(a0, a1, a2, a3, a4) => futex_waitv;
    fn set_mempolicy_home_node(a0, a1, a2, a3) => set_mempolicy_home_node;
    fn cachestat(a0, a1, a2, a3) => cachestat;
    fn futex_wake(a0, a1, a2, a3) => futex_wake;
    fn futex_wait(a0, a1, a2, a3, a4, a5) => futex_wait;
    fn futex_requeue(a0, a1, a2, a3) => futex_requeue;
    fn statmount(a0, a1, a2, a3) => statmount;
    fn listmount(a0, a1, a2, a3) => listmount;
    fn lsm_get_self_attr(a0, a1, a2, a3) => lsm_get_self_attr;
    fn lsm_set_self_attr(a0, a1, a2, a3) => lsm_set_self_attr;
    fn lsm_list_modules(a0, a1, a2) => lsm_list_modules;
    fn mseal(a0, a1, a2) => mseal;
}

pub fn epoll_create(size: i32) -> Result<i32, i32> {
    if size <= 0 {
        return Err(abi::EINVAL);
    }
    epoll_create1(0)
}

pub fn preadv2(
    fd: i32,
    iovecs: *mut HostIovec,
    iovcnt: i32,
    offset: i64,
    flags: i32,
) -> Result<usize, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::preadv2,
            fd,
            iovecs,
            iovcnt,
            offset,
            0,
            flags
        )
    }
    .map(|result| result as usize)
    .map_err(rawsys_errno)
}

pub fn pwritev2(
    fd: i32,
    iovecs: *const HostIovec,
    iovcnt: i32,
    offset: i64,
    flags: i32,
) -> Result<usize, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::pwritev2,
            fd,
            iovecs,
            iovcnt,
            offset,
            0,
            flags
        )
    }
    .map(|result| result as usize)
    .map_err(rawsys_errno)
}

pub fn inotify_init() -> Result<i32, i32> {
    inotify_init1(0)
}

pub fn getresuid(ruid: *mut u32, euid: *mut u32, suid: *mut u32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::getresuid, ruid, euid, suid) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn getrlimit(resource: u32, limit: *mut HostRlimit) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::getrlimit, resource, limit) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn getresgid(rgid: *mut u32, egid: *mut u32, sgid: *mut u32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::getresgid, rgid, egid, sgid) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn getrusage(who: i32, usage: *mut HostRusage) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::getrusage, who, usage) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn sysinfo(info: *mut HostSysinfo) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::sysinfo, info) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn getitimer(which: i32, value: *mut abi::HostItimerval) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::getitimer, which, value) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn nanosleep(request: *const HostTimespec, remain: *mut HostTimespec) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::nanosleep, request, remain) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn pause() -> Result<(), i32> {
    ppoll(
        core::ptr::null_mut(),
        0,
        core::ptr::null(),
        core::ptr::null(),
        core::mem::size_of::<u64>(),
    )
    .map(|_| ())
}

pub fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut c_void) -> Result<i32, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::sched_getaffinity,
            pid,
            cpusetsize,
            mask
        )
    }
    .map(|result| result as i32)
    .map_err(rawsys_errno)
}

pub fn epoll_ctl(
    fd: i32,
    op: i32,
    target_fd: i32,
    event: *mut libc::epoll_event,
) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::epoll_ctl, fd, op, target_fd, event) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn epoll_pwait(
    fd: i32,
    events: *mut libc::epoll_event,
    maxevents: i32,
    timeout: i32,
    sigmask: *const u64,
    sigsetsize: usize,
) -> Result<i32, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::epoll_pwait,
            fd,
            events,
            maxevents,
            timeout,
            sigmask,
            sigsetsize
        )
    }
    .map(|result| result as i32)
    .map_err(rawsys_errno)
}

pub fn epoll_pwait2(
    fd: i32,
    events: *mut libc::epoll_event,
    maxevents: i32,
    timeout: *const HostTimespec,
    sigmask: *const u64,
    sigsetsize: usize,
) -> Result<i32, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::epoll_pwait2,
            fd,
            events,
            maxevents,
            timeout,
            sigmask,
            sigsetsize
        )
    }
    .map(|result| result as i32)
    .map_err(rawsys_errno)
}

pub fn getpgrp() -> Result<i32, i32> {
    getpgid(0)
}

pub fn setsid() -> Result<i32, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::setsid) }
        .map(|result| result as i32)
        .map_err(rawsys_errno)
}

pub fn umask(mask: u32) -> u32 {
    unsafe { rawsys_linux::raw_syscall!(rawsys_linux::Sysno::umask, mask) as u32 }
}

pub fn fill_random(buf: &mut [u8]) -> Result<(), i32> {
    let mut offset = 0;
    while offset < buf.len() {
        match unsafe {
            rawsys_linux::syscall!(
                rawsys_linux::Sysno::getrandom,
                buf[offset..].as_mut_ptr(),
                buf.len() - offset,
                0_u32
            )
        } {
            Ok(0) => return Err(abi::EIO),
            Ok(count) => offset += count as usize,
            Err(err) if rawsys_errno(err) == abi::EINTR => {}
            Err(err) => return Err(rawsys_errno(err)),
        }
    }
    Ok(())
}

pub fn getrandom(buf: &mut [u8], flags: u32) -> Result<usize, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::getrandom,
            buf.as_mut_ptr(),
            buf.len(),
            flags
        )
    }
    .map(|count| count as usize)
    .map_err(rawsys_errno)
}

pub fn uname() -> Result<HostUtsname, i32> {
    let mut uname = MaybeUninit::<HostUtsname>::uninit();
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::uname, uname.as_mut_ptr()) }
        .map_err(rawsys_errno)?;

    unsafe {
        // SAFETY: the successful syscall initialized the struct.
        Ok(uname.assume_init())
    }
}

pub fn clock_gettime(clock_id: i32) -> Result<HostTimespec, i32> {
    let mut timespec = MaybeUninit::<HostTimespec>::uninit();
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::clock_gettime,
            clock_id,
            timespec.as_mut_ptr()
        )
    }
    .map_err(rawsys_errno)?;

    unsafe {
        // SAFETY: the successful syscall initialized the struct.
        Ok(timespec.assume_init())
    }
}

pub fn clock_getres(clock_id: i32) -> Result<HostTimespec, i32> {
    let mut timespec = MaybeUninit::<HostTimespec>::uninit();
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::clock_getres,
            clock_id,
            timespec.as_mut_ptr()
        )
    }
    .map_err(rawsys_errno)?;

    unsafe {
        // SAFETY: the successful syscall initialized the struct.
        Ok(timespec.assume_init())
    }
}

pub fn getcpu() -> Result<(u32, u32), i32> {
    let mut cpu = MaybeUninit::<u32>::uninit();
    let mut node = MaybeUninit::<u32>::uninit();
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::getcpu,
            cpu.as_mut_ptr(),
            node.as_mut_ptr(),
            core::ptr::null::<u8>()
        )
    }
    .map_err(rawsys_errno)?;

    unsafe {
        // SAFETY: the successful syscall initialized both output words.
        Ok((cpu.assume_init(), node.assume_init()))
    }
}

pub fn clock_nanosleep(
    clock_id: i32,
    flags: i32,
    request: &HostTimespec,
    remain: Option<&mut HostTimespec>,
) -> Result<(), i32> {
    let remain_ptr = remain.map_or(core::ptr::null_mut(), |value| value as *mut HostTimespec);
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::clock_nanosleep,
            clock_id,
            flags,
            request as *const HostTimespec,
            remain_ptr
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn setitimer(
    which: i32,
    new_value: Option<&abi::HostItimerval>,
    old_value: Option<&mut abi::HostItimerval>,
) -> Result<(), i32> {
    let new_ptr = new_value.map_or(core::ptr::null(), |value| value as *const _);
    let old_ptr = old_value.map_or(core::ptr::null_mut(), |value| value as *mut _);
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::setitimer, which, new_ptr, old_ptr) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn rt_sigprocmask(
    how: i32,
    set: *const u64,
    oldset: *mut u64,
    sigsetsize: usize,
) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::rt_sigprocmask,
            how,
            set,
            oldset,
            sigsetsize
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn rt_sigtimedwait(
    set: *const u64,
    info: *mut libc::siginfo_t,
    timeout: *const HostTimespec,
    sigsetsize: usize,
) -> Result<i32, i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::rt_sigtimedwait,
            set,
            info,
            timeout,
            sigsetsize
        )
    }
    .map(|signal| signal as i32)
    .map_err(rawsys_errno)
}

pub fn rt_sigsuspend(set: *const u64, sigsetsize: usize) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::rt_sigsuspend, set, sigsetsize) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn rt_sigpending(set: *mut u64, sigsetsize: usize) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::rt_sigpending, set, sigsetsize) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn timerfd_create(clockid: i32, flags: i32) -> Result<i32, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::timerfd_create, clockid, flags) }
        .map(|fd| fd as i32)
        .map_err(rawsys_errno)
}

pub fn timerfd_settime(
    fd: i32,
    flags: i32,
    new_value: *const abi::HostItimerspec,
    old_value: *mut abi::HostItimerspec,
) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::timerfd_settime,
            fd,
            flags,
            new_value,
            old_value
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn timerfd_gettime(fd: i32, current_value: *mut abi::HostItimerspec) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::timerfd_gettime, fd, current_value) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn utimensat(
    dirfd: i32,
    path: *const i8,
    times: *const abi::HostTimespec,
    flags: i32,
) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::utimensat, dirfd, path, times, flags) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn rt_sigaction(
    signal: i32,
    new_action: Option<&abi::HostKernelSigAction>,
    old_action: Option<&mut abi::HostKernelSigAction>,
) -> Result<(), i32> {
    let new_ptr = new_action.map_or(core::ptr::null(), |action| action as *const _);
    let old_ptr = old_action.map_or(core::ptr::null_mut(), |action| action as *mut _);
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::rt_sigaction,
            signal,
            new_ptr,
            old_ptr,
            core::mem::size_of::<abi::HostKernelSigSet>()
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn kill(pid: i32, signal: i32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::kill, pid, signal) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn tkill(tid: u64, signal: i32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::tkill, tid, signal) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn tgkill(tgid: u64, tid: u64, signal: i32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::tgkill, tgid, tid, signal) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn sigaltstack(
    new_stack: Option<&abi::HostSignalStack>,
    old_stack: Option<&mut abi::HostSignalStack>,
) -> Result<(), i32> {
    let new_ptr = new_stack.map_or(core::ptr::null(), |stack| stack as *const _);
    let old_ptr = old_stack.map_or(core::ptr::null_mut(), |stack| stack as *mut _);
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::sigaltstack, new_ptr, old_ptr) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn page_size() -> u64 {
    cached_auxv_value(&PAGE_SIZE_CACHE, AUXV_AT_PAGESZ, FALLBACK_PAGE_SIZE)
}

pub fn clock_ticks_per_second() -> u64 {
    cached_auxv_value(&CLOCK_TICKS_CACHE, AUXV_AT_CLKTCK, FALLBACK_CLOCK_TICKS)
}

fn cached_auxv_value(cache: &AtomicU64, key: usize, fallback: u64) -> u64 {
    let cached = cache.load(Ordering::Relaxed);
    if cached != 0 {
        return cached;
    }

    let value = auxv_value(key).unwrap_or(fallback);
    cache.store(value, Ordering::Relaxed);
    value
}

pub fn auxv_value(key: usize) -> Option<u64> {
    let path = unsafe {
        // SAFETY: static NUL-terminated path bytes.
        CStr::from_bytes_with_nul_unchecked(AUXV_PATH)
    };
    let fd = open(path, abi::O_RDONLY | abi::O_CLOEXEC, 0).ok()?;
    let mut entry = [0_u8; AUXV_ENTRY_LEN];
    loop {
        let present = read_exact_or_eof(fd, &mut entry).ok()?;
        if !present {
            break;
        }

        let key_bytes = entry[..core::mem::size_of::<usize>()].try_into().ok()?;
        let value_bytes = entry[core::mem::size_of::<usize>()..].try_into().ok()?;
        let entry_key = usize::from_ne_bytes(key_bytes);
        let entry_value = usize::from_ne_bytes(value_bytes);
        if entry_key == 0 {
            break;
        }
        if entry_key == key {
            close_quietly(fd);
            return Some(entry_value as u64);
        }
    }
    close_quietly(fd);
    None
}

pub fn prctl(option: i32, arg2: usize, arg3: usize, arg4: usize, arg5: usize) -> Result<i32, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::prctl, option, arg2, arg3, arg4, arg5) }
        .map(|result| result as i32)
        .map_err(rawsys_errno)
}

pub fn ioctl(fd: i32, request: u64, arg: usize) -> Result<i32, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::ioctl, fd, request as usize, arg) }
        .map(|result| result as i32)
        .map_err(rawsys_errno)
}

pub fn capget(
    header: &mut GuestCapabilityHeader,
    data: *mut GuestCapabilityData,
) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::capget, header as *mut _, data) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn capset(header: &GuestCapabilityHeader, data: *const GuestCapabilityData) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::capset, header as *const _, data) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn eventfd2(initval: u32, flags: i32) -> Result<i32, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::eventfd2, initval, flags) }
        .map(|fd| fd as i32)
        .map_err(rawsys_errno)
}

pub fn execveat(
    dirfd: i32,
    pathname: &CStr,
    argv: *const *const c_char,
    envp: *const *const c_char,
    flags: i32,
) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::execveat,
            dirfd,
            pathname.as_ptr(),
            argv,
            envp,
            flags
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn set_robust_list(head: *mut c_void, len: usize) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::set_robust_list, head, len) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub(crate) fn set_tid_address(address: *mut u32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::set_tid_address, address) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn dup2(oldfd: i32, newfd: i32) -> Result<i32, i32> {
    if oldfd == newfd {
        return fcntl(oldfd, 1, 0).map(|_| newfd);
    }
    dup3(oldfd, newfd, 0)
}

pub fn dup3(oldfd: i32, newfd: i32, flags: i32) -> Result<i32, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::dup3, oldfd, newfd, flags) }
        .map(|fd| fd as i32)
        .map_err(rawsys_errno)
}

pub fn pipe2(fds: &mut [i32; 2], flags: i32) -> Result<(), i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::pipe2, fds.as_mut_ptr(), flags) }
        .map(|_| ())
        .map_err(rawsys_errno)
}

pub fn prlimit64(
    pid: i32,
    resource: u32,
    new_limit: Option<&HostRlimit>,
    old_limit: Option<&mut HostRlimit>,
) -> Result<(), i32> {
    let new_ptr = new_limit.map_or(core::ptr::null(), |limit| limit as *const HostRlimit);
    let old_ptr = old_limit.map_or(core::ptr::null_mut(), |limit| limit as *mut HostRlimit);
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::prlimit64,
            pid,
            resource,
            new_ptr,
            old_ptr
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub unsafe fn spawn_host_thread(
    flags: usize,
    stack_top: *mut c_void,
    parent_tid: *mut u32,
    child_tid: *mut u32,
    entry: HostThreadEntry,
    arg: *mut c_void,
) -> Result<u64, i32> {
    // Each task sharing the VM needs its own allocator cache, including
    // CLONE_VM children outside the parent's thread group.
    let flags = flags | abi::CLONE_SETTLS;
    let child_stack = (stack_top as usize)
        .checked_sub(core::mem::size_of::<usize>() * 2)
        .ok_or(abi::EINVAL)? as *mut usize;
    unsafe {
        child_stack.write(arg as usize);
        child_stack.add(1).write(entry as usize);
    }

    let result: i64;
    unsafe {
        asm!(
            "mov x8, {sys_clone}",
            "svc #0",
            "cbnz x0, 2f",
            "ldr x0, [sp]",
            "ldr x16, [sp, #8]",
            "br x16",
            "2:",
            sys_clone = const rawsys_linux::Sysno::clone as usize,
            inlateout("x0") flags => result,
            in("x1") child_stack,
            in("x2") parent_tid,
            in("x3") child_stack,
            in("x4") child_tid,
            lateout("x8") _,
            clobber_abi("C"),
        );
    }

    if result < 0 {
        Err((-result) as i32)
    } else {
        Ok(result as u64)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum HostCloneProcessResult {
    Parent(u64),
    Child,
}

pub unsafe fn spawn_host_process(
    flags: usize,
    child_stack: *mut c_void,
    parent_tid: *mut u32,
    tls: *mut c_void,
    child_tid: *mut u32,
) -> Result<HostCloneProcessResult, i32> {
    let result = unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::clone,
            flags,
            child_stack,
            parent_tid,
            tls,
            child_tid
        )
    }
    .map_err(rawsys_errno)? as i64;

    if result == 0 {
        Ok(HostCloneProcessResult::Child)
    } else {
        Ok(HostCloneProcessResult::Parent(result as u64))
    }
}

pub fn futex_wake_one(addr: *mut u32) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::futex,
            addr,
            FUTEX_WAKE,
            1_i32,
            0,
            0,
            0
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn futex_wake_all(addr: *mut u32) -> Result<(), i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::futex,
            addr,
            FUTEX_WAKE,
            i32::MAX,
            0,
            0,
            0
        )
    }
    .map(|_| ())
    .map_err(rawsys_errno)
}

pub fn futex(
    addr: *mut u32,
    op: u32,
    val: u32,
    arg4: usize,
    addr2: *mut u32,
    val3: u32,
) -> Result<i32, i32> {
    unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::futex, addr, op, val, arg4, addr2, val3) }
        .map(|value| value as i32)
        .map_err(rawsys_errno)
}

pub fn exit_group(code: i32) -> ! {
    unsafe {
        rawsys_linux::raw_syscall!(rawsys_linux::Sysno::exit_group, code);
    }
    loop {
        core::hint::spin_loop();
    }
}

pub fn exit_thread(code: i32) -> ! {
    unsafe {
        rawsys_linux::raw_syscall!(rawsys_linux::Sysno::exit, code);
    }
    loop {
        core::hint::spin_loop();
    }
}

/// # Safety
/// The mapping must be the caller's private stack, including its guard.
/// Signals must be blocked and all thread cleanup must have completed.
pub(crate) unsafe fn unmap_stack_and_exit(
    base: *mut c_void,
    len: usize,
    code: i32,
    group: bool,
) -> ! {
    let syscall = if group {
        rawsys_linux::Sysno::exit_group
    } else {
        rawsys_linux::Sysno::exit
    };
    // Keep both syscalls in one block. Once munmap succeeds even a spill
    // or a function epilogue would access a stack we no longer own.
    unsafe {
        asm!(
            "svc #0",
            "mov x0, x2",
            "mov x8, x3",
            "svc #0",
            "brk #0",
            in("x0") base,
            in("x1") len,
            in("x2") code as usize,
            in("x3") syscall as usize,
            in("x8") rawsys_linux::Sysno::munmap as usize,
            options(noreturn, nostack),
        );
    }
}

fn read_exact_or_eof(fd: i32, buf: &mut [u8]) -> Result<bool, i32> {
    let mut offset = 0;
    while offset < buf.len() {
        match read(fd, &mut buf[offset..]) {
            Ok(0) if offset == 0 => return Ok(false),
            Ok(0) => return Err(abi::EIO),
            Ok(count) => offset += count,
            Err(errno) if errno == abi::EINTR => {}
            Err(errno) => return Err(errno),
        }
    }
    Ok(true)
}

fn rawsys_errno(err: rawsys_linux::Errno) -> i32 {
    err.into_raw()
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ffi::c_void;
    use core::sync::atomic::{AtomicU32, Ordering};
    use std::thread;
    use std::time::Duration;

    const TEST_THREAD_CLONE_FLAGS: usize = (libc::CLONE_VM
        | libc::CLONE_FS
        | libc::CLONE_FILES
        | libc::CLONE_SIGHAND
        | libc::CLONE_SYSVSEM
        | libc::CLONE_THREAD) as usize;

    struct TestThread {
        base: *mut c_void,
        len: usize,
        done: AtomicU32,
    }

    unsafe extern "C" fn test_thread_entry(arg: *mut c_void) -> ! {
        let task = unsafe { &*arg.cast::<TestThread>() };
        let mask = u64::MAX;
        if rt_sigprocmask(
            abi::SIG_SETMASK,
            &mask,
            core::ptr::null_mut(),
            size_of::<u64>(),
        )
        .is_err()
            || set_tid_address(task.done.as_ptr()).is_err()
        {
            exit_thread(1);
        }
        unsafe { unmap_stack_and_exit(task.base, task.len, 0, false) }
    }

    #[test]
    fn host_thread_unmaps_its_stack_before_clearing_the_final_tid() {
        let stack_len = 1024 * 1024;
        // Keep the mapping away from the ordinary mmap area so concurrent
        // tests are unlikely to reuse the range before mincore checks it.
        let stack = mmap(
            0x6000_1230_0000_usize as *mut c_void,
            stack_len,
            abi::PROT_READ | abi::PROT_WRITE,
            abi::MAP_PRIVATE | abi::MAP_ANON,
            -1,
            0,
        )
        .unwrap_or_else(|errno| panic!("stack mmap failed: {errno}"));
        let stack_top = (stack as usize + stack_len) as *mut c_void;
        let original = AtomicU32::new(0);
        let task = TestThread {
            base: stack,
            len: stack_len,
            done: AtomicU32::new(1),
        };

        let tid = unsafe {
            spawn_host_thread(
                TEST_THREAD_CLONE_FLAGS
                    | crate::LinuxCloneFlags::PARENT_SETTID.bits() as usize
                    | crate::LinuxCloneFlags::CHILD_CLEARTID.bits() as usize,
                stack_top,
                original.as_ptr(),
                original.as_ptr(),
                test_thread_entry,
                core::ptr::from_ref(&task).cast_mut().cast(),
            )
        }
        .unwrap_or_else(|errno| panic!("spawn_host_thread failed: {errno}"));
        assert!(tid > 0);

        for _ in 0..1000 {
            if task.done.load(Ordering::Acquire) == 0 {
                assert_eq!(original.load(Ordering::Acquire), tid as u32);
                let mut pages = [0_u8; 256];
                assert_eq!(
                    mincore(stack, stack_len, pages.as_mut_ptr()),
                    Err(abi::ENOMEM)
                );
                return;
            }
            thread::sleep(Duration::from_millis(1));
        }

        panic!("host thread did not clear its final TID");
    }
}
