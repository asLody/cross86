use super::fd::FdSyscalls;
use super::fs::FileSyscalls;
use super::io::IoSyscalls;
use super::memory::{MemorySyscalls, MmapArgs};
use super::net::NetworkSyscalls;
use super::numbers::X86Sysno;
use super::path::PathSyscalls;
use super::time::TimeSyscalls;
use super::*;
use crate::abi::{GuestItimerspec32, GuestX86SigInfo, HostStat, HostStatfs};
use crate::seccomp::SeccompData;
use crate::thread::SegmentBaseRegister;
use core::ffi::c_long;

const X86_USER_DESC_READ_EXEC_ONLY: u32 = 1 << 3;
const X86_USER_DESC_SEG_32BIT: u32 = 1 << 0;
const X86_USER_DESC_LIMIT_IN_PAGES: u32 = 1 << 4;
const X86_USER_DESC_SEG_NOT_PRESENT: u32 = 1 << 5;
const X86_USER_DESC_USEABLE: u32 = 1 << 6;
const X86_MMAP2_PAGE_SHIFT: u32 = 12;
const X86_IPC_SEMOP: u32 = 1;
const X86_IPC_SEMGET: u32 = 2;
const X86_IPC_SEMCTL: u32 = 3;
const X86_IPC_SEMTIMEDOP: u32 = 4;
const X86_IPC_MSGSND: u32 = 11;
const X86_IPC_MSGRCV: u32 = 12;
const X86_IPC_MSGGET: u32 = 13;
const X86_IPC_MSGCTL: u32 = 14;
const X86_IPC_SHMAT: u32 = 21;
const X86_IPC_SHMDT: u32 = 22;
const X86_IPC_SHMGET: u32 = 23;
const X86_IPC_SHMCTL: u32 = 24;
const X86_IPC_CMD_MASK: u64 = 0xff;
const X86_IPC_RMID: u64 = 0;
const X86_IPC_GETPID: u64 = 11;
const X86_IPC_GETVAL: u64 = 12;
const X86_IPC_GETALL: u64 = 13;
const X86_IPC_GETNCNT: u64 = 14;
const X86_IPC_GETZCNT: u64 = 15;
const X86_IPC_SETVAL: u64 = 16;
const X86_IPC_SETALL: u64 = 17;
const HOST_MSG_TYPE_SIZE: usize = size_of::<i64>();

#[inline]
const fn compat_long_arg(value: u64) -> u64 {
    (value as u32 as i32 as i64) as u64
}
const X86_SOCKETCALL_SOCKET: u32 = 1;
const X86_SOCKETCALL_BIND: u32 = 2;
const X86_SOCKETCALL_CONNECT: u32 = 3;
const X86_SOCKETCALL_LISTEN: u32 = 4;
const X86_SOCKETCALL_ACCEPT: u32 = 5;
const X86_SOCKETCALL_GETSOCKNAME: u32 = 6;
const X86_SOCKETCALL_GETPEERNAME: u32 = 7;
const X86_SOCKETCALL_SOCKETPAIR: u32 = 8;
const X86_SOCKETCALL_SEND: u32 = 9;
const X86_SOCKETCALL_RECV: u32 = 10;
const X86_SOCKETCALL_SENDTO: u32 = 11;
const X86_SOCKETCALL_RECVFROM: u32 = 12;
const X86_SOCKETCALL_SHUTDOWN: u32 = 13;
const X86_SOCKETCALL_SETSOCKOPT: u32 = 14;
const X86_SOCKETCALL_GETSOCKOPT: u32 = 15;
const X86_SOCKETCALL_SENDMSG: u32 = 16;
const X86_SOCKETCALL_RECVMSG: u32 = 17;
const X86_SOCKETCALL_ACCEPT4: u32 = 18;
const X86_SOCKETCALL_RECVMMSG: u32 = 19;
const X86_SOCKETCALL_SENDMMSG: u32 = 20;
const X86_STATFS64_SIZE: u64 = core::mem::size_of::<GuestStatfs64X86>() as u64;

#[derive(Copy, Clone, Debug)]
pub(crate) struct X86SyscallArgs {
    number: u64,
    rip: u64,
    ebx: u64,
    ecx: u64,
    edx: u64,
    esi: u64,
    edi: u64,
    ebp: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
struct GuestMmapArgs32 {
    addr: u32,
    len: u32,
    prot: u32,
    flags: u32,
    fd: u32,
    offset: u32,
}

#[repr(C, packed(4))]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
struct GuestStat64X86 {
    st_dev: u64,
    pad0: [u8; 4],
    old_st_ino: u32,
    st_mode: u32,
    st_nlink: u32,
    st_uid: u32,
    st_gid: u32,
    st_rdev: u64,
    pad3: [u8; 4],
    st_size: i64,
    st_blksize: u32,
    st_blocks: u64,
    st_atime: u32,
    st_atime_nsec: u32,
    st_mtime: u32,
    st_mtime_nsec: u32,
    st_ctime: u32,
    st_ctime_nsec: u32,
    st_ino: u64,
}

#[repr(C, packed(4))]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
struct GuestStatfs64X86 {
    f_type: i32,
    f_bsize: i32,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_fsid: [i32; 2],
    f_namelen: i32,
    f_frsize: i32,
    f_flags: i32,
    f_spare: [i32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
struct GuestTimespec64X86 {
    tv_sec: i64,
    tv_nsec: i64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
struct GuestTimeval32X86 {
    tv_sec: i32,
    tv_usec: i32,
}

impl GuestTimeval32X86 {
    fn from_host(value: libc::timeval) -> Self {
        Self {
            tv_sec: host_long_to_i386(value.tv_sec),
            tv_usec: host_long_to_i386(value.tv_usec),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
struct GuestRusage32X86 {
    ru_utime: GuestTimeval32X86,
    ru_stime: GuestTimeval32X86,
    ru_maxrss: i32,
    ru_ixrss: i32,
    ru_idrss: i32,
    ru_isrss: i32,
    ru_minflt: i32,
    ru_majflt: i32,
    ru_nswap: i32,
    ru_inblock: i32,
    ru_oublock: i32,
    ru_msgsnd: i32,
    ru_msgrcv: i32,
    ru_nsignals: i32,
    ru_nvcsw: i32,
    ru_nivcsw: i32,
}

impl GuestRusage32X86 {
    fn from_host(value: HostRusage) -> Self {
        Self {
            ru_utime: GuestTimeval32X86::from_host(value.ru_utime),
            ru_stime: GuestTimeval32X86::from_host(value.ru_stime),
            ru_maxrss: host_long_to_i386(value.ru_maxrss),
            ru_ixrss: host_long_to_i386(value.ru_ixrss),
            ru_idrss: host_long_to_i386(value.ru_idrss),
            ru_isrss: host_long_to_i386(value.ru_isrss),
            ru_minflt: host_long_to_i386(value.ru_minflt),
            ru_majflt: host_long_to_i386(value.ru_majflt),
            ru_nswap: host_long_to_i386(value.ru_nswap),
            ru_inblock: host_long_to_i386(value.ru_inblock),
            ru_oublock: host_long_to_i386(value.ru_oublock),
            ru_msgsnd: host_long_to_i386(value.ru_msgsnd),
            ru_msgrcv: host_long_to_i386(value.ru_msgrcv),
            ru_nsignals: host_long_to_i386(value.ru_nsignals),
            ru_nvcsw: host_long_to_i386(value.ru_nvcsw),
            ru_nivcsw: host_long_to_i386(value.ru_nivcsw),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
struct GuestItimerval32X86 {
    it_interval: GuestTimeval32X86,
    it_value: GuestTimeval32X86,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
struct GuestOldSelectArgs32 {
    nfds: i32,
    readfds: u32,
    writefds: u32,
    exceptfds: u32,
    timeout: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
struct GuestTms32 {
    tms_utime: i32,
    tms_stime: i32,
    tms_cutime: i32,
    tms_cstime: i32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
struct GuestStack32 {
    ss_sp: u32,
    ss_flags: i32,
    ss_size: u32,
}

#[repr(C, packed(4))]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
struct GuestSigAction32 {
    handler: u32,
    flags: u32,
    restorer: u32,
    mask: u64,
}

macro_rules! dispatch_x86_result {
    ($thread:expr, $guest:expr, $syscall:expr, $body:expr) => {{
        let result = $body;
        finish_x86_result($thread, $guest, $syscall, result)
    }};
}

impl X86SyscallArgs {
    pub(crate) fn capture(guest: &GuestContext) -> Self {
        Self {
            number: low32(guest.gpr[Gpr::Rax.index()]),
            rip: guest.rip,
            ebx: low32(guest.gpr[Gpr::Rbx.index()]),
            ecx: low32(guest.gpr[Gpr::Rcx.index()]),
            edx: low32(guest.gpr[Gpr::Rdx.index()]),
            esi: low32(guest.gpr[Gpr::Rsi.index()]),
            edi: low32(guest.gpr[Gpr::Rdi.index()]),
            ebp: low32(guest.gpr[Gpr::Rbp.index()]),
        }
    }

    pub(crate) const fn number(self) -> u64 {
        self.number
    }

    pub(crate) const fn arg0(self) -> u64 {
        self.ebx
    }

    pub(crate) const fn arg1(self) -> u64 {
        self.ecx
    }

    pub(crate) const fn arg2(self) -> u64 {
        self.edx
    }

    pub(crate) const fn arg3(self) -> u64 {
        self.esi
    }

    pub(crate) const fn arg4(self) -> u64 {
        self.edi
    }

    #[cfg(test)]
    pub(crate) const fn new_for_test(
        number: u64,
        ebx: u64,
        ecx: u64,
        edx: u64,
        esi: u64,
        edi: u64,
        ebp: u64,
    ) -> Self {
        Self {
            number,
            rip: 0,
            ebx,
            ecx,
            edx,
            esi,
            edi,
            ebp,
        }
    }

    const fn ebx_i32(self) -> i32 {
        self.ebx as u32 as i32
    }

    const fn ecx_i32(self) -> i32 {
        self.ecx as u32 as i32
    }

    const fn edx_i32(self) -> i32 {
        self.edx as u32 as i32
    }

    const fn esi_i32(self) -> i32 {
        self.esi as u32 as i32
    }

    const fn edi_i32(self) -> i32 {
        self.edi as u32 as i32
    }

    const fn ebp_i32(self) -> i32 {
        self.ebp as u32 as i32
    }

    const fn pread_offset(self) -> u64 {
        ((self.edi as u32 as u64) << 32) | self.esi as u32 as u64
    }

    const fn fadvise64_offset(self) -> u64 {
        u64_from_i386_pair(self.ecx, self.edx)
    }

    const fn fadvise64_len(self) -> u64 {
        self.esi as u32 as u64
    }

    const fn fadvise64_64_len(self) -> u64 {
        u64_from_i386_pair(self.esi, self.edi)
    }

    const fn fallocate_offset(self) -> u64 {
        u64_from_i386_pair(self.edx, self.esi)
    }

    const fn fallocate_len(self) -> u64 {
        u64_from_i386_pair(self.edi, self.ebp)
    }
}

const fn u64_from_i386_pair(low: u64, high: u64) -> u64 {
    ((high as u32 as u64) << 32) | low as u32 as u64
}

impl GuestStat64X86 {
    fn from_host(stat: HostStat) -> Self {
        Self {
            st_dev: stat.st_dev,
            pad0: [0; 4],
            old_st_ino: stat.st_ino as u32,
            st_mode: stat.st_mode,
            st_nlink: stat.st_nlink as u32,
            st_uid: stat.st_uid,
            st_gid: stat.st_gid,
            st_rdev: stat.st_rdev,
            pad3: [0; 4],
            st_size: stat.st_size,
            st_blksize: stat.st_blksize as u32,
            st_blocks: stat.st_blocks as u64,
            st_atime: stat.st_atime as u32,
            st_atime_nsec: stat.st_atime_nsec as u32,
            st_mtime: stat.st_mtime as u32,
            st_mtime_nsec: stat.st_mtime_nsec as u32,
            st_ctime: stat.st_ctime as u32,
            st_ctime_nsec: stat.st_ctime_nsec as u32,
            st_ino: stat.st_ino,
        }
    }
}

impl GuestStatfs64X86 {
    fn from_host(stat: HostStatfs) -> Self {
        Self {
            f_type: stat.f_type as i32,
            f_bsize: stat.f_bsize as i32,
            f_blocks: stat.f_blocks,
            f_bfree: stat.f_bfree,
            f_bavail: stat.f_bavail,
            f_files: stat.f_files,
            f_ffree: stat.f_ffree,
            f_fsid: stat.f_fsid.__val,
            f_namelen: stat.f_namelen as i32,
            f_frsize: stat.f_frsize as i32,
            f_flags: 0,
            f_spare: [0; 4],
        }
    }
}

impl GuestSigAction32 {
    const fn from_guest(value: GuestSigAction) -> Self {
        Self {
            handler: value.handler as u32,
            flags: value.flags as u32,
            restorer: value.restorer as u32,
            mask: value.mask.value,
        }
    }

    const fn to_guest(self) -> GuestSigAction {
        GuestSigAction {
            handler: self.handler as u64,
            flags: self.flags as u64,
            restorer: self.restorer as u64,
            mask: GuestSaMask { value: self.mask },
        }
    }
}

impl GuestTimespec64X86 {
    fn from_host(value: HostTimespec) -> Self {
        Self {
            tv_sec: value.tv_sec,
            tv_nsec: value.tv_nsec,
        }
    }
}

impl GuestStack32 {
    fn from_guest(value: GuestX64Stack) -> Self {
        Self {
            ss_sp: value.ss_sp as u32,
            ss_flags: value.ss_flags,
            ss_size: value.ss_size as u32,
        }
    }

    fn to_guest(self) -> GuestX64Stack {
        GuestX64Stack {
            ss_sp: u64::from(self.ss_sp),
            ss_flags: self.ss_flags,
            _pad: 0,
            ss_size: u64::from(self.ss_size),
        }
    }
}

impl LinuxSyscallDispatcher {
    pub fn dispatch_x86(
        &self,
        thread: &mut LinuxThread,
        guest: &mut GuestContext,
    ) -> LinuxSyscallOutcome {
        let args = X86SyscallArgs::capture(guest);
        let syscall = X86Sysno::from_nr(args.number);

        if thread.seccomp_ref().filters_installed() {
            let seccomp_data = SeccompData {
                nr: args.number as u32,
                arch: crate::seccomp::AUDIT_ARCH_I386,
                instruction_pointer: args.rip,
                args: [args.ebx, args.ecx, args.edx, args.esi, args.edi, args.ebp],
            };
            if let Some(outcome) =
                self.dispatch_seccomp_filter(thread, guest, args.rip, seccomp_data)
            {
                normalize_x86_rax(guest);
                return outcome;
            }
        }

        let Some(syscall) = syscall else {
            write_x86_result(guest, Err::<u64, _>(ERRNO_ENOSYS));
            return LinuxSyscallOutcome::Continue;
        };

        match syscall {
            X86Sysno::exit => LinuxSyscallOutcome::ThreadExit(args.ebx_i32()),
            X86Sysno::exit_group => LinuxSyscallOutcome::ProcessExit(args.ebx_i32()),
            X86Sysno::fork => LinuxSyscallOutcome::CloneRequested(self.handle_fork(args.rip)),
            X86Sysno::vfork => LinuxSyscallOutcome::CloneRequested(self.handle_vfork(args.rip)),
            X86Sysno::clone => {
                match self.handle_clone(
                    args.ebx,
                    args.ecx,
                    args.edx,
                    args.edi,
                    args.esi,
                    crate::LinuxCloneTlsMode::UserDesc,
                    args.rip,
                ) {
                    Ok(request) => LinuxSyscallOutcome::CloneRequested(request),
                    Err(errno) => {
                        write_x86_result(guest, Err::<u64, _>(errno));
                        LinuxSyscallOutcome::Continue
                    }
                }
            }
            X86Sysno::clone3 => match self.handle_clone3(
                args.ebx,
                args.ecx,
                crate::LinuxCloneTlsMode::UserDesc,
                args.rip,
            ) {
                Ok(request) => LinuxSyscallOutcome::CloneRequested(request),
                Err(errno) => {
                    write_x86_result(guest, Err::<u64, _>(errno));
                    LinuxSyscallOutcome::Continue
                }
            },
            X86Sysno::kill => {
                let outcome =
                    self.dispatch_kill(thread, guest, args.rip, args.ebx_i32(), args.ecx_i32());
                normalize_x86_rax(guest);
                outcome
            }
            X86Sysno::tkill => {
                let outcome =
                    self.dispatch_tkill(thread, guest, args.rip, args.ebx_i32(), args.ecx_i32());
                normalize_x86_rax(guest);
                outcome
            }
            X86Sysno::sigreturn | X86Sysno::rt_sigreturn => {
                match self.handle_sigreturn32(thread, guest) {
                    Ok(resume) => LinuxSyscallOutcome::ResumeHost {
                        continuation: resume.host_continuation,
                        resume_host: resume.resume_host,
                    },
                    Err(errno) => {
                        write_x86_result(guest, Err::<u64, _>(errno));
                        LinuxSyscallOutcome::Continue
                    }
                }
            }
            X86Sysno::tgkill => {
                let outcome = self.dispatch_tgkill(
                    thread,
                    guest,
                    args.rip,
                    args.ebx_i32(),
                    args.ecx_i32(),
                    args.edx_i32(),
                );
                normalize_x86_rax(guest);
                outcome
            }
            X86Sysno::read => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_read(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::write => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_write(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::readv => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_readv32(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::writev => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_writev32(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::preadv => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_preadv32(args.ebx_i32(), args.ecx, args.edx, args.esi, args.edi)
            ),
            X86Sysno::pwritev => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_pwritev32(args.ebx_i32(), args.ecx, args.edx, args.esi, args.edi)
            ),
            X86Sysno::preadv2 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_preadv2_32(
                    args.ebx_i32(),
                    args.ecx,
                    args.edx,
                    args.esi,
                    args.edi,
                    args.ebp_i32()
                )
            ),
            X86Sysno::pwritev2 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_pwritev2_32(
                    args.ebx_i32(),
                    args.ecx,
                    args.edx,
                    args.esi,
                    args.edi,
                    args.ebp_i32()
                )
            ),
            X86Sysno::pread64 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_pread64(args.ebx_i32(), args.ecx, args.edx, args.pread_offset())
            ),
            X86Sysno::pwrite64 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_pwrite64(args.ebx_i32(), args.ecx, args.edx, args.pread_offset())
            ),
            X86Sysno::ugetrlimit => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_getrlimit32(args.ebx as u32, args.ecx, false)
            ),
            X86Sysno::setrlimit => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_setrlimit32(args.ebx as u32, args.ecx)
            ),
            X86Sysno::getrusage => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_getrusage32(args.ebx_i32(), args.ecx)
            ),
            X86Sysno::open => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_openat(abi::AT_FDCWD, args.ebx, args.ecx, args.edx)
            ),
            X86Sysno::openat => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_openat(args.ebx_i32(), args.ecx, args.edx, args.esi)
            ),
            X86Sysno::creat => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_creat(args.ebx, args.ecx)
                )
            }
            X86Sysno::close => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    crate::internal_fd::close_guest_fd(args.ebx_i32())
                )
            }
            X86Sysno::close_range => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                crate::internal_fd::close_guest_range(
                    args.ebx as u32,
                    args.ecx as u32,
                    args.edx as u32
                )
            ),
            X86Sysno::dup => {
                dispatch_x86_result!(thread, guest, syscall, self.handle_dup(args.ebx_i32()))
            }
            X86Sysno::dup2 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_dup2(args.ebx_i32(), args.ecx_i32())
            ),
            X86Sysno::dup3 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_dup3(args.ebx_i32(), args.ecx_i32(), args.edx_i32())
            ),
            X86Sysno::pipe => {
                dispatch_x86_result!(thread, guest, syscall, self.handle_pipe(args.ebx, 0))
            }
            X86Sysno::pipe2 => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_pipe(args.ebx, args.ecx_i32())
                )
            }
            X86Sysno::waitpid => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_wait4(args.ebx_i32(), args.ecx, args.edx_i32(), 0)
            ),
            X86Sysno::wait4 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_wait4(args.ebx_i32(), args.ecx, args.edx_i32(), args.esi)
            ),
            X86Sysno::waitid => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_waitid32(
                    args.ebx as u32,
                    args.ecx,
                    args.edx,
                    args.esi_i32(),
                    args.edi
                )
            ),
            X86Sysno::link => {
                dispatch_x86_result!(thread, guest, syscall, self.handle_link(args.ebx, args.ecx))
            }
            X86Sysno::unlink => {
                dispatch_x86_result!(thread, guest, syscall, self.handle_unlink(args.ebx))
            }
            X86Sysno::rename => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_rename(args.ebx, args.ecx)
                )
            }
            X86Sysno::execve => {
                let result =
                    self.handle_execve(GuestPointerWidth::U32, args.ebx, args.ecx, args.edx);
                write_x86_result(guest, result);
                LinuxSyscallOutcome::Continue
            }
            X86Sysno::chdir => {
                dispatch_x86_result!(thread, guest, syscall, self.handle_chdir(args.ebx))
            }
            X86Sysno::time => {
                dispatch_x86_result!(thread, guest, syscall, self.handle_time32(args.ebx))
            }
            X86Sysno::mknod => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_mknod(args.ebx, args.ecx, args.edx)
                )
            }
            X86Sysno::mkdir => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_mkdir(args.ebx, args.ecx)
                )
            }
            X86Sysno::mkdirat => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_mkdirat(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::rmdir => {
                dispatch_x86_result!(thread, guest, syscall, self.handle_rmdir(args.ebx))
            }
            X86Sysno::chmod => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_chmod(args.ebx, args.ecx)
                )
            }
            X86Sysno::mknodat => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_mknodat(args.ebx_i32(), args.ecx, args.edx, args.esi)
            ),
            X86Sysno::fchownat => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_fchownat(args.ebx_i32(), args.ecx, args.edx, args.esi, args.edi_i32())
            ),
            X86Sysno::futimesat => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_futimesat32(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::lchown => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_lchown(args.ebx, args.ecx, args.edx)
            ),
            X86Sysno::ftruncate => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_ftruncate(args.ebx_i32(), compat_long_arg(args.ecx))
            ),
            X86Sysno::ftruncate64 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_ftruncate(
                    args.ebx_i32(),
                    (u64::from(args.edx as u32) << 32) | u64::from(args.ecx as u32)
                )
            ),
            X86Sysno::flock => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    hostcalls::flock(args.ebx_i32(), args.ecx_i32())
                )
            }
            X86Sysno::fdatasync => {
                dispatch_x86_result!(thread, guest, syscall, hostcalls::fdatasync(args.ebx_i32()))
            }
            X86Sysno::fadvise64 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_fadvise64(
                    args.ebx_i32(),
                    args.fadvise64_offset(),
                    args.fadvise64_len(),
                    args.edi_i32()
                )
            ),
            X86Sysno::fadvise64_64 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_fadvise64(
                    args.ebx_i32(),
                    args.fadvise64_offset(),
                    args.fadvise64_64_len(),
                    args.ebp_i32()
                )
            ),
            X86Sysno::fallocate => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_fallocate(
                    args.ebx_i32(),
                    args.ecx_i32(),
                    args.fallocate_offset(),
                    args.fallocate_len()
                )
            ),
            X86Sysno::ioctl => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_ioctl32(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::ptrace => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_ptrace(GuestMode::X86, args.ebx, args.ecx, args.edx, args.esi)
            ),
            X86Sysno::socketcall => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_socketcall32(args.ebx, args.ecx)
                )
            }
            X86Sysno::ipc => {
                if args.ebx as u32 & 0xffff == X86_IPC_SHMAT {
                    crate::host_tso::share_memory(guest);
                }
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_ipc32(args.ebx, args.ecx, args.edx, args.esi, args.edi, args.ebp)
                )
            }
            X86Sysno::lseek => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_lseek(args.ebx_i32(), compat_long_arg(args.ecx), args.edx_i32())
            ),
            X86Sysno::_llseek => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_llseek32(
                    args.ebx_i32(),
                    args.ecx as u32,
                    args.edx as u32,
                    args.esi,
                    args.edi_i32()
                )
            ),
            X86Sysno::getpid => finish_x86_result(
                thread,
                guest,
                syscall,
                Ok::<u64, i32>(thread.identity().pid),
            ),
            X86Sysno::getppid => {
                finish_x86_result(thread, guest, syscall, Ok::<u64, i32>(hostcalls::getppid()))
            }
            X86Sysno::gettid => finish_x86_result(
                thread,
                guest,
                syscall,
                Ok::<u64, i32>(thread.identity().tid),
            ),
            X86Sysno::getpgrp => dispatch_x86_result!(thread, guest, syscall, hostcalls::getpgrp()),
            X86Sysno::setpgid => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                hostcalls::setpgid(args.ebx_i32(), args.ecx_i32())
            ),
            X86Sysno::getpgid => {
                dispatch_x86_result!(thread, guest, syscall, hostcalls::getpgid(args.ebx_i32()))
            }
            X86Sysno::setsid => dispatch_x86_result!(thread, guest, syscall, hostcalls::setsid()),
            X86Sysno::getsid => {
                dispatch_x86_result!(thread, guest, syscall, hostcalls::getsid(args.ebx_i32()))
            }
            X86Sysno::umask => finish_x86_result(
                thread,
                guest,
                syscall,
                Ok::<u64, i32>(self.handle_umask(args.ebx).into()),
            ),
            X86Sysno::getuid => {
                finish_x86_result(thread, guest, syscall, Ok::<u64, i32>(hostcalls::getuid()))
            }
            X86Sysno::getuid32 => {
                finish_x86_result(thread, guest, syscall, Ok::<u64, i32>(hostcalls::getuid()))
            }
            X86Sysno::getgid => {
                finish_x86_result(thread, guest, syscall, Ok::<u64, i32>(hostcalls::getgid()))
            }
            X86Sysno::getgid32 => {
                finish_x86_result(thread, guest, syscall, Ok::<u64, i32>(hostcalls::getgid()))
            }
            X86Sysno::geteuid => {
                finish_x86_result(thread, guest, syscall, Ok::<u64, i32>(hostcalls::geteuid()))
            }
            X86Sysno::geteuid32 => {
                finish_x86_result(thread, guest, syscall, Ok::<u64, i32>(hostcalls::geteuid()))
            }
            X86Sysno::getegid => {
                finish_x86_result(thread, guest, syscall, Ok::<u64, i32>(hostcalls::getegid()))
            }
            X86Sysno::getegid32 => {
                finish_x86_result(thread, guest, syscall, Ok::<u64, i32>(hostcalls::getegid()))
            }
            X86Sysno::getresuid32 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_getresuid(args.ebx, args.ecx, args.edx)
            ),
            X86Sysno::getresgid32 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_getresgid(args.ebx, args.ecx, args.edx)
            ),
            X86Sysno::access => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_faccessat(abi::AT_FDCWD, args.ebx, args.ecx, 0)
            ),
            X86Sysno::getrlimit => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_getrlimit32(args.ebx as u32, args.ecx, true)
            ),
            X86Sysno::setpriority => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_setpriority(args.ebx_i32(), args.ecx, args.edx_i32())
            ),
            X86Sysno::sysinfo => {
                dispatch_x86_result!(thread, guest, syscall, self.handle_sysinfo32(args.ebx))
            }
            X86Sysno::faccessat => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_faccessat(args.ebx_i32(), args.ecx, args.edx, 0)
            ),
            X86Sysno::faccessat2 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_faccessat(args.ebx_i32(), args.ecx, args.edx, args.esi_i32())
            ),
            X86Sysno::utimensat => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_utimensat32(args.ebx_i32(), args.ecx, args.edx, args.esi_i32())
            ),
            X86Sysno::brk => {
                dispatch_x86_result!(thread, guest, syscall, self.handle_brk(args.ebx))
            }
            X86Sysno::readlink => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_readlinkat(abi::AT_FDCWD, args.ebx, args.ecx, args.edx)
            ),
            X86Sysno::readlinkat => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_readlinkat(args.ebx_i32(), args.ecx, args.edx, args.esi)
            ),
            X86Sysno::unlinkat => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_unlinkat(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::renameat => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_renameat(args.ebx_i32(), args.ecx, args.edx_i32(), args.esi)
            ),
            X86Sysno::linkat => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_linkat(
                    args.ebx_i32(),
                    args.ecx,
                    args.edx_i32(),
                    args.esi,
                    args.edi_i32()
                )
            ),
            X86Sysno::symlinkat => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_symlinkat(args.ebx, args.ecx_i32(), args.edx)
            ),
            X86Sysno::fchmodat => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_fchmodat(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::mmap => {
                dispatch_x86_result!(thread, guest, syscall, self.handle_mmap32(guest, args.ebx))
            }
            X86Sysno::mmap2 => {
                dispatch_x86_result!(thread, guest, syscall, self.handle_mmap2(guest, args))
            }
            X86Sysno::mremap => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_mremap(
                    guest,
                    args.ebx,
                    args.ecx,
                    args.edx,
                    args.esi,
                    ((args.esi & 0x2) != 0).then_some(args.edi)
                )
            ),
            X86Sysno::munmap => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_munmap(guest, args.ebx, args.ecx)
                )
            }
            X86Sysno::mprotect => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_mprotect(guest, args.ebx, args.ecx, args.edx)
                )
            }
            X86Sysno::uname => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_uname(args.ebx, thread.personality())
                )
            }
            X86Sysno::rt_sigaction => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_rt_sigaction32(args.ebx_i32(), args.ecx, args.edx, args.esi)
            ),
            X86Sysno::rt_sigprocmask => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_rt_sigprocmask(thread, args.ebx, args.ecx, args.edx, args.esi)
            ),
            X86Sysno::sigprocmask => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_sigprocmask32(thread, args.ebx, args.ecx, args.edx)
            ),
            X86Sysno::sigaltstack => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_sigaltstack32(thread, args.ebx, args.ecx, guest.gpr[Gpr::Rsp.index()])
            ),
            X86Sysno::getcwd => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_getcwd(args.ebx, args.ecx)
                )
            }
            X86Sysno::stat64 => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_stat64_x86(args.ebx, args.ecx, 0)
                )
            }
            X86Sysno::lstat64 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_stat64_x86(args.ebx, args.ecx, abi::AT_SYMLINK_NOFOLLOW)
            ),
            X86Sysno::fstat64 => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_fstat64_x86(args.ebx_i32(), args.ecx)
                )
            }
            X86Sysno::statfs64 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_statfs64_x86(args.ebx, args.ecx, args.edx)
            ),
            X86Sysno::fstatfs64 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_fstatfs64_x86(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::fstatat64 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_fstatat64_x86(args.ebx_i32(), args.ecx, args.edx, args.esi_i32())
            ),
            X86Sysno::fcntl64 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_fcntl32(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::getdents64 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_getdents64(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::getdents => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_getdents32(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::epoll_create => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    hostcalls::epoll_create(args.ebx_i32())
                )
            }
            X86Sysno::epoll_create1 => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    hostcalls::epoll_create1(args.ebx_i32())
                )
            }
            X86Sysno::epoll_ctl => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_epoll_ctl(args.ebx_i32(), args.ecx_i32(), args.edx_i32(), args.esi)
            ),
            X86Sysno::epoll_wait => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_epoll_pwait(
                    args.ebx_i32(),
                    args.ecx,
                    args.edx_i32(),
                    args.esi_i32(),
                    0,
                    0
                )
            ),
            X86Sysno::epoll_pwait => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_epoll_pwait(
                    args.ebx_i32(),
                    args.ecx,
                    args.edx_i32(),
                    args.esi_i32(),
                    args.edi,
                    args.ebp
                )
            ),
            X86Sysno::eventfd => {
                dispatch_x86_result!(thread, guest, syscall, self.handle_eventfd(args.ebx, 0))
            }
            X86Sysno::eventfd2 => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_eventfd(args.ebx, args.ecx_i32())
                )
            }
            X86Sysno::inotify_init => {
                dispatch_x86_result!(thread, guest, syscall, hostcalls::inotify_init())
            }
            X86Sysno::inotify_init1 => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    hostcalls::inotify_init1(args.ebx_i32())
                )
            }
            X86Sysno::inotify_add_watch => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_inotify_add_watch(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::inotify_rm_watch => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                hostcalls::inotify_rm_watch(args.ebx_i32(), args.ecx_i32())
            ),
            X86Sysno::futex => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_futex32(
                    args.ebx,
                    args.ecx as u32,
                    args.edx as u32,
                    args.esi,
                    args.edi,
                    args.ebp as u32
                )
            ),
            X86Sysno::futex_time64 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_futex(
                    args.ebx,
                    args.ecx as u32,
                    args.edx as u32,
                    args.esi,
                    args.edi,
                    args.ebp as u32
                )
            ),
            X86Sysno::set_thread_area => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_set_thread_area32(thread, guest, args.ebx)
                )
            }
            X86Sysno::get_thread_area => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_get_thread_area32(thread, args.ebx)
                )
            }
            X86Sysno::modify_ldt => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_modify_ldt(thread, args.ebx, args.ecx, args.edx)
                )
            }
            X86Sysno::set_tid_address => {
                thread.set_clear_child_tid((args.ebx != 0).then_some(args.ebx));
                finish_x86_result(
                    thread,
                    guest,
                    syscall,
                    Ok::<u64, i32>(thread.identity().tid),
                )
            }
            X86Sysno::set_robust_list => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_set_robust_list(thread, GuestRobustListAbi::X86, args.ebx, args.ecx)
                    .map(|()| 0_u64)
            ),
            X86Sysno::get_robust_list => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_get_robust_list32(thread, args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::clock_gettime => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_clock_gettime32(args.ebx_i32(), args.ecx)
            ),
            X86Sysno::clock_gettime64 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_clock_gettime64_x86(args.ebx_i32(), args.ecx)
            ),
            X86Sysno::clock_getres => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_clock_getres32(args.ebx_i32(), args.ecx)
            ),
            X86Sysno::clock_getres_time64 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_clock_getres64_x86(args.ebx_i32(), args.ecx)
            ),
            X86Sysno::clock_nanosleep => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_clock_nanosleep32(args.ebx_i32(), args.ecx_i32(), args.edx, args.esi)
            ),
            X86Sysno::timerfd_create => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_timerfd_create(args.ebx_i32(), args.ecx_i32())
            ),
            X86Sysno::timerfd_settime => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_timerfd_settime32(args.ebx_i32(), args.ecx_i32(), args.edx, args.esi)
            ),
            X86Sysno::timerfd_gettime => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_timerfd_gettime32(args.ebx_i32(), args.ecx)
            ),
            X86Sysno::prctl => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_prctl(
                    thread,
                    args.ebx_i32(),
                    args.ecx,
                    args.edx,
                    args.esi,
                    args.edi
                )
            ),
            X86Sysno::sched_yield => {
                dispatch_x86_result!(thread, guest, syscall, hostcalls::sched_yield())
            }
            X86Sysno::sched_getparam => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_sched_getparam(args.ebx_i32(), args.ecx)
            ),
            X86Sysno::sched_setscheduler => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_sched_setscheduler(args.ebx_i32(), args.ecx_i32(), args.edx)
            ),
            X86Sysno::sched_getscheduler => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_sched_getscheduler(args.ebx_i32())
            ),
            X86Sysno::sched_get_priority_max => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                hostcalls::sched_get_priority_max(args.ebx_i32())
            ),
            X86Sysno::sched_get_priority_min => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                hostcalls::sched_get_priority_min(args.ebx_i32())
            ),
            X86Sysno::sched_setaffinity => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_sched_setaffinity(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::sched_getaffinity => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_sched_getaffinity(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::poll => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_poll(args.ebx, args.ecx, args.edx_i32())
                )
            }
            X86Sysno::pselect6 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_pselect6_32(
                    args.ebx_i32(),
                    args.ecx,
                    args.edx,
                    args.esi,
                    args.edi,
                    args.ebp
                )
            ),
            X86Sysno::ppoll => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_ppoll32(args.ebx, args.ecx, args.edx, args.esi, args.edi)
            ),
            X86Sysno::madvise => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_madvise(args.ebx, args.ecx, args.edx_i32())
            ),
            X86Sysno::personality => {
                dispatch_x86_result!(
                    thread,
                    guest,
                    syscall,
                    self.handle_personality(thread, args.ebx)
                )
            }
            X86Sysno::prlimit64 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_prlimit64(args.ebx_i32(), args.ecx as u32, args.edx, args.esi)
            ),
            X86Sysno::getrandom => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_getrandom(args.ebx, args.ecx, args.edx)
            ),
            X86Sysno::memfd_create => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_memfd_create(args.ebx, args.ecx)
            ),
            X86Sysno::statx => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_statx(
                    args.ebx_i32(),
                    args.ecx,
                    args.edx_i32(),
                    args.esi as u32,
                    args.edi
                )
            ),
            X86Sysno::rseq => {
                dispatch_x86_result!(thread, guest, syscall, Err::<u64, _>(ERRNO_ENOSYS))
            }
            X86Sysno::fsync => {
                dispatch_x86_result!(thread, guest, syscall, hostcalls::fsync(args.ebx_i32()))
            }
            X86Sysno::sync => dispatch_x86_result!(thread, guest, syscall, hostcalls::sync()),
            X86Sysno::syncfs => {
                dispatch_x86_result!(thread, guest, syscall, hostcalls::syncfs(args.ebx_i32()))
            }
            X86Sysno::msync => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_msync(args.ebx, args.ecx, args.edx_i32())
            ),
            X86Sysno::mlock => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_mlock(args.ebx, args.ecx)
            ),
            X86Sysno::munlock => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_munlock(args.ebx, args.ecx)
            ),
            X86Sysno::mlockall => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                hostcalls::mlockall(args.ebx_i32())
            ),
            X86Sysno::munlockall => {
                dispatch_x86_result!(thread, guest, syscall, hostcalls::munlockall())
            }
            X86Sysno::truncate => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_truncate(args.ebx, compat_long_arg(args.ecx))
            ),
            X86Sysno::truncate64 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_truncate(args.ebx, u64_from_i386_pair(args.ecx, args.edx))
            ),
            X86Sysno::symlink => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_symlink(args.ebx, args.ecx)
            ),
            X86Sysno::fchmod => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_fchmod(args.ebx_i32(), args.ecx)
            ),
            X86Sysno::fchdir => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_fchdir(args.ebx_i32())
            ),
            X86Sysno::chroot => {
                dispatch_x86_result!(thread, guest, syscall, self.handle_chroot(args.ebx))
            }
            X86Sysno::chown32 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_chown(args.ebx, args.ecx, args.edx)
            ),
            X86Sysno::fchown32 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_fchown(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::lchown32 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_lchown(args.ebx, args.ecx, args.edx)
            ),
            X86Sysno::setuid32 => {
                dispatch_x86_result!(thread, guest, syscall, self.handle_setuid(args.ebx))
            }
            X86Sysno::setgid32 => {
                dispatch_x86_result!(thread, guest, syscall, self.handle_setgid(args.ebx))
            }
            X86Sysno::setreuid32 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                hostcalls::setreuid(args.ebx as u32, args.ecx as u32)
            ),
            X86Sysno::setregid32 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                hostcalls::setregid(args.ebx as u32, args.ecx as u32)
            ),
            X86Sysno::setresuid32 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                hostcalls::setresuid(args.ebx as u32, args.ecx as u32, args.edx as u32)
            ),
            X86Sysno::setresgid32 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                hostcalls::setresgid(args.ebx as u32, args.ecx as u32, args.edx as u32)
            ),
            X86Sysno::setfsuid32 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                hostcalls::setfsuid(args.ebx as u32)
            ),
            X86Sysno::setfsgid32 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                hostcalls::setfsgid(args.ebx as u32)
            ),
            X86Sysno::getgroups32 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_getgroups(args.ebx, args.ecx)
            ),
            X86Sysno::setgroups32 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_setgroups(args.ebx, args.ecx)
            ),
            X86Sysno::nanosleep => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_nanosleep32(args.ebx, args.ecx)
            ),
            X86Sysno::select => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_old_select32(args.ebx)
            ),
            X86Sysno::_newselect => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_select32(args.ebx_i32(), args.ecx, args.edx, args.esi, args.edi)
            ),
            X86Sysno::rt_sigpending => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_rt_sigpending(args.ebx, args.ecx)
            ),
            X86Sysno::rt_sigtimedwait => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_rt_sigtimedwait32(args.ebx, args.ecx, args.edx, args.esi)
            ),
            X86Sysno::rt_sigsuspend => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_rt_sigsuspend(args.ebx, args.ecx)
            ),
            X86Sysno::setitimer => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_setitimer32(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::getitimer => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_getitimer32(args.ebx_i32(), args.ecx)
            ),
            X86Sysno::alarm => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_alarm(args.ebx as u32)
            ),
            X86Sysno::times => {
                dispatch_x86_result!(thread, guest, syscall, self.handle_times32(args.ebx))
            }
            X86Sysno::capget => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_capget(args.ebx, args.ecx)
            ),
            X86Sysno::capset => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_capset(args.ebx, args.ecx)
            ),
            X86Sysno::getcpu => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_getcpu(args.ebx, args.ecx, args.edx)
            ),
            X86Sysno::sendfile => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_sendfile32(args.ebx_i32(), args.ecx_i32(), args.edx, args.esi)
            ),
            X86Sysno::sendfile64 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_sendfile(args.ebx_i32(), args.ecx_i32(), args.edx, args.esi)
            ),
            X86Sysno::copy_file_range => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_copy_file_range(
                    args.ebx_i32(),
                    args.ecx,
                    args.edx_i32(),
                    args.esi,
                    args.edi,
                    args.ebp
                )
            ),
            X86Sysno::socket => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_socket(args.ebx_i32(), args.ecx_i32(), args.edx_i32())
            ),
            X86Sysno::socketpair => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_socketpair(args.ebx_i32(), args.ecx_i32(), args.edx_i32(), args.esi)
            ),
            X86Sysno::bind => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_bind(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::connect => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_connect(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::listen => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_listen(args.ebx_i32(), args.ecx_i32())
            ),
            X86Sysno::accept4 => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_accept4(args.ebx_i32(), args.ecx, args.edx, args.esi_i32())
            ),
            X86Sysno::getsockopt => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_getsockopt32(
                    args.ebx_i32(),
                    args.ecx_i32(),
                    args.edx_i32(),
                    args.esi,
                    args.edi
                )
            ),
            X86Sysno::setsockopt => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_setsockopt32(
                    args.ebx_i32(),
                    args.ecx_i32(),
                    args.edx_i32(),
                    args.esi,
                    args.edi
                )
            ),
            X86Sysno::getsockname => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_getsockname(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::getpeername => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_getpeername(args.ebx_i32(), args.ecx, args.edx)
            ),
            X86Sysno::sendto => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_sendto(
                    args.ebx_i32(),
                    args.ecx,
                    args.edx,
                    args.esi_i32(),
                    args.edi,
                    args.ebp
                )
            ),
            X86Sysno::sendmsg => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_sendmsg32(args.ebx_i32(), args.ecx, args.edx_i32())
            ),
            X86Sysno::recvfrom => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_recvfrom(
                    args.ebx_i32(),
                    args.ecx,
                    args.edx,
                    args.esi_i32(),
                    args.edi,
                    args.ebp
                )
            ),
            X86Sysno::recvmsg => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_recvmsg32(args.ebx_i32(), args.ecx, args.edx_i32())
            ),
            X86Sysno::shutdown => dispatch_x86_result!(
                thread,
                guest,
                syscall,
                self.handle_shutdown(args.ebx_i32(), args.ecx_i32())
            ),
            _ => {
                write_x86_result(guest, Err::<u64, _>(ERRNO_ENOSYS));
                LinuxSyscallOutcome::Continue
            }
        }
    }

    fn handle_llseek32(
        &self,
        fd: i32,
        offset_high: u32,
        offset_low: u32,
        result_addr: u64,
        whence: i32,
    ) -> Result<u64, i32> {
        let offset = (u64::from(offset_high) << 32) | u64::from(offset_low);
        let result = self.handle_lseek(fd, offset, whence)? as u64;
        write_guest_pod(&self.process, result_addr, &result)?;
        Ok(0)
    }

    fn handle_waitid32(
        &self,
        idtype: u32,
        id: u64,
        info_addr: u64,
        options: i32,
        rusage_addr: u64,
    ) -> Result<u64, i32> {
        let mut host_info = MaybeUninit::<libc::siginfo_t>::zeroed();
        let mut host_rusage = MaybeUninit::<HostRusage>::zeroed();
        let rusage_ptr = if rusage_addr == 0 {
            ptr::null_mut()
        } else {
            host_rusage.as_mut_ptr()
        };

        hostcalls::waitid(idtype, id, host_info.as_mut_ptr(), options, rusage_ptr)?;

        if info_addr != 0 {
            let guest_info = guest_siginfo_from_host(unsafe {
                // SAFETY: waitid succeeded and filled siginfo_t.
                host_info.assume_init()
            });
            write_guest_pod(&self.process, info_addr, &GuestX86SigInfo::from(guest_info))?;
        }
        if rusage_addr != 0 {
            let guest_rusage = GuestRusage32X86::from_host(unsafe {
                // SAFETY: waitid succeeded and filled rusage because rusage_addr was non-null.
                host_rusage.assume_init()
            });
            write_guest_pod(&self.process, rusage_addr, &guest_rusage)?;
        }
        Ok(0)
    }

    fn handle_ipc32(
        &self,
        call: u64,
        first: u64,
        second: u64,
        third: u64,
        ptr_addr: u64,
        fifth: u64,
    ) -> Result<u64, i32> {
        let version = call >> 16;
        match call as u32 & 0xffff {
            X86_IPC_SEMOP => hostcalls::semop(first, ptr_addr, second),
            X86_IPC_SEMGET => hostcalls::semget(first, second, third),
            X86_IPC_SEMCTL => self.handle_semctl32(first, second, third, ptr_addr),
            X86_IPC_SEMTIMEDOP => self.handle_semtimedop32(first, ptr_addr, second, fifth),
            X86_IPC_MSGSND => self.handle_msgsnd32(first, ptr_addr, second, third),
            X86_IPC_MSGRCV => self.handle_msgrcv32(version, first, ptr_addr, second, third, fifth),
            X86_IPC_MSGGET => hostcalls::msgget(first, second),
            X86_IPC_MSGCTL => self.handle_msgctl32(first, second, ptr_addr),
            X86_IPC_SHMAT => self.handle_shmat32(version, first, second, third, ptr_addr),
            X86_IPC_SHMDT => self.handle_shmdt(ptr_addr).map(|()| 0),
            X86_IPC_SHMGET => self
                .handle_shmget(first as u32 as i32, second, third as u32 as i32)
                .map(|id| id as u64),
            X86_IPC_SHMCTL => self.handle_shmctl32(first, second, ptr_addr),
            _ => Err(ERRNO_ENOSYS),
        }
    }

    fn read_socketcall_args32<const N: usize>(&self, args_addr: u64) -> Result<[u64; N], i32> {
        let raw = read_guest_pod::<[u32; N]>(&self.process, args_addr)?;
        let mut args = [0_u64; N];
        for i in 0..N {
            args[i] = u64::from(raw[i]);
        }
        Ok(args)
    }

    fn handle_socketcall32(&self, call: u64, args_addr: u64) -> Result<u64, i32> {
        match call as u32 {
            X86_SOCKETCALL_SOCKET => {
                let args = self.read_socketcall_args32::<3>(args_addr)?;
                self.handle_socket(
                    args[0] as u32 as i32,
                    args[1] as u32 as i32,
                    args[2] as u32 as i32,
                )
                .map(|fd| fd as u64)
            }
            X86_SOCKETCALL_BIND => {
                let args = self.read_socketcall_args32::<3>(args_addr)?;
                self.handle_bind(args[0] as u32 as i32, args[1], args[2])
                    .map(|()| 0)
            }
            X86_SOCKETCALL_CONNECT => {
                let args = self.read_socketcall_args32::<3>(args_addr)?;
                self.handle_connect(args[0] as u32 as i32, args[1], args[2])
                    .map(|()| 0)
            }
            X86_SOCKETCALL_LISTEN => {
                let args = self.read_socketcall_args32::<2>(args_addr)?;
                self.handle_listen(args[0] as u32 as i32, args[1] as u32 as i32)
                    .map(|()| 0)
            }
            X86_SOCKETCALL_ACCEPT => {
                let args = self.read_socketcall_args32::<3>(args_addr)?;
                self.handle_accept(args[0] as u32 as i32, args[1], args[2])
                    .map(|fd| fd as u64)
            }
            X86_SOCKETCALL_GETSOCKNAME => {
                let args = self.read_socketcall_args32::<3>(args_addr)?;
                self.handle_getsockname(args[0] as u32 as i32, args[1], args[2])
                    .map(|()| 0)
            }
            X86_SOCKETCALL_GETPEERNAME => {
                let args = self.read_socketcall_args32::<3>(args_addr)?;
                self.handle_getpeername(args[0] as u32 as i32, args[1], args[2])
                    .map(|()| 0)
            }
            X86_SOCKETCALL_SOCKETPAIR => {
                let args = self.read_socketcall_args32::<4>(args_addr)?;
                self.handle_socketpair(
                    args[0] as u32 as i32,
                    args[1] as u32 as i32,
                    args[2] as u32 as i32,
                    args[3],
                )
                .map(|()| 0)
            }
            X86_SOCKETCALL_SEND => {
                let args = self.read_socketcall_args32::<4>(args_addr)?;
                self.handle_sendto(
                    args[0] as u32 as i32,
                    args[1],
                    args[2],
                    args[3] as u32 as i32,
                    0,
                    0,
                )
                .map(|count| count as u64)
            }
            X86_SOCKETCALL_RECV => {
                let args = self.read_socketcall_args32::<4>(args_addr)?;
                self.handle_recvfrom(
                    args[0] as u32 as i32,
                    args[1],
                    args[2],
                    args[3] as u32 as i32,
                    0,
                    0,
                )
                .map(|count| count as u64)
            }
            X86_SOCKETCALL_SENDTO => {
                let args = self.read_socketcall_args32::<6>(args_addr)?;
                self.handle_sendto(
                    args[0] as u32 as i32,
                    args[1],
                    args[2],
                    args[3] as u32 as i32,
                    args[4],
                    args[5],
                )
                .map(|count| count as u64)
            }
            X86_SOCKETCALL_RECVFROM => {
                let args = self.read_socketcall_args32::<6>(args_addr)?;
                self.handle_recvfrom(
                    args[0] as u32 as i32,
                    args[1],
                    args[2],
                    args[3] as u32 as i32,
                    args[4],
                    args[5],
                )
                .map(|count| count as u64)
            }
            X86_SOCKETCALL_SHUTDOWN => {
                let args = self.read_socketcall_args32::<2>(args_addr)?;
                self.handle_shutdown(args[0] as u32 as i32, args[1] as u32 as i32)
                    .map(|()| 0)
            }
            X86_SOCKETCALL_SETSOCKOPT => {
                let args = self.read_socketcall_args32::<5>(args_addr)?;
                self.handle_setsockopt32(
                    args[0] as u32 as i32,
                    args[1] as u32 as i32,
                    args[2] as u32 as i32,
                    args[3],
                    args[4],
                )
                .map(|()| 0)
            }
            X86_SOCKETCALL_GETSOCKOPT => {
                let args = self.read_socketcall_args32::<5>(args_addr)?;
                self.handle_getsockopt32(
                    args[0] as u32 as i32,
                    args[1] as u32 as i32,
                    args[2] as u32 as i32,
                    args[3],
                    args[4],
                )
                .map(|()| 0)
            }
            X86_SOCKETCALL_SENDMSG => {
                let args = self.read_socketcall_args32::<3>(args_addr)?;
                self.handle_sendmsg32(args[0] as u32 as i32, args[1], args[2] as u32 as i32)
                    .map(|count| count as u64)
            }
            X86_SOCKETCALL_RECVMSG => {
                let args = self.read_socketcall_args32::<3>(args_addr)?;
                self.handle_recvmsg32(args[0] as u32 as i32, args[1], args[2] as u32 as i32)
                    .map(|count| count as u64)
            }
            X86_SOCKETCALL_ACCEPT4 => {
                let args = self.read_socketcall_args32::<4>(args_addr)?;
                self.handle_accept4(
                    args[0] as u32 as i32,
                    args[1],
                    args[2],
                    args[3] as u32 as i32,
                )
                .map(|fd| fd as u64)
            }
            X86_SOCKETCALL_RECVMMSG => {
                let args = self.read_socketcall_args32::<5>(args_addr)?;
                self.handle_recvmmsg32(
                    args[0] as u32 as i32,
                    args[1],
                    args[2],
                    args[3] as u32 as i32,
                    args[4],
                )
                .map(|count| count as u64)
            }
            X86_SOCKETCALL_SENDMMSG => {
                let args = self.read_socketcall_args32::<4>(args_addr)?;
                self.handle_sendmmsg32(
                    args[0] as u32 as i32,
                    args[1],
                    args[2],
                    args[3] as u32 as i32,
                )
                .map(|count| count as u64)
            }
            _ => Err(ERRNO_ENOSYS),
        }
    }

    fn handle_utimensat32(
        &self,
        dirfd: i32,
        path_addr: u64,
        times_addr: u64,
        flags: i32,
    ) -> Result<(), i32> {
        let path = if path_addr == 0 {
            None
        } else {
            Some(guest_path_cstring(&self.process, path_addr)?)
        };
        let times = if times_addr == 0 {
            None
        } else {
            let guest_times = [
                read_guest_pod::<GuestTimespec32>(&self.process, times_addr)?,
                read_guest_pod::<GuestTimespec32>(
                    &self.process,
                    times_addr + size_of::<GuestTimespec32>() as u64,
                )?,
            ];
            Some([guest_times[0].to_host(), guest_times[1].to_host()])
        };
        hostcalls::utimensat(
            dirfd,
            path.as_ref()
                .map_or(ptr::null(), |path| path.as_ptr().cast()),
            times.as_ref().map_or(ptr::null(), |value| value.as_ptr()),
            flags,
        )
    }

    fn handle_semctl32(
        &self,
        semid: u64,
        semnum: u64,
        raw_cmd: u64,
        semun_addr: u64,
    ) -> Result<u64, i32> {
        let cmd = raw_cmd & X86_IPC_CMD_MASK;
        match cmd {
            X86_IPC_SETVAL => {
                let value = u64::from(read_guest_pod::<u32>(&self.process, semun_addr)?);
                hostcalls::semctl(semid, semnum, cmd, value)
            }
            X86_IPC_GETALL | X86_IPC_SETALL => {
                let array_addr = u64::from(read_guest_pod::<u32>(&self.process, semun_addr)?);
                hostcalls::semctl(semid, semnum, cmd, array_addr)
            }
            X86_IPC_RMID | X86_IPC_GETPID | X86_IPC_GETNCNT | X86_IPC_GETZCNT | X86_IPC_GETVAL => {
                hostcalls::semctl(semid, semnum, cmd, 0)
            }
            _ => Err(ERRNO_ENOSYS),
        }
    }

    fn handle_msgsnd32(
        &self,
        msqid: u64,
        msgp_addr: u64,
        msgsz: u64,
        msgflg: u64,
    ) -> Result<u64, i32> {
        let msgsz = guest_len_usize(msgsz)?;
        let mtype = read_guest_pod::<i32>(&self.process, msgp_addr)? as i64;
        let mut host = vec![0_u8; HOST_MSG_TYPE_SIZE + msgsz];
        host[..HOST_MSG_TYPE_SIZE].copy_from_slice(&mtype.to_ne_bytes());
        if msgsz != 0 {
            self.process
                .read_memory(
                    msgp_addr + size_of::<i32>() as u64,
                    &mut host[HOST_MSG_TYPE_SIZE..],
                )
                .map_err(map_frontend_memory_error)?;
        }
        hostcalls::msgsnd(msqid, host.as_ptr() as u64, msgsz as u64, msgflg)
    }

    fn handle_msgrcv32(
        &self,
        version: u64,
        msqid: u64,
        msgp_addr: u64,
        msgsz: u64,
        msgflg: u64,
        msgtyp: u64,
    ) -> Result<u64, i32> {
        let msgsz_usize = guest_len_usize(msgsz)?;
        let mut host = vec![0_u8; HOST_MSG_TYPE_SIZE + msgsz_usize];
        let (guest_msg_addr, host_msgtyp, write_type_to_kludge) = if version == 0 {
            let kludge = read_guest_pod::<[u32; 2]>(&self.process, msgp_addr)?;
            (
                u64::from(kludge[0]),
                compat_long_arg(u64::from(kludge[1])),
                true,
            )
        } else {
            (msgp_addr, compat_long_arg(msgtyp), false)
        };

        let received =
            hostcalls::msgrcv(msqid, host.as_mut_ptr() as u64, msgsz, host_msgtyp, msgflg)?;
        let received_len = guest_len_usize(received)?;
        let mtype = i64::from_ne_bytes(
            host[..HOST_MSG_TYPE_SIZE]
                .try_into()
                .map_err(|_| ERRNO_EINVAL)?,
        ) as i32;
        if write_type_to_kludge {
            write_guest_pod(&self.process, msgp_addr + size_of::<u32>() as u64, &mtype)?;
        } else {
            write_guest_pod(&self.process, guest_msg_addr, &mtype)?;
        }
        if received_len != 0 {
            self.process
                .write_memory(
                    guest_msg_addr + size_of::<i32>() as u64,
                    &host[HOST_MSG_TYPE_SIZE..HOST_MSG_TYPE_SIZE + received_len],
                )
                .map_err(map_memory_error_for_guest)?;
        }
        Ok(received)
    }

    fn handle_msgctl32(&self, msqid: u64, raw_cmd: u64, buf_addr: u64) -> Result<u64, i32> {
        let cmd = raw_cmd & X86_IPC_CMD_MASK;
        match cmd {
            X86_IPC_RMID => hostcalls::msgctl(msqid, cmd, 0),
            _ => hostcalls::msgctl(msqid, cmd, buf_addr),
        }
    }

    fn handle_shmat32(
        &self,
        version: u64,
        shmid: u64,
        shmflg: u64,
        result_addr: u64,
        shmaddr: u64,
    ) -> Result<u64, i32> {
        if version == 1 {
            return Err(ERRNO_EINVAL);
        }
        let attached = self.handle_shmat_below(
            shmid as u32 as i32,
            shmaddr,
            shmflg as u32 as i32,
            TASK_SIZE_X86,
        )?;
        write_guest_pod(&self.process, result_addr, &(attached as u32))?;
        Ok(attached)
    }

    fn handle_shmctl32(&self, shmid: u64, raw_cmd: u64, buf_addr: u64) -> Result<u64, i32> {
        let cmd = (raw_cmd & X86_IPC_CMD_MASK) as i32;
        self.handle_shmctl(shmid as u32 as i32, cmd, buf_addr)
            .map(|result| result as u64)
    }

    fn handle_semtimedop32(
        &self,
        semid: u64,
        sops_addr: u64,
        nsops: u64,
        timeout_addr: u64,
    ) -> Result<u64, i32> {
        if timeout_addr == 0 {
            return hostcalls::semtimedop(semid, sops_addr, nsops, 0);
        }
        let timeout = read_guest_pod::<GuestTimespec32>(&self.process, timeout_addr)?.to_host();
        hostcalls::semtimedop(
            semid,
            sops_addr,
            nsops,
            (&timeout as *const HostTimespec) as usize as u64,
        )
    }

    fn handle_sigprocmask32(
        &self,
        thread: &mut LinuxThread,
        how: u64,
        set_addr: u64,
        oldset_addr: u64,
    ) -> Result<(), i32> {
        let current_mask = thread.signal_mask();
        let requested_set = if set_addr == 0 {
            None
        } else {
            Some(u64::from(read_guest_pod::<u32>(&self.process, set_addr)?))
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
            let old = current_mask as u32;
            write_guest_pod(&self.process, oldset_addr, &old)?;
        }

        if requested_set.is_some() {
            let host_set = host_signal_mask(next_mask);
            thread.set_signal_mask_with_host_sync(next_mask, host_set)?;
        }
        Ok(())
    }

    fn handle_sigaltstack32(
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
            write_guest_pod(
                &self.process,
                old_stack_addr,
                &GuestStack32::from_guest(old_stack),
            )?;
        }

        if new_stack_addr == 0 {
            return Ok(());
        }
        if using_alt_stack {
            return Err(ERRNO_EPERM);
        }

        let mut new_stack =
            read_guest_pod::<GuestStack32>(&self.process, new_stack_addr)?.to_guest();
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
        } else if new_stack.ss_size < crate::abi::GUEST_X86_MINSIGSTKSZ {
            return Err(ERRNO_ENOMEM);
        }

        thread.set_guest_signal_stack(new_stack);
        if (new_stack.ss_flags & crate::abi::SS_DISABLE) != 0 || new_stack.ss_size == 0 {
            thread.set_guest_signal_stack_active(false);
        }
        Ok(())
    }

    fn handle_clock_gettime64_x86(&self, clock_id: i32, guest_addr: u64) -> Result<(), i32> {
        let host = hostcalls::clock_gettime(clock_id)?;
        let guest_timespec = GuestTimespec64X86::from_host(host);
        write_guest_pod(&self.process, guest_addr, &guest_timespec)
    }

    fn handle_clock_getres64_x86(&self, clock_id: i32, guest_addr: u64) -> Result<(), i32> {
        if guest_addr == 0 {
            hostcalls::clock_getres(clock_id)?;
            return Ok(());
        }
        let host = hostcalls::clock_getres(clock_id)?;
        let guest_timespec = GuestTimespec64X86::from_host(host);
        write_guest_pod(&self.process, guest_addr, &guest_timespec)
    }

    fn handle_set_thread_area32(
        &self,
        thread: &mut LinuxThread,
        guest: &mut GuestContext,
        desc_addr: u64,
    ) -> Result<(), i32> {
        crate::tls32::set_thread_area(&self.process, thread, guest, desc_addr)
    }

    fn handle_get_thread_area32(&self, thread: &LinuxThread, desc_addr: u64) -> Result<(), i32> {
        let mut desc = crate::tls32::read_user_desc(&self.process, desc_addr)?;
        if !crate::tls32::is_valid_entry_number(desc.entry_number) {
            return Err(ERRNO_EINVAL);
        }

        let selector = desc.selector();
        let base = thread
            .segment_selector_base(SegmentBaseRegister::Gs, selector)
            .or_else(|| thread.segment_selector_base(SegmentBaseRegister::Fs, selector))
            .unwrap_or(0);
        desc.base_addr = u32::try_from(base).map_err(|_| ERRNO_EINVAL)?;
        if desc.base_addr == 0 {
            desc.limit = 0;
            desc.flags = X86_USER_DESC_READ_EXEC_ONLY | X86_USER_DESC_SEG_NOT_PRESENT;
        } else {
            desc.limit = 0x000f_ffff;
            desc.flags =
                X86_USER_DESC_SEG_32BIT | X86_USER_DESC_LIMIT_IN_PAGES | X86_USER_DESC_USEABLE;
        }
        crate::tls32::write_user_desc(&self.process, desc_addr, desc)
    }

    fn handle_mmap32(&self, guest: &mut GuestContext, args_addr: u64) -> Result<u64, i32> {
        let args = read_guest_pod::<GuestMmapArgs32>(&self.process, args_addr)?;
        self.handle_mmap(
            guest,
            MmapArgs {
                addr: u64::from(args.addr),
                len: u64::from(args.len),
                prot: u64::from(args.prot),
                flags: u64::from(args.flags),
                fd: args.fd as i32,
                offset: u64::from(args.offset),
            },
        )
    }

    fn handle_mmap2(&self, guest: &mut GuestContext, args: X86SyscallArgs) -> Result<u64, i32> {
        let offset = args
            .ebp
            .checked_shl(X86_MMAP2_PAGE_SHIFT)
            .ok_or(ERRNO_EINVAL)?;
        self.handle_mmap(
            guest,
            MmapArgs {
                addr: args.ebx,
                len: args.ecx,
                prot: args.edx,
                flags: args.esi,
                fd: args.edi_i32(),
                offset,
            },
        )
    }

    fn handle_stat64_x86(&self, path_addr: u64, stat_addr: u64, flags: i32) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        let stat = GuestStat64X86::from_host(hostcalls::fstatat(abi::AT_FDCWD, &path, flags)?);
        write_guest_pod(&self.process, stat_addr, &stat)
    }

    fn handle_fstat64_x86(&self, fd: i32, stat_addr: u64) -> Result<(), i32> {
        let stat = GuestStat64X86::from_host(hostcalls::fstat(fd)?);
        write_guest_pod(&self.process, stat_addr, &stat)
    }

    fn handle_fstatat64_x86(
        &self,
        dirfd: i32,
        path_addr: u64,
        stat_addr: u64,
        flags: i32,
    ) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        let stat = GuestStat64X86::from_host(hostcalls::fstatat(dirfd, &path, flags)?);
        write_guest_pod(&self.process, stat_addr, &stat)
    }

    fn handle_statfs64_x86(
        &self,
        path_addr: u64,
        struct_size: u64,
        statfs_addr: u64,
    ) -> Result<(), i32> {
        if struct_size != X86_STATFS64_SIZE {
            return Err(ERRNO_EINVAL);
        }
        let path = guest_path_cstring(&self.process, path_addr)?;
        let statfs = GuestStatfs64X86::from_host(hostcalls::statfs(&path)?);
        write_guest_pod(&self.process, statfs_addr, &statfs)
    }

    fn handle_fstatfs64_x86(&self, fd: i32, struct_size: u64, statfs_addr: u64) -> Result<(), i32> {
        if struct_size != X86_STATFS64_SIZE {
            return Err(ERRNO_EINVAL);
        }
        let statfs = GuestStatfs64X86::from_host(hostcalls::fstatfs(fd)?);
        write_guest_pod(&self.process, statfs_addr, &statfs)
    }

    fn handle_sigreturn32(
        &self,
        thread: &mut LinuxThread,
        guest: &mut GuestContext,
    ) -> Result<signal::SignalRestore, i32> {
        let result = signal::restore_from_sigreturn32(&self.process, thread, guest).map_err(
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

    fn handle_time32(&self, guest_addr: u64) -> Result<i32, i32> {
        let seconds = clamp_i64_to_i32(hostcalls::clock_gettime(0)?.tv_sec);
        if guest_addr != 0 {
            write_guest_pod(&self.process, guest_addr, &seconds)?;
        }
        Ok(seconds)
    }

    fn handle_clock_gettime32(&self, clock_id: i32, guest_addr: u64) -> Result<(), i32> {
        let host = hostcalls::clock_gettime(clock_id)?;
        let guest_timespec = GuestTimespec32::from_host(host);
        write_guest_pod(&self.process, guest_addr, &guest_timespec)
    }

    fn handle_clock_getres32(&self, clock_id: i32, guest_addr: u64) -> Result<(), i32> {
        if guest_addr == 0 {
            hostcalls::clock_getres(clock_id)?;
            return Ok(());
        }
        let host = hostcalls::clock_getres(clock_id)?;
        let guest_timespec = GuestTimespec32::from_host(host);
        write_guest_pod(&self.process, guest_addr, &guest_timespec)
    }

    fn handle_clock_nanosleep32(
        &self,
        clock_id: i32,
        flags: i32,
        request_addr: u64,
        remain_addr: u64,
    ) -> Result<(), i32> {
        const TIMER_ABSTIME: i32 = 1;
        let request = read_guest_pod::<GuestTimespec32>(&self.process, request_addr)?.to_host();
        let mut remain = HostTimespec::default();
        let track_remain = (flags & TIMER_ABSTIME) == 0 && remain_addr != 0;
        match hostcalls::clock_nanosleep(
            clock_id,
            flags,
            &request,
            track_remain.then_some(&mut remain),
        ) {
            Ok(()) => Ok(()),
            Err(errno) => {
                if errno == abi::EINTR && track_remain {
                    let guest_remain = GuestTimespec32::from_host(remain);
                    write_guest_pod(&self.process, remain_addr, &guest_remain)?;
                }
                Err(errno)
            }
        }
    }

    fn handle_timerfd_settime32(
        &self,
        fd: i32,
        flags: i32,
        new_addr: u64,
        old_addr: u64,
    ) -> Result<(), i32> {
        let new_value = read_guest_pod::<GuestItimerspec32>(&self.process, new_addr)?.to_host();
        let mut old_value = HostItimerspec {
            it_interval: libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            },
            it_value: libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            },
        };
        hostcalls::timerfd_settime(
            fd,
            flags,
            &new_value,
            if old_addr == 0 {
                core::ptr::null_mut()
            } else {
                &mut old_value
            },
        )?;
        if old_addr != 0 {
            write_guest_pod(
                &self.process,
                old_addr,
                &GuestItimerspec32::from_host(old_value),
            )?;
        }
        Ok(())
    }

    fn handle_timerfd_gettime32(&self, fd: i32, curr_addr: u64) -> Result<(), i32> {
        let mut current = HostItimerspec {
            it_interval: libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            },
            it_value: libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            },
        };
        hostcalls::timerfd_gettime(fd, &mut current)?;
        write_guest_pod(
            &self.process,
            curr_addr,
            &GuestItimerspec32::from_host(current),
        )
    }

    fn handle_rt_sigaction32(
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
            let old = GuestSigAction32::from_guest(self.current_guest_signal_action(signal)?);
            write_guest_pod(&self.process, oldact_addr, &old)?;
        }

        if act_addr != 0 {
            let action = read_guest_pod::<GuestSigAction32>(&self.process, act_addr)?.to_guest();
            self.sync_host_signal_action(signal, action)?;
            self.process.set_signal_action(signal, action);
        }
        Ok(())
    }

    fn handle_get_robust_list32(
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

        let head = entry.robust_list_head.unwrap_or(0) as u32;
        let len = entry.robust_list_len as u32;
        write_guest_pod(&self.process, head_addr, &head)?;
        write_guest_pod(&self.process, len_addr, &len)
    }

    fn handle_setrlimit32(&self, resource: u32, new_addr: u64) -> Result<(), i32> {
        let guest = read_guest_pod::<GuestRlimit32>(&self.process, new_addr)?;
        let limit = HostRlimit {
            rlim_cur: if guest.current == u32::MAX {
                RLIM_INFINITY
            } else {
                u64::from(guest.current)
            },
            rlim_max: if guest.maximum == u32::MAX {
                RLIM_INFINITY
            } else {
                u64::from(guest.maximum)
            },
        };
        self.process.setrlimit(resource, limit)
    }

    fn handle_getrusage32(&self, who: i32, usage_addr: u64) -> Result<(), i32> {
        let mut host = MaybeUninit::<HostRusage>::zeroed();
        hostcalls::getrusage(who, host.as_mut_ptr())?;
        let guest = GuestRusage32X86::from_host(unsafe { host.assume_init() });
        write_guest_pod(&self.process, usage_addr, &guest)
    }

    fn handle_nanosleep32(&self, request_addr: u64, remain_addr: u64) -> Result<(), i32> {
        let request = read_guest_pod::<GuestTimespec32>(&self.process, request_addr)?.to_host();
        let mut remain = HostTimespec::default();
        match hostcalls::nanosleep(
            &request,
            if remain_addr == 0 {
                ptr::null_mut()
            } else {
                &mut remain
            },
        ) {
            Ok(()) => Ok(()),
            Err(errno) => {
                if errno == abi::EINTR && remain_addr != 0 {
                    let guest_remain = GuestTimespec32::from_host(remain);
                    write_guest_pod(&self.process, remain_addr, &guest_remain)?;
                }
                Err(errno)
            }
        }
    }

    fn handle_ioctl32(&self, fd: i32, guest_request: u64, guest_arg: u64) -> Result<i32, i32> {
        if crate::internal_fd::is_internal(fd) {
            return Err(ERRNO_EBADF);
        }
        if guest_request == X64_IOCTL_SIOCGIFCONF {
            return self.handle_ioctl_siocgifconf32(fd, guest_arg);
        }
        self.handle_ioctl(fd, guest_request, guest_arg)
    }

    fn handle_fcntl32(&self, fd: i32, cmd: u64, arg: u64) -> Result<i32, i32> {
        const F_UNLCK: i16 = 2;

        #[repr(C)]
        #[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
        struct GuestFlock32X86 {
            l_type: i16,
            l_whence: i16,
            l_start: i32,
            l_len: i32,
            l_pid: i32,
        }

        #[repr(C, packed(4))]
        #[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
        struct GuestFlock64X86 {
            l_type: i16,
            l_whence: i16,
            l_start: i64,
            l_len: i64,
            l_pid: i32,
        }

        if crate::internal_fd::is_internal(fd) {
            return Err(ERRNO_EBADF);
        }
        let cmd_i32 = i32::try_from(cmd).map_err(|_| ERRNO_EINVAL)?;
        match cmd_i32 {
            X64_F_GETLK => {
                if arg == 0 {
                    return hostcalls::fcntl(fd, X64_F_GETLK, 0);
                }
                let guest = read_guest_pod::<GuestFlock32X86>(&self.process, arg)?;
                let mut host = GuestFlock64 {
                    l_type: guest.l_type,
                    l_whence: guest.l_whence,
                    l_start: i64::from(guest.l_start),
                    l_len: i64::from(guest.l_len),
                    l_pid: guest.l_pid,
                    _pad: 0,
                };
                let result =
                    hostcalls::fcntl(fd, X64_F_GETLK, (&mut host as *mut GuestFlock64) as usize)?;
                let out = if host.l_type == F_UNLCK {
                    GuestFlock32X86 {
                        l_type: host.l_type,
                        l_whence: guest.l_whence,
                        l_start: guest.l_start,
                        l_len: guest.l_len,
                        l_pid: guest.l_pid,
                    }
                } else {
                    let l_start = i32::try_from(host.l_start).map_err(|_| abi::EOVERFLOW)?;
                    let l_len = if host.l_len > i64::from(i32::MAX) {
                        i32::MAX
                    } else {
                        i32::try_from(host.l_len).map_err(|_| abi::EOVERFLOW)?
                    };
                    GuestFlock32X86 {
                        l_type: host.l_type,
                        l_whence: host.l_whence,
                        l_start,
                        l_len,
                        l_pid: host.l_pid,
                    }
                };
                write_guest_pod(&self.process, arg, &out)?;
                Ok(result)
            }
            X64_F_SETLK | X64_F_SETLKW => {
                if arg == 0 {
                    return hostcalls::fcntl(fd, cmd_i32, 0);
                }
                let guest = read_guest_pod::<GuestFlock32X86>(&self.process, arg)?;
                let mut host = GuestFlock64 {
                    l_type: guest.l_type,
                    l_whence: guest.l_whence,
                    l_start: i64::from(guest.l_start),
                    l_len: i64::from(guest.l_len),
                    l_pid: guest.l_pid,
                    _pad: 0,
                };
                hostcalls::fcntl(fd, cmd_i32, (&mut host as *mut GuestFlock64) as usize)
            }
            X64_F_GETLK64 | X64_F_OFD_GETLK => {
                let host_cmd = if cmd_i32 == X64_F_GETLK64 {
                    X64_F_GETLK
                } else {
                    X64_F_OFD_GETLK
                };
                if arg == 0 {
                    return hostcalls::fcntl(fd, host_cmd, 0);
                }
                let guest = read_guest_pod::<GuestFlock64X86>(&self.process, arg)?;
                let mut host = GuestFlock64 {
                    l_type: guest.l_type,
                    l_whence: guest.l_whence,
                    l_start: guest.l_start,
                    l_len: guest.l_len,
                    l_pid: guest.l_pid,
                    _pad: 0,
                };
                let result =
                    hostcalls::fcntl(fd, host_cmd, (&mut host as *mut GuestFlock64) as usize)?;
                let out = GuestFlock64X86 {
                    l_type: host.l_type,
                    l_whence: host.l_whence,
                    l_start: host.l_start,
                    l_len: host.l_len,
                    l_pid: host.l_pid,
                };
                write_guest_pod(&self.process, arg, &out)?;
                Ok(result)
            }
            X64_F_SETLK64 | X64_F_SETLKW64 | X64_F_OFD_SETLK | X64_F_OFD_SETLKW => {
                let host_cmd = match cmd_i32 {
                    X64_F_SETLK64 => X64_F_SETLK,
                    X64_F_SETLKW64 => X64_F_SETLKW,
                    other => other,
                };
                if arg == 0 {
                    return hostcalls::fcntl(fd, host_cmd, 0);
                }
                let guest = read_guest_pod::<GuestFlock64X86>(&self.process, arg)?;
                let mut host = GuestFlock64 {
                    l_type: guest.l_type,
                    l_whence: guest.l_whence,
                    l_start: guest.l_start,
                    l_len: guest.l_len,
                    l_pid: guest.l_pid,
                    _pad: 0,
                };
                hostcalls::fcntl(fd, host_cmd, (&mut host as *mut GuestFlock64) as usize)
            }
            _ => self.handle_fcntl(fd, cmd, arg),
        }
    }

    fn handle_setsockopt32(
        &self,
        fd: i32,
        level: i32,
        name: i32,
        value_addr: u64,
        value_len: u64,
    ) -> Result<(), i32> {
        const SOL_SOCKET: i32 = 1;
        const SO_RCVTIMEO_OLD: i32 = 20;
        const SO_SNDTIMEO_OLD: i32 = 21;

        if level == SOL_SOCKET && matches!(name, SO_RCVTIMEO_OLD | SO_SNDTIMEO_OLD) {
            if value_len < size_of::<GuestTimeval32X86>() as u64 {
                return Err(ERRNO_EINVAL);
            }
            let guest_tv = read_guest_pod::<GuestTimeval32X86>(&self.process, value_addr)?;
            let host_tv = abi::HostTimeval {
                tv_sec: i64::from(guest_tv.tv_sec),
                tv_usec: i64::from(guest_tv.tv_usec),
            };
            return hostcalls::setsockopt(
                fd,
                level,
                name,
                (&host_tv as *const abi::HostTimeval).cast(),
                size_of::<abi::HostTimeval>() as u32,
            );
        }
        self.handle_setsockopt(fd, level, name, value_addr, value_len)
    }

    fn handle_getsockopt32(
        &self,
        fd: i32,
        level: i32,
        name: i32,
        value_addr: u64,
        len_addr: u64,
    ) -> Result<(), i32> {
        const SOL_SOCKET: i32 = 1;
        const SO_RCVTIMEO_OLD: i32 = 20;
        const SO_SNDTIMEO_OLD: i32 = 21;

        if level == SOL_SOCKET && matches!(name, SO_RCVTIMEO_OLD | SO_SNDTIMEO_OLD) {
            let guest_len = read_guest_pod::<u32>(&self.process, len_addr)?;
            if (guest_len as i32) < 0 {
                return Err(ERRNO_EINVAL);
            }
            let mut host_tv = abi::HostTimeval::default();
            let mut host_len = size_of::<abi::HostTimeval>() as i32;
            hostcalls::getsockopt(
                fd,
                level,
                name,
                (&mut host_tv as *mut abi::HostTimeval).cast(),
                &mut host_len,
            )?;
            let guest_tv = GuestTimeval32X86 {
                tv_sec: host_long_to_i386(host_tv.tv_sec),
                tv_usec: host_long_to_i386(host_tv.tv_usec),
            };
            let mut bytes = [0_u8; size_of::<GuestTimeval32X86>()];
            bytes[0..4].copy_from_slice(&guest_tv.tv_sec.to_le_bytes());
            bytes[4..8].copy_from_slice(&guest_tv.tv_usec.to_le_bytes());
            let copy_len = (guest_len as usize).min(bytes.len());
            if copy_len > 0 {
                self.process
                    .write_memory(value_addr, &bytes[..copy_len])
                    .map_err(map_memory_error_for_guest)?;
            }
            write_guest_pod(&self.process, len_addr, &(copy_len as u32))?;
            return Ok(());
        }
        self.handle_getsockopt(fd, level, name, value_addr, len_addr)
    }

    fn handle_old_select32(&self, args_addr: u64) -> Result<i32, i32> {
        let args = read_guest_pod::<GuestOldSelectArgs32>(&self.process, args_addr)?;
        self.handle_select32(
            args.nfds,
            u64::from(args.readfds),
            u64::from(args.writefds),
            u64::from(args.exceptfds),
            u64::from(args.timeout),
        )
    }

    fn handle_select32(
        &self,
        nfds: i32,
        readfds_addr: u64,
        writefds_addr: u64,
        exceptfds_addr: u64,
        timeout_addr: u64,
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
            let tv = read_guest_pod::<GuestTimeval32X86>(&self.process, timeout_addr)?;
            if tv.tv_sec < 0 || tv.tv_usec < 0 {
                return Err(ERRNO_EINVAL);
            }
            let extra_sec = i64::from(tv.tv_usec / 1_000_000);
            let rem_usec = i64::from(tv.tv_usec % 1_000_000);
            Some(HostTimespec {
                tv_sec: i64::from(tv.tv_sec).saturating_add(extra_sec),
                tv_nsec: rem_usec * 1_000,
            })
        };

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
            ptr::null(),
        );

        if result.is_ok() {
            if let Some(buffer) = &readfds {
                self.write_pselect_fdset(readfds_addr, buffer, guest_fdset_len)?;
            }
            if let Some(buffer) = &writefds {
                self.write_pselect_fdset(writefds_addr, buffer, guest_fdset_len)?;
            }
            if let Some(buffer) = &exceptfds {
                self.write_pselect_fdset(exceptfds_addr, buffer, guest_fdset_len)?;
            }
        }
        if let Some(remaining) = timeout {
            if result.is_ok() || result == Err(abi::EINTR) {
                write_guest_pod(
                    &self.process,
                    timeout_addr,
                    &GuestTimeval32X86 {
                        tv_sec: clamp_i64_to_i32(remaining.tv_sec),
                        tv_usec: (remaining.tv_nsec / 1_000) as i32,
                    },
                )?;
            }
        }
        result
    }

    fn handle_rt_sigtimedwait32(
        &self,
        set_addr: u64,
        info_addr: u64,
        timeout_addr: u64,
        sigset_size: u64,
    ) -> Result<i32, i32> {
        if sigset_size as usize != GUEST_SIGSET_SIZE_X86 {
            return Err(ERRNO_EINVAL);
        }
        if set_addr == 0 {
            return Err(ERRNO_EFAULT);
        }

        let set = read_guest_pod::<u64>(&self.process, set_addr)?;
        let timeout = if timeout_addr == 0 {
            None
        } else {
            Some(read_guest_pod::<GuestTimespec32>(&self.process, timeout_addr)?.to_host())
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
            GUEST_SIGSET_SIZE_X86,
        )?;
        if info_addr != 0 {
            let host_info = unsafe { info.as_ptr().cast::<GuestSigInfo>().read() };
            let guest_info = GuestX86SigInfo::from(host_info);
            write_guest_pod(&self.process, info_addr, &guest_info)?;
        }
        Ok(signo)
    }

    fn handle_setitimer32(&self, which: i32, new_addr: u64, old_addr: u64) -> Result<(), i32> {
        let new_value = if new_addr == 0 {
            None
        } else {
            let g = read_guest_pod::<GuestItimerval32X86>(&self.process, new_addr)?;
            Some(crate::abi::HostItimerval {
                it_interval: crate::abi::HostTimeval {
                    tv_sec: i64::from(g.it_interval.tv_sec),
                    tv_usec: i64::from(g.it_interval.tv_usec),
                },
                it_value: crate::abi::HostTimeval {
                    tv_sec: i64::from(g.it_value.tv_sec),
                    tv_usec: i64::from(g.it_value.tv_usec),
                },
            })
        };
        let mut old_value = (old_addr != 0).then_some(crate::abi::HostItimerval::default());
        hostcalls::setitimer(which, new_value.as_ref(), old_value.as_mut())?;
        if let Some(ref value) = new_value {
            if value.it_value.tv_sec != 0 || value.it_value.tv_usec != 0 {
                self.note_cache_all();
            }
        }
        if let Some(old) = old_value {
            let guest_old = GuestItimerval32X86 {
                it_interval: GuestTimeval32X86 {
                    tv_sec: clamp_i64_to_i32(old.it_interval.tv_sec),
                    tv_usec: clamp_i64_to_i32(old.it_interval.tv_usec),
                },
                it_value: GuestTimeval32X86 {
                    tv_sec: clamp_i64_to_i32(old.it_value.tv_sec),
                    tv_usec: clamp_i64_to_i32(old.it_value.tv_usec),
                },
            };
            write_guest_pod(&self.process, old_addr, &guest_old)?;
        }
        Ok(())
    }

    fn handle_getitimer32(&self, which: i32, old_addr: u64) -> Result<(), i32> {
        let mut old = crate::abi::HostItimerval::default();
        hostcalls::getitimer(which, &mut old)?;
        let guest_old = GuestItimerval32X86 {
            it_interval: GuestTimeval32X86 {
                tv_sec: clamp_i64_to_i32(old.it_interval.tv_sec),
                tv_usec: clamp_i64_to_i32(old.it_interval.tv_usec),
            },
            it_value: GuestTimeval32X86 {
                tv_sec: clamp_i64_to_i32(old.it_value.tv_sec),
                tv_usec: clamp_i64_to_i32(old.it_value.tv_usec),
            },
        };
        write_guest_pod(&self.process, old_addr, &guest_old)
    }

    fn handle_times32(&self, guest_addr: u64) -> Result<i32, i32> {
        let mut tms = MaybeUninit::<HostTms>::zeroed();
        let ticks = hostcalls::times(if guest_addr == 0 {
            ptr::null_mut()
        } else {
            tms.as_mut_ptr()
        })?;
        if guest_addr != 0 {
            let host = unsafe { tms.assume_init() };
            let guest_tms = GuestTms32 {
                tms_utime: host_long_to_i386(host.tms_utime),
                tms_stime: host_long_to_i386(host.tms_stime),
                tms_cutime: host_long_to_i386(host.tms_cutime),
                tms_cstime: host_long_to_i386(host.tms_cstime),
            };
            write_guest_pod(&self.process, guest_addr, &guest_tms)?;
        }
        Ok(host_long_to_i386(ticks))
    }

    fn handle_sendfile32(
        &self,
        out_fd: i32,
        in_fd: i32,
        offset_addr: u64,
        count: u64,
    ) -> Result<usize, i32> {
        let count = guest_len_usize(count)?;
        if offset_addr == 0 {
            return hostcalls::sendfile(out_fd, in_fd, ptr::null_mut(), count);
        }
        let mut offset = i64::from(read_guest_pod::<i32>(&self.process, offset_addr)?);
        let written = hostcalls::sendfile(out_fd, in_fd, &mut offset as *mut i64, count)?;
        let updated = i32::try_from(offset).map_err(|_| abi::EOVERFLOW)?;
        write_guest_pod(&self.process, offset_addr, &updated)?;
        Ok(written)
    }
}

fn finish_x86_result<T: GuestSyscallValue>(
    _thread: &LinuxThread,
    guest: &mut GuestContext,
    _syscall: X86Sysno,
    result: Result<T, i32>,
) -> LinuxSyscallOutcome {
    write_x86_result(guest, result);
    LinuxSyscallOutcome::Continue
}

fn write_x86_result<T: GuestSyscallValue>(guest: &mut GuestContext, result: Result<T, i32>) {
    guest.gpr[Gpr::Rax.index()] = low32(match result {
        Ok(value) => value.into_guest_value(),
        Err(errno) => errno_result(errno),
    });
}

fn normalize_x86_rax(guest: &mut GuestContext) {
    guest.gpr[Gpr::Rax.index()] = low32(guest.gpr[Gpr::Rax.index()]);
}

const fn low32(value: u64) -> u64 {
    value as u32 as u64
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

const fn host_long_to_i386(value: c_long) -> i32 {
    clamp_i64_to_i32(value as i64)
}

const _: () = assert!(core::mem::size_of::<GuestMmapArgs32>() == 24);
const _: () = assert!(core::mem::size_of::<GuestStat64X86>() == 96);
const _: () = assert!(core::mem::size_of::<GuestStatfs64X86>() == 84);
const _: () = assert!(core::mem::size_of::<GuestTimespec32>() == 8);
const _: () = assert!(core::mem::size_of::<GuestSigAction32>() == 20);
const _: () = assert!(core::mem::size_of::<crate::tls32::UserDesc>() == 16);

#[cfg(test)]
mod x86_syscall_table_tests {
    use super::*;

    #[test]
    fn common_i386_syscalls_are_mapped_in_dispatch_table() {
        let required: &[u64] = &[
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19, 20, 24, 26, 27, 33, 36, 37,
            38, 39, 40, 41, 42, 43, 45, 47, 49, 50, 54, 57, 60, 61, 63, 64, 65, 66, 75, 76, 77, 82,
            83, 85, 90, 91, 92, 93, 94, 97, 102, 104, 105, 114, 116, 117, 118, 119, 120, 122, 123,
            125, 126, 132, 133, 136, 140, 141, 142, 143, 144, 145, 146, 147, 148, 150, 151, 152,
            153, 155, 156, 157, 158, 159, 160, 162, 163, 168, 172, 173, 174, 175, 176, 177, 179,
            180, 181, 183, 184, 185, 186, 187, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199,
            200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216,
            219, 220, 221, 224, 238, 239, 240, 241, 242, 243, 244, 250, 252, 254, 255, 256, 258,
            265, 266, 267, 268, 269, 270, 272, 284, 291, 292, 293, 295, 296, 297, 298, 299, 300,
            301, 302, 303, 304, 305, 306, 307, 308, 309, 311, 312, 318, 319, 320, 322, 323, 324,
            325, 326, 328, 329, 330, 331, 332, 333, 334, 340, 344, 355, 356, 359, 360, 361, 362,
            363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 377, 378, 379, 383, 403, 406,
            422, 435, 436, 439,
        ];
        for &nr in required {
            assert!(
                X86Sysno::from_nr(nr).is_some(),
                "i386 syscall {nr} missing from X86Sysno"
            );
        }
    }
}
