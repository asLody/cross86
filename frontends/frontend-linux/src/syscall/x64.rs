use super::fd::FdSyscalls;
use super::fs::FileSyscalls;
use super::io::IoSyscalls;
use super::memory::{MemorySyscalls, MmapArgs};
use super::net::NetworkSyscalls;
use super::numbers::X64Sysno;
use super::path::PathSyscalls;
use super::time::TimeSyscalls;
use super::xattr::XattrSyscalls;
use super::*;
use crate::abi;
use crate::seccomp::SeccompData;

/// Dispatch table macro. Each entry maps a syscall variant to a handler
/// expression and a result kind:
///   - `result`:       `Result<T, i32>` → writes RAX, continues
///   - `value`:        bare value `T` → writes RAX, continues
///   - `thread_exit`:  i32 status → terminates thread
///   - `process_exit`: i32 status → terminates process
///   - `clone`:        `Result<LinuxCloneRequest, i32>` → clone or error
///   - `restore`:      `Result<(), i32>` → restores guest context on success
macro_rules! dispatch_x64 {
    (
        $this:expr, $thread:expr, $guest:expr, $syscall:expr;
        $($variant:ident => $kind:ident => $body:expr),* $(,)?
    ) => {
        match $syscall {
            $(X64Sysno::$variant => dispatch_x64!(@do $this, $thread, $guest, $syscall, $kind, $body)),*
        }
    };
    (@do $this:expr, $thread:expr, $guest:expr, $syscall:expr, result, $body:expr) => {{
        let result = $body;
        write_guest_result($guest, result);
        LinuxSyscallOutcome::Continue
    }};
    (@do $this:expr, $thread:expr, $guest:expr, $syscall:expr, value, $body:expr) => {{
        let v = $body;
        write_guest_value($guest, v);
        LinuxSyscallOutcome::Continue
    }};
    (@do $this:expr, $thread:expr, $guest:expr, $syscall:expr, thread_exit, $body:expr) => {{
        let status = $body;
        LinuxSyscallOutcome::ThreadExit(status)
    }};
    (@do $this:expr, $thread:expr, $guest:expr, $syscall:expr, process_exit, $body:expr) => {{
        let status = $body;
        LinuxSyscallOutcome::ProcessExit(status)
    }};
    (@do $this:expr, $thread:expr, $guest:expr, $syscall:expr, clone, $body:expr) => {{
        match $body {
            Ok(request) => {
                LinuxSyscallOutcome::CloneRequested(request)
            }
            Err(errno) => {
                write_guest_result($guest, Err::<u64, _>(errno));
                LinuxSyscallOutcome::Continue
            }
        }
    }};
    (@do $this:expr, $thread:expr, $guest:expr, $syscall:expr, restore, $body:expr) => {{
        match $body {
            Ok(()) => LinuxSyscallOutcome::RestoreContext,
            Err(errno) => {
                write_guest_result($guest, Err::<u64, _>(errno));
                LinuxSyscallOutcome::Continue
            }
        }
    }};
    (@do $this:expr, $thread:expr, $guest:expr, $syscall:expr, resume_host, $body:expr) => {{
        match $body {
            Ok(resume) => LinuxSyscallOutcome::ResumeHost {
                continuation: resume.host_continuation,
                resume_host: resume.resume_host,
            },
            Err(errno) => {
                write_guest_result($guest, Err::<u64, _>(errno));
                LinuxSyscallOutcome::Continue
            }
        }
    }};
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct X64SyscallArgs {
    pub(super) number: u64,
    pub(super) rdi: u64,
    pub(super) rsi: u64,
    pub(super) rdx: u64,
    pub(super) r10: u64,
    pub(super) r8: u64,
    pub(super) r9: u64,
    pub(super) rcx: u64,
}

/// Generate typed accessor methods for syscall register arguments.
macro_rules! arg_accessors {
    ($($name:ident -> $ty:ty: $field:ident),* $(,)?) => {
        $(
            #[inline]
            const fn $name(self) -> $ty { self.$field as $ty }
        )*
    };
}

impl X64SyscallArgs {
    pub(crate) fn capture(guest: &GuestContext) -> Self {
        Self {
            number: guest.gpr[Gpr::Rax.index()],
            rdi: guest.gpr[Gpr::Rdi.index()],
            rsi: guest.gpr[Gpr::Rsi.index()],
            rdx: guest.gpr[Gpr::Rdx.index()],
            r10: guest.gpr[Gpr::R10.index()],
            r8: guest.gpr[Gpr::R8.index()],
            r9: guest.gpr[Gpr::R9.index()],
            rcx: guest.gpr[Gpr::Rcx.index()],
        }
    }

    pub(crate) const fn number(self) -> u64 {
        self.number
    }

    pub(crate) const fn arg0(self) -> u64 {
        self.rdi
    }

    pub(crate) const fn arg1(self) -> u64 {
        self.rsi
    }

    pub(crate) const fn arg2(self) -> u64 {
        self.rdx
    }

    pub(crate) const fn arg3(self) -> u64 {
        self.r10
    }

    pub(crate) const fn arg4(self) -> u64 {
        self.r8
    }

    #[cfg(test)]
    pub(crate) const fn new_for_test(
        number: u64,
        rdi: u64,
        rsi: u64,
        rdx: u64,
        r10: u64,
        r8: u64,
    ) -> Self {
        Self {
            number,
            rdi,
            rsi,
            rdx,
            r10,
            r8,
            r9: 0,
            rcx: 0,
        }
    }

    arg_accessors! {
        rdi_i32 -> i32: rdi,
        rsi_i32 -> i32: rsi,
        rdx_i32 -> i32: rdx,
        r10_i32 -> i32: r10,
        r8_i32  -> i32: r8,
        r9_i32  -> i32: r9,
        rsi_u32 -> u32: rsi,
        rdx_u32 -> u32: rdx,
        r9_u32  -> u32: r9,
    }

    const fn exit_status(self) -> i32 {
        self.rdi as u32 as i32
    }
}

impl LinuxSyscallDispatcher {
    pub(crate) fn dispatch_x86_64_cached_identity(
        &self,
        thread: &LinuxThread,
        guest: &mut GuestContext,
    ) -> bool {
        let args = X64SyscallArgs::capture(guest);
        let Some(syscall) = X64Sysno::from_nr(args.number) else {
            return false;
        };
        if thread.seccomp_ref().filters_installed() {
            return false;
        }

        let identity = thread.identity();
        let value = match syscall {
            X64Sysno::getpid => identity.pid,
            X64Sysno::gettid => identity.tid,
            _ => return false,
        };
        write_guest_value(guest, value);
        true
    }

    pub fn dispatch_x86_64(
        &self,
        thread: &mut LinuxThread,
        guest: &mut GuestContext,
    ) -> LinuxSyscallOutcome {
        let args = X64SyscallArgs::capture(guest);
        let Some(syscall) = X64Sysno::from_nr(args.number) else {
            write_guest_result(guest, Err::<u64, _>(ERRNO_ENOSYS));
            return LinuxSyscallOutcome::Continue;
        };
        if thread.seccomp_ref().filters_installed() {
            let seccomp_data = SeccompData {
                nr: args.number as u32,
                arch: crate::seccomp::AUDIT_ARCH_X86_64,
                instruction_pointer: args.rcx,
                args: [args.rdi, args.rsi, args.rdx, args.r10, args.r8, args.r9],
            };
            if let Some(outcome) =
                self.dispatch_seccomp_filter(thread, guest, args.rcx, seccomp_data)
            {
                return outcome;
            }
        }

        match syscall {
            X64Sysno::kill => {
                return self.dispatch_kill(thread, guest, args.rcx, args.rdi_i32(), args.rsi_i32());
            }
            X64Sysno::tkill => {
                return self.dispatch_tkill(
                    thread,
                    guest,
                    args.rcx,
                    args.rdi_i32(),
                    args.rsi_i32(),
                );
            }
            X64Sysno::tgkill => {
                return self.dispatch_tgkill(
                    thread,
                    guest,
                    args.rcx,
                    args.rdi_i32(),
                    args.rsi_i32(),
                    args.rdx_i32(),
                );
            }
            X64Sysno::rt_sigqueueinfo => {
                return self.dispatch_rt_sigqueueinfo(
                    thread,
                    guest,
                    args.rcx,
                    args.rdi_i32(),
                    args.rsi_i32(),
                    args.rdx,
                );
            }
            X64Sysno::rt_tgsigqueueinfo => {
                return self.dispatch_rt_tgsigqueueinfo(
                    thread,
                    guest,
                    args.rcx,
                    args.rdi_i32(),
                    args.rsi_i32(),
                    args.rdx_i32(),
                    args.r10,
                );
            }
            _ => {}
        }

        dispatch_x64!(self, thread, guest, syscall;
            // --- process lifecycle ---
            exit => thread_exit => args.exit_status(),
            exit_group => process_exit => args.exit_status(),
            fork => clone => Ok(self.handle_fork(args.rcx)),
            vfork => clone => Ok(self.handle_vfork(args.rcx)),
            clone => clone => self.handle_clone(args.rdi, args.rsi, args.rdx, args.r10, args.r8, crate::LinuxCloneTlsMode::FsBase, args.rcx),
            clone3 => clone => self.handle_clone3(args.rdi, args.rsi, crate::LinuxCloneTlsMode::FsBase, args.rcx),
            execve => result => self.handle_execve(GuestPointerWidth::U64, args.rdi, args.rsi, args.rdx),
            execveat => result => self.handle_execveat(GuestPointerWidth::U64, args.rdi_i32(), args.rsi, args.rdx, args.r10, args.r8_i32()),

            // --- retired / obsolete Linux syscalls ---
            get_kernel_syms => result => Err::<u64, _>(ERRNO_ENOSYS),
            query_module => result => Err::<u64, _>(ERRNO_ENOSYS),
            nfsservctl => result => Err::<u64, _>(ERRNO_ENOSYS),
            getpmsg => result => Err::<u64, _>(ERRNO_ENOSYS),
            putpmsg => result => Err::<u64, _>(ERRNO_ENOSYS),
            afs_syscall => result => Err::<u64, _>(ERRNO_ENOSYS),
            tuxcall => result => Err::<u64, _>(ERRNO_ENOSYS),
            security => result => Err::<u64, _>(ERRNO_ENOSYS),

            // --- I/O ---
            read => result => self.handle_read(args.rdi_i32(), args.rsi, args.rdx),
            write => result => self.handle_write(args.rdi_i32(), args.rsi, args.rdx),
            readv => result => self.handle_readv(args.rdi_i32(), args.rsi, args.rdx),
            writev => result => self.handle_writev(args.rdi_i32(), args.rsi, args.rdx),
            pread64 => result => self.handle_pread64(args.rdi_i32(), args.rsi, args.rdx, args.r10),
            pwrite64 => result => self.handle_pwrite64(args.rdi_i32(), args.rsi, args.rdx, args.r10),
            preadv => result => self.handle_preadv(args.rdi_i32(), args.rsi, args.rdx, args.r10, args.r8),
            pwritev => result => self.handle_pwritev(args.rdi_i32(), args.rsi, args.rdx, args.r10, args.r8),
            preadv2 => result => self.handle_preadv2(args.rdi_i32(), args.rsi, args.rdx, args.r10, args.r8, args.r9_i32()),
            pwritev2 => result => self.handle_pwritev2(args.rdi_i32(), args.rsi, args.rdx, args.r10, args.r8, args.r9_i32()),
            sendfile => result => self.handle_sendfile(args.rdi_i32(), args.rsi_i32(), args.rdx, args.r10),
            readahead => result => self.handle_readahead(args.rdi_i32(), args.rsi, args.rdx),
            fadvise64 => result => self.handle_fadvise64(args.rdi_i32(), args.rsi, args.rdx, args.r10_i32()),
            lseek => result => self.handle_lseek(args.rdi_i32(), args.rsi, args.rdx_i32()),
            copy_file_range => result => self.handle_copy_file_range(args.rdi_i32(), args.rsi, args.rdx_i32(), args.r10, args.r8, args.r9),
            wait4 => result => self.handle_wait4(args.rdi_i32(), args.rsi, args.rdx_i32(), args.r10),
            waitid => result => self.handle_waitid(args.rdi as u32, args.rsi, args.rdx, args.r10_i32(), args.r8),

            // --- file descriptors ---
            open => result => self.handle_openat(abi::AT_FDCWD, args.rdi, args.rsi, args.rdx),
            openat => result => self.handle_openat(args.rdi_i32(), args.rsi, args.rdx, args.r10),
            openat2 => result => self.handle_openat2(args.rdi_i32(), args.rsi, args.rdx, args.r10),
            creat => result => self.handle_creat(args.rdi, args.rsi),
            close => result => crate::internal_fd::close_guest_fd(args.rdi_i32()),
            close_range => result => crate::internal_fd::close_guest_range(args.rdi as u32, args.rsi as u32, args.rdx as u32),
            dup => result => self.handle_dup(args.rdi_i32()),
            dup2 => result => self.handle_dup2(args.rdi_i32(), args.rsi_i32()),
            dup3 => result => self.handle_dup3(args.rdi_i32(), args.rsi_i32(), args.rdx_i32()),
            pipe => result => self.handle_pipe(args.rdi, 0),
            pipe2 => result => self.handle_pipe(args.rdi, args.rsi_i32()),
            fcntl => result => self.handle_fcntl(args.rdi_i32(), args.rsi, args.rdx),
            flock => result => self.handle_flock(args.rdi_i32(), args.rsi_i32()),
            ioctl => result => self.handle_ioctl(args.rdi_i32(), args.rsi, args.rdx),
            fsync => result => hostcalls::fsync(args.rdi_i32()),
            fdatasync => result => hostcalls::fdatasync(args.rdi_i32()),
            sync => result => hostcalls::sync(),
            syncfs => result => hostcalls::syncfs(args.rdi_i32()),
            sync_file_range => result => self.handle_sync_file_range(args.rdi_i32(), args.rsi, args.rdx, args.r10 as u32),
            fallocate => result => self.handle_fallocate(args.rdi_i32(), args.rsi_i32(), args.rdx, args.r10),
            truncate => result => self.handle_truncate(args.rdi, args.rsi),
            ftruncate => result => self.handle_ftruncate(args.rdi_i32(), args.rsi),
            memfd_create => result => self.handle_memfd_create(args.rdi, args.rsi),

            // --- file metadata ---
            stat => result => self.handle_stat(args.rdi, args.rsi),
            lstat => result => self.handle_lstat(args.rdi, args.rsi),
            fstat => result => self.handle_fstat(args.rdi_i32(), args.rsi),
            statfs => result => self.handle_statfs(args.rdi, args.rsi),
            fstatfs => result => self.handle_fstatfs(args.rdi_i32(), args.rsi),
            quotactl => result => hostcalls::quotactl(args.rdi as usize, guest_syscall_ptr(args.rsi), args.rdx_i32(), guest_syscall_ptr_mut(args.r10)),
            newfstatat => result => self.handle_newfstatat(args.rdi_i32(), args.rsi, args.rdx, args.r10 as i32),
            statx => result => self.handle_statx(args.rdi_i32(), args.rsi, args.rdx_i32(), args.r10 as u32, args.r8),
            access => result => self.handle_faccessat(abi::AT_FDCWD, args.rdi, args.rsi, 0),
            faccessat => result => self.handle_faccessat(args.rdi_i32(), args.rsi, args.rdx, 0),
            faccessat2 => result => self.handle_faccessat(args.rdi_i32(), args.rsi, args.rdx, args.r10 as i32),
            chmod => result => self.handle_chmod(args.rdi, args.rsi),
            fchmod => result => self.handle_fchmod(args.rdi_i32(), args.rsi),
            fchmodat => result => self.handle_fchmodat(args.rdi_i32(), args.rsi, args.rdx),
            chown => result => self.handle_chown(args.rdi, args.rsi, args.rdx),
            fchown => result => self.handle_fchown(args.rdi_i32(), args.rsi, args.rdx),
            lchown => result => self.handle_lchown(args.rdi, args.rsi, args.rdx),
            fchownat => result => self.handle_fchownat(args.rdi_i32(), args.rsi, args.rdx, args.r10, args.r8_i32()),
            utimensat => result => self.handle_utimensat(args.rdi_i32(), args.rsi, args.rdx, args.r10_i32()),
            uname => result => self.handle_uname(args.rdi, thread.personality()),
            sethostname => result => self.handle_restricted_uts_write(),
            setdomainname => result => self.handle_restricted_uts_write(),

            // --- directory / path ops ---
            readlink => result => self.handle_readlinkat(abi::AT_FDCWD, args.rdi, args.rsi, args.rdx),
            readlinkat => result => self.handle_readlinkat(args.rdi_i32(), args.rsi, args.rdx, args.r10),
            getdents => result => self.handle_getdents(args.rdi_i32(), args.rsi, args.rdx),
            getdents64 => result => self.handle_getdents64(args.rdi_i32(), args.rsi, args.rdx),
            getcwd => result => self.handle_getcwd(args.rdi, args.rsi),
            chdir => result => self.handle_chdir(args.rdi),
            fchdir => result => self.handle_fchdir(args.rdi_i32()),
            chroot => result => self.handle_chroot(args.rdi),
            rename => result => self.handle_rename(args.rdi, args.rsi),
            mkdir => result => self.handle_mkdir(args.rdi, args.rsi),
            mkdirat => result => self.handle_mkdirat(args.rdi_i32(), args.rsi, args.rdx),
            rmdir => result => self.handle_rmdir(args.rdi),
            mknod => result => self.handle_mknod(args.rdi, args.rsi, args.rdx),
            mknodat => result => self.handle_mknodat(args.rdi_i32(), args.rsi, args.rdx, args.r10),
            link => result => self.handle_link(args.rdi, args.rsi),
            linkat => result => self.handle_linkat(args.rdi_i32(), args.rsi, args.rdx_i32(), args.r10, args.r8_i32()),
            unlink => result => self.handle_unlink(args.rdi),
            unlinkat => result => self.handle_unlinkat(args.rdi_i32(), args.rsi, args.rdx),
            symlink => result => self.handle_symlink(args.rdi, args.rsi),
            symlinkat => result => self.handle_symlinkat(args.rdi, args.rsi_i32(), args.rdx),

            // --- memory ---
            brk => result => self.handle_brk(args.rdi),
            mmap => result => self.handle_mmap(guest, MmapArgs {
                addr: args.rdi,
                len: args.rsi,
                prot: args.rdx,
                flags: args.r10,
                fd: args.r8_i32(),
                offset: args.r9,
            }),
            munmap => result => self.handle_munmap(guest, args.rdi, args.rsi),
            mprotect => result => self.handle_mprotect(guest, args.rdi, args.rsi, args.rdx),
            pkey_mprotect => result => self.handle_mprotect(guest, args.rdi, args.rsi, args.rdx),
            mremap => result => self.handle_mremap(guest, args.rdi, args.rsi, args.rdx, args.r10, ((args.r10 & 0x2) != 0).then_some(args.r8)),
            msync => result => self.handle_msync(args.rdi, args.rsi, args.rdx_i32()),
            mincore => result => self.handle_mincore(args.rdi, args.rsi, args.rdx),
            madvise => result => self.handle_madvise(args.rdi, args.rsi, args.rdx_i32()),
            mlock => result => self.handle_mlock(args.rdi, args.rsi),
            getrandom => result => self.handle_getrandom(args.rdi, args.rsi, args.rdx),
            membarrier => result => hostcalls::membarrier(args.rdi_i32(), args.rsi_u32(), args.rdx_i32()),
            mbind => result => self.handle_mbind(args.rdi, args.rsi, args.rdx_i32(), args.r10, args.r8, args.r9),
            set_mempolicy => result => self.handle_set_mempolicy(args.rdi_i32(), args.rsi, args.rdx),
            get_mempolicy => result => self.handle_get_mempolicy(args.rdi, args.rsi, args.rdx, args.r10, args.r8),
            shmget => result => self.handle_shmget(args.rdi_i32(), args.rsi, args.rdx_i32()),
            shmat => result => {
                crate::host_tso::share_memory(guest);
                self.handle_shmat(args.rdi_i32(), args.rsi, args.rdx_i32())
            },
            shmctl => result => self.handle_shmctl(args.rdi_i32(), args.rsi_i32(), args.rdx),
            shmdt => result => self.handle_shmdt(args.rdi),

            // --- network ---
            socket => result => self.handle_socket(args.rdi_i32(), args.rsi_i32(), args.rdx_i32()),
            connect => result => self.handle_connect(args.rdi_i32(), args.rsi, args.rdx),
            accept => result => self.handle_accept(args.rdi_i32(), args.rsi, args.rdx),
            accept4 => result => self.handle_accept4(args.rdi_i32(), args.rsi, args.rdx, args.r10_i32()),
            sendto => result => self.handle_sendto(args.rdi_i32(), args.rsi, args.rdx, args.r10_i32(), args.r8, args.r9),
            recvfrom => result => self.handle_recvfrom(args.rdi_i32(), args.rsi, args.rdx, args.r10_i32(), args.r8, args.r9),
            sendmsg => result => self.handle_sendmsg(args.rdi_i32(), args.rsi, args.rdx_i32()),
            recvmsg => result => self.handle_recvmsg(args.rdi_i32(), args.rsi, args.rdx_i32()),
            sendmmsg => result => self.handle_sendmmsg(args.rdi_i32(), args.rsi, args.rdx, args.r10_i32()),
            recvmmsg => result => self.handle_recvmmsg(args.rdi_i32(), args.rsi, args.rdx, args.r10_i32(), args.r8),
            shutdown => result => self.handle_shutdown(args.rdi_i32(), args.rsi_i32()),
            bind => result => self.handle_bind(args.rdi_i32(), args.rsi, args.rdx),
            listen => result => self.handle_listen(args.rdi_i32(), args.rsi_i32()),
            getsockname => result => self.handle_getsockname(args.rdi_i32(), args.rsi, args.rdx),
            getpeername => result => self.handle_getpeername(args.rdi_i32(), args.rsi, args.rdx),
            socketpair => result => self.handle_socketpair(args.rdi_i32(), args.rsi_i32(), args.rdx_i32(), args.r10),
            setsockopt => result => self.handle_setsockopt(args.rdi_i32(), args.rsi_i32(), args.rdx_i32(), args.r10, args.r8),
            getsockopt => result => self.handle_getsockopt(args.rdi_i32(), args.rsi_i32(), args.rdx_i32(), args.r10, args.r8),

            // --- epoll / poll ---
            poll => result => self.handle_poll(args.rdi, args.rsi, args.rdx_i32()),
            pselect6 => result => self.handle_pselect6(args.rdi_i32(), args.rsi, args.rdx, args.r10, args.r8, args.r9),
            ppoll => result => self.handle_ppoll(args.rdi, args.rsi, args.rdx, args.r10, args.r8),
            epoll_create => result => hostcalls::epoll_create(args.rdi_i32()),
            epoll_create1 => result => hostcalls::epoll_create1(args.rdi_i32()),
            epoll_wait => result => self.handle_epoll_pwait(args.rdi_i32(), args.rsi, args.rdx_i32(), args.r10_i32(), 0, 0),
            epoll_ctl => result => self.handle_epoll_ctl(args.rdi_i32(), args.rsi_i32(), args.rdx_i32(), args.r10),
            epoll_pwait => result => self.handle_epoll_pwait(args.rdi_i32(), args.rsi, args.rdx_i32(), args.r10_i32(), args.r8, args.r9),
            epoll_pwait2 => result => self.handle_epoll_pwait2(args.rdi_i32(), args.rsi, args.rdx_i32(), args.r10, args.r8, args.r9),

            // --- signals ---
            rt_sigprocmask => result => self.handle_rt_sigprocmask(thread, args.rdi, args.rsi, args.rdx, args.r10),
            rt_sigaction => result => self.handle_rt_sigaction(args.rdi_i32(), args.rsi, args.rdx, args.r10),
            rt_sigqueueinfo => result => self.handle_rt_sigqueueinfo(args.rdi_i32(), args.rsi_i32(), args.rdx),
            sigaltstack => result => self.handle_sigaltstack(thread, args.rdi, args.rsi, guest.gpr[Gpr::Rsp.index()]),
            rt_sigreturn => resume_host => self.handle_rt_sigreturn(thread, guest),
            tgkill => result => Err::<u64, _>(ERRNO_ENOSYS),
            rt_sigtimedwait => result => self.handle_rt_sigtimedwait(args.rdi, args.rsi, args.rdx, args.r10),
            rt_tgsigqueueinfo => result => self.handle_rt_tgsigqueueinfo(args.rdi_i32(), args.rsi_i32(), args.rdx_i32(), args.r10),
            signalfd => result => self.handle_signalfd4(args.rdi_i32(), args.rsi, args.rdx, 0),
            signalfd4 => result => self.handle_signalfd4(args.rdi_i32(), args.rsi, args.rdx, args.r10_i32()),
            timerfd_create => result => self.handle_timerfd_create(args.rdi_i32(), args.rsi_i32()),
            timerfd_settime => result => self.handle_timerfd_settime(args.rdi_i32(), args.rsi_i32(), args.rdx, args.r10),
            timerfd_gettime => result => self.handle_timerfd_gettime(args.rdi_i32(), args.rsi),

            // --- inotify / eventfd ---
            inotify_init => result => hostcalls::inotify_init(),
            inotify_init1 => result => hostcalls::inotify_init1(args.rdi_i32()),
            inotify_add_watch => result => self.handle_inotify_add_watch(args.rdi_i32(), args.rsi, args.rdx),
            inotify_rm_watch => result => hostcalls::inotify_rm_watch(args.rdi_i32(), args.rsi_i32()),
            eventfd => result => self.handle_eventfd(args.rdi, 0),
            eventfd2 => result => self.handle_eventfd(args.rdi, args.rsi_i32()),

            // --- time ---
            time => result => self.handle_time(args.rdi),
            gettimeofday => result => self.handle_gettimeofday(args.rdi, args.rsi),
            getcpu => result => self.handle_getcpu(args.rdi, args.rsi, args.rdx),
            clock_gettime => result => self.handle_clock_gettime(args.rdi_i32(), args.rsi),
            clock_getres => result => self.handle_clock_getres(args.rdi_i32(), args.rsi),
            clock_nanosleep => result => self.handle_clock_nanosleep(args.rdi_i32(), args.rsi_i32(), args.rdx, args.r10),
            pause => result => self.handle_pause(),
            nanosleep => result => self.handle_nanosleep(args.rdi, args.rsi),
            getitimer => result => self.handle_getitimer(args.rdi_i32(), args.rsi),
            alarm => result => self.handle_alarm(args.rdi as u32),
            setitimer => result => self.handle_setitimer(args.rdi_i32(), args.rsi, args.rdx),
            times => result => self.handle_times(args.rdi),

            // --- identity / credentials ---
            getpid => value => thread.identity().pid,
            kill => result => hostcalls::kill(args.rdi_i32(), args.rsi_i32()).map(|()| 0_u64),
            getppid => value => hostcalls::getppid(),
            gettid => value => thread.identity().tid,
            tkill => result => hostcalls::tkill(args.rdi, args.rsi_i32()).map(|()| 0_u64),
            getuid => value => hostcalls::getuid(),
            getgid => value => hostcalls::getgid(),
            geteuid => value => hostcalls::geteuid(),
            getegid => value => hostcalls::getegid(),
            setuid => result => self.handle_setuid(args.rdi),
            setgid => result => self.handle_setgid(args.rdi),
            setreuid => result => hostcalls::setreuid(args.rdi as u32, args.rsi as u32),
            setregid => result => hostcalls::setregid(args.rdi as u32, args.rsi as u32),
            setresuid => result => hostcalls::setresuid(args.rdi as u32, args.rsi as u32, args.rdx as u32),
            getresuid => result => self.handle_getresuid(args.rdi, args.rsi, args.rdx),
            setresgid => result => hostcalls::setresgid(args.rdi as u32, args.rsi as u32, args.rdx as u32),
            getresgid => result => self.handle_getresgid(args.rdi, args.rsi, args.rdx),
            setfsuid => result => hostcalls::setfsuid(args.rdi as u32),
            setfsgid => result => hostcalls::setfsgid(args.rdi as u32),
            getgroups => result => self.handle_getgroups(args.rdi, args.rsi),
            setgroups => result => self.handle_setgroups(args.rdi, args.rsi),
            getpgrp => result => hostcalls::getpgrp(),
            setpgid => result => hostcalls::setpgid(args.rdi_i32(), args.rsi_i32()),
            getpgid => result => hostcalls::getpgid(args.rdi_i32()),
            setsid => result => hostcalls::setsid(),
            getsid => result => hostcalls::getsid(args.rdi_i32()),
            ptrace => result => self.handle_ptrace(GuestMode::X86_64, args.rdi, args.rsi, args.rdx, args.r10),
            capget => result => self.handle_capget(args.rdi, args.rsi),
            capset => result => self.handle_capset(args.rdi, args.rsi),
            personality => result => self.handle_personality(thread, args.rdi),
            umask => value => self.handle_umask(args.rdi),

            // --- scheduling / resources ---
            sched_yield => result => hostcalls::sched_yield(),
            sched_setscheduler => result => self.handle_sched_setscheduler(args.rdi_i32(), args.rsi_i32(), args.rdx),
            sched_setaffinity => result => self.handle_sched_setaffinity(args.rdi_i32(), args.rsi, args.rdx),
            sched_getaffinity => result => self.handle_sched_getaffinity(args.rdi_i32(), args.rsi, args.rdx),
            sched_getparam => result => self.handle_sched_getparam(args.rdi_i32(), args.rsi),
            sched_getscheduler => result => self.handle_sched_getscheduler(args.rdi_i32()),
            sched_get_priority_max => result => hostcalls::sched_get_priority_max(args.rdi_i32()),
            sched_get_priority_min => result => hostcalls::sched_get_priority_min(args.rdi_i32()),
            getrlimit => result => self.handle_getrlimit(args.rdi as u32, args.rsi),
            setrlimit => result => self.handle_setrlimit(args.rdi as u32, args.rsi),
            prlimit64 => result => self.handle_prlimit64(args.rdi_i32(), args.rsi_u32(), args.rdx, args.r10),
            getrusage => result => self.handle_getrusage(args.rdi_i32(), args.rsi),
            sysinfo => result => self.handle_sysinfo(args.rdi),
            getpriority => result => self.handle_getpriority(args.rdi_i32(), args.rsi),
            setpriority => result => self.handle_setpriority(args.rdi_i32(), args.rsi, args.rdx_i32()),

            // --- Additional x64 syscall entries ---
            select => result => self.handle_select(args.rdi_i32(), args.rsi, args.rdx, args.r10, args.r8),
            semget => result => hostcalls::semget(args.rdi, args.rsi, args.rdx),
            semop => result => hostcalls::semop(args.rdi, args.rsi, args.rdx),
            semctl => result => self.handle_semctl(args.rdi, args.rsi, args.rdx, args.r10),
            msgget => result => hostcalls::msgget(args.rdi, args.rsi),
            msgsnd => result => hostcalls::msgsnd(args.rdi, args.rsi, args.rdx, args.r10),
            msgrcv => result => hostcalls::msgrcv(args.rdi, args.rsi, args.rdx, args.r10, args.r8),
            msgctl => result => hostcalls::msgctl(args.rdi, args.rsi, args.rdx),
            syslog => result => hostcalls::syslog(args.rdi, args.rsi, args.rdx),
            rt_sigpending => result => self.handle_rt_sigpending(args.rdi, args.rsi),
            rt_sigsuspend => result => self.handle_rt_sigsuspend(args.rdi, args.rsi),
            utime => result => self.handle_utime(args.rdi, args.rsi),
            uselib => result => Err::<u64, _>(ERRNO_ENOSYS),
            ustat => result => Err::<u64, _>(ERRNO_ENOSYS),
            sysfs => result => Err::<u64, _>(ERRNO_ENOSYS),
            sched_setparam => result => self.handle_sched_setparam(args.rdi_i32(), args.rsi),
            sched_rr_get_interval => result => self.handle_sched_rr_get_interval(args.rdi_i32(), args.rsi),
            munlock => result => self.handle_munlock(args.rdi, args.rsi),
            mlockall => result => hostcalls::mlockall(args.rdi_i32()),
            munlockall => result => hostcalls::munlockall(),
            vhangup => result => Err::<u64, _>(ERRNO_EPERM),
            pivot_root => result => hostcalls::pivot_root(args.rdi, args.rsi),
            _sysctl => result => Err::<u64, _>(ERRNO_ENOSYS),
            adjtimex => result => hostcalls::adjtimex(args.rdi),
            acct => result => hostcalls::acct(args.rdi),
            settimeofday => result => hostcalls::settimeofday(args.rdi, args.rsi),
            mount => result => hostcalls::mount(args.rdi, args.rsi, args.rdx, args.r10, args.r8),
            umount2 => result => hostcalls::umount2(args.rdi, args.rsi),
            swapon => result => hostcalls::swapon(args.rdi, args.rsi),
            swapoff => result => hostcalls::swapoff(args.rdi),
            reboot => result => Err::<u64, _>(ERRNO_EPERM),
            iopl => result => Err::<u64, _>(ERRNO_EPERM),
            ioperm => result => Err::<u64, _>(ERRNO_EPERM),
            create_module => result => Err::<u64, _>(ERRNO_ENOSYS),
            init_module => result => Err::<u64, _>(ERRNO_EPERM),
            delete_module => result => Err::<u64, _>(ERRNO_EPERM),
            setxattr => result => self.handle_setxattr(args.rdi, args.rsi, args.rdx, args.r10, args.r8_i32()),
            lsetxattr => result => self.handle_lsetxattr(args.rdi, args.rsi, args.rdx, args.r10, args.r8_i32()),
            fsetxattr => result => self.handle_fsetxattr(args.rdi_i32(), args.rsi, args.rdx, args.r10, args.r8_i32()),
            getxattr => result => self.handle_getxattr(args.rdi, args.rsi, args.rdx, args.r10),
            lgetxattr => result => self.handle_lgetxattr(args.rdi, args.rsi, args.rdx, args.r10),
            fgetxattr => result => self.handle_fgetxattr(args.rdi_i32(), args.rsi, args.rdx, args.r10),
            listxattr => result => self.handle_listxattr(args.rdi, args.rsi, args.rdx),
            llistxattr => result => self.handle_llistxattr(args.rdi, args.rsi, args.rdx),
            flistxattr => result => self.handle_flistxattr(args.rdi_i32(), args.rsi, args.rdx),
            removexattr => result => self.handle_removexattr(args.rdi, args.rsi),
            lremovexattr => result => self.handle_lremovexattr(args.rdi, args.rsi),
            fremovexattr => result => self.handle_fremovexattr(args.rdi_i32(), args.rsi),
            set_thread_area => result => Err::<u64, _>(ERRNO_ENOSYS),
            io_setup => result => {
                crate::host_tso::share_memory(guest);
                hostcalls::io_setup(args.rdi, args.rsi)
            },
            io_destroy => result => hostcalls::io_destroy(args.rdi),
            io_getevents => result => hostcalls::io_getevents(args.rdi, args.rsi, args.rdx, args.r10, args.r8),
            io_submit => result => hostcalls::io_submit(args.rdi, args.rsi, args.rdx),
            io_cancel => result => hostcalls::io_cancel(args.rdi, args.rsi, args.rdx),
            get_thread_area => result => Err::<u64, _>(ERRNO_ENOSYS),
            lookup_dcookie => result => Err::<u64, _>(ERRNO_EPERM),
            epoll_ctl_old => result => Err::<u64, _>(ERRNO_ENOSYS),
            epoll_wait_old => result => Err::<u64, _>(ERRNO_ENOSYS),
            remap_file_pages => result => hostcalls::remap_file_pages(args.rdi, args.rsi, args.rdx, args.r10, args.r8),
            restart_syscall => result => Err::<u64, _>(ERRNO_ENOSYS),
            semtimedop => result => hostcalls::semtimedop(args.rdi, args.rsi, args.rdx, args.r10),
            timer_create => result => hostcalls::timer_create(args.rdi, args.rsi, args.rdx),
            timer_settime => result => hostcalls::timer_settime(args.rdi, args.rsi, args.rdx, args.r10),
            timer_gettime => result => hostcalls::timer_gettime(args.rdi, args.rsi),
            timer_getoverrun => result => hostcalls::timer_getoverrun(args.rdi),
            timer_delete => result => hostcalls::timer_delete(args.rdi),
            clock_settime => result => hostcalls::clock_settime(args.rdi, args.rsi),
            utimes => result => self.handle_utimes(args.rdi, args.rsi),
            vserver => result => Err::<u64, _>(ERRNO_ENOSYS),
            mq_open => result => hostcalls::mq_open(args.rdi, args.rsi, args.rdx, args.r10),
            mq_unlink => result => hostcalls::mq_unlink(args.rdi),
            mq_timedsend => result => hostcalls::mq_timedsend(args.rdi, args.rsi, args.rdx, args.r10, args.r8),
            mq_timedreceive => result => hostcalls::mq_timedreceive(args.rdi, args.rsi, args.rdx, args.r10, args.r8),
            mq_notify => result => hostcalls::mq_notify(args.rdi, args.rsi),
            mq_getsetattr => result => hostcalls::mq_getsetattr(args.rdi, args.rsi, args.rdx),
            kexec_load => result => Err::<u64, _>(ERRNO_EPERM),
            add_key => result => hostcalls::add_key(args.rdi, args.rsi, args.rdx, args.r10, args.r8),
            request_key => result => hostcalls::request_key(args.rdi, args.rsi, args.rdx, args.r10),
            keyctl => result => hostcalls::keyctl(args.rdi, args.rsi, args.rdx, args.r10, args.r8),
            ioprio_set => result => hostcalls::ioprio_set(args.rdi, args.rsi),
            ioprio_get => result => hostcalls::ioprio_get(args.rdi, args.rsi, args.rdx),
            migrate_pages => result => hostcalls::migrate_pages(args.rdi, args.rsi, args.rdx, args.r10),
            futimesat => result => self.handle_futimesat(args.rdi_i32(), args.rsi, args.rdx),
            renameat => result => self.handle_renameat(args.rdi_i32(), args.rsi, args.rdx_i32(), args.r10),
            splice => result => hostcalls::splice(args.rdi, args.rsi, args.rdx, args.r10, args.r8, args.r9),
            tee => result => hostcalls::tee(args.rdi, args.rsi, args.rdx, args.r10),
            vmsplice => result => {
                crate::host_tso::share_memory(guest);
                hostcalls::vmsplice(args.rdi, args.rsi, args.rdx, args.r10)
            },
            move_pages => result => hostcalls::move_pages(args.rdi, args.rsi, args.rdx, args.r10, args.r8, args.r9),
            perf_event_open => result => Err::<u64, _>(abi::EACCES),
            fanotify_init => result => hostcalls::fanotify_init(args.rdi, args.rsi),
            fanotify_mark => result => hostcalls::fanotify_mark(args.rdi, args.rsi, args.rdx, args.r10, args.r8),
            name_to_handle_at => result => hostcalls::name_to_handle_at(args.rdi, args.rsi, args.rdx, args.r10, args.r8),
            open_by_handle_at => result => hostcalls::open_by_handle_at(
                args.rdi,
                args.rsi,
                remap_open_flags_from_x86_64(args.rdx_i32()) as u64,
            ),
            clock_adjtime => result => hostcalls::clock_adjtime(args.rdi, args.rsi),
            setns => result => hostcalls::setns(args.rdi, args.rsi),
            process_vm_readv => result => hostcalls::process_vm_readv(args.rdi, args.rsi, args.rdx, args.r10, args.r8, args.r9),
            process_vm_writev => result => hostcalls::process_vm_writev(args.rdi, args.rsi, args.rdx, args.r10, args.r8, args.r9),
            kcmp => result => hostcalls::kcmp(args.rdi, args.rsi, args.rdx, args.r10, args.r8),
            finit_module => result => Err::<u64, _>(ERRNO_EPERM),
            sched_setattr => result => hostcalls::sched_setattr(args.rdi, args.rsi, args.rdx),
            sched_getattr => result => hostcalls::sched_getattr(args.rdi, args.rsi, args.rdx, args.r10),
            renameat2 => result => self.handle_renameat2(args.rdi_i32(), args.rsi, args.rdx_i32(), args.r10, args.r8),
            kexec_file_load => result => Err::<u64, _>(ERRNO_EPERM),
            bpf => result => Err::<u64, _>(ERRNO_EPERM),
            userfaultfd => result => Err::<u64, _>(ERRNO_ENOSYS),
            mlock2 => result => self.handle_mlock2(args.rdi, args.rsi, args.rdx),
            pkey_alloc => result => hostcalls::pkey_alloc(args.rdi, args.rsi),
            pkey_free => result => hostcalls::pkey_free(args.rdi),
            io_pgetevents => result => hostcalls::io_pgetevents(args.rdi, args.rsi, args.rdx, args.r10, args.r8, args.r9),
            uretprobe => result => Err::<u64, _>(ERRNO_ENOSYS),
            io_uring_setup => result => Err::<u64, _>(ERRNO_ENOSYS),
            io_uring_enter => result => Err::<u64, _>(ERRNO_ENOSYS),
            io_uring_register => result => Err::<u64, _>(ERRNO_ENOSYS),
            open_tree => result => hostcalls::open_tree(args.rdi, args.rsi, args.rdx),
            move_mount => result => hostcalls::move_mount(args.rdi, args.rsi, args.rdx, args.r10, args.r8),
            fsopen => result => hostcalls::fsopen(args.rdi, args.rsi, args.rdx),
            fsconfig => result => hostcalls::fsconfig(args.rdi, args.rsi, args.rdx, args.r10, args.r8),
            fsmount => result => hostcalls::fsmount(args.rdi, args.rsi, args.rdx),
            fspick => result => hostcalls::fspick(args.rdi, args.rsi, args.rdx),
            pidfd_open => result => hostcalls::pidfd_open(args.rdi, args.rsi),
            pidfd_getfd => result => hostcalls::pidfd_getfd(args.rdi, args.rsi, args.rdx),
            process_madvise => result => hostcalls::process_madvise(args.rdi, args.rsi, args.rdx, args.r10, args.r8),
            mount_setattr => result => hostcalls::mount_setattr(args.rdi, args.rsi, args.rdx, args.r10, args.r8),
            quotactl_fd => result => hostcalls::quotactl_fd(args.rdi, args.rsi, args.rdx, args.r10),
            landlock_create_ruleset => result => hostcalls::landlock_create_ruleset(args.rdi, args.rsi, args.rdx),
            landlock_add_rule => result => hostcalls::landlock_add_rule(args.rdi, args.rsi, args.rdx, args.r10),
            landlock_restrict_self => result => hostcalls::landlock_restrict_self(args.rdi, args.rsi),
            memfd_secret => result => hostcalls::memfd_secret(args.rdi),
            process_mrelease => result => hostcalls::process_mrelease(args.rdi, args.rsi),
            futex_waitv => result => hostcalls::futex_waitv(args.rdi, args.rsi, args.rdx, args.r10, args.r8),
            set_mempolicy_home_node => result => hostcalls::set_mempolicy_home_node(args.rdi, args.rsi, args.rdx, args.r10),
            cachestat => result => hostcalls::cachestat(args.rdi, args.rsi, args.rdx, args.r10),
            fchmodat2 => result => self.handle_fchmodat2(args.rdi_i32(), args.rsi, args.rdx, args.r10_i32()),
            map_shadow_stack => result => Err::<u64, _>(ERRNO_EOPNOTSUPP),
            futex_wake => result => hostcalls::futex_wake(args.rdi, args.rsi, args.rdx, args.r10),
            futex_wait => result => hostcalls::futex_wait(args.rdi, args.rsi, args.rdx, args.r10, args.r8, args.r9),
            futex_requeue => result => hostcalls::futex_requeue(args.rdi, args.rsi, args.rdx, args.r10),
            statmount => result => hostcalls::statmount(args.rdi, args.rsi, args.rdx, args.r10),
            listmount => result => hostcalls::listmount(args.rdi, args.rsi, args.rdx, args.r10),
            lsm_get_self_attr => result => hostcalls::lsm_get_self_attr(args.rdi, args.rsi, args.rdx, args.r10),
            lsm_set_self_attr => result => hostcalls::lsm_set_self_attr(args.rdi, args.rsi, args.rdx, args.r10),
            lsm_list_modules => result => hostcalls::lsm_list_modules(args.rdi, args.rsi, args.rdx),
            mseal => result => hostcalls::mseal(args.rdi, args.rsi, args.rdx),
            setxattrat => result => Err::<u64, _>(ERRNO_ENOSYS),
            getxattrat => result => Err::<u64, _>(ERRNO_ENOSYS),
            listxattrat => result => Err::<u64, _>(ERRNO_ENOSYS),
            removexattrat => result => Err::<u64, _>(ERRNO_ENOSYS),

            // --- thread / arch ---
            arch_prctl => result => self.handle_arch_prctl(thread, guest, args.rdi, args.rsi),
            modify_ldt => result => self.handle_modify_ldt(thread, args.rdi, args.rsi, args.rdx),
            prctl => result => self.handle_prctl(thread, args.rdi_i32(), args.rsi, args.rdx, args.r10, args.r8),
            seccomp => result => self.handle_seccomp(thread, args.rdi as u32, args.rsi as u32, args.rdx),
            unshare => result => self.handle_unshare(args.rdi),
            futex => result => self.handle_futex(args.rdi, args.rsi_u32(), args.rdx_u32(), args.r10, args.r8, args.r9_u32()),
            set_tid_address => value => { thread.set_clear_child_tid((args.rdi != 0).then_some(args.rdi)); thread.identity().tid },
            set_robust_list => result => self.handle_set_robust_list(thread, GuestRobustListAbi::X86_64, args.rdi, args.rsi).map(|()| 0_u64),
            get_robust_list => result => self.handle_get_robust_list(thread, args.rdi_i32(), args.rsi, args.rdx),
            pidfd_send_signal => result => self.handle_pidfd_send_signal(args.rdi_i32(), args.rsi_i32(), args.rdx, args.r10 as u32),
            rseq => result => Err::<u64, _>(ERRNO_ENOSYS)
        )
    }
}
