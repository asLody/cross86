use alloc::ffi::CString;

use super::*;

pub(super) trait FdSyscalls {
    fn handle_memfd_create(&self, name_addr: u64, flags: u64) -> Result<i32, i32>;
    fn handle_dup(&self, fd: i32) -> Result<i32, i32>;
    fn handle_dup2(&self, oldfd: i32, newfd: i32) -> Result<i32, i32>;
    fn handle_dup3(&self, oldfd: i32, newfd: i32, flags: i32) -> Result<i32, i32>;
    fn handle_fcntl(&self, fd: i32, cmd: u64, arg: u64) -> Result<i32, i32>;
    fn handle_flock(&self, fd: i32, operation: i32) -> Result<(), i32>;
    fn handle_pipe(&self, guest_fds_addr: u64, flags: i32) -> Result<(), i32>;
    fn handle_eventfd(&self, initval: u64, flags: i32) -> Result<i32, i32>;
    fn handle_inotify_add_watch(&self, fd: i32, path_addr: u64, mask: u64) -> Result<i32, i32>;
}

impl FdSyscalls for LinuxSyscallDispatcher {
    fn handle_memfd_create(&self, name_addr: u64, flags: u64) -> Result<i32, i32> {
        let name = CString::new(read_guest_c_string(&self.process, name_addr)?)
            .map_err(|_| ERRNO_EINVAL)?;
        hostcalls::memfd_create(&name, flags as u32)
    }

    fn handle_dup(&self, fd: i32) -> Result<i32, i32> {
        if crate::internal_fd::is_internal(fd) {
            return Err(ERRNO_EBADF);
        }
        hostcalls::fcntl(fd, X64_F_DUPFD, 0)
    }

    fn handle_dup2(&self, oldfd: i32, newfd: i32) -> Result<i32, i32> {
        crate::internal_fd::dup2_guest(oldfd, newfd)
    }

    fn handle_dup3(&self, oldfd: i32, newfd: i32, flags: i32) -> Result<i32, i32> {
        crate::internal_fd::dup3_guest(oldfd, newfd, remap_open_flags_from_x86_64(flags))
    }

    fn handle_fcntl(&self, fd: i32, cmd: u64, arg: u64) -> Result<i32, i32> {
        if crate::internal_fd::is_internal(fd) {
            return Err(ERRNO_EBADF);
        }
        let cmd = i32::try_from(cmd).map_err(|_| ERRNO_EINVAL)?;
        let arg_i32 = arg as i32;
        match cmd {
            X64_F_DUPFD | X64_F_DUPFD_CLOEXEC => hostcalls::fcntl(fd, cmd, arg_i32 as usize),
            X64_F_GETFD => hostcalls::fcntl(fd, cmd, 0),
            X64_F_SETFD => hostcalls::fcntl(fd, cmd, remap_fd_flags_from_x86_64(arg_i32) as usize),
            X64_F_GETFL => hostcalls::fcntl(fd, cmd, 0).map(remap_open_flags_to_x86_64),
            X64_F_SETFL => {
                hostcalls::fcntl(fd, cmd, remap_open_flags_from_x86_64(arg_i32) as usize)
            }
            X64_F_GETLK | X64_F_OFD_GETLK => {
                self.with_guest_optional_inout_pod::<GuestFlock64, _, _>(arg, |lock| {
                    hostcalls::fcntl(fd, cmd, lock as usize)
                })
            }
            X64_F_GETLK64 => {
                self.with_guest_optional_inout_pod::<GuestFlock64, _, _>(arg, |lock| {
                    hostcalls::fcntl(fd, X64_F_GETLK, lock as usize)
                })
            }
            X64_F_SETLK | X64_F_SETLKW | X64_F_SETLK64 | X64_F_SETLKW64 | X64_F_OFD_SETLK
            | X64_F_OFD_SETLKW => {
                let host_cmd = match cmd {
                    X64_F_SETLK64 => X64_F_SETLK,
                    X64_F_SETLKW64 => X64_F_SETLKW,
                    other => other,
                };
                if arg == 0 {
                    hostcalls::fcntl(fd, host_cmd, 0)
                } else {
                    let mut lock = read_guest_pod::<GuestFlock64>(&self.process, arg)?;
                    hostcalls::fcntl(fd, host_cmd, (&mut lock as *mut GuestFlock64) as usize)
                }
            }
            X64_F_SETOWN_EX => {
                self.with_guest_optional_inout_pod::<GuestFOwnerEx, _, _>(arg, |owner| {
                    hostcalls::fcntl(fd, cmd, owner as usize)
                })
            }
            X64_F_GETOWN_EX => self.with_guest_out_pod::<GuestFOwnerEx, _, _>(arg, |owner| {
                hostcalls::fcntl(fd, cmd, owner as usize)
            }),
            X64_F_SETOWN | X64_F_GETOWN | X64_F_SETSIG | X64_F_GETSIG | X64_F_SETLEASE
            | X64_F_GETLEASE | X64_F_NOTIFY | X64_F_SETPIPE_SZ | X64_F_GETPIPE_SZ
            | X64_F_ADD_SEALS | X64_F_GET_SEALS => hostcalls::fcntl(fd, cmd, arg as usize),
            _ => hostcalls::fcntl(fd, cmd, arg as usize),
        }
    }

    fn handle_flock(&self, fd: i32, operation: i32) -> Result<(), i32> {
        if crate::internal_fd::is_internal(fd) {
            return Err(ERRNO_EBADF);
        }
        hostcalls::flock(fd, operation)
    }

    fn handle_pipe(&self, guest_fds_addr: u64, flags: i32) -> Result<(), i32> {
        let mut host_fds = [0_i32; 2];
        hostcalls::pipe2(&mut host_fds, remap_open_flags_from_x86_64(flags))?;
        if let Err(errno) = write_guest_pod(&self.process, guest_fds_addr, &host_fds) {
            hostcalls::close_quietly(host_fds[0]);
            hostcalls::close_quietly(host_fds[1]);
            return Err(errno);
        }
        Ok(())
    }

    fn handle_eventfd(&self, initval: u64, flags: i32) -> Result<i32, i32> {
        hostcalls::eventfd2(initval as u32, flags)
    }

    fn handle_inotify_add_watch(&self, fd: i32, path_addr: u64, mask: u64) -> Result<i32, i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        hostcalls::inotify_add_watch(fd, path.as_ptr().cast(), mask as u32)
    }
}
