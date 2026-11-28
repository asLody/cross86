use alloc::ffi::CString;
use core::mem::size_of;
use core::ptr;

use super::*;

pub(super) trait FileSyscalls {
    fn handle_openat(
        &self,
        dirfd: i32,
        path_addr: u64,
        guest_flags: u64,
        mode: u64,
    ) -> Result<i32, i32>;
    fn handle_openat2(
        &self,
        dirfd: i32,
        path_addr: u64,
        how_addr: u64,
        size: u64,
    ) -> Result<i32, i32>;
    fn handle_truncate(&self, path_addr: u64, length: u64) -> Result<(), i32>;
    fn handle_ftruncate(&self, fd: i32, length: u64) -> Result<(), i32>;
    fn handle_fstat(&self, fd: i32, stat_addr: u64) -> Result<(), i32>;
    fn handle_statfs(&self, path_addr: u64, statfs_addr: u64) -> Result<(), i32>;
    fn handle_fstatfs(&self, fd: i32, statfs_addr: u64) -> Result<(), i32>;
    fn handle_utimensat(
        &self,
        dirfd: i32,
        path_addr: u64,
        times_addr: u64,
        flags: i32,
    ) -> Result<(), i32>;
    fn handle_stat(&self, path_addr: u64, stat_addr: u64) -> Result<(), i32>;
    fn handle_lstat(&self, path_addr: u64, stat_addr: u64) -> Result<(), i32>;
    fn handle_stat_path(&self, path_addr: u64, stat_addr: u64, flags: i32) -> Result<(), i32>;
    fn handle_newfstatat(
        &self,
        dirfd: i32,
        path_addr: u64,
        stat_addr: u64,
        flags: i32,
    ) -> Result<(), i32>;
    fn handle_faccessat(
        &self,
        dirfd: i32,
        path_addr: u64,
        mode: u64,
        flags: i32,
    ) -> Result<(), i32>;
    fn handle_chmod(&self, path_addr: u64, mode: u64) -> Result<(), i32>;
    fn handle_fchmod(&self, fd: i32, mode: u64) -> Result<(), i32>;
    fn handle_chown(&self, path_addr: u64, owner: u64, group: u64) -> Result<(), i32>;
    fn handle_lchown(&self, path_addr: u64, owner: u64, group: u64) -> Result<(), i32>;
    fn handle_fchown(&self, fd: i32, owner: u64, group: u64) -> Result<(), i32>;
    fn handle_fchownat(
        &self,
        dirfd: i32,
        path_addr: u64,
        owner: u64,
        group: u64,
        flags: i32,
    ) -> Result<(), i32>;
    fn handle_fchmodat(&self, dirfd: i32, path_addr: u64, mode: u64) -> Result<(), i32>;
    fn handle_fchmodat2(
        &self,
        dirfd: i32,
        path_addr: u64,
        mode: u64,
        flags: i32,
    ) -> Result<(), i32>;
}

impl FileSyscalls for LinuxSyscallDispatcher {
    fn handle_openat(
        &self,
        dirfd: i32,
        path_addr: u64,
        guest_flags: u64,
        mode: u64,
    ) -> Result<i32, i32> {
        let raw_path = read_guest_c_string(&self.process, path_addr)?;
        if let Some(result) =
            procfs::open_special_file(&self.process, &raw_path, guest_flags as i32)
        {
            return result;
        }
        let path = guest_path_cstring_from_bytes(&self.process, raw_path)?;
        let host_flags = remap_open_flags_from_x86_64(guest_flags as i32);
        let touch_symlink_atime =
            (guest_flags as i32 & X64_O_NOFOLLOW) == 0 && self.is_symlink_path(dirfd, &path);
        let fd = hostcalls::openat(dirfd, &path, host_flags, mode as u32)?;
        if touch_symlink_atime {
            self.touch_symlink_atime(dirfd, &path);
        }
        Ok(fd)
    }

    fn handle_openat2(
        &self,
        dirfd: i32,
        path_addr: u64,
        how_addr: u64,
        size: u64,
    ) -> Result<i32, i32> {
        const ERRNO_E2BIG: i32 = 7;
        const OPEN_HOW_SIZE_VER0: usize = size_of::<GuestOpenHow>();
        if size < OPEN_HOW_SIZE_VER0 as u64 {
            return Err(ERRNO_EINVAL);
        }
        if size > self.process.host_page_size() {
            return Err(ERRNO_E2BIG);
        }
        let size = usize::try_from(size).map_err(|_| ERRNO_E2BIG)?;
        let mut raw_how = vec![0_u8; size];
        self.process
            .read_memory(how_addr, &mut raw_how)
            .map_err(map_frontend_memory_error)?;
        if raw_how[OPEN_HOW_SIZE_VER0..].iter().any(|byte| *byte != 0) {
            return Err(ERRNO_E2BIG);
        }
        let mut head = [0_u8; OPEN_HOW_SIZE_VER0];
        head.copy_from_slice(&raw_how[..OPEN_HOW_SIZE_VER0]);
        let guest_how = GuestOpenHow {
            flags: u64::from_le_bytes([
                head[0], head[1], head[2], head[3], head[4], head[5], head[6], head[7],
            ]),
            mode: u64::from_le_bytes([
                head[8], head[9], head[10], head[11], head[12], head[13], head[14], head[15],
            ]),
            resolve: u64::from_le_bytes([
                head[16], head[17], head[18], head[19], head[20], head[21], head[22], head[23],
            ]),
        };
        let path = guest_path_cstring(&self.process, path_addr)?;
        let host_how = HostOpenHow {
            flags: remap_open_flags_u64_from_x86_64(guest_how.flags),
            mode: guest_how.mode,
            resolve: guest_how.resolve,
        };
        hostcalls::openat2(dirfd, &path, &host_how)
    }

    fn handle_truncate(&self, path_addr: u64, length: u64) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        let length = i64::try_from(length).map_err(|_| ERRNO_EINVAL)?;
        hostcalls::truncate(&path, length)
    }

    fn handle_ftruncate(&self, fd: i32, length: u64) -> Result<(), i32> {
        let length = i64::try_from(length).map_err(|_| ERRNO_EINVAL)?;
        hostcalls::ftruncate(fd, length)
    }

    fn handle_fstat(&self, fd: i32, stat_addr: u64) -> Result<(), i32> {
        let stat = GuestStat::from_host(hostcalls::fstat(fd)?);
        write_guest_pod(&self.process, stat_addr, &stat)
    }

    fn handle_statfs(&self, path_addr: u64, statfs_addr: u64) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        let statfs: GuestStatfs = hostcalls::statfs(&path)?;
        write_guest_pod(&self.process, statfs_addr, &statfs)
    }

    fn handle_fstatfs(&self, fd: i32, statfs_addr: u64) -> Result<(), i32> {
        let statfs: GuestStatfs = hostcalls::fstatfs(fd)?;
        write_guest_pod(&self.process, statfs_addr, &statfs)
    }

    fn handle_utimensat(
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
                read_guest_pod::<GuestTimespec>(&self.process, times_addr)?,
                read_guest_pod::<GuestTimespec>(
                    &self.process,
                    times_addr + size_of::<GuestTimespec>() as u64,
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

    fn handle_stat(&self, path_addr: u64, stat_addr: u64) -> Result<(), i32> {
        self.handle_stat_path(path_addr, stat_addr, 0)
    }

    fn handle_lstat(&self, path_addr: u64, stat_addr: u64) -> Result<(), i32> {
        self.handle_stat_path(path_addr, stat_addr, crate::abi::AT_SYMLINK_NOFOLLOW)
    }

    fn handle_stat_path(&self, path_addr: u64, stat_addr: u64, flags: i32) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        let stat = GuestStat::from_host(hostcalls::fstatat(crate::abi::AT_FDCWD, &path, flags)?);
        write_guest_pod(&self.process, stat_addr, &stat)
    }

    fn handle_newfstatat(
        &self,
        dirfd: i32,
        path_addr: u64,
        stat_addr: u64,
        flags: i32,
    ) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        let stat = GuestStat::from_host(hostcalls::fstatat(dirfd, &path, flags)?);
        write_guest_pod(&self.process, stat_addr, &stat)
    }

    fn handle_faccessat(
        &self,
        dirfd: i32,
        path_addr: u64,
        mode: u64,
        flags: i32,
    ) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        if flags == 0 {
            hostcalls::faccessat(dirfd, &path, mode as i32)
        } else {
            hostcalls::faccessat2(dirfd, &path, mode as i32, flags)
        }
    }

    fn handle_chmod(&self, path_addr: u64, mode: u64) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        hostcalls::fchmodat(crate::abi::AT_FDCWD, &path, mode as u32)
    }

    fn handle_fchmod(&self, fd: i32, mode: u64) -> Result<(), i32> {
        hostcalls::fchmod(fd, mode as u32)
    }

    fn handle_chown(&self, path_addr: u64, owner: u64, group: u64) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        hostcalls::chown(
            &path,
            u32::try_from(owner).map_err(|_| ERRNO_EINVAL)?,
            u32::try_from(group).map_err(|_| ERRNO_EINVAL)?,
        )
    }

    fn handle_lchown(&self, path_addr: u64, owner: u64, group: u64) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        hostcalls::lchown(
            &path,
            u32::try_from(owner).map_err(|_| ERRNO_EINVAL)?,
            u32::try_from(group).map_err(|_| ERRNO_EINVAL)?,
        )
    }

    fn handle_fchown(&self, fd: i32, owner: u64, group: u64) -> Result<(), i32> {
        hostcalls::fchown(
            fd,
            u32::try_from(owner).map_err(|_| ERRNO_EINVAL)?,
            u32::try_from(group).map_err(|_| ERRNO_EINVAL)?,
        )
    }

    fn handle_fchownat(
        &self,
        dirfd: i32,
        path_addr: u64,
        owner: u64,
        group: u64,
        flags: i32,
    ) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        hostcalls::fchownat(
            dirfd,
            &path,
            u32::try_from(owner).map_err(|_| ERRNO_EINVAL)?,
            u32::try_from(group).map_err(|_| ERRNO_EINVAL)?,
            flags,
        )
    }

    fn handle_fchmodat(&self, dirfd: i32, path_addr: u64, mode: u64) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        hostcalls::fchmodat(dirfd, &path, mode as u32)
    }

    fn handle_fchmodat2(
        &self,
        dirfd: i32,
        path_addr: u64,
        mode: u64,
        flags: i32,
    ) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        hostcalls::fchmodat2(dirfd, &path, mode as u32, flags)
    }
}

impl LinuxSyscallDispatcher {
    fn is_symlink_path(&self, dirfd: i32, path: &CString) -> bool {
        matches!(
            hostcalls::fstatat(dirfd, path, crate::abi::AT_SYMLINK_NOFOLLOW),
            Ok(stat) if (stat.st_mode & HOST_S_IFMT) == HOST_S_IFLNK
        )
    }

    fn touch_symlink_atime(&self, dirfd: i32, path: &CString) {
        let times = [
            HostTimespec {
                tv_sec: 0,
                tv_nsec: crate::abi::UTIME_NOW,
            },
            HostTimespec {
                tv_sec: 0,
                tv_nsec: crate::abi::UTIME_OMIT,
            },
        ];
        let _ = hostcalls::utimensat(
            dirfd,
            path.as_ptr().cast(),
            times.as_ptr(),
            crate::abi::AT_SYMLINK_NOFOLLOW,
        );
    }
}
