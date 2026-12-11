use alloc::vec::Vec;

use super::*;

pub(super) trait PathSyscalls {
    fn handle_getdents64(&self, fd: i32, guest_addr: u64, guest_len: u64) -> Result<usize, i32>;
    fn handle_getdents(&self, fd: i32, guest_addr: u64, guest_len: u64) -> Result<usize, i32>;
    fn handle_getdents32(&self, fd: i32, guest_addr: u64, guest_len: u64) -> Result<usize, i32>;
    fn handle_readlinkat(
        &self,
        dirfd: i32,
        path_addr: u64,
        guest_buf_addr: u64,
        guest_buf_len: u64,
    ) -> Result<usize, i32>;
    fn handle_chdir(&self, path_addr: u64) -> Result<(), i32>;
    fn handle_chroot(&self, path_addr: u64) -> Result<(), i32>;
    fn handle_fchdir(&self, fd: i32) -> Result<(), i32>;
    fn handle_rename(&self, old_addr: u64, new_addr: u64) -> Result<(), i32>;
    fn handle_renameat(
        &self,
        olddirfd: i32,
        old_addr: u64,
        newdirfd: i32,
        new_addr: u64,
    ) -> Result<(), i32>;
    fn handle_renameat2(
        &self,
        olddirfd: i32,
        old_addr: u64,
        newdirfd: i32,
        new_addr: u64,
        flags: u64,
    ) -> Result<(), i32>;
    fn handle_mkdir(&self, path_addr: u64, mode: u64) -> Result<(), i32>;
    fn handle_mkdirat(&self, dirfd: i32, path_addr: u64, mode: u64) -> Result<(), i32>;
    fn handle_rmdir(&self, path_addr: u64) -> Result<(), i32>;
    fn handle_creat(&self, path_addr: u64, mode: u64) -> Result<i32, i32>;
    fn handle_mknod(&self, path_addr: u64, mode: u64, dev: u64) -> Result<(), i32>;
    fn handle_mknodat(&self, dirfd: i32, path_addr: u64, mode: u64, dev: u64) -> Result<(), i32>;
    fn handle_link(&self, old_addr: u64, new_addr: u64) -> Result<(), i32>;
    fn handle_linkat(
        &self,
        olddirfd: i32,
        old_addr: u64,
        newdirfd: i32,
        new_addr: u64,
        flags: i32,
    ) -> Result<(), i32>;
    fn handle_unlink(&self, path_addr: u64) -> Result<(), i32>;
    fn handle_unlinkat(&self, dirfd: i32, path_addr: u64, flags: u64) -> Result<(), i32>;
    fn handle_symlink(&self, target_addr: u64, link_addr: u64) -> Result<(), i32>;
    fn handle_symlinkat(&self, target_addr: u64, newdirfd: i32, link_addr: u64) -> Result<(), i32>;
    fn handle_getcwd(&self, guest_addr: u64, guest_len: u64) -> Result<usize, i32>;
    fn handle_uname(&self, guest_addr: u64, personality: u32) -> Result<(), i32>;
    fn handle_restricted_uts_write(&self) -> Result<(), i32>;
}

fn read_filtered_getdents64(fd: i32, buffer: &mut [u8]) -> Result<usize, i32> {
    if crate::internal_fd::is_internal(fd) {
        return Err(ERRNO_EBADF);
    }
    let filter_internal = crate::internal_fd::is_proc_self_fd_dir(fd);
    loop {
        let count = hostcalls::getdents64(fd, buffer)?;
        if count == 0 || !filter_internal {
            return Ok(count);
        }
        let filtered = crate::internal_fd::filter_proc_fd_dirents64(buffer, count);
        if filtered > 0 {
            return Ok(filtered);
        }
    }
}

const DIRENT32_LOCK_STRIPES: usize = 64;

static DIRENT32_LOCKS: [runtime::sync::ParkingMutex<()>; DIRENT32_LOCK_STRIPES] =
    [const { runtime::sync::ParkingMutex::new(()) }; DIRENT32_LOCK_STRIPES];

fn lock_dirent32_stripe(fd: i32) -> runtime::sync::ParkingMutexGuard<'static, ()> {
    let stripe = match hostcalls::fstat(fd) {
        Ok(stat) => {
            let mixed = stat
                .st_dev
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ stat.st_ino.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            (mixed ^ (mixed >> 32)) as usize & (DIRENT32_LOCK_STRIPES - 1)
        }
        Err(_) => (fd as usize) & (DIRENT32_LOCK_STRIPES - 1),
    };
    DIRENT32_LOCKS[stripe].lock()
}

fn host_dirent64_cap_for_guest32(guest_cap: usize) -> usize {
    const MAX_HOST_DIRENT_BUF: usize = 32768;
    if guest_cap < 16 {
        return guest_cap;
    }
    let aligned_guest = guest_cap & !3;
    let needed = aligned_guest.saturating_add(8);
    let aligned_host = needed.saturating_add(7) & !7;
    aligned_host.min(MAX_HOST_DIRENT_BUF)
}

impl PathSyscalls for LinuxSyscallDispatcher {
    fn handle_getdents64(&self, fd: i32, guest_addr: u64, guest_len: u64) -> Result<usize, i32> {
        self.fill_guest_output_prefix_buffer(guest_addr, guest_len, |buffer| {
            read_filtered_getdents64(fd, buffer)
        })
    }

    fn handle_getdents(&self, fd: i32, guest_addr: u64, guest_len: u64) -> Result<usize, i32> {
        self.fill_guest_output_prefix_buffer(guest_addr, guest_len, |buffer| {
            let count = read_filtered_getdents64(fd, buffer)?;
            rewrite_linux_dirents(&mut buffer[..count])?;
            Ok(count)
        })
    }

    fn handle_getdents32(&self, fd: i32, guest_addr: u64, guest_len: u64) -> Result<usize, i32> {
        const SEEK_SET: i32 = 0;
        const SEEK_CUR: i32 = 1;

        let guest_cap = self.guest_writable_prefix_len(guest_addr, guest_len)?;
        if guest_len == 0 {
            return Err(ERRNO_EINVAL);
        }
        let host_cap = host_dirent64_cap_for_guest32(guest_cap);
        if guest_cap < 16 {
            let mut host_buf = vec![0_u8; host_cap];
            let host_count = read_filtered_getdents64(fd, &mut host_buf)?;
            if host_count == 0 {
                return Ok(0);
            }
            return Err(ERRNO_EINVAL);
        }

        let _dir_guard = lock_dirent32_stripe(fd);
        let start_off = hostcalls::lseek(fd, 0, SEEK_CUR).ok();
        let mut host_buf = vec![0_u8; host_cap];
        let host_count = read_filtered_getdents64(fd, &mut host_buf)?;
        if host_count == 0 {
            return Ok(0);
        }
        let conversion = convert_linux_dirents32(&host_buf[..host_count], guest_cap)?;
        if conversion.overflow_first {
            if let Some(off) = start_off {
                let _ = hostcalls::lseek(fd, off, SEEK_SET);
            }
            return Err(crate::abi::EOVERFLOW);
        }
        if conversion.too_small_first {
            if let Some(off) = start_off {
                let _ = hostcalls::lseek(fd, off, SEEK_SET);
            }
            return Err(ERRNO_EINVAL);
        }
        if let Err(errno) = self
            .process
            .write_memory(guest_addr, &conversion.bytes)
            .map_err(map_memory_error_for_guest)
        {
            if let Some(off) = start_off {
                let _ = hostcalls::lseek(fd, off, SEEK_SET);
            }
            return Err(errno);
        }
        if !conversion.consumed_all
            && let Some(resume_off) = conversion.resume_offset
        {
            hostcalls::lseek(fd, resume_off, SEEK_SET)?;
        }
        Ok(conversion.bytes.len())
    }

    fn handle_readlinkat(
        &self,
        dirfd: i32,
        path_addr: u64,
        guest_buf_addr: u64,
        guest_buf_len: u64,
    ) -> Result<usize, i32> {
        let buf_len = guest_len_usize(guest_buf_len)?;
        if buf_len == 0 {
            return Err(ERRNO_EINVAL);
        }

        let raw_path = read_guest_c_string(&self.process, path_addr)?;
        if let Some(result) = self.resolve_readlink_special_path(dirfd, &raw_path) {
            let program_path = result?;
            return self.write_guest_output_prefix(guest_buf_addr, guest_buf_len, &program_path);
        }

        let path = guest_path_cstring_from_bytes(&self.process, raw_path)?;
        self.fill_guest_output_buffer(guest_buf_addr, guest_buf_len, |buffer| {
            debug_assert_eq!(buffer.len(), buf_len);
            hostcalls::readlinkat(dirfd, &path, buffer)
        })
    }

    fn handle_chdir(&self, path_addr: u64) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        hostcalls::chdir(&path)
    }

    fn handle_chroot(&self, path_addr: u64) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        hostcalls::chroot(path.as_ptr().cast())
    }

    fn handle_fchdir(&self, fd: i32) -> Result<(), i32> {
        hostcalls::fchdir(fd)
    }

    fn handle_rename(&self, old_addr: u64, new_addr: u64) -> Result<(), i32> {
        self.handle_renameat(
            crate::abi::AT_FDCWD,
            old_addr,
            crate::abi::AT_FDCWD,
            new_addr,
        )
    }

    fn handle_renameat(
        &self,
        olddirfd: i32,
        old_addr: u64,
        newdirfd: i32,
        new_addr: u64,
    ) -> Result<(), i32> {
        let old_path = guest_path_cstring(&self.process, old_addr)?;
        let new_path = guest_path_cstring(&self.process, new_addr)?;
        hostcalls::renameat(olddirfd, &old_path, newdirfd, &new_path)
    }

    fn handle_renameat2(
        &self,
        olddirfd: i32,
        old_addr: u64,
        newdirfd: i32,
        new_addr: u64,
        flags: u64,
    ) -> Result<(), i32> {
        let old_path = guest_path_cstring(&self.process, old_addr)?;
        let new_path = guest_path_cstring(&self.process, new_addr)?;
        let flags = u32::try_from(flags).map_err(|_| ERRNO_EINVAL)?;
        hostcalls::renameat2(olddirfd, &old_path, newdirfd, &new_path, flags)
    }

    fn handle_mkdir(&self, path_addr: u64, mode: u64) -> Result<(), i32> {
        self.handle_mkdirat(crate::abi::AT_FDCWD, path_addr, mode)
    }

    fn handle_mkdirat(&self, dirfd: i32, path_addr: u64, mode: u64) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        hostcalls::mkdirat(dirfd, &path, mode as u32)
    }

    fn handle_rmdir(&self, path_addr: u64) -> Result<(), i32> {
        self.handle_unlinkat(
            crate::abi::AT_FDCWD,
            path_addr,
            crate::abi::AT_REMOVEDIR as u64,
        )
    }

    fn handle_creat(&self, path_addr: u64, mode: u64) -> Result<i32, i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        hostcalls::openat(
            crate::abi::AT_FDCWD,
            &path,
            remap_open_flags_from_x86_64(X64_O_WRONLY | X64_O_CREAT | X64_O_TRUNC),
            mode as u32,
        )
    }

    fn handle_mknod(&self, path_addr: u64, mode: u64, dev: u64) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        hostcalls::mknod(&path, mode as u32, dev)
    }

    fn handle_mknodat(&self, dirfd: i32, path_addr: u64, mode: u64, dev: u64) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        hostcalls::mknodat(dirfd, &path, mode as u32, dev)
    }

    fn handle_link(&self, old_addr: u64, new_addr: u64) -> Result<(), i32> {
        self.handle_linkat(
            crate::abi::AT_FDCWD,
            old_addr,
            crate::abi::AT_FDCWD,
            new_addr,
            0,
        )
    }

    fn handle_linkat(
        &self,
        olddirfd: i32,
        old_addr: u64,
        newdirfd: i32,
        new_addr: u64,
        flags: i32,
    ) -> Result<(), i32> {
        let old_path = guest_path_cstring(&self.process, old_addr)?;
        let new_path = guest_path_cstring(&self.process, new_addr)?;
        hostcalls::linkat(olddirfd, &old_path, newdirfd, &new_path, flags)
    }

    fn handle_unlink(&self, path_addr: u64) -> Result<(), i32> {
        self.handle_unlinkat(crate::abi::AT_FDCWD, path_addr, 0)
    }

    fn handle_unlinkat(&self, dirfd: i32, path_addr: u64, flags: u64) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        let flags = i32::try_from(flags).map_err(|_| ERRNO_EINVAL)?;
        hostcalls::unlinkat(dirfd, &path, flags)
    }

    fn handle_symlink(&self, target_addr: u64, link_addr: u64) -> Result<(), i32> {
        self.handle_symlinkat(target_addr, crate::abi::AT_FDCWD, link_addr)
    }

    fn handle_symlinkat(&self, target_addr: u64, newdirfd: i32, link_addr: u64) -> Result<(), i32> {
        let target = CString::new(read_guest_c_string(&self.process, target_addr)?)
            .map_err(|_| ERRNO_EINVAL)?;
        let link_path = guest_path_cstring(&self.process, link_addr)?;
        hostcalls::symlinkat(&target, newdirfd, &link_path)
    }

    fn handle_getcwd(&self, guest_addr: u64, guest_len: u64) -> Result<usize, i32> {
        self.fill_guest_output_buffer(guest_addr, guest_len, hostcalls::getcwd)
    }

    fn handle_uname(&self, guest_addr: u64, personality: u32) -> Result<(), i32> {
        let host = hostcalls::uname()?;
        let guest_uname =
            GuestUtsname::from_host(&host, uname_machine(self.process.guest_mode(), personality));
        write_guest_pod(&self.process, guest_addr, &guest_uname)
    }

    fn handle_restricted_uts_write(&self) -> Result<(), i32> {
        Err(abi::EPERM)
    }
}

fn uname_machine(guest_mode: GuestMode, personality: u32) -> &'static [u8] {
    match guest_mode {
        GuestMode::X86_64 => b"x86_64",
        GuestMode::X86 if (personality & PER_LINUX32) != 0 => b"i686",
        GuestMode::X86 => b"x86_64",
    }
}

impl LinuxSyscallDispatcher {
    fn resolve_readlink_special_path(
        &self,
        dirfd: i32,
        raw_path: &[u8],
    ) -> Option<Result<Vec<u8>, i32>> {
        if let Some(result) = procfs::readlink_special_path(&self.process, raw_path) {
            return Some(result);
        }
        if dirfd == abi::AT_FDCWD || raw_path.starts_with(b"/") {
            return None;
        }

        let dir_path = exec::proc_self_fd_path(dirfd)
            .ok()
            .and_then(|path| exec::readlink_path(&path).ok())?;
        let mut full_path = dir_path;
        if !full_path.ends_with(b"/") {
            full_path.push(b'/');
        }
        full_path.extend_from_slice(raw_path);
        procfs::readlink_special_path(&self.process, &full_path)
    }
}
