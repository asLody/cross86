use super::*;

pub(super) trait IoSyscalls {
    fn handle_read(&self, fd: i32, guest_addr: u64, guest_len: u64) -> Result<usize, i32>;
    fn handle_write(&self, fd: i32, guest_addr: u64, guest_len: u64) -> Result<usize, i32>;
    fn handle_readv(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
    ) -> Result<usize, i32>;
    fn handle_readv32(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
    ) -> Result<usize, i32>;
    fn handle_writev(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
    ) -> Result<usize, i32>;
    fn handle_writev32(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
    ) -> Result<usize, i32>;
    fn handle_sendfile(
        &self,
        out_fd: i32,
        in_fd: i32,
        offset_addr: u64,
        count: u64,
    ) -> Result<usize, i32>;
    fn handle_pread64(
        &self,
        fd: i32,
        guest_addr: u64,
        guest_len: u64,
        offset: u64,
    ) -> Result<usize, i32>;
    fn handle_pwrite64(
        &self,
        fd: i32,
        guest_addr: u64,
        guest_len: u64,
        offset: u64,
    ) -> Result<usize, i32>;
    fn handle_preadv(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
    ) -> Result<usize, i32>;
    fn handle_preadv32(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
    ) -> Result<usize, i32>;
    fn handle_preadv2(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
        flags: i32,
    ) -> Result<usize, i32>;
    fn handle_preadv2_32(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
        flags: i32,
    ) -> Result<usize, i32>;
    fn handle_pwritev(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
    ) -> Result<usize, i32>;
    fn handle_pwritev32(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
    ) -> Result<usize, i32>;
    fn handle_pwritev2(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
        flags: i32,
    ) -> Result<usize, i32>;
    fn handle_pwritev2_32(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
        flags: i32,
    ) -> Result<usize, i32>;
    fn handle_readahead(&self, fd: i32, offset: u64, count: u64) -> Result<(), i32>;
    fn handle_fadvise64(&self, fd: i32, offset: u64, len: u64, advice: i32) -> Result<(), i32>;
    fn handle_fallocate(&self, fd: i32, mode: i32, offset: u64, len: u64) -> Result<(), i32>;
    fn handle_sync_file_range(&self, fd: i32, offset: u64, len: u64, flags: u32)
    -> Result<(), i32>;
    fn handle_copy_file_range(
        &self,
        fd_in: i32,
        off_in_addr: u64,
        fd_out: i32,
        off_out_addr: u64,
        len: u64,
        flags: u64,
    ) -> Result<usize, i32>;
    fn handle_lseek(&self, fd: i32, offset: u64, whence: i32) -> Result<i64, i32>;
}

impl IoSyscalls for LinuxSyscallDispatcher {
    fn handle_read(&self, fd: i32, guest_addr: u64, guest_len: u64) -> Result<usize, i32> {
        self.fill_guest_output_buffer(guest_addr, guest_len, |buffer| hostcalls::read(fd, buffer))
    }

    fn handle_write(&self, fd: i32, guest_addr: u64, guest_len: u64) -> Result<usize, i32> {
        self.with_guest_input_buffer(guest_addr, guest_len, |buffer| hostcalls::write(fd, buffer))
    }

    fn handle_readv(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
    ) -> Result<usize, i32> {
        self.fill_guest_output_iovecs(guest_iov_addr, guest_iov_count, |iovecs| {
            hostcalls::readv(fd, iovecs)
        })
    }

    fn handle_readv32(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
    ) -> Result<usize, i32> {
        self.fill_guest_output_iovecs32(guest_iov_addr, guest_iov_count, |iovecs| {
            hostcalls::readv(fd, iovecs)
        })
    }

    fn handle_writev(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
    ) -> Result<usize, i32> {
        self.with_guest_input_iovecs(guest_iov_addr, guest_iov_count, |iovecs| {
            hostcalls::writev(fd, iovecs)
        })
    }

    fn handle_writev32(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
    ) -> Result<usize, i32> {
        self.with_guest_input_iovecs32(guest_iov_addr, guest_iov_count, |iovecs| {
            hostcalls::writev(fd, iovecs)
        })
    }

    fn handle_sendfile(
        &self,
        out_fd: i32,
        in_fd: i32,
        offset_addr: u64,
        count: u64,
    ) -> Result<usize, i32> {
        let count = guest_len_usize(count)?;
        self.with_guest_optional_inout_pod::<i64, _, _>(offset_addr, |offset| {
            hostcalls::sendfile(out_fd, in_fd, offset, count)
        })
    }

    fn handle_pread64(
        &self,
        fd: i32,
        guest_addr: u64,
        guest_len: u64,
        offset: u64,
    ) -> Result<usize, i32> {
        let offset = i64::try_from(offset).map_err(|_| ERRNO_EINVAL)?;
        self.fill_guest_output_buffer(guest_addr, guest_len, |buffer| {
            hostcalls::pread(fd, buffer, offset)
        })
    }

    fn handle_pwrite64(
        &self,
        fd: i32,
        guest_addr: u64,
        guest_len: u64,
        offset: u64,
    ) -> Result<usize, i32> {
        let offset = i64::try_from(offset).map_err(|_| ERRNO_EINVAL)?;
        self.with_guest_input_buffer(guest_addr, guest_len, |buffer| {
            hostcalls::pwrite(fd, buffer, offset)
        })
    }

    fn handle_preadv(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
    ) -> Result<usize, i32> {
        self.handle_preadv_common(
            fd,
            guest_iov_addr,
            guest_iov_count,
            offset_low,
            offset_high,
            None,
        )
    }

    fn handle_preadv32(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
    ) -> Result<usize, i32> {
        self.handle_preadv_common32(
            fd,
            guest_iov_addr,
            guest_iov_count,
            offset_low,
            offset_high,
            None,
        )
    }

    fn handle_preadv2(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
        flags: i32,
    ) -> Result<usize, i32> {
        self.handle_preadv_common(
            fd,
            guest_iov_addr,
            guest_iov_count,
            offset_low,
            offset_high,
            Some(flags),
        )
    }

    fn handle_preadv2_32(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
        flags: i32,
    ) -> Result<usize, i32> {
        self.handle_preadv_common32(
            fd,
            guest_iov_addr,
            guest_iov_count,
            offset_low,
            offset_high,
            Some(flags),
        )
    }

    fn handle_pwritev(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
    ) -> Result<usize, i32> {
        self.handle_pwritev_common(
            fd,
            guest_iov_addr,
            guest_iov_count,
            offset_low,
            offset_high,
            None,
        )
    }

    fn handle_pwritev32(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
    ) -> Result<usize, i32> {
        self.handle_pwritev_common32(
            fd,
            guest_iov_addr,
            guest_iov_count,
            offset_low,
            offset_high,
            None,
        )
    }

    fn handle_pwritev2(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
        flags: i32,
    ) -> Result<usize, i32> {
        self.handle_pwritev_common(
            fd,
            guest_iov_addr,
            guest_iov_count,
            offset_low,
            offset_high,
            Some(flags),
        )
    }

    fn handle_pwritev2_32(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
        flags: i32,
    ) -> Result<usize, i32> {
        self.handle_pwritev_common32(
            fd,
            guest_iov_addr,
            guest_iov_count,
            offset_low,
            offset_high,
            Some(flags),
        )
    }

    fn handle_readahead(&self, fd: i32, offset: u64, count: u64) -> Result<(), i32> {
        let offset = i64::try_from(offset).map_err(|_| ERRNO_EINVAL)?;
        let count = guest_len_usize(count)?;
        hostcalls::readahead(fd, offset, count)
    }

    fn handle_fadvise64(&self, fd: i32, offset: u64, len: u64, advice: i32) -> Result<(), i32> {
        hostcalls::fadvise64(
            fd,
            i64::try_from(offset).map_err(|_| ERRNO_EINVAL)?,
            i64::try_from(len).map_err(|_| ERRNO_EINVAL)?,
            advice,
        )
    }

    fn handle_fallocate(&self, fd: i32, mode: i32, offset: u64, len: u64) -> Result<(), i32> {
        hostcalls::fallocate(
            fd,
            mode,
            i64::try_from(offset).map_err(|_| ERRNO_EINVAL)?,
            i64::try_from(len).map_err(|_| ERRNO_EINVAL)?,
        )
    }

    fn handle_sync_file_range(
        &self,
        fd: i32,
        offset: u64,
        len: u64,
        flags: u32,
    ) -> Result<(), i32> {
        hostcalls::sync_file_range(
            fd,
            i64::try_from(offset).map_err(|_| ERRNO_EINVAL)?,
            i64::try_from(len).map_err(|_| ERRNO_EINVAL)?,
            flags,
        )
    }

    fn handle_copy_file_range(
        &self,
        fd_in: i32,
        off_in_addr: u64,
        fd_out: i32,
        off_out_addr: u64,
        len: u64,
        flags: u64,
    ) -> Result<usize, i32> {
        let len = guest_len_usize(len)?;
        let flags = u32::try_from(flags).map_err(|_| ERRNO_EINVAL)?;
        self.with_guest_optional_inout_pod::<i64, _, _>(off_in_addr, |off_in| {
            self.with_guest_optional_inout_pod::<i64, _, _>(off_out_addr, |off_out| {
                hostcalls::copy_file_range(fd_in, off_in, fd_out, off_out, len, flags)
            })
        })
    }

    fn handle_lseek(&self, fd: i32, offset: u64, whence: i32) -> Result<i64, i32> {
        let offset = offset as i64;
        if whence == libc::SEEK_END {
            let stat = hostcalls::fstat(fd)?;
            if stat.st_mode & HOST_S_IFMT == HOST_S_IFDIR {
                let result = hostcalls::lseek(fd, offset, whence)?;
                if result > 0 && result != i64::MAX {
                    let target = i64::MAX.checked_add(offset).ok_or(ERRNO_EINVAL)?;
                    hostcalls::lseek(fd, target, libc::SEEK_SET)?;
                    return Ok(target);
                }
                return Ok(result);
            }
        }

        hostcalls::lseek(fd, offset, whence)
    }
}

impl LinuxSyscallDispatcher {
    fn handle_preadv_common(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
        flags: Option<i32>,
    ) -> Result<usize, i32> {
        let iov_count = host_iov_count_i32(guest_iov_count)?;
        let offset = join_x64_preadv_offset(offset_low, offset_high, flags.is_some());
        if let Some(flags) = flags {
            if flags & !X64_RWF_SUPPORTED_MASK != 0 {
                return Err(ERRNO_EOPNOTSUPP);
            }
        }
        if flags.is_some() && offset == -1 {
            return self.fill_guest_output_iovecs(guest_iov_addr, guest_iov_count, |iovecs| {
                hostcalls::readv(fd, iovecs)
            });
        }
        self.fill_guest_output_iovecs(guest_iov_addr, guest_iov_count, |iovecs| match flags {
            Some(flags) => hostcalls::preadv2(fd, iovecs.as_mut_ptr(), iov_count, offset, flags),
            None => hostcalls::preadv(fd, iovecs.as_mut_ptr(), iov_count, offset),
        })
    }

    fn handle_preadv_common32(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
        flags: Option<i32>,
    ) -> Result<usize, i32> {
        let iov_count = host_iov_count_i32(guest_iov_count)?;
        let offset = join_x64_preadv_offset(offset_low, offset_high, flags.is_some());
        if let Some(flags) = flags {
            if flags & !X64_RWF_SUPPORTED_MASK != 0 {
                return Err(ERRNO_EOPNOTSUPP);
            }
        }
        if flags.is_some() && offset == -1 {
            return self.fill_guest_output_iovecs32(guest_iov_addr, guest_iov_count, |iovecs| {
                hostcalls::readv(fd, iovecs)
            });
        }
        self.fill_guest_output_iovecs32(guest_iov_addr, guest_iov_count, |iovecs| match flags {
            Some(flags) => hostcalls::preadv2(fd, iovecs.as_mut_ptr(), iov_count, offset, flags),
            None => hostcalls::preadv(fd, iovecs.as_mut_ptr(), iov_count, offset),
        })
    }

    fn handle_pwritev_common(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
        flags: Option<i32>,
    ) -> Result<usize, i32> {
        let iov_count = host_iov_count_i32(guest_iov_count)?;
        let offset = join_x64_preadv_offset(offset_low, offset_high, flags.is_some());
        if let Some(flags) = flags {
            if flags & !X64_RWF_SUPPORTED_MASK != 0 {
                return Err(ERRNO_EOPNOTSUPP);
            }
        }
        if flags.is_some() && offset == -1 {
            return self.with_guest_input_iovecs(guest_iov_addr, guest_iov_count, |iovecs| {
                hostcalls::writev(fd, iovecs)
            });
        }
        self.with_guest_input_iovecs(guest_iov_addr, guest_iov_count, |iovecs| match flags {
            Some(flags) => hostcalls::pwritev2(fd, iovecs.as_ptr(), iov_count, offset, flags),
            None => hostcalls::pwritev(fd, iovecs.as_ptr(), iov_count, offset),
        })
    }

    fn handle_pwritev_common32(
        &self,
        fd: i32,
        guest_iov_addr: u64,
        guest_iov_count: u64,
        offset_low: u64,
        offset_high: u64,
        flags: Option<i32>,
    ) -> Result<usize, i32> {
        let iov_count = host_iov_count_i32(guest_iov_count)?;
        let offset = join_x64_preadv_offset(offset_low, offset_high, flags.is_some());
        if let Some(flags) = flags {
            if flags & !X64_RWF_SUPPORTED_MASK != 0 {
                return Err(ERRNO_EOPNOTSUPP);
            }
        }
        if flags.is_some() && offset == -1 {
            return self.with_guest_input_iovecs32(guest_iov_addr, guest_iov_count, |iovecs| {
                hostcalls::writev(fd, iovecs)
            });
        }
        self.with_guest_input_iovecs32(guest_iov_addr, guest_iov_count, |iovecs| match flags {
            Some(flags) => hostcalls::pwritev2(fd, iovecs.as_ptr(), iov_count, offset, flags),
            None => hostcalls::pwritev(fd, iovecs.as_ptr(), iov_count, offset),
        })
    }
}
