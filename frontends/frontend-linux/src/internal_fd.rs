use alloc::vec::Vec;
use core::mem::size_of;
use core::sync::atomic::{AtomicUsize, Ordering};

use runtime::sync::SpinMutex;

use crate::{abi, host_path, hostcalls};

const INTERNAL_FD_BASE: usize = 1024;
const HOST_F_DUPFD: i32 = 0;
const HOST_F_DUPFD_CLOEXEC: i32 = 1030;
const CLOSE_RANGE_UNSHARE: u32 = 1 << 1;
const CLOSE_RANGE_CLOEXEC: u32 = 1 << 2;
const HOST_DIRENT64_RECLEN_OFFSET: usize = 16;
const HOST_DIRENT64_NAME_OFFSET: usize = 19;

static INTERNAL_FDS: SpinMutex<Vec<i32>> = SpinMutex::new(Vec::new());
static INTERNAL_FD_COUNT: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn adopt(fd: i32, cloexec: bool) -> Result<i32, i32> {
    if fd < 0 {
        return Err(abi::EBADF);
    }
    let final_fd = if (fd as usize) >= INTERNAL_FD_BASE {
        if cloexec {
            let _ = hostcalls::fcntl(fd, 2, 1);
        }
        fd
    } else {
        let cmd = if cloexec {
            HOST_F_DUPFD_CLOEXEC
        } else {
            HOST_F_DUPFD
        };
        match duplicate_internal(fd, cmd) {
            Ok(duplicated) => {
                hostcalls::close_quietly(fd);
                duplicated
            }
            Err(_) => {
                if cloexec {
                    let _ = hostcalls::fcntl(fd, 2, 1);
                }
                fd
            }
        }
    };
    register(final_fd);
    Ok(final_fd)
}

fn duplicate_internal(fd: i32, cmd: i32) -> Result<i32, i32> {
    // The soft descriptor limit can be 1024 or lower. Try progressively
    // smaller ranges before keeping a low slot needed by guest dup2.
    let floor = (fd as usize + 1).max(3);
    let mut minimum = INTERNAL_FD_BASE;
    loop {
        match hostcalls::fcntl(fd, cmd, minimum) {
            Err(abi::EINVAL | abi::EMFILE) if minimum > floor => {
                minimum = (minimum / 2).max(floor);
            }
            result => return result,
        }
    }
}

pub(crate) fn register(fd: i32) {
    if fd < 0 {
        return;
    }
    let mut table = INTERNAL_FDS.lock();
    if let Err(index) = table.binary_search(&fd) {
        table.insert(index, fd);
        INTERNAL_FD_COUNT.store(table.len(), Ordering::Release);
    }
}

pub(crate) fn unregister(fd: i32) {
    if fd < 0 || INTERNAL_FD_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut table = INTERNAL_FDS.lock();
    if let Ok(index) = table.binary_search(&fd) {
        table.remove(index);
        INTERNAL_FD_COUNT.store(table.len(), Ordering::Release);
    }
}

pub(crate) fn close_internal(fd: i32) {
    unregister(fd);
    hostcalls::close_quietly(fd);
}

pub(crate) fn is_internal(fd: i32) -> bool {
    if fd < 0 || INTERNAL_FD_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    INTERNAL_FDS.lock().binary_search(&fd).is_ok()
}

pub(crate) fn has_internal_fds() -> bool {
    INTERNAL_FD_COUNT.load(Ordering::Acquire) != 0
}

pub(crate) fn close_guest_fd(fd: i32) -> Result<(), i32> {
    if is_internal(fd) {
        return Err(abi::EBADF);
    }
    hostcalls::close(fd)
}

pub(crate) fn dup2_guest(oldfd: i32, newfd: i32) -> Result<i32, i32> {
    if is_internal(oldfd) || is_internal(newfd) {
        return Err(abi::EBADF);
    }
    hostcalls::dup2(oldfd, newfd)
}

pub(crate) fn dup3_guest(oldfd: i32, newfd: i32, flags: i32) -> Result<i32, i32> {
    if is_internal(oldfd) || is_internal(newfd) {
        return Err(abi::EBADF);
    }
    hostcalls::dup3(oldfd, newfd, flags)
}

pub(crate) fn close_guest_range(first: u32, last: u32, flags: u32) -> Result<(), i32> {
    if first > last {
        return Err(abi::EINVAL);
    }
    if (flags & !(CLOSE_RANGE_UNSHARE | CLOSE_RANGE_CLOEXEC)) != 0 {
        return Err(abi::EINVAL);
    }
    if !has_internal_fds() {
        return hostcalls::close_range(first, last, flags);
    }

    let blocked: Vec<u32> = {
        let table = INTERNAL_FDS.lock();
        table
            .iter()
            .filter_map(|&fd| u32::try_from(fd).ok())
            .filter(|&fd| fd >= first && fd <= last)
            .collect()
    };
    if blocked.is_empty() {
        return hostcalls::close_range(first, last, flags);
    }

    let mut cur = first;
    let mut range_flags = flags;
    for ifd in blocked {
        if cur < ifd {
            hostcalls::close_range(cur, ifd - 1, range_flags)?;
            range_flags &= !CLOSE_RANGE_UNSHARE;
        }
        if ifd == u32::MAX {
            return Ok(());
        }
        cur = ifd + 1;
    }
    if cur <= last {
        hostcalls::close_range(cur, last, range_flags)?;
    }
    Ok(())
}

pub(crate) fn is_proc_self_fd_dir(fd: i32) -> bool {
    if !has_internal_fds() {
        return false;
    }
    let Ok(path) = host_path::resolve_open_fd_path(fd) else {
        return false;
    };
    let Some(rest) = path.strip_prefix(b"/proc/") else {
        return false;
    };
    let Some(after_pid) = rest.strip_suffix(b"/fd") else {
        return false;
    };
    let my_pid = hostcalls::getpid();
    if let Some(parsed_pid) = parse_decimal_u64(after_pid) {
        return parsed_pid == my_pid;
    }
    if let Some(split) = after_pid.iter().position(|&b| b == b'/') {
        let (pid_part, tail) = after_pid.split_at(split);
        if parse_decimal_u64(pid_part) == Some(my_pid) {
            if let Some(tid_part) = tail.strip_prefix(b"/task/") {
                return parse_decimal_u64(tid_part).is_some();
            }
        }
    }
    false
}

pub(crate) fn filter_proc_fd_dirents64(buffer: &mut [u8], count: usize) -> usize {
    if count == 0 || !has_internal_fds() {
        return count;
    }
    let mut src = 0_usize;
    let mut dst = 0_usize;
    while src < count {
        let remaining = &buffer[src..count];
        if remaining.len() < HOST_DIRENT64_NAME_OFFSET {
            break;
        }
        let Ok(reclen_bytes): Result<[u8; size_of::<u16>()], _> = remaining
            [HOST_DIRENT64_RECLEN_OFFSET..HOST_DIRENT64_RECLEN_OFFSET + size_of::<u16>()]
            .try_into()
        else {
            break;
        };
        let reclen = u16::from_le_bytes(reclen_bytes) as usize;
        if reclen < HOST_DIRENT64_NAME_OFFSET || reclen > remaining.len() {
            break;
        }
        let name_area = &remaining[HOST_DIRENT64_NAME_OFFSET..reclen];
        let name_end = name_area
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(name_area.len());
        let name = &name_area[..name_end];
        let hide = parse_decimal_u64(name)
            .and_then(|v| i32::try_from(v).ok())
            .is_some_and(is_internal);
        if !hide {
            if dst != src {
                buffer.copy_within(src..src + reclen, dst);
            }
            dst += reclen;
        }
        src += reclen;
    }
    dst
}

fn parse_decimal_u64(bytes: &[u8]) -> Option<u64> {
    if bytes.is_empty() {
        return None;
    }
    let mut value = 0_u64;
    for &byte in bytes {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(u64::from(byte - b'0'))?;
    }
    Some(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_lookup_and_unregister_track_internal_fds() {
        let sentinel = 2048;
        unregister(sentinel);
        assert!(!is_internal(sentinel));
        register(sentinel);
        assert!(is_internal(sentinel));
        assert!(!is_internal(sentinel + 1));
        unregister(sentinel);
        assert!(!is_internal(sentinel));
    }

    #[test]
    fn close_guest_fd_rejects_internal_fd_with_ebadf() {
        let sentinel = 2049;
        register(sentinel);
        assert_eq!(close_guest_fd(sentinel), Err(abi::EBADF));
        assert_eq!(dup2_guest(0, sentinel), Err(abi::EBADF));
        assert_eq!(dup2_guest(sentinel, 10), Err(abi::EBADF));
        assert_eq!(dup3_guest(0, sentinel, 0), Err(abi::EBADF));
        unregister(sentinel);
    }

    #[test]
    fn filter_proc_fd_dirents64_hides_internal_entries() {
        let sentinel = 2050;
        register(sentinel);
        let mut buf = [0_u8; 96];
        let r1 = 24_u16;
        buf[16..18].copy_from_slice(&r1.to_le_bytes());
        buf[19..21].copy_from_slice(b"3\0");

        let r2 = 32_u16;
        buf[24 + 16..24 + 18].copy_from_slice(&r2.to_le_bytes());
        buf[24 + 19..24 + 24].copy_from_slice(b"2050\0");

        let r3 = 24_u16;
        buf[56 + 16..56 + 18].copy_from_slice(&r3.to_le_bytes());
        buf[56 + 19..56 + 21].copy_from_slice(b"4\0");

        let filtered = filter_proc_fd_dirents64(&mut buf, 80);
        unregister(sentinel);
        assert_eq!(filtered, 48);
        assert_eq!(&buf[19..21], b"3\0");
        assert_eq!(&buf[24 + 19..24 + 21], b"4\0");
    }
}
