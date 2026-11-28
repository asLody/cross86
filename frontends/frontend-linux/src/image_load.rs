use alloc::ffi::CString;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::error::Error;
use core::fmt;

use runtime::frontend::GuestMode;

use crate::elf::{ElfParseError, ParsedElf};
use crate::memory::{HostError, MemoryOpError};
use crate::{abi, hostcalls};

const HOST_S_IFMT: u32 = 0o170000;
const HOST_S_IFREG: u32 = 0o100000;

#[derive(Debug)]
pub enum LinuxProcessLoadError {
    Elf(ElfParseError),
    CommittedFault(i32),
    HostIo {
        path: String,
        source: HostError,
    },
    InvalidPath(&'static str),
    GuestModeMismatch {
        process_mode: GuestMode,
        image_mode: GuestMode,
    },
    Mapping(MemoryOpError),
}

impl fmt::Display for LinuxProcessLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Elf(err) => write!(f, "{err}"),
            Self::CommittedFault(signal) => {
                write!(
                    f,
                    "linux image load faults after exec commit with signal {signal}"
                )
            }
            Self::HostIo { path, source } => {
                write!(f, "failed to read linux image {path}: {source}")
            }
            Self::InvalidPath(reason) => write!(f, "invalid linux image path: {reason}"),
            Self::GuestModeMismatch {
                process_mode,
                image_mode,
            } => write!(
                f,
                "ELF guest mode {image_mode:?} does not match process mode {process_mode:?}"
            ),
            Self::Mapping(err) => write!(f, "{err}"),
        }
    }
}

impl Error for LinuxProcessLoadError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Elf(err) => Some(err),
            Self::HostIo { source, .. } => Some(source),
            Self::Mapping(err) => Some(err),
            Self::CommittedFault(_) | Self::InvalidPath(_) | Self::GuestModeMismatch { .. } => None,
        }
    }
}

impl From<ElfParseError> for LinuxProcessLoadError {
    fn from(value: ElfParseError) -> Self {
        Self::Elf(value)
    }
}

impl From<MemoryOpError> for LinuxProcessLoadError {
    fn from(value: MemoryOpError) -> Self {
        Self::Mapping(value)
    }
}

const HOST_F_DUPFD_CLOEXEC: i32 = 1030;
const ERRNO_ESPIPE: i32 = 29;
const PROC_SELF_FD_PREFIX: &[u8] = b"/proc/self/fd/";

fn parse_proc_self_fd(path: &[u8]) -> Option<i32> {
    let suffix = path.strip_prefix(PROC_SELF_FD_PREFIX)?;
    if suffix.is_empty() {
        return None;
    }
    let mut value: i32 = 0;
    for &byte in suffix {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(i32::from(byte - b'0'))?;
    }
    Some(value)
}

fn dup_readable_existing_fd(existing_fd: i32) -> Option<i32> {
    let dup_fd = hostcalls::fcntl(existing_fd, HOST_F_DUPFD_CLOEXEC, 0).ok()?;
    let mut probe = [0_u8; 1];
    loop {
        match hostcalls::pread(dup_fd, &mut probe, 0) {
            Ok(_) => return Some(dup_fd),
            Err(abi::EINTR) => {}
            Err(_) => {
                hostcalls::close_quietly(dup_fd);
                return None;
            }
        }
    }
}

pub(crate) fn guest_mode_for_program_path_bytes(
    program_path: &[u8],
) -> Result<GuestMode, LinuxProcessLoadError> {
    let c_path = CString::new(program_path)
        .map_err(|_| LinuxProcessLoadError::InvalidPath("path contains interior NUL"))?;
    let display_path = String::from_utf8_lossy(program_path).into_owned();

    if let Some(existing_fd) = parse_proc_self_fd(program_path) {
        let mut header = [0_u8; 64];
        match read_exact_prefix_at(existing_fd, &mut header, 0, &display_path) {
            Ok(()) => return guest_mode_from_elf_header(&header).map_err(Into::into),
            Err(LinuxProcessLoadError::HostIo { source, .. })
                if matches!(source.errno, abi::EBADF | ERRNO_ESPIPE | abi::EINVAL) => {}
            Err(err) => return Err(err),
        }
    }

    let fd = open_image_read_fd(&c_path).map_err(|errno| LinuxProcessLoadError::HostIo {
        path: display_path.clone(),
        source: host_error("open linux image", errno),
    })?;
    let mut header = [0_u8; 64];
    let result = read_exact_prefix_at(fd, &mut header, 0, &display_path)
        .and_then(|()| guest_mode_from_elf_header(&header).map_err(Into::into));
    hostcalls::close_quietly(fd);
    result
}

pub(crate) fn read_image_bytes(path: &[u8]) -> Result<Vec<u8>, LinuxProcessLoadError> {
    let c_path = CString::new(path)
        .map_err(|_| LinuxProcessLoadError::InvalidPath("path contains interior NUL"))?;
    let display_path = String::from_utf8_lossy(path).into_owned();

    if let Some(existing_fd) = parse_proc_self_fd(path) {
        match read_open_file_at_zero(existing_fd) {
            Ok(bytes) => return Ok(bytes),
            Err(source) if matches!(source.errno, abi::EBADF | ERRNO_ESPIPE | abi::EINVAL) => {}
            Err(source) => {
                return Err(LinuxProcessLoadError::HostIo {
                    path: display_path,
                    source,
                });
            }
        }
    }

    let fd = open_image_read_fd(&c_path).map_err(|errno| LinuxProcessLoadError::HostIo {
        path: display_path.clone(),
        source: host_error("open linux image", errno),
    })?;

    let result = read_open_file_at_zero(fd).map_err(|source| LinuxProcessLoadError::HostIo {
        path: display_path,
        source,
    });

    hostcalls::close_quietly(fd);
    result
}

pub(crate) fn open_image_read_fd(path: &CString) -> Result<i32, i32> {
    if let Some(existing_fd) = parse_proc_self_fd(path.as_bytes())
        && let Some(dup_fd) = dup_readable_existing_fd(existing_fd)
    {
        return Ok(dup_fd);
    }
    match hostcalls::open(path, abi::O_RDONLY | abi::O_CLOEXEC, 0) {
        Ok(fd) => Ok(fd),
        Err(abi::EACCES) => open_image_read_fd_via_temporary_mode(path),
        Err(errno) => Err(errno),
    }
}

fn open_image_read_fd_via_temporary_mode(path: &CString) -> Result<i32, i32> {
    let stat = hostcalls::fstatat(abi::AT_FDCWD, path, 0)?;
    if (stat.st_mode & HOST_S_IFMT) != HOST_S_IFREG {
        return Err(abi::EACCES);
    }

    let original_mode = stat.st_mode & 0o7777;
    let relaxed_mode = original_mode | 0o400;
    if relaxed_mode == original_mode {
        return Err(abi::EACCES);
    }

    hostcalls::fchmodat(abi::AT_FDCWD, path, relaxed_mode)?;
    let opened = hostcalls::open(path, abi::O_RDONLY | abi::O_CLOEXEC, 0);
    let restore = hostcalls::fchmodat(abi::AT_FDCWD, path, original_mode);
    match (opened, restore) {
        (Ok(fd), Ok(())) => Ok(fd),
        (Ok(fd), Err(errno)) => {
            hostcalls::close_quietly(fd);
            Err(errno)
        }
        (Err(errno), Ok(())) => Err(errno),
        (Err(errno), Err(_)) => Err(errno),
    }
}

pub(crate) fn read_open_file(fd: i32) -> Result<Vec<u8>, HostError> {
    let stat = hostcalls::fstat(fd).map_err(|errno| host_error("fstat linux image", errno))?;
    if stat.st_size < 0 {
        return Err(host_error("linux image size is negative", abi::EINVAL));
    }

    let file_len = usize::try_from(stat.st_size)
        .map_err(|_| host_error("linux image size does not fit in usize", abi::EOVERFLOW))?;
    let mut bytes = vec![0_u8; file_len];
    let mut read_total = 0_usize;
    while read_total < bytes.len() {
        match hostcalls::read(fd, &mut bytes[read_total..]) {
            Ok(0) => break,
            Ok(count) => read_total += count,
            Err(errno) if errno == abi::EINTR => {}
            Err(errno) => return Err(host_error("read linux image", errno)),
        }
    }
    bytes.truncate(read_total);
    Ok(bytes)
}

pub(crate) fn read_open_file_at_zero(fd: i32) -> Result<Vec<u8>, HostError> {
    let stat = hostcalls::fstat(fd).map_err(|errno| host_error("fstat linux image", errno))?;
    if stat.st_size < 0 {
        return Err(host_error("linux image size is negative", abi::EINVAL));
    }

    let file_len = usize::try_from(stat.st_size)
        .map_err(|_| host_error("linux image size does not fit in usize", abi::EOVERFLOW))?;
    let mut bytes = vec![0_u8; file_len];
    let mut read_total = 0_usize;
    while read_total < bytes.len() {
        match hostcalls::pread(fd, &mut bytes[read_total..], read_total as i64) {
            Ok(0) => break,
            Ok(count) => read_total += count,
            Err(errno) if errno == abi::EINTR => {}
            Err(errno) => return Err(host_error("pread linux image", errno)),
        }
    }
    bytes.truncate(read_total);
    Ok(bytes)
}

fn host_error(context: &'static str, errno: i32) -> HostError {
    HostError { errno, context }
}

fn read_exact_prefix_at(
    fd: i32,
    mut dst: &mut [u8],
    mut offset: i64,
    display_path: &str,
) -> Result<(), LinuxProcessLoadError> {
    while !dst.is_empty() {
        match hostcalls::pread(fd, dst, offset) {
            Ok(0) => {
                return Err(LinuxProcessLoadError::HostIo {
                    path: String::from(display_path),
                    source: host_error("short read linux image", abi::EINVAL),
                });
            }
            Ok(count) => {
                let (_, rest) = dst.split_at_mut(count);
                dst = rest;
                offset = offset.checked_add(count as i64).ok_or_else(|| {
                    LinuxProcessLoadError::HostIo {
                        path: String::from(display_path),
                        source: host_error("pread offset overflow", abi::EOVERFLOW),
                    }
                })?;
            }
            Err(errno) if errno == abi::EINTR => {}
            Err(errno) => {
                return Err(LinuxProcessLoadError::HostIo {
                    path: String::from(display_path),
                    source: host_error("pread linux image", errno),
                });
            }
        }
    }
    Ok(())
}

fn guest_mode_from_elf_header(header: &[u8]) -> Result<GuestMode, ElfParseError> {
    if header.len() < 20 || &header[..4] != b"\x7fELF" {
        return Err(ParsedElf::parse(header)
            .map(|_| unreachable!())
            .unwrap_err());
    }
    let le = match header[5] {
        1 => true,
        2 => false,
        _ => {
            return Err(ParsedElf::parse(header)
                .map(|_| unreachable!())
                .unwrap_err());
        }
    };
    let machine = {
        let raw = [header[18], header[19]];
        if le {
            u16::from_le_bytes(raw)
        } else {
            u16::from_be_bytes(raw)
        }
    };
    match (header[4], machine) {
        (1, object::elf::EM_386) => Ok(GuestMode::X86),
        (2, object::elf::EM_X86_64) => Ok(GuestMode::X86_64),
        _ => Err(ParsedElf::parse(header)
            .map(|_| unreachable!())
            .unwrap_err()),
    }
}
