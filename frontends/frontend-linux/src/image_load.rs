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

pub(crate) fn guest_mode_for_program_path_bytes(
    program_path: &[u8],
) -> Result<GuestMode, LinuxProcessLoadError> {
    let c_path = CString::new(program_path)
        .map_err(|_| LinuxProcessLoadError::InvalidPath("path contains interior NUL"))?;
    let display_path = String::from_utf8_lossy(program_path).into_owned();

    let fd = open_image_read_fd(&c_path).map_err(|errno| LinuxProcessLoadError::HostIo {
        path: display_path.clone(),
        source: host_error("open linux image", errno),
    })?;
    let mut header = [0_u8; 64];
    let result = read_exact_prefix(fd, &mut header, &display_path)
        .and_then(|()| guest_mode_from_elf_header(&header).map_err(Into::into));
    hostcalls::close_quietly(fd);
    result
}

pub(crate) fn read_image_bytes(path: &[u8]) -> Result<Vec<u8>, LinuxProcessLoadError> {
    let c_path = CString::new(path)
        .map_err(|_| LinuxProcessLoadError::InvalidPath("path contains interior NUL"))?;
    let display_path = String::from_utf8_lossy(path).into_owned();

    let fd = open_image_read_fd(&c_path).map_err(|errno| LinuxProcessLoadError::HostIo {
        path: display_path.clone(),
        source: host_error("open linux image", errno),
    })?;

    let result = read_open_file(fd).map_err(|source| LinuxProcessLoadError::HostIo {
        path: display_path,
        source,
    });

    hostcalls::close_quietly(fd);
    result
}

pub(crate) fn open_image_read_fd(path: &CString) -> Result<i32, i32> {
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

fn host_error(context: &'static str, errno: i32) -> HostError {
    HostError { errno, context }
}

fn read_exact_prefix(
    fd: i32,
    mut dst: &mut [u8],
    display_path: &str,
) -> Result<(), LinuxProcessLoadError> {
    while !dst.is_empty() {
        match hostcalls::read(fd, dst) {
            Ok(0) => {
                return Err(LinuxProcessLoadError::HostIo {
                    path: String::from(display_path),
                    source: host_error("short read linux image", abi::EINVAL),
                });
            }
            Ok(count) => {
                let (_, rest) = dst.split_at_mut(count);
                dst = rest;
            }
            Err(errno) if errno == abi::EINTR => {}
            Err(errno) => {
                return Err(LinuxProcessLoadError::HostIo {
                    path: String::from(display_path),
                    source: host_error("read linux image", errno),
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
