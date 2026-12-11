use alloc::ffi::CString;
use alloc::vec;
use alloc::vec::Vec;

use crate::abi;
use crate::hostcalls;
use crate::memory::HostError;

const HOST_O_PATH: i32 = 0o10000000;
const PATH_ENV_KEY: &[u8] = b"PATH";
const PROC_SELF_FD_PREFIX: &[u8] = b"/proc/self/fd/";
const INITIAL_RESOLVED_PATH_CAPACITY: usize = 256;
const MAX_RESOLVED_PATH_CAPACITY: usize = 16 * 1024;

pub fn resolve_program_path(program: &[u8], envp: &[Vec<u8>]) -> Result<Vec<u8>, HostError> {
    if program.contains(&b'/') {
        return resolve_direct_path(program);
    }

    let mut deferred_error = None;
    if let Some(path_value) = find_env_value(envp, PATH_ENV_KEY) {
        for directory in path_value.split(|byte| *byte == b':') {
            let candidate = join_search_directory(directory, program);
            match resolve_direct_path(&candidate) {
                Ok(resolved) => return Ok(resolved),
                Err(err) if matches!(err.errno, abi::ENOENT | abi::ENOTDIR | abi::EACCES) => {
                    deferred_error = Some(err);
                }
                Err(err) => return Err(err),
            }
        }
    }

    match resolve_direct_path(program) {
        Ok(resolved) => Ok(resolved),
        Err(err) if deferred_error.is_some() && err.errno == abi::ENOENT => {
            err_from_deferred(deferred_error)
        }
        Err(err) => Err(err),
    }
}

pub fn resolve_direct_path(path: &[u8]) -> Result<Vec<u8>, HostError> {
    resolve_existing_path_impl(path, host_open_path_flags())
}

fn err_from_deferred(deferred_error: Option<HostError>) -> Result<Vec<u8>, HostError> {
    match deferred_error {
        Some(err) => Err(err),
        None => Err(host_error("open linux program path", abi::ENOENT)),
    }
}

fn resolve_existing_path_impl(path: &[u8], flags: i32) -> Result<Vec<u8>, HostError> {
    let c_path = CString::new(path)
        .map_err(|_| host_error("linux program path contains interior NUL", abi::EINVAL))?;
    let fd = hostcalls::open(&c_path, flags, 0)
        .map_err(|errno| host_error("open linux program path", errno))?;
    let resolved = resolve_open_fd_path(fd);
    hostcalls::close_quietly(fd);
    resolved
}

const fn host_open_path_flags() -> i32 {
    HOST_O_PATH | abi::O_CLOEXEC
}

pub(crate) fn resolve_open_fd_path(fd: i32) -> Result<Vec<u8>, HostError> {
    let proc_path = proc_self_fd_path(fd)?;
    let c_proc_path = CString::new(proc_path)
        .map_err(|_| host_error("linux proc fd path contains interior NUL", abi::EINVAL))?;
    let mut capacity = INITIAL_RESOLVED_PATH_CAPACITY;

    loop {
        let mut resolved = vec![0_u8; capacity];
        let read = hostcalls::readlinkat(abi::AT_FDCWD, &c_proc_path, &mut resolved)
            .map_err(|errno| host_error("readlink linux program path", errno))?;
        if read < resolved.len() {
            resolved.truncate(read);
            return Ok(resolved);
        }

        if capacity >= MAX_RESOLVED_PATH_CAPACITY {
            return Err(host_error(
                "linux program path exceeds resolver buffer",
                abi::EOVERFLOW,
            ));
        }
        capacity = (capacity.saturating_mul(2)).min(MAX_RESOLVED_PATH_CAPACITY);
    }
}

fn proc_self_fd_path(fd: i32) -> Result<Vec<u8>, HostError> {
    let fd =
        u32::try_from(fd).map_err(|_| host_error("linux program fd is negative", abi::EINVAL))?;
    let mut path = Vec::with_capacity(PROC_SELF_FD_PREFIX.len() + decimal_len(fd));
    path.extend_from_slice(PROC_SELF_FD_PREFIX);
    append_decimal(&mut path, fd);
    Ok(path)
}

fn find_env_value<'a>(envp: &'a [Vec<u8>], key: &[u8]) -> Option<&'a [u8]> {
    envp.iter().find_map(|entry| {
        let split = entry.iter().position(|byte| *byte == b'=')?;
        let (entry_key, entry_value) = entry.split_at(split);
        let entry_value = &entry_value[1..];
        (entry_key == key).then_some(entry_value)
    })
}

fn join_search_directory(directory: &[u8], program: &[u8]) -> Vec<u8> {
    let directory = if directory.is_empty() {
        b".".as_slice()
    } else {
        directory
    };
    let needs_separator = directory.last().copied() != Some(b'/');
    let mut path =
        Vec::with_capacity(directory.len() + program.len() + usize::from(needs_separator));
    path.extend_from_slice(directory);
    if needs_separator {
        path.push(b'/');
    }
    path.extend_from_slice(program);
    path
}

fn decimal_len(mut value: u32) -> usize {
    let mut len = 1;
    while value >= 10 {
        value /= 10;
        len += 1;
    }
    len
}

fn append_decimal(buf: &mut Vec<u8>, value: u32) {
    let start = buf.len();
    let digits = decimal_len(value);
    buf.resize(start + digits, b'0');
    let mut value = value;
    for offset in 0..digits {
        let index = start + digits - offset - 1;
        buf[index] = b'0' + (value % 10) as u8;
        value /= 10;
    }
}

const fn host_error(context: &'static str, errno: i32) -> HostError {
    HostError { errno, context }
}
