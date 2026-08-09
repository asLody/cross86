use alloc::ffi::CString;
use alloc::vec;
use alloc::vec::Vec;

use crate::{abi, hostcalls};

pub(crate) const SCRIPT_RECURSION_LIMIT: usize = 5;

const HOST_S_IFMT: u32 = 0o170000;
const HOST_S_IFDIR: u32 = 0o040000;
const HOST_S_IFREG: u32 = 0o100000;
const ERRNO_ENOEXEC: i32 = 8;
const X_OK: i32 = 1;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ScriptHeader {
    pub(crate) interpreter_path: Vec<u8>,
    pub(crate) interpreter_arg: Option<Vec<u8>>,
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) struct ExecPrefix {
    pub(crate) bytes: Vec<u8>,
    pub(crate) borrowed_read: bool,
}

pub(crate) fn read_exec_prefix(path: &[u8]) -> Result<ExecPrefix, i32> {
    let c_path = CString::new(path).map_err(|_| abi::EINVAL)?;
    hostcalls::faccessat(abi::AT_FDCWD, &c_path, X_OK)?;
    let (fd, borrowed_read) = open_exec_read_fd(&c_path)?;
    let result = read_open_exec_prefix(fd);
    hostcalls::close_quietly(fd);
    result.map(|bytes| ExecPrefix {
        bytes,
        borrowed_read,
    })
}

pub(crate) fn read_exec_image(path: &[u8]) -> Result<Vec<u8>, i32> {
    let c_path = CString::new(path).map_err(|_| abi::EINVAL)?;
    hostcalls::faccessat(abi::AT_FDCWD, &c_path, X_OK)?;
    let (fd, _) = open_exec_read_fd(&c_path)?;
    let result = crate::read_open_file(fd).map_err(|err| err.errno);
    hostcalls::close_quietly(fd);
    result
}

pub(crate) fn parse_header(bytes: &[u8]) -> Result<Option<ScriptHeader>, i32> {
    if !bytes.starts_with(b"#!") {
        return Ok(None);
    }

    let line_end = bytes[2..]
        .iter()
        .position(|byte| matches!(*byte, b'\n' | 0))
        .map_or(bytes.len(), |offset| offset + 2);
    let line = trim_whitespace(&bytes[2..line_end]);
    if line.is_empty() {
        return Err(ERRNO_ENOEXEC);
    }

    let interpreter_end = line
        .iter()
        .position(|byte| is_whitespace(*byte))
        .unwrap_or(line.len());
    let interpreter_path = line[..interpreter_end].to_vec();
    if interpreter_path.is_empty() {
        return Err(ERRNO_ENOEXEC);
    }

    let trailing = trim_whitespace(&line[interpreter_end..]);
    let interpreter_arg = (!trailing.is_empty()).then(|| trailing.to_vec());
    Ok(Some(ScriptHeader {
        interpreter_path,
        interpreter_arg,
    }))
}

pub(crate) fn build_argv(
    script: ScriptHeader,
    exec_path: Vec<u8>,
    guest_argv: Vec<Vec<u8>>,
) -> Vec<Vec<u8>> {
    let extra = usize::from(script.interpreter_arg.is_some());
    let mut argv = Vec::with_capacity(guest_argv.len().saturating_add(extra + 2));
    argv.push(script.interpreter_path);
    if let Some(arg) = script.interpreter_arg {
        argv.push(arg);
    }
    argv.push(exec_path);
    argv.extend(guest_argv.into_iter().skip(1));
    argv
}

fn open_exec_read_fd(path: &CString) -> Result<(i32, bool), i32> {
    match hostcalls::open(path, abi::O_RDONLY | abi::O_CLOEXEC, 0) {
        Ok(fd) => Ok((fd, false)),
        Err(abi::EACCES) => open_exec_read_fd_via_temporary_mode(path),
        Err(errno) => Err(errno),
    }
}

fn open_exec_read_fd_via_temporary_mode(path: &CString) -> Result<(i32, bool), i32> {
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
        (Ok(fd), Ok(())) => Ok((fd, true)),
        (Ok(fd), Err(errno)) => {
            hostcalls::close_quietly(fd);
            Err(errno)
        }
        (Err(errno), Ok(())) => Err(errno),
        (Err(errno), Err(_)) => Err(errno),
    }
}

fn read_open_exec_prefix(fd: i32) -> Result<Vec<u8>, i32> {
    let stat = hostcalls::fstat(fd)?;
    if (stat.st_mode & HOST_S_IFMT) == HOST_S_IFDIR {
        return Err(abi::EACCES);
    }

    let mut prefix = vec![0_u8; 256];
    let mut read_total = 0_usize;
    while read_total < prefix.len() {
        match hostcalls::read(fd, &mut prefix[read_total..]) {
            Ok(0) => break,
            Ok(count) => read_total += count,
            Err(abi::EINTR) => {}
            Err(errno) => return Err(errno),
        }
    }
    prefix.truncate(read_total);
    Ok(prefix)
}

fn trim_whitespace(bytes: &[u8]) -> &[u8] {
    let start = bytes
        .iter()
        .position(|byte| !is_whitespace(*byte))
        .unwrap_or(bytes.len());
    let end = bytes
        .iter()
        .rposition(|byte| !is_whitespace(*byte))
        .map_or(start, |index| index + 1);
    &bytes[start..end]
}

fn is_whitespace(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\r')
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;

    #[test]
    fn parses_script_header_with_optional_argument() {
        let script = parse_header(b"#! /usr/bin/env -S sh -e\n")
            .unwrap()
            .unwrap();

        assert_eq!(script.interpreter_path, b"/usr/bin/env".to_vec());
        assert_eq!(script.interpreter_arg, Some(b"-S sh -e".to_vec()));
    }

    #[test]
    fn builds_kernel_style_script_argv() {
        let argv = build_argv(
            ScriptHeader {
                interpreter_path: b"/bin/sh".to_vec(),
                interpreter_arg: Some(b"-e".to_vec()),
            },
            b"/tmp/run-me".to_vec(),
            vec![b"/tmp/run-me".to_vec(), b"--flag".to_vec()],
        );

        assert_eq!(
            argv,
            vec![
                b"/bin/sh".to_vec(),
                b"-e".to_vec(),
                b"/tmp/run-me".to_vec(),
                b"--flag".to_vec(),
            ]
        );
    }
}
