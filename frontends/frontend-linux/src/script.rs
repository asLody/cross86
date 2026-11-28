use alloc::ffi::CString;
use alloc::vec;
use alloc::vec::Vec;

use crate::{abi, hostcalls};

pub(crate) const SCRIPT_RECURSION_LIMIT: usize = 5;

const HOST_S_IFMT: u32 = 0o170000;
const HOST_S_IFDIR: u32 = 0o040000;
const ERRNO_ENOEXEC: i32 = 8;
const ERRNO_ESPIPE: i32 = 29;
const X_OK: i32 = 1;
const EXEC_PREFIX_LIMIT: usize = 256;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ScriptHeader {
    pub(crate) interpreter_path: Vec<u8>,
    pub(crate) interpreter_arg: Option<Vec<u8>>,
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) struct ExecPrefix {
    pub(crate) bytes: Vec<u8>,
}

pub(crate) fn read_exec_prefix(path: &[u8]) -> Result<ExecPrefix, i32> {
    let c_path = CString::new(path).map_err(|_| abi::EINVAL)?;
    hostcalls::faccessat(abi::AT_FDCWD, &c_path, X_OK)?;
    let fd = open_exec_read_fd(&c_path)?;
    let result = read_open_exec_prefix(fd);
    hostcalls::close_quietly(fd);
    result
}

pub(crate) fn read_exec_prefix_fd(fd: i32, path: &[u8]) -> Result<ExecPrefix, i32> {
    let c_path = CString::new(path).map_err(|_| abi::EINVAL)?;
    hostcalls::faccessat(abi::AT_FDCWD, &c_path, X_OK)?;
    match read_open_exec_prefix_at_zero(fd) {
        Ok(prefix) => Ok(prefix),
        Err(abi::EBADF | ERRNO_ESPIPE | abi::EINVAL) => {
            let open_fd = open_exec_read_fd(&c_path)?;
            let result = read_open_exec_prefix(open_fd);
            hostcalls::close_quietly(open_fd);
            result
        }
        Err(errno) => Err(errno),
    }
}

pub(crate) fn read_exec_image(path: &[u8]) -> Result<Vec<u8>, i32> {
    let c_path = CString::new(path).map_err(|_| abi::EINVAL)?;
    hostcalls::faccessat(abi::AT_FDCWD, &c_path, X_OK)?;
    let fd = open_exec_read_fd(&c_path)?;
    let result = crate::read_open_file(fd).map_err(|err| err.errno);
    hostcalls::close_quietly(fd);
    result
}

pub(crate) fn read_exec_image_fd(fd: i32, path: &[u8]) -> Result<Vec<u8>, i32> {
    let c_path = CString::new(path).map_err(|_| abi::EINVAL)?;
    hostcalls::faccessat(abi::AT_FDCWD, &c_path, X_OK)?;
    let stat = hostcalls::fstat(fd)?;
    if (stat.st_mode & HOST_S_IFMT) == HOST_S_IFDIR {
        return Err(abi::EACCES);
    }
    match crate::read_open_file_at_zero(fd) {
        Ok(bytes) => Ok(bytes),
        Err(err) if matches!(err.errno, abi::EBADF | ERRNO_ESPIPE | abi::EINVAL) => {
            let open_fd = open_exec_read_fd(&c_path)?;
            let result = crate::read_open_file(open_fd).map_err(|io_err| io_err.errno);
            hostcalls::close_quietly(open_fd);
            result
        }
        Err(err) => Err(err.errno),
    }
}

pub(crate) fn parse_header(bytes: &[u8]) -> Result<Option<ScriptHeader>, i32> {
    if !bytes.starts_with(b"#!") {
        return Ok(None);
    }

    let mut buf = [0_u8; EXEC_PREFIX_LIMIT];
    let copy_len = bytes.len().min(EXEC_PREFIX_LIMIT);
    buf[..copy_len].copy_from_slice(&bytes[..copy_len]);

    let mut line_end = match buf.iter().position(|&byte| byte == b'\n') {
        Some(nl) => {
            buf[nl] = 0;
            nl
        }
        None => {
            let Some(first_non_ws) = buf[2..EXEC_PREFIX_LIMIT - 1]
                .iter()
                .position(|&byte| !is_spacetab(byte))
            else {
                return Err(ERRNO_ENOEXEC);
            };
            let start = 2 + first_non_ws;
            if !buf[start..EXEC_PREFIX_LIMIT]
                .iter()
                .any(|&byte| is_spacetab(byte) || byte == 0)
            {
                return Err(ERRNO_ENOEXEC);
            }
            buf[EXEC_PREFIX_LIMIT - 1] = 0;
            EXEC_PREFIX_LIMIT - 1
        }
    };

    if let Some(nul) = buf[2..line_end].iter().position(|&byte| byte == 0) {
        line_end = 2 + nul;
    }

    let raw_line = &buf[2..line_end];
    let lead_skip = raw_line
        .iter()
        .position(|byte| !is_whitespace(*byte))
        .unwrap_or(raw_line.len());
    let after_lead = &raw_line[lead_skip..];
    if after_lead.is_empty() {
        return Err(ERRNO_ENOEXEC);
    }

    let interpreter_end = after_lead
        .iter()
        .position(|byte| is_whitespace(*byte))
        .unwrap_or(after_lead.len());
    let interpreter_path = after_lead[..interpreter_end].to_vec();
    if interpreter_path.is_empty() {
        return Err(ERRNO_ENOEXEC);
    }

    let trailing = trim_whitespace(&after_lead[interpreter_end..]);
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

fn open_exec_read_fd(path: &CString) -> Result<i32, i32> {
    hostcalls::open(path, abi::O_RDONLY | abi::O_CLOEXEC, 0)
}

fn read_open_exec_prefix(fd: i32) -> Result<ExecPrefix, i32> {
    let stat = hostcalls::fstat(fd)?;
    if (stat.st_mode & HOST_S_IFMT) == HOST_S_IFDIR {
        return Err(abi::EACCES);
    }

    let mut prefix = vec![0_u8; EXEC_PREFIX_LIMIT];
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
    Ok(ExecPrefix { bytes: prefix })
}

fn read_open_exec_prefix_at_zero(fd: i32) -> Result<ExecPrefix, i32> {
    let stat = hostcalls::fstat(fd)?;
    if (stat.st_mode & HOST_S_IFMT) == HOST_S_IFDIR {
        return Err(abi::EACCES);
    }

    let mut prefix = vec![0_u8; EXEC_PREFIX_LIMIT];
    let mut read_total = 0_usize;
    while read_total < prefix.len() {
        match hostcalls::pread(fd, &mut prefix[read_total..], read_total as i64) {
            Ok(0) => break,
            Ok(count) => read_total += count,
            Err(abi::EINTR) => {}
            Err(errno) => return Err(errno),
        }
    }
    prefix.truncate(read_total);
    Ok(ExecPrefix { bytes: prefix })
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

fn is_spacetab(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t')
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
            .unwrap_or_else(|err| panic!("parse failed: {err}"))
            .unwrap_or_else(|| panic!("expected script header"));

        assert_eq!(script.interpreter_path, b"/usr/bin/env".to_vec());
        assert_eq!(script.interpreter_arg, Some(b"-S sh -e".to_vec()));
    }

    #[test]
    fn parses_short_script_without_trailing_newline() {
        let script = parse_header(b"#!/bin/sh")
            .unwrap_or_else(|err| panic!("parse failed: {err}"))
            .unwrap_or_else(|| panic!("expected script header"));

        assert_eq!(script.interpreter_path, b"/bin/sh".to_vec());
        assert_eq!(script.interpreter_arg, None);
    }

    #[test]
    fn matches_linux_256_byte_buffer_boundaries() {
        let mut exact_255 = vec![b'#', b'!'];
        exact_255.resize(255, b'a');
        let ok_255 = parse_header(&exact_255)
            .unwrap_or_else(|err| panic!("255-byte EOF parse failed: {err}"))
            .unwrap_or_else(|| panic!("expected script header"));
        assert_eq!(ok_255.interpreter_path.len(), 253);
        assert_eq!(ok_255.interpreter_arg, None);

        let mut exact_256_eof = vec![b'#', b'!'];
        exact_256_eof.resize(256, b'a');
        assert_eq!(parse_header(&exact_256_eof), Err(ERRNO_ENOEXEC));

        let mut newline_at_256 = vec![b'#', b'!'];
        newline_at_256.resize(255, b'a');
        newline_at_256.push(b'\n');
        let ok_256 = parse_header(&newline_at_256)
            .unwrap_or_else(|err| panic!("256-byte newline parse failed: {err}"))
            .unwrap_or_else(|| panic!("expected script header"));
        assert_eq!(ok_256.interpreter_path.len(), 253);
        assert_eq!(ok_256.interpreter_arg, None);

        let mut truncated_arg = b"#! /bin/sh ".to_vec();
        truncated_arg.resize(256, b'x');
        let ok_arg = parse_header(&truncated_arg)
            .unwrap_or_else(|err| panic!("truncated arg parse failed: {err}"))
            .unwrap_or_else(|| panic!("expected script header"));
        assert_eq!(ok_arg.interpreter_path, b"/bin/sh".to_vec());
        assert_eq!(ok_arg.interpreter_arg.as_ref().map(Vec::len), Some(244));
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
