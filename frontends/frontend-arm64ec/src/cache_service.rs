use alloc::vec::Vec;
use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, Ordering};
use core::{mem, ptr};

use cross86_cache_provider::{ArtifactConnector, ClientArtifactCache};
use cross86_code_cache::{CacheClient, CacheRead, CacheWrite, ClientError, Digest, ProtocolError};
use windows_sys::Win32::System::Pipes::WaitNamedPipeW;
use windows_sys::Win32::System::Threading::{
    CREATE_NO_WINDOW, CreateProcessW, DETACHED_PROCESS, PROCESS_INFORMATION, STARTUPINFOW,
};

use crate::ntdll;

const NT_PIPE_PREFIX: &str = r"\Device\NamedPipe\";

#[derive(Debug)]
pub(crate) struct NamedPipeConnector {
    compatible: AtomicBool,
}

impl NamedPipeConnector {
    const fn new() -> Self {
        Self {
            compatible: AtomicBool::new(true),
        }
    }
}

impl ArtifactConnector for NamedPipeConnector {
    type Stream = ntdll::NamedPipe;

    fn connect(&self, namespace: Digest) -> Option<CacheClient<Self::Stream>> {
        if !self.compatible.load(Ordering::Relaxed) {
            return None;
        }
        let win32_pipe = win32_pipe_path();
        if unsafe { WaitNamedPipeW(win32_pipe.as_ptr(), 10) } == 0 {
            return None;
        }
        let pipe = ntdll::open_named_pipe(&pipe_path())?;
        match CacheClient::connect_transport(pipe, namespace) {
            Ok(client) => Some(client),
            Err(error) => {
                if permanent_client_error(&error) {
                    self.compatible.store(false, Ordering::Relaxed);
                }
                None
            }
        }
    }
}

fn permanent_client_error(error: &ClientError) -> bool {
    matches!(
        error,
        ClientError::Protocol(
            ProtocolError::InvalidMagic
                | ProtocolError::UnsupportedVersion(_)
                | ProtocolError::UnknownKind(_)
                | ProtocolError::LengthMismatch
                | ProtocolError::InvalidPayload
                | ProtocolError::TrailingPayload
        ) | ClientError::Service(_)
            | ClientError::UnexpectedResponse(_)
            | ClientError::RequestIdMismatch { .. }
            | ClientError::NamespaceMismatch
    )
}

impl CacheRead for ntdll::NamedPipe {
    fn read_exact(&mut self, bytes: &mut [u8]) -> Result<(), ProtocolError> {
        ntdll::NamedPipe::read_exact(self, bytes)
            .then_some(())
            .ok_or(ProtocolError::Transport)
    }
}

impl CacheWrite for ntdll::NamedPipe {
    fn write_all(&mut self, bytes: &[u8]) -> Result<(), ProtocolError> {
        ntdll::NamedPipe::write_all(self, bytes)
            .then_some(())
            .ok_or(ProtocolError::Transport)
    }
}

pub(crate) fn connect() -> Option<ClientArtifactCache<NamedPipeConnector>> {
    ensure_service().then(|| ClientArtifactCache::new(NamedPipeConnector::new()))
}

fn pipe_path() -> Vec<u16> {
    let basename = cross86_code_cache::windows_pipe_basename();
    NT_PIPE_PREFIX
        .bytes()
        .chain(basename.bytes())
        .map(u16::from)
        .collect()
}

fn win32_pipe_path() -> Vec<u16> {
    let basename = cross86_code_cache::windows_pipe_basename();
    r"\\.\pipe\"
        .bytes()
        .chain(basename.bytes())
        .map(u16::from)
        .chain(Some(0))
        .collect()
}

fn ensure_service() -> bool {
    let pipe = win32_pipe_path();
    if unsafe { WaitNamedPipeW(pipe.as_ptr(), 1) } != 0 {
        return true;
    }
    let Some(mut application) = service_path() else {
        return false;
    };
    application.push(0);
    let mut startup = unsafe {
        // SAFETY: all-zero is the documented baseline for STARTUPINFOW.
        mem::zeroed::<STARTUPINFOW>()
    };
    startup.cb = size_of::<STARTUPINFOW>() as u32;
    let mut process = unsafe {
        // SAFETY: CreateProcessW initializes every field on success.
        mem::zeroed::<PROCESS_INFORMATION>()
    };
    let created = unsafe {
        CreateProcessW(
            application.as_ptr(),
            ptr::null_mut(),
            ptr::null(),
            ptr::null(),
            0,
            CREATE_NO_WINDOW | DETACHED_PROCESS,
            ptr::null(),
            ptr::null(),
            &startup,
            &mut process,
        )
    } != 0;
    if !process.hThread.is_null() {
        crate::ntdll::close_handle(process.hThread.cast());
    }
    if !process.hProcess.is_null() {
        crate::ntdll::close_handle(process.hProcess.cast());
    }
    created && unsafe { WaitNamedPipeW(pipe.as_ptr(), 2_000) } != 0
}

fn service_path() -> Option<Vec<u16>> {
    let address = connect as *const () as *const c_void;
    let mut path = ntdll::module_path_for_address(address)?;
    let file_start = path.iter().rposition(|unit| *unit == b'\\' as u16)? + 1;
    path.truncate(file_start);
    path.extend("cross86-cache-service.exe".bytes().map(u16::from));
    Some(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_deterministic_handshake_errors_disable_the_connector() {
        assert!(permanent_client_error(&ClientError::Protocol(
            ProtocolError::UnsupportedVersion(2)
        )));
        assert!(permanent_client_error(&ClientError::NamespaceMismatch));
        assert!(!permanent_client_error(&ClientError::Protocol(
            ProtocolError::Transport
        )));
        assert!(!permanent_client_error(&ClientError::Disconnected));
    }
}
