use alloc::vec::Vec;
use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, Ordering};

use code_cache::{CacheClient, CacheRead, CacheWrite, ClientError, Digest, ProtocolError};
use code_cache_client::{ArtifactConnector, ClientArtifactCache};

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
        let pipe = open_service_pipe()?;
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
    let basename = code_cache::windows_pipe_basename();
    NT_PIPE_PREFIX
        .bytes()
        .chain(basename.bytes())
        .map(u16::from)
        .collect()
}

fn ensure_service() -> bool {
    if try_open_service_pipe().is_some() {
        return true;
    }
    let Some(_launch_lock) = LaunchLock::acquire() else {
        return false;
    };
    if try_open_service_pipe().is_some() {
        return true;
    }
    let Some(application) = service_path() else {
        return false;
    };
    let Some(event_name) = nt_object_name(&code_cache::windows_ready_event_basename()) else {
        return false;
    };
    let Some(ready_event) = ntdll::create_named_event(&event_name) else {
        return false;
    };
    if ntdll::event_is_set(&ready_event) {
        return open_service_pipe().is_some();
    }
    if !ntdll::reset_event(&ready_event) {
        return false;
    }
    let Some(service) = ntdll::spawn_process(&application) else {
        return false;
    };
    ntdll::wait_for_either(&ready_event, &service) == Some(0) && open_service_pipe().is_some()
}

struct LaunchLock(ntdll::OwnedHandle);

impl LaunchLock {
    fn acquire() -> Option<Self> {
        let name = nt_object_name(&code_cache::windows_start_mutex_basename())?;
        let mutex = ntdll::create_named_mutex(&name)?;
        if !ntdll::acquire_mutex(&mutex) {
            return None;
        }
        Some(Self(mutex))
    }
}

impl Drop for LaunchLock {
    fn drop(&mut self) {
        ntdll::release_mutex(&self.0);
    }
}

fn open_service_pipe() -> Option<ntdll::NamedPipe> {
    let basename = code_cache::windows_pipe_basename()
        .encode_utf16()
        .collect::<Vec<_>>();
    loop {
        if let Some(pipe) = try_open_service_pipe() {
            return Some(pipe);
        }
        if !ntdll::wait_named_pipe(&basename) {
            return None;
        }
    }
}

fn try_open_service_pipe() -> Option<ntdll::NamedPipe> {
    ntdll::open_named_pipe(&pipe_path())
}

fn nt_object_name(basename: &str) -> Option<Vec<u16>> {
    let session_id = ntdll::current_session_id()?;
    Some(
        alloc::format!(r"\Sessions\{session_id}\BaseNamedObjects\{basename}")
            .encode_utf16()
            .collect(),
    )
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
