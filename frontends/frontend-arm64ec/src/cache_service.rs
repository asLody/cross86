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
        let pipe = open_pipe_until(&pipe_path(), 10)?;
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
    let pipe = pipe_path();
    if open_pipe_until(&pipe, 1).is_some() {
        return true;
    }
    let Some(application) = service_path() else {
        return false;
    };
    ntdll::spawn_process(&application) && open_pipe_until(&pipe, 2_000).is_some()
}

fn open_pipe_until(path: &[u16], milliseconds: u32) -> Option<ntdll::NamedPipe> {
    const RETRY_INTERVAL_MS: u32 = 10;

    let mut remaining = milliseconds;
    loop {
        if let Some(pipe) = ntdll::open_named_pipe(path) {
            return Some(pipe);
        }
        if remaining == 0 {
            return None;
        }
        let delay = remaining.min(RETRY_INTERVAL_MS);
        ntdll::delay_millis(delay);
        remaining -= delay;
    }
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
