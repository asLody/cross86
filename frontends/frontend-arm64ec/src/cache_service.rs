use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cross86_cache_provider::{ArtifactConnector, ClientArtifactCache};
use cross86_code_cache::{CacheClient, CacheRead, CacheWrite, Digest, ProtocolError};

use crate::ntdll;

const NT_PIPE_PREFIX: &str = r"\Device\NamedPipe\";

#[derive(Debug)]
pub(crate) struct NamedPipeConnector {
    available: AtomicBool,
}

impl NamedPipeConnector {
    const fn new() -> Self {
        Self {
            available: AtomicBool::new(true),
        }
    }
}

impl ArtifactConnector for NamedPipeConnector {
    type Stream = ntdll::NamedPipe;

    fn connect(&self, namespace: Digest) -> Option<CacheClient<Self::Stream>> {
        if !self.available.load(Ordering::Relaxed) {
            return None;
        }
        let Some(pipe) = ntdll::open_named_pipe(&pipe_path()) else {
            self.available.store(false, Ordering::Relaxed);
            return None;
        };
        match CacheClient::connect_transport(pipe, namespace) {
            Ok(client) => Some(client),
            Err(_) => {
                self.available.store(false, Ordering::Relaxed);
                None
            }
        }
    }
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

pub(crate) const fn connect() -> ClientArtifactCache<NamedPipeConnector> {
    ClientArtifactCache::new(NamedPipeConnector::new())
}

fn pipe_path() -> Vec<u16> {
    NT_PIPE_PREFIX
        .bytes()
        .chain(cross86_code_cache::WINDOWS_PIPE_BASENAME.bytes())
        .map(u16::from)
        .collect()
}
