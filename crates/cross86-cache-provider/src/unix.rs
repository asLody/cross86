use std::fmt;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

use cross86_code_cache::{
    ArtifactKey, CacheClient, OwnedAcquireResult, OwnedCacheLease, default_unix_socket_path,
};
use runtime::artifact_cache::{ArtifactAcquire, ArtifactCache, ArtifactLease};

const DEFAULT_ACQUIRE_WAIT: Duration = Duration::from_secs(30);

#[derive(Clone, Debug)]
pub struct UnixArtifactCache {
    socket: PathBuf,
    acquire_wait: Duration,
}

impl UnixArtifactCache {
    #[must_use]
    pub fn new(socket: impl Into<PathBuf>) -> Self {
        Self {
            socket: socket.into(),
            acquire_wait: DEFAULT_ACQUIRE_WAIT,
        }
    }

    #[must_use]
    pub fn with_acquire_wait(mut self, wait: Duration) -> Self {
        self.acquire_wait = wait;
        self
    }

    #[must_use]
    pub fn default_endpoint() -> Self {
        Self::new(default_unix_socket_path())
    }

    #[must_use]
    pub fn socket(&self) -> &std::path::Path {
        &self.socket
    }
}

impl ArtifactCache for UnixArtifactCache {
    fn acquire(&self, key: ArtifactKey) -> ArtifactAcquire {
        let Some(client) = CacheClient::connect_if_available(&self.socket, key.namespace.digest())
        else {
            return ArtifactAcquire::Unavailable;
        };
        match client.acquire_owned(key.digest(), self.acquire_wait) {
            Ok(OwnedAcquireResult::Hit(artifact)) => ArtifactAcquire::Hit(artifact.bytes),
            Ok(OwnedAcquireResult::Lease(lease)) => {
                ArtifactAcquire::Lease(Box::new(UnixArtifactLease { lease }))
            }
            Ok(OwnedAcquireResult::Pending { .. }) | Err(_) => ArtifactAcquire::Unavailable,
        }
    }
}

struct UnixArtifactLease {
    lease: OwnedCacheLease<UnixStream>,
}

impl fmt::Debug for UnixArtifactLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UnixArtifactLease")
            .field("key", &self.lease.key())
            .field("ttl", &self.lease.ttl())
            .finish()
    }
}

impl ArtifactLease for UnixArtifactLease {
    fn publish(self: Box<Self>, artifact: Vec<u8>) {
        let Self { lease } = *self;
        let _ = lease.publish(artifact);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cross86_code_cache::{
        ArtifactCodeValidation, ArtifactCompileKey, ArtifactDomainKey, ArtifactExecutionExtent,
        ArtifactNamespace, CacheService, Digest, GuestMode, ServiceConfig,
    };
    use std::fs;
    use std::os::unix::net::UnixListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::thread;

    static TEST_SEQUENCE: AtomicU64 = AtomicU64::new(0);

    fn must<T, E: fmt::Debug>(result: Result<T, E>, context: &str) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("{context}: {error:?}"),
        }
    }

    fn key() -> ArtifactKey {
        ArtifactKey {
            namespace: ArtifactNamespace {
                engine_build: Digest::hash(b"build"),
                backend_abi: Digest::hash(b"abi"),
                translation_profile: Digest::hash(b"profile"),
                required_host_features: 0,
                guest_mode: GuestMode::X86_64,
            },
            image: Digest::hash(b"image"),
            entry_rva: 0x100,
            compile: ArtifactCompileKey {
                domain: ArtifactDomainKey {
                    environment: 1,
                    extent: ArtifactExecutionExtent::Block,
                    backend_profile: 2,
                    guest_profile: 3,
                },
                context: 4,
                instruction_limit: 5000,
                block_limit: 256,
                single_instruction: false,
                record_source_map: false,
                code_validation: ArtifactCodeValidation::None,
            },
            guest_code: Digest::hash(b"guest"),
            guest_len: 8,
        }
    }

    #[test]
    fn lease_publish_is_visible_to_a_new_process_connection() {
        let sequence = TEST_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "cross86-provider-{}-{sequence}",
            std::process::id()
        ));
        let socket = root.join("service.sock");
        must(fs::create_dir_all(&root), "create test root");
        let listener = must(UnixListener::bind(&socket), "bind test service");
        let service = Arc::new(must(
            CacheService::new(ServiceConfig::new(root.join("artifacts"))),
            "create cache service",
        ));
        let server = {
            let service = Arc::clone(&service);
            thread::spawn(move || {
                for _ in 0..2 {
                    let (mut stream, _) = must(listener.accept(), "accept client");
                    must(service.serve_connection(&mut stream), "serve client");
                }
            })
        };
        let provider = UnixArtifactCache::new(&socket);
        let artifact = b"portable code".to_vec();

        match provider.acquire(key()) {
            ArtifactAcquire::Lease(lease) => lease.publish(artifact.clone()),
            result => panic!("expected lease, got {result:?}"),
        }
        match provider.acquire(key()) {
            ArtifactAcquire::Hit(hit) => assert_eq!(hit, artifact),
            result => panic!("expected hit, got {result:?}"),
        }

        must(server.join(), "join service thread");
        let _ = fs::remove_dir_all(root);
    }
}
