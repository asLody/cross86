use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

use code_cache::{ArtifactKey, CacheClient, Digest, RelocationResolver, default_unix_socket_path};
use runtime::artifact_cache::{ArtifactAcquire, ArtifactCache};

use crate::{ArtifactConnector, ClientArtifactCache};

#[derive(Clone, Debug)]
pub struct UnixArtifactCache {
    inner: ClientArtifactCache<UnixConnector>,
}

impl UnixArtifactCache {
    #[must_use]
    pub fn new(socket: impl Into<PathBuf>) -> Self {
        Self {
            inner: ClientArtifactCache::new(UnixConnector::new(socket)),
        }
    }

    #[must_use]
    pub fn with_acquire_wait(mut self, wait: Duration) -> Self {
        self.inner = self.inner.with_acquire_wait(wait);
        self
    }

    #[must_use]
    pub fn default_endpoint() -> Self {
        Self::new(default_unix_socket_path())
    }

    #[must_use]
    pub fn socket(&self) -> &std::path::Path {
        &self.inner.connector().socket
    }
}

impl ArtifactCache for UnixArtifactCache {
    fn acquire(&self, key: ArtifactKey, resolver: &dyn RelocationResolver) -> ArtifactAcquire {
        self.inner.acquire(key, resolver)
    }

    fn reject(&self, key: ArtifactKey, artifact_digest: Digest) {
        self.inner.reject(key, artifact_digest);
    }
}

#[derive(Clone, Debug)]
struct UnixConnector {
    socket: PathBuf,
}

impl UnixConnector {
    fn new(socket: impl Into<PathBuf>) -> Self {
        Self {
            socket: socket.into(),
        }
    }
}

impl ArtifactConnector for UnixConnector {
    type Stream = UnixStream;

    fn connect(&self, namespace: Digest) -> Option<CacheClient<Self::Stream>> {
        CacheClient::connect_if_available(&self.socket, namespace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_cache::{
        ArtifactCodeValidation, ArtifactCompileKey, ArtifactDomainKey, ArtifactExecutionExtent,
        ArtifactKey, ArtifactNamespace, CacheService, Digest, GuestMode, ServiceConfig,
    };
    use std::fmt;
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

    struct TestResolver;

    impl RelocationResolver for TestResolver {
        fn primary_image_base(&self) -> u64 {
            0
        }

        fn image_base(&self, _image: Digest) -> Option<u64> {
            None
        }

        fn shared_code_base(&self) -> u64 {
            0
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
                let (mut stream, _) = must(listener.accept(), "accept client");
                must(service.serve_connection(&mut stream), "serve client");
            })
        };
        let provider = UnixArtifactCache::new(&socket);
        let key = key();
        let artifact = b"portable code".to_vec();

        match provider.acquire(key, &TestResolver) {
            ArtifactAcquire::Lease(lease) => lease.publish(artifact.clone()),
            result => panic!("expected lease, got {result:?}"),
        }
        match provider.acquire(key, &TestResolver) {
            ArtifactAcquire::Hit(hit) => assert_eq!(hit, artifact),
            result => panic!("expected hit, got {result:?}"),
        }
        provider.reject(key, Digest::hash(&artifact));

        let replacement = b"replacement portable code".to_vec();
        match provider.acquire(key, &TestResolver) {
            ArtifactAcquire::Lease(lease) => lease.publish(replacement.clone()),
            result => panic!("expected replacement lease, got {result:?}"),
        }
        match provider.acquire(key, &TestResolver) {
            ArtifactAcquire::Hit(hit) => assert_eq!(hit, replacement),
            result => panic!("expected replacement hit, got {result:?}"),
        }

        drop(provider);
        must(server.join(), "join service thread");
        let _ = fs::remove_dir_all(root);
    }
}
