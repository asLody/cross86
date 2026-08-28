use alloc::{boxed::Box, sync::Arc, vec::Vec};
use core::fmt;

use code_cache::{ArtifactKey, Digest, PortableArtifact, RelocationResolver};
use runtime::artifact_cache::{ArtifactAcquire, ArtifactCache, ArtifactLease, MappedArtifact};

pub enum ConnectorArtifact {
    Encoded(Vec<u8>),
    Mapped(Box<dyn MappedArtifact>),
    Lease(Box<dyn ArtifactLease>),
    Unavailable,
}

pub trait ArtifactConnector: fmt::Debug + Send + Sync {
    fn start_worker(self: &Arc<Self>) {}

    fn find_cached(
        &self,
        _key: ArtifactKey,
        _resolver: &dyn RelocationResolver,
    ) -> Option<ConnectorArtifact> {
        None
    }

    fn query_cached(
        &self,
        _key: ArtifactKey,
        _resolver: &dyn RelocationResolver,
    ) -> Option<ConnectorArtifact> {
        None
    }

    fn enqueue(&self, key: ArtifactKey, artifact: Vec<u8>);

    fn reject(&self, _key: ArtifactKey, _artifact_digest: Digest) {}
}

pub struct ClientArtifactCache<C: ArtifactConnector> {
    connector: Arc<C>,
}

impl<C: ArtifactConnector> ClientArtifactCache<C> {
    #[must_use]
    pub fn new(connector: C) -> Self {
        let connector = Arc::new(connector);
        connector.start_worker();
        Self { connector }
    }

    #[must_use]
    pub fn connector(&self) -> &C {
        &self.connector
    }
}

impl<C: ArtifactConnector> Clone for ClientArtifactCache<C> {
    fn clone(&self) -> Self {
        Self {
            connector: Arc::clone(&self.connector),
        }
    }
}

impl<C: ArtifactConnector> fmt::Debug for ClientArtifactCache<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientArtifactCache")
            .field("connector", &self.connector)
            .finish()
    }
}

impl<C: ArtifactConnector + 'static> ArtifactCache for ClientArtifactCache<C> {
    fn acquire(&self, key: ArtifactKey, resolver: &dyn RelocationResolver) -> ArtifactAcquire {
        if let Some(artifact) = self.connector.find_cached(key, resolver) {
            return artifact.acquire();
        }
        if let Some(artifact) = self.connector.query_cached(key, resolver) {
            return artifact.acquire();
        }
        ArtifactAcquire::Lease(Box::new(LocalArtifactLease {
            connector: Arc::clone(&self.connector),
            key,
        }))
    }

    fn reject(&self, key: ArtifactKey, artifact_digest: Digest) {
        self.connector.reject(key, artifact_digest);
    }
}

impl ConnectorArtifact {
    fn acquire(self) -> ArtifactAcquire {
        match self {
            Self::Encoded(artifact) => ArtifactAcquire::Hit(artifact),
            Self::Mapped(artifact) => ArtifactAcquire::Mapped(artifact),
            Self::Lease(lease) => ArtifactAcquire::Lease(lease),
            Self::Unavailable => ArtifactAcquire::Unavailable,
        }
    }
}

struct LocalArtifactLease<C: ArtifactConnector> {
    connector: Arc<C>,
    key: ArtifactKey,
}

impl<C: ArtifactConnector> fmt::Debug for LocalArtifactLease<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalArtifactLease")
            .field("key", &self.key.digest())
            .finish()
    }
}

impl<C: ArtifactConnector + 'static> ArtifactLease for LocalArtifactLease<C> {
    fn publish(self: Box<Self>, artifact: PortableArtifact) {
        if let Some(bytes) = artifact.into_encoded() {
            self.connector.enqueue(self.key, bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_cache::{
        ArtifactCodeValidation, ArtifactCompileKey, ArtifactDomainKey, ArtifactExecutionExtent,
        ArtifactNamespace, GuestMode, RelocationResolver,
    };
    use core::sync::atomic::{AtomicUsize, Ordering};
    use runtime::artifact_cache::ArtifactAcquire;
    use runtime::sync::SpinMutex;

    #[derive(Debug)]
    struct TestConnector {
        queries: AtomicUsize,
        publications: SpinMutex<Vec<(ArtifactKey, Vec<u8>)>>,
    }

    impl Default for TestConnector {
        fn default() -> Self {
            Self {
                queries: AtomicUsize::new(0),
                publications: SpinMutex::new(Vec::new()),
            }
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

    impl ArtifactConnector for TestConnector {
        fn query_cached(
            &self,
            _key: ArtifactKey,
            _resolver: &dyn RelocationResolver,
        ) -> Option<ConnectorArtifact> {
            self.queries.fetch_add(1, Ordering::Relaxed);
            None
        }

        fn enqueue(&self, key: ArtifactKey, artifact: Vec<u8>) {
            self.publications.lock().push((key, artifact));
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
    fn missing_artifact_compiles_locally_and_queues_publication() {
        let cache = ClientArtifactCache::new(TestConnector::default());
        let key = key();
        let lease = match cache.acquire(key, &TestResolver) {
            ArtifactAcquire::Lease(lease) => lease,
            other => panic!("expected local compile lease, got {other:?}"),
        };
        let artifact = PortableArtifact {
            guest_code: Vec::new(),
            backend: code_cache::Aarch64Artifact {
                code_words: vec![0xd65f_03c0],
                relocations: Vec::new(),
                metadata: vec![1, 2, 3],
            },
        };
        let expected = artifact
            .clone()
            .into_encoded()
            .unwrap_or_else(|| panic!("test artifact encode failed"));
        lease.publish(artifact);
        assert_eq!(cache.connector.queries.load(Ordering::Relaxed), 1);
        let publications = cache.connector.publications.lock();
        assert_eq!(publications.len(), 1);
        assert_eq!(publications[0].0, key);
        assert_eq!(publications[0].1, expected);
    }
}
