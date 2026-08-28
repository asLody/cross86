use alloc::{boxed::Box, sync::Arc, vec::Vec};
use core::{fmt, time::Duration};

use code_cache::{
    ArchiveResponse, ArtifactKey, CacheClient, CacheRead, CacheWrite, Digest, OwnedAcquireResult,
    OwnedCacheLease, RelocationResolver,
};
use runtime::artifact_cache::{ArtifactAcquire, ArtifactCache, ArtifactLease, MappedArtifact};
use runtime::sync::SpinMutex;

const DEFAULT_ACQUIRE_WAIT: Duration = Duration::from_secs(30);
const MAX_IDLE_CONNECTIONS: usize = 8;

pub trait ArtifactConnector: fmt::Debug + Send + Sync {
    type Stream: CacheRead + CacheWrite + Send + 'static;

    fn connect(&self, namespace: Digest) -> Option<CacheClient<Self::Stream>>;

    fn map_archive(
        &self,
        _archive: &ArchiveResponse,
        _key: ArtifactKey,
        _resolver: &dyn RelocationResolver,
    ) -> Option<Box<dyn MappedArtifact>> {
        None
    }

    fn find_mapped(
        &self,
        _key: ArtifactKey,
        _resolver: &dyn RelocationResolver,
    ) -> Option<Box<dyn MappedArtifact>> {
        None
    }
}

pub struct ClientArtifactCache<C: ArtifactConnector> {
    shared: Arc<ClientPool<C>>,
    acquire_wait: Duration,
}

impl<C: ArtifactConnector> ClientArtifactCache<C> {
    #[must_use]
    pub fn new(connector: C) -> Self {
        Self {
            shared: Arc::new(ClientPool {
                connector,
                clients: SpinMutex::new(Vec::new()),
            }),
            acquire_wait: DEFAULT_ACQUIRE_WAIT,
        }
    }

    #[must_use]
    pub const fn with_acquire_wait(mut self, wait: Duration) -> Self {
        self.acquire_wait = wait;
        self
    }

    #[must_use]
    pub fn connector(&self) -> &C {
        &self.shared.connector
    }
}

impl<C: ArtifactConnector> Clone for ClientArtifactCache<C> {
    fn clone(&self) -> Self {
        Self {
            shared: Arc::clone(&self.shared),
            acquire_wait: self.acquire_wait,
        }
    }
}

impl<C: ArtifactConnector> fmt::Debug for ClientArtifactCache<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientArtifactCache")
            .field("connector", &self.shared.connector)
            .field("acquire_wait", &self.acquire_wait)
            .finish()
    }
}

struct ClientPool<C: ArtifactConnector> {
    connector: C,
    clients: SpinMutex<Vec<CacheClient<C::Stream>>>,
}

impl<C: ArtifactConnector> ClientPool<C> {
    fn take(&self, namespace: Digest) -> Option<CacheClient<C::Stream>> {
        let mut clients = self.clients.lock();
        if let Some(index) = clients
            .iter()
            .position(|client| client.namespace() == namespace)
        {
            return Some(clients.swap_remove(index));
        }
        drop(clients);
        self.connector.connect(namespace)
    }

    fn put(&self, client: CacheClient<C::Stream>) {
        let mut clients = self.clients.lock();
        if clients.len() < MAX_IDLE_CONNECTIONS {
            clients.push(client);
        }
    }
}

impl<C: ArtifactConnector + 'static> ArtifactCache for ClientArtifactCache<C> {
    fn acquire(&self, key: ArtifactKey, resolver: &dyn RelocationResolver) -> ArtifactAcquire {
        if let Some(artifact) = self.shared.connector.find_mapped(key, resolver) {
            return ArtifactAcquire::Mapped(artifact);
        }
        let Some(client) = self.shared.take(key.namespace.digest()) else {
            return ArtifactAcquire::Unavailable;
        };
        match client.acquire_owned(key, self.acquire_wait) {
            Ok(OwnedAcquireResult::Archive { archive, client }) => {
                self.shared.put(client);
                self.shared
                    .connector
                    .map_archive(&archive, key, resolver)
                    .map(ArtifactAcquire::Mapped)
                    .unwrap_or(ArtifactAcquire::Unavailable)
            }
            Ok(OwnedAcquireResult::Lease(lease)) => {
                ArtifactAcquire::Lease(Box::new(ClientArtifactLease {
                    lease,
                    shared: Arc::clone(&self.shared),
                }))
            }
            Ok(OwnedAcquireResult::Pending { client, .. }) => {
                self.shared.put(client);
                ArtifactAcquire::Unavailable
            }
            Err(_) => ArtifactAcquire::Unavailable,
        }
    }

    fn reject(&self, key: ArtifactKey, artifact_digest: Digest) {
        let Some(mut client) = self.shared.take(key.namespace.digest()) else {
            return;
        };
        if client.reject(key, artifact_digest).is_ok() {
            self.shared.put(client);
        }
    }
}

struct ClientArtifactLease<C: ArtifactConnector> {
    lease: OwnedCacheLease<C::Stream>,
    shared: Arc<ClientPool<C>>,
}

impl<C: ArtifactConnector> fmt::Debug for ClientArtifactLease<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientArtifactLease")
            .field("key", &self.lease.key())
            .field("ttl", &self.lease.ttl())
            .finish()
    }
}

impl<C: ArtifactConnector + 'static> ArtifactLease for ClientArtifactLease<C> {
    fn publish(self: Box<Self>, artifact: Vec<u8>) {
        let Self { lease, shared } = *self;
        if let Ok((_stored, client)) = lease.publish_reusable(artifact) {
            shared.put(client);
        }
    }
}
