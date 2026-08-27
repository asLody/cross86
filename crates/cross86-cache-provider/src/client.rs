use alloc::{boxed::Box, vec::Vec};
use core::{fmt, time::Duration};

use cross86_code_cache::{
    ArtifactKey, CacheClient, CacheRead, CacheWrite, Digest, OwnedAcquireResult, OwnedCacheLease,
};
use runtime::artifact_cache::{ArtifactAcquire, ArtifactCache, ArtifactLease};

const DEFAULT_ACQUIRE_WAIT: Duration = Duration::from_secs(30);

pub trait ArtifactConnector: fmt::Debug + Send + Sync {
    type Stream: CacheRead + CacheWrite + Send + 'static;

    fn connect(&self, namespace: Digest) -> Option<CacheClient<Self::Stream>>;
}

#[derive(Clone, Debug)]
pub struct ClientArtifactCache<C> {
    connector: C,
    acquire_wait: Duration,
}

impl<C> ClientArtifactCache<C> {
    #[must_use]
    pub const fn new(connector: C) -> Self {
        Self {
            connector,
            acquire_wait: DEFAULT_ACQUIRE_WAIT,
        }
    }

    #[must_use]
    pub const fn with_acquire_wait(mut self, wait: Duration) -> Self {
        self.acquire_wait = wait;
        self
    }

    #[must_use]
    pub const fn connector(&self) -> &C {
        &self.connector
    }
}

impl<C: ArtifactConnector> ArtifactCache for ClientArtifactCache<C> {
    fn acquire(&self, key: ArtifactKey) -> ArtifactAcquire {
        let Some(client) = self.connector.connect(key.namespace.digest()) else {
            return ArtifactAcquire::Unavailable;
        };
        match client.acquire_owned(key.digest(), self.acquire_wait) {
            Ok(OwnedAcquireResult::Hit(artifact)) => ArtifactAcquire::Hit(artifact.bytes),
            Ok(OwnedAcquireResult::Lease(lease)) => {
                ArtifactAcquire::Lease(Box::new(ClientArtifactLease { lease }))
            }
            Ok(OwnedAcquireResult::Pending { .. }) | Err(_) => ArtifactAcquire::Unavailable,
        }
    }
}

struct ClientArtifactLease<S: CacheRead + CacheWrite> {
    lease: OwnedCacheLease<S>,
}

impl<S: CacheRead + CacheWrite> fmt::Debug for ClientArtifactLease<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientArtifactLease")
            .field("key", &self.lease.key())
            .field("ttl", &self.lease.ttl())
            .finish()
    }
}

impl<S: CacheRead + CacheWrite + Send + 'static> ArtifactLease for ClientArtifactLease<S> {
    fn publish(self: Box<Self>, artifact: Vec<u8>) {
        let Self { lease } = *self;
        let _ = lease.publish(artifact);
    }
}
