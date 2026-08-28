use alloc::{boxed::Box, vec::Vec};
use core::fmt::Debug;

use cross86_code_cache::{ArtifactKey, Digest};

/// Fail-open source of portable compiled artifacts.
pub trait ArtifactCache: Debug + Send + Sync {
    fn acquire(&self, key: ArtifactKey) -> ArtifactAcquire;

    fn reject(&self, _key: ArtifactKey, _artifact_digest: Digest) {}
}

/// Result of one cache lookup or producer reservation.
#[derive(Debug)]
pub enum ArtifactAcquire {
    Hit(Vec<u8>),
    Lease(Box<dyn ArtifactLease>),
    Unavailable,
}

/// Exclusive right to publish one portable artifact.
///
/// Dropping a lease aborts it. Publication errors are intentionally hidden
/// from the runtime because the process-local translation remains valid.
pub trait ArtifactLease: Debug + Send {
    fn publish(self: Box<Self>, artifact: Vec<u8>);
}
