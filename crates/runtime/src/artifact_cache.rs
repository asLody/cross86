use alloc::{boxed::Box, vec::Vec};
use core::{fmt::Debug, num::NonZeroU64};

use code_cache::{ArtifactKey, Digest, PortableArtifact, RelocationResolver};

use crate::code_owner::MappedCodeOwnership;

/// Fail-open source of portable compiled artifacts.
pub trait ArtifactCache: Debug + Send + Sync {
    fn acquire(&self, key: ArtifactKey, resolver: &dyn RelocationResolver) -> ArtifactAcquire;

    fn reject(&self, _key: ArtifactKey, _artifact_digest: Digest) {}
}

/// Result of one cache lookup or producer reservation.
#[derive(Debug)]
pub enum ArtifactAcquire {
    Hit(Vec<u8>),
    Mapped(Box<dyn MappedArtifact>),
    Lease(Box<dyn ArtifactLease>),
    Unavailable,
}

pub trait MappedArtifact: Debug + Send {
    fn artifact_digest(&self) -> Digest;
    fn code_start(&self) -> NonZeroU64;
    fn code_words(&self) -> &[u32];
    fn metadata(&self) -> &[u8];
    fn visit_guest_code(&self, visitor: &mut dyn FnMut(u64, &[u8]) -> bool) -> bool;
    fn ownership(&self) -> MappedCodeOwnership;

    fn execute_in_place(&self) -> bool {
        true
    }
}

/// Exclusive right to publish one portable artifact.
///
/// Dropping a lease aborts it. Publication errors are intentionally hidden
/// from the runtime because the process-local translation remains valid.
pub trait ArtifactLease: Debug + Send {
    fn publish(self: Box<Self>, artifact: PortableArtifact);
}
