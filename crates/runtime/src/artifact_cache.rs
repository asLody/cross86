use alloc::{boxed::Box, vec::Vec};
use core::{fmt::Debug, mem::size_of, num::NonZeroU64};

use code_cache::{ArtifactKey, Digest, PortableArtifact, RelocationBases};

use crate::code_owner::MappedCodeOwnership;

/// Fail-open source of portable compiled artifacts.
pub trait ArtifactCache: Debug + Send + Sync {
    fn is_available(&self) -> bool {
        true
    }

    fn acquire(&self, key: ArtifactKey, bases: &RelocationBases) -> ArtifactAcquire;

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

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ArtifactMetrics {
    pub code_words: usize,
    pub guest_instructions: u16,
    pub entrypoints: usize,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ArtifactRequirements {
    pub minimum_code_words: usize,
    pub retain_multiple_entries: bool,
}

pub trait ArtifactExport: Debug + Send {
    fn estimated_len(&self) -> usize;
    fn finish(self: Box<Self>) -> Option<PortableArtifact>;
}

impl ArtifactExport for PortableArtifact {
    fn estimated_len(&self) -> usize {
        self.backend
            .code_words
            .len()
            .saturating_mul(size_of::<u32>())
            .saturating_add(
                self.guest_code
                    .iter()
                    .map(|range| range.bytes.len())
                    .sum::<usize>(),
            )
    }

    fn finish(self: Box<Self>) -> Option<PortableArtifact> {
        Some(*self)
    }
}

impl ArtifactRequirements {
    pub const ALL: Self = Self {
        minimum_code_words: 0,
        retain_multiple_entries: true,
    };

    #[must_use]
    pub const fn accepts(self, metrics: ArtifactMetrics) -> bool {
        metrics.code_words >= self.minimum_code_words
            || metrics.guest_instructions as usize >= self.minimum_code_words
            || (self.retain_multiple_entries && metrics.entrypoints > 1)
    }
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
    fn requirements(&self) -> ArtifactRequirements {
        ArtifactRequirements::ALL
    }

    fn publish(self: Box<Self>, artifact: PortableArtifact);

    fn publish_export(self: Box<Self>, export: Box<dyn ArtifactExport>) {
        if let Some(artifact) = export.finish() {
            self.publish(artifact);
        }
    }
}
