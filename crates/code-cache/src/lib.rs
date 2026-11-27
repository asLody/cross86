//! Cross-process compiled-artifact identity and cache-service protocol.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(missing_docs)]

extern crate alloc;

mod artifact;
mod client;
mod image_archive;
mod image_log;
mod key;
#[cfg(feature = "std")]
mod paths;
mod protocol;
#[cfg(feature = "std")]
mod service;
mod shared_image;
#[cfg(feature = "std")]
mod store;
mod verified;
#[cfg(all(feature = "std", windows))]
mod windows_archive;

pub const MAX_PAYLOAD_LEN: usize = 64 * 1024 * 1024;

#[must_use]
pub fn windows_pipe_basename() -> alloc::string::String {
    alloc::format!("cross86-code-cache-v{PROTOCOL_VERSION}")
}

#[must_use]
pub fn windows_start_mutex_basename() -> alloc::string::String {
    alloc::format!("cross86-code-cache-start-v{PROTOCOL_VERSION}")
}

#[must_use]
pub fn windows_ready_event_basename() -> alloc::string::String {
    alloc::format!("cross86-code-cache-ready-v{PROTOCOL_VERSION}")
}

pub use artifact::{
    Aarch64Artifact, ArtifactError, Relocation, RelocationBases, RelocationTarget, address_binding,
};
pub use client::{CacheClient, ClientError, ImageLookup};
pub use image_archive::{
    ImageArchive, ImageArchiveBuilder, ImageArchiveEntry, ImageArchiveEntryLayout,
    ImageArchiveError,
};
pub use image_log::{ImageLogEntry, ImageLogError, ImageLogIndex};
pub use key::{
    ArtifactCodeValidation, ArtifactCompileKey, ArtifactDomainKey, ArtifactExecutionExtent,
    ArtifactKey, ArtifactNamespace, Digest, GuestMode,
};
#[cfg(feature = "std")]
pub use paths::{default_cache_dir, default_unix_socket_path, default_windows_pipe_path};
pub use protocol::{
    ArchiveAccess, ArchiveResponse, BatchArtifact, CacheRead, CacheWrite, ErrorCode, ErrorResponse,
    Frame, FrameHeader, HelloRequest, HelloResponse, ImageMissingResponse, LookupImageRequest,
    MessageKind, MessagePayload, PROTOCOL_VERSION, ProtocolError, PublishBatchRequest,
    PublishBatchResponse, RejectRequest, RejectResponse, StatsRequest, StatsResponse,
};
#[cfg(feature = "std")]
pub use service::{CacheService, ServiceConfig};
pub use shared_image::{
    SHARED_IMAGE_BYTES, SharedEntry, SharedFind, SharedImage, SharedImageError, SharedLookup,
    SharedReservation, SharedWriter, shared_image_bytes_for_generation,
};
#[cfg(feature = "std")]
pub use store::{ArtifactStore, StoreConfig, StoreError, StoredArtifact};
pub use verified::{GuestCodeRange, PortableArtifact, VerifiedArtifact, VerifiedArtifactError};
