//! Cross-process compiled-artifact identity and cache-service protocol.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(missing_docs)]

extern crate alloc;

mod artifact;
#[cfg(feature = "std")]
mod client;
mod key;
#[cfg(feature = "std")]
mod paths;
#[cfg(feature = "std")]
mod protocol;
#[cfg(feature = "std")]
mod service;
#[cfg(feature = "std")]
mod store;

pub const MAX_PAYLOAD_LEN: usize = 64 * 1024 * 1024;

pub use artifact::{
    Aarch64Artifact, ArtifactError, Relocation, RelocationKind, RelocationResolver,
    RelocationTarget,
};
#[cfg(feature = "std")]
pub use client::{
    AcquireResult, CacheClient, CacheLease, ClientError, OwnedAcquireResult, OwnedCacheLease,
};
pub use key::{
    ArtifactCodeValidation, ArtifactCompileKey, ArtifactDomainKey, ArtifactExecutionExtent,
    ArtifactKey, ArtifactNamespace, Digest, GuestMode,
};
#[cfg(feature = "std")]
pub use paths::{default_cache_dir, default_unix_socket_path};
#[cfg(feature = "std")]
pub use protocol::{
    AbortRequest, AbortResponse, AcquireRequest, ErrorCode, ErrorResponse, Frame, FrameHeader,
    HelloRequest, HelloResponse, HitResponse, LeaseResponse, MessageKind, MessagePayload,
    PROTOCOL_VERSION, PendingResponse, ProtocolError, PublishRequest, StatsRequest, StatsResponse,
    StoredResponse,
};
#[cfg(feature = "std")]
pub use service::{CacheService, ServiceConfig};
#[cfg(feature = "std")]
pub use store::{ArtifactStore, StoreConfig, StoreError, StoredArtifact};
