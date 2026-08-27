//! Cross-process compiled-artifact identity and cache-service protocol.

#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(missing_docs)]

mod artifact;
mod client;
mod key;
mod protocol;
mod service;
mod store;

pub use artifact::{
    Aarch64Artifact, ArtifactError, Relocation, RelocationKind, RelocationResolver,
    RelocationTarget,
};
pub use client::{AcquireResult, CacheClient, CacheLease, ClientError};
pub use key::{ArtifactKey, ArtifactNamespace, Digest, GuestMode};
pub use protocol::{
    AbortRequest, AbortResponse, AcquireRequest, ErrorCode, ErrorResponse, Frame, FrameHeader,
    HelloRequest, HelloResponse, HitResponse, LeaseResponse, MAX_PAYLOAD_LEN, MessageKind,
    MessagePayload, PROTOCOL_VERSION, PendingResponse, ProtocolError, PublishRequest, StatsRequest,
    StatsResponse, StoredResponse,
};
pub use service::{CacheService, ServiceConfig};
pub use store::{ArtifactStore, StoreConfig, StoreError, StoredArtifact};
