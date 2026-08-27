//! Cross-process compiled-artifact identity and cache-service protocol.

#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(missing_docs)]

mod key;
mod protocol;

pub use key::{ArtifactKey, ArtifactNamespace, Digest, GuestMode};
pub use protocol::{
    AbortRequest, AcquireRequest, ErrorCode, ErrorResponse, Frame, FrameHeader, HelloRequest,
    HitResponse, LeaseResponse, MAX_PAYLOAD_LEN, MessageKind, MessagePayload, PROTOCOL_VERSION,
    PendingResponse, ProtocolError, PublishRequest, StatsResponse, StoredResponse,
};
