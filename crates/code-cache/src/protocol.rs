use alloc::{borrow::ToOwned, string::String, vec, vec::Vec};
use core::fmt;

#[cfg(feature = "std")]
use std::io::{self, Read, Write};

use zerocopy::byteorder::little_endian::{U32, U64};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::{ArtifactKey, Digest, MAX_PAYLOAD_LEN};

pub const PROTOCOL_VERSION: u16 = 6;
const FRAME_MAGIC: [u8; 4] = *b"C86C";
const HEADER_LEN: usize = 24;
const MAX_ERROR_MESSAGE_LEN: usize = 4096;
const MAX_ARCHIVE_LOCATION_LEN: usize = 4096;

/// Minimal framed transport used by both hosted and loader frontends.
pub trait CacheRead {
    fn read_exact(&mut self, bytes: &mut [u8]) -> Result<(), ProtocolError>;
}

pub trait CacheWrite {
    fn write_all(&mut self, bytes: &[u8]) -> Result<(), ProtocolError>;
    fn flush(&mut self) -> Result<(), ProtocolError> {
        Ok(())
    }
}

#[cfg(feature = "std")]
impl<T: Read> CacheRead for T {
    fn read_exact(&mut self, bytes: &mut [u8]) -> Result<(), ProtocolError> {
        Read::read_exact(self, bytes).map_err(ProtocolError::Io)
    }
}

#[cfg(feature = "std")]
impl<T: Write> CacheWrite for T {
    fn write_all(&mut self, bytes: &[u8]) -> Result<(), ProtocolError> {
        Write::write_all(self, bytes).map_err(ProtocolError::Io)
    }

    fn flush(&mut self) -> Result<(), ProtocolError> {
        Write::flush(self).map_err(ProtocolError::Io)
    }
}

/// One protocol message discriminator.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum MessageKind {
    Hello = 1,
    Acquire = 2,
    Publish = 3,
    Abort = 4,
    Stats = 5,
    Reject = 6,
    HelloOk = 0x101,
    Archive = 0x102,
    Lease = 0x103,
    Pending = 0x104,
    Stored = 0x105,
    StatsResult = 0x106,
    Aborted = 0x107,
    Rejected = 0x108,
    Error = 0x1ff,
}

impl MessageKind {
    fn decode(raw: u16) -> Option<Self> {
        Some(match raw {
            1 => Self::Hello,
            2 => Self::Acquire,
            3 => Self::Publish,
            4 => Self::Abort,
            5 => Self::Stats,
            6 => Self::Reject,
            0x101 => Self::HelloOk,
            0x102 => Self::Archive,
            0x103 => Self::Lease,
            0x104 => Self::Pending,
            0x105 => Self::Stored,
            0x106 => Self::StatsResult,
            0x107 => Self::Aborted,
            0x108 => Self::Rejected,
            0x1ff => Self::Error,
            _ => return None,
        })
    }
}

/// Fixed framing header for every cache service message.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct FrameHeader {
    pub kind: MessageKind,
    pub request_id: u64,
    pub payload_len: u32,
    pub flags: u32,
}

impl FrameHeader {
    #[must_use]
    pub fn encode(self) -> [u8; HEADER_LEN] {
        let mut output = [0; HEADER_LEN];
        output[..4].copy_from_slice(&FRAME_MAGIC);
        output[4..6].copy_from_slice(&PROTOCOL_VERSION.to_le_bytes());
        output[6..8].copy_from_slice(&(self.kind as u16).to_le_bytes());
        output[8..16].copy_from_slice(&self.request_id.to_le_bytes());
        output[16..20].copy_from_slice(&self.payload_len.to_le_bytes());
        output[20..24].copy_from_slice(&self.flags.to_le_bytes());
        output
    }

    pub fn decode(bytes: &[u8; HEADER_LEN]) -> Result<Self, ProtocolError> {
        if bytes[..4] != FRAME_MAGIC {
            return Err(ProtocolError::InvalidMagic);
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != PROTOCOL_VERSION {
            return Err(ProtocolError::UnsupportedVersion(version));
        }
        let raw_kind = u16::from_le_bytes([bytes[6], bytes[7]]);
        let kind = MessageKind::decode(raw_kind).ok_or(ProtocolError::UnknownKind(raw_kind))?;
        let request_id = u64::from_le_bytes(
            bytes[8..16]
                .try_into()
                .map_err(|_| ProtocolError::InvalidPayload)?,
        );
        let payload_len = u32::from_le_bytes(
            bytes[16..20]
                .try_into()
                .map_err(|_| ProtocolError::InvalidPayload)?,
        );
        if payload_len as usize > MAX_PAYLOAD_LEN {
            return Err(ProtocolError::PayloadTooLarge(payload_len));
        }
        let flags = u32::from_le_bytes(
            bytes[20..24]
                .try_into()
                .map_err(|_| ProtocolError::InvalidPayload)?,
        );
        Ok(Self {
            kind,
            request_id,
            payload_len,
            flags,
        })
    }
}

/// One complete framed protocol message.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Frame {
    pub header: FrameHeader,
    pub payload: Vec<u8>,
}

impl Frame {
    pub fn new(
        kind: MessageKind,
        request_id: u64,
        payload: Vec<u8>,
    ) -> Result<Self, ProtocolError> {
        let payload_len =
            u32::try_from(payload.len()).map_err(|_| ProtocolError::PayloadTooLarge(u32::MAX))?;
        if payload.len() > MAX_PAYLOAD_LEN {
            return Err(ProtocolError::PayloadTooLarge(payload_len));
        }
        Ok(Self {
            header: FrameHeader {
                kind,
                request_id,
                payload_len,
                flags: 0,
            },
            payload,
        })
    }

    pub fn read_from(reader: &mut impl CacheRead) -> Result<Self, ProtocolError> {
        let mut encoded = [0; HEADER_LEN];
        reader.read_exact(&mut encoded)?;
        let header = FrameHeader::decode(&encoded)?;
        let mut payload = vec![0; header.payload_len as usize];
        reader.read_exact(&mut payload)?;
        Ok(Self { header, payload })
    }

    pub fn write_to(&self, writer: &mut impl CacheWrite) -> Result<(), ProtocolError> {
        if self.payload.len() != self.header.payload_len as usize {
            return Err(ProtocolError::LengthMismatch);
        }
        writer.write_all(&self.header.encode())?;
        writer.write_all(&self.payload)?;
        writer.flush()
    }
}

#[derive(Debug)]
pub enum ProtocolError {
    #[cfg(feature = "std")]
    Io(io::Error),
    Transport,
    InvalidMagic,
    UnsupportedVersion(u16),
    UnknownKind(u16),
    PayloadTooLarge(u32),
    LengthMismatch,
    InvalidPayload,
    TrailingPayload,
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            #[cfg(feature = "std")]
            Self::Io(error) => write!(f, "protocol I/O failed: {error}"),
            Self::Transport => f.write_str("protocol transport failed"),
            Self::InvalidMagic => f.write_str("invalid protocol magic"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported protocol version {version}")
            }
            Self::UnknownKind(kind) => write!(f, "unknown message kind {kind:#x}"),
            Self::PayloadTooLarge(size) => write!(f, "payload is too large: {size} bytes"),
            Self::LengthMismatch => f.write_str("frame payload length mismatch"),
            Self::InvalidPayload => f.write_str("invalid message payload"),
            Self::TrailingPayload => f.write_str("message payload has trailing bytes"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for ProtocolError {}

#[cfg(feature = "std")]
impl From<io::Error> for ProtocolError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

pub trait MessagePayload: Sized {
    const KIND: MessageKind;
    fn encode(&self) -> Result<Vec<u8>, ProtocolError>;
    fn decode(bytes: &[u8]) -> Result<Self, ProtocolError>;

    fn to_frame(&self, request_id: u64) -> Result<Frame, ProtocolError> {
        Frame::new(Self::KIND, request_id, self.encode()?)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct HelloRequest {
    pub namespace: Digest,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct HelloResponse {
    pub namespace: Digest,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct AcquireRequest {
    pub key: ArtifactKey,
    pub wait_ms: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PublishRequest {
    pub key: ArtifactKey,
    pub lease: [u8; 16],
    pub artifact_digest: Digest,
    pub artifact: Vec<u8>,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct AbortRequest {
    pub key: Digest,
    pub lease: [u8; 16],
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub struct AbortResponse;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct RejectRequest {
    pub key: ArtifactKey,
    pub artifact_digest: Digest,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct RejectResponse {
    pub removed: bool,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub struct StatsRequest;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum ArchiveAccess {
    File = 1,
    Section = 2,
}

impl ArchiveAccess {
    fn decode(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::File),
            2 => Some(Self::Section),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArchiveResponse {
    pub access: ArchiveAccess,
    pub image: Digest,
    pub archive_digest: Digest,
    pub archive_len: u64,
    pub location: Vec<u8>,
}

#[repr(C)]
#[derive(Copy, Clone, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned)]
struct ArchiveResponseHeader {
    access: u8,
    reserved: [u8; 7],
    image: [u8; Digest::LEN],
    archive_digest: [u8; Digest::LEN],
    archive_len: U64,
    location_len: U32,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct LeaseResponse {
    pub lease: [u8; 16],
    pub ttl_ms: u32,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct PendingResponse {
    pub retry_after_ms: u32,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct StoredResponse {
    pub artifact_digest: Digest,
    pub artifact_len: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub struct StatsResponse {
    pub hits: u64,
    pub memory_hits: u64,
    pub disk_hits: u64,
    pub misses: u64,
    pub leases: u64,
    pub waited_acquires: u64,
    pub wait_cycles: u64,
    pub pending: u64,
    pub stores: u64,
    pub persisted_stores: u64,
    pub persistence_failures: u64,
    pub store_queue_drops: u64,
    pub bytes: u64,
    pub reject_requests: u64,
    pub rejected_artifacts: u64,
    pub rejected_store_jobs: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ErrorCode {
    InvalidRequest = 1,
    UnsupportedNamespace = 2,
    LeaseMismatch = 3,
    DigestMismatch = 4,
    StoreFailure = 5,
    Internal = 6,
}

impl ErrorCode {
    fn decode(raw: u32) -> Option<Self> {
        Some(match raw {
            1 => Self::InvalidRequest,
            2 => Self::UnsupportedNamespace,
            3 => Self::LeaseMismatch,
            4 => Self::DigestMismatch,
            5 => Self::StoreFailure,
            6 => Self::Internal,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ErrorResponse {
    pub code: ErrorCode,
    pub message: String,
}

macro_rules! fixed_digest_message {
    ($ty:ty, $kind:expr, $field:ident) => {
        impl MessagePayload for $ty {
            const KIND: MessageKind = $kind;
            fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
                Ok(self.$field.as_bytes().to_vec())
            }
            fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
                let digest = digest_from_slice(bytes)?;
                Ok(Self { $field: digest })
            }
        }
    };
}

fixed_digest_message!(HelloRequest, MessageKind::Hello, namespace);
fixed_digest_message!(HelloResponse, MessageKind::HelloOk, namespace);

macro_rules! empty_message {
    ($ty:ty, $kind:expr) => {
        impl MessagePayload for $ty {
            const KIND: MessageKind = $kind;
            fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
                Ok(Vec::new())
            }
            fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
                if bytes.is_empty() {
                    Ok(Self)
                } else {
                    Err(ProtocolError::TrailingPayload)
                }
            }
        }
    };
}

empty_message!(AbortResponse, MessageKind::Aborted);
empty_message!(StatsRequest, MessageKind::Stats);

impl MessagePayload for AcquireRequest {
    const KIND: MessageKind = MessageKind::Acquire;
    fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        let mut output = Vec::with_capacity(ArtifactKey::ENCODED_LEN + 4);
        output.extend_from_slice(&self.key.encode());
        output.extend_from_slice(&self.wait_ms.to_le_bytes());
        Ok(output)
    }
    fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let mut cursor = Cursor::new(bytes);
        let key = ArtifactKey::decode(cursor.bytes(ArtifactKey::ENCODED_LEN)?)
            .ok_or(ProtocolError::InvalidPayload)?;
        let wait_ms = cursor.u32()?;
        cursor.finish()?;
        Ok(Self { key, wait_ms })
    }
}

impl MessagePayload for PublishRequest {
    const KIND: MessageKind = MessageKind::Publish;
    fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        let overhead = ArtifactKey::ENCODED_LEN + 16 + Digest::LEN + 4;
        if self.artifact.len() > MAX_PAYLOAD_LEN - overhead {
            return Err(ProtocolError::PayloadTooLarge(u32::MAX));
        }
        let len = u32::try_from(self.artifact.len())
            .map_err(|_| ProtocolError::PayloadTooLarge(u32::MAX))?;
        let mut output = Vec::with_capacity(overhead + self.artifact.len());
        output.extend_from_slice(&self.key.encode());
        output.extend_from_slice(&self.lease);
        output.extend_from_slice(self.artifact_digest.as_bytes());
        output.extend_from_slice(&len.to_le_bytes());
        output.extend_from_slice(&self.artifact);
        Ok(output)
    }
    fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let mut cursor = Cursor::new(bytes);
        let key = ArtifactKey::decode(cursor.bytes(ArtifactKey::ENCODED_LEN)?)
            .ok_or(ProtocolError::InvalidPayload)?;
        let lease = cursor.array::<16>()?;
        let artifact_digest = cursor.digest()?;
        let len = cursor.u32()? as usize;
        let artifact = cursor.bytes(len)?.to_vec();
        cursor.finish()?;
        Ok(Self {
            key,
            lease,
            artifact_digest,
            artifact,
        })
    }
}

impl MessagePayload for AbortRequest {
    const KIND: MessageKind = MessageKind::Abort;
    fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        let mut output = Vec::with_capacity(Digest::LEN + 16);
        output.extend_from_slice(self.key.as_bytes());
        output.extend_from_slice(&self.lease);
        Ok(output)
    }
    fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let mut cursor = Cursor::new(bytes);
        let key = cursor.digest()?;
        let lease = cursor.array::<16>()?;
        cursor.finish()?;
        Ok(Self { key, lease })
    }
}

impl MessagePayload for RejectRequest {
    const KIND: MessageKind = MessageKind::Reject;
    fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        let mut output = Vec::with_capacity(ArtifactKey::ENCODED_LEN + Digest::LEN);
        output.extend_from_slice(&self.key.encode());
        output.extend_from_slice(self.artifact_digest.as_bytes());
        Ok(output)
    }
    fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let mut cursor = Cursor::new(bytes);
        let key = ArtifactKey::decode(cursor.bytes(ArtifactKey::ENCODED_LEN)?)
            .ok_or(ProtocolError::InvalidPayload)?;
        let artifact_digest = cursor.digest()?;
        cursor.finish()?;
        Ok(Self {
            key,
            artifact_digest,
        })
    }
}

impl MessagePayload for RejectResponse {
    const KIND: MessageKind = MessageKind::Rejected;
    fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        Ok(vec![u8::from(self.removed)])
    }
    fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let mut cursor = Cursor::new(bytes);
        let removed = match cursor.u8()? {
            0 => false,
            1 => true,
            _ => return Err(ProtocolError::InvalidPayload),
        };
        cursor.finish()?;
        Ok(Self { removed })
    }
}

impl MessagePayload for ArchiveResponse {
    const KIND: MessageKind = MessageKind::Archive;
    fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        if self.location.is_empty() || self.location.len() > MAX_ARCHIVE_LOCATION_LEN {
            return Err(ProtocolError::InvalidPayload);
        }
        let location_len = u32::try_from(self.location.len())
            .map_err(|_| ProtocolError::PayloadTooLarge(u32::MAX))?;
        let header = ArchiveResponseHeader {
            access: self.access as u8,
            reserved: [0; 7],
            image: *self.image.as_bytes(),
            archive_digest: *self.archive_digest.as_bytes(),
            archive_len: U64::new(self.archive_len),
            location_len: U32::new(location_len),
        };
        let mut output =
            Vec::with_capacity(size_of::<ArchiveResponseHeader>() + self.location.len());
        output.extend_from_slice(header.as_bytes());
        output.extend_from_slice(&self.location);
        Ok(output)
    }
    fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let (header, location) = ArchiveResponseHeader::ref_from_prefix(bytes)
            .map_err(|_| ProtocolError::InvalidPayload)?;
        let location_len = header.location_len.get() as usize;
        if header.reserved != [0; 7]
            || header.archive_len.get() == 0
            || location_len == 0
            || location_len > MAX_ARCHIVE_LOCATION_LEN
            || location.len() != location_len
        {
            return Err(ProtocolError::InvalidPayload);
        }
        Ok(Self {
            access: ArchiveAccess::decode(header.access).ok_or(ProtocolError::InvalidPayload)?,
            image: Digest::new(header.image),
            archive_digest: Digest::new(header.archive_digest),
            archive_len: header.archive_len.get(),
            location: location.to_vec(),
        })
    }
}

impl MessagePayload for LeaseResponse {
    const KIND: MessageKind = MessageKind::Lease;
    fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        let mut output = Vec::with_capacity(20);
        output.extend_from_slice(&self.lease);
        output.extend_from_slice(&self.ttl_ms.to_le_bytes());
        Ok(output)
    }
    fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let mut cursor = Cursor::new(bytes);
        let lease = cursor.array::<16>()?;
        let ttl_ms = cursor.u32()?;
        cursor.finish()?;
        Ok(Self { lease, ttl_ms })
    }
}

impl MessagePayload for PendingResponse {
    const KIND: MessageKind = MessageKind::Pending;
    fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        Ok(self.retry_after_ms.to_le_bytes().to_vec())
    }
    fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let mut cursor = Cursor::new(bytes);
        let retry_after_ms = cursor.u32()?;
        cursor.finish()?;
        Ok(Self { retry_after_ms })
    }
}

impl MessagePayload for StoredResponse {
    const KIND: MessageKind = MessageKind::Stored;
    fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        let mut output = Vec::with_capacity(40);
        output.extend_from_slice(self.artifact_digest.as_bytes());
        output.extend_from_slice(&self.artifact_len.to_le_bytes());
        Ok(output)
    }
    fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let mut cursor = Cursor::new(bytes);
        let artifact_digest = cursor.digest()?;
        let artifact_len = cursor.u64()?;
        cursor.finish()?;
        Ok(Self {
            artifact_digest,
            artifact_len,
        })
    }
}

impl MessagePayload for StatsResponse {
    const KIND: MessageKind = MessageKind::StatsResult;
    fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        let mut output = Vec::with_capacity(128);
        for value in [
            self.hits,
            self.memory_hits,
            self.disk_hits,
            self.misses,
            self.leases,
            self.waited_acquires,
            self.wait_cycles,
            self.pending,
            self.stores,
            self.persisted_stores,
            self.persistence_failures,
            self.store_queue_drops,
            self.bytes,
            self.reject_requests,
            self.rejected_artifacts,
            self.rejected_store_jobs,
        ] {
            output.extend_from_slice(&value.to_le_bytes());
        }
        Ok(output)
    }
    fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let mut cursor = Cursor::new(bytes);
        let result = Self {
            hits: cursor.u64()?,
            memory_hits: cursor.u64()?,
            disk_hits: cursor.u64()?,
            misses: cursor.u64()?,
            leases: cursor.u64()?,
            waited_acquires: cursor.u64()?,
            wait_cycles: cursor.u64()?,
            pending: cursor.u64()?,
            stores: cursor.u64()?,
            persisted_stores: cursor.u64()?,
            persistence_failures: cursor.u64()?,
            store_queue_drops: cursor.u64()?,
            bytes: cursor.u64()?,
            reject_requests: cursor.u64()?,
            rejected_artifacts: cursor.u64()?,
            rejected_store_jobs: cursor.u64()?,
        };
        cursor.finish()?;
        Ok(result)
    }
}

impl MessagePayload for ErrorResponse {
    const KIND: MessageKind = MessageKind::Error;
    fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        let message = self.message.as_bytes();
        if message.len() > MAX_ERROR_MESSAGE_LEN {
            return Err(ProtocolError::PayloadTooLarge(message.len() as u32));
        }
        let len =
            u32::try_from(message.len()).map_err(|_| ProtocolError::PayloadTooLarge(u32::MAX))?;
        let mut output = Vec::with_capacity(8 + message.len());
        output.extend_from_slice(&(self.code as u32).to_le_bytes());
        output.extend_from_slice(&len.to_le_bytes());
        output.extend_from_slice(message);
        Ok(output)
    }
    fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let mut cursor = Cursor::new(bytes);
        let code = ErrorCode::decode(cursor.u32()?).ok_or(ProtocolError::InvalidPayload)?;
        let len = cursor.u32()? as usize;
        if len > MAX_ERROR_MESSAGE_LEN {
            return Err(ProtocolError::InvalidPayload);
        }
        let message = core::str::from_utf8(cursor.bytes(len)?)
            .map_err(|_| ProtocolError::InvalidPayload)?
            .to_owned();
        cursor.finish()?;
        Ok(Self { code, message })
    }
}

fn digest_from_slice(bytes: &[u8]) -> Result<Digest, ProtocolError> {
    let bytes = <[u8; Digest::LEN]>::try_from(bytes).map_err(|_| ProtocolError::InvalidPayload)?;
    Ok(Digest::new(bytes))
}

struct Cursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Cursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn bytes(&mut self, len: usize) -> Result<&'a [u8], ProtocolError> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or(ProtocolError::InvalidPayload)?;
        let result = self
            .bytes
            .get(self.offset..end)
            .ok_or(ProtocolError::InvalidPayload)?;
        self.offset = end;
        Ok(result)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], ProtocolError> {
        self.bytes(N)?
            .try_into()
            .map_err(|_| ProtocolError::InvalidPayload)
    }

    fn digest(&mut self) -> Result<Digest, ProtocolError> {
        Ok(Digest::new(self.array()?))
    }

    fn u8(&mut self) -> Result<u8, ProtocolError> {
        Ok(self.array::<1>()?[0])
    }

    fn u32(&mut self) -> Result<u32, ProtocolError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, ProtocolError> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn finish(self) -> Result<(), ProtocolError> {
        if self.offset == self.bytes.len() {
            Ok(())
        } else {
            Err(ProtocolError::TrailingPayload)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip<T>(value: &T)
    where
        T: MessagePayload + fmt::Debug + Eq,
    {
        let encoded = match value.encode() {
            Ok(encoded) => encoded,
            Err(error) => panic!("encode failed: {error}"),
        };
        let decoded = match T::decode(&encoded) {
            Ok(decoded) => decoded,
            Err(error) => panic!("decode failed: {error}"),
        };
        assert_eq!(&decoded, value);
    }

    #[test]
    fn frame_round_trips_over_stream() {
        let frame = match (AcquireRequest {
            key: crate::key::test_artifact_key(b"namespace", b"key"),
            wait_ms: 25,
        })
        .to_frame(9)
        {
            Ok(frame) => frame,
            Err(error) => panic!("frame failed: {error}"),
        };
        let mut bytes = Vec::new();
        if let Err(error) = frame.write_to(&mut bytes) {
            panic!("write failed: {error}");
        }
        let decoded = match Frame::read_from(&mut bytes.as_slice()) {
            Ok(frame) => frame,
            Err(error) => panic!("read failed: {error}"),
        };
        assert_eq!(decoded, frame);
    }

    #[test]
    fn payloads_round_trip() {
        round_trip(&AcquireRequest {
            key: crate::key::test_artifact_key(b"namespace", b"key"),
            wait_ms: 500,
        });
        round_trip(&PublishRequest {
            key: crate::key::test_artifact_key(b"namespace", b"key"),
            lease: [7; 16],
            artifact_digest: Digest::hash(b"artifact"),
            artifact: b"artifact".to_vec(),
        });
        round_trip(&ArchiveResponse {
            access: ArchiveAccess::File,
            image: Digest::hash(b"image"),
            archive_digest: Digest::hash(b"archive"),
            archive_len: 4096,
            location: b"/tmp/archive.c86i".to_vec(),
        });
        round_trip(&StatsResponse {
            hits: 1,
            memory_hits: 2,
            disk_hits: 3,
            misses: 4,
            leases: 5,
            waited_acquires: 6,
            wait_cycles: 7,
            pending: 8,
            stores: 9,
            persisted_stores: 10,
            persistence_failures: 11,
            store_queue_drops: 12,
            bytes: 13,
            reject_requests: 14,
            rejected_artifacts: 15,
            rejected_store_jobs: 16,
        });
        round_trip(&RejectRequest {
            key: crate::key::test_artifact_key(b"namespace", b"key"),
            artifact_digest: Digest::hash(b"artifact"),
        });
        round_trip(&RejectResponse { removed: true });
    }

    #[test]
    fn decoder_rejects_truncation_and_trailing_bytes() {
        let value = AcquireRequest {
            key: crate::key::test_artifact_key(b"namespace", b"key"),
            wait_ms: 10,
        };
        let mut encoded = match value.encode() {
            Ok(encoded) => encoded,
            Err(error) => panic!("encode failed: {error}"),
        };
        assert!(matches!(
            AcquireRequest::decode(&encoded[..encoded.len() - 1]),
            Err(ProtocolError::InvalidPayload)
        ));
        encoded.push(0);
        assert!(matches!(
            AcquireRequest::decode(&encoded),
            Err(ProtocolError::TrailingPayload)
        ));
    }

    #[test]
    fn header_rejects_bad_magic_version_and_oversize() {
        let header = FrameHeader {
            kind: MessageKind::Acquire,
            request_id: 1,
            payload_len: 0,
            flags: 0,
        };
        let mut encoded = header.encode();
        encoded[0] ^= 1;
        assert!(matches!(
            FrameHeader::decode(&encoded),
            Err(ProtocolError::InvalidMagic)
        ));
        encoded = header.encode();
        encoded[4..6].copy_from_slice(&u16::MAX.to_le_bytes());
        assert!(matches!(
            FrameHeader::decode(&encoded),
            Err(ProtocolError::UnsupportedVersion(_))
        ));
        encoded = header.encode();
        encoded[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            FrameHeader::decode(&encoded),
            Err(ProtocolError::PayloadTooLarge(_))
        ));
    }
}
