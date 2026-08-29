use alloc::{borrow::ToOwned, string::String, vec, vec::Vec};
use core::fmt;

#[cfg(feature = "std")]
use std::io::{self, Read, Write};

use zerocopy::byteorder::little_endian::{U32, U64};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::{ArtifactKey, Digest, MAX_PAYLOAD_LEN};

pub const PROTOCOL_VERSION: u16 = 12;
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
    LookupImage = 2,
    PublishBatch = 3,
    Stats = 4,
    Reject = 5,
    HelloOk = 0x101,
    Archive = 0x102,
    ImageMissing = 0x103,
    BatchAccepted = 0x104,
    StatsResult = 0x105,
    Rejected = 0x106,
    Error = 0x1ff,
}

impl MessageKind {
    fn decode(raw: u16) -> Option<Self> {
        Some(match raw {
            1 => Self::Hello,
            2 => Self::LookupImage,
            3 => Self::PublishBatch,
            4 => Self::Stats,
            5 => Self::Reject,
            0x101 => Self::HelloOk,
            0x102 => Self::Archive,
            0x103 => Self::ImageMissing,
            0x104 => Self::BatchAccepted,
            0x105 => Self::StatsResult,
            0x106 => Self::Rejected,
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
pub struct LookupImageRequest {
    pub image: Digest,
    pub binding: Digest,
    pub generation: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BatchArtifact {
    pub key: ArtifactKey,
    pub artifact_digest: Digest,
    pub artifact: Vec<u8>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PublishBatchRequest {
    pub artifacts: Vec<BatchArtifact>,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub struct ImageMissingResponse;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct PublishBatchResponse {
    pub accepted: u32,
    pub artifact_bytes: u64,
}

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
    SharedSection = 3,
    LogFile = 4,
}

impl ArchiveAccess {
    fn decode(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::File),
            2 => Some(Self::Section),
            3 => Some(Self::SharedSection),
            4 => Some(Self::LogFile),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArchiveResponse {
    pub access: ArchiveAccess,
    pub generation: u32,
    pub image: Digest,
    pub archive_digest: Digest,
    pub archive_len: u64,
    pub location: Vec<u8>,
}

#[repr(C)]
#[derive(Copy, Clone, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned)]
struct ArchiveResponseHeader {
    access: u8,
    reserved: [u8; 3],
    generation: U32,
    image: [u8; Digest::LEN],
    archive_digest: [u8; Digest::LEN],
    archive_len: U64,
    location_len: U32,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct StatsResponse {
    pub image_hits: u64,
    pub resident_image_hits: u64,
    pub built_image_hits: u64,
    pub image_misses: u64,
    pub publish_batches: u64,
    pub published_artifacts: u64,
    pub persisted_artifacts: u64,
    pub persistence_failures: u64,
    pub queue_drops: u64,
    pub artifact_bytes: u64,
    pub reject_requests: u64,
    pub rejected_artifacts: u64,
    pub rejected_store_jobs: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ErrorCode {
    InvalidRequest = 1,
    UnsupportedNamespace = 2,
    DigestMismatch = 3,
    StoreFailure = 4,
    Internal = 5,
}

impl ErrorCode {
    fn decode(raw: u32) -> Option<Self> {
        Some(match raw {
            1 => Self::InvalidRequest,
            2 => Self::UnsupportedNamespace,
            3 => Self::DigestMismatch,
            4 => Self::StoreFailure,
            5 => Self::Internal,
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

empty_message!(ImageMissingResponse, MessageKind::ImageMissing);
empty_message!(StatsRequest, MessageKind::Stats);

impl MessagePayload for LookupImageRequest {
    const KIND: MessageKind = MessageKind::LookupImage;
    fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        let mut output = Vec::with_capacity(Digest::LEN * 2 + size_of::<u32>());
        output.extend_from_slice(self.image.as_bytes());
        output.extend_from_slice(self.binding.as_bytes());
        output.extend_from_slice(&self.generation.to_le_bytes());
        Ok(output)
    }
    fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        if bytes.len() != Digest::LEN * 2 + size_of::<u32>() {
            return Err(ProtocolError::InvalidPayload);
        }
        Ok(Self {
            image: digest_from_slice(&bytes[..Digest::LEN])?,
            binding: digest_from_slice(&bytes[Digest::LEN..Digest::LEN * 2])?,
            generation: u32::from_le_bytes(
                bytes[Digest::LEN * 2..]
                    .try_into()
                    .map_err(|_| ProtocolError::InvalidPayload)?,
            ),
        })
    }
}

impl MessagePayload for PublishBatchRequest {
    const KIND: MessageKind = MessageKind::PublishBatch;
    fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        let count = u32::try_from(self.artifacts.len())
            .map_err(|_| ProtocolError::PayloadTooLarge(u32::MAX))?;
        let fixed = ArtifactKey::ENCODED_LEN + Digest::LEN + 4;
        let mut total = 4usize;
        for artifact in &self.artifacts {
            total = total
                .checked_add(fixed)
                .and_then(|len| len.checked_add(artifact.artifact.len()))
                .ok_or(ProtocolError::PayloadTooLarge(u32::MAX))?;
        }
        if total > MAX_PAYLOAD_LEN {
            return Err(ProtocolError::PayloadTooLarge(u32::MAX));
        }
        let mut output = Vec::with_capacity(total);
        output.extend_from_slice(&count.to_le_bytes());
        for artifact in &self.artifacts {
            let len = u32::try_from(artifact.artifact.len())
                .map_err(|_| ProtocolError::PayloadTooLarge(u32::MAX))?;
            output.extend_from_slice(&artifact.key.encode());
            output.extend_from_slice(artifact.artifact_digest.as_bytes());
            output.extend_from_slice(&len.to_le_bytes());
            output.extend_from_slice(&artifact.artifact);
        }
        Ok(output)
    }
    fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let mut cursor = Cursor::new(bytes);
        let count = cursor.u32()? as usize;
        let minimum = count
            .checked_mul(ArtifactKey::ENCODED_LEN + Digest::LEN + 4)
            .ok_or(ProtocolError::InvalidPayload)?;
        if minimum > bytes.len().saturating_sub(4) {
            return Err(ProtocolError::InvalidPayload);
        }
        let mut artifacts = Vec::with_capacity(count);
        for _ in 0..count {
            let key = ArtifactKey::decode(cursor.bytes(ArtifactKey::ENCODED_LEN)?)
                .ok_or(ProtocolError::InvalidPayload)?;
            let artifact_digest = cursor.digest()?;
            let len = cursor.u32()? as usize;
            let artifact = cursor.bytes(len)?.to_vec();
            artifacts.push(BatchArtifact {
                key,
                artifact_digest,
                artifact,
            });
        }
        cursor.finish()?;
        Ok(Self { artifacts })
    }
}

impl MessagePayload for PublishBatchResponse {
    const KIND: MessageKind = MessageKind::BatchAccepted;
    fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        let mut output = Vec::with_capacity(12);
        output.extend_from_slice(&self.accepted.to_le_bytes());
        output.extend_from_slice(&self.artifact_bytes.to_le_bytes());
        Ok(output)
    }
    fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let mut cursor = Cursor::new(bytes);
        let accepted = cursor.u32()?;
        let artifact_bytes = cursor.u64()?;
        cursor.finish()?;
        Ok(Self {
            accepted,
            artifact_bytes,
        })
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
            reserved: [0; 3],
            generation: U32::new(self.generation),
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
        if header.reserved != [0; 3]
            || header.archive_len.get() == 0
            || location_len == 0
            || location_len > MAX_ARCHIVE_LOCATION_LEN
            || location.len() != location_len
        {
            return Err(ProtocolError::InvalidPayload);
        }
        Ok(Self {
            access: ArchiveAccess::decode(header.access).ok_or(ProtocolError::InvalidPayload)?,
            generation: header.generation.get(),
            image: Digest::new(header.image),
            archive_digest: Digest::new(header.archive_digest),
            archive_len: header.archive_len.get(),
            location: location.to_vec(),
        })
    }
}

impl MessagePayload for StatsResponse {
    const KIND: MessageKind = MessageKind::StatsResult;
    fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        let mut output = Vec::with_capacity(128);
        for value in [
            self.image_hits,
            self.resident_image_hits,
            self.built_image_hits,
            self.image_misses,
            self.publish_batches,
            self.published_artifacts,
            self.persisted_artifacts,
            self.persistence_failures,
            self.queue_drops,
            self.artifact_bytes,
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
            image_hits: cursor.u64()?,
            resident_image_hits: cursor.u64()?,
            built_image_hits: cursor.u64()?,
            image_misses: cursor.u64()?,
            publish_batches: cursor.u64()?,
            published_artifacts: cursor.u64()?,
            persisted_artifacts: cursor.u64()?,
            persistence_failures: cursor.u64()?,
            queue_drops: cursor.u64()?,
            artifact_bytes: cursor.u64()?,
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
        let frame = match (LookupImageRequest {
            image: Digest::hash(b"image"),
            binding: Digest::hash(b"binding"),
            generation: 3,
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
        round_trip(&LookupImageRequest {
            image: Digest::hash(b"image"),
            binding: Digest::hash(b"binding"),
            generation: 3,
        });
        round_trip(&PublishBatchRequest {
            artifacts: vec![BatchArtifact {
                key: crate::key::test_artifact_key(b"namespace", b"key"),
                artifact_digest: Digest::hash(b"artifact"),
                artifact: b"artifact".to_vec(),
            }],
        });
        round_trip(&PublishBatchResponse {
            accepted: 3,
            artifact_bytes: 4096,
        });
        round_trip(&ArchiveResponse {
            access: ArchiveAccess::File,
            generation: 0,
            image: Digest::hash(b"image"),
            archive_digest: Digest::hash(b"archive"),
            archive_len: 4096,
            location: b"/tmp/archive.c86i".to_vec(),
        });
        round_trip(&StatsResponse {
            image_hits: 1,
            resident_image_hits: 2,
            built_image_hits: 3,
            image_misses: 4,
            publish_batches: 5,
            published_artifacts: 6,
            persisted_artifacts: 7,
            persistence_failures: 8,
            queue_drops: 9,
            artifact_bytes: 10,
            reject_requests: 11,
            rejected_artifacts: 12,
            rejected_store_jobs: 13,
        });
        round_trip(&RejectRequest {
            key: crate::key::test_artifact_key(b"namespace", b"key"),
            artifact_digest: Digest::hash(b"artifact"),
        });
        round_trip(&RejectResponse { removed: true });
    }

    #[test]
    fn decoder_rejects_truncation_and_trailing_bytes() {
        let value = PublishBatchRequest {
            artifacts: vec![BatchArtifact {
                key: crate::key::test_artifact_key(b"namespace", b"key"),
                artifact_digest: Digest::hash(b"artifact"),
                artifact: b"artifact".to_vec(),
            }],
        };
        let mut encoded = match value.encode() {
            Ok(encoded) => encoded,
            Err(error) => panic!("encode failed: {error}"),
        };
        assert!(matches!(
            PublishBatchRequest::decode(&encoded[..encoded.len() - 1]),
            Err(ProtocolError::InvalidPayload)
        ));
        encoded.push(0);
        assert!(matches!(
            PublishBatchRequest::decode(&encoded),
            Err(ProtocolError::TrailingPayload)
        ));
    }

    #[test]
    fn header_rejects_bad_magic_version_and_oversize() {
        let header = FrameHeader {
            kind: MessageKind::LookupImage,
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
