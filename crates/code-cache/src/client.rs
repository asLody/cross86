use alloc::{vec, vec::Vec};
use core::fmt;

#[cfg(feature = "std")]
use std::io;

use crate::{
    ArchiveResponse, BatchArtifact, CacheRead, CacheWrite, Digest, ErrorResponse, Frame,
    HelloRequest, HelloResponse, ImageMissingResponse, LookupImageRequest, MessageKind,
    MessagePayload, ProtocolError, PublishBatchRequest, PublishBatchResponse, RejectRequest,
    RejectResponse, StatsRequest, StatsResponse,
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StoredArtifact {
    pub digest: Digest,
    pub bytes: Vec<u8>,
}

#[derive(Debug)]
pub enum ClientError {
    Protocol(ProtocolError),
    Service(ErrorResponse),
    UnexpectedResponse(MessageKind),
    RequestIdMismatch { expected: u64, actual: u64 },
    ArtifactDigestMismatch,
    NamespaceMismatch,
    Disconnected,
}

impl fmt::Display for ClientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Protocol(error) => write!(f, "cache protocol failed: {error}"),
            Self::Service(error) => write!(
                f,
                "cache service rejected request {:?}: {}",
                error.code, error.message
            ),
            Self::UnexpectedResponse(kind) => {
                write!(f, "cache service returned unexpected response {kind:?}")
            }
            Self::RequestIdMismatch { expected, actual } => write!(
                f,
                "cache response request ID mismatch: expected {expected}, got {actual}"
            ),
            Self::ArtifactDigestMismatch => {
                f.write_str("cache artifact digest does not match its bytes")
            }
            Self::NamespaceMismatch => {
                f.write_str("cache service acknowledged the wrong artifact namespace")
            }
            Self::Disconnected => f.write_str("cache client is disconnected"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for ClientError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Protocol(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ProtocolError> for ClientError {
    fn from(error: ProtocolError) -> Self {
        Self::Protocol(error)
    }
}

#[cfg(feature = "std")]
impl From<io::Error> for ClientError {
    fn from(error: io::Error) -> Self {
        Self::Protocol(ProtocolError::Io(error))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ImageLookup {
    Archive(ArchiveResponse),
    Missing,
}

pub struct CacheClient<S: CacheRead + CacheWrite> {
    stream: Option<S>,
    namespace: Digest,
    next_request_id: u64,
}

impl<S: CacheRead + CacheWrite> CacheClient<S> {
    pub fn connect_transport(stream: S, namespace: Digest) -> Result<Self, ClientError> {
        let mut client = Self {
            stream: Some(stream),
            namespace,
            next_request_id: 1,
        };
        let response = client.request(&HelloRequest { namespace })?;
        let hello = decode_response::<HelloResponse>(response)?;
        if hello.namespace != namespace {
            client.disconnect();
            return Err(ClientError::NamespaceMismatch);
        }
        Ok(client)
    }

    #[must_use]
    pub const fn namespace(&self) -> Digest {
        self.namespace
    }

    #[must_use]
    pub const fn is_connected(&self) -> bool {
        self.stream.is_some()
    }

    pub fn disconnect(&mut self) {
        self.stream.take();
    }

    pub fn lookup_image(
        &mut self,
        image: Digest,
        binding: Digest,
        generation: u32,
    ) -> Result<ImageLookup, ClientError> {
        let response = self.request(&LookupImageRequest {
            image,
            binding,
            generation,
        })?;
        match response.header.kind {
            MessageKind::Archive => Ok(ImageLookup::Archive(ArchiveResponse::decode(
                &response.payload,
            )?)),
            MessageKind::ImageMissing => {
                ImageMissingResponse::decode(&response.payload)?;
                Ok(ImageLookup::Missing)
            }
            MessageKind::Error => Err(decode_service_error(response)?),
            kind => Err(ClientError::UnexpectedResponse(kind)),
        }
    }

    pub fn publish_batch(
        &mut self,
        artifacts: Vec<BatchArtifact>,
    ) -> Result<PublishBatchResponse, ClientError> {
        let accepted =
            u32::try_from(artifacts.len()).map_err(|_| ProtocolError::PayloadTooLarge(u32::MAX))?;
        let mut artifact_bytes = 0_u64;
        for artifact in &artifacts {
            if artifact.key.namespace.digest() != self.namespace
                || Digest::hash(&artifact.artifact) != artifact.artifact_digest
            {
                return Err(ClientError::ArtifactDigestMismatch);
            }
            artifact_bytes = artifact_bytes.saturating_add(artifact.artifact.len() as u64);
        }
        let response = self.request(&PublishBatchRequest { artifacts })?;
        let result = decode_response::<PublishBatchResponse>(response)?;
        if result.accepted != accepted || result.artifact_bytes != artifact_bytes {
            return Err(ClientError::ArtifactDigestMismatch);
        }
        Ok(result)
    }

    pub fn publish_one(
        &mut self,
        key: crate::ArtifactKey,
        artifact: Vec<u8>,
    ) -> Result<PublishBatchResponse, ClientError> {
        let artifact_digest = Digest::hash(&artifact);
        self.publish_batch(vec![BatchArtifact {
            key,
            artifact_digest,
            artifact,
        }])
    }

    pub fn stats(&mut self) -> Result<StatsResponse, ClientError> {
        let response = self.request(&StatsRequest)?;
        decode_response(response)
    }

    pub fn reject(
        &mut self,
        key: crate::ArtifactKey,
        artifact_digest: Digest,
    ) -> Result<bool, ClientError> {
        let response = self.request(&RejectRequest {
            key,
            artifact_digest,
        })?;
        decode_response::<RejectResponse>(response).map(|response| response.removed)
    }

    fn request<M: MessagePayload>(&mut self, message: &M) -> Result<Frame, ClientError> {
        let request_id = self.allocate_request_id();
        let frame = message.to_frame(request_id)?;
        let result = match self.stream.as_mut() {
            Some(stream) => frame
                .write_to(stream)
                .and_then(|()| Frame::read_from(stream)),
            None => return Err(ClientError::Disconnected),
        };
        let response = match result {
            Ok(response) => response,
            Err(error) => {
                self.disconnect();
                return Err(ClientError::Protocol(error));
            }
        };
        if response.header.request_id != request_id {
            let actual = response.header.request_id;
            self.disconnect();
            return Err(ClientError::RequestIdMismatch {
                expected: request_id,
                actual,
            });
        }
        Ok(response)
    }

    fn allocate_request_id(&mut self) -> u64 {
        let request_id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1).max(1);
        request_id
    }
}

#[cfg(all(feature = "std", unix))]
impl CacheClient<std::os::unix::net::UnixStream> {
    pub fn connect(
        path: impl AsRef<std::path::Path>,
        namespace: Digest,
    ) -> Result<Self, ClientError> {
        Self::connect_transport(std::os::unix::net::UnixStream::connect(path)?, namespace)
    }

    #[must_use]
    pub fn connect_if_available(
        path: impl AsRef<std::path::Path>,
        namespace: Digest,
    ) -> Option<Self> {
        Self::connect(path, namespace).ok()
    }
}

#[cfg(all(feature = "std", windows))]
impl CacheClient<std::fs::File> {
    pub fn connect_named_pipe(
        path: impl AsRef<std::path::Path>,
        namespace: Digest,
    ) -> Result<Self, ClientError> {
        let stream = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)?;
        Self::connect_transport(stream, namespace)
    }

    #[must_use]
    pub fn connect_named_pipe_if_available(
        path: impl AsRef<std::path::Path>,
        namespace: Digest,
    ) -> Option<Self> {
        Self::connect_named_pipe(path, namespace).ok()
    }
}

fn decode_response<M: MessagePayload>(response: Frame) -> Result<M, ClientError> {
    if response.header.kind == M::KIND {
        return M::decode(&response.payload).map_err(ClientError::Protocol);
    }
    if response.header.kind == MessageKind::Error {
        return Err(decode_service_error(response)?);
    }
    Err(ClientError::UnexpectedResponse(response.header.kind))
}

fn decode_service_error(response: Frame) -> Result<ClientError, ClientError> {
    Ok(ClientError::Service(ErrorResponse::decode(
        &response.payload,
    )?))
}
