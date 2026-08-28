use alloc::{boxed::Box, vec::Vec};
use core::{fmt, time::Duration};

#[cfg(feature = "std")]
use std::io;

use crate::{
    AbortRequest, AbortResponse, AcquireRequest, ArchiveResponse, ArtifactKey, CacheRead,
    CacheWrite, Digest, ErrorResponse, Frame, HelloRequest, HelloResponse, LeaseResponse,
    MessageKind, MessagePayload, PendingResponse, ProtocolError, PublishRequest, RejectRequest,
    RejectResponse, StatsRequest, StatsResponse, StoredResponse,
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
            Self::Service(error) => {
                write!(
                    f,
                    "cache service rejected request {:?}: {}",
                    error.code, error.message
                )
            }
            Self::UnexpectedResponse(kind) => {
                write!(f, "cache service returned unexpected response {kind:?}")
            }
            Self::RequestIdMismatch { expected, actual } => write!(
                f,
                "cache response request ID mismatch: expected {expected}, got {actual}"
            ),
            Self::ArtifactDigestMismatch => {
                f.write_str("cache service returned an artifact with the wrong digest")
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

pub enum AcquireResult<'a, S: CacheRead + CacheWrite> {
    Archive(ArchiveResponse),
    Lease(CacheLease<'a, S>),
    Pending { retry_after: Duration },
}

pub enum OwnedAcquireResult<S: CacheRead + CacheWrite> {
    Archive {
        archive: ArchiveResponse,
        client: CacheClient<S>,
    },
    Lease(OwnedCacheLease<S>),
    Pending {
        retry_after: Duration,
        client: CacheClient<S>,
    },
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

    pub fn acquire(
        &mut self,
        key: ArtifactKey,
        wait: Duration,
    ) -> Result<AcquireResult<'_, S>, ClientError> {
        let wait_ms = u32::try_from(wait.as_millis()).unwrap_or(u32::MAX);
        let response = self.request(&AcquireRequest { key, wait_ms })?;
        match response.header.kind {
            MessageKind::Archive => Ok(AcquireResult::Archive(ArchiveResponse::decode(
                &response.payload,
            )?)),
            MessageKind::Lease => {
                let lease = LeaseResponse::decode(&response.payload)?;
                Ok(AcquireResult::Lease(CacheLease {
                    client: self,
                    key: Box::new(key),
                    token: lease.lease,
                    ttl: Duration::from_millis(u64::from(lease.ttl_ms)),
                    active: true,
                }))
            }
            MessageKind::Pending => {
                let pending = PendingResponse::decode(&response.payload)?;
                Ok(AcquireResult::Pending {
                    retry_after: Duration::from_millis(u64::from(pending.retry_after_ms)),
                })
            }
            MessageKind::Error => Err(decode_service_error(response)?),
            kind => Err(ClientError::UnexpectedResponse(kind)),
        }
    }

    pub fn acquire_owned(
        mut self,
        key: ArtifactKey,
        wait: Duration,
    ) -> Result<OwnedAcquireResult<S>, ClientError> {
        let wait_ms = u32::try_from(wait.as_millis()).unwrap_or(u32::MAX);
        let response = self.request(&AcquireRequest { key, wait_ms })?;
        match response.header.kind {
            MessageKind::Archive => Ok(OwnedAcquireResult::Archive {
                archive: ArchiveResponse::decode(&response.payload)?,
                client: self,
            }),
            MessageKind::Lease => {
                let lease = LeaseResponse::decode(&response.payload)?;
                Ok(OwnedAcquireResult::Lease(OwnedCacheLease {
                    client: self,
                    key: Box::new(key),
                    token: lease.lease,
                    ttl: Duration::from_millis(u64::from(lease.ttl_ms)),
                }))
            }
            MessageKind::Pending => {
                let pending = PendingResponse::decode(&response.payload)?;
                Ok(OwnedAcquireResult::Pending {
                    retry_after: Duration::from_millis(u64::from(pending.retry_after_ms)),
                    client: self,
                })
            }
            MessageKind::Error => Err(decode_service_error(response)?),
            kind => Err(ClientError::UnexpectedResponse(kind)),
        }
    }

    pub fn stats(&mut self) -> Result<StatsResponse, ClientError> {
        let response = self.request(&StatsRequest)?;
        decode_response(response)
    }

    pub fn reject(
        &mut self,
        key: ArtifactKey,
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
        self.next_request_id = self.next_request_id.wrapping_add(1);
        if self.next_request_id == 0 {
            self.next_request_id = 1;
        }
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

pub struct CacheLease<'a, S: CacheRead + CacheWrite> {
    client: &'a mut CacheClient<S>,
    key: Box<ArtifactKey>,
    token: [u8; 16],
    ttl: Duration,
    active: bool,
}

impl<S: CacheRead + CacheWrite> CacheLease<'_, S> {
    #[must_use]
    pub fn key(&self) -> Digest {
        self.key.digest()
    }

    #[must_use]
    pub const fn ttl(&self) -> Duration {
        self.ttl
    }

    pub fn publish(mut self, artifact: Vec<u8>) -> Result<StoredResponse, ClientError> {
        let artifact_digest = Digest::hash(&artifact);
        let artifact_len = artifact.len() as u64;
        let response = self.client.request(&PublishRequest {
            key: *self.key,
            lease: self.token,
            artifact_digest,
            artifact,
        })?;
        let stored = decode_response::<StoredResponse>(response)?;
        if stored.artifact_digest != artifact_digest || stored.artifact_len != artifact_len {
            return Err(ClientError::ArtifactDigestMismatch);
        }
        self.active = false;
        Ok(stored)
    }

    pub fn abort(mut self) -> Result<(), ClientError> {
        let response = self.client.request(&AbortRequest {
            key: self.key.digest(),
            lease: self.token,
        })?;
        decode_response::<AbortResponse>(response)?;
        self.active = false;
        Ok(())
    }
}

impl<S: CacheRead + CacheWrite> Drop for CacheLease<'_, S> {
    fn drop(&mut self) {
        if self.active {
            self.client.disconnect();
        }
    }
}

pub struct OwnedCacheLease<S: CacheRead + CacheWrite> {
    client: CacheClient<S>,
    key: Box<ArtifactKey>,
    token: [u8; 16],
    ttl: Duration,
}

impl<S: CacheRead + CacheWrite> OwnedCacheLease<S> {
    #[must_use]
    pub fn key(&self) -> Digest {
        self.key.digest()
    }

    #[must_use]
    pub const fn ttl(&self) -> Duration {
        self.ttl
    }

    pub fn publish(self, artifact: Vec<u8>) -> Result<StoredResponse, ClientError> {
        self.publish_reusable(artifact).map(|(stored, _)| stored)
    }

    pub fn publish_reusable(
        mut self,
        artifact: Vec<u8>,
    ) -> Result<(StoredResponse, CacheClient<S>), ClientError> {
        let artifact_digest = Digest::hash(&artifact);
        let artifact_len = artifact.len() as u64;
        let response = self.client.request(&PublishRequest {
            key: *self.key,
            lease: self.token,
            artifact_digest,
            artifact,
        })?;
        let stored = decode_response::<StoredResponse>(response)?;
        if stored.artifact_digest != artifact_digest || stored.artifact_len != artifact_len {
            return Err(ClientError::ArtifactDigestMismatch);
        }
        Ok((stored, self.client))
    }

    pub fn abort(mut self) -> Result<(), ClientError> {
        let response = self.client.request(&AbortRequest {
            key: self.key.digest(),
            lease: self.token,
        })?;
        decode_response::<AbortResponse>(response).map(|_| ())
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

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::{
        Aarch64Artifact, ArchiveAccess, CacheService, GuestCodeRange, ImageArchive, ServiceConfig,
        VerifiedArtifact,
    };
    use std::ffi::OsString;
    use std::fs;
    use std::os::unix::ffi::OsStringExt;
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::thread;

    static TEST_SEQUENCE: AtomicU64 = AtomicU64::new(0);

    fn must<T, E: fmt::Debug>(result: Result<T, E>, context: &str) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("{context}: {error:?}"),
        }
    }

    fn artifact(key: ArtifactKey, byte: u8) -> Vec<u8> {
        let backend = must(
            Aarch64Artifact {
                code_words: vec![0xd65f_03c0],
                relocations: Vec::new(),
                metadata: vec![byte],
            }
            .encode(),
            "backend artifact failed",
        );
        must(
            VerifiedArtifact {
                guest_code: vec![GuestCodeRange {
                    rva: key.entry_rva,
                    bytes: vec![byte],
                }],
                backend,
            }
            .encode(),
            "verified artifact failed",
        )
    }

    fn archive_contains(response: &ArchiveResponse, key: ArtifactKey, artifact: &[u8]) -> bool {
        if response.access != ArchiveAccess::File || response.image != key.image {
            return false;
        }
        let path = std::path::PathBuf::from(OsString::from_vec(response.location.clone()));
        let Ok(bytes) = fs::read(path) else {
            return false;
        };
        bytes.len() as u64 == response.archive_len
            && Digest::hash(&bytes) == response.archive_digest
            && ImageArchive::parse(&bytes)
                .ok()
                .and_then(|archive| archive.find(key.digest()))
                .is_some_and(|entry| entry.artifact_digest() == Digest::hash(artifact))
    }

    fn service(name: &str) -> (Arc<CacheService>, std::path::PathBuf) {
        let root = std::env::temp_dir().join(format!(
            "cross86-client-{name}-{}-{}",
            std::process::id(),
            TEST_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        let service = must(
            CacheService::new(ServiceConfig::new(&root)),
            "service setup failed",
        );
        (Arc::new(service), root)
    }

    fn client(
        service: &Arc<CacheService>,
        namespace: Digest,
    ) -> (CacheClient<UnixStream>, thread::JoinHandle<()>) {
        let (client, mut server) = must(UnixStream::pair(), "UnixStream pair failed");
        let service = Arc::clone(service);
        let join = thread::spawn(move || {
            must(
                service.serve_connection(&mut server),
                "cache connection failed",
            );
        });
        (
            must(
                CacheClient::connect_transport(client, namespace),
                "client handshake failed",
            ),
            join,
        )
    }

    #[test]
    fn publishes_then_hits_through_client_api() {
        let (service, root) = service("publish");
        let key = crate::key::test_artifact_key(b"namespace", b"key");
        let namespace = key.namespace.digest();
        let artifact = artifact(key, 1);

        let (mut producer, producer_join) = client(&service, namespace);
        let lease = match must(
            producer.acquire(key, Duration::ZERO),
            "producer acquire failed",
        ) {
            AcquireResult::Lease(lease) => lease,
            _ => panic!("producer did not receive lease"),
        };
        must(lease.publish(artifact.clone()), "publish failed");
        thread::sleep(Duration::from_millis(60));
        producer.disconnect();
        drop(producer);
        assert!(producer_join.join().is_ok(), "producer thread panicked");

        let (mut consumer, consumer_join) = client(&service, namespace);
        match must(
            consumer.acquire(key, Duration::ZERO),
            "consumer acquire failed",
        ) {
            AcquireResult::Archive(response) => {
                assert!(archive_contains(&response, key, &artifact));
            }
            _ => panic!("consumer did not receive hit"),
        }
        consumer.disconnect();
        drop(consumer);
        assert!(consumer_join.join().is_ok(), "consumer thread panicked");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn reject_removes_only_the_observed_artifact_digest() {
        let (service, root) = service("reject");
        let key = crate::key::test_artifact_key(b"namespace", b"key");
        let namespace = key.namespace.digest();
        let artifact = artifact(key, 2);
        let artifact_digest = Digest::hash(&artifact);

        let (mut client, join) = client(&service, namespace);
        let lease = match must(client.acquire(key, Duration::ZERO), "acquire failed") {
            AcquireResult::Lease(lease) => lease,
            _ => panic!("client did not receive lease"),
        };
        must(lease.publish(artifact), "publish failed");
        thread::sleep(Duration::from_millis(60));

        assert!(!must(
            client.reject(key, Digest::hash(b"different artifact")),
            "wrong-digest reject failed"
        ));
        assert!(matches!(
            must(
                client.acquire(key, Duration::ZERO),
                "hit after wrong reject failed"
            ),
            AcquireResult::Archive(_)
        ));
        assert!(must(
            client.reject(key, artifact_digest),
            "matching reject failed"
        ));
        let lease = match must(
            client.acquire(key, Duration::ZERO),
            "acquire after matching reject failed",
        ) {
            AcquireResult::Lease(lease) => lease,
            _ => panic!("matching reject did not make the key leasable"),
        };
        drop(lease);
        drop(client);
        assert!(join.join().is_ok(), "reject connection panicked");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn dropping_lease_disconnects_and_releases_it() {
        let (service, root) = service("drop");
        let key = crate::key::test_artifact_key(b"namespace", b"key");
        let namespace = key.namespace.digest();

        let (mut first, first_join) = client(&service, namespace);
        let first_lease = match must(first.acquire(key, Duration::ZERO), "first acquire failed") {
            AcquireResult::Lease(lease) => lease,
            _ => panic!("first client did not receive lease"),
        };
        drop(first_lease);
        assert!(!first.is_connected());
        drop(first);
        assert!(first_join.join().is_ok(), "first connection panicked");

        let (mut second, second_join) = client(&service, namespace);
        assert!(matches!(
            must(second.acquire(key, Duration::ZERO), "takeover failed"),
            AcquireResult::Lease(_)
        ));
        drop(second);
        assert!(second_join.join().is_ok(), "second connection panicked");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn decodes_archive_response_from_service() {
        let key = crate::key::test_artifact_key(b"namespace", b"key");
        let namespace = key.namespace.digest();
        let (client_stream, mut service_stream) =
            must(UnixStream::pair(), "UnixStream pair failed");
        let join = thread::spawn(move || {
            let hello = must(Frame::read_from(&mut service_stream), "hello read failed");
            must(
                HelloResponse { namespace }
                    .to_frame(hello.header.request_id)
                    .and_then(|frame| frame.write_to(&mut service_stream)),
                "hello write failed",
            );
            let acquire = must(Frame::read_from(&mut service_stream), "acquire read failed");
            must(
                ArchiveResponse {
                    access: ArchiveAccess::File,
                    image: key.image,
                    archive_digest: Digest::hash(b"archive"),
                    archive_len: 1,
                    location: b"/tmp/archive.c86i".to_vec(),
                }
                .to_frame(acquire.header.request_id)
                .and_then(|frame| frame.write_to(&mut service_stream)),
                "hit write failed",
            );
        });

        let mut client = must(
            CacheClient::connect_transport(client_stream, namespace),
            "client handshake failed",
        );
        assert!(matches!(
            client.acquire(key, Duration::ZERO),
            Ok(AcquireResult::Archive(_))
        ));
        assert!(join.join().is_ok(), "fake service thread panicked");
    }

    #[test]
    fn owned_lease_survives_acquire_scope_and_publishes() {
        let (service, root) = service("owned");
        let key = crate::key::test_artifact_key(b"namespace", b"key");
        let namespace = key.namespace.digest();
        let artifact = artifact(key, 3);

        let (producer, producer_join) = client(&service, namespace);
        let lease = match must(
            producer.acquire_owned(key, Duration::ZERO),
            "owned acquire failed",
        ) {
            OwnedAcquireResult::Lease(lease) => lease,
            _ => panic!("producer did not receive owned lease"),
        };
        let (_stored, mut producer) = must(
            lease.publish_reusable(artifact.clone()),
            "owned publish failed",
        );
        let stats = must(producer.stats(), "reused producer stats failed");
        assert_eq!(stats.stores, 1);
        thread::sleep(Duration::from_millis(60));
        drop(producer);
        assert!(producer_join.join().is_ok(), "producer thread panicked");

        let (consumer, consumer_join) = client(&service, namespace);
        match must(
            consumer.acquire_owned(key, Duration::ZERO),
            "owned hit failed",
        ) {
            OwnedAcquireResult::Archive {
                archive: response, ..
            } => assert!(archive_contains(&response, key, &artifact)),
            _ => panic!("consumer did not receive owned hit"),
        }
        assert!(consumer_join.join().is_ok(), "consumer thread panicked");
        let _ = fs::remove_dir_all(root);
    }
}
