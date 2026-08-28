use std::collections::{BTreeMap, HashMap};
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::store::PublishedImageArchive;
#[cfg(windows)]
use crate::windows_archive::WindowsArchiveSection;
use crate::{
    AbortRequest, AbortResponse, AcquireRequest, ArchiveAccess, ArchiveResponse, ArtifactKey,
    ArtifactStore, Digest, ErrorCode, ErrorResponse, Frame, HelloRequest, HelloResponse,
    LeaseResponse, MessageKind, MessagePayload, PendingResponse, ProtocolError, PublishRequest,
    RejectRequest, RejectResponse, StatsRequest, StatsResponse, StoreConfig, StoreError,
    StoredArtifact, StoredResponse,
};

const DEFAULT_LEASE_TTL: Duration = Duration::from_secs(30);
const DEFAULT_RETRY_DELAY: Duration = Duration::from_millis(10);
const MAX_ACQUIRE_WAIT: Duration = Duration::from_secs(30);
const DEFAULT_MEMORY_CAPACITY_BYTES: usize = 256 * 1024 * 1024;
const STORE_QUEUE_DEPTH: usize = 256;
const STORE_OVERFLOW_CAPACITY_BYTES: usize = 256 * 1024 * 1024;
const STORE_LOAD_LOCK_COUNT: usize = 256;
const IMAGE_ARCHIVE_LOCK_COUNT: usize = 64;
const IMAGE_ARCHIVE_QUIET: Duration = Duration::from_millis(50);

#[derive(Clone, Debug)]
pub struct ServiceConfig {
    pub store: StoreConfig,
    pub lease_ttl: Duration,
    pub retry_delay: Duration,
    pub memory_capacity_bytes: usize,
}

impl ServiceConfig {
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            store: StoreConfig::new(root),
            lease_ttl: DEFAULT_LEASE_TTL,
            retry_delay: DEFAULT_RETRY_DELAY,
            memory_capacity_bytes: DEFAULT_MEMORY_CAPACITY_BYTES,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
struct LeaseKey {
    namespace: Digest,
    artifact: Digest,
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
struct ImageArchiveKey {
    namespace: Digest,
    image: Digest,
}

#[derive(Clone, Debug)]
struct ServedImageArchive {
    file: PublishedImageArchive,
    #[cfg(windows)]
    section: Arc<WindowsArchiveSection>,
}

#[derive(Copy, Clone, Debug)]
struct LeaseEntry {
    token: [u8; 16],
    expires: Instant,
    publishing: bool,
}

#[derive(Debug, Default)]
struct ServiceState {
    leases: HashMap<LeaseKey, LeaseEntry>,
}

#[derive(Clone, Debug)]
struct MemoryEntry {
    digest: Digest,
    bytes: Arc<[u8]>,
    age: u64,
}

#[derive(Debug)]
struct MemoryCache {
    capacity_bytes: usize,
    used_bytes: usize,
    next_age: u64,
    entries: HashMap<LeaseKey, MemoryEntry>,
    ages: BTreeMap<(u64, Digest, Digest), ()>,
}

impl MemoryCache {
    fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            used_bytes: 0,
            next_age: 1,
            entries: HashMap::new(),
            ages: BTreeMap::new(),
        }
    }

    fn get(&mut self, key: LeaseKey) -> Option<StoredArtifact> {
        let mut entry = self.entries.remove(&key)?;
        self.ages.remove(&(entry.age, key.namespace, key.artifact));
        entry.age = self.allocate_age();
        self.ages
            .insert((entry.age, key.namespace, key.artifact), ());
        let result = StoredArtifact {
            digest: entry.digest,
            bytes: entry.bytes.to_vec(),
        };
        self.entries.insert(key, entry);
        Some(result)
    }

    fn insert(&mut self, key: LeaseKey, digest: Digest, bytes: Arc<[u8]>) {
        self.remove(key);
        if bytes.len() > self.capacity_bytes {
            return;
        }
        let byte_len = bytes.len();
        let age = self.allocate_age();
        let entry = MemoryEntry { digest, bytes, age };
        self.used_bytes = self.used_bytes.saturating_add(byte_len);
        self.ages.insert((age, key.namespace, key.artifact), ());
        self.entries.insert(key, entry);
        while self.used_bytes > self.capacity_bytes {
            let Some((&(age, namespace, artifact), _)) = self.ages.first_key_value() else {
                break;
            };
            self.ages.remove(&(age, namespace, artifact));
            if let Some(entry) = self.entries.remove(&LeaseKey {
                namespace,
                artifact,
            }) {
                self.used_bytes = self.used_bytes.saturating_sub(entry.bytes.len());
            }
        }
    }

    fn remove(&mut self, key: LeaseKey) {
        if let Some(entry) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(entry.bytes.len());
            self.ages.remove(&(entry.age, key.namespace, key.artifact));
        }
    }

    fn remove_if_digest(&mut self, key: LeaseKey, digest: Digest) -> bool {
        if self
            .entries
            .get(&key)
            .is_none_or(|entry| entry.digest != digest)
        {
            return false;
        }
        self.remove(key);
        true
    }

    fn digest(&self, key: LeaseKey) -> Option<Digest> {
        self.entries.get(&key).map(|entry| entry.digest)
    }

    fn allocate_age(&mut self) -> u64 {
        let age = self.next_age;
        self.next_age = self.next_age.wrapping_add(1).max(1);
        age
    }
}

enum StoreJob {
    Artifact {
        namespace: Digest,
        key: Digest,
        artifact_key: Box<crate::ArtifactKey>,
        digest: Digest,
        generation: u64,
        bytes: Arc<[u8]>,
    },
    #[cfg(test)]
    Flush(mpsc::Sender<()>),
}

#[derive(Debug, Default)]
struct StoreVersions {
    next: u64,
    entries: HashMap<LeaseKey, u64>,
}

impl StoreVersions {
    fn begin(&mut self, key: LeaseKey) -> u64 {
        self.next = self.next.wrapping_add(1).max(1);
        self.entries.insert(key, self.next);
        self.next
    }

    fn current(&self, key: LeaseKey) -> Option<u64> {
        self.entries.get(&key).copied()
    }

    fn finish(&mut self, key: LeaseKey, generation: u64) {
        if self.current(key) == Some(generation) {
            self.entries.remove(&key);
        }
    }

    fn invalidate(&mut self, key: LeaseKey) {
        self.entries.remove(&key);
    }
}

#[derive(Default)]
struct StoreOverflow {
    jobs: HashMap<LeaseKey, StoreJob>,
    used_bytes: usize,
}

impl StoreOverflow {
    fn insert(&mut self, job: StoreJob) -> bool {
        let (key, byte_len) = match &job {
            StoreJob::Artifact {
                namespace,
                key,
                bytes,
                ..
            } => (
                LeaseKey {
                    namespace: *namespace,
                    artifact: *key,
                },
                bytes.len(),
            ),
            #[cfg(test)]
            StoreJob::Flush(_) => return false,
        };
        let replaced_bytes = self.jobs.get(&key).map_or(0, |existing| match existing {
            StoreJob::Artifact { bytes, .. } => bytes.len(),
            #[cfg(test)]
            StoreJob::Flush(_) => 0,
        });
        let Some(projected) = self
            .used_bytes
            .checked_sub(replaced_bytes)
            .and_then(|used| used.checked_add(byte_len))
        else {
            return false;
        };
        if projected > STORE_OVERFLOW_CAPACITY_BYTES {
            return false;
        }
        self.used_bytes = projected;
        self.jobs.insert(key, job);
        true
    }

    fn pop(&mut self) -> Option<StoreJob> {
        let key = *self.jobs.keys().next()?;
        let job = self.jobs.remove(&key)?;
        let byte_len = match &job {
            StoreJob::Artifact { bytes, .. } => bytes.len(),
            #[cfg(test)]
            StoreJob::Flush(_) => 0,
        };
        self.used_bytes = self.used_bytes.saturating_sub(byte_len);
        Some(job)
    }
}

struct StoreWriter {
    sender: Option<SyncSender<StoreJob>>,
    overflow: Arc<Mutex<StoreOverflow>>,
    versions: Arc<Mutex<StoreVersions>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl StoreWriter {
    fn new(store: Arc<ArtifactStore>, stats: Arc<ServiceStats>, locks: Arc<[Mutex<()>]>) -> Self {
        let (sender, receiver) = mpsc::sync_channel(STORE_QUEUE_DEPTH);
        let overflow = Arc::new(Mutex::new(StoreOverflow::default()));
        let versions = Arc::new(Mutex::new(StoreVersions::default()));
        let worker_overflow = Arc::clone(&overflow);
        let worker_locks = Arc::clone(&locks);
        let worker_versions = Arc::clone(&versions);
        let worker = thread::Builder::new()
            .name("cross86-cache-writer".to_owned())
            .spawn(move || {
                let persistence = StorePersistence {
                    store: &store,
                    stats: &stats,
                    locks: &worker_locks,
                    versions: &worker_versions,
                };
                while let Ok(job) = receiver.recv() {
                    match job {
                        StoreJob::Artifact {
                            namespace,
                            key,
                            artifact_key,
                            digest,
                            generation,
                            bytes,
                        } => {
                            persistence.persist(
                                LeaseKey {
                                    namespace,
                                    artifact: key,
                                },
                                artifact_key,
                                digest,
                                generation,
                                &bytes,
                            );
                        }
                        #[cfg(test)]
                        StoreJob::Flush(done) => {
                            drain_store_overflow(&persistence, &worker_overflow);
                            let _ = done.send(());
                            continue;
                        }
                    }
                    drain_store_overflow(&persistence, &worker_overflow);
                }
                drain_store_overflow(&persistence, &worker_overflow);
            })
            .ok();
        Self {
            sender: Some(sender),
            overflow,
            versions,
            worker: Mutex::new(worker),
        }
    }

    fn begin(&self, key: LeaseKey) -> u64 {
        self.versions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .begin(key)
    }

    fn finish(&self, key: LeaseKey, generation: u64) {
        self.versions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .finish(key, generation);
    }

    fn invalidate(&self, key: LeaseKey) {
        self.versions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .invalidate(key);
    }

    fn enqueue(&self, job: StoreJob) -> bool {
        let Some(sender) = self.sender.as_ref() else {
            return false;
        };
        match sender.try_send(job) {
            Ok(()) => true,
            Err(mpsc::TrySendError::Full(job)) => self
                .overflow
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(job),
            Err(mpsc::TrySendError::Disconnected(_)) => false,
        }
    }

    #[cfg(test)]
    fn flush(&self) {
        let Some(sender) = self.sender.as_ref() else {
            return;
        };
        let (done, completed) = mpsc::channel();
        if sender.send(StoreJob::Flush(done)).is_ok() {
            let _ = completed.recv();
        }
    }
}

struct StorePersistence<'a> {
    store: &'a ArtifactStore,
    stats: &'a ServiceStats,
    locks: &'a [Mutex<()>],
    versions: &'a Mutex<StoreVersions>,
}

impl StorePersistence<'_> {
    fn persist(
        &self,
        key: LeaseKey,
        artifact_key: Box<crate::ArtifactKey>,
        digest: Digest,
        generation: u64,
        bytes: &[u8],
    ) {
        let _lock = self.locks[load_lock_index(key)]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if self
            .versions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .current(key)
            != Some(generation)
        {
            self.stats
                .rejected_store_jobs
                .fetch_add(1, Ordering::Relaxed);
            return;
        }
        let stored = self.store.store_keyed(*artifact_key, digest, bytes);
        let counter = if stored.is_ok() {
            &self.stats.persisted_stores
        } else {
            &self.stats.persistence_failures
        };
        counter.fetch_add(1, Ordering::Relaxed);
        self.versions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .finish(key, generation);
    }
}

fn drain_store_overflow(persistence: &StorePersistence<'_>, overflow: &Mutex<StoreOverflow>) {
    loop {
        let job = overflow
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .pop();
        let Some(StoreJob::Artifact {
            namespace,
            key,
            artifact_key,
            digest,
            generation,
            bytes,
        }) = job
        else {
            return;
        };
        persistence.persist(
            LeaseKey {
                namespace,
                artifact: key,
            },
            artifact_key,
            digest,
            generation,
            &bytes,
        );
    }
}

impl core::fmt::Debug for StoreWriter {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StoreWriter").finish_non_exhaustive()
    }
}

impl Drop for StoreWriter {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(worker) = self
            .worker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
        {
            let _ = worker.join();
        }
    }
}

#[derive(Debug, Default)]
struct ServiceStats {
    hits: AtomicU64,
    memory_hits: AtomicU64,
    disk_hits: AtomicU64,
    misses: AtomicU64,
    leases: AtomicU64,
    waited_acquires: AtomicU64,
    wait_cycles: AtomicU64,
    pending: AtomicU64,
    stores: AtomicU64,
    persisted_stores: AtomicU64,
    persistence_failures: AtomicU64,
    store_queue_drops: AtomicU64,
    bytes: AtomicU64,
    reject_requests: AtomicU64,
    rejected_artifacts: AtomicU64,
    rejected_store_jobs: AtomicU64,
}

impl ServiceStats {
    fn snapshot(&self) -> StatsResponse {
        StatsResponse {
            hits: self.hits.load(Ordering::Relaxed),
            memory_hits: self.memory_hits.load(Ordering::Relaxed),
            disk_hits: self.disk_hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            leases: self.leases.load(Ordering::Relaxed),
            waited_acquires: self.waited_acquires.load(Ordering::Relaxed),
            wait_cycles: self.wait_cycles.load(Ordering::Relaxed),
            pending: self.pending.load(Ordering::Relaxed),
            stores: self.stores.load(Ordering::Relaxed),
            persisted_stores: self.persisted_stores.load(Ordering::Relaxed),
            persistence_failures: self.persistence_failures.load(Ordering::Relaxed),
            store_queue_drops: self.store_queue_drops.load(Ordering::Relaxed),
            bytes: self.bytes.load(Ordering::Relaxed),
            reject_requests: self.reject_requests.load(Ordering::Relaxed),
            rejected_artifacts: self.rejected_artifacts.load(Ordering::Relaxed),
            rejected_store_jobs: self.rejected_store_jobs.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug)]
enum AcquireOutcome {
    Hit(StoredArtifact),
    Lease([u8; 16]),
    Pending,
}

struct OwnedLeases<'a> {
    service: &'a CacheService,
    namespace: Digest,
    leases: Vec<(Digest, [u8; 16])>,
}

impl<'a> OwnedLeases<'a> {
    fn new(service: &'a CacheService, namespace: Digest) -> Self {
        Self {
            service,
            namespace,
            leases: Vec::new(),
        }
    }

    fn insert(&mut self, key: Digest, lease: [u8; 16]) {
        self.leases.push((key, lease));
    }

    fn remove(&mut self, key: Digest, lease: [u8; 16]) {
        self.leases
            .retain(|(owned_key, owned_lease)| *owned_key != key || *owned_lease != lease);
    }
}

impl Drop for OwnedLeases<'_> {
    fn drop(&mut self) {
        self.service.release_owned(self.namespace, &self.leases);
    }
}

#[derive(Debug)]
pub struct CacheService {
    writer: StoreWriter,
    store: Arc<ArtifactStore>,
    memory: Mutex<MemoryCache>,
    image_archives: Mutex<HashMap<ImageArchiveKey, ServedImageArchive>>,
    image_publish_times: Mutex<HashMap<ImageArchiveKey, Instant>>,
    image_archive_locks: Arc<[Mutex<()>]>,
    load_locks: Arc<[Mutex<()>]>,
    config: ServiceConfig,
    state: Mutex<ServiceState>,
    changed: Condvar,
    token_sequence: AtomicU64,
    publish_sequence: AtomicU64,
    stats: Arc<ServiceStats>,
}

impl CacheService {
    pub fn new(config: ServiceConfig) -> Result<Self, StoreError> {
        let memory_capacity_bytes = config
            .memory_capacity_bytes
            .max(config.store.max_artifact_bytes);
        let store = Arc::new(ArtifactStore::new(config.store.clone())?);
        let stats = Arc::new(ServiceStats::default());
        let load_locks: Arc<[Mutex<()>]> = (0..STORE_LOAD_LOCK_COUNT)
            .map(|_| Mutex::new(()))
            .collect::<Vec<_>>()
            .into();
        let image_archive_locks: Arc<[Mutex<()>]> = (0..IMAGE_ARCHIVE_LOCK_COUNT)
            .map(|_| Mutex::new(()))
            .collect::<Vec<_>>()
            .into();
        Ok(Self {
            writer: StoreWriter::new(
                Arc::clone(&store),
                Arc::clone(&stats),
                Arc::clone(&load_locks),
            ),
            store,
            memory: Mutex::new(MemoryCache::new(memory_capacity_bytes)),
            image_archives: Mutex::new(HashMap::new()),
            image_publish_times: Mutex::new(HashMap::new()),
            image_archive_locks,
            load_locks,
            config,
            state: Mutex::new(ServiceState::default()),
            changed: Condvar::new(),
            token_sequence: AtomicU64::new(0),
            publish_sequence: AtomicU64::new(0),
            stats,
        })
    }

    pub fn serve_connection(&self, stream: &mut (impl Read + Write)) -> Result<(), ProtocolError> {
        let hello = match Frame::read_from(stream) {
            Ok(frame) if frame.header.kind == MessageKind::Hello => frame,
            Ok(frame) => {
                self.write_error(
                    stream,
                    frame.header.request_id,
                    ErrorCode::InvalidRequest,
                    "first message must be Hello",
                )?;
                return Ok(());
            }
            Err(ProtocolError::Io(error)) if error.kind() == io::ErrorKind::UnexpectedEof => {
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        let request = match HelloRequest::decode(&hello.payload) {
            Ok(request) => request,
            Err(error) => {
                self.write_error(
                    stream,
                    hello.header.request_id,
                    ErrorCode::InvalidRequest,
                    &error.to_string(),
                )?;
                return Ok(());
            }
        };
        HelloResponse {
            namespace: request.namespace,
        }
        .to_frame(hello.header.request_id)?
        .write_to(stream)?;

        let namespace = request.namespace;
        let mut owned = OwnedLeases::new(self, namespace);
        loop {
            let frame = match Frame::read_from(stream) {
                Ok(frame) => frame,
                Err(ProtocolError::Io(error)) if error.kind() == io::ErrorKind::UnexpectedEof => {
                    break;
                }
                Err(error) => return Err(error),
            };
            match frame.header.kind {
                MessageKind::Acquire => {
                    let request = match AcquireRequest::decode(&frame.payload) {
                        Ok(request) => request,
                        Err(error) => {
                            self.write_error(
                                stream,
                                frame.header.request_id,
                                ErrorCode::InvalidRequest,
                                &error.to_string(),
                            )?;
                            continue;
                        }
                    };
                    if request.key.namespace.digest() != namespace {
                        self.write_error(
                            stream,
                            frame.header.request_id,
                            ErrorCode::UnsupportedNamespace,
                            "artifact key namespace does not match connection",
                        )?;
                        continue;
                    }
                    let key = request.key.digest();
                    match self.acquire(namespace, key, request.wait_ms) {
                        Ok(AcquireOutcome::Hit(artifact)) => {
                            match self.archive_response(request.key, &artifact) {
                                Ok(Some(response)) => response
                                    .to_frame(frame.header.request_id)?
                                    .write_to(stream)?,
                                Ok(None) => PendingResponse {
                                    retry_after_ms: duration_ms(self.config.retry_delay),
                                }
                                .to_frame(frame.header.request_id)?
                                .write_to(stream)?,
                                Err(error) => {
                                    self.write_store_error(stream, frame.header.request_id, error)?
                                }
                            }
                        }
                        Ok(AcquireOutcome::Lease(lease)) => {
                            owned.insert(key, lease);
                            LeaseResponse {
                                lease,
                                ttl_ms: duration_ms(self.config.lease_ttl),
                            }
                            .to_frame(frame.header.request_id)?
                            .write_to(stream)?;
                        }
                        Ok(AcquireOutcome::Pending) => PendingResponse {
                            retry_after_ms: duration_ms(self.config.retry_delay),
                        }
                        .to_frame(frame.header.request_id)?
                        .write_to(stream)?,
                        Err(error) => {
                            self.write_store_error(stream, frame.header.request_id, error)?
                        }
                    }
                }
                MessageKind::Publish => {
                    let request = match PublishRequest::decode(&frame.payload) {
                        Ok(request) => request,
                        Err(error) => {
                            self.write_error(
                                stream,
                                frame.header.request_id,
                                ErrorCode::InvalidRequest,
                                &error.to_string(),
                            )?;
                            continue;
                        }
                    };
                    if request.key.namespace.digest() != namespace {
                        self.write_error(
                            stream,
                            frame.header.request_id,
                            ErrorCode::UnsupportedNamespace,
                            "artifact key namespace does not match connection",
                        )?;
                        continue;
                    }
                    match self.publish(namespace, &request) {
                        Ok(()) => {
                            owned.remove(request.key.digest(), request.lease);
                            StoredResponse {
                                artifact_digest: request.artifact_digest,
                                artifact_len: request.artifact.len() as u64,
                            }
                            .to_frame(frame.header.request_id)?
                            .write_to(stream)?;
                        }
                        Err(PublishError::LeaseMismatch) => self.write_error(
                            stream,
                            frame.header.request_id,
                            ErrorCode::LeaseMismatch,
                            "cache lease does not match",
                        )?,
                        Err(PublishError::Store(error)) => {
                            self.write_store_error(stream, frame.header.request_id, error)?
                        }
                    }
                }
                MessageKind::Abort => {
                    let request = match AbortRequest::decode(&frame.payload) {
                        Ok(request) => request,
                        Err(error) => {
                            self.write_error(
                                stream,
                                frame.header.request_id,
                                ErrorCode::InvalidRequest,
                                &error.to_string(),
                            )?;
                            continue;
                        }
                    };
                    if self.abort(namespace, request.key, request.lease) {
                        owned.remove(request.key, request.lease);
                        AbortResponse
                            .to_frame(frame.header.request_id)?
                            .write_to(stream)?;
                    } else {
                        self.write_error(
                            stream,
                            frame.header.request_id,
                            ErrorCode::LeaseMismatch,
                            "cache lease does not match",
                        )?;
                    }
                }
                MessageKind::Reject => {
                    let request = match RejectRequest::decode(&frame.payload) {
                        Ok(request) => request,
                        Err(error) => {
                            self.write_error(
                                stream,
                                frame.header.request_id,
                                ErrorCode::InvalidRequest,
                                &error.to_string(),
                            )?;
                            continue;
                        }
                    };
                    if request.key.namespace.digest() != namespace {
                        self.write_error(
                            stream,
                            frame.header.request_id,
                            ErrorCode::UnsupportedNamespace,
                            "artifact key namespace does not match connection",
                        )?;
                        continue;
                    }
                    match self.reject(namespace, request.key, request.artifact_digest) {
                        Ok(removed) => RejectResponse { removed }
                            .to_frame(frame.header.request_id)?
                            .write_to(stream)?,
                        Err(error) => {
                            self.write_store_error(stream, frame.header.request_id, error)?
                        }
                    }
                }
                MessageKind::Stats => {
                    if StatsRequest::decode(&frame.payload).is_err() {
                        self.write_error(
                            stream,
                            frame.header.request_id,
                            ErrorCode::InvalidRequest,
                            "invalid stats request",
                        )?;
                        continue;
                    }
                    self.stats
                        .snapshot()
                        .to_frame(frame.header.request_id)?
                        .write_to(stream)?;
                }
                _ => self.write_error(
                    stream,
                    frame.header.request_id,
                    ErrorCode::InvalidRequest,
                    "unexpected response message",
                )?,
            }
        }
        Ok(())
    }

    fn acquire(
        &self,
        namespace: Digest,
        artifact: Digest,
        wait_ms: u32,
    ) -> Result<AcquireOutcome, StoreError> {
        let key = LeaseKey {
            namespace,
            artifact,
        };
        let wait = Duration::from_millis(u64::from(wait_ms)).min(MAX_ACQUIRE_WAIT);
        let deadline = Instant::now() + wait;
        let mut recorded_miss = false;
        let mut waited = false;
        loop {
            let publish_sequence = self.publish_sequence.load(Ordering::Acquire);
            if let Some(hit) = self.load_cached(namespace, artifact)? {
                self.stats.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(AcquireOutcome::Hit(hit));
            }
            if !recorded_miss {
                self.stats.misses.fetch_add(1, Ordering::Relaxed);
                recorded_miss = true;
            }
            let now = Instant::now();
            let mut state = lock_unpoisoned(&self.state);
            if self.publish_sequence.load(Ordering::Acquire) != publish_sequence {
                drop(state);
                continue;
            }
            if state
                .leases
                .get(&key)
                .is_some_and(|lease| !lease.publishing && lease.expires <= now)
            {
                state.leases.remove(&key);
            }
            if let std::collections::hash_map::Entry::Vacant(entry) = state.leases.entry(key) {
                let token = self.next_token(key);
                entry.insert(LeaseEntry {
                    token,
                    expires: now + self.config.lease_ttl,
                    publishing: false,
                });
                self.stats.leases.fetch_add(1, Ordering::Relaxed);
                return Ok(AcquireOutcome::Lease(token));
            }
            if wait.is_zero() || now >= deadline {
                self.stats.pending.fetch_add(1, Ordering::Relaxed);
                return Ok(AcquireOutcome::Pending);
            }
            if !waited {
                self.stats.waited_acquires.fetch_add(1, Ordering::Relaxed);
                waited = true;
            }
            self.stats.wait_cycles.fetch_add(1, Ordering::Relaxed);
            let remaining = deadline.saturating_duration_since(now);
            let result = self.changed.wait_timeout(state, remaining);
            state = match result {
                Ok((guard, _)) => guard,
                Err(poisoned) => poisoned.into_inner().0,
            };
            drop(state);
        }
    }

    fn archive_response(
        &self,
        key: ArtifactKey,
        artifact: &StoredArtifact,
    ) -> Result<Option<ArchiveResponse>, StoreError> {
        let archive_key = ImageArchiveKey {
            namespace: key.namespace.digest(),
            image: key.image,
        };
        let _archive_lock = self.image_archive_locks[image_archive_lock_index(archive_key)]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let key_digest = key.digest();
        if let Some(archive) = lock_unpoisoned(&self.image_archives)
            .get(&archive_key)
            .filter(|archive| archive_contains(&archive.file, key_digest, artifact.digest))
            .cloned()
        {
            return Ok(describe_archive(key.image, &archive));
        }
        if lock_unpoisoned(&self.image_publish_times)
            .get(&archive_key)
            .is_some_and(|published| published.elapsed() < IMAGE_ARCHIVE_QUIET)
        {
            return Ok(None);
        }
        let mut archive = self
            .store
            .publish_image_archive(archive_key.namespace, archive_key.image)?;
        if archive
            .as_ref()
            .is_none_or(|archive| !archive_contains(archive, key_digest, artifact.digest))
        {
            self.store
                .store_keyed(key, artifact.digest, &artifact.bytes)?;
            archive = self
                .store
                .publish_image_archive(archive_key.namespace, archive_key.image)?;
        }
        let Some(archive) =
            archive.filter(|archive| archive_contains(archive, key_digest, artifact.digest))
        else {
            return Ok(None);
        };
        let archive = serve_image_archive(archive)?;
        let response = describe_archive(key.image, &archive);
        if response.is_some() {
            lock_unpoisoned(&self.image_archives).insert(archive_key, archive);
        }
        Ok(response)
    }

    fn publish(&self, namespace: Digest, request: &PublishRequest) -> Result<(), PublishError> {
        if Digest::hash(&request.artifact) != request.artifact_digest {
            return Err(PublishError::Store(StoreError::DigestMismatch));
        }
        let key_digest = request.key.digest();
        let key = LeaseKey {
            namespace,
            artifact: key_digest,
        };
        {
            let mut state = lock_unpoisoned(&self.state);
            let Some(lease) = state.leases.get_mut(&key) else {
                return Err(PublishError::LeaseMismatch);
            };
            if lease.token != request.lease
                || (!lease.publishing && lease.expires <= Instant::now())
            {
                return Err(PublishError::LeaseMismatch);
            }
            lease.publishing = true;
            lease.expires = Instant::now() + self.config.lease_ttl;
        }
        let archive_key = ImageArchiveKey {
            namespace,
            image: request.key.image,
        };
        let _archive_lock = self.image_archive_locks[image_archive_lock_index(archive_key)]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        lock_unpoisoned(&self.image_publish_times).insert(archive_key, Instant::now());
        drop(_archive_lock);

        let artifact: Arc<[u8]> = Arc::from(request.artifact.as_slice());
        {
            let _lock = self.load_locks[load_lock_index(key)]
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            self.memory
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(key, request.artifact_digest, Arc::clone(&artifact));
            let generation = self.writer.begin(key);
            self.publish_sequence.fetch_add(1, Ordering::Release);
            if !self.writer.enqueue(StoreJob::Artifact {
                namespace,
                key: key_digest,
                artifact_key: Box::new(request.key),
                digest: request.artifact_digest,
                generation,
                bytes: artifact,
            }) {
                self.writer.finish(key, generation);
                self.stats.store_queue_drops.fetch_add(1, Ordering::Relaxed);
            }
        }
        let mut state = lock_unpoisoned(&self.state);
        if state
            .leases
            .get(&key)
            .is_some_and(|lease| lease.token == request.lease)
        {
            state.leases.remove(&key);
        }
        drop(state);
        self.changed.notify_all();
        self.stats.stores.fetch_add(1, Ordering::Relaxed);
        self.stats
            .bytes
            .fetch_add(request.artifact.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn abort(&self, namespace: Digest, artifact: Digest, token: [u8; 16]) -> bool {
        let key = LeaseKey {
            namespace,
            artifact,
        };
        let mut state = lock_unpoisoned(&self.state);
        let matches = state
            .leases
            .get(&key)
            .is_some_and(|lease| lease.token == token && !lease.publishing);
        if matches {
            state.leases.remove(&key);
        }
        drop(state);
        if matches {
            self.changed.notify_all();
        }
        matches
    }

    fn reject(
        &self,
        namespace: Digest,
        artifact_key: ArtifactKey,
        artifact_digest: Digest,
    ) -> Result<bool, StoreError> {
        self.stats.reject_requests.fetch_add(1, Ordering::Relaxed);
        let artifact = artifact_key.digest();
        let key = LeaseKey {
            namespace,
            artifact,
        };
        let _lock = self.load_locks[load_lock_index(key)]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let memory_digest = self
            .memory
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .digest(key);
        if memory_digest.is_some_and(|digest| digest != artifact_digest) {
            return Ok(false);
        }
        let disk = self.store.load(namespace, artifact)?;
        if disk
            .as_ref()
            .is_some_and(|stored| stored.digest != artifact_digest)
        {
            return Ok(false);
        }
        self.memory
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove_if_digest(key, artifact_digest);
        let archive_key = ImageArchiveKey {
            namespace,
            image: artifact_key.image,
        };
        let _archive_lock = self.image_archive_locks[image_archive_lock_index(archive_key)]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        lock_unpoisoned(&self.image_archives).remove(&archive_key);
        lock_unpoisoned(&self.image_publish_times).insert(archive_key, Instant::now());
        if disk.is_some() {
            self.store.remove(namespace, artifact)?;
        }
        self.writer.invalidate(key);
        self.publish_sequence.fetch_add(1, Ordering::Release);
        self.changed.notify_all();
        self.stats
            .rejected_artifacts
            .fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    fn release_owned(&self, namespace: Digest, owned: &[(Digest, [u8; 16])]) {
        for &(key, token) in owned {
            self.abort(namespace, key, token);
        }
    }

    fn load_cached(
        &self,
        namespace: Digest,
        artifact: Digest,
    ) -> Result<Option<StoredArtifact>, StoreError> {
        let key = LeaseKey {
            namespace,
            artifact,
        };
        if let Some(hit) = self.load_memory(key) {
            self.stats.memory_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(Some(hit));
        }
        let _load_guard = self.load_locks[load_lock_index(key)]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(hit) = self.load_memory(key) {
            self.stats.memory_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(Some(hit));
        }
        match self.store.load(namespace, artifact) {
            Ok(Some(value)) => {
                self.stats.disk_hits.fetch_add(1, Ordering::Relaxed);
                self.memory
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .insert(key, value.digest, Arc::from(value.bytes.as_slice()));
                Ok(Some(value))
            }
            Ok(None) => Ok(None),
            Err(StoreError::Corrupt | StoreError::DigestMismatch) => {
                self.store.remove(namespace, artifact)?;
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    fn load_memory(&self, key: LeaseKey) -> Option<StoredArtifact> {
        self.memory
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(key)
    }

    fn next_token(&self, key: LeaseKey) -> [u8; 16] {
        let sequence = self.token_sequence.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"cross86-cache-lease-v1\0");
        hasher.update(key.namespace.as_bytes());
        hasher.update(key.artifact.as_bytes());
        hasher.update(&sequence.to_le_bytes());
        hasher.update(&nanos.to_le_bytes());
        let digest = hasher.finalize();
        let mut token = [0; 16];
        token.copy_from_slice(&digest.as_bytes()[..16]);
        token
    }

    fn write_error(
        &self,
        stream: &mut (impl Read + Write),
        request_id: u64,
        code: ErrorCode,
        message: &str,
    ) -> Result<(), ProtocolError> {
        ErrorResponse {
            code,
            message: message.to_owned(),
        }
        .to_frame(request_id)?
        .write_to(stream)
    }

    fn write_store_error(
        &self,
        stream: &mut (impl Read + Write),
        request_id: u64,
        error: StoreError,
    ) -> Result<(), ProtocolError> {
        let code = match &error {
            StoreError::DigestMismatch => ErrorCode::DigestMismatch,
            StoreError::Io(_) | StoreError::TooLarge(_) | StoreError::Corrupt => {
                ErrorCode::StoreFailure
            }
        };
        self.write_error(stream, request_id, code, &error.to_string())
    }
}

fn load_lock_index(key: LeaseKey) -> usize {
    let namespace = u64::from_le_bytes(
        key.namespace.as_bytes()[..8]
            .try_into()
            .unwrap_or_else(|_| unreachable!()),
    );
    let artifact = u64::from_le_bytes(
        key.artifact.as_bytes()[..8]
            .try_into()
            .unwrap_or_else(|_| unreachable!()),
    );
    (namespace ^ artifact) as usize & (STORE_LOAD_LOCK_COUNT - 1)
}

fn image_archive_lock_index(key: ImageArchiveKey) -> usize {
    let namespace = u64::from_le_bytes(
        key.namespace.as_bytes()[..8]
            .try_into()
            .unwrap_or_else(|_| unreachable!()),
    );
    let image = u64::from_le_bytes(
        key.image.as_bytes()[..8]
            .try_into()
            .unwrap_or_else(|_| unreachable!()),
    );
    (namespace ^ image.rotate_left(17)) as usize & (IMAGE_ARCHIVE_LOCK_COUNT - 1)
}

#[derive(Debug)]
enum PublishError {
    LeaseMismatch,
    Store(StoreError),
}

fn serve_image_archive(archive: PublishedImageArchive) -> Result<ServedImageArchive, StoreError> {
    #[cfg(windows)]
    let section = {
        let bytes = std::fs::read(&archive.path)?;
        if bytes.len() as u64 != archive.len || Digest::hash(&bytes) != archive.digest {
            return Err(StoreError::Corrupt);
        }
        Arc::new(WindowsArchiveSection::create(archive.digest, &bytes)?)
    };
    Ok(ServedImageArchive {
        file: archive,
        #[cfg(windows)]
        section,
    })
}

fn describe_archive(image: Digest, archive: &ServedImageArchive) -> Option<ArchiveResponse> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;

        Some(ArchiveResponse {
            access: ArchiveAccess::File,
            image,
            archive_digest: archive.file.digest,
            archive_len: archive.file.len,
            location: archive.file.path.as_os_str().as_bytes().to_vec(),
        })
    }
    #[cfg(windows)]
    {
        Some(ArchiveResponse {
            access: ArchiveAccess::Section,
            image,
            archive_digest: archive.file.digest,
            archive_len: archive.file.len,
            location: archive.section.name().to_vec(),
        })
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (image, archive);
        None
    }
}

fn archive_contains(archive: &PublishedImageArchive, key: Digest, artifact_digest: Digest) -> bool {
    archive
        .entries
        .binary_search_by_key(&key, |entry| entry.0)
        .is_ok_and(|index| archive.entries[index].1 == artifact_digest)
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn duration_ms(duration: Duration) -> u32 {
    u32::try_from(duration.as_millis()).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Aarch64Artifact, GuestCodeRange, ImageArchive, VerifiedArtifact};
    #[cfg(unix)]
    use std::ffi::OsString;
    use std::fs;
    #[cfg(unix)]
    use std::os::unix::ffi::OsStringExt;
    #[cfg(unix)]
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc, Barrier};
    use std::thread;

    static TEST_SEQUENCE: AtomicU64 = AtomicU64::new(0);

    fn must<T, E: std::fmt::Debug>(result: Result<T, E>, context: &str) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("{context}: {error:?}"),
        }
    }

    fn cache_artifact(key: ArtifactKey, byte: u8) -> Vec<u8> {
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

    fn service(name: &str) -> (Arc<CacheService>, PathBuf) {
        let root = std::env::temp_dir().join(format!(
            "cross86-service-{name}-{}-{}",
            std::process::id(),
            TEST_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        let mut config = ServiceConfig::new(&root);
        config.lease_ttl = Duration::from_millis(100);
        let service = match CacheService::new(config) {
            Ok(service) => Arc::new(service),
            Err(error) => panic!("service setup failed: {error}"),
        };
        (service, root)
    }

    #[test]
    fn memory_cache_evicts_least_recently_used_entries() {
        let namespace = Digest::hash(b"namespace");
        let keys = [
            LeaseKey {
                namespace,
                artifact: Digest::hash(b"first"),
            },
            LeaseKey {
                namespace,
                artifact: Digest::hash(b"second"),
            },
            LeaseKey {
                namespace,
                artifact: Digest::hash(b"third"),
            },
        ];
        let mut cache = MemoryCache::new(8);
        cache.insert(keys[0], Digest::hash(b"one!"), Arc::from(&b"one!"[..]));
        cache.insert(keys[1], Digest::hash(b"two!"), Arc::from(&b"two!"[..]));
        assert!(cache.get(keys[0]).is_some());
        cache.insert(keys[2], Digest::hash(b"tri!"), Arc::from(&b"tri!"[..]));

        assert!(cache.get(keys[0]).is_some());
        assert!(cache.get(keys[1]).is_none());
        assert!(cache.get(keys[2]).is_some());
    }

    #[test]
    fn store_overflow_coalesces_repeated_artifact_keys() {
        let artifact_key = crate::key::test_artifact_key(b"namespace", b"key");
        let namespace = artifact_key.namespace.digest();
        let key = artifact_key.digest();
        let mut overflow = StoreOverflow::default();
        for bytes in [b"old".as_slice(), b"new artifact".as_slice()] {
            assert!(overflow.insert(StoreJob::Artifact {
                namespace,
                key,
                artifact_key: Box::new(artifact_key),
                digest: Digest::hash(bytes),
                generation: 0,
                bytes: Arc::from(bytes),
            }));
        }

        assert_eq!(overflow.jobs.len(), 1);
        assert_eq!(overflow.used_bytes, b"new artifact".len());
        match overflow.pop() {
            Some(StoreJob::Artifact { bytes, .. }) => assert_eq!(&*bytes, b"new artifact"),
            #[cfg(test)]
            Some(StoreJob::Flush(_)) => panic!("overflow retained a flush job"),
            None => panic!("overflow lost the coalesced job"),
        }
        assert_eq!(overflow.used_bytes, 0);
    }

    #[test]
    fn invalidated_store_generation_cannot_recreate_rejected_artifact() {
        let (service, root) = service("rejected-store-job");
        let artifact_key = crate::key::test_artifact_key(b"namespace", b"key");
        let key = LeaseKey {
            namespace: artifact_key.namespace.digest(),
            artifact: artifact_key.digest(),
        };
        let stale = b"stale artifact";
        let stale_generation = service.writer.begin(key);
        service.writer.invalidate(key);
        let persistence = StorePersistence {
            store: &service.store,
            stats: &service.stats,
            locks: &service.load_locks,
            versions: &service.writer.versions,
        };
        persistence.persist(
            key,
            Box::new(artifact_key),
            Digest::hash(stale),
            stale_generation,
            stale,
        );
        assert!(matches!(
            service.store.load(key.namespace, key.artifact),
            Ok(None)
        ));
        assert_eq!(service.stats.rejected_store_jobs.load(Ordering::Relaxed), 1);

        let fresh = b"fresh artifact";
        let fresh_generation = service.writer.begin(key);
        persistence.persist(
            key,
            Box::new(artifact_key),
            Digest::hash(fresh),
            fresh_generation,
            fresh,
        );
        assert!(matches!(
            service.store.load(key.namespace, key.artifact),
            Ok(Some(StoredArtifact { bytes, .. })) if bytes == fresh
        ));
        assert!(
            service
                .writer
                .versions
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .entries
                .is_empty()
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn published_artifact_remains_hot_after_disk_removal() {
        let (service, root) = service("memory-hot");
        let artifact_key = crate::key::test_artifact_key(b"namespace", b"key");
        let namespace = artifact_key.namespace.digest();
        let key = artifact_key.digest();
        let artifact = b"hot artifact".to_vec();
        let lease = match service.acquire(namespace, key, 0) {
            Ok(AcquireOutcome::Lease(lease)) => lease,
            result => panic!("expected lease, got {result:?}"),
        };
        let request = PublishRequest {
            key: artifact_key,
            lease,
            artifact_digest: Digest::hash(&artifact),
            artifact: artifact.clone(),
        };
        if let Err(error) = service.publish(namespace, &request) {
            panic!("publish failed: {error:?}");
        }
        service.writer.flush();
        if let Err(error) = service.store.remove(namespace, key) {
            panic!("disk removal failed: {error}");
        }

        match service.acquire(namespace, key, 0) {
            Ok(AcquireOutcome::Hit(hit)) => assert_eq!(hit.bytes, artifact),
            result => panic!("expected memory hit, got {result:?}"),
        }
        service.writer.flush();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    fn connection(service: &Arc<CacheService>) -> (UnixStream, thread::JoinHandle<()>) {
        let (client, mut server) = must(UnixStream::pair(), "UnixStream pair failed");
        let service = Arc::clone(service);
        let join = thread::spawn(move || {
            must(
                service.serve_connection(&mut server),
                "cache connection failed",
            );
        });
        (client, join)
    }

    #[cfg(unix)]
    fn exchange<M: MessagePayload>(stream: &mut UnixStream, request_id: u64, message: &M) -> Frame {
        let frame = must(message.to_frame(request_id), "request encoding failed");
        must(frame.write_to(stream), "request write failed");
        must(Frame::read_from(stream), "response read failed")
    }

    #[cfg(unix)]
    fn handshake(stream: &mut UnixStream, namespace: Digest) {
        let response = exchange(stream, 1, &HelloRequest { namespace });
        assert_eq!(response.header.kind, MessageKind::HelloOk);
        assert_eq!(
            must(
                HelloResponse::decode(&response.payload),
                "hello response decode failed",
            )
            .namespace,
            namespace
        );
    }

    #[test]
    fn one_producer_publishes_for_waiting_consumer() {
        let (service, root) = service("waiter");
        let artifact_key = crate::key::test_artifact_key(b"namespace", b"key");
        let namespace = artifact_key.namespace.digest();
        let key = artifact_key.digest();
        let lease = match service.acquire(namespace, key, 0) {
            Ok(AcquireOutcome::Lease(lease)) => lease,
            _ => panic!("first acquire must own the lease"),
        };
        let waiter = Arc::clone(&service);
        let join = thread::spawn(move || waiter.acquire(namespace, key, 1000));
        thread::sleep(Duration::from_millis(10));
        let artifact = b"artifact".to_vec();
        let request = PublishRequest {
            key: artifact_key,
            lease,
            artifact_digest: Digest::hash(&artifact),
            artifact: artifact.clone(),
        };
        if service.publish(namespace, &request).is_err() {
            panic!("publish failed");
        }
        let outcome = match join.join() {
            Ok(Ok(outcome)) => outcome,
            _ => panic!("waiter failed"),
        };
        match outcome {
            AcquireOutcome::Hit(hit) => assert_eq!(hit.bytes, artifact),
            _ => panic!("waiter did not receive the artifact"),
        }
        service.writer.flush();
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn immediate_publish_never_grants_a_duplicate_lease() {
        const THREADS: usize = 8;
        const ROUNDS: usize = 128;

        let (service, root) = service("immediate-publish");
        let namespace = crate::key::test_artifact_key(b"namespace", b"key")
            .namespace
            .digest();
        let start = Arc::new(Barrier::new(THREADS + 1));
        let finish = Arc::new(Barrier::new(THREADS + 1));
        let lease_counts = Arc::new((0..ROUNDS).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>());
        let failures = Arc::new(AtomicUsize::new(0));
        let mut workers = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let service = Arc::clone(&service);
            let start = Arc::clone(&start);
            let finish = Arc::clone(&finish);
            let lease_counts = Arc::clone(&lease_counts);
            let failures = Arc::clone(&failures);
            workers.push(thread::spawn(move || {
                for (round, lease_count) in lease_counts.iter().enumerate() {
                    start.wait();
                    let artifact = (round as u64).to_le_bytes().to_vec();
                    let artifact_key = crate::key::test_artifact_key(b"namespace", &artifact);
                    let key = artifact_key.digest();
                    match service.acquire(namespace, key, 1000) {
                        Ok(AcquireOutcome::Hit(hit)) => {
                            if hit.bytes != artifact {
                                failures.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        Ok(AcquireOutcome::Lease(lease)) => {
                            lease_count.fetch_add(1, Ordering::Relaxed);
                            let request = PublishRequest {
                                key: artifact_key,
                                lease,
                                artifact_digest: Digest::hash(&artifact),
                                artifact,
                            };
                            if service.publish(namespace, &request).is_err() {
                                failures.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        Ok(AcquireOutcome::Pending) | Err(_) => {
                            failures.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    finish.wait();
                }
            }));
        }
        for lease_count in lease_counts.iter() {
            start.wait();
            finish.wait();
            assert_eq!(lease_count.load(Ordering::Relaxed), 1);
        }
        for worker in workers {
            assert!(worker.join().is_ok());
        }
        assert_eq!(failures.load(Ordering::Relaxed), 0);
        service.writer.flush();
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn persisted_hit_is_loaded_once_for_concurrent_waiters() {
        const THREADS: usize = 16;

        let (service, root) = service("disk-load-herd");
        let artifact_key = crate::key::test_artifact_key(b"namespace", b"key");
        let namespace = artifact_key.namespace.digest();
        let key = artifact_key.digest();
        let artifact = b"persisted artifact".to_vec();
        let digest = Digest::hash(&artifact);
        must(
            service.store.store_keyed(artifact_key, digest, &artifact),
            "persist test artifact",
        );
        let start = Arc::new(Barrier::new(THREADS));
        let mut workers = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let service = Arc::clone(&service);
            let start = Arc::clone(&start);
            let artifact = artifact.clone();
            workers.push(thread::spawn(move || {
                start.wait();
                match service.acquire(namespace, key, 0) {
                    Ok(AcquireOutcome::Hit(hit)) => hit.bytes == artifact,
                    _ => false,
                }
            }));
        }
        for worker in workers {
            assert!(matches!(worker.join(), Ok(true)));
        }
        let stats = service.stats.snapshot();
        assert_eq!(stats.hits, THREADS as u64);
        assert_eq!(stats.disk_hits, 1);
        assert_eq!(stats.memory_hits, (THREADS - 1) as u64);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn expired_lease_can_be_taken_over() {
        let (service, root) = service("expiry");
        let namespace = Digest::hash(b"namespace");
        let key = Digest::hash(b"key");
        assert!(matches!(
            service.acquire(namespace, key, 0),
            Ok(AcquireOutcome::Lease(_))
        ));
        thread::sleep(Duration::from_millis(120));
        assert!(matches!(
            service.acquire(namespace, key, 0),
            Ok(AcquireOutcome::Lease(_))
        ));
        service.writer.flush();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn protocol_publishes_then_hits_from_another_connection() {
        let (service, root) = service("protocol");
        let key = crate::key::test_artifact_key(b"namespace", b"key");
        let namespace = key.namespace.digest();
        let artifact = cache_artifact(key, 1);

        let (mut producer, producer_join) = connection(&service);
        handshake(&mut producer, namespace);
        let lease_frame = exchange(&mut producer, 2, &AcquireRequest { key, wait_ms: 0 });
        assert_eq!(lease_frame.header.kind, MessageKind::Lease);
        let lease = must(
            LeaseResponse::decode(&lease_frame.payload),
            "lease response decode failed",
        )
        .lease;
        let stored = exchange(
            &mut producer,
            3,
            &PublishRequest {
                key,
                lease,
                artifact_digest: Digest::hash(&artifact),
                artifact: artifact.clone(),
            },
        );
        assert_eq!(stored.header.kind, MessageKind::Stored);
        thread::sleep(Duration::from_millis(60));
        drop(producer);
        assert!(producer_join.join().is_ok(), "producer thread panicked");

        let (mut consumer, consumer_join) = connection(&service);
        handshake(&mut consumer, namespace);
        let archive_frame = exchange(&mut consumer, 2, &AcquireRequest { key, wait_ms: 0 });
        assert_eq!(archive_frame.header.kind, MessageKind::Archive);
        let response = must(
            ArchiveResponse::decode(&archive_frame.payload),
            "archive response decode failed",
        );
        let path = PathBuf::from(OsString::from_vec(response.location));
        let bytes = must(fs::read(path), "archive read failed");
        assert_eq!(bytes.len() as u64, response.archive_len);
        assert_eq!(Digest::hash(&bytes), response.archive_digest);
        let archive = must(ImageArchive::parse(&bytes), "archive parse failed");
        assert_eq!(
            archive
                .find(key.digest())
                .map(|entry| entry.artifact_digest()),
            Some(Digest::hash(&artifact))
        );
        drop(consumer);
        assert!(consumer_join.join().is_ok(), "consumer thread panicked");
        service.writer.flush();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn disconnect_releases_owned_lease_immediately() {
        let (service, root) = service("disconnect");
        let key = crate::key::test_artifact_key(b"namespace", b"key");
        let namespace = key.namespace.digest();

        let (mut first, first_join) = connection(&service);
        handshake(&mut first, namespace);
        let first_frame = exchange(&mut first, 2, &AcquireRequest { key, wait_ms: 0 });
        let first_lease = must(
            LeaseResponse::decode(&first_frame.payload),
            "first lease decode failed",
        )
        .lease;
        drop(first);
        assert!(first_join.join().is_ok(), "first connection panicked");

        let (mut second, second_join) = connection(&service);
        handshake(&mut second, namespace);
        let second_frame = exchange(&mut second, 2, &AcquireRequest { key, wait_ms: 0 });
        assert_eq!(second_frame.header.kind, MessageKind::Lease);
        let second_lease = must(
            LeaseResponse::decode(&second_frame.payload),
            "second lease decode failed",
        )
        .lease;
        assert_ne!(second_lease, first_lease);
        drop(second);
        assert!(second_join.join().is_ok(), "second connection panicked");
        service.writer.flush();
        let _ = fs::remove_dir_all(root);
    }
}
