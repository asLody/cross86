use std::collections::{BTreeMap, HashMap};
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::sync::MutexGuard;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(windows)]
use crate::SHARED_IMAGE_BYTES;
use crate::store::{PublishedImageArchive, PublishedImageLog};
#[cfg(windows)]
use crate::windows_archive::WindowsArchiveSection;
use crate::{
    ArchiveAccess, ArchiveResponse, ArtifactKey, ArtifactStore, Digest, ErrorCode, ErrorResponse,
    Frame, HelloRequest, HelloResponse, ImageMissingResponse, LookupImageRequest, MessageKind,
    MessagePayload, ProtocolError, PublishBatchRequest, PublishBatchResponse, RejectRequest,
    RejectResponse, StatsRequest, StatsResponse, StoreConfig, StoreError,
};

const DEFAULT_MEMORY_CAPACITY_BYTES: usize = 256 * 1024 * 1024;
const STORE_QUEUE_DEPTH: usize = 256;
const STORE_OVERFLOW_CAPACITY_BYTES: usize = 256 * 1024 * 1024;
const STORE_LOAD_LOCK_COUNT: usize = 256;
const IMAGE_ARCHIVE_LOCK_COUNT: usize = 64;
const DEFAULT_IMAGE_ARCHIVE_QUIET_TIME: Duration = Duration::from_secs(2);

#[derive(Clone, Debug)]
pub struct ServiceConfig {
    pub store: StoreConfig,
    pub memory_capacity_bytes: usize,
    image_archive_quiet_time: Duration,
}

#[cfg(all(test, unix))]
mod batch_service_tests {
    use super::*;
    use crate::{
        Aarch64Artifact, BatchArtifact, CacheClient, GuestCodeRange, ImageLookup, VerifiedArtifact,
    };
    use std::fs;
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::thread;
    use std::time::Duration;

    static TEST_SEQUENCE: AtomicU64 = AtomicU64::new(0);

    fn key(index: u64) -> ArtifactKey {
        let mut key = crate::key::test_artifact_key(b"namespace", b"entry");
        key.entry_rva = index;
        key.guest_code = Digest::hash(&index.to_le_bytes());
        key
    }

    fn artifact(key: ArtifactKey, byte: u8) -> Vec<u8> {
        let backend = Aarch64Artifact {
            code_words: vec![0xd65f_03c0],
            relocations: Vec::new(),
            metadata: vec![byte],
        }
        .encode()
        .unwrap_or_else(|error| panic!("encode backend artifact: {error}"));
        VerifiedArtifact {
            guest_code: vec![GuestCodeRange {
                rva: key.entry_rva,
                bytes: vec![byte],
            }],
            backend,
        }
        .encode()
        .unwrap_or_else(|error| panic!("encode verified artifact: {error}"))
    }

    fn connect(
        service: &Arc<CacheService>,
        namespace: Digest,
    ) -> (CacheClient<UnixStream>, thread::JoinHandle<()>) {
        let (client, mut server) =
            UnixStream::pair().unwrap_or_else(|error| panic!("create stream pair: {error}"));
        let service = Arc::clone(service);
        let worker = thread::spawn(move || {
            service
                .serve_connection(&mut server)
                .unwrap_or_else(|error| panic!("serve cache client: {error}"));
        });
        let client = CacheClient::connect_transport(client, namespace)
            .unwrap_or_else(|error| panic!("connect cache client: {error}"));
        (client, worker)
    }

    #[test]
    fn publishes_many_artifacts_in_one_request() {
        let root = std::env::temp_dir().join(format!(
            "cross86-cache-batch-{}-{}",
            std::process::id(),
            TEST_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        let service = Arc::new(
            CacheService::new(ServiceConfig::new(&root))
                .unwrap_or_else(|error| panic!("create cache service: {error}")),
        );
        let first_key = key(0x100);
        let second_key = key(0x200);
        let namespace = first_key.namespace.digest();
        let first = artifact(first_key, 1);
        let second = artifact(second_key, 2);

        let (mut producer, producer_worker) = connect(&service, namespace);
        assert_eq!(
            producer
                .lookup_image(first_key.image, Digest::ZERO, 0)
                .unwrap_or_else(|error| panic!("lookup empty image: {error}")),
            ImageLookup::Missing
        );
        let response = producer
            .publish_batch(vec![
                BatchArtifact {
                    key: first_key,
                    artifact_digest: Digest::hash(&first),
                    artifact: first,
                },
                BatchArtifact {
                    key: second_key,
                    artifact_digest: Digest::hash(&second),
                    artifact: second,
                },
            ])
            .unwrap_or_else(|error| panic!("publish artifact batch: {error}"));
        assert_eq!(response.accepted, 2);
        producer.disconnect();
        drop(producer);
        assert!(producer_worker.join().is_ok());
        assert_eq!(service.stats.published_artifacts.load(Ordering::Relaxed), 2);
        service.writer.flush();
        assert_eq!(service.stats.persisted_artifacts.load(Ordering::Relaxed), 2);
        thread::sleep(Duration::from_millis(10));

        let (mut consumer, consumer_worker) = connect(&service, namespace);
        assert!(matches!(
            consumer
                .lookup_image(first_key.image, Digest::ZERO, 0)
                .unwrap_or_else(|error| panic!("lookup populated image: {error}")),
            ImageLookup::Archive(_)
        ));
        consumer.disconnect();
        drop(consumer);
        assert!(consumer_worker.join().is_ok());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn image_archive_rebuilds_after_later_publications() {
        let root = std::env::temp_dir().join(format!(
            "cross86-cache-resident-{}-{}",
            std::process::id(),
            TEST_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        let service = Arc::new(
            CacheService::new(
                ServiceConfig::new(&root).with_image_archive_quiet_time(Duration::ZERO),
            )
            .unwrap_or_else(|error| panic!("create cache service: {error}")),
        );
        let first_key = key(0x100);
        let second_key = key(0x200);
        let namespace = first_key.namespace.digest();
        let first = artifact(first_key, 1);
        let second = artifact(second_key, 2);
        let (mut client, worker) = connect(&service, namespace);

        client
            .publish_batch(vec![BatchArtifact {
                key: first_key,
                artifact_digest: Digest::hash(&first),
                artifact: first.clone(),
            }])
            .unwrap_or_else(|error| panic!("publish first artifact: {error}"));
        let before = match client
            .lookup_image(first_key.image, Digest::ZERO, 0)
            .unwrap_or_else(|error| panic!("lookup first archive: {error}"))
        {
            ImageLookup::Archive(archive) => archive,
            other => panic!("expected first archive, got {other:?}"),
        };

        client
            .publish_batch(vec![BatchArtifact {
                key: first_key,
                artifact_digest: Digest::hash(&first),
                artifact: first,
            }])
            .unwrap_or_else(|error| panic!("publish duplicate artifact: {error}"));
        let unchanged = match client
            .lookup_image(first_key.image, Digest::ZERO, 0)
            .unwrap_or_else(|error| panic!("lookup unchanged archive: {error}"))
        {
            ImageLookup::Archive(archive) => archive,
            other => panic!("expected unchanged archive, got {other:?}"),
        };
        assert_eq!(unchanged.archive_digest, before.archive_digest);
        assert_eq!(service.stats.published_artifacts.load(Ordering::Relaxed), 1);

        client
            .publish_batch(vec![BatchArtifact {
                key: second_key,
                artifact_digest: Digest::hash(&second),
                artifact: second,
            }])
            .unwrap_or_else(|error| panic!("publish second artifact: {error}"));
        let after = match client
            .lookup_image(first_key.image, Digest::ZERO, 0)
            .unwrap_or_else(|error| panic!("lookup resident archive: {error}"))
        {
            ImageLookup::Archive(archive) => archive,
            other => panic!("expected resident archive, got {other:?}"),
        };

        assert_eq!(before.access, ArchiveAccess::File);
        assert_eq!(after.access, ArchiveAccess::File);
        assert_ne!(after.archive_digest, before.archive_digest);
        assert!(after.archive_len > before.archive_len);
        assert_ne!(after.location, before.location);
        client.disconnect();
        drop(client);
        assert!(worker.join().is_ok());
        let _ = fs::remove_dir_all(root);
    }
}

impl ServiceConfig {
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            store: StoreConfig::new(root),
            memory_capacity_bytes: DEFAULT_MEMORY_CAPACITY_BYTES,
            image_archive_quiet_time: DEFAULT_IMAGE_ARCHIVE_QUIET_TIME,
        }
    }

    #[must_use]
    pub fn with_image_archive_quiet_time(mut self, duration: Duration) -> Self {
        self.image_archive_quiet_time = duration;
        self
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

#[cfg(windows)]
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
struct SharedImageKey {
    namespace: Digest,
    image: Digest,
    binding: Digest,
    generation: u32,
}

#[derive(Clone, Debug)]
struct ServedImageArchive {
    file: PublishedImageArchive,
    #[cfg(windows)]
    section: Arc<WindowsArchiveSection>,
}

#[derive(Clone, Debug, Default)]
struct ImageArchiveState {
    archive: Option<ServedImageArchive>,
    changed_at: Option<Instant>,
}

#[derive(Clone, Debug)]
struct MemoryEntry {
    bytes: Arc<[u8]>,
    age: u64,
}

#[derive(Debug)]
struct MemoryCache {
    capacity_bytes: usize,
    used_bytes: usize,
    next_age: u64,
    entries: HashMap<LeaseKey, MemoryEntry>,
    digests: HashMap<LeaseKey, Digest>,
    ages: BTreeMap<(u64, Digest, Digest), ()>,
}

impl MemoryCache {
    fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            used_bytes: 0,
            next_age: 1,
            entries: HashMap::new(),
            digests: HashMap::new(),
            ages: BTreeMap::new(),
        }
    }

    fn insert(&mut self, key: LeaseKey, digest: Digest, bytes: Arc<[u8]>) {
        self.remove(key);
        self.digests.insert(key, digest);
        if bytes.len() > self.capacity_bytes {
            return;
        }
        let byte_len = bytes.len();
        let age = self.allocate_age();
        let entry = MemoryEntry { bytes, age };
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
        self.digests.remove(&key);
        if let Some(entry) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(entry.bytes.len());
            self.ages.remove(&(entry.age, key.namespace, key.artifact));
        }
    }

    fn remove_if_digest(&mut self, key: LeaseKey, digest: Digest) -> bool {
        if self.digests.get(&key).copied() != Some(digest) {
            return false;
        }
        self.remove(key);
        true
    }

    fn digest(&self, key: LeaseKey) -> Option<Digest> {
        self.digests.get(&key).copied()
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
    Flush(mpsc::Sender<()>),
}

struct StoreArtifact {
    key: LeaseKey,
    artifact_key: Box<crate::ArtifactKey>,
    digest: Digest,
    generation: u64,
    bytes: Arc<[u8]>,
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
    fn insert(&mut self, job: StoreJob) -> Result<(), StoreJob> {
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
            StoreJob::Flush(_) => return Err(job),
        };
        let replaced_bytes = self.jobs.get(&key).map_or(0, |existing| match existing {
            StoreJob::Artifact { bytes, .. } => bytes.len(),
            StoreJob::Flush(_) => 0,
        });
        let Some(projected) = self
            .used_bytes
            .checked_sub(replaced_bytes)
            .and_then(|used| used.checked_add(byte_len))
        else {
            return Err(job);
        };
        if projected > STORE_OVERFLOW_CAPACITY_BYTES {
            return Err(job);
        }
        self.used_bytes = projected;
        self.jobs.insert(key, job);
        Ok(())
    }

    fn pop(&mut self) -> Option<StoreJob> {
        let key = *self.jobs.keys().next()?;
        let job = self.jobs.remove(&key)?;
        let byte_len = match &job {
            StoreJob::Artifact { bytes, .. } => bytes.len(),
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
                let mut pending = StoreOverflow::default();
                while let Ok(job) = receiver.recv() {
                    let mut completed = Vec::new();
                    match job {
                        job @ StoreJob::Artifact { .. } => {
                            queue_store_job(&persistence, &mut pending, job);
                        }
                        StoreJob::Flush(done) => completed.push(done),
                    }
                    while let Ok(job) = receiver.try_recv() {
                        match job {
                            job @ StoreJob::Artifact { .. } => {
                                queue_store_job(&persistence, &mut pending, job);
                            }
                            StoreJob::Flush(done) => completed.push(done),
                        }
                    }
                    move_store_jobs(&persistence, &worker_overflow, &mut pending);
                    persist_store_jobs(&persistence, &mut pending);
                    for done in completed {
                        let _ = done.send(());
                    }
                }
                move_store_jobs(&persistence, &worker_overflow, &mut pending);
                persist_store_jobs(&persistence, &mut pending);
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
                .insert(job)
                .is_ok(),
            Err(mpsc::TrySendError::Disconnected(_)) => false,
        }
    }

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
    fn persist_group(&self, jobs: Vec<StoreArtifact>) {
        let mut lock_indices = jobs
            .iter()
            .map(|job| load_lock_index(job.key))
            .collect::<Vec<_>>();
        lock_indices.sort_unstable();
        lock_indices.dedup();
        let _guards = lock_indices
            .iter()
            .map(|index| {
                self.locks[*index]
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
            })
            .collect::<Vec<_>>();
        let mut accepted = Vec::with_capacity(jobs.len());
        for job in jobs {
            if self
                .versions
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .current(job.key)
                == Some(job.generation)
            {
                accepted.push(job);
            } else {
                self.stats
                    .rejected_store_jobs
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        let Some(first) = accepted.first() else {
            return;
        };
        let namespace = first.key.namespace;
        let image = first.artifact_key.image;
        let artifacts = accepted
            .iter()
            .map(|job| crate::store::ImageLogArtifact {
                key: *job.artifact_key,
                digest: job.digest,
                bytes: &job.bytes,
            })
            .collect::<Vec<_>>();
        let stored = self
            .store
            .append_image_artifacts(namespace, image, &artifacts);
        let counter = if stored.is_ok() {
            &self.stats.persisted_artifacts
        } else {
            &self.stats.persistence_failures
        };
        counter.fetch_add(accepted.len() as u64, Ordering::Relaxed);
        let mut versions = self
            .versions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for job in accepted {
            versions.finish(job.key, job.generation);
        }
    }
}

fn queue_store_job(persistence: &StorePersistence<'_>, pending: &mut StoreOverflow, job: StoreJob) {
    let Err(job) = pending.insert(job) else {
        return;
    };
    persist_store_jobs(persistence, pending);
    if let Err(StoreJob::Artifact {
        namespace,
        key,
        generation,
        ..
    }) = pending.insert(job)
    {
        persistence
            .versions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .finish(
                LeaseKey {
                    namespace,
                    artifact: key,
                },
                generation,
            );
        persistence
            .stats
            .queue_drops
            .fetch_add(1, Ordering::Relaxed);
    }
}

fn move_store_jobs(
    persistence: &StorePersistence<'_>,
    overflow: &Mutex<StoreOverflow>,
    pending: &mut StoreOverflow,
) {
    loop {
        let job = overflow
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .pop();
        let Some(job) = job else {
            return;
        };
        queue_store_job(persistence, pending, job);
    }
}

fn persist_store_jobs(persistence: &StorePersistence<'_>, pending: &mut StoreOverflow) {
    let mut images: HashMap<ImageArchiveKey, Vec<StoreArtifact>> = HashMap::new();
    while let Some(StoreJob::Artifact {
        namespace,
        key,
        artifact_key,
        digest,
        generation,
        bytes,
    }) = pending.pop()
    {
        images
            .entry(ImageArchiveKey {
                namespace,
                image: artifact_key.image,
            })
            .or_default()
            .push(StoreArtifact {
                key: LeaseKey {
                    namespace,
                    artifact: key,
                },
                artifact_key,
                digest,
                generation,
                bytes,
            });
    }
    for jobs in images.into_values() {
        persistence.persist_group(jobs);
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
    image_hits: AtomicU64,
    resident_image_hits: AtomicU64,
    built_image_hits: AtomicU64,
    image_misses: AtomicU64,
    publish_batches: AtomicU64,
    published_artifacts: AtomicU64,
    persisted_artifacts: AtomicU64,
    persistence_failures: AtomicU64,
    queue_drops: AtomicU64,
    artifact_bytes: AtomicU64,
    reject_requests: AtomicU64,
    rejected_artifacts: AtomicU64,
    rejected_store_jobs: AtomicU64,
}

impl ServiceStats {
    fn snapshot(&self) -> StatsResponse {
        StatsResponse {
            image_hits: self.image_hits.load(Ordering::Relaxed),
            resident_image_hits: self.resident_image_hits.load(Ordering::Relaxed),
            built_image_hits: self.built_image_hits.load(Ordering::Relaxed),
            image_misses: self.image_misses.load(Ordering::Relaxed),
            publish_batches: self.publish_batches.load(Ordering::Relaxed),
            published_artifacts: self.published_artifacts.load(Ordering::Relaxed),
            persisted_artifacts: self.persisted_artifacts.load(Ordering::Relaxed),
            persistence_failures: self.persistence_failures.load(Ordering::Relaxed),
            queue_drops: self.queue_drops.load(Ordering::Relaxed),
            artifact_bytes: self.artifact_bytes.load(Ordering::Relaxed),
            reject_requests: self.reject_requests.load(Ordering::Relaxed),
            rejected_artifacts: self.rejected_artifacts.load(Ordering::Relaxed),
            rejected_store_jobs: self.rejected_store_jobs.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug)]
pub struct CacheService {
    writer: StoreWriter,
    store: Arc<ArtifactStore>,
    memory: Mutex<MemoryCache>,
    image_archives: Mutex<HashMap<ImageArchiveKey, ImageArchiveState>>,
    #[cfg(windows)]
    shared_images: Mutex<HashMap<SharedImageKey, Arc<WindowsArchiveSection>>>,
    image_archive_locks: Arc<[Mutex<()>]>,
    image_archive_quiet_time: Duration,
    load_locks: Arc<[Mutex<()>]>,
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
            #[cfg(windows)]
            shared_images: Mutex::new(HashMap::new()),
            image_archive_locks,
            image_archive_quiet_time: config.image_archive_quiet_time,
            load_locks,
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
        loop {
            let frame = match Frame::read_from(stream) {
                Ok(frame) => frame,
                Err(ProtocolError::Io(error)) if error.kind() == io::ErrorKind::UnexpectedEof => {
                    break;
                }
                Err(error) => return Err(error),
            };
            match frame.header.kind {
                MessageKind::LookupImage => {
                    let request = match LookupImageRequest::decode(&frame.payload) {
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
                    match self.archive_response(
                        namespace,
                        request.image,
                        request.binding,
                        request.generation,
                    ) {
                        Ok(Some(response)) => response
                            .to_frame(frame.header.request_id)?
                            .write_to(stream)?,
                        Ok(None) => ImageMissingResponse
                            .to_frame(frame.header.request_id)?
                            .write_to(stream)?,
                        Err(error) => {
                            self.write_store_error(stream, frame.header.request_id, error)?
                        }
                    }
                }
                MessageKind::PublishBatch => {
                    let request = match PublishBatchRequest::decode(&frame.payload) {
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
                    if request
                        .artifacts
                        .iter()
                        .any(|artifact| artifact.key.namespace.digest() != namespace)
                    {
                        self.write_error(
                            stream,
                            frame.header.request_id,
                            ErrorCode::UnsupportedNamespace,
                            "artifact key namespace does not match connection",
                        )?;
                        continue;
                    }
                    match self.publish_batch(namespace, &request) {
                        Ok(response) => {
                            response
                                .to_frame(frame.header.request_id)?
                                .write_to(stream)?;
                        }
                        Err(error) => {
                            self.write_store_error(stream, frame.header.request_id, error)?
                        }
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

    fn archive_response(
        &self,
        namespace: Digest,
        image: Digest,
        binding: Digest,
        generation: u32,
    ) -> Result<Option<ArchiveResponse>, StoreError> {
        #[cfg(windows)]
        if binding != Digest::ZERO {
            return self
                .shared_image_response(namespace, image, binding, generation)
                .map(Some);
        }
        #[cfg(not(windows))]
        let _ = binding;
        if generation != 0 {
            return Ok(None);
        }

        let archive_key = ImageArchiveKey { namespace, image };
        let _archive_lock = self.image_archive_locks[image_archive_lock_index(archive_key)]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let state = lock_unpoisoned(&self.image_archives)
            .get(&archive_key)
            .cloned()
            .unwrap_or_default();
        #[cfg(not(windows))]
        let quiet = state
            .changed_at
            .is_none_or(|changed_at| changed_at.elapsed() >= self.image_archive_quiet_time);
        #[cfg(windows)]
        let quiet = true;
        if let Some(archive) = state
            .archive
            .filter(|_| !quiet || state.changed_at.is_none())
        {
            self.stats.image_hits.fetch_add(1, Ordering::Relaxed);
            self.stats
                .resident_image_hits
                .fetch_add(1, Ordering::Relaxed);
            return Ok(describe_archive(image, &archive));
        }

        self.writer.flush();
        #[cfg(not(windows))]
        if !quiet {
            let Some(log) = self.store.publish_image_log(namespace, image)? else {
                self.stats.image_misses.fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            };
            self.stats.image_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(describe_image_log(image, &log));
        }
        let archive = self
            .store
            .publish_image_archive(archive_key.namespace, archive_key.image)?;
        let Some(archive) = archive else {
            self.stats.image_misses.fetch_add(1, Ordering::Relaxed);
            #[cfg(windows)]
            return self
                .shared_image_response(namespace, image, binding, generation)
                .map(Some);
            #[cfg(not(windows))]
            return Ok(None);
        };
        let archive = serve_image_archive(archive)?;
        let archive_digest = archive.file.digest;
        let response = describe_archive(image, &archive);
        if response.is_some() {
            let old = lock_unpoisoned(&self.image_archives).insert(
                archive_key,
                ImageArchiveState {
                    archive: Some(archive),
                    changed_at: None,
                },
            );
            if let Some(old) = old
                .and_then(|state| state.archive)
                .filter(|old| old.file.digest != archive_digest)
            {
                self.store.retire_image_archive(&old.file);
            }
            self.stats.built_image_hits.fetch_add(1, Ordering::Relaxed);
            self.stats.image_hits.fetch_add(1, Ordering::Relaxed);
        }
        Ok(response)
    }

    #[cfg(windows)]
    fn shared_image_response(
        &self,
        namespace: Digest,
        image: Digest,
        binding: Digest,
        generation: u32,
    ) -> Result<ArchiveResponse, StoreError> {
        let key = SharedImageKey {
            namespace,
            image,
            binding,
            generation,
        };
        let path = self
            .store
            .shared_image_path(namespace, image, binding, generation);
        let section = {
            let mut images = lock_unpoisoned(&self.shared_images);
            if let Some(section) = images.get(&key) {
                Arc::clone(section)
            } else {
                let section = Arc::new(
                    WindowsArchiveSection::create_shared(
                        &path, namespace, image, binding, generation,
                    )
                    .map_err(StoreError::Io)?,
                );
                images.insert(key, Arc::clone(&section));
                section
            }
        };
        self.store.track_shared_image(&path)?;
        Ok(ArchiveResponse {
            access: ArchiveAccess::SharedSection,
            generation,
            image,
            archive_digest: binding,
            archive_len: SHARED_IMAGE_BYTES as u64,
            location: section.name().to_vec(),
        })
    }

    fn publish_batch(
        &self,
        namespace: Digest,
        request: &PublishBatchRequest,
    ) -> Result<PublishBatchResponse, StoreError> {
        let accepted = u32::try_from(request.artifacts.len()).map_err(|_| StoreError::Corrupt)?;
        let mut artifact_bytes = 0_u64;
        for artifact in &request.artifacts {
            if artifact.key.namespace.digest() != namespace
                || Digest::hash(&artifact.artifact) != artifact.artifact_digest
            {
                return Err(StoreError::DigestMismatch);
            }
            artifact_bytes = artifact_bytes.saturating_add(artifact.artifact.len() as u64);
        }
        for artifact in &request.artifacts {
            self.publish_artifact(namespace, artifact);
        }
        self.stats.publish_batches.fetch_add(1, Ordering::Relaxed);
        Ok(PublishBatchResponse {
            accepted,
            artifact_bytes,
        })
    }

    fn publish_artifact(&self, namespace: Digest, request: &crate::BatchArtifact) {
        let key_digest = request.key.digest();
        let key = LeaseKey {
            namespace,
            artifact: key_digest,
        };
        let archive_key = ImageArchiveKey {
            namespace,
            image: request.key.image,
        };
        let _archive_lock = self.image_archive_locks[image_archive_lock_index(archive_key)]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        {
            let _lock = self.load_locks[load_lock_index(key)]
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let mut memory = self
                .memory
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if memory.digest(key) == Some(request.artifact_digest) {
                return;
            }
            let artifact: Arc<[u8]> = Arc::from(request.artifact.as_slice());
            memory.insert(key, request.artifact_digest, Arc::clone(&artifact));
            drop(memory);
            let generation = self.writer.begin(key);
            if !self.writer.enqueue(StoreJob::Artifact {
                namespace,
                key: key_digest,
                artifact_key: Box::new(request.key),
                digest: request.artifact_digest,
                generation,
                bytes: artifact,
            }) {
                self.writer.finish(key, generation);
                self.memory
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .remove_if_digest(key, request.artifact_digest);
                self.stats.queue_drops.fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        lock_unpoisoned(&self.image_archives)
            .entry(archive_key)
            .or_default()
            .changed_at = Some(Instant::now());
        self.stats
            .published_artifacts
            .fetch_add(1, Ordering::Relaxed);
        self.stats
            .artifact_bytes
            .fetch_add(request.artifact.len() as u64, Ordering::Relaxed);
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
        let archive_key = ImageArchiveKey {
            namespace,
            image: artifact_key.image,
        };
        let _archive_lock = self.image_archive_locks[image_archive_lock_index(archive_key)]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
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
        lock_unpoisoned(&self.image_archives)
            .entry(archive_key)
            .or_default()
            .changed_at = Some(Instant::now());
        if disk.is_some() {
            self.store.remove(namespace, artifact)?;
        }
        self.writer.invalidate(key);
        self.store
            .append_image_rejection(artifact_key, artifact_digest)?;
        self.stats
            .rejected_artifacts
            .fetch_add(1, Ordering::Relaxed);
        Ok(true)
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
            generation: 0,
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
            generation: 0,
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

fn describe_image_log(image: Digest, log: &PublishedImageLog) -> Option<ArchiveResponse> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;

        Some(ArchiveResponse {
            access: ArchiveAccess::LogFile,
            generation: 0,
            image,
            archive_digest: log.digest,
            archive_len: log.len,
            location: log.path.as_os_str().as_bytes().to_vec(),
        })
    }
    #[cfg(not(unix))]
    {
        let _ = (image, log);
        None
    }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}
