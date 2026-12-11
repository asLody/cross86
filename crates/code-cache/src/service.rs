use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::sync::MutexGuard;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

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
const DEFAULT_DIGEST_INDEX_MAX_ENTRIES: usize = 262_144;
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
    use std::os::unix::ffi::OsStrExt;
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

    #[test]
    fn failed_async_persistence_clears_dedup_without_clobbering_newer_version() {
        let root = std::env::temp_dir().join(format!(
            "cross86-cache-fail-dedup-{}-{}",
            std::process::id(),
            TEST_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        let service = Arc::new(
            CacheService::new(
                ServiceConfig::new(&root).with_image_archive_quiet_time(Duration::ZERO),
            )
            .unwrap_or_else(|error| panic!("create cache service: {error}")),
        );
        let art_key = key(0x300);
        let namespace = art_key.namespace.digest();
        let art_bytes = artifact(art_key, 1);
        let art_digest = Digest::hash(&art_bytes);
        let log_path = service.store.image_log_path(namespace, art_key.image);
        fs::create_dir_all(&log_path)
            .unwrap_or_else(|error| panic!("block image log path with dir: {error}"));

        let (mut client, worker) = connect(&service, namespace);
        client
            .publish_batch(vec![BatchArtifact {
                key: art_key,
                artifact_digest: art_digest,
                artifact: art_bytes.clone(),
            }])
            .unwrap_or_else(|error| panic!("publish during failure: {error}"));
        service.writer.flush();
        assert_eq!(service.stats.persistence_failures.load(Ordering::Relaxed), 1);
        assert_eq!(
            lock_unpoisoned(&service.memory).digest(LeaseKey {
                namespace,
                artifact: art_key.digest(),
            }),
            None
        );

        fs::remove_dir_all(&log_path)
            .unwrap_or_else(|error| panic!("unblock image log path: {error}"));
        client
            .publish_batch(vec![BatchArtifact {
                key: art_key,
                artifact_digest: art_digest,
                artifact: art_bytes,
            }])
            .unwrap_or_else(|error| panic!("retry publish after recovery: {error}"));
        service.writer.flush();
        assert_eq!(service.stats.persisted_artifacts.load(Ordering::Relaxed), 1);
        let lookup = client
            .lookup_image(art_key.image, Digest::ZERO, 0)
            .unwrap_or_else(|error| panic!("lookup after retry: {error}"));
        assert!(matches!(lookup, ImageLookup::Archive(_)));

        let mut mem = MemoryCache::new(4096);
        let lease = LeaseKey {
            namespace,
            artifact: art_key.digest(),
        };
        let d1 = Digest::hash(b"v1");
        let d2 = Digest::hash(b"v2");
        mem.insert_in_flight(lease, d1, 64, 1);
        mem.insert_in_flight(lease, d2, 64, 2);
        mem.remove_if_generation(lease, 1);
        assert_eq!(mem.digest(lease), Some(d2));

        client.disconnect();
        drop(client);
        assert!(worker.join().is_ok());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn store_overflow_merge_preserves_newer_generation_and_byte_accounting() {
        let art_key = key(0x400);
        let lease = LeaseKey {
            namespace: art_key.namespace.digest(),
            artifact: art_key.digest(),
        };
        let old_bytes: Arc<[u8]> = Arc::from(vec![1_u8; 32].as_slice());
        let new_bytes: Arc<[u8]> = Arc::from(vec![2_u8; 48].as_slice());

        let mut overflow = StoreOverflow::default();
        assert!(overflow
            .insert(StoreArtifact {
                key: lease,
                artifact_key: Box::new(art_key),
                digest: Digest::hash(&old_bytes),
                generation: 1,
                bytes: Arc::clone(&old_bytes),
            })
            .is_none());

        let mut pending = StoreOverflow::default();
        assert!(pending
            .insert(StoreArtifact {
                key: lease,
                artifact_key: Box::new(art_key),
                digest: Digest::hash(&new_bytes),
                generation: 2,
                bytes: Arc::clone(&new_bytes),
            })
            .is_none());
        assert_eq!(pending.used_bytes, 48);

        for job in overflow.drain() {
            assert!(pending.insert(job).is_none());
        }
        assert_eq!(overflow.used_bytes, 0);
        assert_eq!(pending.used_bytes, 48);

        let kept = pending
            .drain()
            .next()
            .unwrap_or_else(|| panic!("expected newer pending entry"));
        assert_eq!(kept.generation, 2);
        assert_eq!(kept.bytes.len(), 48);
        assert_eq!(pending.used_bytes, 0);
    }

    #[test]
    fn unix_archive_lookup_does_not_return_evicted_file_path() {
        let root = std::env::temp_dir().join(format!(
            "cross86-cache-evict-{}-{}",
            std::process::id(),
            TEST_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        let mut config = ServiceConfig::new(&root).with_image_archive_quiet_time(Duration::ZERO);
        config.store.max_total_bytes = 96 * 1024;
        let service = Arc::new(
            CacheService::new(config)
                .unwrap_or_else(|error| panic!("create cache service: {error}")),
        );
        let mut key_a = key(0x100);
        key_a.image = Digest::hash(b"image-a");
        let mut key_b = key(0x200);
        key_b.image = Digest::hash(b"image-b");
        let namespace = key_a.namespace.digest();
        let art_a = artifact(key_a, 1);
        let art_b = artifact(key_b, 2);
        let (mut client, worker) = connect(&service, namespace);

        client
            .publish_batch(vec![BatchArtifact {
                key: key_a,
                artifact_digest: Digest::hash(&art_a),
                artifact: art_a.clone(),
            }])
            .unwrap_or_else(|error| panic!("publish a: {error}"));
        let first_a = match client
            .lookup_image(key_a.image, Digest::ZERO, 0)
            .unwrap_or_else(|error| panic!("lookup a: {error}"))
        {
            ImageLookup::Archive(archive) => archive,
            other => panic!("expected archive a, got {other:?}"),
        };
        let first_a_path = PathBuf::from(std::ffi::OsStr::from_bytes(&first_a.location));
        assert!(first_a_path.is_file());

        client
            .publish_batch(vec![BatchArtifact {
                key: key_b,
                artifact_digest: Digest::hash(&art_b),
                artifact: art_b,
            }])
            .unwrap_or_else(|error| panic!("publish b: {error}"));
        let _ = client
            .lookup_image(key_b.image, Digest::ZERO, 0)
            .unwrap_or_else(|error| panic!("lookup b: {error}"));
        assert!(!first_a_path.is_file());

        match client
            .lookup_image(key_a.image, Digest::ZERO, 0)
            .unwrap_or_else(|error| panic!("lookup a after eviction: {error}"))
        {
            ImageLookup::Archive(archive) => {
                let path = PathBuf::from(std::ffi::OsStr::from_bytes(&archive.location));
                assert!(path.is_file());
            }
            ImageLookup::Missing => {}
        }

        client
            .publish_batch(vec![BatchArtifact {
                key: key_a,
                artifact_digest: Digest::hash(&art_a),
                artifact: art_a,
            }])
            .unwrap_or_else(|error| panic!("republish a after eviction: {error}"));
        let republished_a = match client
            .lookup_image(key_a.image, Digest::ZERO, 0)
            .unwrap_or_else(|error| panic!("lookup republished a: {error}"))
        {
            ImageLookup::Archive(archive) => archive,
            other => panic!("expected republished archive a, got {other:?}"),
        };
        let republished_path = PathBuf::from(std::ffi::OsStr::from_bytes(&republished_a.location));
        assert!(republished_path.is_file());
        assert!(fs::File::open(&republished_path).is_ok());

        client.disconnect();
        drop(client);
        assert!(worker.join().is_ok());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn reject_immediately_stops_serving_stale_archive_within_quiet_window() {
        let root = std::env::temp_dir().join(format!(
            "cross86-cache-reject-{}-{}",
            std::process::id(),
            TEST_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        let service = Arc::new(
            CacheService::new(
                ServiceConfig::new(&root).with_image_archive_quiet_time(Duration::from_secs(60)),
            )
            .unwrap_or_else(|error| panic!("create cache service: {error}")),
        );
        let art_key = key(0x500);
        let namespace = art_key.namespace.digest();
        let art_bytes = artifact(art_key, 1);
        let art_digest = Digest::hash(&art_bytes);
        let (mut client1, worker1) = connect(&service, namespace);
        let (mut client2, worker2) = connect(&service, namespace);

        client1
            .publish_batch(vec![BatchArtifact {
                key: art_key,
                artifact_digest: art_digest,
                artifact: art_bytes,
            }])
            .unwrap_or_else(|error| panic!("publish: {error}"));
        service.writer.flush();
        let published = service
            .store
            .publish_image_archive(namespace, art_key.image)
            .unwrap_or_else(|error| panic!("publish archive: {error}"))
            .unwrap_or_else(|| panic!("expected archive"));
        let served = serve_image_archive(published)
            .unwrap_or_else(|error| panic!("serve archive: {error}"));
        let stale_digest = served.file.digest;
        lock_unpoisoned(&service.image_archives).insert(
            ImageArchiveKey {
                namespace,
                image: art_key.image,
            },
            ImageArchiveState {
                archive: Some(served),
                changed_at: None,
            },
        );

        let rejected = client1
            .reject(art_key, art_digest)
            .unwrap_or_else(|error| panic!("reject: {error}"));
        assert!(rejected);

        match client2
            .lookup_image(art_key.image, Digest::ZERO, 0)
            .unwrap_or_else(|error| panic!("lookup after reject: {error}"))
        {
            ImageLookup::Archive(archive) => {
                assert_ne!(archive.archive_digest, stale_digest);
                assert_eq!(archive.access, ArchiveAccess::LogFile);
                let path = PathBuf::from(std::ffi::OsStr::from_bytes(&archive.location));
                let log_bytes = fs::read(&path)
                    .unwrap_or_else(|error| panic!("read log: {error}"));
                let idx = crate::ImageLogIndex::parse(&log_bytes, namespace, art_key.image)
                    .unwrap_or_else(|error| panic!("parse log: {error}"));
                assert!(idx.find(art_key.digest()).is_none());
            }
            ImageLookup::Missing => {}
        }

        client1.disconnect();
        client2.disconnect();
        drop(client1);
        drop(client2);
        assert!(worker1.join().is_ok());
        assert!(worker2.join().is_ok());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn memory_dedup_index_stays_bounded_after_evictions() {
        let mut cache = MemoryCache::new(1024);
        let namespace = Digest::hash(b"ns");
        for i in 0_u64..512 {
            let lease = LeaseKey {
                namespace,
                artifact: Digest::hash(&i.to_le_bytes()),
            };
            cache.insert_in_flight(lease, Digest::hash(&(i + 1).to_le_bytes()), 128, i + 1);
            cache.mark_persisted(lease, i + 1, 1);
        }
        assert!(cache.entries.len() <= cache.max_entries);
        assert_eq!(cache.entries.len(), cache.ages.len());
        assert!(cache.tracked_bytes <= 1024);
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
    #[cfg(test)]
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DigestState {
    InFlight(u64),
    Persisted(u64),
}

#[derive(Clone, Copy, Debug)]
struct DigestEntry {
    digest: Digest,
    artifact_len: usize,
    state: DigestState,
    age: u64,
}

#[derive(Debug)]
struct MemoryCache {
    max_entries: usize,
    capacity_bytes: usize,
    tracked_bytes: usize,
    next_age: u64,
    entries: HashMap<LeaseKey, DigestEntry>,
    ages: BTreeMap<(u64, Digest, Digest), ()>,
}

impl MemoryCache {
    fn new(capacity_bytes: usize) -> Self {
        let max_entries = (capacity_bytes / 64).clamp(1, DEFAULT_DIGEST_INDEX_MAX_ENTRIES);
        Self {
            max_entries,
            capacity_bytes,
            tracked_bytes: 0,
            next_age: 1,
            entries: HashMap::new(),
            ages: BTreeMap::new(),
        }
    }

    fn insert_in_flight(
        &mut self,
        key: LeaseKey,
        digest: Digest,
        artifact_len: usize,
        generation: u64,
    ) {
        self.remove(key);
        let age = self.allocate_age();
        let entry = DigestEntry {
            digest,
            artifact_len,
            state: DigestState::InFlight(generation),
            age,
        };
        self.tracked_bytes = self.tracked_bytes.saturating_add(artifact_len);
        self.ages.insert((age, key.namespace, key.artifact), ());
        self.entries.insert(key, entry);
        while self.entries.len() > self.max_entries
            || (self.tracked_bytes > self.capacity_bytes && self.entries.len() > 1)
        {
            let Some((&(evict_age, namespace, artifact), _)) = self.ages.first_key_value() else {
                break;
            };
            let evict_key = LeaseKey {
                namespace,
                artifact,
            };
            if evict_key == key {
                break;
            }
            self.ages.remove(&(evict_age, namespace, artifact));
            if let Some(evicted) = self.entries.remove(&evict_key) {
                self.tracked_bytes = self.tracked_bytes.saturating_sub(evicted.artifact_len);
            }
        }
    }

    fn mark_persisted(&mut self, key: LeaseKey, generation: u64, log_generation: u64) {
        if let Some(entry) = self.entries.get_mut(&key)
            && entry.state == DigestState::InFlight(generation)
        {
            entry.state = DigestState::Persisted(log_generation);
        }
    }

    fn remove(&mut self, key: LeaseKey) {
        if let Some(entry) = self.entries.remove(&key) {
            self.tracked_bytes = self.tracked_bytes.saturating_sub(entry.artifact_len);
            self.ages.remove(&(entry.age, key.namespace, key.artifact));
        }
    }

    fn remove_if_generation(&mut self, key: LeaseKey, generation: u64) {
        if self
            .entries
            .get(&key)
            .is_some_and(|entry| entry.state == DigestState::InFlight(generation))
        {
            self.remove(key);
        }
    }

    fn remove_if_digest(&mut self, key: LeaseKey, digest: Digest) -> bool {
        if self.entries.get(&key).map(|entry| entry.digest) != Some(digest) {
            return false;
        }
        self.remove(key);
        true
    }

    fn digest(&self, key: LeaseKey) -> Option<Digest> {
        self.entries.get(&key).map(|entry| entry.digest)
    }

    fn entry_state(&self, key: LeaseKey) -> Option<(Digest, DigestState)> {
        self.entries.get(&key).map(|entry| (entry.digest, entry.state))
    }

    fn allocate_age(&mut self) -> u64 {
        let age = self.next_age;
        self.next_age = self.next_age.wrapping_add(1).max(1);
        age
    }
}

enum StoreJob {
    Artifact(StoreArtifact),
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
    jobs: HashMap<LeaseKey, StoreArtifact>,
    used_bytes: usize,
}

impl StoreOverflow {
    fn insert(&mut self, artifact: StoreArtifact) -> Option<StoreArtifact> {
        let slot = self.jobs.entry(artifact.key);
        let replaced_bytes = match &slot {
            Entry::Occupied(entry) if entry.get().generation >= artifact.generation => return None,
            Entry::Occupied(entry) => entry.get().bytes.len(),
            Entry::Vacant(_) => 0,
        };
        let byte_len = artifact.bytes.len();
        let Some(projected) = self
            .used_bytes
            .checked_sub(replaced_bytes)
            .and_then(|used| used.checked_add(byte_len))
        else {
            return Some(artifact);
        };
        if projected > STORE_OVERFLOW_CAPACITY_BYTES {
            return Some(artifact);
        }
        self.used_bytes = projected;
        slot.insert_entry(artifact);
        None
    }

    fn drain(&mut self) -> impl Iterator<Item = StoreArtifact> + '_ {
        self.used_bytes = 0;
        self.jobs.drain().map(|(_, job)| job)
    }

    fn group_by_image(&mut self) -> HashMap<ImageArchiveKey, Vec<StoreArtifact>> {
        let mut images = HashMap::<_, Vec<_>>::new();
        for job in self.drain() {
            images
                .entry(ImageArchiveKey {
                    namespace: job.key.namespace,
                    image: job.artifact_key.image,
                })
                .or_default()
                .push(job);
        }
        images
    }
}

struct StoreWriter {
    sender: Option<SyncSender<StoreJob>>,
    overflow: Arc<Mutex<StoreOverflow>>,
    versions: Arc<Mutex<StoreVersions>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl StoreWriter {
    fn new(
        store: Arc<ArtifactStore>,
        stats: Arc<ServiceStats>,
        locks: Arc<[Mutex<()>]>,
        memory: Arc<Mutex<MemoryCache>>,
    ) -> Self {
        let (sender, receiver) = mpsc::sync_channel(STORE_QUEUE_DEPTH);
        let overflow = Arc::new(Mutex::new(StoreOverflow::default()));
        let versions = Arc::new(Mutex::new(StoreVersions::default()));
        let worker_overflow = Arc::clone(&overflow);
        let worker_locks = Arc::clone(&locks);
        let worker_versions = Arc::clone(&versions);
        let worker_memory = Arc::clone(&memory);
        let worker = thread::Builder::new()
            .name("cross86-cache-writer".to_owned())
            .spawn(move || {
                let persistence = StorePersistence {
                    store: &store,
                    stats: &stats,
                    locks: &worker_locks,
                    versions: &worker_versions,
                    memory: &worker_memory,
                };
                let mut pending = StoreOverflow::default();
                while let Ok(job) = receiver.recv() {
                    let mut completed = Vec::new();
                    match job {
                        StoreJob::Artifact(artifact) => {
                            queue_store_job(&persistence, &mut pending, artifact);
                        }
                        StoreJob::Flush(done) => completed.push(done),
                    }
                    while let Ok(job) = receiver.try_recv() {
                        match job {
                            StoreJob::Artifact(artifact) => {
                                queue_store_job(&persistence, &mut pending, artifact);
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

    fn enqueue(&self, artifact: StoreArtifact) -> bool {
        let Some(sender) = self.sender.as_ref() else {
            return false;
        };
        match sender.try_send(StoreJob::Artifact(artifact)) {
            Ok(()) => true,
            Err(mpsc::TrySendError::Full(StoreJob::Artifact(artifact))) => self
                .overflow
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(artifact)
                .is_none(),
            Err(mpsc::TrySendError::Full(StoreJob::Flush(_))) => false,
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
    memory: &'a Mutex<MemoryCache>,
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
        let log_generation = stored.ok();
        let counter = if log_generation.is_some() {
            &self.stats.persisted_artifacts
        } else {
            &self.stats.persistence_failures
        };
        counter.fetch_add(accepted.len() as u64, Ordering::Relaxed);
        let mut memory = lock_unpoisoned(self.memory);
        let mut versions = self
            .versions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for job in accepted {
            if let Some(log_gen) = log_generation {
                memory.mark_persisted(job.key, job.generation, log_gen);
            } else {
                memory.remove_if_generation(job.key, job.generation);
            }
            versions.finish(job.key, job.generation);
        }
    }
}

fn queue_store_job(
    persistence: &StorePersistence<'_>,
    pending: &mut StoreOverflow,
    artifact: StoreArtifact,
) {
    let Some(artifact) = pending.insert(artifact) else {
        return;
    };
    persist_store_jobs(persistence, pending);
    if let Some(artifact) = pending.insert(artifact) {
        lock_unpoisoned(persistence.memory).remove_if_generation(artifact.key, artifact.generation);
        persistence
            .versions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .finish(artifact.key, artifact.generation);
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
    let batch = {
        let mut overflow = lock_unpoisoned(overflow);
        if overflow.jobs.is_empty() {
            return;
        }
        if pending.jobs.is_empty() {
            std::mem::swap(&mut *overflow, pending);
            return;
        }
        std::mem::take(&mut *overflow)
    };
    // Merging a full batch can trigger I/O. Let publishers refill the queue meanwhile.
    for job in batch.jobs.into_values() {
        queue_store_job(persistence, pending, job);
    }
}

fn persist_store_jobs(persistence: &StorePersistence<'_>, pending: &mut StoreOverflow) {
    for jobs in pending.group_by_image().into_values() {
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
    memory: Arc<Mutex<MemoryCache>>,
    image_archives: Mutex<HashMap<ImageArchiveKey, ImageArchiveState>>,
    #[cfg(windows)]
    shared_images: Mutex<HashMap<SharedImageKey, Arc<WindowsArchiveSection>>>,
    #[cfg(windows)]
    shared_image_capacity_bytes: usize,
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
        let memory = Arc::new(Mutex::new(MemoryCache::new(memory_capacity_bytes)));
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
                Arc::clone(&memory),
            ),
            store,
            memory,
            image_archives: Mutex::new(HashMap::new()),
            #[cfg(windows)]
            shared_images: Mutex::new(HashMap::new()),
            #[cfg(windows)]
            shared_image_capacity_bytes: memory_capacity_bytes,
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
            return self.shared_image_response(namespace, image, binding, generation);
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
            #[cfg(unix)]
            let available = std::fs::File::open(&archive.file.path).is_ok();
            #[cfg(not(unix))]
            let available = true;
            if available {
                self.store
                    .touch_existing(&archive.file.path, archive.file.len);
                self.stats.image_hits.fetch_add(1, Ordering::Relaxed);
                self.stats
                    .resident_image_hits
                    .fetch_add(1, Ordering::Relaxed);
                return Ok(describe_archive(image, &archive));
            }
            let mut archives = lock_unpoisoned(&self.image_archives);
            if let Some(entry) = archives.get_mut(&archive_key)
                && entry
                    .archive
                    .as_ref()
                    .is_some_and(|current| current.file.path == archive.file.path)
            {
                entry.archive = None;
            }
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
            return self.shared_image_response(namespace, image, binding, generation);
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
    ) -> Result<Option<ArchiveResponse>, StoreError> {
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
                let bytes = crate::shared_image_bytes_for_generation(generation);
                let used = images.values().map(|section| section.len()).sum::<usize>();
                if bytes > self.shared_image_capacity_bytes.saturating_sub(used) {
                    return Ok(None);
                }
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
        Ok(Some(ArchiveResponse {
            access: ArchiveAccess::SharedSection,
            generation,
            image,
            archive_digest: binding,
            archive_len: section.len() as u64,
            location: section.name().to_vec(),
        }))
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
            let mut memory = lock_unpoisoned(&self.memory);
            if let Some((digest, state)) = memory.entry_state(key)
                && digest == request.artifact_digest
            {
                let still_available = match state {
                    DigestState::InFlight(_) => true,
                    DigestState::Persisted(saved_gen) => {
                        saved_gen != 0
                            && self
                                .store
                                .image_log_generation(namespace, request.key.image)
                                == Some(saved_gen)
                    }
                };
                if still_available {
                    return;
                }
            }
            let generation = self.writer.begin(key);
            memory.insert_in_flight(
                key,
                request.artifact_digest,
                request.artifact.len(),
                generation,
            );
            drop(memory);
            let artifact: Arc<[u8]> = Arc::from(request.artifact.as_slice());
            if !self.writer.enqueue(StoreArtifact {
                key,
                artifact_key: Box::new(request.key),
                digest: request.artifact_digest,
                generation,
                bytes: artifact,
            }) {
                self.writer.finish(key, generation);
                lock_unpoisoned(&self.memory).remove_if_generation(key, generation);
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
        lock_unpoisoned(&self.memory).remove_if_digest(key, artifact_digest);
        self.writer.invalidate(key);
        self.store
            .append_image_rejection(artifact_key, artifact_digest)?;
        let retired = {
            let mut archives = lock_unpoisoned(&self.image_archives);
            let entry = archives.entry(archive_key).or_default();
            entry.changed_at = Some(Instant::now());
            entry.archive.take()
        };
        if let Some(old) = retired {
            self.store.retire_image_archive(&old.file);
        }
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
