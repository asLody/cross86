use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::ffi::CString;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::mem::offset_of;
use core::num::NonZeroU64;
use core::ops::Range;
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use code_cache::{
    ArchiveAccess, ArchiveResponse, ArtifactKey, BatchArtifact, CacheClient, CacheRead, CacheWrite,
    Digest, ImageArchive, ImageArchiveEntryLayout, ImageLogIndex, ImageLookup, PortableArtifact,
    ProtocolError, RelocationResolver,
};
use code_cache_client::{ArtifactConnector, ClientArtifactCache, ConnectorArtifact};
use runtime::artifact_cache::{ArtifactAcquire, ArtifactCache, MappedArtifact};
use runtime::code::{MappedCodeOwner, MappedCodeOwnership};
use runtime::sync::SpinMutex;

use crate::{abi, hostcalls};

const AF_UNIX: i32 = 1;
const SOCK_STREAM: i32 = 1;
const SOCK_CLOEXEC: i32 = 0x0008_0000;
const MAX_BATCH_ARTIFACTS: usize = 1024;
const MAX_BATCH_BYTES: usize = 4 * 1024 * 1024;
const MAX_PUBLICATION_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug)]
pub(crate) struct LinuxCodeCache {
    inner: ClientArtifactCache<LinuxConnector>,
}

impl LinuxCodeCache {
    pub(crate) fn new(endpoint: Vec<u8>) -> Option<Self> {
        Some(Self {
            inner: ClientArtifactCache::new(LinuxConnector::new(endpoint)?),
        })
    }

    pub(crate) fn shutdown(&self) {
        self.inner.connector().shutdown();
    }
}

impl ArtifactCache for LinuxCodeCache {
    fn is_available(&self) -> bool {
        self.inner.is_available()
    }

    fn acquire(&self, key: ArtifactKey, resolver: &dyn RelocationResolver) -> ArtifactAcquire {
        self.inner.acquire(key, resolver)
    }

    fn reject(&self, key: ArtifactKey, artifact_digest: Digest) {
        self.inner.reject(key, artifact_digest);
    }
}

#[derive(Debug)]
struct LinuxConnector {
    endpoint: Vec<u8>,
    archives: SpinMutex<BTreeMap<ArchiveMapKey, ArchiveMapEntry>>,
    logs: SpinMutex<BTreeMap<ArchiveMapKey, LogMapEntry>>,
    queried: SpinMutex<BTreeSet<ArchiveMapKey>>,
    service_usable: AtomicBool,
    publication_bytes: AtomicUsize,
    queue: SpinMutex<PublicationQueue>,
}

impl LinuxConnector {
    fn new(endpoint: Vec<u8>) -> Option<Self> {
        if endpoint.is_empty() || endpoint.len() >= UnixAddress::PATH_BYTES {
            return None;
        }
        Some(Self {
            endpoint,
            archives: SpinMutex::new(BTreeMap::new()),
            logs: SpinMutex::new(BTreeMap::new()),
            queried: SpinMutex::new(BTreeSet::new()),
            service_usable: AtomicBool::new(true),
            publication_bytes: AtomicUsize::new(0),
            queue: SpinMutex::new(PublicationQueue::default()),
        })
    }

    fn connect_client(&self, namespace: Digest) -> Option<CacheClient<LinuxStream>> {
        CacheClient::connect_transport(LinuxStream::connect(&self.endpoint)?, namespace).ok()
    }

    fn map_archive(
        &self,
        archive: &ArchiveResponse,
        key: ArtifactKey,
        resolver: &dyn RelocationResolver,
    ) -> Option<Box<dyn MappedArtifact>> {
        if archive.access != ArchiveAccess::File
            || archive.generation != 0
            || archive.image != key.image
        {
            return None;
        }
        let map_key = archive_map_key(key, resolver);
        if let Some(entry) = self.archives.lock().get(&map_key)
            && entry.digest == archive.archive_digest
        {
            return mapped_entry(Arc::clone(&entry.owner), key.digest(), resolver);
        }

        let len = usize::try_from(archive.archive_len).ok()?.max(1);
        let path = CString::new(archive.location.clone()).ok()?;
        let fd = hostcalls::open(&path, abi::O_RDONLY | abi::O_CLOEXEC, 0).ok()?;
        let stat = hostcalls::fstat(fd).ok();
        if stat.and_then(|value| u64::try_from(value.st_size).ok()) != Some(archive.archive_len) {
            hostcalls::close_quietly(fd);
            return None;
        }
        let mapping = ExecutableFileMap::map(fd, len);
        hostcalls::close_quietly(fd);
        let mapping = mapping?;
        if Digest::hash(mapping.bytes()) != archive.archive_digest {
            return None;
        }
        let (code, layouts) = {
            let parsed = ImageArchive::parse(mapping.bytes()).ok()?;
            if parsed.namespace() != key.namespace.digest() || parsed.image() != key.image {
                return None;
            }
            (parsed.code_range().ok()?, parsed.entry_layouts().ok()?)
        };
        mapping.make_executable()?;
        let entries = layouts
            .into_iter()
            .map(|layout| (layout.key(), layout))
            .collect();
        let owner = Arc::new(LinuxArchiveOwner {
            mapping,
            code,
            entries,
            relocated: SpinMutex::new(BTreeSet::new()),
        });
        self.archives.lock().insert(
            map_key,
            ArchiveMapEntry {
                digest: archive.archive_digest,
                owner: Arc::clone(&owner),
            },
        );
        mapped_entry(owner, key.digest(), resolver)
    }

    fn map_log(
        &self,
        log: &ArchiveResponse,
        key: ArtifactKey,
        resolver: &dyn RelocationResolver,
    ) -> Option<Vec<u8>> {
        if log.access != ArchiveAccess::LogFile || log.generation != 0 || log.image != key.image {
            return None;
        }
        let map_key = archive_map_key(key, resolver);
        if let Some(entry) = self.logs.lock().get(&map_key)
            && entry.digest == log.archive_digest
        {
            return log_artifact(&entry.owner, key.digest());
        }

        let len = usize::try_from(log.archive_len).ok()?.max(1);
        let path = CString::new(log.location.clone()).ok()?;
        let fd = hostcalls::open(&path, abi::O_RDONLY | abi::O_CLOEXEC, 0).ok()?;
        let stat = hostcalls::fstat(fd).ok();
        if stat
            .and_then(|value| u64::try_from(value.st_size).ok())
            .is_none_or(|size| size < log.archive_len)
        {
            hostcalls::close_quietly(fd);
            return None;
        }
        let mapping = ExecutableFileMap::map_read_only(fd, len);
        hostcalls::close_quietly(fd);
        let mapping = mapping?;
        let index = ImageLogIndex::parse(mapping.bytes(), map_key.namespace, key.image).ok()?;
        let owner = Arc::new(LinuxLogOwner { mapping, index });
        self.logs.lock().insert(
            map_key,
            LogMapEntry {
                digest: log.archive_digest,
                owner: Arc::clone(&owner),
            },
        );
        log_artifact(&owner, key.digest())
    }

    fn find_mapped(
        &self,
        key: ArtifactKey,
        resolver: &dyn RelocationResolver,
    ) -> Option<Box<dyn MappedArtifact>> {
        let owner = Arc::clone(
            &self
                .archives
                .lock()
                .get(&archive_map_key(key, resolver))?
                .owner,
        );
        mapped_entry(owner, key.digest(), resolver)
    }

    fn find_log(&self, key: ArtifactKey, resolver: &dyn RelocationResolver) -> Option<Vec<u8>> {
        let owner = Arc::clone(&self.logs.lock().get(&archive_map_key(key, resolver))?.owner);
        log_artifact(&owner, key.digest())
    }

    fn shutdown(&self) {
        let queued = self.queue.lock().take();
        if queued.is_empty() {
            return;
        }
        publish_queued(&self.endpoint, &mut BTreeMap::new(), queued);
    }
}

impl ArtifactConnector for LinuxConnector {
    fn is_available(&self) -> bool {
        self.service_usable.load(Ordering::Acquire)
    }

    fn accepts_miss(&self) -> bool {
        self.publication_bytes.load(Ordering::Acquire) < MAX_PUBLICATION_BYTES
    }

    fn find_cached(
        &self,
        key: ArtifactKey,
        resolver: &dyn RelocationResolver,
    ) -> Option<ConnectorArtifact> {
        self.find_log(key, resolver)
            .map(ConnectorArtifact::Encoded)
            .or_else(|| {
                self.find_mapped(key, resolver)
                    .map(ConnectorArtifact::Mapped)
            })
    }

    fn query_cached(
        &self,
        key: ArtifactKey,
        resolver: &dyn RelocationResolver,
    ) -> Option<ConnectorArtifact> {
        if !self.service_usable.load(Ordering::Acquire) {
            return Some(ConnectorArtifact::Unavailable);
        }
        let map_key = archive_map_key(key, resolver);
        if !self.queried.lock().insert(map_key) {
            return None;
        }
        let Some(mut client) = self.connect_client(map_key.namespace) else {
            self.service_usable.store(false, Ordering::Release);
            return Some(ConnectorArtifact::Unavailable);
        };
        match client.lookup_image(key.image, code_cache::address_binding(resolver), 0) {
            Ok(ImageLookup::Archive(archive)) => match archive.access {
                ArchiveAccess::LogFile => self
                    .map_log(&archive, key, resolver)
                    .map(ConnectorArtifact::Encoded),
                ArchiveAccess::File => self
                    .map_archive(&archive, key, resolver)
                    .map(ConnectorArtifact::Mapped),
                ArchiveAccess::Section | ArchiveAccess::SharedSection => None,
            },
            Ok(ImageLookup::Missing) => None,
            Err(_) => {
                self.service_usable.store(false, Ordering::Release);
                Some(ConnectorArtifact::Unavailable)
            }
        }
    }

    fn enqueue(&self, key: ArtifactKey, artifact: PortableArtifact) {
        let Some(len) = artifact.transport_len() else {
            return;
        };
        if self
            .publication_bytes
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                current
                    .checked_add(len)
                    .filter(|next| *next <= MAX_PUBLICATION_BYTES)
            })
            .is_err()
        {
            return;
        }
        let mut queue = self.queue.lock();
        queue.artifacts.push(QueuedArtifact {
            key,
            artifact,
            byte_len: len,
        });
        queue.bytes = queue.bytes.saturating_add(len);
        if queue.artifacts.len() < MAX_BATCH_ARTIFACTS && queue.bytes < MAX_BATCH_BYTES {
            return;
        }
        let queued = queue.take();
        drop(queue);
        publish_queued(&self.endpoint, &mut BTreeMap::new(), queued);
    }

    fn reject(&self, key: ArtifactKey, artifact_digest: Digest) {
        let map_key_namespace = key.namespace.digest();
        self.archives.lock().retain(|map_key, _| {
            map_key.namespace != map_key_namespace || map_key.image != key.image
        });
        self.logs.lock().retain(|map_key, _| {
            map_key.namespace != map_key_namespace || map_key.image != key.image
        });
        if let Some(mut client) = self.connect_client(map_key_namespace) {
            let _ = client.reject(key, artifact_digest);
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct ArchiveMapKey {
    namespace: Digest,
    image: Digest,
    image_base: u64,
    shared_code_base: u64,
}

#[derive(Debug)]
struct ArchiveMapEntry {
    digest: Digest,
    owner: Arc<LinuxArchiveOwner>,
}

#[derive(Debug)]
struct LogMapEntry {
    digest: Digest,
    owner: Arc<LinuxLogOwner>,
}

#[derive(Debug)]
struct LinuxLogOwner {
    mapping: ExecutableFileMap,
    index: ImageLogIndex,
}

#[derive(Debug)]
struct LinuxArchiveOwner {
    mapping: ExecutableFileMap,
    code: Range<usize>,
    entries: BTreeMap<Digest, ImageArchiveEntryLayout>,
    relocated: SpinMutex<BTreeSet<Digest>>,
}

impl LinuxArchiveOwner {
    fn prepare_entry(
        &self,
        key: Digest,
        resolver: &dyn RelocationResolver,
    ) -> Option<ImageArchiveEntryLayout> {
        let entry = self.entries.get(&key)?.clone();
        let mut relocated = self.relocated.lock();
        if !relocated.contains(&key) {
            entry
                .apply_relocations(unsafe { self.mapping.bytes_mut() }, resolver)
                .ok()?;
            let code = entry.code_range();
            crate::jit::sync_instruction_visibility(
                self.mapping.address() + code.start,
                code.len(),
            );
            relocated.insert(key);
        }
        Some(entry)
    }
}

unsafe impl MappedCodeOwner for LinuxArchiveOwner {
    fn base(&self) -> NonZeroU64 {
        NonZeroU64::new((self.mapping.address() + self.code.start) as u64)
            .unwrap_or_else(|| unreachable!("mapped code address is non-zero"))
    }

    fn len(&self) -> usize {
        self.code.len()
    }
}

#[derive(Debug)]
struct LinuxMappedArtifact {
    owner: Arc<LinuxArchiveOwner>,
    ownership: MappedCodeOwnership,
    entry: ImageArchiveEntryLayout,
}

impl MappedArtifact for LinuxMappedArtifact {
    fn artifact_digest(&self) -> Digest {
        self.entry.artifact_digest()
    }

    fn code_start(&self) -> NonZeroU64 {
        NonZeroU64::new((self.owner.mapping.address() + self.entry.code_range().start) as u64)
            .unwrap_or_else(|| unreachable!("mapped entry address is non-zero"))
    }

    fn code_words(&self) -> &[u32] {
        self.entry
            .code_words(self.owner.mapping.bytes())
            .unwrap_or_else(|| unreachable!("mapped code was validated"))
    }

    fn metadata(&self) -> &[u8] {
        self.entry
            .metadata(self.owner.mapping.bytes())
            .unwrap_or_else(|| unreachable!("mapped metadata was validated"))
    }

    fn visit_guest_code(&self, visitor: &mut dyn FnMut(u64, &[u8]) -> bool) -> bool {
        self.entry
            .visit_guest_code(self.owner.mapping.bytes(), visitor)
    }

    fn ownership(&self) -> MappedCodeOwnership {
        self.ownership.clone()
    }
}

#[derive(Debug)]
struct ExecutableFileMap {
    address: NonNull<u8>,
    len: usize,
}

unsafe impl Send for ExecutableFileMap {}
unsafe impl Sync for ExecutableFileMap {}

impl ExecutableFileMap {
    fn map(fd: i32, len: usize) -> Option<Self> {
        let address = hostcalls::mmap(
            ptr::null_mut(),
            len,
            abi::PROT_READ | abi::PROT_WRITE,
            abi::MAP_PRIVATE,
            fd,
            0,
        )
        .ok()?;
        Some(Self {
            address: NonNull::new(address.cast())?,
            len,
        })
    }

    fn map_read_only(fd: i32, len: usize) -> Option<Self> {
        let address = hostcalls::mmap(
            ptr::null_mut(),
            len,
            abi::PROT_READ,
            abi::MAP_PRIVATE,
            fd,
            0,
        )
        .ok()?;
        Some(Self {
            address: NonNull::new(address.cast())?,
            len,
        })
    }

    fn address(&self) -> usize {
        self.address.as_ptr() as usize
    }

    fn bytes(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.address.as_ptr(), self.len) }
    }

    unsafe fn bytes_mut(&self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.address.as_ptr(), self.len) }
    }

    fn make_executable(&self) -> Option<()> {
        // Link branches and veneers are patched in this private mapping after
        // publication. Keep it writable just like the Linux JIT code heap.
        hostcalls::mprotect(
            self.address.as_ptr().cast(),
            self.len,
            abi::PROT_READ | abi::PROT_WRITE | abi::PROT_EXEC,
        )
        .ok()
    }
}

impl Drop for ExecutableFileMap {
    fn drop(&mut self) {
        let _ = hostcalls::munmap(self.address.as_ptr().cast(), self.len);
    }
}

#[derive(Debug)]
struct QueuedArtifact {
    key: ArtifactKey,
    artifact: PortableArtifact,
    byte_len: usize,
}

#[derive(Debug, Default)]
struct PublicationQueue {
    artifacts: Vec<QueuedArtifact>,
    bytes: usize,
}

impl PublicationQueue {
    fn take(&mut self) -> Vec<QueuedArtifact> {
        self.bytes = 0;
        core::mem::take(&mut self.artifacts)
    }
}

#[derive(Debug)]
struct LinuxStream {
    fd: i32,
}

impl LinuxStream {
    fn connect(path: &[u8]) -> Option<Self> {
        let address = UnixAddress::new(path)?;
        let fd = hostcalls::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0).ok()?;
        if hostcalls::connect(fd, (&raw const address).cast(), address.encoded_len()).is_err() {
            hostcalls::close_quietly(fd);
            return None;
        }
        Some(Self { fd })
    }
}

impl Drop for LinuxStream {
    fn drop(&mut self) {
        hostcalls::close_quietly(self.fd);
    }
}

impl CacheRead for LinuxStream {
    fn read_exact(&mut self, mut bytes: &mut [u8]) -> Result<(), ProtocolError> {
        while !bytes.is_empty() {
            match hostcalls::read(self.fd, bytes) {
                Ok(0) => return Err(ProtocolError::Transport),
                Ok(count) => bytes = &mut bytes[count..],
                Err(abi::EINTR) => {}
                Err(_) => return Err(ProtocolError::Transport),
            }
        }
        Ok(())
    }
}

impl CacheWrite for LinuxStream {
    fn write_all(&mut self, bytes: &[u8]) -> Result<(), ProtocolError> {
        hostcalls::write_all(self.fd, bytes).map_err(|_| ProtocolError::Transport)
    }
}

#[repr(C)]
struct UnixAddress {
    family: u16,
    path: [u8; Self::PATH_BYTES],
}

impl UnixAddress {
    const PATH_BYTES: usize = 108;

    fn new(path: &[u8]) -> Option<Self> {
        if path.is_empty() || path.len() >= Self::PATH_BYTES || path.contains(&0) {
            return None;
        }
        let mut address = Self {
            family: AF_UNIX as u16,
            path: [0; Self::PATH_BYTES],
        };
        address.path[..path.len()].copy_from_slice(path);
        Some(address)
    }

    fn encoded_len(&self) -> u32 {
        let path_len = self
            .path
            .iter()
            .position(|byte| *byte == 0)
            .unwrap_or(Self::PATH_BYTES);
        u32::try_from(offset_of!(Self, path) + path_len + 1).unwrap_or(u32::MAX)
    }
}

fn archive_map_key(key: ArtifactKey, resolver: &dyn RelocationResolver) -> ArchiveMapKey {
    ArchiveMapKey {
        namespace: key.namespace.digest(),
        image: key.image,
        image_base: resolver.primary_image_base(),
        shared_code_base: resolver.shared_code_base(),
    }
}

fn mapped_entry(
    owner: Arc<LinuxArchiveOwner>,
    key: Digest,
    resolver: &dyn RelocationResolver,
) -> Option<Box<dyn MappedArtifact>> {
    let entry = owner.prepare_entry(key, resolver)?;
    let ownership = MappedCodeOwnership::new(Arc::clone(&owner))?;
    Some(Box::new(LinuxMappedArtifact {
        owner,
        ownership,
        entry,
    }))
}

fn log_artifact(owner: &LinuxLogOwner, key: Digest) -> Option<Vec<u8>> {
    owner
        .index
        .find(key)?
        .artifact(owner.mapping.bytes())
        .ok()
        .map(<[u8]>::to_vec)
}

fn publish_queued(
    endpoint: &[u8],
    clients: &mut BTreeMap<Digest, CacheClient<LinuxStream>>,
    mut queued: Vec<QueuedArtifact>,
) {
    while !queued.is_empty() {
        let namespace = queued[0].key.namespace.digest();
        let mut count = 0;
        let mut bytes = 0_usize;
        while count < queued.len() && count < MAX_BATCH_ARTIFACTS {
            let candidate = &queued[count];
            if candidate.key.namespace.digest() != namespace
                || bytes.saturating_add(candidate.byte_len) > MAX_BATCH_BYTES
            {
                break;
            }
            bytes = bytes.saturating_add(candidate.byte_len);
            count += 1;
        }
        if count == 0 {
            count = 1;
        }
        let artifacts = queued
            .drain(..count)
            .filter_map(|queued| {
                let artifact = queued.artifact.into_encoded()?;
                Some(BatchArtifact {
                    key: queued.key,
                    artifact_digest: Digest::hash(&artifact),
                    artifact,
                })
            })
            .collect::<Vec<_>>();
        if artifacts.is_empty() {
            continue;
        }
        if !clients.contains_key(&namespace) {
            let Some(stream) = LinuxStream::connect(endpoint) else {
                continue;
            };
            let Ok(client) = CacheClient::connect_transport(stream, namespace) else {
                continue;
            };
            clients.insert(namespace, client);
        }
        if clients
            .get_mut(&namespace)
            .is_some_and(|client| client.publish_batch(artifacts).is_err())
        {
            clients.remove(&namespace);
        }
    }
}
