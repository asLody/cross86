use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fs::File;
use std::num::NonZeroU64;
use std::ops::Range;
use std::os::unix::ffi::OsStringExt;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, Weak};
use std::thread;

use code_cache::{
    ArchiveAccess, ArchiveResponse, ArtifactKey, BatchArtifact, CacheClient, Digest, ImageArchive,
    ImageArchiveEntryLayout, ImageLogIndex, ImageLookup, PortableArtifact, RelocationResolver,
    default_unix_socket_path,
};
use memmap2::Mmap;
use memmap2::{MmapMut, MmapOptions};
use runtime::artifact_cache::{ArtifactAcquire, ArtifactCache, ArtifactExport, MappedArtifact};
use runtime::code::{MappedCodeOwner, MappedCodeOwnership};

use crate::{ArtifactConnector, ClientArtifactCache, ConnectorArtifact};

#[derive(Clone, Debug)]
pub struct UnixArtifactCache {
    inner: ClientArtifactCache<UnixConnector>,
}

impl UnixArtifactCache {
    #[must_use]
    pub fn new(socket: impl Into<PathBuf>) -> Self {
        Self {
            inner: ClientArtifactCache::new(UnixConnector::new(socket)),
        }
    }

    #[must_use]
    pub fn default_endpoint() -> Self {
        Self::new(default_unix_socket_path())
    }

    #[must_use]
    pub fn socket(&self) -> &std::path::Path {
        &self.inner.connector().socket
    }
}

impl ArtifactCache for UnixArtifactCache {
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
struct UnixConnector {
    socket: PathBuf,
    archives: Mutex<HashMap<ArchiveMapKey, ArchiveMapEntry>>,
    logs: Mutex<HashMap<ArchiveMapKey, LogMapEntry>>,
    queried: Mutex<HashSet<ArchiveMapKey>>,
    service_usable: AtomicBool,
    sender: Sender<QueuedArtifact>,
}

impl UnixConnector {
    fn new(socket: impl Into<PathBuf>) -> Self {
        let socket = socket.into();
        let (sender, receiver) = mpsc::channel();
        let worker_socket = socket.clone();
        let _ = thread::Builder::new()
            .name("cross86-cache-client".to_owned())
            .spawn(move || publication_worker(worker_socket, receiver));
        Self {
            socket,
            archives: Mutex::new(HashMap::new()),
            logs: Mutex::new(HashMap::new()),
            queried: Mutex::new(HashSet::new()),
            service_usable: AtomicBool::new(true),
            sender,
        }
    }
}

struct QueuedArtifact {
    key: ArtifactKey,
    content: QueuedContent,
    byte_len: usize,
}

enum QueuedContent {
    Artifact(PortableArtifact),
    Export(Box<dyn ArtifactExport>),
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
struct ArchiveMapKey {
    namespace: Digest,
    image: Digest,
    image_base: u64,
    shared_code_base: u64,
}

#[derive(Debug)]
struct ArchiveMapEntry {
    digest: Digest,
    owner: Weak<UnixArchiveOwner>,
}

#[derive(Debug)]
struct LogMapEntry {
    digest: Digest,
    owner: Arc<UnixLogOwner>,
}

#[derive(Debug)]
struct UnixLogOwner {
    mapping: Mmap,
    index: ImageLogIndex,
}

#[derive(Debug)]
struct UnixArchiveOwner {
    mapping: UnixExecutableMapping,
    code: Range<usize>,
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    relocated: Mutex<Vec<bool>>,
}

#[derive(Debug)]
enum UnixExecutableMapping {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    ReadOnly(Mmap),
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    Writable(MmapMut),
}

impl UnixExecutableMapping {
    fn bytes(&self) -> &[u8] {
        match self {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            Self::ReadOnly(mapping) => mapping,
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            Self::Writable(mapping) => mapping,
        }
    }

    fn as_ptr(&self) -> *const u8 {
        self.bytes().as_ptr()
    }

    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    unsafe fn bytes_mut(&self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.as_ptr().cast_mut(), self.bytes().len()) }
    }
}

impl UnixArchiveOwner {
    fn prepare_entry(
        &self,
        key: Digest,
        resolver: &dyn RelocationResolver,
    ) -> Option<ImageArchiveEntryLayout> {
        let entry = ImageArchive::open_served(self.mapping.bytes())
            .ok()?
            .find(key)?
            .layout()
            .ok()?;
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let mut relocated = self
                .relocated
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let relocated = relocated.get_mut(entry.index())?;
            if !*relocated {
                entry
                    .apply_relocations(unsafe { self.mapping.bytes_mut() }, resolver)
                    .ok()?;
                let code = entry.code_range();
                sync_instruction_visibility(
                    self.mapping.as_ptr() as usize + code.start,
                    code.len(),
                );
                *relocated = true;
            }
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        let _ = resolver;
        Some(entry)
    }
}

unsafe impl MappedCodeOwner for UnixArchiveOwner {
    fn base(&self) -> NonZeroU64 {
        let address = self.mapping.as_ptr() as usize + self.code.start;
        NonZeroU64::new(address as u64)
            .unwrap_or_else(|| unreachable!("mapped code address is non-zero"))
    }

    fn len(&self) -> usize {
        self.code.len()
    }
}

#[derive(Debug)]
struct UnixMappedArtifact {
    owner: Arc<UnixArchiveOwner>,
    ownership: MappedCodeOwnership,
    entry: ImageArchiveEntryLayout,
}

impl MappedArtifact for UnixMappedArtifact {
    fn artifact_digest(&self) -> Digest {
        self.entry.artifact_digest()
    }

    fn code_start(&self) -> NonZeroU64 {
        let address = self.owner.mapping.as_ptr() as usize + self.entry.code_range().start;
        NonZeroU64::new(address as u64)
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

impl UnixConnector {
    fn map_archive(
        &self,
        archive: &ArchiveResponse,
        key: ArtifactKey,
        resolver: &dyn RelocationResolver,
    ) -> Option<Box<dyn MappedArtifact>> {
        if archive.access != ArchiveAccess::File || archive.image != key.image {
            return None;
        }
        let map_key = ArchiveMapKey {
            namespace: key.namespace.digest(),
            image: key.image,
            image_base: resolver.primary_image_base(),
            shared_code_base: resolver.shared_code_base(),
        };
        if let Some(owner) = self
            .archives
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&map_key)
            .filter(|entry| entry.digest == archive.archive_digest)
            .and_then(|entry| entry.owner.upgrade())
        {
            return mapped_entry(owner, key.digest(), resolver);
        }
        let length = usize::try_from(archive.archive_len).ok()?;
        let path = PathBuf::from(OsString::from_vec(archive.location.clone()));
        if length == 0 || !path.is_absolute() {
            return None;
        }
        let file = File::open(path).ok()?;
        if file.metadata().ok()?.len() != archive.archive_len {
            return None;
        }
        let mut mapping = unsafe { MmapOptions::new().len(length).map_copy(&file).ok()? };
        let parsed = ImageArchive::open_served(&mapping).ok()?;
        if parsed.namespace() != key.namespace.digest() || parsed.image() != key.image {
            return None;
        }
        let code = parsed.code_range().ok()?;
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        let entry_count = parsed.len();
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        for layout in parsed.entry_layouts().ok()? {
            layout.apply_relocations(&mut mapping, resolver).ok()?;
        }
        let mapping = finish_mapping(mapping)?;
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        sync_instruction_visibility(mapping.as_ptr() as usize + code.start, code.len());
        let owner = Arc::new(UnixArchiveOwner {
            mapping,
            code,
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            relocated: Mutex::new(vec![false; entry_count]),
        });
        self.archives
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(
                map_key,
                ArchiveMapEntry {
                    digest: archive.archive_digest,
                    owner: Arc::downgrade(&owner),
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
        if log.access != ArchiveAccess::LogFile || log.image != key.image {
            return None;
        }
        let map_key = ArchiveMapKey {
            namespace: key.namespace.digest(),
            image: key.image,
            image_base: resolver.primary_image_base(),
            shared_code_base: resolver.shared_code_base(),
        };
        if let Some(owner) = self
            .logs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&map_key)
            .filter(|entry| entry.digest == log.archive_digest)
            .map(|entry| Arc::clone(&entry.owner))
        {
            return log_artifact(&owner, key.digest());
        }
        let length = usize::try_from(log.archive_len).ok()?;
        let path = PathBuf::from(OsString::from_vec(log.location.clone()));
        if length == 0 || !path.is_absolute() {
            return None;
        }
        let file = File::open(path).ok()?;
        if file.metadata().ok()?.len() < log.archive_len {
            return None;
        }
        let mapping = unsafe { MmapOptions::new().len(length).map(&file).ok()? };
        let index = ImageLogIndex::parse(&mapping, map_key.namespace, key.image).ok()?;
        let owner = Arc::new(UnixLogOwner { mapping, index });
        self.logs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(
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
        let map_key = ArchiveMapKey {
            namespace: key.namespace.digest(),
            image: key.image,
            image_base: resolver.primary_image_base(),
            shared_code_base: resolver.shared_code_base(),
        };
        let owner = self
            .archives
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&map_key)?
            .owner
            .upgrade()?;
        mapped_entry(owner, key.digest(), resolver)
    }

    fn find_log(&self, key: ArtifactKey, resolver: &dyn RelocationResolver) -> Option<Vec<u8>> {
        let map_key = ArchiveMapKey {
            namespace: key.namespace.digest(),
            image: key.image,
            image_base: resolver.primary_image_base(),
            shared_code_base: resolver.shared_code_base(),
        };
        let owner = Arc::clone(
            &self
                .logs
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get(&map_key)?
                .owner,
        );
        log_artifact(&owner, key.digest())
    }
}

impl ArtifactConnector for UnixConnector {
    fn is_available(&self) -> bool {
        self.service_usable.load(Ordering::Acquire)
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
        let map_key = ArchiveMapKey {
            namespace: key.namespace.digest(),
            image: key.image,
            image_base: resolver.primary_image_base(),
            shared_code_base: resolver.shared_code_base(),
        };
        if !self
            .queried
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(map_key)
        {
            return None;
        }
        let Some(mut client) = CacheClient::connect_if_available(&self.socket, map_key.namespace)
        else {
            self.service_usable.store(false, Ordering::Release);
            return Some(ConnectorArtifact::Unavailable);
        };
        let Ok(image) = client.lookup_image(key.image, code_cache::address_binding(resolver), 0)
        else {
            self.service_usable.store(false, Ordering::Release);
            return Some(ConnectorArtifact::Unavailable);
        };
        let ImageLookup::Archive(archive) = image else {
            return None;
        };
        match archive.access {
            ArchiveAccess::LogFile => self
                .map_log(&archive, key, resolver)
                .map(ConnectorArtifact::Encoded),
            ArchiveAccess::File => self
                .map_archive(&archive, key, resolver)
                .map(ConnectorArtifact::Mapped),
            ArchiveAccess::Section | ArchiveAccess::SharedSection => None,
        }
    }

    fn enqueue(&self, key: ArtifactKey, artifact: PortableArtifact) {
        let Some(byte_len) = artifact.transport_len() else {
            return;
        };
        let _ = self.sender.send(QueuedArtifact {
            key,
            content: QueuedContent::Artifact(artifact),
            byte_len,
        });
    }

    fn enqueue_export(&self, key: ArtifactKey, export: Box<dyn ArtifactExport>) {
        let byte_len = export.estimated_len();
        let _ = self.sender.send(QueuedArtifact {
            key,
            content: QueuedContent::Export(export),
            byte_len,
        });
    }

    fn reject(&self, key: ArtifactKey, artifact_digest: Digest) {
        self.archives
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .retain(|map_key, _| {
                map_key.namespace != key.namespace.digest() || map_key.image != key.image
            });
        self.logs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .retain(|map_key, _| {
                map_key.namespace != key.namespace.digest() || map_key.image != key.image
            });
        if let Some(mut client) =
            CacheClient::connect_if_available(&self.socket, key.namespace.digest())
        {
            let _ = client.reject(key, artifact_digest);
        }
    }
}

fn publication_worker(socket: PathBuf, receiver: Receiver<QueuedArtifact>) {
    const MAX_BATCH_ARTIFACTS: usize = 256;
    const MAX_BATCH_BYTES: usize = 16 * 1024 * 1024;

    let mut clients = HashMap::new();
    while let Ok(first) = receiver.recv() {
        let namespace = first.key.namespace.digest();
        let mut byte_len = first.byte_len;
        let mut batch = vec![first];
        while batch.len() < MAX_BATCH_ARTIFACTS && byte_len < MAX_BATCH_BYTES {
            let Ok(next) = receiver.try_recv() else {
                break;
            };
            if next.key.namespace.digest() != namespace
                || byte_len.saturating_add(next.byte_len) > MAX_BATCH_BYTES
            {
                let _ = publish_queued(
                    &socket,
                    &mut clients,
                    next.key.namespace.digest(),
                    vec![next],
                );
                continue;
            }
            byte_len = byte_len.saturating_add(next.byte_len);
            batch.push(next);
        }
        let _ = publish_queued(&socket, &mut clients, namespace, batch);
    }
}

fn publish_queued(
    socket: &std::path::Path,
    clients: &mut HashMap<Digest, CacheClient<UnixStream>>,
    namespace: Digest,
    batch: Vec<QueuedArtifact>,
) -> bool {
    let client = match clients.entry(namespace) {
        std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
        std::collections::hash_map::Entry::Vacant(entry) => {
            let Some(client) = CacheClient::connect_if_available(socket, namespace) else {
                return false;
            };
            entry.insert(client)
        }
    };
    let artifacts = batch
        .into_iter()
        .filter_map(|queued| {
            let artifact = match queued.content {
                QueuedContent::Artifact(artifact) => artifact,
                QueuedContent::Export(export) => export.finish()?,
            }
            .into_encoded()?;
            Some(BatchArtifact {
                key: queued.key,
                artifact_digest: Digest::hash(&artifact),
                artifact,
            })
        })
        .collect::<Vec<_>>();
    if artifacts.is_empty() {
        return true;
    }
    if client.publish_batch(artifacts).is_ok() {
        true
    } else {
        clients.remove(&namespace);
        false
    }
}

fn mapped_entry(
    owner: Arc<UnixArchiveOwner>,
    key: Digest,
    resolver: &dyn RelocationResolver,
) -> Option<Box<dyn MappedArtifact>> {
    let entry = owner.prepare_entry(key, resolver)?;
    let ownership = MappedCodeOwnership::new(Arc::clone(&owner))?;
    Some(Box::new(UnixMappedArtifact {
        owner,
        ownership,
        entry,
    }))
}

fn log_artifact(owner: &UnixLogOwner, key: Digest) -> Option<Vec<u8>> {
    owner
        .index
        .find(key)?
        .artifact(&owner.mapping)
        .ok()
        .map(<[u8]>::to_vec)
}

fn sync_instruction_visibility(address: usize, len: usize) {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    unsafe {
        unsafe extern "C" {
            fn sys_icache_invalidate(start: *const core::ffi::c_void, size: usize);
        }
        sys_icache_invalidate(address as *const core::ffi::c_void, len);
    }
    #[cfg(all(
        target_arch = "aarch64",
        not(any(target_os = "macos", target_os = "ios"))
    ))]
    unsafe {
        unsafe extern "C" {
            fn __clear_cache(start: *mut core::ffi::c_void, end: *mut core::ffi::c_void);
        }
        __clear_cache(
            address as *mut core::ffi::c_void,
            (address + len) as *mut core::ffi::c_void,
        );
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (address, len);
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn finish_mapping(mapping: MmapMut) -> Option<UnixExecutableMapping> {
    let enabled = unsafe {
        libc::mprotect(
            mapping.as_ptr().cast_mut().cast(),
            mapping.len(),
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
        ) == 0
    };
    enabled.then_some(UnixExecutableMapping::Writable(mapping))
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn finish_mapping(mapping: MmapMut) -> Option<UnixExecutableMapping> {
    mapping
        .make_exec()
        .ok()
        .map(UnixExecutableMapping::ReadOnly)
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_cache::{
        Aarch64Artifact, ArtifactCodeValidation, ArtifactCompileKey, ArtifactDomainKey,
        ArtifactExecutionExtent, ArtifactKey, ArtifactNamespace, CacheService, Digest,
        GuestCodeRange, GuestMode, PortableArtifact, ServiceConfig,
    };
    use std::fmt;
    use std::fs;
    use std::os::unix::net::UnixListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::thread;
    use std::time::Duration;

    static TEST_SEQUENCE: AtomicU64 = AtomicU64::new(0);

    fn must<T, E: fmt::Debug>(result: Result<T, E>, context: &str) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("{context}: {error:?}"),
        }
    }

    fn key() -> ArtifactKey {
        ArtifactKey {
            namespace: ArtifactNamespace {
                engine_build: Digest::hash(b"build"),
                backend_abi: Digest::hash(b"abi"),
                translation_profile: Digest::hash(b"profile"),
                required_host_features: 0,
                guest_mode: GuestMode::X86_64,
            },
            image: Digest::hash(b"image"),
            entry_rva: 0x100,
            compile: ArtifactCompileKey {
                domain: ArtifactDomainKey {
                    environment: 1,
                    extent: ArtifactExecutionExtent::Block,
                    backend_profile: 2,
                    guest_profile: 3,
                },
                context: 4,
                instruction_limit: 5000,
                block_limit: 256,
                single_instruction: false,
                record_source_map: false,
                code_validation: ArtifactCodeValidation::None,
            },
            guest_code: Digest::hash(b"guest"),
            guest_len: 8,
        }
    }

    fn cache_artifact(key: ArtifactKey, byte: u8) -> PortableArtifact {
        PortableArtifact {
            backend: Aarch64Artifact {
                code_words: vec![0xd65f_03c0],
                relocations: Vec::new(),
                metadata: vec![byte],
            },
            guest_code: vec![GuestCodeRange {
                rva: key.entry_rva,
                bytes: vec![byte],
            }],
        }
    }

    struct TestResolver;

    impl RelocationResolver for TestResolver {
        fn primary_image_base(&self) -> u64 {
            0
        }

        fn image_base(&self, _image: Digest) -> Option<u64> {
            None
        }

        fn shared_code_base(&self) -> u64 {
            0
        }
    }

    #[test]
    fn missing_service_stays_unavailable() {
        let sequence = TEST_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let socket = std::env::temp_dir().join(format!(
            "cross86-missing-service-{}-{sequence}.sock",
            std::process::id()
        ));
        let provider = UnixArtifactCache::new(socket);
        let key = key();

        assert!(matches!(
            provider.acquire(key, &TestResolver),
            ArtifactAcquire::Unavailable
        ));
        assert!(!provider.is_available());
        assert!(matches!(
            provider.acquire(key, &TestResolver),
            ArtifactAcquire::Unavailable
        ));
    }

    #[test]
    fn queued_publish_is_visible_to_a_new_client() {
        let sequence = TEST_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "cross86-provider-{}-{sequence}",
            std::process::id()
        ));
        let socket = root.join("service.sock");
        must(fs::create_dir_all(&root), "create test root");
        let listener = must(UnixListener::bind(&socket), "bind test service");
        let service = Arc::new(must(
            CacheService::new(
                ServiceConfig::new(root.join("artifacts"))
                    .with_image_archive_quiet_time(Duration::ZERO),
            ),
            "create cache service",
        ));
        must(listener.set_nonblocking(true), "set nonblocking listener");
        let stopping = Arc::new(AtomicBool::new(false));
        let server = {
            let service = Arc::clone(&service);
            let stopping = Arc::clone(&stopping);
            thread::spawn(move || {
                while !stopping.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let service = Arc::clone(&service);
                            thread::spawn(move || {
                                let _ = service.serve_connection(&mut stream);
                            });
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(1));
                        }
                        Err(error) => panic!("accept client: {error}"),
                    }
                }
            })
        };
        let provider = UnixArtifactCache::new(&socket);
        let key = key();
        let artifact = cache_artifact(key, 1);
        let encoded = artifact
            .clone()
            .into_encoded()
            .unwrap_or_else(|| panic!("encode test artifact"));

        let producer = match provider.acquire(key, &TestResolver) {
            ArtifactAcquire::Lease(lease) => lease,
            result => panic!("expected lease, got {result:?}"),
        };
        assert!(matches!(
            provider.acquire(key, &TestResolver),
            ArtifactAcquire::Lease(_)
        ));
        producer.publish(artifact.clone());
        thread::sleep(Duration::from_millis(800));
        let mut diagnostics = must(
            CacheClient::connect(&socket, key.namespace.digest()),
            "connect diagnostics",
        );
        let stats = must(diagnostics.stats(), "read cache stats");
        assert_eq!(
            stats.published_artifacts, 1,
            "queued artifact did not reach the service"
        );
        assert_eq!(stats.image_misses, 1, "image was queried more than once");
        drop(diagnostics);
        drop(provider);
        let consumer = UnixArtifactCache::new(&socket);
        match consumer.acquire(key, &TestResolver) {
            ArtifactAcquire::Mapped(hit) => {
                assert_eq!(hit.artifact_digest(), Digest::hash(&encoded));
                assert_eq!(hit.code_words(), &[0xd65f_03c0]);
                assert_eq!(hit.metadata(), &[1]);
            }
            result => panic!("expected mapped hit, got {result:?}"),
        }
        drop(consumer);
        stopping.store(true, Ordering::Release);
        must(server.join(), "join service thread");
        let _ = fs::remove_dir_all(root);
    }
}
