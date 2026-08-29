use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::ffi::CString;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ffi::c_void;
use core::mem::offset_of;
use core::num::NonZeroU64;
use core::ops::Range;
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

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
const EFD_CLOEXEC: i32 = 0x0008_0000;
const EFD_NONBLOCK: i32 = 0x0000_0800;
const EAGAIN: i32 = 11;
const FUTEX_WAIT: u32 = 0;
const WORKER_RUNNING: u32 = 1;
const WORKER_STOP: u32 = 2;
const WORKER_EXITED: u32 = 3;
const WORKER_STACK_BYTES: usize = 512 * 1024;
const WORKER_GUARD_BYTES: usize = 64 * 1024;
const WORKER_CLONE_FLAGS: usize = abi::CLONE_VM
    | abi::CLONE_FS
    | abi::CLONE_FILES
    | abi::CLONE_SIGHAND
    | abi::CLONE_THREAD
    | abi::CLONE_SYSVSEM;
const PUBLISH_INTERVAL_MS: i32 = 50;
const MAX_BATCH_ARTIFACTS: usize = 256;
const MAX_BATCH_BYTES: usize = 16 * 1024 * 1024;
const MAX_QUEUED_BYTES: usize = 64 * 1024 * 1024;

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
    queue: SpinMutex<Vec<QueuedArtifact>>,
    queued_bytes: AtomicUsize,
    event_fd: i32,
    worker_started: AtomicBool,
    worker_state: AtomicU32,
}

impl LinuxConnector {
    fn new(endpoint: Vec<u8>) -> Option<Self> {
        if endpoint.is_empty() || endpoint.len() >= UnixAddress::PATH_BYTES {
            return None;
        }
        let event_fd = hostcalls::eventfd2(0, EFD_CLOEXEC | EFD_NONBLOCK).ok()?;
        Some(Self {
            endpoint,
            archives: SpinMutex::new(BTreeMap::new()),
            logs: SpinMutex::new(BTreeMap::new()),
            queried: SpinMutex::new(BTreeSet::new()),
            service_usable: AtomicBool::new(true),
            queue: SpinMutex::new(Vec::new()),
            queued_bytes: AtomicUsize::new(0),
            event_fd,
            worker_started: AtomicBool::new(false),
            worker_state: AtomicU32::new(WORKER_RUNNING),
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
            return mapped_entry(Arc::clone(&entry.owner), key.digest());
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
        for layout in &layouts {
            layout
                .apply_relocations(unsafe { mapping.bytes_mut() }, resolver)
                .ok()?;
        }
        mapping.make_executable()?;
        crate::jit::sync_instruction_visibility(mapping.address() + code.start, code.len());
        let entries = layouts
            .into_iter()
            .map(|layout| (layout.key(), layout))
            .collect();
        let owner = Arc::new(LinuxArchiveOwner {
            mapping,
            code,
            entries,
        });
        self.archives.lock().insert(
            map_key,
            ArchiveMapEntry {
                digest: archive.archive_digest,
                owner: Arc::clone(&owner),
            },
        );
        mapped_entry(owner, key.digest())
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
        mapped_entry(owner, key.digest())
    }

    fn find_log(&self, key: ArtifactKey, resolver: &dyn RelocationResolver) -> Option<Vec<u8>> {
        let owner = Arc::clone(&self.logs.lock().get(&archive_map_key(key, resolver))?.owner);
        log_artifact(&owner, key.digest())
    }

    fn run_worker(&self) -> ! {
        let mut clients = BTreeMap::new();
        loop {
            let mut event = abi::HostPollFd {
                fd: self.event_fd,
                events: abi::POLLIN,
                revents: 0,
            };
            match hostcalls::poll(&mut event, 1, PUBLISH_INTERVAL_MS) {
                Ok(_) | Err(abi::EINTR) => {}
                Err(_) => hostcalls::exit_thread(0),
            }
            drain_event(self.event_fd);
            let mut queue = self.queue.lock();
            let queued = core::mem::take(&mut *queue);
            self.queued_bytes.store(0, Ordering::Release);
            drop(queue);
            if !queued.is_empty() {
                publish_queued(&self.endpoint, &mut clients, queued);
            }
            if self.worker_state.load(Ordering::Acquire) != WORKER_RUNNING {
                if !self.queue.lock().is_empty() {
                    continue;
                }
                self.worker_state.store(WORKER_EXITED, Ordering::Release);
                let _ = hostcalls::futex_wake_all(self.worker_state.as_ptr());
                hostcalls::exit_thread(0);
            }
        }
    }

    fn shutdown(&self) {
        if !self.worker_started.load(Ordering::Acquire) {
            return;
        }
        let previous = self.worker_state.swap(WORKER_STOP, Ordering::AcqRel);
        if previous == WORKER_EXITED {
            return;
        }
        let _ = hostcalls::write(self.event_fd, &1_u64.to_ne_bytes());
        while self.worker_state.load(Ordering::Acquire) != WORKER_EXITED {
            let _ = hostcalls::futex(
                self.worker_state.as_ptr(),
                FUTEX_WAIT,
                WORKER_STOP,
                0,
                ptr::null_mut(),
                0,
            );
        }
    }
}

impl Drop for LinuxConnector {
    fn drop(&mut self) {
        hostcalls::close_quietly(self.event_fd);
    }
}

impl ArtifactConnector for LinuxConnector {
    fn is_available(&self) -> bool {
        self.service_usable.load(Ordering::Acquire)
    }

    fn start_worker(self: &Arc<Self>) {
        if self
            .worker_started
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        if start_worker(Arc::clone(self)).is_err() {
            self.worker_started.store(false, Ordering::Release);
            self.worker_state.store(WORKER_EXITED, Ordering::Release);
        }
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
        if !self.worker_started.load(Ordering::Acquire) {
            return;
        }
        let Some(len) = artifact.transport_len() else {
            return;
        };
        let mut queue = self.queue.lock();
        let current = self.queued_bytes.load(Ordering::Relaxed);
        if current.saturating_add(len) > MAX_QUEUED_BYTES {
            return;
        }
        queue.push(QueuedArtifact {
            key,
            artifact,
            byte_len: len,
        });
        let queued_bytes = self.queued_bytes.fetch_add(len, Ordering::Release) + len;
        let wake = queue.len() >= MAX_BATCH_ARTIFACTS || queued_bytes >= MAX_BATCH_BYTES;
        drop(queue);
        if wake {
            let _ = hostcalls::write(self.event_fd, &1_u64.to_ne_bytes());
        }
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

fn mapped_entry(owner: Arc<LinuxArchiveOwner>, key: Digest) -> Option<Box<dyn MappedArtifact>> {
    let entry = owner.entries.get(&key)?.clone();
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

fn start_worker(connector: Arc<LinuxConnector>) -> Result<(), i32> {
    let stack_len = WORKER_GUARD_BYTES + WORKER_STACK_BYTES;
    let stack = hostcalls::mmap(
        ptr::null_mut(),
        stack_len,
        abi::PROT_READ | abi::PROT_WRITE,
        abi::MAP_PRIVATE | abi::MAP_ANON,
        -1,
        0,
    )?;
    if let Err(errno) = hostcalls::mprotect(stack, WORKER_GUARD_BYTES, abi::PROT_NONE) {
        let _ = hostcalls::munmap(stack, stack_len);
        return Err(errno);
    }
    let context = Arc::into_raw(connector).cast_mut().cast::<c_void>();
    let stack_top = (stack as usize + stack_len) as *mut c_void;
    let result = unsafe {
        hostcalls::spawn_host_thread(
            WORKER_CLONE_FLAGS,
            stack_top,
            ptr::null_mut(),
            ptr::null_mut(),
            cache_worker_entry,
            context,
        )
    };
    if let Err(errno) = result {
        unsafe {
            drop(Arc::from_raw(context.cast::<LinuxConnector>()));
        }
        let _ = hostcalls::munmap(stack, stack_len);
        return Err(errno);
    }
    Ok(())
}

unsafe extern "C" fn cache_worker_entry(context: *mut c_void) -> ! {
    let connector = unsafe { Arc::from_raw(context.cast::<LinuxConnector>()) };
    let mask = u64::MAX;
    if hostcalls::rt_sigprocmask(
        abi::SIG_SETMASK,
        &raw const mask,
        ptr::null_mut(),
        core::mem::size_of::<u64>(),
    )
    .is_err()
    {
        connector
            .worker_state
            .store(WORKER_EXITED, Ordering::Release);
        let _ = hostcalls::futex_wake_all(connector.worker_state.as_ptr());
        hostcalls::exit_thread(0);
    }
    connector.run_worker()
}

fn drain_event(fd: i32) {
    let mut value = [0_u8; 8];
    loop {
        match hostcalls::read(fd, &mut value) {
            Ok(8) => {}
            Ok(_) | Err(EAGAIN) => return,
            Err(abi::EINTR) => {}
            Err(_) => return,
        }
    }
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
