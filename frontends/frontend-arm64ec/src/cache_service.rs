use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::ffi::c_void;
use core::num::NonZeroU64;
use core::ops::Range;
use core::sync::atomic::{AtomicBool, Ordering};

use code_cache::{
    ArchiveAccess, ArchiveResponse, ArtifactKey, BatchArtifact, CacheClient, CacheRead, CacheWrite,
    ClientError, Digest, ImageArchive, ImageArchiveEntryLayout, ImageLookup, ProtocolError,
    RelocationResolver,
};
use code_cache_client::{ArtifactConnector, ClientArtifactCache, ConnectorArtifact};
use runtime::artifact_cache::MappedArtifact;
use runtime::code::{MappedCodeOwner, MappedCodeOwnership};
use runtime::sync::SpinMutex;

use crate::ntdll;

const NT_PIPE_PREFIX: &str = r"\Device\NamedPipe\";

#[derive(Debug)]
pub(crate) struct NamedPipeConnector {
    compatible: AtomicBool,
    archives: SpinMutex<BTreeMap<ArchiveMapKey, ArchiveMapEntry>>,
    queried: SpinMutex<BTreeMap<ArchiveMapKey, ()>>,
    queue: SpinMutex<Vec<QueuedArtifact>>,
    event: ntdll::OwnedHandle,
    worker_started: AtomicBool,
    execute_mapped_code: bool,
}

impl NamedPipeConnector {
    fn new() -> Option<Self> {
        Some(Self {
            compatible: AtomicBool::new(true),
            archives: SpinMutex::new(BTreeMap::new()),
            queried: SpinMutex::new(BTreeMap::new()),
            queue: SpinMutex::new(Vec::new()),
            event: ntdll::create_event()?,
            worker_started: AtomicBool::new(false),
            execute_mapped_code: !ntdll::uses_wine_synchronous_notifications(),
        })
    }
}

#[derive(Debug)]
struct QueuedArtifact {
    key: ArtifactKey,
    bytes: Vec<u8>,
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
    owner: Weak<WindowsArchiveOwner>,
}

#[derive(Debug)]
struct WindowsArchiveOwner {
    mapping: ntdll::MappedSection,
    code: Range<usize>,
    entries: BTreeMap<Digest, WindowsArchiveEntry>,
    relocation_lock: SpinMutex<()>,
}

#[derive(Debug)]
struct WindowsArchiveEntry {
    layout: ImageArchiveEntryLayout,
    relocated: AtomicBool,
}

unsafe impl MappedCodeOwner for WindowsArchiveOwner {
    fn base(&self) -> NonZeroU64 {
        NonZeroU64::new((self.mapping.address() + self.code.start) as u64)
            .unwrap_or_else(|| unreachable!("mapped code address is non-zero"))
    }

    fn len(&self) -> usize {
        self.code.len()
    }
}

#[derive(Debug)]
struct WindowsMappedArtifact {
    owner: Arc<WindowsArchiveOwner>,
    ownership: MappedCodeOwnership,
    entry: ImageArchiveEntryLayout,
}

impl MappedArtifact for WindowsMappedArtifact {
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

impl NamedPipeConnector {
    fn connect_client(&self, namespace: Digest) -> Option<CacheClient<ntdll::NamedPipe>> {
        if !self.compatible.load(Ordering::Relaxed) {
            return None;
        }
        let pipe = open_service_pipe()?;
        match CacheClient::connect_transport(pipe, namespace) {
            Ok(client) => Some(client),
            Err(error) => {
                if permanent_client_error(&error) {
                    self.compatible.store(false, Ordering::Relaxed);
                }
                None
            }
        }
    }

    fn map_archive(
        &self,
        archive: &ArchiveResponse,
        key: ArtifactKey,
        resolver: &dyn RelocationResolver,
    ) -> Option<ConnectorArtifact> {
        if archive.access != ArchiveAccess::Section || archive.image != key.image {
            return None;
        }
        let map_key = archive_map_key(key, resolver);
        if let Some(owner) = self
            .archives
            .lock()
            .get(&map_key)
            .filter(|entry| entry.digest == archive.archive_digest)
            .and_then(|entry| entry.owner.upgrade())
        {
            return cached_entry(owner, key.digest(), resolver, self.execute_mapped_code);
        }
        let length = usize::try_from(archive.archive_len).ok()?;
        let basename = core::str::from_utf8(&archive.location).ok()?;
        if basename.is_empty()
            || !basename
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        {
            return None;
        }
        let name = nt_object_name(basename)?;
        let mapping = ntdll::map_named_ec_section(&name, length)?;
        if Digest::hash(mapping.bytes()) != archive.archive_digest {
            return None;
        }
        let parsed = ImageArchive::parse(mapping.bytes()).ok()?;
        if parsed.namespace() != key.namespace.digest() || parsed.image() != key.image {
            return None;
        }
        let code = parsed.code_range().ok()?;
        let layouts = parsed.entry_layouts().ok()?;
        let entries = layouts
            .into_iter()
            .map(|layout| {
                (
                    layout.key(),
                    WindowsArchiveEntry {
                        layout,
                        relocated: AtomicBool::new(false),
                    },
                )
            })
            .collect();
        let owner = Arc::new(WindowsArchiveOwner {
            mapping,
            code,
            entries,
            relocation_lock: SpinMutex::new(()),
        });
        self.archives.lock().insert(
            map_key,
            ArchiveMapEntry {
                digest: archive.archive_digest,
                owner: Arc::downgrade(&owner),
            },
        );
        cached_entry(owner, key.digest(), resolver, self.execute_mapped_code)
    }

    fn find_mapped(
        &self,
        key: ArtifactKey,
        resolver: &dyn RelocationResolver,
    ) -> Option<ConnectorArtifact> {
        let owner = self
            .archives
            .lock()
            .get(&archive_map_key(key, resolver))?
            .owner
            .upgrade()?;
        cached_entry(owner, key.digest(), resolver, self.execute_mapped_code)
    }

    fn run_worker(&self) {
        const MAX_BATCH_ARTIFACTS: usize = 256;
        const MAX_BATCH_BYTES: usize = 16 * 1024 * 1024;

        let mut clients = BTreeMap::new();
        loop {
            if !ntdll::wait_for_event(&self.event) {
                return;
            }
            ntdll::delay(25);
            if !ntdll::reset_event(&self.event) {
                return;
            }
            let mut queued = core::mem::take(&mut *self.queue.lock());
            while !queued.is_empty() {
                let namespace = queued[0].key.namespace.digest();
                let mut byte_len = 0usize;
                let mut count = 0usize;
                while count < queued.len() && count < MAX_BATCH_ARTIFACTS {
                    let candidate = &queued[count];
                    if candidate.key.namespace.digest() != namespace
                        || byte_len.saturating_add(candidate.bytes.len()) > MAX_BATCH_BYTES
                    {
                        break;
                    }
                    byte_len = byte_len.saturating_add(candidate.bytes.len());
                    count += 1;
                }
                if count == 0 {
                    count = 1;
                }
                let batch = queued.drain(..count).collect::<Vec<_>>();
                publish_queued(self, &mut clients, namespace, batch);
            }
        }
    }
}

impl ArtifactConnector for NamedPipeConnector {
    fn start_worker(self: &Arc<Self>) {
        if self
            .worker_started
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let context = Arc::into_raw(Arc::clone(self)).cast_mut().cast::<c_void>();
        if !ntdll::spawn_thread(cache_writer_thread, context) {
            unsafe {
                drop(Arc::from_raw(context.cast::<NamedPipeConnector>()));
            }
            self.worker_started.store(false, Ordering::Release);
        }
    }

    fn find_cached(
        &self,
        key: ArtifactKey,
        resolver: &dyn RelocationResolver,
    ) -> Option<ConnectorArtifact> {
        NamedPipeConnector::find_mapped(self, key, resolver)
    }

    fn query_cached(
        &self,
        key: ArtifactKey,
        resolver: &dyn RelocationResolver,
    ) -> Option<ConnectorArtifact> {
        let map_key = archive_map_key(key, resolver);
        if self.queried.lock().insert(map_key, ()).is_some() {
            return None;
        }
        let mut client = self.connect_client(map_key.namespace)?;
        let ImageLookup::Archive(archive) = client.lookup_image(key.image).ok()? else {
            return None;
        };
        self.map_archive(&archive, key, resolver)
    }

    fn enqueue(&self, key: ArtifactKey, artifact: Vec<u8>) {
        if !self.worker_started.load(Ordering::Acquire) {
            return;
        }
        self.queue.lock().push(QueuedArtifact {
            key,
            bytes: artifact,
        });
        let _ = ntdll::set_event(&self.event);
    }

    fn reject(&self, key: ArtifactKey, artifact_digest: Digest) {
        self.archives.lock().retain(|map_key, _| {
            map_key.namespace != key.namespace.digest() || map_key.image != key.image
        });
        if let Some(mut client) = self.connect_client(key.namespace.digest()) {
            let _ = client.reject(key, artifact_digest);
        }
    }
}

unsafe extern "system" fn cache_writer_thread(context: *mut c_void) -> u32 {
    let connector = unsafe { Arc::from_raw(context.cast::<NamedPipeConnector>()) };
    connector.run_worker();
    0
}

fn publish_queued(
    connector: &NamedPipeConnector,
    clients: &mut BTreeMap<Digest, CacheClient<ntdll::NamedPipe>>,
    namespace: Digest,
    batch: Vec<QueuedArtifact>,
) {
    if !clients.contains_key(&namespace) {
        let Some(client) = connector.connect_client(namespace) else {
            return;
        };
        clients.insert(namespace, client);
    }
    let artifacts = batch
        .into_iter()
        .map(|queued| BatchArtifact {
            key: queued.key,
            artifact_digest: Digest::hash(&queued.bytes),
            artifact: queued.bytes,
        })
        .collect();
    if clients
        .get_mut(&namespace)
        .is_some_and(|client| client.publish_batch(artifacts).is_err())
    {
        clients.remove(&namespace);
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
    owner: Arc<WindowsArchiveOwner>,
    key: Digest,
    resolver: &dyn RelocationResolver,
) -> Option<Box<dyn MappedArtifact>> {
    let archive_entry = owner.entries.get(&key)?;
    if !archive_entry.relocated.load(Ordering::Acquire) {
        let _lock = owner.relocation_lock.lock();
        if !archive_entry.relocated.load(Ordering::Relaxed) {
            // SAFETY: relocation_lock serializes archive writes, and this entry is not published
            // until the release store below. Entry code ranges never overlap.
            let bytes = unsafe { owner.mapping.bytes_mut_unchecked() };
            archive_entry
                .layout
                .apply_relocations(bytes, resolver)
                .ok()?;
            let code = archive_entry.layout.code_range();
            ntdll::flush_instruction_cache(owner.mapping.address() + code.start, code.len());
            archive_entry.relocated.store(true, Ordering::Release);
        }
    }
    let entry = archive_entry.layout.clone();
    let ownership = MappedCodeOwnership::new(Arc::clone(&owner))?;
    Some(Box::new(WindowsMappedArtifact {
        owner,
        ownership,
        entry,
    }))
}

fn cached_entry(
    owner: Arc<WindowsArchiveOwner>,
    key: Digest,
    resolver: &dyn RelocationResolver,
    execute_mapped_code: bool,
) -> Option<ConnectorArtifact> {
    if execute_mapped_code {
        return mapped_entry(owner, key, resolver).map(ConnectorArtifact::Mapped);
    }
    let entry = owner.entries.get(&key)?;
    entry
        .layout
        .encode_verified_artifact(owner.mapping.bytes())
        .ok()
        .map(ConnectorArtifact::Encoded)
}

fn permanent_client_error(error: &ClientError) -> bool {
    matches!(
        error,
        ClientError::Protocol(
            ProtocolError::InvalidMagic
                | ProtocolError::UnsupportedVersion(_)
                | ProtocolError::UnknownKind(_)
                | ProtocolError::LengthMismatch
                | ProtocolError::InvalidPayload
                | ProtocolError::TrailingPayload
        ) | ClientError::Service(_)
            | ClientError::UnexpectedResponse(_)
            | ClientError::RequestIdMismatch { .. }
            | ClientError::NamespaceMismatch
    )
}

impl CacheRead for ntdll::NamedPipe {
    fn read_exact(&mut self, bytes: &mut [u8]) -> Result<(), ProtocolError> {
        ntdll::NamedPipe::read_exact(self, bytes)
            .then_some(())
            .ok_or(ProtocolError::Transport)
    }
}

impl CacheWrite for ntdll::NamedPipe {
    fn write_all(&mut self, bytes: &[u8]) -> Result<(), ProtocolError> {
        ntdll::NamedPipe::write_all(self, bytes)
            .then_some(())
            .ok_or(ProtocolError::Transport)
    }
}

pub(crate) fn connect() -> Option<ClientArtifactCache<NamedPipeConnector>> {
    ensure_service()
        .then(NamedPipeConnector::new)
        .flatten()
        .map(ClientArtifactCache::new)
}

fn pipe_path() -> Vec<u16> {
    let basename = code_cache::windows_pipe_basename();
    NT_PIPE_PREFIX
        .bytes()
        .chain(basename.bytes())
        .map(u16::from)
        .collect()
}

fn ensure_service() -> bool {
    if try_open_service_pipe().is_some() {
        return true;
    }
    let Some(_launch_lock) = LaunchLock::acquire() else {
        return false;
    };
    if try_open_service_pipe().is_some() {
        return true;
    }
    let Some(application) = service_path() else {
        return false;
    };
    let Some(event_name) = nt_object_name(&code_cache::windows_ready_event_basename()) else {
        return false;
    };
    let Some(ready_event) = ntdll::create_named_event(&event_name) else {
        return false;
    };
    if ntdll::event_is_set(&ready_event) {
        return open_service_pipe().is_some();
    }
    if !ntdll::reset_event(&ready_event) {
        return false;
    }
    let Some(service) = ntdll::spawn_process(&application) else {
        return false;
    };
    ntdll::wait_for_either(&ready_event, &service) == Some(0) && open_service_pipe().is_some()
}

struct LaunchLock(ntdll::OwnedHandle);

impl LaunchLock {
    fn acquire() -> Option<Self> {
        let name = nt_object_name(&code_cache::windows_start_mutex_basename())?;
        let mutex = ntdll::create_named_mutex(&name)?;
        if !ntdll::acquire_mutex(&mutex) {
            return None;
        }
        Some(Self(mutex))
    }
}

impl Drop for LaunchLock {
    fn drop(&mut self) {
        ntdll::release_mutex(&self.0);
    }
}

fn open_service_pipe() -> Option<ntdll::NamedPipe> {
    let basename = code_cache::windows_pipe_basename()
        .encode_utf16()
        .collect::<Vec<_>>();
    loop {
        if let Some(pipe) = try_open_service_pipe() {
            return Some(pipe);
        }
        if !ntdll::wait_named_pipe(&basename) {
            return None;
        }
    }
}

fn try_open_service_pipe() -> Option<ntdll::NamedPipe> {
    ntdll::open_named_pipe(&pipe_path())
}

fn nt_object_name(basename: &str) -> Option<Vec<u16>> {
    let session_id = ntdll::current_session_id()?;
    Some(
        alloc::format!(r"\Sessions\{session_id}\BaseNamedObjects\{basename}")
            .encode_utf16()
            .collect(),
    )
}

fn service_path() -> Option<Vec<u16>> {
    let address = connect as *const () as *const c_void;
    let mut path = ntdll::module_path_for_address(address)?;
    let file_start = path.iter().rposition(|unit| *unit == b'\\' as u16)? + 1;
    path.truncate(file_start);
    path.extend("cross86-cache-service.exe".bytes().map(u16::from));
    Some(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_deterministic_handshake_errors_disable_the_connector() {
        assert!(permanent_client_error(&ClientError::Protocol(
            ProtocolError::UnsupportedVersion(2)
        )));
        assert!(permanent_client_error(&ClientError::NamespaceMismatch));
        assert!(!permanent_client_error(&ClientError::Protocol(
            ProtocolError::Transport
        )));
        assert!(!permanent_client_error(&ClientError::Disconnected));
    }
}
