use alloc::boxed::Box;
use alloc::collections::{BTreeMap, VecDeque};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ffi::c_void;
use core::num::NonZeroU64;
use core::ops::Range;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use backend_aarch64::Aarch64Backend;
use code_cache::{
    ArchiveAccess, ArchiveResponse, ArtifactKey, ArtifactNamespace, BatchArtifact, CacheClient,
    CacheRead, CacheWrite, ClientError, Digest, ImageArchive, ImageArchiveEntryLayout, ImageLookup,
    PortableArtifact, ProtocolError, RelocationBases, SharedEntry, SharedFind, SharedImage,
    SharedLookup, SharedWriter,
};
use code_cache_client::{ArtifactConnector, ClientArtifactCache, ConnectorArtifact};
use runtime::artifact_cache::{ArtifactLease, ArtifactRequirements, MappedArtifact};
use runtime::code::{CodeRegionStubPool, MappedCodeOwner, MappedCodeOwnership};
use runtime::execution::Backend;
use runtime::sync::SpinMutex;
use spin::RwLock;

use crate::ntdll;

const NT_PIPE_PREFIX: &str = r"\Device\NamedPipe\";
const MAX_BATCH_ARTIFACTS: usize = 256;
const MAX_BATCH_BYTES: usize = 16 * 1024 * 1024;
const MAX_QUEUE_BYTES: usize = 2 * MAX_BATCH_BYTES;
const MAX_QUEUE_ARTIFACTS: usize = 4_096;
const MAX_MAPPED_CACHE_BYTES: usize = 256 * 1024 * 1024;

static SHARED_STUB_GENERATION: AtomicU64 = AtomicU64::new(1 << 62);

#[derive(Debug)]
pub(crate) struct NamedPipeConnector {
    backend: Arc<Aarch64Backend>,
    compatible: AtomicBool,
    archives: RwLock<BTreeMap<ArchiveMapKey, ArchiveMapEntry>>,
    shared_images: RwLock<BTreeMap<ArchiveMapKey, Vec<Arc<WindowsSharedOwner>>>>,
    queried: SpinMutex<BTreeMap<SharedQueryKey, SharedQueryState>>,
    mapped_bytes: Arc<AtomicUsize>,
    queue: SpinMutex<ArtifactQueue>,
    event: ntdll::OwnedHandle,
    worker_started: AtomicBool,
    writer: SharedWriter,
}

impl NamedPipeConnector {
    fn new(backend: Arc<Aarch64Backend>) -> Option<Self> {
        Some(Self {
            backend,
            compatible: AtomicBool::new(true),
            archives: RwLock::new(BTreeMap::new()),
            shared_images: RwLock::new(BTreeMap::new()),
            queried: SpinMutex::new(BTreeMap::new()),
            mapped_bytes: Arc::new(AtomicUsize::new(0)),
            queue: SpinMutex::new(ArtifactQueue::default()),
            event: ntdll::create_event()?,
            worker_started: AtomicBool::new(false),
            writer: ntdll::current_cache_writer(),
        })
    }

    fn reserve_mapping(&self, bytes: usize) -> Option<MappingReservation> {
        let mut used = self.mapped_bytes.load(Ordering::Acquire);
        loop {
            let total = used.checked_add(bytes)?;
            if total > MAX_MAPPED_CACHE_BYTES {
                return None;
            }
            match self.mapped_bytes.compare_exchange_weak(
                used,
                total,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => used = actual,
            }
        }
        Some(MappingReservation {
            usage: Arc::clone(&self.mapped_bytes),
            bytes,
        })
    }

    pub(crate) fn forget_mappings(&self, range: Option<crate::volatile_metadata::AddressRange>) {
        let contains = |base| range.is_none_or(|range| (range.start..range.end).contains(&base));
        self.archives
            .write()
            .retain(|key, entry| !contains(key.image_base) || entry.owner.execute_in_place);
        self.shared_images.write().retain(|key, owners| {
            !contains(key.image_base) || owners.iter().any(|owner| owner.execute_in_place)
        });
        self.queried
            .lock()
            .retain(|key, _| !contains(key.image.image_base));
    }
}

#[derive(Debug)]
struct MappingReservation {
    usage: Arc<AtomicUsize>,
    bytes: usize,
}

impl Drop for MappingReservation {
    fn drop(&mut self) {
        self.usage.fetch_sub(self.bytes, Ordering::Release);
    }
}

#[derive(Debug)]
struct QueuedArtifact {
    key: ArtifactKey,
    artifact: PortableArtifact,
    byte_len: usize,
}

#[derive(Debug, Default)]
struct ArtifactQueue {
    entries: VecDeque<QueuedArtifact>,
    bytes: usize,
}

#[derive(Copy, Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct ArchiveMapKey {
    namespace: ArtifactNamespace,
    image: Digest,
    image_base: u64,
    shared_code_base: u64,
}

#[derive(Copy, Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct SharedQueryKey {
    image: ArchiveMapKey,
    generation: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SharedQueryState {
    Requested,
    Unavailable,
}

#[derive(Debug)]
struct ArchiveMapEntry {
    digest: Digest,
    owner: Arc<WindowsArchiveOwner>,
}

#[derive(Debug)]
struct WindowsArchiveOwner {
    mapping: ntdll::MappedSection,
    code: Range<usize>,
    entries: BTreeMap<Digest, WindowsArchiveEntry>,
    relocation_lock: SpinMutex<()>,
    execute_in_place: bool,
    _reservation: MappingReservation,
}

#[derive(Debug)]
struct WindowsArchiveEntry {
    layout: ImageArchiveEntryLayout,
    relocated: AtomicBool,
}

#[derive(Debug)]
struct WindowsSharedOwner {
    writable: ntdll::MappedSection,
    executable: Option<ntdll::MappedSection>,
    image: SharedImage,
    code: Range<usize>,
    stored_base: u64,
    initial_cursor: usize,
    execute_in_place: bool,
    executable_sync: SpinMutex<()>,
    _reservation: MappingReservation,
}

#[derive(Debug)]
struct RelocatedCodeOwner {
    words: Box<[u32]>,
}

unsafe impl MappedCodeOwner for RelocatedCodeOwner {
    fn base(&self) -> NonZeroU64 {
        NonZeroU64::new(self.words.as_ptr() as u64)
            .unwrap_or_else(|| unreachable!("relocated code address is non-zero"))
    }

    fn len(&self) -> usize {
        self.words.len() * core::mem::size_of::<u32>()
    }
}

impl WindowsSharedOwner {
    fn code_view(&self) -> &ntdll::MappedSection {
        self.executable.as_ref().unwrap_or(&self.writable)
    }

    fn synchronize_executable(&self, code: Range<usize>) {
        let Some(executable) = self.executable.as_ref() else {
            return;
        };
        let source = &self.writable.bytes()[code.clone()];
        if &executable.bytes()[code.clone()] == source {
            if code.end > self.initial_cursor {
                ntdll::flush_instruction_cache(executable.address() + code.start, code.len());
            }
            return;
        }
        let (prefix, words, suffix) = unsafe { source.align_to::<u32>() };
        if !prefix.is_empty() || !suffix.is_empty() {
            unreachable!("shared code is aligned");
        }
        let target = (executable.address() + code.start) as *mut u32;
        let mut modified = false;
        {
            let _sync = self.executable_sync.lock();
            for (index, &word) in words.iter().enumerate() {
                unsafe {
                    let slot = target.add(index);
                    if slot.read_volatile() != word {
                        slot.write_volatile(word);
                        modified = true;
                    }
                }
            }
        }
        if modified || code.end > self.initial_cursor {
            ntdll::flush_instruction_cache(executable.address() + code.start, code.len());
        }
    }
}

unsafe impl MappedCodeOwner for WindowsSharedOwner {
    fn base(&self) -> NonZeroU64 {
        NonZeroU64::new((self.code_view().address() + self.code.start) as u64)
            .unwrap_or_else(|| unreachable!("shared code address is non-zero"))
    }

    fn len(&self) -> usize {
        self.code.len()
    }
}

#[derive(Debug)]
struct WindowsSharedArtifact {
    owner: Arc<WindowsSharedOwner>,
    relocated: Option<Arc<RelocatedCodeOwner>>,
    ownership: MappedCodeOwnership,
    entry: SharedEntry,
    code: Range<usize>,
    execute_in_place: bool,
}

impl MappedArtifact for WindowsSharedArtifact {
    fn artifact_digest(&self) -> Digest {
        self.entry.artifact_digest()
    }

    fn code_start(&self) -> NonZeroU64 {
        if let Some(relocated) = self.relocated.as_ref() {
            return relocated.base();
        }
        NonZeroU64::new((self.owner.code_view().address() + self.code.start) as u64)
            .unwrap_or_else(|| unreachable!("shared entry address is non-zero"))
    }

    fn code_words(&self) -> &[u32] {
        if let Some(relocated) = self.relocated.as_ref() {
            return &relocated.words;
        }
        let code = &self.owner.code_view().bytes()[self.code.clone()];
        let (prefix, words, suffix) = unsafe { code.align_to::<u32>() };
        if !prefix.is_empty() || !suffix.is_empty() {
            unreachable!("shared code is aligned");
        }
        words
    }

    fn metadata(&self) -> &[u8] {
        self.entry.metadata().unwrap_or_default()
    }

    fn visit_guest_code(&self, visitor: &mut dyn FnMut(u64, &[u8]) -> bool) -> bool {
        self.entry.visit_guest_code(visitor).unwrap_or(false)
    }

    fn ownership(&self) -> MappedCodeOwnership {
        self.ownership.clone()
    }

    fn execute_in_place(&self) -> bool {
        self.execute_in_place
    }
}

#[derive(Debug)]
struct WindowsSharedLease {
    owner: Arc<WindowsSharedOwner>,
    key: ArtifactKey,
    bases: RelocationBases,
    requirements: ArtifactRequirements,
    execute_in_place: bool,
    writer: SharedWriter,
}

impl ArtifactLease for WindowsSharedLease {
    fn requirements(&self) -> ArtifactRequirements {
        self.requirements
    }

    fn publish(self: Box<Self>, artifact: PortableArtifact) {
        let target_bases = if self.owner.stored_base != 0 {
            RelocationBases::new(self.owner.stored_base, self.bases.shared_code_base())
        } else {
            self.bases
        };
        let Ok(code_words) = artifact.backend.relocate(&target_bases) else {
            return;
        };
        let Ok(SharedLookup::Vacant(reservation)) = self
            .owner
            .image
            .acquire_as(self.key.shared_entry_digest(), self.writer)
        else {
            return;
        };
        let Ok(entry) = reservation.publish_with_relocations(
            &code_words,
            &artifact.backend.metadata,
            &artifact.backend.relocations,
            &artifact.guest_code,
        ) else {
            return;
        };
        let Ok(code) = entry.code_range() else {
            return;
        };
        if self.execute_in_place
            && let Some(executable) = self.owner.executable.as_ref()
        {
            ntdll::flush_instruction_cache(executable.address() + code.start, code.len());
        }
    }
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
    execute_in_place: bool,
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

    fn execute_in_place(&self) -> bool {
        self.execute_in_place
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
                    let _ = ntdll::set_event(&self.event);
                }
                None
            }
        }
    }

    fn map_archive(
        &self,
        archive: &ArchiveResponse,
        key: ArtifactKey,
        bases: &RelocationBases,
    ) -> Option<ConnectorArtifact> {
        if archive.access == ArchiveAccess::SharedSection {
            return self.map_shared_image(archive, key, bases);
        }
        if archive.access != ArchiveAccess::Section
            || archive.generation != 0
            || archive.image != key.image
        {
            return None;
        }
        let map_key = archive_map_key(key, bases);
        if let Some(owner) = self
            .archives
            .read()
            .get(&map_key)
            .filter(|entry| entry.digest == archive.archive_digest)
            .map(|entry| Arc::clone(&entry.owner))
        {
            return cached_entry(owner, key.digest(), bases);
        }
        let length = usize::try_from(archive.archive_len).ok()?;
        let reservation = self.reserve_mapping(length)?;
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
            execute_in_place: ntdll::is_ec_code(mapping.address() + code.start),
            mapping,
            code,
            entries,
            relocation_lock: SpinMutex::new(()),
            _reservation: reservation,
        });
        {
            let mut archives = self.archives.write();
            // In-place entries may be held in active native frames.
            if let Some(existing) = archives.get(&map_key)
                && existing.owner.execute_in_place
            {
                return cached_entry(Arc::clone(&existing.owner), key.digest(), bases);
            }
            archives.insert(
                map_key,
                ArchiveMapEntry {
                    digest: archive.archive_digest,
                    owner: Arc::clone(&owner),
                },
            );
        }
        cached_entry(owner, key.digest(), bases)
    }

    fn map_shared_image(
        &self,
        archive: &ArchiveResponse,
        key: ArtifactKey,
        bases: &RelocationBases,
    ) -> Option<ConnectorArtifact> {
        let binding = shared_binding(bases);
        if archive.image != key.image || archive.archive_digest != binding {
            return None;
        }
        let map_key = archive_map_key(key, bases);
        let generation = usize::try_from(archive.generation).ok()?;
        {
            let images = self.shared_images.read();
            if let Some(owners) = images
                .get(&map_key)
                .filter(|owners| generation < owners.len())
            {
                return shared_entry(owners, key, bases, self.writer);
            }
        }
        let length = usize::try_from(archive.archive_len).ok()?;
        let mut reservation = self.reserve_mapping(length)?;
        let basename = valid_section_basename(&archive.location)?;
        let name = nt_object_name(basename)?;
        let writable = ntdll::map_named_shared_section(&name, length)?;
        let image = unsafe {
            SharedImage::open(
                &mut *writable.bytes_mut_ptr(),
                key.namespace.digest(),
                key.image,
                archive.archive_digest,
                archive.generation,
            )
            .ok()?
        };
        let code = image.data_range();
        let stub_range = image.stub_pool_range();
        let initial_cursor = image.data_cursor();
        let stored_base = image.claim_or_get_primary_image_base(bases.primary_image_base());
        let base_matches = stored_base != 0 && stored_base == bases.primary_image_base();
        let (executable, execute_in_place) =
            if base_matches && let Some(mut exec_reservation) = self.reserve_mapping(length) {
                let mapped = ntdll::map_named_ec_section(&name, length)?;
                let in_place = ntdll::is_ec_code(mapped.address() + code.start);
                if in_place {
                    reservation.bytes += exec_reservation.bytes;
                    exec_reservation.bytes = 0;
                }
                (in_place.then_some(mapped), in_place)
            } else {
                (None, false)
            };
        let owner = Arc::new(WindowsSharedOwner {
            writable,
            execute_in_place,
            executable,
            image,
            code,
            stored_base,
            initial_cursor,
            executable_sync: SpinMutex::new(()),
            _reservation: reservation,
        });
        let owners = {
            let mut images = self.shared_images.write();
            let owners = images.entry(map_key).or_default();
            if generation > owners.len() {
                return None;
            }
            if generation == owners.len() {
                if let Some(exec) = owner.executable.as_ref()
                    && let Ok(stub_len) = u32::try_from(stub_range.len())
                {
                    self.backend.on_code_region_published(CodeRegionStubPool {
                        region_start: exec.address() as u64,
                        region_end: (exec.address() + length) as u64,
                        stub_base: (exec.address() + stub_range.start) as u64,
                        stub_len,
                        generation: SHARED_STUB_GENERATION.fetch_add(1, Ordering::Relaxed),
                    });
                }
                owners.push(owner);
            }
            owners.clone()
        };
        shared_entry(&owners, key, bases, self.writer)
    }

    fn find_mapped(&self, key: ArtifactKey, bases: &RelocationBases) -> Option<ConnectorArtifact> {
        let map_key = archive_map_key(key, bases);
        {
            let images = self.shared_images.read();
            if let Some(owners) = images.get(&map_key) {
                return shared_entry(owners, key, bases, self.writer);
            }
        }
        let owner = self.archives.read().get(&map_key)?.owner.clone();
        cached_entry(owner, key.digest(), bases)
    }

    fn run_worker(&self) {
        let mut clients = BTreeMap::new();
        while self.compatible.load(Ordering::Acquire) && ntdll::wait_for_event(&self.event) {
            ntdll::delay(25);
            if !ntdll::reset_event(&self.event) {
                break;
            }
            while self.compatible.load(Ordering::Acquire) {
                let (namespace, batch) = {
                    let mut queue = self.queue.lock();
                    let Some(first) = queue.entries.front() else {
                        break;
                    };
                    let namespace = first.key.namespace.digest();
                    let mut batch_bytes = 0;
                    let mut count = 0;
                    for candidate in queue.entries.iter().take(MAX_BATCH_ARTIFACTS) {
                        if count != 0
                            && (candidate.key.namespace.digest() != namespace
                                || batch_bytes + candidate.byte_len > MAX_BATCH_BYTES)
                        {
                            break;
                        }
                        batch_bytes += candidate.byte_len;
                        count += 1;
                    }
                    let batch = queue.entries.drain(..count).collect();
                    queue.bytes -= batch_bytes;
                    (namespace, batch)
                };
                publish_queued(self, &mut clients, namespace, batch);
            }
        }
        self.worker_started.store(false, Ordering::Release);
        let pending = core::mem::take(&mut *self.queue.lock());
        drop(pending);
    }
}

fn valid_section_basename(location: &[u8]) -> Option<&str> {
    let basename = core::str::from_utf8(location).ok()?;
    (!basename.is_empty()
        && basename
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_')))
    .then_some(basename)
}

fn shared_entry(
    owners: &[Arc<WindowsSharedOwner>],
    key: ArtifactKey,
    bases: &RelocationBases,
    writer: SharedWriter,
) -> Option<ConnectorArtifact> {
    let shared_key = key.shared_entry_digest();
    let mut vacant = None;
    let mut busy = false;
    for owner in owners {
        for attempt in 0..2 {
            let Ok(found) = owner.image.find(shared_key) else {
                return Some(ConnectorArtifact::Unavailable);
            };
            match found {
                SharedFind::Hit(entry) => {
                    let code = entry.code_range().ok()?;
                    let execute_in_place = owner.execute_in_place;
                    let owner = Arc::clone(owner);
                    let (relocated, ownership) = if execute_in_place {
                        owner.synchronize_executable(code.clone());
                        (None, MappedCodeOwnership::new(Arc::clone(&owner))?)
                    } else {
                        let words = entry.relocate_code_words(bases).ok()?.into_boxed_slice();
                        let relocated_owner = Arc::new(RelocatedCodeOwner { words });
                        let ownership = MappedCodeOwnership::new(Arc::clone(&relocated_owner))?;
                        (Some(relocated_owner), ownership)
                    };
                    return Some(ConnectorArtifact::Mapped(Box::new(WindowsSharedArtifact {
                        owner,
                        relocated,
                        ownership,
                        entry,
                        code,
                        execute_in_place,
                    })));
                }
                SharedFind::Missing => {
                    vacant.get_or_insert_with(|| Arc::clone(owner));
                    break;
                }
                SharedFind::Busy(owner_writer) => {
                    if owner_writer == SharedWriter::default() {
                        break;
                    }
                    if attempt == 0 && !ntdll::cache_writer_is_alive(owner_writer)
                        && unsafe { owner.image.reclaim_writer(shared_key, owner_writer) } {
                            continue;
                        }
                    busy = true;
                    break;
                }
                SharedFind::Full => break,
            }
        }
    }
    if busy {
        return Some(ConnectorArtifact::Unavailable);
    }
    let owner = vacant?;
    let execute_in_place = owner.execute_in_place;
    Some(ConnectorArtifact::Lease(Box::new(WindowsSharedLease {
        owner,
        key,
        bases: *bases,
        requirements: ArtifactRequirements {
            lazy_tso_stubs: true,
            ..ArtifactRequirements::ALL
        },
        execute_in_place,
        writer,
    })))
}

fn shared_binding(bases: &RelocationBases) -> Digest {
    code_cache::address_binding(&RelocationBases::new(0, bases.shared_code_base()))
}

impl ArtifactConnector for NamedPipeConnector {
    fn is_available(&self) -> bool {
        self.compatible.load(Ordering::Acquire)
    }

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

    fn find_cached(&self, key: ArtifactKey, bases: &RelocationBases) -> Option<ConnectorArtifact> {
        NamedPipeConnector::find_mapped(self, key, bases)
    }

    fn query_cached(&self, key: ArtifactKey, bases: &RelocationBases) -> Option<ConnectorArtifact> {
        let map_key = archive_map_key(key, bases);
        let generation = self
            .shared_images
            .read()
            .get(&map_key)
            .and_then(|owners| u32::try_from(owners.len()).ok())
            .unwrap_or(0);
        // The service sizes each shared image by generation. A failed
        // preflight must be retried locally once another mapping is dropped.
        let used = self.mapped_bytes.load(Ordering::Acquire);
        if code_cache::shared_image_bytes_for_generation(generation)
            > MAX_MAPPED_CACHE_BYTES.saturating_sub(used)
        {
            return Some(ConnectorArtifact::Unavailable);
        }
        let query_key = SharedQueryKey {
            image: map_key,
            generation,
        };
        match self.queried.lock().entry(query_key) {
            alloc::collections::btree_map::Entry::Occupied(entry) => {
                return (*entry.get() == SharedQueryState::Unavailable)
                    .then_some(ConnectorArtifact::Unavailable);
            }
            alloc::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(SharedQueryState::Requested);
            }
        }
        let Some(mut client) = self.connect_client(map_key.namespace.digest()) else {
            self.queried.lock().remove(&query_key);
            return None;
        };
        let lookup = client.lookup_image(key.image, shared_binding(bases), generation);
        let archive = match lookup {
            Ok(ImageLookup::Archive(archive)) => archive,
            Ok(ImageLookup::Missing) => {
                self.queried
                    .lock()
                    .insert(query_key, SharedQueryState::Unavailable);
                return Some(ConnectorArtifact::Unavailable);
            }
            Err(_) => {
                self.queried.lock().remove(&query_key);
                return None;
            }
        };
        if archive.generation != generation {
            self.queried.lock().remove(&query_key);
            return None;
        }
        let access = archive.access;
        let entry = self.map_archive(&archive, key, bases);
        if entry.is_none() && access == ArchiveAccess::SharedSection {
            self.queried.lock().remove(&query_key);
        }
        entry
    }

    fn enqueue(&self, key: ArtifactKey, artifact: PortableArtifact) {
        if !self.is_available() || !self.worker_started.load(Ordering::Acquire) {
            return;
        }
        let Some(byte_len) = artifact.transport_len() else {
            return;
        };
        {
            let mut queue = self.queue.lock();
            if !self.is_available()
                || !self.worker_started.load(Ordering::Acquire)
                || byte_len > MAX_QUEUE_BYTES - queue.bytes
                || queue.entries.len() >= MAX_QUEUE_ARTIFACTS
            {
                return;
            }
            queue.bytes += byte_len;
            queue.entries.push_back(QueuedArtifact {
                key,
                artifact,
                byte_len,
            });
        }
        let _ = ntdll::set_event(&self.event);
    }

    fn reject(&self, key: ArtifactKey, artifact_digest: Digest) {
        let shared_key = key.shared_entry_digest();
        for (map_key, owners) in self.shared_images.read().iter() {
            if map_key.namespace == key.namespace && map_key.image == key.image {
                for owner in owners {
                    owner.image.reject(shared_key, artifact_digest);
                }
            }
        }
        self.archives.write().retain(|map_key, entry| {
            entry.owner.execute_in_place
                || map_key.namespace != key.namespace
                || map_key.image != key.image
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
    if let alloc::collections::btree_map::Entry::Vacant(entry) = clients.entry(namespace) {
        let Some(client) = connector.connect_client(namespace) else {
            return;
        };
        entry.insert(client);
    }
    let artifacts = batch
        .into_iter()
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
        return;
    }
    if clients
        .get_mut(&namespace)
        .is_some_and(|client| client.publish_batch(artifacts).is_err())
    {
        clients.remove(&namespace);
    }
}

fn archive_map_key(key: ArtifactKey, bases: &RelocationBases) -> ArchiveMapKey {
    ArchiveMapKey {
        namespace: key.namespace,
        image: key.image,
        image_base: bases.primary_image_base(),
        shared_code_base: bases.shared_code_base(),
    }
}

fn mapped_entry(
    owner: Arc<WindowsArchiveOwner>,
    key: Digest,
    bases: &RelocationBases,
) -> Option<Box<dyn MappedArtifact>> {
    let archive_entry = owner.entries.get(&key)?;
    if !archive_entry.relocated.load(Ordering::Acquire) {
        let _lock = owner.relocation_lock.lock();
        if !archive_entry.relocated.load(Ordering::Relaxed) {
            // SAFETY: relocation_lock serializes archive writes, and this entry is not published
            // until the release store below. Entry code ranges never overlap.
            let bytes = unsafe { &mut *owner.mapping.bytes_mut_ptr() };
            archive_entry.layout.apply_relocations(bytes, bases).ok()?;
            let code = archive_entry.layout.code_range();
            ntdll::flush_instruction_cache(owner.mapping.address() + code.start, code.len());
            archive_entry.relocated.store(true, Ordering::Release);
        }
    }
    let entry = archive_entry.layout.clone();
    let execute_in_place = owner.execute_in_place;
    let ownership = MappedCodeOwnership::new(Arc::clone(&owner))?;
    Some(Box::new(WindowsMappedArtifact {
        owner,
        ownership,
        entry,
        execute_in_place,
    }))
}

fn cached_entry(
    owner: Arc<WindowsArchiveOwner>,
    key: Digest,
    bases: &RelocationBases,
) -> Option<ConnectorArtifact> {
    mapped_entry(owner, key, bases).map(ConnectorArtifact::Mapped)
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

pub(crate) fn connect(
    backend: Arc<Aarch64Backend>,
) -> Option<ClientArtifactCache<NamedPipeConnector>> {
    ensure_service()
        .then(|| NamedPipeConnector::new(backend))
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
