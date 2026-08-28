use std::collections::HashMap;
use std::ffi::OsString;
use std::fs::File;
use std::num::NonZeroU64;
use std::ops::Range;
use std::os::unix::ffi::OsStringExt;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use code_cache::{
    ArchiveAccess, ArchiveResponse, ArtifactKey, CacheClient, Digest, ImageArchive,
    ImageArchiveEntryLayout, RelocationResolver, default_unix_socket_path,
};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use memmap2::Mmap;
use memmap2::{MmapMut, MmapOptions};
use runtime::artifact_cache::{ArtifactAcquire, ArtifactCache, MappedArtifact};
use runtime::code::{MappedCodeOwner, MappedCodeOwnership};

use crate::{ArtifactConnector, ClientArtifactCache};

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
    pub fn with_acquire_wait(mut self, wait: Duration) -> Self {
        self.inner = self.inner.with_acquire_wait(wait);
        self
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
}

impl UnixConnector {
    fn new(socket: impl Into<PathBuf>) -> Self {
        Self {
            socket: socket.into(),
            archives: Mutex::new(HashMap::new()),
        }
    }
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
struct UnixArchiveOwner {
    mapping: UnixExecutableMapping,
    code: Range<usize>,
    entries: HashMap<Digest, ImageArchiveEntryLayout>,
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

impl ArtifactConnector for UnixConnector {
    type Stream = UnixStream;

    fn connect(&self, namespace: Digest) -> Option<CacheClient<Self::Stream>> {
        CacheClient::connect_if_available(&self.socket, namespace)
    }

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
            return mapped_entry(owner, key.digest());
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
        if Digest::hash(&mapping) != archive.archive_digest {
            return None;
        }
        let parsed = ImageArchive::parse(&mapping).ok()?;
        if parsed.namespace() != key.namespace.digest() || parsed.image() != key.image {
            return None;
        }
        let code = parsed.code_range().ok()?;
        let layouts = parsed.entry_layouts().ok()?;
        for layout in &layouts {
            layout.apply_relocations(&mut mapping, resolver).ok()?;
        }
        let mapping = finish_mapping(mapping)?;
        sync_instruction_visibility(mapping.as_ptr() as usize + code.start, code.len());
        let entries = layouts
            .into_iter()
            .map(|layout| (layout.key(), layout))
            .collect();
        let owner = Arc::new(UnixArchiveOwner {
            mapping,
            code,
            entries,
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
        mapped_entry(owner, key.digest())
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
        mapped_entry(owner, key.digest())
    }
}

fn mapped_entry(owner: Arc<UnixArchiveOwner>, key: Digest) -> Option<Box<dyn MappedArtifact>> {
    let entry = owner.entries.get(&key)?.clone();
    let ownership = MappedCodeOwnership::new(Arc::clone(&owner))?;
    Some(Box::new(UnixMappedArtifact {
        owner,
        ownership,
        entry,
    }))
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
        GuestCodeRange, GuestMode, ServiceConfig, VerifiedArtifact,
    };
    use std::fmt;
    use std::fs;
    use std::os::unix::net::UnixListener;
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

    fn cache_artifact(key: ArtifactKey, byte: u8) -> Vec<u8> {
        let backend = must(
            Aarch64Artifact {
                code_words: vec![0xd65f_03c0],
                relocations: Vec::new(),
                metadata: vec![byte],
            }
            .encode(),
            "encode backend artifact",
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
            "encode verified artifact",
        )
    }

    fn assert_mapped(hit: &dyn MappedArtifact, key: ArtifactKey, artifact: &[u8], byte: u8) {
        assert_eq!(hit.artifact_digest(), Digest::hash(artifact));
        assert_eq!(hit.code_words(), &[0xd65f_03c0]);
        assert_eq!(hit.metadata(), &[byte]);
        let mut visited = false;
        assert!(hit.visit_guest_code(&mut |rva, bytes| {
            visited = rva == key.entry_rva && bytes == [byte];
            visited
        }));
        assert!(visited);
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        unsafe {
            // SAFETY: the mapped entry is live and Unix targets retain write permission for linking.
            core::ptr::write_volatile(hit.code_start().get() as *mut u32, hit.code_words()[0]);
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
    fn lease_publish_is_visible_to_a_new_process_connection() {
        let sequence = TEST_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "cross86-provider-{}-{sequence}",
            std::process::id()
        ));
        let socket = root.join("service.sock");
        must(fs::create_dir_all(&root), "create test root");
        let listener = must(UnixListener::bind(&socket), "bind test service");
        let service = Arc::new(must(
            CacheService::new(ServiceConfig::new(root.join("artifacts"))),
            "create cache service",
        ));
        let server = {
            let service = Arc::clone(&service);
            thread::spawn(move || {
                let (mut stream, _) = must(listener.accept(), "accept client");
                must(service.serve_connection(&mut stream), "serve client");
            })
        };
        let provider = UnixArtifactCache::new(&socket);
        let key = key();
        let artifact = cache_artifact(key, 1);

        match provider.acquire(key, &TestResolver) {
            ArtifactAcquire::Lease(lease) => lease.publish(artifact.clone()),
            result => panic!("expected lease, got {result:?}"),
        }
        thread::sleep(Duration::from_millis(60));
        match provider.acquire(key, &TestResolver) {
            ArtifactAcquire::Mapped(hit) => assert_mapped(hit.as_ref(), key, &artifact, 1),
            result => panic!("expected hit, got {result:?}"),
        }
        provider.reject(key, Digest::hash(&artifact));

        let replacement = cache_artifact(key, 2);
        match provider.acquire(key, &TestResolver) {
            ArtifactAcquire::Lease(lease) => lease.publish(replacement.clone()),
            result => panic!("expected replacement lease, got {result:?}"),
        }
        thread::sleep(Duration::from_millis(60));
        match provider.acquire(key, &TestResolver) {
            ArtifactAcquire::Mapped(hit) => assert_mapped(hit.as_ref(), key, &replacement, 2),
            result => panic!("expected replacement hit, got {result:?}"),
        }

        drop(provider);
        must(server.join(), "join service thread");
        let _ = fs::remove_dir_all(root);
    }
}
