use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use zerocopy::byteorder::little_endian::{U16, U64};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::{ArtifactKey, Digest, ImageArchiveBuilder, StoredArtifact};

const ARTIFACT_MAGIC: [u8; 4] = *b"C86A";
const ARTIFACT_VERSION: u16 = 2;
const HEADER_LEN: usize = size_of::<ArtifactFileHeader>();
const DEFAULT_MAX_TOTAL_BYTES: u64 = 4 * 1024 * 1024 * 1024;

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug)]
pub struct StoreConfig {
    pub root: PathBuf,
    pub max_artifact_bytes: usize,
    pub max_total_bytes: u64,
}

impl StoreConfig {
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            max_artifact_bytes: crate::MAX_PAYLOAD_LEN,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
        }
    }
}

#[derive(Debug)]
pub enum StoreError {
    Io(io::Error),
    TooLarge(usize),
    Corrupt,
    DigestMismatch,
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "cache store I/O failed: {error}"),
            Self::TooLarge(size) => write!(f, "artifact is too large: {size} bytes"),
            Self::Corrupt => f.write_str("cache artifact is corrupt"),
            Self::DigestMismatch => f.write_str("cache artifact digest mismatch"),
        }
    }
}

impl std::error::Error for StoreError {}

impl From<io::Error> for StoreError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

#[derive(Debug)]
pub struct ArtifactStore {
    config: StoreConfig,
    index: Mutex<StoreIndex>,
}

impl ArtifactStore {
    pub fn new(config: StoreConfig) -> Result<Self, StoreError> {
        fs::create_dir_all(&config.root)?;
        let index = StoreIndex::scan(&config.root)?;
        let store = Self {
            config,
            index: Mutex::new(index),
        };
        store.enforce_limit();
        Ok(store)
    }

    pub fn load(
        &self,
        namespace: Digest,
        key: Digest,
    ) -> Result<Option<StoredArtifact>, StoreError> {
        let path = self.artifact_path(namespace, key);
        let mut file = match File::open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(StoreError::Io(error)),
        };
        let metadata = file.metadata()?;
        let max_file_len = self
            .config
            .max_artifact_bytes
            .checked_add(HEADER_LEN)
            .ok_or(StoreError::TooLarge(usize::MAX))?;
        if metadata.len() > max_file_len as u64 || metadata.len() < HEADER_LEN as u64 {
            return Err(StoreError::Corrupt);
        }

        let mut header = [0; HEADER_LEN];
        file.read_exact(&mut header)?;
        let file_header =
            ArtifactFileHeader::ref_from_bytes(&header).map_err(|_| StoreError::Corrupt)?;
        let decoded = ArtifactHeader::from_file(file_header)?;
        if decoded.namespace != namespace || decoded.key != key {
            return Err(StoreError::Corrupt);
        }
        let len = usize::try_from(decoded.artifact_len).map_err(|_| StoreError::Corrupt)?;
        if len > self.config.max_artifact_bytes || metadata.len() != (HEADER_LEN + len) as u64 {
            return Err(StoreError::Corrupt);
        }
        let mut bytes = vec![0; len];
        file.read_exact(&mut bytes)?;
        if Digest::hash(&bytes) != decoded.artifact_digest {
            return Err(StoreError::DigestMismatch);
        }
        self.touch(&path, metadata.len());
        Ok(Some(StoredArtifact {
            digest: decoded.artifact_digest,
            bytes,
        }))
    }

    pub fn store(
        &self,
        namespace: Digest,
        key: Digest,
        artifact_digest: Digest,
        artifact: &[u8],
    ) -> Result<(), StoreError> {
        self.store_inner(namespace, key, None, artifact_digest, artifact)
    }

    pub fn store_keyed(
        &self,
        key: ArtifactKey,
        artifact_digest: Digest,
        artifact: &[u8],
    ) -> Result<(), StoreError> {
        self.store_inner(
            key.namespace.digest(),
            key.digest(),
            Some(key),
            artifact_digest,
            artifact,
        )
    }

    fn store_inner(
        &self,
        namespace: Digest,
        key: Digest,
        artifact_key: Option<ArtifactKey>,
        artifact_digest: Digest,
        artifact: &[u8],
    ) -> Result<(), StoreError> {
        if artifact.len() > self.config.max_artifact_bytes {
            return Err(StoreError::TooLarge(artifact.len()));
        }
        let stored_len = (HEADER_LEN as u64).saturating_add(artifact.len() as u64);
        if stored_len > self.config.max_total_bytes {
            return Err(StoreError::TooLarge(artifact.len()));
        }
        if Digest::hash(artifact) != artifact_digest {
            return Err(StoreError::DigestMismatch);
        }

        let path = self.artifact_path(namespace, key);
        if let Some(existing) = self.load(namespace, key)? {
            return if existing.digest == artifact_digest {
                Ok(())
            } else {
                Err(StoreError::DigestMismatch)
            };
        }
        let parent = path.parent().ok_or(StoreError::Corrupt)?;
        fs::create_dir_all(parent)?;
        let temporary = temporary_path(parent, key);
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&temporary)?;
        let header = ArtifactHeader {
            namespace,
            key,
            artifact_key,
            artifact_digest,
            artifact_len: artifact.len() as u64,
        };
        let write_result = (|| -> Result<(), StoreError> {
            let file_header = header.to_file();
            file.write_all(file_header.as_bytes())?;
            file.write_all(artifact)?;
            file.sync_all()?;
            drop(file);
            match fs::hard_link(&temporary, &path) {
                Ok(()) => {
                    let _ = fs::remove_file(&temporary);
                    self.touch(&path, stored_len);
                    self.enforce_limit();
                    Ok(())
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                    let _ = fs::remove_file(&temporary);
                    match self.load(namespace, key)? {
                        Some(existing) if existing.digest == artifact_digest => Ok(()),
                        Some(_) => Err(StoreError::DigestMismatch),
                        None => Err(StoreError::Io(error)),
                    }
                }
                Err(error) => Err(StoreError::Io(error)),
            }
        })();
        if write_result.is_err() {
            let _ = fs::remove_file(&temporary);
        }
        write_result
    }

    pub fn build_image_archive(
        &self,
        namespace: Digest,
        image: Digest,
    ) -> Result<Option<Vec<u8>>, StoreError> {
        let root = self.config.root.join(digest_text(namespace));
        let mut directories = vec![root];
        let mut artifacts = Vec::new();
        while let Some(directory) = directories.pop() {
            let entries = match fs::read_dir(directory) {
                Ok(entries) => entries,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => return Err(StoreError::Io(error)),
            };
            for entry in entries {
                let entry = entry?;
                let file_type = entry.file_type()?;
                if file_type.is_dir() {
                    directories.push(entry.path());
                    continue;
                }
                if !file_type.is_file()
                    || entry
                        .path()
                        .extension()
                        .is_none_or(|extension| extension != "c86a")
                {
                    continue;
                }
                let mut file = match File::open(entry.path()) {
                    Ok(file) => file,
                    Err(_) => continue,
                };
                let mut encoded = [0; HEADER_LEN];
                if file.read_exact(&mut encoded).is_err() {
                    continue;
                }
                let Ok(file_header) = ArtifactFileHeader::ref_from_bytes(&encoded) else {
                    continue;
                };
                let Ok(header) = ArtifactHeader::from_file(file_header) else {
                    continue;
                };
                let Some(key) = header.artifact_key else {
                    continue;
                };
                if header.namespace != namespace || key.image != image {
                    continue;
                }
                let Some(artifact) = self.load(namespace, header.key)? else {
                    continue;
                };
                artifacts.push((key, artifact.bytes));
            }
        }
        if artifacts.is_empty() {
            return Ok(None);
        }
        let mut builder = ImageArchiveBuilder::new(namespace, image);
        for (key, artifact) in artifacts {
            builder
                .push(key, &artifact)
                .map_err(|_| StoreError::Corrupt)?;
        }
        builder.finish().map(Some).map_err(|_| StoreError::Corrupt)
    }

    pub fn remove(&self, namespace: Digest, key: Digest) -> Result<(), StoreError> {
        let path = self.artifact_path(namespace, key);
        match fs::remove_file(&path) {
            Ok(()) => {
                self.forget(&path);
                Ok(())
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                self.forget(&path);
                Ok(())
            }
            Err(error) => Err(StoreError::Io(error)),
        }
    }

    pub fn remove_if_digest(
        &self,
        namespace: Digest,
        key: Digest,
        artifact_digest: Digest,
    ) -> Result<bool, StoreError> {
        let Some(artifact) = self.load(namespace, key)? else {
            return Ok(false);
        };
        if artifact.digest != artifact_digest {
            return Ok(false);
        }
        self.remove(namespace, key)?;
        Ok(true)
    }

    fn artifact_path(&self, namespace: Digest, key: Digest) -> PathBuf {
        let namespace_hex = digest_text(namespace);
        let key_hex = digest_text(key);
        self.config
            .root
            .join(namespace_hex)
            .join(&key_hex[..2])
            .join(format!("{key_hex}.c86a"))
    }

    fn touch(&self, path: &Path, bytes: u64) {
        self.index
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .touch(path.to_path_buf(), bytes);
    }

    fn forget(&self, path: &Path) {
        self.index
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(path);
    }

    fn enforce_limit(&self) {
        loop {
            let victim = self
                .index
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .pop_oldest_over(self.config.max_total_bytes);
            let Some(victim) = victim else {
                break;
            };
            if let Err(error) = fs::remove_file(&victim.path)
                && error.kind() != io::ErrorKind::NotFound
            {
                self.index
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .restore(victim);
                break;
            }
        }
    }
}

#[derive(Clone, Debug)]
struct IndexedArtifact {
    path: PathBuf,
    bytes: u64,
    age: u64,
}

#[derive(Debug, Default)]
struct StoreIndex {
    total_bytes: u64,
    next_age: u64,
    entries: HashMap<PathBuf, IndexedArtifact>,
    ages: BTreeMap<(u64, PathBuf), ()>,
}

impl StoreIndex {
    fn scan(root: &Path) -> Result<Self, StoreError> {
        let mut index = Self::default();
        let mut directories = vec![root.to_path_buf()];
        while let Some(directory) = directories.pop() {
            for entry in fs::read_dir(directory)? {
                let entry = entry?;
                let file_type = entry.file_type()?;
                if file_type.is_dir() {
                    directories.push(entry.path());
                    continue;
                }
                let path = entry.path();
                if !file_type.is_file()
                    || path.extension().is_none_or(|extension| extension != "c86a")
                {
                    continue;
                }
                let metadata = entry.metadata()?;
                let age = metadata
                    .modified()
                    .ok()
                    .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                    .map_or(0, |duration| duration.as_nanos() as u64);
                index.insert_at(path, metadata.len(), age);
            }
        }
        Ok(index)
    }

    fn touch(&mut self, path: PathBuf, bytes: u64) {
        let age = self.next_age();
        self.insert_at(path, bytes, age);
    }

    fn insert_at(&mut self, path: PathBuf, bytes: u64, age: u64) {
        if let Some(previous) = self.entries.remove(&path) {
            self.total_bytes = self.total_bytes.saturating_sub(previous.bytes);
            self.ages.remove(&(previous.age, previous.path));
        }
        self.next_age = self.next_age.max(age.saturating_add(1));
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        let artifact = IndexedArtifact {
            path: path.clone(),
            bytes,
            age,
        };
        self.ages.insert((age, path.clone()), ());
        self.entries.insert(path, artifact);
    }

    fn remove(&mut self, path: &Path) {
        if let Some(previous) = self.entries.remove(path) {
            self.total_bytes = self.total_bytes.saturating_sub(previous.bytes);
            self.ages.remove(&(previous.age, previous.path));
        }
    }

    fn pop_oldest_over(&mut self, limit: u64) -> Option<IndexedArtifact> {
        if self.total_bytes <= limit {
            return None;
        }
        let (_, path) = self.ages.first_key_value()?.0.clone();
        let artifact = self.entries.remove(&path)?;
        self.ages.remove(&(artifact.age, path));
        self.total_bytes = self.total_bytes.saturating_sub(artifact.bytes);
        Some(artifact)
    }

    fn restore(&mut self, artifact: IndexedArtifact) {
        self.insert_at(artifact.path, artifact.bytes, artifact.age);
    }

    fn next_age(&mut self) -> u64 {
        let age = self.next_age;
        self.next_age = self.next_age.wrapping_add(1).max(1);
        age
    }
}

#[derive(Copy, Clone)]
struct ArtifactHeader {
    namespace: Digest,
    key: Digest,
    artifact_key: Option<ArtifactKey>,
    artifact_digest: Digest,
    artifact_len: u64,
}

#[repr(C)]
#[derive(Copy, Clone, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned)]
struct ArtifactFileHeader {
    magic: [u8; 4],
    version: U16,
    has_key: u8,
    reserved: u8,
    namespace: [u8; Digest::LEN],
    key: [u8; Digest::LEN],
    artifact_digest: [u8; Digest::LEN],
    artifact_len: U64,
    artifact_key: [u8; ArtifactKey::ENCODED_LEN],
}

impl ArtifactHeader {
    fn to_file(self) -> ArtifactFileHeader {
        let mut artifact_key = [0; ArtifactKey::ENCODED_LEN];
        if let Some(key) = self.artifact_key {
            artifact_key = key.encode();
        }
        ArtifactFileHeader {
            magic: ARTIFACT_MAGIC,
            version: U16::new(ARTIFACT_VERSION),
            has_key: u8::from(self.artifact_key.is_some()),
            reserved: 0,
            namespace: *self.namespace.as_bytes(),
            key: *self.key.as_bytes(),
            artifact_digest: *self.artifact_digest.as_bytes(),
            artifact_len: U64::new(self.artifact_len),
            artifact_key,
        }
    }

    fn from_file(header: &ArtifactFileHeader) -> Result<Self, StoreError> {
        if header.magic != ARTIFACT_MAGIC {
            return Err(StoreError::Corrupt);
        }
        if header.version.get() != ARTIFACT_VERSION || header.has_key > 1 || header.reserved != 0 {
            return Err(StoreError::Corrupt);
        }
        let namespace = Digest::new(header.namespace);
        let stored_key = Digest::new(header.key);
        let artifact_digest = Digest::new(header.artifact_digest);
        let artifact_len = header.artifact_len.get();
        let artifact_key = if header.has_key == 0 {
            if header.artifact_key.iter().any(|byte| *byte != 0) {
                return Err(StoreError::Corrupt);
            }
            None
        } else {
            let key = ArtifactKey::decode(&header.artifact_key).ok_or(StoreError::Corrupt)?;
            if key.namespace.digest() != namespace || key.digest() != stored_key {
                return Err(StoreError::Corrupt);
            }
            Some(key)
        };
        Ok(Self {
            namespace,
            key: stored_key,
            artifact_key,
            artifact_digest,
            artifact_len,
        })
    }
}

fn digest_text(digest: Digest) -> String {
    String::from_utf8(digest.to_hex().to_vec()).unwrap_or_else(|_| unreachable!("hex is ASCII"))
}

fn temporary_path(parent: &Path, key: Digest) -> PathBuf {
    let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    parent.join(format!(
        ".{}.{}.{}.tmp",
        digest_text(key),
        std::process::id(),
        sequence
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Aarch64Artifact, GuestCodeRange, ImageArchive, VerifiedArtifact};

    fn test_root(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "cross86-cache-{name}-{}-{}",
            std::process::id(),
            TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ))
    }

    fn archive_artifact(rva: u64, byte: u8) -> Vec<u8> {
        let backend = Aarch64Artifact {
            code_words: vec![0xd65f_03c0],
            relocations: Vec::new(),
            metadata: vec![byte],
        }
        .encode()
        .unwrap_or_else(|error| panic!("backend artifact failed: {error}"));
        VerifiedArtifact {
            guest_code: vec![GuestCodeRange {
                rva,
                bytes: vec![byte],
            }],
            backend,
        }
        .encode()
        .unwrap_or_else(|error| panic!("verified artifact failed: {error}"))
    }

    #[test]
    fn store_round_trips_and_separates_namespaces() {
        let root = test_root("roundtrip");
        let store = match ArtifactStore::new(StoreConfig::new(&root)) {
            Ok(store) => store,
            Err(error) => panic!("store setup failed: {error}"),
        };
        let namespace = Digest::hash(b"namespace");
        let other_namespace = Digest::hash(b"other namespace");
        let key = Digest::hash(b"key");
        let artifact = b"portable artifact";
        let digest = Digest::hash(artifact);
        if let Err(error) = store.store(namespace, key, digest, artifact) {
            panic!("store failed: {error}");
        }
        let loaded = match store.load(namespace, key) {
            Ok(Some(loaded)) => loaded,
            result => panic!("load failed: {result:?}"),
        };
        assert_eq!(loaded.bytes, artifact);
        assert!(matches!(store.load(other_namespace, key), Ok(None)));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn store_rejects_digest_mismatch() {
        let root = test_root("digest");
        let store = match ArtifactStore::new(StoreConfig::new(&root)) {
            Ok(store) => store,
            Err(error) => panic!("store setup failed: {error}"),
        };
        assert!(matches!(
            store.store(
                Digest::hash(b"namespace"),
                Digest::hash(b"key"),
                Digest::hash(b"wrong"),
                b"artifact"
            ),
            Err(StoreError::DigestMismatch)
        ));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn keyed_entries_form_one_image_archive() {
        let root = test_root("image-archive");
        let store = ArtifactStore::new(StoreConfig::new(&root))
            .unwrap_or_else(|error| panic!("store setup failed: {error}"));
        let mut first = crate::key::test_artifact_key(b"namespace", b"first");
        first.entry_rva = 0x1000;
        first.guest_code = Digest::hash(b"first guest");
        let mut second = crate::key::test_artifact_key(b"namespace", b"second");
        second.image = first.image;
        second.entry_rva = 0x2000;
        second.guest_code = Digest::hash(b"second guest");
        for (key, byte) in [(first, 1), (second, 2)] {
            let artifact = archive_artifact(key.entry_rva, byte);
            store
                .store_keyed(key, Digest::hash(&artifact), &artifact)
                .unwrap_or_else(|error| panic!("keyed store failed: {error}"));
        }

        let bytes = store
            .build_image_archive(first.namespace.digest(), first.image)
            .unwrap_or_else(|error| panic!("archive build failed: {error}"))
            .unwrap_or_else(|| panic!("archive was not built"));
        let archive = ImageArchive::parse(&bytes)
            .unwrap_or_else(|error| panic!("archive parse failed: {error}"));
        assert_eq!(archive.len(), 2);
        assert!(archive.find(first.digest()).is_some());
        assert!(archive.find(second.digest()).is_some());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn conditional_remove_preserves_a_different_artifact_digest() {
        let root = test_root("conditional-remove");
        let store = ArtifactStore::new(StoreConfig::new(&root))
            .unwrap_or_else(|error| panic!("store setup failed: {error}"));
        let namespace = Digest::hash(b"namespace");
        let key = Digest::hash(b"key");
        let artifact = b"artifact";
        let digest = Digest::hash(artifact);
        store
            .store(namespace, key, digest, artifact)
            .unwrap_or_else(|error| panic!("store failed: {error}"));

        assert!(matches!(
            store.remove_if_digest(namespace, key, Digest::hash(b"different")),
            Ok(false)
        ));
        assert!(matches!(store.load(namespace, key), Ok(Some(_))));
        assert!(matches!(
            store.remove_if_digest(namespace, key, digest),
            Ok(true)
        ));
        assert!(matches!(store.load(namespace, key), Ok(None)));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn store_evicts_the_least_recently_used_artifact_at_capacity() {
        let root = test_root("capacity");
        let mut config = StoreConfig::new(&root);
        config.max_total_bytes = (HEADER_LEN as u64 + 4) * 2;
        let store = match ArtifactStore::new(config) {
            Ok(store) => store,
            Err(error) => panic!("store setup failed: {error}"),
        };
        let namespace = Digest::hash(b"namespace");
        let keys = [
            Digest::hash(b"first"),
            Digest::hash(b"second"),
            Digest::hash(b"third"),
        ];
        for (key, artifact) in [(keys[0], b"one!"), (keys[1], b"two!")] {
            if let Err(error) = store.store(namespace, key, Digest::hash(artifact), artifact) {
                panic!("initial store failed: {error}");
            }
        }
        assert!(matches!(store.load(namespace, keys[0]), Ok(Some(_))));
        if let Err(error) = store.store(namespace, keys[2], Digest::hash(b"tri!"), b"tri!") {
            panic!("capacity store failed: {error}");
        }

        assert!(matches!(store.load(namespace, keys[0]), Ok(Some(_))));
        assert!(matches!(store.load(namespace, keys[1]), Ok(None)));
        assert!(matches!(store.load(namespace, keys[2]), Ok(Some(_))));
        let _ = fs::remove_dir_all(root);
    }
}
