use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use zerocopy::byteorder::little_endian::{U16, U32, U64};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::ImageArchiveBuilder;
use crate::image_log::{
    IMAGE_LOG_ARTIFACT, IMAGE_LOG_MAGIC, IMAGE_LOG_REJECTION, IMAGE_LOG_VERSION, ImageLogRecord,
};
use crate::{ArtifactKey, Digest};

const ARTIFACT_MAGIC: [u8; 4] = *b"C86A";
const ARTIFACT_VERSION: u16 = 2;
const HEADER_LEN: usize = size_of::<ArtifactFileHeader>();
const IMAGE_LOG_LOCK_COUNT: usize = 64;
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
    image_logs: Box<[Mutex<()>]>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StoredArtifact {
    pub digest: Digest,
    pub bytes: Vec<u8>,
}

pub(crate) struct ImageLogArtifact<'a> {
    pub(crate) key: ArtifactKey,
    pub(crate) digest: Digest,
    pub(crate) bytes: &'a [u8],
}

#[derive(Debug)]
pub(crate) struct BuiltImageArchive {
    pub(crate) bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
pub(crate) struct PublishedImageArchive {
    pub(crate) path: PathBuf,
    pub(crate) digest: Digest,
    pub(crate) len: u64,
}

#[derive(Clone, Debug)]
pub(crate) struct PublishedImageLog {
    pub(crate) path: PathBuf,
    pub(crate) digest: Digest,
    pub(crate) len: u64,
}

impl ArtifactStore {
    pub fn new(config: StoreConfig) -> Result<Self, StoreError> {
        fs::create_dir_all(&config.root)?;
        let index = StoreIndex::scan(&config.root)?;
        let store = Self {
            config,
            index: Mutex::new(index),
            image_logs: (0..IMAGE_LOG_LOCK_COUNT)
                .map(|_| Mutex::new(()))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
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
        if decoded.key.namespace.digest() != namespace || decoded.key.digest() != key {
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

    pub fn store_keyed(
        &self,
        key: ArtifactKey,
        artifact_digest: Digest,
        artifact: &[u8],
    ) -> Result<(), StoreError> {
        let namespace = key.namespace.digest();
        let key_digest = key.digest();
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

        let path = self.artifact_path(namespace, key_digest);
        if let Some(existing) = self.load(namespace, key_digest)? {
            return if existing.digest == artifact_digest {
                Ok(())
            } else {
                Err(StoreError::DigestMismatch)
            };
        }
        let parent = path.parent().ok_or(StoreError::Corrupt)?;
        fs::create_dir_all(parent)?;
        let temporary = temporary_path(parent, key_digest);
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&temporary)?;
        let header = ArtifactHeader {
            key,
            artifact_digest,
            artifact_len: artifact.len() as u64,
        };
        let write_result = (|| -> Result<(), StoreError> {
            let file_header = header.to_file();
            file.write_all(file_header.as_bytes())?;
            file.write_all(artifact)?;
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
                    match self.load(namespace, key_digest)? {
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

    pub(crate) fn append_image_artifacts(
        &self,
        namespace: Digest,
        image: Digest,
        artifacts: &[ImageLogArtifact<'_>],
    ) -> Result<u64, StoreError> {
        if artifacts.is_empty() {
            return Ok(0);
        }
        let mut encoded = Vec::new();
        for artifact in artifacts {
            if artifact.key.namespace.digest() != namespace
                || artifact.key.image != image
                || artifact.bytes.len() > self.config.max_artifact_bytes
                || Digest::hash(artifact.bytes) != artifact.digest
            {
                return Err(StoreError::DigestMismatch);
            }
            let artifact_len = u32::try_from(artifact.bytes.len())
                .map_err(|_| StoreError::TooLarge(artifact.bytes.len()))?;
            let record = ImageLogRecord {
                magic: IMAGE_LOG_MAGIC,
                version: U16::new(IMAGE_LOG_VERSION),
                kind: IMAGE_LOG_ARTIFACT,
                reserved: 0,
                key: artifact.key.encode(),
                artifact_digest: *artifact.digest.as_bytes(),
                artifact_len: U32::new(artifact_len),
            };
            encoded.extend_from_slice(record.as_bytes());
            encoded.extend_from_slice(artifact.bytes);
        }
        self.append_image_log(namespace, image, &encoded)
    }

    pub(crate) fn append_image_rejection(
        &self,
        key: ArtifactKey,
        artifact_digest: Digest,
    ) -> Result<(), StoreError> {
        let record = ImageLogRecord {
            magic: IMAGE_LOG_MAGIC,
            version: U16::new(IMAGE_LOG_VERSION),
            kind: IMAGE_LOG_REJECTION,
            reserved: 0,
            key: key.encode(),
            artifact_digest: *artifact_digest.as_bytes(),
            artifact_len: U32::new(0),
        };
        let _ = self.append_image_log(key.namespace.digest(), key.image, record.as_bytes())?;
        Ok(())
    }

    fn append_image_log(
        &self,
        namespace: Digest,
        image: Digest,
        bytes: &[u8],
    ) -> Result<u64, StoreError> {
        let _lock = self.image_logs[image_log_lock_index(namespace, image)]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let path = self.image_log_path(namespace, image);
        let parent = path.parent().ok_or(StoreError::Corrupt)?;
        fs::create_dir_all(parent)?;
        let mut file = open_locked_image_log_rw(&path)?;
        let current_len = file.metadata()?.len();
        let needs_repair = !self
            .index
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_log_repaired_at_len(&path, current_len);
        if needs_repair {
            file.seek(SeekFrom::Start(0))?;
            let mut existing = Vec::new();
            file.read_to_end(&mut existing)?;
            let valid_len = crate::image_log::valid_prefix_len(&existing, namespace, image);
            if valid_len < existing.len() {
                file.set_len(valid_len as u64)?;
            }
        }
        let start_len = file.seek(SeekFrom::End(0))?;
        if let Err(error) = file.write_all(bytes) {
            let _ = file.set_len(start_len);
            self.index
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .mark_log_unrepaired(&path);
            return Err(StoreError::Io(error));
        }
        let len = start_len.saturating_add(bytes.len() as u64);
        let log_generation = self
            .index
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .touch_repaired_log(path, len);
        drop(file);
        self.enforce_limit();
        Ok(log_generation)
    }

    pub(crate) fn image_log_generation(&self, namespace: Digest, image: Digest) -> Option<u64> {
        let path = self.image_log_path(namespace, image);
        let generation = self
            .index
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .log_generation(&path)?;
        path.is_file().then_some(generation)
    }

    pub(crate) fn publish_image_log(
        &self,
        namespace: Digest,
        image: Digest,
    ) -> Result<Option<PublishedImageLog>, StoreError> {
        let _lock = self.image_logs[image_log_lock_index(namespace, image)]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let path = self.image_log_path(namespace, image);
        let file = match File::open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(StoreError::Io(error)),
        };
        file.lock_shared()?;
        let len = file.metadata()?.len();
        drop(file);
        if len < size_of::<ImageLogRecord>() as u64 {
            return Ok(None);
        }
        let mut key = [0_u8; Digest::LEN * 2 + size_of::<u64>()];
        key[..Digest::LEN].copy_from_slice(namespace.as_bytes());
        key[Digest::LEN..Digest::LEN * 2].copy_from_slice(image.as_bytes());
        key[Digest::LEN * 2..].copy_from_slice(&len.to_le_bytes());
        self.touch(&path, len);
        Ok(Some(PublishedImageLog {
            path,
            digest: Digest::hash(&key),
            len,
        }))
    }

    pub(crate) fn build_image_archive(
        &self,
        namespace: Digest,
        image: Digest,
    ) -> Result<Option<BuiltImageArchive>, StoreError> {
        let root = self.config.root.join(digest_text(namespace));
        let mut directories = vec![root];
        let mut artifacts = HashMap::new();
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
                if header.key.namespace.digest() != namespace || header.key.image != image {
                    continue;
                }
                let Some(artifact) = self.load(namespace, header.key.digest())? else {
                    continue;
                };
                artifacts.insert(header.key.digest(), (header.key, artifact));
            }
        }
        let _log_lock = self.image_logs[image_log_lock_index(namespace, image)]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let log = read_locked_image_log(&self.image_log_path(namespace, image))?.unwrap_or_default();
        let mut offset = 0usize;
        while log.len().saturating_sub(offset) >= size_of::<ImageLogRecord>() {
            let end = offset + size_of::<ImageLogRecord>();
            let record = ImageLogRecord::ref_from_bytes(&log[offset..end])
                .map_err(|_| StoreError::Corrupt)?;
            if record.magic != IMAGE_LOG_MAGIC
                || record.version.get() != IMAGE_LOG_VERSION
                || record.reserved != 0
            {
                return Err(StoreError::Corrupt);
            }
            let key = ArtifactKey::decode(&record.key).ok_or(StoreError::Corrupt)?;
            if key.namespace.digest() != namespace || key.image != image {
                return Err(StoreError::Corrupt);
            }
            let artifact_len = record.artifact_len.get() as usize;
            let data_end = end.checked_add(artifact_len).ok_or(StoreError::Corrupt)?;
            if data_end > log.len() {
                break;
            }
            let artifact_digest = Digest::new(record.artifact_digest);
            match record.kind {
                IMAGE_LOG_ARTIFACT => {
                    let bytes = &log[end..data_end];
                    if bytes.is_empty() || Digest::hash(bytes) != artifact_digest {
                        return Err(StoreError::DigestMismatch);
                    }
                    artifacts.insert(
                        key.digest(),
                        (
                            key,
                            StoredArtifact {
                                digest: artifact_digest,
                                bytes: bytes.to_vec(),
                            },
                        ),
                    );
                }
                IMAGE_LOG_REJECTION if artifact_len == 0 => {
                    if artifacts
                        .get(&key.digest())
                        .is_some_and(|(_, artifact)| artifact.digest == artifact_digest)
                    {
                        artifacts.remove(&key.digest());
                    }
                }
                _ => return Err(StoreError::Corrupt),
            }
            offset = data_end;
        }
        if artifacts.is_empty() {
            return Ok(None);
        }
        let mut builder = ImageArchiveBuilder::new(namespace, image);
        for (key, artifact) in artifacts.into_values() {
            builder
                .push(key, &artifact.bytes)
                .map_err(|_| StoreError::Corrupt)?;
        }
        let bytes = builder.finish().map_err(|_| StoreError::Corrupt)?;
        Ok(Some(BuiltImageArchive { bytes }))
    }

    pub(crate) fn publish_image_archive(
        &self,
        namespace: Digest,
        image: Digest,
    ) -> Result<Option<PublishedImageArchive>, StoreError> {
        let Some(archive) = self.build_image_archive(namespace, image)? else {
            return Ok(None);
        };
        let digest = Digest::hash(&archive.bytes);
        let directory = self.config.root.join(digest_text(namespace)).join("images");
        fs::create_dir_all(&directory)?;
        let image_text = digest_text(image);
        let path = directory.join(format!("{image_text}-{}.c86i", digest_text(digest)));
        if !path.exists() {
            let temporary = temporary_path(&directory, digest);
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            let mut file = options.open(&temporary)?;
            let write_result = (|| -> Result<(), StoreError> {
                file.write_all(&archive.bytes)?;
                file.sync_all()?;
                drop(file);
                match fs::hard_link(&temporary, &path) {
                    Ok(()) => Ok(()),
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(()),
                    Err(error) => Err(StoreError::Io(error)),
                }
            })();
            let _ = fs::remove_file(&temporary);
            write_result?;
        }
        let len = archive.bytes.len() as u64;
        self.touch(&path, len);
        self.enforce_limit();
        if !path.is_file() {
            return Ok(None);
        }
        Ok(Some(PublishedImageArchive { path, digest, len }))
    }

    pub(crate) fn retire_image_archive(&self, archive: &PublishedImageArchive) {
        match fs::remove_file(&archive.path) {
            Ok(()) => self.forget(&archive.path),
            Err(error) if error.kind() == io::ErrorKind::NotFound => self.forget(&archive.path),
            Err(_) => {}
        }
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

    #[cfg(any(test, windows))]
    pub(crate) fn shared_image_path(
        &self,
        namespace: Digest,
        image: Digest,
        binding: Digest,
        generation: u32,
    ) -> PathBuf {
        self.config
            .root
            .join(digest_text(namespace))
            .join("shared")
            .join(digest_text(image))
            .join(format!("{}-{generation:08x}.c86s", digest_text(binding)))
    }

    #[cfg(any(test, windows))]
    pub(crate) fn track_shared_image(&self, path: &Path) -> Result<(), StoreError> {
        let bytes = stored_bytes(path, &fs::metadata(path)?);
        self.touch(path, bytes);
        self.enforce_limit();
        Ok(())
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

    pub(crate) fn image_log_path(&self, namespace: Digest, image: Digest) -> PathBuf {
        self.config
            .root
            .join(digest_text(namespace))
            .join("images")
            .join(format!("{}.c86l", digest_text(image)))
    }

    pub(crate) fn touch_existing(&self, path: &Path, bytes: u64) {
        self.touch(path, bytes);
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
    log_repaired: bool,
    log_generation: u64,
}

#[derive(Debug, Default)]
struct StoreIndex {
    total_bytes: u64,
    next_age: u64,
    next_log_generation: u64,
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
                let stored = path.extension().is_some_and(|extension| {
                    matches!(extension.to_str(), Some("c86a" | "c86i" | "c86l" | "c86s"))
                });
                if !file_type.is_file() || !stored {
                    continue;
                }
                let metadata = entry.metadata()?;
                let age = metadata
                    .modified()
                    .ok()
                    .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                    .map_or(0, |duration| duration.as_nanos() as u64);
                let bytes = stored_bytes(&path, &metadata);
                index.insert_at(path, bytes, age);
            }
        }
        Ok(index)
    }

    fn touch(&mut self, path: PathBuf, bytes: u64) {
        let age = self.next_age();
        self.insert_at(path, bytes, age);
    }

    fn touch_repaired_log(&mut self, path: PathBuf, bytes: u64) -> u64 {
        let age = self.next_age();
        let generation = self
            .entries
            .get(&path)
            .map(|entry| entry.log_generation)
            .filter(|&generation| generation != 0)
            .unwrap_or_else(|| self.allocate_log_generation());
        self.insert_full(path, bytes, age, true, generation);
        generation
    }

    fn is_log_repaired_at_len(&self, path: &Path, len: u64) -> bool {
        self.entries
            .get(path)
            .is_some_and(|entry| entry.log_repaired && entry.bytes == len)
    }

    fn mark_log_unrepaired(&mut self, path: &Path) {
        if let Some(entry) = self.entries.get_mut(path) {
            entry.log_repaired = false;
        }
    }

    fn log_generation(&self, path: &Path) -> Option<u64> {
        self.entries
            .get(path)
            .map(|entry| entry.log_generation)
            .filter(|&generation| generation != 0)
    }

    fn insert_at(&mut self, path: PathBuf, bytes: u64, age: u64) {
        let (repaired, generation) = self
            .entries
            .get(&path)
            .map(|entry| (entry.log_repaired, entry.log_generation))
            .unwrap_or_else(|| {
                let is_log = path.extension().is_some_and(|ext| ext == "c86l");
                let generation = if is_log {
                    self.allocate_log_generation()
                } else {
                    0
                };
                (false, generation)
            });
        self.insert_full(path, bytes, age, repaired, generation);
    }

    fn insert_full(
        &mut self,
        path: PathBuf,
        bytes: u64,
        age: u64,
        log_repaired: bool,
        log_generation: u64,
    ) {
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
            log_repaired,
            log_generation,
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
        self.insert_full(
            artifact.path,
            artifact.bytes,
            artifact.age,
            artifact.log_repaired,
            artifact.log_generation,
        );
    }

    fn next_age(&mut self) -> u64 {
        let age = self.next_age;
        self.next_age = self.next_age.wrapping_add(1).max(1);
        age
    }

    fn allocate_log_generation(&mut self) -> u64 {
        self.next_log_generation = self.next_log_generation.wrapping_add(1).max(1);
        self.next_log_generation
    }
}

fn open_locked_image_log_rw(path: &Path) -> io::Result<File> {
    for _ in 0..4 {
        let mut options = OpenOptions::new();
        options.create(true).read(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = options.open(path)?;
        file.lock()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let fd_meta = file.metadata()?;
            if let Ok(path_meta) = fs::metadata(path)
                && fd_meta.dev() == path_meta.dev()
                && fd_meta.ino() == path_meta.ino()
            {
                return Ok(file);
            }
            drop(file);
            continue;
        }
        #[cfg(not(unix))]
        {
            return Ok(file);
        }
    }
    let mut options = OpenOptions::new();
    options.create(true).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options.open(path)?;
    file.lock()?;
    Ok(file)
}

fn read_locked_image_log(path: &Path) -> io::Result<Option<Vec<u8>>> {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    file.lock_shared()?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(Some(bytes))
}

/// Bytes a stored file takes on disk. Shared images are created at their full
/// capacity and filled in place, so they count by allocated size: under Wine on
/// macOS they are sparse files.
fn stored_bytes(path: &Path, metadata: &fs::Metadata) -> u64 {
    let shared_image = path
        .extension()
        .is_some_and(|extension| extension == "c86s");
    shared_image
        .then(|| allocated_bytes(path, metadata))
        .flatten()
        .unwrap_or(metadata.len())
}

#[cfg(unix)]
fn allocated_bytes(_path: &Path, metadata: &fs::Metadata) -> Option<u64> {
    use std::os::unix::fs::MetadataExt;

    Some(metadata.blocks().saturating_mul(512))
}

#[cfg(windows)]
fn allocated_bytes(path: &Path, _metadata: &fs::Metadata) -> Option<u64> {
    use std::os::windows::io::AsRawHandle;

    use windows_sys::Win32::Storage::FileSystem::{
        FILE_STANDARD_INFO, FileStandardInfo, GetFileInformationByHandleEx,
    };

    let file = File::open(path).ok()?;
    let mut info = core::mem::MaybeUninit::<FILE_STANDARD_INFO>::uninit();
    // SAFETY: the buffer is a FILE_STANDARD_INFO of the size passed.
    let succeeded = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileStandardInfo,
            info.as_mut_ptr().cast(),
            size_of::<FILE_STANDARD_INFO>() as u32,
        )
    };
    if succeeded == 0 {
        return None;
    }
    // SAFETY: the call succeeded, so it filled the structure.
    u64::try_from(unsafe { info.assume_init() }.AllocationSize).ok()
}

#[cfg(not(any(unix, windows)))]
fn allocated_bytes(_path: &Path, _metadata: &fs::Metadata) -> Option<u64> {
    None
}

#[derive(Copy, Clone)]
struct ArtifactHeader {
    key: ArtifactKey,
    artifact_digest: Digest,
    artifact_len: u64,
}

#[repr(C)]
#[derive(Copy, Clone, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned)]
struct ArtifactFileHeader {
    magic: [u8; 4],
    version: U16,
    reserved: [u8; 2],
    artifact_digest: [u8; Digest::LEN],
    artifact_len: U64,
    key: [u8; ArtifactKey::ENCODED_LEN],
}

impl ArtifactHeader {
    fn to_file(self) -> ArtifactFileHeader {
        ArtifactFileHeader {
            magic: ARTIFACT_MAGIC,
            version: U16::new(ARTIFACT_VERSION),
            reserved: [0; 2],
            artifact_digest: *self.artifact_digest.as_bytes(),
            artifact_len: U64::new(self.artifact_len),
            key: self.key.encode(),
        }
    }

    fn from_file(header: &ArtifactFileHeader) -> Result<Self, StoreError> {
        if header.magic != ARTIFACT_MAGIC {
            return Err(StoreError::Corrupt);
        }
        if header.version.get() != ARTIFACT_VERSION || header.reserved != [0; 2] {
            return Err(StoreError::Corrupt);
        }
        let artifact_digest = Digest::new(header.artifact_digest);
        let artifact_len = header.artifact_len.get();
        let key = ArtifactKey::decode(&header.key).ok_or(StoreError::Corrupt)?;
        Ok(Self {
            key,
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

fn image_log_lock_index(namespace: Digest, image: Digest) -> usize {
    let namespace = u64::from_le_bytes(
        namespace.as_bytes()[..8]
            .try_into()
            .unwrap_or_else(|_| unreachable!()),
    );
    let image = u64::from_le_bytes(
        image.as_bytes()[..8]
            .try_into()
            .unwrap_or_else(|_| unreachable!()),
    );
    (namespace ^ image.rotate_left(17)) as usize & (IMAGE_LOG_LOCK_COUNT - 1)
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
        let artifact_key = crate::key::test_artifact_key(b"namespace", b"key");
        let namespace = artifact_key.namespace.digest();
        let other_namespace = Digest::hash(b"other namespace");
        let key = artifact_key.digest();
        let artifact = b"portable artifact";
        let digest = Digest::hash(artifact);
        if let Err(error) = store.store_keyed(artifact_key, digest, artifact) {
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
            store.store_keyed(
                crate::key::test_artifact_key(b"namespace", b"key"),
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

        let built = store
            .build_image_archive(first.namespace.digest(), first.image)
            .unwrap_or_else(|error| panic!("archive build failed: {error}"))
            .unwrap_or_else(|| panic!("archive was not built"));
        let archive = ImageArchive::parse(&built.bytes)
            .unwrap_or_else(|error| panic!("archive parse failed: {error}"));
        assert_eq!(archive.len(), 2);
        assert!(archive.find(first.digest()).is_some());
        assert!(archive.find(second.digest()).is_some());
        let published = store
            .publish_image_archive(first.namespace.digest(), first.image)
            .unwrap_or_else(|error| panic!("archive publish failed: {error}"))
            .unwrap_or_else(|| panic!("archive was not published"));
        let published_bytes = fs::read(&published.path)
            .unwrap_or_else(|error| panic!("archive read failed: {error}"));
        assert_eq!(Digest::hash(&published_bytes), published.digest);
        assert_eq!(published_bytes.len() as u64, published.len);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn image_log_batches_survive_restart_and_rejection() {
        let root = test_root("image-log");
        let store = ArtifactStore::new(StoreConfig::new(&root))
            .unwrap_or_else(|error| panic!("store setup failed: {error}"));
        let mut first = crate::key::test_artifact_key(b"namespace", b"first-log");
        first.entry_rva = 0x1000;
        let mut second = crate::key::test_artifact_key(b"namespace", b"second-log");
        second.image = first.image;
        second.entry_rva = 0x2000;
        let first_artifact = archive_artifact(first.entry_rva, 1);
        let second_artifact = archive_artifact(second.entry_rva, 2);
        store
            .append_image_artifacts(
                first.namespace.digest(),
                first.image,
                &[
                    ImageLogArtifact {
                        key: first,
                        digest: Digest::hash(&first_artifact),
                        bytes: &first_artifact,
                    },
                    ImageLogArtifact {
                        key: second,
                        digest: Digest::hash(&second_artifact),
                        bytes: &second_artifact,
                    },
                ],
            )
            .unwrap_or_else(|error| panic!("append image batch failed: {error}"));
        drop(store);

        let store = ArtifactStore::new(StoreConfig::new(&root))
            .unwrap_or_else(|error| panic!("reopen store failed: {error}"));
        let built = store
            .build_image_archive(first.namespace.digest(), first.image)
            .unwrap_or_else(|error| panic!("build image archive failed: {error}"))
            .unwrap_or_else(|| panic!("image archive is missing"));
        let archive = ImageArchive::parse(&built.bytes)
            .unwrap_or_else(|error| panic!("parse image archive failed: {error}"));
        assert_eq!(archive.len(), 2);
        store
            .append_image_rejection(first, Digest::hash(&first_artifact))
            .unwrap_or_else(|error| panic!("append image rejection failed: {error}"));
        let built = store
            .build_image_archive(first.namespace.digest(), first.image)
            .unwrap_or_else(|error| panic!("rebuild image archive failed: {error}"))
            .unwrap_or_else(|| panic!("rebuilt image archive is missing"));
        let archive = ImageArchive::parse(&built.bytes)
            .unwrap_or_else(|error| panic!("parse rebuilt image archive failed: {error}"));
        assert!(archive.find(first.digest()).is_none());
        assert!(archive.find(second.digest()).is_some());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn conditional_remove_preserves_a_different_artifact_digest() {
        let root = test_root("conditional-remove");
        let store = ArtifactStore::new(StoreConfig::new(&root))
            .unwrap_or_else(|error| panic!("store setup failed: {error}"));
        let artifact_key = crate::key::test_artifact_key(b"namespace", b"key");
        let namespace = artifact_key.namespace.digest();
        let key = artifact_key.digest();
        let artifact = b"artifact";
        let digest = Digest::hash(artifact);
        store
            .store_keyed(artifact_key, digest, artifact)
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
        let namespace = crate::key::test_artifact_key(b"namespace", b"first")
            .namespace
            .digest();
        let keys = [
            crate::key::test_artifact_key(b"namespace", b"first"),
            crate::key::test_artifact_key(b"namespace", b"second"),
            crate::key::test_artifact_key(b"namespace", b"third"),
        ];
        for (key, artifact) in [(keys[0], b"one!"), (keys[1], b"two!")] {
            if let Err(error) = store.store_keyed(key, Digest::hash(artifact), artifact) {
                panic!("initial store failed: {error}");
            }
        }
        assert!(matches!(
            store.load(namespace, keys[0].digest()),
            Ok(Some(_))
        ));
        if let Err(error) = store.store_keyed(keys[2], Digest::hash(b"tri!"), b"tri!") {
            panic!("capacity store failed: {error}");
        }

        assert!(matches!(
            store.load(namespace, keys[0].digest()),
            Ok(Some(_))
        ));
        assert!(matches!(store.load(namespace, keys[1].digest()), Ok(None)));
        assert!(matches!(
            store.load(namespace, keys[2].digest()),
            Ok(Some(_))
        ));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn shared_images_use_stable_paths_and_store_capacity() {
        let probe_root = test_root("shared-image-probe");
        fs::create_dir_all(&probe_root).unwrap();
        let probe = probe_root.join("probe.c86s");
        fs::write(&probe, [0; 40]).unwrap();
        let image_bytes = stored_bytes(&probe, &fs::metadata(&probe).unwrap());
        assert!(image_bytes > 0);
        let _ = fs::remove_dir_all(probe_root);

        let root = test_root("shared-images");
        let mut config = StoreConfig::new(&root);
        config.max_total_bytes = image_bytes * 2;
        let store = ArtifactStore::new(config.clone()).unwrap();
        let namespace = Digest::hash(b"namespace");
        let image = Digest::hash(b"image");
        let binding = Digest::hash(b"binding");
        let first = store.shared_image_path(namespace, image, binding, 0);
        let second = store.shared_image_path(namespace, image, binding, 1);
        let third = store.shared_image_path(namespace, image, binding, 2);
        assert_ne!(first, second);
        assert_eq!(
            first.extension().and_then(|value| value.to_str()),
            Some("c86s")
        );

        fs::create_dir_all(first.parent().unwrap()).unwrap();
        fs::write(&first, [1; 40]).unwrap();
        store.track_shared_image(&first).unwrap();
        fs::write(&second, [2; 40]).unwrap();
        store.track_shared_image(&second).unwrap();
        store.track_shared_image(&first).unwrap();
        fs::write(&third, [3; 40]).unwrap();
        store.track_shared_image(&third).unwrap();
        assert!(first.exists());
        assert!(!second.exists());
        assert!(third.exists());

        drop(store);
        config.max_total_bytes = image_bytes / 2;
        ArtifactStore::new(config).unwrap();
        assert!(!first.exists());
        assert!(!third.exists());
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn sparse_shared_images_count_by_allocated_size() {
        let root = test_root("sparse-shared-image");
        let mut config = StoreConfig::new(&root);
        config.max_total_bytes = 1024 * 1024;
        let store = ArtifactStore::new(config.clone()).unwrap();
        let path = store.shared_image_path(
            Digest::hash(b"namespace"),
            Digest::hash(b"image"),
            Digest::hash(b"binding"),
            0,
        );
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut file = File::create(&path).unwrap();
        file.set_len(64 * 1024 * 1024).unwrap();
        file.write_all(&[1; 4096]).unwrap();
        drop(file);

        store.track_shared_image(&path).unwrap();
        assert!(path.exists());
        drop(store);
        ArtifactStore::new(config).unwrap();
        assert!(path.exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn image_log_repairs_partial_tail_before_reopening_and_appending() {
        for partial_tail in [b"C86L\x01".as_slice(), b"C86L\x01\x00\x01\x00truncated".as_slice()] {
            let root = test_root("log-repair");
            let store = ArtifactStore::new(StoreConfig::new(&root))
                .unwrap_or_else(|error| panic!("create store: {error}"));
            let mut first = crate::key::test_artifact_key(b"namespace", b"first");
            first.entry_rva = 0x100;
            let mut second = crate::key::test_artifact_key(b"namespace", b"second");
            second.image = first.image;
            second.entry_rva = 0x200;
            let first_bytes = archive_artifact(0x100, 1);
            let second_bytes = archive_artifact(0x200, 2);
            let namespace = first.namespace.digest();

            store
                .append_image_artifacts(
                    namespace,
                    first.image,
                    &[ImageLogArtifact {
                        key: first,
                        digest: Digest::hash(&first_bytes),
                        bytes: &first_bytes,
                    }],
                )
                .unwrap_or_else(|error| panic!("append first: {error}"));

            let log_path = store.image_log_path(namespace, first.image);
            let mut file = OpenOptions::new()
                .append(true)
                .open(&log_path)
                .unwrap_or_else(|error| panic!("open log for partial tail: {error}"));
            file.write_all(partial_tail)
                .unwrap_or_else(|error| panic!("write partial tail: {error}"));
            drop(file);
            drop(store);

            let reopened = ArtifactStore::new(StoreConfig::new(&root))
                .unwrap_or_else(|error| panic!("reopen store: {error}"));
            reopened
                .append_image_artifacts(
                    namespace,
                    first.image,
                    &[ImageLogArtifact {
                        key: second,
                        digest: Digest::hash(&second_bytes),
                        bytes: &second_bytes,
                    }],
                )
                .unwrap_or_else(|error| panic!("append after repair: {error}"));

            let log_bytes = fs::read(&log_path)
                .unwrap_or_else(|error| panic!("read repaired log: {error}"));
            let index = crate::ImageLogIndex::parse(&log_bytes, namespace, first.image)
                .unwrap_or_else(|error| panic!("parse repaired log: {error}"));
            assert_eq!(index.len(), 2);
            assert!(index.find(first.digest()).is_some());
            assert!(index.find(second.digest()).is_some());

            let built = reopened
                .build_image_archive(namespace, first.image)
                .unwrap_or_else(|error| panic!("build archive after repair: {error}"));
            assert!(built.is_some());
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn two_stores_sharing_root_do_not_overwrite_same_image_log() {
        let root = test_root("shared-root-lock");
        let store_a = std::sync::Arc::new(
            ArtifactStore::new(StoreConfig::new(&root))
                .unwrap_or_else(|error| panic!("create store a: {error}")),
        );
        let store_b = std::sync::Arc::new(
            ArtifactStore::new(StoreConfig::new(&root))
                .unwrap_or_else(|error| panic!("create store b: {error}")),
        );
        let base_key = crate::key::test_artifact_key(b"namespace", b"shared-image");
        let namespace = base_key.namespace.digest();
        let image = base_key.image;

        let count_per_store = 12_u64;
        let a_ref = std::sync::Arc::clone(&store_a);
        let b_ref = std::sync::Arc::clone(&store_b);
        let t1 = std::thread::spawn(move || {
            for idx in 0..count_per_store {
                let mut k = base_key;
                k.entry_rva = 0x1000 + idx * 0x10;
                let bytes = archive_artifact(k.entry_rva, (idx + 1) as u8);
                a_ref
                    .append_image_artifacts(
                        namespace,
                        image,
                        &[ImageLogArtifact {
                            key: k,
                            digest: Digest::hash(&bytes),
                            bytes: &bytes,
                        }],
                    )
                    .unwrap_or_else(|error| panic!("store a append {idx}: {error}"));
            }
        });
        let t2 = std::thread::spawn(move || {
            for idx in 0..count_per_store {
                let mut k = base_key;
                k.entry_rva = 0x2000 + idx * 0x10;
                let bytes = archive_artifact(k.entry_rva, (idx + 100) as u8);
                b_ref
                    .append_image_artifacts(
                        namespace,
                        image,
                        &[ImageLogArtifact {
                            key: k,
                            digest: Digest::hash(&bytes),
                            bytes: &bytes,
                        }],
                    )
                    .unwrap_or_else(|error| panic!("store b append {idx}: {error}"));
            }
        });
        assert!(t1.join().is_ok());
        assert!(t2.join().is_ok());
        drop(store_a);
        drop(store_b);

        let reopened = ArtifactStore::new(StoreConfig::new(&root))
            .unwrap_or_else(|error| panic!("reopen shared store: {error}"));
        let log_bytes = fs::read(reopened.image_log_path(namespace, image))
            .unwrap_or_else(|error| panic!("read shared log: {error}"));
        let index = crate::ImageLogIndex::parse(&log_bytes, namespace, image)
            .unwrap_or_else(|error| panic!("parse shared log: {error}"));
        assert_eq!(index.len(), (count_per_store * 2) as usize);
        for idx in 0..count_per_store {
            let mut ka = base_key;
            ka.entry_rva = 0x1000 + idx * 0x10;
            let mut kb = base_key;
            kb.entry_rva = 0x2000 + idx * 0x10;
            assert!(index.find(ka.digest()).is_some());
            assert!(index.find(kb.digest()).is_some());
        }
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn repaired_log_tracking_stays_bounded_across_rotating_images() {
        let root = test_root("bounded-repaired-logs");
        let mut config = StoreConfig::new(&root);
        config.max_total_bytes = 2048;
        let store = ArtifactStore::new(config)
            .unwrap_or_else(|error| panic!("create store: {error}"));
        let base_key = crate::key::test_artifact_key(b"namespace", b"rotate");
        let namespace = base_key.namespace.digest();
        let payload = archive_artifact(0x100, 7);

        for idx in 0_u32..32 {
            let mut k = base_key;
            k.image = Digest::hash(&idx.to_le_bytes());
            store
                .append_image_artifacts(
                    namespace,
                    k.image,
                    &[ImageLogArtifact {
                        key: k,
                        digest: Digest::hash(&payload),
                        bytes: &payload,
                    }],
                )
                .unwrap_or_else(|error| panic!("append image {idx}: {error}"));
        }

        let tracked = store
            .index
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entries
            .values()
            .filter(|entry| entry.log_repaired)
            .count();
        assert!(tracked <= 8, "repaired log entries grew unbounded: {tracked}");
        let _ = fs::remove_dir_all(root);
    }
}
