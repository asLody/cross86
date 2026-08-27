use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::Digest;

const ARTIFACT_MAGIC: [u8; 4] = *b"C86A";
const ARTIFACT_VERSION: u16 = 1;
const HEADER_LEN: usize = 112;

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug)]
pub struct StoreConfig {
    pub root: PathBuf,
    pub max_artifact_bytes: usize,
}

impl StoreConfig {
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            max_artifact_bytes: crate::MAX_PAYLOAD_LEN,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StoredArtifact {
    pub digest: Digest,
    pub bytes: Vec<u8>,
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
}

impl ArtifactStore {
    pub fn new(config: StoreConfig) -> Result<Self, StoreError> {
        fs::create_dir_all(&config.root)?;
        Ok(Self { config })
    }

    pub fn load(
        &self,
        namespace: Digest,
        key: Digest,
    ) -> Result<Option<StoredArtifact>, StoreError> {
        let path = self.artifact_path(namespace, key);
        let mut file = match File::open(path) {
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
        let decoded = ArtifactHeader::decode(&header)?;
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
        if artifact.len() > self.config.max_artifact_bytes {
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
            artifact_digest,
            artifact_len: artifact.len() as u64,
        };
        let write_result = (|| -> Result<(), StoreError> {
            file.write_all(&header.encode())?;
            file.write_all(artifact)?;
            file.sync_all()?;
            drop(file);
            match fs::hard_link(&temporary, &path) {
                Ok(()) => {
                    let _ = fs::remove_file(&temporary);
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

    pub fn remove(&self, namespace: Digest, key: Digest) -> Result<(), StoreError> {
        match fs::remove_file(self.artifact_path(namespace, key)) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(StoreError::Io(error)),
        }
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
}

#[derive(Copy, Clone)]
struct ArtifactHeader {
    namespace: Digest,
    key: Digest,
    artifact_digest: Digest,
    artifact_len: u64,
}

impl ArtifactHeader {
    fn encode(self) -> [u8; HEADER_LEN] {
        let mut output = [0; HEADER_LEN];
        output[..4].copy_from_slice(&ARTIFACT_MAGIC);
        output[4..6].copy_from_slice(&ARTIFACT_VERSION.to_le_bytes());
        output[8..40].copy_from_slice(self.namespace.as_bytes());
        output[40..72].copy_from_slice(self.key.as_bytes());
        output[72..104].copy_from_slice(self.artifact_digest.as_bytes());
        output[104..112].copy_from_slice(&self.artifact_len.to_le_bytes());
        output
    }

    fn decode(bytes: &[u8; HEADER_LEN]) -> Result<Self, StoreError> {
        if bytes[..4] != ARTIFACT_MAGIC {
            return Err(StoreError::Corrupt);
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != ARTIFACT_VERSION || bytes[6] != 0 || bytes[7] != 0 {
            return Err(StoreError::Corrupt);
        }
        let namespace = Digest::new(bytes[8..40].try_into().map_err(|_| StoreError::Corrupt)?);
        let key = Digest::new(bytes[40..72].try_into().map_err(|_| StoreError::Corrupt)?);
        let artifact_digest =
            Digest::new(bytes[72..104].try_into().map_err(|_| StoreError::Corrupt)?);
        let artifact_len = u64::from_le_bytes(
            bytes[104..112]
                .try_into()
                .map_err(|_| StoreError::Corrupt)?,
        );
        Ok(Self {
            namespace,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn test_root(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "cross86-cache-{name}-{}-{}",
            std::process::id(),
            TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ))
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
}
