use alloc::collections::BTreeMap;
use core::mem::size_of;
use core::ops::Range;

use zerocopy::byteorder::little_endian::{U16, U32};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::{ArtifactKey, Digest};

pub(crate) const IMAGE_LOG_MAGIC: [u8; 4] = *b"C86L";
pub(crate) const IMAGE_LOG_VERSION: u16 = 1;
pub(crate) const IMAGE_LOG_ARTIFACT: u8 = 1;
pub(crate) const IMAGE_LOG_REJECTION: u8 = 2;

#[repr(C)]
#[derive(Copy, Clone, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned)]
pub(crate) struct ImageLogRecord {
    pub(crate) magic: [u8; 4],
    pub(crate) version: U16,
    pub(crate) kind: u8,
    pub(crate) reserved: u8,
    pub(crate) key: [u8; ArtifactKey::ENCODED_LEN],
    pub(crate) artifact_digest: [u8; Digest::LEN],
    pub(crate) artifact_len: U32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ImageLogEntry {
    artifact: Range<usize>,
    digest: Digest,
}

impl ImageLogEntry {
    pub fn artifact<'a>(&self, bytes: &'a [u8]) -> Result<&'a [u8], ImageLogError> {
        let artifact = bytes
            .get(self.artifact.clone())
            .ok_or(ImageLogError::InvalidRecord)?;
        if Digest::hash(artifact) != self.digest {
            return Err(ImageLogError::DigestMismatch);
        }
        Ok(artifact)
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ImageLogIndex {
    entries: BTreeMap<Digest, ImageLogEntry>,
}

impl ImageLogIndex {
    pub fn parse(bytes: &[u8], namespace: Digest, image: Digest) -> Result<Self, ImageLogError> {
        let mut entries = BTreeMap::new();
        let mut offset = 0_usize;
        while bytes.len().saturating_sub(offset) >= size_of::<ImageLogRecord>() {
            let header_end = offset
                .checked_add(size_of::<ImageLogRecord>())
                .ok_or(ImageLogError::InvalidRecord)?;
            let record = ImageLogRecord::ref_from_bytes(&bytes[offset..header_end])
                .map_err(|_| ImageLogError::InvalidRecord)?;
            if record.magic != IMAGE_LOG_MAGIC
                || record.version.get() != IMAGE_LOG_VERSION
                || record.reserved != 0
            {
                return Err(ImageLogError::InvalidRecord);
            }
            let key = ArtifactKey::decode(&record.key).ok_or(ImageLogError::InvalidRecord)?;
            if key.namespace.digest() != namespace || key.image != image {
                return Err(ImageLogError::InvalidRecord);
            }
            let artifact_len = record.artifact_len.get() as usize;
            let artifact_end = header_end
                .checked_add(artifact_len)
                .ok_or(ImageLogError::InvalidRecord)?;
            if artifact_end > bytes.len() {
                break;
            }
            let key_digest = key.digest();
            let artifact_digest = Digest::new(record.artifact_digest);
            match record.kind {
                IMAGE_LOG_ARTIFACT if artifact_len != 0 => {
                    entries.insert(
                        key_digest,
                        ImageLogEntry {
                            artifact: header_end..artifact_end,
                            digest: artifact_digest,
                        },
                    );
                }
                IMAGE_LOG_REJECTION if artifact_len == 0 => {
                    if entries
                        .get(&key_digest)
                        .is_some_and(|entry| entry.digest == artifact_digest)
                    {
                        entries.remove(&key_digest);
                    }
                }
                _ => return Err(ImageLogError::InvalidRecord),
            }
            offset = artifact_end;
        }
        Ok(Self { entries })
    }

    #[must_use]
    pub fn find(&self, key: Digest) -> Option<&ImageLogEntry> {
        self.entries.get(&key)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(feature = "std")]
pub(crate) fn valid_prefix_len(bytes: &[u8], namespace: Digest, image: Digest) -> usize {
    let mut offset = 0_usize;
    while bytes.len().saturating_sub(offset) >= size_of::<ImageLogRecord>() {
        let Some(header_end) = offset.checked_add(size_of::<ImageLogRecord>()) else {
            break;
        };
        let Ok(record) = ImageLogRecord::ref_from_bytes(&bytes[offset..header_end]) else {
            break;
        };
        if record.magic != IMAGE_LOG_MAGIC
            || record.version.get() != IMAGE_LOG_VERSION
            || record.reserved != 0
        {
            break;
        }
        let Some(key) = ArtifactKey::decode(&record.key) else {
            break;
        };
        if key.namespace.digest() != namespace || key.image != image {
            break;
        }
        let artifact_len = record.artifact_len.get() as usize;
        let Some(artifact_end) = header_end.checked_add(artifact_len) else {
            break;
        };
        if artifact_end > bytes.len() {
            break;
        }
        let artifact_digest = Digest::new(record.artifact_digest);
        match record.kind {
            IMAGE_LOG_ARTIFACT if artifact_len != 0 => {
                if Digest::hash(&bytes[header_end..artifact_end]) != artifact_digest {
                    break;
                }
            }
            IMAGE_LOG_REJECTION if artifact_len == 0 => {}
            _ => break,
        }
        offset = artifact_end;
    }
    offset
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ImageLogError {
    InvalidRecord,
    DigestMismatch,
}

impl core::fmt::Display for ImageLogError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidRecord => f.write_str("invalid image log record"),
            Self::DigestMismatch => f.write_str("image log artifact digest mismatch"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for ImageLogError {}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    fn append_record(bytes: &mut Vec<u8>, key: ArtifactKey, kind: u8, artifact: &[u8]) -> Digest {
        let digest = Digest::hash(artifact);
        let record = ImageLogRecord {
            magic: IMAGE_LOG_MAGIC,
            version: U16::new(IMAGE_LOG_VERSION),
            kind,
            reserved: 0,
            key: key.encode(),
            artifact_digest: *digest.as_bytes(),
            artifact_len: U32::new(artifact.len() as u32),
        };
        bytes.extend_from_slice(record.as_bytes());
        bytes.extend_from_slice(artifact);
        digest
    }

    #[test]
    fn latest_records_and_rejections_define_the_index() {
        let mut first = crate::key::test_artifact_key(b"namespace", b"first");
        first.entry_rva = 0x1000;
        let mut second = crate::key::test_artifact_key(b"namespace", b"second");
        second.image = first.image;
        second.entry_rva = 0x2000;
        let mut bytes = Vec::new();
        let old_digest = append_record(&mut bytes, first, IMAGE_LOG_ARTIFACT, b"old");
        append_record(&mut bytes, second, IMAGE_LOG_ARTIFACT, b"second");
        let rejection = ImageLogRecord {
            magic: IMAGE_LOG_MAGIC,
            version: U16::new(IMAGE_LOG_VERSION),
            kind: IMAGE_LOG_REJECTION,
            reserved: 0,
            key: first.encode(),
            artifact_digest: *old_digest.as_bytes(),
            artifact_len: U32::new(0),
        };
        bytes.extend_from_slice(rejection.as_bytes());
        append_record(&mut bytes, first, IMAGE_LOG_ARTIFACT, b"new");

        let index = ImageLogIndex::parse(&bytes, first.namespace.digest(), first.image)
            .unwrap_or_else(|error| panic!("parse failed: {error}"));
        assert_eq!(index.len(), 2);
        assert_eq!(
            index
                .find(first.digest())
                .and_then(|entry| entry.artifact(&bytes).ok()),
            Some(b"new".as_slice())
        );
        assert_eq!(
            index
                .find(second.digest())
                .and_then(|entry| entry.artifact(&bytes).ok()),
            Some(b"second".as_slice())
        );
    }

    #[test]
    fn incomplete_tail_keeps_complete_records() {
        let key = crate::key::test_artifact_key(b"namespace", b"tail");
        let mut bytes = Vec::new();
        append_record(&mut bytes, key, IMAGE_LOG_ARTIFACT, b"complete");
        bytes.extend_from_slice(&IMAGE_LOG_MAGIC);

        let index = ImageLogIndex::parse(&bytes, key.namespace.digest(), key.image)
            .unwrap_or_else(|error| panic!("parse failed: {error}"));
        assert!(index.find(key.digest()).is_some());
    }
}
