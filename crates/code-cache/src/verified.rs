#[cfg(test)]
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::{Aarch64Artifact, MAX_PAYLOAD_LEN};

const MAGIC: [u8; 4] = *b"C86V";
const VERSION: u16 = 1;
const HEADER_LEN: usize = 20;
const RANGE_HEADER_LEN: usize = 16;
const MAX_SOURCE_RANGES: usize = 65_536;

/// Exact guest bytes consumed by one portable compilation, relative to its image.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GuestCodeRange {
    pub rva: u64,
    pub bytes: Vec<u8>,
}

/// Backend artifact guarded by exact guest-code ranges.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VerifiedArtifact {
    pub guest_code: Vec<GuestCodeRange>,
    pub backend: Vec<u8>,
}

/// Cache entry kept in structured form until its transport is known.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PortableArtifact {
    pub guest_code: Vec<GuestCodeRange>,
    pub backend: Aarch64Artifact,
}

impl PortableArtifact {
    #[must_use]
    pub fn transport_len(&self) -> Option<usize> {
        let backend_len = self.backend.encoded_len()?;
        let range_headers = self.guest_code.len().checked_mul(RANGE_HEADER_LEN)?;
        let guest_bytes = self
            .guest_code
            .iter()
            .try_fold(0_usize, |total, range| total.checked_add(range.bytes.len()))?;
        HEADER_LEN
            .checked_add(range_headers)?
            .checked_add(guest_bytes)?
            .checked_add(backend_len)
            .filter(|len| *len <= MAX_PAYLOAD_LEN)
    }

    #[must_use]
    pub fn into_encoded(self) -> Option<Vec<u8>> {
        let backend = self.backend.encode().ok()?;
        VerifiedArtifact {
            guest_code: self.guest_code,
            backend,
        }
        .encode()
        .ok()
    }
}

impl VerifiedArtifact {
    pub fn encode(&self) -> Result<Vec<u8>, VerifiedArtifactError> {
        self.validate()?;
        let range_headers = self
            .guest_code
            .len()
            .checked_mul(RANGE_HEADER_LEN)
            .ok_or(VerifiedArtifactError::TooLarge)?;
        let guest_bytes = self.guest_code.iter().try_fold(0_usize, |total, range| {
            total
                .checked_add(range.bytes.len())
                .ok_or(VerifiedArtifactError::TooLarge)
        })?;
        let encoded_len = HEADER_LEN
            .checked_add(range_headers)
            .and_then(|len| len.checked_add(guest_bytes))
            .and_then(|len| len.checked_add(self.backend.len()))
            .ok_or(VerifiedArtifactError::TooLarge)?;
        if encoded_len > MAX_PAYLOAD_LEN {
            return Err(VerifiedArtifactError::TooLarge);
        }

        let range_count =
            u32::try_from(self.guest_code.len()).map_err(|_| VerifiedArtifactError::TooLarge)?;
        let backend_len =
            u32::try_from(self.backend.len()).map_err(|_| VerifiedArtifactError::TooLarge)?;
        let mut output = Vec::with_capacity(encoded_len);
        output.extend_from_slice(&MAGIC);
        output.extend_from_slice(&VERSION.to_le_bytes());
        output.extend_from_slice(&0_u16.to_le_bytes());
        output.extend_from_slice(&range_count.to_le_bytes());
        output.extend_from_slice(&backend_len.to_le_bytes());
        output.extend_from_slice(&0_u32.to_le_bytes());
        for range in &self.guest_code {
            let len =
                u32::try_from(range.bytes.len()).map_err(|_| VerifiedArtifactError::TooLarge)?;
            output.extend_from_slice(&range.rva.to_le_bytes());
            output.extend_from_slice(&len.to_le_bytes());
            output.extend_from_slice(&0_u32.to_le_bytes());
            output.extend_from_slice(&range.bytes);
        }
        output.extend_from_slice(&self.backend);
        Ok(output)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, VerifiedArtifactError> {
        if bytes.len() > MAX_PAYLOAD_LEN {
            return Err(VerifiedArtifactError::TooLarge);
        }
        if bytes.len() < HEADER_LEN {
            return Err(VerifiedArtifactError::Truncated);
        }
        if bytes[..4] != MAGIC {
            return Err(VerifiedArtifactError::InvalidMagic);
        }
        let version = read_u16(bytes, 4)?;
        if version != VERSION {
            return Err(VerifiedArtifactError::UnsupportedVersion(version));
        }
        if read_u16(bytes, 6)? != 0 || read_u32(bytes, 16)? != 0 {
            return Err(VerifiedArtifactError::InvalidHeader);
        }
        let range_count = read_u32(bytes, 8)? as usize;
        let backend_len = read_u32(bytes, 12)? as usize;
        if range_count > MAX_SOURCE_RANGES || backend_len == 0 {
            return Err(VerifiedArtifactError::InvalidHeader);
        }
        let minimum_len = HEADER_LEN
            .checked_add(
                range_count
                    .checked_mul(RANGE_HEADER_LEN)
                    .ok_or(VerifiedArtifactError::TooLarge)?,
            )
            .and_then(|len| len.checked_add(backend_len))
            .ok_or(VerifiedArtifactError::TooLarge)?;
        if minimum_len > MAX_PAYLOAD_LEN {
            return Err(VerifiedArtifactError::TooLarge);
        }
        if bytes.len() < minimum_len {
            return Err(VerifiedArtifactError::Truncated);
        }

        let mut guest_code = Vec::with_capacity(range_count);
        let mut offset = HEADER_LEN;
        for _ in 0..range_count {
            let rva = read_u64(bytes, offset)?;
            let len = read_u32(bytes, offset + 8)? as usize;
            if read_u32(bytes, offset + 12)? != 0 || len == 0 {
                return Err(VerifiedArtifactError::InvalidRange);
            }
            offset = offset
                .checked_add(RANGE_HEADER_LEN)
                .ok_or(VerifiedArtifactError::TooLarge)?;
            let end = offset
                .checked_add(len)
                .ok_or(VerifiedArtifactError::TooLarge)?;
            let range = bytes
                .get(offset..end)
                .ok_or(VerifiedArtifactError::Truncated)?;
            guest_code.push(GuestCodeRange {
                rva,
                bytes: range.to_vec(),
            });
            offset = end;
        }
        let end = offset
            .checked_add(backend_len)
            .ok_or(VerifiedArtifactError::TooLarge)?;
        if end > MAX_PAYLOAD_LEN {
            return Err(VerifiedArtifactError::TooLarge);
        }
        if bytes.len() < end {
            return Err(VerifiedArtifactError::Truncated);
        }
        if bytes.len() != end {
            return Err(VerifiedArtifactError::TrailingBytes);
        }
        let artifact = Self {
            guest_code,
            backend: bytes[offset..end].to_vec(),
        };
        artifact.validate()?;
        Ok(artifact)
    }

    fn validate(&self) -> Result<(), VerifiedArtifactError> {
        if self.guest_code.len() > MAX_SOURCE_RANGES || self.backend.is_empty() {
            return Err(VerifiedArtifactError::InvalidHeader);
        }
        let mut previous_end = 0_u64;
        for range in &self.guest_code {
            let len =
                u64::try_from(range.bytes.len()).map_err(|_| VerifiedArtifactError::TooLarge)?;
            let end = range
                .rva
                .checked_add(len)
                .ok_or(VerifiedArtifactError::InvalidRange)?;
            if len == 0 || range.rva < previous_end {
                return Err(VerifiedArtifactError::InvalidRange);
            }
            previous_end = end;
        }
        Ok(())
    }
}

#[derive(Debug, Eq, PartialEq)]
pub enum VerifiedArtifactError {
    Truncated,
    TrailingBytes,
    InvalidMagic,
    InvalidHeader,
    InvalidRange,
    UnsupportedVersion(u16),
    TooLarge,
}

impl fmt::Display for VerifiedArtifactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => f.write_str("verified artifact is truncated"),
            Self::TrailingBytes => f.write_str("verified artifact has trailing bytes"),
            Self::InvalidMagic => f.write_str("verified artifact has invalid magic"),
            Self::InvalidHeader => f.write_str("verified artifact header is invalid"),
            Self::InvalidRange => f.write_str("verified artifact guest range is invalid"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported verified artifact version {version}")
            }
            Self::TooLarge => f.write_str("verified artifact is too large"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for VerifiedArtifactError {}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, VerifiedArtifactError> {
    let end = offset
        .checked_add(size_of::<u16>())
        .ok_or(VerifiedArtifactError::Truncated)?;
    Ok(u16::from_le_bytes(
        bytes
            .get(offset..end)
            .ok_or(VerifiedArtifactError::Truncated)?
            .try_into()
            .map_err(|_| VerifiedArtifactError::Truncated)?,
    ))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, VerifiedArtifactError> {
    let end = offset
        .checked_add(size_of::<u32>())
        .ok_or(VerifiedArtifactError::Truncated)?;
    Ok(u32::from_le_bytes(
        bytes
            .get(offset..end)
            .ok_or(VerifiedArtifactError::Truncated)?
            .try_into()
            .map_err(|_| VerifiedArtifactError::Truncated)?,
    ))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, VerifiedArtifactError> {
    let end = offset
        .checked_add(size_of::<u64>())
        .ok_or(VerifiedArtifactError::Truncated)?;
    Ok(u64::from_le_bytes(
        bytes
            .get(offset..end)
            .ok_or(VerifiedArtifactError::Truncated)?
            .try_into()
            .map_err(|_| VerifiedArtifactError::Truncated)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn artifact() -> VerifiedArtifact {
        VerifiedArtifact {
            guest_code: vec![
                GuestCodeRange {
                    rva: 0x100,
                    bytes: b"first block".to_vec(),
                },
                GuestCodeRange {
                    rva: 0x200,
                    bytes: b"second block".to_vec(),
                },
            ],
            backend: b"opaque backend artifact".to_vec(),
        }
    }

    #[test]
    fn verified_artifact_round_trips() {
        let artifact = artifact();
        let encoded = artifact
            .encode()
            .unwrap_or_else(|error| panic!("encode failed: {error}"));
        let decoded = VerifiedArtifact::decode(&encoded)
            .unwrap_or_else(|error| panic!("decode failed: {error}"));
        assert_eq!(decoded, artifact);
    }

    #[test]
    fn image_digest_can_replace_source_ranges() {
        let artifact = VerifiedArtifact {
            guest_code: Vec::new(),
            backend: b"backend artifact".to_vec(),
        };
        let encoded = artifact
            .encode()
            .unwrap_or_else(|error| panic!("encode failed: {error}"));
        assert_eq!(VerifiedArtifact::decode(&encoded), Ok(artifact));
    }

    #[test]
    fn structured_artifact_encodes_for_byte_transports() {
        let artifact = PortableArtifact {
            guest_code: vec![GuestCodeRange {
                rva: 7,
                bytes: vec![0x90, 0xc3],
            }],
            backend: Aarch64Artifact {
                code_words: vec![0xd65f_03c0],
                relocations: Vec::new(),
                metadata: vec![1, 2, 3],
            },
        };
        let encoded = artifact
            .clone()
            .into_encoded()
            .unwrap_or_else(|| panic!("encode failed"));
        let verified = VerifiedArtifact::decode(&encoded)
            .unwrap_or_else(|error| panic!("verified decode failed: {error}"));
        let backend = Aarch64Artifact::decode(&verified.backend)
            .unwrap_or_else(|error| panic!("backend decode failed: {error}"));

        assert_eq!(verified.guest_code, artifact.guest_code);
        assert_eq!(backend, artifact.backend);
    }

    #[test]
    fn rejects_overlapping_unsorted_and_empty_ranges() {
        let mut invalid = artifact();
        invalid.guest_code[1].rva = 0x105;
        assert_eq!(invalid.encode(), Err(VerifiedArtifactError::InvalidRange));

        invalid = artifact();
        invalid.guest_code.swap(0, 1);
        assert_eq!(invalid.encode(), Err(VerifiedArtifactError::InvalidRange));

        invalid = artifact();
        invalid.guest_code[0].bytes.clear();
        assert_eq!(invalid.encode(), Err(VerifiedArtifactError::InvalidRange));
    }

    #[test]
    fn rejects_corrupt_lengths_reserved_fields_and_trailing_bytes() {
        let artifact = artifact();
        let encoded = artifact
            .encode()
            .unwrap_or_else(|error| panic!("encode failed: {error}"));

        let mut corrupt = encoded.clone();
        corrupt[16] = 1;
        assert_eq!(
            VerifiedArtifact::decode(&corrupt),
            Err(VerifiedArtifactError::InvalidHeader)
        );

        corrupt = encoded.clone();
        corrupt[32] = 1;
        assert_eq!(
            VerifiedArtifact::decode(&corrupt),
            Err(VerifiedArtifactError::InvalidRange)
        );

        corrupt = encoded;
        corrupt.push(0);
        assert_eq!(
            VerifiedArtifact::decode(&corrupt),
            Err(VerifiedArtifactError::TrailingBytes)
        );
    }
}
