use alloc::vec::Vec;
use core::fmt;

use crate::{Digest, MAX_PAYLOAD_LEN};

const ARTIFACT_MAGIC: [u8; 4] = *b"C86P";
const ARTIFACT_VERSION: u16 = 1;
const ARCH_AARCH64: u8 = 1;
const HEADER_LEN: usize = 24;
const RELOCATION_LEN: usize = 48;
const MOV_WIDE_WORDS: usize = 4;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Aarch64Artifact {
    pub code_words: Vec<u32>,
    pub relocations: Vec<Relocation>,
    pub metadata: Vec<u8>,
}

impl Aarch64Artifact {
    pub fn encode(&self) -> Result<Vec<u8>, ArtifactError> {
        self.validate()?;
        let code_bytes = self
            .code_words
            .len()
            .checked_mul(size_of::<u32>())
            .ok_or(ArtifactError::TooLarge)?;
        let relocation_bytes = self
            .relocations
            .len()
            .checked_mul(RELOCATION_LEN)
            .ok_or(ArtifactError::TooLarge)?;
        let encoded_len = HEADER_LEN
            .checked_add(code_bytes)
            .and_then(|len| len.checked_add(relocation_bytes))
            .and_then(|len| len.checked_add(self.metadata.len()))
            .ok_or(ArtifactError::TooLarge)?;
        if encoded_len > MAX_PAYLOAD_LEN {
            return Err(ArtifactError::TooLarge);
        }

        let code_count =
            u32::try_from(self.code_words.len()).map_err(|_| ArtifactError::TooLarge)?;
        let relocation_count =
            u32::try_from(self.relocations.len()).map_err(|_| ArtifactError::TooLarge)?;
        let metadata_len =
            u32::try_from(self.metadata.len()).map_err(|_| ArtifactError::TooLarge)?;
        let mut output = Vec::with_capacity(encoded_len);
        output.extend_from_slice(&ARTIFACT_MAGIC);
        output.extend_from_slice(&ARTIFACT_VERSION.to_le_bytes());
        output.push(ARCH_AARCH64);
        output.push(0);
        output.extend_from_slice(&code_count.to_le_bytes());
        output.extend_from_slice(&relocation_count.to_le_bytes());
        output.extend_from_slice(&metadata_len.to_le_bytes());
        output.extend_from_slice(&0_u32.to_le_bytes());
        for &word in &self.code_words {
            output.extend_from_slice(&word.to_le_bytes());
        }
        for &relocation in &self.relocations {
            relocation.encode(&mut output);
        }
        output.extend_from_slice(&self.metadata);
        Ok(output)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ArtifactError> {
        if bytes.len() < HEADER_LEN {
            return Err(ArtifactError::Truncated);
        }
        if bytes[..4] != ARTIFACT_MAGIC {
            return Err(ArtifactError::InvalidMagic);
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != ARTIFACT_VERSION {
            return Err(ArtifactError::UnsupportedVersion(version));
        }
        if bytes[6] != ARCH_AARCH64 {
            return Err(ArtifactError::UnsupportedArchitecture(bytes[6]));
        }
        if bytes[7] != 0 || bytes[20..24] != [0; 4] {
            return Err(ArtifactError::InvalidHeader);
        }
        let code_count = read_u32(bytes, 8)? as usize;
        let relocation_count = read_u32(bytes, 12)? as usize;
        let metadata_len = read_u32(bytes, 16)? as usize;
        let code_bytes = code_count
            .checked_mul(size_of::<u32>())
            .ok_or(ArtifactError::TooLarge)?;
        let relocation_bytes = relocation_count
            .checked_mul(RELOCATION_LEN)
            .ok_or(ArtifactError::TooLarge)?;
        let expected_len = HEADER_LEN
            .checked_add(code_bytes)
            .and_then(|len| len.checked_add(relocation_bytes))
            .and_then(|len| len.checked_add(metadata_len))
            .ok_or(ArtifactError::TooLarge)?;
        if expected_len > MAX_PAYLOAD_LEN {
            return Err(ArtifactError::TooLarge);
        }
        if bytes.len() < expected_len {
            return Err(ArtifactError::Truncated);
        }
        if bytes.len() != expected_len {
            return Err(ArtifactError::TrailingBytes);
        }

        let mut code_words = Vec::with_capacity(code_count);
        let mut offset = HEADER_LEN;
        for _ in 0..code_count {
            code_words.push(read_u32(bytes, offset)?);
            offset += size_of::<u32>();
        }
        let mut relocations = Vec::with_capacity(relocation_count);
        for _ in 0..relocation_count {
            relocations.push(Relocation::decode(&bytes[offset..offset + RELOCATION_LEN])?);
            offset += RELOCATION_LEN;
        }
        let artifact = Self {
            code_words,
            relocations,
            metadata: bytes[offset..].to_vec(),
        };
        artifact.validate()?;
        Ok(artifact)
    }

    pub fn relocate(&self, resolver: &impl RelocationResolver) -> Result<Vec<u32>, ArtifactError> {
        self.validate()?;
        let mut words = self.code_words.clone();
        for &relocation in &self.relocations {
            let address = match relocation.target {
                RelocationTarget::PrimaryImageRva(rva) => resolver
                    .primary_image_base()
                    .checked_add(rva)
                    .ok_or(ArtifactError::AddressOverflow)?,
                RelocationTarget::ImageRva { image, rva } => resolver
                    .image_base(image)
                    .ok_or(ArtifactError::UnresolvedImage(image))?
                    .checked_add(rva)
                    .ok_or(ArtifactError::AddressOverflow)?,
                RelocationTarget::SharedCodeOffset(offset) => resolver
                    .shared_code_base()
                    .checked_add(u64::from(offset))
                    .ok_or(ArtifactError::AddressOverflow)?,
            };
            relocation.apply(&mut words, address)?;
        }
        Ok(words)
    }

    fn validate(&self) -> Result<(), ArtifactError> {
        let mut previous_end = 0_usize;
        for relocation in &self.relocations {
            let start = relocation.word_offset as usize;
            let end = start
                .checked_add(relocation.kind.word_count())
                .ok_or(ArtifactError::InvalidRelocation)?;
            if start < previous_end || end > self.code_words.len() {
                return Err(ArtifactError::InvalidRelocation);
            }
            previous_end = end;
            relocation.kind.validate()?;
        }
        Ok(())
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Relocation {
    pub word_offset: u32,
    pub kind: RelocationKind,
    pub target: RelocationTarget,
}

impl Relocation {
    fn encode(self, output: &mut Vec<u8>) {
        output.extend_from_slice(&self.word_offset.to_le_bytes());
        output.push(self.kind.code());
        output.push(self.target.code());
        output.push(self.kind.register());
        output.push(0);
        match self.target {
            RelocationTarget::ImageRva { image, .. } => {
                output.extend_from_slice(image.as_bytes());
            }
            RelocationTarget::PrimaryImageRva(_) | RelocationTarget::SharedCodeOffset(_) => {
                output.extend_from_slice(&[0; Digest::LEN]);
            }
        }
        output.extend_from_slice(&self.target.value().to_le_bytes());
    }

    fn decode(bytes: &[u8]) -> Result<Self, ArtifactError> {
        if bytes.len() != RELOCATION_LEN || bytes[7] != 0 {
            return Err(ArtifactError::InvalidRelocation);
        }
        let word_offset = read_u32(bytes, 0)?;
        let kind = RelocationKind::decode(bytes[4], bytes[6])?;
        let target_kind = bytes[5];
        let image = Digest::new(
            bytes[8..40]
                .try_into()
                .map_err(|_| ArtifactError::InvalidRelocation)?,
        );
        let value = read_u64(bytes, 40)?;
        let zero = Digest::new([0; Digest::LEN]);
        let target = match target_kind {
            1 if image == zero => RelocationTarget::PrimaryImageRva(value),
            2 => RelocationTarget::ImageRva { image, rva: value },
            3 if image == zero && value <= u64::from(u32::MAX) => {
                RelocationTarget::SharedCodeOffset(value as u32)
            }
            _ => return Err(ArtifactError::InvalidRelocation),
        };
        Ok(Self {
            word_offset,
            kind,
            target,
        })
    }

    pub(crate) fn apply(self, words: &mut [u32], address: u64) -> Result<(), ArtifactError> {
        let start = self.word_offset as usize;
        let end = start
            .checked_add(self.kind.word_count())
            .ok_or(ArtifactError::InvalidRelocation)?;
        let slot = words
            .get_mut(start..end)
            .ok_or(ArtifactError::InvalidRelocation)?;
        match self.kind {
            RelocationKind::Aarch64MovWide64 { register } => {
                encode_mov_wide_slot(slot, register, address)
            }
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RelocationKind {
    Aarch64MovWide64 { register: u8 },
}

impl RelocationKind {
    const fn code(self) -> u8 {
        match self {
            Self::Aarch64MovWide64 { .. } => 1,
        }
    }

    const fn register(self) -> u8 {
        match self {
            Self::Aarch64MovWide64 { register } => register,
        }
    }

    const fn word_count(self) -> usize {
        match self {
            Self::Aarch64MovWide64 { .. } => MOV_WIDE_WORDS,
        }
    }

    fn validate(self) -> Result<(), ArtifactError> {
        if self.register() < 31 {
            Ok(())
        } else {
            Err(ArtifactError::InvalidRelocation)
        }
    }

    fn decode(code: u8, register: u8) -> Result<Self, ArtifactError> {
        let kind = match code {
            1 => Self::Aarch64MovWide64 { register },
            _ => return Err(ArtifactError::InvalidRelocation),
        };
        kind.validate()?;
        Ok(kind)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RelocationTarget {
    PrimaryImageRva(u64),
    ImageRva { image: Digest, rva: u64 },
    SharedCodeOffset(u32),
}

impl RelocationTarget {
    const fn code(self) -> u8 {
        match self {
            Self::PrimaryImageRva(_) => 1,
            Self::ImageRva { .. } => 2,
            Self::SharedCodeOffset(_) => 3,
        }
    }

    const fn value(self) -> u64 {
        match self {
            Self::PrimaryImageRva(rva) | Self::ImageRva { rva, .. } => rva,
            Self::SharedCodeOffset(offset) => offset as u64,
        }
    }
}

pub trait RelocationResolver {
    fn primary_image_base(&self) -> u64;
    fn image_base(&self, image: Digest) -> Option<u64>;
    fn shared_code_base(&self) -> u64;
}

#[must_use]
pub fn address_binding(resolver: &dyn RelocationResolver) -> Digest {
    let mut bytes = [0; 16];
    bytes[..8].copy_from_slice(&resolver.primary_image_base().to_le_bytes());
    bytes[8..].copy_from_slice(&resolver.shared_code_base().to_le_bytes());
    Digest::hash(&bytes)
}

#[derive(Debug)]
pub enum ArtifactError {
    Truncated,
    TrailingBytes,
    InvalidMagic,
    InvalidHeader,
    UnsupportedVersion(u16),
    UnsupportedArchitecture(u8),
    TooLarge,
    InvalidRelocation,
    UnresolvedImage(Digest),
    AddressOverflow,
}

impl fmt::Display for ArtifactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => f.write_str("compiled artifact is truncated"),
            Self::TrailingBytes => f.write_str("compiled artifact has trailing bytes"),
            Self::InvalidMagic => f.write_str("compiled artifact has invalid magic"),
            Self::InvalidHeader => f.write_str("compiled artifact header is invalid"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported compiled artifact version {version}")
            }
            Self::UnsupportedArchitecture(architecture) => {
                write!(
                    f,
                    "unsupported compiled artifact architecture {architecture}"
                )
            }
            Self::TooLarge => f.write_str("compiled artifact is too large"),
            Self::InvalidRelocation => f.write_str("compiled artifact relocation is invalid"),
            Self::UnresolvedImage(image) => {
                write!(
                    f,
                    "compiled artifact references unavailable image {image:?}"
                )
            }
            Self::AddressOverflow => f.write_str("compiled artifact relocation address overflow"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for ArtifactError {}

fn encode_mov_wide_slot(words: &mut [u32], register: u8, value: u64) -> Result<(), ArtifactError> {
    if words.len() != MOV_WIDE_WORDS || register >= 31 {
        return Err(ArtifactError::InvalidRelocation);
    }
    for (lane, word) in words.iter_mut().enumerate() {
        let immediate = ((value >> (lane * 16)) & 0xffff) as u32;
        let base = if lane == 0 { 0xd280_0000 } else { 0xf280_0000 };
        *word = base | ((lane as u32) << 21) | (immediate << 5) | u32::from(register);
    }
    Ok(())
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, ArtifactError> {
    let end = offset.checked_add(4).ok_or(ArtifactError::Truncated)?;
    Ok(u32::from_le_bytes(
        bytes
            .get(offset..end)
            .ok_or(ArtifactError::Truncated)?
            .try_into()
            .map_err(|_| ArtifactError::Truncated)?,
    ))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, ArtifactError> {
    let end = offset.checked_add(8).ok_or(ArtifactError::Truncated)?;
    Ok(u64::from_le_bytes(
        bytes
            .get(offset..end)
            .ok_or(ArtifactError::Truncated)?
            .try_into()
            .map_err(|_| ArtifactError::Truncated)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PRIMARY_BASE: u64 = 0x0000_7ff6_0000_0000;
    const SHARED_BASE: u64 = 0x0000_7000_1000_0000;

    struct Resolver {
        image: Digest,
        image_base: u64,
    }

    impl RelocationResolver for Resolver {
        fn primary_image_base(&self) -> u64 {
            PRIMARY_BASE
        }

        fn image_base(&self, image: Digest) -> Option<u64> {
            (image == self.image).then_some(self.image_base)
        }

        fn shared_code_base(&self) -> u64 {
            SHARED_BASE
        }
    }

    fn artifact() -> (Aarch64Artifact, Resolver) {
        let image = Digest::hash(b"dependency image");
        let relocations = vec![
            Relocation {
                word_offset: 0,
                kind: RelocationKind::Aarch64MovWide64 { register: 9 },
                target: RelocationTarget::PrimaryImageRva(0x1234),
            },
            Relocation {
                word_offset: 4,
                kind: RelocationKind::Aarch64MovWide64 { register: 10 },
                target: RelocationTarget::ImageRva { image, rva: 0x5678 },
            },
            Relocation {
                word_offset: 8,
                kind: RelocationKind::Aarch64MovWide64 { register: 11 },
                target: RelocationTarget::SharedCodeOffset(0x90),
            },
        ];
        (
            Aarch64Artifact {
                code_words: vec![0; 12],
                relocations,
                metadata: b"backend metadata".to_vec(),
            },
            Resolver {
                image,
                image_base: 0x0000_7ff7_0000_0000,
            },
        )
    }

    fn decoded_mov_wide(words: &[u32]) -> u64 {
        words.iter().enumerate().fold(0, |value, (lane, word)| {
            value | (u64::from((word >> 5) & 0xffff) << (lane * 16))
        })
    }

    #[test]
    fn artifact_round_trips() {
        let (artifact, _) = artifact();
        let encoded = artifact
            .encode()
            .unwrap_or_else(|error| panic!("encode failed: {error}"));
        let decoded = Aarch64Artifact::decode(&encoded)
            .unwrap_or_else(|error| panic!("decode failed: {error}"));
        assert_eq!(decoded, artifact);
    }

    #[test]
    fn relocates_primary_dependency_and_shared_addresses() {
        let (artifact, resolver) = artifact();
        let words = artifact
            .relocate(&resolver)
            .unwrap_or_else(|error| panic!("relocation failed: {error}"));
        assert_eq!(decoded_mov_wide(&words[0..4]), PRIMARY_BASE + 0x1234);
        assert_eq!(decoded_mov_wide(&words[4..8]), resolver.image_base + 0x5678);
        assert_eq!(decoded_mov_wide(&words[8..12]), SHARED_BASE + 0x90);
        assert_eq!(words[0] & 31, 9);
        assert_eq!(words[4] & 31, 10);
        assert_eq!(words[8] & 31, 11);
    }

    #[test]
    fn rejects_overlapping_and_unknown_relocations() {
        let (mut overlapping, _) = artifact();
        overlapping.relocations[1].word_offset = 3;
        assert!(matches!(
            overlapping.encode(),
            Err(ArtifactError::InvalidRelocation)
        ));

        let (artifact, _) = artifact();
        let mut encoded = artifact.encode().unwrap_or_default();
        let relocation_offset = HEADER_LEN + artifact.code_words.len() * size_of::<u32>();
        encoded[relocation_offset + 4] = 0xff;
        assert!(matches!(
            Aarch64Artifact::decode(&encoded),
            Err(ArtifactError::InvalidRelocation)
        ));
    }

    #[test]
    fn rejects_unknown_version_and_unresolved_image() {
        let (artifact, resolver) = artifact();
        let mut encoded = artifact.encode().unwrap_or_default();
        encoded[4..6].copy_from_slice(&2_u16.to_le_bytes());
        assert!(matches!(
            Aarch64Artifact::decode(&encoded),
            Err(ArtifactError::UnsupportedVersion(2))
        ));

        let missing = Resolver {
            image: Digest::hash(b"other image"),
            image_base: resolver.image_base,
        };
        assert!(matches!(
            artifact.relocate(&missing),
            Err(ArtifactError::UnresolvedImage(_))
        ));
    }
}
