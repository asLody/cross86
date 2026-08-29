use alloc::{vec, vec::Vec};
use core::fmt;
use core::ops::Range;

use zerocopy::byteorder::little_endian::{U16, U32, U64};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::{
    Aarch64Artifact, ArtifactError, ArtifactKey, Digest, GuestCodeRange, Relocation,
    RelocationKind, RelocationResolver, RelocationTarget, VerifiedArtifact, VerifiedArtifactError,
};

const MAGIC: [u8; 4] = *b"C86I";
const VERSION: u16 = 2;
const ARCH_AARCH64: u8 = 1;
const HEADER_LEN: usize = size_of::<ArchiveHeader>();
const ENTRY_LEN: usize = size_of::<ArchiveEntry>();
const CODE_SECTION_ALIGN: usize = 64 * 1024;
const CODE_ENTRY_ALIGN: usize = 16;
const DATA_ALIGN: usize = 8;
const MAX_ENTRY_COUNT: usize = 1_048_576;

#[derive(Debug)]
pub enum ImageArchiveError {
    Artifact(ArtifactError),
    Verified(VerifiedArtifactError),
    WrongGroup,
    DuplicateKey,
    Empty,
    TooLarge,
    Truncated,
    InvalidHeader,
    InvalidEntry,
    DigestMismatch,
}

impl fmt::Display for ImageArchiveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Artifact(error) => write!(f, "invalid AArch64 artifact: {error}"),
            Self::Verified(error) => write!(f, "invalid verified artifact: {error}"),
            Self::WrongGroup => f.write_str("artifact belongs to another image archive"),
            Self::DuplicateKey => f.write_str("image archive contains a duplicate key"),
            Self::Empty => f.write_str("image archive has no entries"),
            Self::TooLarge => f.write_str("image archive is too large"),
            Self::Truncated => f.write_str("image archive is truncated"),
            Self::InvalidHeader => f.write_str("image archive header is invalid"),
            Self::InvalidEntry => f.write_str("image archive entry is invalid"),
            Self::DigestMismatch => f.write_str("image archive digest mismatch"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for ImageArchiveError {}

impl From<ArtifactError> for ImageArchiveError {
    fn from(error: ArtifactError) -> Self {
        Self::Artifact(error)
    }
}

impl From<VerifiedArtifactError> for ImageArchiveError {
    fn from(error: VerifiedArtifactError) -> Self {
        Self::Verified(error)
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned)]
struct ArchiveHeader {
    magic: [u8; 4],
    version: U16,
    architecture: u8,
    flags: u8,
    entry_count: U32,
    entry_size: U32,
    namespace: [u8; Digest::LEN],
    image: [u8; Digest::LEN],
    code_offset: U64,
    code_len: U64,
    payload_offset: U64,
    total_len: U64,
    digest: [u8; Digest::LEN],
    reserved: [u8; 16],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned)]
struct ArchiveEntry {
    key: [u8; Digest::LEN],
    artifact_digest: [u8; Digest::LEN],
    code_offset: U64,
    code_words: U32,
    relocation_count: U32,
    relocation_offset: U64,
    metadata_offset: U64,
    metadata_len: U32,
    guest_range_count: U32,
    guest_ranges_offset: U64,
    payload_end: U64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned)]
struct ArchiveRelocation {
    word_offset: U32,
    kind: u8,
    target: u8,
    register: u8,
    reserved: u8,
    image: [u8; Digest::LEN],
    value: U64,
}

impl ArchiveRelocation {
    fn from_relocation(relocation: Relocation) -> Self {
        let (kind, register) = match relocation.kind {
            RelocationKind::Aarch64MovWide64 { register } => (1, register),
        };
        let (target, image, value) = match relocation.target {
            RelocationTarget::PrimaryImageOffset(offset) => (1, [0; Digest::LEN], offset as u64),
            RelocationTarget::ImageRva { image, rva } => (2, *image.as_bytes(), rva),
            RelocationTarget::SharedCodeOffset(offset) => (3, [0; Digest::LEN], u64::from(offset)),
        };
        Self {
            word_offset: U32::new(relocation.word_offset),
            kind,
            target,
            register,
            reserved: 0,
            image,
            value: U64::new(value),
        }
    }

    fn relocation(self) -> Result<Relocation, ImageArchiveError> {
        if self.reserved != 0 || self.kind != 1 || self.register >= 31 {
            return Err(ImageArchiveError::InvalidEntry);
        }
        let target = match self.target {
            1 if self.image == [0; Digest::LEN] => {
                RelocationTarget::PrimaryImageOffset(self.value.get() as i64)
            }
            2 => RelocationTarget::ImageRva {
                image: Digest::new(self.image),
                rva: self.value.get(),
            },
            3 if self.image == [0; Digest::LEN] => RelocationTarget::SharedCodeOffset(
                u32::try_from(self.value.get()).map_err(|_| ImageArchiveError::InvalidEntry)?,
            ),
            _ => return Err(ImageArchiveError::InvalidEntry),
        };
        Ok(Relocation {
            word_offset: self.word_offset.get(),
            kind: RelocationKind::Aarch64MovWide64 {
                register: self.register,
            },
            target,
        })
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned)]
struct ArchiveGuestRange {
    rva: U64,
    len: U32,
    reserved: U32,
}

#[derive(Debug)]
struct BuildEntry {
    key: Digest,
    artifact_digest: Digest,
    guest_code: Vec<GuestCodeRange>,
    code_words: Vec<u32>,
    relocations: Vec<Relocation>,
    metadata: Vec<u8>,
}

#[derive(Debug)]
pub struct ImageArchiveBuilder {
    namespace: Digest,
    image: Digest,
    entries: Vec<BuildEntry>,
}

impl ImageArchiveBuilder {
    #[must_use]
    pub const fn new(namespace: Digest, image: Digest) -> Self {
        Self {
            namespace,
            image,
            entries: Vec::new(),
        }
    }

    pub fn push(&mut self, key: ArtifactKey, artifact: &[u8]) -> Result<(), ImageArchiveError> {
        if key.namespace.digest() != self.namespace || key.image != self.image {
            return Err(ImageArchiveError::WrongGroup);
        }
        let verified = VerifiedArtifact::decode(artifact)?;
        let backend = Aarch64Artifact::decode(&verified.backend)?;
        self.entries.push(BuildEntry {
            key: key.digest(),
            artifact_digest: Digest::hash(artifact),
            guest_code: verified.guest_code,
            code_words: backend.code_words,
            relocations: backend.relocations,
            metadata: backend.metadata,
        });
        Ok(())
    }

    pub fn finish(mut self) -> Result<Vec<u8>, ImageArchiveError> {
        if self.entries.is_empty() {
            return Err(ImageArchiveError::Empty);
        }
        if self.entries.len() > MAX_ENTRY_COUNT {
            return Err(ImageArchiveError::TooLarge);
        }
        self.entries.sort_unstable_by_key(|entry| entry.key);
        if self
            .entries
            .windows(2)
            .any(|pair| pair[0].key == pair[1].key)
        {
            return Err(ImageArchiveError::DuplicateKey);
        }

        let table_len = checked_mul(self.entries.len(), ENTRY_LEN)?;
        let code_offset = align_up(checked_add(HEADER_LEN, table_len)?, CODE_SECTION_ALIGN)?;
        let mut output = vec![0; code_offset];
        let mut rows = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            align_vec(&mut output, CODE_ENTRY_ALIGN)?;
            let entry_code_offset = output.len();
            for word in &entry.code_words {
                output.extend_from_slice(U32::new(*word).as_bytes());
            }
            rows.push(ArchiveEntry {
                key: *entry.key.as_bytes(),
                artifact_digest: *entry.artifact_digest.as_bytes(),
                code_offset: U64::new(to_u64(entry_code_offset)?),
                code_words: U32::new(to_u32(entry.code_words.len())?),
                relocation_count: U32::new(to_u32(entry.relocations.len())?),
                relocation_offset: U64::new(0),
                metadata_offset: U64::new(0),
                metadata_len: U32::new(to_u32(entry.metadata.len())?),
                guest_range_count: U32::new(to_u32(entry.guest_code.len())?),
                guest_ranges_offset: U64::new(0),
                payload_end: U64::new(0),
            });
        }

        let payload_offset = align_up(output.len(), DATA_ALIGN)?;
        output.resize(payload_offset, 0);
        for (entry, row) in self.entries.iter().zip(&mut rows) {
            row.relocation_offset.set(to_u64(output.len())?);
            for relocation in &entry.relocations {
                output
                    .extend_from_slice(ArchiveRelocation::from_relocation(*relocation).as_bytes());
            }
            row.metadata_offset.set(to_u64(output.len())?);
            output.extend_from_slice(&entry.metadata);
            row.guest_ranges_offset.set(to_u64(output.len())?);
            for range in &entry.guest_code {
                output.extend_from_slice(
                    ArchiveGuestRange {
                        rva: U64::new(range.rva),
                        len: U32::new(to_u32(range.bytes.len())?),
                        reserved: U32::new(0),
                    }
                    .as_bytes(),
                );
                output.extend_from_slice(&range.bytes);
            }
            row.payload_end.set(to_u64(output.len())?);
        }

        let total_len = output.len();
        let table_end = checked_add(HEADER_LEN, table_len)?;
        output[HEADER_LEN..table_end].copy_from_slice(rows.as_slice().as_bytes());
        let digest = Digest::hash(&output[HEADER_LEN..]);
        let header = ArchiveHeader {
            magic: MAGIC,
            version: U16::new(VERSION),
            architecture: ARCH_AARCH64,
            flags: 0,
            entry_count: U32::new(to_u32(self.entries.len())?),
            entry_size: U32::new(to_u32(ENTRY_LEN)?),
            namespace: *self.namespace.as_bytes(),
            image: *self.image.as_bytes(),
            code_offset: U64::new(to_u64(code_offset)?),
            code_len: U64::new(to_u64(payload_offset - code_offset)?),
            payload_offset: U64::new(to_u64(payload_offset)?),
            total_len: U64::new(to_u64(total_len)?),
            digest: *digest.as_bytes(),
            reserved: [0; 16],
        };
        output[..HEADER_LEN].copy_from_slice(header.as_bytes());
        Ok(output)
    }
}

#[derive(Copy, Clone, Debug)]
pub struct ImageArchive<'a> {
    bytes: &'a [u8],
    header: &'a ArchiveHeader,
    entries: &'a [ArchiveEntry],
}

impl<'a> ImageArchive<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, ImageArchiveError> {
        let archive = Self::open_served(bytes)?;
        if Digest::hash(&bytes[HEADER_LEN..]) != Digest::new(archive.header.digest) {
            return Err(ImageArchiveError::DigestMismatch);
        }
        archive.validate_entries()?;
        Ok(archive)
    }

    /// Opens an immutable archive already checked by the cache service.
    ///
    /// Header and table bounds remain checked here. Individual entries are
    /// checked when accessed, avoiding a full-file digest and an eager walk of
    /// every entry in each client process.
    pub fn open_served(bytes: &'a [u8]) -> Result<Self, ImageArchiveError> {
        let (header, _) =
            ArchiveHeader::ref_from_prefix(bytes).map_err(|_| ImageArchiveError::Truncated)?;
        if header.magic != MAGIC
            || header.version.get() != VERSION
            || header.architecture != ARCH_AARCH64
            || header.flags != 0
            || header.entry_size.get() as usize != ENTRY_LEN
            || header.reserved != [0; 16]
        {
            return Err(ImageArchiveError::InvalidHeader);
        }
        let entry_count = header.entry_count.get() as usize;
        if entry_count == 0 || entry_count > MAX_ENTRY_COUNT {
            return Err(ImageArchiveError::InvalidHeader);
        }
        let total_len = to_usize(header.total_len.get())?;
        if total_len != bytes.len() {
            return Err(ImageArchiveError::InvalidHeader);
        }
        let table_len = checked_mul(entry_count, ENTRY_LEN)?;
        let table_end = checked_add(HEADER_LEN, table_len)?;
        let code_offset = to_usize(header.code_offset.get())?;
        let code_end = checked_add(code_offset, to_usize(header.code_len.get())?)?;
        let payload_offset = to_usize(header.payload_offset.get())?;
        if table_end > code_offset
            || code_offset % CODE_SECTION_ALIGN != 0
            || code_end != payload_offset
            || payload_offset > total_len
        {
            return Err(ImageArchiveError::InvalidHeader);
        }
        let table = bytes
            .get(HEADER_LEN..table_end)
            .ok_or(ImageArchiveError::Truncated)?;
        let entries = <[ArchiveEntry]>::ref_from_bytes(table)
            .map_err(|_| ImageArchiveError::InvalidHeader)?;
        let archive = Self {
            bytes,
            header,
            entries,
        };
        Ok(archive)
    }

    fn validate_entries(self) -> Result<(), ImageArchiveError> {
        let code_offset = to_usize(self.header.code_offset.get())?;
        let payload_offset = to_usize(self.header.payload_offset.get())?;
        let mut previous_key = None;
        let mut previous_code_end = code_offset;
        let mut previous_payload_end = payload_offset;
        for entry in self.entries {
            if previous_key.is_some_and(|key| key >= entry.key) {
                return Err(ImageArchiveError::InvalidEntry);
            }
            let (code_end, payload_end) = self.validate_entry(entry)?;
            if to_usize(entry.code_offset.get())? < previous_code_end
                || to_usize(entry.relocation_offset.get())? < previous_payload_end
            {
                return Err(ImageArchiveError::InvalidEntry);
            }
            previous_key = Some(entry.key);
            previous_code_end = code_end;
            previous_payload_end = payload_end;
        }
        Ok(())
    }

    #[must_use]
    pub const fn namespace(self) -> Digest {
        Digest::new(self.header.namespace)
    }

    #[must_use]
    pub const fn image(self) -> Digest {
        Digest::new(self.header.image)
    }

    #[must_use]
    pub const fn len(self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.entries.is_empty()
    }

    pub fn find(self, key: Digest) -> Option<ImageArchiveEntry<'a>> {
        let key = key.as_bytes();
        self.entries
            .binary_search_by(|entry| entry.key.as_slice().cmp(key))
            .ok()
            .map(|index| ImageArchiveEntry {
                archive: self,
                entry: &self.entries[index],
                index,
            })
    }

    pub fn entry_layouts(self) -> Result<Vec<ImageArchiveEntryLayout>, ImageArchiveError> {
        self.entries
            .iter()
            .enumerate()
            .map(|(index, entry)| {
                ImageArchiveEntry {
                    archive: self,
                    entry,
                    index,
                }
                .layout()
            })
            .collect()
    }

    pub fn code_range(self) -> Result<Range<usize>, ImageArchiveError> {
        let start = to_usize(self.header.code_offset.get())?;
        let end = checked_add(start, to_usize(self.header.code_len.get())?)?;
        Ok(start..end)
    }

    fn validate_entry(self, entry: &ArchiveEntry) -> Result<(usize, usize), ImageArchiveError> {
        let code_start = to_usize(entry.code_offset.get())?;
        let code_len = checked_mul(entry.code_words.get() as usize, size_of::<u32>())?;
        let code_end = checked_add(code_start, code_len)?;
        let code_section_start = to_usize(self.header.code_offset.get())?;
        let payload_start = to_usize(self.header.payload_offset.get())?;
        if entry.code_words.get() == 0
            || code_start % CODE_ENTRY_ALIGN != 0
            || code_start < code_section_start
            || code_end > payload_start
        {
            return Err(ImageArchiveError::InvalidEntry);
        }
        let relocation_start = to_usize(entry.relocation_offset.get())?;
        let relocation_len = checked_mul(
            entry.relocation_count.get() as usize,
            size_of::<ArchiveRelocation>(),
        )?;
        let relocation_end = checked_add(relocation_start, relocation_len)?;
        let metadata_start = to_usize(entry.metadata_offset.get())?;
        let metadata_end = checked_add(metadata_start, entry.metadata_len.get() as usize)?;
        let guest_start = to_usize(entry.guest_ranges_offset.get())?;
        let payload_end = to_usize(entry.payload_end.get())?;
        if relocation_start < payload_start
            || relocation_end > metadata_start
            || metadata_start > metadata_end
            || metadata_end > guest_start
            || guest_start > payload_end
            || payload_end > self.bytes.len()
        {
            return Err(ImageArchiveError::InvalidEntry);
        }
        let item = ImageArchiveEntry {
            archive: self,
            entry,
            index: 0,
        };
        let mut previous_relocation_end = 0_usize;
        for relocation in item.relocations()? {
            let relocation = relocation.relocation()?;
            let start = relocation.word_offset as usize;
            let end = checked_add(start, 4)?;
            if start < previous_relocation_end || end > entry.code_words.get() as usize {
                return Err(ImageArchiveError::InvalidEntry);
            }
            previous_relocation_end = end;
        }
        if entry.guest_range_count.get() == 0 {
            return Err(ImageArchiveError::InvalidEntry);
        }
        let mut guest_payload_end = guest_start;
        let mut previous_guest_end = 0_u64;
        for range in item.guest_code()? {
            let range = range?;
            let guest_end = range
                .rva
                .checked_add(range.bytes.len() as u64)
                .ok_or(ImageArchiveError::InvalidEntry)?;
            if range.rva < previous_guest_end {
                return Err(ImageArchiveError::InvalidEntry);
            }
            previous_guest_end = guest_end;
            guest_payload_end = range.data_end;
        }
        if guest_payload_end != payload_end {
            return Err(ImageArchiveError::InvalidEntry);
        }
        Ok((code_end, payload_end))
    }
}

#[derive(Copy, Clone, Debug)]
pub struct ImageArchiveEntry<'a> {
    archive: ImageArchive<'a>,
    entry: &'a ArchiveEntry,
    index: usize,
}

impl<'a> ImageArchiveEntry<'a> {
    #[must_use]
    pub const fn key(self) -> Digest {
        Digest::new(self.entry.key)
    }

    #[must_use]
    pub const fn artifact_digest(self) -> Digest {
        Digest::new(self.entry.artifact_digest)
    }

    pub fn code_bytes(self) -> Result<&'a [u8], ImageArchiveError> {
        let start = to_usize(self.entry.code_offset.get())?;
        let len = checked_mul(self.entry.code_words.get() as usize, size_of::<u32>())?;
        self.archive
            .bytes
            .get(start..checked_add(start, len)?)
            .ok_or(ImageArchiveError::InvalidEntry)
    }

    fn relocations(self) -> Result<&'a [ArchiveRelocation], ImageArchiveError> {
        let start = to_usize(self.entry.relocation_offset.get())?;
        let len = checked_mul(
            self.entry.relocation_count.get() as usize,
            size_of::<ArchiveRelocation>(),
        )?;
        let bytes = self
            .archive
            .bytes
            .get(start..checked_add(start, len)?)
            .ok_or(ImageArchiveError::InvalidEntry)?;
        <[ArchiveRelocation]>::ref_from_bytes(bytes).map_err(|_| ImageArchiveError::InvalidEntry)
    }

    pub fn metadata(self) -> Result<&'a [u8], ImageArchiveError> {
        let start = to_usize(self.entry.metadata_offset.get())?;
        self.archive
            .bytes
            .get(start..checked_add(start, self.entry.metadata_len.get() as usize)?)
            .ok_or(ImageArchiveError::InvalidEntry)
    }

    pub fn guest_code(self) -> Result<GuestCodeIter<'a>, ImageArchiveError> {
        let offset = to_usize(self.entry.guest_ranges_offset.get())?;
        let end = to_usize(self.entry.payload_end.get())?;
        if offset > end || end > self.archive.bytes.len() {
            return Err(ImageArchiveError::InvalidEntry);
        }
        Ok(GuestCodeIter {
            bytes: self.archive.bytes,
            offset,
            end,
            remaining: self.entry.guest_range_count.get(),
        })
    }

    pub fn apply_relocations(
        self,
        words: &mut [u32],
        resolver: &impl RelocationResolver,
    ) -> Result<(), ImageArchiveError> {
        if words.len() != self.entry.code_words.get() as usize {
            return Err(ImageArchiveError::InvalidEntry);
        }
        for encoded in self.relocations()? {
            let relocation = encoded.relocation()?;
            let address = match relocation.target {
                RelocationTarget::PrimaryImageOffset(offset) => resolver
                    .primary_image_base()
                    .checked_add_signed(offset)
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
            relocation.apply(words, address)?;
        }
        Ok(())
    }

    pub fn layout(self) -> Result<ImageArchiveEntryLayout, ImageArchiveError> {
        self.archive.validate_entry(self.entry)?;
        let code_start = to_usize(self.entry.code_offset.get())?;
        let code_len = checked_mul(self.entry.code_words.get() as usize, size_of::<u32>())?;
        let metadata_start = to_usize(self.entry.metadata_offset.get())?;
        let metadata_len = self.entry.metadata_len.get() as usize;
        let relocations = self
            .relocations()?
            .iter()
            .map(|relocation| relocation.relocation())
            .collect::<Result<Vec<_>, _>>()?;
        let mut guest_code = Vec::with_capacity(self.entry.guest_range_count.get() as usize);
        for range in self.guest_code()? {
            let range = range?;
            let offset = range.bytes.as_ptr() as usize - self.archive.bytes.as_ptr() as usize;
            guest_code.push(ArchiveGuestCodeLocation {
                rva: range.rva,
                offset,
                len: range.bytes.len(),
            });
        }
        Ok(ImageArchiveEntryLayout {
            index: self.index,
            key: self.key(),
            artifact_digest: self.artifact_digest(),
            code: code_start..checked_add(code_start, code_len)?,
            metadata: metadata_start..checked_add(metadata_start, metadata_len)?,
            relocations,
            guest_code,
        })
    }
}

#[derive(Clone, Debug)]
pub struct ImageArchiveEntryLayout {
    index: usize,
    key: Digest,
    artifact_digest: Digest,
    code: Range<usize>,
    metadata: Range<usize>,
    relocations: Vec<Relocation>,
    guest_code: Vec<ArchiveGuestCodeLocation>,
}

impl ImageArchiveEntryLayout {
    #[must_use]
    pub const fn index(&self) -> usize {
        self.index
    }

    #[must_use]
    pub const fn key(&self) -> Digest {
        self.key
    }

    #[must_use]
    pub const fn artifact_digest(&self) -> Digest {
        self.artifact_digest
    }

    #[must_use]
    pub fn code_range(&self) -> Range<usize> {
        self.code.clone()
    }

    pub fn code_words<'a>(&self, bytes: &'a [u8]) -> Option<&'a [u32]> {
        let code = bytes.get(self.code.clone())?;
        let (prefix, words, suffix) = unsafe { code.align_to::<u32>() };
        (prefix.is_empty() && suffix.is_empty() && !words.is_empty()).then_some(words)
    }

    pub fn metadata<'a>(&self, bytes: &'a [u8]) -> Option<&'a [u8]> {
        bytes.get(self.metadata.clone())
    }

    pub fn visit_guest_code(
        &self,
        bytes: &[u8],
        visitor: &mut dyn FnMut(u64, &[u8]) -> bool,
    ) -> bool {
        self.guest_code.iter().all(|range| {
            bytes
                .get(range.offset..range.offset.saturating_add(range.len))
                .is_some_and(|code| visitor(range.rva, code))
        })
    }

    pub fn apply_relocations(
        &self,
        bytes: &mut [u8],
        resolver: &dyn RelocationResolver,
    ) -> Result<(), ImageArchiveError> {
        let code = bytes
            .get_mut(self.code.clone())
            .ok_or(ImageArchiveError::InvalidEntry)?;
        let (prefix, words, suffix) = unsafe { code.align_to_mut::<u32>() };
        if !prefix.is_empty() || !suffix.is_empty() || words.is_empty() {
            return Err(ImageArchiveError::InvalidEntry);
        }
        for relocation in &self.relocations {
            let address = match relocation.target {
                RelocationTarget::PrimaryImageOffset(offset) => resolver
                    .primary_image_base()
                    .checked_add_signed(offset)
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
            relocation.apply(words, address)?;
        }
        Ok(())
    }

    pub fn encode_verified_artifact(&self, bytes: &[u8]) -> Result<Vec<u8>, ImageArchiveError> {
        let code_words = self
            .code_words(bytes)
            .ok_or(ImageArchiveError::InvalidEntry)?
            .to_vec();
        let metadata = self
            .metadata(bytes)
            .ok_or(ImageArchiveError::InvalidEntry)?
            .to_vec();
        let backend = Aarch64Artifact {
            code_words,
            relocations: self.relocations.clone(),
            metadata,
        }
        .encode()?;
        let mut guest_code = Vec::with_capacity(self.guest_code.len());
        for range in &self.guest_code {
            let code = bytes
                .get(range.offset..range.offset.saturating_add(range.len))
                .ok_or(ImageArchiveError::InvalidEntry)?;
            guest_code.push(GuestCodeRange {
                rva: range.rva,
                bytes: code.to_vec(),
            });
        }
        let artifact = VerifiedArtifact {
            guest_code,
            backend,
        }
        .encode()?;
        if Digest::hash(&artifact) != self.artifact_digest {
            return Err(ImageArchiveError::DigestMismatch);
        }
        Ok(artifact)
    }
}

#[derive(Clone, Debug)]
struct ArchiveGuestCodeLocation {
    rva: u64,
    offset: usize,
    len: usize,
}

#[derive(Copy, Clone, Debug)]
pub struct GuestCodeRangeRef<'a> {
    pub rva: u64,
    pub bytes: &'a [u8],
    data_end: usize,
}

#[derive(Copy, Clone, Debug)]
pub struct GuestCodeIter<'a> {
    bytes: &'a [u8],
    offset: usize,
    end: usize,
    remaining: u32,
}

impl<'a> Iterator for GuestCodeIter<'a> {
    type Item = Result<GuestCodeRangeRef<'a>, ImageArchiveError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let header_end = match checked_add(self.offset, size_of::<ArchiveGuestRange>()) {
            Ok(end) if end <= self.end => end,
            _ => {
                self.remaining = 0;
                return Some(Err(ImageArchiveError::InvalidEntry));
            }
        };
        let header = match ArchiveGuestRange::ref_from_bytes(&self.bytes[self.offset..header_end]) {
            Ok(header) => header,
            Err(_) => {
                self.remaining = 0;
                return Some(Err(ImageArchiveError::InvalidEntry));
            }
        };
        if header.reserved.get() != 0 || header.len.get() == 0 {
            self.remaining = 0;
            return Some(Err(ImageArchiveError::InvalidEntry));
        }
        let data_end = match checked_add(header_end, header.len.get() as usize) {
            Ok(end) if end <= self.end => end,
            _ => {
                self.remaining = 0;
                return Some(Err(ImageArchiveError::InvalidEntry));
            }
        };
        self.offset = data_end;
        self.remaining -= 1;
        Some(Ok(GuestCodeRangeRef {
            rva: header.rva.get(),
            bytes: &self.bytes[header_end..data_end],
            data_end,
        }))
    }
}

fn align_vec(bytes: &mut Vec<u8>, alignment: usize) -> Result<(), ImageArchiveError> {
    let aligned = align_up(bytes.len(), alignment)?;
    bytes.resize(aligned, 0);
    Ok(())
}

fn align_up(value: usize, alignment: usize) -> Result<usize, ImageArchiveError> {
    let mask = alignment
        .checked_sub(1)
        .ok_or(ImageArchiveError::TooLarge)?;
    if !alignment.is_power_of_two() {
        return Err(ImageArchiveError::InvalidHeader);
    }
    value
        .checked_add(mask)
        .map(|value| value & !mask)
        .ok_or(ImageArchiveError::TooLarge)
}

fn checked_add(left: usize, right: usize) -> Result<usize, ImageArchiveError> {
    left.checked_add(right).ok_or(ImageArchiveError::TooLarge)
}

fn checked_mul(left: usize, right: usize) -> Result<usize, ImageArchiveError> {
    left.checked_mul(right).ok_or(ImageArchiveError::TooLarge)
}

fn to_u32(value: usize) -> Result<u32, ImageArchiveError> {
    u32::try_from(value).map_err(|_| ImageArchiveError::TooLarge)
}

fn to_u64(value: usize) -> Result<u64, ImageArchiveError> {
    u64::try_from(value).map_err(|_| ImageArchiveError::TooLarge)
}

fn to_usize(value: u64) -> Result<usize, ImageArchiveError> {
    usize::try_from(value).map_err(|_| ImageArchiveError::TooLarge)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ArtifactCodeValidation, ArtifactCompileKey, ArtifactDomainKey, ArtifactExecutionExtent,
        ArtifactNamespace, GuestMode,
    };

    fn must<T, E: fmt::Debug>(result: Result<T, E>, context: &str) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("{context}: {error:?}"),
        }
    }

    fn must_some<T>(value: Option<T>, context: &str) -> T {
        match value {
            Some(value) => value,
            None => panic!("{context}"),
        }
    }

    fn key(image: Digest, entry_rva: u64) -> ArtifactKey {
        ArtifactKey {
            namespace: ArtifactNamespace {
                engine_build: Digest::hash(b"build"),
                backend_abi: Digest::hash(b"abi"),
                translation_profile: Digest::hash(b"profile"),
                required_host_features: 1,
                guest_mode: GuestMode::X86_64,
            },
            image,
            entry_rva,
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
            guest_len: 4,
        }
    }

    fn artifact(rva: u64, value: u8) -> Vec<u8> {
        let backend = must(
            Aarch64Artifact {
                code_words: vec![0; 5],
                relocations: vec![Relocation {
                    word_offset: 0,
                    kind: RelocationKind::Aarch64MovWide64 { register: 9 },
                    target: RelocationTarget::PrimaryImageOffset(
                        i64::try_from(rva).unwrap_or_else(|_| panic!("rva is too large")),
                    ),
                }],
                metadata: vec![value, value.wrapping_add(1)],
            }
            .encode(),
            "backend encode",
        );
        must(
            VerifiedArtifact {
                guest_code: vec![GuestCodeRange {
                    rva,
                    bytes: vec![value, 2, 3, 4],
                }],
                backend,
            }
            .encode(),
            "verified encode",
        )
    }

    struct Resolver(u64);

    impl RelocationResolver for Resolver {
        fn primary_image_base(&self) -> u64 {
            self.0
        }

        fn image_base(&self, _image: Digest) -> Option<u64> {
            None
        }

        fn shared_code_base(&self) -> u64 {
            0
        }
    }

    #[test]
    fn fixed_layout_has_no_padding() {
        assert_eq!(HEADER_LEN, 160);
        assert_eq!(ENTRY_LEN, 120);
        assert_eq!(size_of::<ArchiveRelocation>(), 48);
        assert_eq!(size_of::<ArchiveGuestRange>(), 16);
    }

    #[test]
    fn archive_round_trip_borrows_code_and_metadata() {
        let image = Digest::hash(b"image");
        let first = key(image, 0x200);
        let second = key(image, 0x100);
        let first_artifact = artifact(0x200, 7);
        let second_artifact = artifact(0x100, 9);
        let mut builder = ImageArchiveBuilder::new(first.namespace.digest(), image);
        must(builder.push(first, &first_artifact), "push first");
        must(builder.push(second, &second_artifact), "push second");
        let bytes = must(builder.finish(), "finish archive");
        let archive = must(ImageArchive::parse(&bytes), "parse archive");

        assert_eq!(archive.namespace(), first.namespace.digest());
        assert_eq!(archive.image(), image);
        assert_eq!(archive.len(), 2);
        let entry = must_some(archive.find(first.digest()), "find first");
        assert_eq!(entry.artifact_digest(), Digest::hash(&first_artifact));
        assert_eq!(must(entry.metadata(), "metadata"), &[7, 8]);
        let mut guest_ranges = must(entry.guest_code(), "guest iterator");
        let guest = must(
            must_some(guest_ranges.next(), "guest range"),
            "valid guest range",
        );
        assert_eq!(guest.rva, 0x200);
        assert_eq!(guest.bytes, &[7, 2, 3, 4]);
        assert_eq!(must(entry.code_bytes(), "code").len(), 20);
        let layout = must(entry.layout(), "entry layout");
        let layouts = must(archive.entry_layouts(), "entry layouts");
        assert_eq!(layouts[layout.index()].key(), first.digest());
        assert_eq!(
            must(layout.encode_verified_artifact(&bytes), "rebuild artifact"),
            first_artifact
        );

        let mut words = vec![0; 5];
        must(
            entry.apply_relocations(&mut words, &Resolver(0x0001_4000_0000)),
            "apply archive relocations",
        );
        let verified = must(VerifiedArtifact::decode(&first_artifact), "verified");
        let backend = must(Aarch64Artifact::decode(&verified.backend), "backend");
        let expected = must(
            backend.relocate(&Resolver(0x0001_4000_0000)),
            "relocate expected",
        );
        assert_eq!(words, expected);
    }

    #[test]
    fn archive_rejects_duplicate_keys_and_corruption() {
        let image = Digest::hash(b"image");
        let key = key(image, 0x100);
        let artifact = artifact(0x100, 1);
        let mut duplicate = ImageArchiveBuilder::new(key.namespace.digest(), image);
        must(duplicate.push(key, &artifact), "push first");
        must(duplicate.push(key, &artifact), "push duplicate");
        assert!(matches!(
            duplicate.finish(),
            Err(ImageArchiveError::DuplicateKey)
        ));

        let mut builder = ImageArchiveBuilder::new(key.namespace.digest(), image);
        must(builder.push(key, &artifact), "push");
        let mut bytes = must(builder.finish(), "finish");
        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        assert!(matches!(
            ImageArchive::parse(&bytes),
            Err(ImageArchiveError::DigestMismatch)
        ));
    }

    #[test]
    fn served_archive_checks_selected_entry() {
        let image = Digest::hash(b"image");
        let key = key(image, 0x100);
        let artifact = artifact(0x100, 1);
        let mut builder = ImageArchiveBuilder::new(key.namespace.digest(), image);
        must(builder.push(key, &artifact), "push");
        let mut bytes = must(builder.finish(), "finish");
        let (entry, _) = must(
            ArchiveEntry::mut_from_prefix(&mut bytes[HEADER_LEN..]),
            "entry header",
        );
        entry.code_offset = U64::new(HEADER_LEN as u64);

        let archive = must(ImageArchive::open_served(&bytes), "open served archive");
        let entry = must_some(archive.find(key.digest()), "find entry");
        assert!(matches!(
            entry.layout(),
            Err(ImageArchiveError::InvalidEntry)
        ));
    }
}
