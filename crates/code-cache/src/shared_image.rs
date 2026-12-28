use alloc::vec::Vec;
use core::fmt;
use core::hint::spin_loop;
use core::mem::{align_of, size_of};
use core::ops::Range;
use core::ptr;
use core::slice;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};

use zerocopy::byteorder::little_endian::{U16, U32, U64};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::{Digest, GuestCodeRange, Relocation, RelocationBases, RelocationTarget};

const MAGIC: [u8; 4] = *b"C86S";
const VERSION: u32 = 9;
const HEADER_BYTES: usize = 4096;
const SMALL_IMAGE_BYTES: usize = 4 * 1024 * 1024;
const MEDIUM_IMAGE_BYTES: usize = 16 * 1024 * 1024;
const SMALL_SLOT_COUNT: usize = 2_048;
const MEDIUM_SLOT_COUNT: usize = 8_192;
const LARGE_SLOT_COUNT: usize = 32_768;
const SMALL_STUB_POOL_BYTES: usize = 128 * 1024;
const MEDIUM_STUB_POOL_BYTES: usize = 512 * 1024;
const LARGE_STUB_POOL_BYTES: usize = 2 * 1024 * 1024;
const MAX_SLOT_SEARCH: usize = 32;
const CLAIM_SPINS: usize = 128;
const SLOT_EMPTY: u32 = 0;
const SLOT_CLAIMED: u32 = 1;
const SLOT_WRITING: u32 = 2;
const SLOT_READY: u32 = 3;
const SLOT_UNUSED: u32 = 4;
const SLOT_RETIRED: u32 = 5;
const PAYLOAD_MAGIC: [u8; 4] = *b"C86E";
const PAYLOAD_VERSION: u16 = 3;

pub const SHARED_IMAGE_BYTES: usize = 64 * 1024 * 1024;

#[must_use]
pub const fn shared_image_bytes_for_generation(generation: u32) -> usize {
    match generation {
        0 => SMALL_IMAGE_BYTES,
        1 => MEDIUM_IMAGE_BYTES,
        _ => SHARED_IMAGE_BYTES,
    }
}

const fn slot_count_for_len(len: usize) -> usize {
    if len >= SHARED_IMAGE_BYTES {
        LARGE_SLOT_COUNT
    } else if len >= MEDIUM_IMAGE_BYTES {
        MEDIUM_SLOT_COUNT
    } else {
        SMALL_SLOT_COUNT
    }
}

const fn stub_pool_bytes_for_len(len: usize) -> usize {
    if len >= SHARED_IMAGE_BYTES {
        LARGE_STUB_POOL_BYTES
    } else if len >= MEDIUM_IMAGE_BYTES {
        MEDIUM_STUB_POOL_BYTES
    } else {
        SMALL_STUB_POOL_BYTES
    }
}

#[repr(C, align(64))]
struct SharedHeader {
    magic: [u8; 4],
    version: u32,
    total_len: u64,
    data_offset: u64,
    slot_count: u32,
    generation: u32,
    full: AtomicU32,
    reserved: u32,
    namespace: [u8; Digest::LEN],
    image: [u8; Digest::LEN],
    binding: [u8; Digest::LEN],
    data_cursor: AtomicU64,
    validation_session: AtomicU64,
    primary_image_base: AtomicU64,
}

#[repr(C, align(64))]
struct SharedSlot {
    state: AtomicU32,
    payload_len: u32,
    payload_offset: u64,
    key: [u8; Digest::LEN],
    artifact_digest: [u8; Digest::LEN],
    writer_process: u64,
    writer_started: u64,
    validated_session: AtomicU64,
    reserved: [u8; 24],
}

const _: () = assert!(size_of::<SharedSlot>() == 128);

#[repr(C)]
#[derive(Copy, Clone, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned)]
struct PayloadHeader {
    magic: [u8; 4],
    version: U16,
    reserved: U16,
    code_words: U32,
    metadata_len: U32,
    relocation_count: U32,
    source_count: U32,
    source_bytes: U32,
    reserved2: U32,
}

const _: () = assert!(size_of::<PayloadHeader>() == 32);

#[repr(C)]
#[derive(Copy, Clone, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned)]
struct RelocationRecord {
    word_offset: U32,
    kind: u8,
    register: u8,
    reserved: [u8; 2],
    value: U64,
}

#[repr(C)]
#[derive(Copy, Clone, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned)]
struct SourceHeader {
    rva: U64,
    len: U32,
    reserved: U32,
}

struct PayloadLayout {
    code: Range<usize>,
    metadata: Range<usize>,
    relocations: Range<usize>,
    source_headers: Range<usize>,
    source_bytes: Range<usize>,
}

#[derive(Copy, Clone)]
pub struct SharedImage {
    base: *mut u8,
    len: usize,
}

unsafe impl Send for SharedImage {}
unsafe impl Sync for SharedImage {}

impl fmt::Debug for SharedImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedImage")
            .field("base", &self.base)
            .field("len", &self.len)
            .finish()
    }
}

#[derive(Debug)]
pub enum SharedLookup {
    Hit(SharedEntry),
    Vacant(SharedReservation),
    Busy,
    Full,
}

#[derive(Copy, Clone, Debug)]
pub enum SharedFind {
    Hit(SharedEntry),
    Missing,
    Busy(SharedWriter),
    Full,
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct SharedWriter {
    pub process: u64,
    pub started: u64,
}

enum SlotSearch {
    Hit(SharedEntry),
    Vacant(usize),
    Busy(SharedWriter),
    Full,
}

#[derive(Debug)]
pub struct SharedReservation {
    image: SharedImage,
    slot_index: usize,
    active: bool,
}

#[derive(Copy, Clone, Debug)]
pub struct SharedEntry {
    image: SharedImage,
    slot_index: usize,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SharedImageError {
    Misaligned,
    TooSmall,
    InvalidHeader,
    InvalidEntry,
    NoSpace,
}

impl SharedImage {
    pub fn initialize(
        bytes: &mut [u8],
        namespace: Digest,
        image: Digest,
        binding: Digest,
        generation: u32,
    ) -> Result<Self, SharedImageError> {
        Self::initialize_inner(bytes, namespace, image, binding, generation, false)
    }

    pub fn initialize_zeroed(
        bytes: &mut [u8],
        namespace: Digest,
        image: Digest,
        binding: Digest,
        generation: u32,
    ) -> Result<Self, SharedImageError> {
        Self::initialize_inner(bytes, namespace, image, binding, generation, true)
    }

    fn initialize_inner(
        bytes: &mut [u8],
        namespace: Digest,
        image: Digest,
        binding: Digest,
        generation: u32,
        already_zeroed: bool,
    ) -> Result<Self, SharedImageError> {
        let shared = unsafe { Self::from_raw(bytes.as_mut_ptr(), bytes.len())? };
        let slot_count = slot_count_for_len(bytes.len());
        let data_offset = data_offset_for_slots(slot_count);
        if bytes.len() < minimum_len_for(bytes.len()) {
            return Err(SharedImageError::TooSmall);
        }
        if !already_zeroed {
            bytes[..data_offset].fill(0);
        } else {
            bytes[..HEADER_BYTES].fill(0);
        }
        unsafe {
            ptr::write(
                shared.base.cast::<SharedHeader>(),
                SharedHeader {
                    magic: MAGIC,
                    version: VERSION,
                    total_len: bytes.len() as u64,
                    data_offset: data_offset as u64,
                    slot_count: slot_count as u32,
                    generation,
                    full: AtomicU32::new(0),
                    reserved: 0,
                    namespace: *namespace.as_bytes(),
                    image: *image.as_bytes(),
                    binding: *binding.as_bytes(),
                    data_cursor: AtomicU64::new(data_offset as u64),
                    validation_session: AtomicU64::new(1),
                    primary_image_base: AtomicU64::new(0),
                },
            );
        }
        fence(Ordering::Release);
        Ok(shared)
    }

    pub unsafe fn from_raw(base: *mut u8, len: usize) -> Result<Self, SharedImageError> {
        if base.is_null() || !(base as usize).is_multiple_of(align_of::<SharedHeader>()) {
            return Err(SharedImageError::Misaligned);
        }
        if len < minimum_len_for(len) {
            return Err(SharedImageError::TooSmall);
        }
        Ok(Self { base, len })
    }

    pub fn open(
        bytes: &mut [u8],
        namespace: Digest,
        image: Digest,
        binding: Digest,
        generation: u32,
    ) -> Result<Self, SharedImageError> {
        let shared = unsafe { Self::from_raw(bytes.as_mut_ptr(), bytes.len())? };
        let slot_count = slot_count_for_len(bytes.len());
        let data_offset = data_offset_for_slots(slot_count);
        let header = shared.header();
        if header.magic != MAGIC
            || header.version != VERSION
            || header.total_len != bytes.len() as u64
            || header.data_offset != data_offset as u64
            || header.slot_count != slot_count as u32
            || header.generation != generation
            || header.full.load(Ordering::Relaxed) > 1
            || header.reserved != 0
            || header.namespace != *namespace.as_bytes()
            || header.image != *image.as_bytes()
            || header.binding != *binding.as_bytes()
            || header.validation_session.load(Ordering::Relaxed) == 0
        {
            return Err(SharedImageError::InvalidHeader);
        }
        Ok(shared)
    }

    pub fn begin_validation_session(&self, session: u64) -> Result<(), SharedImageError> {
        if session == 0 {
            return Err(SharedImageError::InvalidHeader);
        }
        self.header()
            .validation_session
            .store(session, Ordering::Release);
        Ok(())
    }

    pub fn acquire(&self, key: Digest) -> Result<SharedLookup, SharedImageError> {
        self.acquire_as(key, SharedWriter::default())
    }

    pub fn acquire_as(
        &self,
        key: Digest,
        writer: SharedWriter,
    ) -> Result<SharedLookup, SharedImageError> {
        match self.search(key)? {
            SlotSearch::Hit(entry) => Ok(SharedLookup::Hit(entry)),
            SlotSearch::Vacant(index) => match self.claim(index, key, writer) {
                Some(reservation) => Ok(SharedLookup::Vacant(reservation)),
                None => Ok(SharedLookup::Busy),
            },
            SlotSearch::Busy(_) => Ok(SharedLookup::Busy),
            SlotSearch::Full => Ok(SharedLookup::Full),
        }
    }

    pub fn find(&self, key: Digest) -> Result<SharedFind, SharedImageError> {
        match self.search(key)? {
            SlotSearch::Hit(entry) => Ok(SharedFind::Hit(entry)),
            SlotSearch::Vacant(_) => Ok(SharedFind::Missing),
            SlotSearch::Busy(writer) => Ok(SharedFind::Busy(writer)),
            SlotSearch::Full => Ok(SharedFind::Full),
        }
    }

    pub fn reject(&self, key: Digest, artifact_digest: Digest) -> bool {
        let slot_count = self.slot_count();
        let start = slot_start(key, slot_count);
        for distance in 0..MAX_SLOT_SEARCH {
            let slot = self.slot((start + distance) & (slot_count - 1));
            match slot.state.load(Ordering::Acquire) {
                SLOT_READY if slot.key == *key.as_bytes() => {
                    if slot.artifact_digest != *artifact_digest.as_bytes() {
                        return false;
                    }
                    return slot
                        .state
                        .compare_exchange(
                            SLOT_READY,
                            SLOT_RETIRED,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok();
                }
                SLOT_EMPTY => return false,
                SLOT_READY | SLOT_CLAIMED | SLOT_WRITING | SLOT_UNUSED | SLOT_RETIRED => {}
                _ => return false,
            }
        }
        false
    }

    pub unsafe fn reclaim_writer(&self, key: Digest, writer: SharedWriter) -> bool {
        let slot_count = self.slot_count();
        let start = slot_start(key, slot_count);
        for distance in 0..MAX_SLOT_SEARCH {
            let slot = self.slot((start + distance) & (slot_count - 1));
            match slot.state.load(Ordering::Acquire) {
                SLOT_WRITING if slot.key == *key.as_bytes() => {
                    if shared_writer(slot) != writer {
                        return false;
                    }
                    return slot
                        .state
                        .compare_exchange(
                            SLOT_WRITING,
                            SLOT_UNUSED,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok();
                }
                SLOT_EMPTY => return false,
                SLOT_READY | SLOT_CLAIMED | SLOT_WRITING | SLOT_UNUSED | SLOT_RETIRED => {}
                _ => return false,
            }
        }
        false
    }

    fn search(&self, key: Digest) -> Result<SlotSearch, SharedImageError> {
        let slot_count = self.slot_count();
        let start = slot_start(key, slot_count);
        let full = self.header().full.load(Ordering::Acquire) != 0;
        let mut reusable = None;
        for distance in 0..MAX_SLOT_SEARCH {
            let index = (start + distance) & (slot_count - 1);
            let slot = self.slot(index);
            let mut state = slot.state.load(Ordering::Acquire);
            if state == SLOT_CLAIMED {
                for _ in 0..CLAIM_SPINS {
                    spin_loop();
                    state = slot.state.load(Ordering::Acquire);
                    if state != SLOT_CLAIMED {
                        break;
                    }
                }
            }
            match state {
                SLOT_READY => {
                    if slot.key == *key.as_bytes() {
                        let entry = SharedEntry {
                            image: *self,
                            slot_index: index,
                        };
                        entry.validate_for_session()?;
                        return Ok(SlotSearch::Hit(entry));
                    }
                }
                SLOT_WRITING => {
                    if slot.key == *key.as_bytes() {
                        return Ok(SlotSearch::Busy(shared_writer(slot)));
                    }
                }
                SLOT_CLAIMED => return Ok(SlotSearch::Busy(SharedWriter::default())),
                SLOT_RETIRED => {}
                SLOT_UNUSED => {
                    reusable.get_or_insert(index);
                }
                SLOT_EMPTY => {
                    return Ok(if full {
                        SlotSearch::Full
                    } else {
                        SlotSearch::Vacant(reusable.unwrap_or(index))
                    });
                }
                _ => return Err(SharedImageError::InvalidEntry),
            }
        }
        Ok(if full {
            SlotSearch::Full
        } else {
            reusable.map_or(SlotSearch::Full, SlotSearch::Vacant)
        })
    }

    #[must_use]
    pub fn data_range(&self) -> Range<usize> {
        self.data_offset()..self.data_limit()
    }

    #[must_use]
    pub fn stub_pool_range(&self) -> Range<usize> {
        self.data_limit()..self.len
    }

    #[must_use]
    pub fn data_cursor(&self) -> usize {
        self.header().data_cursor.load(Ordering::Acquire) as usize
    }

    pub fn claim_or_get_primary_image_base(&self, base: u64) -> u64 {
        let current = self.header().primary_image_base.load(Ordering::Acquire);
        if current != 0 || base == 0 {
            return current;
        }
        match self.header().primary_image_base.compare_exchange(
            0,
            base,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => base,
            Err(existing) => existing,
        }
    }

    fn slot_count(&self) -> usize {
        slot_count_for_len(self.len)
    }

    fn data_offset(&self) -> usize {
        data_offset_for_slots(self.slot_count())
    }

    fn data_limit(&self) -> usize {
        self.len.saturating_sub(stub_pool_bytes_for_len(self.len))
    }

    fn claim(&self, index: usize, key: Digest, writer: SharedWriter) -> Option<SharedReservation> {
        let slot = self.slot(index);
        let state = slot.state.load(Ordering::Relaxed);
        if !matches!(state, SLOT_EMPTY | SLOT_UNUSED)
            || slot
                .state
                .compare_exchange(state, SLOT_CLAIMED, Ordering::AcqRel, Ordering::Relaxed)
                .is_err()
        {
            return None;
        }
        unsafe {
            ptr::write(ptr::addr_of!(slot.key).cast_mut(), *key.as_bytes());
            ptr::write(
                ptr::addr_of!(slot.writer_process).cast_mut(),
                writer.process,
            );
            ptr::write(
                ptr::addr_of!(slot.writer_started).cast_mut(),
                writer.started,
            );
        }
        slot.validated_session.store(0, Ordering::Relaxed);
        slot.state.store(SLOT_WRITING, Ordering::Release);
        Some(SharedReservation {
            image: *self,
            slot_index: index,
            active: true,
        })
    }

    fn header(&self) -> &SharedHeader {
        unsafe { &*self.base.cast::<SharedHeader>() }
    }

    fn slot(&self, index: usize) -> &SharedSlot {
        let offset = HEADER_BYTES + index * size_of::<SharedSlot>();
        unsafe { &*self.base.add(offset).cast::<SharedSlot>() }
    }
}

impl SharedReservation {
    pub fn publish(
        self,
        code_words: &[u32],
        metadata: &[u8],
        guest_code: &[GuestCodeRange],
    ) -> Result<SharedEntry, SharedImageError> {
        self.publish_with_relocations(code_words, metadata, &[], guest_code)
    }

    pub fn publish_with_relocations(
        mut self,
        code_words: &[u32],
        metadata: &[u8],
        relocations: &[Relocation],
        guest_code: &[GuestCodeRange],
    ) -> Result<SharedEntry, SharedImageError> {
        if code_words.is_empty() || metadata.is_empty() {
            return Err(SharedImageError::InvalidEntry);
        }
        let code_bytes = code_words
            .len()
            .checked_mul(size_of::<u32>())
            .ok_or(SharedImageError::NoSpace)?;
        let relocation_bytes = relocations
            .len()
            .checked_mul(size_of::<RelocationRecord>())
            .ok_or(SharedImageError::NoSpace)?;
        let source_headers = guest_code
            .len()
            .checked_mul(size_of::<SourceHeader>())
            .ok_or(SharedImageError::NoSpace)?;
        let mut source_bytes = 0_usize;
        let mut previous_end = 0_u64;
        for (index, range) in guest_code.iter().enumerate() {
            let len = u64::try_from(range.bytes.len()).map_err(|_| SharedImageError::NoSpace)?;
            let end = range
                .rva
                .checked_add(len)
                .ok_or(SharedImageError::InvalidEntry)?;
            if range.bytes.is_empty() || (index != 0 && range.rva < previous_end) {
                return Err(SharedImageError::InvalidEntry);
            }
            previous_end = end;
            source_bytes = source_bytes
                .checked_add(range.bytes.len())
                .ok_or(SharedImageError::NoSpace)?;
        }
        let payload_len = size_of::<PayloadHeader>()
            .checked_add(code_bytes)
            .and_then(|len| len.checked_add(metadata.len()))
            .and_then(|len| len.checked_add(relocation_bytes))
            .and_then(|len| len.checked_add(source_headers))
            .and_then(|len| len.checked_add(source_bytes))
            .ok_or(SharedImageError::NoSpace)?;
        let payload_offset = self.reserve(payload_len)?;
        let payload =
            unsafe { slice::from_raw_parts_mut(self.image.base.add(payload_offset), payload_len) };
        let header = PayloadHeader {
            magic: PAYLOAD_MAGIC,
            version: U16::new(PAYLOAD_VERSION),
            reserved: U16::new(0),
            code_words: U32::new(
                u32::try_from(code_words.len()).map_err(|_| SharedImageError::NoSpace)?,
            ),
            metadata_len: U32::new(
                u32::try_from(metadata.len()).map_err(|_| SharedImageError::NoSpace)?,
            ),
            relocation_count: U32::new(
                u32::try_from(relocations.len()).map_err(|_| SharedImageError::NoSpace)?,
            ),
            source_count: U32::new(
                u32::try_from(guest_code.len()).map_err(|_| SharedImageError::NoSpace)?,
            ),
            source_bytes: U32::new(
                u32::try_from(source_bytes).map_err(|_| SharedImageError::NoSpace)?,
            ),
            reserved2: U32::new(0),
        };
        payload[..size_of::<PayloadHeader>()].copy_from_slice(header.as_bytes());
        let code_start = size_of::<PayloadHeader>();
        let metadata_start = code_start + code_bytes;
        let relocations_start = metadata_start + metadata.len();
        let source_headers_start = relocations_start + relocation_bytes;
        let source_bytes_start = source_headers_start + source_headers;
        let code = unsafe { slice::from_raw_parts(code_words.as_ptr().cast::<u8>(), code_bytes) };
        payload[code_start..metadata_start].copy_from_slice(code);
        payload[metadata_start..relocations_start].copy_from_slice(metadata);
        for (index, relocation) in relocations.iter().enumerate() {
            let (kind, value) = match relocation.target {
                RelocationTarget::PrimaryImageOffset(offset) => (1_u8, offset as u64),
                RelocationTarget::SharedCodeOffset(offset) => (3_u8, u64::from(offset)),
            };
            let record = RelocationRecord {
                word_offset: U32::new(relocation.word_offset),
                kind,
                register: relocation.register,
                reserved: [0; 2],
                value: U64::new(value),
            };
            let start = relocations_start + index * size_of::<RelocationRecord>();
            payload[start..start + size_of::<RelocationRecord>()]
                .copy_from_slice(record.as_bytes());
        }
        let mut source_cursor = source_bytes_start;
        for (index, range) in guest_code.iter().enumerate() {
            let header_start = source_headers_start + index * size_of::<SourceHeader>();
            let source = SourceHeader {
                rva: U64::new(range.rva),
                len: U32::new(
                    u32::try_from(range.bytes.len()).map_err(|_| SharedImageError::NoSpace)?,
                ),
                reserved: U32::new(0),
            };
            payload[header_start..header_start + size_of::<SourceHeader>()]
                .copy_from_slice(source.as_bytes());
            let source_end = source_cursor + range.bytes.len();
            payload[source_cursor..source_end].copy_from_slice(&range.bytes);
            source_cursor = source_end;
        }
        let artifact_digest = Digest::hash(payload);

        let slot = self.image.slot(self.slot_index);
        unsafe {
            ptr::write(
                ptr::addr_of!(slot.payload_offset).cast_mut(),
                payload_offset as u64,
            );
            ptr::write(
                ptr::addr_of!(slot.payload_len).cast_mut(),
                u32::try_from(payload_len).map_err(|_| SharedImageError::NoSpace)?,
            );
            ptr::write(
                ptr::addr_of!(slot.artifact_digest).cast_mut(),
                *artifact_digest.as_bytes(),
            );
        }
        slot.validated_session.store(
            self.image
                .header()
                .validation_session
                .load(Ordering::Acquire),
            Ordering::Relaxed,
        );
        fence(Ordering::Release);
        slot.state.store(SLOT_READY, Ordering::Release);
        self.active = false;
        Ok(SharedEntry {
            image: self.image,
            slot_index: self.slot_index,
        })
    }

    fn reserve(&self, len: usize) -> Result<usize, SharedImageError> {
        let header = self.image.header();
        let mut cursor = header.data_cursor.load(Ordering::Relaxed);
        loop {
            let start = align_up(
                usize::try_from(cursor).map_err(|_| SharedImageError::NoSpace)?,
                16,
            )
            .ok_or(SharedImageError::NoSpace)?;
            let end = start.checked_add(len).ok_or(SharedImageError::NoSpace)?;
            if end > self.image.data_limit() {
                header.full.store(1, Ordering::Release);
                return Err(SharedImageError::NoSpace);
            }
            match header.data_cursor.compare_exchange_weak(
                cursor,
                end as u64,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(start),
                Err(updated) => cursor = updated,
            }
        }
    }
}

impl Drop for SharedReservation {
    fn drop(&mut self) {
        if self.active {
            self.image
                .slot(self.slot_index)
                .state
                .store(SLOT_UNUSED, Ordering::Release);
        }
    }
}

impl SharedEntry {
    pub fn artifact_digest(&self) -> Digest {
        Digest::new(self.image.slot(self.slot_index).artifact_digest)
    }

    pub fn code_words(&self) -> Result<&[u32], SharedImageError> {
        let (payload, layout) = self.layout()?;
        let code = &payload[layout.code];
        if !(code.as_ptr() as usize).is_multiple_of(align_of::<u32>()) {
            return Err(SharedImageError::InvalidEntry);
        }
        Ok(unsafe {
            slice::from_raw_parts(code.as_ptr().cast::<u32>(), code.len() / size_of::<u32>())
        })
    }

    pub fn metadata(&self) -> Result<&[u8], SharedImageError> {
        let (payload, layout) = self.layout()?;
        Ok(&payload[layout.metadata])
    }

    pub fn visit_guest_code(
        &self,
        visitor: &mut dyn FnMut(u64, &[u8]) -> bool,
    ) -> Result<bool, SharedImageError> {
        let (payload, layout) = self.layout()?;
        let mut source_cursor = layout.source_bytes.start;
        let mut previous_end = 0_u64;
        for (index, header_bytes) in payload[layout.source_headers]
            .as_chunks::<{ size_of::<SourceHeader>() }>()
            .0
            .iter()
            .enumerate()
        {
            let header = SourceHeader::ref_from_bytes(header_bytes)
                .map_err(|_| SharedImageError::InvalidEntry)?;
            let rva = header.rva.get();
            let len = header.len.get() as usize;
            let end_rva = rva
                .checked_add(len as u64)
                .ok_or(SharedImageError::InvalidEntry)?;
            let source_end = source_cursor
                .checked_add(len)
                .ok_or(SharedImageError::InvalidEntry)?;
            if header.reserved.get() != 0
                || len == 0
                || (index != 0 && rva < previous_end)
                || source_end > layout.source_bytes.end
            {
                return Err(SharedImageError::InvalidEntry);
            }
            if !visitor(rva, &payload[source_cursor..source_end]) {
                return Ok(false);
            }
            previous_end = end_rva;
            source_cursor = source_end;
        }
        if source_cursor != layout.source_bytes.end {
            return Err(SharedImageError::InvalidEntry);
        }
        Ok(true)
    }

    pub fn code_range(&self) -> Result<Range<usize>, SharedImageError> {
        let (_, layout) = self.layout()?;
        let slot = self.image.slot(self.slot_index);
        let start = usize::try_from(slot.payload_offset)
            .map_err(|_| SharedImageError::InvalidEntry)?
            .checked_add(layout.code.start)
            .ok_or(SharedImageError::InvalidEntry)?;
        let end = start
            .checked_add(layout.code.len())
            .ok_or(SharedImageError::InvalidEntry)?;
        (end <= self.image.data_limit())
            .then_some(start..end)
            .ok_or(SharedImageError::InvalidEntry)
    }

    pub fn relocate_code_words(
        &self,
        bases: &RelocationBases,
    ) -> Result<Vec<u32>, SharedImageError> {
        let (payload, layout) = self.layout()?;
        let code = &payload[layout.code.clone()];
        if !(code.as_ptr() as usize).is_multiple_of(align_of::<u32>()) {
            return Err(SharedImageError::InvalidEntry);
        }
        let words_slice = unsafe {
            slice::from_raw_parts(code.as_ptr().cast::<u32>(), code.len() / size_of::<u32>())
        };
        let mut words = words_slice.to_vec();
        let private_code_bytes = unsafe {
            slice::from_raw_parts(
                words.as_ptr().cast::<u8>(),
                words.len() * size_of::<u32>(),
            )
        };
        let private_relocations = payload[layout.relocations.clone()].to_vec();
        let digest = Digest::hash_parts(&[
            &payload[..layout.code.start],
            private_code_bytes,
            &payload[layout.code.end..layout.relocations.start],
            &private_relocations,
            &payload[layout.relocations.end..],
        ]);
        if digest != self.artifact_digest() {
            return Err(SharedImageError::InvalidEntry);
        }
        for record_bytes in private_relocations
            .as_chunks::<{ size_of::<RelocationRecord>() }>()
            .0
        {
            let record = RelocationRecord::ref_from_bytes(record_bytes)
                .map_err(|_| SharedImageError::InvalidEntry)?;
            if record.reserved != [0; 2] || record.register >= 31 {
                return Err(SharedImageError::InvalidEntry);
            }
            let value = record.value.get();
            let target = match record.kind {
                1 => RelocationTarget::PrimaryImageOffset(value as i64),
                3 if value <= u64::from(u32::MAX) => {
                    RelocationTarget::SharedCodeOffset(value as u32)
                }
                _ => return Err(SharedImageError::InvalidEntry),
            };
            let address = match target {
                RelocationTarget::PrimaryImageOffset(offset) => bases
                    .primary_image_base()
                    .checked_add_signed(offset)
                    .ok_or(SharedImageError::InvalidEntry)?,
                RelocationTarget::SharedCodeOffset(offset) => bases
                    .shared_code_base()
                    .checked_add(u64::from(offset))
                    .ok_or(SharedImageError::InvalidEntry)?,
            };
            let relocation = Relocation {
                word_offset: record.word_offset.get(),
                register: record.register,
                target,
            };
            relocation
                .apply(&mut words, address)
                .map_err(|_| SharedImageError::InvalidEntry)?;
        }
        Ok(words)
    }

    fn validate_relocations(&self) -> Result<(), SharedImageError> {
        let (payload, layout) = self.layout()?;
        let code_word_count = layout.code.len() / size_of::<u32>();
        for record_bytes in payload[layout.relocations]
            .as_chunks::<{ size_of::<RelocationRecord>() }>()
            .0
        {
            let record = RelocationRecord::ref_from_bytes(record_bytes)
                .map_err(|_| SharedImageError::InvalidEntry)?;
            let word_offset = record.word_offset.get() as usize;
            let value = record.value.get();
            let valid_kind = record.kind == 1 || (record.kind == 3 && value <= u64::from(u32::MAX));
            if record.reserved != [0; 2]
                || record.register >= 31
                || !valid_kind
                || word_offset.checked_add(4).is_none_or(|end| end > code_word_count)
            {
                return Err(SharedImageError::InvalidEntry);
            }
        }
        Ok(())
    }

    fn validate(&self) -> Result<(), SharedImageError> {
        self.code_words()?;
        self.metadata()?;
        self.validate_relocations()?;
        self.visit_guest_code(&mut |_, _| true)?;
        let (payload, _) = self.layout()?;
        if Digest::hash(payload) != self.artifact_digest() {
            return Err(SharedImageError::InvalidEntry);
        }
        Ok(())
    }

    fn validate_for_session(&self) -> Result<(), SharedImageError> {
        let session = self
            .image
            .header()
            .validation_session
            .load(Ordering::Acquire);
        if session == 0 {
            return Err(SharedImageError::InvalidHeader);
        }
        let slot = self.image.slot(self.slot_index);
        if slot.validated_session.load(Ordering::Acquire) == session {
            return Ok(());
        }
        self.validate()?;
        slot.validated_session.store(session, Ordering::Release);
        Ok(())
    }

    fn layout(&self) -> Result<(&[u8], PayloadLayout), SharedImageError> {
        let slot = self.image.slot(self.slot_index);
        if !matches!(
            slot.state.load(Ordering::Acquire),
            SLOT_READY | SLOT_RETIRED
        ) {
            return Err(SharedImageError::InvalidEntry);
        }
        let offset =
            usize::try_from(slot.payload_offset).map_err(|_| SharedImageError::InvalidEntry)?;
        let len = slot.payload_len as usize;
        let end = offset
            .checked_add(len)
            .ok_or(SharedImageError::InvalidEntry)?;
        if offset < self.image.data_offset()
            || end > self.image.data_limit()
            || len < size_of::<PayloadHeader>()
        {
            return Err(SharedImageError::InvalidEntry);
        }
        let payload = unsafe { slice::from_raw_parts(self.image.base.add(offset), len) };
        let header = PayloadHeader::ref_from_bytes(&payload[..size_of::<PayloadHeader>()])
            .map_err(|_| SharedImageError::InvalidEntry)?;
        if header.magic != PAYLOAD_MAGIC
            || header.version.get() != PAYLOAD_VERSION
            || header.reserved.get() != 0
            || header.reserved2.get() != 0
            || header.code_words.get() == 0
            || header.metadata_len.get() == 0
        {
            return Err(SharedImageError::InvalidEntry);
        }
        let code_start = size_of::<PayloadHeader>();
        let code_end = code_start
            .checked_add(
                (header.code_words.get() as usize)
                    .checked_mul(size_of::<u32>())
                    .ok_or(SharedImageError::InvalidEntry)?,
            )
            .ok_or(SharedImageError::InvalidEntry)?;
        let metadata_end = code_end
            .checked_add(header.metadata_len.get() as usize)
            .ok_or(SharedImageError::InvalidEntry)?;
        let relocations_end = metadata_end
            .checked_add(
                (header.relocation_count.get() as usize)
                    .checked_mul(size_of::<RelocationRecord>())
                    .ok_or(SharedImageError::InvalidEntry)?,
            )
            .ok_or(SharedImageError::InvalidEntry)?;
        let source_headers_end = relocations_end
            .checked_add(
                (header.source_count.get() as usize)
                    .checked_mul(size_of::<SourceHeader>())
                    .ok_or(SharedImageError::InvalidEntry)?,
            )
            .ok_or(SharedImageError::InvalidEntry)?;
        let source_bytes_end = source_headers_end
            .checked_add(header.source_bytes.get() as usize)
            .ok_or(SharedImageError::InvalidEntry)?;
        if source_bytes_end != payload.len() {
            return Err(SharedImageError::InvalidEntry);
        }
        Ok((
            payload,
            PayloadLayout {
                code: code_start..code_end,
                metadata: code_end..metadata_end,
                relocations: metadata_end..relocations_end,
                source_headers: relocations_end..source_headers_end,
                source_bytes: source_headers_end..source_bytes_end,
            },
        ))
    }
}

fn minimum_len_for(len: usize) -> usize {
    let slot_count = slot_count_for_len(len);
    data_offset_for_slots(slot_count)
        .saturating_add(stub_pool_bytes_for_len(len))
        .saturating_add(size_of::<PayloadHeader>())
        .saturating_add(size_of::<u32>())
        .saturating_add(1)
}

fn data_offset_for_slots(slot_count: usize) -> usize {
    align_up(
        HEADER_BYTES + slot_count * size_of::<SharedSlot>(),
        HEADER_BYTES,
    )
    .unwrap_or(usize::MAX)
}

fn slot_start(key: Digest, slot_count: usize) -> usize {
    let mut bytes = [0; size_of::<u64>()];
    bytes.copy_from_slice(&key.as_bytes()[..size_of::<u64>()]);
    u64::from_le_bytes(bytes) as usize & (slot_count - 1)
}

fn shared_writer(slot: &SharedSlot) -> SharedWriter {
    SharedWriter {
        process: slot.writer_process,
        started: slot.writer_started,
    }
}

fn align_up(value: usize, alignment: usize) -> Option<usize> {
    value
        .checked_add(alignment.checked_sub(1)?)
        .map(|value| value & !(alignment - 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;
    use std::sync::{Arc, Barrier};
    use std::thread;

    #[repr(C, align(64))]
    #[derive(Copy, Clone)]
    struct AlignedChunk([u8; 64]);

    struct Storage(Vec<AlignedChunk>);

    impl Storage {
        fn with_len(len: usize, fill: u8) -> Self {
            Self(vec![AlignedChunk([fill; 64]); len / size_of::<AlignedChunk>()])
        }

        fn new() -> Self {
            Self::with_len(SHARED_IMAGE_BYTES, 0)
        }

        fn dirty() -> Self {
            Self::with_len(SHARED_IMAGE_BYTES, u8::MAX)
        }

        fn bytes(&mut self) -> &mut [u8] {
            unsafe {
                slice::from_raw_parts_mut(
                    self.0.as_mut_ptr().cast::<u8>(),
                    self.0.len() * size_of::<AlignedChunk>(),
                )
            }
        }
    }

    fn image(storage: &mut Storage) -> SharedImage {
        SharedImage::initialize(
            storage.bytes(),
            Digest::hash(b"namespace"),
            Digest::hash(b"image"),
            Digest::hash(b"binding"),
            0,
        )
        .unwrap_or_else(|error| panic!("initialize shared image: {error:?}"))
    }

    #[test]
    fn initialization_does_not_touch_unpublished_payload_bytes() {
        let mut storage = Storage::dirty();
        let image = image(&mut storage);
        assert_eq!(storage.bytes()[SHARED_IMAGE_BYTES - 1], u8::MAX);

        let SharedLookup::Vacant(entry) = image.acquire(Digest::hash(b"dirty")).unwrap() else {
            panic!("entry was not vacant");
        };
        let entry = entry.publish(&[0xd65f_03c0], &[1], &[]).unwrap();
        assert_eq!(entry.code_words().unwrap(), &[0xd65f_03c0]);
    }

    #[test]
    fn opening_checks_the_generation() {
        let mut storage = Storage::new();
        let namespace = Digest::hash(b"namespace");
        let image = Digest::hash(b"image");
        let binding = Digest::hash(b"binding");
        SharedImage::initialize(storage.bytes(), namespace, image, binding, 7).unwrap();
        assert!(SharedImage::open(storage.bytes(), namespace, image, binding, 7).is_ok());
        assert!(matches!(
            SharedImage::open(storage.bytes(), namespace, image, binding, 8),
            Err(SharedImageError::InvalidHeader)
        ));
    }

    #[test]
    fn payload_exhaustion_keeps_hits_and_refuses_new_entries() {
        let mut storage = Storage::new();
        let image = image(&mut storage);
        let ready_key = Digest::hash(b"ready");
        let SharedLookup::Vacant(ready) = image.acquire(ready_key).unwrap() else {
            panic!("entry was not vacant");
        };
        ready.publish(&[0xd65f_03c0], &[1], &[]).unwrap();

        image
            .header()
            .data_cursor
            .store((image.data_limit() - 8) as u64, Ordering::Relaxed);
        let full_key = Digest::hash(b"full");
        let SharedLookup::Vacant(full) = image.acquire(full_key).unwrap() else {
            panic!("entry was not vacant");
        };
        assert!(matches!(
            full.publish(&[0xd65f_03c0], &[1], &[]),
            Err(SharedImageError::NoSpace)
        ));

        assert!(matches!(image.find(ready_key), Ok(SharedFind::Hit(_))));
        assert!(matches!(
            image.find(Digest::hash(b"new")),
            Ok(SharedFind::Full)
        ));
    }

    #[test]
    fn successful_validation_is_shared_for_one_service_session() {
        let mut storage = Storage::new();
        let image = image(&mut storage);
        let key = Digest::hash(b"entry");
        let SharedLookup::Vacant(entry) = image.acquire(key).unwrap() else {
            panic!("entry was not vacant");
        };
        let entry = entry.publish(&[0xd65f_03c0], b"metadata", &[]).unwrap();
        assert_eq!(
            image
                .slot(entry.slot_index)
                .validated_session
                .load(Ordering::Acquire),
            1
        );

        assert!(matches!(
            image.begin_validation_session(0),
            Err(SharedImageError::InvalidHeader)
        ));
        image.begin_validation_session(42).unwrap();
        assert!(matches!(image.find(key), Ok(SharedFind::Hit(_))));
        assert_eq!(
            image
                .slot(entry.slot_index)
                .validated_session
                .load(Ordering::Acquire),
            42
        );

        let Ok(code_range) = entry.code_range() else {
            panic!("missing code range");
        };
        unsafe { *image.base.add(code_range.start) ^= 0xff };
        assert!(matches!(
            entry.relocate_code_words(&RelocationBases::new(0, 0)),
            Err(SharedImageError::InvalidEntry)
        ));
    }

    #[test]
    fn publishes_and_reads_one_entry() {
        let mut storage = Storage::new();
        let image = image(&mut storage);
        let key = Digest::hash(b"entry");
        let SharedLookup::Vacant(reservation) = image
            .acquire(key)
            .unwrap_or_else(|error| panic!("acquire: {error:?}"))
        else {
            panic!("entry was not vacant");
        };
        let guest_code = [GuestCodeRange {
            rva: 4,
            bytes: b"source".to_vec(),
        }];
        let entry = reservation
            .publish(&[0xd503_201f, 0xd65f_03c0], b"metadata", &guest_code)
            .unwrap_or_else(|error| panic!("publish: {error:?}"));
        assert_ne!(entry.artifact_digest(), Digest::ZERO);
        assert_eq!(
            entry.code_words().unwrap_or_default(),
            [0xd503_201f, 0xd65f_03c0]
        );
        assert_eq!(entry.metadata().unwrap_or_default(), b"metadata");
        let mut visited = Vec::new();
        assert_eq!(
            entry.visit_guest_code(&mut |rva, bytes| {
                visited.push((rva, bytes.to_vec()));
                true
            }),
            Ok(true)
        );
        assert_eq!(visited, vec![(4, b"source".to_vec())]);
        assert!(matches!(image.acquire(key), Ok(SharedLookup::Hit(_))));
    }

    #[test]
    fn rejects_changed_shared_payload() {
        let mut storage = Storage::new();
        let image = image(&mut storage);
        let key = Digest::hash(b"entry");
        let SharedLookup::Vacant(reservation) = image
            .acquire(key)
            .unwrap_or_else(|error| panic!("acquire: {error:?}"))
        else {
            panic!("entry was not vacant");
        };
        let entry = reservation
            .publish(&[0xd65f_03c0], b"metadata", &[])
            .unwrap_or_else(|error| panic!("publish: {error:?}"));
        let payload_offset = image.slot(entry.slot_index).payload_offset as usize;
        storage.bytes()[payload_offset + size_of::<PayloadHeader>()] ^= 1;
        image.begin_validation_session(2).unwrap();

        assert!(matches!(
            image.acquire(key),
            Err(SharedImageError::InvalidEntry)
        ));
    }

    #[test]
    fn conditional_rejection_keeps_existing_handles_stable() {
        let mut storage = Storage::new();
        let image = image(&mut storage);
        let key = Digest::hash(b"entry");
        let SharedLookup::Vacant(reservation) = image
            .acquire(key)
            .unwrap_or_else(|error| panic!("acquire: {error:?}"))
        else {
            panic!("entry was not vacant");
        };
        let entry = reservation
            .publish(&[0xd65f_03c0], b"metadata", &[])
            .unwrap_or_else(|error| panic!("publish: {error:?}"));
        let digest = entry.artifact_digest();

        assert!(!image.reject(key, Digest::hash(b"older content")));
        assert!(matches!(image.find(key), Ok(SharedFind::Hit(_))));
        assert!(image.reject(key, digest));
        assert!(matches!(image.find(key), Ok(SharedFind::Missing)));
        let SharedLookup::Vacant(replacement) = image.acquire(key).unwrap() else {
            panic!("replacement was not vacant");
        };
        let replacement = replacement
            .publish(&[0xd503_201f, 0xd65f_03c0], b"replacement", &[])
            .unwrap();

        assert_ne!(entry.slot_index, replacement.slot_index);
        assert_eq!(entry.metadata().unwrap(), b"metadata");
        assert_eq!(replacement.metadata().unwrap(), b"replacement");
    }

    #[test]
    fn rejects_overlapping_guest_ranges_and_releases_slot() {
        let mut storage = Storage::new();
        let image = image(&mut storage);
        let key = Digest::hash(b"entry");
        let SharedLookup::Vacant(reservation) = image
            .acquire(key)
            .unwrap_or_else(|error| panic!("acquire: {error:?}"))
        else {
            panic!("entry was not vacant");
        };
        let guest_code = [
            GuestCodeRange {
                rva: 4,
                bytes: vec![1, 2],
            },
            GuestCodeRange {
                rva: 5,
                bytes: vec![3],
            },
        ];
        assert!(matches!(
            reservation.publish(&[0xd65f_03c0], b"metadata", &guest_code),
            Err(SharedImageError::InvalidEntry)
        ));
        assert!(matches!(image.acquire(key), Ok(SharedLookup::Vacant(_))));
    }

    #[test]
    fn unfinished_claim_blocks_later_slots() {
        let mut storage = Storage::new();
        let image = image(&mut storage);
        let key = Digest::hash(b"shared entry");
        let slot_count = image.slot_count();
        let first = slot_start(key, slot_count);
        image
            .slot(first)
            .state
            .store(SLOT_CLAIMED, Ordering::Release);

        assert!(matches!(image.acquire(key), Ok(SharedLookup::Busy)));
        assert!(matches!(
            image.find(key),
            Ok(SharedFind::Busy(SharedWriter {
                process: 0,
                started: 0
            }))
        ));
        assert_eq!(
            image
                .slot((first + 1) & (slot_count - 1))
                .state
                .load(Ordering::Acquire),
            SLOT_EMPTY
        );
    }

    #[test]
    fn one_writer_claims_a_shared_key() {
        let mut storage = Storage::new();
        let image = image(&mut storage);
        let key = Digest::hash(b"shared entry");
        let barrier = Arc::new(Barrier::new(8));
        let mut workers = Vec::new();
        for _ in 0..8 {
            let barrier = Arc::clone(&barrier);
            workers.push(thread::spawn(move || {
                barrier.wait();
                match image.acquire(key) {
                    Ok(SharedLookup::Vacant(reservation)) => {
                        reservation
                            .publish(&[0xd65f_03c0], b"metadata", &[])
                            .unwrap_or_else(|error| panic!("publish: {error:?}"));
                        1
                    }
                    Ok(SharedLookup::Busy) | Ok(SharedLookup::Hit(_)) => 0,
                    other => panic!("unexpected lookup: {other:?}"),
                }
            }));
        }
        let mut writers = 0;
        for worker in workers {
            writers += worker.join().unwrap_or_else(|_| panic!("worker panicked"));
        }
        assert_eq!(writers, 1);
        assert!(matches!(image.acquire(key), Ok(SharedLookup::Hit(_))));
    }

    #[test]
    fn abandoned_slot_can_be_reused() {
        let mut storage = Storage::new();
        let image = image(&mut storage);
        let key = Digest::hash(b"entry");
        let SharedLookup::Vacant(reservation) = image
            .acquire(key)
            .unwrap_or_else(|error| panic!("acquire: {error:?}"))
        else {
            panic!("entry was not vacant");
        };
        drop(reservation);
        assert!(matches!(image.acquire(key), Ok(SharedLookup::Vacant(_))));
    }

    #[test]
    fn read_only_find_does_not_claim_a_slot() {
        let mut storage = Storage::new();
        let image = image(&mut storage);
        let key = Digest::hash(b"entry");

        assert!(matches!(image.find(key), Ok(SharedFind::Missing)));
        assert!(matches!(image.find(key), Ok(SharedFind::Missing)));
        let SharedLookup::Vacant(reservation) = image
            .acquire(key)
            .unwrap_or_else(|error| panic!("acquire: {error:?}"))
        else {
            panic!("entry was not vacant");
        };
        assert!(matches!(image.find(key), Ok(SharedFind::Busy(_))));
        drop(reservation);
        assert!(matches!(image.find(key), Ok(SharedFind::Missing)));
    }

    #[test]
    fn confirmed_dead_writer_can_be_reclaimed() {
        let mut storage = Storage::new();
        let image = image(&mut storage);
        let key = Digest::hash(b"entry");
        let old_writer = SharedWriter {
            process: 17,
            started: 23,
        };
        let SharedLookup::Vacant(reservation) = image
            .acquire_as(key, old_writer)
            .unwrap_or_else(|error| panic!("acquire: {error:?}"))
        else {
            panic!("entry was not vacant");
        };
        core::mem::forget(reservation);
        assert!(matches!(
            image.find(key),
            Ok(SharedFind::Busy(writer)) if writer == old_writer
        ));

        assert!(!unsafe {
            image.reclaim_writer(
                key,
                SharedWriter {
                    process: old_writer.process,
                    started: old_writer.started + 1,
                },
            )
        });
        assert!(unsafe { image.reclaim_writer(key, old_writer) });
        assert!(matches!(
            image.acquire_as(
                key,
                SharedWriter {
                    process: 29,
                    started: 31,
                },
            ),
            Ok(SharedLookup::Vacant(_))
        ));
    }

    #[test]
    fn generation_sizes_and_zeroed_init_reserve_stub_pool() {
        assert_eq!(shared_image_bytes_for_generation(0), 4 * 1024 * 1024);
        assert_eq!(shared_image_bytes_for_generation(1), 16 * 1024 * 1024);
        assert_eq!(shared_image_bytes_for_generation(2), 64 * 1024 * 1024);
        assert_eq!(shared_image_bytes_for_generation(5), 64 * 1024 * 1024);

        let namespace = Digest::hash(b"namespace");
        let image_id = Digest::hash(b"image");
        let binding = Digest::hash(b"binding");
        for (generation, expected_stub_len) in [
            (0_u32, 128 * 1024),
            (1_u32, 512 * 1024),
            (2_u32, 2 * 1024 * 1024),
        ] {
            let len = shared_image_bytes_for_generation(generation);
            let mut raw = Storage::with_len(len, 0);
            let bytes = raw.bytes();
            let shared =
                SharedImage::initialize_zeroed(bytes, namespace, image_id, binding, generation)
                    .unwrap();
            let data = shared.data_range();
            let stubs = shared.stub_pool_range();
            assert_eq!(stubs.len(), expected_stub_len);
            assert_eq!(data.end, stubs.start);
            assert_eq!(stubs.end, len);
            assert_eq!(shared.data_cursor(), data.start);

            let key = Digest::hash(b"entry");
            let SharedLookup::Vacant(reservation) = shared.acquire(key).unwrap() else {
                panic!("entry was not vacant");
            };
            let entry = reservation.publish(&[0xd65f_03c0], &[1, 2], &[]).unwrap();
            let code = entry.code_range().unwrap();
            assert!(code.start >= data.start && code.end <= data.end);
            assert!(shared.data_cursor() >= code.end);

            let reopened = SharedImage::open(bytes, namespace, image_id, binding, generation).unwrap();
            assert!(matches!(reopened.find(key), Ok(SharedFind::Hit(_))));
        }
    }

    #[test]
    fn relocates_shared_entry_across_aslr_bases() {
        let len = shared_image_bytes_for_generation(0);
        let mut raw = Storage::with_len(len, 0);
        let bytes = raw.bytes();
        let shared = SharedImage::initialize_zeroed(
            bytes,
            Digest::hash(b"ns"),
            Digest::hash(b"img"),
            Digest::hash(b"bnd"),
            0,
        )
        .unwrap();
        let base_a = 0x6fff_1000_0000_u64;
        let base_b = 0x6fff_8000_0000_u64;
        assert_eq!(shared.claim_or_get_primary_image_base(base_a), base_a);
        assert_eq!(shared.claim_or_get_primary_image_base(base_b), base_a);

        let relocation = Relocation {
            word_offset: 0,
            register: 1,
            target: RelocationTarget::PrimaryImageOffset(0x1234),
        };
        let mut base_a_words = [0_u32; 5];
        base_a_words[4] = 0xd65f_03c0;
        relocation
            .apply(&mut base_a_words, base_a + 0x1234)
            .unwrap();
        let key = Digest::hash(b"reloc");
        let SharedLookup::Vacant(reservation) = shared.acquire(key).unwrap() else {
            panic!("entry was not vacant");
        };
        let entry = reservation
            .publish_with_relocations(&base_a_words, &[1, 2, 3], &[relocation], &[])
            .unwrap();

        let relocated = entry
            .relocate_code_words(&RelocationBases::new(base_b, 0))
            .unwrap();
        let mut expected = [0_u32; 5];
        expected[4] = 0xd65f_03c0;
        relocation.apply(&mut expected, base_b + 0x1234).unwrap();
        assert_eq!(relocated, expected);
    }
}
