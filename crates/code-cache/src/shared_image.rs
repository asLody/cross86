use core::fmt;
use core::mem::{align_of, size_of};
use core::ops::Range;
use core::ptr;
use core::slice;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};

use zerocopy::byteorder::little_endian::{U16, U32};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::Digest;

const MAGIC: [u8; 4] = *b"C86S";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 4096;
const SLOT_COUNT: usize = 32_768;
const MAX_SLOT_SEARCH: usize = 32;
const SLOT_EMPTY: u32 = 0;
const SLOT_CLAIMED: u32 = 1;
const SLOT_WRITING: u32 = 2;
const SLOT_READY: u32 = 3;
const SLOT_UNUSED: u32 = 4;
const PAYLOAD_MAGIC: [u8; 4] = *b"C86E";
const PAYLOAD_VERSION: u16 = 1;

pub const SHARED_IMAGE_BYTES: usize = 64 * 1024 * 1024;

#[repr(C, align(64))]
struct SharedHeader {
    magic: [u8; 4],
    version: u32,
    total_len: u64,
    data_offset: u64,
    slot_count: u32,
    reserved: u32,
    namespace: [u8; Digest::LEN],
    image: [u8; Digest::LEN],
    binding: [u8; Digest::LEN],
    data_cursor: AtomicU64,
}

#[repr(C, align(64))]
struct SharedSlot {
    state: AtomicU32,
    payload_len: u32,
    payload_offset: u64,
    key: [u8; Digest::LEN],
    artifact_digest: [u8; Digest::LEN],
    reserved: [u8; 48],
}

const _: () = assert!(size_of::<SharedSlot>() == 128);

#[repr(C)]
#[derive(Copy, Clone, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned)]
struct PayloadHeader {
    magic: [u8; 4],
    version: U16,
    reserved: U16,
    code_words: U32,
    artifact_len: U32,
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
    ) -> Result<Self, SharedImageError> {
        let shared = unsafe { Self::from_raw(bytes.as_mut_ptr(), bytes.len())? };
        if bytes.len() < minimum_len() {
            return Err(SharedImageError::TooSmall);
        }
        bytes.fill(0);
        let data_offset = data_offset();
        unsafe {
            ptr::write(
                shared.base.cast::<SharedHeader>(),
                SharedHeader {
                    magic: MAGIC,
                    version: VERSION,
                    total_len: bytes.len() as u64,
                    data_offset: data_offset as u64,
                    slot_count: SLOT_COUNT as u32,
                    reserved: 0,
                    namespace: *namespace.as_bytes(),
                    image: *image.as_bytes(),
                    binding: *binding.as_bytes(),
                    data_cursor: AtomicU64::new(data_offset as u64),
                },
            );
        }
        fence(Ordering::Release);
        Ok(shared)
    }

    /// The caller must keep the mapped storage alive and writable for this value's lifetime.
    pub unsafe fn from_raw(base: *mut u8, len: usize) -> Result<Self, SharedImageError> {
        if base.is_null() || (base as usize) % align_of::<SharedHeader>() != 0 {
            return Err(SharedImageError::Misaligned);
        }
        if len < minimum_len() {
            return Err(SharedImageError::TooSmall);
        }
        Ok(Self { base, len })
    }

    pub fn open(
        bytes: &mut [u8],
        namespace: Digest,
        image: Digest,
        binding: Digest,
    ) -> Result<Self, SharedImageError> {
        let shared = unsafe { Self::from_raw(bytes.as_mut_ptr(), bytes.len())? };
        let header = shared.header();
        if header.magic != MAGIC
            || header.version != VERSION
            || header.total_len != bytes.len() as u64
            || header.data_offset != data_offset() as u64
            || header.slot_count != SLOT_COUNT as u32
            || header.reserved != 0
            || header.namespace != *namespace.as_bytes()
            || header.image != *image.as_bytes()
            || header.binding != *binding.as_bytes()
        {
            return Err(SharedImageError::InvalidHeader);
        }
        Ok(shared)
    }

    pub fn acquire(&self, key: Digest) -> Result<SharedLookup, SharedImageError> {
        let start = slot_start(key);
        let mut reusable = None;
        for distance in 0..MAX_SLOT_SEARCH {
            let index = (start + distance) & (SLOT_COUNT - 1);
            let slot = self.slot(index);
            match slot.state.load(Ordering::Acquire) {
                SLOT_READY => {
                    if slot.key == *key.as_bytes() {
                        let entry = SharedEntry {
                            image: *self,
                            slot_index: index,
                        };
                        entry.validate()?;
                        return Ok(SharedLookup::Hit(entry));
                    }
                }
                SLOT_WRITING => {
                    if slot.key == *key.as_bytes() {
                        return Ok(SharedLookup::Busy);
                    }
                }
                SLOT_CLAIMED => return Ok(SharedLookup::Busy),
                SLOT_UNUSED => {
                    reusable.get_or_insert(index);
                }
                SLOT_EMPTY => {
                    let index = reusable.unwrap_or(index);
                    if let Some(reservation) = self.claim(index, key) {
                        return Ok(SharedLookup::Vacant(reservation));
                    }
                    return Ok(SharedLookup::Busy);
                }
                _ => return Err(SharedImageError::InvalidEntry),
            }
        }
        if let Some(index) = reusable
            && let Some(reservation) = self.claim(index, key)
        {
            return Ok(SharedLookup::Vacant(reservation));
        }
        Ok(SharedLookup::Full)
    }

    #[must_use]
    pub fn data_range(&self) -> Range<usize> {
        data_offset()..self.len
    }

    fn claim(&self, index: usize, key: Digest) -> Option<SharedReservation> {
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
        }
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
        mut self,
        artifact_digest: Digest,
        code_words: &[u32],
        artifact: &[u8],
    ) -> Result<SharedEntry, SharedImageError> {
        if code_words.is_empty() || artifact.is_empty() {
            return Err(SharedImageError::InvalidEntry);
        }
        let code_bytes = code_words
            .len()
            .checked_mul(size_of::<u32>())
            .ok_or(SharedImageError::NoSpace)?;
        let payload_len = size_of::<PayloadHeader>()
            .checked_add(code_bytes)
            .and_then(|len| len.checked_add(artifact.len()))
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
            artifact_len: U32::new(
                u32::try_from(artifact.len()).map_err(|_| SharedImageError::NoSpace)?,
            ),
        };
        payload[..size_of::<PayloadHeader>()].copy_from_slice(header.as_bytes());
        let code_start = size_of::<PayloadHeader>();
        let code = unsafe { slice::from_raw_parts(code_words.as_ptr().cast::<u8>(), code_bytes) };
        payload[code_start..code_start + code_bytes].copy_from_slice(code);
        payload[code_start + code_bytes..].copy_from_slice(artifact);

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
            if end > self.image.len {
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
        let (header, payload) = self.payload()?;
        let words = header.code_words.get() as usize;
        let code_len = words
            .checked_mul(size_of::<u32>())
            .ok_or(SharedImageError::InvalidEntry)?;
        let code = payload
            .get(size_of::<PayloadHeader>()..size_of::<PayloadHeader>() + code_len)
            .ok_or(SharedImageError::InvalidEntry)?;
        if (code.as_ptr() as usize) % align_of::<u32>() != 0 {
            return Err(SharedImageError::InvalidEntry);
        }
        Ok(unsafe { slice::from_raw_parts(code.as_ptr().cast::<u32>(), words) })
    }

    pub fn code_range(&self) -> Result<Range<usize>, SharedImageError> {
        let (header, _) = self.payload()?;
        let slot = self.image.slot(self.slot_index);
        let start = usize::try_from(slot.payload_offset)
            .map_err(|_| SharedImageError::InvalidEntry)?
            .checked_add(size_of::<PayloadHeader>())
            .ok_or(SharedImageError::InvalidEntry)?;
        let len = (header.code_words.get() as usize)
            .checked_mul(size_of::<u32>())
            .ok_or(SharedImageError::InvalidEntry)?;
        let end = start
            .checked_add(len)
            .ok_or(SharedImageError::InvalidEntry)?;
        (end <= self.image.len)
            .then_some(start..end)
            .ok_or(SharedImageError::InvalidEntry)
    }

    pub fn artifact(&self) -> Result<&[u8], SharedImageError> {
        let (header, payload) = self.payload()?;
        let code_len = (header.code_words.get() as usize)
            .checked_mul(size_of::<u32>())
            .ok_or(SharedImageError::InvalidEntry)?;
        let start = size_of::<PayloadHeader>()
            .checked_add(code_len)
            .ok_or(SharedImageError::InvalidEntry)?;
        let end = start
            .checked_add(header.artifact_len.get() as usize)
            .ok_or(SharedImageError::InvalidEntry)?;
        payload
            .get(start..end)
            .ok_or(SharedImageError::InvalidEntry)
    }

    fn validate(&self) -> Result<(), SharedImageError> {
        self.code_words()?;
        self.artifact()?;
        Ok(())
    }

    fn payload(&self) -> Result<(&PayloadHeader, &[u8]), SharedImageError> {
        let slot = self.image.slot(self.slot_index);
        if slot.state.load(Ordering::Acquire) != SLOT_READY {
            return Err(SharedImageError::InvalidEntry);
        }
        let offset =
            usize::try_from(slot.payload_offset).map_err(|_| SharedImageError::InvalidEntry)?;
        let len = slot.payload_len as usize;
        let end = offset
            .checked_add(len)
            .ok_or(SharedImageError::InvalidEntry)?;
        if offset < data_offset() || end > self.image.len || len < size_of::<PayloadHeader>() {
            return Err(SharedImageError::InvalidEntry);
        }
        let payload = unsafe { slice::from_raw_parts(self.image.base.add(offset), len) };
        let header = PayloadHeader::ref_from_bytes(&payload[..size_of::<PayloadHeader>()])
            .map_err(|_| SharedImageError::InvalidEntry)?;
        if header.magic != PAYLOAD_MAGIC
            || header.version.get() != PAYLOAD_VERSION
            || header.reserved.get() != 0
            || header.code_words.get() == 0
            || header.artifact_len.get() == 0
        {
            return Err(SharedImageError::InvalidEntry);
        }
        Ok((header, payload))
    }
}

fn minimum_len() -> usize {
    data_offset() + size_of::<PayloadHeader>() + size_of::<u32>() + 1
}

fn data_offset() -> usize {
    align_up(
        HEADER_BYTES + SLOT_COUNT * size_of::<SharedSlot>(),
        HEADER_BYTES,
    )
    .unwrap_or(usize::MAX)
}

fn slot_start(key: Digest) -> usize {
    let mut bytes = [0; size_of::<u64>()];
    bytes.copy_from_slice(&key.as_bytes()[..size_of::<u64>()]);
    u64::from_le_bytes(bytes) as usize & (SLOT_COUNT - 1)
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

    struct Storage(Vec<u128>);

    impl Storage {
        fn new() -> Self {
            Self(vec![0; SHARED_IMAGE_BYTES / size_of::<u128>()])
        }

        fn bytes(&mut self) -> &mut [u8] {
            unsafe {
                slice::from_raw_parts_mut(
                    self.0.as_mut_ptr().cast::<u8>(),
                    self.0.len() * size_of::<u128>(),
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
        )
        .unwrap_or_else(|error| panic!("initialize shared image: {error:?}"))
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
        let digest = Digest::hash(b"artifact");
        let entry = reservation
            .publish(digest, &[0xd503_201f, 0xd65f_03c0], b"artifact")
            .unwrap_or_else(|error| panic!("publish: {error:?}"));
        assert_eq!(entry.artifact_digest(), digest);
        assert_eq!(
            entry.code_words().unwrap_or_default(),
            [0xd503_201f, 0xd65f_03c0]
        );
        assert_eq!(entry.artifact().unwrap_or_default(), b"artifact");
        assert!(matches!(image.acquire(key), Ok(SharedLookup::Hit(_))));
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
                            .publish(Digest::hash(b"artifact"), &[0xd65f_03c0], b"artifact")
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
}
