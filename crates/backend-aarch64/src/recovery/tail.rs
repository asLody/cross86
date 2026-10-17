//! A published unit's recovery metadata in one contiguous allocation of an
//! append-only arena (doc/recovery-metadata-tail.md).
//!
//! Each section keeps the element layout `RecoveryMetadata` builds, so the
//! readers keep their searches; the tail only replaces the `Arc`, the boxed
//! sections and their process-heap allocations.

use alloc::{boxed::Box, vec, vec::Vec};
use core::mem::{align_of, size_of};
use core::ptr::{self, NonNull};

use aarch64_codegen::{
    CompiledFlags, CompiledRecoveryValue, RecoveryImmediate, SourceMapHeader, SourceMapView,
};

use super::{CallReturnSite, RecoveryFault, RecoveryMetadata};

const FAULTS: usize = 0;
const STATEPOINTS: usize = 1;
const VALUES: usize = 2;
const FLAGS: usize = 3;
const IMMEDIATES: usize = 4;
const CALL_RETURNS: usize = 5;
const SOURCE_MAP: usize = 6;
const SECTION_COUNT: usize = 7;

// Sections start 8-byte aligned, which every element type accepts.
const SECTION_ALIGN: usize = 8;
const _: () = {
    assert!(align_of::<RecoveryFault>() <= SECTION_ALIGN);
    assert!(align_of::<CompiledRecoveryValue>() <= SECTION_ALIGN);
    assert!(align_of::<CompiledFlags>() <= SECTION_ALIGN);
    assert!(align_of::<RecoveryImmediate>() <= SECTION_ALIGN);
    assert!(align_of::<CallReturnSite>() <= SECTION_ALIGN);
    assert!(align_of::<TailHeader>() <= SECTION_ALIGN);
};

#[derive(Copy, Clone, Default)]
#[repr(C)]
struct Section {
    offset: u32,
    len: u32,
}

#[repr(C)]
struct TailHeader {
    guest_start: u64,
    guest_end: u64,
    code_len_bytes: u32,
    body_word_offset: u32,
    frame_bytes: u32,
    return_byte_offset: u32,
    instruction_count: u16,
    source_map: SourceMapHeader,
    sections: [Section; SECTION_COUNT],
}

/// A published tail. It stays valid while the arena that holds it lives:
/// the exception table's, which only grows.
#[derive(Copy, Clone, Eq, PartialEq)]
pub(crate) struct RecoveryTail(NonNull<TailHeader>);

// SAFETY: a tail is written once before it is published and only read after.
unsafe impl Send for RecoveryTail {}
unsafe impl Sync for RecoveryTail {}

impl core::fmt::Debug for RecoveryTail {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("RecoveryTail").field(&self.0).finish()
    }
}

impl RecoveryTail {
    fn header(&self) -> &TailHeader {
        // SAFETY: the arena keeps every published tail allocated and unchanged.
        unsafe { self.0.as_ref() }
    }

    fn section<T>(&self, index: usize) -> &[T] {
        let section = self.header().sections[index];
        if section.len == 0 {
            return &[];
        }
        // SAFETY: `write` copied `len` elements of `T` at this aligned offset.
        unsafe {
            core::slice::from_raw_parts(
                self.0
                    .as_ptr()
                    .cast::<u8>()
                    .add(section.offset as usize)
                    .cast::<T>(),
                section.len as usize,
            )
        }
    }

    pub(crate) fn guest_start(&self) -> u64 {
        self.header().guest_start
    }

    pub(crate) fn guest_end(&self) -> u64 {
        self.header().guest_end
    }

    pub(crate) fn code_len_bytes(&self) -> u32 {
        self.header().code_len_bytes
    }

    pub(crate) fn body_word_offset(&self) -> u32 {
        self.header().body_word_offset
    }

    pub(crate) fn frame_bytes(&self) -> u32 {
        self.header().frame_bytes
    }

    pub(crate) fn return_byte_offset(&self) -> u32 {
        self.header().return_byte_offset
    }

    pub(crate) fn instruction_count(&self) -> u16 {
        self.header().instruction_count
    }

    pub(crate) fn faults(&self) -> &[RecoveryFault] {
        self.section(FAULTS)
    }

    pub(crate) fn statepoints(&self) -> &[u64] {
        self.section(STATEPOINTS)
    }

    pub(crate) fn recovery_values(&self) -> &[CompiledRecoveryValue] {
        self.section(VALUES)
    }

    pub(crate) fn flag_recipes(&self) -> &[CompiledFlags] {
        self.section(FLAGS)
    }

    pub(crate) fn recovery_immediates(&self) -> &[RecoveryImmediate] {
        self.section(IMMEDIATES)
    }

    pub(crate) fn call_returns(&self) -> &[CallReturnSite] {
        self.section(CALL_RETURNS)
    }

    pub(crate) fn source_map(&self) -> SourceMapView<'_> {
        SourceMapView::new(self.header().source_map, self.section(SOURCE_MAP))
    }

    /// Copies `metadata` into `arena`.
    pub(crate) fn write(metadata: &RecoveryMetadata, arena: &mut TailArena) -> Option<Self> {
        let mut sections = [Section::default(); SECTION_COUNT];
        let mut end = size_of::<TailHeader>();
        let mut place = |index: usize, bytes: usize, len: usize| -> Option<()> {
            end = end.checked_next_multiple_of(SECTION_ALIGN)?;
            sections[index] = Section {
                offset: u32::try_from(end).ok()?,
                len: u32::try_from(len).ok()?,
            };
            end = end.checked_add(bytes)?;
            Some(())
        };
        place(
            FAULTS,
            size_of_val(&*metadata.faults),
            metadata.faults.len(),
        )?;
        place(
            STATEPOINTS,
            size_of_val(&*metadata.statepoints.0),
            metadata.statepoints.0.len(),
        )?;
        place(
            VALUES,
            size_of_val(&*metadata.recovery_values),
            metadata.recovery_values.len(),
        )?;
        place(
            FLAGS,
            size_of_val(&*metadata.flag_recipes),
            metadata.flag_recipes.len(),
        )?;
        place(
            IMMEDIATES,
            size_of_val(&*metadata.recovery_immediates),
            metadata.recovery_immediates.len(),
        )?;
        place(
            CALL_RETURNS,
            size_of_val(&*metadata.call_returns),
            metadata.call_returns.len(),
        )?;
        let entries = metadata.source_map.entries();
        place(SOURCE_MAP, size_of_val(entries), entries.len())?;

        let base = arena.allocate(end)?;
        // SAFETY: `base` is 8-byte aligned and `end` bytes long; every write
        // stays inside the offsets computed above.
        unsafe {
            base.cast::<TailHeader>().as_ptr().write(TailHeader {
                guest_start: metadata.guest_start,
                guest_end: metadata.guest_end,
                code_len_bytes: metadata.code_len_bytes,
                body_word_offset: metadata.body_word_offset,
                frame_bytes: metadata.frame_bytes,
                return_byte_offset: metadata.return_byte_offset,
                instruction_count: metadata.instruction_count,
                source_map: metadata.source_map.header(),
                sections,
            });
            copy(base, sections[FAULTS], &metadata.faults);
            copy(base, sections[STATEPOINTS], &metadata.statepoints.0);
            copy(base, sections[VALUES], &metadata.recovery_values);
            copy(base, sections[FLAGS], &metadata.flag_recipes);
            copy(base, sections[IMMEDIATES], &metadata.recovery_immediates);
            copy(base, sections[CALL_RETURNS], &metadata.call_returns);
            copy(base, sections[SOURCE_MAP], entries);
        }
        Some(Self(base.cast()))
    }
}

/// # Safety
/// `base + section.offset` must have room for `values` and suit `T`'s
/// alignment.
unsafe fn copy<T: Copy>(base: NonNull<u8>, section: Section, values: &[T]) {
    if values.is_empty() {
        return;
    }
    unsafe {
        ptr::copy_nonoverlapping(
            values.as_ptr(),
            base.as_ptr().add(section.offset as usize).cast::<T>(),
            values.len(),
        );
    }
}

const CHUNK_WORDS: usize = 128 * 1024;

/// Bump allocation in 1 MiB chunks that live as long as the arena. Larger
/// requests get a chunk of their own.
#[derive(Debug, Default)]
pub(crate) struct TailArena {
    chunks: Vec<Box<[u64]>>,
    used_words: usize,
    large: Vec<Box<[u64]>>,
}

impl TailArena {
    fn allocate(&mut self, bytes: usize) -> Option<NonNull<u8>> {
        let words = bytes.div_ceil(size_of::<u64>()).max(1);
        if words > CHUNK_WORDS {
            self.large.push(vec![0; words].into_boxed_slice());
            return NonNull::new(self.large.last_mut()?.as_mut_ptr().cast());
        }
        if self.chunks.is_empty() || self.used_words + words > CHUNK_WORDS {
            self.chunks.push(vec![0; CHUNK_WORDS].into_boxed_slice());
            self.used_words = 0;
        }
        let chunk = self.chunks.last_mut()?;
        let start = self.used_words;
        self.used_words += words;
        NonNull::new(chunk[start..].as_mut_ptr().cast())
    }
}
