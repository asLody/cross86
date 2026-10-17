//! A published unit's recovery metadata in one contiguous allocation of an
//! append-only arena (doc/recovery-metadata-tail.md).
//!
//! Most sections keep the element layout `RecoveryMetadata` builds, so the
//! readers keep their searches. Faults take 8 instead of 12 bytes when the
//! unit's offsets fit 16 bits, and flag recipes, which mostly recur across
//! units, are stored once in a process-wide pool that tails index.

use alloc::{boxed::Box, vec, vec::Vec};
use core::mem::{align_of, size_of};
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicPtr, Ordering};

use aarch64_codegen::{
    CompiledFlags, CompiledRecoveryValue, RecoveryImmediate, SourceMapHeader, SourceMapView,
};
use hashbrown::HashMap;
use runtime::sync::SpinMutex;

use super::{CallReturnSite, GuestOffset, RecoveryFault, RecoveryFaultKind, RecoveryMetadata};

const FAULTS: usize = 0;
const STATEPOINTS: usize = 1;
const VALUES: usize = 2;
const FLAGS: usize = 3;
const IMMEDIATES: usize = 4;
const CALL_RETURNS: usize = 5;
const SOURCE_MAP: usize = 6;
const SECTION_COUNT: usize = 7;

const NARROW_FAULTS: u8 = 1;

// Sections start 8-byte aligned, which every element type accepts.
const SECTION_ALIGN: usize = 8;
const _: () = {
    assert!(align_of::<RecoveryFault>() <= SECTION_ALIGN);
    assert!(align_of::<NarrowFault>() <= SECTION_ALIGN);
    assert!(align_of::<CompiledRecoveryValue>() <= SECTION_ALIGN);
    assert!(align_of::<RecoveryImmediate>() <= SECTION_ALIGN);
    assert!(align_of::<CallReturnSite>() <= SECTION_ALIGN);
    assert!(align_of::<TailHeader>() <= SECTION_ALIGN);
    assert!(size_of::<NarrowFault>() == 8);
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
    flags: u8,
    source_map: SourceMapHeader,
    sections: [Section; SECTION_COUNT],
}

/// A fault whose word and guest offsets fit 16 bits.
#[derive(Copy, Clone)]
#[repr(C)]
struct NarrowFault {
    word_offset: u16,
    guest: u16,
    kind: u32,
}

impl NarrowFault {
    fn new(fault: RecoveryFault) -> Option<Self> {
        Some(Self {
            word_offset: u16::try_from(fault.word_offset).ok()?,
            guest: u16::try_from(fault.guest.0).ok()?,
            kind: fault.kind.0,
        })
    }

    fn widen(self) -> RecoveryFault {
        RecoveryFault {
            word_offset: u32::from(self.word_offset),
            guest: GuestOffset(u32::from(self.guest)),
            kind: RecoveryFaultKind(self.kind),
        }
    }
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

    #[cfg(test)]
    pub(crate) fn fault_count(&self) -> usize {
        self.header().sections[FAULTS].len as usize
    }

    /// The fault recorded at exactly `word_offset`.
    pub(crate) fn find_fault(&self, word_offset: u32) -> Option<RecoveryFault> {
        let fault = if self.header().flags & NARROW_FAULTS != 0 {
            let faults = self.section::<NarrowFault>(FAULTS);
            let index = faults.partition_point(|fault| u32::from(fault.word_offset) < word_offset);
            faults.get(index)?.widen()
        } else {
            let faults = self.section::<RecoveryFault>(FAULTS);
            let index = faults.partition_point(|fault| fault.word_offset() < word_offset);
            *faults.get(index)?
        };
        (fault.word_offset() == word_offset).then_some(fault)
    }

    pub(crate) fn statepoints(&self) -> &[u64] {
        self.section(STATEPOINTS)
    }

    pub(crate) fn recovery_values(&self) -> &[CompiledRecoveryValue] {
        self.section(VALUES)
    }

    pub(crate) fn flag_recipe_count(&self) -> usize {
        self.header().sections[FLAGS].len as usize
    }

    /// The unit's flag recipe at `index`.
    pub(crate) fn flag_recipe(&self, index: usize) -> Option<CompiledFlags> {
        FLAG_RECIPES.get(*self.section::<u32>(FLAGS).get(index)?)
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
        let narrow_faults = metadata
            .faults
            .iter()
            .map(|fault| NarrowFault::new(*fault))
            .collect::<Option<Vec<_>>>();
        let flag_ids = FLAG_RECIPES.intern(&metadata.flag_recipes)?;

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
        match &narrow_faults {
            Some(faults) => place(FAULTS, size_of_val(faults.as_slice()), faults.len())?,
            None => place(
                FAULTS,
                size_of_val(&*metadata.faults),
                metadata.faults.len(),
            )?,
        }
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
        place(FLAGS, size_of_val(flag_ids.as_slice()), flag_ids.len())?;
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
                flags: if narrow_faults.is_some() {
                    NARROW_FAULTS
                } else {
                    0
                },
                source_map: metadata.source_map.header(),
                sections,
            });
            match &narrow_faults {
                Some(faults) => copy(base, sections[FAULTS], faults),
                None => copy(base, sections[FAULTS], &metadata.faults),
            }
            copy(base, sections[STATEPOINTS], &metadata.statepoints.0);
            copy(base, sections[VALUES], &metadata.recovery_values);
            copy(base, sections[FLAGS], &flag_ids);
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

const POOL_CHUNK_LEN: usize = 4096;
const POOL_CHUNKS: usize = 4096;

/// Distinct flag recipes of every published unit in the process. Readers
/// index fixed chunks without locking; a recipe is written before any tail
/// that names it is published, and never changes or goes away.
struct FlagRecipePool {
    chunks: [AtomicPtr<CompiledFlags>; POOL_CHUNKS],
    writer: SpinMutex<PoolWriter>,
}

struct PoolWriter {
    ids: Option<HashMap<CompiledFlags, u32>>,
    len: u32,
}

static FLAG_RECIPES: FlagRecipePool = FlagRecipePool {
    chunks: [const { AtomicPtr::new(ptr::null_mut()) }; POOL_CHUNKS],
    writer: SpinMutex::new(PoolWriter { ids: None, len: 0 }),
};

impl FlagRecipePool {
    fn get(&self, id: u32) -> Option<CompiledFlags> {
        let id = id as usize;
        let chunk = self
            .chunks
            .get(id / POOL_CHUNK_LEN)?
            .load(Ordering::Acquire);
        if chunk.is_null() {
            return None;
        }
        // SAFETY: `intern` wrote this slot before publishing `id`, and the
        // chunk lives for the process.
        Some(unsafe { chunk.add(id % POOL_CHUNK_LEN).read() })
    }

    /// The pool ids of `recipes`, adding the ones not stored yet.
    fn intern(&self, recipes: &[CompiledFlags]) -> Option<Vec<u32>> {
        let mut writer = self.writer.lock();
        let writer = &mut *writer;
        let ids = writer.ids.get_or_insert_with(HashMap::new);
        let mut result = Vec::with_capacity(recipes.len());
        for recipe in recipes {
            if let Some(&id) = ids.get(recipe) {
                result.push(id);
                continue;
            }
            let id = writer.len;
            let index = id as usize;
            let slot = self.chunks.get(index / POOL_CHUNK_LEN)?;
            let mut chunk = slot.load(Ordering::Relaxed);
            if chunk.is_null() {
                let storage: Box<[CompiledFlags]> =
                    vec![*recipe; POOL_CHUNK_LEN].into_boxed_slice();
                chunk = Box::into_raw(storage).cast::<CompiledFlags>();
                slot.store(chunk, Ordering::Release);
            }
            // SAFETY: the writer lock serializes slot writes; no reader knows
            // `id` before this returns.
            unsafe { chunk.add(index % POOL_CHUNK_LEN).write(*recipe) };
            writer.len = id.checked_add(1)?;
            ids.insert(*recipe, id);
            result.push(id);
        }
        Some(result)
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
