//! A published unit's recovery metadata in one contiguous allocation of an
//! append-only arena (doc/recovery-metadata-tail.md).
//!
//! Most sections keep the element layout `RecoveryMetadata` builds, so the
//! readers keep their searches. Faults take 8 instead of 12 bytes when the
//! unit's offsets fit 16 bits, and flag recipes, which mostly recur across
//! units, are stored once in a process-wide pool that tails index.

use alloc::{boxed::Box, vec::Vec};
use core::mem::{MaybeUninit, align_of, size_of};
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicPtr, Ordering};

use aarch64_codegen::{
    CompiledFault, CompiledFlags, CompiledRecoveryValue, CompiledSourceMap, CompiledStatepoint,
    RecoveryImmediate, SourceMapHeader, SourceMapView,
};
use hashbrown::HashMap;
use runtime::sync::{SpinRwLock, SpinRwLockWriteGuard};

use super::{
    CallReturnSite, GuestOffset, RecoveryFault, RecoveryFaultKind, RecoveryHeader,
    RecoveryStatepoints,
};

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
#[derive(Copy, Clone, Debug)]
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

    #[cold]
    #[inline(never)]
    fn finish_wide_faults(
        guest_start: u64,
        faults: &[CompiledFault],
        index: usize,
        first_wide: RecoveryFault,
        narrow_faults: &[NarrowFault],
        wide_faults: &mut Vec<RecoveryFault>,
    ) -> bool {
        wide_faults.reserve(faults.len());
        for prev in &narrow_faults[..index] {
            wide_faults.push(prev.widen());
        }
        wide_faults.push(first_wide);
        for &fault in &faults[index + 1..] {
            let Some(converted) = RecoveryFault::new(guest_start, fault) else {
                return false;
            };
            wide_faults.push(converted);
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn write_precomputed(
        header: RecoveryHeader,
        all_narrow: bool,
        sections: [Section; SECTION_COUNT],
        total_bytes: usize,
        scratch: &TailScratch,
        recovery_values: &[CompiledRecoveryValue],
        recovery_immediates: &[RecoveryImmediate],
        call_returns: &[CallReturnSite],
        source_map_header: SourceMapHeader,
        source_map_entries: &[u32],
        arena: &mut TailArena,
    ) -> Option<Self> {
        let base = arena.allocate(total_bytes)?;
        unsafe {
            base.cast::<TailHeader>().as_ptr().write(TailHeader {
                guest_start: header.guest_start,
                guest_end: header.guest_end,
                code_len_bytes: header.code_len_bytes,
                body_word_offset: header.body_word_offset,
                frame_bytes: header.frame_bytes,
                return_byte_offset: header.return_byte_offset,
                instruction_count: header.instruction_count,
                flags: if all_narrow { NARROW_FAULTS } else { 0 },
                source_map: source_map_header,
                sections,
            });
            if all_narrow {
                copy(base, sections[FAULTS], scratch.narrow_faults.as_slice());
            } else {
                copy(base, sections[FAULTS], scratch.wide_faults.as_slice());
            }
            copy(base, sections[STATEPOINTS], scratch.statepoints.as_slice());
            copy(base, sections[VALUES], recovery_values);
            copy(base, sections[FLAGS], scratch.flag_ids.as_slice());
            copy(base, sections[IMMEDIATES], recovery_immediates);
            copy(base, sections[CALL_RETURNS], call_returns);
            copy(base, sections[SOURCE_MAP], source_map_entries);
        }
        Some(Self(base.cast()))
    }

    pub(crate) fn record_telemetry(&self, sites: usize, flag_recipes: &[CompiledFlags]) {
        use core::mem::size_of_val;
        use runtime::telemetry::Cross86Telemetry as T;
        if !T.is_enabled() {
            return;
        }
        let header = self.header();
        let fault_count = header.sections[FAULTS].len as usize;
        T.increment(&T.recovery_units);
        T.add(&T.recovery_faults, fault_count);
        T.add(
            &T.recovery_fault_bytes,
            fault_count * size_of::<RecoveryFault>(),
        );
        T.add(
            &T.recovery_statepoint_bytes,
            size_of_val(self.statepoints()),
        );
        T.add(&T.recovery_values, self.recovery_values().len());
        T.add(&T.recovery_value_bytes, size_of_val(self.recovery_values()));
        T.add(&T.recovery_flag_recipes, flag_recipes.len());
        T.add(&T.recovery_flag_bytes, size_of_val(flag_recipes));
        T.add(&T.recovery_immediates, self.recovery_immediates().len());
        T.add(
            &T.recovery_immediate_bytes,
            size_of_val(self.recovery_immediates()),
        );
        T.add(&T.recovery_call_returns, self.call_returns().len());
        T.add(
            &T.recovery_call_return_bytes,
            size_of_val(self.call_returns()),
        );
        T.add(
            &T.recovery_source_map_bytes,
            self.section::<u32>(SOURCE_MAP).len() * size_of::<u32>(),
        );
        T.add(&T.recovery_sites, sites);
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
    writer: SpinRwLock<PoolWriter>,
}

struct PoolWriter {
    ids: Option<HashMap<CompiledFlags, u32>>,
    len: u32,
}

static FLAG_RECIPES: FlagRecipePool = FlagRecipePool {
    chunks: [const { AtomicPtr::new(ptr::null_mut()) }; POOL_CHUNKS],
    writer: SpinRwLock::new(PoolWriter { ids: None, len: 0 }),
};

pub struct FlagRecipeForkGuard {
    guard: SpinRwLockWriteGuard<'static, PoolWriter>,
}

impl FlagRecipeForkGuard {
    #[inline]
    pub unsafe fn unlock_after_fork_child(self) {
        unsafe { self.guard.unlock_after_fork_child() };
    }
}

#[must_use]
#[inline]
pub fn lock_flag_recipe_pool_for_fork() -> FlagRecipeForkGuard {
    FlagRecipeForkGuard {
        guard: FLAG_RECIPES.writer.write(),
    }
}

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

    fn intern_into(&self, recipes: &[CompiledFlags], result: &mut Vec<u32>) -> Option<()> {
        result.clear();
        if recipes.is_empty() {
            return Some(());
        }
        result.reserve(recipes.len());
        let mut last: Option<(CompiledFlags, u32)> = None;
        let mut miss_index = None;
        {
            let reader = self.writer.read();
            if let Some(ids) = reader.ids.as_ref() {
                for (index, recipe) in recipes.iter().enumerate() {
                    if let Some((prev, id)) = last
                        && prev == *recipe
                    {
                        result.push(id);
                        continue;
                    }
                    if let Some(&id) = ids.get(recipe) {
                        last = Some((*recipe, id));
                        result.push(id);
                        continue;
                    }
                    miss_index = Some(index);
                    break;
                }
            } else {
                miss_index = Some(0);
            }
        }
        let Some(start) = miss_index else {
            return Some(());
        };
        let mut writer = self.writer.write();
        let writer = &mut *writer;
        let ids = writer.ids.get_or_insert_with(HashMap::new);
        for recipe in &recipes[start..] {
            if let Some((prev, id)) = last
                && prev == *recipe
            {
                result.push(id);
                continue;
            }
            if let Some(&id) = ids.get(recipe) {
                last = Some((*recipe, id));
                result.push(id);
                continue;
            }
            let id = writer.len;
            let index = id as usize;
            let slot = self.chunks.get(index / POOL_CHUNK_LEN)?;
            let mut chunk = slot.load(Ordering::Relaxed);
            if chunk.is_null() {
                let storage: Box<[MaybeUninit<CompiledFlags>]> =
                    Box::new_uninit_slice(POOL_CHUNK_LEN);
                chunk = Box::into_raw(storage).cast::<CompiledFlags>();
                slot.store(chunk, Ordering::Release);
            }
            unsafe { chunk.add(index % POOL_CHUNK_LEN).write(*recipe) };
            writer.len = id.checked_add(1)?;
            ids.insert(*recipe, id);
            last = Some((*recipe, id));
            result.push(id);
        }
        Some(())
    }
}

const INITIAL_CHUNK_WORDS: usize = 4 * 1024;
const MAX_CHUNK_WORDS: usize = 128 * 1024;

pub(crate) struct PreparedRecoveryTail<'a> {
    header: RecoveryHeader,
    all_narrow: bool,
    sections: [Section; SECTION_COUNT],
    total_bytes: usize,
    scratch: &'a TailScratch,
    recovery_values: &'a [CompiledRecoveryValue],
    recovery_immediates: &'a [RecoveryImmediate],
    source_map: &'a CompiledSourceMap,
    call_returns: &'a [CallReturnSite],
}

impl<'a> PreparedRecoveryTail<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        header: RecoveryHeader,
        faults: &[CompiledFault],
        statepoints: &[CompiledStatepoint],
        recovery_values: &'a [CompiledRecoveryValue],
        flag_recipes: &[CompiledFlags],
        recovery_immediates: &'a [RecoveryImmediate],
        source_map: &'a CompiledSourceMap,
        call_returns: &'a [CallReturnSite],
        scratch: &'a mut TailScratch,
    ) -> Option<Self> {
        if call_returns
            .windows(2)
            .any(|sites| sites[0].word_offset >= sites[1].transfer_word_offset)
            || call_returns.iter().any(|site| {
                site.transfer_word_offset > site.word_offset
                    || u64::from(site.word_offset) * 4 >= u64::from(header.code_len_bytes)
            })
        {
            return None;
        }
        scratch.narrow_faults.clear();
        scratch.wide_faults.clear();
        let mut all_narrow = true;
        scratch.narrow_faults.reserve(faults.len());
        let mut wide_start = None;
        let mut prev_fault_word: Option<u32> = None;
        for (index, &fault) in faults.iter().enumerate() {
            let converted = RecoveryFault::new(header.guest_start, fault)?;
            if prev_fault_word.is_some_and(|prev| converted.word_offset() < prev) {
                return None;
            }
            prev_fault_word = Some(converted.word_offset());
            if let Some(narrow) = NarrowFault::new(converted) {
                scratch.narrow_faults.push(narrow);
            } else {
                wide_start = Some((index, converted));
                break;
            }
        }
        if let Some((index, first_wide)) = wide_start {
            all_narrow = false;
            if !RecoveryTail::finish_wide_faults(
                header.guest_start,
                faults,
                index,
                first_wide,
                &scratch.narrow_faults,
                &mut scratch.wide_faults,
            ) {
                return None;
            }
            if scratch
                .wide_faults
                .windows(2)
                .any(|pair| pair[1].word_offset() < pair[0].word_offset())
            {
                return None;
            }
        }
        RecoveryStatepoints::encode_into(
            header.guest_start,
            statepoints,
            &mut scratch.statepoints,
        )?;
        FLAG_RECIPES.intern_into(flag_recipes, &mut scratch.flag_ids)?;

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
        if all_narrow {
            place(
                FAULTS,
                size_of_val(scratch.narrow_faults.as_slice()),
                scratch.narrow_faults.len(),
            )?;
        } else {
            place(
                FAULTS,
                size_of_val(scratch.wide_faults.as_slice()),
                scratch.wide_faults.len(),
            )?;
        }
        place(
            STATEPOINTS,
            size_of_val(scratch.statepoints.as_slice()),
            scratch.statepoints.len(),
        )?;
        place(VALUES, size_of_val(recovery_values), recovery_values.len())?;
        place(
            FLAGS,
            size_of_val(scratch.flag_ids.as_slice()),
            scratch.flag_ids.len(),
        )?;
        place(
            IMMEDIATES,
            size_of_val(recovery_immediates),
            recovery_immediates.len(),
        )?;
        place(CALL_RETURNS, size_of_val(call_returns), call_returns.len())?;
        let source_map_entries = source_map.entries();
        place(
            SOURCE_MAP,
            size_of_val(source_map_entries),
            source_map_entries.len(),
        )?;
        Some(Self {
            header,
            all_narrow,
            sections,
            total_bytes: end,
            scratch: &*scratch,
            recovery_values,
            recovery_immediates,
            source_map,
            call_returns,
        })
    }

    pub(crate) fn commit(self, arena: &mut TailArena) -> Option<RecoveryTail> {
        RecoveryTail::write_precomputed(
            self.header,
            self.all_narrow,
            self.sections,
            self.total_bytes,
            self.scratch,
            self.recovery_values,
            self.recovery_immediates,
            self.call_returns,
            self.source_map.header(),
            self.source_map.entries(),
            arena,
        )
    }
}

#[derive(Debug, Default)]
pub(crate) struct TailScratch {
    narrow_faults: Vec<NarrowFault>,
    wide_faults: Vec<RecoveryFault>,
    statepoints: Vec<u64>,
    flag_ids: Vec<u32>,
}

#[derive(Debug)]
struct TailChunk {
    ptr: NonNull<MaybeUninit<u64>>,
    len: usize,
}

unsafe impl Send for TailChunk {}
unsafe impl Sync for TailChunk {}

impl TailChunk {
    fn new(words: usize) -> Option<Self> {
        let storage: Box<[MaybeUninit<u64>]> = Box::new_uninit_slice(words);
        let ptr = NonNull::new(Box::into_raw(storage).cast::<MaybeUninit<u64>>())?;
        Some(Self { ptr, len: words })
    }

    fn ptr_at(&self, word_offset: usize) -> NonNull<u8> {
        debug_assert!(word_offset <= self.len);
        unsafe { NonNull::new_unchecked(self.ptr.as_ptr().add(word_offset).cast()) }
    }
}

impl Drop for TailChunk {
    fn drop(&mut self) {
        unsafe {
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(
                self.ptr.as_ptr(),
                self.len,
            )));
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct TailArena {
    chunks: Vec<TailChunk>,
    used_words: usize,
    chunk_words: usize,
    large: Vec<TailChunk>,
}

impl TailArena {
    fn allocate(&mut self, bytes: usize) -> Option<NonNull<u8>> {
        let words = bytes.div_ceil(size_of::<u64>()).max(1);
        if words > MAX_CHUNK_WORDS {
            self.large.push(TailChunk::new(words)?);
            return Some(self.large.last()?.ptr_at(0));
        }
        if self.chunks.is_empty() || self.used_words + words > self.chunk_words {
            let next_words = if self.chunk_words == 0 {
                INITIAL_CHUNK_WORDS
            } else {
                (self.chunk_words * 2).min(MAX_CHUNK_WORDS)
            }
            .max(words);
            self.chunks.push(TailChunk::new(next_words)?);
            self.chunk_words = next_words;
            self.used_words = 0;
        }
        let chunk = self.chunks.last()?;
        let start = self.used_words;
        self.used_words += words;
        Some(chunk.ptr_at(start))
    }
}
