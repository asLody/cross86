use alloc::{boxed::Box, vec::Vec};
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use hashbrown::HashMap;

use crate::backend::{Frontend, FrontendMemoryError, MemoryPerms};
use crate::block::GuestRange;
use crate::sync::{SpinMutex, SpinMutexGuard};

const GUARDED_WRITE_FAULTS: u16 = 16;
const SMC_GUARDED_ONE: u64 = 1;
const SMC_WRITING_ONE: u64 = 1_u64 << 32;

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct MemoryProtectPrep {
    pub pinned: bool,
    pub restored: bool,
}

#[derive(Copy, Clone, Debug)]
pub struct SmcPlatform {
    pub page_size: fn() -> usize,
    pub protect_page: fn(addr: usize, len: usize, perms: MemoryPerms) -> Option<SmcPageProtection>,
    pub restore_page: fn(addr: usize, len: usize, protection: SmcPageProtection) -> bool,
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct SmcPageProtection {
    pub original: u32,
    pub guarded: u32,
}

#[cfg(test)]
#[derive(Clone, Debug, Eq, PartialEq)]
enum SmcFaultResult {
    Handled { invalidate: Vec<GuestRange> },
    NotTracked,
}

#[derive(Debug, Default)]
pub struct PendingCodeWrite {
    retry_instruction: AtomicBool,
}

impl PendingCodeWrite {
    #[must_use]
    #[inline]
    pub fn requires_instruction_retry(&self) -> bool {
        self.retry_instruction.load(Ordering::Acquire)
    }

    #[inline]
    pub fn request_instruction_retry(&self) {
        self.retry_instruction.store(true, Ordering::Release);
    }

    #[inline]
    pub fn complete_instruction_retry(&self) {
        self.retry_instruction.store(false, Ordering::Release);
    }
}

#[derive(Debug)]
struct PageRecord {
    state: CodePageState,
    perms: MemoryPerms,
    protection: Option<SmcPageProtection>,
    coarse_invalidate: Option<GuestRange>,
    blocks: Vec<BlockWatch>,
    dirty_ranges: Vec<GuestRange>,
    write_faults: u16,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum CodePageState {
    Stable,
    Writing,
    Guarded,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct BlockWatch {
    block: u64,
    invalidate: GuestRange,
}

/// The guest pages a block watches. Most blocks span one or two, kept inline.
#[derive(Debug)]
enum BlockPages {
    One(u64),
    Two([u64; 2]),
    Many(Box<[u64]>),
}

impl BlockPages {
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::One(page) => core::slice::from_ref(page),
            Self::Two(pages) => pages,
            Self::Many(pages) => pages,
        }
    }
}

#[repr(align(128))]
#[derive(Debug)]
struct AlignedAtomicU64(AtomicU64);

#[repr(align(128))]
#[derive(Debug)]
struct AlignedSmcMutex(SpinMutex<SmcTracker>);

#[derive(Debug)]
pub(crate) struct LockedSmcTracker {
    non_stable_counts: AlignedAtomicU64,
    tracker: AlignedSmcMutex,
}

impl LockedSmcTracker {
    #[must_use]
    #[inline]
    pub(crate) fn new(tracker: SmcTracker) -> Self {
        let initial = pack_non_stable(tracker.writing_count, tracker.validation_count());
        Self {
            non_stable_counts: AlignedAtomicU64(AtomicU64::new(initial)),
            tracker: AlignedSmcMutex(SpinMutex::new(tracker)),
        }
    }

    #[must_use]
    #[inline]
    pub(crate) fn is_all_stable(&self) -> bool {
        self.non_stable_counts.0.load(Ordering::Acquire) == 0
    }

    #[must_use]
    #[inline]
    pub(crate) fn has_writing_pages(&self) -> bool {
        (self.non_stable_counts.0.load(Ordering::Acquire) >> 32) != 0
    }

    #[must_use]
    #[inline]
    pub(crate) fn lock(&self) -> LockedSmcTrackerGuard<'_> {
        let guard = self.tracker.0.lock();
        let entry_writing = guard.writing_count;
        let entry_guarded = guard.validation_count();
        LockedSmcTrackerGuard {
            guard,
            counts: &self.non_stable_counts.0,
            entry_writing,
            entry_guarded,
            active_writing: 0,
            active_guarded: 0,
        }
    }

    #[must_use]
    #[inline]
    pub(crate) fn lock_for_guarded(&self) -> LockedSmcTrackerGuard<'_> {
        self.non_stable_counts
            .0
            .fetch_add(SMC_GUARDED_ONE, Ordering::SeqCst);
        let guard = self.tracker.0.lock();
        let entry_writing = guard.writing_count;
        let entry_guarded = guard.validation_count();
        LockedSmcTrackerGuard {
            guard,
            counts: &self.non_stable_counts.0,
            entry_writing,
            entry_guarded,
            active_writing: 0,
            active_guarded: 1,
        }
    }

    #[must_use]
    #[inline]
    pub(crate) fn lock_for_write_fault(&self) -> LockedSmcTrackerGuard<'_> {
        self.non_stable_counts
            .0
            .fetch_add(SMC_WRITING_ONE | SMC_GUARDED_ONE, Ordering::SeqCst);
        let guard = self.tracker.0.lock();
        let entry_writing = guard.writing_count;
        let entry_guarded = guard.validation_count();
        LockedSmcTrackerGuard {
            guard,
            counts: &self.non_stable_counts.0,
            entry_writing,
            entry_guarded,
            active_writing: 1,
            active_guarded: 1,
        }
    }

    #[inline]
    pub(crate) fn register_block(
        &self,
        frontend: &dyn Frontend,
        block_id: u64,
        ranges: &[GuestRange],
    ) {
        let mut guard = self.lock();
        guard.register_block(frontend, block_id, ranges);
    }
}

#[inline]
const fn pack_non_stable(writing: usize, guarded: usize) -> u64 {
    ((writing as u64) << 32) | (guarded as u32 as u64)
}

#[inline]
const fn pack_non_stable_delta(dw: i64, dg: i64) -> u64 {
    ((dw as u64) << 32).wrapping_add(dg as u64)
}

pub(crate) struct LockedSmcTrackerGuard<'a> {
    guard: SpinMutexGuard<'a, SmcTracker>,
    counts: &'a AtomicU64,
    entry_writing: usize,
    entry_guarded: usize,
    active_writing: usize,
    active_guarded: usize,
}

impl LockedSmcTrackerGuard<'_> {
    pub(crate) fn register_block(
        &mut self,
        frontend: &dyn Frontend,
        block_id: u64,
        ranges: &[GuestRange],
    ) {
        let counts = self.counts;
        let active_writing = &mut self.active_writing;
        let active_guarded = &mut self.active_guarded;
        self.guard
            .register_block_with_notify(frontend, block_id, ranges, |writing, guarded| {
                let mut add = 0_u64;
                if writing && *active_writing == 0 {
                    *active_writing = 1;
                    add |= SMC_WRITING_ONE;
                }
                if guarded && *active_guarded == 0 {
                    *active_guarded = 1;
                    add |= SMC_GUARDED_ONE;
                }
                if add != 0 {
                    counts.fetch_add(add, Ordering::SeqCst);
                }
            });
    }
}

impl Deref for LockedSmcTrackerGuard<'_> {
    type Target = SmcTracker;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl DerefMut for LockedSmcTrackerGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
    }
}

impl Drop for LockedSmcTrackerGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.guard.assert_state_counts();
        let dw = self.guard.writing_count as i64
            - self.entry_writing as i64
            - self.active_writing as i64;
        let dg = self.guard.validation_count() as i64
            - self.entry_guarded as i64
            - self.active_guarded as i64;
        if dw != 0 || dg != 0 {
            self.counts
                .fetch_add(pack_non_stable_delta(dw, dg), Ordering::Release);
        }
    }
}

#[derive(Debug)]
pub struct SmcTracker {
    page_shift: u32,
    pages: HashMap<u64, PageRecord>,
    pending_protects: Vec<GuestRange>,
    block_pages: HashMap<u64, BlockPages>,
    tracked_pages_by_code_page: HashMap<u64, Vec<u64>>,
    writing_count: usize,
    guarded_count: usize,
    platform: SmcPlatform,
}

impl SmcTracker {
    #[must_use]
    pub fn new(platform: SmcPlatform) -> Self {
        let page_size = (platform.page_size)();
        assert!(
            page_size.is_power_of_two(),
            "SMC page size must be a non-zero power of two"
        );
        let page_shift = page_size.trailing_zeros();
        Self {
            page_shift,
            pages: HashMap::new(),
            pending_protects: Vec::new(),
            block_pages: HashMap::new(),
            tracked_pages_by_code_page: HashMap::new(),
            writing_count: 0,
            guarded_count: 0,
            platform,
        }
    }

    fn validation_count(&self) -> usize {
        self.guarded_count + self.pending_protects.len()
    }

    #[inline]
    fn assert_state_counts(&self) {
        #[cfg(debug_assertions)]
        {
            let actual_writing = self
                .pages
                .values()
                .filter(|r| r.state == CodePageState::Writing)
                .count();
            let actual_guarded = self
                .pages
                .values()
                .filter(|r| r.state == CodePageState::Guarded)
                .count();
            debug_assert_eq!(self.writing_count, actual_writing);
            debug_assert_eq!(self.guarded_count, actual_guarded);
        }
    }

    #[inline]
    fn add_state_count(&mut self, state: CodePageState) {
        match state {
            CodePageState::Stable => {}
            CodePageState::Writing => self.writing_count += 1,
            CodePageState::Guarded => self.guarded_count += 1,
        }
    }

    #[inline]
    fn sub_state_count(&mut self, state: CodePageState) {
        match state {
            CodePageState::Stable => {}
            CodePageState::Writing => {
                debug_assert!(self.writing_count > 0);
                self.writing_count -= 1;
            }
            CodePageState::Guarded => {
                debug_assert!(self.guarded_count > 0);
                self.guarded_count -= 1;
            }
        }
    }

    #[inline]
    fn transition_state(&mut self, old: CodePageState, new: CodePageState) {
        if old != new {
            self.sub_state_count(old);
            self.add_state_count(new);
        }
    }

    #[inline]
    pub fn page_size(&self) -> u64 {
        1u64 << self.page_shift
    }

    /// Iterate guest page addresses covering `[guest_start, guest_end)`.
    fn page_range(&self, guest_start: u64, guest_end: u64) -> impl Iterator<Item = u64> + use<> {
        let page_size = self.page_size();
        let page_mask = !(page_size - 1);
        let first_page = guest_start & page_mask;
        let last_page = guest_end.saturating_sub(1) & page_mask;
        core::iter::successors(
            (guest_start < guest_end).then_some(first_page),
            move |&page| {
                let next = page.saturating_add(page_size);
                (next <= last_page).then_some(next)
            },
        )
    }

    #[cfg(test)]
    pub fn register_block(
        &mut self,
        frontend: &dyn Frontend,
        block_id: u64,
        ranges: &[GuestRange],
    ) {
        self.register_block_with_notify(frontend, block_id, ranges, |_, _| {});
    }

    pub(crate) fn register_block_with_notify(
        &mut self,
        frontend: &dyn Frontend,
        block_id: u64,
        ranges: &[GuestRange],
        mut notify_non_stable: impl FnMut(bool, bool),
    ) {
        let is_new_block = !self.block_pages.contains_key(&block_id);
        let mut first_page: Option<u64> = None;
        let mut second_page: Option<u64> = None;
        let mut extra_pages: Vec<u64> = Vec::new();
        for range in ranges {
            if range.end <= range.start {
                continue;
            }
            for page in self.page_range(range.start, range.end) {
                let perms = frontend
                    .query_memory_perms(page)
                    .unwrap_or(MemoryPerms::empty());
                let entry_validated = frontend.requires_code_validation(page);
                let already_covered = first_page == Some(page)
                    || second_page == Some(page)
                    || (!extra_pages.is_empty() && extra_pages.contains(&page));
                if self.register_page(
                    block_id,
                    page,
                    *range,
                    perms,
                    true,
                    entry_validated,
                    is_new_block && !already_covered,
                    &mut notify_non_stable,
                ) && !already_covered
                {
                    if first_page.is_none() {
                        first_page = Some(page);
                    } else if second_page.is_none() {
                        second_page = Some(page);
                    } else {
                        if extra_pages.is_empty() {
                            extra_pages.reserve(4);
                            if let Some(a) = first_page {
                                extra_pages.push(a);
                            }
                            if let Some(b) = second_page {
                                extra_pages.push(b);
                            }
                        }
                        extra_pages.push(page);
                    }
                }
            }
            for alias in frontend.smc_write_aliases(*range) {
                if alias.write_end <= alias.write_start || alias.exec_end <= alias.exec_start {
                    continue;
                }
                let invalidate = GuestRange {
                    start: alias.exec_start,
                    end: alias.exec_end,
                };
                for page in self.page_range(alias.write_start, alias.write_end) {
                    let already_covered = first_page == Some(page)
                        || second_page == Some(page)
                        || (!extra_pages.is_empty() && extra_pages.contains(&page));
                    if self.register_page(
                        block_id,
                        page,
                        invalidate,
                        alias.write_perms,
                        false,
                        false,
                        is_new_block && !already_covered,
                        &mut notify_non_stable,
                    ) && !already_covered
                    {
                        if first_page.is_none() {
                            first_page = Some(page);
                        } else if second_page.is_none() {
                            second_page = Some(page);
                        } else {
                            if extra_pages.is_empty() {
                                extra_pages.reserve(4);
                                if let Some(a) = first_page {
                                    extra_pages.push(a);
                                }
                                if let Some(b) = second_page {
                                    extra_pages.push(b);
                                }
                            }
                            extra_pages.push(page);
                        }
                    }
                }
            }
        }
        let pages = if !extra_pages.is_empty() {
            Some(BlockPages::Many(extra_pages.into_boxed_slice()))
        } else if let (Some(a), Some(b)) = (first_page, second_page) {
            Some(BlockPages::Two([a, b]))
        } else {
            first_page.map(BlockPages::One)
        };
        if let Some(pages) = pages {
            self.block_pages.insert(block_id, pages);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn register_page(
        &mut self,
        block_id: u64,
        page: u64,
        invalidate: GuestRange,
        perms: MemoryPerms,
        direct_code: bool,
        entry_validated: bool,
        known_absent: bool,
        notify_non_stable: &mut impl FnMut(bool, bool),
    ) -> bool {
        let page_size = self.page_size();
        let host_page = self.host_page(page);
        let protect_pending = self.memory_protect_pending(page);
        let initial_state = initial_page_state(perms, direct_code, entry_validated);
        let existing = self
            .pages
            .get(&page)
            .map(|record| (record.state, record.coarse_invalidate));
        let coarse_invalidate = direct_code
            .then(|| existing.and_then(|(_, coarse)| coarse))
            .flatten()
            .or_else(|| {
                (initial_state == CodePageState::Guarded).then_some(GuestRange {
                    start: page,
                    end: page.saturating_add(page_size),
                })
            });
        let may_be_guarded = coarse_invalidate.is_some();
        let may_be_writing = !may_be_guarded
            && match existing {
                Some((state, _)) => state == CodePageState::Writing,
                None => initial_state == CodePageState::Writing,
            };
        if may_be_writing || may_be_guarded {
            notify_non_stable(may_be_writing, may_be_guarded);
        }

        let (inserted, old_state, post_insert_state, needs_protect) = {
            let (rec, inserted) = match self.pages.entry(page) {
                hashbrown::hash_map::Entry::Occupied(entry) => {
                    let rec = entry.into_mut();
                    rec.perms |= perms;
                    (rec, false)
                }
                hashbrown::hash_map::Entry::Vacant(entry) => (
                    entry.insert(PageRecord {
                        state: initial_state,
                        perms,
                        protection: None,
                        coarse_invalidate,
                        blocks: Vec::new(),
                        dirty_ranges: Vec::new(),
                        write_faults: 0,
                    }),
                    true,
                ),
            };
            let old_state = rec.state;
            if let Some(invalidate) = coarse_invalidate {
                rec.state = CodePageState::Guarded;
                rec.coarse_invalidate = Some(invalidate);
                (inserted, old_state, CodePageState::Guarded, false)
            } else {
                let watch = BlockWatch {
                    block: block_id,
                    invalidate,
                };
                if known_absent || !rec.blocks.contains(&watch) {
                    rec.blocks.push(watch);
                }
                let needs_protect = rec.perms.contains(MemoryPerms::WRITE)
                    && rec.state == CodePageState::Writing
                    && rec.dirty_ranges.is_empty()
                    && !protect_pending;
                (inserted, old_state, rec.state, needs_protect)
            }
        };
        if inserted {
            self.add_state_count(post_insert_state);
        } else {
            self.transition_state(old_state, post_insert_state);
        }
        if coarse_invalidate.is_some() {
            return false;
        }
        if needs_protect
            && let Some(protection) = host_page
                .and_then(|host| (self.platform.protect_page)(host, page_size as usize, perms))
        {
            if let Some(rec) = self.pages.get_mut(&page) {
                let prev = rec.state;
                rec.state = CodePageState::Stable;
                rec.protection = Some(protection);
                self.transition_state(prev, CodePageState::Stable);
            }
        }
        true
    }

    pub fn prepare_guarded_code_read(&mut self, guest_start: u64, guest_end: u64) -> usize {
        let page_size = self.page_size();
        for page in self.page_range(guest_start, guest_end) {
            if self.pages.contains_key(&page) {
                continue;
            }
            let perms = MemoryPerms::READ | MemoryPerms::WRITE;
            self.pages.insert(
                page,
                PageRecord {
                    state: CodePageState::Guarded,
                    perms,
                    protection: None,
                    coarse_invalidate: Some(GuestRange {
                        start: page,
                        end: page.saturating_add(page_size),
                    }),
                    blocks: Vec::new(),
                    dirty_ranges: Vec::new(),
                    write_faults: 0,
                },
            );
            self.add_state_count(CodePageState::Guarded);
        }
        self.prepare_code_read(guest_start, guest_end)
    }

    pub fn unregister_block(&mut self, block_id: u64) {
        let Some(covered) = self.block_pages.remove(&block_id) else {
            return;
        };
        for &page in covered.as_slice() {
            let protect_pending = self.memory_protect_pending(page);
            let should_forget = {
                let Some(rec) = self.pages.get_mut(&page) else {
                    continue;
                };
                rec.blocks.retain(|watch| watch.block != block_id);
                rec.blocks.is_empty()
                    && !protect_pending
                    && !matches!(rec.state, CodePageState::Writing | CodePageState::Guarded)
            };
            if !should_forget {
                continue;
            }
            self.forget_page(page);
        }
    }

    pub fn forget_code_range(&mut self, guest_start: u64, guest_end: u64) -> usize {
        if guest_end <= guest_start {
            return 0;
        }
        let candidates: Vec<u64> = self
            .tracked_pages_for_code_range(guest_start, guest_end)
            .into_iter()
            .filter(|page| {
                self.pages
                    .get(page)
                    .is_some_and(|record| record.blocks.is_empty())
                    && !self.memory_protect_pending(*page)
            })
            .collect();
        let removed = candidates.len();
        for page in candidates {
            self.forget_page(page);
        }
        removed
    }

    pub fn clear(&mut self) -> usize {
        let pages = core::mem::take(&mut self.pages);
        self.block_pages.clear();
        self.tracked_pages_by_code_page.clear();
        self.writing_count = 0;
        self.guarded_count = 0;
        let removed = pages.len();
        let page_size = self.page_size();
        for (page, record) in pages {
            if let Some(protection) = record.protection
                && let Some(host) = self.host_page(page)
            {
                let _ = (self.platform.restore_page)(host, page_size as usize, protection);
            }
        }
        removed
    }

    #[cfg(test)]
    fn tracks_write(&self, fault_addr: u64) -> bool {
        let page = fault_addr & !(self.page_size() - 1);
        self.pages
            .get(&page)
            .is_some_and(|rec| rec.perms.contains(MemoryPerms::WRITE))
    }

    /// Recover guest permissions hidden by this tracker's temporary write guard.
    /// The caller keeps the tracker locked across the host permission query so
    /// re-protection and retirement cannot split the two observations.
    pub(crate) fn guest_memory_perms(
        &self,
        frontend: &dyn Frontend,
        guest_addr: u64,
    ) -> Result<MemoryPerms, FrontendMemoryError> {
        let current = frontend.query_memory_perms(guest_addr)?;
        let page = guest_addr & !(self.page_size() - 1);
        if let Some(record) = self.pages.get(&page)
            && record.protection.is_some()
            && current == (record.perms & (MemoryPerms::READ | MemoryPerms::EXEC))
        {
            return Ok(record.perms);
        }
        Ok(current)
    }

    #[must_use]
    pub fn is_write_guarded(&self, guest_addr: u64) -> bool {
        self.write_guard_protection(guest_addr).is_some()
    }

    pub fn write_guard_protection(&self, guest_addr: u64) -> Option<SmcPageProtection> {
        let page = guest_addr & !(self.page_size() - 1);
        self.pages.get(&page)?.protection
    }

    pub fn write_guards_in_range(&self, start: u64, end: u64) -> bool {
        self.any_tracked_page_in_range(start, end, |record| record.protection.is_some())
    }

    pub fn tracks_writable_code_in_range(&self, start: u64, end: u64) -> bool {
        self.any_tracked_page_in_range(start, end, |record| {
            record.protection.is_some()
                || (record.state == CodePageState::Writing
                    && record.perms.contains(MemoryPerms::WRITE))
        })
    }

    fn any_tracked_page_in_range(
        &self,
        start: u64,
        end: u64,
        mut matches: impl FnMut(&PageRecord) -> bool,
    ) -> bool {
        if start >= end {
            return false;
        }
        if ((end - start) >> self.page_shift) as usize > self.pages.len() {
            let first_page = start & !(self.page_size() - 1);
            return self.pages.iter().any(|(&page, record)| {
                (first_page..end).contains(&page) && matches(record)
            });
        }
        self.page_range(start, end)
            .any(|page| self.pages.get(&page).is_some_and(&mut matches))
    }

    pub fn guest_protection_run(&self, start: u64, end: u64, physical: u32) -> (u32, u64) {
        let guest_protection = |address| {
            self.write_guard_protection(address)
                .filter(|record| record.guarded == physical)
                .map_or(physical, |record| record.original)
        };
        let initial = guest_protection(start);
        let first_page = start & !(self.page_size() - 1);
        if initial == physical && ((end - start) >> self.page_shift) as usize > self.pages.len() {
            let next = self
                .pages
                .iter()
                .filter_map(|(&page, record)| {
                    (page > first_page
                        && page < end
                        && record.protection.is_some_and(|protection| {
                            protection.guarded == physical && protection.original != physical
                        }))
                    .then_some(page)
                })
                .min()
                .unwrap_or(end);
            return (initial, next);
        }
        let next = self
            .page_range(start, end)
            .skip(1)
            .find(|&page| guest_protection(page) != initial)
            .unwrap_or(end);
        (initial, next)
    }

    pub fn memory_protect_pending(&self, guest_addr: u64) -> bool {
        let page = guest_addr & !(self.page_size() - 1);
        let end = page.saturating_add(self.page_size());
        self.pending_protects
            .iter()
            .any(|range| range.start < end && page < range.end)
    }

    pub(crate) fn begin_memory_protect_ranges(&mut self, start: u64, end: u64) -> Vec<GuestRange> {
        if start >= end {
            return Vec::new();
        }
        self.pending_protects.push(GuestRange { start, end });
        let page_size = self.page_size();
        let mask = !(page_size - 1);
        let mut ranges = alloc::vec![GuestRange {
            start: start & mask,
            end: ((end - 1) & mask).saturating_add(page_size),
        }];
        for page in self.tracked_pages_in_range(start, end) {
            if let Some(record) = self.pages.get(&page) {
                ranges.extend(record.invalidate_ranges());
            }
        }
        ranges.sort_unstable_by_key(|range| (range.start, range.end));
        ranges.dedup();
        ranges
    }

    #[cfg(test)]
    pub fn begin_memory_protect(&mut self, start: u64, end: u64) -> MemoryProtectPrep {
        self.begin_memory_protect_ranges(start, end);
        self.restore_memory_protect(start, end)
    }

    pub(crate) fn restore_memory_protect(&mut self, start: u64, end: u64) -> MemoryProtectPrep {
        if end <= start {
            return MemoryProtectPrep::default();
        }
        let page_size = self.page_size();
        let pages = self.tracked_pages_in_range(start, end);
        let mut prep = MemoryProtectPrep {
            pinned: true,
            restored: false,
        };
        for page in pages {
            let Some(host_page) = self.host_page(page) else {
                continue;
            };
            let Some(rec) = self.pages.get_mut(&page) else {
                continue;
            };
            let Some(protection) = rec.protection else {
                continue;
            };
            if !(self.platform.restore_page)(host_page, page_size as usize, protection) {
                continue;
            }
            let previous = rec.state;
            rec.state = CodePageState::Writing;
            rec.protection = None;
            let invalidate = rec.invalidate_ranges();
            rec.remember_dirty_ranges(&invalidate);
            self.transition_state(previous, CodePageState::Writing);
            self.index_code_ranges(page, &invalidate);
            prep.restored = true;
        }
        prep
    }

    pub fn end_memory_protect(&mut self, start: u64, end: u64, succeeded: bool) {
        let Some(index) = self
            .pending_protects
            .iter()
            .rposition(|range| range.start == start && range.end == end)
        else {
            return;
        };
        self.pending_protects.swap_remove(index);
        if succeeded {
            self.memory_protection_changed(start, end);
        }
    }

    pub(crate) fn memory_protection_changed(&mut self, start: u64, end: u64) {
        let pages = self.tracked_pages_in_range(start, end);
        for page in pages {
            if let Some(rec) = self.pages.get_mut(&page) {
                rec.protection = None;
                rec.perms &= MemoryPerms::READ | MemoryPerms::EXEC;
                let previous = rec.state;
                rec.state = CodePageState::Guarded;
                self.transition_state(previous, CodePageState::Guarded);
            }
        }
    }

    pub fn write_fault_ranges(&self, fault_addr: u64) -> Vec<GuestRange> {
        let page = fault_addr & !(self.page_size() - 1);
        let Some(rec) = self.pages.get(&page) else {
            return Vec::new();
        };
        if rec.perms.contains(MemoryPerms::WRITE) {
            rec.invalidate_ranges()
        } else {
            Vec::new()
        }
    }

    pub fn code_write_fault_ranges(&self, fault_addr: u64) -> Vec<GuestRange> {
        let page = fault_addr & !(self.page_size() - 1);
        self.pages
            .get(&page)
            .map_or_else(Vec::new, PageRecord::invalidate_ranges)
    }

    #[must_use]
    pub fn requires_code_validation(&self, guest_rip: u64) -> bool {
        if self.validation_count() == 0 {
            return false;
        }
        let code_page = guest_rip & !(self.page_size() - 1);
        self.memory_protect_pending(guest_rip)
            || self
                .pages
                .get(&code_page)
                .is_some_and(|record| record.state == CodePageState::Guarded)
            || self
                .tracked_pages_by_code_page
                .get(&code_page)
                .is_some_and(|pages| {
                    pages.iter().any(|page| {
                        self.memory_protect_pending(*page)
                            || self
                                .pages
                                .get(page)
                                .is_some_and(|record| record.state == CodePageState::Guarded)
                    })
                })
    }

    pub fn code_mismatch_ranges(&self, guest_rip: u64) -> Vec<GuestRange> {
        let code_page = guest_rip & !(self.page_size() - 1);
        let mut ranges = Vec::new();
        let pages = core::iter::once(code_page).chain(
            self.tracked_pages_by_code_page
                .get(&code_page)
                .into_iter()
                .flatten()
                .copied(),
        );
        for page in pages {
            let Some(record) = self.pages.get(&page) else {
                continue;
            };
            if record.state != CodePageState::Guarded && !self.memory_protect_pending(page) {
                continue;
            }
            for range in record.invalidate_ranges() {
                if !ranges.contains(&range) {
                    ranges.push(range);
                }
            }
        }
        ranges.sort_unstable_by_key(|range| (range.start, range.end));
        ranges
    }

    #[cfg(test)]
    fn handle_write_fault(&mut self, fault_addr: u64) -> SmcFaultResult {
        let invalidate = self.write_fault_ranges(fault_addr);
        if !self.open_write_page(fault_addr, &invalidate) {
            return SmcFaultResult::NotTracked;
        }
        SmcFaultResult::Handled { invalidate }
    }

    pub(crate) fn open_write_page(&mut self, fault_addr: u64, invalidate: &[GuestRange]) -> bool {
        let page_size = self.page_size();
        let page = fault_addr & !(page_size - 1);
        if self.memory_protect_pending(fault_addr) {
            return false;
        }
        let host_page = self.host_page(page);

        let (previous, new_state) = {
            let Some(rec) = self.pages.get_mut(&page) else {
                return false;
            };
            if !rec.perms.contains(MemoryPerms::WRITE) {
                return false;
            }

            let previous = rec.state;
            if let Some(protection) = rec.protection {
                if !host_page.is_some_and(|host| {
                    (self.platform.restore_page)(host, page_size as usize, protection)
                }) {
                    return false;
                }
                rec.protection = None;
                rec.write_faults = rec.write_faults.saturating_add(1);
                rec.state = if rec.write_faults >= GUARDED_WRITE_FAULTS {
                    CodePageState::Guarded
                } else {
                    CodePageState::Writing
                };
            }
            rec.remember_dirty_ranges(invalidate);
            (previous, rec.state)
        };
        self.transition_state(previous, new_state);
        self.index_code_ranges(page, invalidate);

        true
    }

    pub(crate) fn guard_code_page(&mut self, fault_addr: u64, invalidate: &[GuestRange]) -> bool {
        let page = fault_addr & !(self.page_size() - 1);
        let old_state = {
            let Some(rec) = self.pages.get_mut(&page) else {
                return false;
            };
            if rec.perms.contains(MemoryPerms::WRITE) {
                return false;
            }

            let old_state = rec.state;
            rec.state = CodePageState::Guarded;
            rec.remember_dirty_ranges(invalidate);
            old_state
        };
        self.transition_state(old_state, CodePageState::Guarded);
        self.index_code_ranges(page, invalidate);
        true
    }

    pub fn prepare_code_read(&mut self, guest_start: u64, guest_end: u64) -> usize {
        if self.writing_count == 0 || guest_end <= guest_start {
            return 0;
        }
        let mut protected = 0;
        for code_page in self.page_range(guest_start, guest_end) {
            if self.protect_page(code_page) {
                protected += 1;
            }
            let mut index = 0;
            loop {
                let tracked_page = self
                    .tracked_pages_by_code_page
                    .get(&code_page)
                    .and_then(|pages| pages.get(index))
                    .copied();
                let Some(tracked_page) = tracked_page else {
                    break;
                };
                if tracked_page != code_page && self.protect_page(tracked_page) {
                    protected += 1;
                }
                index += 1;
            }
        }
        protected
    }

    fn protect_page(&mut self, page: u64) -> bool {
        let page_size = self.page_size();
        if self.memory_protect_pending(page) {
            return false;
        }
        let host_page = self.host_page(page);
        {
            let Some(rec) = self.pages.get_mut(&page) else {
                return false;
            };
            if rec.state != CodePageState::Writing || !rec.perms.contains(MemoryPerms::WRITE) {
                return false;
            }
            let Some(protection) = host_page
                .and_then(|host| (self.platform.protect_page)(host, page_size as usize, rec.perms))
            else {
                return false;
            };
            rec.state = CodePageState::Stable;
            rec.protection = Some(protection);
        }
        self.transition_state(CodePageState::Writing, CodePageState::Stable);
        true
    }

    fn forget_page(&mut self, page: u64) {
        let page_size = self.page_size();
        let host_page = self.host_page(page);
        let Some(record) = self.pages.remove(&page) else {
            return;
        };
        self.sub_state_count(record.state);
        self.unindex_code_ranges(page, &record.dirty_ranges);
        if let Some(protection) = record.protection
            && let Some(host) = host_page
        {
            let _ = (self.platform.restore_page)(host, page_size as usize, protection);
        }
    }

    fn tracked_pages_in_range(&self, guest_start: u64, guest_end: u64) -> Vec<u64> {
        let mut pages = Vec::new();
        if guest_start >= guest_end || self.pages.is_empty() {
            return pages;
        }
        let page_mask = !(self.page_size() - 1);
        let first_page = guest_start & page_mask;
        let last_page = (guest_end - 1) & page_mask;
        let range_pages = ((last_page - first_page) >> self.page_shift) + 1;
        if range_pages > self.pages.len() as u64 {
            pages.extend(
                self.pages
                    .keys()
                    .copied()
                    .filter(|page| (first_page..=last_page).contains(page)),
            );
            return pages;
        }
        for page in self.page_range(guest_start, guest_end) {
            if self.pages.contains_key(&page) {
                pages.push(page);
            }
        }
        pages
    }

    fn tracked_pages_for_code_range(&self, guest_start: u64, guest_end: u64) -> Vec<u64> {
        let mut pages = Vec::new();
        if guest_start >= guest_end {
            return pages;
        }
        // A range with more pages than the tracker has entries, such as a
        // released reservation, walks the entries instead of every page.
        let page_mask = !(self.page_size() - 1);
        let first_page = guest_start & page_mask;
        let last_page = (guest_end - 1) & page_mask;
        let range_pages = ((last_page - first_page) >> self.page_shift) + 1;
        if range_pages > (self.pages.len() + self.tracked_pages_by_code_page.len()) as u64 {
            let in_range = |page: &u64| (first_page..=last_page).contains(page);
            pages.extend(self.pages.keys().copied().filter(in_range));
            for (_, indexed) in self
                .tracked_pages_by_code_page
                .iter()
                .filter(|(code_page, _)| in_range(code_page))
            {
                for &tracked_page in indexed {
                    if self.pages.contains_key(&tracked_page) {
                        push_unique(&mut pages, tracked_page);
                    }
                }
            }
            return pages;
        }
        for code_page in self.page_range(guest_start, guest_end) {
            if self.pages.contains_key(&code_page) {
                push_unique(&mut pages, code_page);
            }
            if let Some(indexed) = self.tracked_pages_by_code_page.get(&code_page) {
                for &tracked_page in indexed {
                    if self.pages.contains_key(&tracked_page) {
                        push_unique(&mut pages, tracked_page);
                    }
                }
            }
        }
        pages
    }

    fn index_code_ranges(&mut self, tracked_page: u64, ranges: &[GuestRange]) {
        let mut code_pages = Vec::with_capacity(ranges.len().saturating_add(1));
        code_pages.push(tracked_page);
        for range in ranges {
            for code_page in self.page_range(range.start, range.end) {
                push_unique(&mut code_pages, code_page);
            }
        }
        for code_page in code_pages {
            let pages = self
                .tracked_pages_by_code_page
                .entry(code_page)
                .or_default();
            push_unique(pages, tracked_page);
        }
    }

    fn unindex_code_ranges(&mut self, tracked_page: u64, ranges: &[GuestRange]) {
        let mut code_pages = Vec::with_capacity(ranges.len().saturating_add(1));
        code_pages.push(tracked_page);
        for range in ranges {
            for code_page in self.page_range(range.start, range.end) {
                push_unique(&mut code_pages, code_page);
            }
        }
        for code_page in code_pages {
            let remove_entry = self
                .tracked_pages_by_code_page
                .get_mut(&code_page)
                .is_some_and(|pages| {
                    pages.retain(|&page| page != tracked_page);
                    pages.is_empty()
                });
            if remove_entry {
                self.tracked_pages_by_code_page.remove(&code_page);
            }
        }
    }

    fn host_page(&self, guest_page: u64) -> Option<usize> {
        usize::try_from(guest_page).ok()
    }
}

fn initial_page_state(
    perms: MemoryPerms,
    direct_code: bool,
    entry_validated: bool,
) -> CodePageState {
    if !perms.contains(MemoryPerms::WRITE) {
        CodePageState::Stable
    } else if direct_code && entry_validated {
        // Explicitly entry-validated code can remain host-writable because its
        // generated AArch64 entry validates guest bytes before execution.
        CodePageState::Guarded
    } else {
        CodePageState::Writing
    }
}

impl PageRecord {
    #[must_use]
    #[cfg(test)]
    fn is_write_protected(&self) -> bool {
        self.perms.contains(MemoryPerms::WRITE) && self.state == CodePageState::Stable
    }

    #[must_use]
    #[cfg(test)]
    fn is_writing(&self) -> bool {
        self.state == CodePageState::Writing
    }

    #[must_use]
    #[cfg(test)]
    fn is_guarded(&self) -> bool {
        self.state == CodePageState::Guarded
    }

    #[must_use]
    #[cfg(test)]
    fn block_count(&self) -> usize {
        let mut blocks: Vec<u64> = self.blocks.iter().map(|watch| watch.block).collect();
        blocks.sort_unstable();
        blocks.dedup();
        blocks.len()
    }

    fn invalidate_ranges(&self) -> Vec<GuestRange> {
        let mut out = Vec::new();
        if let Some(range) = self.coarse_invalidate {
            out.push(range);
        }
        for watch in &self.blocks {
            if !out.contains(&watch.invalidate) {
                out.push(watch.invalidate);
            }
        }
        out.sort_unstable_by_key(|range| (range.start, range.end));
        out
    }

    fn remember_dirty_ranges(&mut self, ranges: &[GuestRange]) {
        for &range in ranges {
            if !self.dirty_ranges.contains(&range) {
                self.dirty_ranges.push(range);
            }
        }
    }
}

fn push_unique(values: &mut Vec<u64>, value: u64) {
    if !values.contains(&value) {
        values.push(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{CodeSource, SmcWriteAlias};
    use alloc::vec;
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    fn mock_page_size() -> usize {
        4096
    }
    fn invalid_page_size() -> usize {
        3072
    }
    fn mock_protect(_addr: usize, _len: usize, _perms: MemoryPerms) -> Option<SmcPageProtection> {
        Some(SmcPageProtection::default())
    }
    fn mock_restore(_addr: usize, _len: usize, _perms: SmcPageProtection) -> bool {
        true
    }

    fn mock_platform() -> SmcPlatform {
        SmcPlatform {
            page_size: mock_page_size,
            protect_page: mock_protect,
            restore_page: mock_restore,
        }
    }

    #[test]
    fn permission_query_keeps_a_reprotected_page_writable_to_the_guest() {
        let writable = TestFrontend {
            perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
        };
        let readonly = TestFrontend {
            perms: MemoryPerms::READ | MemoryPerms::EXEC,
        };
        let guarded = TestFrontend {
            perms: MemoryPerms::empty(),
        };
        let mut tracker = SmcTracker::new(mock_platform());
        let address = 0x1080;
        let range = GuestRange {
            start: 0x1000,
            end: 0x1100,
        };

        // A writer can observe an untracked page before another thread
        // compiles it and installs a new write guard.
        assert_eq!(
            tracker.handle_write_fault(address),
            SmcFaultResult::NotTracked
        );
        tracker.register_block(&writable, 0x1000, &[range]);
        assert!(tracker.pages[&0x1000].is_write_protected());
        assert_eq!(
            tracker.guest_memory_perms(&readonly, address),
            Ok(writable.perms)
        );
        assert_eq!(
            tracker.guest_memory_perms(&guarded, address),
            Ok(guarded.perms)
        );

        // Real read-only pages, and pages no longer protected by us, retain
        // the frontend's permissions rather than gaining WRITE.
        assert_eq!(
            tracker.guest_memory_perms(&readonly, 0x2080),
            Ok(readonly.perms)
        );
        tracker.clear();
        assert_eq!(
            tracker.guest_memory_perms(&readonly, address),
            Ok(readonly.perms)
        );
        assert_eq!(
            tracker.guest_memory_perms(&writable, address),
            Ok(writable.perms)
        );
    }

    #[test]
    #[should_panic(expected = "SMC page size must be a non-zero power of two")]
    fn rejects_invalid_page_sizes() {
        let _ = SmcTracker::new(SmcPlatform {
            page_size: invalid_page_size,
            protect_page: mock_protect,
            restore_page: mock_restore,
        });
    }

    #[derive(Copy, Clone, Debug)]
    struct TestFrontend {
        perms: MemoryPerms,
    }

    #[derive(Debug)]
    struct MutablePermsFrontend {
        writable: AtomicBool,
    }

    #[derive(Copy, Clone, Debug)]
    struct AliasFrontend;

    impl CodeSource for TestFrontend {
        fn query_executable_range(
            &self,
            guest_rip: u64,
        ) -> Result<crate::backend::ExecutableRange, crate::backend::FrontendMemoryError> {
            Ok(crate::backend::ExecutableRange {
                start: guest_rip & !0xFFF,
                end: (guest_rip & !0xFFF) + 4096,
            })
        }

        fn read_code(
            &self,
            _guest_rip: u64,
            _dst: &mut [u8],
        ) -> Result<(), crate::backend::FrontendMemoryError> {
            Ok(())
        }
    }

    impl Frontend for TestFrontend {
        fn query_memory_perms(
            &self,
            _guest_addr: u64,
        ) -> Result<MemoryPerms, crate::backend::FrontendMemoryError> {
            Ok(self.perms)
        }
    }

    impl CodeSource for MutablePermsFrontend {
        fn query_executable_range(
            &self,
            guest_rip: u64,
        ) -> Result<crate::backend::ExecutableRange, crate::backend::FrontendMemoryError> {
            Ok(crate::backend::ExecutableRange {
                start: guest_rip & !0xFFF,
                end: (guest_rip & !0xFFF) + 4096,
            })
        }

        fn read_code(
            &self,
            _guest_rip: u64,
            _dst: &mut [u8],
        ) -> Result<(), crate::backend::FrontendMemoryError> {
            Ok(())
        }
    }

    impl Frontend for MutablePermsFrontend {
        fn query_memory_perms(
            &self,
            _guest_addr: u64,
        ) -> Result<MemoryPerms, crate::backend::FrontendMemoryError> {
            let mut perms = MemoryPerms::READ | MemoryPerms::EXEC;
            if self.writable.load(Ordering::Relaxed) {
                perms |= MemoryPerms::WRITE;
            }
            Ok(perms)
        }
    }

    impl CodeSource for AliasFrontend {
        fn query_executable_range(
            &self,
            guest_rip: u64,
        ) -> Result<crate::backend::ExecutableRange, crate::backend::FrontendMemoryError> {
            Ok(crate::backend::ExecutableRange {
                start: guest_rip & !0xFFF,
                end: (guest_rip & !0xFFF) + 4096,
            })
        }

        fn read_code(
            &self,
            _guest_rip: u64,
            _dst: &mut [u8],
        ) -> Result<(), crate::backend::FrontendMemoryError> {
            Ok(())
        }
    }

    impl Frontend for AliasFrontend {
        fn query_memory_perms(
            &self,
            guest_addr: u64,
        ) -> Result<MemoryPerms, crate::backend::FrontendMemoryError> {
            if (0x9000..0xA000).contains(&guest_addr) {
                Ok(MemoryPerms::READ | MemoryPerms::WRITE)
            } else {
                Ok(MemoryPerms::READ | MemoryPerms::EXEC)
            }
        }

        fn smc_write_aliases(&self, range: GuestRange) -> Vec<SmcWriteAlias> {
            if range.start == 0x4000 && range.end == 0x4010 {
                vec![SmcWriteAlias {
                    write_start: 0x9000,
                    write_end: 0x9010,
                    exec_start: 0x4000,
                    exec_end: 0x4010,
                    write_perms: MemoryPerms::READ | MemoryPerms::WRITE,
                }]
            } else {
                Vec::new()
            }
        }
    }

    fn register_range(tracker: &mut SmcTracker, frontend: &TestFrontend, start: u64, end: u64) {
        tracker.register_block(frontend, start, &[GuestRange { start, end }]);
    }

    #[test]
    fn register_protects_page() {
        let mut tracker = SmcTracker::new(mock_platform());
        register_range(
            &mut tracker,
            &TestFrontend {
                perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
            },
            0x1000,
            0x1010,
        );
        let rec = tracker.pages.get(&0x1000);
        assert!(rec.is_some_and(|r| r.is_write_protected() && r.block_count() == 1));
    }

    #[test]
    fn non_executable_writable_code_uses_write_tracking() {
        let mut tracker = SmcTracker::new(mock_platform());
        register_range(
            &mut tracker,
            &TestFrontend {
                perms: MemoryPerms::READ | MemoryPerms::WRITE,
            },
            0x1000,
            0x1010,
        );

        let rec = tracker.pages.get(&0x1000);
        assert!(rec.is_some_and(|r| r.is_write_protected() && r.block_count() == 1));
        assert!(!tracker.requires_code_validation(0x1000));
    }

    #[test]
    fn writable_page_block_index_survives_churn_with_a_live_block() {
        let mut tracker = SmcTracker::new(mock_platform());
        let frontend = TestFrontend {
            perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
        };
        register_range(&mut tracker, &frontend, 0x1000, 0x1010);

        for block_id in 0x2000..0x4000 {
            tracker.register_block(
                &frontend,
                block_id,
                &[GuestRange {
                    start: 0x1000,
                    end: 0x1010,
                }],
            );
            tracker.unregister_block(block_id);
        }

        assert_eq!(
            tracker.pages.get(&0x1000).map(PageRecord::block_count),
            Some(1)
        );
    }

    #[test]
    fn prepared_writable_page_stays_coarse_with_executable_permissions() {
        let mut tracker = SmcTracker::new(mock_platform());
        let frontend = TestFrontend {
            perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
        };
        assert_eq!(tracker.prepare_guarded_code_read(0x1000, 0x1001), 0);
        assert!(tracker.requires_code_validation(0x1000));
        register_range(&mut tracker, &frontend, 0x1000, 0x1010);

        assert!(
            tracker
                .pages
                .get(&0x1000)
                .is_some_and(|record| record.is_guarded() && record.block_count() == 0)
        );
        assert!(tracker.requires_code_validation(0x1000));
        assert_eq!(
            tracker.code_mismatch_ranges(0x1000),
            vec![GuestRange {
                start: 0x1000,
                end: 0x2000,
            }]
        );
        assert_eq!(tracker.prepare_code_read(0x1000, 0x1001), 0);
    }

    #[test]
    fn recurring_writes_promote_page_to_entry_validation() {
        let mut tracker = SmcTracker::new(mock_platform());
        let frontend = TestFrontend {
            perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
        };
        register_range(&mut tracker, &frontend, 0x2000, 0x2010);

        for fault in 1..=GUARDED_WRITE_FAULTS {
            assert!(matches!(
                tracker.handle_write_fault(0x2000),
                SmcFaultResult::Handled { .. }
            ));
            if fault < GUARDED_WRITE_FAULTS {
                assert!(!tracker.requires_code_validation(0x2000));
                assert_eq!(tracker.prepare_code_read(0x2000, 0x2001), 1);
            }
        }

        assert!(tracker.requires_code_validation(0x2000));
        assert_eq!(tracker.prepare_code_read(0x2000, 0x2001), 0);
        assert_eq!(
            tracker.code_mismatch_ranges(0x2000),
            vec![GuestRange {
                start: 0x2000,
                end: 0x2010,
            }]
        );
    }

    #[test]
    fn register_skips_protect_for_nonwritable_page() {
        let mut tracker = SmcTracker::new(mock_platform());
        register_range(
            &mut tracker,
            &TestFrontend {
                perms: MemoryPerms::READ | MemoryPerms::EXEC,
            },
            0x1000,
            0x1010,
        );
        let rec = tracker.pages.get(&0x1000);
        assert!(rec.is_some_and(|r| !r.is_write_protected() && r.block_count() == 1));
    }

    #[test]
    fn readonly_code_write_fault_enables_entry_validation() {
        let mut tracker = SmcTracker::new(mock_platform());
        register_range(
            &mut tracker,
            &TestFrontend {
                perms: MemoryPerms::READ | MemoryPerms::EXEC,
            },
            0x1000,
            0x1010,
        );

        assert!(tracker.write_fault_ranges(0x1008).is_empty());
        let ranges = tracker.code_write_fault_ranges(0x1008);
        assert_eq!(
            ranges,
            vec![GuestRange {
                start: 0x1000,
                end: 0x1010,
            }]
        );
        assert!(tracker.guard_code_page(0x1008, &ranges));
        assert!(
            tracker
                .pages
                .get(&0x1000)
                .is_some_and(PageRecord::is_guarded)
        );

        tracker.unregister_block(0x1000);
        assert!(tracker.requires_code_validation(0x1000));
    }

    #[test]
    fn register_refreshes_page_permissions() {
        let mut tracker = SmcTracker::new(mock_platform());
        let frontend = MutablePermsFrontend {
            writable: AtomicBool::new(false),
        };
        tracker.register_block(
            &frontend,
            0x1000,
            &[GuestRange {
                start: 0x1000,
                end: 0x1010,
            }],
        );
        assert!(
            tracker
                .pages
                .get(&0x1000)
                .is_some_and(|r| !r.is_write_protected())
        );

        frontend.writable.store(true, Ordering::Relaxed);
        tracker.register_block(
            &frontend,
            0x1020,
            &[GuestRange {
                start: 0x1020,
                end: 0x1030,
            }],
        );

        let rec = tracker.pages.get(&0x1000);
        assert!(rec.is_some_and(|r| r.is_write_protected() && r.block_count() == 2));
    }

    #[test]
    fn one_page_tracks_many_compiled_blocks() {
        let mut tracker = SmcTracker::new(mock_platform());
        let frontend = TestFrontend {
            perms: MemoryPerms::READ | MemoryPerms::EXEC,
        };
        let range = GuestRange {
            start: 0x1000,
            end: 0x1002,
        };

        for index in 0..4096_u64 {
            tracker.register_block(&frontend, 0x10_0000 + index * 16, &[range]);
        }

        assert_eq!(
            tracker.pages.get(&0x1000).map(PageRecord::block_count),
            Some(4096)
        );
    }

    #[test]
    fn unregister_last_block_unprotects() {
        let mut tracker = SmcTracker::new(mock_platform());
        register_range(
            &mut tracker,
            &TestFrontend {
                perms: MemoryPerms::READ | MemoryPerms::EXEC,
            },
            0x1000,
            0x1010,
        );
        tracker.unregister_block(0x1000);
        assert!(tracker.pages.is_empty());
    }

    #[test]
    fn two_blocks_same_page_unprotects_on_last() {
        let mut tracker = SmcTracker::new(mock_platform());
        let frontend = TestFrontend {
            perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
        };
        register_range(&mut tracker, &frontend, 0x1000, 0x1010);
        register_range(&mut tracker, &frontend, 0x1020, 0x1030);
        let rec = tracker.pages.get(&0x1000);
        assert!(rec.is_some_and(|r| r.is_write_protected() && r.block_count() == 2));

        tracker.unregister_block(0x1000);
        let rec = tracker.pages.get(&0x1000);
        assert!(rec.is_some_and(|r| r.block_count() == 1));

        tracker.unregister_block(0x1020);
        assert!(tracker.pages.is_empty());
    }

    #[test]
    fn block_spanning_two_pages() {
        let mut tracker = SmcTracker::new(mock_platform());
        register_range(
            &mut tracker,
            &TestFrontend {
                perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
            },
            0x0FF0,
            0x1010,
        );
        assert!(
            tracker
                .pages
                .get(&0x0000)
                .is_some_and(PageRecord::is_write_protected)
        );
        assert!(
            tracker
                .pages
                .get(&0x1000)
                .is_some_and(PageRecord::is_write_protected)
        );

        tracker.unregister_block(0x0FF0);
        assert!(tracker.pages.is_empty());
    }

    #[test]
    fn covered_ranges_outside_primary_start_are_tracked() {
        let mut tracker = SmcTracker::new(mock_platform());
        let frontend = TestFrontend {
            perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
        };
        tracker.register_block(
            &frontend,
            0x4000,
            &[
                GuestRange {
                    start: 0x4000,
                    end: 0x4010,
                },
                GuestRange {
                    start: 0x9000,
                    end: 0x9010,
                },
            ],
        );

        assert!(
            tracker
                .pages
                .get(&0x4000)
                .is_some_and(PageRecord::is_write_protected)
        );
        assert!(
            tracker
                .pages
                .get(&0x9000)
                .is_some_and(PageRecord::is_write_protected)
        );
        assert!(matches!(
            tracker.handle_write_fault(0x9008),
            SmcFaultResult::Handled { .. }
        ));
        tracker.unregister_block(0x4000);
        assert!(
            tracker
                .pages
                .get(&0x9000)
                .is_some_and(PageRecord::is_writing)
        );
        assert_eq!(tracker.prepare_code_read(0x9000, 0x9010), 1);
        assert!(
            tracker
                .pages
                .get(&0x9000)
                .is_some_and(PageRecord::is_write_protected)
        );
        assert!(tracker.tracks_write(0x9008));
    }

    #[test]
    fn one_block_with_overlapping_ranges_counts_page_once() {
        let mut tracker = SmcTracker::new(mock_platform());
        let frontend = TestFrontend {
            perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
        };
        tracker.register_block(
            &frontend,
            0x4000,
            &[
                GuestRange {
                    start: 0x4000,
                    end: 0x4010,
                },
                GuestRange {
                    start: 0x4100,
                    end: 0x4110,
                },
            ],
        );

        let rec = tracker.pages.get(&0x4000);
        assert!(rec.is_some_and(|r| r.is_write_protected() && r.block_count() == 1));
        assert_eq!(
            tracker.write_fault_ranges(0x4008),
            vec![
                GuestRange {
                    start: 0x4000,
                    end: 0x4010,
                },
                GuestRange {
                    start: 0x4100,
                    end: 0x4110,
                },
            ]
        );
        assert_eq!(
            tracker.write_fault_ranges(0x4080),
            vec![
                GuestRange {
                    start: 0x4000,
                    end: 0x4010,
                },
                GuestRange {
                    start: 0x4100,
                    end: 0x4110,
                },
            ]
        );

        tracker.unregister_block(0x4000);
        assert!(tracker.pages.is_empty());
    }

    #[test]
    fn write_fault_on_alias_invalidates_executable_source() {
        let mut tracker = SmcTracker::new(mock_platform());
        tracker.register_block(
            &AliasFrontend,
            0x4000,
            &[GuestRange {
                start: 0x4000,
                end: 0x4010,
            }],
        );

        assert!(
            tracker
                .pages
                .get(&0x4000)
                .is_some_and(|r| !r.is_write_protected())
        );
        assert!(
            tracker
                .pages
                .get(&0x9000)
                .is_some_and(PageRecord::is_write_protected)
        );
        let result = tracker.handle_write_fault(0x9008);
        assert_eq!(
            result,
            SmcFaultResult::Handled {
                invalidate: vec![GuestRange {
                    start: 0x4000,
                    end: 0x4010,
                }],
            }
        );
    }

    #[test]
    fn alias_page_keeps_write_permissions_after_later_rx_registration() {
        let mut tracker = SmcTracker::new(mock_platform());
        tracker.register_block(
            &AliasFrontend,
            0x4000,
            &[GuestRange {
                start: 0x4000,
                end: 0x4010,
            }],
        );
        tracker.register_block(
            &TestFrontend {
                perms: MemoryPerms::READ | MemoryPerms::EXEC,
            },
            0x9000,
            &[GuestRange {
                start: 0x9000,
                end: 0x9010,
            }],
        );

        let rec = tracker.pages.get(&0x9000);
        assert!(rec.is_some_and(|r| r.perms.contains(MemoryPerms::WRITE)));
        assert!(rec.is_some_and(|r| r.perms.contains(MemoryPerms::EXEC)));
        assert!(matches!(
            tracker.handle_write_fault(0x9008),
            SmcFaultResult::Handled { .. }
        ));
    }

    #[test]
    fn write_fault_handled() {
        let mut tracker = SmcTracker::new(mock_platform());
        register_range(
            &mut tracker,
            &TestFrontend {
                perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
            },
            0x1000,
            0x1010,
        );

        let result = tracker.handle_write_fault(0x1008);
        assert!(matches!(result, SmcFaultResult::Handled { .. }));
        assert!(
            tracker
                .pages
                .get(&0x1000)
                .is_some_and(PageRecord::is_writing)
        );
    }

    #[test]
    fn write_fault_ranges_do_not_unprotect() {
        let mut tracker = SmcTracker::new(mock_platform());
        register_range(
            &mut tracker,
            &TestFrontend {
                perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
            },
            0x1000,
            0x1010,
        );

        let ranges = tracker.write_fault_ranges(0x1008);
        assert_eq!(
            ranges,
            vec![GuestRange {
                start: 0x1000,
                end: 0x1010,
            }]
        );
        assert!(
            tracker
                .pages
                .get(&0x1000)
                .is_some_and(PageRecord::is_write_protected)
        );
    }

    #[test]
    fn write_fault_invalidates_all_code_on_open_page() {
        let mut tracker = SmcTracker::new(mock_platform());
        register_range(
            &mut tracker,
            &TestFrontend {
                perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
            },
            0x1000,
            0x1010,
        );

        assert_eq!(
            tracker.write_fault_ranges(0x1080),
            vec![GuestRange {
                start: 0x1000,
                end: 0x1010,
            }]
        );
    }

    #[test]
    fn write_fault_invalidates_later_ranges_on_page() {
        let mut tracker = SmcTracker::new(mock_platform());
        register_range(
            &mut tracker,
            &TestFrontend {
                perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
            },
            0x1000,
            0x1010,
        );
        register_range(
            &mut tracker,
            &TestFrontend {
                perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
            },
            0x1080,
            0x1090,
        );

        assert_eq!(
            tracker.write_fault_ranges(0x1070),
            vec![
                GuestRange {
                    start: 0x1000,
                    end: 0x1010,
                },
                GuestRange {
                    start: 0x1080,
                    end: 0x1090,
                },
            ]
        );
    }

    #[test]
    fn write_fault_untracked_page() {
        let mut tracker = SmcTracker::new(mock_platform());
        let result = tracker.handle_write_fault(0x5000);
        assert_eq!(result, SmcFaultResult::NotTracked);
    }

    #[test]
    fn write_fault_already_unprotected() {
        let mut tracker = SmcTracker::new(mock_platform());
        register_range(
            &mut tracker,
            &TestFrontend {
                perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
            },
            0x1000,
            0x1010,
        );
        tracker.handle_write_fault(0x1008);

        let result = tracker.handle_write_fault(0x1008);
        assert!(matches!(result, SmcFaultResult::Handled { .. }));
    }

    #[test]
    fn code_read_reprotects_page_and_tracks_next_write() {
        let mut tracker = SmcTracker::new(mock_platform());
        register_range(
            &mut tracker,
            &TestFrontend {
                perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
            },
            0x1000,
            0x1010,
        );

        assert!(matches!(
            tracker.handle_write_fault(0x1008),
            SmcFaultResult::Handled { .. }
        ));
        assert_eq!(tracker.prepare_code_read(0x1000, 0x1010), 1);
        assert!(
            tracker
                .pages
                .get(&0x1000)
                .is_some_and(PageRecord::is_write_protected)
        );
        assert!(matches!(
            tracker.handle_write_fault(0x1008),
            SmcFaultResult::Handled { .. }
        ));
    }

    #[test]
    fn guest_page_targets_host_page_directly() {
        static LAST_PROTECT_ADDR: AtomicUsize = AtomicUsize::new(0);
        static LAST_PROTECT_LEN: AtomicUsize = AtomicUsize::new(0);

        fn record_protect(
            addr: usize,
            len: usize,
            _perms: MemoryPerms,
        ) -> Option<SmcPageProtection> {
            LAST_PROTECT_ADDR.store(addr, Ordering::Relaxed);
            LAST_PROTECT_LEN.store(len, Ordering::Relaxed);
            Some(SmcPageProtection::default())
        }

        let mut tracker = SmcTracker::new(SmcPlatform {
            page_size: mock_page_size,
            protect_page: record_protect,
            restore_page: mock_restore,
        });

        register_range(
            &mut tracker,
            &TestFrontend {
                perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
            },
            0x2000,
            0x2010,
        );

        assert_eq!(
            (
                LAST_PROTECT_ADDR.load(Ordering::Relaxed),
                LAST_PROTECT_LEN.load(Ordering::Relaxed)
            ),
            (0x2000_usize, 4096)
        );
    }

    #[test]
    fn write_fault_on_rx_page_is_not_tracked() {
        let mut tracker = SmcTracker::new(mock_platform());
        register_range(
            &mut tracker,
            &TestFrontend {
                perms: MemoryPerms::READ | MemoryPerms::EXEC,
            },
            0x1000,
            0x1010,
        );

        assert_eq!(
            tracker.handle_write_fault(0x1008),
            SmcFaultResult::NotTracked
        );
    }

    #[test]
    fn code_read_stabilizes_only_the_affected_page() {
        let mut tracker = SmcTracker::new(mock_platform());
        register_range(
            &mut tracker,
            &TestFrontend {
                perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
            },
            0x1000,
            0x1010,
        );
        assert!(matches!(
            tracker.handle_write_fault(0x1008),
            SmcFaultResult::Handled { .. }
        ));

        assert_eq!(tracker.prepare_code_read(0x2000, 0x2010), 0);
        assert!(
            tracker
                .pages
                .get(&0x1000)
                .is_some_and(PageRecord::is_writing)
        );
        assert_eq!(tracker.prepare_code_read(0x1080, 0x1090), 1);
        assert!(
            tracker
                .pages
                .get(&0x1000)
                .is_some_and(PageRecord::is_write_protected)
        );
    }

    #[test]
    fn code_read_stabilizes_a_retired_write_alias() {
        let mut tracker = SmcTracker::new(mock_platform());
        tracker.register_block(
            &AliasFrontend,
            0x4000,
            &[GuestRange {
                start: 0x4000,
                end: 0x4010,
            }],
        );
        assert!(matches!(
            tracker.handle_write_fault(0x9008),
            SmcFaultResult::Handled { .. }
        ));
        tracker.unregister_block(0x4000);

        assert_eq!(tracker.prepare_code_read(0x5000, 0x5010), 0);
        assert_eq!(tracker.prepare_code_read(0x4000, 0x4010), 1);
        assert!(
            tracker
                .pages
                .get(&0x9000)
                .is_some_and(PageRecord::is_write_protected)
        );

        tracker.register_block(
            &AliasFrontend,
            0x5000,
            &[GuestRange {
                start: 0x4000,
                end: 0x4010,
            }],
        );
        tracker.unregister_block(0x5000);
        assert!(tracker.pages.is_empty());
        assert!(tracker.tracked_pages_by_code_page.is_empty());
    }

    #[test]
    fn pending_code_write_tracks_instruction_retry() {
        let pending = PendingCodeWrite::default();

        assert!(!pending.requires_instruction_retry());
        pending.request_instruction_retry();
        assert!(pending.requires_instruction_retry());
        pending.complete_instruction_retry();
        assert!(!pending.requires_instruction_retry());
    }

    #[test]
    fn range_invalidation_forgets_a_retired_write_alias() {
        let mut tracker = SmcTracker::new(mock_platform());
        tracker.register_block(
            &AliasFrontend,
            0x4000,
            &[GuestRange {
                start: 0x4000,
                end: 0x4010,
            }],
        );
        assert!(matches!(
            tracker.handle_write_fault(0x9008),
            SmcFaultResult::Handled { .. }
        ));
        tracker.unregister_block(0x4000);

        assert_eq!(tracker.forget_code_range(0x4000, 0x4010), 1);
        assert!(!tracker.tracks_write(0x9008));
    }

    #[test]
    fn range_invalidation_larger_than_the_tracker_walks_its_entries() {
        let retired_alias = || {
            let mut tracker = SmcTracker::new(mock_platform());
            tracker.register_block(
                &AliasFrontend,
                0x4000,
                &[GuestRange {
                    start: 0x4000,
                    end: 0x4010,
                }],
            );
            assert!(matches!(
                tracker.handle_write_fault(0x9008),
                SmcFaultResult::Handled { .. }
            ));
            tracker.unregister_block(0x4000);
            tracker
        };

        // Each range spans far more pages than the tracker has entries.
        let mut tracker = retired_alias();
        assert_eq!(tracker.forget_code_range(0xa000, 1 << 40), 0);
        assert!(tracker.tracks_write(0x9008));
        assert_eq!(tracker.forget_code_range(0x1000, 0x5000), 1);
        assert!(!tracker.tracks_write(0x9008));

        let mut tracker = retired_alias();
        assert_eq!(tracker.forget_code_range(0x5000, 1 << 40), 1);
        assert!(!tracker.tracks_write(0x9008));
    }

    #[test]
    fn clear_forgets_a_retired_writing_page() {
        let mut tracker = SmcTracker::new(mock_platform());
        register_range(
            &mut tracker,
            &TestFrontend {
                perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
            },
            0x1000,
            0x1010,
        );
        assert!(matches!(
            tracker.handle_write_fault(0x1008),
            SmcFaultResult::Handled { .. }
        ));
        tracker.unregister_block(0x1000);

        assert_eq!(tracker.clear(), 1);
        assert!(!tracker.tracks_write(0x1008));
    }

    #[test]
    fn locked_smc_tracker_atomic_counts_track_all_transitions_and_unwind() {
        extern crate std;
        static PANIC_PROTECT: AtomicBool = AtomicBool::new(false);

        fn check_protect(
            _addr: usize,
            _len: usize,
            _perms: MemoryPerms,
        ) -> Option<SmcPageProtection> {
            if PANIC_PROTECT.load(Ordering::Relaxed) {
                panic!("simulated protect panic");
            }
            Some(SmcPageProtection::default())
        }

        let locked = LockedSmcTracker::new(SmcTracker::new(SmcPlatform {
            page_size: mock_page_size,
            protect_page: check_protect,
            restore_page: mock_restore,
        }));
        assert!(locked.is_all_stable());
        assert!(!locked.has_writing_pages());

        let ro_frontend = TestFrontend {
            perms: MemoryPerms::READ | MemoryPerms::EXEC,
        };
        locked.register_block(
            &ro_frontend,
            0x1000,
            &[GuestRange {
                start: 0x1000,
                end: 0x1010,
            }],
        );
        assert!(locked.is_all_stable());

        let rw_frontend = TestFrontend {
            perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
        };
        locked.register_block(
            &rw_frontend,
            0x2000,
            &[GuestRange {
                start: 0x2000,
                end: 0x2010,
            }],
        );
        assert!(locked.is_all_stable());

        {
            let mut guard = locked.lock_for_write_fault();
            assert!(!locked.is_all_stable());
            assert!(locked.has_writing_pages());
            assert!(guard.open_write_page(
                0x2008,
                &[GuestRange {
                    start: 0x2000,
                    end: 0x2010,
                }],
            ));
        }
        assert!(!locked.is_all_stable());
        assert!(locked.has_writing_pages());

        assert_eq!(locked.lock().prepare_code_read(0x2000, 0x2010), 1);
        assert!(locked.is_all_stable());
        assert!(!locked.has_writing_pages());

        {
            let mut guard = locked.lock_for_guarded();
            assert!(!locked.is_all_stable());
            assert!(guard.guard_code_page(
                0x1004,
                &[GuestRange {
                    start: 0x1000,
                    end: 0x1010,
                }],
            ));
        }
        assert!(!locked.is_all_stable());
        assert!(!locked.has_writing_pages());

        assert_eq!(locked.lock().clear(), 2);
        assert!(locked.is_all_stable());

        PANIC_PROTECT.store(true, Ordering::Relaxed);
        let unwind_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            locked.register_block(
                &rw_frontend,
                0x3000,
                &[GuestRange {
                    start: 0x3000,
                    end: 0x3010,
                }],
            );
        }));
        PANIC_PROTECT.store(false, Ordering::Relaxed);
        assert!(unwind_result.is_err());
        assert!(locked.has_writing_pages());
        assert_eq!(locked.lock().prepare_code_read(0x3000, 0x3010), 1);
        assert!(locked.is_all_stable());
    }

    #[test]
    fn begin_memory_protect_restores_and_pins_until_end_memory_protect() {
        static PROTECT_CALLS: AtomicUsize = AtomicUsize::new(0);
        static RESTORE_CALLS: AtomicUsize = AtomicUsize::new(0);

        fn count_protect(
            _addr: usize,
            _len: usize,
            _perms: MemoryPerms,
        ) -> Option<SmcPageProtection> {
            PROTECT_CALLS.fetch_add(1, Ordering::Relaxed);
            Some(SmcPageProtection::default())
        }

        fn count_restore(_addr: usize, _len: usize, _perms: SmcPageProtection) -> bool {
            RESTORE_CALLS.fetch_add(1, Ordering::Relaxed);
            true
        }

        PROTECT_CALLS.store(0, Ordering::Relaxed);
        RESTORE_CALLS.store(0, Ordering::Relaxed);

        let mut tracker = SmcTracker::new(SmcPlatform {
            page_size: mock_page_size,
            protect_page: count_protect,
            restore_page: count_restore,
        });
        let rwx = TestFrontend {
            perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
        };
        register_range(&mut tracker, &rwx, 0x1000, 0x1010);
        assert_eq!(PROTECT_CALLS.load(Ordering::Relaxed), 1);
        assert!(tracker.is_write_guarded(0x1008));
        assert!(tracker.tracks_writable_code_in_range(0x0fff, 0x1001));
        assert!(!tracker.tracks_writable_code_in_range(0x2000, 0x5000));

        let prep = tracker.begin_memory_protect(0x1000, 0x1010);
        assert_eq!(
            prep,
            MemoryProtectPrep {
                pinned: true,
                restored: true,
            }
        );
        assert_eq!(RESTORE_CALLS.load(Ordering::Relaxed), 1);
        assert!(!tracker.is_write_guarded(0x1008));
        assert!(tracker.tracks_writable_code_in_range(0x1008, 0x1010));

        assert_eq!(tracker.prepare_code_read(0x1000, 0x1010), 0);
        register_range(&mut tracker, &rwx, 0x1020, 0x1030);
        assert_eq!(PROTECT_CALLS.load(Ordering::Relaxed), 1);
        assert!(!tracker.is_write_guarded(0x1008));

        tracker.unregister_block(0x1000);
        tracker.unregister_block(0x1020);
        assert_eq!(tracker.forget_code_range(0x1000, 0x1030), 0);

        tracker.end_memory_protect(0x1000, 0x1010, true);
        assert!(!tracker.tracks_write(0x1008));
        assert!(!tracker.tracks_writable_code_in_range(0x1008, 0x1010));
        assert!(tracker.requires_code_validation(0x1008));
        assert_eq!(tracker.prepare_code_read(0x1000, 0x1010), 0);
        assert_eq!(PROTECT_CALLS.load(Ordering::Relaxed), 1);

        assert_eq!(tracker.forget_code_range(0x1000, 0x1030), 1);
        assert_eq!(RESTORE_CALLS.load(Ordering::Relaxed), 1);
        assert!(!tracker.requires_code_validation(0x1008));
    }

    #[test]
    fn end_memory_protect_failure_unpins_and_allows_reprotect() {
        let mut tracker = SmcTracker::new(mock_platform());
        let rwx = TestFrontend {
            perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
        };
        register_range(&mut tracker, &rwx, 0x2000, 0x2010);
        assert!(tracker.is_write_guarded(0x2004));

        let prep = tracker.begin_memory_protect(0x2000, 0x2010);
        assert!(prep.pinned && prep.restored);
        assert_eq!(tracker.prepare_code_read(0x2000, 0x2010), 0);

        tracker.end_memory_protect(0x2000, 0x2010, false);
        assert!(tracker.tracks_write(0x2004));
        assert_eq!(tracker.prepare_code_read(0x2000, 0x2010), 1);
        assert!(tracker.is_write_guarded(0x2004));
    }

    #[test]
    fn nested_memory_protect_refcounts_pending_protects() {
        let mut tracker = SmcTracker::new(mock_platform());
        let rwx = TestFrontend {
            perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
        };
        register_range(&mut tracker, &rwx, 0x3000, 0x3010);

        let first = tracker.begin_memory_protect(0x3000, 0x3010);
        assert_eq!(
            first,
            MemoryProtectPrep {
                pinned: true,
                restored: true,
            }
        );
        let second = tracker.begin_memory_protect(0x3000, 0x3010);
        assert_eq!(
            second,
            MemoryProtectPrep {
                pinned: true,
                restored: false,
            }
        );

        tracker.end_memory_protect(0x3000, 0x3010, false);
        assert_eq!(tracker.prepare_code_read(0x3000, 0x3010), 0);

        tracker.end_memory_protect(0x3000, 0x3010, false);
        assert_eq!(tracker.prepare_code_read(0x3000, 0x3010), 1);
        assert!(tracker.is_write_guarded(0x3004));
    }

    #[test]
    fn is_write_guarded_reflects_stable_writable_state_only() {
        let mut tracker = SmcTracker::new(mock_platform());
        let rx = TestFrontend {
            perms: MemoryPerms::READ | MemoryPerms::EXEC,
        };
        register_range(&mut tracker, &rx, 0x4000, 0x4010);
        assert!(!tracker.is_write_guarded(0x4004));
        let prep = tracker.begin_memory_protect(0x4000, 0x4010);
        assert!(prep.pinned && !prep.restored);
        tracker.end_memory_protect(0x4000, 0x4010, false);

        let rwx = TestFrontend {
            perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
        };
        register_range(&mut tracker, &rwx, 0x5000, 0x5010);
        assert!(tracker.is_write_guarded(0x5004));

        assert!(matches!(
            tracker.handle_write_fault(0x5004),
            SmcFaultResult::Handled { .. }
        ));
        assert!(!tracker.is_write_guarded(0x5004));

        assert_eq!(tracker.prepare_code_read(0x5000, 0x5010), 1);
        assert!(tracker.is_write_guarded(0x5004));
    }

    #[test]
    fn protection_query_splits_at_logical_boundaries_and_retains_failed_restore() {
        fn protect(_: usize, _: usize, _: MemoryPerms) -> Option<SmcPageProtection> {
            Some(SmcPageProtection {
                original: 0x280,
                guarded: 0x220,
            })
        }
        fn restore(_: usize, _: usize, protection: SmcPageProtection) -> bool {
            assert_eq!(protection.original, 0x280);
            false
        }
        let mut tracker = SmcTracker::new(SmcPlatform {
            page_size: mock_page_size,
            protect_page: protect,
            restore_page: restore,
        });
        let frontend = TestFrontend {
            perms: MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC,
        };
        register_range(&mut tracker, &frontend, 0x2000, 0x2010);
        assert_eq!(
            tracker.guest_protection_run(0x1000, 0x4000, 0x220),
            (0x220, 0x2000)
        );
        assert_eq!(
            tracker.guest_protection_run(0x2000, 0x4000, 0x220),
            (0x280, 0x3000)
        );
        let prep = tracker.begin_memory_protect(0x2000, 0x2010);
        assert!(prep.pinned && !prep.restored);
        tracker.end_memory_protect(0x2000, 0x2010, false);
        assert!(tracker.is_write_guarded(0x2000));
    }
}
