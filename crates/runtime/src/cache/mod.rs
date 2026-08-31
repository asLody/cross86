use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

#[cfg(test)]
extern crate std;

#[cfg(test)]
use core::cmp::Ordering;

use hashbrown::HashMap;
use spin::RwLock;

use crate::backend::{CacheDomain, ExecutableRange};
use crate::block::{CompiledBlock, CompiledUnit, GuestRange};
use crate::sync::{SpinMutex, SpinMutexGuard};

mod gate;

use gate::{CacheInvalidationLock, CacheReadGuard};

const DEFAULT_SHARD_COUNT: usize = 64;
const COMPILE_GATE_COUNT: usize = 1024;
const UNIT_ORDER_COMPACT_MIN: usize = 4096;
const COVER_PAGE_SIZE: u64 = 1_u64 << COVER_PAGE_SHIFT;
const COVER_PAGE_SHIFT: u32 = 12;
const INTERIOR_REGION_SHIFT: u32 = 21;
const INTERIOR_REGION_TAG: u64 = 1 << 63;

const _: () = assert!(COMPILE_GATE_COUNT.is_power_of_two());

#[derive(Debug)]
#[repr(align(64))]
struct CompileGate {
    lock: SpinMutex<()>,
    sequence: AtomicUsize,
}

impl CompileGate {
    #[inline]
    const fn new() -> Self {
        Self {
            lock: SpinMutex::new(()),
            sequence: AtomicUsize::new(0),
        }
    }
}

pub(crate) struct CompileGateGuard<'a> {
    _guard: SpinMutexGuard<'a, ()>,
    sequence: &'a AtomicUsize,
}

impl Drop for CompileGateGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.sequence.fetch_add(1, AtomicOrdering::Release);
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Default)]
pub struct CacheKey {
    pub guest_rip: u64,
    pub domain: CacheDomain,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum EntryCompilePressure {
    None,
    Overlap,
    Fragmented,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct CacheStamp(usize);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CacheConfig {
    pub shard_count: usize,
}

impl Default for CacheConfig {
    #[inline]
    fn default() -> Self {
        Self {
            shard_count: DEFAULT_SHARD_COUNT,
        }
    }
}

impl CacheConfig {
    #[must_use]
    #[inline]
    pub(crate) const fn effective_shard_count(self) -> usize {
        effective_shard_count(self.shard_count)
    }
}

impl CacheKey {
    #[must_use]
    #[inline]
    pub(crate) const fn shard_hash(self) -> usize {
        key_hash(self)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CachedEntrypoint {
    pub block: CompiledBlock,
    pub unit_guest_start: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CachedUnit {
    pub domain: CacheDomain,
    pub unit: CompiledUnit,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct UnitRecord {
    unit: CompiledUnit,
    domain: CacheDomain,
    publication: u64,
}

#[derive(Debug, Default)]
struct UnitOrder {
    next_publication: u64,
    entries: VecDeque<(CacheKey, u64)>,
}

impl UnitRecord {
    #[must_use]
    #[inline]
    fn into_cached(self) -> CachedUnit {
        CachedUnit {
            domain: self.domain,
            unit: self.unit,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct CoverRecord {
    start: u64,
    end: u64,
    domain: CacheDomain,
    unit_guest_start: u64,
    primary: CompiledBlock,
}

#[derive(Debug, Default)]
struct CacheShard {
    entries: HashMap<CacheKey, CachedEntries>,
}

#[derive(Debug)]
enum CachedEntries {
    One(CachedEntrypoint),
    Multiple(Vec<CachedEntrypoint>),
}

impl CachedEntries {
    #[inline]
    fn as_slice(&self) -> &[CachedEntrypoint] {
        match self {
            Self::One(entry) => core::slice::from_ref(entry),
            Self::Multiple(entries) => entries,
        }
    }

    fn push(&mut self, entry: CachedEntrypoint) {
        match self {
            Self::One(first) => {
                let first = *first;
                let mut entries = Vec::with_capacity(2);
                entries.push(first);
                entries.push(entry);
                *self = Self::Multiple(entries);
            }
            Self::Multiple(entries) => entries.push(entry),
        }
    }

    fn remove_unit(&mut self, unit_guest_start: u64) -> bool {
        match self {
            Self::One(entry) => entry.unit_guest_start == unit_guest_start,
            Self::Multiple(entries) => {
                entries.retain(|entry| entry.unit_guest_start != unit_guest_start);
                match entries.as_slice() {
                    [] => true,
                    [entry] => {
                        *self = Self::One(*entry);
                        false
                    }
                    _ => false,
                }
            }
        }
    }
}

#[repr(align(64))]
#[derive(Debug)]
struct CacheShardSlot {
    lock: RwLock<CacheShard>,
    version: AtomicUsize,
}

impl Default for CacheShardSlot {
    fn default() -> Self {
        Self {
            lock: RwLock::new(CacheShard::default()),
            version: AtomicUsize::new(0),
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct PublishUnitResult {
    pub primary: CachedEntrypoint,
    pub inserted: bool,
    pub(crate) stamp: CacheStamp,
}

#[derive(Debug)]
pub struct BlockCache {
    invalidation_lock: CacheInvalidationLock,
    publish_lock: SpinMutex<()>,
    compile_gates: Box<[CompileGate]>,
    shards: Vec<CacheShardSlot>,
    shard_mask: usize,
    track_unit_order: bool,
    units: SpinMutex<HashMap<CacheKey, UnitRecord>>,
    unit_order: SpinMutex<UnitOrder>,
    cover_pages: SpinMutex<HashMap<u64, Vec<CoverRecord>>>,
}

pub(crate) struct LinkSnapshot<'a> {
    cache: &'a BlockCache,
    _guard: CacheReadGuard<'a>,
}

impl LinkSnapshot<'_> {
    #[must_use]
    #[inline]
    pub(crate) fn lookup_direct_link_target(&self, key: CacheKey) -> Option<CachedEntrypoint> {
        self.cache.lookup_direct_link_target(key)
    }
}

impl BlockCache {
    #[must_use]
    #[inline]
    pub fn new(config: CacheConfig) -> Self {
        Self::new_with_unit_order(config, true)
    }

    #[must_use]
    pub(crate) fn new_with_unit_order(config: CacheConfig, track_unit_order: bool) -> Self {
        let shard_count = config.effective_shard_count();
        let shards = (0..shard_count)
            .map(|_| CacheShardSlot::default())
            .collect();
        let compile_gates = (0..COMPILE_GATE_COUNT)
            .map(|_| CompileGate::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            invalidation_lock: CacheInvalidationLock::default(),
            publish_lock: SpinMutex::new(()),
            compile_gates,
            shards,
            shard_mask: shard_count - 1,
            track_unit_order,
            units: SpinMutex::new(HashMap::new()),
            unit_order: SpinMutex::new(UnitOrder::default()),
            cover_pages: SpinMutex::new(HashMap::new()),
        }
    }

    #[must_use]
    #[inline]
    pub(crate) fn read_guard(&self) -> CacheReadGuard<'_> {
        self.invalidation_lock.read()
    }

    #[must_use]
    #[inline]
    pub(crate) fn generation(&self) -> usize {
        self.invalidation_lock.generation()
    }

    /// Serializes compilation of the same cache key while allowing unrelated
    /// misses to compile concurrently. The sequence records completed holders,
    /// so callers only repeat a cache lookup when another resolver intervened.
    #[must_use]
    #[inline]
    pub(crate) fn compile_sequence(&self, key: CacheKey) -> usize {
        self.compile_gate(key)
            .sequence
            .load(AtomicOrdering::Acquire)
    }

    #[must_use]
    #[inline]
    pub(crate) fn compile_guard(&self, key: CacheKey) -> CompileGateGuard<'_> {
        let gate = self.compile_gate(key);
        CompileGateGuard {
            _guard: gate.lock.lock(),
            sequence: &gate.sequence,
        }
    }

    #[must_use]
    #[inline]
    pub(crate) fn unit_count(&self) -> usize {
        self.units.lock().len()
    }

    #[must_use]
    pub(crate) fn link_snapshot(&self) -> LinkSnapshot<'_> {
        LinkSnapshot {
            cache: self,
            _guard: self.invalidation_lock.read(),
        }
    }

    #[must_use]
    #[inline]
    pub fn lookup(&self, key: CacheKey) -> Option<CachedEntrypoint> {
        self.lookup_stamped(key).0
    }

    #[must_use]
    pub(crate) fn lookup_stamped(&self, key: CacheKey) -> (Option<CachedEntrypoint>, CacheStamp) {
        let slot = &self.shards[self.shard_index(key)];
        let shard = slot.lock.read();
        let entry = shard
            .entries
            .get(&key)
            .and_then(|entries| preferred_lookup_entry(key, entries.as_slice()));
        let stamp = CacheStamp(slot.version.load(AtomicOrdering::Relaxed));
        (entry, stamp)
    }

    #[must_use]
    #[inline]
    pub(crate) fn stamp_is_current(&self, key: CacheKey, stamp: CacheStamp) -> bool {
        self.shards[self.shard_index(key)]
            .version
            .load(AtomicOrdering::Acquire)
            == stamp.0
    }

    #[must_use]
    pub fn lookup_direct_link_target(&self, key: CacheKey) -> Option<CachedEntrypoint> {
        self.lookup_direct_link_target_stamped(key).0
    }

    #[must_use]
    pub(crate) fn lookup_direct_link_target_stamped(
        &self,
        key: CacheKey,
    ) -> (Option<CachedEntrypoint>, CacheStamp) {
        let slot = &self.shards[self.shard_index(key)];
        let shard = slot.lock.read();
        let entry = shard
            .entries
            .get(&key)
            .and_then(|entries| preferred_direct_link_entry(key, entries.as_slice()));
        let stamp = CacheStamp(slot.version.load(AtomicOrdering::Relaxed));
        (entry, stamp)
    }

    #[must_use]
    pub(crate) fn lookup_with_direct_link_target(
        &self,
        key: CacheKey,
    ) -> (Option<CachedEntrypoint>, Option<CachedEntrypoint>) {
        let shard = self.shards[self.shard_index(key)].lock.read();
        shard.entries.get(&key).map_or((None, None), |entries| {
            preferred_entries(key, entries.as_slice())
        })
    }

    pub(crate) fn lookup_preferred_existing_candidate(
        &self,
        domain: CacheDomain,
        guest_start: u64,
        guest_end: u64,
        primary_entry_count: usize,
        instruction_count: u16,
        cut_at_budget: bool,
    ) -> Option<CachedEntrypoint> {
        let key = CacheKey {
            guest_rip: guest_start,
            domain,
        };

        // Existing candidates are rare. Avoid serializing every completed
        // compilation on publish_lock when this shard has no matching entry.
        // A concurrent publication after this miss is harmless: final
        // publication performs the authoritative preference check.
        self.lookup(key)?;

        let _publish = self.publish_lock.lock();
        let existing_primary = self.lookup_locked(key)?;
        if existing_primary.unit_guest_start != guest_start {
            return None;
        }

        let units = self.units.lock();
        let existing_key = CacheKey {
            guest_rip: existing_primary.unit_guest_start,
            domain,
        };
        let existing = &units.get(&existing_key)?.unit;
        let existing_entry_count = existing.entry_blocks().len();
        if primary_entry_count != existing_entry_count {
            return (primary_entry_count <= existing_entry_count).then_some(existing_primary);
        }
        (!candidate_entry_is_preferred_over(
            guest_start,
            guest_end,
            instruction_count,
            cut_at_budget,
            existing.primary_block(),
        ))
        .then_some(existing_primary)
    }

    #[cfg(test)]
    #[must_use]
    pub fn publish_unit(
        &self,
        domain: CacheDomain,
        unit: CompiledUnit,
    ) -> (PublishUnitResult, Vec<CachedUnit>) {
        self.publish_unit_with(domain, unit, |_| {}, |_| {})
    }

    pub(crate) fn publish_unit_with(
        &self,
        domain: CacheDomain,
        unit: CompiledUnit,
        on_retire: impl FnMut(&CachedUnit),
        before_visible: impl FnMut(&CompiledUnit),
    ) -> (PublishUnitResult, Vec<CachedUnit>) {
        self.publish_unit_inner(domain, unit, None, on_retire, before_visible)
            .unwrap_or_else(|| unreachable!("unconditional publication cannot be invalidated"))
    }

    pub(crate) fn publish_unit_with_generation(
        &self,
        domain: CacheDomain,
        unit: CompiledUnit,
        generation: usize,
        on_retire: impl FnMut(&CachedUnit),
        before_visible: impl FnMut(&CompiledUnit),
    ) -> Option<(PublishUnitResult, Vec<CachedUnit>)> {
        self.publish_unit_inner(domain, unit, Some(generation), on_retire, before_visible)
    }

    fn publish_unit_inner(
        &self,
        domain: CacheDomain,
        unit: CompiledUnit,
        generation: Option<usize>,
        mut on_retire: impl FnMut(&CachedUnit),
        mut before_visible: impl FnMut(&CompiledUnit),
    ) -> Option<(PublishUnitResult, Vec<CachedUnit>)> {
        let _publish = self.publish_lock.lock();
        if generation.is_some_and(|generation| self.generation() != generation) {
            return None;
        }
        let primary_key = CacheKey {
            guest_rip: unit.guest_start(),
            domain,
        };

        let mut units = self.units.lock();
        let (existing_primary, existing_stamp) = self.lookup_stamped(primary_key);
        if let Some(existing_primary) = existing_primary
            && existing_primary.unit_guest_start == unit.guest_start()
        {
            let existing_unit_key = CacheKey {
                guest_rip: existing_primary.unit_guest_start,
                domain,
            };
            if let Some(existing_unit) = units.get(&existing_unit_key) {
                if !unit.is_preferred_over(&existing_unit.unit) {
                    return Some((
                        PublishUnitResult {
                            primary: existing_primary,
                            inserted: false,
                            stamp: existing_stamp,
                        },
                        Vec::new(),
                    ));
                }
            }
        }

        let new_unit_guest_start = unit.guest_start();
        let new_unit_key = primary_key;
        let unit_entries = unit.primary_entries();
        let single_new_entry = (unit_entries.len() == 1).then_some(unit_entries[0]);
        let new_entries = if single_new_entry.is_some() {
            Vec::new()
        } else {
            unit_entries.to_vec()
        };
        let mut retired_starts = Vec::<CacheKey>::new();
        if units.contains_key(&new_unit_key) {
            retired_starts.push(new_unit_key);
        }

        let consider_new_entry = |new_entry: CompiledBlock, retired_keys: &mut Vec<CacheKey>| {
            let key = CacheKey {
                guest_rip: new_entry.guest_start,
                domain,
            };
            let shard = self.shards[self.shard_index(key)].lock.read();
            let Some(entries) = shard.entries.get(&key) else {
                return;
            };
            for existing in entries.as_slice() {
                let existing_unit_key = CacheKey {
                    guest_rip: existing.unit_guest_start,
                    domain,
                };
                if existing_unit_key == new_unit_key || retired_keys.contains(&existing_unit_key) {
                    continue;
                }
                let existing_is_standalone = units
                    .get(&existing_unit_key)
                    .is_some_and(|record| record.unit.primary_entries().len() == 1);
                if existing_is_standalone
                    && new_unit_guest_start <= existing.unit_guest_start
                    && new_entry.is_preferred_entry_over(existing.block)
                {
                    retired_keys.push(existing_unit_key);
                }
            }
        };
        if let Some(entry) = single_new_entry {
            consider_new_entry(entry, &mut retired_starts);
        } else {
            for &entry in &new_entries {
                consider_new_entry(entry, &mut retired_starts);
            }
        }

        let mut retired_units = Vec::new();
        for unit_key in retired_starts {
            if let Some(retired) = self.remove_unit_locked(&mut units, unit_key) {
                retired_units.push(retired);
            }
        }
        let primary = CachedEntrypoint {
            block: unit.primary_block(),
            unit_guest_start: unit.guest_start(),
        };
        let unit_guest_start = unit.guest_start();
        let unit_key = primary_key;
        let entries = new_entries;
        drop(units);

        before_visible(&unit);

        for retired in &retired_units {
            on_retire(retired);
        }

        let mut order = self.track_unit_order.then(|| self.unit_order.lock());
        let publication = order.as_mut().map_or(0, |order| {
            let publication = order.next_publication;
            order.next_publication = order.next_publication.wrapping_add(1);
            publication
        });
        let mut units = self.units.lock();
        units.insert(
            unit_key,
            UnitRecord {
                unit,
                domain,
                publication,
            },
        );
        if let Some(order) = order.as_mut() {
            order.entries.push_back((unit_key, publication));
            if order.entries.len() >= UNIT_ORDER_COMPACT_MIN
                && order.entries.len() > units.len().saturating_mul(2)
            {
                order.entries.retain(|(key, publication)| {
                    units
                        .get(key)
                        .is_some_and(|record| record.publication == *publication)
                });
            }
        }
        let Some(record) = units.get(&unit_key) else {
            unreachable!("published unit record must exist");
        };
        self.insert_cover_records_for_unit(domain, &record.unit);
        drop(units);
        drop(order);

        let publish_entry = |entry: CompiledBlock| {
            let key = CacheKey {
                guest_rip: entry.guest_start,
                domain,
            };
            let slot = &self.shards[self.shard_index(key)];
            let mut shard = slot.lock.write();
            let cached = CachedEntrypoint {
                block: entry,
                unit_guest_start,
            };
            match shard.entries.entry(key) {
                hashbrown::hash_map::Entry::Occupied(mut entries) => {
                    entries.get_mut().push(cached);
                }
                hashbrown::hash_map::Entry::Vacant(entries) => {
                    entries.insert(CachedEntries::One(cached));
                }
            }
            slot.version.fetch_add(1, AtomicOrdering::Release);
        };
        if let Some(entry) = single_new_entry {
            publish_entry(entry);
        } else {
            for entry in entries {
                publish_entry(entry);
            }
        }
        let primary_stamp = CacheStamp(
            self.shards[self.shard_index(primary_key)]
                .version
                .load(AtomicOrdering::Relaxed),
        );

        Some((
            PublishUnitResult {
                primary,
                inserted: true,
                stamp: primary_stamp,
            },
            retired_units,
        ))
    }

    #[cfg(test)]
    #[must_use]
    pub fn remove_unit_for_entry(&self, key: CacheKey) -> Option<CachedUnit> {
        let _publish = self.publish_lock.lock();
        let entry = self.lookup_locked(key)?;
        let mut units = self.units.lock();
        self.remove_unit_locked(
            &mut units,
            CacheKey {
                guest_rip: entry.unit_guest_start,
                domain: key.domain,
            },
        )
    }

    pub fn invalidate_all_with(&self, mut on_removed: impl FnMut(CachedUnit)) -> usize {
        let _invalidation = self.invalidation_lock.invalidation();
        let _publish = self.publish_lock.lock();

        let retired_units = {
            let mut units = self.units.lock();
            units
                .drain()
                .map(|(_, record)| record.into_cached())
                .collect::<Vec<_>>()
        };

        for shard in &self.shards {
            let mut entries = shard.lock.write();
            entries.entries.clear();
            shard.version.fetch_add(1, AtomicOrdering::Release);
        }
        self.unit_order.lock().entries.clear();
        self.cover_pages.lock().clear();
        let removed = retired_units.len();
        for unit in retired_units {
            on_removed(unit);
        }
        removed
    }

    pub(crate) fn evict_oldest_to_with(
        &self,
        target_count: usize,
        mut on_removed: impl FnMut(CachedUnit),
    ) -> usize {
        if !self.track_unit_order {
            return 0;
        }
        let _invalidation = self.invalidation_lock.invalidation();
        let _publish = self.publish_lock.lock();
        let mut order = self.unit_order.lock();
        let mut units = self.units.lock();
        let mut retired_units = Vec::with_capacity(units.len().saturating_sub(target_count));

        while units.len() > target_count {
            let Some((unit_key, publication)) = order.entries.pop_front() else {
                break;
            };
            if !units
                .get(&unit_key)
                .is_some_and(|record| record.publication == publication)
            {
                continue;
            }
            if let Some(unit) = self.remove_unit_locked(&mut units, unit_key) {
                retired_units.push(unit);
            }
        }
        drop(units);
        drop(order);

        let removed = retired_units.len();
        for unit in retired_units {
            on_removed(unit);
        }
        removed
    }

    pub fn invalidate_guest_range_with(
        &self,
        start: u64,
        end: u64,
        on_removed: impl FnMut(CachedUnit),
    ) -> usize {
        self.invalidate_guest_range_and_then(start, end, on_removed, || {})
    }

    pub fn invalidate_guest_range_and_then(
        &self,
        start: u64,
        end: u64,
        on_removed: impl FnMut(CachedUnit),
        after_removed: impl FnOnce(),
    ) -> usize {
        if start >= end {
            after_removed();
            return 0;
        }
        let range = GuestRange { start, end };
        if self.advance_generation_if_uncovered(range) {
            after_removed();
            return 0;
        }
        self.invalidate_selected_guest_ranges_and_then(
            || alloc::vec![range],
            on_removed,
            after_removed,
        )
    }

    pub fn invalidate_selected_guest_ranges_and_then(
        &self,
        select_ranges: impl FnOnce() -> Vec<GuestRange>,
        mut on_removed: impl FnMut(CachedUnit),
        after_removed: impl FnOnce(),
    ) -> usize {
        let (retired, ()) =
            self.detach_selected_guest_ranges(select_ranges, |_| {}, |_, _| after_removed());
        let removed = retired.len();
        for unit in retired {
            on_removed(unit);
        }
        removed
    }

    pub(crate) fn detach_selected_guest_ranges<R>(
        &self,
        select_ranges: impl FnOnce() -> Vec<GuestRange>,
        mut on_detached: impl FnMut(&CompiledUnit),
        after_detached: impl FnOnce(&[GuestRange], &[CachedUnit]) -> R,
    ) -> (Vec<CachedUnit>, R) {
        let _invalidation = self.invalidation_lock.invalidation();
        let _publish = self.publish_lock.lock();
        let ranges = select_ranges();
        if ranges.is_empty() {
            let retired = Vec::new();
            let result = after_detached(&ranges, &retired);
            return (retired, result);
        }

        let retired_keys = self.unit_keys_intersecting_ranges(&ranges);
        let mut units = self.units.lock();

        let mut retired_units = Vec::new();
        for unit_key in retired_keys {
            if let Some(unit) = self.remove_unit_locked(&mut units, unit_key) {
                retired_units.push(unit);
            }
        }
        drop(units);
        self.remove_interior_records_covered_by(&ranges);

        // Cache entries are no longer visible after `remove_unit_locked`.
        // Let callers disconnect non-cache fast paths before running side
        // effects such as making a self-modifying-code page writable again.
        for unit in &retired_units {
            on_detached(&unit.unit);
        }
        let result = after_detached(&ranges, &retired_units);
        (retired_units, result)
    }

    fn advance_generation_if_uncovered(&self, range: GuestRange) -> bool {
        let _read = self.invalidation_lock.read();
        let _publish = self.publish_lock.lock();
        if !self
            .unit_keys_intersecting_ranges(core::slice::from_ref(&range))
            .is_empty()
        {
            return false;
        }

        self.remove_interior_records_covered_by(core::slice::from_ref(&range));
        // A compiler that passed its first generation check may already be
        // waiting for publish_lock. Generation-aware publication rechecks here.
        self.invalidation_lock.advance_generation();
        true
    }

    #[must_use]
    #[inline]
    fn shard_index(&self, key: CacheKey) -> usize {
        key.shard_hash() & self.shard_mask
    }

    #[must_use]
    #[inline]
    fn compile_gate(&self, key: CacheKey) -> &CompileGate {
        &self.compile_gates[key.shard_hash() & (COMPILE_GATE_COUNT - 1)]
    }

    #[must_use]
    #[inline]
    fn lookup_locked(&self, key: CacheKey) -> Option<CachedEntrypoint> {
        let shard = self.shards[self.shard_index(key)].lock.read();
        shard
            .entries
            .get(&key)
            .and_then(|entries| preferred_lookup_entry(key, entries.as_slice()))
    }

    #[must_use]
    #[cfg(test)]
    pub fn find_covering_unit_start(&self, domain: CacheDomain, guest_rip: u64) -> Option<u64> {
        self.find_covering_record(domain, guest_rip)
            .map(|record| record.unit_guest_start)
    }

    #[cfg(test)]
    fn covering_primary_for_rip(
        &self,
        domain: CacheDomain,
        guest_rip: u64,
    ) -> Option<CompiledBlock> {
        self.find_covering_record(domain, guest_rip)
            .map(|record| record.primary)
    }

    fn remove_unit_locked(
        &self,
        units: &mut HashMap<CacheKey, UnitRecord>,
        unit_key: CacheKey,
    ) -> Option<CachedUnit> {
        let record = units.remove(&unit_key)?;
        self.remove_cover_records_for_unit(record.domain, &record.unit);
        for entry in record.unit.primary_entries() {
            let key = CacheKey {
                guest_rip: entry.guest_start,
                domain: record.domain,
            };
            let slot = &self.shards[self.shard_index(key)];
            let mut shard = slot.lock.write();
            let remove_key = shard
                .entries
                .get_mut(&key)
                .is_some_and(|entries| entries.remove_unit(unit_key.guest_rip));
            if remove_key {
                shard.entries.remove(&key);
            }
            slot.version.fetch_add(1, AtomicOrdering::Release);
        }
        Some(record.into_cached())
    }

    fn unit_keys_intersecting_ranges(&self, ranges: &[GuestRange]) -> Vec<CacheKey> {
        let cover_pages = self.cover_pages.lock();
        let mut keys = Vec::new();
        for range in ranges {
            if range.end <= range.start {
                continue;
            }
            let first_page = cover_page(range.start);
            let last_page = cover_page(range.end.saturating_sub(1));
            for page in first_page..=last_page {
                let Some(records) = cover_pages.get(&page) else {
                    continue;
                };
                for record in records {
                    if record.end <= range.start || record.start >= range.end {
                        continue;
                    }
                    keys.push(CacheKey {
                        guest_rip: record.unit_guest_start,
                        domain: record.domain,
                    });
                }
            }
        }
        keys.sort_unstable();
        keys.dedup();
        keys
    }

    /// Classifies a miss and reports whether its large executable region has
    /// accumulated enough independent interior pages for a smaller budget.
    #[must_use]
    pub(crate) fn entry_compile_profile<const ROOT_LIMIT: usize, const PAGE_LIMIT: usize>(
        &self,
        domain: CacheDomain,
        guest_rip: u64,
        check_interior_region: bool,
    ) -> (EntryCompilePressure, bool) {
        const { assert!(ROOT_LIMIT != 0) };
        const { assert!(PAGE_LIMIT != 0) };
        let page = cover_page(guest_rip);
        let cover_pages = self.cover_pages.lock();
        if check_interior_region
            && cover_pages
                .get(&interior_region_key(guest_rip))
                .is_some_and(|records| {
                    let Some(first) = records.iter().find(|record| {
                        record.domain == domain
                            && guest_rip >= record.start
                            && guest_rip < record.end
                    }) else {
                        return false;
                    };
                    records
                        .iter()
                        .filter(|record| {
                            record.domain == domain
                                && record.start == first.start
                                && record.end == first.end
                        })
                        .take(PAGE_LIMIT)
                        .count()
                        == PAGE_LIMIT
                })
        {
            return (EntryCompilePressure::None, true);
        }
        let Some(records) = cover_pages.get(&page) else {
            return (EntryCompilePressure::None, false);
        };
        let mut roots = [0_u64; ROOT_LIMIT];
        let mut root_count = 0;
        for record in records {
            if record.domain != domain {
                continue;
            }
            if guest_rip >= record.start && guest_rip < record.end {
                return (EntryCompilePressure::Overlap, false);
            }
            if cover_page(record.unit_guest_start) != page
                || roots[..root_count].contains(&record.unit_guest_start)
            {
                continue;
            }
            roots[root_count] = record.unit_guest_start;
            root_count += 1;
            if root_count == ROOT_LIMIT {
                return (EntryCompilePressure::Fragmented, false);
            }
        }
        (EntryCompilePressure::None, false)
    }

    pub(crate) fn record_interior_page(
        &self,
        domain: CacheDomain,
        range: ExecutableRange,
        guest_rip: u64,
    ) {
        if guest_rip < range.start || guest_rip >= range.end {
            return;
        }
        let key = interior_region_key(guest_rip);
        let page = cover_page(guest_rip);
        let mut cover_pages = self.cover_pages.lock();
        let records = cover_pages.entry(key).or_default();
        if records.iter().any(|record| {
            record.domain == domain
                && record.start == range.start
                && record.end == range.end
                && record.unit_guest_start == page
        }) {
            return;
        }
        records.push(CoverRecord {
            start: range.start,
            end: range.end,
            domain,
            unit_guest_start: page,
            primary: CompiledBlock::default(),
        });
    }

    #[cfg(test)]
    fn find_covering_record(&self, domain: CacheDomain, guest_rip: u64) -> Option<CoverRecord> {
        let cover_pages = self.cover_pages.lock();
        let records = cover_pages.get(&cover_page(guest_rip))?;
        records
            .iter()
            .copied()
            .filter(|record| {
                record.domain == domain && guest_rip >= record.start && guest_rip < record.end
            })
            .max_by(compare_cover_records)
    }

    fn insert_cover_records_for_unit(&self, domain: CacheDomain, unit: &CompiledUnit) {
        let unit_guest_start = unit.guest_start();
        let primary = unit.primary_block();
        let mut cover_pages = self.cover_pages.lock();
        for range in unit.covered_ranges() {
            if range.end <= range.start {
                continue;
            }
            let first_page = cover_page(range.start);
            let last_page = cover_page(range.end.saturating_sub(1));
            let record = CoverRecord {
                start: range.start,
                end: range.end,
                domain,
                unit_guest_start,
                primary,
            };
            for page in first_page..=last_page {
                cover_pages.entry(page).or_default().push(record);
            }
        }
    }

    fn remove_cover_records_for_unit(&self, domain: CacheDomain, unit: &CompiledUnit) {
        let unit_guest_start = unit.guest_start();
        let mut cover_pages = self.cover_pages.lock();
        let mut empty_pages = Vec::new();
        for range in unit.covered_ranges() {
            if range.end <= range.start {
                continue;
            }
            let first_page = cover_page(range.start);
            let last_page = cover_page(range.end.saturating_sub(1));
            for page in first_page..=last_page {
                let Some(records) = cover_pages.get_mut(&page) else {
                    continue;
                };
                records.retain(|record| {
                    record.domain != domain || record.unit_guest_start != unit_guest_start
                });
                if records.is_empty() {
                    empty_pages.push(page);
                }
            }
        }
        empty_pages.sort_unstable();
        empty_pages.dedup();
        for page in empty_pages {
            cover_pages.remove(&page);
        }
    }

    fn remove_interior_records_covered_by(&self, ranges: &[GuestRange]) {
        let mut cover_pages = self.cover_pages.lock();
        let mut empty_regions = Vec::new();
        for range in ranges {
            if range.end <= range.start {
                continue;
            }
            let first_region = range.start >> INTERIOR_REGION_SHIFT;
            let last_region = range.end.saturating_sub(1) >> INTERIOR_REGION_SHIFT;
            for region in first_region..=last_region {
                let key = INTERIOR_REGION_TAG | region;
                let Some(records) = cover_pages.get_mut(&key) else {
                    continue;
                };
                records.retain(|record| range.start > record.start || range.end < record.end);
                if records.is_empty() {
                    empty_regions.push(key);
                }
            }
        }
        empty_regions.sort_unstable();
        empty_regions.dedup();
        for key in empty_regions {
            cover_pages.remove(&key);
        }
    }
}

#[must_use]
#[inline]
const fn cover_page(guest_rip: u64) -> u64 {
    guest_rip / COVER_PAGE_SIZE
}

#[must_use]
#[inline]
const fn interior_region_key(guest_rip: u64) -> u64 {
    INTERIOR_REGION_TAG | (guest_rip >> INTERIOR_REGION_SHIFT)
}

#[must_use]
#[cfg(test)]
fn compare_cover_records(a: &CoverRecord, b: &CoverRecord) -> Ordering {
    if a.primary.is_preferred_entry_over(b.primary) {
        Ordering::Greater
    } else if b.primary.is_preferred_entry_over(a.primary) {
        Ordering::Less
    } else {
        a.unit_guest_start.cmp(&b.unit_guest_start)
    }
}

#[must_use]
#[inline]
fn preferred_lookup_entry(key: CacheKey, entries: &[CachedEntrypoint]) -> Option<CachedEntrypoint> {
    preferred_entries(key, entries).0
}

#[must_use]
#[inline]
fn preferred_entries(
    key: CacheKey,
    entries: &[CachedEntrypoint],
) -> (Option<CachedEntrypoint>, Option<CachedEntrypoint>) {
    let mut best = None;
    let mut direct = None;
    for &candidate in entries {
        if candidate.block.guest_start != key.guest_rip {
            continue;
        }
        if best
            .map(|current: CachedEntrypoint| candidate.block.is_preferred_entry_over(current.block))
            .unwrap_or(true)
        {
            best = Some(candidate);
        }
        if candidate.block.is_direct_link_target()
            && direct
                .map(|current: CachedEntrypoint| {
                    candidate.block.is_preferred_entry_over(current.block)
                })
                .unwrap_or(true)
        {
            direct = Some(candidate);
        }
    }
    (best, direct)
}

#[must_use]
#[inline]
fn preferred_direct_link_entry(
    key: CacheKey,
    entries: &[CachedEntrypoint],
) -> Option<CachedEntrypoint> {
    preferred_entries(key, entries).1
}

#[inline]
fn candidate_entry_is_preferred_over(
    guest_start: u64,
    guest_end: u64,
    instruction_count: u16,
    cut_at_budget: bool,
    existing: CompiledBlock,
) -> bool {
    let candidate_len = guest_end.saturating_sub(guest_start);
    let existing_len = existing.guest_len();
    if candidate_len != existing_len {
        return candidate_len > existing_len;
    }
    if instruction_count != existing.instruction_count {
        return instruction_count > existing.instruction_count;
    }
    !cut_at_budget && existing.cut_at_budget
}

impl Default for BlockCache {
    #[inline]
    fn default() -> Self {
        Self::new(CacheConfig::default())
    }
}

#[must_use]
#[inline]
const fn effective_shard_count(requested: usize) -> usize {
    if requested <= 1 {
        return 1;
    }

    let mut value = requested.next_power_of_two();
    if value > (1 << 16) {
        value = 1 << 16;
    }
    value
}

#[must_use]
#[inline]
const fn key_hash(key: CacheKey) -> usize {
    let mut hash = key.guest_rip
        ^ key.domain.backend_profile.rotate_left(7)
        ^ key.domain.guest_profile.rotate_left(31)
        ^ ((key.domain.environment.value() as u64) << 3)
        ^ ((key.domain.guest_mode as u64) << 11)
        ^ ((key.domain.extent as u64) << 19);
    hash ^= hash >> 17;
    hash ^= hash >> 33;
    hash as usize
}

#[cfg(test)]
mod tests;
