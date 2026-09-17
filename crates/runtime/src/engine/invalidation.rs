use super::SmcFaultResult;
use crate::backend::{Backend, CodeValidation, Frontend};
use crate::block::{CodeVersion, CompiledUnit, GuestRange};
use crate::cache::{CacheKey, CachedUnit};
use crate::engine::Engine;
use crate::telemetry::Cross86Telemetry;
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use hashbrown::HashMap;

const REUSABLE_CODE_WAYS: usize = 4;

/// Unit positions grouped by guest entry, in insertion order.
#[derive(Debug, Default)]
struct UnitIndex {
    entries: HashMap<CacheKey, Vec<usize>>,
}

impl UnitIndex {
    fn matching(&self, key: CacheKey) -> Vec<usize> {
        self.entries.get(&key).cloned().unwrap_or_default()
    }

    fn insert(&mut self, key: CacheKey, index: usize) {
        self.entries.entry(key).or_default().push(index);
    }

    fn remove(&mut self, key: CacheKey, index: usize) {
        let mut remove_key = false;
        if let Some(indices) = self.entries.get_mut(&key) {
            indices.retain(|&candidate| candidate != index);
            remove_key = indices.is_empty();
        }
        if remove_key {
            self.entries.remove(&key);
        }
    }

    fn move_position(&mut self, key: CacheKey, from: usize, to: usize) {
        let Some(indices) = self.entries.get_mut(&key) else {
            unreachable!("reusable unit must be indexed");
        };
        let Some(moved) = indices.iter_mut().find(|candidate| **candidate == from) else {
            unreachable!("moved reusable unit must be indexed");
        };
        *moved = to;
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

#[cfg(test)]
mod index_tests {
    use super::*;

    #[test]
    fn removal_preserves_other_versions_and_keys() {
        let key = CacheKey::default();
        let other = CacheKey { guest_rip: 1, ..key };
        let mut index = UnitIndex::default();
        index.insert(key, 0);
        index.insert(key, 2);
        index.insert(other, 1);
        index.remove(key, 0);
        assert_eq!(index.matching(key), vec![2]);
        assert_eq!(index.matching(other), vec![1]);
        index.remove(key, 2);
        assert!(!index.entries.contains_key(&key));
        index.remove(key, 2);
        assert_eq!(index.matching(other), vec![1]);
    }

    #[test]
    fn swapped_position_preserves_version_order() {
        let key = CacheKey::default();
        let mut index = UnitIndex::default();
        for position in [0, 2, 4] {
            index.insert(key, position);
        }
        index.remove(key, 0);
        index.move_position(key, 4, 0);
        assert_eq!(index.matching(key), vec![2, 0]);
        index.clear();
        assert!(index.matching(key).is_empty());
        assert!(index.entries.is_empty());
    }

    #[test]
    fn matching_positions_are_independent_of_later_updates() {
        let key = CacheKey::default();
        let mut index = UnitIndex::default();
        index.insert(key, 3);
        let positions = index.matching(key);
        index.remove(key, 3);
        assert_eq!(positions, vec![3]);
        assert!(index.matching(key).is_empty());
    }
}

#[derive(Debug, Eq, PartialEq)]
struct CodeBytes {
    guest_start: u64,
    bytes: Box<[u8]>,
}

#[derive(Debug, Eq, PartialEq)]
struct CodeImage {
    ranges: Box<[CodeBytes]>,
}

impl CodeImage {
    fn from_version(version: &CodeVersion) -> Self {
        let ranges = version
            .ranges()
            .iter()
            .map(|range| CodeBytes {
                guest_start: range.guest_start(),
                bytes: range.bytes().into(),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self { ranges }
    }

    fn read(frontend: &dyn Frontend, unit: &CompiledUnit) -> Option<Self> {
        let mut ranges = Vec::with_capacity(unit.covered_ranges().len());
        for range in unit.covered_ranges() {
            let len = usize::try_from(range.end.checked_sub(range.start)?).ok()?;
            let mut bytes = vec![0; len];
            frontend.read_code(range.start, &mut bytes).ok()?;
            ranges.push(CodeBytes {
                guest_start: range.start,
                bytes: bytes.into_boxed_slice(),
            });
        }
        Some(Self {
            ranges: ranges.into_boxed_slice(),
        })
    }

    fn matches(&self, frontend: &dyn Frontend, scratch: &mut Vec<u8>) -> bool {
        for range in &self.ranges {
            scratch.resize(range.bytes.len(), 0);
            if frontend.read_code(range.guest_start, scratch).is_err()
                || scratch.as_slice() != range.bytes.as_ref()
            {
                return false;
            }
        }
        true
    }
}

#[derive(Debug)]
struct ReusableUnit {
    cached: CachedUnit,
    image: CodeImage,
}

#[derive(Debug, Default)]
pub(super) struct ReusableCode {
    units: Vec<ReusableUnit>,
    primary_starts: UnitIndex,
    primary_entries: UnitIndex,
    scratch: Vec<u8>,
}

impl ReusableCode {
    fn start_key(unit: &ReusableUnit) -> CacheKey {
        CacheKey {
            guest_rip: unit.cached.unit.guest_start(),
            domain: unit.cached.domain,
        }
    }

    fn primary_entry_keys(unit: &ReusableUnit) -> Vec<CacheKey> {
        unit.cached
            .unit
            .primary_entries()
            .iter()
            .map(|entry| CacheKey {
                guest_rip: entry.guest_start,
                domain: unit.cached.domain,
            })
            .collect()
    }

    fn remove(&mut self, index: usize) -> ReusableUnit {
        let last = self.units.len() - 1;
        let removed = self.units.swap_remove(index);
        self.primary_starts.remove(Self::start_key(&removed), index);
        for key in Self::primary_entry_keys(&removed) {
            self.primary_entries.remove(key, index);
        }
        if index != last {
            let moved = &self.units[index];
            self.primary_starts.move_position(
                Self::start_key(moved),
                last,
                index,
            );
            for key in Self::primary_entry_keys(moved) {
                self.primary_entries.move_position(key, last, index);
            }
        }
        removed
    }

    fn discard(&mut self, ranges: &[GuestRange]) {
        let discarded = self
            .units
            .iter()
            .enumerate()
            .filter_map(|(index, candidate)| {
                ranges
                    .iter()
                    .any(|range| {
                        candidate
                            .cached
                            .unit
                            .intersects_guest_range(range.start, range.end)
                    })
                    .then_some(index)
            })
            .collect::<Vec<_>>();
        for index in discarded.into_iter().rev() {
            self.remove(index);
        }
    }

    fn remember(&mut self, cached: CachedUnit, image: CodeImage) {
        let key = CacheKey {
            guest_rip: cached.unit.guest_start(),
            domain: cached.domain,
        };
        let matching = self.primary_starts.matching(key);
        if let Some(index) = matching
            .iter()
            .copied()
            .find(|&index| self.units[index].image == image)
        {
            if cached
                .unit
                .is_preferred_over(&self.units[index].cached.unit)
            {
                let replacement = ReusableUnit { cached, image };
                for key in Self::primary_entry_keys(&self.units[index]) {
                    self.primary_entries.remove(key, index);
                }
                for key in Self::primary_entry_keys(&replacement) {
                    self.primary_entries.insert(key, index);
                }
                self.units[index] = replacement;
            }
            return;
        }
        if matching.len() >= REUSABLE_CODE_WAYS {
            let index = matching[0];
            self.remove(index);
        }
        let index = self.units.len();
        self.units.push(ReusableUnit { cached, image });
        self.primary_starts.insert(key, index);
        for key in Self::primary_entry_keys(&self.units[index]) {
            self.primary_entries.insert(key, index);
        }
    }

    fn take_current(
        &mut self,
        key: CacheKey,
        frontend: &dyn Frontend,
        validation: CodeValidation,
    ) -> Option<CachedUnit> {
        let matching = self.primary_entries.matching(key);
        for index in matching.into_iter().rev() {
            let candidate = &self.units[index];
            if candidate.cached.domain == key.domain
                && candidate.cached.unit.code_version().is_some()
                    == (validation == CodeValidation::Entry)
                && candidate
                    .cached
                    .unit
                    .primary_entries()
                    .iter()
                    .any(|entry| entry.guest_start == key.guest_rip)
                && candidate.image.matches(frontend, &mut self.scratch)
            {
                return Some(self.remove(index).cached);
            }
        }
        None
    }

    fn clear(&mut self) {
        self.units.clear();
        self.primary_starts.clear();
        self.primary_entries.clear();
        self.scratch.clear();
    }
}

impl<B, F> Engine<B, F>
where
    B: Backend,
    F: Frontend,
{
    #[inline]
    fn detach_cached_unit(&self, unit: &CompiledUnit) {
        for &entry in unit.primary_entries() {
            self.invalidate_ret_cache_entry(entry.guest_start);
            self.backend.on_block_invalidated(entry);
        }
    }

    #[inline]
    fn finish_retired_unit(&self, cached: &CachedUnit) {
        let unit = &cached.unit;
        if let Some(ref tracker) = self.smc_tracker {
            tracker
                .lock()
                .unregister_block(unit.primary_block().entry_addr());
        }
    }

    #[inline]
    pub(super) fn retire_cached_unit(&self, cached: &CachedUnit) {
        self.detach_cached_unit(&cached.unit);
        self.finish_retired_unit(cached);
    }

    #[inline]
    pub fn invalidate_all(&self) -> usize {
        self.reusable_code.lock().clear();
        self.clear_ret_caches();
        let removed = self.cache.invalidate_all_with(|unit| {
            self.retire_cached_unit(&unit);
        });
        if let Some(ref tracker) = self.smc_tracker {
            tracker.lock().clear();
        }
        self.invalidate_callret_stacks();
        Cross86Telemetry.increment(&Cross86Telemetry.global_invalidate_requests);
        Cross86Telemetry.add(&Cross86Telemetry.global_invalidate_removed, removed);
        removed
    }

    #[inline]
    pub fn invalidate_guest_range(&self, start: u64, end: u64) -> usize {
        self.reusable_code
            .lock()
            .discard(&[GuestRange { start, end }]);
        let removed = self.cache.invalidate_guest_range_with(start, end, |unit| {
            self.retire_cached_unit(&unit);
        });
        if let Some(ref tracker) = self.smc_tracker {
            tracker.lock().forget_code_range(start, end);
        }
        if removed != 0 {
            self.invalidate_callret_stacks();
        }
        Cross86Telemetry.increment(&Cross86Telemetry.range_invalidate_requests);
        Cross86Telemetry.add(&Cross86Telemetry.range_invalidate_removed, removed);
        removed
    }

    /// Invalidates a guest range while retaining byte-validated host code for reuse.
    ///
    /// This is intended for successful protection changes: the old translations
    /// must be disconnected immediately, but the guest bytes often remain
    /// unchanged and can safely reuse their host code after validation.
    pub fn invalidate_guest_range_reusable(&self, start: u64, end: u64) -> usize {
        let range = GuestRange { start, end };
        self.reusable_code.lock().discard(&[range]);
        let (retired, images) = self.cache.detach_selected_guest_ranges(
            || vec![range],
            |unit| self.detach_cached_unit(unit),
            |_, units| {
                let images = units
                    .iter()
                    .map(|unit| CodeImage::read(&self.frontend, &unit.unit))
                    .collect::<Vec<_>>();
                if !units.is_empty() {
                    self.invalidate_callret_stacks();
                }
                images
            },
        );
        if let Some(ref tracker) = self.smc_tracker {
            tracker.lock().forget_code_range(start, end);
        }
        let removed = retired.len();
        let mut reusable = self.reusable_code.lock();
        for (unit, image) in retired.into_iter().zip(images) {
            self.finish_retired_unit(&unit);
            if let Some(image) = image {
                reusable.remember(unit, image);
            }
        }
        Cross86Telemetry.increment(&Cross86Telemetry.range_invalidate_requests);
        Cross86Telemetry.add(&Cross86Telemetry.range_invalidate_removed, removed);
        removed
    }

    pub fn handle_smc_fault(&self, fault_addr: u64) -> Option<SmcFaultResult> {
        let tracker = self.smc_tracker.as_ref()?;
        self.invalidate_smc_fault_and_then(
            || tracker.lock().write_fault_ranges(fault_addr),
            |ranges| tracker.lock().open_write_page(fault_addr, ranges),
        )
    }

    pub fn guard_code_write_fault(&self, fault_addr: u64) -> Option<SmcFaultResult> {
        let tracker = self.smc_tracker.as_ref()?;
        self.invalidate_smc_fault_and_then(
            || tracker.lock().code_write_fault_ranges(fault_addr),
            |ranges| tracker.lock().guard_code_page(fault_addr, ranges),
        )
    }

    fn invalidate_smc_fault_and_then(
        &self,
        select_ranges: impl FnOnce() -> Vec<crate::block::GuestRange>,
        transition: impl FnOnce(&[crate::block::GuestRange]) -> bool,
    ) -> Option<SmcFaultResult> {
        let (retired, (handled, images)) = self.cache.detach_selected_guest_ranges(
            select_ranges,
            |unit| {
                // This runs before the page transition, so a concurrent return
                // cannot re-enter stale code after its protection changes.
                self.detach_cached_unit(unit);
            },
            |ranges, units| {
                let images = units
                    .iter()
                    .map(|unit| {
                        unit.unit
                            .code_version()
                            .map(CodeImage::from_version)
                            .or_else(|| CodeImage::read(&self.frontend, &unit.unit))
                    })
                    .collect::<Vec<_>>();
                if !units.is_empty() {
                    self.invalidate_callret_stacks();
                }
                (transition(ranges), images)
            },
        );
        let removed = retired.len();
        Cross86Telemetry.increment(&Cross86Telemetry.smc_events);
        Cross86Telemetry.add(&Cross86Telemetry.smc_removed, removed);
        debug_assert_eq!(images.len(), removed);
        for (unit, image) in retired.into_iter().zip(images) {
            self.finish_retired_unit(&unit);
            if let Some(image) = image {
                self.reusable_code.lock().remember(unit, image);
            }
        }
        handled.then_some(SmcFaultResult {
            invalidated: removed,
        })
    }

    pub(super) fn reuse_smc_code(&self, key: CacheKey, validation: CodeValidation) {
        let cached = self
            .reusable_code
            .lock()
            .take_current(key, &self.frontend, validation);
        let Some(cached) = cached else {
            return;
        };
        Cross86Telemetry.increment(&Cross86Telemetry.smc_reused);
        let primary = cached.unit.primary_block();
        let _ = self.cache.publish_unit_with(
            cached.domain,
            cached.unit,
            |unit| self.retire_cached_unit(unit),
            |unit| {
                self.backend.on_block_republished(primary);
                if let Some(ref tracker) = self.smc_tracker {
                    tracker.lock().register_block(
                        &self.frontend,
                        primary.entry_addr(),
                        unit.covered_ranges(),
                    );
                }
            },
        );
    }

    pub(super) fn handle_code_mismatch(&self, guest_rip: u64) -> bool {
        let Some(tracker) = self.smc_tracker.as_ref() else {
            return false;
        };
        let ranges = tracker.lock().code_mismatch_ranges(guest_rip);
        if ranges.is_empty() {
            return false;
        }

        let (retired, ()) = self.cache.detach_selected_guest_ranges(
            || ranges,
            |unit| self.detach_cached_unit(unit),
            |_, units| {
                if !units.is_empty() {
                    self.invalidate_callret_stacks();
                }
            },
        );
        let removed = retired.len();
        Cross86Telemetry.increment(&Cross86Telemetry.code_mismatch_events);
        Cross86Telemetry.add(&Cross86Telemetry.code_mismatch_removed, removed);
        for unit in retired {
            let image = unit.unit.code_version().map(CodeImage::from_version);
            self.finish_retired_unit(&unit);
            if let Some(image) = image {
                self.reusable_code.lock().remember(unit, image);
            }
        }
        true
    }
}
