use crate::backend::{CodeValidation, Frontend};
use crate::block::{CodeVersion, CompiledUnit, GuestRange};
use crate::cache::{CacheKey, CachedUnit};
use alloc::collections::{BTreeMap, btree_map::Entry};
use alloc::{boxed::Box, vec, vec::Vec};
use core::ops::RangeInclusive;
use hashbrown::HashMap;

const REUSABLE_CODE_WAYS: usize = 4;
const PAGE_SHIFT: u32 = 12;

/// Number of covered ranges per guest page across the retained units.
///
/// Most invalidated ranges hold no reusable code (data releases, for one), and
/// a discard runs under the reusable code lock for every invalidated range.
/// The index answers those without visiting every retained unit.
#[derive(Debug, Default)]
struct PageIndex {
    pages: BTreeMap<u64, usize>,
}

impl PageIndex {
    fn pages(range: GuestRange) -> Option<RangeInclusive<u64>> {
        if range.start >= range.end {
            return None;
        }
        Some((range.start >> PAGE_SHIFT)..=((range.end - 1) >> PAGE_SHIFT))
    }

    fn unit_pages(unit: &CompiledUnit) -> impl Iterator<Item = u64> + '_ {
        unit.covered_ranges()
            .into_iter()
            .filter_map(Self::pages)
            .flatten()
    }

    fn insert(&mut self, unit: &CompiledUnit) {
        for page in Self::unit_pages(unit) {
            *self.pages.entry(page).or_default() += 1;
        }
    }

    fn remove(&mut self, unit: &CompiledUnit) {
        for page in Self::unit_pages(unit) {
            let Entry::Occupied(mut count) = self.pages.entry(page) else {
                unreachable!("retained unit pages must be indexed");
            };
            *count.get_mut() -= 1;
            if *count.get() == 0 {
                count.remove();
            }
        }
    }

    fn intersects(&self, range: GuestRange) -> bool {
        Self::pages(range).is_some_and(|pages| self.pages.range(pages).next().is_some())
    }

    fn clear(&mut self) {
        self.pages.clear();
    }
}

/// Unit positions grouped by guest entry, in insertion order.
#[derive(Debug, Default)]
struct UnitIndex {
    entries: HashMap<CacheKey, Vec<usize>>,
}

impl UnitIndex {
    fn matching(&self, key: CacheKey) -> &[usize] {
        self.entries.get(&key).map_or(&[], Vec::as_slice)
    }

    fn insert(&mut self, key: CacheKey, index: usize) {
        self.entries.entry(key).or_default().push(index);
    }

    fn remove(&mut self, key: CacheKey, index: usize) {
        if let hashbrown::hash_map::Entry::Occupied(mut entry) = self.entries.entry(key) {
            entry.get_mut().retain(|&candidate| candidate != index);
            if entry.get().is_empty() {
                entry.remove();
            }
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
        let other = CacheKey {
            guest_rip: 1,
            ..key
        };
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
    fn duplicate_positions_move_one_at_a_time_and_remove_together() {
        let key = CacheKey::default();
        let mut index = UnitIndex::default();
        for position in [1, 4, 2, 4] {
            index.insert(key, position);
        }
        index.move_position(key, 4, 0);
        assert_eq!(index.matching(key), &[1, 0, 2, 4]);
        index.move_position(key, 4, 0);
        assert_eq!(index.matching(key), &[1, 0, 2, 0]);
        index.remove(key, 0);
        assert_eq!(index.matching(key), &[1, 2]);
        index.remove(key, 4);
        assert_eq!(index.matching(key), &[1, 2]);
        index.remove(key, 1);
        index.remove(key, 2);
        assert!(!index.entries.contains_key(&key));
    }

    #[test]
    fn matching_positions_are_separated_by_domain() {
        let key = CacheKey::default();
        let mut other = key;
        other.domain.guest_profile = 1;
        let mut index = UnitIndex::default();
        index.insert(key, 3);
        index.insert(other, 7);
        index.remove(key, 3);
        assert!(index.matching(key).is_empty());
        assert_eq!(index.matching(other), &[7]);
    }
}

#[derive(Debug, Eq, PartialEq)]
struct CodeBytes {
    guest_start: u64,
    bytes: Box<[u8]>,
}

#[derive(Debug, Eq, PartialEq)]
pub(super) struct CodeImage {
    ranges: Box<[CodeBytes]>,
}

impl CodeImage {
    pub(super) fn from_version(version: &CodeVersion) -> Self {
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

    pub(super) fn read(frontend: &dyn Frontend, unit: &CompiledUnit) -> Option<Self> {
        let mut ranges = Vec::with_capacity(unit.covered_ranges().len());
        for range in unit.covered_ranges().iter() {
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
    pages: PageIndex,
    scratch: Vec<u8>,
}

impl ReusableCode {
    pub(super) fn is_empty(&self) -> bool {
        self.units.is_empty()
    }

    fn start_key(unit: &ReusableUnit) -> CacheKey {
        CacheKey {
            guest_rip: unit.cached.unit.guest_start(),
            domain: unit.cached.domain,
        }
    }

    fn primary_entry_keys(unit: &ReusableUnit) -> impl Iterator<Item = CacheKey> + '_ {
        unit.cached
            .unit
            .primary_entries()
            .iter()
            .map(|entry| CacheKey {
                guest_rip: entry.guest_start,
                domain: unit.cached.domain,
            })
    }

    fn remove(&mut self, index: usize) -> ReusableUnit {
        let last = self.units.len() - 1;
        let removed = self.units.swap_remove(index);
        self.pages.remove(&removed.cached.unit);
        self.primary_starts.remove(Self::start_key(&removed), index);
        for key in Self::primary_entry_keys(&removed) {
            self.primary_entries.remove(key, index);
        }
        if index != last {
            let moved = &self.units[index];
            self.primary_starts
                .move_position(Self::start_key(moved), last, index);
            for key in Self::primary_entry_keys(moved) {
                self.primary_entries.move_position(key, last, index);
            }
        }
        removed
    }

    pub(super) fn discard(&mut self, ranges: &[GuestRange]) {
        if !ranges.iter().any(|&range| self.pages.intersects(range)) {
            return;
        }
        // A swapped-in tail has already been checked when walking backward.
        for index in (0..self.units.len()).rev() {
            if ranges.iter().any(|range| {
                self.units[index]
                    .cached
                    .unit
                    .intersects_guest_range(range.start, range.end)
            }) {
                self.remove(index);
            }
        }
    }

    pub(super) fn remember(&mut self, cached: CachedUnit, image: CodeImage) {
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
                self.pages.remove(&self.units[index].cached.unit);
                self.pages.insert(&replacement.cached.unit);
                self.units[index] = replacement;
            }
            return;
        }
        if matching.len() >= REUSABLE_CODE_WAYS {
            let index = matching[0];
            self.remove(index);
        }
        let index = self.units.len();
        self.pages.insert(&cached.unit);
        self.units.push(ReusableUnit { cached, image });
        self.primary_starts.insert(key, index);
        for key in Self::primary_entry_keys(&self.units[index]) {
            self.primary_entries.insert(key, index);
        }
    }

    pub(super) fn take_current(
        &mut self,
        key: CacheKey,
        frontend: &dyn Frontend,
        validation: CodeValidation,
    ) -> Option<CachedUnit> {
        let matching = self.primary_entries.matching(key);
        for &index in matching.iter().rev() {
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

    pub(super) fn clear(&mut self) {
        self.units.clear();
        self.primary_starts.clear();
        self.primary_entries.clear();
        self.pages.clear();
        self.scratch.clear();
    }
}
