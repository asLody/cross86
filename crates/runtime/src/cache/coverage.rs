use alloc::vec::Vec;
use hashbrown::HashMap;

use super::{CacheKey, EntryCompilePressure};
use crate::backend::CacheDomain;
use crate::block::{CompiledUnit, GuestRange};

const COVER_PAGE_SIZE: u64 = 1_u64 << COVER_PAGE_SHIFT;
const COVER_PAGE_SHIFT: u32 = 12;
// Keep sparse-entry pressure local to 512 KiB. Large PE images commonly mix
// protected dispatch code and ordinary functions inside one multi-megabyte span.
const INTERIOR_REGION_SHIFT: u32 = 19;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct CoverRecord {
    start: u64,
    unit_guest_start: u64,
    len: u32,
    domain_id: u16,
    _pad: u16,
}

const _: () = assert!(core::mem::size_of::<CoverRecord>() == 24);

impl CoverRecord {
    #[inline]
    const fn range(self) -> GuestRange {
        GuestRange {
            start: self.start,
            end: self.start.wrapping_add(self.len as u64),
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct LargeCoverRecord {
    range: GuestRange,
    domain: CacheDomain,
    unit_guest_start: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct InteriorRecord {
    range: GuestRange,
    domain: CacheDomain,
    page: u64,
}

#[derive(Debug, Default)]
pub(super) struct CoverageIndex {
    domains: Vec<CacheDomain>,
    pages: HashMap<u64, Vec<CoverRecord>>,
    large: Vec<LargeCoverRecord>,
    interior_regions: HashMap<u64, Vec<InteriorRecord>>,
}

impl CoverageIndex {
    pub(super) fn clear(&mut self) {
        self.pages.clear();
        self.large.clear();
        self.interior_regions.clear();
    }

    #[inline]
    fn find_domain_id(&self, domain: CacheDomain) -> Option<u16> {
        self.domains
            .iter()
            .position(|&candidate| candidate == domain)
            .and_then(|idx| u16::try_from(idx).ok())
    }

    #[inline]
    fn intern_domain_id(&mut self, domain: CacheDomain) -> Option<u16> {
        if let Some(id) = self.find_domain_id(domain) {
            return Some(id);
        }
        let id = u16::try_from(self.domains.len()).ok()?;
        self.domains.push(domain);
        Some(id)
    }

    fn intersecting_compact_records(
        &self,
        range: GuestRange,
    ) -> impl Iterator<Item = &CoverRecord> {
        let pages = covered_indices::<COVER_PAGE_SHIFT>(range);
        let (by_page, by_entry) = if pages.end - pages.start > self.pages.len() as u64 {
            let entries = self
                .pages
                .iter()
                .filter(move |(page, _)| pages.contains(page))
                .map(|(_, records)| records);
            (None, Some(entries))
        } else {
            (Some(pages.filter_map(|page| self.pages.get(&page))), None)
        };
        by_page
            .into_iter()
            .flatten()
            .chain(by_entry.into_iter().flatten())
            .flatten()
            .filter(move |record| record.range().intersects(range.start, range.end))
    }

    #[cfg(test)]
    pub(super) fn intersects_range(&self, range: GuestRange) -> bool {
        self.intersecting_compact_records(range).next().is_some()
            || self
                .large
                .iter()
                .any(|record| record.range.intersects(range.start, range.end))
    }

    pub(super) fn unit_keys_intersecting_ranges(&self, ranges: &[GuestRange]) -> Vec<CacheKey> {
        let mut keys = Vec::new();
        for range in ranges {
            keys.extend(
                self.intersecting_compact_records(*range)
                    .map(|record| CacheKey {
                        guest_rip: record.unit_guest_start,
                        domain: self.domains[usize::from(record.domain_id)],
                    }),
            );
            for record in &self.large {
                if record.range.intersects(range.start, range.end) {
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

    #[must_use]
    pub(super) fn entry_compile_profile<const ROOT_LIMIT: usize, const PAGE_LIMIT: usize>(
        &self,
        domain: CacheDomain,
        guest_rip: u64,
        check_interior_region: bool,
    ) -> (EntryCompilePressure, bool) {
        const { assert!(ROOT_LIMIT != 0) };
        const { assert!(PAGE_LIMIT != 0) };
        let page = cover_page(guest_rip);
        if check_interior_region
            && !self.interior_regions.is_empty()
            && self
                .interior_regions
                .get(&interior_region_key(guest_rip))
                .is_some_and(|records| {
                    let Some(first) = records
                        .iter()
                        .find(|record| record.domain == domain && record.range.contains(guest_rip))
                    else {
                        return false;
                    };
                    records
                        .iter()
                        .filter(|record| record.domain == domain && record.range == first.range)
                        .take(PAGE_LIMIT)
                        .count()
                        == PAGE_LIMIT
                })
        {
            return (EntryCompilePressure::None, true);
        }
        let mut roots = [0_u64; ROOT_LIMIT];
        let mut root_count = 0;
        let mut fragmented = false;
        if let Some(domain_id) = self.find_domain_id(domain)
            && let Some(records) = self.pages.get(&page)
        {
            for record in records {
                if record.domain_id != domain_id {
                    continue;
                }
                if record.range().contains(guest_rip) {
                    return (EntryCompilePressure::Overlap, false);
                }
                if fragmented
                    || cover_page(record.unit_guest_start) != page
                    || roots[..root_count].contains(&record.unit_guest_start)
                {
                    continue;
                }
                roots[root_count] = record.unit_guest_start;
                root_count += 1;
                if root_count == ROOT_LIMIT {
                    if self.large.is_empty() {
                        return (EntryCompilePressure::Fragmented, false);
                    }
                    fragmented = true;
                }
            }
        }
        for record in &self.large {
            if record.domain != domain {
                continue;
            }
            if record.range.contains(guest_rip) {
                return (EntryCompilePressure::Overlap, false);
            }
            if fragmented
                || !covered_indices::<COVER_PAGE_SHIFT>(record.range).contains(&page)
                || cover_page(record.unit_guest_start) != page
                || roots[..root_count].contains(&record.unit_guest_start)
            {
                continue;
            }
            roots[root_count] = record.unit_guest_start;
            root_count += 1;
            if root_count == ROOT_LIMIT {
                fragmented = true;
            }
        }
        if fragmented {
            return (EntryCompilePressure::Fragmented, false);
        }
        (EntryCompilePressure::None, false)
    }

    pub(super) fn record_interior_page(
        &mut self,
        domain: CacheDomain,
        range: GuestRange,
        guest_rip: u64,
    ) {
        let key = interior_region_key(guest_rip);
        let page = cover_page(guest_rip);
        let records = self.interior_regions.entry(key).or_default();
        if records
            .iter()
            .any(|record| record.domain == domain && record.range == range && record.page == page)
        {
            return;
        }
        records.push(InteriorRecord {
            range,
            domain,
            page,
        });
    }

    #[cfg(test)]
    pub(super) fn find_covering_unit_start(
        &self,
        domain: CacheDomain,
        guest_rip: u64,
    ) -> Option<u64> {
        if let Some(domain_id) = self.find_domain_id(domain)
            && let Some(records) = self.pages.get(&cover_page(guest_rip))
            && let Some(record) = records
                .iter()
                .find(|record| record.domain_id == domain_id && record.range().contains(guest_rip))
        {
            return Some(record.unit_guest_start);
        }
        self.large
            .iter()
            .find(|record| record.domain == domain && record.range.contains(guest_rip))
            .map(|record| record.unit_guest_start)
    }

    pub(super) fn insert_cover_records_for_unit(
        &mut self,
        domain: CacheDomain,
        unit: &CompiledUnit,
    ) {
        let unit_guest_start = unit.guest_start();
        let domain_id = self.intern_domain_id(domain);
        for range in unit.covered_ranges().iter().copied() {
            if range.is_empty() {
                continue;
            }
            if let Some(domain_id) = domain_id
                && let Some(len) = range
                    .end
                    .checked_sub(range.start)
                    .and_then(|d| u32::try_from(d).ok())
            {
                let record = CoverRecord {
                    start: range.start,
                    unit_guest_start,
                    len,
                    domain_id,
                    _pad: 0,
                };
                for page in covered_indices::<COVER_PAGE_SHIFT>(range) {
                    self.pages.entry(page).or_default().push(record);
                }
            } else {
                self.large.push(LargeCoverRecord {
                    range,
                    domain,
                    unit_guest_start,
                });
            }
        }
    }

    pub(super) fn remove_cover_records_for_unit(
        &mut self,
        domain: CacheDomain,
        unit: &CompiledUnit,
    ) {
        let unit_guest_start = unit.guest_start();
        let domain_id = self.find_domain_id(domain);
        for range in unit.covered_ranges().iter().copied() {
            if range.is_empty() {
                continue;
            }
            if let Some(domain_id) = domain_id
                && range
                    .end
                    .checked_sub(range.start)
                    .and_then(|d| u32::try_from(d).ok())
                    .is_some()
            {
                for page in covered_indices::<COVER_PAGE_SHIFT>(range) {
                    let hashbrown::hash_map::Entry::Occupied(mut entry) = self.pages.entry(page)
                    else {
                        continue;
                    };
                    let records = entry.get_mut();
                    records.retain(|record| {
                        record.domain_id != domain_id || record.unit_guest_start != unit_guest_start
                    });
                    if records.is_empty() {
                        entry.remove();
                    }
                }
            } else {
                self.large.retain(|record| {
                    record.domain != domain || record.unit_guest_start != unit_guest_start
                });
            }
        }
    }

    pub(super) fn remove_interior_records_covered_by(&mut self, ranges: &[GuestRange]) {
        for range in ranges {
            let keep_uncovered = |records: &mut Vec<InteriorRecord>| {
                records.retain(|record| {
                    range.start > record.range.start || range.end < record.range.end
                });
                !records.is_empty()
            };
            let regions = covered_indices::<INTERIOR_REGION_SHIFT>(*range);
            if regions.end - regions.start > self.interior_regions.len() as u64 {
                self.interior_regions
                    .retain(|region, records| !regions.contains(region) || keep_uncovered(records));
                continue;
            }
            for region in regions {
                let hashbrown::hash_map::Entry::Occupied(mut entry) =
                    self.interior_regions.entry(region)
                else {
                    continue;
                };
                if !keep_uncovered(entry.get_mut()) {
                    entry.remove();
                }
            }
        }
    }
}

#[must_use]
#[inline]
const fn cover_page(guest_rip: u64) -> u64 {
    guest_rip / COVER_PAGE_SIZE
}

#[inline]
fn covered_indices<const SHIFT: u32>(range: GuestRange) -> core::ops::Range<u64> {
    // A nonzero shift leaves room for the exclusive end even at u64::MAX.
    const { assert!(SHIFT > 0 && SHIFT < u64::BITS) };
    if range.is_empty() {
        return 0..0;
    }
    (range.start >> SHIFT)..(((range.end - 1) >> SHIFT) + 1)
}

#[must_use]
#[inline]
const fn interior_region_key(guest_rip: u64) -> u64 {
    guest_rip >> INTERIOR_REGION_SHIFT
}

#[cfg(test)]
mod tests {
    use super::super::BlockCache;
    use super::super::tests::{sample_block, sample_key, sample_unit};
    use super::*;
    use crate::backend::ExecutableRange;
    use alloc::vec;

    #[test]
    fn coverage_indices_preserve_half_open_boundaries() {
        fn check<const SHIFT: u32>() {
            let size = 1_u64 << SHIFT;
            let last = u64::MAX >> SHIFT;
            for (start, end, expected) in [
                (0, 0, 0..0),
                (size, size, 0..0),
                (size, 0, 0..0),
                (u64::MAX, u64::MAX, 0..0),
                (u64::MAX, 0, 0..0),
                (0, 1, 0..1),
                (0, size, 0..1),
                (size - 1, size, 0..1),
                (size - 1, size + 1, 0..2),
                (size, size + 1, 1..2),
                (u64::MAX - 1, u64::MAX, last..last + 1),
                (0, u64::MAX, 0..last + 1),
            ] {
                assert_eq!(
                    covered_indices::<SHIFT>(GuestRange { start, end }),
                    expected
                );
            }
        }
        check::<COVER_PAGE_SHIFT>();
        check::<INTERIOR_REGION_SHIFT>();
    }

    #[test]
    fn coverage_queries_share_half_open_boundaries() {
        for (start, end) in [(0x1ff0, 0x2010), (u64::MAX - 16, u64::MAX)] {
            let cache = BlockCache::default();
            let key = sample_key(start);
            let unit = sample_unit(sample_block(1, start, end), &[]);
            cache.insert_cover_records_for_unit(key.domain, &unit);
            for address in [start - 1, start, end - 1, end] {
                let covered = address >= start && address < end;
                assert_eq!(
                    cache
                        .find_covering_unit_start(key.domain, address)
                        .is_some(),
                    covered
                );
                assert_eq!(
                    cache
                        .entry_compile_profile::<2, 2>(key.domain, address, false)
                        .0,
                    if covered {
                        EntryCompilePressure::Overlap
                    } else {
                        EntryCompilePressure::None
                    }
                );
            }
            for (a, b, intersects) in [
                (start - 1, start, false),
                (start, start, false),
                (end, start, false),
                (start, start + 1, true),
                (end - 1, end, true),
                (end, end, false),
            ] {
                let keys = cache.unit_keys_intersecting_ranges(&[GuestRange { start: a, end: b }]);
                assert_eq!(keys, if intersects { vec![key] } else { vec![] });
                assert_eq!(
                    cache
                        .coverage
                        .lock()
                        .intersects_range(GuestRange { start: a, end: b }),
                    intersects
                );
            }
        }
    }

    #[test]
    fn coverage_batch_queries_deduplicate_units_across_pages_and_ranges() {
        let mut index = CoverageIndex::default();
        let key = sample_key(0x1000);
        let mut other = key;
        other.domain.guest_profile += 1;
        let unit = sample_unit(sample_block(1, 0x1000, 0x3010), &[]);
        index.insert_cover_records_for_unit(key.domain, &unit);
        index.insert_cover_records_for_unit(other.domain, &unit);
        let ranges = [
            GuestRange {
                start: 0x1000,
                end: 0x3010,
            },
            GuestRange {
                start: 0x2000,
                end: 0x2010,
            },
            GuestRange {
                start: 0x1000,
                end: 0x3010,
            },
        ];
        let mut expected = vec![key, other];
        expected.sort_unstable();
        assert_eq!(index.unit_keys_intersecting_ranges(&ranges), expected);
        for range in ranges {
            assert!(index.intersects_range(range));
        }
        index.remove_cover_records_for_unit(key.domain, &unit);
        assert_eq!(index.unit_keys_intersecting_ranges(&ranges), vec![other]);
        index.remove_cover_records_for_unit(other.domain, &unit);
        assert!(index.unit_keys_intersecting_ranges(&ranges).is_empty());
        for range in ranges {
            assert!(!index.intersects_range(range));
        }
    }

    #[test]
    fn range_queries_larger_than_the_index_walk_its_entries() {
        let mut index = CoverageIndex::default();
        let low = sample_key(0x1000);
        let high = sample_key(0x40_0000_0000);
        index.insert_cover_records_for_unit(
            low.domain,
            &sample_unit(sample_block(1, 0x1000, 0x1010), &[]),
        );
        index.insert_cover_records_for_unit(
            high.domain,
            &sample_unit(sample_block(2, 0x40_0000_0000, 0x40_0000_0010), &[]),
        );

        // Both ranges span far more pages than the two indexed ones.
        let between = GuestRange {
            start: 0x1010,
            end: 0x40_0000_0000,
        };
        assert!(!index.intersects_range(between));
        assert!(index.unit_keys_intersecting_ranges(&[between]).is_empty());
        let both = GuestRange {
            start: 0x100f,
            end: 0x40_0000_0001,
        };
        assert!(index.intersects_range(both));
        let mut expected = vec![low, high];
        expected.sort_unstable();
        assert_eq!(index.unit_keys_intersecting_ranges(&[both]), expected);
    }

    #[test]
    fn interior_removal_larger_than_the_index_walks_its_regions() {
        let cache = BlockCache::default();
        let domain = sample_key(0x1000).domain;
        cache.record_interior_page(
            domain,
            ExecutableRange {
                start: 0x1000,
                end: 0x3000,
            },
            0x1800,
        );
        cache.record_interior_page(
            domain,
            ExecutableRange {
                start: 0x40_0000_0000,
                end: 0x40_0000_2000,
            },
            0x40_0000_0800,
        );

        // Covers the first record only, across far more regions than are indexed.
        cache.remove_interior_records_covered_by(&[GuestRange {
            start: 0,
            end: 0x3f_0000_0000,
        }]);
        let coverage = cache.coverage.lock();
        assert!(
            !coverage
                .interior_regions
                .contains_key(&interior_region_key(0x1000))
        );
        assert_eq!(
            coverage.interior_regions[&interior_region_key(0x40_0000_0000)].len(),
            1
        );
    }

    #[test]
    fn cover_removal_handles_repeated_pages_and_preserves_other_domains() {
        let cache = BlockCache::default();
        let domain = sample_key(0x1000).domain;
        let mut other_domain = domain;
        other_domain.guest_profile += 1;
        let primary = sample_block(1, 0x1000, 0x1010);
        let unit = CompiledUnit::new_with_ranges(
            primary,
            vec![primary].into_boxed_slice(),
            vec![
                GuestRange {
                    start: 0x1000,
                    end: 0x2010,
                },
                GuestRange {
                    start: 0x1800,
                    end: 0x2020,
                },
            ]
            .into_boxed_slice(),
        );
        let survivor = sample_unit(sample_block(2, 0x2800, 0x2810), &[]);
        cache.insert_cover_records_for_unit(domain, &unit);
        cache.insert_cover_records_for_unit(other_domain, &unit);
        cache.insert_cover_records_for_unit(domain, &survivor);
        cache.remove_cover_records_for_unit(domain, &unit);
        assert!(cache.find_covering_unit_start(domain, 0x1000).is_none());
        assert!(
            cache
                .find_covering_unit_start(other_domain, 0x1000)
                .is_some()
        );
        assert!(cache.find_covering_unit_start(domain, 0x2800).is_some());
        cache.remove_cover_records_for_unit(other_domain, &unit);
        assert!(
            !cache
                .coverage
                .lock()
                .pages
                .contains_key(&cover_page(0x1000))
        );
        assert!(cache.find_covering_unit_start(domain, 0x2800).is_some());
        cache.remove_cover_records_for_unit(domain, &survivor);
        assert!(cache.coverage.lock().pages.is_empty());
    }

    #[test]
    fn interior_counts_stay_separate_from_unit_coverage() {
        let cache = BlockCache::default();
        let domain = sample_key(0x1000).domain;
        let mut other_domain = domain;
        other_domain.guest_profile += 1;
        let range = ExecutableRange {
            start: 1 << INTERIOR_REGION_SHIFT,
            end: (1 << INTERIOR_REGION_SHIFT) + 0x8000,
        };
        assert_eq!(cover_page(0x1000), interior_region_key(range.start));
        let _ = cache.publish_unit(domain, sample_unit(sample_block(1, 0x1000, 0x1010), &[]));

        cache.record_interior_page(domain, range, range.start);
        cache.record_interior_page(domain, range, range.start + 1);
        cache.record_interior_page(other_domain, range, range.start + 0x1000);
        cache.record_interior_page(
            domain,
            ExecutableRange {
                start: range.start,
                end: range.end - 1,
            },
            range.start + 0x2000,
        );
        let key = interior_region_key(range.start);
        assert_eq!(cache.coverage.lock().interior_regions[&key].len(), 3);
        assert_eq!(
            cache.entry_compile_profile::<2, 2>(domain, range.start, true),
            (EntryCompilePressure::None, false)
        );
        cache.record_interior_page(domain, range, range.start + 0x1000);
        assert_eq!(
            cache.entry_compile_profile::<2, 2>(domain, range.start, true),
            (EntryCompilePressure::None, true)
        );
        assert_eq!(
            cache.entry_compile_profile::<2, 2>(domain, range.start, false),
            (EntryCompilePressure::None, false)
        );
        assert_eq!(
            cache.entry_compile_profile::<2, 2>(other_domain, range.start, true),
            (EntryCompilePressure::None, false)
        );
        assert_eq!(
            cache.entry_compile_profile::<2, 2>(domain, 0x1000, true),
            (EntryCompilePressure::Overlap, false)
        );
        assert!(
            cache
                .unit_keys_intersecting_ranges(&[GuestRange {
                    start: range.start,
                    end: range.end,
                }])
                .is_empty()
        );
        assert_eq!(cache.invalidate_all_with(|_| {}), 1);
        let coverage = cache.coverage.lock();
        assert!(coverage.pages.is_empty());
        assert!(coverage.interior_regions.is_empty());
    }

    #[test]
    fn interior_removal_requires_full_coverage_and_tolerates_repeated_ranges() {
        let cache = BlockCache::default();
        let domain = sample_key(0x1000).domain;
        cache.record_interior_page(
            domain,
            ExecutableRange {
                start: 0x1000,
                end: 0x3000,
            },
            0x1800,
        );
        cache.record_interior_page(
            domain,
            ExecutableRange {
                start: 0x4000,
                end: 0x6000,
            },
            0x4800,
        );
        let key = interior_region_key(0x1000);
        cache.remove_interior_records_covered_by(&[GuestRange {
            start: 0x1000,
            end: 0x2000,
        }]);
        assert_eq!(cache.coverage.lock().interior_regions[&key].len(), 2);
        let range = GuestRange {
            start: 0x1000,
            end: 0x3000,
        };
        cache.remove_interior_records_covered_by(&[range, range]);
        assert_eq!(cache.coverage.lock().interior_regions[&key].len(), 1);
        let range = GuestRange {
            start: 0x4000,
            end: 0x6000,
        };
        cache.remove_interior_records_covered_by(&[range, range]);
        assert!(!cache.coverage.lock().interior_regions.contains_key(&key));
    }
}
