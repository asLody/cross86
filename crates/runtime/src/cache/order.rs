use alloc::collections::VecDeque;
use hashbrown::HashMap;

use super::{CompactCacheKey, StoredUnit};

const COMPACT_MIN: usize = 4096;

#[derive(Debug, Default)]
pub(super) struct UnitOrder {
    next_publication: u64,
    entries: VecDeque<(CompactCacheKey, u64)>,
    publications: HashMap<CompactCacheKey, u64>,
}

impl UnitOrder {
    pub(super) fn next_publication(&mut self) -> u64 {
        let publication = self.next_publication;
        self.next_publication = publication.wrapping_add(1);
        publication
    }

    pub(super) fn record(
        &mut self,
        key: CompactCacheKey,
        publication: u64,
        units: &HashMap<CompactCacheKey, StoredUnit>,
    ) {
        self.publications.insert(key, publication);
        self.entries.push_back((key, publication));
        let limit = units.len().saturating_mul(2);
        if (self.entries.len() >= COMPACT_MIN && self.entries.len() > limit)
            || (self.publications.len() >= COMPACT_MIN && self.publications.len() > limit)
        {
            self.publications.retain(|k, _| units.contains_key(k));
            let publications = &self.publications;
            self.entries.retain(|&(key, publication)| {
                units.contains_key(&key) && publications.get(&key) == Some(&publication)
            });
        }
    }

    pub(super) fn pop_current(
        &mut self,
        units: &HashMap<CompactCacheKey, StoredUnit>,
    ) -> Option<CompactCacheKey> {
        while let Some((key, publication)) = self.entries.pop_front() {
            if self.is_current(units, key, publication) {
                self.publications.remove(&key);
                return Some(key);
            }
            if !units.contains_key(&key) && self.publications.get(&key) == Some(&publication) {
                self.publications.remove(&key);
            }
        }
        None
    }

    fn is_current(
        &self,
        units: &HashMap<CompactCacheKey, StoredUnit>,
        key: CompactCacheKey,
        publication: u64,
    ) -> bool {
        units.contains_key(&key) && self.publications.get(&key) == Some(&publication)
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.publications.clear();
    }

    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::{CompiledBlock, CompiledUnit, HostBlockId};
    use core::num::NonZeroU64;

    fn record(key: CompactCacheKey) -> StoredUnit {
        let host = HostBlockId::new(NonZeroU64::MIN);
        let block = CompiledBlock {
            guest_start: key.guest_rip,
            guest_end: key.guest_rip + 1,
            code_start: host,
            entry: host,
            code_len_bytes: 4,
            split_offset: 0,
            gap_bytes: 0,
            instruction_count: 1,
            chained_entry_offset: 0,
            direct_link_valid: false,
            cache_entry_valid: true,
            cache_entry_offset: 0,
            cut_at_budget: false,
        };
        StoredUnit::from_unit(CompiledUnit::new(
            block,
            alloc::vec![block].into_boxed_slice(),
        ))
    }

    #[test]
    fn compaction_keeps_live_publications_in_order() {
        let first = CompactCacheKey::default();
        let second = CompactCacheKey {
            guest_rip: 1,
            ..first
        };
        let mut order = UnitOrder::default();
        let mut units = HashMap::new();
        let publication = order.next_publication();
        units.insert(first, record(first));
        order.record(first, publication, &units);
        units.insert(second, record(second));
        for _ in 1..COMPACT_MIN {
            let publication = order.next_publication();
            order.record(second, publication, &units);
        }
        assert_eq!(order.entries.len(), 2);
        assert_eq!(order.pop_current(&units), Some(first));
        assert_eq!(order.pop_current(&units), Some(second));
        assert_eq!(order.pop_current(&units), None);
    }

    #[test]
    fn removed_records_are_skipped_and_clear_keeps_sequence() {
        let key = CompactCacheKey::default();
        let mut order = UnitOrder::default();
        let mut units = HashMap::new();
        let publication = order.next_publication();
        units.insert(key, record(key));
        order.record(key, publication, &units);
        units.clear();
        assert_eq!(order.pop_current(&units), None);
        order.clear();
        assert_eq!(order.next_publication(), publication + 1);
        order.next_publication = u64::MAX;
        assert_eq!(order.next_publication(), u64::MAX);
        assert_eq!(order.next_publication(), 0);
    }

    #[test]
    fn stored_unit_round_trips_compact_multi_entry_and_overflow() {
        let host = HostBlockId::new(NonZeroU64::new(0x1000_0000).unwrap());
        let primary = CompiledBlock {
            guest_start: 0x40_0000,
            guest_end: 0x40_0100,
            code_start: host,
            entry: host,
            code_len_bytes: 256,
            split_offset: 128,
            gap_bytes: 4096,
            instruction_count: 12,
            chained_entry_offset: 16,
            direct_link_valid: true,
            cache_entry_valid: true,
            cache_entry_offset: 8,
            cut_at_budget: false,
        };
        let secondary = CompiledBlock {
            guest_start: 0x40_0040,
            entry: HostBlockId::new(NonZeroU64::new(0x1000_0040).unwrap()),
            chained_entry_offset: 72,
            cache_entry_offset: 68,
            direct_link_valid: false,
            ..primary
        };
        let single_unit = CompiledUnit::from_primary_entries(primary, alloc::vec![], &[], None)
            .with_callret_pushes(false);
        let stored_single = StoredUnit::from_unit(single_unit.clone());
        assert_eq!(stored_single.entry_count(), 1);
        assert_eq!(stored_single.into_unit(primary.guest_start), single_unit);

        let multi_unit = CompiledUnit::from_primary_entries(
            primary,
            alloc::vec![primary, secondary],
            &[
                crate::block::GuestRange {
                    start: 0x40_0000,
                    end: 0x40_0080,
                },
                crate::block::GuestRange {
                    start: 0x40_0090,
                    end: 0x40_0100,
                },
            ],
            None,
        );
        let stored_multi = StoredUnit::from_unit(multi_unit.clone());
        assert_eq!(stored_multi.entry_count(), 2);
        assert_eq!(stored_multi.into_unit(primary.guest_start), multi_unit);

        let wide_primary = CompiledBlock {
            guest_start: 0x1000,
            guest_end: 0x2_0000_1000,
            ..primary
        };
        let wide_unit =
            CompiledUnit::new(wide_primary, alloc::vec![wide_primary].into_boxed_slice());
        let stored_wide = StoredUnit::from_unit(wide_unit.clone());
        assert_eq!(stored_wide.into_unit(wide_primary.guest_start), wide_unit);
    }
}
