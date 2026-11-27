use alloc::collections::VecDeque;
use hashbrown::HashMap;

use super::{CompactCacheKey, UnitRecord};

const COMPACT_MIN: usize = 4096;

#[derive(Debug, Default)]
pub(super) struct UnitOrder {
    next_publication: u64,
    entries: VecDeque<(CompactCacheKey, u64)>,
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
        units: &HashMap<CompactCacheKey, UnitRecord>,
    ) {
        self.entries.push_back((key, publication));
        if self.entries.len() >= COMPACT_MIN && self.entries.len() > units.len().saturating_mul(2) {
            self.entries
                .retain(|&(key, publication)| Self::is_current(units, key, publication));
        }
    }

    pub(super) fn pop_current(
        &mut self,
        units: &HashMap<CompactCacheKey, UnitRecord>,
    ) -> Option<CompactCacheKey> {
        while let Some((key, publication)) = self.entries.pop_front() {
            if Self::is_current(units, key, publication) {
                return Some(key);
            }
        }
        None
    }

    fn is_current(
        units: &HashMap<CompactCacheKey, UnitRecord>,
        key: CompactCacheKey,
        publication: u64,
    ) -> bool {
        units
            .get(&key)
            .is_some_and(|record| record.publication == publication)
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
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

    fn record(key: CompactCacheKey, publication: u64) -> UnitRecord {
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
        UnitRecord {
            unit: CompiledUnit::new(block, alloc::vec![block].into_boxed_slice()),
            publication,
        }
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
        units.insert(first, record(first, publication));
        order.record(first, publication, &units);
        units.insert(second, record(second, 0));
        for _ in 1..COMPACT_MIN {
            let publication = order.next_publication();
            units.get_mut(&second).unwrap().publication = publication;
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
        units.insert(key, record(key, publication));
        order.record(key, publication, &units);
        units.clear();
        assert_eq!(order.pop_current(&units), None);
        order.clear();
        assert_eq!(order.next_publication(), publication + 1);
        order.next_publication = u64::MAX;
        assert_eq!(order.next_publication(), u64::MAX);
        assert_eq!(order.next_publication(), 0);
    }
}
