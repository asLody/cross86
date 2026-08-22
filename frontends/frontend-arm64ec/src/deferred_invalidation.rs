use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};

const DRAINING: usize = 1;
const WRITER: usize = 2;
const MAX_PENDING_RANGES: usize = 256;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum InvalidationKind {
    Engine,
    Code,
    ReusableCode,
}

impl InvalidationKind {
    #[inline]
    pub(super) const fn invalidates_frontend_cache(self) -> bool {
        !matches!(self, Self::Engine)
    }

    #[inline]
    pub(super) const fn reusable(self) -> bool {
        matches!(self, Self::ReusableCode)
    }

    const fn merge(self, other: Self) -> Self {
        if matches!(self, Self::Code) || matches!(other, Self::Code) {
            Self::Code
        } else if matches!(self, Self::ReusableCode) || matches!(other, Self::ReusableCode) {
            Self::ReusableCode
        } else {
            Self::Engine
        }
    }

    const fn encode(self) -> u8 {
        match self {
            Self::Engine => 0,
            Self::Code => 1,
            Self::ReusableCode => 2,
        }
    }

    const fn decode(value: u8) -> Self {
        match value {
            1 => Self::Code,
            2 => Self::ReusableCode,
            _ => Self::Engine,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct PendingRange {
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) kind: InvalidationKind,
}

struct PendingRangeSlot {
    start: AtomicU64,
    end: AtomicU64,
    kind: AtomicU8,
}

impl PendingRangeSlot {
    const fn new() -> Self {
        Self {
            start: AtomicU64::new(0),
            end: AtomicU64::new(0),
            kind: AtomicU8::new(0),
        }
    }

    fn store(&self, range: PendingRange) {
        self.start.store(range.start, Ordering::Relaxed);
        self.end.store(range.end, Ordering::Relaxed);
        self.kind.store(range.kind.encode(), Ordering::Relaxed);
    }

    fn load(&self) -> PendingRange {
        PendingRange {
            start: self.start.load(Ordering::Relaxed),
            end: self.end.load(Ordering::Relaxed),
            kind: InvalidationKind::decode(self.kind.load(Ordering::Relaxed)),
        }
    }
}

#[derive(Debug, Eq, PartialEq)]
pub(super) enum PendingInvalidationAction {
    All,
    Ranges(Vec<PendingRange>),
}

pub(super) struct PendingInvalidations {
    state: AtomicUsize,
    range_count: AtomicUsize,
    all: AtomicBool,
    ranges: [PendingRangeSlot; MAX_PENDING_RANGES],
}

impl PendingInvalidations {
    pub(super) const fn new() -> Self {
        Self {
            state: AtomicUsize::new(0),
            range_count: AtomicUsize::new(0),
            all: AtomicBool::new(false),
            ranges: [const { PendingRangeSlot::new() }; MAX_PENDING_RANGES],
        }
    }

    pub(super) fn record_range(&self, start: u64, end: u64, kind: InvalidationKind) {
        if start >= end {
            return;
        }

        let mut state = self.state.load(Ordering::Acquire);
        loop {
            if state & DRAINING != 0 {
                // Wine invokes memory notifications while holding internal locks.
                // Never wait for the dispatcher-side drain; a later full flush is
                // conservative and keeps the callback lock-free.
                self.all.store(true, Ordering::Release);
                return;
            }
            match self.state.compare_exchange_weak(
                state,
                state + WRITER,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(updated) => state = updated,
            }
        }

        let index = self.range_count.fetch_add(1, Ordering::Relaxed);
        if let Some(slot) = self.ranges.get(index) {
            slot.store(PendingRange { start, end, kind });
        } else {
            // A bounded callback path must not allocate or wait while Wine holds
            // its loader locks. Preserve correctness by flushing on the next drain.
            self.all.store(true, Ordering::Release);
        }
        self.state.fetch_sub(WRITER, Ordering::Release);
    }

    pub(super) fn record_all(&self) {
        self.all.store(true, Ordering::Release);
    }

    pub(super) fn take(&self) -> Option<PendingInvalidationAction> {
        self.state
            .compare_exchange(0, DRAINING, Ordering::AcqRel, Ordering::Acquire)
            .ok()?;

        let all = self.all.swap(false, Ordering::AcqRel);
        let count = self.range_count.swap(0, Ordering::Relaxed);
        let mut ranges = Vec::with_capacity(count.min(MAX_PENDING_RANGES));
        if !all {
            ranges.extend(
                self.ranges[..count.min(MAX_PENDING_RANGES)]
                    .iter()
                    .map(PendingRangeSlot::load),
            );
        }
        self.state.store(0, Ordering::Release);

        if all {
            Some(PendingInvalidationAction::All)
        } else {
            ranges.sort_unstable_by_key(|range| (range.start, range.end));
            let mut merged: Vec<PendingRange> = Vec::with_capacity(ranges.len());
            for range in ranges {
                if let Some(previous) = merged.last_mut()
                    && previous.end >= range.start
                {
                    previous.end = previous.end.max(range.end);
                    previous.kind = previous.kind.merge(range.kind);
                } else {
                    merged.push(range);
                }
            }
            (!merged.is_empty()).then_some(PendingInvalidationAction::Ranges(merged))
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn coalesces_reusable_code_ranges() {
        let pending = PendingInvalidations::new();
        pending.record_range(0x2000, 0x4000, InvalidationKind::ReusableCode);
        pending.record_range(0x1000, 0x3000, InvalidationKind::ReusableCode);

        assert_eq!(
            pending.take(),
            Some(PendingInvalidationAction::Ranges(vec![PendingRange {
                start: 0x1000,
                end: 0x4000,
                kind: InvalidationKind::ReusableCode,
            }]))
        );
    }

    #[test]
    fn disjoint_ranges_remain_precise() {
        let pending = PendingInvalidations::new();
        pending.record_range(0x1000, 0x2000, InvalidationKind::ReusableCode);
        pending.record_range(0x3000, 0x4000, InvalidationKind::Engine);

        assert_eq!(
            pending.take(),
            Some(PendingInvalidationAction::Ranges(vec![
                PendingRange {
                    start: 0x1000,
                    end: 0x2000,
                    kind: InvalidationKind::ReusableCode,
                },
                PendingRange {
                    start: 0x3000,
                    end: 0x4000,
                    kind: InvalidationKind::Engine,
                },
            ]))
        );
    }

    #[test]
    fn overlapping_kinds_use_the_strongest_invalidation() {
        let pending = PendingInvalidations::new();
        pending.record_range(0x1000, 0x3000, InvalidationKind::ReusableCode);
        pending.record_range(0x2000, 0x4000, InvalidationKind::Code);

        assert_eq!(
            pending.take(),
            Some(PendingInvalidationAction::Ranges(vec![PendingRange {
                start: 0x1000,
                end: 0x4000,
                kind: InvalidationKind::Code,
            }]))
        );
    }

    #[test]
    fn full_invalidation_supersedes_ranges() {
        let pending = PendingInvalidations::new();
        pending.record_range(0x1000, 0x2000, InvalidationKind::Code);
        pending.record_all();

        assert_eq!(pending.take(), Some(PendingInvalidationAction::All));
        assert_eq!(pending.take(), None);
    }

    #[test]
    fn record_during_drain_falls_back_to_full_invalidation() {
        let pending = PendingInvalidations::new();
        pending.state.store(DRAINING, Ordering::Relaxed);
        pending.record_range(0x1000, 0x2000, InvalidationKind::Code);
        pending.state.store(0, Ordering::Release);

        assert_eq!(pending.take(), Some(PendingInvalidationAction::All));
    }

    #[test]
    fn range_overflow_falls_back_to_full_invalidation() {
        let pending = PendingInvalidations::new();
        for index in 0..=MAX_PENDING_RANGES {
            let start = (index as u64) << 12;
            pending.record_range(start, start + 0x1000, InvalidationKind::Code);
        }

        assert_eq!(pending.take(), Some(PendingInvalidationAction::All));
    }
}
