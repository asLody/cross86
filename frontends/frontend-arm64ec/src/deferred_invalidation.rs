use alloc::vec::Vec;
use core::sync::atomic::{AtomicU8, Ordering};

use crossbeam_queue::ArrayQueue;
use spin::Mutex;

const MAX_PENDING_RANGES: usize = 4096;
const DRAIN_IN_PROGRESS: u8 = 1 << 0;
const INVALIDATE_ALL: u8 = 1 << 1;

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
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct PendingRange {
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) kind: InvalidationKind,
}

#[derive(Copy, Clone)]
struct RangeEvent {
    position: u64,
    kind: InvalidationKind,
    starts: bool,
}

#[derive(Default)]
struct ActiveInvalidations {
    non_reusable: usize,
    reusable: usize,
    frontend_cache: usize,
}

impl ActiveInvalidations {
    fn update(&mut self, event: RangeEvent) {
        match event.kind {
            InvalidationKind::Engine => update_count(&mut self.non_reusable, event.starts),
            InvalidationKind::Code => {
                update_count(&mut self.non_reusable, event.starts);
                update_count(&mut self.frontend_cache, event.starts);
            }
            InvalidationKind::ReusableCode => {
                update_count(&mut self.reusable, event.starts);
                update_count(&mut self.frontend_cache, event.starts);
            }
        }
    }

    fn kind(&self) -> Option<InvalidationKind> {
        if self.non_reusable != 0 {
            Some(if self.frontend_cache != 0 {
                InvalidationKind::Code
            } else {
                InvalidationKind::Engine
            })
        } else if self.reusable != 0 {
            Some(InvalidationKind::ReusableCode)
        } else {
            None
        }
    }
}

fn update_count(count: &mut usize, increment: bool) {
    if increment {
        *count += 1;
    } else {
        debug_assert_ne!(*count, 0);
        *count -= 1;
    }
}

#[derive(Debug, Eq, PartialEq)]
pub(super) enum PendingInvalidationAction {
    All,
    Ranges(Vec<PendingRange>),
}

pub(super) struct PendingInvalidations {
    state: AtomicU8,
    ranges: ArrayQueue<PendingRange>,
    drain_lock: Mutex<()>,
}

struct DrainInProgress<'a>(&'a AtomicU8);

impl DrainInProgress<'_> {
    fn begin(state: &AtomicU8) -> DrainInProgress<'_> {
        let previous = state.fetch_or(DRAIN_IN_PROGRESS, Ordering::AcqRel);
        debug_assert_eq!(previous & DRAIN_IN_PROGRESS, 0);
        DrainInProgress(state)
    }
}

impl Drop for DrainInProgress<'_> {
    fn drop(&mut self) {
        self.0.fetch_and(!DRAIN_IN_PROGRESS, Ordering::Release);
    }
}

impl PendingInvalidations {
    pub(super) fn new() -> Self {
        Self {
            state: AtomicU8::new(0),
            ranges: ArrayQueue::new(MAX_PENDING_RANGES),
            drain_lock: Mutex::new(()),
        }
    }

    pub(super) fn record_range(&self, start: u64, end: u64, kind: InvalidationKind) {
        if start >= end {
            return;
        }

        if self.ranges.push(PendingRange { start, end, kind }).is_err() {
            // A bounded callback path must not allocate or wait while Wine holds
            // its loader locks. Preserve correctness by flushing on the next drain.
            self.state.fetch_or(INVALIDATE_ALL, Ordering::Release);
        }
    }

    pub(super) fn record_all(&self) {
        self.state.fetch_or(INVALIDATE_ALL, Ordering::Release);
    }

    pub(super) fn drain(&self, mut apply: impl FnMut(PendingInvalidationAction)) {
        if !self.needs_drain() {
            return;
        }

        // Only dispatcher threads take this lock. Wine notification callbacks
        // remain lock-free, while no dispatcher can enter translated code after
        // observing an emptied queue but before another dispatcher applies it.
        let _drain = self.drain_lock.lock();
        let _in_progress = DrainInProgress::begin(&self.state);
        while let Some(action) = self.take() {
            apply(action);
        }
    }

    fn needs_drain(&self) -> bool {
        !self.ranges.is_empty() || self.state.load(Ordering::Acquire) != 0
    }

    fn take(&self) -> Option<PendingInvalidationAction> {
        let all = self.state.fetch_and(!INVALIDATE_ALL, Ordering::AcqRel) & INVALIDATE_ALL != 0;
        let count = self.ranges.len();
        let mut events = Vec::with_capacity(if all { 0 } else { count * 2 });
        for _ in 0..count {
            let Some(range) = self.ranges.pop() else {
                break;
            };
            if !all {
                events.push(RangeEvent {
                    position: range.start,
                    kind: range.kind,
                    starts: true,
                });
                events.push(RangeEvent {
                    position: range.end,
                    kind: range.kind,
                    starts: false,
                });
            }
        }

        if all {
            Some(PendingInvalidationAction::All)
        } else {
            events.sort_unstable_by_key(|event| event.position);
            let mut previous = events.first()?.position;
            let mut active = ActiveInvalidations::default();
            let mut merged: Vec<PendingRange> = Vec::with_capacity(events.len());
            let mut index = 0;
            while index < events.len() {
                let position = events[index].position;
                if previous < position {
                    if let Some(kind) = active.kind() {
                        if let Some(last) = merged.last_mut()
                            && last.end == previous
                            && last.kind == kind
                        {
                            last.end = position;
                        } else {
                            merged.push(PendingRange {
                                start: previous,
                                end: position,
                                kind,
                            });
                        }
                    }
                }
                while index < events.len() && events[index].position == position {
                    active.update(events[index]);
                    index += 1;
                }
                previous = position;
            }
            debug_assert!(active.kind().is_none());
            (!merged.is_empty()).then_some(PendingInvalidationAction::Ranges(merged))
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use alloc::sync::Arc;
    use alloc::vec;
    use core::sync::atomic::{AtomicUsize, Ordering};

    use std::thread;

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
    fn overlapping_kinds_preserve_exact_invalidation_semantics() {
        let pending = PendingInvalidations::new();
        pending.record_range(0x1000, 0x3000, InvalidationKind::ReusableCode);
        pending.record_range(0x2000, 0x4000, InvalidationKind::Code);

        assert_eq!(
            pending.take(),
            Some(PendingInvalidationAction::Ranges(vec![
                PendingRange {
                    start: 0x1000,
                    end: 0x2000,
                    kind: InvalidationKind::ReusableCode,
                },
                PendingRange {
                    start: 0x2000,
                    end: 0x4000,
                    kind: InvalidationKind::Code,
                },
            ]))
        );
    }

    #[test]
    fn engine_and_reusable_overlap_requires_non_reusable_frontend_invalidation() {
        let pending = PendingInvalidations::new();
        pending.record_range(0x1000, 0x3000, InvalidationKind::Engine);
        pending.record_range(0x2000, 0x4000, InvalidationKind::ReusableCode);

        assert_eq!(
            pending.take(),
            Some(PendingInvalidationAction::Ranges(vec![
                PendingRange {
                    start: 0x1000,
                    end: 0x2000,
                    kind: InvalidationKind::Engine,
                },
                PendingRange {
                    start: 0x2000,
                    end: 0x3000,
                    kind: InvalidationKind::Code,
                },
                PendingRange {
                    start: 0x3000,
                    end: 0x4000,
                    kind: InvalidationKind::ReusableCode,
                },
            ]))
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
    fn drain_processes_notifications_arriving_during_invalidation() {
        let pending = PendingInvalidations::new();
        pending.record_range(0x1000, 0x2000, InvalidationKind::Code);

        let mut actions = 0;
        pending.drain(|_| {
            actions += 1;
            if actions == 1 {
                pending.record_range(0x3000, 0x4000, InvalidationKind::Code);
            }
        });

        assert_eq!(actions, 2);
        assert_eq!(pending.take(), None);
    }

    #[test]
    fn active_drain_keeps_an_empty_queue_on_the_slow_path() {
        let pending = PendingInvalidations::new();
        pending.record_range(0x1000, 0x2000, InvalidationKind::Code);

        pending.drain(|_| {
            assert!(pending.ranges.is_empty());
            assert!(pending.needs_drain());
        });

        assert!(!pending.needs_drain());
    }

    #[test]
    fn concurrent_record_and_take_preserves_every_range() {
        const PRODUCERS: usize = 4;
        const RANGES_PER_PRODUCER: usize = 512;

        let pending = Arc::new(PendingInvalidations::new());
        let completed = Arc::new(AtomicUsize::new(0));
        let mut producers = Vec::new();
        for producer in 0..PRODUCERS {
            let pending = Arc::clone(&pending);
            let completed = Arc::clone(&completed);
            producers.push(thread::spawn(move || {
                for index in 0..RANGES_PER_PRODUCER {
                    let id = producer * RANGES_PER_PRODUCER + index;
                    let start = (id as u64) << 13;
                    pending.record_range(start, start + 0x1000, InvalidationKind::Code);
                }
                completed.fetch_add(1, Ordering::Release);
            }));
        }

        let mut observed = 0;
        while completed.load(Ordering::Acquire) != PRODUCERS {
            if let Some(action) = pending.take() {
                match action {
                    PendingInvalidationAction::Ranges(ranges) => observed += ranges.len(),
                    PendingInvalidationAction::All => {
                        panic!("bounded producer set must not overflow")
                    }
                }
            }
            thread::yield_now();
        }
        for producer in producers {
            producer.join().unwrap();
        }
        while let Some(action) = pending.take() {
            match action {
                PendingInvalidationAction::Ranges(ranges) => observed += ranges.len(),
                PendingInvalidationAction::All => panic!("bounded producer set must not overflow"),
            }
        }

        assert_eq!(observed, PRODUCERS * RANGES_PER_PRODUCER);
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
