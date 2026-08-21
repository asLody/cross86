use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

const DRAINING: usize = 1;
const WRITER: usize = 2;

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
pub(super) enum PendingInvalidationAction {
    All,
    Range {
        start: u64,
        end: u64,
        kind: InvalidationKind,
    },
}

pub(super) struct PendingInvalidations {
    state: AtomicUsize,
    start: AtomicU64,
    end: AtomicU64,
    all: AtomicBool,
    frontend_cache: AtomicBool,
    non_reusable: AtomicBool,
}

impl PendingInvalidations {
    pub(super) const fn new() -> Self {
        Self {
            state: AtomicUsize::new(0),
            start: AtomicU64::new(u64::MAX),
            end: AtomicU64::new(0),
            all: AtomicBool::new(false),
            frontend_cache: AtomicBool::new(false),
            non_reusable: AtomicBool::new(false),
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

        self.start.fetch_min(start, Ordering::Relaxed);
        self.end.fetch_max(end, Ordering::Relaxed);
        if kind.invalidates_frontend_cache() {
            self.frontend_cache.store(true, Ordering::Relaxed);
        }
        if !kind.reusable() {
            self.non_reusable.store(true, Ordering::Relaxed);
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
        let start = self.start.swap(u64::MAX, Ordering::Relaxed);
        let end = self.end.swap(0, Ordering::Relaxed);
        let frontend_cache = self.frontend_cache.swap(false, Ordering::Relaxed);
        let reusable = !self.non_reusable.swap(false, Ordering::Relaxed);
        self.state.store(0, Ordering::Release);

        if all {
            Some(PendingInvalidationAction::All)
        } else if start < end {
            let kind = match (frontend_cache, reusable) {
                (false, _) => InvalidationKind::Engine,
                (true, true) => InvalidationKind::ReusableCode,
                (true, false) => InvalidationKind::Code,
            };
            Some(PendingInvalidationAction::Range { start, end, kind })
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesces_reusable_code_ranges() {
        let pending = PendingInvalidations::new();
        pending.record_range(0x2000, 0x4000, InvalidationKind::ReusableCode);
        pending.record_range(0x1000, 0x3000, InvalidationKind::ReusableCode);

        assert_eq!(
            pending.take(),
            Some(PendingInvalidationAction::Range {
                start: 0x1000,
                end: 0x4000,
                kind: InvalidationKind::ReusableCode,
            })
        );
    }

    #[test]
    fn mixed_range_kinds_become_code_invalidation() {
        let pending = PendingInvalidations::new();
        pending.record_range(0x1000, 0x2000, InvalidationKind::ReusableCode);
        pending.record_range(0x3000, 0x4000, InvalidationKind::Engine);

        assert_eq!(
            pending.take(),
            Some(PendingInvalidationAction::Range {
                start: 0x1000,
                end: 0x4000,
                kind: InvalidationKind::Code,
            })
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
}
