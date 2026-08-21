use core::hint::spin_loop;
use core::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug, Default)]
pub(super) struct CacheInvalidationLock {
    // Block-cache reads are much hotter than SMC invalidation. Keep the read
    // side to a pair of atomics, while invalidation blocks new readers and
    // waits for active readers to leave before mutating cache indexes in place.
    invalidating: AtomicUsize,
    readers: AtomicUsize,
    generation: AtomicUsize,
}

impl CacheInvalidationLock {
    #[must_use]
    #[inline]
    pub(super) fn read(&self) -> CacheReadGuard<'_> {
        self.read_until(|| true)
    }

    #[must_use]
    #[inline]
    pub(super) fn generation(&self) -> usize {
        self.generation.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn advance_generation(&self) {
        self.generation.fetch_add(1, Ordering::Release);
    }

    #[must_use]
    fn read_until(&self, ready: impl Fn() -> bool) -> CacheReadGuard<'_> {
        loop {
            while self.invalidating.load(Ordering::Acquire) != 0 || !ready() {
                spin_loop();
            }
            self.readers.fetch_add(1, Ordering::Acquire);
            if self.invalidating.load(Ordering::Acquire) == 0 && ready() {
                return CacheReadGuard {
                    invalidation_lock: self,
                };
            }
            self.readers.fetch_sub(1, Ordering::Release);
            spin_loop();
        }
    }

    #[must_use]
    pub(super) fn invalidation(&self) -> CacheInvalidationGuard<'_> {
        while self
            .invalidating
            .compare_exchange_weak(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            spin_loop();
        }
        while self.readers.load(Ordering::Acquire) != 0 {
            spin_loop();
        }
        CacheInvalidationGuard {
            invalidation_lock: self,
        }
    }
}

pub(crate) struct CacheReadGuard<'a> {
    invalidation_lock: &'a CacheInvalidationLock,
}

impl Drop for CacheReadGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.invalidation_lock
            .readers
            .fetch_sub(1, Ordering::Release);
    }
}

pub(super) struct CacheInvalidationGuard<'a> {
    invalidation_lock: &'a CacheInvalidationLock,
}

impl Drop for CacheInvalidationGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.invalidation_lock.advance_generation();
        self.invalidation_lock
            .invalidating
            .store(0, Ordering::Release);
    }
}
