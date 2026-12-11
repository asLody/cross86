use super::SmcFaultResult;
use crate::backend::{Backend, CodeValidation, Frontend};
use crate::block::{CompiledUnit, GuestRange};
use crate::cache::{CacheKey, CachedUnit};
use crate::engine::Engine;
use crate::telemetry::Cross86Telemetry;
use alloc::{vec, vec::Vec};
use core::sync::atomic::Ordering;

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
        self.clear_ret_caches();
        let removed = self.cache.invalidate_all_and_then(
            |unit| self.retire_cached_unit(&unit),
            || {
                if self.reusable_code_non_empty.load(Ordering::Acquire) {
                    let mut reusable = self.reusable_code.lock();
                    reusable.clear();
                    self.reusable_code_non_empty.store(false, Ordering::Release);
                }
                if let Some(ref tracker) = self.smc_tracker {
                    tracker.lock().clear();
                }
            },
        );
        self.invalidate_callret_stacks();
        Cross86Telemetry.increment(&Cross86Telemetry.global_invalidate_requests);
        Cross86Telemetry.add(&Cross86Telemetry.global_invalidate_removed, removed);
        removed
    }

    #[inline]
    pub fn invalidate_guest_range(&self, start: u64, end: u64) -> usize {
        if start >= end {
            return 0;
        }
        let range = GuestRange { start, end };
        let (retired, (), _) = self.cache.detach_selected_guest_ranges(
            || vec![range],
            |unit| self.detach_cached_unit(unit),
            |_, units| {
                if self.reusable_code_non_empty.load(Ordering::Acquire) {
                    let mut reusable = self.reusable_code.lock();
                    reusable.discard(&[range]);
                    self.reusable_code_non_empty
                        .store(!reusable.is_empty(), Ordering::Release);
                }
                if !units.is_empty() {
                    self.invalidate_callret_stacks();
                }
            },
        );
        let removed = retired.len();
        for unit in &retired {
            self.finish_retired_unit(unit);
        }
        if let Some(ref tracker) = self.smc_tracker {
            tracker.lock().forget_code_range(start, end);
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
        let (retired, (), generation) = self.cache.detach_selected_guest_ranges(
            || vec![range],
            |unit| self.detach_cached_unit(unit),
            |_, units| {
                if units.iter().any(|unit| unit.unit.pushes_callret()) {
                    self.invalidate_callret_stacks();
                }
            },
        );
        let removed = retired.len();
        self.remember_retired_versions(retired, generation);
        if let Some(ref tracker) = self.smc_tracker {
            tracker.lock().forget_code_range(start, end);
        }
        Cross86Telemetry.increment(&Cross86Telemetry.range_invalidate_requests);
        Cross86Telemetry.add(&Cross86Telemetry.range_invalidate_removed, removed);
        removed
    }

    /// Query guest permissions without exposing temporary SMC write guards.
    pub fn query_memory_perms(
        &self,
        guest_addr: u64,
    ) -> Result<crate::backend::MemoryPerms, crate::backend::FrontendMemoryError> {
        if let Some(tracker) = &self.smc_tracker {
            return tracker
                .lock()
                .guest_memory_perms(&self.frontend, guest_addr);
        }
        self.frontend.query_memory_perms(guest_addr)
    }

    #[must_use]
    pub fn has_smc_write_guard(&self, guest_addr: u64) -> bool {
        self.smc_tracker
            .as_ref()
            .is_some_and(|tracker| tracker.lock().is_write_guarded(guest_addr))
    }

    pub fn with_smc_tracker<R>(
        &self,
        inspect: impl FnOnce(&crate::smc::SmcTracker) -> R,
    ) -> Option<R> {
        let tracker = self.smc_tracker.as_ref()?.lock();
        Some(inspect(&tracker))
    }

    #[must_use]
    pub fn smc_protect_pending(&self, guest_addr: u64) -> bool {
        self.smc_tracker
            .as_ref()
            .is_some_and(|tracker| tracker.lock().memory_protect_pending(guest_addr))
    }

    pub fn begin_memory_protect(&self, start: u64, end: u64) -> crate::smc::MemoryProtectPrep {
        let Some(tracker) = self.smc_tracker.as_ref() else {
            return crate::smc::MemoryProtectPrep::default();
        };
        if start >= end {
            return crate::smc::MemoryProtectPrep::default();
        }
        let (retired, (), generation) = self.cache.detach_selected_guest_ranges(
            || {
                tracker
                    .lock_for_guarded()
                    .begin_memory_protect_ranges(start, end)
            },
            |unit| self.detach_cached_unit(unit),
            |_, units| {
                if units.iter().any(|unit| unit.unit.pushes_callret()) {
                    self.invalidate_callret_stacks();
                }
            },
        );
        let prep = tracker
            .lock_for_write_fault()
            .restore_memory_protect(start, end);
        self.remember_retired_versions(retired, generation);
        prep
    }

    fn remember_retired_versions(&self, retired: Vec<CachedUnit>, generation: usize) {
        if retired.is_empty() {
            return;
        }
        for unit in &retired {
            self.finish_retired_unit(unit);
        }
        let _cache_read = self.cache.read_guard();
        let mut reusable = self.reusable_code.lock();
        if self.cache.generation() != generation {
            return;
        }
        for unit in retired {
            if unit.unit.code_version().is_some() {
                reusable.remember(unit);
            }
        }
        self.reusable_code_non_empty
            .store(!reusable.is_empty(), Ordering::Release);
    }

    pub fn end_memory_protect(&self, start: u64, end: u64, succeeded: bool) {
        let Some(tracker) = self.smc_tracker.as_ref() else {
            return;
        };
        if succeeded {
            tracker
                .lock_for_guarded()
                .end_memory_protect(start, end, true);
        } else {
            tracker.lock().end_memory_protect(start, end, false);
        }
    }

    pub fn memory_protection_changed(&self, start: u64, end: u64) {
        if let Some(tracker) = &self.smc_tracker {
            tracker
                .lock_for_guarded()
                .memory_protection_changed(start, end);
        }
    }

    pub fn handle_smc_fault(&self, fault_addr: u64) -> Option<SmcFaultResult> {
        let tracker = self.smc_tracker.as_ref()?;
        self.invalidate_smc_fault_and_then(
            || tracker.lock().write_fault_ranges(fault_addr),
            |ranges| {
                tracker
                    .lock_for_write_fault()
                    .open_write_page(fault_addr, ranges)
            },
        )
    }

    pub fn guard_code_write_fault(&self, fault_addr: u64) -> Option<SmcFaultResult> {
        let tracker = self.smc_tracker.as_ref()?;
        self.invalidate_smc_fault_and_then(
            || tracker.lock().code_write_fault_ranges(fault_addr),
            |ranges| {
                tracker
                    .lock_for_guarded()
                    .guard_code_page(fault_addr, ranges)
            },
        )
    }

    fn invalidate_smc_fault_and_then(
        &self,
        select_ranges: impl FnOnce() -> Vec<crate::block::GuestRange>,
        transition: impl FnOnce(&[crate::block::GuestRange]) -> bool,
    ) -> Option<SmcFaultResult> {
        let (retired, handled, generation) = self.cache.detach_selected_guest_ranges(
            select_ranges,
            |unit| self.detach_cached_unit(unit),
            |ranges, units| {
                if units.iter().any(|unit| unit.unit.pushes_callret()) {
                    self.invalidate_callret_stacks();
                }
                transition(ranges)
            },
        );
        let removed = retired.len();
        Cross86Telemetry.increment(&Cross86Telemetry.smc_events);
        Cross86Telemetry.add(&Cross86Telemetry.smc_removed, removed);
        self.remember_retired_versions(retired, generation);
        handled.then_some(SmcFaultResult {
            invalidated: removed,
        })
    }

    pub(super) fn reuse_smc_code(
        &self,
        key: CacheKey,
        validation: CodeValidation,
        generation: usize,
    ) -> bool {
        if !self.reusable_code_non_empty.load(Ordering::Acquire) {
            return false;
        }
        let cached = {
            let _cache_read = self.cache.read_guard();
            if self.cache.generation() != generation {
                return false;
            }
            let mut reusable = self.reusable_code.lock();
            let cached = reusable.take_current(key, &self.frontend, validation);
            self.reusable_code_non_empty
                .store(!reusable.is_empty(), Ordering::Release);
            cached
        };
        let Some(cached) = cached else {
            return false;
        };
        Cross86Telemetry.increment(&Cross86Telemetry.smc_reused);
        let primary = cached.unit.primary_block();
        self.cache
            .publish_unit_with_generation(
                cached.domain,
                cached.unit,
                generation,
                |unit| self.retire_cached_unit(unit),
                |unit| {
                    self.backend.on_block_republished(primary);
                    if let Some(ref tracker) = self.smc_tracker {
                        tracker.register_block(
                            &self.frontend,
                            primary.entry_addr(),
                            &*unit.covered_ranges(),
                        );
                    }
                },
            )
            .is_some()
    }

    pub(super) fn handle_code_mismatch(&self, guest_rip: u64) -> bool {
        let Some(tracker) = self.smc_tracker.as_ref() else {
            return false;
        };
        let ranges = tracker.lock().code_mismatch_ranges(guest_rip);
        if ranges.is_empty() {
            return false;
        }

        let (retired, (), generation) = self.cache.detach_selected_guest_ranges(
            || ranges,
            |unit| self.detach_cached_unit(unit),
            |_, units| {
                // Call/return stacks hold host return targets only inside units
                // whose calls push them.
                if units.iter().any(|unit| unit.unit.pushes_callret()) {
                    self.invalidate_callret_stacks();
                }
            },
        );
        let removed = retired.len();
        Cross86Telemetry.increment(&Cross86Telemetry.code_mismatch_events);
        Cross86Telemetry.add(&Cross86Telemetry.code_mismatch_removed, removed);
        self.remember_retired_versions(retired, generation);
        true
    }
}
