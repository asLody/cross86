use core::sync::atomic::{AtomicU64, Ordering};

pub const TELEMETRY_VERSION: u64 = 7;

#[repr(C)]
#[derive(Debug)]
pub struct Telemetry {
    pub version: AtomicU64,
    pub enabled: AtomicU64,
    pub compile_unit_attempts: AtomicU64,
    pub compile_instruction_attempts: AtomicU64,
    pub compile_ephemeral_attempts: AtomicU64,
    pub compile_code_bytes: AtomicU64,
    pub compile_inserted: AtomicU64,
    pub compile_kept_existing: AtomicU64,
    pub compile_invalidated: AtomicU64,
    pub range_invalidate_requests: AtomicU64,
    pub range_invalidate_removed: AtomicU64,
    pub global_invalidate_requests: AtomicU64,
    pub global_invalidate_removed: AtomicU64,
    pub smc_events: AtomicU64,
    pub smc_removed: AtomicU64,
    pub code_mismatch_events: AtomicU64,
    pub code_mismatch_removed: AtomicU64,
    pub smc_reused: AtomicU64,
    pub heap_generation: AtomicU64,
    pub heap_retired_regions: AtomicU64,
    pub arm64ec_alloc_requests: AtomicU64,
    pub arm64ec_alloc_removed: AtomicU64,
    pub arm64ec_free_requests: AtomicU64,
    pub arm64ec_free_removed: AtomicU64,
    pub arm64ec_protect_requests: AtomicU64,
    pub arm64ec_protect_removed: AtomicU64,
    pub arm64ec_map_requests: AtomicU64,
    pub arm64ec_map_removed: AtomicU64,
    pub arm64ec_unmap_requests: AtomicU64,
    pub arm64ec_unmap_removed: AtomicU64,
    pub arm64ec_flush_requests: AtomicU64,
    pub arm64ec_flush_removed: AtomicU64,
    pub arm64ec_dirty_requests: AtomicU64,
    pub arm64ec_dirty_removed: AtomicU64,
    pub arm64ec_read_file_requests: AtomicU64,
    pub arm64ec_read_file_removed: AtomicU64,
    pub artifact_lookup_attempts: AtomicU64,
    pub artifact_hits: AtomicU64,
    pub artifact_leases: AtomicU64,
    pub artifact_unavailable: AtomicU64,
    pub artifact_decode_failures: AtomicU64,
    pub artifact_export_failures: AtomicU64,
    pub artifact_publish_attempts: AtomicU64,
    pub artifact_aborted: AtomicU64,
    pub artifact_range_rejections: AtomicU64,
    pub artifact_source_mismatches: AtomicU64,
    pub artifact_reject_attempts: AtomicU64,
    pub artifact_repair_attempts: AtomicU64,
    pub artifact_repair_leases: AtomicU64,
    pub artifact_image_cache_hits: AtomicU64,
    pub artifact_image_scans: AtomicU64,
    pub artifact_image_unavailable: AtomicU64,
    pub artifact_image_bytes_hashed: AtomicU64,
}

impl Telemetry {
    pub const fn new() -> Self {
        Self {
            version: AtomicU64::new(TELEMETRY_VERSION),
            enabled: AtomicU64::new(0),
            compile_unit_attempts: AtomicU64::new(0),
            compile_instruction_attempts: AtomicU64::new(0),
            compile_ephemeral_attempts: AtomicU64::new(0),
            compile_code_bytes: AtomicU64::new(0),
            compile_inserted: AtomicU64::new(0),
            compile_kept_existing: AtomicU64::new(0),
            compile_invalidated: AtomicU64::new(0),
            range_invalidate_requests: AtomicU64::new(0),
            range_invalidate_removed: AtomicU64::new(0),
            global_invalidate_requests: AtomicU64::new(0),
            global_invalidate_removed: AtomicU64::new(0),
            smc_events: AtomicU64::new(0),
            smc_removed: AtomicU64::new(0),
            code_mismatch_events: AtomicU64::new(0),
            code_mismatch_removed: AtomicU64::new(0),
            smc_reused: AtomicU64::new(0),
            heap_generation: AtomicU64::new(0),
            heap_retired_regions: AtomicU64::new(0),
            arm64ec_alloc_requests: AtomicU64::new(0),
            arm64ec_alloc_removed: AtomicU64::new(0),
            arm64ec_free_requests: AtomicU64::new(0),
            arm64ec_free_removed: AtomicU64::new(0),
            arm64ec_protect_requests: AtomicU64::new(0),
            arm64ec_protect_removed: AtomicU64::new(0),
            arm64ec_map_requests: AtomicU64::new(0),
            arm64ec_map_removed: AtomicU64::new(0),
            arm64ec_unmap_requests: AtomicU64::new(0),
            arm64ec_unmap_removed: AtomicU64::new(0),
            arm64ec_flush_requests: AtomicU64::new(0),
            arm64ec_flush_removed: AtomicU64::new(0),
            arm64ec_dirty_requests: AtomicU64::new(0),
            arm64ec_dirty_removed: AtomicU64::new(0),
            arm64ec_read_file_requests: AtomicU64::new(0),
            arm64ec_read_file_removed: AtomicU64::new(0),
            artifact_lookup_attempts: AtomicU64::new(0),
            artifact_hits: AtomicU64::new(0),
            artifact_leases: AtomicU64::new(0),
            artifact_unavailable: AtomicU64::new(0),
            artifact_decode_failures: AtomicU64::new(0),
            artifact_export_failures: AtomicU64::new(0),
            artifact_publish_attempts: AtomicU64::new(0),
            artifact_aborted: AtomicU64::new(0),
            artifact_range_rejections: AtomicU64::new(0),
            artifact_source_mismatches: AtomicU64::new(0),
            artifact_reject_attempts: AtomicU64::new(0),
            artifact_repair_attempts: AtomicU64::new(0),
            artifact_repair_leases: AtomicU64::new(0),
            artifact_image_cache_hits: AtomicU64::new(0),
            artifact_image_scans: AtomicU64::new(0),
            artifact_image_unavailable: AtomicU64::new(0),
            artifact_image_bytes_hashed: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed) != 0
    }

    #[inline]
    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(u64::from(enabled), Ordering::Relaxed);
    }

    #[inline]
    pub fn increment(&self, counter: &AtomicU64) {
        if self.is_enabled() {
            counter.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn add(&self, counter: &AtomicU64, value: usize) {
        if self.is_enabled() {
            counter.fetch_add(value as u64, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn publish_heap_state(
        &self,
        code_bytes: usize,
        generation: u64,
        retired_regions: usize,
    ) {
        if !self.is_enabled() {
            return;
        }
        self.compile_code_bytes
            .fetch_add(code_bytes as u64, Ordering::Relaxed);
        self.heap_generation.store(generation, Ordering::Relaxed);
        self.heap_retired_regions
            .store(retired_regions as u64, Ordering::Relaxed);
    }
}

#[allow(non_upper_case_globals)]
#[unsafe(no_mangle)]
pub static Cross86Telemetry: Telemetry = Telemetry::new();

#[cfg(test)]
mod tests {
    use super::Telemetry;
    use core::mem::{offset_of, size_of};
    use core::sync::atomic::Ordering;

    #[test]
    fn exported_layout_is_stable() {
        assert_eq!(size_of::<Telemetry>(), 53 * 8);
        assert_eq!(offset_of!(Telemetry, enabled), 8);
        assert_eq!(offset_of!(Telemetry, heap_retired_regions), 19 * 8);
        assert_eq!(offset_of!(Telemetry, arm64ec_read_file_removed), 35 * 8);
        assert_eq!(offset_of!(Telemetry, artifact_lookup_attempts), 36 * 8);
        assert_eq!(offset_of!(Telemetry, artifact_aborted), 43 * 8);
        assert_eq!(offset_of!(Telemetry, artifact_range_rejections), 44 * 8);
        assert_eq!(offset_of!(Telemetry, artifact_source_mismatches), 45 * 8);
        assert_eq!(offset_of!(Telemetry, artifact_reject_attempts), 46 * 8);
        assert_eq!(offset_of!(Telemetry, artifact_repair_leases), 48 * 8);
        assert_eq!(offset_of!(Telemetry, artifact_image_cache_hits), 49 * 8);
        assert_eq!(offset_of!(Telemetry, artifact_image_bytes_hashed), 52 * 8);
    }

    #[test]
    fn counters_are_inert_until_enabled() {
        let telemetry = Telemetry::new();
        telemetry.increment(&telemetry.compile_unit_attempts);
        assert_eq!(telemetry.compile_unit_attempts.load(Ordering::Relaxed), 0);

        telemetry.set_enabled(true);
        telemetry.increment(&telemetry.compile_unit_attempts);
        telemetry.add(&telemetry.compile_code_bytes, 64);
        assert_eq!(telemetry.compile_unit_attempts.load(Ordering::Relaxed), 1);
        assert_eq!(telemetry.compile_code_bytes.load(Ordering::Relaxed), 64);
    }
}
