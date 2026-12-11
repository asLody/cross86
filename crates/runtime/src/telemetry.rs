use core::sync::atomic::{AtomicU64, Ordering};

pub const TELEMETRY_VERSION: u64 = 8;

macro_rules! define_telemetry {
    ($($field:ident),+ $(,)?) => {
        #[repr(C)]
        #[derive(Debug)]
        pub struct Telemetry {
            pub version: AtomicU64,
            $(pub $field: AtomicU64,)+
        }

        impl Telemetry {
            pub const fn new() -> Self {
                Self {
                    version: AtomicU64::new(TELEMETRY_VERSION),
                    $($field: AtomicU64::new(0),)+
                }
            }
        }

        #[cfg(test)]
        const TELEMETRY_WORDS: usize = 1 + [$(stringify!($field)),+].len();
    };
}

define_telemetry! {
    enabled,
    compile_unit_attempts,
    compile_instruction_attempts,
    compile_ephemeral_attempts,
    compile_code_bytes,
    compile_inserted,
    compile_kept_existing,
    compile_invalidated,
    range_invalidate_requests,
    range_invalidate_removed,
    global_invalidate_requests,
    global_invalidate_removed,
    smc_events,
    smc_removed,
    code_mismatch_events,
    code_mismatch_removed,
    smc_reused,
    heap_generation,
    heap_retired_regions,
    arm64ec_alloc_requests,
    arm64ec_alloc_removed,
    arm64ec_free_requests,
    arm64ec_free_removed,
    arm64ec_protect_requests,
    arm64ec_protect_removed,
    arm64ec_map_requests,
    arm64ec_map_removed,
    arm64ec_unmap_requests,
    arm64ec_unmap_removed,
    arm64ec_flush_requests,
    arm64ec_flush_removed,
    arm64ec_dirty_requests,
    arm64ec_dirty_removed,
    arm64ec_read_file_requests,
    arm64ec_read_file_removed,
    artifact_lookup_attempts,
    artifact_hits,
    artifact_leases,
    artifact_unavailable,
    artifact_decode_failures,
    artifact_export_failures,
    artifact_publish_attempts,
    artifact_aborted,
    artifact_range_rejections,
    artifact_source_mismatches,
    artifact_reject_attempts,
    artifact_repair_attempts,
    artifact_repair_leases,
    artifact_image_cache_hits,
    artifact_image_scans,
    artifact_image_unavailable,
    artifact_image_bytes_hashed,
    dispatch_slow_entries,
    dispatch_slow_return_sites,
    dispatch_slow_function_entries,
    recovery_units,
    recovery_faults,
    recovery_fault_bytes,
    recovery_statepoint_bytes,
    recovery_values,
    recovery_value_bytes,
    recovery_flag_recipes,
    recovery_flag_bytes,
    recovery_immediates,
    recovery_immediate_bytes,
    recovery_call_returns,
    recovery_call_return_bytes,
    recovery_source_map_bytes,
    recovery_sites,
}

impl Telemetry {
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
    use super::{TELEMETRY_WORDS, Telemetry};
    use core::mem::{offset_of, size_of};
    use core::sync::atomic::Ordering;

    #[test]
    fn exported_layout_is_stable() {
        assert_eq!(size_of::<Telemetry>(), TELEMETRY_WORDS * 8);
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
        assert_eq!(offset_of!(Telemetry, recovery_units), 56 * 8);
        assert_eq!(offset_of!(Telemetry, recovery_sites), 69 * 8);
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
