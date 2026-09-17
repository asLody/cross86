use super::*;
use crate::backend::{EnvironmentId, GuestMode};
use crate::block::HostBlockId;
use alloc::vec;
use core::num::NonZeroU64;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

#[test]
fn cache_invalidation_lock_waits_for_active_readers() {
    let lock = Arc::new(CacheInvalidationLock::default());
    let reader_ready = Arc::new(Barrier::new(2));
    let release_reader = Arc::new(AtomicBool::new(false));
    let writer_entered = Arc::new(AtomicBool::new(false));

    let reader = {
        let lock = Arc::clone(&lock);
        let reader_ready = Arc::clone(&reader_ready);
        let release_reader = Arc::clone(&release_reader);
        thread::spawn(move || {
            let _read = lock.read();
            reader_ready.wait();
            while !release_reader.load(Ordering::Acquire) {
                thread::yield_now();
            }
        })
    };
    reader_ready.wait();

    let writer = {
        let lock = Arc::clone(&lock);
        let writer_entered = Arc::clone(&writer_entered);
        thread::spawn(move || {
            let _invalidation = lock.invalidation();
            writer_entered.store(true, Ordering::Release);
        })
    };

    thread::sleep(Duration::from_millis(10));
    assert!(!writer_entered.load(Ordering::Acquire));
    release_reader.store(true, Ordering::Release);
    reader.join().unwrap();
    writer.join().unwrap();
    assert!(writer_entered.load(Ordering::Acquire));
}

#[test]
fn cache_invalidation_lock_blocks_new_readers_during_invalidation() {
    let lock = Arc::new(CacheInvalidationLock::default());
    let invalidation = lock.invalidation();
    let reader_entered = Arc::new(AtomicBool::new(false));

    let reader = {
        let lock = Arc::clone(&lock);
        let reader_entered = Arc::clone(&reader_entered);
        thread::spawn(move || {
            let _read = lock.read();
            reader_entered.store(true, Ordering::Release);
        })
    };

    thread::sleep(Duration::from_millis(10));
    assert!(!reader_entered.load(Ordering::Acquire));
    drop(invalidation);
    reader.join().unwrap();
    assert!(reader_entered.load(Ordering::Acquire));
}

fn sample_key(guest_rip: u64) -> CacheKey {
    CacheKey {
        guest_rip,
        domain: CacheDomain::new(
            EnvironmentId::from_tag(*b"TEST"),
            GuestMode::X86_64,
            0x10,
            0x20,
        ),
    }
}

fn sample_block(id: u64, guest_start: u64, guest_end: u64) -> CompiledBlock {
    let non_zero = NonZeroU64::new(id).unwrap_or(NonZeroU64::MIN);
    CompiledBlock {
        guest_start,
        guest_end,
        code_start: HostBlockId::new(non_zero),
        entry: HostBlockId::new(non_zero),
        code_len_bytes: 4,
        instruction_count: 1,
        chained_entry_offset: 0,
        direct_link_valid: false,
        cache_entry_valid: true,
        cache_entry_offset: 0,
        cut_at_budget: false,
    }
}

fn sample_unit(primary: CompiledBlock, others: &[CompiledBlock]) -> CompiledUnit {
    let mut entries = Vec::with_capacity(1 + others.len());
    entries.push(primary);
    entries.extend_from_slice(others);
    CompiledUnit::new(primary, entries.into_boxed_slice())
}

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
                cache.find_covering_record(key.domain, address).is_some(),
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
        }
    }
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
    assert!(cache.find_covering_record(domain, 0x1000).is_none());
    assert!(cache.find_covering_record(other_domain, 0x1000).is_some());
    assert!(cache.find_covering_record(domain, 0x2800).is_some());
    cache.remove_cover_records_for_unit(other_domain, &unit);
    assert!(
        !cache
            .coverage
            .lock()
            .pages
            .contains_key(&cover_page(0x1000))
    );
    assert!(cache.find_covering_record(domain, 0x2800).is_some());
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

#[test]
fn shard_count_rounding_respects_bounds_without_overflow() {
    for (requested, expected) in [
        (0, 1),
        (1, 1),
        (2, 2),
        (3, 4),
        (63, 64),
        (64, 64),
        (65, 128),
        (65_535, 65_536),
        (65_536, 65_536),
        (65_537, 65_536),
        (usize::MAX / 2 + 1, 65_536),
        (usize::MAX, 65_536),
    ] {
        assert_eq!(
            CacheConfig {
                shard_count: requested
            }
            .effective_shard_count(),
            expected
        );
    }
    for exponent in 1..16 {
        let power = 1_usize << exponent;
        for requested in [power - 1, power, power + 1] {
            let count = CacheConfig {
                shard_count: requested,
            }
            .effective_shard_count();
            assert!(count.is_power_of_two());
            assert!(count >= requested);
            assert!(count / 2 < requested);
        }
    }
}

#[test]
fn shard_removal_keeps_other_units_and_collapses_storage() {
    let key = sample_key(0x1000);
    let other = sample_key(0x2000);
    let entry = |unit_guest_start| CachedEntrypoint {
        block: sample_block(1, key.guest_rip, key.guest_rip + 4),
        unit_guest_start,
    };
    let mut shard = CacheShard::default();
    shard.insert(key, entry(0x800));
    shard.insert(key, entry(0x900));
    shard.insert(key, entry(0x800));
    shard.insert(
        other,
        CachedEntrypoint {
            block: sample_block(2, other.guest_rip, other.guest_rip + 4),
            unit_guest_start: other.guest_rip,
        },
    );
    shard.remove_unit(key, 0x700);
    assert_eq!(
        shard.entries[&key].as_slice(),
        &[entry(0x800), entry(0x900), entry(0x800)]
    );
    shard.remove_unit(key, 0x800);
    assert!(matches!(shard.entries[&key], CachedEntries::One(_)));
    assert_eq!(shard.entries[&key].as_slice(), &[entry(0x900)]);
    shard.remove_unit(key, 0x800);
    assert_eq!(shard.entries[&key].as_slice(), &[entry(0x900)]);
    shard.remove_unit(key, 0x900);
    assert!(!shard.entries.contains_key(&key));
    shard.remove_unit(key, 0x900);
    assert_eq!(shard.entries.len(), 1);
    assert_eq!(
        shard.entries[&other].as_slice()[0].unit_guest_start,
        other.guest_rip
    );
    shard.insert(key, entry(0x800));
    shard.insert(key, entry(0x800));
    shard.remove_unit(key, 0x800);
    assert!(!shard.entries.contains_key(&key));
}

#[test]
fn oldest_eviction_skips_stale_replacement_records() {
    let cache = BlockCache::default();
    let replaced = sample_key(0x1000);
    let oldest_live = sample_key(0x2000);

    let _ = cache.publish_unit(
        replaced.domain,
        sample_unit(sample_block(1, 0x1000, 0x1010), &[]),
    );
    let _ = cache.publish_unit(
        oldest_live.domain,
        sample_unit(sample_block(2, 0x2000, 0x2010), &[]),
    );
    let _ = cache.publish_unit(
        replaced.domain,
        sample_unit(sample_block(3, 0x1000, 0x1020), &[]),
    );

    assert_eq!(cache.evict_oldest_to_with(1, |_| {}), 1);
    assert!(cache.lookup(oldest_live).is_none());
    assert_eq!(
        cache.lookup(replaced).map(|entry| entry.block.guest_end),
        Some(0x1020)
    );
}

#[test]
fn full_invalidation_clears_eviction_order() {
    let cache = BlockCache::default();
    let key = sample_key(0x1000);
    let _ = cache.publish_unit(
        key.domain,
        sample_unit(sample_block(1, 0x1000, 0x1010), &[]),
    );

    assert_eq!(cache.invalidate_all_with(|_| {}), 1);
    assert!(cache.unit_order.lock().is_empty());
}

#[test]
fn uncovered_range_invalidation_does_not_wait_for_active_readers() {
    let cache = Arc::new(BlockCache::default());
    let read = cache.read_guard();
    let completed = Arc::new(AtomicBool::new(false));
    let ready = Arc::new(Barrier::new(2));
    let worker = {
        let cache = Arc::clone(&cache);
        let completed = Arc::clone(&completed);
        let ready = Arc::clone(&ready);
        thread::spawn(move || {
            ready.wait();
            assert_eq!(cache.invalidate_guest_range_with(0x1000, 0x2000, |_| {}), 0);
            completed.store(true, Ordering::Release);
        })
    };

    ready.wait();
    thread::sleep(Duration::from_millis(10));
    assert!(completed.load(Ordering::Acquire));
    assert_eq!(cache.generation(), 1);
    drop(read);
    worker.join().unwrap();
}

#[test]
fn generation_aware_publish_rechecks_after_taking_publish_lock() {
    let cache = Arc::new(BlockCache::default());
    let generation = cache.generation();
    let publish = cache.publish_lock.lock();
    let ready = Arc::new(Barrier::new(2));
    let worker = {
        let cache = Arc::clone(&cache);
        let ready = Arc::clone(&ready);
        thread::spawn(move || {
            let _read = cache.read_guard();
            assert_eq!(cache.generation(), generation);
            ready.wait();
            cache.publish_unit_with_generation(
                sample_key(0x1000).domain,
                sample_unit(sample_block(1, 0x1000, 0x1010), &[]),
                generation,
                |_| {},
                |_| {},
            )
        })
    };

    ready.wait();
    cache.invalidation_lock.advance_generation();
    drop(publish);
    assert!(worker.join().unwrap().is_none());
    assert!(cache.lookup(sample_key(0x1000)).is_none());
}

#[test]
fn entry_quality_matches_candidate_and_published_comparisons() {
    let mut blocks = Vec::new();
    for end in [0xfff, 0x1000, 0x1004, 0x1008, u64::MAX] {
        for instruction_count in [0, 1, 2, u16::MAX] {
            for cut_at_budget in [false, true] {
                let mut block = sample_block(1, 0x1000, end);
                block.instruction_count = instruction_count;
                block.cut_at_budget = cut_at_budget;
                blocks.push(block);
            }
        }
    }
    for &candidate in &blocks {
        for &existing in &blocks {
            let rank = |block: CompiledBlock| {
                (
                    block.guest_len(),
                    block.instruction_count,
                    !block.cut_at_budget,
                )
            };
            let expected = rank(candidate) > rank(existing);
            assert_eq!(candidate.is_preferred_entry_over(existing), expected);
            let quality = EntryQuality::new(
                candidate.guest_start,
                candidate.guest_end,
                candidate.instruction_count,
                candidate.cut_at_budget,
            );
            assert_eq!(
                quality.is_preferred_over(existing.entry_quality()),
                expected
            );
        }
    }
}

#[test]
fn preferred_existing_candidate_skips_equivalent_publish() {
    let cache = BlockCache::default();
    let key = sample_key(0x1000);
    let existing = sample_block(1, 0x1000, 0x1020);
    let _ = cache.publish_unit(key.domain, sample_unit(existing, &[]));

    let preferred = cache
        .lookup_preferred_existing_candidate(key.domain, 0x1000, 0x1020, 1, 1, false)
        .expect("equivalent candidate should keep the existing unit");

    assert_eq!(preferred.block, existing);
}

#[test]
fn preferred_existing_candidate_allows_better_publish() {
    let cache = BlockCache::default();
    let key = sample_key(0x1000);
    let _ = cache.publish_unit(
        key.domain,
        sample_unit(sample_block(1, 0x1000, 0x1020), &[]),
    );

    assert!(
        cache
            .lookup_preferred_existing_candidate(key.domain, 0x1000, 0x1030, 1, 1, false)
            .is_none(),
        "longer candidate should still be allowed to publish"
    );
}

fn cached_unit(domain: CacheDomain, unit: CompiledUnit) -> CachedUnit {
    CachedUnit { domain, unit }
}

#[test]
fn compiled_unit_primary_entries_are_guest_rip_sorted() {
    let primary = sample_block(1, 0x5000, 0x5010);
    let lower_internal = sample_block(2, 0x4000, 0x4010);
    let upper_internal = sample_block(3, 0x6000, 0x6010);
    let unit = sample_unit(primary, &[upper_internal, lower_internal]);

    assert_eq!(
        unit.primary_guest_rips().collect::<Vec<_>>(),
        vec![0x5000],
        "runtime primary entries must exclude internal block entries"
    );
    assert_eq!(unit.entry_blocks()[0], primary);
    assert_eq!(unit.find_entry(0x4000), None);
    assert_eq!(unit.find_entry(0x5001), None);
}

#[test]
fn publish_and_lookup_round_trip() {
    let cache = BlockCache::default();
    let primary = sample_block(1, 0x1000, 0x1002);
    let unit = sample_unit(primary, &[]);

    assert!(cache.lookup(sample_key(0x1000)).is_none());
    let (published, retired) = cache.publish_unit(sample_key(0x1000).domain, unit);
    assert!(published.inserted);
    assert!(retired.is_empty());
    assert_eq!(
        cache.lookup(sample_key(0x1000)),
        Some(CachedEntrypoint {
            block: primary,
            unit_guest_start: 0x1000,
        })
    );
}

#[test]
fn shard_stamp_tracks_entry_publication_and_removal() {
    let cache = BlockCache::default();
    let key = sample_key(0x1800);
    let (missing, empty_stamp) = cache.lookup_stamped(key);
    assert!(missing.is_none());

    let block = sample_block(1, key.guest_rip, key.guest_rip + 2);
    let _ = cache.publish_unit(key.domain, sample_unit(block, &[]));
    assert!(!cache.stamp_is_current(key, empty_stamp));

    let (entry, live_stamp) = cache.lookup_stamped(key);
    assert_eq!(entry.map(|entry| entry.block), Some(block));
    assert!(cache.stamp_is_current(key, live_stamp));

    assert!(cache.remove_unit_for_entry(key).is_some());
    assert!(!cache.stamp_is_current(key, live_stamp));
}

#[test]
fn units_with_same_guest_start_are_separated_by_domain() {
    let cache = BlockCache::default();
    let x64_domain = sample_key(0x1000).domain;
    let x86_domain = CacheDomain::new(
        x64_domain.environment,
        GuestMode::X86,
        x64_domain.backend_profile,
        x64_domain.guest_profile,
    );
    let x64_primary = sample_block(1, 0x1000, 0x1002);
    let x86_primary = sample_block(2, 0x1000, 0x1002);
    let x64_unit = sample_unit(x64_primary, &[]);
    let x86_unit = sample_unit(x86_primary, &[]);

    let (_, x64_retired) = cache.publish_unit(x64_domain, x64_unit.clone());
    let (_, x86_retired) = cache.publish_unit(x86_domain, x86_unit.clone());
    assert!(x64_retired.is_empty());
    assert!(x86_retired.is_empty());
    assert_eq!(
        cache.lookup(sample_key(0x1000)).map(|entry| entry.block),
        Some(x64_primary)
    );
    assert_eq!(
        cache
            .lookup(CacheKey {
                guest_rip: 0x1000,
                domain: x86_domain,
            })
            .map(|entry| entry.block),
        Some(x86_primary)
    );

    assert_eq!(
        cache.remove_unit_for_entry(CacheKey {
            guest_rip: 0x1000,
            domain: x86_domain,
        }),
        Some(cached_unit(x86_domain, x86_unit))
    );
    assert_eq!(
        cache.lookup(sample_key(0x1000)).map(|entry| entry.block),
        Some(x64_primary)
    );
    assert!(
        cache
            .lookup(CacheKey {
                guest_rip: 0x1000,
                domain: x86_domain,
            })
            .is_none()
    );
}

#[test]
fn publish_unit_keeps_existing_when_new_unit_is_not_preferred() {
    let cache = BlockCache::default();
    let primary = sample_block(1, 0x2000, 0x2010);
    let unit = sample_unit(primary, &[]);
    let _ = cache.publish_unit(sample_key(0x2000).domain, unit.clone());

    let shorter = sample_block(2, 0x2000, 0x2002);
    let (published, retired) =
        cache.publish_unit(sample_key(0x2000).domain, sample_unit(shorter, &[]));

    assert!(!published.inserted);
    assert!(retired.is_empty());
    assert_eq!(published.primary.block, primary);
}

#[test]
fn publish_unit_keeps_standalone_entry_when_covering_alias_is_internal() {
    let cache = BlockCache::default();
    let tiny = sample_block(1, 0x3004, 0x3006);
    let tiny_unit = sample_unit(tiny, &[]);
    let _ = cache.publish_unit(sample_key(0x3004).domain, tiny_unit.clone());

    let primary = sample_block(2, 0x3000, 0x3010);
    let internal = sample_block(3, 0x3004, 0x3010);
    let (_, retired) =
        cache.publish_unit(sample_key(0x3000).domain, sample_unit(primary, &[internal]));

    assert!(retired.is_empty());
    assert_eq!(
        cache.lookup(sample_key(0x3004)),
        Some(CachedEntrypoint {
            block: tiny,
            unit_guest_start: 0x3004,
        })
    );

    let removed = cache.remove_unit_for_entry(sample_key(0x3000));
    assert_eq!(
        removed,
        Some(cached_unit(
            sample_key(0x3000).domain,
            sample_unit(primary, &[internal])
        ))
    );
    assert_eq!(
        cache.lookup(sample_key(0x3004)),
        Some(CachedEntrypoint {
            block: tiny,
            unit_guest_start: 0x3004,
        })
    );
}

#[test]
fn publish_unit_does_not_retire_earlier_covering_unit_for_later_interior_alias() {
    let cache = BlockCache::default();
    let covering_primary = sample_block(1, 0x3000, 0x3008);
    let covering_internal = sample_block(2, 0x3004, 0x3008);
    let covering_unit = sample_unit(covering_primary, &[covering_internal]);
    let _ = cache.publish_unit(sample_key(0x3000).domain, covering_unit.clone());

    let interior_primary = sample_block(3, 0x3004, 0x3010);
    let (published, retired) = cache.publish_unit(
        sample_key(0x3004).domain,
        sample_unit(interior_primary, &[]),
    );

    assert!(published.inserted);
    assert!(retired.is_empty());
    assert_eq!(
        cache.lookup(sample_key(0x3000)),
        Some(CachedEntrypoint {
            block: covering_primary,
            unit_guest_start: 0x3000,
        })
    );
    assert_eq!(
        cache.lookup(sample_key(0x3004)),
        Some(CachedEntrypoint {
            block: interior_primary,
            unit_guest_start: 0x3004,
        })
    );
}

#[test]
fn lookup_rejects_covering_internal_aliases_for_exact_resume() {
    let cache = BlockCache::default();

    let large_primary = sample_block(1, 0x533a10, 0x537ce7);
    let _ = cache.publish_unit(sample_key(0x533a10).domain, sample_unit(large_primary, &[]));

    assert_eq!(cache.lookup(sample_key(0x537c19)), None);
}

#[test]
fn covering_primary_for_rip_finds_primary_without_published_entrypoint() {
    let cache = BlockCache::default();
    let domain = sample_key(0x533a10).domain;

    let large_primary = sample_block(1, 0x533a10, 0x537ce7);
    let _ = cache.publish_unit(domain, sample_unit(large_primary, &[]));

    assert_eq!(
        cache.covering_primary_for_rip(domain, 0x537c19),
        Some(large_primary)
    );
    assert_eq!(cache.covering_primary_for_rip(domain, 0x537ce7), None);
    assert_eq!(
        cache.covering_primary_for_rip(
            CacheDomain::new(
                domain.environment,
                GuestMode::X86,
                domain.backend_profile,
                domain.guest_profile
            ),
            0x537c19,
        ),
        None
    );
}

#[test]
fn covering_primary_for_rip_rejects_holes_between_precise_ranges() {
    let cache = BlockCache::default();
    let domain = sample_key(0x1000).domain;

    let primary = sample_block(1, 0x1000, 0x1014);
    let unit = CompiledUnit::new_with_ranges(
        primary,
        alloc::vec![primary].into_boxed_slice(),
        alloc::vec![
            crate::block::GuestRange {
                start: 0x1000,
                end: 0x1004,
            },
            crate::block::GuestRange {
                start: 0x1010,
                end: 0x1014,
            },
        ]
        .into_boxed_slice(),
    );
    let _ = cache.publish_unit(domain, unit);

    assert_eq!(
        cache.covering_primary_for_rip(domain, 0x1002),
        Some(primary)
    );
    assert_eq!(cache.covering_primary_for_rip(domain, 0x1008), None);
    assert_eq!(cache.find_covering_unit_start(domain, 0x1012), Some(0x1000));
}

#[test]
fn lookup_rejects_exact_internal_entrypoint() {
    let cache = BlockCache::default();

    let primary = sample_block(1, 0x53691f, 0x53e660);
    let internal = sample_block(2, 0x5373fc, 0x53e660);
    let _ = cache.publish_unit(
        sample_key(0x53691f).domain,
        sample_unit(primary, &[internal]),
    );

    assert!(
        cache.lookup(sample_key(0x5373fc)).is_none(),
        "internal internal labels must not be exact-cache entries"
    );
}
#[test]
fn remove_unit_for_internal_entry_misses_primary_cache() {
    let cache = BlockCache::default();
    let primary = sample_block(1, 0x4000, 0x4010);
    let internal = sample_block(2, 0x4004, 0x4010);
    let unit = sample_unit(primary, &[internal]);
    let _ = cache.publish_unit(sample_key(0x4000).domain, unit.clone());

    let removed = cache.remove_unit_for_entry(sample_key(0x4004));
    assert_eq!(removed, None);
    assert_eq!(
        cache.lookup(sample_key(0x4000)),
        Some(CachedEntrypoint {
            block: primary,
            unit_guest_start: 0x4000,
        })
    );
    assert!(cache.lookup(sample_key(0x4004)).is_none());
}

#[test]
fn invalidate_guest_range_removes_intersecting_units_once() {
    let cache = BlockCache::default();
    let unit_a = sample_unit(sample_block(1, 0x5000, 0x5010), &[]);
    let unit_b = sample_unit(sample_block(2, 0x6000, 0x6020), &[]);
    let _ = cache.publish_unit(sample_key(0x5000).domain, unit_a.clone());
    let _ = cache.publish_unit(sample_key(0x6000).domain, unit_b.clone());

    let mut retired = Vec::new();
    assert_eq!(
        cache.invalidate_guest_range_with(0x5ff0, 0x6050, |unit| retired.push(unit)),
        1
    );
    assert_eq!(
        retired,
        vec![cached_unit(sample_key(0x6000).domain, unit_b)]
    );
    assert!(cache.lookup(sample_key(0x5000)).is_some());
    assert!(cache.lookup(sample_key(0x6000)).is_none());
}

#[test]
fn invalidate_guest_range_uses_precise_covered_ranges() {
    let cache = BlockCache::default();
    let primary = sample_block(1, 0x9000, 0x9010);
    let unit = CompiledUnit::new_with_ranges(
        primary,
        alloc::vec![primary].into_boxed_slice(),
        alloc::vec![
            crate::block::GuestRange {
                start: 0x9000,
                end: 0x9010,
            },
            crate::block::GuestRange {
                start: 0x20000,
                end: 0x20010,
            },
        ]
        .into_boxed_slice(),
    );
    let _ = cache.publish_unit(sample_key(0x9000).domain, unit.clone());

    let mut retired = Vec::new();
    assert_eq!(
        cache.invalidate_guest_range_with(0x20000, 0x20010, |unit| retired.push(unit)),
        1
    );
    assert_eq!(retired, vec![cached_unit(sample_key(0x9000).domain, unit)]);
    assert!(cache.lookup(sample_key(0x9000)).is_none());
}

#[test]
fn invalidate_guest_range_does_not_depend_on_primary_start_order() {
    let cache = BlockCache::default();
    let primary = sample_block(1, 0x30000, 0x30010);
    let unit = CompiledUnit::new_with_ranges(
        primary,
        alloc::vec![primary].into_boxed_slice(),
        alloc::vec![crate::block::GuestRange {
            start: 0x10000,
            end: 0x10010,
        }]
        .into_boxed_slice(),
    );
    let _ = cache.publish_unit(sample_key(0x30000).domain, unit.clone());

    let mut retired = Vec::new();
    assert_eq!(
        cache.invalidate_guest_range_with(0x10000, 0x10010, |unit| retired.push(unit)),
        1
    );
    assert_eq!(retired, vec![cached_unit(sample_key(0x30000).domain, unit)]);
}

#[test]
fn invalidate_all_clears_units() {
    let cache = BlockCache::default();
    let unit_a = sample_unit(sample_block(1, 0x7000, 0x7002), &[]);
    let unit_b = sample_unit(sample_block(2, 0x8000, 0x8002), &[]);
    let _ = cache.publish_unit(sample_key(0x7000).domain, unit_a.clone());
    let _ = cache.publish_unit(sample_key(0x8000).domain, unit_b.clone());

    let mut retired = Vec::new();
    assert_eq!(cache.invalidate_all_with(|unit| retired.push(unit)), 2);
    retired.sort_unstable_by_key(|cached| cached.unit.primary_block().guest_start);
    assert_eq!(
        retired,
        vec![
            cached_unit(sample_key(0x7000).domain, unit_a),
            cached_unit(sample_key(0x8000).domain, unit_b),
        ]
    );
    assert!(cache.lookup(sample_key(0x7000)).is_none());
    assert!(cache.lookup(sample_key(0x8000)).is_none());
}
