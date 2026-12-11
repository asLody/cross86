use alloc::{boxed::Box, vec::Vec};
use core::num::NonZeroUsize;
use core::ptr;
use core::sync::atomic::{AtomicPtr, Ordering};

use runtime::code::{CodeHeapPlatform, CodeRegionStubPool, PublishedCodeLayout};
use runtime::context::GuestContext;
use runtime::sync::{ParkingMutex, SpinMutex};

use crate::compile::atomic::AtomicSlowPath;
use crate::compile::tso::TsoPatch;
use crate::recovery::{
    FaultSite, MachineState, PreparedRecoveryTail, RecoveryBlock, RecoveryError, RecoveryFault,
    RecoveryStatepoint, RecoveryTail, TailArena, TailScratch,
};

use super::atomic::{AtomicSite, AtomicSiteSpec};
use super::tso::{LazyTsoPool, TsoRole, TsoSite, TsoSiteSpec};
use super::{FaultAction, HostFaultKind};

const PAGE_SHIFT: u32 = 12;
const PAGE_SIZE: u64 = 1 << PAGE_SHIFT;
const BUCKET_COUNT: usize = 4096;
const BUCKET_MASK: usize = BUCKET_COUNT - 1;
const PAGE_ENTRY_TAG: usize = 1;

#[inline(always)]
fn finish_interrupted_reads() {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        // SAFETY: this unprivileged barrier touches no registers or stack.
        // A later guest acquire may be skipped by recovery or a retry. Order
        // earlier reads before either path inspects guest memory or resumes it.
        core::arch::asm!("dmb ishld", options(nostack, preserves_flags));
    }
}

/// A published unit's recovery metadata, stored in its exception table.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct ExceptionMetadata {
    pub recovery: RecoveryTail,
}

const SCRATCH_POOL_COUNT: usize = 8;

#[derive(Debug)]
pub(crate) struct ExceptionTable {
    platform: CodeHeapPlatform,
    buckets: Box<[AtomicPtr<u8>]>,
    lazy_tso: LazyTsoPool,
    scratch_pool: [SpinMutex<TailScratch>; SCRATCH_POOL_COUNT],
    owned: ParkingMutex<OwnedTable>,
}

impl ExceptionTable {
    pub(crate) fn new(platform: CodeHeapPlatform, in_place_unaligned_tso: bool) -> Self {
        let mut buckets = Vec::with_capacity(BUCKET_COUNT);
        buckets.resize_with(BUCKET_COUNT, || AtomicPtr::new(ptr::null_mut()));
        Self {
            platform,
            buckets: buckets.into_boxed_slice(),
            lazy_tso: LazyTsoPool::new(in_place_unaligned_tso),
            scratch_pool: core::array::from_fn(|_| SpinMutex::new(TailScratch::default())),
            owned: ParkingMutex::new(OwnedTable::default()),
        }
    }

    pub(crate) fn register_tso_stub_pool(&self, pool: CodeRegionStubPool) {
        let _owned = self.owned.lock();
        self.lazy_tso.register_locked(pool);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn publish_parts(
        &self,
        layout: PublishedCodeLayout,
        header: crate::recovery::RecoveryHeader,
        faults: &[aarch64_codegen::CompiledFault],
        statepoints: &[aarch64_codegen::CompiledStatepoint],
        recovery_values: &[aarch64_codegen::CompiledRecoveryValue],
        flag_recipes: &[aarch64_codegen::CompiledFlags],
        recovery_immediates: &[aarch64_codegen::RecoveryImmediate],
        source_map: &aarch64_codegen::CompiledSourceMap,
        call_returns: &[crate::recovery::CallReturnSite],
        atomic_slow_paths: &[AtomicSlowPath],
        tso_patches: &[TsoPatch],
    ) -> Option<ExceptionMetadata> {
        let mut borrowed = self.scratch_pool.iter().find_map(SpinMutex::try_lock);
        let mut local;
        let scratch = match borrowed.as_deref_mut() {
            Some(scratch) => scratch,
            None => {
                local = TailScratch::default();
                &mut local
            }
        };
        let can_publish_block = !source_map.is_empty()
            && header.code_len_bytes != 0
            && header.code_len_bytes == layout.code_len_bytes
            && header.body_word_offset.checked_mul(4).is_some_and(|body| {
                body < header.code_len_bytes
                    && header.return_byte_offset >= body
                    && header.return_byte_offset < header.code_len_bytes
                    && layout.logical_to_pc(header.return_byte_offset).is_some()
            });
        scratch.tso_sites.clear();
        scratch.atomic_sites.clear();
        if can_publish_block {
            let body_byte_offset = header.body_word_offset * 4;
            if !tso_patches.is_empty() {
                scratch.tso_sites.reserve(tso_patches.len());
                for patch in tso_patches.iter().cloned() {
                    let Some(spec) = TsoSiteSpec::new(layout, patch) else {
                        continue;
                    };
                    let Some(hot_pc) = spec.hot_pc(layout) else {
                        continue;
                    };
                    if has_raw_recovery(layout, body_byte_offset, faults, statepoints, hot_pc) {
                        scratch.tso_sites.push(spec);
                    } else {
                        debug_assert!(
                            false,
                            "every TSO fixup must describe a faultable instruction"
                        );
                    }
                }
            }
            if !atomic_slow_paths.is_empty() {
                scratch.atomic_sites.reserve(atomic_slow_paths.len());
                for slow_path in atomic_slow_paths.iter().cloned() {
                    let Some(spec) = AtomicSiteSpec::new(layout, slow_path) else {
                        continue;
                    };
                    let Some(fault_pc) = spec.fault_pc(layout) else {
                        continue;
                    };
                    if has_raw_recovery(layout, body_byte_offset, faults, statepoints, fault_pc) {
                        scratch.atomic_sites.push(spec);
                    } else {
                        debug_assert!(
                            false,
                            "every atomic slow path must describe a faultable instruction"
                        );
                    }
                }
            }
        }
        let site_count = scratch.tso_sites.len() + scratch.atomic_sites.len();
        let prepared = PreparedRecoveryTail::prepare(
            header,
            faults,
            statepoints,
            recovery_values,
            flag_recipes,
            recovery_immediates,
            source_map,
            call_returns,
            scratch,
        )?;

        let mut owned = self.owned.lock();
        let tail = prepared.commit(&mut owned.tails)?;
        drop(borrowed);
        let published = ExceptionMetadata { recovery: tail };
        let Some(recovery) = RecoveryBlock::new(layout, tail) else {
            drop(owned);
            tail.record_telemetry(
                faults.len(),
                recovery_values.len(),
                flag_recipes.len(),
                recovery_immediates.len(),
                call_returns.len(),
                site_count,
            );
            return Some(published);
        };
        let ranges = recovery.occupied_ranges();
        let has_pages = ranges.iter().any(|&(start, end)| end > start);
        if !has_pages {
            drop(owned);
            tail.record_telemetry(
                faults.len(),
                recovery_values.len(),
                flag_recipes.len(),
                recovery_immediates.len(),
                call_returns.len(),
                site_count,
            );
            return Some(published);
        }

        let block = PublishedBlock {
            recovery,
            bucket_next: AtomicPtr::new(ptr::null_mut()),
        };
        let OwnedTable { blocks, pages, .. } = &mut *owned;
        let block_ref = blocks.push(block);
        let block_raw_ptr = block_ref as *mut PublishedBlock as *mut u8;
        let block_addr = NonZeroUsize::new(block_raw_ptr as usize)
            .unwrap_or_else(|| unreachable!("arena addresses are non-zero"));
        let mut used_inline = false;
        let mut prev_last_page: Option<u64> = None;
        for (start, end) in ranges {
            if end <= start {
                continue;
            }
            let mut first_page = start >> PAGE_SHIFT;
            let last_page = end.saturating_sub(1) >> PAGE_SHIFT;
            if prev_last_page == Some(first_page) {
                first_page = first_page.saturating_add(1);
            }
            if first_page > last_page {
                continue;
            }
            for page in first_page..=last_page {
                let bucket = &self.buckets[bucket(page << PAGE_SHIFT)];
                if !used_inline {
                    used_inline = true;
                    let head = bucket.load(Ordering::Relaxed);
                    block_ref.bucket_next.store(head, Ordering::Relaxed);
                    bucket.store(block_raw_ptr, Ordering::Release);
                } else {
                    let entry = pages.push(PageEntry::new(block_addr));
                    let head = bucket.load(Ordering::Relaxed);
                    entry.bucket_next.store(head, Ordering::Relaxed);
                    let tagged =
                        (entry as *mut PageEntry as *mut u8).map_addr(|addr| addr | PAGE_ENTRY_TAG);
                    bucket.store(tagged, Ordering::Release);
                }
            }
            prev_last_page = Some(last_page);
        }
        drop(owned);
        tail.record_telemetry(
            faults.len(),
            recovery_values.len(),
            flag_recipes.len(),
            recovery_immediates.len(),
            call_returns.len(),
            site_count,
        );
        Some(published)
    }

    pub(crate) fn action(
        &self,
        host_pc: u64,
        kind: HostFaultKind,
        machine: &dyn MachineState,
    ) -> FaultAction {
        finish_interrupted_reads();
        let Some(entry) = self.lookup(host_pc) else {
            return FaultAction::Unhandled;
        };
        if entry.is_lazy_cold {
            return FaultAction::Recover {
                state_pc: entry.state_pc,
            };
        }
        let layout = entry.block().layout();
        if let Some(binding) = entry.tso {
            return binding
                .site()
                .resolve(layout, binding.role, kind, &self.platform);
        }
        if let Some(binding) = entry.atomic {
            return binding
                .site()
                .resolve(layout, kind, &self.platform, machine);
        }
        if kind == HostFaultKind::Alignment
            && let Some(action) = self.lazy_tso.resolve_alignment(
                host_pc,
                entry.fault.is_clean_store(),
                &self.platform,
                machine,
            )
        {
            return action;
        }
        FaultAction::Recover {
            state_pc: entry.state_pc,
        }
    }

    pub(crate) fn recover<S: MachineState>(
        &self,
        host_pc: u64,
        machine: &S,
        context: &mut GuestContext,
    ) -> Result<Option<FaultSite>, RecoveryError> {
        finish_interrupted_reads();
        let Some(entry) = self.lookup(host_pc) else {
            return Ok(None);
        };
        runtime::helpers::atomic::release_atomic_lock(context);
        entry
            .block()
            .recover(entry.fault, entry.statepoint, machine, context)
            .map(Some)
    }

    pub(crate) fn site(&self, host_pc: u64) -> Option<FaultSite> {
        let entry = self.lookup(host_pc)?;
        Some(entry.block().site(entry.fault))
    }

    pub(crate) fn recover_signal<S: MachineState>(
        &self,
        host_pc: u64,
        machine: &S,
        context: &mut GuestContext,
    ) -> Result<Option<crate::recovery::SignalSite>, RecoveryError> {
        // Resume the short critical section before running guest signal code.
        // A handler could otherwise re-enter the same lock on this thread.
        if context.backend.active_atomic_lock != 0 {
            return Ok(None);
        }
        finish_interrupted_reads();
        let Some(block) = self.block(host_pc) else {
            return Ok(None);
        };
        block.recovery.recover_signal(host_pc, machine, context)
    }

    fn lookup(&self, host_pc: u64) -> Option<Lookup> {
        if let Some(block) = self.block(host_pc) {
            let layout = block.recovery.layout();
            let tso = block.tso_binding(host_pc);
            let atomic = block.atomic_binding(host_pc);
            let state_pc = tso.map_or(host_pc, |binding| binding.site().hot_pc(layout));
            let (fault, statepoint) = block.recovery.lookup(state_pc)?;
            return Some(Lookup {
                block: &block.recovery as *const RecoveryBlock as usize,
                fault,
                statepoint,
                state_pc,
                tso,
                atomic,
                is_lazy_cold: false,
            });
        }
        let hot_pc = self.lazy_tso.lookup_stub_hot_pc(host_pc)?;
        let block = self.block(hot_pc)?;
        let (fault, statepoint) = block.recovery.lookup(hot_pc)?;
        Some(Lookup {
            block: &block.recovery as *const RecoveryBlock as usize,
            fault,
            statepoint,
            state_pc: hot_pc,
            tso: None,
            atomic: None,
            is_lazy_cold: true,
        })
    }

    fn block(&self, host_pc: u64) -> Option<&PublishedBlock> {
        let mut node = self.buckets[bucket(host_pc)].load(Ordering::Acquire);
        while !node.is_null() {
            if (node.addr() & PAGE_ENTRY_TAG) == 0 {
                let current = unsafe { &*node.cast::<PublishedBlock>() };
                if current.recovery.contains(host_pc) {
                    return Some(current);
                }
                node = current.bucket_next.load(Ordering::Acquire);
            } else {
                let entry = unsafe {
                    &*node
                        .map_addr(|addr| addr & !PAGE_ENTRY_TAG)
                        .cast::<PageEntry>()
                };
                let current = entry.block();
                if current.recovery.contains(host_pc) {
                    return Some(current);
                }
                node = entry.bucket_next.load(Ordering::Acquire);
            }
        }
        None
    }
}

#[derive(Debug)]
#[repr(C)]
struct PublishedBlock {
    recovery: RecoveryBlock,
    bucket_next: AtomicPtr<u8>,
}

const _: () = assert!(core::mem::size_of::<PublishedBlock>() == 32);
const _: () = assert!(core::mem::align_of::<PublishedBlock>() >= 8);
const _: () = assert!(core::mem::size_of::<Option<PublishedBlock>>() == 32);

impl PublishedBlock {
    fn atomic_binding(&self, host_pc: u64) -> Option<AtomicBinding> {
        let layout = self.recovery.layout();
        let tail = self.recovery.tail();
        tail.atomic_sites().iter().find_map(|site| {
            (site.fault_pc(layout) == host_pc).then_some(AtomicBinding {
                site: site as *const AtomicSite as usize,
            })
        })
    }

    fn tso_binding(&self, host_pc: u64) -> Option<TsoBinding> {
        let layout = self.recovery.layout();
        let tail = self.recovery.tail();
        tail.tso_sites().iter().find_map(|site| {
            let role = if site.hot_pc(layout) == host_pc {
                TsoRole::Hot
            } else if site.cold_pc(layout) == Some(host_pc) {
                TsoRole::Cold
            } else {
                return None;
            };
            Some(TsoBinding {
                site: site as *const TsoSite as usize,
                role,
            })
        })
    }
}

#[derive(Debug)]
#[repr(C)]
struct PageEntry {
    block: NonZeroUsize,
    bucket_next: AtomicPtr<u8>,
}

impl PageEntry {
    fn new(block: NonZeroUsize) -> Self {
        Self {
            block,
            bucket_next: AtomicPtr::new(ptr::null_mut()),
        }
    }

    fn block(&self) -> &PublishedBlock {
        unsafe { &*(self.block.get() as *const PublishedBlock) }
    }
}

const _: () = assert!(core::mem::size_of::<PageEntry>() == 2 * core::mem::size_of::<usize>());
const _: () = assert!(core::mem::align_of::<PageEntry>() >= 8);
const _: () =
    assert!(core::mem::size_of::<Option<PageEntry>>() == core::mem::size_of::<PageEntry>());

#[derive(Copy, Clone)]
struct Lookup {
    block: usize,
    fault: RecoveryFault,
    statepoint: RecoveryStatepoint,
    state_pc: u64,
    tso: Option<TsoBinding>,
    atomic: Option<AtomicBinding>,
    is_lazy_cold: bool,
}

impl Lookup {
    fn block(&self) -> &RecoveryBlock {
        unsafe { &*(self.block as *const RecoveryBlock) }
    }
}

#[derive(Copy, Clone)]
struct TsoBinding {
    site: usize,
    role: TsoRole,
}

impl TsoBinding {
    fn site(&self) -> &TsoSite {
        unsafe {
            // SAFETY: TSO sites remain owned by their append-only published block.
            &*(self.site as *const TsoSite)
        }
    }
}

#[derive(Copy, Clone)]
struct AtomicBinding {
    site: usize,
}

impl AtomicBinding {
    fn site(&self) -> &AtomicSite {
        unsafe {
            // SAFETY: atomic sites remain owned by their append-only published block.
            &*(self.site as *const AtomicSite)
        }
    }
}

#[derive(Debug)]
struct StableArena<T, const N: usize> {
    slabs: Vec<Box<[Option<T>]>>,
    len: usize,
}

impl<T, const N: usize> Default for StableArena<T, N> {
    fn default() -> Self {
        Self {
            slabs: Vec::new(),
            len: 0,
        }
    }
}

impl<T, const N: usize> StableArena<T, N> {
    fn push(&mut self, value: T) -> &mut T {
        assert!(N != 0, "stable arena slabs cannot be empty");
        let slot = self.len % N;
        if slot == 0 {
            let mut slab = Vec::with_capacity(N);
            slab.resize_with(N, || None);
            self.slabs.push(slab.into_boxed_slice());
        }
        self.len += 1;
        let entry = &mut self
            .slabs
            .last_mut()
            .unwrap_or_else(|| unreachable!("a stable arena slab was added above"))[slot];
        *entry = Some(value);
        entry
            .as_mut()
            .unwrap_or_else(|| unreachable!("the arena slot was initialized above"))
    }

    #[cfg(test)]
    fn get(&self, index: usize) -> Option<&T> {
        self.slabs.get(index / N)?.get(index % N)?.as_ref()
    }
}

#[derive(Debug, Default)]
struct OwnedTable {
    blocks: StableArena<PublishedBlock, 1024>,
    pages: StableArena<PageEntry, 1024>,
    tails: TailArena,
}

#[cfg(test)]
mod tests {
    use super::StableArena;

    #[test]
    fn slab_growth_keeps_existing_addresses_stable() {
        let mut arena = StableArena::<u64, 2>::default();
        let first = arena.push(10) as *const u64 as usize;
        arena.push(20);
        arena.push(30);

        assert_eq!(arena.get(0), Some(&10));
        assert_eq!(
            arena.get(0).map(|value| value as *const u64 as usize),
            Some(first)
        );
    }
}

fn has_raw_recovery(
    layout: PublishedCodeLayout,
    body_byte_offset: u32,
    faults: &[aarch64_codegen::CompiledFault],
    statepoints: &[aarch64_codegen::CompiledStatepoint],
    host_pc: u64,
) -> bool {
    let Some(logical) = layout.pc_to_logical(host_pc) else {
        return false;
    };
    let Some(byte_offset) = logical.checked_sub(body_byte_offset) else {
        return false;
    };
    if byte_offset & 3 != 0 {
        return false;
    }
    let word_offset = byte_offset / 4;
    let fault_idx = faults.partition_point(|fault| fault.word_offset() < word_offset);
    let Some(&fault) = faults.get(fault_idx) else {
        return false;
    };
    if fault.word_offset() != word_offset {
        return false;
    }
    let sp_idx = statepoints.partition_point(|point| point.word_offset() <= word_offset);
    let Some(&point) = sp_idx.checked_sub(1).and_then(|idx| statepoints.get(idx)) else {
        return false;
    };
    point.guest_ip() == fault.guest_ip()
}

#[inline]
fn bucket(host_pc: u64) -> usize {
    (host_pc >> PAGE_SHIFT) as usize & BUCKET_MASK
}

const _: () = assert!(PAGE_SIZE == 4096);
