use alloc::boxed::Box;
use alloc::vec::Vec;
use core::ptr;
use core::sync::atomic::{AtomicPtr, Ordering};

use runtime::code::CodeHeapPlatform;
use runtime::context::GuestContext;
use runtime::sync::SpinMutex;

use crate::compile::atomic::AtomicSlowPath;
use crate::compile::tso::TsoPatch;
use crate::recovery::{
    FaultSite, MachineState, RecoveryBlock, RecoveryError, RecoveryFault, RecoveryMetadata,
    RecoveryStatepoint,
};

use super::atomic::AtomicSite;
use super::tso::{TsoRole, TsoSite};
use super::{FaultAction, HostFaultKind};

const PAGE_SHIFT: u32 = 12;
const PAGE_SIZE: u64 = 1 << PAGE_SHIFT;
const BUCKET_COUNT: usize = 4096;
const BUCKET_MASK: usize = BUCKET_COUNT - 1;

pub(crate) struct ExceptionMetadata {
    pub recovery: RecoveryMetadata,
    pub atomic_slow_paths: Vec<AtomicSlowPath>,
    pub tso_patches: Vec<TsoPatch>,
}

#[derive(Debug)]
pub(crate) struct ExceptionTable {
    platform: CodeHeapPlatform,
    buckets: Box<[AtomicPtr<PageEntry>]>,
    owned: SpinMutex<OwnedTable>,
}

impl ExceptionTable {
    pub(crate) fn new(platform: CodeHeapPlatform) -> Self {
        let mut buckets = Vec::with_capacity(BUCKET_COUNT);
        buckets.resize_with(BUCKET_COUNT, || AtomicPtr::new(ptr::null_mut()));
        Self {
            platform,
            buckets: buckets.into_boxed_slice(),
            owned: SpinMutex::new(OwnedTable::default()),
        }
    }

    pub(crate) fn publish(&self, host_entry: u64, metadata: ExceptionMetadata) {
        let Some(recovery) = RecoveryBlock::new(host_entry, metadata.recovery) else {
            return;
        };
        let mut sites = Vec::with_capacity(metadata.tso_patches.len());
        for patch in metadata.tso_patches {
            let Some(site) = TsoSite::new(host_entry, patch) else {
                continue;
            };
            if recovery.lookup(site.hot_pc()).is_some() {
                sites.push(site);
            } else {
                debug_assert!(
                    false,
                    "every TSO fixup must describe a faultable instruction"
                );
            }
        }
        let mut atomic_sites = Vec::with_capacity(metadata.atomic_slow_paths.len());
        for slow_path in metadata.atomic_slow_paths {
            let Some(site) = AtomicSite::new(host_entry, slow_path) else {
                continue;
            };
            if recovery.lookup(site.fault_pc()).is_some() {
                atomic_sites.push(site);
            } else {
                debug_assert!(
                    false,
                    "every atomic slow path must describe a faultable instruction"
                );
            }
        }

        let first_page = recovery.host_start() >> PAGE_SHIFT;
        let last_page = recovery.host_end().saturating_sub(1) >> PAGE_SHIFT;
        let page_count = usize::try_from(last_page - first_page + 1).unwrap_or(0);
        if page_count == 0 {
            return;
        }

        let block = PublishedBlock {
            recovery,
            atomic_sites: atomic_sites.into_boxed_slice(),
            tso_sites: sites.into_boxed_slice(),
            pages: BlockPages::new(page_count),
        };

        let mut owned = self.owned.lock();
        let block = owned.blocks.push(block);
        let block_ptr = block as *const PublishedBlock as usize;
        block.pages.bind(block_ptr);
        for (index, entry) in block.pages.as_mut_slice().iter_mut().enumerate() {
            let page = first_page + index as u64;
            let bucket = &self.buckets[bucket(page << PAGE_SHIFT)];
            let entry_ptr = entry as *mut PageEntry;
            loop {
                let head = bucket.load(Ordering::Acquire);
                entry.bucket_next.store(head, Ordering::Relaxed);
                if bucket
                    .compare_exchange(head, entry_ptr, Ordering::Release, Ordering::Relaxed)
                    .is_ok()
                {
                    break;
                }
            }
        }
    }

    pub(crate) fn action(&self, host_pc: u64, kind: HostFaultKind) -> FaultAction {
        let Some(entry) = self.lookup(host_pc) else {
            return FaultAction::Unhandled;
        };
        let Some(binding) = entry.tso else {
            return entry
                .atomic
                .map_or(
                    FaultAction::Recover { state_pc: host_pc },
                    |binding| match binding.role {
                        AtomicRole::Hot => binding.site().resolve(&self.platform),
                        AtomicRole::Cold => FaultAction::Recover { state_pc: host_pc },
                    },
                );
        };
        binding.site().resolve(binding.role, kind, &self.platform)
    }

    pub(crate) fn recover<S: MachineState>(
        &self,
        host_pc: u64,
        machine: &S,
        context: &mut GuestContext,
    ) -> Result<Option<FaultSite>, RecoveryError> {
        let Some(entry) = self.lookup(host_pc) else {
            return Ok(None);
        };
        if let Some(binding) = entry.atomic {
            binding.site().release_locks(host_pc, machine);
        }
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
        let Some(block) = self.block(host_pc) else {
            return Ok(None);
        };
        if let Some(binding) = block.atomic_binding(host_pc) {
            binding.site().release_locks(host_pc, machine);
        }
        block.recovery.recover_signal(host_pc, machine, context)
    }

    fn lookup(&self, host_pc: u64) -> Option<Lookup> {
        let block = self.block(host_pc)?;
        let tso = block.tso_binding(host_pc);
        let atomic = block.atomic_binding(host_pc);
        let state_pc = tso.map_or(host_pc, |binding| binding.site().hot_pc());
        let (fault, statepoint) = block.recovery.lookup(state_pc)?;
        Some(Lookup {
            block: &block.recovery as *const RecoveryBlock as usize,
            fault,
            statepoint,
            tso,
            atomic,
        })
    }

    fn block(&self, host_pc: u64) -> Option<&PublishedBlock> {
        let mut page = self.buckets[bucket(host_pc)].load(Ordering::Acquire);
        while !page.is_null() {
            let current = unsafe {
                // SAFETY: published page entries remain owned by this append-only table.
                &*page
            };
            let block = current.block();
            if block.recovery.contains(host_pc) {
                return Some(block);
            }
            page = current.bucket_next.load(Ordering::Acquire);
        }
        None
    }
}

#[derive(Debug)]
struct PublishedBlock {
    recovery: RecoveryBlock,
    atomic_sites: Box<[AtomicSite]>,
    tso_sites: Box<[TsoSite]>,
    pages: BlockPages,
}

impl PublishedBlock {
    fn atomic_binding(&self, host_pc: u64) -> Option<AtomicBinding> {
        self.atomic_sites.iter().find_map(|site| {
            let role = if site.fault_pc() == host_pc {
                AtomicRole::Hot
            } else if site.contains_lock_scope(host_pc) {
                AtomicRole::Cold
            } else {
                return None;
            };
            Some(AtomicBinding {
                site: site as *const AtomicSite as usize,
                role,
            })
        })
    }

    fn tso_binding(&self, host_pc: u64) -> Option<TsoBinding> {
        self.tso_sites.iter().find_map(|site| {
            let role = if site.hot_pc() == host_pc {
                TsoRole::Hot
            } else if site.cold_pc() == host_pc {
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
enum BlockPages {
    Inline { entries: [PageEntry; 2], len: u8 },
    Heap(Box<[PageEntry]>),
}

impl BlockPages {
    fn new(len: usize) -> Self {
        if len <= 2 {
            Self::Inline {
                entries: core::array::from_fn(|_| PageEntry::new()),
                len: len as u8,
            }
        } else {
            let mut entries = Vec::with_capacity(len);
            entries.resize_with(len, PageEntry::new);
            Self::Heap(entries.into_boxed_slice())
        }
    }

    fn bind(&mut self, block: usize) {
        for entry in self.as_mut_slice() {
            entry.block = block;
        }
    }

    fn as_mut_slice(&mut self) -> &mut [PageEntry] {
        match self {
            Self::Inline { entries, len } => &mut entries[..usize::from(*len)],
            Self::Heap(entries) => entries,
        }
    }
}

#[derive(Debug)]
struct PageEntry {
    block: usize,
    bucket_next: AtomicPtr<PageEntry>,
}

impl PageEntry {
    fn new() -> Self {
        Self {
            block: 0,
            bucket_next: AtomicPtr::new(ptr::null_mut()),
        }
    }

    fn block(&self) -> &PublishedBlock {
        unsafe {
            // SAFETY: published blocks remain owned by this append-only table.
            &*(self.block as *const PublishedBlock)
        }
    }
}

#[derive(Copy, Clone)]
struct Lookup {
    block: usize,
    fault: RecoveryFault,
    statepoint: RecoveryStatepoint,
    tso: Option<TsoBinding>,
    atomic: Option<AtomicBinding>,
}

impl Lookup {
    fn block(&self) -> &RecoveryBlock {
        unsafe {
            // SAFETY: recovery blocks remain owned by this append-only table.
            &*(self.block as *const RecoveryBlock)
        }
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
    role: AtomicRole,
}

impl AtomicBinding {
    fn site(&self) -> &AtomicSite {
        unsafe {
            // SAFETY: atomic sites remain owned by their append-only published block.
            &*(self.site as *const AtomicSite)
        }
    }
}

#[derive(Copy, Clone)]
enum AtomicRole {
    Hot,
    Cold,
}

#[derive(Debug)]
struct StableArena<T, const N: usize> {
    slabs: Vec<Box<[Option<T>; N]>>,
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
            self.slabs.push(Box::new(core::array::from_fn(|_| None)));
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
    // Page entries retain raw pointers to slab-backed blocks, whose addresses remain stable.
    blocks: StableArena<PublishedBlock, 64>,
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

#[inline]
fn bucket(host_pc: u64) -> usize {
    (host_pc >> PAGE_SHIFT) as usize & BUCKET_MASK
}

const _: () = assert!(PAGE_SIZE == 4096);
