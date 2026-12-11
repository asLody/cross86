use core::alloc::{GlobalAlloc, Layout};
use core::cell::UnsafeCell;
use core::cmp::Ordering as CmpOrdering;
use core::ffi::c_void;
use core::hint::spin_loop;
use core::ptr::{NonNull, null_mut};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use lock_api::{GuardSend, Mutex, MutexGuard, RawMutex};
use talc::{OomHandler, Span, Talc};

use crate::{abi, hostcalls};

const DEFAULT_HEAP_CHUNK_SIZE: usize = 256 * 1024;
const CLAIM_ATTEMPTS: usize = 4;
const MMAP_PROT_READ_WRITE: i32 = abi::PROT_READ | abi::PROT_WRITE;
const MMAP_FLAGS_PRIVATE_ANON: i32 = abi::MAP_PRIVATE | abi::MAP_ANON;
const RELEASE_LOCK_ON_REALLOC_LIMIT: usize = 0x10000;
/// Alignment every recycled block satisfies, so a block can serve any request
/// in its size class. Talc pads a request whose alignment exceeds its own
/// granularity, so asking for more than a word here inflates every small
/// allocation and the heap grows without bound.
const CACHE_ALIGN: usize = 8;
/// Word-sized classes cover bookkeeping objects without internal waste. Larger
/// compiler buffers use geometric classes, matching the growth policy of
/// `Vec` while keeping the lookup constant-time.
const LINEAR_CACHE_CLASSES: usize = 16;
const LARGE_CACHE_CLASSES: usize = 8;
const CACHE_CLASSES: usize = LINEAR_CACHE_CLASSES + LARGE_CACHE_CLASSES;
const LARGE_CACHE_ALIGN: usize = 16;
const LARGE_CACHE_MIN_SIZE: usize = 256;
const CACHE_MAX_SIZE: usize = LARGE_CACHE_MIN_SIZE << (LARGE_CACHE_CLASSES - 1);
/// Blocks held per class. Beyond this the block goes back to Talc, so an
/// allocation burst cannot pin memory indefinitely.
const GLOBAL_CACHE_DEPTH: u32 = 512;
const GLOBAL_LARGE_CACHE_DEPTH: u32 = 32;
const THREAD_CACHE_COUNT: usize = 128;
const THREAD_CACHE_DEPTH: u32 = 64;
const THREAD_LARGE_CACHE_DEPTH: u32 = 8;
#[cfg(not(test))]
const THREAD_CACHE_POINTER_TAG: usize = 1;
const HOST_HEAP_MIN_ADDR: usize = 0x8000_0000_0000;
const HOST_HEAP_BASE: usize = 0xc000_0000_0000;
const HOST_HEAP_STRIDE_MIN: usize = 64 * 1024 * 1024;

static NEXT_HOST_HEAP_SLOT: AtomicUsize = AtomicUsize::new(0);

const _: () = assert!(THREAD_CACHE_COUNT.is_power_of_two());

#[derive(Debug)]
struct ForkRawMutex {
    locked: AtomicBool,
}

impl ForkRawMutex {
    const fn new() -> Self {
        Self {
            locked: AtomicBool::new(false),
        }
    }

    unsafe fn force_unlock_after_fork(&self) {
        self.locked.store(false, Ordering::Relaxed);
    }
}

unsafe impl RawMutex for ForkRawMutex {
    const INIT: Self = Self::new();
    type GuardMarker = GuardSend;

    fn lock(&self) {
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            while self.locked.load(Ordering::Relaxed) {
                spin_loop();
            }
        }
    }

    fn try_lock(&self) -> bool {
        self.locked
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
    }

    unsafe fn unlock(&self) {
        self.locked.store(false, Ordering::Release);
    }
}

pub struct LinuxHostAllocator {
    mutex: Mutex<ForkRawMutex, HeapState>,
    thread_caches: [ThreadCache; THREAD_CACHE_COUNT],
}

impl Default for LinuxHostAllocator {
    fn default() -> Self {
        Self::new()
    }
}

/// Free lists for the small, uniformly shaped allocations a compilation makes.
///
/// Translating one guest block asks for a few hundred short-lived blocks, and
/// Talc answers each from its general free lists. Holding recently freed blocks
/// in per-size lists turns the common request into a pop and the common release
/// into a push, and leaves Talc to the sizes and lifetimes that actually vary.
///
/// Every cached block was allocated at its class size and `CACHE_ALIGN`, so any
/// request the class covers can be served by any block in it, and a block
/// handed back to Talc carries the layout Talc issued it under.
struct SizeClassCache {
    /// Head of each class's free list, as an address so the cache stays
    /// `Send`; the mutex around it is what actually serializes access.
    heads: [usize; CACHE_CLASSES],
    depths: [u32; CACHE_CLASSES],
}

impl SizeClassCache {
    const fn new() -> Self {
        Self {
            heads: [0; CACHE_CLASSES],
            depths: [0; CACHE_CLASSES],
        }
    }

    /// The class serving `layout`, if the cache can serve it at all.
    const fn class_of(layout: Layout) -> Option<usize> {
        let size = layout.size();
        if size == 0 || size > CACHE_MAX_SIZE {
            return None;
        }
        if size <= LINEAR_CACHE_CLASSES * CACHE_ALIGN {
            return if layout.align() <= CACHE_ALIGN {
                Some((size + CACHE_ALIGN - 1) / CACHE_ALIGN - 1)
            } else {
                None
            };
        }
        if layout.align() > LARGE_CACHE_ALIGN {
            return None;
        }
        let rounded = if size < LARGE_CACHE_MIN_SIZE {
            LARGE_CACHE_MIN_SIZE
        } else {
            size.next_power_of_two()
        };
        let power = rounded.trailing_zeros() - LARGE_CACHE_MIN_SIZE.trailing_zeros();
        Some(LINEAR_CACHE_CLASSES + power as usize)
    }

    const fn layout_of(class: usize) -> Layout {
        if class < LINEAR_CACHE_CLASSES {
            let size = (class + 1) * CACHE_ALIGN;
            unsafe { Layout::from_size_align_unchecked(size, CACHE_ALIGN) }
        } else {
            let size = LARGE_CACHE_MIN_SIZE << (class - LINEAR_CACHE_CLASSES);
            unsafe { Layout::from_size_align_unchecked(size, LARGE_CACHE_ALIGN) }
        }
    }

    const fn global_depth(class: usize) -> u32 {
        if class < LINEAR_CACHE_CLASSES {
            GLOBAL_CACHE_DEPTH
        } else {
            GLOBAL_LARGE_CACHE_DEPTH
        }
    }

    const fn thread_depth(class: usize) -> u32 {
        if class < LINEAR_CACHE_CLASSES {
            THREAD_CACHE_DEPTH
        } else {
            THREAD_LARGE_CACHE_DEPTH
        }
    }

    fn pop(&mut self, class: usize) -> Option<NonNull<u8>> {
        let block = NonNull::new(self.heads[class] as *mut u8)?;
        // A free block stores the next link in its own first word.
        self.heads[class] = unsafe { block.as_ptr().cast::<usize>().read() };
        self.depths[class] -= 1;
        Some(block)
    }

    /// Keeps `block` for reuse, reporting whether it was taken.
    fn push(&mut self, class: usize, block: NonNull<u8>, limit: u32) -> bool {
        if self.depths[class] >= limit {
            return false;
        }
        unsafe { block.as_ptr().cast::<usize>().write(self.heads[class]) };
        self.heads[class] = block.as_ptr() as usize;
        self.depths[class] += 1;
        true
    }
}

struct ThreadCache {
    owner: AtomicUsize,
    blocks: UnsafeCell<SizeClassCache>,
}

impl ThreadCache {
    const fn new() -> Self {
        Self {
            owner: AtomicUsize::new(0),
            blocks: UnsafeCell::new(SizeClassCache::new()),
        }
    }

    unsafe fn reset_after_fork(&self) {
        unsafe { self.blocks.get().write(SizeClassCache::new()) };
        self.owner.store(0, Ordering::Relaxed);
    }

    // Only the owning thread may drain its lists, after its final allocation.
    unsafe fn release(&self, heap: &mut HeapState) {
        let blocks = unsafe { &mut *self.blocks.get() };
        for class in 0..CACHE_CLASSES {
            while let Some(block) = blocks.pop(class) {
                heap.release(block, SizeClassCache::layout_of(class));
            }
        }
        self.owner.store(0, Ordering::Release);
    }
}

// A cache is accessed only by the host thread that claimed its owner key.
unsafe impl Sync for ThreadCache {}

struct HeapState {
    talc: Talc<LinuxOomHandler>,
    cache: SizeClassCache,
}

impl HeapState {
    const fn new() -> Self {
        Self {
            talc: Talc::new(LinuxOomHandler::new()),
            cache: SizeClassCache::new(),
        }
    }

    fn allocate(&mut self, layout: Layout) -> *mut u8 {
        match SizeClassCache::class_of(layout) {
            Some(class) => {
                if let Some(block) = self.cache.pop(class) {
                    return block.as_ptr();
                }
                unsafe { self.talc.malloc(SizeClassCache::layout_of(class)) }
                    .map_or(null_mut(), |block| block.as_ptr())
            }
            None => unsafe { self.talc.malloc(layout) }.map_or(null_mut(), |block| block.as_ptr()),
        }
    }

    fn release(&mut self, block: NonNull<u8>, layout: Layout) {
        match SizeClassCache::class_of(layout) {
            Some(class) => {
                if !self
                    .cache
                    .push(class, block, SizeClassCache::global_depth(class))
                {
                    unsafe { self.talc.free(block, SizeClassCache::layout_of(class)) };
                }
            }
            None => unsafe { self.talc.free(block, layout) },
        }
    }
}

impl LinuxHostAllocator {
    pub const fn new() -> Self {
        Self {
            mutex: Mutex::const_new(ForkRawMutex::new(), HeapState::new()),
            thread_caches: [const { ThreadCache::new() }; THREAD_CACHE_COUNT],
        }
    }

    fn lock(&self) -> MutexGuard<'_, ForkRawMutex, HeapState> {
        self.mutex.lock()
    }

    #[cfg(not(test))]
    fn thread_cache(&self) -> Option<NonNull<SizeClassCache>> {
        let thread_pointer = host_thread_pointer();
        if thread_pointer & THREAD_CACHE_POINTER_TAG != 0 {
            let blocks = (thread_pointer & !THREAD_CACHE_POINTER_TAG) as *mut SizeClassCache;
            let caches = self.thread_caches.as_ptr_range();
            if blocks.addr() >= caches.start.addr() && blocks.addr() < caches.end.addr() {
                return NonNull::new(blocks);
            }
        }

        let owner = if thread_pointer == 0 {
            host_stack_pointer()
        } else {
            thread_pointer
        };
        if owner == 0 {
            return None;
        }
        let start = owner.wrapping_mul(0x9e37_79b9_7f4a_7c15) & (THREAD_CACHE_COUNT - 1);
        for distance in 0..THREAD_CACHE_COUNT {
            let cache = &self.thread_caches[(start + distance) & (THREAD_CACHE_COUNT - 1)];
            let current = cache.owner.load(Ordering::Relaxed);
            if current == owner
                || (current == 0
                    && cache
                        .owner
                        .compare_exchange(0, owner, Ordering::Acquire, Ordering::Relaxed)
                        .is_ok())
            {
                let blocks = cache.blocks.get();
                set_host_thread_pointer(blocks.addr() | THREAD_CACHE_POINTER_TAG);
                return NonNull::new(blocks);
            }
        }
        None
    }

    #[cfg(test)]
    const fn thread_cache(&self) -> Option<NonNull<SizeClassCache>> {
        // Hosted tests share TPIDR_EL0 with the Rust/libc TLS runtime.
        None
    }

    fn allocate(&self, layout: Layout) -> *mut u8 {
        let Some(class) = SizeClassCache::class_of(layout) else {
            return self.lock().allocate(layout);
        };
        // Only the owner accesses this cache, and pop cannot reenter the allocator.
        if let Some(mut cache) = self.thread_cache()
            && let Some(block) = unsafe { cache.as_mut() }.pop(class)
        {
            return block.as_ptr();
        }
        self.lock().allocate(SizeClassCache::layout_of(class))
    }

    fn release(&self, block: NonNull<u8>, layout: Layout) {
        let Some(class) = SizeClassCache::class_of(layout) else {
            self.lock().release(block, layout);
            return;
        };
        // End the owner's exclusive access before taking the shared heap lock.
        if let Some(mut cache) = self.thread_cache()
            && unsafe { cache.as_mut() }.push(class, block, SizeClassCache::thread_depth(class))
        {
            return;
        }
        self.lock().release(block, SizeClassCache::layout_of(class));
    }

    /// # Safety
    ///
    /// Only sound in a freshly forked child before any other thread exists:
    /// it discards lock and heap state that may have been copied mid-mutation.
    pub unsafe fn reset_after_process_clone(&self) {
        unsafe {
            // A multi-threaded fork can copy the allocator while another thread is
            // mid-mutation. The child must discard the inherited heap metadata and
            // start from a fresh Talc state instead of trying to resume it.
            self.mutex.raw().force_unlock_after_fork();
            self.mutex.data_ptr().write(HeapState::new());
            for cache in &self.thread_caches {
                cache.reset_after_fork();
            }
            set_host_thread_pointer(0);
        }
    }
}

#[cfg(all(not(test), target_arch = "aarch64"))]
fn host_thread_pointer() -> usize {
    let value: usize;
    unsafe {
        core::arch::asm!(
            "mrs {value}, tpidr_el0",
            value = lateout(reg) value,
            options(nomem, nostack, preserves_flags),
        );
    }
    value
}

#[cfg(all(not(test), not(target_arch = "aarch64")))]
const fn host_thread_pointer() -> usize {
    0
}

#[cfg(all(not(test), target_arch = "aarch64"))]
fn host_stack_pointer() -> usize {
    let value: usize;
    unsafe {
        core::arch::asm!(
            "mov {value}, sp",
            value = lateout(reg) value,
            options(nomem, nostack, preserves_flags),
        );
    }
    value
}

#[cfg(all(not(test), not(target_arch = "aarch64")))]
const fn host_stack_pointer() -> usize {
    0
}

#[cfg(target_arch = "aarch64")]
fn set_host_thread_pointer(value: usize) {
    unsafe {
        core::arch::asm!(
            "msr tpidr_el0, {value}",
            value = in(reg) value,
            options(nomem, nostack, preserves_flags),
        );
    }
}

#[cfg(not(target_arch = "aarch64"))]
const fn set_host_thread_pointer(_value: usize) {}

pub struct LinuxOomHandler;

impl LinuxOomHandler {
    pub const fn new() -> Self {
        Self
    }
}

pub const fn new_linux_host_allocator() -> LinuxHostAllocator {
    LinuxHostAllocator::new()
}

#[cfg_attr(not(test), global_allocator)]
static GLOBAL_ALLOCATOR: LinuxHostAllocator = LinuxHostAllocator::new();

pub(crate) fn reset_global_allocator_after_process_clone() {
    unsafe {
        GLOBAL_ALLOCATOR.reset_after_process_clone();
    }
}

pub(crate) fn release_thread_cache() {
    #[cfg(not(test))]
    {
        let pointer = host_thread_pointer();
        if pointer & THREAD_CACHE_POINTER_TAG == 0 {
            return;
        }
        let blocks = pointer & !THREAD_CACHE_POINTER_TAG;
        if let Some(cache) = GLOBAL_ALLOCATOR
            .thread_caches
            .iter()
            .find(|cache| cache.blocks.get().addr() == blocks)
        {
            set_host_thread_pointer(0);
            // SAFETY: the exiting thread owns this cache and has blocked signals.
            unsafe { cache.release(&mut GLOBAL_ALLOCATOR.lock()) };
        }
    }
}

fn map_allocator_chunk(chunk_size: usize) -> Result<*mut c_void, ()> {
    let attempt_limit = CLAIM_ATTEMPTS * 8;

    for _ in 0..attempt_limit {
        let slot = NEXT_HOST_HEAP_SLOT.fetch_add(1, Ordering::Relaxed);
        let Some(addr) = host_heap_slot_addr(slot, chunk_size) else {
            continue;
        };
        if let Ok(base) = hostcalls::mmap(
            addr as *mut c_void,
            chunk_size,
            MMAP_PROT_READ_WRITE,
            MMAP_FLAGS_PRIVATE_ANON | abi::MAP_FIXED_NOREPLACE,
            -1,
            0,
        ) {
            return Ok(base);
        }
    }

    for _ in 0..attempt_limit {
        let base = hostcalls::mmap(
            null_mut(),
            chunk_size,
            MMAP_PROT_READ_WRITE,
            MMAP_FLAGS_PRIVATE_ANON,
            -1,
            0,
        )
        .map_err(|_| ())?;

        if is_host_heap_mapping(base, chunk_size) {
            return Ok(base);
        }

        let _ = hostcalls::munmap(base, chunk_size);
    }

    Err(())
}

fn host_heap_slot_addr(slot: usize, chunk_size: usize) -> Option<usize> {
    let stride = align_up(chunk_size.max(HOST_HEAP_STRIDE_MIN), HOST_HEAP_STRIDE_MIN)?;
    HOST_HEAP_BASE.checked_add(slot.checked_mul(stride)?)
}

fn is_host_heap_mapping(base: *mut c_void, len: usize) -> bool {
    let start = base as usize;
    start >= HOST_HEAP_MIN_ADDR && start.checked_add(len).is_some()
}

impl OomHandler for LinuxOomHandler {
    fn handle_oom(talc: &mut Talc<Self>, layout: Layout) -> Result<(), ()> {
        let page_size = host_page_size();
        let mut chunk_size = requested_chunk_size(layout, page_size).ok_or(())?;

        for _ in 0..CLAIM_ATTEMPTS {
            let base = map_allocator_chunk(chunk_size)?;

            let span = Span::from_base_size(base.cast::<u8>(), chunk_size);
            if unsafe { talc.claim(span) }.is_ok() {
                return Ok(());
            }

            let _ = hostcalls::munmap(base, chunk_size);
            chunk_size = grown_chunk_size(chunk_size, page_size).ok_or(())?;
        }

        Err(())
    }
}

unsafe impl GlobalAlloc for LinuxHostAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        self.allocate(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { self.alloc(layout) };
        if !ptr.is_null() {
            unsafe { zero_allocation(ptr, layout.size()) };
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        self.release(unsafe { NonNull::new_unchecked(ptr) }, layout);
    }

    unsafe fn realloc(&self, ptr: *mut u8, old_layout: Layout, new_size: usize) -> *mut u8 {
        let nn_ptr = unsafe { NonNull::new_unchecked(ptr) };
        let new_layout = unsafe { Layout::from_size_align_unchecked(new_size, old_layout.align()) };
        let old_class = SizeClassCache::class_of(old_layout);
        let new_class = SizeClassCache::class_of(new_layout);

        // A block keeps the layout it was allocated under, so a resize that
        // stays inside one size class is already satisfied.
        if old_class.is_some() && old_class == new_class {
            return ptr;
        }
        // Crossing the cache boundary in either direction has to move the
        // block, so that what is freed later matches what was allocated.
        if old_class.is_some() || new_class.is_some() {
            let allocation = unsafe { self.alloc(new_layout) };
            if allocation.is_null() {
                return null_mut();
            }
            unsafe {
                allocation.copy_from_nonoverlapping(ptr, old_layout.size().min(new_size));
                self.dealloc(ptr, old_layout);
            }
            return allocation;
        }

        match new_size.cmp(&old_layout.size()) {
            CmpOrdering::Greater => {
                if let Ok(nn) =
                    unsafe { self.lock().talc.grow_in_place(nn_ptr, old_layout, new_size) }
                {
                    return nn.as_ptr();
                }

                let mut lock = self.lock();
                let allocation = match unsafe { lock.talc.malloc(new_layout) } {
                    Ok(ptr) => ptr,
                    Err(_) => return null_mut(),
                };

                if old_layout.size() > RELEASE_LOCK_ON_REALLOC_LIMIT {
                    drop(lock);
                    unsafe {
                        allocation
                            .as_ptr()
                            .copy_from_nonoverlapping(ptr, old_layout.size());
                    }
                    lock = self.lock();
                } else {
                    unsafe {
                        allocation
                            .as_ptr()
                            .copy_from_nonoverlapping(ptr, old_layout.size());
                    }
                }

                unsafe {
                    lock.talc.free(nn_ptr, old_layout);
                }
                allocation.as_ptr()
            }
            CmpOrdering::Less => {
                unsafe {
                    self.lock().talc.shrink(nn_ptr, old_layout, new_size);
                }
                ptr
            }
            CmpOrdering::Equal => ptr,
        }
    }
}

unsafe fn zero_allocation(ptr: *mut u8, len: usize) {
    let start = ptr as usize;
    let Some(end) = start.checked_add(len) else {
        unsafe { ptr.write_bytes(0, len) };
        return;
    };
    let page_size = host_page_size();
    let Some(page_start) = align_up(start, page_size) else {
        unsafe { ptr.write_bytes(0, len) };
        return;
    };
    let page_end = end & !(page_size - 1);

    if page_start >= page_end
        || hostcalls::madvise(
            page_start as *mut c_void,
            page_end - page_start,
            abi::MADV_DONTNEED,
        )
        .is_err()
    {
        unsafe { ptr.write_bytes(0, len) };
        return;
    }

    unsafe {
        ptr.write_bytes(0, page_start - start);
        (page_end as *mut u8).write_bytes(0, end - page_end);
    }
}

fn host_page_size() -> usize {
    usize::try_from(hostcalls::page_size())
        .ok()
        .filter(|value| *value != 0)
        .unwrap_or(4096)
}

fn requested_chunk_size(layout: Layout, page_size: usize) -> Option<usize> {
    let requested = layout
        .size()
        .checked_add(layout.align())?
        .checked_add(page_size)?;
    align_up(requested.max(DEFAULT_HEAP_CHUNK_SIZE), page_size)
}

fn grown_chunk_size(chunk_size: usize, page_size: usize) -> Option<usize> {
    let doubled = chunk_size.checked_mul(2)?;
    align_up(doubled, page_size)
}

fn align_up(value: usize, align: usize) -> Option<usize> {
    let addend = align.checked_sub(1)?;
    value.checked_add(addend).map(|aligned| aligned & !addend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exiting_thread_recycles_cached_blocks_and_releases_the_slot() {
        let allocator = new_linux_host_allocator();
        let cache = &allocator.thread_caches[0];
        cache.owner.store(42, Ordering::Relaxed);
        let mut heap = allocator.lock();
        for class in [0, LINEAR_CACHE_CLASSES, CACHE_CLASSES - 1] {
            let layout = SizeClassCache::layout_of(class);
            let block = NonNull::new(heap.allocate(layout)).unwrap_or_else(|| unreachable!());
            assert!(unsafe { &mut *cache.blocks.get() }.push(class, block, 1));
        }
        unsafe { cache.release(&mut heap) };
        assert_eq!(cache.owner.load(Ordering::Acquire), 0);
        for class in [0, LINEAR_CACHE_CLASSES, CACHE_CLASSES - 1] {
            assert_eq!(unsafe { &*cache.blocks.get() }.depths[class], 0);
            assert_eq!(heap.cache.depths[class], 1);
        }
    }

    #[test]
    fn alloc_and_free_round_trip() {
        let allocator = new_linux_host_allocator();
        let layout = Layout::from_size_align(64, 16)
            .unwrap_or_else(|err| panic!("layout creation failed: {err}"));

        let ptr = unsafe { GlobalAlloc::alloc(&allocator, layout) };
        assert!(!ptr.is_null());

        unsafe { GlobalAlloc::dealloc(&allocator, ptr, layout) };
    }

    #[test]
    fn realloc_keeps_existing_bytes() {
        let allocator = new_linux_host_allocator();
        let marker = b"cross86-allocator";
        let old_layout = Layout::from_size_align(marker.len(), 8)
            .unwrap_or_else(|err| panic!("layout creation failed: {err}"));
        let ptr = unsafe { GlobalAlloc::alloc(&allocator, old_layout) };
        assert!(!ptr.is_null());

        unsafe {
            core::slice::from_raw_parts_mut(ptr, marker.len()).copy_from_slice(marker);
        }

        let grown = unsafe { GlobalAlloc::realloc(&allocator, ptr, old_layout, 128) };
        assert!(!grown.is_null());

        let prefix = unsafe { core::slice::from_raw_parts(grown, marker.len()) };
        assert_eq!(prefix, marker);

        let new_layout = Layout::from_size_align(128, 8)
            .unwrap_or_else(|err| panic!("layout creation failed: {err}"));
        unsafe { GlobalAlloc::dealloc(&allocator, grown, new_layout) };
    }

    #[test]
    fn page_zeroing_preserves_neighboring_bytes() {
        let page_size = host_page_size();
        let map_len = page_size * 4;
        let base = hostcalls::mmap(
            null_mut(),
            map_len,
            MMAP_PROT_READ_WRITE,
            MMAP_FLAGS_PRIVATE_ANON,
            -1,
            0,
        )
        .unwrap_or_else(|errno| panic!("test mmap failed: {errno}"))
        .cast::<u8>();
        unsafe { base.write_bytes(0xa5, map_len) };

        let start = page_size / 2;
        let len = page_size * 3;
        unsafe { zero_allocation(base.add(start), len) };

        let bytes = unsafe { core::slice::from_raw_parts(base, map_len) };
        assert!(bytes[..start].iter().all(|&byte| byte == 0xa5));
        assert!(bytes[start..start + len].iter().all(|&byte| byte == 0));
        assert!(bytes[start + len..].iter().all(|&byte| byte == 0xa5));
        hostcalls::munmap(base.cast(), map_len)
            .unwrap_or_else(|errno| panic!("test munmap failed: {errno}"));
    }
}
