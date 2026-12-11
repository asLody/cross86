use alloc::boxed::Box;
use alloc::sync::{Arc, Weak};
use alloc::vec;
use core::cell::UnsafeCell;
use core::fmt;
use core::ptr;

use crate::context::RuntimeState;

pub const CALLRET_EMPTY_GUEST_RIP: u64 = u64::MAX;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(C, align(16))]
pub struct CallRetEntry {
    pub guest_rip: u64,
    pub host_target: u64,
}

impl Default for CallRetEntry {
    #[inline]
    fn default() -> Self {
        Self {
            guest_rip: CALLRET_EMPTY_GUEST_RIP,
            host_target: 0,
        }
    }
}

pub const CALLRET_STACK_ENTRIES: usize = 4_095;
pub const CALLRET_STACK_ENTRY_SIZE: usize = core::mem::size_of::<CallRetEntry>();
pub const CALLRET_STACK_HOST_TARGET_OFFSET: usize = 8;
const CALLRET_STACK_BYTES: usize = CALLRET_STACK_ENTRIES * CALLRET_STACK_ENTRY_SIZE;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CallRetStackLayout {
    pub base: u64,
    pub end: u64,
    /// Start of a host-only guard range below `base`, or zero when unchecked.
    pub guard_start: u64,
}

impl CallRetStackLayout {
    #[must_use]
    #[inline]
    pub const fn heap(base: u64) -> Self {
        Self {
            base,
            end: base.wrapping_add(CALLRET_STACK_BYTES as u64),
            guard_start: 0,
        }
    }

    #[must_use]
    #[inline]
    pub const fn initial_pointer(self) -> u64 {
        self.end
    }

    #[must_use]
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.base != 0
            && self.base <= self.end
            && (self.guard_start == 0 || self.guard_start < self.base)
    }

    #[must_use]
    #[inline]
    pub const fn contains_pointer(self, pointer: u64) -> bool {
        pointer >= self.base && pointer <= self.end
    }

    #[must_use]
    #[inline]
    pub const fn contains_lower_guard(self, address: u64) -> bool {
        self.guard_start != 0 && address >= self.guard_start && address < self.base
    }

    #[inline]
    fn publish(self, runtime: &mut RuntimeState, pointer: u64) {
        debug_assert!(self.contains_pointer(pointer));
        runtime.callret_stack_ptr = pointer;
        runtime.callret_stack_base = self.base;
        runtime.callret_stack_guard_start = self.guard_start;
        runtime.callret_stack_end = self.end;
    }

    #[must_use]
    #[inline]
    const fn from_runtime(runtime: &RuntimeState) -> Self {
        Self {
            base: runtime.callret_stack_base,
            end: runtime.callret_stack_end,
            guard_start: runtime.callret_stack_guard_start,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct GuardedCallRetStackRegion {
    guard_size: usize,
    writable_len: usize,
    allocation_len: usize,
}

impl GuardedCallRetStackRegion {
    #[must_use]
    pub fn new(page_size: usize) -> Option<Self> {
        if page_size < CALLRET_STACK_ENTRY_SIZE || !page_size.is_power_of_two() {
            return None;
        }
        let entries_len = (CALLRET_STACK_ENTRIES + 1).checked_mul(CALLRET_STACK_ENTRY_SIZE)?;
        let writable_len = align_up(entries_len, page_size)?;
        let allocation_len = writable_len.checked_add(page_size.checked_mul(2)?)?;
        Some(Self {
            guard_size: page_size,
            writable_len,
            allocation_len,
        })
    }

    #[must_use]
    #[inline]
    pub const fn allocation_len(self) -> usize {
        self.allocation_len
    }

    #[must_use]
    #[inline]
    pub const fn writable_len(self) -> usize {
        self.writable_len
    }

    #[must_use]
    pub fn writable_base(self, allocation_base: usize) -> Option<usize> {
        allocation_base.checked_add(self.guard_size)
    }

    #[must_use]
    pub fn layout(self, allocation_base: usize) -> Option<CallRetStackLayout> {
        let base = self.writable_base(allocation_base)?;
        Some(CallRetStackLayout {
            base: base as u64,
            end: base.checked_add(CALLRET_STACK_BYTES)? as u64,
            guard_start: allocation_base as u64,
        })
    }

    /// Initializes the readable sentinel immediately above the logical stack.
    ///
    /// # Safety
    ///
    /// The writable portion of `layout` must be mapped for at least
    /// [`Self::writable_len`] bytes and exclusively owned by this stack.
    pub unsafe fn initialize(self, layout: CallRetStackLayout) {
        unsafe {
            (layout.end as *mut CallRetEntry).write(CallRetEntry::default());
        }
    }
}

#[must_use]
#[inline]
pub fn recover_callret_guard_fault(runtime: &mut RuntimeState, fault_address: u64) -> Option<u64> {
    let layout = CallRetStackLayout::from_runtime(runtime);
    if !layout.contains_lower_guard(fault_address) {
        return None;
    }
    let pointer = layout.initial_pointer();
    runtime.callret_stack_ptr = pointer;
    Some(pointer)
}

/// Owns the backing storage for the translated call/return stack.
///
/// Platform frontends may supply a guarded mapping so generated calls can omit
/// their normal-space check. Other users retain the heap-backed checked layout.
pub trait CallRetStackStorage: fmt::Debug + Send + Sync {
    /// Returns the stable layout of this storage allocation.
    fn layout(&self) -> CallRetStackLayout;

    /// Drops every cached return target from this stack.
    ///
    /// Code invalidation may race with translated code reading the stack. An
    /// implementation must make a racing entry conservatively miss rather
    /// than preserve a stale host target.
    fn invalidate(&self);
}

#[derive(Debug)]
pub struct CallRetStack {
    storage: Arc<dyn CallRetStackStorage>,
}

#[derive(Clone, Debug)]
pub(crate) struct CallRetStackHandle {
    storage: Weak<dyn CallRetStackStorage>,
}

impl CallRetStackHandle {
    pub(crate) fn refers_to(&self, stack: &CallRetStack) -> bool {
        core::ptr::addr_eq(self.storage.as_ptr(), Arc::as_ptr(&stack.storage))
    }

    #[inline]
    pub(crate) fn invalidate(&self) -> bool {
        let Some(storage) = self.storage.upgrade() else {
            return false;
        };
        storage.invalidate();
        true
    }
}

impl CallRetStack {
    #[must_use]
    #[inline]
    pub fn heap() -> Self {
        Self::new(HeapCallRetStack::new())
    }

    #[must_use]
    #[inline]
    pub fn new(storage: impl CallRetStackStorage + 'static) -> Self {
        assert!(
            storage.layout().is_valid(),
            "invalid call/return stack layout"
        );
        Self {
            storage: Arc::new(storage),
        }
    }

    #[must_use]
    #[inline]
    pub fn layout(&self) -> CallRetStackLayout {
        self.storage.layout()
    }

    #[must_use]
    #[inline]
    pub(crate) fn initial_pointer(&self) -> u64 {
        self.layout().initial_pointer()
    }

    #[must_use]
    #[inline]
    pub(crate) fn sanitize_pointer(&self, pointer: u64) -> u64 {
        let layout = self.layout();
        if layout.contains_pointer(pointer) {
            pointer
        } else {
            layout.initial_pointer()
        }
    }

    #[inline]
    pub(crate) fn publish_runtime(&self, runtime: &mut RuntimeState, pointer: u64) {
        self.layout().publish(runtime, pointer);
    }

    #[inline]
    pub(crate) fn pop_matching(&self, ptr: u64, guest_rip: u64) -> Option<u64> {
        let layout = self.layout();
        let next = ptr.checked_add(CALLRET_STACK_ENTRY_SIZE as u64)?;
        if ptr < layout.base
            || next > layout.end
            || (ptr - layout.base) % CALLRET_STACK_ENTRY_SIZE as u64 != 0
        {
            return None;
        }
        let entry = unsafe {
            // SAFETY: the pointer identifies one aligned entry in this stack's
            // live allocation. Invalidation can only turn a match into a miss.
            (ptr as *const CallRetEntry).read_volatile()
        };
        (entry.host_target != 0 && entry.guest_rip == guest_rip).then_some(next)
    }

    #[inline]
    pub(crate) fn invalidation_handle(&self) -> CallRetStackHandle {
        CallRetStackHandle {
            storage: Arc::downgrade(&self.storage),
        }
    }
}

#[derive(Debug)]
struct HeapCallRetStack {
    // Generated code owns mutable access to these entries. Keep the backing
    // allocation in an UnsafeCell so invalidation can clear it without
    // manufacturing a mutable Rust reference to JIT-owned memory.
    entries: UnsafeCell<Box<[CallRetEntry]>>,
}

// The backing memory is only accessed through generated code or raw stores in
// `invalidate`; a torn entry is safe because a zero host target always misses.
unsafe impl Sync for HeapCallRetStack {}

impl HeapCallRetStack {
    #[inline]
    fn new() -> Self {
        Self {
            entries: UnsafeCell::new(
                vec![CallRetEntry::default(); CALLRET_STACK_ENTRIES + 1].into_boxed_slice(),
            ),
        }
    }
}

impl CallRetStackStorage for HeapCallRetStack {
    #[inline]
    fn layout(&self) -> CallRetStackLayout {
        let entries = unsafe {
            // SAFETY: the Box pointer itself never changes after construction.
            &*self.entries.get()
        };
        CallRetStackLayout::heap(entries.as_ptr() as u64)
    }

    #[inline]
    fn invalidate(&self) {
        let entries = unsafe {
            // SAFETY: see the type-level ownership comment above.
            &*self.entries.get()
        };
        unsafe {
            // SAFETY: translated code treats this storage as an external
            // lock-free cache. Zeroing makes every existing entry miss.
            ptr::write_bytes(entries.as_ptr().cast_mut(), 0, entries.len());
        }
    }
}

#[inline]
fn align_up(value: usize, align: usize) -> Option<usize> {
    let mask = align.checked_sub(1)?;
    value.checked_add(mask).map(|aligned| aligned & !mask)
}

#[cfg(test)]
mod tests {
    use super::{
        CALLRET_STACK_ENTRIES, CALLRET_STACK_ENTRY_SIZE, CALLRET_STACK_HOST_TARGET_OFFSET,
        CallRetEntry, CallRetStack, GuardedCallRetStackRegion, recover_callret_guard_fault,
    };
    use crate::context::RuntimeState;

    #[test]
    fn entry_layout_matches_jit_contract() {
        assert_eq!(CALLRET_STACK_ENTRY_SIZE, 16);
        assert_eq!(core::mem::align_of::<CallRetEntry>(), 16);
        assert_eq!(core::mem::offset_of!(CallRetEntry, guest_rip), 0);
        assert_eq!(
            core::mem::offset_of!(CallRetEntry, host_target),
            CALLRET_STACK_HOST_TARGET_OFFSET
        );
    }

    #[test]
    fn guarded_region_includes_two_guards_and_a_sentinel() {
        let region = GuardedCallRetStackRegion::new(4096).expect("valid page size");
        let layout = region.layout(0x1_0000).expect("valid layout");

        assert_eq!(layout.guard_start, 0x1_0000);
        assert_eq!(layout.base, 0x1_1000);
        assert_eq!(layout.end - layout.base, CALLRET_STACK_ENTRIES as u64 * 16);
        assert!(region.writable_len() >= CALLRET_STACK_ENTRIES * 16 + 16);
        assert_eq!(region.allocation_len(), region.writable_len() + 2 * 4096);
        assert!(GuardedCallRetStackRegion::new(0).is_none());
        assert!(GuardedCallRetStackRegion::new(8).is_none());
        assert!(GuardedCallRetStackRegion::new(3000).is_none());
    }

    #[test]
    fn guard_recovery_resets_published_runtime_pointer() {
        let mut runtime = RuntimeState {
            callret_stack_ptr: 0x2000,
            callret_stack_base: 0x2000,
            callret_stack_guard_start: 0x1000,
            callret_stack_end: 0x4000,
            ..RuntimeState::default()
        };

        assert_eq!(
            recover_callret_guard_fault(&mut runtime, 0x1ff0),
            Some(0x4000)
        );
        assert_eq!(runtime.callret_stack_ptr, 0x4000);
        assert_eq!(recover_callret_guard_fault(&mut runtime, 0x2000), None);
    }

    #[test]
    fn heap_stack_has_one_sentinel_entry() {
        let stack = CallRetStack::heap();
        let layout = stack.layout();
        assert_ne!(layout.base, 0);
        assert_eq!(
            layout.end - layout.base,
            (CALLRET_STACK_ENTRIES * CALLRET_STACK_ENTRY_SIZE) as u64
        );
        assert_eq!(layout.guard_start, 0);
    }

    #[test]
    fn heap_stack_invalidation_drops_cached_target() {
        let stack = CallRetStack::heap();
        let layout = stack.layout();
        let top = layout.end - CALLRET_STACK_ENTRY_SIZE as u64;
        unsafe {
            // SAFETY: `top` is the final regular entry in the owned stack.
            (top as *mut CallRetEntry).write(CallRetEntry {
                guest_rip: 0x1234,
                host_target: 0x5678,
            });
        }

        assert!(stack.invalidation_handle().invalidate());

        let entry = unsafe {
            // SAFETY: `top` remains within the owned stack allocation.
            (top as *const CallRetEntry).read()
        };
        assert_eq!(entry.host_target, 0);
    }

    #[test]
    fn matching_pop_consumes_only_the_expected_return() {
        let stack = CallRetStack::heap();
        let layout = stack.layout();
        let top = layout.end - CALLRET_STACK_ENTRY_SIZE as u64;
        unsafe {
            // SAFETY: `top` is the final regular entry in the owned stack.
            (top as *mut CallRetEntry).write(CallRetEntry {
                guest_rip: 0x1234,
                host_target: 0x5678,
            });
        }

        assert_eq!(stack.pop_matching(top, 0x1234), Some(layout.end));
        assert_eq!(stack.pop_matching(top, 0x4321), None);
        assert_eq!(stack.pop_matching(layout.end, 0x1234), None);
    }

    #[test]
    fn matching_pop_rejects_empty_or_invalidated_entries() {
        let stack = CallRetStack::heap();
        let layout = stack.layout();
        let top = layout.end - CALLRET_STACK_ENTRY_SIZE as u64;

        assert_eq!(
            stack.pop_matching(layout.end, super::CALLRET_EMPTY_GUEST_RIP),
            None
        );

        unsafe {
            // SAFETY: `top` is the final regular entry in the owned stack.
            (top as *mut CallRetEntry).write(CallRetEntry {
                guest_rip: 0,
                host_target: 0,
            });
        }
        assert_eq!(stack.pop_matching(top, 0), None);
    }
}
