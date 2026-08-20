use alloc::boxed::Box;
use alloc::sync::{Arc, Weak};
use alloc::vec;
use core::cell::UnsafeCell;
use core::fmt;
use core::ptr;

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

pub const CALLRET_STACK_ENTRIES: usize = 65_536;
pub const CALLRET_STACK_ENTRY_SIZE: usize = core::mem::size_of::<CallRetEntry>();
pub const CALLRET_STACK_HOST_TARGET_OFFSET: usize = 8;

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
            end: base.wrapping_add((CALLRET_STACK_ENTRIES * CALLRET_STACK_ENTRY_SIZE) as u64),
            guard_start: 0,
        }
    }
}

/// Owns the backing storage for the translated call/return stack.
///
/// Linux supplies a guarded mapping so the generated call path can omit its
/// normal-space check. Other users retain the heap-backed checked layout.
pub trait CallRetStackStorage: fmt::Debug + Send + Sync {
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
        Self {
            storage: Arc::new(storage),
        }
    }

    #[must_use]
    #[inline]
    pub fn layout(&self) -> CallRetStackLayout {
        self.storage.layout()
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
        (entry.guest_rip == guest_rip).then_some(next)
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

#[cfg(test)]
mod tests {
    use super::{
        CALLRET_STACK_ENTRIES, CALLRET_STACK_ENTRY_SIZE, CALLRET_STACK_HOST_TARGET_OFFSET,
        CallRetEntry, CallRetStack,
    };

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
}
