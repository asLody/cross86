use core::ffi::c_void;
use core::ptr;

use runtime::callret::{
    CALLRET_STACK_ENTRIES, CALLRET_STACK_ENTRY_SIZE, CallRetEntry, CallRetStack,
    CallRetStackLayout, CallRetStackStorage,
};
use runtime::context::GuestContext;

use crate::ntdll;

const PAGE_SIZE: usize = 4096;

#[derive(Debug)]
struct GuardedCallRetStack {
    allocation: *mut c_void,
    usable_len: usize,
    layout: CallRetStackLayout,
}

// The allocation is owned by one EngineThread. Generated code and cache
// invalidation access its contents through raw pointers under the same
// lock-free cache contract as the runtime's heap-backed storage.
unsafe impl Send for GuardedCallRetStack {}
unsafe impl Sync for GuardedCallRetStack {}

impl GuardedCallRetStack {
    fn new() -> Self {
        let entries_len = (CALLRET_STACK_ENTRIES + 1)
            .checked_mul(CALLRET_STACK_ENTRY_SIZE)
            .unwrap_or_else(|| panic!("call/return stack length overflow"));
        let usable_len = align_up(entries_len, PAGE_SIZE)
            .unwrap_or_else(|| panic!("call/return stack layout overflow"));
        let allocation_len = usable_len
            .checked_add(PAGE_SIZE * 2)
            .unwrap_or_else(|| panic!("call/return stack allocation overflow"));
        let allocation = ntdll::reserve(allocation_len)
            .unwrap_or_else(|status| panic!("failed to reserve call/return stack: {status:#x}"));
        let base = (allocation as usize)
            .checked_add(PAGE_SIZE)
            .unwrap_or_else(|| panic!("call/return stack base overflow"));
        if let Err(status) = ntdll::commit(base as *mut c_void, usable_len, ntdll::PAGE_READWRITE) {
            let _ = ntdll::free(allocation);
            panic!("failed to commit call/return stack: {status:#x}");
        }

        let layout = CallRetStackLayout {
            base: base as u64,
            end: (base + CALLRET_STACK_ENTRIES * CALLRET_STACK_ENTRY_SIZE) as u64,
            guard_start: allocation as u64,
        };
        unsafe {
            // SAFETY: `end` is the sentinel entry inside the committed range.
            (layout.end as *mut CallRetEntry).write(CallRetEntry::default());
        }
        Self {
            allocation,
            usable_len,
            layout,
        }
    }
}

impl Drop for GuardedCallRetStack {
    fn drop(&mut self) {
        let _ = ntdll::free(self.allocation);
    }
}

impl CallRetStackStorage for GuardedCallRetStack {
    #[inline]
    fn layout(&self) -> CallRetStackLayout {
        self.layout
    }

    #[inline]
    fn invalidate(&self) {
        unsafe {
            // SAFETY: generated code treats this range as an external lock-free
            // cache. Zeroing can only turn a racing return prediction into a miss.
            ptr::write_bytes(self.layout.base as *mut u8, 0, self.usable_len);
        }
    }
}

#[must_use]
pub(crate) fn guarded_callret_stack() -> CallRetStack {
    CallRetStack::new(GuardedCallRetStack::new())
}

pub(crate) fn recover_guard_fault(
    guest: &mut GuestContext,
    callret_sp: &mut u64,
    fault_address: u64,
) -> bool {
    let runtime = &mut guest.runtime;
    if runtime.callret_stack_guard_start == 0
        || fault_address < runtime.callret_stack_guard_start
        || fault_address >= runtime.callret_stack_base
    {
        return false;
    }

    *callret_sp = runtime.callret_stack_end;
    runtime.callret_stack_ptr = runtime.callret_stack_end;
    true
}

fn align_up(value: usize, align: usize) -> Option<usize> {
    let mask = align.checked_sub(1)?;
    value.checked_add(mask).map(|aligned| aligned & !mask)
}

#[cfg(test)]
mod tests {
    use runtime::context::GuestContext;

    use super::{align_up, recover_guard_fault};

    #[test]
    fn aligned_length_covers_the_sentinel() {
        assert_eq!(align_up(16, 4096), Some(4096));
        assert_eq!(align_up(4097, 4096), Some(8192));
    }

    #[test]
    fn lower_guard_fault_resets_the_live_stack_pointer() {
        let mut guest = GuestContext::default();
        guest.runtime.callret_stack_guard_start = 0x1000;
        guest.runtime.callret_stack_base = 0x2000;
        guest.runtime.callret_stack_end = 0x4000;
        guest.runtime.callret_stack_ptr = 0x2000;
        let mut callret_sp = 0x2000;

        assert!(recover_guard_fault(&mut guest, &mut callret_sp, 0x1ff0));
        assert_eq!(callret_sp, 0x4000);
        assert_eq!(guest.runtime.callret_stack_ptr, 0x4000);
        assert!(!recover_guard_fault(&mut guest, &mut callret_sp, 0x2000));
    }
}
