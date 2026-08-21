use core::ffi::c_void;
use core::ptr;

use runtime::callret::{
    CallRetStack, CallRetStackLayout, CallRetStackStorage, GuardedCallRetStackRegion,
    recover_callret_guard_fault,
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
        let region = GuardedCallRetStackRegion::new(PAGE_SIZE)
            .unwrap_or_else(|| panic!("invalid call/return stack page size"));
        let usable_len = region.writable_len();
        let allocation_len = region.allocation_len();
        let allocation = ntdll::reserve(allocation_len)
            .unwrap_or_else(|status| panic!("failed to reserve call/return stack: {status:#x}"));
        let base = region
            .writable_base(allocation as usize)
            .unwrap_or_else(|| panic!("call/return stack base overflow"));
        if let Err(status) = ntdll::commit(base as *mut c_void, usable_len, ntdll::PAGE_READWRITE) {
            let _ = ntdll::free(allocation);
            panic!("failed to commit call/return stack: {status:#x}");
        }

        let layout = region
            .layout(allocation as usize)
            .unwrap_or_else(|| panic!("call/return stack layout overflow"));
        unsafe {
            // SAFETY: the complete writable region was committed above.
            region.initialize(layout);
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
    let Some(reset) = recover_callret_guard_fault(&mut guest.runtime, fault_address) else {
        return false;
    };
    *callret_sp = reset;
    true
}

#[cfg(test)]
mod tests {
    use runtime::context::GuestContext;

    use super::recover_guard_fault;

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
