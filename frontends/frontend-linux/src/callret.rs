use core::ffi::c_void;
use core::ptr;

use runtime::callret::{
    CALLRET_STACK_ENTRIES, CALLRET_STACK_ENTRY_SIZE, CallRetEntry, CallRetStack,
    CallRetStackLayout, CallRetStackStorage,
};

use crate::{abi, hostcalls};

#[derive(Debug)]
struct GuardedCallRetStack {
    mapping: *mut c_void,
    mapping_len: usize,
    usable_len: usize,
    layout: CallRetStackLayout,
}

// The mapping is owned by one EngineThread and is never accessed through this
// wrapper after that thread exits. The raw pointer only controls its lifetime.
unsafe impl Send for GuardedCallRetStack {}
unsafe impl Sync for GuardedCallRetStack {}

impl GuardedCallRetStack {
    fn new() -> Self {
        let page_size = usize::try_from(hostcalls::page_size())
            .ok()
            .filter(|size| *size != 0)
            .unwrap_or(4096);
        let entries_len = (CALLRET_STACK_ENTRIES + 1)
            .checked_mul(CALLRET_STACK_ENTRY_SIZE)
            .unwrap_or_else(|| panic!("call/return stack length overflow"));
        let usable_len = align_up(entries_len, page_size)
            .unwrap_or_else(|| panic!("call/return stack layout overflow"));
        let mapping_len = usable_len
            .checked_add(page_size.saturating_mul(2))
            .unwrap_or_else(|| panic!("call/return stack mapping overflow"));
        let mapping = hostcalls::mmap(
            ptr::null_mut(),
            mapping_len,
            abi::PROT_NONE,
            abi::MAP_PRIVATE | abi::MAP_ANON,
            -1,
            0,
        )
        .unwrap_or_else(|errno| panic!("failed to map call/return stack: errno {errno}"));
        let stack_base = (mapping as usize)
            .checked_add(page_size)
            .unwrap_or_else(|| panic!("call/return stack base overflow"));
        if let Err(errno) = hostcalls::mprotect(
            stack_base as *mut c_void,
            usable_len,
            abi::PROT_READ | abi::PROT_WRITE,
        ) {
            let _ = hostcalls::munmap(mapping, mapping_len);
            panic!("failed to enable call/return stack: errno {errno}");
        }

        let layout = CallRetStackLayout {
            base: stack_base as u64,
            end: (stack_base + CALLRET_STACK_ENTRIES * CALLRET_STACK_ENTRY_SIZE) as u64,
            guard_start: mapping as u64,
        };
        unsafe {
            // SAFETY: `end` is the last initialized entry in the writable mapping.
            (layout.end as *mut CallRetEntry).write(CallRetEntry::default());
        }
        Self {
            mapping,
            mapping_len,
            usable_len,
            layout,
        }
    }
}

impl Drop for GuardedCallRetStack {
    fn drop(&mut self) {
        let _ = hostcalls::munmap(self.mapping, self.mapping_len);
    }
}

impl CallRetStackStorage for GuardedCallRetStack {
    #[inline]
    fn layout(&self) -> CallRetStackLayout {
        self.layout
    }

    #[inline]
    fn invalidate(&self) {
        // Match FEX's Linux path: drop the pages while preserving the mapping
        // and permissions. A racing RET sees an empty entry and falls back.
        let _ = hostcalls::madvise(
            self.layout.base as *mut c_void,
            self.usable_len,
            abi::MADV_DONTNEED,
        );
    }
}

#[must_use]
pub(crate) fn guarded_callret_stack() -> CallRetStack {
    CallRetStack::new(GuardedCallRetStack::new())
}

fn align_up(value: usize, align: usize) -> Option<usize> {
    let addend = align.checked_sub(1)?;
    value.checked_add(addend).map(|aligned| aligned & !addend)
}

#[cfg(test)]
mod tests {
    #[cfg(target_os = "linux")]
    use super::GuardedCallRetStack;
    use super::align_up;
    #[cfg(target_os = "linux")]
    use runtime::callret::{CALLRET_STACK_ENTRY_SIZE, CallRetEntry, CallRetStackStorage};

    #[test]
    fn aligned_length_covers_the_sentinel() {
        assert_eq!(align_up(16, 4096), Some(4096));
        assert_eq!(align_up(4097, 4096), Some(8192));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn invalidation_discards_cached_target() {
        let stack = GuardedCallRetStack::new();
        let layout = stack.layout();
        let top = layout.end - CALLRET_STACK_ENTRY_SIZE as u64;
        unsafe {
            // SAFETY: `top` is the final regular entry in this owned mapping.
            (top as *mut CallRetEntry).write(CallRetEntry {
                guest_rip: 0x1234,
                host_target: 0x5678,
            });
        }

        stack.invalidate();

        let entry = unsafe {
            // SAFETY: MADV_DONTNEED retains the mapping and its permissions.
            (top as *const CallRetEntry).read()
        };
        assert_eq!(entry.host_target, 0);
    }
}
