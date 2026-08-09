use crate::code_pos::HostAddr;
use core::mem::size_of;
use core::sync::atomic::{AtomicU64, Ordering};

use super::CodeHeapPlatform;

/// Atomically patch a single 32-bit instruction word. Signal-safe.
///
/// Caller provides the platform vtable for write-window and icache ops.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CodePatchWord {
    pub addr: HostAddr,
    pub word: u32,
}

/// Atomically patch one or more 32-bit instruction words. Signal-safe.
///
/// Writes occur in caller-provided order inside a single write window, then
/// instruction visibility is synchronized in page-local batches.
///
/// The order matters: link publication writes target literals before the
/// branch that makes those literals reachable. Sorting before writing can let
/// another thread observe a linked branch whose veneer still contains zero.
#[inline]
pub fn patch_code_words(platform: &CodeHeapPlatform, patches: &mut [CodePatchWord]) {
    match patches {
        [] => return,
        [single] => {
            patch_code_word(platform, single.addr, single.word);
            return;
        }
        _ => {}
    }

    with_write_window(platform, || unsafe {
        for patch in patches.iter() {
            // SAFETY: caller guarantees each address points at a writable/executable JIT code word.
            core::ptr::write_volatile(patch.addr.as_code_ptr(), patch.word);
        }
    });

    patches.sort_by_key(|patch| patch.addr);

    let page_size = (platform.page_size)().max(1);
    let mut start = patches[0].addr.get() as usize;
    let mut end = start.saturating_add(size_of::<u32>());
    let mut current_page = start / page_size;

    for patch in &patches[1..] {
        let addr = patch.addr.get() as usize;
        let page = addr / page_size;
        if page == current_page {
            end = addr.saturating_add(size_of::<u32>());
            continue;
        }

        (platform.sync_instruction_visibility)(start, end.saturating_sub(start));
        start = addr;
        end = addr.saturating_add(size_of::<u32>());
        current_page = page;
    }

    (platform.sync_instruction_visibility)(start, end.saturating_sub(start));
}

/// Atomically patch a single 32-bit instruction word. Signal-safe.
///
/// Caller provides the platform vtable for write-window and icache ops.
#[inline]
pub fn patch_code_word(platform: &CodeHeapPlatform, addr: HostAddr, word: u32) {
    with_write_window(platform, || unsafe {
        // SAFETY: caller guarantees `addr` points at a writable/executable JIT code word.
        core::ptr::write_volatile(addr.as_code_ptr(), word);
    });
    (platform.sync_instruction_visibility)(addr.get() as usize, size_of::<u32>());
}

/// Publish an aligned 64-bit value embedded in executable code.
///
/// The caller must make the code that reads this value reachable only after
/// this function returns.
#[inline]
pub fn patch_code_u64(platform: &CodeHeapPlatform, addr: HostAddr, value: u64) {
    debug_assert_eq!(addr.get() & 7, 0);
    with_write_window(platform, || unsafe {
        // SAFETY: caller guarantees an aligned, writable 64-bit slot in JIT code.
        (&*(addr.get() as *const AtomicU64)).store(value, Ordering::Release);
    });
}

/// Atomically patch two 32-bit instruction words. Signal-safe.
///
/// Both writes occur in a single write window; one icache sync covers the range.
#[inline]
pub fn patch_code_pair(
    platform: &CodeHeapPlatform,
    first_addr: HostAddr,
    first_word: u32,
    second_addr: HostAddr,
    second_word: u32,
) {
    if first_addr == second_addr {
        debug_assert_eq!(first_word, second_word);
        patch_code_word(platform, first_addr, first_word);
        return;
    }

    with_write_window(platform, || unsafe {
        // SAFETY: caller guarantees both addresses are writable code words.
        core::ptr::write_volatile(first_addr.as_code_ptr(), first_word);
        core::ptr::write_volatile(second_addr.as_code_ptr(), second_word);
    });

    let start = first_addr.min(second_addr).get() as usize;
    let end = first_addr.max(second_addr).get() as usize + size_of::<u32>();
    (platform.sync_instruction_visibility)(start, end.saturating_sub(start));
}

#[inline]
pub(super) fn with_write_window(platform: &CodeHeapPlatform, write_op: impl FnOnce()) {
    struct WriteWindowGuard {
        end_write_window: fn(),
    }

    impl Drop for WriteWindowGuard {
        #[inline]
        fn drop(&mut self) {
            (self.end_write_window)();
        }
    }

    (platform.begin_write_window)();
    let _guard = WriteWindowGuard {
        end_write_window: platform.end_write_window,
    };
    write_op();
}
