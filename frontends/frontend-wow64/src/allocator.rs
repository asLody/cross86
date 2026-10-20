use core::alloc::{GlobalAlloc, Layout};
use core::cmp;
use core::panic::PanicInfo;
use core::ptr;

use crate::ntdll;

// Large translation tables should not compete with 32-bit guest allocations.
const NATIVE_MAPPING_THRESHOLD: usize = 1024 * 1024;
const NATIVE_MAPPING_TAG: usize = 1;

struct ProcessHeap;

#[global_allocator]
static ALLOCATOR: ProcessHeap = ProcessHeap;

unsafe impl GlobalAlloc for ProcessHeap {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let header = size_of::<usize>();
        let align = layout.align().max(header);
        let Some(size) = layout
            .size()
            .max(1)
            .checked_add(align)
            .and_then(|size| size.checked_add(header))
        else {
            return ptr::null_mut();
        };
        let native_mapping = size >= NATIVE_MAPPING_THRESHOLD;
        let raw = if native_mapping {
            ntdll::allocate(size, ntdll::PAGE_READWRITE)
                .map_or(ptr::null_mut(), |address| address as *mut u8)
        } else {
            ntdll::heap_alloc(size)
        };
        if raw.is_null() {
            return raw;
        }
        let start = unsafe { raw.add(header) };
        let result = ptr::with_exposed_provenance_mut::<u8>(start.addr().next_multiple_of(align));
        unsafe {
            result.sub(header).cast::<usize>().write(
                raw.addr()
                    | if native_mapping {
                        NATIVE_MAPPING_TAG
                    } else {
                        0
                    },
            );
        }
        result
    }

    unsafe fn dealloc(&self, pointer: *mut u8, _layout: Layout) {
        if pointer.is_null() {
            return;
        }
        let raw = unsafe { pointer.sub(size_of::<usize>()).cast::<usize>().read() };
        if raw & NATIVE_MAPPING_TAG != 0 {
            ntdll::free(raw & !NATIVE_MAPPING_TAG);
        } else {
            unsafe { ntdll::heap_free(ptr::with_exposed_provenance_mut(raw)) }
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { self.alloc(layout) };
        if !pointer.is_null() {
            unsafe { pointer.write_bytes(0, layout.size()) };
        }
        pointer
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let Ok(next_layout) = Layout::from_size_align(new_size, layout.align()) else {
            return ptr::null_mut();
        };
        let next = unsafe { self.alloc(next_layout) };
        if next.is_null() {
            return next;
        }
        unsafe {
            ptr::copy_nonoverlapping(pointer, next, cmp::min(layout.size(), new_size));
            self.dealloc(pointer, layout);
        }
        next
    }
}

#[panic_handler]
fn panic(_info: &PanicInfo<'_>) -> ! {
    ntdll::terminate_process(0xc000_0409)
}

const fn size_of<T>() -> usize {
    core::mem::size_of::<T>()
}
