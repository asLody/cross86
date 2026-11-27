use core::alloc::{GlobalAlloc, Layout};
use core::cmp;
use core::mem::size_of;
use core::ptr;

use crate::ntdll;

const HEAP_MIN_ALIGN: usize = 16;

struct ProcessHeap;

#[global_allocator]
static ALLOCATOR: ProcessHeap = ProcessHeap;

impl ProcessHeap {
    #[inline]
    unsafe fn alloc_overaligned(layout: Layout, zeroed: bool) -> *mut u8 {
        let header = size_of::<*mut u8>();
        let align = layout.align().max(header);
        let Some(size) = layout
            .size()
            .max(1)
            .checked_add(align)
            .and_then(|size| size.checked_add(header))
        else {
            return ptr::null_mut();
        };
        let raw = if zeroed {
            unsafe { ntdll::heap_alloc_zeroed(size) }
        } else {
            unsafe { ntdll::heap_alloc(size) }
        }
        .cast::<u8>();
        if raw.is_null() {
            return raw;
        }
        let result = raw.map_addr(|addr| (addr + header).next_multiple_of(align));
        unsafe {
            result.sub(header).cast::<*mut u8>().write(raw);
        }
        result
    }
}

unsafe impl GlobalAlloc for ProcessHeap {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.align() <= HEAP_MIN_ALIGN {
            return unsafe { ntdll::heap_alloc(layout.size().max(1)) }.cast::<u8>();
        }
        unsafe { Self::alloc_overaligned(layout, false) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ptr.is_null() {
            return;
        }
        if layout.align() <= HEAP_MIN_ALIGN {
            unsafe { ntdll::heap_free(ptr.cast()) };
            return;
        }
        let raw = unsafe { ptr.sub(size_of::<*mut u8>()).cast::<*mut u8>().read() };
        unsafe { ntdll::heap_free(raw.cast()) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.align() <= HEAP_MIN_ALIGN {
            return unsafe { ntdll::heap_alloc_zeroed(layout.size().max(1)) }.cast::<u8>();
        }
        unsafe { Self::alloc_overaligned(layout, true) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if layout.align() <= HEAP_MIN_ALIGN {
            if ptr.is_null() {
                return unsafe { ntdll::heap_alloc(new_size.max(1)) }.cast::<u8>();
            }
            return unsafe { ntdll::heap_realloc(ptr.cast(), new_size.max(1)) }.cast::<u8>();
        }
        let Ok(next_layout) = Layout::from_size_align(new_size, layout.align()) else {
            return ptr::null_mut();
        };
        let next = unsafe { self.alloc(next_layout) };
        if next.is_null() {
            return next;
        }
        unsafe {
            ptr::copy_nonoverlapping(ptr, next, cmp::min(layout.size(), new_size));
            self.dealloc(ptr, layout);
        }
        next
    }
}
