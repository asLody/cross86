use core::alloc::{GlobalAlloc, Layout};
use core::cmp;
use core::panic::PanicInfo;
use core::ptr;

use crate::ntdll;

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
        let raw = ntdll::heap_alloc(size).cast::<u8>();
        if raw.is_null() {
            return raw;
        }
        let start = unsafe { raw.add(header) };
        let result = ptr::with_exposed_provenance_mut::<u8>(start.addr().next_multiple_of(align));
        unsafe {
            result.sub(header).cast::<usize>().write(raw.addr());
        }
        result
    }

    unsafe fn dealloc(&self, pointer: *mut u8, _layout: Layout) {
        if pointer.is_null() {
            return;
        }
        let raw = unsafe { pointer.sub(size_of::<usize>()).cast::<usize>().read() };
        unsafe { ntdll::heap_free(ptr::with_exposed_provenance_mut(raw)) }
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
