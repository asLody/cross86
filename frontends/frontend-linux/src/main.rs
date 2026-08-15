#![no_std]
#![no_main]
#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(missing_docs)]

use core::arch::global_asm;
use core::panic::PanicInfo;

use frontend_linux::{abort_on_panic, run_from_initial_stack, terminate};

global_asm!(
    ".global _start",
    "_start:",
    "mov x0, sp",
    "b {entry}",
    entry = sym loader_entry_from_stack,
);

#[unsafe(no_mangle)]
extern "C" fn loader_entry_from_stack(stack_base: *const usize) -> ! {
    let code = unsafe { run_from_initial_stack(stack_base) };
    terminate(code)
}

#[panic_handler]
fn panic(info: &PanicInfo<'_>) -> ! {
    abort_on_panic(info)
}
