use core::ffi::c_void;
use core::mem::{offset_of, size_of};
use core::ptr;

mod guest_delivery;
mod host_fault;

pub(crate) use guest_delivery::{
    debug_service_skip_len, install_continue_handler, is_fast_fail, prepare_guest_fault,
    prepare_syscall, raise_fast_fail, remove_continue_handler,
};
pub use host_fault::reset;

pub(super) const EXCEPTION_ACCESS_VIOLATION: u32 = 0xc000_0005;
pub(super) const EXCEPTION_DATATYPE_MISALIGNMENT: u32 = 0x8000_0002;
pub(super) const EXCEPTION_ILLEGAL_INSTRUCTION: u32 = 0xc000_001d;
pub(super) const EXCEPTION_STACK_OVERFLOW: u32 = 0xc000_00fd;
pub(super) const EXCEPTION_WRITE_FAULT: usize = 1;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ExceptionRecord {
    exception_code: u32,
    exception_flags: u32,
    exception_record: *mut ExceptionRecord,
    exception_address: *mut c_void,
    number_parameters: u32,
    exception_information: [usize; 15],
}

#[repr(C, align(16))]
pub struct Arm64Context {
    context_flags: u32,
    cpsr: u32,
    x: [u64; 31],
    sp: u64,
    pc: u64,
    v: [[u8; 16]; 32],
    fpcr: u32,
    fpsr: u32,
    debug: [u8; 0x78],
}

impl ExceptionRecord {
    const fn empty() -> Self {
        Self {
            exception_code: 0,
            exception_flags: 0,
            exception_record: ptr::null_mut(),
            exception_address: ptr::null_mut(),
            number_parameters: 0,
            exception_information: [0; 15],
        }
    }
}

const _: () = {
    assert!(size_of::<ExceptionRecord>() == 0x98);
    assert!(size_of::<Arm64Context>() == 0x390);
    assert!(offset_of!(Arm64Context, sp) == 0x100);
    assert!(offset_of!(Arm64Context, pc) == 0x108);
    assert!(offset_of!(Arm64Context, v) == 0x110);
    assert!(offset_of!(Arm64Context, fpcr) == 0x310);
};
