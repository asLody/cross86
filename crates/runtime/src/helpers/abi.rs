use core::fmt;
use core::mem::offset_of;

use crate::context::GuestContext;

use super::{
    cross86_atomic_op, cross86_rdrand_fallback, cross86_x87_fast_op_ptr, cross86_x87_op_ptr,
};

/// CPUID result for a single leaf/subleaf query.
#[derive(Copy, Clone, Debug, Default)]
#[repr(C)]
pub struct CpuidResult {
    pub eax: u32,
    pub ebx: u32,
    pub ecx: u32,
    pub edx: u32,
}

/// All runtime functions callable from translated code.
///
/// The backend owns the native calling convention. Runtime functions expose
/// ordinary C-compatible entry points and contain no translated-register ABI.
#[repr(C)]
pub struct HelperTable {
    pub rdrand: unsafe extern "C" fn(*mut GuestContext, u64),
    pub runtime_call: unsafe extern "C" fn(u64, u64, u64) -> HelperPair128,
    pub atomic_op: unsafe extern "C" fn(*mut GuestContext, u64),
    pub x87_op: unsafe extern "C" fn(*mut GuestContext, u64),
    pub x87_fast_op: unsafe extern "C" fn(*mut GuestContext, u64),
}

/// Pair-of-u64 helper result, returned in x0/x1 on AArch64.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
#[repr(C)]
pub struct HelperPair128 {
    pub lo: u64,
    pub hi: u64,
}

impl fmt::Debug for HelperTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HelperTable").finish_non_exhaustive()
    }
}

unsafe impl Send for HelperTable {}
unsafe impl Sync for HelperTable {}

unsafe extern "C" fn cross86_runtime_call(
    context: u64,
    argument: u64,
    target: u64,
) -> HelperPair128 {
    let callback = unsafe {
        core::mem::transmute::<usize, unsafe extern "C" fn(u64, u64) -> HelperPair128>(
            target as usize,
        )
    };
    unsafe { callback(context, argument) }
}

impl Default for HelperTable {
    fn default() -> Self {
        Self {
            rdrand: cross86_rdrand_fallback,
            runtime_call: cross86_runtime_call,
            atomic_op: cross86_atomic_op,
            x87_op: cross86_x87_op_ptr(),
            x87_fast_op: cross86_x87_fast_op_ptr(),
        }
    }
}

pub struct HelperTableLayout;

impl HelperTableLayout {
    pub const RDRAND: usize = offset_of!(HelperTable, rdrand);
    pub const RUNTIME_CALL: usize = offset_of!(HelperTable, runtime_call);
    pub const ATOMIC_OP: usize = offset_of!(HelperTable, atomic_op);
    pub const X87_OP: usize = offset_of!(HelperTable, x87_op);
    pub const X87_FAST_OP: usize = offset_of!(HelperTable, x87_fast_op);
}
