use core::fmt;
use core::mem::offset_of;

use crate::context::GuestContext;

use super::{
    cross86_atomic_op, cross86_cpuid_noop, cross86_environment_call_noop, cross86_idiv128,
    cross86_rdrand_fallback, cross86_sse_estimate, cross86_udiv128, cross86_x87_fast_op_ptr,
    cross86_x87_fxrstor_legacy, cross86_x87_fxsave_legacy, cross86_x87_op_ptr, cross86_xrstor,
    cross86_xsave,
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
    pub udiv128: unsafe extern "C" fn(*mut GuestContext, u64),
    pub idiv128: unsafe extern "C" fn(*mut GuestContext, u64),
    pub cpuid: unsafe extern "C" fn(*mut GuestContext, u64),
    pub rdrand: unsafe extern "C" fn(*mut GuestContext, u64),
    pub environment_call: unsafe extern "C" fn(*mut GuestContext, u64),
    pub runtime_call: unsafe extern "C" fn(u64, u64, u64) -> HelperPair128,
    pub sse_estimate: unsafe extern "C" fn(*mut GuestContext, u64, u64, u64) -> HelperPair128,
    pub atomic_op: unsafe extern "C" fn(*mut GuestContext, u64),
    pub x87_op: unsafe extern "C" fn(*mut GuestContext, u64),
    pub x87_fxsave_legacy: unsafe extern "C" fn(*mut GuestContext, u64),
    pub x87_fxrstor_legacy: unsafe extern "C" fn(*mut GuestContext, u64),
    pub xsave: unsafe extern "C" fn(*mut GuestContext, u64),
    pub xrstor: unsafe extern "C" fn(*mut GuestContext, u64),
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
            udiv128: cross86_udiv128,
            idiv128: cross86_idiv128,
            cpuid: cross86_cpuid_noop,
            rdrand: cross86_rdrand_fallback,
            environment_call: cross86_environment_call_noop,
            runtime_call: cross86_runtime_call,
            sse_estimate: cross86_sse_estimate,
            atomic_op: cross86_atomic_op,
            x87_op: cross86_x87_op_ptr(),
            x87_fxsave_legacy: cross86_x87_fxsave_legacy,
            x87_fxrstor_legacy: cross86_x87_fxrstor_legacy,
            xsave: cross86_xsave,
            xrstor: cross86_xrstor,
            x87_fast_op: cross86_x87_fast_op_ptr(),
        }
    }
}

/// Byte offsets of each helper function pointer within `HelperTable`.
pub struct HelperTableLayout;

impl HelperTableLayout {
    pub const UDIV128: usize = offset_of!(HelperTable, udiv128);
    pub const IDIV128: usize = offset_of!(HelperTable, idiv128);
    pub const CPUID: usize = offset_of!(HelperTable, cpuid);
    pub const RDRAND: usize = offset_of!(HelperTable, rdrand);
    pub const ENVIRONMENT_CALL: usize = offset_of!(HelperTable, environment_call);
    pub const RUNTIME_CALL: usize = offset_of!(HelperTable, runtime_call);
    pub const SSE_ESTIMATE: usize = offset_of!(HelperTable, sse_estimate);
    pub const ATOMIC_OP: usize = offset_of!(HelperTable, atomic_op);
    pub const X87_OP: usize = offset_of!(HelperTable, x87_op);
    pub const X87_FXSAVE_LEGACY: usize = offset_of!(HelperTable, x87_fxsave_legacy);
    pub const X87_FXRSTOR_LEGACY: usize = offset_of!(HelperTable, x87_fxrstor_legacy);
    pub const XSAVE: usize = offset_of!(HelperTable, xsave);
    pub const XRSTOR: usize = offset_of!(HelperTable, xrstor);
    pub const X87_FAST_OP: usize = offset_of!(HelperTable, x87_fast_op);
}
