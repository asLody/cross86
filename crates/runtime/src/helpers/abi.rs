use crate::context::GuestContext;
#[cfg(target_arch = "aarch64")]
use core::arch::global_asm;
use core::fmt;
use core::mem::offset_of;

#[cfg(target_arch = "aarch64")]
use super::cross86_sse_cmp_invalid;
use super::{
    cross86_cpuid_noop, cross86_environment_call_noop, cross86_idiv128, cross86_rdrand_fallback,
    cross86_sse_estimate, cross86_udiv128, cross86_x87_fxrstor_legacy, cross86_x87_fxsave_legacy,
    cross86_x87_op, cross86_xrstor, cross86_xsave,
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

/// All JIT-callable helper function pointers.
///
/// `Engine` owns an instance; `GuestContext.helper_table_ptr` points to it.
/// JIT code loads the table pointer, then loads the specific function pointer
/// via a fixed offset, and calls it with BLR.
#[repr(C)]
pub struct HelperTable {
    pub udiv128: unsafe extern "C" fn(*mut GuestContext, u64),
    pub idiv128: unsafe extern "C" fn(*mut GuestContext, u64),
    pub cpuid: unsafe extern "C" fn(*mut GuestContext, u64),
    pub rdrand: unsafe extern "C" fn(*mut GuestContext, u64),
    pub environment_call: unsafe extern "C" fn(*mut GuestContext, u64),
    pub runtime_call: unsafe extern "C" fn(u64, u64, u64) -> HelperPair128,
    pub sse_estimate: unsafe extern "C" fn(*mut GuestContext, u64, u64, u64) -> HelperPair128,
    /// x87 transcendental/complex operations dispatched by sub-opcode in arg.
    pub x87_op: unsafe extern "C" fn(*mut GuestContext, u64),
    pub x87_fxsave_legacy: unsafe extern "C" fn(*mut GuestContext, u64),
    pub x87_fxrstor_legacy: unsafe extern "C" fn(*mut GuestContext, u64),
    pub xsave: unsafe extern "C" fn(*mut GuestContext, u64),
    pub xrstor: unsafe extern "C" fn(*mut GuestContext, u64),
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

#[cfg(target_arch = "aarch64")]
unsafe extern "C" {
    fn cross86_udiv128_jit_entry(ctx: *mut GuestContext, divisor: u64);
    fn cross86_idiv128_jit_entry(ctx: *mut GuestContext, divisor: u64);
    pub fn cross86_sse_cmp_invalid_jit_entry();
    pub fn cross86_sse_estimate_jit_entry();
    fn cross86_x87_op_jit_entry(ctx: *mut GuestContext, sub: u64);
}

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
unsafe extern "C" {
    fn cross86_runtime_call_gate(context: u64, argument: u64, target: u64) -> HelperPair128;
}

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
global_asm!(
    r#"
    .p2align 2
    .globl cross86_runtime_call_gate
cross86_runtime_call_gate:
    sub sp, sp, 512
    stp x4, x5, [sp, 0]
    stp x6, x7, [sp, 16]
    stp x8, x9, [sp, 32]
    stp x10, x11, [sp, 48]
    stp x12, x13, [sp, 64]
    stp x14, x15, [sp, 80]
    stp x16, x17, [sp, 96]
    mrs x3, nzcv
    stp x3, x30, [sp, 112]
    stp q8, q9, [sp, 128]
    stp q10, q11, [sp, 160]
    stp q12, q13, [sp, 192]
    stp q14, q15, [sp, 224]
    stp q16, q17, [sp, 256]
    stp q18, q19, [sp, 288]
    stp q20, q21, [sp, 320]
    stp q22, q23, [sp, 352]
    stp q24, q25, [sp, 384]
    stp q26, q27, [sp, 416]
    stp q28, q29, [sp, 448]
    stp q30, q31, [sp, 480]
    blr x2
    ldp q30, q31, [sp, 480]
    ldp q28, q29, [sp, 448]
    ldp q26, q27, [sp, 416]
    ldp q24, q25, [sp, 384]
    ldp q22, q23, [sp, 352]
    ldp q20, q21, [sp, 320]
    ldp q18, q19, [sp, 288]
    ldp q16, q17, [sp, 256]
    ldp q14, q15, [sp, 224]
    ldp q12, q13, [sp, 192]
    ldp q10, q11, [sp, 160]
    ldp q8, q9, [sp, 128]
    ldp x3, x30, [sp, 112]
    ldp x16, x17, [sp, 96]
    ldp x14, x15, [sp, 80]
    ldp x12, x13, [sp, 64]
    ldp x10, x11, [sp, 48]
    ldp x8, x9, [sp, 32]
    ldp x6, x7, [sp, 16]
    ldp x4, x5, [sp, 0]
    msr nzcv, x3
    add sp, sp, 512
    ret
"#
);

#[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
unsafe extern "C" fn cross86_runtime_call_fallback(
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

// These wrappers preserve the JIT's live register bank around the Rust div
// implementations, including the pinned guest XMM bank in v16-v31 (caller-
// saved in AAPCS, always live under the global pinned-XMM invariant).
#[cfg(target_arch = "aarch64")]
global_asm!(
    r#"
    .p2align 2
    .globl {udiv_entry}
{udiv_entry}:
    stp x0, x30, [sp, -16]!
    stp x6, x10, [sp, -16]!
    stp x12, xzr, [sp, -16]!
    stp x7, x8, [sp, -16]!
    stp x9, x11, [sp, -16]!
    stp x13, x14, [sp, -16]!
    stp x15, x16, [sp, -16]!
    stp x17, x1, [sp, -16]!
    stp x18, x19, [sp, -16]!
    stp q2, q3, [sp, -32]!
    stp q4, q5, [sp, -32]!
    stp q6, q7, [sp, -32]!
    stp q8, q9, [sp, -32]!
    stp q10, q11, [sp, -32]!
    stp q12, q13, [sp, -32]!
    stp q14, q15, [sp, -32]!
    stp q16, q17, [sp, -32]!
    stp q18, q19, [sp, -32]!
    stp q20, q21, [sp, -32]!
    stp q22, q23, [sp, -32]!
    stp q24, q25, [sp, -32]!
    stp q26, q27, [sp, -32]!
    stp q28, q29, [sp, -32]!
    stp q30, q31, [sp, -32]!
    bl {udiv_impl}
    ldp q30, q31, [sp], 32
    ldp q28, q29, [sp], 32
    ldp q26, q27, [sp], 32
    ldp q24, q25, [sp], 32
    ldp q22, q23, [sp], 32
    ldp q20, q21, [sp], 32
    ldp q18, q19, [sp], 32
    ldp q16, q17, [sp], 32
    ldp q14, q15, [sp], 32
    ldp q12, q13, [sp], 32
    ldp q10, q11, [sp], 32
    ldp q8, q9, [sp], 32
    ldp q6, q7, [sp], 32
    ldp q4, q5, [sp], 32
    ldp q2, q3, [sp], 32
    ldp x18, x19, [sp], 16
    ldp x17, x1, [sp], 16
    ldp x15, x16, [sp], 16
    ldp x13, x14, [sp], 16
    ldp x9, x11, [sp], 16
    ldp x7, x8, [sp], 16
    ldp x12, xzr, [sp], 16
    ldp x6, x10, [sp], 16
    ldp x0, x30, [sp], 16
    ret

    .p2align 2
    .globl {idiv_entry}
{idiv_entry}:
    stp x0, x30, [sp, -16]!
    stp x6, x10, [sp, -16]!
    stp x12, xzr, [sp, -16]!
    stp x7, x8, [sp, -16]!
    stp x9, x11, [sp, -16]!
    stp x13, x14, [sp, -16]!
    stp x15, x16, [sp, -16]!
    stp x17, x1, [sp, -16]!
    stp x18, x19, [sp, -16]!
    stp q2, q3, [sp, -32]!
    stp q4, q5, [sp, -32]!
    stp q6, q7, [sp, -32]!
    stp q8, q9, [sp, -32]!
    stp q10, q11, [sp, -32]!
    stp q12, q13, [sp, -32]!
    stp q14, q15, [sp, -32]!
    stp q16, q17, [sp, -32]!
    stp q18, q19, [sp, -32]!
    stp q20, q21, [sp, -32]!
    stp q22, q23, [sp, -32]!
    stp q24, q25, [sp, -32]!
    stp q26, q27, [sp, -32]!
    stp q28, q29, [sp, -32]!
    stp q30, q31, [sp, -32]!
    bl {idiv_impl}
    ldp q30, q31, [sp], 32
    ldp q28, q29, [sp], 32
    ldp q26, q27, [sp], 32
    ldp q24, q25, [sp], 32
    ldp q22, q23, [sp], 32
    ldp q20, q21, [sp], 32
    ldp q18, q19, [sp], 32
    ldp q16, q17, [sp], 32
    ldp q14, q15, [sp], 32
    ldp q12, q13, [sp], 32
    ldp q10, q11, [sp], 32
    ldp q8, q9, [sp], 32
    ldp q6, q7, [sp], 32
    ldp q4, q5, [sp], 32
    ldp q2, q3, [sp], 32
    ldp x18, x19, [sp], 16
    ldp x17, x1, [sp], 16
    ldp x15, x16, [sp], 16
    ldp x13, x14, [sp], 16
    ldp x9, x11, [sp], 16
    ldp x7, x8, [sp], 16
    ldp x12, xzr, [sp], 16
    ldp x6, x10, [sp], 16
    ldp x0, x30, [sp], 16
    ret

    .p2align 2
    .globl {sse_cmp_entry}
{sse_cmp_entry}:
    stp x0, x30, [sp, -16]!
    stp x7, x8, [sp, -16]!
    mrs x7, nzcv
    stp x7, x9, [sp, -16]!
    stp x10, x11, [sp, -16]!
    stp x12, x13, [sp, -16]!
    stp x14, x15, [sp, -16]!
    stp x16, x17, [sp, -16]!
    stp x18, x19, [sp, -16]!
    stp q8, q9, [sp, -32]!
    stp q10, q11, [sp, -32]!
    stp q12, q13, [sp, -32]!
    stp q14, q15, [sp, -32]!
    stp q16, q17, [sp, -32]!
    stp q18, q19, [sp, -32]!
    stp q20, q21, [sp, -32]!
    stp q22, q23, [sp, -32]!
    stp q24, q25, [sp, -32]!
    stp q26, q27, [sp, -32]!
    stp q28, q29, [sp, -32]!
    stp q30, q31, [sp, -32]!
    bl {sse_cmp_impl}
    mov x6, x0
    ldp q30, q31, [sp], 32
    ldp q28, q29, [sp], 32
    ldp q26, q27, [sp], 32
    ldp q24, q25, [sp], 32
    ldp q22, q23, [sp], 32
    ldp q20, q21, [sp], 32
    ldp q18, q19, [sp], 32
    ldp q16, q17, [sp], 32
    ldp q14, q15, [sp], 32
    ldp q12, q13, [sp], 32
    ldp q10, q11, [sp], 32
    ldp q8, q9, [sp], 32
    ldp x18, x19, [sp], 16
    ldp x16, x17, [sp], 16
    ldp x14, x15, [sp], 16
    ldp x12, x13, [sp], 16
    ldp x10, x11, [sp], 16
    ldp x7, x9, [sp], 16
    msr nzcv, x7
    ldp x7, x8, [sp], 16
    ldp x0, x30, [sp], 16
    ret

    .p2align 2
    .globl {sse_estimate_entry}
{sse_estimate_entry}:
    stp x0, x30, [sp, -16]!
    stp x7, x8, [sp, -16]!
    mrs x7, nzcv
    stp x7, x9, [sp, -16]!
    stp x10, x11, [sp, -16]!
    stp x12, x13, [sp, -16]!
    stp x14, x15, [sp, -16]!
    stp x16, x17, [sp, -16]!
    stp x18, x19, [sp, -16]!
    stp q8, q9, [sp, -32]!
    stp q10, q11, [sp, -32]!
    stp q12, q13, [sp, -32]!
    stp q14, q15, [sp, -32]!
    stp q16, q17, [sp, -32]!
    stp q18, q19, [sp, -32]!
    stp q20, q21, [sp, -32]!
    stp q22, q23, [sp, -32]!
    stp q24, q25, [sp, -32]!
    stp q26, q27, [sp, -32]!
    stp q28, q29, [sp, -32]!
    stp q30, q31, [sp, -32]!
    bl {sse_estimate_impl}
    mov x4, x0
    mov x6, x1
    ldp q30, q31, [sp], 32
    ldp q28, q29, [sp], 32
    ldp q26, q27, [sp], 32
    ldp q24, q25, [sp], 32
    ldp q22, q23, [sp], 32
    ldp q20, q21, [sp], 32
    ldp q18, q19, [sp], 32
    ldp q16, q17, [sp], 32
    ldp q14, q15, [sp], 32
    ldp q12, q13, [sp], 32
    ldp q10, q11, [sp], 32
    ldp q8, q9, [sp], 32
    ldp x18, x19, [sp], 16
    ldp x16, x17, [sp], 16
    ldp x14, x15, [sp], 16
    ldp x12, x13, [sp], 16
    ldp x10, x11, [sp], 16
    ldp x7, x9, [sp], 16
    msr nzcv, x7
    ldp x7, x8, [sp], 16
    ldp x0, x30, [sp], 16
    ret

    .p2align 2
    .globl {x87_entry}
{x87_entry}:
    stp x0, x30, [sp, -16]!
    mrs x2, nzcv
    mrs x3, fpcr
    stp x2, x3, [sp, -16]!
    mrs x2, fpsr
    stp x1, x2, [sp, -16]!
    stp x4, x5, [sp, -16]!
    stp x6, x7, [sp, -16]!
    stp x8, x9, [sp, -16]!
    stp x10, x11, [sp, -16]!
    stp x12, x13, [sp, -16]!
    stp x14, x15, [sp, -16]!
    stp x16, x17, [sp, -16]!
    stp x18, x19, [sp, -16]!
    stp q2, q3, [sp, -32]!
    stp q4, q5, [sp, -32]!
    stp q6, q7, [sp, -32]!
    stp q8, q9, [sp, -32]!
    stp q10, q11, [sp, -32]!
    stp q12, q13, [sp, -32]!
    stp q14, q15, [sp, -32]!
    stp q16, q17, [sp, -32]!
    stp q18, q19, [sp, -32]!
    stp q20, q21, [sp, -32]!
    stp q22, q23, [sp, -32]!
    stp q24, q25, [sp, -32]!
    stp q26, q27, [sp, -32]!
    stp q28, q29, [sp, -32]!
    stp q30, q31, [sp, -32]!
    bl {x87_impl}
    ldp q30, q31, [sp], 32
    ldp q28, q29, [sp], 32
    ldp q26, q27, [sp], 32
    ldp q24, q25, [sp], 32
    ldp q22, q23, [sp], 32
    ldp q20, q21, [sp], 32
    ldp q18, q19, [sp], 32
    ldp q16, q17, [sp], 32
    ldp q14, q15, [sp], 32
    ldp q12, q13, [sp], 32
    ldp q10, q11, [sp], 32
    ldp q8, q9, [sp], 32
    ldp q6, q7, [sp], 32
    ldp q4, q5, [sp], 32
    ldp q2, q3, [sp], 32
    ldp x18, x19, [sp], 16
    ldp x16, x17, [sp], 16
    ldp x14, x15, [sp], 16
    ldp x12, x13, [sp], 16
    ldp x10, x11, [sp], 16
    ldp x8, x9, [sp], 16
    ldp x6, x7, [sp], 16
    ldp x4, x5, [sp], 16
    ldp x1, x2, [sp], 16
    msr fpsr, x2
    ldp x2, x3, [sp], 16
    msr nzcv, x2
    msr fpcr, x3
    ldp x0, x30, [sp], 16
    ret
    "#,
    udiv_entry = sym cross86_udiv128_jit_entry,
    udiv_impl = sym cross86_udiv128,
    idiv_entry = sym cross86_idiv128_jit_entry,
    idiv_impl = sym cross86_idiv128,
    sse_cmp_entry = sym cross86_sse_cmp_invalid_jit_entry,
    sse_cmp_impl = sym cross86_sse_cmp_invalid,
    sse_estimate_entry = sym cross86_sse_estimate_jit_entry,
    sse_estimate_impl = sym cross86_sse_estimate,
    x87_entry = sym cross86_x87_op_jit_entry,
    x87_impl = sym cross86_x87_op,
);

impl Default for HelperTable {
    fn default() -> Self {
        #[cfg(target_arch = "aarch64")]
        let udiv128 = cross86_udiv128_jit_entry;
        #[cfg(not(target_arch = "aarch64"))]
        let udiv128 = cross86_udiv128;

        #[cfg(target_arch = "aarch64")]
        let idiv128 = cross86_idiv128_jit_entry;
        #[cfg(not(target_arch = "aarch64"))]
        let idiv128 = cross86_idiv128;

        Self {
            udiv128,
            idiv128,
            cpuid: cross86_cpuid_noop,
            rdrand: cross86_rdrand_fallback,
            environment_call: cross86_environment_call_noop,
            #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
            runtime_call: cross86_runtime_call_gate,
            #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
            runtime_call: cross86_runtime_call_fallback,
            sse_estimate: cross86_sse_estimate,
            #[cfg(target_arch = "aarch64")]
            x87_op: cross86_x87_op_jit_entry,
            #[cfg(not(target_arch = "aarch64"))]
            x87_op: cross86_x87_op,
            x87_fxsave_legacy: cross86_x87_fxsave_legacy,
            x87_fxrstor_legacy: cross86_x87_fxrstor_legacy,
            xsave: cross86_xsave,
            xrstor: cross86_xrstor,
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
    pub const X87_OP: usize = offset_of!(HelperTable, x87_op);
    pub const X87_FXSAVE_LEGACY: usize = offset_of!(HelperTable, x87_fxsave_legacy);
    pub const X87_FXRSTOR_LEGACY: usize = offset_of!(HelperTable, x87_fxrstor_legacy);
    pub const XSAVE: usize = offset_of!(HelperTable, xsave);
    pub const XRSTOR: usize = offset_of!(HelperTable, xrstor);
}
