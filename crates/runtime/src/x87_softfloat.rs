#[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
use core::mem::MaybeUninit;
use core::mem::{offset_of, size_of};

#[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
use crate::context::GuestContextLayout;

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
#[repr(C)]
pub struct X87SoftFloatResult {
    pub value: u64,
    pub precise_signif: u64,
    pub precise_signexp: u16,
    pub exception_flags: u8,
    pub c1: u8,
    pub denormal_input: u8,
    pub precise_valid: u8,
    pub reserved: [u8; 4],
}

const _: () = {
    assert!(size_of::<X87SoftFloatResult>() == 32);
    assert!(offset_of!(X87SoftFloatResult, value) == 0);
    assert!(offset_of!(X87SoftFloatResult, precise_signif) == 8);
    assert!(offset_of!(X87SoftFloatResult, precise_signexp) == 16);
    assert!(offset_of!(X87SoftFloatResult, exception_flags) == 18);
    assert!(offset_of!(X87SoftFloatResult, c1) == 19);
    assert!(offset_of!(X87SoftFloatResult, denormal_input) == 20);
    assert!(offset_of!(X87SoftFloatResult, precise_valid) == 21);
    assert!(offset_of!(X87SoftFloatResult, reserved) == 22);
};

#[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
const _: () = {
    assert!(GuestContextLayout::X87_TOP.is_multiple_of(4));
    assert!(GuestContextLayout::X87_TAG == GuestContextLayout::X87_TOP + 1);
    assert!(GuestContextLayout::X87_PRECISE_VALID == GuestContextLayout::X87_TOP + 2);
};

#[cfg(target_arch = "arm64ec")]
macro_rules! arm64_asm_header {
    () => {
        r##"
.macro TEXT_SECTION
    .text
.endm
.macro SYM_BEGIN name
    .globl __cross86_ec_asm_\name
    .p2align 4
__cross86_ec_asm_\name:
.endm
.macro SYM_END name
.endm
.macro PUB_SYM_BEGIN name
    .globl __cross86_ec_asm_\name
    .p2align 4
__cross86_ec_asm_\name:
.endm
.macro PUB_SYM_END name
.endm
.macro TAIL_SYM name
    b "#\name"
.endm
.macro CALL_SYM name
    bl __cross86_ec_asm_\name
.endm
.macro EXT80_REG_ENTRY
    stp     x0, x1, [sp, #-48]!
    stp     x2, x3, [sp, #16]
    str     x30, [sp, #32]
    mov     x0, x10
    mov     w1, w11
    mov     x2, x12
    mov     w3, w13
    bl      L_er_core
    mov     x10, x0
    mov     w11, w1
    ldr     x30, [sp, #32]
    ldp     x2, x3, [sp, #16]
    ldp     x0, x1, [sp], #48
    ret
.endm
.macro EXT80_FMOV_TO_D0 reg
    fmov    d16, \reg
.endm
.macro EXT80_FMOV_TO_D1 reg
    fmov    d17, \reg
.endm
.macro EXT80_FDIV_D0_D1
    fdiv    d16, d16, d17
.endm
.macro EXT80_FSQRT_D0
    fsqrt   d16, d16
.endm
.macro EXT80_FMOV_FROM_D0 reg
    fmov    \reg, d16
.endm
"##
    };
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
macro_rules! arm64_asm_header {
    () => {
        r#"
.macro TEXT_SECTION
    .section __TEXT,__text,regular,pure_instructions
    .p2align 4
_cross86_x87_softfloat_unit_start:
.endm
.macro SYM_BEGIN name
    .globl _\name
    .alt_entry _\name
    .p2align 4
_\name:
.endm
.macro SYM_END name
.endm
.macro PUB_SYM_BEGIN name
    .globl _\name
    .alt_entry _\name
    .p2align 4
_\name:
.endm
.macro PUB_SYM_END name
.endm
.macro TAIL_SYM name
    b _\name
.endm
.macro CALL_SYM name
    bl _\name
.endm
.macro EXT80_REG_ENTRY
    b       L_er_core
.endm
.macro EXT80_FMOV_TO_D0 reg
    fmov    d0, \reg
.endm
.macro EXT80_FMOV_TO_D1 reg
    fmov    d1, \reg
.endm
.macro EXT80_FDIV_D0_D1
    fdiv    d0, d0, d1
.endm
.macro EXT80_FSQRT_D0
    fsqrt   d0, d0
.endm
.macro EXT80_FMOV_FROM_D0 reg
    fmov    \reg, d0
.endm
"#
    };
}

#[cfg(all(target_arch = "aarch64", target_os = "windows"))]
macro_rules! arm64_asm_header {
    () => {
        r#"
.macro TEXT_SECTION
    .text
.endm
.macro SYM_BEGIN name
    .globl \name
    .p2align 4
\name:
.endm
.macro SYM_END name
.endm
.macro PUB_SYM_BEGIN name
    .globl \name
    .p2align 4
\name:
.endm
.macro PUB_SYM_END name
.endm
.macro TAIL_SYM name
    b \name
.endm
.macro CALL_SYM name
    bl \name
.endm
.macro EXT80_REG_ENTRY
    b       L_er_core
.endm
.macro EXT80_FMOV_TO_D0 reg
    fmov    d0, \reg
.endm
.macro EXT80_FMOV_TO_D1 reg
    fmov    d1, \reg
.endm
.macro EXT80_FDIV_D0_D1
    fdiv    d0, d0, d1
.endm
.macro EXT80_FSQRT_D0
    fsqrt   d0, d0
.endm
.macro EXT80_FMOV_FROM_D0 reg
    fmov    \reg, d0
.endm
"#
    };
}

#[cfg(all(
    target_arch = "aarch64",
    not(any(target_os = "macos", target_os = "windows"))
))]
macro_rules! arm64_asm_header {
    () => {
        r#"
.macro TEXT_SECTION
    .text
.endm
.macro SYM_BEGIN name
    .globl \name
    .hidden \name
    .type \name, %function
    .p2align 4
\name:
.endm
.macro SYM_END name
    .size \name, . - \name
.endm
.macro PUB_SYM_BEGIN name
    .globl \name
    .type \name, %function
    .p2align 4
\name:
.endm
.macro PUB_SYM_END name
    .size \name, . - \name
.endm
.macro TAIL_SYM name
    b \name
.endm
.macro CALL_SYM name
    bl \name
.endm
.macro EXT80_REG_ENTRY
    b       L_er_core
.endm
.macro EXT80_FMOV_TO_D0 reg
    fmov    d0, \reg
.endm
.macro EXT80_FMOV_TO_D1 reg
    fmov    d1, \reg
.endm
.macro EXT80_FDIV_D0_D1
    fdiv    d0, d0, d1
.endm
.macro EXT80_FSQRT_D0
    fsqrt   d0, d0
.endm
.macro EXT80_FMOV_FROM_D0 reg
    fmov    \reg, d0
.endm
"#
    };
}

#[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
core::arch::global_asm!(
    concat!(
        arm64_asm_header!(),
        include_str!("arm64/extf80_softfloat.s"),
        include_str!("arm64/x87_softfloat_kernels.s"),
        include_str!("arm64/x87_fast_op.s"),
        include_str!("arm64/x87_ext80_jit.s"),
    ),
    CTX_EXIT_ARG0 = const GuestContextLayout::EXIT_ARG0,
    CTX_EXIT_ARG1 = const GuestContextLayout::EXIT_ARG1,
    CTX_FP_STATUS = const GuestContextLayout::FP_STATUS,
    CTX_FP_CONTROL = const GuestContextLayout::FP_CONTROL,
    CTX_X87_STACK = const GuestContextLayout::X87_STACK_BASE,
    CTX_X87_TOP = const GuestContextLayout::X87_TOP,
    CTX_X87_PRECISE_SIGNEXP = const GuestContextLayout::X87_PRECISE_SIGNEXP,
    CTX_X87_PRECISE_SIGNIF = const GuestContextLayout::X87_PRECISE_SIGNIF,
);

#[cfg(target_arch = "aarch64")]
unsafe extern "C" {
    fn cross86_sf_arm64_fsqrt_f64(out: *mut X87SoftFloatResult, bits: u64, fcw: u32);
    fn cross86_sf_arm64_fsqrt_ext80(
        out: *mut X87SoftFloatResult,
        signif: u64,
        signexp: u32,
        fcw: u32,
    );
    fn cross86_sf_arm64_frndint_f64(out: *mut X87SoftFloatResult, bits: u64, fcw: u32);
    fn cross86_sf_arm64_frndint_ext80(
        out: *mut X87SoftFloatResult,
        signif: u64,
        signexp: u32,
        fcw: u32,
    );
    fn cross86_sf_arm64_fist_f64(out: *mut X87SoftFloatResult, bits: u64, packed_ctrl: u32);
    fn cross86_sf_arm64_fist_ext80(
        out: *mut X87SoftFloatResult,
        signif: u64,
        signexp_fcw: u32,
        width_trunc: u32,
    );
    fn cross86_sf_arm64_store_f64_from_ext80(
        out: *mut X87SoftFloatResult,
        signif: u64,
        signexp: u32,
        fcw: u32,
    );
    fn cross86_sf_arm64_store_f32_from_f64(out: *mut X87SoftFloatResult, bits: u64, fcw: u32);
    fn cross86_sf_arm64_store_f32_from_ext80(
        out: *mut X87SoftFloatResult,
        signif: u64,
        signexp: u32,
        fcw: u32,
    );
    fn cross86_sf_arm64_load_i64_to_f64(out: *mut X87SoftFloatResult, bits: u64, fcw: u32);
    fn cross86_sf_arm64_binary_ext80(
        out: *mut X87SoftFloatResult,
        a_sig: u64,
        a_se_op: u32,
        b_sig: u64,
        b_se_fcw: u32,
    );
}

#[cfg(target_arch = "arm64ec")]
macro_rules! define_arm64ec_sf3 {
    ($name:ident) => {
        #[inline]
        unsafe fn $name(out: *mut X87SoftFloatResult, a1: u64, a2: u32) {
            unsafe {
                core::arch::asm!(
                    concat!("bl __cross86_ec_asm_", stringify!($name)),
                    inout("x0") out => _,
                    inout("x1") a1 => _,
                    inout("w2") a2 => _,
                    clobber_abi("C"),
                );
            }
        }
    };
}

#[cfg(target_arch = "arm64ec")]
macro_rules! define_arm64ec_sf4 {
    ($name:ident) => {
        #[inline]
        unsafe fn $name(out: *mut X87SoftFloatResult, a1: u64, a2: u32, a3: u32) {
            unsafe {
                core::arch::asm!(
                    concat!("bl __cross86_ec_asm_", stringify!($name)),
                    inout("x0") out => _,
                    inout("x1") a1 => _,
                    inout("w2") a2 => _,
                    inout("w3") a3 => _,
                    clobber_abi("C"),
                );
            }
        }
    };
}

#[cfg(target_arch = "arm64ec")]
define_arm64ec_sf3!(cross86_sf_arm64_fsqrt_f64);
#[cfg(target_arch = "arm64ec")]
define_arm64ec_sf4!(cross86_sf_arm64_fsqrt_ext80);
#[cfg(target_arch = "arm64ec")]
define_arm64ec_sf3!(cross86_sf_arm64_frndint_f64);
#[cfg(target_arch = "arm64ec")]
define_arm64ec_sf4!(cross86_sf_arm64_frndint_ext80);
#[cfg(target_arch = "arm64ec")]
define_arm64ec_sf3!(cross86_sf_arm64_fist_f64);
#[cfg(target_arch = "arm64ec")]
define_arm64ec_sf4!(cross86_sf_arm64_fist_ext80);
#[cfg(target_arch = "arm64ec")]
define_arm64ec_sf4!(cross86_sf_arm64_store_f64_from_ext80);
#[cfg(target_arch = "arm64ec")]
define_arm64ec_sf3!(cross86_sf_arm64_store_f32_from_f64);
#[cfg(target_arch = "arm64ec")]
define_arm64ec_sf4!(cross86_sf_arm64_store_f32_from_ext80);
#[cfg(target_arch = "arm64ec")]
define_arm64ec_sf3!(cross86_sf_arm64_load_i64_to_f64);

#[cfg(target_arch = "arm64ec")]
#[inline]
unsafe fn cross86_sf_arm64_binary_ext80(
    out: *mut X87SoftFloatResult,
    a_sig: u64,
    a_se_op: u32,
    b_sig: u64,
    b_se_fcw: u32,
) {
    unsafe {
        core::arch::asm!(
            "bl __cross86_ec_asm_cross86_sf_arm64_binary_ext80",
            inout("x0") out => _,
            inout("x1") a_sig => _,
            inout("w2") a_se_op => _,
            inout("x3") b_sig => _,
            inout("w4") b_se_fcw => _,
            clobber_abi("C"),
        );
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
unsafe extern "C" {
    fn cross86_sf_fsqrt_f64(bits: u64, fcw: u16) -> X87SoftFloatResult;
    fn cross86_sf_fsqrt_ext80(signif: u64, signexp: u16, fcw: u16) -> X87SoftFloatResult;
    fn cross86_sf_frndint_f64(bits: u64, fcw: u16) -> X87SoftFloatResult;
    fn cross86_sf_frndint_ext80(signif: u64, signexp: u16, fcw: u16) -> X87SoftFloatResult;
    fn cross86_sf_fist_f64(bits: u64, fcw: u16, width: u8, truncate: u8) -> X87SoftFloatResult;
    fn cross86_sf_fist_ext80(
        signif: u64,
        signexp: u16,
        fcw: u16,
        width: u8,
        truncate: u8,
    ) -> X87SoftFloatResult;
    fn cross86_sf_store_f64_from_ext80(signif: u64, signexp: u16, fcw: u16) -> X87SoftFloatResult;
    fn cross86_sf_store_f32_from_f64(bits: u64, fcw: u16) -> X87SoftFloatResult;
    fn cross86_sf_store_f32_from_ext80(signif: u64, signexp: u16, fcw: u16) -> X87SoftFloatResult;
    fn cross86_sf_load_i64_to_f64(bits: u64, fcw: u16) -> X87SoftFloatResult;
}

#[inline]
pub fn fsqrt_f64(bits: u64, fcw: u16) -> X87SoftFloatResult {
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    {
        let mut out = MaybeUninit::<X87SoftFloatResult>::uninit();
        unsafe { cross86_sf_arm64_fsqrt_f64(out.as_mut_ptr(), bits, u32::from(fcw)) };
        unsafe { out.assume_init() }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
    {
        unsafe { cross86_sf_fsqrt_f64(bits, fcw) }
    }
}

#[inline]
pub fn fsqrt_ext80(signif: u64, signexp: u16, fcw: u16) -> X87SoftFloatResult {
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    {
        let mut out = MaybeUninit::<X87SoftFloatResult>::uninit();
        unsafe {
            cross86_sf_arm64_fsqrt_ext80(
                out.as_mut_ptr(),
                signif,
                u32::from(signexp),
                u32::from(fcw),
            )
        };
        unsafe { out.assume_init() }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
    {
        unsafe { cross86_sf_fsqrt_ext80(signif, signexp, fcw) }
    }
}

#[inline]
pub fn frndint_f64(bits: u64, fcw: u16) -> X87SoftFloatResult {
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    {
        let mut out = MaybeUninit::<X87SoftFloatResult>::uninit();
        unsafe { cross86_sf_arm64_frndint_f64(out.as_mut_ptr(), bits, u32::from(fcw)) };
        unsafe { out.assume_init() }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
    {
        unsafe { cross86_sf_frndint_f64(bits, fcw) }
    }
}

#[inline]
pub fn frndint_ext80(signif: u64, signexp: u16, fcw: u16) -> X87SoftFloatResult {
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    {
        let mut out = MaybeUninit::<X87SoftFloatResult>::uninit();
        unsafe {
            cross86_sf_arm64_frndint_ext80(
                out.as_mut_ptr(),
                signif,
                u32::from(signexp),
                u32::from(fcw),
            )
        };
        unsafe { out.assume_init() }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
    {
        unsafe { cross86_sf_frndint_ext80(signif, signexp, fcw) }
    }
}

#[inline]
pub fn fist_f64(bits: u64, fcw: u16, width: u8, truncate: bool) -> X87SoftFloatResult {
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    {
        let mut out = MaybeUninit::<X87SoftFloatResult>::uninit();
        let packed = u32::from(fcw) | (u32::from(width) << 16) | (u32::from(truncate) << 24);
        unsafe { cross86_sf_arm64_fist_f64(out.as_mut_ptr(), bits, packed) };
        unsafe { out.assume_init() }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
    {
        unsafe { cross86_sf_fist_f64(bits, fcw, width, u8::from(truncate)) }
    }
}

#[inline]
pub fn fist_ext80(
    signif: u64,
    signexp: u16,
    fcw: u16,
    width: u8,
    truncate: bool,
) -> X87SoftFloatResult {
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    {
        let mut out = MaybeUninit::<X87SoftFloatResult>::uninit();
        let se_fcw = u32::from(signexp) | (u32::from(fcw) << 16);
        let wt = u32::from(width) | (u32::from(truncate) << 8);
        unsafe { cross86_sf_arm64_fist_ext80(out.as_mut_ptr(), signif, se_fcw, wt) };
        unsafe { out.assume_init() }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
    {
        unsafe { cross86_sf_fist_ext80(signif, signexp, fcw, width, u8::from(truncate)) }
    }
}

#[inline]
pub fn store_f64_from_ext80(signif: u64, signexp: u16, fcw: u16) -> X87SoftFloatResult {
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    {
        let mut out = MaybeUninit::<X87SoftFloatResult>::uninit();
        unsafe {
            cross86_sf_arm64_store_f64_from_ext80(
                out.as_mut_ptr(),
                signif,
                u32::from(signexp),
                u32::from(fcw),
            )
        };
        unsafe { out.assume_init() }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
    {
        unsafe { cross86_sf_store_f64_from_ext80(signif, signexp, fcw) }
    }
}

#[inline]
pub fn store_f32_from_f64(bits: u64, fcw: u16) -> X87SoftFloatResult {
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    {
        let mut out = MaybeUninit::<X87SoftFloatResult>::uninit();
        unsafe { cross86_sf_arm64_store_f32_from_f64(out.as_mut_ptr(), bits, u32::from(fcw)) };
        unsafe { out.assume_init() }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
    {
        unsafe { cross86_sf_store_f32_from_f64(bits, fcw) }
    }
}

#[inline]
pub fn store_f32_from_ext80(signif: u64, signexp: u16, fcw: u16) -> X87SoftFloatResult {
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    {
        let mut out = MaybeUninit::<X87SoftFloatResult>::uninit();
        unsafe {
            cross86_sf_arm64_store_f32_from_ext80(
                out.as_mut_ptr(),
                signif,
                u32::from(signexp),
                u32::from(fcw),
            )
        };
        unsafe { out.assume_init() }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
    {
        unsafe { cross86_sf_store_f32_from_ext80(signif, signexp, fcw) }
    }
}

#[inline]
pub fn load_i64_to_f64(bits: u64, fcw: u16) -> X87SoftFloatResult {
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    {
        let mut out = MaybeUninit::<X87SoftFloatResult>::uninit();
        unsafe { cross86_sf_arm64_load_i64_to_f64(out.as_mut_ptr(), bits, u32::from(fcw)) };
        unsafe { out.assume_init() }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
    {
        unsafe { cross86_sf_load_i64_to_f64(bits, fcw) }
    }
}

#[inline]
pub fn binary_ext80(
    op: u8,
    a_sig: u64,
    a_se: u16,
    b_sig: u64,
    b_se: u16,
    fcw: u16,
) -> X87SoftFloatResult {
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    {
        let mut out = MaybeUninit::<X87SoftFloatResult>::uninit();
        let a_se_op = (u32::from(op) << 16) | u32::from(a_se);
        let b_se_fcw = (u32::from(fcw) << 16) | u32::from(b_se);
        unsafe {
            cross86_sf_arm64_binary_ext80(out.as_mut_ptr(), a_sig, a_se_op, b_sig, b_se_fcw);
            out.assume_init()
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
    {
        let _ = fcw;
        let a_conv = store_f64_from_ext80(a_sig, a_se, 0x037f);
        let b_conv = store_f64_from_ext80(b_sig, b_se, 0x037f);
        let a = f64::from_bits(a_conv.value);
        let b = f64::from_bits(b_conv.value);
        let res = match op {
            0 => a + b,
            1 => a - b,
            2 => a * b,
            _ => a / b,
        };
        let (signif, signexp) = f64_to_ext80_parts(res.to_bits());
        X87SoftFloatResult {
            value: res.to_bits(),
            precise_signif: signif,
            precise_signexp: signexp,
            exception_flags: (a_conv.exception_flags | b_conv.exception_flags) & 0x10,
            c1: 0,
            denormal_input: a_conv.denormal_input | b_conv.denormal_input,
            precise_valid: 1,
            reserved: [0; 4],
        }
    }
}

#[inline]
pub fn f64_to_ext80_parts(bits: u64) -> (u64, u16) {
    let sign = ((bits >> 48) as u16) & 0x8000;
    let exp = ((bits >> 52) & 0x7ff) as u16;
    let frac = bits & 0x000f_ffff_ffff_ffff;
    if exp == 0x7ff {
        if frac == 0 {
            (0x8000_0000_0000_0000, sign | 0x7fff)
        } else {
            (0x8000_0000_0000_0000 | (frac << 11), sign | 0x7fff)
        }
    } else if exp == 0 {
        if frac == 0 {
            (0, sign)
        } else {
            let lz = frac.leading_zeros();
            let sig = frac << lz;
            let e = (16383 - 1022 - (lz - 11)) as u16;
            (sig, sign | e)
        }
    } else {
        (0x8000_0000_0000_0000 | (frac << 11), sign | (exp + 0x3c00))
    }
}

#[inline]
pub fn f32_to_ext80_parts(bits: u32) -> (u64, u16) {
    let sign = ((bits >> 16) as u16) & 0x8000;
    let exp = ((bits >> 23) & 0xff) as u16;
    let frac = u64::from(bits & 0x007f_ffff);
    if exp == 0xff {
        if frac == 0 {
            (0x8000_0000_0000_0000, sign | 0x7fff)
        } else {
            (0x8000_0000_0000_0000 | (frac << 40), sign | 0x7fff)
        }
    } else if exp == 0 {
        if frac == 0 {
            (0, sign)
        } else {
            let lz = frac.leading_zeros();
            let sig = frac << lz;
            let e = (16383 - 126 - (lz - 40)) as u16;
            (sig, sign | e)
        }
    } else {
        (0x8000_0000_0000_0000 | (frac << 40), sign | (exp + 0x3f80))
    }
}

#[inline]
pub fn i64_to_ext80_parts(value: i64) -> (u64, u16) {
    if value == 0 {
        return (0, 0);
    }
    let sign = if value < 0 { 0x8000_u16 } else { 0 };
    let mag = value.unsigned_abs();
    let lz = mag.leading_zeros();
    (mag << lz, sign | (0x403e - lz as u16))
}

#[inline]
pub fn compare_ext80(
    a_sig: u64,
    a_se: u16,
    b_sig: u64,
    b_se: u16,
    signaling: bool,
) -> (u32, u8, bool) {
    let a_exp = a_se & 0x7fff;
    let b_exp = b_se & 0x7fff;
    let a_denorm = a_exp == 0 && a_sig != 0;
    let b_denorm = b_exp == 0 && b_sig != 0;
    let a_unnormal = a_exp != 0 && (a_sig >> 63) == 0;
    let b_unnormal = b_exp != 0 && (b_sig >> 63) == 0;
    let a_nan = (a_exp == 0x7fff && (a_sig & 0x7fff_ffff_ffff_ffff) != 0) || a_unnormal;
    let b_nan = (b_exp == 0x7fff && (b_sig & 0x7fff_ffff_ffff_ffff) != 0) || b_unnormal;
    if a_nan || b_nan {
        let a_snan =
            a_exp == 0x7fff && (a_sig & 0x7fff_ffff_ffff_ffff) != 0 && (a_sig & (1 << 62)) == 0;
        let b_snan =
            b_exp == 0x7fff && (b_sig & 0x7fff_ffff_ffff_ffff) != 0 && (b_sig & (1 << 62)) == 0;
        let exc = if signaling || a_snan || b_snan || a_unnormal || b_unnormal {
            16
        } else {
            0
        };
        return (0x45, exc, exc == 0 && (a_denorm || b_denorm));
    }
    let a_zero = a_exp == 0 && a_sig == 0;
    let b_zero = b_exp == 0 && b_sig == 0;
    let a_sign = (a_se >> 15) != 0;
    let b_sign = (b_se >> 15) != 0;
    if a_zero && b_zero {
        return (0x40, 0, false);
    }
    if a_zero {
        return (if b_sign { 0x00 } else { 0x01 }, 0, b_denorm);
    }
    if b_zero {
        return (if a_sign { 0x01 } else { 0x00 }, 0, a_denorm);
    }
    if a_sign != b_sign {
        return (if a_sign { 0x01 } else { 0x00 }, 0, a_denorm || b_denorm);
    }
    let norm = |sig: u64, exp: u16| -> (i32, u64) {
        if exp == 0 {
            let lz = sig.leading_zeros() as i32;
            (1 - lz, sig << lz)
        } else {
            (i32::from(exp), sig)
        }
    };
    let (ae, asig) = norm(a_sig, a_exp);
    let (be, bsig) = norm(b_sig, b_exp);
    let flags = match (ae, asig).cmp(&(be, bsig)) {
        core::cmp::Ordering::Equal => 0x40,
        core::cmp::Ordering::Less => {
            if a_sign {
                0x00
            } else {
                0x01
            }
        }
        core::cmp::Ordering::Greater => {
            if a_sign {
                0x01
            } else {
                0x00
            }
        }
    };
    (flags, 0, a_denorm || b_denorm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_stores_preserve_rounding_direction_at_boundaries() {
        // Results are ordered nearest-even, down, up, toward-zero.
        let cases = [
            (
                0x3ff0_0000_1000_0000,
                0x8000_0080_0000_0000,
                0x3fff,
                [0x3f80_0000, 0x3f80_0000, 0x3f80_0001, 0x3f80_0000],
                0b0100,
            ),
            (
                0xbff0_0000_1000_0000,
                0x8000_0080_0000_0000,
                0xbfff,
                [0xbf80_0000, 0xbf80_0001, 0xbf80_0000, 0xbf80_0000],
                0b0010,
            ),
            (
                0x3ff0_0000_3000_0000,
                0x8000_0180_0000_0000,
                0x3fff,
                [0x3f80_0002, 0x3f80_0001, 0x3f80_0002, 0x3f80_0001],
                0b0101,
            ),
            (
                0x3690_0000_0000_0000,
                0x8000_0000_0000_0000,
                0x3f69,
                [0, 0, 1, 0],
                0b0100,
            ),
            (
                0xb690_0000_0000_0000,
                0x8000_0000_0000_0000,
                0xbf69,
                [0x8000_0000, 0x8000_0001, 0x8000_0000, 0x8000_0000],
                0b0010,
            ),
            (
                0x47f0_0000_0000_0000,
                0x8000_0000_0000_0000,
                0x407f,
                [0x7f80_0000, 0x7f7f_ffff, 0x7f80_0000, 0x7f7f_ffff],
                0b0101,
            ),
        ];
        for (bits, signif, signexp, expected, directions) in cases {
            for (mode, expected) in expected.into_iter().enumerate() {
                let fcw = 0x037f | (mode as u16) << 10;
                let binary64 = store_f32_from_f64(bits, fcw);
                let extended = store_f32_from_ext80(signif, signexp, fcw);
                for result in [binary64, extended] {
                    assert_eq!(result.value, expected);
                    assert_eq!(result.c1, (directions >> mode) & 1);
                    assert_ne!(result.exception_flags & 1, 0);
                }
            }
        }
    }

    #[cfg(all(
        any(target_arch = "aarch64", target_arch = "arm64ec"),
        cross86_c_sf_ref
    ))]
    #[test]
    fn arm64_softfloat_matches_c_reference_differentially() {
        unsafe extern "C" {
            fn cross86_c_ref_sf_fsqrt_f64(bits: u64, fcw: u16) -> X87SoftFloatResult;
            fn cross86_c_ref_sf_fsqrt_ext80(
                signif: u64,
                signexp: u16,
                fcw: u16,
            ) -> X87SoftFloatResult;
            fn cross86_c_ref_sf_frndint_f64(bits: u64, fcw: u16) -> X87SoftFloatResult;
            fn cross86_c_ref_sf_frndint_ext80(
                signif: u64,
                signexp: u16,
                fcw: u16,
            ) -> X87SoftFloatResult;
            fn cross86_c_ref_sf_fist_f64(
                bits: u64,
                fcw: u16,
                width: u8,
                truncate: u8,
            ) -> X87SoftFloatResult;
            fn cross86_c_ref_sf_fist_ext80(
                signif: u64,
                signexp: u16,
                fcw: u16,
                width: u8,
                truncate: u8,
            ) -> X87SoftFloatResult;
            fn cross86_c_ref_sf_store_f64_from_ext80(
                signif: u64,
                signexp: u16,
                fcw: u16,
            ) -> X87SoftFloatResult;
            fn cross86_c_ref_sf_store_f32_from_f64(bits: u64, fcw: u16) -> X87SoftFloatResult;
            fn cross86_c_ref_sf_store_f32_from_ext80(
                signif: u64,
                signexp: u16,
                fcw: u16,
            ) -> X87SoftFloatResult;
            fn cross86_c_ref_sf_load_i64_to_f64(bits: u64, fcw: u16) -> X87SoftFloatResult;
        }

        let fcws: [u16; 12] = [
            0x007f, 0x047f, 0x087f, 0x0c7f, // PC=32, RC=0..3
            0x027f, 0x067f, 0x0a7f, 0x0e7f, // PC=64, RC=0..3
            0x037f, 0x077f, 0x0b7f, 0x0f7f, // PC=80, RC=0..3
        ];

        let mut f64_samples = alloc::vec![
            0_u64,
            0x8000_0000_0000_0000,
            1_u64,
            0x8000_0000_0000_0001,
            0x000f_ffff_ffff_ffff,
            0x800f_ffff_ffff_ffff,
            0x3fe0_0000_0000_0000, // 0.5
            0xbfe0_0000_0000_0000, // -0.5
            0x3fe0_0000_0000_0001, // 0.5 + eps
            0xbfe0_0000_0000_0001, // -0.5 - eps
            0x3ff0_0000_0000_0000, // 1.0
            0xbff0_0000_0000_0000, // -1.0
            0x3ff8_0000_0000_0000, // 1.5
            0xbff8_0000_0000_0000, // -1.5
            0x4004_0000_0000_0000, // 2.5
            0xc004_0000_0000_0000, // -2.5
            0x4000_0000_0000_0000, // 2.0
            0x4010_0000_0000_0000, // 4.0
            0x4005_bf0a_8b14_5769, // e
            0x4009_21fb_5444_2d18, // pi
            0x40df_fffc_0000_0000, // 32767.5
            0xc0e0_0000_0000_0000, // -32768.0
            0xc0e0_0010_0000_0000, // -32768.25
            0x41df_ffff_ffe0_0000, // 2147483647.5
            0xc1e0_0000_0000_0000, // -2147483648.0
            0x43df_ffff_ffff_ffff, // near 2^63
            0xc3e0_0000_0000_0000, // -2^63
            0x43e0_0000_0000_0000, // +2^63 (overflows i64)
            0x7fef_ffff_ffff_ffff, // DBL_MAX
            0xffef_ffff_ffff_ffff, // -DBL_MAX
            0x7ff0_0000_0000_0000, // +Inf
            0xfff0_0000_0000_0000, // -Inf
            0x7ff8_0000_0000_0001, // qNaN
            0xfff8_0000_0000_0001, // -qNaN
            0x7ff0_0000_0000_0001, // sNaN
        ];
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..2_000 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            f64_samples.push(rng);
        }

        for &bits in &f64_samples {
            for &fcw in &fcws {
                assert_eq!(
                    fsqrt_f64(bits, fcw),
                    unsafe { cross86_c_ref_sf_fsqrt_f64(bits, fcw) },
                    "fsqrt_f64 bits={bits:#x} fcw={fcw:#x}"
                );
                assert_eq!(
                    frndint_f64(bits, fcw),
                    unsafe { cross86_c_ref_sf_frndint_f64(bits, fcw) },
                    "frndint_f64 bits={bits:#x} fcw={fcw:#x}"
                );
                assert_eq!(
                    store_f32_from_f64(bits, fcw),
                    unsafe { cross86_c_ref_sf_store_f32_from_f64(bits, fcw) },
                    "store_f32_from_f64 bits={bits:#x} fcw={fcw:#x}"
                );
                assert_eq!(
                    load_i64_to_f64(bits, fcw),
                    unsafe { cross86_c_ref_sf_load_i64_to_f64(bits, fcw) },
                    "load_i64_to_f64 bits={bits:#x} fcw={fcw:#x}"
                );
                for width in [2_u8, 4, 8] {
                    for trunc in [false, true] {
                        assert_eq!(
                            fist_f64(bits, fcw, width, trunc),
                            unsafe { cross86_c_ref_sf_fist_f64(bits, fcw, width, u8::from(trunc)) },
                            "fist_f64 bits={bits:#x} fcw={fcw:#x} w={width} t={trunc}"
                        );
                    }
                }
            }
        }

        // Also test normalized + special ext80 inputs
        let mut ext80_samples = alloc::vec![
            (0_u64, 0_u16),
            (0_u64, 0x8000_u16),
            (1_u64, 0_u16),
            (1_u64, 0x8000_u16),
            (0x8000_0000_0000_0000, 0x3ffe),
            (0x8000_0000_0000_0000, 0xbffe),
            (0x8000_0000_0000_0001, 0x3ffe),
            (0x8000_0000_0000_0001, 0xbffe),
            (0x8000_0000_0000_0000, 0x3fff),
            (0x8000_0000_0000_0000, 0x4000),
            (0xc90f_daa2_2168_c235, 0x4000),
            (0xc90f_daa2_2168_c235, 0xc000),
            (0x8000_0000_0000_0000, 0x7fff),
            (0x8000_0000_0000_0000, 0xffff),
            (0xc000_0000_0000_0001, 0x7fff),
            (0x8000_0000_0000_0001, 0x7fff), // sNaN
        ];
        for _ in 0..1_500 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let signif = rng | 0x8000_0000_0000_0000;
            let exp = ((rng >> 48) as u16) & 0x7fff;
            let sign = ((rng >> 47) as u16 & 1) << 15;
            let se = if exp == 0 {
                sign | 1
            } else if exp == 0x7fff {
                sign | 0x7ffe
            } else {
                sign | exp
            };
            ext80_samples.push((signif, se));
        }

        for &(signif, signexp) in &ext80_samples {
            for &fcw in &fcws {
                assert_eq!(
                    fsqrt_ext80(signif, signexp, fcw),
                    unsafe { cross86_c_ref_sf_fsqrt_ext80(signif, signexp, fcw) },
                    "fsqrt_ext80 sig={signif:#x} se={signexp:#x} fcw={fcw:#x}"
                );
                assert_eq!(
                    store_f64_from_ext80(signif, signexp, fcw),
                    unsafe { cross86_c_ref_sf_store_f64_from_ext80(signif, signexp, fcw) },
                    "store_f64_from_ext80 sig={signif:#x} se={signexp:#x} fcw={fcw:#x}"
                );
                assert_eq!(
                    store_f32_from_ext80(signif, signexp, fcw),
                    unsafe { cross86_c_ref_sf_store_f32_from_ext80(signif, signexp, fcw) },
                    "store_f32_from_ext80 sig={signif:#x} se={signexp:#x} fcw={fcw:#x}"
                );
                if (signexp & 0x7fff) < 0x4033 || (signexp & 0x7fff) >= 0x403e {
                    assert_eq!(
                        frndint_ext80(signif, signexp, fcw),
                        unsafe { cross86_c_ref_sf_frndint_ext80(signif, signexp, fcw) },
                        "frndint_ext80 sig={signif:#x} se={signexp:#x} fcw={fcw:#x}"
                    );
                }
                for width in [4_u8, 8] {
                    for trunc in [false, true] {
                        assert_eq!(
                            fist_ext80(signif, signexp, fcw, width, trunc),
                            unsafe {
                                cross86_c_ref_sf_fist_ext80(
                                    signif,
                                    signexp,
                                    fcw,
                                    width,
                                    u8::from(trunc),
                                )
                            },
                            "fist_ext80 sig={signif:#x} se={signexp:#x} fcw={fcw:#x} w={width} t={trunc}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn arm64_ext80_reg_op_matches_softfloat_exhaustively() {
        #[repr(C)]
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        struct Ext80Pair {
            signif: u64,
            signexp: u64,
        }

        #[repr(C)]
        struct SoftFloatState {
            tininess: u8,
            rm: u8,
            flags: u8,
            prec: u8,
        }

        unsafe extern "C" {
            fn cross86_x87_ext80_reg_op_c(
                a_sig: u64,
                op_and_a_se: u32,
                b_sig: u64,
                b_se: u32,
            ) -> Ext80Pair;
            fn cross86_extF80_add(
                state: *mut SoftFloatState,
                a_sig: u64,
                a_se: u32,
                b_sig: u64,
                b_se: u32,
            ) -> Ext80Pair;
            fn cross86_extF80_sub(
                state: *mut SoftFloatState,
                a_sig: u64,
                a_se: u32,
                b_sig: u64,
                b_se: u32,
            ) -> Ext80Pair;
            fn cross86_extF80_mul(
                state: *mut SoftFloatState,
                a_sig: u64,
                a_se: u32,
                b_sig: u64,
                b_se: u32,
            ) -> Ext80Pair;
            fn cross86_extF80_div(
                state: *mut SoftFloatState,
                a_sig: u64,
                a_se: u32,
                b_sig: u64,
                b_se: u32,
            ) -> Ext80Pair;
            fn cross86_extF80_sqrt(
                state: *mut SoftFloatState,
                a_sig: u64,
                a_se: u32,
            ) -> Ext80Pair;
        }

        let mut vals = alloc::vec![
            (0_u64, 0_u16),
            (0_u64, 0x8000_u16),
            (1_u64, 0_u16),
            (1_u64, 0x8000_u16),
            (0x7fff_ffff_ffff_ffff_u64, 0_u16),
            (0x8000_0000_0000_0000_u64, 1_u16),
            (0x8000_0000_0000_0000_u64, 0x8001_u16),
            (0x8000_0000_0000_0001_u64, 1_u16),
            (0xffff_ffff_ffff_ffff_u64, 1_u16),
            (0x8000_0000_0000_0000_u64, 0x3ffe_u16),
            (0x8000_0000_0000_0000_u64, 0x3fff_u16),
            (0x8000_0000_0000_0001_u64, 0x3fff_u16),
            (0xffff_ffff_ffff_fffe_u64, 0x3fff_u16),
            (0xffff_ffff_ffff_ffff_u64, 0x3fff_u16),
            (0x8000_0000_0000_0000_u64, 0x4000_u16),
            (0xffff_ffff_ffff_ffff_u64, 0x4000_u16),
            (0xc90f_daa2_2168_c235_u64, 0x4000_u16),
            (0xc90f_daa2_2168_c235_u64, 0xc000_u16),
            (0x8000_0000_0000_0000_u64, 0x403f_u16),
            (0x8000_0000_0000_0000_u64, 0x4040_u16),
            (0xffff_ffff_ffff_ffff_u64, 0x7ffd_u16),
            (0xffff_ffff_ffff_ffff_u64, 0x7ffe_u16),
            (0x8000_0000_0000_0000_u64, 0x7ffe_u16),
            (0x8000_0000_0000_0000_u64, 0xfffe_u16),
            (0x8000_0000_0000_0000_u64, 0x7fff_u16),
            (0x8000_0000_0000_0000_u64, 0xffff_u16),
            (0xc000_0000_0000_0001_u64, 0x7fff_u16),
            (0x8000_0000_0000_0001_u64, 0x7fff_u16),
            (0x0000_0000_0000_0001_u64, 0x3fff_u16),
            (0x0000_0000_0000_0000_u64, 0x7fff_u16),
            (0x0000_0000_0000_0001_u64, 0x7fff_u16),
            (0x8000_0000_0000_0000_u64, 0x0000_u16),
            (0x8000_0000_0000_0001_u64, 0x8000_u16),
            (0xffff_ffff_ffff_fffe_u64, 0x0001_u16),
        ];

        let mut rng = 0x1234_5678_9abc_def1_u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for _ in 0..80 {
            let s = next() | 0x8000_0000_0000_0000;
            let sign = ((next() & 1) as u16) << 15;
            let exp = (0x3fc0 + (next() % 0x80)) as u16;
            vals.push((s, sign | exp));
        }

        let is_unsupported = |sig: u64, se: u16| (se & 0x7fff) != 0 && (sig >> 63) == 0;
        let norm_pseudo = |sig: u64, se: u16| {
            if (se & 0x7fff) == 0 && (sig >> 63) != 0 {
                (sig, se | 1)
            } else {
                (sig, se)
            }
        };

        let check_all = |a_sig: u64, a_se: u16, b_sig: u64, b_se: u16| {
            let unnorm = is_unsupported(a_sig, a_se) || is_unsupported(b_sig, b_se);
            let (na_sig, na_se) = norm_pseudo(a_sig, a_se);
            let (nb_sig, nb_se) = norm_pseudo(b_sig, b_se);
            let mut st = SoftFloatState {
                tininess: 1,
                rm: 0,
                flags: 0,
                prec: 80,
            };
            let ops: [(u32, Ext80Pair); 4] = if unnorm {
                let indef = Ext80Pair {
                    signif: 0xc000_0000_0000_0000,
                    signexp: 0xffff,
                };
                [(0, indef), (1, indef), (2, indef), (3, indef)]
            } else {
                [
                    (0, unsafe { cross86_extF80_add(&mut st, na_sig, u32::from(na_se), nb_sig, u32::from(nb_se)) }),
                    (1, unsafe { cross86_extF80_sub(&mut st, na_sig, u32::from(na_se), nb_sig, u32::from(nb_se)) }),
                    (2, unsafe { cross86_extF80_mul(&mut st, na_sig, u32::from(na_se), nb_sig, u32::from(nb_se)) }),
                    (3, unsafe { cross86_extF80_div(&mut st, na_sig, u32::from(na_se), nb_sig, u32::from(nb_se)) }),
                ]
            };
            for (op, expected) in ops {
                let got = unsafe {
                    cross86_x87_ext80_reg_op_c(
                        a_sig,
                        (op << 16) | u32::from(a_se),
                        b_sig,
                        u32::from(b_se),
                    )
                };
                assert_eq!(
                    (got.signif, got.signexp as u16),
                    (expected.signif, expected.signexp as u16),
                    "op={op} a=({a_sig:#x},{a_se:#x}) b=({b_sig:#x},{b_se:#x})"
                );
                let bin = binary_ext80(op as u8, a_sig, a_se, b_sig, b_se, 0x037f);
                assert_eq!(bin.reserved, [0; 4]);
                assert_eq!(
                    (bin.precise_signif, bin.precise_signexp),
                    (expected.signif, expected.signexp as u16),
                    "binary_ext80 op={op} a=({a_sig:#x},{a_se:#x}) b=({b_sig:#x},{b_se:#x})"
                );
            }
        };

        for &(a_sig, a_se) in &vals {
            let expected = if is_unsupported(a_sig, a_se) {
                Ext80Pair {
                    signif: 0xc000_0000_0000_0000,
                    signexp: 0xffff,
                }
            } else {
                let (na_sig, na_se) = norm_pseudo(a_sig, a_se);
                let mut st = SoftFloatState {
                    tininess: 1,
                    rm: 0,
                    flags: 0,
                    prec: 80,
                };
                unsafe { cross86_extF80_sqrt(&mut st, na_sig, u32::from(na_se)) }
            };
            let got = unsafe {
                cross86_x87_ext80_reg_op_c(a_sig, (4 << 16) | u32::from(a_se), 0, 0)
            };
            assert_eq!(
                (got.signif, got.signexp as u16),
                (expected.signif, expected.signexp as u16),
                "sqrt a=({a_sig:#x},{a_se:#x})"
            );
            for &(b_sig, b_se) in &vals {
                check_all(a_sig, a_se, b_sig, b_se);
            }
        }

        let orig_fpcr: u64;
        unsafe { core::arch::asm!("mrs {}, fpcr", out(reg) orig_fpcr, options(nomem, nostack)) };
        for fpcr_bits in [0_u64, 1 << 22, 2 << 22, 3 << 22, (1 << 24) | (3 << 22)] {
            unsafe {
                core::arch::asm!(
                    "msr fpcr, {}",
                    in(reg) (orig_fpcr & !((3_u64 << 22) | (1_u64 << 24))) | fpcr_bits,
                    options(nomem, nostack)
                );
            }
            for _ in 0..4_000 {
                let a_sig = next() | 0x8000_0000_0000_0000;
                let b_sig = next() | 0x8000_0000_0000_0000;
                let a_exp = 1 + (next() % 0x7ffe) as u16;
                let b_exp = 1 + (next() % 0x7ffe) as u16;
                let a_se = (((next() & 1) as u16) << 15) | a_exp;
                let b_se = (((next() & 1) as u16) << 15) | b_exp;
                check_all(a_sig, a_se, b_sig, b_se);

                let mut st = SoftFloatState {
                    tininess: 1,
                    rm: 0,
                    flags: 0,
                    prec: 80,
                };
                let sq_exp = unsafe { cross86_extF80_sqrt(&mut st, a_sig, u32::from(a_exp)) };
                let sq_got = unsafe {
                    cross86_x87_ext80_reg_op_c(a_sig, (4 << 16) | u32::from(a_exp), 0, 0)
                };
                assert_eq!(
                    (sq_got.signif, sq_got.signexp as u16),
                    (sq_exp.signif, sq_exp.signexp as u16),
                    "fpcr={fpcr_bits:#x} sqrt ({a_sig:#x},{a_exp:#x})"
                );
            }
        }
        unsafe { core::arch::asm!("msr fpcr, {}", in(reg) orig_fpcr, options(nomem, nostack)) };
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    #[test]
    fn ext80_audit_fpsr_c1_denorm_tininess_snan() {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Ext80Pair {
            signif: u64,
            signexp: u64,
        }
        unsafe extern "C" {
            fn cross86_x87_ext80_reg_op_c(
                a_sig: u64,
                a_se_op: u32,
                b_sig: u64,
                b_se: u32,
            ) -> Ext80Pair;
        }

        let orig_fpsr: u64;
        unsafe { core::arch::asm!("mrs {}, fpsr", out(reg) orig_fpsr, options(nomem, nostack)) };
        for init_fpsr in [0_u64, 0x0800_0002_u64] {
            for (op, a_sig, a_se, b_sig, b_se) in [
                (3_u32, 0x8000_0000_0000_0000_u64, 0x3fff_u32, 0xc000_0000_0000_0000_u64, 0x4000_u32),
                (4_u32, 0x8000_0000_0000_0000_u64, 0x4000_u32, 0_u64, 0_u32),
            ] {
                unsafe {
                    core::arch::asm!("msr fpsr, {}", in(reg) init_fpsr, options(nomem, nostack));
                }
                let _ = unsafe {
                    cross86_x87_ext80_reg_op_c(a_sig, (op << 16) | a_se, b_sig, b_se)
                };
                let after_fpsr: u64;
                unsafe { core::arch::asm!("mrs {}, fpsr", out(reg) after_fpsr, options(nomem, nostack)) };
                assert_eq!(after_fpsr, init_fpsr, "FPSR leaked on op={op}");
            }
        }
        unsafe { core::arch::asm!("msr fpsr, {}", in(reg) orig_fpsr, options(nomem, nostack)) };

        let one = (0x8000_0000_0000_0000_u64, 0x3fff_u16);
        let three = (0xc000_0000_0000_0000_u64, 0x4000_u16);
        let seven = (0xe000_0000_0000_0000_u64, 0x4001_u16);

        let r_down = binary_ext80(3, one.0, one.1, seven.0, seven.1, 0x037f);
        assert_eq!(r_down.exception_flags & 1, 1);
        assert_eq!(r_down.c1, 0);
        assert_eq!(r_down.reserved, [0; 4]);

        let r_up = binary_ext80(3, one.0, one.1, three.0, three.1, 0x037f);
        assert_eq!(r_up.exception_flags & 1, 1);
        assert_eq!(r_up.c1, 1);

        let r_neg_up = binary_ext80(3, one.0, one.1 | 0x8000, three.0, three.1, 0x037f);
        assert_eq!(r_neg_up.exception_flags & 1, 1);
        assert_eq!(r_neg_up.c1, 1);

        let r_rtz = binary_ext80(3, one.0, one.1, three.0, three.1, 0x0f7f);
        assert_eq!(r_rtz.exception_flags & 1, 1);
        assert_eq!(r_rtz.c1, 0);

        let r_rup = binary_ext80(3, one.0, one.1, seven.0, seven.1, 0x0b7f);
        assert_eq!(r_rup.exception_flags & 1, 1);
        assert_eq!(r_rup.c1, 1);

        let r_rdn_neg = binary_ext80(3, one.0, one.1 | 0x8000, seven.0, seven.1, 0x077f);
        assert_eq!(r_rdn_neg.exception_flags & 1, 1);
        assert_eq!(r_rdn_neg.c1, 1);

        let r_exact = binary_ext80(0, one.0, one.1, one.0, one.1, 0x037f);
        assert_eq!(r_exact.exception_flags, 0);
        assert_eq!(r_exact.c1, 0);

        let r_tiny = binary_ext80(
            2,
            0xffff_ffff_ffff_fffe_u64,
            0x0001_u16,
            0x8000_0000_0000_0001_u64,
            0x3ffe_u16,
            0x037f,
        );
        assert_eq!((r_tiny.precise_signif, r_tiny.precise_signexp), (0x8000_0000_0000_0000, 0x0001));
        assert_eq!(r_tiny.exception_flags & 2, 0);
        assert_eq!(r_tiny.exception_flags & 1, 1);
        assert_eq!(r_tiny.c1, 1);

        let r_den = binary_ext80(0, 1, 0, one.0, one.1, 0x037f);
        assert_eq!(r_den.denormal_input, 1);
        assert_eq!(r_den.exception_flags & 16, 0);

        let r_pden = binary_ext80(0, 0x8000_0000_0000_0000, 0x0000, 0, 0, 0x037f);
        assert_eq!(r_pden.denormal_input, 1);
        assert_eq!((r_pden.precise_signif, r_pden.precise_signexp), (0x8000_0000_0000_0000, 0x0001));

        let r_unnorm = binary_ext80(0, 1, 0x3fff, 1, 0, 0x037f);
        assert_eq!((r_unnorm.precise_signif, r_unnorm.precise_signexp), (0xc000_0000_0000_0000, 0xffff));
        assert_eq!(r_unnorm.exception_flags, 16);
        assert_eq!(r_unnorm.denormal_input, 0);

        let r_snan_den = binary_ext80(0, 0x8000_0000_0000_0001, 0x7fff, 1, 0, 0x037f);
        assert_eq!(r_snan_den.exception_flags, 16);
        assert_eq!(r_snan_den.denormal_input, 0);

        let (snan64_sig, snan64_se) = f64_to_ext80_parts(0x7ff0_0000_0000_0001);
        assert_eq!(snan64_se, 0x7fff);
        assert_eq!(snan64_sig & (1 << 62), 0);
        assert_ne!(snan64_sig & 0x7fff_ffff_ffff_ffff, 0);

        let (snan32_sig, snan32_se) = f32_to_ext80_parts(0x7f80_0001);
        assert_eq!(snan32_se, 0x7fff);
        assert_eq!(snan32_sig & (1 << 62), 0);
        assert_ne!(snan32_sig & 0x7fff_ffff_ffff_ffff, 0);

        let (cmp_code, cmp_exc, cmp_den) = compare_ext80(
            0x8000_0000_0000_0001,
            0x7fff,
            1,
            0,
            false,
        );
        assert_eq!(cmp_code, 0x45);
        assert_eq!(cmp_exc, 16);
        assert!(!cmp_den);
    }
}
