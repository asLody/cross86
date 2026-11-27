use core::mem::{MaybeUninit, offset_of, size_of};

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
}
