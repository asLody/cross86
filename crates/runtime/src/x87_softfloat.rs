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
    unsafe { cross86_sf_fsqrt_f64(bits, fcw) }
}

#[inline]
pub fn fsqrt_ext80(signif: u64, signexp: u16, fcw: u16) -> X87SoftFloatResult {
    unsafe { cross86_sf_fsqrt_ext80(signif, signexp, fcw) }
}

#[inline]
pub fn frndint_f64(bits: u64, fcw: u16) -> X87SoftFloatResult {
    unsafe { cross86_sf_frndint_f64(bits, fcw) }
}

#[inline]
pub fn frndint_ext80(signif: u64, signexp: u16, fcw: u16) -> X87SoftFloatResult {
    unsafe { cross86_sf_frndint_ext80(signif, signexp, fcw) }
}

#[inline]
pub fn fist_f64(bits: u64, fcw: u16, width: u8, truncate: bool) -> X87SoftFloatResult {
    unsafe { cross86_sf_fist_f64(bits, fcw, width, u8::from(truncate)) }
}

#[inline]
pub fn fist_ext80(
    signif: u64,
    signexp: u16,
    fcw: u16,
    width: u8,
    truncate: bool,
) -> X87SoftFloatResult {
    unsafe { cross86_sf_fist_ext80(signif, signexp, fcw, width, u8::from(truncate)) }
}

#[inline]
pub fn store_f64_from_ext80(signif: u64, signexp: u16, fcw: u16) -> X87SoftFloatResult {
    unsafe { cross86_sf_store_f64_from_ext80(signif, signexp, fcw) }
}

#[inline]
pub fn store_f32_from_f64(bits: u64, fcw: u16) -> X87SoftFloatResult {
    unsafe { cross86_sf_store_f32_from_f64(bits, fcw) }
}

#[inline]
pub fn store_f32_from_ext80(signif: u64, signexp: u16, fcw: u16) -> X87SoftFloatResult {
    unsafe { cross86_sf_store_f32_from_ext80(signif, signexp, fcw) }
}

#[cfg(test)]
mod tests {
    use super::{store_f32_from_ext80, store_f32_from_f64};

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
}

#[inline]
pub fn load_i64_to_f64(bits: u64, fcw: u16) -> X87SoftFloatResult {
    unsafe { cross86_sf_load_i64_to_f64(bits, fcw) }
}
