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

#[inline]
pub fn load_i64_to_f64(bits: u64, fcw: u16) -> X87SoftFloatResult {
    unsafe { cross86_sf_load_i64_to_f64(bits, fcw) }
}
