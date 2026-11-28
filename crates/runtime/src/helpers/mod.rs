use crate::context::GuestContext;
#[cfg(test)]
use crate::x87_softfloat;
#[cfg(test)]
use crate::{block::IntegerDivide, context::Gpr, fault::TrapVector};
#[cfg(test)]
use core::mem::offset_of;

mod sse_estimate_tables;

use self::sse_estimate_tables::{RCP_TABLE, RSQRT_TABLE0, RSQRT_TABLE1};

mod abi;
mod atomic;
mod bytes;
mod defaults;
mod divide;
mod ext80;
mod random;
mod x87;
mod xstate;

pub use abi::{CpuidResult, HelperPair128, HelperTable, HelperTableLayout};
pub use atomic::cross86_atomic_op;
pub use defaults::{cross86_cpuid_noop, cross86_environment_call_noop};
pub use divide::{cross86_idiv128, cross86_udiv128, integer_divide};
pub use random::cross86_rdrand_fallback;
pub use x87::*;
pub use xstate::*;

#[cfg(test)]
use self::ext80::{
    CANONICAL_CONTROL_WORD as X87_CANONICAL_FCW, F64_INDEFINITE_BITS as X87_F64_INDEFINITE_BITS,
};
#[cfg(test)]
use self::x87::{
    X87_SW_C2, X87_SW_PE, canonical_x87_control_word, x87_invalid_fld_sti_empty_result_st0,
    x87_pop, x87_synthesized_status_word,
};
#[cfg(test)]
use self::xstate::{
    FXSAVE_FCW_OFFSET, FXSAVE_FSW_OFFSET, FXSAVE_MXCSR_OFFSET_USIZE, FXSAVE_XMM_OFFSET,
    XCOMP_BV_COMPACTION, XSTATE_AVX, XSTATE_SSE, XSTATE_SUPPORTED, XSTATE_X87,
};

const MXCSR_DE: u32 = 0x0000_0002;
const MXCSR_DAZ: u32 = 0x0000_0040;
const F32_SIGN_MASK: u32 = 0x8000_0000;
const F32_EXP_MASK: u32 = 0x7f80_0000;
const F32_FRAC_MASK: u32 = 0x007f_ffff;
const F32_QUIET_BIT: u32 = 0x0040_0000;
const F32_INF: u32 = 0x7f80_0000;
const F32_DEFAULT_NAN: u32 = 0xffc0_0000;

const SSE_ESTIMATE_RCP_PS: u64 = 0;
const SSE_ESTIMATE_RSQRT_PS: u64 = 1;
const SSE_ESTIMATE_RCP_SS: u64 = 2;
const SSE_ESTIMATE_RSQRT_SS: u64 = 3;
const SSE_CMP_INVALID_PS128: u64 = 0;
const SSE_CMP_INVALID_PD128: u64 = 1;
const SSE_CMP_INVALID_SS: u64 = 2;
const SSE_CMP_INVALID_SD: u64 = 3;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum F32Class {
    Zero,
    Denormal,
    PositiveInf,
    NegativeInf,
    SignalingNaN,
    QuietNaN,
    Normalized,
}

#[inline]
fn classify_f32(bits: u32) -> F32Class {
    let sign = bits & F32_SIGN_MASK;
    let exp = bits & F32_EXP_MASK;
    let frac = bits & F32_FRAC_MASK;
    match (exp, frac) {
        (0, 0) => F32Class::Zero,
        (0, _) => F32Class::Denormal,
        (F32_EXP_MASK, 0) if sign == 0 => F32Class::PositiveInf,
        (F32_EXP_MASK, 0) => F32Class::NegativeInf,
        (F32_EXP_MASK, _) if frac & F32_QUIET_BIT == 0 => F32Class::SignalingNaN,
        (F32_EXP_MASK, _) => F32Class::QuietNaN,
        _ => F32Class::Normalized,
    }
}

#[inline]
fn quiet_nan(bits: u32) -> u32 {
    bits | 0x7fc0_0000
}

#[inline]
fn approximate_rcp(bits: u32, mxcsr: &mut u32) -> u32 {
    let sign = bits & F32_SIGN_MASK;
    if matches!(classify_f32(bits), F32Class::Denormal) && (*mxcsr & MXCSR_DAZ) == 0 {
        *mxcsr |= MXCSR_DE;
    }

    match classify_f32(bits) {
        F32Class::Zero | F32Class::Denormal => sign | F32_INF,
        F32Class::PositiveInf | F32Class::NegativeInf => sign,
        F32Class::SignalingNaN | F32Class::QuietNaN => quiet_nan(bits),
        F32Class::Normalized => {
            let fraction = bits & F32_FRAC_MASK;
            let exp = ((bits >> 23) & 0xff) as i32;
            if exp >= 253 {
                return sign;
            }
            let out_exp = (2 * 127) - 1 - exp;
            let approx_frac = (RCP_TABLE[(fraction >> 12) as usize] as u32) << 8;
            if out_exp <= 0 {
                let shift = (1 - out_exp) as u32;
                if shift >= 24 {
                    sign
                } else {
                    sign | (((1_u32 << 23) | approx_frac) >> shift)
                }
            } else {
                sign | ((out_exp as u32) << 23) | approx_frac
            }
        }
    }
}

#[inline]
fn approximate_rsqrt(bits: u32, mxcsr: &mut u32) -> u32 {
    let sign = bits & F32_SIGN_MASK;
    if matches!(classify_f32(bits), F32Class::Denormal) && (*mxcsr & MXCSR_DAZ) == 0 {
        *mxcsr |= MXCSR_DE;
    }

    match classify_f32(bits) {
        F32Class::Zero | F32Class::Denormal => sign | F32_INF,
        F32Class::PositiveInf => 0,
        F32Class::NegativeInf => F32_DEFAULT_NAN,
        F32Class::SignalingNaN | F32Class::QuietNaN => quiet_nan(bits),
        F32Class::Normalized => {
            if sign != 0 {
                return F32_DEFAULT_NAN;
            }
            let fraction = bits & F32_FRAC_MASK;
            let exp = ((bits >> 23) & 0xff) as i32;
            let table = if (exp & 1) != 0 {
                &RSQRT_TABLE1
            } else {
                &RSQRT_TABLE0
            };
            let out_exp = 0x7e - ((exp - 0x7f) >> 1);
            ((out_exp as u32) << 23) | ((table[(fraction >> 13) as usize] as u32) << 8)
        }
    }
}

#[inline]
fn pack_u32_pair(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

#[inline]
fn unpack_u32_pair(bits: u64) -> (u32, u32) {
    (bits as u32, (bits >> 32) as u32)
}

const SSE42_AGGREGATION_EQUAL_ANY: u16 = 0b00;
const SSE42_AGGREGATION_RANGES: u16 = 0b01;
const SSE42_AGGREGATION_EQUAL_EACH: u16 = 0b10;

const SSE42_SOURCE_U8: u16 = 0;
const SSE42_SOURCE_U16: u16 = 1;
const SSE42_SOURCE_S8: u16 = 2;

const SSE42_POLARITY_NEGATIVE: u16 = 1;
const SSE42_POLARITY_NEGATIVE_MASKED: u16 = 3;

#[inline]
fn sse42_bytes(lo: u64, hi: u64) -> [u8; 16] {
    let mut bytes = [0_u8; 16];
    bytes[..8].copy_from_slice(&lo.to_le_bytes());
    bytes[8..].copy_from_slice(&hi.to_le_bytes());
    bytes
}

#[inline]
fn sse42_get_explicit_length(reg: u64, control: u16) -> i32 {
    let value = if ((control >> 8) & 1) != 0 {
        reg as i64
    } else {
        reg as i32 as i64
    };
    let limit = if (control & 1) != 0 { 8_i64 } else { 16_i64 };
    if value < -limit || value > limit {
        return limit as i32;
    }
    value.unsigned_abs() as i32
}

#[inline]
fn sse42_get_implicit_length(bytes: &[u8; 16], control: u16) -> i32 {
    if (control & 1) != 0 {
        let mut length = 0_i32;
        while length < 8 {
            let offset = (length as usize) * 2;
            let value = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
            if value == 0 {
                break;
            }
            length += 1;
        }
        length
    } else {
        let mut length = 0_i32;
        while length < 16 && bytes[length as usize] != 0 {
            length += 1;
        }
        length
    }
}

#[inline]
fn sse42_get_element(bytes: &[u8; 16], index: i32, control: u16) -> i32 {
    match control & 0b11 {
        SSE42_SOURCE_U8 => bytes[index as usize] as i32,
        SSE42_SOURCE_U16 => {
            let offset = (index as usize) * 2;
            u16::from_le_bytes([bytes[offset], bytes[offset + 1]]) as i32
        }
        SSE42_SOURCE_S8 => (bytes[index as usize] as i8) as i32,
        _ => {
            let offset = (index as usize) * 2;
            i16::from_le_bytes([bytes[offset], bytes[offset + 1]]) as i32
        }
    }
}

#[inline]
fn sse42_handle_equal_any(
    lhs: &[u8; 16],
    valid_lhs: i32,
    rhs: &[u8; 16],
    valid_rhs: i32,
    control: u16,
) -> u32 {
    let mut result = 0_u32;
    let mut j = valid_rhs;
    while j >= 0 {
        result <<= 1;
        let rhs_value = sse42_get_element(rhs, j, control);
        let mut i = valid_lhs;
        while i >= 0 {
            let lhs_value = sse42_get_element(lhs, i, control);
            result |= u32::from(rhs_value == lhs_value);
            i -= 1;
        }
        j -= 1;
    }
    result
}

#[inline]
fn sse42_handle_ranges(
    lhs: &[u8; 16],
    valid_lhs: i32,
    rhs: &[u8; 16],
    valid_rhs: i32,
    control: u16,
) -> u32 {
    let mut result = 0_u32;
    let mut j = valid_rhs;
    while j >= 0 {
        result <<= 1;
        let element = sse42_get_element(rhs, j, control);
        let mut i = (valid_lhs - 1) | 1;
        while i >= 0 {
            let upper_bound = sse42_get_element(lhs, i, control);
            let lower_bound = sse42_get_element(lhs, i - 1, control);
            result |= u32::from(upper_bound >= element && lower_bound <= element);
            i -= 2;
        }
        j -= 1;
    }
    result
}

#[inline]
fn sse42_handle_equal_each(
    lhs: &[u8; 16],
    valid_lhs: i32,
    rhs: &[u8; 16],
    valid_rhs: i32,
    control: u16,
) -> u32 {
    let upper_limit = (16 >> (control & 1)) - 1;
    let max_valid = valid_lhs.max(valid_rhs);
    let min_valid = valid_lhs.min(valid_rhs);

    let leading_true_count = (upper_limit - max_valid) as u32;
    let mut result = (1_u32 << leading_true_count) - 1;
    result <<= (max_valid - min_valid) as u32;

    let mut i = min_valid;
    while i >= 0 {
        let lhs_element = sse42_get_element(lhs, i, control);
        let rhs_element = sse42_get_element(rhs, i, control);
        result <<= 1;
        result |= u32::from(lhs_element == rhs_element);
        i -= 1;
    }

    result
}

#[inline]
fn sse42_handle_equal_ordered(
    lhs: &[u8; 16],
    valid_lhs: i32,
    rhs: &[u8; 16],
    valid_rhs: i32,
    control: u16,
) -> u32 {
    let upper_limit = (16 >> (control & 1)) - 1;
    if valid_lhs == -1 {
        return (2_u32 << upper_limit) - 1;
    }

    let initial = if valid_rhs == upper_limit {
        valid_rhs
    } else {
        valid_rhs - valid_lhs
    };

    let mut result = 0_u32;
    let mut j = initial;
    while j >= 0 {
        result <<= 1;
        let mut value = 1_u32;
        let start = (valid_rhs - j).min(valid_lhs);
        let mut i = start;
        while i >= 0 {
            let lhs_value = sse42_get_element(lhs, i, control);
            let rhs_value = sse42_get_element(rhs, i + j, control);
            value &= u32::from(lhs_value == rhs_value);
            i -= 1;
        }
        result |= value;
        j -= 1;
    }

    result
}

#[inline]
fn sse42_perform_aggregation(
    lhs: &[u8; 16],
    valid_lhs: i32,
    rhs: &[u8; 16],
    valid_rhs: i32,
    control: u16,
) -> u32 {
    match (control >> 2) & 0b11 {
        SSE42_AGGREGATION_EQUAL_ANY => {
            sse42_handle_equal_any(lhs, valid_lhs, rhs, valid_rhs, control)
        }
        SSE42_AGGREGATION_RANGES => sse42_handle_ranges(lhs, valid_lhs, rhs, valid_rhs, control),
        SSE42_AGGREGATION_EQUAL_EACH => {
            sse42_handle_equal_each(lhs, valid_lhs, rhs, valid_rhs, control)
        }
        _ => sse42_handle_equal_ordered(lhs, valid_lhs, rhs, valid_rhs, control),
    }
}

#[inline]
fn sse42_handle_polarity(value: u32, control: u16, upper_limit: i32, valid_rhs: i32) -> u32 {
    match (control >> 4) & 0b11 {
        SSE42_POLARITY_NEGATIVE => value ^ ((2_u32 << upper_limit) - 1),
        SSE42_POLARITY_NEGATIVE_MASKED => value ^ ((1_u32 << (valid_rhs + 1) as u32) - 1),
        _ => value,
    }
}

#[inline]
fn sse42_main_body(
    lhs: &[u8; 16],
    valid_lhs: i32,
    rhs: &[u8; 16],
    valid_rhs: i32,
    control: u16,
) -> u32 {
    let aggregation = sse42_perform_aggregation(lhs, valid_lhs, rhs, valid_rhs, control);
    let upper_limit = (16 >> (control & 1)) - 1;

    let mut flags = 0_u32;
    if valid_rhs < upper_limit {
        flags |= 0b0100;
    }
    if valid_lhs < upper_limit {
        flags |= 0b1000;
    }

    let result = sse42_handle_polarity(aggregation, control, upper_limit, valid_rhs);
    if result != 0 {
        flags |= 0b0010;
    }
    if (result & 1) != 0 {
        flags |= 0b0001;
    }

    result | (flags << 28)
}

/// SSE reciprocal / reciprocal-square-root estimate helper.
///
/// `arg1` and `arg2` carry the packed source bits, `arg3` selects the
/// instruction kind, and the 128-bit result is returned in the pair.
///
/// # Safety
///
/// `ctx` must point to a valid, aligned `GuestContext`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_sse_estimate(
    ctx: *mut GuestContext,
    arg1: u64,
    arg2: u64,
    arg3: u64,
) -> HelperPair128 {
    let ctx = unsafe { &mut *ctx };
    let mut mxcsr = ctx.mxcsr;

    let lane_fn: fn(u32, &mut u32) -> u32 = match arg3 {
        SSE_ESTIMATE_RCP_PS | SSE_ESTIMATE_RCP_SS => approximate_rcp,
        SSE_ESTIMATE_RSQRT_PS | SSE_ESTIMATE_RSQRT_SS => approximate_rsqrt,
        _ => return HelperPair128::default(),
    };

    let result = match arg3 {
        SSE_ESTIMATE_RCP_PS | SSE_ESTIMATE_RSQRT_PS => {
            let (lane0, lane1) = unpack_u32_pair(arg1);
            let (lane2, lane3) = unpack_u32_pair(arg2);
            HelperPair128 {
                lo: pack_u32_pair(lane_fn(lane0, &mut mxcsr), lane_fn(lane1, &mut mxcsr)),
                hi: pack_u32_pair(lane_fn(lane2, &mut mxcsr), lane_fn(lane3, &mut mxcsr)),
            }
        }
        SSE_ESTIMATE_RCP_SS | SSE_ESTIMATE_RSQRT_SS => HelperPair128 {
            lo: u64::from(lane_fn(arg1 as u32, &mut mxcsr)),
            hi: 0,
        },
        _ => unreachable!(),
    };

    ctx.mxcsr = mxcsr;
    result
}

#[inline]
fn f32_is_nan(bits: u32) -> bool {
    let exp = bits & 0x7F80_0000;
    let frac = bits & 0x007F_FFFF;
    exp == 0x7F80_0000 && frac != 0
}

#[inline]
fn f32_is_snan(bits: u32) -> bool {
    f32_is_nan(bits) && (bits & 0x0040_0000) == 0
}

#[inline]
fn f32_is_denormal(bits: u32) -> bool {
    let exp = bits & 0x7F80_0000;
    let frac = bits & 0x007F_FFFF;
    exp == 0 && frac != 0
}

#[inline]
fn f64_is_nan(bits: u64) -> bool {
    let exp = bits & 0x7FF0_0000_0000_0000;
    let frac = bits & 0x000F_FFFF_FFFF_FFFF;
    exp == 0x7FF0_0000_0000_0000 && frac != 0
}

#[inline]
fn f64_is_snan(bits: u64) -> bool {
    f64_is_nan(bits) && (bits & 0x0008_0000_0000_0000) == 0
}

#[inline]
fn f64_is_denormal(bits: u64) -> bool {
    let exp = bits & 0x7FF0_0000_0000_0000;
    let frac = bits & 0x000F_FFFF_FFFF_FFFF;
    exp == 0 && frac != 0
}

#[inline]
fn fp_cmp_is_signaling(imm: u8) -> bool {
    matches!(
        imm & 0x1f,
        0x01 | 0x02
            | 0x05
            | 0x06
            | 0x09
            | 0x0A
            | 0x0D
            | 0x0E
            | 0x10
            | 0x13
            | 0x14
            | 0x17
            | 0x18
            | 0x1B
            | 0x1C
            | 0x1F
    )
}

#[inline]
fn pack_u32_pair_from_u64(value: u64) -> (u32, u32) {
    (value as u32, (value >> 32) as u32)
}

/// SSE/AVX floating-point compare invalid-exception helper.
///
/// The JIT computes compare result masks with host SIMD compares but restores
/// host FPSR afterward because Arm sets IOC on any NaN while x86 only does so
/// for signaling predicates or sNaNs. This helper applies the x86 MXCSR.IE
/// rule precisely and the caller resynchronizes guest MXCSR back to host FPSR.
///
/// # Safety
///
/// `ctx` must point to a valid, aligned `GuestContext`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_sse_cmp_invalid(
    ctx: *mut GuestContext,
    lhs_lo: u64,
    lhs_hi: u64,
    rhs_lo: u64,
    rhs_hi: u64,
    imm: u64,
    kind: u64,
) -> u64 {
    let ctx = unsafe { &mut *ctx };
    let signaling = fp_cmp_is_signaling(imm as u8);

    let (unordered_mask, any_nan, any_snan, any_denormal) = match kind {
        SSE_CMP_INVALID_PS128 => {
            let (lhs0, lhs1) = pack_u32_pair_from_u64(lhs_lo);
            let (lhs2, lhs3) = pack_u32_pair_from_u64(lhs_hi);
            let (rhs0, rhs1) = pack_u32_pair_from_u64(rhs_lo);
            let (rhs2, rhs3) = pack_u32_pair_from_u64(rhs_hi);
            let lanes = [(lhs0, rhs0), (lhs1, rhs1), (lhs2, rhs2), (lhs3, rhs3)];
            let mut unordered_mask = 0_u64;
            let mut any_nan = false;
            let mut any_snan = false;
            let mut any_denormal = false;
            for (lane, (lhs, rhs)) in lanes.into_iter().enumerate() {
                let unordered = f32_is_nan(lhs) || f32_is_nan(rhs);
                any_nan |= unordered;
                any_snan |= f32_is_snan(lhs) || f32_is_snan(rhs);
                any_denormal |= f32_is_denormal(lhs) || f32_is_denormal(rhs);
                unordered_mask |= u64::from(unordered) << lane;
            }
            (unordered_mask, any_nan, any_snan, any_denormal)
        }
        SSE_CMP_INVALID_PD128 => {
            let lanes = [(lhs_lo, rhs_lo), (lhs_hi, rhs_hi)];
            let mut unordered_mask = 0_u64;
            let mut any_nan = false;
            let mut any_snan = false;
            let mut any_denormal = false;
            for (lane, (lhs, rhs)) in lanes.into_iter().enumerate() {
                let unordered = f64_is_nan(lhs) || f64_is_nan(rhs);
                any_nan |= unordered;
                any_snan |= f64_is_snan(lhs) || f64_is_snan(rhs);
                any_denormal |= f64_is_denormal(lhs) || f64_is_denormal(rhs);
                unordered_mask |= u64::from(unordered) << lane;
            }
            (unordered_mask, any_nan, any_snan, any_denormal)
        }
        SSE_CMP_INVALID_SS => {
            let lhs = lhs_lo as u32;
            let rhs = rhs_lo as u32;
            let unordered = f32_is_nan(lhs) || f32_is_nan(rhs);
            (
                u64::from(unordered),
                unordered,
                f32_is_snan(lhs) || f32_is_snan(rhs),
                f32_is_denormal(lhs) || f32_is_denormal(rhs),
            )
        }
        SSE_CMP_INVALID_SD => {
            let unordered = f64_is_nan(lhs_lo) || f64_is_nan(rhs_lo);
            (
                u64::from(unordered),
                unordered,
                f64_is_snan(lhs_lo) || f64_is_snan(rhs_lo),
                f64_is_denormal(lhs_lo) || f64_is_denormal(rhs_lo),
            )
        }
        _ => return 0,
    };

    let mut raised_status = 0_u32;
    if any_snan || (signaling && any_nan) {
        raised_status |= 1;
        ctx.mxcsr |= 1;
    }
    if any_denormal && (ctx.mxcsr & MXCSR_DAZ) == 0 {
        raised_status |= MXCSR_DE;
        ctx.mxcsr |= MXCSR_DE;
    }
    unordered_mask | ((raised_status as u64) << 32)
}

/// SSE4.2 implicit-length string compare helper used by PCMPISTRI/PCMPISTRM.
///
/// Returns the intermediate comparison mask in bits 0..15 and the x86 flags
/// in ARM64 NZCV positions in bits 28..31.
///
/// # Safety
///
/// `ctx` must point to a valid, aligned `GuestContext`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_sse_pcmpistrx(
    _ctx: *mut GuestContext,
    lhs_lo: u64,
    lhs_hi: u64,
    rhs_lo: u64,
    rhs_hi: u64,
    control: u64,
) -> u64 {
    let control = control as u16;
    let lhs = sse42_bytes(lhs_lo, lhs_hi);
    let rhs = sse42_bytes(rhs_lo, rhs_hi);
    let valid_lhs = sse42_get_implicit_length(&lhs, control) - 1;
    let valid_rhs = sse42_get_implicit_length(&rhs, control) - 1;
    u64::from(sse42_main_body(&lhs, valid_lhs, &rhs, valid_rhs, control))
}

/// SSE4.2 explicit-length string compare helper used by PCMPESTRI/PCMPESTRM.
///
/// Returns the intermediate comparison mask in bits 0..15 and the x86 flags
/// in ARM64 NZCV positions in bits 28..31.
///
/// # Safety
///
/// `ctx` must point to a valid, aligned `GuestContext`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_sse_pcmpestrx(
    _ctx: *mut GuestContext,
    lhs_lo: u64,
    lhs_hi: u64,
    rhs_lo: u64,
    rhs_hi: u64,
    rax: u64,
    rdx: u64,
    control: u64,
) -> u64 {
    let control = control as u16;
    let lhs = sse42_bytes(lhs_lo, lhs_hi);
    let rhs = sse42_bytes(rhs_lo, rhs_hi);
    let valid_lhs = sse42_get_explicit_length(rax, control) - 1;
    let valid_rhs = sse42_get_explicit_length(rdx, control) - 1;
    u64::from(sse42_main_body(&lhs, valid_lhs, &rhs, valid_rhs, control))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_ctx() -> GuestContext {
        let mut ctx = GuestContext::default();
        ctx.backend.xcr0 = XSTATE_SUPPORTED;
        ctx
    }

    #[test]
    fn helper_table_layout_matches_jit_offsets() {
        assert_eq!(HelperTableLayout::UDIV128, offset_of!(HelperTable, udiv128));
        assert_eq!(HelperTableLayout::IDIV128, offset_of!(HelperTable, idiv128));
        assert_eq!(HelperTableLayout::CPUID, offset_of!(HelperTable, cpuid));
        assert_eq!(HelperTableLayout::RDRAND, offset_of!(HelperTable, rdrand));
        assert_eq!(
            HelperTableLayout::ENVIRONMENT_CALL,
            offset_of!(HelperTable, environment_call)
        );
        assert_eq!(
            HelperTableLayout::RUNTIME_CALL,
            offset_of!(HelperTable, runtime_call)
        );
        assert_eq!(
            HelperTableLayout::SSE_ESTIMATE,
            offset_of!(HelperTable, sse_estimate)
        );
        assert_eq!(
            HelperTableLayout::ATOMIC_OP,
            offset_of!(HelperTable, atomic_op)
        );
        assert_eq!(HelperTableLayout::X87_OP, offset_of!(HelperTable, x87_op));
        assert_eq!(
            HelperTableLayout::X87_FXSAVE_LEGACY,
            offset_of!(HelperTable, x87_fxsave_legacy)
        );
        assert_eq!(
            HelperTableLayout::X87_FXRSTOR_LEGACY,
            offset_of!(HelperTable, x87_fxrstor_legacy)
        );
        assert_eq!(HelperTableLayout::XSAVE, offset_of!(HelperTable, xsave));
        assert_eq!(HelperTableLayout::XRSTOR, offset_of!(HelperTable, xrstor));
        assert_eq!(
            HelperTableLayout::X87_FAST_OP,
            offset_of!(HelperTable, x87_fast_op)
        );
        assert_eq!(
            core::mem::size_of::<HelperTable>(),
            14 * core::mem::size_of::<usize>()
        );
        assert_eq!(
            core::mem::align_of::<HelperTable>(),
            core::mem::align_of::<usize>()
        );
    }

    #[repr(C, align(64))]
    struct TestXSaveArea {
        legacy: [u8; 512],
        xstate_bv: u64,
        xcomp_bv: u64,
        header_reserved: [u8; 48],
        ymm_hi: [[u8; 16]; 16],
    }

    impl Default for TestXSaveArea {
        fn default() -> Self {
            Self {
                legacy: [0; 512],
                xstate_bv: 0,
                xcomp_bv: 0,
                header_reserved: [0; 48],
                ymm_hi: [[0; 16]; 16],
            }
        }
    }

    #[test]
    fn x87_protocol_ext80_nan_keeps_sign() {
        assert_eq!(
            x87_protocol_f64_from_ext80(0xC000_0000_0000_0000, 0x7FFF),
            0x7FF8_0000_0000_0000
        );
        assert_eq!(
            x87_protocol_f64_from_ext80(0xC000_0000_0000_0000, 0xFFFF),
            X87_F64_INDEFINITE_BITS
        );
    }

    #[test]
    fn x87_protocol_ext80_infinity_keeps_sign() {
        assert_eq!(
            x87_protocol_f64_from_ext80(0x8000_0000_0000_0000, 0x7FFF),
            0x7FF0_0000_0000_0000
        );
        assert_eq!(
            x87_protocol_f64_from_ext80(0x8000_0000_0000_0000, 0xFFFF),
            0xFFF0_0000_0000_0000
        );
    }

    #[test]
    fn xsave_helper_writes_standard_xstate_layout() {
        let mut ctx = make_ctx();
        ctx.gpr[Gpr::Rax.index()] = XSTATE_SUPPORTED;
        ctx.set_mxcsr(0x0000_9fc0);
        ctx.xmm[4] = [0x44; 16];
        ctx.ymm_hi[4] = [0x84; 16];

        let mut area = TestXSaveArea {
            xstate_bv: 0xffff,
            xcomp_bv: 0xffff,
            header_reserved: [0xa5; 48],
            ..TestXSaveArea::default()
        };

        unsafe { cross86_xsave(&mut ctx, (&mut area as *mut TestXSaveArea) as u64) };

        assert_eq!(area.xstate_bv, 0xfffe);
        assert_eq!(area.xcomp_bv, 0xffff);
        assert_eq!(area.header_reserved, [0xa5; 48]);
        assert_eq!(
            area.legacy[FXSAVE_MXCSR_OFFSET_USIZE..][..4],
            0x0000_9fc0_u32.to_le_bytes()
        );
        assert_eq!(area.legacy[FXSAVE_XMM_OFFSET + 4 * 16..][..16], [0x44; 16]);
        assert_eq!(area.ymm_hi[4], [0x84; 16]);
        assert!(!ctx.runtime.fault.is_generated());
    }

    #[test]
    fn xsavec_helper_sets_compact_xcomp_bv() {
        let mut ctx = make_ctx();
        ctx.gpr[Gpr::Rax.index()] = XSTATE_SUPPORTED;

        let mut area = TestXSaveArea {
            xstate_bv: 0xffff,
            xcomp_bv: 0,
            header_reserved: [0xa5; 48],
            ..TestXSaveArea::default()
        };

        unsafe { cross86_xsavec(&mut ctx, (&mut area as *mut TestXSaveArea) as u64) };

        assert_eq!(area.xstate_bv, 0);
        assert_eq!(area.xcomp_bv, XCOMP_BV_COMPACTION | XSTATE_SUPPORTED);
        assert_eq!(area.header_reserved, [0; 48]);
        assert!(!ctx.runtime.fault.is_generated());
    }

    #[test]
    fn xsavec_header_tracks_non_init_components() {
        let mut ctx = make_ctx();
        ctx.gpr[Gpr::Rax.index()] = XSTATE_SUPPORTED;

        let mut area = TestXSaveArea::default();
        unsafe { cross86_xsavec(&mut ctx, (&mut area as *mut TestXSaveArea) as u64) };
        assert_eq!(area.xstate_bv, 0);
        assert_eq!(area.xcomp_bv, XCOMP_BV_COMPACTION | XSTATE_SUPPORTED);

        ctx.xmm[3][5] = 1;
        unsafe { cross86_xsavec(&mut ctx, (&mut area as *mut TestXSaveArea) as u64) };
        assert_eq!(area.xstate_bv, XSTATE_SSE);

        ctx.ymm_hi[7][11] = 1;
        unsafe { cross86_xsavec(&mut ctx, (&mut area as *mut TestXSaveArea) as u64) };
        assert_eq!(area.xstate_bv, XSTATE_SSE | XSTATE_AVX);

        ctx.fp_control = 0x027f;
        unsafe { cross86_xsavec(&mut ctx, (&mut area as *mut TestXSaveArea) as u64) };
        assert_eq!(area.xstate_bv, XSTATE_SUPPORTED);
        assert_eq!(area.xcomp_bv, XCOMP_BV_COMPACTION | XSTATE_SUPPORTED);
    }

    #[test]
    fn xsavec_avx_only_does_not_overwrite_xmm_component() {
        let mut ctx = make_ctx();
        ctx.gpr[Gpr::Rax.index()] = XSTATE_AVX;
        ctx.set_mxcsr(0x9fc0);
        ctx.xmm[5] = [0x55; 16];
        ctx.ymm_hi[5] = [0x85; 16];

        let mut area = TestXSaveArea {
            legacy: [0xa5; 512],
            ..TestXSaveArea::default()
        };
        unsafe { cross86_xsavec(&mut ctx, (&mut area as *mut TestXSaveArea) as u64) };

        assert_eq!(area.xstate_bv, XSTATE_AVX);
        assert_eq!(area.xcomp_bv, XCOMP_BV_COMPACTION | XSTATE_AVX);
        assert_eq!(
            area.legacy[FXSAVE_MXCSR_OFFSET_USIZE..][..4],
            0x0000_9fc0_u32.to_le_bytes()
        );
        assert_eq!(area.legacy[FXSAVE_XMM_OFFSET + 5 * 16..][..16], [0xa5; 16]);
        assert_eq!(area.ymm_hi[5], [0x85; 16]);
    }

    #[test]
    fn xrstor_helper_restores_present_components_and_defaults_absent() {
        let mut area = TestXSaveArea {
            xstate_bv: XSTATE_X87 | XSTATE_AVX,
            ..TestXSaveArea::default()
        };
        area.legacy[FXSAVE_FCW_OFFSET..][..2].copy_from_slice(&0x1a5c_u16.to_le_bytes());
        area.legacy[FXSAVE_FSW_OFFSET..][..2].copy_from_slice(&(3_u16 << 11).to_le_bytes());
        area.legacy[FXSAVE_MXCSR_OFFSET_USIZE..][..4]
            .copy_from_slice(&0x0000_3f80_u32.to_le_bytes());
        area.legacy[FXSAVE_XMM_OFFSET + 2 * 16..][..16].copy_from_slice(&[0x72; 16]);
        area.ymm_hi[2] = [0x82; 16];

        let mut ctx = make_ctx();
        ctx.gpr[Gpr::Rax.index()] = XSTATE_SUPPORTED;
        ctx.fp_status = 0xffff;
        ctx.x87_top = 7;
        ctx.set_mxcsr(0x0000_1f80);
        ctx.xmm[2] = [0x11; 16];
        ctx.ymm_hi[2] = [0x22; 16];

        unsafe { cross86_xrstor(&mut ctx, (&area as *const TestXSaveArea) as u64) };

        assert_eq!(ctx.fp_control, 0x1a5c);
        assert_eq!(ctx.fp_status & 0x3800, 3 << 11);
        assert_eq!(ctx.x87_top, 3);
        assert_eq!(ctx.mxcsr, 0x0000_3f80);
        assert_eq!(ctx.xmm[2], [0; 16]);
        assert_eq!(ctx.ymm_hi[2], [0x82; 16]);
        assert!(!ctx.runtime.fault.is_generated());
    }

    #[test]
    fn xrstor_helper_standard_loads_mxcsr_even_when_sse_init_and_compacted_defaults() {
        let mut area = TestXSaveArea::default();
        area.legacy[FXSAVE_MXCSR_OFFSET_USIZE..][..4]
            .copy_from_slice(&0x0000_5f80_u32.to_le_bytes());

        let mut ctx = make_ctx();
        ctx.gpr[Gpr::Rax.index()] = XSTATE_SSE;
        ctx.set_mxcsr(0x0000_3f80);
        ctx.xmm[2] = [0x22; 16];

        unsafe { cross86_xrstor(&mut ctx, (&area as *const TestXSaveArea) as u64) };

        assert_eq!(ctx.mxcsr, 0x0000_5f80);
        assert_eq!(ctx.xmm[2], [0; 16]);
        assert!(!ctx.runtime.fault.is_generated());

        area.xcomp_bv = XCOMP_BV_COMPACTION | XSTATE_SSE;
        ctx.set_mxcsr(0x0000_3f80);
        unsafe { cross86_xrstor(&mut ctx, (&area as *const TestXSaveArea) as u64) };

        assert_eq!(ctx.mxcsr, 0x0000_1f80);
        assert_eq!(ctx.xmm[2], [0; 16]);
        assert!(!ctx.runtime.fault.is_generated());
    }

    #[test]
    fn xsave_and_xrstor_mask_request_by_xcr0_and_validate_header() {
        let mut ctx = make_ctx();
        ctx.backend.xcr0 = XSTATE_X87 | XSTATE_SSE;
        ctx.gpr[Gpr::Rax.index()] = 0xffff_ffff_0000_00ee;
        ctx.ymm_hi[3] = [0x99; 16];
        ctx.xmm[3] = [0x33; 16];

        assert_eq!(xsave_area_size(&ctx), 0x240);

        let mut area = TestXSaveArea {
            ymm_hi: [[0xaa; 16]; 16],
            ..TestXSaveArea::default()
        };
        unsafe { cross86_xsave(&mut ctx, (&mut area as *mut TestXSaveArea) as u64) };
        assert_eq!(area.ymm_hi[3], [0xaa; 16]);
        assert_eq!(area.xstate_bv & XSTATE_AVX, 0);

        let mut invalid_bv = TestXSaveArea {
            xstate_bv: XSTATE_AVX,
            ..TestXSaveArea::default()
        };
        unsafe { cross86_xrstor(&mut ctx, (&invalid_bv as *const TestXSaveArea) as u64) };
        assert!(ctx.runtime.fault.is_generated());
        assert_eq!(ctx.runtime.fault.trap_number, TrapVector::Gp as u8);

        ctx.runtime.fault = Default::default();
        invalid_bv.xstate_bv = XSTATE_SSE;
        invalid_bv.header_reserved[0] = 1;
        unsafe { cross86_xrstor(&mut ctx, (&invalid_bv as *const TestXSaveArea) as u64) };
        assert!(ctx.runtime.fault.is_generated());
        assert_eq!(ctx.runtime.fault.trap_number, TrapVector::Gp as u8);
    }

    #[test]
    fn xrstor_helper_accepts_compacted_header() {
        let mut area = TestXSaveArea {
            xstate_bv: XSTATE_X87 | XSTATE_AVX,
            xcomp_bv: XCOMP_BV_COMPACTION | XSTATE_X87 | XSTATE_AVX,
            ..TestXSaveArea::default()
        };
        area.legacy[FXSAVE_FCW_OFFSET..][..2].copy_from_slice(&0x037f_u16.to_le_bytes());
        area.ymm_hi[1] = [0x91; 16];

        let mut ctx = make_ctx();
        ctx.gpr[Gpr::Rax.index()] = XSTATE_SUPPORTED;
        ctx.ymm_hi[1] = [0x11; 16];

        unsafe { cross86_xrstor(&mut ctx, (&area as *const TestXSaveArea) as u64) };

        assert_eq!(ctx.ymm_hi[1], [0x91; 16]);
        assert!(!ctx.runtime.fault.is_generated());
    }

    #[test]
    fn udiv128_basic() {
        let mut ctx = make_ctx();
        ctx.gpr[Gpr::Rdx.index()] = 1;
        ctx.gpr[Gpr::Rax.index()] = 0;
        // 0x1_0000_0000_0000_0000 / 3 = 0x5555555555555555 rem 1
        unsafe { cross86_udiv128(&mut ctx, 3) };
        assert_eq!(ctx.gpr[Gpr::Rax.index()], 0x5555_5555_5555_5555);
        assert_eq!(ctx.gpr[Gpr::Rdx.index()], 1);
        assert!(!ctx.runtime.fault.is_generated());
    }

    #[test]
    fn udiv128_div_by_zero() {
        let mut ctx = make_ctx();
        ctx.gpr[Gpr::Rax.index()] = 42;
        unsafe { cross86_udiv128(&mut ctx, 0) };
        assert!(ctx.runtime.fault.is_generated());
        assert_eq!(ctx.runtime.fault.trap_number, TrapVector::De as u8);
    }

    #[test]
    fn udiv128_overflow() {
        let mut ctx = make_ctx();
        // 0x2_0000_0000_0000_0000 / 1 overflows u64
        ctx.gpr[Gpr::Rdx.index()] = 2;
        ctx.gpr[Gpr::Rax.index()] = 0;
        unsafe { cross86_udiv128(&mut ctx, 1) };
        assert!(ctx.runtime.fault.is_generated());
        assert_eq!(ctx.runtime.fault.trap_number, TrapVector::De as u8);
    }

    #[test]
    fn idiv128_basic() {
        let mut ctx = make_ctx();
        // -0x1_0000_0000_0000_0000 / 0x10 = -0x1000_0000_0000_0000 rem 0
        ctx.gpr[Gpr::Rdx.index()] = 0xFFFF_FFFF_FFFF_FFFF; // -1
        ctx.gpr[Gpr::Rax.index()] = 0;
        // dividend = -0x1_0000_0000_0000_0000
        unsafe { cross86_idiv128(&mut ctx, 0x10) };
        assert_eq!(ctx.gpr[Gpr::Rax.index()] as i64, -0x1000_0000_0000_0000_i64);
        assert_eq!(ctx.gpr[Gpr::Rdx.index()], 0);
        assert!(!ctx.runtime.fault.is_generated());
    }

    #[test]
    fn idiv128_div_by_zero() {
        let mut ctx = make_ctx();
        ctx.gpr[Gpr::Rax.index()] = 42;
        unsafe { cross86_idiv128(&mut ctx, 0) };
        assert!(ctx.runtime.fault.is_generated());
        assert_eq!(ctx.runtime.fault.trap_number, TrapVector::De as u8);
    }

    #[test]
    fn signed_division_obeys_every_scalar_width() {
        let signed = |bytes| {
            IntegerDivide::new(bytes, true)
                .unwrap_or_else(|| panic!("{bytes}-byte division must encode"))
        };

        let mut byte = make_ctx();
        byte.gpr[Gpr::Rax.index()] = 0x1122_3344_5566_ff9c; // AX = -100
        byte.gpr[Gpr::Rdx.index()] = 0x8877_6655_4433_2211;
        unsafe { integer_divide(&mut byte, 7, signed(1)) };
        assert_eq!(byte.gpr[Gpr::Rax.index()], 0x1122_3344_5566_fef2);
        assert_eq!(byte.gpr[Gpr::Rdx.index()], 0x8877_6655_4433_2211);

        let mut word = make_ctx();
        word.gpr[Gpr::Rax.index()] = 0xaaaa_bbbb_cccc_fc18;
        word.gpr[Gpr::Rdx.index()] = 0x1111_2222_3333_ffff; // DX:AX = -1000
        unsafe { integer_divide(&mut word, 7, signed(2)) };
        assert_eq!(word.gpr[Gpr::Rax.index()], 0xaaaa_bbbb_cccc_ff72);
        assert_eq!(word.gpr[Gpr::Rdx.index()], 0x1111_2222_3333_fffa);

        let mut dword = make_ctx();
        dword.gpr[Gpr::Rax.index()] = 0xffff_ffff_ffff_ff9c;
        dword.gpr[Gpr::Rdx.index()] = 0xaaaa_bbbb_ffff_ffff; // EDX:EAX = -100
        unsafe { integer_divide(&mut dword, 7, signed(4)) };
        assert_eq!(dword.gpr[Gpr::Rax.index()], 0x0000_0000_ffff_fff2);
        assert_eq!(dword.gpr[Gpr::Rdx.index()], 0x0000_0000_ffff_fffe);
    }

    #[test]
    fn signed_division_overflow_preserves_inputs() {
        let operation =
            IntegerDivide::new(1, true).unwrap_or_else(|| unreachable!("byte width is valid"));
        let mut ctx = make_ctx();
        ctx.gpr[Gpr::Rax.index()] = 0x1234_5678_9abc_8000;
        ctx.gpr[Gpr::Rdx.index()] = 0xfedc_ba98_7654_3210;
        let before = [ctx.gpr[Gpr::Rax.index()], ctx.gpr[Gpr::Rdx.index()]];

        unsafe { integer_divide(&mut ctx, 0xff, operation) };

        assert_eq!(
            [ctx.gpr[Gpr::Rax.index()], ctx.gpr[Gpr::Rdx.index()],],
            before
        );
        assert_eq!(ctx.runtime.fault.trap_number, TrapVector::De as u8);
    }

    #[test]
    fn idiv128_min_by_minus_one_reports_de_without_panicking() {
        let mut ctx = make_ctx();
        ctx.gpr[Gpr::Rdx.index()] = 0x8000_0000_0000_0000;
        ctx.gpr[Gpr::Rax.index()] = 0;
        unsafe { cross86_idiv128(&mut ctx, u64::MAX) };
        assert_eq!(ctx.runtime.fault.trap_number, TrapVector::De as u8);
        assert_eq!(ctx.gpr[Gpr::Rdx.index()], 0x8000_0000_0000_0000);
        assert_eq!(ctx.gpr[Gpr::Rax.index()], 0);
    }

    #[test]
    fn rdrand_fallback_advances_private_state_without_touching_guest_rax() {
        let mut ctx = make_ctx();
        ctx.gpr[Gpr::Rax.index()] = 0x1234_5678_9ABC_DEF0;

        unsafe { cross86_rdrand_fallback(&mut ctx, 0) };
        let first = ctx.runtime.rng_state;

        unsafe { cross86_rdrand_fallback(&mut ctx, 0) };
        let second = ctx.runtime.rng_state;

        assert_ne!(first, second);
        assert_eq!(ctx.gpr[Gpr::Rax.index()], 0x1234_5678_9ABC_DEF0);
    }

    #[test]
    fn x87_invalid_fld_sti_empty_result_clears_c1() {
        let mut ctx = make_ctx();
        ctx.fp_control = X87_CANONICAL_FCW;

        ctx.x87_top = 5;
        ctx.fp_status = x87_synthesized_status_word(0x0020, ctx.fp_control, ctx.x87_top);
        unsafe { x87_invalid_fld_sti_empty_result_st0(&mut ctx) };
        assert_eq!(ctx.fp_status, 0x2861);

        ctx.x87_top = 7;
        ctx.fp_status = x87_synthesized_status_word(0x0000, ctx.fp_control, ctx.x87_top);
        unsafe { x87_invalid_fld_sti_empty_result_st0(&mut ctx) };
        assert_eq!(ctx.fp_status, 0x3841);
    }

    #[test]
    fn x87_fsincos_clears_stale_c2_after_successful_reduction() {
        let mut ctx = make_ctx();
        ctx.fp_control = X87_CANONICAL_FCW;
        ctx.x87_top = 1;
        ctx.x87_tag_abridged = 1 << 1;
        ctx.x87_stack[1] = 0.5f64.to_bits();
        ctx.fp_status = x87_synthesized_status_word(X87_SW_C2, ctx.fp_control, ctx.x87_top);

        unsafe { cross86_x87_op(&mut ctx, x87_sub::FSINCOS) };

        assert_eq!(ctx.fp_status & X87_SW_C2, 0);
        assert_eq!(ctx.x87_top, 0);
    }

    #[test]
    fn x87_fprem1_clears_stale_c2_after_complete_reduction() {
        let mut ctx = make_ctx();
        ctx.fp_control = X87_CANONICAL_FCW;
        ctx.x87_top = 0;
        ctx.x87_tag_abridged = 0b11;
        ctx.x87_stack[0] = 13.0f64.to_bits();
        ctx.x87_stack[1] = 5.0f64.to_bits();
        ctx.fp_status = x87_synthesized_status_word(X87_SW_C2, ctx.fp_control, ctx.x87_top);

        unsafe { cross86_x87_op(&mut ctx, x87_sub::FPREM1) };

        assert_eq!(ctx.fp_status & X87_SW_C2, 0);
        assert_eq!(f64::from_bits(ctx.x87_stack[0]), -2.0);
    }

    #[test]
    fn x87_frstor_helper_recomputes_summary_from_loaded_status_and_control() {
        let mut ctx = make_ctx();
        let mut image = [0u8; 108];
        image[0..2].copy_from_slice(&0x037Fu16.to_le_bytes());
        image[4..6].copy_from_slice(&0xA081u16.to_le_bytes());
        image[8..10].copy_from_slice(&0xFFFFu16.to_le_bytes());

        ctx.runtime.exit.arg0 = image.as_ptr() as u64;
        unsafe { cross86_x87_op(&mut ctx, x87_sub::FRSTOR) };

        assert_eq!(ctx.fp_control, 0x037F);
        assert_eq!(ctx.x87_top, 4);
        assert_eq!(ctx.fp_status, 0x2001);
    }

    #[test]
    fn x87_precise_result_survives_top_rotation_and_empty_faults() {
        let mut ctx = make_ctx();
        let mut out = 0u64;

        ctx.fp_control = canonical_x87_control_word(0x1f7f);
        ctx.x87_top = 0;
        ctx.x87_tag_abridged = 0x07;
        ctx.fp_status = x87_synthesized_status_word(0, ctx.fp_control, ctx.x87_top);
        ctx.x87_stack[0] = 178.25f64.to_bits();
        ctx.x87_stack[1] = 593.0f64.to_bits();
        ctx.x87_stack[2] = (-13.75f64).to_bits();

        unsafe { cross86_x87_op(&mut ctx, x87_sub::FSQRT_SOFT) };
        assert_eq!(ctx.x87_precise_valid & 0x01, 0x01);

        ctx.x87_top = 7;
        ctx.fp_status = x87_synthesized_status_word(ctx.fp_status, ctx.fp_control, ctx.x87_top);
        ctx.fp_control = canonical_x87_control_word(0x107f);

        unsafe { cross86_x87_op(&mut ctx, x87_sub::FRNDINT_SOFT) };
        unsafe { cross86_x87_op(&mut ctx, x87_sub::FRNDINT_SOFT) };
        assert_eq!(ctx.x87_precise_valid & 0x01, 0x01);

        unsafe { x87_pop(&mut ctx) };
        assert_eq!(ctx.x87_top, 0);
        assert_eq!(ctx.x87_precise_valid & 0x01, 0x01);

        ctx.runtime.exit.arg0 = (&mut out as *mut u64) as u64;
        unsafe { cross86_x87_op(&mut ctx, x87_sub::FSTP_STORE_M64_SOFT) };
        assert_eq!(out, 0x402a_b3ba_31ac_d8ec);
    }

    #[test]
    fn x87_fsqrt_soft_prefers_precise_st0_input() {
        let mut ctx = make_ctx();
        ctx.fp_control = canonical_x87_control_word(0x117f);
        ctx.x87_top = 0;
        ctx.x87_tag_abridged = 0x01;

        let first = x87_softfloat::fsqrt_f64(259.0f64.to_bits(), ctx.fp_control);
        let expected =
            x87_softfloat::fsqrt_ext80(first.precise_signif, first.precise_signexp, ctx.fp_control);

        ctx.x87_stack[0] = first.value;
        ctx.x87_precise_valid = 1 << 0;
        ctx.x87_precise_signif[0] = first.precise_signif;
        ctx.x87_precise_signexp[0] = first.precise_signexp;

        unsafe { cross86_x87_op(&mut ctx, x87_sub::FSQRT_SOFT) };

        assert_eq!(ctx.x87_stack[0], expected.value);
        assert_eq!(ctx.x87_precise_signif[0], expected.precise_signif);
        assert_eq!(ctx.x87_precise_signexp[0], expected.precise_signexp);
    }

    #[test]
    fn x87_fbstp_applies_rounding_status_and_pops() {
        let mut ctx = make_ctx();
        let mut image = [0u8; 10];
        ctx.fp_control = canonical_x87_control_word(0x0e7f);
        ctx.x87_top = 0;
        ctx.x87_tag_abridged = 1;
        ctx.x87_stack[0] = (-25.5f64).to_bits();
        ctx.runtime.exit.arg0 = image.as_mut_ptr() as u64;

        unsafe { cross86_x87_op(&mut ctx, x87_sub::FBSTP) };

        assert_eq!(image, [0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0x80]);
        assert_ne!(ctx.fp_status & X87_SW_PE, 0);
        assert_eq!(ctx.x87_top, 1);
        assert_eq!(ctx.x87_tag_abridged, 0);
    }

    #[test]
    fn x87_store_f64_from_negative_precise_sets_c1_when_rounded_away() {
        let fcw = canonical_x87_control_word(0x117f);
        let value = x87_softfloat::fsqrt_f64(0x4085_0e00_0000_0000, fcw);
        let result = x87_softfloat::store_f64_from_ext80(
            value.precise_signif,
            value.precise_signexp ^ 0x8000,
            fcw,
        );

        assert_eq!(result.c1, 1);
    }

    #[test]
    fn x87_invalid_fxch_preserves_precise_source() {
        let mut ctx = make_ctx();
        ctx.fp_control = canonical_x87_control_word(0x057f);
        ctx.x87_top = 4;
        ctx.x87_tag_abridged = 1 << 4;
        ctx.x87_stack[4] = 0x4070_f400_0000_0000;

        unsafe { cross86_x87_op(&mut ctx, x87_sub::FSQRT_SOFT) };
        let expected =
            x87_protocol_f64_from_ext80(ctx.x87_precise_signif[4], ctx.x87_precise_signexp[4]);

        ctx.x87_top = 3;
        ctx.fp_status = x87_synthesized_status_word(ctx.fp_status, ctx.fp_control, ctx.x87_top);
        ctx.runtime.exit.arg1 = 1;

        unsafe { cross86_x87_op(&mut ctx, x87_sub::FXCH_INVALID) };

        assert_eq!(ctx.x87_tag_abridged & (1 << 3), 1 << 3);
        assert_eq!(ctx.x87_precise_valid & (1 << 3), 1 << 3);
        assert_eq!(
            x87_protocol_f64_from_ext80(ctx.x87_precise_signif[3], ctx.x87_precise_signexp[3]),
            expected
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn x87_jit_fast_op_matches_slow_reference_across_new_fast_paths() {
        unsafe fn call_jit_fast_op(ctx: *mut GuestContext, sub: u64) {
            let entry = cross86_x87_jit_fast_op as *const () as usize as u64;
            unsafe {
                core::arch::asm!(
                    "mov x28, {ctx}",
                    "mov w16, {sub:w}",
                    "blr {entry}",
                    ctx = in(reg) ctx,
                    sub = in(reg) sub,
                    entry = in(reg) entry,
                    out("x16") _,
                    out("x28") _,
                    out("x30") _,
                );
            }
        }

        let f64_vals: [u64; 27] = [
            0x0000_0000_0000_0000,
            0x8000_0000_0000_0000,
            0x0000_0000_0000_0001,
            0x8000_0000_0000_0001,
            0x000f_ffff_ffff_ffff,
            0x3810_0000_0000_0000,
            0x3fc0_0000_0000_0000,
            0xbfc0_0000_0000_0000,
            0x3fe0_0000_0000_0000,
            0xbfe0_0000_0000_0000,
            0x3fe0_0000_0000_0001,
            0xbfe0_0000_0000_0001,
            0x3ff0_0000_0000_0000,
            0xbff0_0000_0000_0000,
            0x3ff8_0000_0000_0000,
            0xbff8_0000_0000_0000,
            0x4004_0000_0000_0000,
            0xc004_0000_0000_0000,
            0x4009_21fb_5444_2d18,
            0x40df_fffc_0000_0000,
            0xc0e0_0000_0000_0000,
            0x41df_ffff_ffe0_0000,
            0x47df_ffff_e000_0000,
            0x47ef_ffff_ffff_ffff,
            0x7ff0_0000_0000_0000,
            0xfff0_0000_0000_0000,
            0x7ff8_0000_0000_0001,
        ];
        let fcws: [u16; 4] = [0x037f, 0x077f, 0x0b7f, 0x0f7f];

        for &fcw in &[0x0000u16, 0x037f, 0x073e, 0x0f7f, 0xffff] {
            let mut a = make_ctx();
            let mut b = make_ctx();
            a.x87_top = 3;
            b.x87_top = 3;
            a.fp_status = 0x1205;
            b.fp_status = 0x1205;
            a.runtime.exit.arg0 = u64::from(fcw);
            b.runtime.exit.arg0 = u64::from(fcw);
            unsafe {
                call_jit_fast_op(&mut a, x87_sub::FLDCW);
                cross86_x87_op_slow(&mut b, x87_sub::FLDCW);
            }
            assert_eq!(a.fp_control, b.fp_control);
            assert_eq!(a.fp_status, b.fp_status);
        }

        for &(sub, stride) in &[(x87_sub::FLDENV, 4usize), (x87_sub::FLDENV16, 2usize)] {
            for &tw16 in &[0x0000u16, 0xffff, 0xfffc, 0x3fff, 0xa55a, 0xfffe, 0xfffd] {
                for &sw in &[0x0000u16, 0x2001, 0x387f, 0xa081, 0x4500] {
                    let mut img = [0u8; 28];
                    img[0..2].copy_from_slice(&0x037eu16.to_le_bytes());
                    img[stride..stride + 2].copy_from_slice(&sw.to_le_bytes());
                    img[stride * 2..stride * 2 + 2].copy_from_slice(&tw16.to_le_bytes());
                    let mut a = make_ctx();
                    let mut b = make_ctx();
                    a.x87_precise_valid = 0xff;
                    b.x87_precise_valid = 0xff;
                    a.runtime.exit.arg0 = img.as_ptr() as u64;
                    b.runtime.exit.arg0 = img.as_ptr() as u64;
                    unsafe {
                        call_jit_fast_op(&mut a, sub);
                        cross86_x87_op_slow(&mut b, sub);
                    }
                    assert_eq!(a.fp_control, b.fp_control);
                    assert_eq!(a.fp_status, b.fp_status);
                    assert_eq!(a.x87_top, b.x87_top);
                    assert_eq!(a.x87_tag_abridged, b.x87_tag_abridged);
                    assert_eq!(a.x87_precise_valid, 0xff);
                    assert_eq!(b.x87_precise_valid, 0xff);
                }
            }
        }

        for &bits in &f64_vals {
            for &fcw in &fcws {
                for &sub in &[x87_sub::FST_STORE_M32_SOFT, x87_sub::FSTP_STORE_M32_SOFT] {
                    let mut a = make_ctx();
                    let mut b = make_ctx();
                    let mut out_a = 0u32;
                    let mut out_b = 0u32;
                    a.fp_control = fcw;
                    b.fp_control = fcw;
                    a.x87_top = 2;
                    b.x87_top = 2;
                    a.x87_tag_abridged = 1 << 2;
                    b.x87_tag_abridged = 1 << 2;
                    a.x87_stack[2] = bits;
                    b.x87_stack[2] = bits;
                    a.runtime.exit.arg0 = (&mut out_a as *mut u32) as u64;
                    b.runtime.exit.arg0 = (&mut out_b as *mut u32) as u64;
                    unsafe {
                        call_jit_fast_op(&mut a, sub);
                        cross86_x87_op_slow(&mut b, sub);
                    }
                    assert_eq!(out_a, out_b, "fst_m32 bits={bits:#x} fcw={fcw:#x} sub={sub}");
                    assert_eq!(a.fp_status, b.fp_status, "fst_m32 sw bits={bits:#x} fcw={fcw:#x}");
                    assert_eq!(a.x87_top, b.x87_top);
                    assert_eq!(a.x87_tag_abridged, b.x87_tag_abridged);
                }

                for &width in &[x87_store_arg::WIDTH_16, x87_store_arg::WIDTH_32, x87_store_arg::WIDTH_64] {
                    for &pop in &[0u64, x87_store_arg::POP] {
                        for &trunc in &[0u64, x87_store_arg::TRUNCATE] {
                            let mut a = make_ctx();
                            let mut b = make_ctx();
                            let mut out_a = 0u64;
                            let mut out_b = 0u64;
                            a.fp_control = fcw;
                            b.fp_control = fcw;
                            a.x87_top = 5;
                            b.x87_top = 5;
                            a.x87_tag_abridged = 1 << 5;
                            b.x87_tag_abridged = 1 << 5;
                            a.x87_stack[5] = bits;
                            b.x87_stack[5] = bits;
                            a.runtime.exit.arg0 = (&mut out_a as *mut u64) as u64;
                            b.runtime.exit.arg0 = (&mut out_b as *mut u64) as u64;
                            a.runtime.exit.arg1 = width | pop | trunc;
                            b.runtime.exit.arg1 = width | pop | trunc;
                            unsafe {
                                call_jit_fast_op(&mut a, x87_sub::FIST_STORE_SOFT);
                                cross86_x87_op_slow(&mut b, x87_sub::FIST_STORE_SOFT);
                            }
                            assert_eq!(
                                out_a, out_b,
                                "fist bits={bits:#x} fcw={fcw:#x} w={width} p={pop} t={trunc}"
                            );
                            assert_eq!(
                                a.fp_status, b.fp_status,
                                "fist sw bits={bits:#x} fcw={fcw:#x} w={width} p={pop} t={trunc}"
                            );
                            assert_eq!(a.x87_top, b.x87_top);
                            assert_eq!(a.x87_tag_abridged, b.x87_tag_abridged);
                        }
                    }
                }
            }

            let mut a = make_ctx();
            let mut b = make_ctx();
            a.x87_top = 0;
            b.x87_top = 0;
            a.x87_tag_abridged = 1;
            b.x87_tag_abridged = 1;
            a.x87_stack[0] = bits;
            b.x87_stack[0] = bits;
            unsafe {
                call_jit_fast_op(&mut a, x87_sub::FXTRACT);
                cross86_x87_op_slow(&mut b, x87_sub::FXTRACT);
            }
            assert_eq!(a.x87_top, b.x87_top, "fxtract top bits={bits:#x}");
            assert_eq!(a.x87_tag_abridged, b.x87_tag_abridged);
            assert_eq!(a.x87_stack[0], b.x87_stack[0], "fxtract exp bits={bits:#x}");
            assert_eq!(a.x87_stack[7], b.x87_stack[7], "fxtract sig bits={bits:#x}");
            assert_eq!(a.fp_status, b.fp_status);
        }

        let scales: [u64; 14] = [
            0x0000_0000_0000_0000,
            0x8000_0000_0000_0000,
            0x3fe0_0000_0000_0000,
            0xbfe0_0000_0000_0000,
            0x3ff0_0000_0000_0000,
            0xbff0_0000_0000_0000,
            0x4024_0000_0000_0000,
            0xc024_0000_0000_0000,
            0xc090_0000_0000_0000,
            0x4090_0000_0000_0000,
            0xc1e0_0000_0000_0000,
            0x41e0_0000_0000_0000,
            0x7ff0_0000_0000_0000,
            0x7ff8_0000_0000_0001,
        ];
        for &st0 in &f64_vals {
            for &st1 in &scales {
                let mut a = make_ctx();
                let mut b = make_ctx();
                a.x87_top = 7;
                b.x87_top = 7;
                a.x87_tag_abridged = 0x81;
                b.x87_tag_abridged = 0x81;
                a.x87_stack[7] = st0;
                b.x87_stack[7] = st0;
                a.x87_stack[0] = st1;
                b.x87_stack[0] = st1;
                unsafe {
                    call_jit_fast_op(&mut a, x87_sub::FSCALE);
                    cross86_x87_op_slow(&mut b, x87_sub::FSCALE);
                }
                assert_eq!(a.x87_stack[7], b.x87_stack[7], "fscale st0={st0:#x} st1={st1:#x}");
                assert_eq!(a.fp_status, b.fp_status);
            }
        }
    }

    #[test]
    fn x87_audit_regressions_f04_to_f11() {
        let mut ctx = GuestContext::default();
        let precise_one_plus = [
            0x01u8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xff, 0x3f,
        ];
        ctx.runtime.exit.arg0 = precise_one_plus.as_ptr() as u64;
        unsafe { cross86_x87_op(&mut ctx, x87_sub::FLD_M80) };
        let mut env = [0u8; 28];
        env[0..2].copy_from_slice(&0x037fu16.to_le_bytes());
        env[4..6].copy_from_slice(&((7u16 << 11)).to_le_bytes());
        env[8..10].copy_from_slice(&0x3fffu16.to_le_bytes());
        ctx.runtime.exit.arg0 = env.as_ptr() as u64;
        unsafe { cross86_x87_op(&mut ctx, x87_sub::FLDENV) };
        let mut stored = [0u8; 10];
        ctx.runtime.exit.arg0 = stored.as_mut_ptr() as u64;
        unsafe { cross86_x87_op(&mut ctx, x87_sub::FSTP_M80) };
        assert_eq!(stored, precise_one_plus);

        let mut fxam_ctx = GuestContext::default();
        let two_pow_1024 = [0x00u8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xff, 0x43];
        fxam_ctx.runtime.exit.arg0 = two_pow_1024.as_ptr() as u64;
        unsafe { cross86_x87_op(&mut fxam_ctx, x87_sub::FLD_M80) };
        unsafe { cross86_x87_op(&mut fxam_ctx, x87_sub::FXAM) };
        assert_eq!(fxam_ctx.fp_status & 0x4700, 0x0400);

        let pos_inf_80 = [0x00u8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xff, 0x7f];
        fxam_ctx.runtime.exit.arg0 = pos_inf_80.as_ptr() as u64;
        unsafe { cross86_x87_op(&mut fxam_ctx, x87_sub::FLD_M80) };
        unsafe { cross86_x87_op(&mut fxam_ctx, x87_sub::FXAM) };
        assert_eq!(fxam_ctx.fp_status & 0x4700, 0x0500);

        for zero_bits in [0x0000_0000_0000_0000u64, 0x8000_0000_0000_0000u64] {
            let mut fx = GuestContext::default();
            fx.fp_control = 0x037f;
            fx.x87_top = 0;
            fx.x87_tag_abridged = 1;
            fx.x87_stack[0] = zero_bits;
            unsafe { cross86_x87_op(&mut fx, x87_sub::FXTRACT) };
            assert_eq!(fx.x87_top, 7);
            assert_eq!(fx.x87_stack[7], zero_bits);
            assert_eq!(fx.x87_stack[0], f64::NEG_INFINITY.to_bits());
            assert_ne!(fx.fp_status & 0x0004, 0);
        }

        for &(sub, st0, st1, expected_rem, expected_cc) in &[
            (x87_sub::FPREM, 10.0_f64, 3.0_f64, 1.0_f64, 0x4200u16),
            (x87_sub::FPREM1, 10.0_f64, 3.0_f64, 1.0_f64, 0x4200u16),
            (x87_sub::FPREM, 7.0_f64, 2.0_f64, 1.0_f64, 0x4200u16),
            (x87_sub::FPREM1, 7.0_f64, 2.0_f64, -1.0_f64, 0x0100u16),
        ] {
            let mut pr = GuestContext::default();
            pr.x87_top = 0;
            pr.x87_tag_abridged = 0b11;
            pr.x87_stack[0] = st0.to_bits();
            pr.x87_stack[1] = st1.to_bits();
            unsafe { cross86_x87_op(&mut pr, sub) };
            assert_eq!(f64::from_bits(pr.x87_stack[0]), expected_rem);
            assert_eq!(pr.fp_status & 0x4700, expected_cc);
        }

        let big = f64::from_bits(0x43F0_0000_0000_0000);
        for &sub in &[
            x87_sub::FSIN,
            x87_sub::FCOS,
            x87_sub::FSINCOS,
            x87_sub::FPTAN,
        ] {
            let mut tr = GuestContext::default();
            tr.x87_top = 3;
            tr.x87_tag_abridged = 1 << 3;
            tr.x87_stack[3] = big.to_bits();
            unsafe { cross86_x87_op(&mut tr, sub) };
            assert_eq!(tr.x87_top, 3);
            assert_eq!(tr.x87_stack[3], big.to_bits());
            assert_ne!(tr.fp_status & X87_SW_C2, 0);
        }

        let qnan = 0x7ff8_0000_0000_0123u64;
        for &(st0, st1) in &[(1.0_f64.to_bits(), qnan), (qnan, 1.0_f64.to_bits())] {
            let mut sc = GuestContext::default();
            sc.x87_top = 0;
            sc.x87_tag_abridged = 0b11;
            sc.x87_stack[0] = st0;
            sc.x87_stack[1] = st1;
            unsafe { cross86_x87_op(&mut sc, x87_sub::FSCALE) };
            assert!(f64::from_bits(sc.x87_stack[0]).is_nan());
        }

        let tiny = 2.0_f64.powi(-55);
        for &x in &[tiny, -tiny] {
            let mut lctx = GuestContext::default();
            lctx.x87_top = 0;
            lctx.x87_tag_abridged = 0b11;
            lctx.x87_stack[0] = x.to_bits();
            lctx.x87_stack[1] = 1.0_f64.to_bits();
            unsafe { cross86_x87_op(&mut lctx, x87_sub::FYL2XP1) };
            let got = f64::from_bits(lctx.x87_stack[1]);
            let expected = x * core::f64::consts::LOG2_E;
            assert_ne!(got, 0.0);
            assert_eq!(got.is_sign_negative(), x.is_sign_negative());
            assert!(((got - expected) / expected).abs() < 1e-12);

            let mut ectx = GuestContext::default();
            ectx.x87_top = 0;
            ectx.x87_tag_abridged = 1;
            ectx.x87_stack[0] = x.to_bits();
            unsafe { cross86_x87_op(&mut ectx, x87_sub::F2XM1) };
            let got_e = f64::from_bits(ectx.x87_stack[0]);
            let expected_e = x * core::f64::consts::LN_2;
            assert_ne!(got_e, 0.0);
            assert_eq!(got_e.is_sign_negative(), x.is_sign_negative());
            assert!(((got_e - expected_e) / expected_e).abs() < 1e-12);
        }
    }

    #[test]
    fn x87_recheck_regressions_r4_r5_r6() {
        for zero_bits in [0x0000_0000_0000_0000u64, 0x8000_0000_0000_0000u64] {
            let mut masked = make_ctx();
            masked.fp_control = 0x037f;
            masked.x87_top = 7;
            masked.x87_tag_abridged = 1 << 7;
            masked.x87_stack[7] = zero_bits;
            masked.x87_stack[6] = 0x1234_5678_9abc_def0;
            unsafe { cross86_x87_op(&mut masked, x87_sub::FXTRACT) };
            assert_eq!(masked.x87_top, 6);
            assert_eq!(masked.x87_tag_abridged, 0xc0);
            assert_eq!(masked.x87_stack[7], f64::NEG_INFINITY.to_bits());
            assert_eq!(masked.x87_stack[6], zero_bits);
            assert_ne!(masked.fp_status & 0x0004, 0);
            assert_eq!(masked.fp_status & 0x8080, 0);

            let mut unmasked = make_ctx();
            unmasked.fp_control = 0x037b;
            unmasked.x87_top = 7;
            unmasked.x87_tag_abridged = 1 << 7;
            unmasked.x87_stack[7] = zero_bits;
            unmasked.x87_stack[6] = 0x1234_5678_9abc_def0;
            unsafe { cross86_x87_op(&mut unmasked, x87_sub::FXTRACT) };
            assert_eq!(unmasked.x87_top, 7);
            assert_eq!(unmasked.x87_tag_abridged, 1 << 7);
            assert_eq!(unmasked.x87_stack[7], zero_bits);
            assert_eq!(unmasked.x87_stack[6], 0x1234_5678_9abc_def0);
            assert_ne!(unmasked.fp_status & 0x0004, 0);
            assert_eq!(unmasked.fp_status & 0x8080, 0x8080);

            let mut unmasked_slow = make_ctx();
            unmasked_slow.fp_control = 0x037b;
            unmasked_slow.x87_top = 7;
            unmasked_slow.x87_tag_abridged = 1 << 7;
            unmasked_slow.x87_stack[7] = zero_bits;
            unmasked_slow.x87_stack[6] = 0x1234_5678_9abc_def0;
            unsafe { cross86_x87_op_slow(&mut unmasked_slow, x87_sub::FXTRACT) };
            assert_eq!(unmasked.x87_top, unmasked_slow.x87_top);
            assert_eq!(unmasked.x87_tag_abridged, unmasked_slow.x87_tag_abridged);
            assert_eq!(unmasked.x87_stack[7], unmasked_slow.x87_stack[7]);
            assert_eq!(unmasked.x87_stack[6], unmasked_slow.x87_stack[6]);
            assert_eq!(unmasked.fp_status, unmasked_slow.fp_status);
        }

        let two_pow_53_plus_3 = [
            0x00u8, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x34, 0x40,
        ];
        for &(sub, expected_rem, expected_cc) in &[
            (x87_sub::FPREM, 1.0_f64, 0x0200u16),
            (x87_sub::FPREM1, -1.0_f64, 0x4000u16),
        ] {
            let mut pr = make_ctx();
            pr.x87_top = 7;
            pr.x87_tag_abridged = 1 << 7;
            pr.x87_stack[7] = 2.0_f64.to_bits();
            pr.runtime.exit.arg0 = two_pow_53_plus_3.as_ptr() as u64;
            unsafe { cross86_x87_op(&mut pr, x87_sub::FLD_M80) };
            unsafe { cross86_x87_op(&mut pr, sub) };
            assert_eq!(f64::from_bits(pr.x87_stack[pr.x87_top as usize]), expected_rem);
            assert_eq!(pr.fp_status & 0x4700, expected_cc);
        }

        let one_plus_2m63 = [
            0x01u8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xff, 0x3f,
        ];
        for use_slow in [false, true] {
            let mut sc = make_ctx();
            sc.x87_top = 7;
            sc.x87_tag_abridged = 1 << 7;
            sc.x87_stack[7] = 0.0_f64.to_bits();
            sc.runtime.exit.arg0 = one_plus_2m63.as_ptr() as u64;
            unsafe { cross86_x87_op(&mut sc, x87_sub::FLD_M80) };
            unsafe {
                if use_slow {
                    cross86_x87_op_slow(&mut sc, x87_sub::FSCALE);
                } else {
                    cross86_x87_op(&mut sc, x87_sub::FSCALE);
                }
            }
            let mut out = [0u8; 10];
            sc.runtime.exit.arg0 = out.as_mut_ptr() as u64;
            unsafe { cross86_x87_op(&mut sc, x87_sub::FSTP_M80) };
            assert_eq!(out, one_plus_2m63);

            let mut sc_pos = make_ctx();
            sc_pos.x87_top = 7;
            sc_pos.x87_tag_abridged = 1 << 7;
            sc_pos.x87_stack[7] = 2.0_f64.to_bits();
            sc_pos.runtime.exit.arg0 = one_plus_2m63.as_ptr() as u64;
            unsafe { cross86_x87_op(&mut sc_pos, x87_sub::FLD_M80) };
            unsafe {
                if use_slow {
                    cross86_x87_op_slow(&mut sc_pos, x87_sub::FSCALE);
                } else {
                    cross86_x87_op(&mut sc_pos, x87_sub::FSCALE);
                }
            }
            let mut out_pos = [0u8; 10];
            sc_pos.runtime.exit.arg0 = out_pos.as_mut_ptr() as u64;
            unsafe { cross86_x87_op(&mut sc_pos, x87_sub::FSTP_M80) };
            assert_eq!(
                out_pos,
                [0x01u8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x01, 0x40]
            );
        }

        let mut d63 = make_ctx();
        d63.x87_top = 0;
        d63.x87_tag_abridged = 0b11;
        d63.x87_stack[0] = (2.0_f64.powi(64)).to_bits();
        d63.x87_stack[1] = 3.0_f64.to_bits();
        unsafe { cross86_x87_op(&mut d63, x87_sub::FPREM) };
        assert_eq!(d63.fp_status & X87_SW_C2, 0);
        assert_eq!(f64::from_bits(d63.x87_stack[0]), 1.0);

        let mut d64 = make_ctx();
        d64.x87_top = 0;
        d64.x87_tag_abridged = 0b11;
        d64.x87_stack[0] = (2.0_f64.powi(65)).to_bits();
        d64.x87_stack[1] = 3.0_f64.to_bits();
        unsafe { cross86_x87_op(&mut d64, x87_sub::FPREM) };
        assert_ne!(d64.fp_status & X87_SW_C2, 0);
        unsafe { cross86_x87_op(&mut d64, x87_sub::FPREM) };
        assert_eq!(d64.fp_status & X87_SW_C2, 0);
        assert_eq!(f64::from_bits(d64.x87_stack[0]), 2.0);

        let mut d69 = make_ctx();
        d69.x87_top = 0;
        d69.x87_tag_abridged = 0b11;
        d69.x87_stack[0] = (2.0_f64.powi(70)).to_bits();
        d69.x87_stack[1] = 3.0_f64.to_bits();
        unsafe { cross86_x87_op(&mut d69, x87_sub::FPREM) };
        assert_ne!(d69.fp_status & X87_SW_C2, 0);
        while (d69.fp_status & X87_SW_C2) != 0 {
            unsafe { cross86_x87_op(&mut d69, x87_sub::FPREM) };
        }
        assert_eq!(f64::from_bits(d69.x87_stack[0]), 1.0);
    }
}
