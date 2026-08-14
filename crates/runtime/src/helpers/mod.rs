use crate::block::{IntegerDivide, LegacyStateFormat};
use crate::context::{Gpr, GuestContext};
use crate::fault::{SynchronousFault, TrapVector};
use crate::x87_softfloat;
#[cfg(test)]
use core::mem::offset_of;

mod sse_estimate_tables;

use self::sse_estimate_tables::{RCP_TABLE, RSQRT_TABLE0, RSQRT_TABLE1};

mod abi;
mod ext80;
mod x87;
mod xstate;

pub use abi::{CpuidResult, HelperPair128, HelperTable, HelperTableLayout};
pub use x87::*;
pub use xstate::*;

use self::ext80::{
    from_f64 as f64_to_st80, read_parts as ld80_parts, to_f64_bits as ld80_to_f64_bits,
    write_parts as write_st80_parts,
};
use self::x87::{X87_F64_INDEFINITE_BITS, canonical_x87_control_word};
#[cfg(test)]
use self::x87::{
    X87_SW_PE, x87_invalid_fld_sti_empty_result_st0, x87_pop, x87_synthesized_status_word,
};
#[cfg(test)]
use self::xstate::{
    FXSAVE_FCW_OFFSET, FXSAVE_FSW_OFFSET, FXSAVE_MXCSR_OFFSET_USIZE, FXSAVE_XMM_OFFSET,
    XCOMP_BV_COMPACTION, XSTATE_AVX, XSTATE_SSE, XSTATE_SUPPORTED, XSTATE_X87,
};

/// Default no-op CPUID helper — returns all zeros.
///
/// # Safety
///
/// `ctx` must point to a valid, aligned `GuestContext`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_cpuid_noop(ctx: *mut GuestContext, _arg: u64) {
    let ctx = unsafe { &mut *ctx };
    ctx.gpr[Gpr::Rax.index()] = 0;
    ctx.gpr[Gpr::Rbx.index()] = 0;
    ctx.gpr[Gpr::Rcx.index()] = 0;
    ctx.gpr[Gpr::Rdx.index()] = 0;
}

/// Default vDSO thunk helper used by non-Linux frontends.
///
/// # Safety
///
/// `ctx` must point to a valid, aligned `GuestContext`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_environment_call_noop(ctx: *mut GuestContext, _arg: u64) {
    let ctx = unsafe { &mut *ctx };
    ctx.gpr[Gpr::Rax.index()] = (-38_i64) as u64;
}

/// Unsigned 128÷64 division helper, called from JIT slow path.
///
/// Reads RDX:RAX from `ctx.gpr` as a 128-bit unsigned dividend, divides by
/// `divisor`, and writes quotient → RAX, remainder → RDX. Sets `ctx.runtime.fault`
/// (#DE) on division by zero or quotient overflow (> u64::MAX).
///
/// # Safety
///
/// `ctx` must point to a valid, aligned `GuestContext`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_udiv128(ctx: *mut GuestContext, divisor: u64) {
    let operation =
        IntegerDivide::new(8, false).unwrap_or_else(|| unreachable!("qword division is valid"));
    unsafe { integer_divide(ctx, divisor, operation) }
}

/// Executes x86 integer division at a scalar operand width.
///
/// # Safety
///
/// `ctx` must point to a valid, aligned `GuestContext`.
pub unsafe fn integer_divide(ctx: *mut GuestContext, divisor: u64, operation: IntegerDivide) {
    let ctx = unsafe { &mut *ctx };
    let rax = ctx.gpr[Gpr::Rax.index()];
    let rdx = ctx.gpr[Gpr::Rdx.index()];
    let bits = u32::from(operation.bytes()) * 8;
    let mask = u64::MAX >> (64 - bits);
    let dividend = if bits == 8 {
        u128::from(rax & 0xffff)
    } else {
        (u128::from(rdx & mask) << bits) | u128::from(rax & mask)
    };

    let result = if operation.is_signed() {
        signed_quotient(dividend, divisor & mask, bits)
    } else {
        unsigned_quotient(dividend, divisor & mask, mask)
    };
    let Some((quotient, remainder)) = result else {
        divide_error(ctx);
        return;
    };

    write_divide_result(ctx, rax, rdx, bits, mask, quotient, remainder);
}

fn unsigned_quotient(dividend: u128, divisor: u64, mask: u64) -> Option<(u64, u64)> {
    if divisor == 0 {
        return None;
    }
    let divisor = u128::from(divisor);
    let quotient = dividend / divisor;
    if quotient > u128::from(mask) {
        return None;
    }
    Some((quotient as u64, (dividend % divisor) as u64))
}

fn signed_quotient(dividend: u128, divisor: u64, bits: u32) -> Option<(u64, u64)> {
    let dividend_bits = if bits == 8 { 16 } else { bits * 2 };
    let dividend = sign_extend_u128(dividend, dividend_bits);
    let divisor = sign_extend_u128(u128::from(divisor), bits);
    if divisor == 0 || (dividend == i128::MIN && divisor == -1) {
        return None;
    }

    let quotient = dividend / divisor;
    let minimum = -(1_i128 << (bits - 1));
    let maximum = (1_i128 << (bits - 1)) - 1;
    if !(minimum..=maximum).contains(&quotient) {
        return None;
    }
    Some((quotient as u64, (dividend % divisor) as u64))
}

fn sign_extend_u128(value: u128, bits: u32) -> i128 {
    let shift = 128 - bits;
    ((value << shift) as i128) >> shift
}

fn write_divide_result(
    ctx: &mut GuestContext,
    rax: u64,
    rdx: u64,
    bits: u32,
    mask: u64,
    quotient: u64,
    remainder: u64,
) {
    match bits {
        8 => {
            let ax = quotient & 0xff | (remainder & 0xff) << 8;
            ctx.gpr[Gpr::Rax.index()] = rax & !0xffff | ax;
        }
        16 => {
            ctx.gpr[Gpr::Rax.index()] = rax & !mask | quotient & mask;
            ctx.gpr[Gpr::Rdx.index()] = rdx & !mask | remainder & mask;
        }
        32 | 64 => {
            ctx.gpr[Gpr::Rax.index()] = quotient & mask;
            ctx.gpr[Gpr::Rdx.index()] = remainder & mask;
        }
        _ => unreachable!("integer division descriptor has a valid width"),
    }
}

fn divide_error(ctx: &mut GuestContext) {
    ctx.runtime.fault = SynchronousFault::exception(TrapVector::De);
}

/// Signed 128÷64 division helper, called from JIT slow path.
///
/// Reads RDX:RAX from `ctx.gpr` as a 128-bit signed dividend, divides by
/// `divisor` (treated as signed i64), and writes quotient → RAX,
/// remainder → RDX. Sets `ctx.runtime.fault` (#DE) on division by zero or quotient
/// overflow (outside [i64::MIN, i64::MAX]).
///
/// # Safety
///
/// `ctx` must point to a valid, aligned `GuestContext`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_idiv128(ctx: *mut GuestContext, divisor: u64) {
    let operation =
        IntegerDivide::new(8, true).unwrap_or_else(|| unreachable!("qword division is valid"));
    unsafe { integer_divide(ctx, divisor, operation) }
}

/// RDRAND fallback helper — generates a 64-bit random number via a simple
/// xorshift PRNG backed by a persistent guest-context state slot. Frontends
/// can replace this with a proper OS random source (e.g. getrandom/arc4random).
///
/// Writes result to `gpr[RAX]`.
///
/// # Safety
///
/// `ctx` must point to a valid, aligned `GuestContext`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_rdrand_fallback(ctx: *mut GuestContext, _arg: u64) {
    let ctx = unsafe { &mut *ctx };
    let mut s = ctx.runtime.rng_state;
    if s == 0 {
        s = 0x5851_F42D_4C95_7F2D; // arbitrary non-zero seed
    }
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    s = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
    ctx.runtime.rng_state = s;
    ctx.gpr[Gpr::Rax.index()] = s;
}

const MXCSR_DE: u32 = 0x0000_0002;
const MXCSR_DAZ: u32 = 0x0000_0040;
const X87_CANONICAL_FCW: u16 = 0x037F;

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

#[inline]
unsafe fn read_le16(ptr: *const u8) -> u16 {
    let lo = unsafe { *ptr } as u16;
    let hi = unsafe { *ptr.add(1) } as u16;
    lo | (hi << 8)
}

#[inline]
unsafe fn read_le32(ptr: *const u8) -> u32 {
    let mut bytes = [0_u8; 4];
    for (idx, byte) in bytes.iter_mut().enumerate() {
        *byte = unsafe { *ptr.add(idx) };
    }
    u32::from_le_bytes(bytes)
}

#[inline]
unsafe fn read_le64(ptr: *const u8) -> u64 {
    let mut bytes = [0_u8; 8];
    for (idx, byte) in bytes.iter_mut().enumerate() {
        *byte = unsafe { *ptr.add(idx) };
    }
    u64::from_le_bytes(bytes)
}

#[inline]
unsafe fn write_le16(ptr: *mut u8, val: u16) {
    unsafe { *ptr = val as u8 };
    unsafe { *ptr.add(1) = (val >> 8) as u8 };
}

#[inline]
unsafe fn write_le32(ptr: *mut u8, val: u32) {
    for (idx, byte) in val.to_le_bytes().into_iter().enumerate() {
        unsafe { *ptr.add(idx) = byte };
    }
}

#[inline]
unsafe fn write_le64(ptr: *mut u8, val: u64) {
    for (idx, byte) in val.to_le_bytes().into_iter().enumerate() {
        unsafe { *ptr.add(idx) = byte };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_ctx() -> GuestContext {
        GuestContext::default()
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
            core::mem::size_of::<HelperTable>(),
            12 * core::mem::size_of::<usize>()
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
    fn rdrand_fallback_keeps_progress_when_rax_is_restored() {
        let mut ctx = make_ctx();
        ctx.gpr[Gpr::Rax.index()] = 0x1234_5678_9ABC_DEF0;

        unsafe { cross86_rdrand_fallback(&mut ctx, 0) };
        let first = ctx.gpr[Gpr::Rax.index()];

        // The JIT restores architectural RAX when RDRAND/RDSEED target a
        // different guest register, so helper state must not live solely in
        // gpr[RAX].
        ctx.gpr[Gpr::Rax.index()] = 0x1234_5678_9ABC_DEF0;
        unsafe { cross86_rdrand_fallback(&mut ctx, 0) };
        let second = ctx.gpr[Gpr::Rax.index()];

        assert_ne!(first, second);
        assert_eq!(ctx.runtime.rng_state, second);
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
}
