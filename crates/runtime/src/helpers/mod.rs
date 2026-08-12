use crate::block::{IntegerDivide, LegacyStateFormat};
use crate::context::{Gpr, GuestContext};
use crate::fault::{SynchronousFault, TrapVector};
use crate::x87_softfloat;
#[cfg(test)]
use core::mem::offset_of;

mod sse_estimate_tables;

use self::sse_estimate_tables::{RCP_TABLE, RSQRT_TABLE0, RSQRT_TABLE1};

mod abi;

pub use abi::{CpuidResult, HelperPair128, HelperTable, HelperTableLayout};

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

// ---------------------------------------------------------------------------
// x87 transcendental / complex helper
// ---------------------------------------------------------------------------

/// Sub-opcodes for `cross86_x87_op`. Each maps to one x87 instruction that
/// cannot be lowered to a single AArch64 FP instruction.
pub mod x87_sub {
    pub const FSIN: u64 = 0;
    pub const FCOS: u64 = 1;
    pub const FSINCOS: u64 = 2;
    pub const FPTAN: u64 = 3;
    pub const FPATAN: u64 = 4;
    pub const FYL2X: u64 = 5;
    pub const FYL2XP1: u64 = 6;
    pub const F2XM1: u64 = 7;
    pub const FPREM: u64 = 8;
    pub const FPREM1: u64 = 9;
    pub const FSCALE: u64 = 10;
    pub const FXTRACT: u64 = 11;
    pub const FXAM: u64 = 12;
    pub const FLD_M80: u64 = 13;
    pub const FSTP_M80: u64 = 14;
    pub const FBLD: u64 = 15;
    pub const FBSTP: u64 = 16;
    pub const FLDENV: u64 = 17; // 28-byte (32/64-bit protected mode)
    pub const FNSTENV: u64 = 18; // 28-byte
    pub const FRSTOR: u64 = 19; // 108-byte (28 env + 80 ST regs)
    pub const FNSAVE: u64 = 20; // 108-byte
    pub const FLDENV16: u64 = 21; // 14-byte (16-bit real mode)
    pub const FNSTENV16: u64 = 22;
    pub const FRSTOR16: u64 = 23; // 94-byte (14 env + 80 ST regs)
    pub const FNSAVE16: u64 = 24;
    pub const FLDCW: u64 = 25;
    pub const FSQRT_SOFT: u64 = 26;
    pub const FRNDINT_SOFT: u64 = 27;
    pub const FIST_STORE_SOFT: u64 = 28;
    pub const FST_STORE_M64_SOFT: u64 = 29;
    pub const FSTP_STORE_M64_SOFT: u64 = 30;
    pub const INVALID_RESULT_ST0: u64 = 31;
    pub const INVALID_RESULT_STI: u64 = 32;
    pub const INVALID_COMPARE_SW: u64 = 33;
    pub const INVALID_COMPAREI: u64 = 34;
    pub const FILD_M64_SOFT: u64 = 35;
    pub const FST_STORE_M32_SOFT: u64 = 36;
    pub const FSTP_STORE_M32_SOFT: u64 = 37;
    pub const FXCH_INVALID: u64 = 38;
    pub const INVALID_PUSH_RESULT_ST0: u64 = 39;
    pub const INVALID_FLD_STI_EMPTY_RESULT_ST0: u64 = 40;
    pub const PRECISE_COPY: u64 = 41;
    pub const PRECISE_SWAP: u64 = 42;
}

pub mod x87_store_arg {
    pub const WIDTH_16: u64 = 2;
    pub const WIDTH_32: u64 = 4;
    pub const WIDTH_64: u64 = 8;
    pub const POP: u64 = 1 << 8;
    pub const TRUNCATE: u64 = 1 << 9;
}

pub mod x87_invalid_arg {
    pub const INDEX_MASK: u64 = 0xFF;
    pub const POP_SHIFT: u64 = 8;
    pub const POP_MASK: u64 = 0xFF << POP_SHIFT;
    pub const DEST_OCCUPIED: u64 = 1 << 16;
}

const X87_SW_IE: u16 = 1 << 0;
#[cfg(test)]
const X87_SW_PE: u16 = 1 << 5;
const X87_SW_SF: u16 = 1 << 6;
const X87_SW_C0: u16 = 1 << 8;
const X87_SW_C1: u16 = 1 << 9;
const X87_SW_C2: u16 = 1 << 10;
const X87_SW_C3: u16 = 1 << 14;
const X87_SW_COMPARE_UNORDERED: u16 = X87_SW_C0 | X87_SW_C2 | X87_SW_C3;
const X87_F64_INDEFINITE_BITS: u64 = 0xFFF8_0000_0000_0000;
const X87_F32_INDEFINITE_BITS: u32 = 0xFFC0_0000;
const X87_BCD_INDEFINITE: [u8; 10] = [0, 0, 0, 0, 0, 0, 0, 0xC0, 0xFF, 0xFF];

#[inline]
unsafe fn x87_physical_slot(ctx: *const GuestContext, i: u8) -> u8 {
    unsafe { ((*ctx).guest.x87_top.wrapping_add(i)) & 7 }
}

#[inline]
unsafe fn x87_tag_present(ctx: *const GuestContext, i: u8) -> bool {
    let slot = unsafe { x87_physical_slot(ctx, i) };
    (unsafe { (*ctx).guest.x87_tag_abridged } & (1 << slot)) != 0
}

/// Read ST(i) as f64 from GuestContext.
#[inline]
unsafe fn x87_read_st(ctx: *const GuestContext, i: u8) -> f64 {
    let slot = unsafe { x87_physical_slot(ctx, i) } as usize;
    f64::from_bits(unsafe { (*ctx).guest.x87_stack[slot] })
}

#[inline]
unsafe fn x87_read_st_bits(ctx: *const GuestContext, i: u8) -> u64 {
    let slot = unsafe { x87_physical_slot(ctx, i) } as usize;
    unsafe { (*ctx).guest.x87_stack[slot] }
}

#[inline]
unsafe fn x87_write_st_bits(ctx: *mut GuestContext, i: u8, bits: u64) {
    let slot = unsafe { x87_physical_slot(ctx, i) } as usize;
    let c = unsafe { &mut *ctx };
    c.x87_stack[slot] = bits;
    c.x87_tag_abridged |= 1 << slot;
    c.x87_precise_valid &= !(1 << slot);
}

/// Write f64 to ST(i) in GuestContext.
#[inline]
unsafe fn x87_write_st(ctx: *mut GuestContext, i: u8, val: f64) {
    unsafe { x87_write_st_bits(ctx, i, val.to_bits()) };
}

#[inline]
unsafe fn x87_sync_status_top(ctx: *mut GuestContext) {
    let c = unsafe { &mut *ctx };
    c.fp_status = (c.fp_status & 0xC7FF) | ((c.x87_top as u16) << 11);
}

#[inline]
unsafe fn x87_clear_c1(ctx: *mut GuestContext) {
    let c = unsafe { &mut *ctx };
    c.fp_status &= !X87_SW_C1;
}

#[inline]
fn canonical_x87_control_word(control: u16) -> u16 {
    (control & 0x1F7F) | 0x0040
}

#[inline]
unsafe fn x87_apply_softfloat_status(
    ctx: *mut GuestContext,
    exception_flags: u8,
    c1: bool,
    denormal_input: bool,
) {
    let c = unsafe { &mut *ctx };
    let mut status = c.fp_status;

    if denormal_input {
        status |= 1 << 1;
    }
    if (exception_flags & 16) != 0 {
        status |= 1 << 0;
    }
    if (exception_flags & 8) != 0 {
        status |= 1 << 2;
    }
    if (exception_flags & 4) != 0 {
        status |= 1 << 3;
    }
    if (exception_flags & 2) != 0 {
        status |= 1 << 4;
    }
    if (exception_flags & 1) != 0 {
        status |= 1 << 5;
    }

    status &= !(1 << 9);
    if c1 {
        status |= 1 << 9;
    }

    c.fp_status = x87_synthesized_status_word(status, c.fp_control, c.x87_top);
}

#[inline]
fn x87_synthesized_status_word(status: u16, control: u16, top: u8) -> u16 {
    let mut out = (status & 0xC7FF) | ((top as u16) << 11);
    let pending_unmasked = (out & 0x003F) & !(control & 0x003F);
    out &= !0x8080;
    if pending_unmasked != 0 {
        out |= 0x8080;
    }
    out
}

/// Push a value onto the x87 stack (decrement TOP, set tag).
#[inline]
unsafe fn x87_push(ctx: *mut GuestContext, val: f64) {
    let c = unsafe { &mut *ctx };
    c.x87_top = c.x87_top.wrapping_sub(1) & 7;
    c.x87_tag_abridged |= 1 << c.x87_top;
    let top = c.x87_top as usize;
    c.x87_stack[top] = val.to_bits();
    c.fp_status = (c.fp_status & 0xC7FF) | ((c.x87_top as u16) << 11);
}

#[inline]
unsafe fn x87_pop(ctx: *mut GuestContext) {
    let c = unsafe { &mut *ctx };
    c.x87_precise_valid &= !(1 << c.x87_top);
    c.x87_tag_abridged &= !(1 << c.x87_top);
    c.x87_top = c.x87_top.wrapping_add(1) & 7;
    c.fp_status = (c.fp_status & 0xC7FF) | ((c.x87_top as u16) << 11);
}

#[inline]
unsafe fn x87_set_precise_slot(ctx: *mut GuestContext, slot: u8, signif: u64, signexp: u16) {
    let c = unsafe { &mut *ctx };
    let slot = (slot & 7) as usize;
    c.x87_precise_signif[slot] = signif;
    c.x87_precise_signexp[slot] = signexp;
    c.x87_precise_valid |= 1 << slot;
}

#[inline]
unsafe fn x87_precise_slot(ctx: *mut GuestContext, slot: u8) -> Option<(u64, u16)> {
    let c = unsafe { &mut *ctx };
    let slot = (slot & 7) as usize;
    ((c.x87_precise_valid >> slot) & 1 != 0)
        .then_some((c.x87_precise_signif[slot], c.x87_precise_signexp[slot]))
}

#[inline]
unsafe fn x87_set_precise_st0(ctx: *mut GuestContext, signif: u64, signexp: u16) {
    let slot = unsafe { (*ctx).guest.x87_top };
    unsafe { x87_set_precise_slot(ctx, slot, signif, signexp) };
}

#[inline]
unsafe fn x87_precise_st0(ctx: *mut GuestContext) -> Option<(u64, u16)> {
    let slot = unsafe { (*ctx).guest.x87_top };
    unsafe { x87_precise_slot(ctx, slot) }
}

#[inline]
unsafe fn x87_copy_precise(ctx: *mut GuestContext, src_i: u8, dst_i: u8) {
    let src = unsafe { x87_physical_slot(ctx, src_i) } as usize;
    let dst = unsafe { x87_physical_slot(ctx, dst_i) } as usize;
    if src == dst {
        return;
    }

    let c = unsafe { &mut *ctx };
    c.x87_precise_valid &= !(1 << dst);
    if ((c.x87_precise_valid >> src) & 1) == 0 {
        return;
    }

    c.x87_precise_signif[dst] = c.x87_precise_signif[src];
    c.x87_precise_signexp[dst] = c.x87_precise_signexp[src];
    c.x87_precise_valid |= 1 << dst;
}

#[inline]
unsafe fn x87_swap_precise(ctx: *mut GuestContext, lhs_i: u8, rhs_i: u8) {
    let lhs = unsafe { x87_physical_slot(ctx, lhs_i) } as usize;
    let rhs = unsafe { x87_physical_slot(ctx, rhs_i) } as usize;
    if lhs == rhs {
        return;
    }

    let c = unsafe { &mut *ctx };
    let lhs_valid = ((c.x87_precise_valid >> lhs) & 1) != 0;
    let rhs_valid = ((c.x87_precise_valid >> rhs) & 1) != 0;

    c.x87_precise_signif.swap(lhs, rhs);
    c.x87_precise_signexp.swap(lhs, rhs);

    c.x87_precise_valid &= !((1 << lhs) | (1 << rhs));
    if lhs_valid {
        c.x87_precise_valid |= 1 << rhs;
    }
    if rhs_valid {
        c.x87_precise_valid |= 1 << lhs;
    }
}

#[inline]
pub fn x87_protocol_f64_from_ext80(signif: u64, signexp: u16) -> u64 {
    let exp = signexp & 0x7FFF;
    let integer_bit = (signif >> 63) & 1;
    if exp == 0x7FFF {
        let fraction = signif & 0x7FFF_FFFF_FFFF_FFFF;
        if integer_bit != 0 && fraction == 0 {
            return (u64::from(signexp >> 15) << 63) | 0x7FF0_0000_0000_0000;
        }
        if integer_bit != 0 {
            return x87_softfloat::store_f64_from_ext80(signif, signexp, X87_CANONICAL_FCW).value;
        }
        return X87_F64_INDEFINITE_BITS;
    }
    if exp != 0 && integer_bit == 0 {
        return X87_F64_INDEFINITE_BITS;
    }
    x87_softfloat::store_f64_from_ext80(signif, signexp, X87_CANONICAL_FCW).value
}

#[inline]
unsafe fn x87_raise_invalid_stack_fault(ctx: *mut GuestContext) {
    let c = unsafe { &mut *ctx };
    let status = (c.fp_status | X87_SW_IE | X87_SW_SF) & !X87_SW_C1;
    c.fp_status = x87_synthesized_status_word(status, c.fp_control, c.x87_top);
}

#[inline]
unsafe fn x87_raise_invalid_stack_fault_push(ctx: *mut GuestContext) {
    let c = unsafe { &mut *ctx };
    let status = c.fp_status | X87_SW_IE | X87_SW_SF | X87_SW_C1;
    c.fp_status = x87_synthesized_status_word(status, c.fp_control, c.x87_top);
}

#[inline]
unsafe fn x87_raise_invalid_stack_fault_compare_sw(ctx: *mut GuestContext) {
    let c = unsafe { &mut *ctx };
    let mut status = c.fp_status | X87_SW_IE | X87_SW_SF;
    status &= !(X87_SW_C0 | X87_SW_C1 | X87_SW_C2 | X87_SW_C3);
    status |= X87_SW_COMPARE_UNORDERED;
    c.fp_status = x87_synthesized_status_word(status, c.fp_control, c.x87_top);
}

#[inline]
unsafe fn x87_set_comparei_invalid_flags(ctx: *mut GuestContext) {
    let c = unsafe { &mut *ctx };
    c.arithmetic_flags = 0x45;
}

#[inline]
unsafe fn x87_store_f64_indefinite(addr: *mut u8) {
    unsafe { write_le64(addr, X87_F64_INDEFINITE_BITS) };
}

#[inline]
unsafe fn x87_store_f32_indefinite(addr: *mut u8) {
    unsafe { write_le32(addr, X87_F32_INDEFINITE_BITS) };
}

#[inline]
unsafe fn x87_store_int_indefinite(addr: *mut u8, width: u8) {
    match width as u64 {
        x87_store_arg::WIDTH_16 => unsafe { write_le16(addr, 0x8000) },
        x87_store_arg::WIDTH_32 => unsafe { write_le32(addr, 0x8000_0000) },
        x87_store_arg::WIDTH_64 => unsafe { write_le64(addr, 0x8000_0000_0000_0000) },
        _ => {}
    }
}

#[inline]
unsafe fn x87_store_bcd_indefinite(addr: *mut u8) {
    for (idx, byte) in X87_BCD_INDEFINITE.into_iter().enumerate() {
        unsafe { *addr.add(idx) = byte };
    }
}

#[inline]
unsafe fn x87_invalid_result(ctx: *mut GuestContext, dest: u8, pop_count: u8) {
    unsafe { x87_raise_invalid_stack_fault(ctx) };
    unsafe { x87_write_st_bits(ctx, dest, X87_F64_INDEFINITE_BITS) };
    for _ in 0..pop_count {
        unsafe { x87_pop(ctx) };
    }
}

#[inline]
unsafe fn x87_invalid_result_with_push(ctx: *mut GuestContext) {
    unsafe { x87_push(ctx, f64::from_bits(X87_F64_INDEFINITE_BITS)) };
    unsafe { x87_write_st_bits(ctx, 1, X87_F64_INDEFINITE_BITS) };
    unsafe { x87_raise_invalid_stack_fault(ctx) };
}

#[inline]
unsafe fn x87_invalid_push_result_st0(ctx: *mut GuestContext) {
    unsafe { x87_raise_invalid_stack_fault_push(ctx) };
    unsafe { x87_write_st_bits(ctx, 0, X87_F64_INDEFINITE_BITS) };
}

#[inline]
unsafe fn x87_invalid_fld_sti_empty_result_st0(ctx: *mut GuestContext) {
    let c = unsafe { &mut *ctx };
    let status = (c.fp_status | X87_SW_IE | X87_SW_SF) & !X87_SW_C1;
    c.fp_status = x87_synthesized_status_word(status, c.fp_control, c.x87_top);
    unsafe { x87_write_st_bits(ctx, 0, X87_F64_INDEFINITE_BITS) };
}

#[inline]
unsafe fn x87_invalid_compare_sw(ctx: *mut GuestContext, pop_count: u8) {
    unsafe { x87_raise_invalid_stack_fault_compare_sw(ctx) };
    for _ in 0..pop_count {
        unsafe { x87_pop(ctx) };
    }
}

#[inline]
unsafe fn x87_invalid_comparei(ctx: *mut GuestContext, pop_count: u8) {
    unsafe { x87_raise_invalid_stack_fault(ctx) };
    unsafe { x87_set_comparei_invalid_flags(ctx) };
    for _ in 0..pop_count {
        unsafe { x87_pop(ctx) };
    }
}

#[inline]
unsafe fn x87_fxch_invalid(ctx: *mut GuestContext, i: u8) {
    let st0_present = unsafe { x87_tag_present(ctx, 0) };
    let sti_present = unsafe { x87_tag_present(ctx, i) };
    let st0_precise = if st0_present {
        let slot = unsafe { x87_physical_slot(ctx, 0) };
        unsafe { x87_precise_slot(ctx, slot) }
    } else {
        None
    };
    let sti_precise = if sti_present {
        let slot = unsafe { x87_physical_slot(ctx, i) };
        unsafe { x87_precise_slot(ctx, slot) }
    } else {
        None
    };
    let st0_bits = if st0_present {
        unsafe { x87_read_st_bits(ctx, 0) }
    } else {
        X87_F64_INDEFINITE_BITS
    };
    let sti_bits = if sti_present {
        unsafe { x87_read_st_bits(ctx, i) }
    } else {
        X87_F64_INDEFINITE_BITS
    };
    unsafe { x87_write_st_bits(ctx, 0, sti_bits) };
    if let Some((signif, signexp)) = sti_precise {
        let slot = unsafe { x87_physical_slot(ctx, 0) };
        unsafe { x87_set_precise_slot(ctx, slot, signif, signexp) };
    }
    unsafe { x87_write_st_bits(ctx, i, st0_bits) };
    if let Some((signif, signexp)) = st0_precise {
        let slot = unsafe { x87_physical_slot(ctx, i) };
        unsafe { x87_set_precise_slot(ctx, slot, signif, signexp) };
    }
    unsafe { x87_clear_c1(ctx) };
    unsafe { x87_raise_invalid_stack_fault(ctx) };
}

/// # Safety
///
/// `ctx` must point to a valid, aligned `GuestContext`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_x87_op(ctx: *mut GuestContext, sub: u64) {
    match sub {
        x87_sub::FSIN => {
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_invalid_result(ctx, 0, 0) };
                return;
            }
            let v = unsafe { x87_read_st(ctx, 0) };
            unsafe { x87_write_st(ctx, 0, libm::sin(v)) };
        }
        x87_sub::FCOS => {
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_invalid_result(ctx, 0, 0) };
                return;
            }
            let v = unsafe { x87_read_st(ctx, 0) };
            unsafe { x87_write_st(ctx, 0, libm::cos(v)) };
        }
        x87_sub::FSINCOS => {
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_invalid_result_with_push(ctx) };
                return;
            }
            let v = unsafe { x87_read_st(ctx, 0) };
            let (s, c) = libm::sincos(v);
            unsafe { x87_write_st(ctx, 0, s) };
            unsafe { x87_push(ctx, c) };
        }
        x87_sub::FPTAN => {
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_invalid_result_with_push(ctx) };
                return;
            }
            let v = unsafe { x87_read_st(ctx, 0) };
            unsafe { x87_write_st(ctx, 0, libm::tan(v)) };
            unsafe { x87_push(ctx, 1.0) };
        }
        x87_sub::FPATAN => {
            if !unsafe { x87_tag_present(ctx, 0) } || !unsafe { x87_tag_present(ctx, 1) } {
                unsafe { x87_invalid_result(ctx, 1, 1) };
                return;
            }
            let st0 = unsafe { x87_read_st(ctx, 0) };
            let st1 = unsafe { x87_read_st(ctx, 1) };
            // FPATAN: ST(1) = atan2(ST(1), ST(0)), pop
            unsafe { x87_write_st(ctx, 1, libm::atan2(st1, st0)) };
            unsafe { x87_pop(ctx) };
        }
        x87_sub::FYL2X => {
            if !unsafe { x87_tag_present(ctx, 0) } || !unsafe { x87_tag_present(ctx, 1) } {
                unsafe { x87_invalid_result(ctx, 1, 1) };
                return;
            }
            let st0 = unsafe { x87_read_st(ctx, 0) };
            let st1 = unsafe { x87_read_st(ctx, 1) };
            // FYL2X: ST(1) = ST(1) * log2(ST(0)), pop
            unsafe { x87_write_st(ctx, 1, st1 * libm::log2(st0)) };
            unsafe { x87_pop(ctx) };
        }
        x87_sub::FYL2XP1 => {
            if !unsafe { x87_tag_present(ctx, 0) } || !unsafe { x87_tag_present(ctx, 1) } {
                unsafe { x87_invalid_result(ctx, 1, 1) };
                return;
            }
            let st0 = unsafe { x87_read_st(ctx, 0) };
            let st1 = unsafe { x87_read_st(ctx, 1) };
            // FYL2XP1: ST(1) = ST(1) * log2(ST(0) + 1.0), pop
            unsafe { x87_write_st(ctx, 1, st1 * libm::log2(st0 + 1.0)) };
            unsafe { x87_pop(ctx) };
        }
        x87_sub::F2XM1 => {
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_invalid_result(ctx, 0, 0) };
                return;
            }
            let v = unsafe { x87_read_st(ctx, 0) };
            // F2XM1: ST(0) = 2^ST(0) - 1
            unsafe { x87_write_st(ctx, 0, libm::exp2(v) - 1.0) };
        }
        x87_sub::FPREM => {
            if !unsafe { x87_tag_present(ctx, 0) } || !unsafe { x87_tag_present(ctx, 1) } {
                unsafe { x87_invalid_result(ctx, 0, 0) };
                return;
            }
            let st0 = unsafe { x87_read_st(ctx, 0) };
            let st1 = unsafe { x87_read_st(ctx, 1) };
            unsafe { x87_write_st(ctx, 0, libm::fmod(st0, st1)) };
            // C2=0 (complete reduction). C0/C3/C1 encode quotient bits — simplified.
        }
        x87_sub::FPREM1 => {
            if !unsafe { x87_tag_present(ctx, 0) } || !unsafe { x87_tag_present(ctx, 1) } {
                unsafe { x87_invalid_result(ctx, 0, 0) };
                return;
            }
            let st0 = unsafe { x87_read_st(ctx, 0) };
            let st1 = unsafe { x87_read_st(ctx, 1) };
            unsafe { x87_write_st(ctx, 0, libm::remainder(st0, st1)) };
        }
        x87_sub::FSCALE => {
            if !unsafe { x87_tag_present(ctx, 0) } || !unsafe { x87_tag_present(ctx, 1) } {
                unsafe { x87_invalid_result(ctx, 0, 0) };
                return;
            }
            let st0 = unsafe { x87_read_st(ctx, 0) };
            let st1 = unsafe { x87_read_st(ctx, 1) };
            // FSCALE: ST(0) = ST(0) * 2^trunc(ST(1))
            let n = libm::trunc(st1) as i32;
            unsafe { x87_write_st(ctx, 0, libm::scalbn(st0, n)) };
        }
        x87_sub::FXTRACT => {
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_invalid_result_with_push(ctx) };
                return;
            }
            let v = unsafe { x87_read_st(ctx, 0) };
            // FXTRACT: ST(0) = significand, push exponent
            let (_, exp) = libm::frexp(v);
            let sig = libm::ldexp(v, -exp + 1);
            unsafe { x87_write_st(ctx, 0, (exp - 1) as f64) };
            unsafe { x87_push(ctx, sig) };
        }
        x87_sub::FXAM => {
            // FXAM sets C3/C2/C0 in fp_status based on ST(0) class.
            // C1 = sign bit of ST(0).
            let c = unsafe { &mut *ctx };
            let top = c.x87_top;
            let tag_bit = (c.x87_tag_abridged >> top) & 1;
            let mut c3: u16 = 0;
            let mut c2: u16 = 0;
            let mut c0: u16 = 0;
            let mut c1: u16 = 0;
            if tag_bit == 0 {
                // Empty: C3=1 C2=0 C0=1
                c3 = 1;
                c0 = 1;
            } else {
                let bits = c.x87_stack[top as usize];
                let v = f64::from_bits(bits);
                c1 = ((bits >> 63) & 1) as u16; // sign
                if v.is_nan() {
                    // NaN: C3=0 C2=0 C0=1
                    c0 = 1;
                } else if v.is_infinite() {
                    // Infinity: C3=0 C2=1 C0=1
                    c2 = 1;
                    c0 = 1;
                } else if bits & 0x7FFF_FFFF_FFFF_FFFF == 0 {
                    // Zero: C3=1 C2=0 C0=0
                    c3 = 1;
                } else {
                    // Normal/Denormal: C3=0 C2=1 C0=0
                    c2 = 1;
                }
            }
            let mask = !((1u16 << 8) | (1u16 << 9) | (1u16 << 10) | (1u16 << 14));
            c.fp_status = (c.fp_status & mask) | (c0 << 8) | (c1 << 9) | (c2 << 10) | (c3 << 14);
        }
        x87_sub::FLD_M80 => {
            // Address passed in exit.arg0 (set by JIT before helper call).
            let addr = unsafe { (*ctx).runtime.exit.arg0 } as *const u8;
            let (signif, signexp) = unsafe { ld80_parts(addr) };
            let bits = unsafe { ld80_to_f64_bits(addr) };
            unsafe { x87_push(ctx, f64::from_bits(bits)) };
            unsafe { x87_set_precise_st0(ctx, signif, signexp) };
            unsafe { x87_clear_c1(ctx) };
        }
        x87_sub::FSTP_M80 => {
            let addr = unsafe { (*ctx).runtime.exit.arg0 } as *mut u8;
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_raise_invalid_stack_fault(ctx) };
                unsafe { f64_to_st80(f64::from_bits(X87_F64_INDEFINITE_BITS), addr) };
                unsafe { x87_pop(ctx) };
                return;
            }
            if let Some((signif, signexp)) = unsafe { x87_precise_st0(ctx) } {
                unsafe { write_st80_parts(signif, signexp, addr) };
            } else {
                let val = unsafe { x87_read_st(ctx, 0) };
                unsafe { f64_to_st80(val, addr) };
            }
            unsafe { x87_pop(ctx) };
        }
        x87_sub::FBLD => {
            let addr = unsafe { (*ctx).runtime.exit.arg0 } as *const u8;
            let mut val: i64 = 0;
            let mut factor: i64 = 1;
            for i in 0..9 {
                let byte = unsafe { *addr.add(i) };
                let lo = (byte & 0x0F) as i64;
                let hi = ((byte >> 4) & 0x0F) as i64;
                val += lo * factor;
                factor *= 10;
                val += hi * factor;
                factor *= 10;
            }
            let sign_byte = unsafe { *addr.add(9) };
            if sign_byte & 0x80 != 0 {
                val = -val;
            }
            let fcw = unsafe { (*ctx).guest.fp_control };
            let result = x87_softfloat::load_i64_to_f64(val as u64, fcw);
            unsafe { x87_push(ctx, f64::from_bits(result.value)) };
            if result.precise_valid != 0 {
                unsafe { x87_set_precise_st0(ctx, result.precise_signif, result.precise_signexp) };
            }
            unsafe { x87_clear_c1(ctx) };
        }
        x87_sub::FBSTP => {
            let addr = unsafe { (*ctx).runtime.exit.arg0 } as *mut u8;
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_raise_invalid_stack_fault(ctx) };
                unsafe { x87_store_bcd_indefinite(addr) };
                unsafe { x87_pop(ctx) };
                return;
            }
            const MAX_BCD: u64 = 999_999_999_999_999_999;
            let c = unsafe { &*ctx };
            let fcw = c.fp_control;
            let (result, negative) =
                if let Some((signif, signexp)) = unsafe { x87_precise_st0(ctx) } {
                    (
                        x87_softfloat::fist_ext80(
                            signif,
                            signexp,
                            fcw,
                            x87_store_arg::WIDTH_64 as u8,
                            false,
                        ),
                        signexp & 0x8000 != 0,
                    )
                } else {
                    let bits = c.x87_stack[c.x87_top as usize];
                    (
                        x87_softfloat::fist_f64(bits, fcw, x87_store_arg::WIDTH_64 as u8, false),
                        bits >> 63 != 0,
                    )
                };
            let mut exception_flags = result.exception_flags;
            let mut magnitude = (result.value as i64).unsigned_abs();
            if magnitude > MAX_BCD {
                exception_flags |= 16;
                unsafe { x87_store_bcd_indefinite(addr) };
            } else {
                for i in 0..9 {
                    let lo = (magnitude % 10) as u8;
                    magnitude /= 10;
                    let hi = (magnitude % 10) as u8;
                    magnitude /= 10;
                    unsafe { *addr.add(i) = lo | (hi << 4) };
                }
                unsafe { *addr.add(9) = if negative { 0x80 } else { 0x00 } };
            }
            unsafe {
                x87_apply_softfloat_status(
                    ctx,
                    exception_flags,
                    result.c1 != 0,
                    result.denormal_input != 0,
                );
            }
            unsafe { x87_pop(ctx) };
        }
        x87_sub::FLDCW => {
            let c = unsafe { &mut *ctx };
            let new_control = canonical_x87_control_word(c.runtime.exit.arg0 as u16);
            c.fp_control = new_control;
            c.fp_status = x87_synthesized_status_word(c.fp_status, c.fp_control, c.x87_top);
        }
        x87_sub::FSQRT_SOFT => {
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_invalid_result(ctx, 0, 0) };
                return;
            }
            let fcw = unsafe { (*ctx).guest.fp_control };
            let result = if let Some((signif, signexp)) = unsafe { x87_precise_st0(ctx) } {
                x87_softfloat::fsqrt_ext80(signif, signexp, fcw)
            } else {
                let bits = unsafe { (*ctx).guest.x87_stack[(*ctx).guest.x87_top as usize] };
                x87_softfloat::fsqrt_f64(bits, fcw)
            };
            unsafe { x87_write_st(ctx, 0, f64::from_bits(result.value)) };
            if result.precise_valid != 0 {
                unsafe { x87_set_precise_st0(ctx, result.precise_signif, result.precise_signexp) };
            }
            unsafe {
                x87_apply_softfloat_status(
                    ctx,
                    result.exception_flags,
                    result.c1 != 0,
                    result.denormal_input != 0,
                );
            }
        }
        x87_sub::FRNDINT_SOFT => {
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_invalid_result(ctx, 0, 0) };
                return;
            }
            let fcw = unsafe { (*ctx).guest.fp_control };
            let result = if let Some((signif, signexp)) = unsafe { x87_precise_st0(ctx) } {
                x87_softfloat::frndint_ext80(signif, signexp, fcw)
            } else {
                let bits = unsafe { (*ctx).guest.x87_stack[(*ctx).guest.x87_top as usize] };
                x87_softfloat::frndint_f64(bits, fcw)
            };
            unsafe { x87_write_st(ctx, 0, f64::from_bits(result.value)) };
            if result.precise_valid != 0 {
                unsafe { x87_set_precise_st0(ctx, result.precise_signif, result.precise_signexp) };
            }
            unsafe {
                x87_apply_softfloat_status(
                    ctx,
                    result.exception_flags,
                    result.c1 != 0,
                    result.denormal_input != 0,
                );
            }
        }
        x87_sub::PRECISE_COPY => {
            let arg = unsafe { (*ctx).runtime.exit.arg1 };
            let src = (arg & 0xFF) as u8;
            let dst = ((arg >> 8) & 0xFF) as u8;
            unsafe { x87_copy_precise(ctx, src, dst) };
        }
        x87_sub::PRECISE_SWAP => {
            let arg = unsafe { (*ctx).runtime.exit.arg1 };
            let lhs = (arg & 0xFF) as u8;
            let rhs = ((arg >> 8) & 0xFF) as u8;
            unsafe { x87_swap_precise(ctx, lhs, rhs) };
        }
        x87_sub::FIST_STORE_SOFT => {
            let addr = unsafe { (*ctx).runtime.exit.arg0 } as *mut u8;
            let arg = unsafe { (*ctx).runtime.exit.arg1 };
            let width = (arg & 0xFF) as u8;
            let pop = (arg & x87_store_arg::POP) != 0;
            let truncate = (arg & x87_store_arg::TRUNCATE) != 0;
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_raise_invalid_stack_fault(ctx) };
                unsafe { x87_store_int_indefinite(addr, width) };
                if pop {
                    unsafe { x87_pop(ctx) };
                }
                return;
            }
            let fcw = unsafe { (*ctx).guest.fp_control };
            let result = if let Some((signif, signexp)) = unsafe { x87_precise_st0(ctx) } {
                x87_softfloat::fist_ext80(signif, signexp, fcw, width, truncate)
            } else {
                let bits = unsafe { (*ctx).guest.x87_stack[(*ctx).guest.x87_top as usize] };
                x87_softfloat::fist_f64(bits, fcw, width, truncate)
            };

            match width as u64 {
                x87_store_arg::WIDTH_16 => unsafe {
                    write_le16(addr, result.value as u16);
                },
                x87_store_arg::WIDTH_32 => unsafe {
                    write_le32(addr, result.value as u32);
                },
                x87_store_arg::WIDTH_64 => unsafe {
                    write_le64(addr, result.value);
                },
                _ => {}
            }

            unsafe {
                x87_apply_softfloat_status(
                    ctx,
                    result.exception_flags,
                    result.c1 != 0,
                    result.denormal_input != 0,
                );
            }
            if pop {
                unsafe { x87_pop(ctx) };
            }
        }
        x87_sub::FST_STORE_M64_SOFT | x87_sub::FSTP_STORE_M64_SOFT => {
            let addr = unsafe { (*ctx).runtime.exit.arg0 } as *mut u8;
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_raise_invalid_stack_fault(ctx) };
                unsafe { x87_store_f64_indefinite(addr) };
                if sub == x87_sub::FSTP_STORE_M64_SOFT {
                    unsafe { x87_pop(ctx) };
                }
                return;
            }
            let fcw = unsafe { (*ctx).guest.fp_control };
            if let Some((signif, signexp)) = unsafe { x87_precise_st0(ctx) } {
                let result = x87_softfloat::store_f64_from_ext80(signif, signexp, fcw);
                unsafe { write_le64(addr, result.value) };
                unsafe {
                    x87_apply_softfloat_status(
                        ctx,
                        result.exception_flags,
                        result.c1 != 0,
                        result.denormal_input != 0,
                    );
                }
            } else {
                let bits = unsafe { (*ctx).guest.x87_stack[(*ctx).guest.x87_top as usize] };
                unsafe { write_le64(addr, bits) };
                unsafe { x87_clear_c1(ctx) };
            }
            if sub == x87_sub::FSTP_STORE_M64_SOFT {
                unsafe { x87_pop(ctx) };
            }
        }
        x87_sub::FILD_M64_SOFT => {
            let bits = unsafe { (*ctx).runtime.exit.arg0 };
            let next = unsafe { (*ctx).guest.x87_top.wrapping_sub(1) & 7 };
            if unsafe { ((*ctx).guest.x87_tag_abridged >> next) & 1 != 0 } {
                let c = unsafe { &mut *ctx };
                c.x87_top = next;
                c.fp_status = (c.fp_status & 0xC7FF) | ((u16::from(next)) << 11);
                unsafe { x87_invalid_push_result_st0(ctx) };
                return;
            }
            let fcw = unsafe { (*ctx).guest.fp_control };
            let result = x87_softfloat::load_i64_to_f64(bits, fcw);
            unsafe { x87_push(ctx, f64::from_bits(result.value)) };
            if result.precise_valid != 0 {
                unsafe { x87_set_precise_st0(ctx, result.precise_signif, result.precise_signexp) };
            }
            unsafe { x87_clear_c1(ctx) };
        }
        x87_sub::FST_STORE_M32_SOFT | x87_sub::FSTP_STORE_M32_SOFT => {
            let addr = unsafe { (*ctx).runtime.exit.arg0 } as *mut u8;
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_raise_invalid_stack_fault(ctx) };
                unsafe { x87_store_f32_indefinite(addr) };
                if sub == x87_sub::FSTP_STORE_M32_SOFT {
                    unsafe { x87_pop(ctx) };
                }
                return;
            }
            let fcw = unsafe { (*ctx).guest.fp_control };
            let result = if let Some((signif, signexp)) = unsafe { x87_precise_st0(ctx) } {
                x87_softfloat::store_f32_from_ext80(signif, signexp, fcw)
            } else {
                let bits = unsafe { (*ctx).guest.x87_stack[(*ctx).guest.x87_top as usize] };
                x87_softfloat::store_f32_from_f64(bits, fcw)
            };
            unsafe { write_le32(addr, result.value as u32) };
            unsafe {
                x87_apply_softfloat_status(
                    ctx,
                    result.exception_flags,
                    result.c1 != 0,
                    result.denormal_input != 0,
                );
            }
            if sub == x87_sub::FSTP_STORE_M32_SOFT {
                unsafe { x87_pop(ctx) };
            }
        }
        x87_sub::INVALID_RESULT_ST0 => {
            let pop_count = ((unsafe { (*ctx).runtime.exit.arg1 } & x87_invalid_arg::POP_MASK)
                >> x87_invalid_arg::POP_SHIFT) as u8;
            unsafe { x87_invalid_result(ctx, 0, pop_count) };
        }
        x87_sub::INVALID_RESULT_STI => {
            let arg = unsafe { (*ctx).runtime.exit.arg1 };
            let index = (arg & x87_invalid_arg::INDEX_MASK) as u8;
            let pop_count = ((arg & x87_invalid_arg::POP_MASK) >> x87_invalid_arg::POP_SHIFT) as u8;
            unsafe { x87_invalid_result(ctx, index, pop_count) };
        }
        x87_sub::INVALID_COMPARE_SW => {
            let pop_count = ((unsafe { (*ctx).runtime.exit.arg1 } & x87_invalid_arg::POP_MASK)
                >> x87_invalid_arg::POP_SHIFT) as u8;
            unsafe { x87_invalid_compare_sw(ctx, pop_count) };
        }
        x87_sub::INVALID_COMPAREI => {
            let pop_count = ((unsafe { (*ctx).runtime.exit.arg1 } & x87_invalid_arg::POP_MASK)
                >> x87_invalid_arg::POP_SHIFT) as u8;
            unsafe { x87_invalid_comparei(ctx, pop_count) };
        }
        x87_sub::FXCH_INVALID => {
            let index = (unsafe { (*ctx).runtime.exit.arg1 } & x87_invalid_arg::INDEX_MASK) as u8;
            unsafe { x87_fxch_invalid(ctx, index) };
        }
        x87_sub::INVALID_PUSH_RESULT_ST0 => {
            unsafe { x87_invalid_push_result_st0(ctx) };
        }
        x87_sub::INVALID_FLD_STI_EMPTY_RESULT_ST0 => unsafe {
            x87_invalid_fld_sti_empty_result_st0(ctx)
        },
        x87_sub::FLDENV | x87_sub::FLDENV16 => {
            let addr = unsafe { (*ctx).runtime.exit.arg0 } as *const u8;
            let c = unsafe { &mut *ctx };
            let stride = if sub == x87_sub::FLDENV { 4usize } else { 2 };
            c.fp_control = canonical_x87_control_word(unsafe { read_le16(addr) });
            let mut raw_status = unsafe { read_le16(addr.add(stride)) };
            if (raw_status & 0x007F) != 0 {
                raw_status |= 0x8000;
            }
            let tw16 = unsafe { read_le16(addr.add(stride * 2)) };
            let mut abr = 0u8;
            for i in 0..8u8 {
                if ((tw16 >> (i * 2)) & 3) != 3 {
                    abr |= 1 << i;
                }
            }
            c.x87_tag_abridged = abr;
            c.x87_top = ((raw_status >> 11) & 7) as u8;
            c.fp_status = x87_synthesized_status_word(raw_status, c.fp_control, c.x87_top);
            c.x87_precise_valid = 0;
        }
        x87_sub::FNSTENV | x87_sub::FNSTENV16 => {
            let addr = unsafe { (*ctx).runtime.exit.arg0 } as *mut u8;
            let c = unsafe { &mut *ctx };
            let is32 = sub == x87_sub::FNSTENV;
            let stride = if is32 { 4usize } else { 2 };
            let total = if is32 { 28usize } else { 14 };
            for i in 0..total {
                unsafe { *addr.add(i) = 0 };
            }
            if is32 {
                for &idx in &[2usize, 3, 6, 7, 10, 11, 26, 27] {
                    unsafe { *addr.add(idx) = 0xFF };
                }
            }
            unsafe { write_le16(addr, c.fp_control) };
            let sw = x87_synthesized_status_word(c.fp_status, c.fp_control, c.x87_top);
            unsafe { write_le16(addr.add(stride), sw) };
            let mut tw16 = 0u16;
            for i in 0..8u8 {
                if (c.x87_tag_abridged >> i) & 1 == 0 {
                    tw16 |= 3 << (i * 2);
                }
            }
            unsafe { write_le16(addr.add(stride * 2), tw16) };
            c.fp_control = canonical_x87_control_word(c.fp_control | 0x003F);
        }
        x87_sub::FRSTOR | x87_sub::FRSTOR16 => {
            let addr = unsafe { (*ctx).runtime.exit.arg0 } as *const u8;
            let is32 = sub == x87_sub::FRSTOR;
            let env_size = if is32 { 28usize } else { 14 };
            let stride = if is32 { 4usize } else { 2 };
            let c = unsafe { &mut *ctx };
            c.fp_control = canonical_x87_control_word(unsafe { read_le16(addr) });
            let mut raw_status = unsafe { read_le16(addr.add(stride)) };
            if (raw_status & 0x007F) != 0 {
                raw_status |= 0x8000;
            }
            let tw16 = unsafe { read_le16(addr.add(stride * 2)) };
            let mut abr = 0u8;
            for i in 0..8u8 {
                if ((tw16 >> (i * 2)) & 3) != 3 {
                    abr |= 1 << i;
                }
            }
            c.x87_tag_abridged = abr;
            c.x87_top = ((raw_status >> 11) & 7) as u8;
            c.fp_status = x87_synthesized_status_word(raw_status, c.fp_control, c.x87_top);
            c.x87_precise_valid = 0;
            let st_base = unsafe { addr.add(env_size) };
            for i in 0..8usize {
                let slot = (c.x87_top.wrapping_add(i as u8) & 7) as usize;
                let src = unsafe { st_base.add(i * 10) };
                c.x87_stack[slot] = unsafe { ld80_to_f64_bits(src) };
                if ((c.x87_tag_abridged >> slot) & 1) != 0 {
                    let (signif, signexp) = unsafe { ld80_parts(src) };
                    c.x87_precise_signif[slot] = signif;
                    c.x87_precise_signexp[slot] = signexp;
                    c.x87_precise_valid |= 1 << slot;
                }
            }
        }
        x87_sub::FNSAVE | x87_sub::FNSAVE16 => {
            let addr = unsafe { (*ctx).runtime.exit.arg0 } as *mut u8;
            let is32 = sub == x87_sub::FNSAVE;
            let env_size = if is32 { 28usize } else { 14 };
            let total = env_size + 80;
            for i in 0..total {
                unsafe { *addr.add(i) = 0 };
            }
            if is32 {
                for &idx in &[2usize, 3, 6, 7, 10, 11, 26, 27] {
                    unsafe { *addr.add(idx) = 0xFF };
                }
            }
            let c = unsafe { &mut *ctx };
            let stride = if is32 { 4usize } else { 2 };
            unsafe { write_le16(addr, c.fp_control) };
            let sw = x87_synthesized_status_word(c.fp_status, c.fp_control, c.x87_top);
            unsafe { write_le16(addr.add(stride), sw) };
            let mut tw16 = 0u16;
            for i in 0..8u8 {
                if (c.x87_tag_abridged >> i) & 1 == 0 {
                    tw16 |= 3 << (i * 2);
                }
            }
            unsafe { write_le16(addr.add(stride * 2), tw16) };
            let st_base = unsafe { addr.add(env_size) };
            for i in 0..8usize {
                let slot = (c.x87_top.wrapping_add(i as u8) & 7) as usize;
                let dst = unsafe { st_base.add(i * 10) };
                if ((c.x87_precise_valid >> slot) & 1) != 0 {
                    unsafe {
                        write_st80_parts(
                            c.x87_precise_signif[slot],
                            c.x87_precise_signexp[slot],
                            dst,
                        )
                    };
                } else {
                    let val = f64::from_bits(c.x87_stack[slot]);
                    unsafe { f64_to_st80(val, dst) };
                }
            }
            c.fp_control = 0x037F;
            c.fp_status = 0;
            c.x87_top = 0;
            c.x87_tag_abridged = 0;
            c.x87_precise_valid = 0;
            unsafe { x87_sync_status_top(ctx) };
        }
        _ => {}
    }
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

const XSTATE_X87: u64 = 1 << 0;
const XSTATE_SSE: u64 = 1 << 1;
const XSTATE_AVX: u64 = 1 << 2;
const XSTATE_SUPPORTED: u64 = XSTATE_X87 | XSTATE_SSE | XSTATE_AVX;
const XCOMP_BV_COMPACTION: u64 = 1 << 63;
pub const XSAVE_AREA_ALIGNMENT: u64 = 64;
const XSAVE_XSTATE_BV_OFFSET: usize = 0x200;
const XSAVE_XCOMP_BV_OFFSET: usize = 0x208;
const XSAVE_HEADER_SIZE: usize = 0x40;
const XSAVE_YMM_HI_OFFSET: usize = 0x240;
const FXSAVE_FCW_OFFSET: usize = 0x00;
const FXSAVE_FSW_OFFSET: usize = 0x02;
const FXSAVE_RESERVED0_OFFSET: usize = 0x05;
const FXSAVE_FOP_OFFSET: usize = 0x06;
const FXSAVE_FIP_OFFSET: usize = 0x08;
const FXSAVE_FDP_OFFSET: usize = 0x10;
const FXSAVE_MXCSR_OFFSET_USIZE: usize = 0x18;
const FXSAVE_MXCSR_MASK_OFFSET_USIZE: usize = 0x1c;
const FXSAVE_XMM_OFFSET: usize = 0xa0;
const FXSAVE_MXCSR_MASK_VALUE: u32 = 0x0000_ffff;
const MXCSR_GUEST_VISIBLE_MASK_VALUE: u32 = 0x0000_ffff;

#[inline]
unsafe fn clear_bytes(ptr: *mut u8, len: usize) {
    for idx in 0..len {
        unsafe { *ptr.add(idx) = 0 };
    }
}

#[inline]
unsafe fn copy_16_from_ptr(dst: &mut [u8; 16], src: *const u8) {
    for (idx, byte) in dst.iter_mut().enumerate() {
        *byte = unsafe { *src.add(idx) };
    }
}

#[inline]
unsafe fn copy_16_to_ptr(dst: *mut u8, src: &[u8; 16]) {
    for (idx, byte) in src.iter().copied().enumerate() {
        unsafe { *dst.add(idx) = byte };
    }
}

#[inline]
fn request_xstate_mask(ctx: &GuestContext) -> u64 {
    ctx.gpr[Gpr::Rax.index()] | (ctx.gpr[Gpr::Rdx.index()] << 32)
}

fn xstate_in_use(ctx: &GuestContext) -> u64 {
    let mut in_use = 0;
    if ctx.fp_control != 0x037f
        || ctx.fp_status != 0
        || ctx.x87_top != 0
        || ctx.x87_tag_abridged != 0
    {
        in_use |= XSTATE_X87;
    }
    if ctx.mxcsr != 0x1f80 || ctx.xmm.iter().flatten().any(|&byte| byte != 0) {
        in_use |= XSTATE_SSE;
    }
    if ctx.ymm_hi.iter().flatten().any(|&byte| byte != 0) {
        in_use |= XSTATE_AVX;
    }
    in_use
}

#[derive(Copy, Clone)]
pub struct XstateRestore {
    requested: u64,
    present: u64,
}

impl XstateRestore {
    #[must_use]
    pub const fn restores_x87(self) -> bool {
        self.requested & self.present & XSTATE_X87 != 0
    }

    #[must_use]
    pub const fn restores_sse(self) -> bool {
        self.requested & self.present & XSTATE_SSE != 0
    }

    #[must_use]
    pub const fn restores_avx(self) -> bool {
        self.requested & self.present & XSTATE_AVX != 0
    }

    #[must_use]
    pub const fn restores_mxcsr(self) -> bool {
        self.requested & (XSTATE_SSE | XSTATE_AVX) != 0
            && self.present & (XSTATE_SSE | XSTATE_AVX) != 0
    }
}

#[must_use]
pub fn xrstor_components(ctx: &GuestContext, xstate_bv: u64) -> XstateRestore {
    XstateRestore {
        requested: request_xstate_mask(ctx) & XSTATE_SUPPORTED,
        present: xstate_bv,
    }
}

#[must_use]
fn xrstor_selection(ctx: &GuestContext, xstate_bv: u64, xcomp_bv: u64) -> Option<XstateRestore> {
    if xcomp_bv & XCOMP_BV_COMPACTION != 0 {
        let compact_mask = xcomp_bv & !XCOMP_BV_COMPACTION;
        if compact_mask & !XSTATE_SUPPORTED != 0 || xstate_bv & !compact_mask != 0 {
            return None;
        }
        return Some(xrstor_components(ctx, xstate_bv));
    }
    if xstate_bv & !XSTATE_SUPPORTED != 0 || xcomp_bv != 0 {
        return None;
    }
    Some(xrstor_components(ctx, xstate_bv))
}

#[must_use]
#[inline]
pub fn xsave_area_size(ctx: &GuestContext) -> u64 {
    if request_xstate_mask(ctx) & XSTATE_AVX != 0 {
        0x340
    } else {
        0x240
    }
}

#[inline]
fn set_gp_fault(ctx: &mut GuestContext) {
    ctx.runtime.fault = SynchronousFault::exception(TrapVector::Gp);
}

unsafe fn save_x87_legacy(ctx: *mut GuestContext, area: *mut u8) {
    let c = unsafe { &mut *ctx };
    unsafe {
        write_le16(area.add(FXSAVE_FCW_OFFSET), c.fp_control);
        write_le16(area.add(FXSAVE_FSW_OFFSET), c.fp_status);
        *area.add(FXSAVE_RESERVED0_OFFSET) = 0;
        write_le16(area.add(FXSAVE_FOP_OFFSET), 0);
        write_le64(area.add(FXSAVE_FIP_OFFSET), 0);
        write_le64(area.add(FXSAVE_FDP_OFFSET), 0);
        cross86_x87_fxsave_legacy(ctx, area as u64);
    }
}

unsafe fn save_sse_legacy(ctx: &GuestContext, area: *mut u8) {
    unsafe { save_sse_legacy_count(ctx, area, 16) };
}

unsafe fn save_sse_legacy_count(ctx: &GuestContext, area: *mut u8, register_count: usize) {
    debug_assert!(matches!(register_count, 8 | 16));
    unsafe {
        save_mxcsr(ctx, area);
        for slot in 0..register_count {
            copy_16_to_ptr(area.add(FXSAVE_XMM_OFFSET + slot * 16), &ctx.xmm[slot]);
        }
    }
}

unsafe fn save_mxcsr(ctx: &GuestContext, area: *mut u8) {
    unsafe {
        write_le32(
            area.add(FXSAVE_MXCSR_OFFSET_USIZE),
            ctx.mxcsr & MXCSR_GUEST_VISIBLE_MASK_VALUE,
        );
        write_le32(
            area.add(FXSAVE_MXCSR_MASK_OFFSET_USIZE),
            FXSAVE_MXCSR_MASK_VALUE,
        );
    }
}

unsafe fn save_avx_state(ctx: &GuestContext, area: *mut u8) {
    for slot in 0..16usize {
        unsafe { copy_16_to_ptr(area.add(XSAVE_YMM_HI_OFFSET + slot * 16), &ctx.ymm_hi[slot]) };
    }
}

fn default_x87_state(ctx: &mut GuestContext) {
    ctx.fp_control = 0x037f;
    ctx.fp_status = 0;
    ctx.x87_top = 0;
    ctx.x87_tag_abridged = 0;
    ctx.x87_precise_valid = 0;
    ctx.x87_stack = [0; 8];
    ctx.x87_precise_signexp = [0; 8];
    ctx.x87_precise_signif = [0; 8];
}

fn default_sse_state(ctx: &mut GuestContext) {
    ctx.xmm = [[0; 16]; 16];
}

fn default_avx_state(ctx: &mut GuestContext) {
    ctx.ymm_hi = [[0; 16]; 16];
}

unsafe fn restore_x87_legacy(ctx: *mut GuestContext, area: *const u8) {
    let c = unsafe { &mut *ctx };
    c.fp_control = canonical_x87_control_word(unsafe { read_le16(area.add(FXSAVE_FCW_OFFSET)) });
    c.fp_status = unsafe { read_le16(area.add(FXSAVE_FSW_OFFSET)) } & 0x7f7f;
    unsafe { cross86_x87_fxrstor_legacy(ctx, area as u64) };
}

unsafe fn restore_sse_state(ctx: &mut GuestContext, area: *const u8) {
    unsafe { restore_sse_state_count(ctx, area, 16) };
}

unsafe fn restore_sse_state_count(ctx: &mut GuestContext, area: *const u8, register_count: usize) {
    debug_assert!(matches!(register_count, 8 | 16));
    for slot in 0..register_count {
        unsafe { copy_16_from_ptr(&mut ctx.xmm[slot], area.add(FXSAVE_XMM_OFFSET + slot * 16)) };
    }
}

unsafe fn restore_avx_state(ctx: &mut GuestContext, area: *const u8) {
    for slot in 0..16usize {
        unsafe {
            copy_16_from_ptr(
                &mut ctx.ymm_hi[slot],
                area.add(XSAVE_YMM_HI_OFFSET + slot * 16),
            )
        };
    }
}

/// Serialize x87 state into the legacy FXSAVE area at `addr`.
///
/// Stores the abridged FTW byte and the 8 logical `ST(0)..ST(7)` x87 register
/// slots as 80-bit temporaries, preserving the trailing 6 bytes in each
/// 16-byte slot.
///
/// # Safety
///
/// `ctx` must be valid and `addr` must point to a writable 512-byte FXSAVE area.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_x87_fxsave_legacy(ctx: *mut GuestContext, addr: u64) {
    let c = unsafe { &mut *ctx };
    let area = addr as *mut u8;

    for logical in 0..8usize {
        let physical = c.x87_top.wrapping_add(logical as u8) & 7;
        let dst = unsafe { area.add(0x20 + logical * 16) };
        for j in 10..16usize {
            unsafe { *dst.add(j) = 0 };
        }
        if ((c.x87_tag_abridged >> physical) & 1) != 0 {
            let physical = physical as usize;
            if ((c.x87_precise_valid >> physical) & 1) != 0 {
                unsafe {
                    write_st80_parts(
                        c.x87_precise_signif[physical],
                        c.x87_precise_signexp[physical],
                        dst,
                    )
                };
            } else {
                let val = f64::from_bits(c.x87_stack[physical]);
                unsafe { f64_to_st80(val, dst) };
            }
        } else {
            for j in 0..10usize {
                unsafe { *dst.add(j) = 0 };
            }
        }
    }

    unsafe { *area.add(0x04) = c.x87_tag_abridged };
}

/// Restore x87 state from the legacy FXSAVE area at `addr`.
///
/// Interprets FTW in physical-slot order and ST/MM payloads in logical
/// `ST(0)..ST(7)` order, rebuilding the ring-stack metadata in `GuestContext`.
///
/// # Safety
///
/// `ctx` must be valid and `addr` must point to a readable 512-byte FXSAVE area.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_x87_fxrstor_legacy(ctx: *mut GuestContext, addr: u64) {
    let c = unsafe { &mut *ctx };
    let area = addr as *const u8;
    let top = ((c.fp_status >> 11) & 7) as u8;
    let ftw = unsafe { *area.add(0x04) };

    c.fp_control = canonical_x87_control_word(c.fp_control);
    c.x87_top = top;
    c.x87_tag_abridged = ftw;
    c.x87_precise_valid = 0;
    for slot in &mut c.x87_stack {
        *slot = 0;
    }

    for logical in 0..8usize {
        let physical = top.wrapping_add(logical as u8) & 7;
        if ((ftw >> physical) & 1) != 0 {
            let src = unsafe { area.add(0x20 + logical * 16) };
            let physical = physical as usize;
            c.x87_stack[physical] = unsafe { ld80_to_f64_bits(src) };
            let (signif, signexp) = unsafe { ld80_parts(src) };
            c.x87_precise_signif[physical] = signif;
            c.x87_precise_signexp[physical] = signexp;
            c.x87_precise_valid |= 1 << physical;
        }
    }

    c.fp_status = (c.fp_status & 0xC7FF) | ((top as u16) << 11);
}

/// Serialize the supported standard XSAVE components (x87, SSE, AVX) into
/// `addr`. XSAVEOPT uses the same implementation; skipping clean components is
/// an optimization, not a guest-visible semantic requirement for cross86.
///
/// # Safety
///
/// `ctx` must be valid and `addr` must point to a writable 64-byte aligned
/// XSAVE area large enough for CPUID.0Dh.EBX (0x340 when AVX is exposed).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_xsave(ctx: *mut GuestContext, addr: u64) {
    unsafe { save_xstate(ctx, addr, false) };
}

/// Serialize the supported standard XSAVE components using the compacted
/// XSAVEC header (`XCOMP_BV[63] = 1`).
///
/// # Safety
///
/// Same requirements as [`cross86_xsave`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_xsavec(ctx: *mut GuestContext, addr: u64) {
    unsafe { save_xstate(ctx, addr, true) };
}

unsafe fn save_xstate(ctx: *mut GuestContext, addr: u64, compact: bool) {
    let c = unsafe { &mut *ctx };
    let requested = request_xstate_mask(c) & XSTATE_SUPPORTED;
    let area = addr as *mut u8;
    let present = requested & xstate_in_use(c);
    let saved = if compact { present } else { requested };

    if (saved & XSTATE_X87) != 0 {
        unsafe { save_x87_legacy(ctx, area) };
    }
    if (saved & XSTATE_SSE) != 0 {
        unsafe { save_sse_legacy(c, area) };
    } else if (saved & XSTATE_AVX) != 0 {
        unsafe { save_mxcsr(c, area) };
    }
    if (saved & XSTATE_AVX) != 0 {
        unsafe { save_avx_state(c, area) };
    }

    write_xsave_header(area, requested, present, compact);
}

fn write_xsave_header(area: *mut u8, requested: u64, present: u64, compact: bool) {
    unsafe {
        if compact {
            clear_bytes(area.add(XSAVE_XSTATE_BV_OFFSET), XSAVE_HEADER_SIZE);
            write_le64(area.add(XSAVE_XSTATE_BV_OFFSET), present);
            write_le64(
                area.add(XSAVE_XCOMP_BV_OFFSET),
                XCOMP_BV_COMPACTION | requested,
            );
        } else {
            let previous = read_le64(area.add(XSAVE_XSTATE_BV_OFFSET));
            write_le64(
                area.add(XSAVE_XSTATE_BV_OFFSET),
                (previous & !requested) | present,
            );
        }
    }
}

/// Store the legacy 512-byte FXSAVE image.
///
/// # Safety
///
/// `ctx` must be valid and `addr` must point to a writable, 16-byte aligned
/// 512-byte area. `xmm_count` must be 8 for 32-bit mode or 16 for 64-bit mode.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_fxsave(ctx: *mut GuestContext, addr: u64, xmm_count: u64) {
    let register_count = usize::try_from(xmm_count)
        .ok()
        .filter(|count| matches!(count, 8 | 16))
        .unwrap_or(16);
    let area = addr as *mut u8;
    unsafe {
        save_x87_legacy(ctx, area);
        save_sse_legacy_count(&*ctx, area, register_count);
    }
}

/// Restore the legacy x87/SSE state from a 512-byte FXRSTOR image.
///
/// # Safety
///
/// `ctx` must be valid and `addr` must point to a readable, 16-byte aligned
/// 512-byte area. `xmm_count` must be 8 for 32-bit mode or 16 for 64-bit mode.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_fxrstor(ctx: *mut GuestContext, addr: u64, xmm_count: u64) {
    let register_count = usize::try_from(xmm_count)
        .ok()
        .filter(|count| matches!(count, 8 | 16))
        .unwrap_or(16);
    let c = unsafe { &mut *ctx };
    let area = addr as *const u8;
    let mxcsr = unsafe { read_le32(area.add(FXSAVE_MXCSR_OFFSET_USIZE)) };
    if (mxcsr & !MXCSR_GUEST_VISIBLE_MASK_VALUE) != 0 {
        set_gp_fault(c);
        return;
    }

    unsafe {
        restore_x87_legacy(ctx, area);
        restore_sse_state_count(c, area, register_count);
    }
    c.set_mxcsr(mxcsr & MXCSR_GUEST_VISIBLE_MASK_VALUE);
}

/// Save one legacy x87/SSE state image to an already validated host address.
///
/// # Safety
///
/// `ctx` must be valid and `addr` must point to a writable area large enough
/// for `format`. FX images must be 16-byte aligned. `xmm_count` must be 8 or 16.
pub unsafe fn save_legacy_state(
    ctx: *mut GuestContext,
    addr: u64,
    format: LegacyStateFormat,
    xmm_count: u64,
) {
    match format {
        LegacyStateFormat::Fx => unsafe { cross86_fxsave(ctx, addr, xmm_count) },
        LegacyStateFormat::X87Word | LegacyStateFormat::X87Dword => {
            let operation = match format {
                LegacyStateFormat::X87Word => x87_sub::FNSAVE16,
                LegacyStateFormat::X87Dword => x87_sub::FNSAVE,
                LegacyStateFormat::Fx => unreachable!(),
            };
            let continuation = unsafe { (*ctx).runtime.exit.arg0 };
            unsafe {
                (*ctx).runtime.exit.arg0 = addr;
                cross86_x87_op(ctx, operation);
                (*ctx).runtime.exit.arg0 = continuation;
            }
        }
    }
}

/// Restore one legacy x87/SSE state image from an already validated host address.
///
/// # Safety
///
/// `ctx` must be valid and `addr` must point to a readable area large enough
/// for `format`. FX images must be 16-byte aligned. `xmm_count` must be 8 or 16.
pub unsafe fn restore_legacy_state(
    ctx: *mut GuestContext,
    addr: u64,
    format: LegacyStateFormat,
    xmm_count: u64,
) {
    match format {
        LegacyStateFormat::Fx => unsafe { cross86_fxrstor(ctx, addr, xmm_count) },
        LegacyStateFormat::X87Word | LegacyStateFormat::X87Dword => {
            let operation = match format {
                LegacyStateFormat::X87Word => x87_sub::FRSTOR16,
                LegacyStateFormat::X87Dword => x87_sub::FRSTOR,
                LegacyStateFormat::Fx => unreachable!(),
            };
            let continuation = unsafe { (*ctx).runtime.exit.arg0 };
            unsafe {
                (*ctx).runtime.exit.arg0 = addr;
                cross86_x87_op(ctx, operation);
                (*ctx).runtime.exit.arg0 = continuation;
            }
        }
    }
}

/// Restore the supported standard XSAVE components (x87, SSE, AVX) from
/// `addr`. Components requested by RDX:RAX but absent from XSTATE_BV are reset
/// to their architectural initial state, matching XRSTOR semantics.
///
/// # Safety
///
/// `ctx` must be valid and `addr` must point to a readable 64-byte aligned
/// XSAVE area large enough for CPUID.0Dh.EBX (0x340 when AVX is exposed).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_xrstor(ctx: *mut GuestContext, addr: u64) {
    let c = unsafe { &mut *ctx };

    let area = addr as *const u8;
    let xstate_bv = unsafe { read_le64(area.add(XSAVE_XSTATE_BV_OFFSET)) };
    let xcomp_bv = unsafe { read_le64(area.add(XSAVE_XCOMP_BV_OFFSET)) };
    let Some(selection) = xrstor_selection(c, xstate_bv, xcomp_bv) else {
        set_gp_fault(c);
        return;
    };

    if selection.restores_mxcsr() {
        let mxcsr = unsafe { read_le32(area.add(FXSAVE_MXCSR_OFFSET_USIZE)) };
        if (mxcsr & !MXCSR_GUEST_VISIBLE_MASK_VALUE) != 0 {
            set_gp_fault(c);
            return;
        }
    }

    if selection.requested & XSTATE_X87 != 0 {
        if selection.restores_x87() {
            unsafe { restore_x87_legacy(ctx, area) };
        } else {
            default_x87_state(c);
        }
    }

    if selection.requested & XSTATE_SSE != 0 {
        if selection.restores_sse() {
            unsafe { restore_sse_state(c, area) };
        } else {
            default_sse_state(c);
        }
    }

    if selection.requested & XSTATE_AVX != 0 {
        if selection.restores_avx() {
            unsafe { restore_avx_state(c, area) };
        } else {
            default_avx_state(c);
        }
    }

    if selection.restores_mxcsr() {
        let mxcsr = unsafe { read_le32(area.add(FXSAVE_MXCSR_OFFSET_USIZE)) }
            & MXCSR_GUEST_VISIBLE_MASK_VALUE;
        c.set_mxcsr(mxcsr);
    }
}

#[inline]
unsafe fn ld80_parts(ptr: *const u8) -> (u64, u16) {
    let mut buf = [0u8; 10];
    for (i, byte) in buf.iter_mut().enumerate() {
        *byte = unsafe { *ptr.add(i) };
    }
    let signexp = u16::from_le_bytes([buf[8], buf[9]]);
    let signif = u64::from_le_bytes([
        buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
    ]);
    (signif, signexp)
}

#[inline]
unsafe fn write_st80_parts(signif: u64, signexp: u16, ptr: *mut u8) {
    let signif_bytes = signif.to_le_bytes();
    for (i, byte) in signif_bytes.iter().enumerate() {
        unsafe { *ptr.add(i) = *byte };
    }
    unsafe { *ptr.add(8) = (signexp & 0xFF) as u8 };
    unsafe { *ptr.add(9) = (signexp >> 8) as u8 };
}

/// Convert 80-bit x87 extended precision (10 bytes, little-endian) to f64.
///
/// The diffuzz/reference protocol observes x87 payloads as rounded f64 bit
/// patterns, so this conversion intentionally uses canonical round-to-nearest.
#[inline]
unsafe fn ld80_to_f64_bits(ptr: *const u8) -> u64 {
    let (signif, signexp) = unsafe { ld80_parts(ptr) };
    let exp = signexp & 0x7FFF;
    let integer_bit = (signif >> 63) & 1;
    if exp != 0 && integer_bit == 0 {
        return X87_F64_INDEFINITE_BITS;
    }
    x87_softfloat::store_f64_from_ext80(signif, signexp, X87_CANONICAL_FCW).value
}

/// Convert f64 to 80-bit x87 extended precision (10 bytes, little-endian).
#[inline]
unsafe fn f64_to_st80(val: f64, ptr: *mut u8) {
    let bits = val.to_bits();
    let sign = (bits >> 63) as u8;
    let exp11 = ((bits >> 52) & 0x7FF) as u16;
    let frac52 = bits & 0x000F_FFFF_FFFF_FFFF;

    let (exp16, mantissa) = if exp11 == 0x7FF {
        // Inf or NaN
        if frac52 == 0 {
            (0x7FFFu16, 0x8000_0000_0000_0000u64) // Inf
        } else {
            (0x7FFFu16, 0xC000_0000_0000_0000u64) // QNaN
        }
    } else if exp11 == 0 {
        // Zero or denormal
        (0u16, 0u64)
    } else {
        // Normal: rebias exponent, add explicit integer bit
        let exp80 = (exp11 as i32) - 1023 + 16383;
        let m = 0x8000_0000_0000_0000u64 | (frac52 << 11);
        (exp80 as u16, m)
    };

    let m_bytes = mantissa.to_le_bytes();
    for (i, &byte) in m_bytes.iter().enumerate() {
        unsafe { *ptr.add(i) = byte };
    }
    unsafe { *ptr.add(8) = (exp16 & 0xFF) as u8 };
    unsafe { *ptr.add(9) = ((exp16 >> 8) as u8) | (sign << 7) };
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
        assert_eq!(
            area.legacy[FXSAVE_XMM_OFFSET + 5 * 16..][..16],
            [0xa5; 16]
        );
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
