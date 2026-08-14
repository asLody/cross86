use crate::block::IntegerDivide;
use crate::context::{Gpr, GuestContext};
use crate::fault::{SynchronousFault, TrapVector};

/// Unsigned 128÷64 division helper used by generated slow paths.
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
        ctx.runtime.fault = SynchronousFault::exception(TrapVector::De);
        return;
    };

    write_result(ctx, rax, rdx, bits, mask, quotient, remainder);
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
    let dividend = sign_extend(dividend, dividend_bits);
    let divisor = sign_extend(u128::from(divisor), bits);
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

fn sign_extend(value: u128, bits: u32) -> i128 {
    let shift = 128 - bits;
    ((value << shift) as i128) >> shift
}

fn write_result(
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

/// Signed 128÷64 division helper used by generated slow paths.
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
