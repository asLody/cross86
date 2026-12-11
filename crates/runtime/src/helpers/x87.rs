use crate::context::GuestContext;
use crate::x87_softfloat;

use super::bytes::{
    read_u16 as read_le16, write_u16 as write_le16, write_u32 as write_le32,
    write_u64 as write_le64,
};
use super::ext80::{
    CANONICAL_CONTROL_WORD as X87_CANONICAL_FCW, F64_INDEFINITE_BITS as X87_F64_INDEFINITE_BITS,
    from_f64 as f64_to_st80, read_parts as ld80_parts, to_f64_bits as ld80_to_f64_bits,
    write_parts as write_st80_parts,
};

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
    pub const FRSTOR: u64 = 19; // 108-byte (28 env + 80 ST regs)
    pub const FNSAVE: u64 = 20; // 108-byte
    pub const FLDENV16: u64 = 21; // 14-byte (16-bit real mode)
    pub const FRSTOR16: u64 = 23; // 94-byte (14 env + 80 ST regs)
    pub const FNSAVE16: u64 = 24;
    pub const FSQRT_SOFT: u64 = 26;
    pub const FRNDINT_SOFT: u64 = 27;
    pub const FIST_STORE_SOFT: u64 = 28;
    pub const FST_STORE_M64_SOFT: u64 = 29;
    pub const FSTP_STORE_M64_SOFT: u64 = 30;
    pub const INVALID_RESULT_ST0: u64 = 31;
    pub const INVALID_RESULT_STI: u64 = 32;
    pub const FILD_M64_SOFT: u64 = 35;
    pub const FST_STORE_M32_SOFT: u64 = 36;
    pub const FSTP_STORE_M32_SOFT: u64 = 37;
    pub const FXCH_INVALID: u64 = 38;
    pub const INVALID_PUSH_RESULT_ST0: u64 = 39;
    pub const INVALID_FLD_STI_EMPTY_RESULT_ST0: u64 = 40;
    pub const EXT80_BINARY: u64 = 43;
    pub const EXT80_COMPARE: u64 = 44;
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
}

const X87_SW_IE: u16 = 1 << 0;
const X87_SW_DE: u16 = 1 << 1;
const X87_SW_ZE: u16 = 1 << 2;
const X87_SW_OE: u16 = 1 << 3;
const X87_SW_UE: u16 = 1 << 4;
pub(super) const X87_SW_PE: u16 = 1 << 5;
const X87_SW_SF: u16 = 1 << 6;
const X87_SW_C0: u16 = 1 << 8;
const X87_SW_C1: u16 = 1 << 9;
pub(super) const X87_SW_C2: u16 = 1 << 10;
const X87_SW_C3: u16 = 1 << 14;
const SOFTFLOAT_INEXACT: u8 = 1;
const SOFTFLOAT_UNDERFLOW: u8 = 2;
const SOFTFLOAT_OVERFLOW: u8 = 4;
const SOFTFLOAT_DIVIDE_BY_ZERO: u8 = 8;
const SOFTFLOAT_INVALID: u8 = 16;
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
    let g = unsafe { &(*ctx).guest };
    if ((g.x87_precise_valid >> slot) & 1) != 0 {
        f64::from_bits(x87_protocol_f64_from_ext80(
            g.x87_precise_signif[slot],
            g.x87_precise_signexp[slot],
        ))
    } else {
        f64::from_bits(g.x87_stack[slot])
    }
}

#[inline]
unsafe fn x87_read_ext80_slot(ctx: *const GuestContext, i: u8) -> (u64, u16, bool) {
    let slot = unsafe { x87_physical_slot(ctx, i) } as usize;
    let g = unsafe { &(*ctx).guest };
    if ((g.x87_precise_valid >> slot) & 1) != 0 {
        let sig = g.x87_precise_signif[slot];
        let se = g.x87_precise_signexp[slot];
        let denorm = (se & 0x7fff) == 0 && sig != 0;
        (sig, se, denorm)
    } else {
        let bits = g.x87_stack[slot];
        let denorm = ((bits >> 52) & 0x7ff) == 0 && (bits & 0x000f_ffff_ffff_ffff) != 0;
        let (sig, se) = x87_softfloat::f64_to_ext80_parts(bits);
        (sig, se, denorm)
    }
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
unsafe fn x87_clear_c2(ctx: *mut GuestContext) {
    let c = unsafe { &mut *ctx };
    c.fp_status &= !X87_SW_C2;
}

#[inline]
unsafe fn x87_set_c2(ctx: *mut GuestContext) {
    let c = unsafe { &mut *ctx };
    c.fp_status |= X87_SW_C2;
}

#[inline]
unsafe fn x87_raise_exception_flags(ctx: *mut GuestContext, flags: u16) {
    let c = unsafe { &mut *ctx };
    let status = c.fp_status | flags;
    c.fp_status = x87_synthesized_status_word(status, c.fp_control, c.x87_top);
}

#[inline]
unsafe fn x87_trig_out_of_range(ctx: *const GuestContext) -> bool {
    let top = unsafe { (*ctx).guest.x87_top };
    if let Some((signif, signexp)) = unsafe { x87_precise_slot(ctx, top) } {
        let exp = signexp & 0x7FFF;
        if exp < 0x7FFF && (signif >> 63) != 0 {
            return exp >= 0x3FFF + 63;
        }
        return false;
    }
    let v = unsafe { x87_read_st(ctx, 0) };
    v.is_finite() && v.abs() >= 9_223_372_036_854_775_808.0_f64
}

#[inline]
fn x87_f64_is_nan(bits: u64) -> bool {
    ((bits >> 52) & 0x7FF) == 0x7FF && (bits & 0x000F_FFFF_FFFF_FFFF) != 0
}

#[inline]
fn x87_f64_is_snan(bits: u64) -> bool {
    x87_f64_is_nan(bits) && (bits & 0x0008_0000_0000_0000) == 0
}

#[inline]
fn x87_propagate_nan(a: u64, b: u64) -> (u64, bool) {
    let a_nan = x87_f64_is_nan(a);
    let b_nan = x87_f64_is_nan(b);
    let invalid = x87_f64_is_snan(a) || x87_f64_is_snan(b);
    let picked = if a_nan && b_nan {
        let a_frac = a & 0x000F_FFFF_FFFF_FFFF;
        let b_frac = b & 0x000F_FFFF_FFFF_FFFF;
        if a_frac >= b_frac { a } else { b }
    } else if a_nan {
        a
    } else {
        b
    };
    (picked | 0x0008_0000_0000_0000, invalid)
}

#[inline]
fn x87_f64_bits_to_ext80(bits: u64) -> (u64, u16, bool) {
    let sign = ((bits >> 48) as u16) & 0x8000;
    let exp = ((bits >> 52) & 0x7FF) as u16;
    let frac = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp == 0x7FF {
        if frac == 0 {
            (0x8000_0000_0000_0000, sign | 0x7FFF, false)
        } else {
            let snan = (bits & 0x0008_0000_0000_0000) == 0;
            (0xC000_0000_0000_0000 | (frac << 11), sign | 0x7FFF, snan)
        }
    } else if exp == 0 {
        if frac == 0 {
            (0, sign, false)
        } else {
            let lz = frac.leading_zeros() as u16;
            let shift = lz - 11;
            let ext_exp = 0x3C01 - shift;
            (frac << (shift + 11), sign | ext_exp, false)
        }
    } else {
        (0x8000_0000_0000_0000 | (frac << 11), sign | (exp + 0x3C00), false)
    }
}

#[inline]
unsafe fn x87_read_st_ext80(ctx: *const GuestContext, i: u8) -> (u64, u16, bool) {
    let slot = unsafe { x87_physical_slot(ctx, i) };
    if let Some((signif, signexp)) = unsafe { x87_precise_slot(ctx, slot) } {
        return (signif, signexp, false);
    }
    let bits = unsafe { (*ctx).guest.x87_stack[slot as usize] };
    x87_f64_bits_to_ext80(bits)
}

#[inline]
unsafe fn x87_write_st_ext80(ctx: *mut GuestContext, i: u8, signif: u64, signexp: u16) {
    let slot = unsafe { x87_physical_slot(ctx, i) } as usize;
    let f64_bits = x87_protocol_f64_from_ext80(signif, signexp);
    let c = unsafe { &mut *ctx };
    c.x87_stack[slot] = f64_bits;
    c.x87_tag_abridged |= 1 << slot;
    c.x87_precise_signif[slot] = signif;
    c.x87_precise_signexp[slot] = signexp;
    c.x87_precise_valid |= 1 << slot;
}

#[inline]
fn x87_ext80_is_unsupported(signif: u64, signexp: u16) -> bool {
    (signexp & 0x7FFF) != 0 && (signif >> 63) == 0
}

#[inline]
fn x87_ext80_is_nan(signif: u64, signexp: u16) -> bool {
    (signexp & 0x7FFF) == 0x7FFF
        && (signif >> 63) != 0
        && (signif & 0x7FFF_FFFF_FFFF_FFFF) != 0
}

#[inline]
fn x87_ext80_is_inf(signif: u64, signexp: u16) -> bool {
    (signexp & 0x7FFF) == 0x7FFF && signif == 0x8000_0000_0000_0000
}

#[inline]
fn x87_ext80_is_zero(signif: u64, signexp: u16) -> bool {
    (signexp & 0x7FFF) == 0 && signif == 0
}

#[inline]
fn x87_propagate_nan_ext80(
    sig0: u64,
    se0: u16,
    snan0_in: bool,
    sig1: u64,
    se1: u16,
    snan1_in: bool,
) -> (u64, u16, bool) {
    let nan0 = x87_ext80_is_nan(sig0, se0);
    let nan1 = x87_ext80_is_nan(sig1, se1);
    let mut invalid = snan0_in || snan1_in;
    if nan0 && (sig0 & 0x4000_0000_0000_0000) == 0 {
        invalid = true;
    }
    if nan1 && (sig1 & 0x4000_0000_0000_0000) == 0 {
        invalid = true;
    }
    let (sig, se) = if nan0 && nan1 {
        let f0 = sig0 & 0x7FFF_FFFF_FFFF_FFFF;
        let f1 = sig1 & 0x7FFF_FFFF_FFFF_FFFF;
        if f0 >= f1 { (sig0, se0) } else { (sig1, se1) }
    } else if nan0 {
        (sig0, se0)
    } else {
        (sig1, se1)
    };
    (sig | 0x4000_0000_0000_0000, se, invalid)
}

#[inline]
fn x87_decompose_ext80_pos(signif: u64, signexp: u16) -> (u64, i32) {
    let exp = (signexp & 0x7FFF) as i32;
    if exp == 0 {
        let lz = signif.leading_zeros() as i32;
        (signif << lz, -16382 - lz)
    } else {
        (signif, exp - 16383)
    }
}

#[inline]
fn x87_encode_ext80_exact(mag: u64, scale_bit0: i32, neg: bool) -> (u64, u16) {
    let sign = if neg { 0x8000 } else { 0 };
    if mag == 0 {
        return (0, sign);
    }
    let lz = mag.leading_zeros() as i32;
    let norm = mag << lz;
    let biased = scale_bit0 - lz + 63 + 16383;
    if biased >= 1 {
        (norm, sign | (biased as u16))
    } else {
        let shift = (1 - biased) as u32;
        if shift >= 64 {
            (0, sign)
        } else {
            (norm >> shift, sign)
        }
    }
}

enum X87FpremStatus {
    Complete(u8),
    Partial,
    Invalid,
    QuietNan,
}

fn x87_fprem_ext80(
    sig0: u64,
    se0: u16,
    snan0: bool,
    sig1: u64,
    se1: u16,
    snan1: bool,
    ieee_nearest: bool,
) -> (u64, u16, X87FpremStatus) {
    if x87_ext80_is_unsupported(sig0, se0) || x87_ext80_is_unsupported(sig1, se1) {
        return (0xC000_0000_0000_0000, 0xFFFF, X87FpremStatus::Invalid);
    }
    if x87_ext80_is_nan(sig0, se0) || x87_ext80_is_nan(sig1, se1) {
        let (sig, se, invalid) = x87_propagate_nan_ext80(sig0, se0, snan0, sig1, se1, snan1);
        let status = if invalid {
            X87FpremStatus::Invalid
        } else {
            X87FpremStatus::QuietNan
        };
        return (sig, se, status);
    }
    if x87_ext80_is_inf(sig0, se0) || x87_ext80_is_zero(sig1, se1) {
        return (0xC000_0000_0000_0000, 0xFFFF, X87FpremStatus::Invalid);
    }
    if x87_ext80_is_zero(sig0, se0) || x87_ext80_is_inf(sig1, se1) {
        return (sig0, se0, X87FpremStatus::Complete(0));
    }

    let neg0 = (se0 & 0x8000) != 0;
    let (mx_u64, ex) = x87_decompose_ext80_pos(sig0, se0);
    let (my_u64, ey) = x87_decompose_ext80_pos(sig1, se1);
    let mx = u128::from(mx_u64);
    let my = u128::from(my_u64);
    let exp_diff = ex - ey;

    if exp_diff >= 64 {
        let n: i32 = 63;
        let mut r = mx;
        for step in 0..=n {
            if r >= my {
                r -= my;
            }
            if step < n {
                r <<= 1;
            }
        }
        let (rsig, rse) = x87_encode_ext80_exact(r as u64, ex - n - 63, neg0);
        return (rsig, rse, X87FpremStatus::Partial);
    }

    if exp_diff < 0 {
        if !ieee_nearest || exp_diff < -1 {
            return (sig0, se0, X87FpremStatus::Complete(0));
        }
        if mx > my {
            let rem_m = ((my << 1) - mx) as u64;
            let (rsig, rse) = x87_encode_ext80_exact(rem_m, ex - 63, !neg0);
            return (rsig, rse, X87FpremStatus::Complete(1));
        }
        return (sig0, se0, X87FpremStatus::Complete(0));
    }

    let mut r = mx;
    let mut q_low = 0_u8;
    for step in 0..=exp_diff {
        q_low = (q_low << 1) & 7;
        if r >= my {
            r -= my;
            q_low |= 1;
        }
        if step < exp_diff {
            r <<= 1;
        }
    }
    let mut flip = false;
    if ieee_nearest {
        let twice_r = r << 1;
        if twice_r > my || (twice_r == my && (q_low & 1) != 0) {
            q_low = (q_low + 1) & 7;
            r = my - r;
            flip = true;
        }
    }
    let rem_neg = if r == 0 { neg0 } else { neg0 ^ flip };
    let (rsig, rse) = x87_encode_ext80_exact(r as u64, ey - 63, rem_neg);
    (rsig, rse, X87FpremStatus::Complete(q_low))
}

fn x87_fscale_ext80(
    sig0: u64,
    se0: u16,
    snan0: bool,
    sig1: u64,
    se1: u16,
    snan1: bool,
) -> Option<(u64, u16, bool)> {
    if x87_ext80_is_unsupported(sig0, se0) || x87_ext80_is_unsupported(sig1, se1) {
        return Some((0xC000_0000_0000_0000, 0xFFFF, true));
    }
    if x87_ext80_is_nan(sig0, se0) || x87_ext80_is_nan(sig1, se1) {
        let (sig, se, invalid) = x87_propagate_nan_ext80(sig0, se0, snan0, sig1, se1, snan1);
        return Some((sig, se, invalid));
    }
    let exp0 = se0 & 0x7FFF;
    let sign0 = se0 & 0x8000;
    let exp1 = se1 & 0x7FFF;
    let sign1 = se1 & 0x8000;
    if exp0 == 0 && sig0 == 0 {
        if exp1 == 0x7FFF && sign1 == 0 {
            return Some((0xC000_0000_0000_0000, 0xFFFF, true));
        }
        return None;
    }
    if exp0 == 0x7FFF {
        if exp1 == 0x7FFF && sign1 != 0 {
            return Some((0xC000_0000_0000_0000, 0xFFFF, true));
        }
        return None;
    }
    if exp1 == 0x7FFF {
        return if sign1 != 0 {
            Some((0, sign0, false))
        } else {
            Some((0x8000_0000_0000_0000, sign0 | 0x7FFF, false))
        };
    }
    if exp1 < 0x3FFF {
        return None;
    }
    let shift = u32::from(exp1 - 0x3FFF);
    if shift >= 16 {
        return if sign1 != 0 {
            Some((0, sign0, false))
        } else {
            Some((0x8000_0000_0000_0000, sign0 | 0x7FFF, false))
        };
    }
    let mag = (sig1 >> (63 - shift)) as i64;
    let scale = if sign1 != 0 { -mag } else { mag };
    let (norm_sig, start_exp) = if exp0 == 0 {
        let lz = sig0.leading_zeros() as i64;
        (sig0 << lz, 1 - lz)
    } else {
        (sig0, i64::from(exp0))
    };
    let new_exp = start_exp + scale;
    if new_exp >= 0x7FFF {
        return Some((0x8000_0000_0000_0000, sign0 | 0x7FFF, false));
    }
    if new_exp >= 1 {
        return Some((norm_sig, sign0 | (new_exp as u16), false));
    }
    let rshift = (1 - new_exp) as u32;
    if rshift > 64 {
        return Some((0, sign0, false));
    }
    if rshift == 64 {
        let rounded = u64::from(norm_sig > 0x8000_0000_0000_0000);
        return Some((rounded, sign0, false));
    }
    let mut q = norm_sig >> rshift;
    let rem = norm_sig << (64 - rshift);
    if rem > 0x8000_0000_0000_0000 || (rem == 0x8000_0000_0000_0000 && (q & 1) != 0) {
        q += 1;
    }
    if (q >> 63) != 0 {
        Some((q, sign0 | 1, false))
    } else {
        Some((q, sign0, false))
    }
}

#[inline]
pub fn x87_full_tag_word(ctx: &GuestContext) -> u16 {
    let mut tw16 = 0u16;
    for slot in 0..8usize {
        let tag: u16 = if ((ctx.x87_tag_abridged >> slot) & 1) == 0 {
            3
        } else if ((ctx.x87_precise_valid >> slot) & 1) != 0 {
            let exp = ctx.x87_precise_signexp[slot] & 0x7FFF;
            let signif = ctx.x87_precise_signif[slot];
            if exp == 0 && signif == 0 {
                1
            } else if exp == 0x7FFF || exp == 0 || (signif >> 63) == 0 {
                2
            } else {
                0
            }
        } else {
            let bits = ctx.x87_stack[slot];
            if (bits & 0x7FFF_FFFF_FFFF_FFFF) == 0 {
                1
            } else if ((bits >> 52) & 0x7FF) == 0x7FF {
                2
            } else {
                0
            }
        };
        tw16 |= tag << (slot * 2);
    }
    tw16
}

#[inline]
pub(super) fn canonical_x87_control_word(control: u16) -> u16 {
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
        status |= X87_SW_DE;
    }
    if (exception_flags & SOFTFLOAT_INVALID) != 0 {
        status |= X87_SW_IE;
    }
    if (exception_flags & SOFTFLOAT_DIVIDE_BY_ZERO) != 0 {
        status |= X87_SW_ZE;
    }
    if (exception_flags & SOFTFLOAT_OVERFLOW) != 0 {
        status |= X87_SW_OE;
    }
    if (exception_flags & SOFTFLOAT_UNDERFLOW) != 0 {
        status |= X87_SW_UE;
    }
    if (exception_flags & SOFTFLOAT_INEXACT) != 0 {
        status |= X87_SW_PE;
    }

    status &= !(1 << 9);
    if c1 {
        status |= 1 << 9;
    }

    c.fp_status = x87_synthesized_status_word(status, c.fp_control, c.x87_top);
}

#[inline]
pub(super) fn x87_synthesized_status_word(status: u16, control: u16, top: u8) -> u16 {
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
pub(super) unsafe fn x87_push(ctx: *mut GuestContext, val: f64) {
    let c = unsafe { &mut *ctx };
    c.x87_top = c.x87_top.wrapping_sub(1) & 7;
    c.x87_tag_abridged |= 1 << c.x87_top;
    c.x87_precise_valid &= !(1 << c.x87_top);
    let top = c.x87_top as usize;
    c.x87_stack[top] = val.to_bits();
    c.fp_status = (c.fp_status & 0xC7FF) | ((c.x87_top as u16) << 11);
}

#[inline]
pub(super) unsafe fn x87_pop(ctx: *mut GuestContext) {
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
unsafe fn x87_precise_slot(ctx: *const GuestContext, slot: u8) -> Option<(u64, u16)> {
    let c = unsafe { &*ctx };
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
pub(super) unsafe fn x87_invalid_fld_sti_empty_result_st0(ctx: *mut GuestContext) {
    let c = unsafe { &mut *ctx };
    let status = (c.fp_status | X87_SW_IE | X87_SW_SF) & !X87_SW_C1;
    c.fp_status = x87_synthesized_status_word(status, c.fp_control, c.x87_top);
    unsafe { x87_write_st_bits(ctx, 0, X87_F64_INDEFINITE_BITS) };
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

#[inline]
pub fn x87_ext80_to_f64_bits(signif: u64, signexp: u16) -> u64 {
    x87_protocol_f64_from_ext80(signif, signexp)
}

#[cfg(target_arch = "aarch64")]
unsafe extern "C" {
    pub fn cross86_x87_op(ctx: *mut GuestContext, sub: u64);
    pub fn cross86_x87_fast_op(ctx: *mut GuestContext, sub: u64);
    pub fn cross86_x87_jit_fast_op();
    pub fn cross86_x87_ext80_reg_op();
}

#[cfg(target_arch = "arm64ec")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_x87_op(ctx: *mut GuestContext, sub: u64) {
    unsafe {
        core::arch::asm!(
            "bl __cross86_ec_asm_cross86_x87_op",
            inout("x0") ctx => _,
            inout("x1") sub => _,
            clobber_abi("C"),
        );
    }
}

#[cfg(target_arch = "arm64ec")]
pub unsafe extern "C" fn cross86_x87_fast_op(ctx: *mut GuestContext, sub: u64) {
    unsafe {
        core::arch::asm!(
            "bl __cross86_ec_asm_cross86_x87_fast_op",
            inout("x0") ctx => _,
            inout("x1") sub => _,
            clobber_abi("C"),
        );
    }
}

#[cfg(target_arch = "arm64ec")]
pub unsafe extern "C" fn cross86_x87_jit_fast_op() {}

#[cfg(target_arch = "arm64ec")]
pub unsafe extern "C" fn cross86_x87_ext80_reg_op() {}

#[cfg(target_arch = "arm64ec")]
#[inline]
pub fn cross86_x87_op_ptr() -> unsafe extern "C" fn(*mut GuestContext, u64) {
    let addr: usize;
    unsafe {
        core::arch::asm!(
            "adrp {addr}, __cross86_ec_asm_cross86_x87_op",
            "add {addr}, {addr}, :lo12:__cross86_ec_asm_cross86_x87_op",
            addr = out(reg) addr,
            options(pure, nomem, nostack),
        );
        core::mem::transmute(addr)
    }
}

#[cfg(target_arch = "arm64ec")]
#[inline]
pub fn cross86_x87_fast_op_ptr() -> unsafe extern "C" fn(*mut GuestContext, u64) {
    let addr: usize;
    unsafe {
        core::arch::asm!(
            "adrp {addr}, __cross86_ec_asm_cross86_x87_fast_op",
            "add {addr}, {addr}, :lo12:__cross86_ec_asm_cross86_x87_fast_op",
            addr = out(reg) addr,
            options(pure, nomem, nostack),
        );
        core::mem::transmute(addr)
    }
}

#[cfg(target_arch = "arm64ec")]
#[inline]
pub fn cross86_x87_jit_fast_op_addr() -> u64 {
    let addr: usize;
    unsafe {
        core::arch::asm!(
            "adrp {addr}, __cross86_ec_asm_cross86_x87_jit_fast_op",
            "add {addr}, {addr}, :lo12:__cross86_ec_asm_cross86_x87_jit_fast_op",
            addr = out(reg) addr,
            options(pure, nomem, nostack),
        );
    }
    addr as u64
}

#[cfg(target_arch = "arm64ec")]
#[inline]
pub fn cross86_x87_ext80_reg_op_addr() -> u64 {
    let addr: usize;
    unsafe {
        core::arch::asm!(
            "adrp {addr}, __cross86_ec_asm_cross86_x87_ext80_reg_op",
            "add {addr}, {addr}, :lo12:__cross86_ec_asm_cross86_x87_ext80_reg_op",
            addr = out(reg) addr,
            options(pure, nomem, nostack),
        );
    }
    addr as u64
}

#[cfg(not(target_arch = "arm64ec"))]
#[inline]
pub fn cross86_x87_op_ptr() -> unsafe extern "C" fn(*mut GuestContext, u64) {
    cross86_x87_op
}

#[cfg(not(target_arch = "arm64ec"))]
#[inline]
pub fn cross86_x87_fast_op_ptr() -> unsafe extern "C" fn(*mut GuestContext, u64) {
    cross86_x87_fast_op
}

#[cfg(not(target_arch = "arm64ec"))]
#[inline]
pub fn cross86_x87_jit_fast_op_addr() -> u64 {
    cross86_x87_jit_fast_op as *const () as usize as u64
}

#[cfg(not(target_arch = "arm64ec"))]
#[inline]
pub fn cross86_x87_ext80_reg_op_addr() -> u64 {
    cross86_x87_ext80_reg_op as *const () as usize as u64
}

/// Pure-GPR entry point for hot x87 sub-operations (falls back to `cross86_x87_op` on non-ARM64).
///
/// # Safety
///
/// `ctx` must point to a valid, aligned `GuestContext`.
#[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
pub unsafe extern "C" fn cross86_x87_fast_op(ctx: *mut GuestContext, sub: u64) {
    unsafe { cross86_x87_op(ctx, sub) };
}

/// Placeholder symbol on non-ARM64 hosts so `backend-aarch64` cross-checks cleanly.
#[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
pub unsafe extern "C" fn cross86_x87_jit_fast_op() {}

#[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
pub unsafe extern "C" fn cross86_x87_ext80_reg_op() {}

/// # Safety
///
/// `ctx` must point to a valid, aligned `GuestContext`.
#[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_x87_op(ctx: *mut GuestContext, sub: u64) {
    unsafe { cross86_x87_op_slow(ctx, sub) };
}

/// # Safety
///
/// `ctx` must point to a valid, aligned `GuestContext`.
#[cfg_attr(
    any(target_arch = "aarch64", target_arch = "arm64ec"),
    unsafe(no_mangle)
)]
pub unsafe extern "C" fn cross86_x87_op_slow(ctx: *mut GuestContext, sub: u64) {
    match sub {
        x87_sub::FSIN => {
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_invalid_result(ctx, 0, 0) };
                return;
            }
            if unsafe { x87_trig_out_of_range(ctx) } {
                unsafe { x87_set_c2(ctx) };
                return;
            }
            let v = unsafe { x87_read_st(ctx, 0) };
            unsafe { x87_write_st(ctx, 0, libm::sin(v)) };
            unsafe { x87_clear_c2(ctx) };
        }
        x87_sub::FCOS => {
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_invalid_result(ctx, 0, 0) };
                return;
            }
            if unsafe { x87_trig_out_of_range(ctx) } {
                unsafe { x87_set_c2(ctx) };
                return;
            }
            let v = unsafe { x87_read_st(ctx, 0) };
            unsafe { x87_write_st(ctx, 0, libm::cos(v)) };
            unsafe { x87_clear_c2(ctx) };
        }
        x87_sub::FSINCOS => {
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_invalid_result_with_push(ctx) };
                return;
            }
            if unsafe { x87_trig_out_of_range(ctx) } {
                unsafe { x87_set_c2(ctx) };
                return;
            }
            let v = unsafe { x87_read_st(ctx, 0) };
            let (s, c) = libm::sincos(v);
            unsafe { x87_write_st(ctx, 0, s) };
            unsafe { x87_push(ctx, c) };
            unsafe { x87_clear_c2(ctx) };
        }
        x87_sub::FPTAN => {
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_invalid_result_with_push(ctx) };
                return;
            }
            if unsafe { x87_trig_out_of_range(ctx) } {
                unsafe { x87_set_c2(ctx) };
                return;
            }
            let v = unsafe { x87_read_st(ctx, 0) };
            unsafe { x87_write_st(ctx, 0, libm::tan(v)) };
            unsafe { x87_push(ctx, 1.0) };
            unsafe { x87_clear_c2(ctx) };
        }
        x87_sub::FPATAN => {
            if !unsafe { x87_tag_present(ctx, 0) } || !unsafe { x87_tag_present(ctx, 1) } {
                unsafe { x87_invalid_result(ctx, 1, 1) };
                return;
            }
            let st0 = unsafe { x87_read_st(ctx, 0) };
            let st1 = unsafe { x87_read_st(ctx, 1) };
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
            let log_val = if st0.abs() < 0.5 {
                libm::log1p(st0) * core::f64::consts::LOG2_E
            } else {
                libm::log2(st0 + 1.0)
            };
            unsafe { x87_write_st(ctx, 1, st1 * log_val) };
            unsafe { x87_pop(ctx) };
        }
        x87_sub::F2XM1 => {
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_invalid_result(ctx, 0, 0) };
                return;
            }
            let v = unsafe { x87_read_st(ctx, 0) };
            let res = if v.abs() < 0.5 {
                libm::expm1(v * core::f64::consts::LN_2)
            } else {
                libm::exp2(v) - 1.0
            };
            unsafe { x87_write_st(ctx, 0, res) };
        }
        x87_sub::FPREM | x87_sub::FPREM1 => {
            if !unsafe { x87_tag_present(ctx, 0) } || !unsafe { x87_tag_present(ctx, 1) } {
                unsafe { x87_invalid_result(ctx, 0, 0) };
                return;
            }
            let (sig0, se0, snan0) = unsafe { x87_read_st_ext80(ctx, 0) };
            let (sig1, se1, snan1) = unsafe { x87_read_st_ext80(ctx, 1) };
            let (rsig, rse, status) =
                x87_fprem_ext80(sig0, se0, snan0, sig1, se1, snan1, sub == x87_sub::FPREM1);
            unsafe { x87_write_st_ext80(ctx, 0, rsig, rse) };
            match status {
                X87FpremStatus::Complete(q) => {
                    let c = unsafe { &mut *ctx };
                    c.fp_status &= !(X87_SW_C0 | X87_SW_C1 | X87_SW_C2 | X87_SW_C3);
                    if (q & 1) != 0 {
                        c.fp_status |= X87_SW_C1;
                    }
                    if (q & 2) != 0 {
                        c.fp_status |= X87_SW_C3;
                    }
                    if (q & 4) != 0 {
                        c.fp_status |= X87_SW_C0;
                    }
                }
                X87FpremStatus::Partial => {
                    unsafe { x87_set_c2(ctx) };
                }
                X87FpremStatus::Invalid => {
                    unsafe { x87_raise_exception_flags(ctx, X87_SW_IE) };
                    unsafe { x87_clear_c2(ctx) };
                }
                X87FpremStatus::QuietNan => {
                    unsafe { x87_clear_c2(ctx) };
                }
            }
        }
        x87_sub::FSCALE => {
            if !unsafe { x87_tag_present(ctx, 0) } || !unsafe { x87_tag_present(ctx, 1) } {
                unsafe { x87_invalid_result(ctx, 0, 0) };
                return;
            }
            let slot0 = unsafe { x87_physical_slot(ctx, 0) };
            let slot1 = unsafe { x87_physical_slot(ctx, 1) };
            let pv = unsafe { (*ctx).guest.x87_precise_valid };
            if ((pv >> slot0) & 1) != 0 || ((pv >> slot1) & 1) != 0 {
                let (sig0, se0, snan0) = unsafe { x87_read_st_ext80(ctx, 0) };
                let (sig1, se1, snan1) = unsafe { x87_read_st_ext80(ctx, 1) };
                if let Some((rsig, rse, invalid)) =
                    x87_fscale_ext80(sig0, se0, snan0, sig1, se1, snan1)
                {
                    unsafe { x87_write_st_ext80(ctx, 0, rsig, rse) };
                    if invalid {
                        unsafe { x87_raise_exception_flags(ctx, X87_SW_IE) };
                    }
                }
                return;
            }
            let b0 = unsafe { x87_read_st_bits(ctx, 0) };
            let b1 = unsafe { x87_read_st_bits(ctx, 1) };
            if x87_f64_is_nan(b0) || x87_f64_is_nan(b1) {
                let (nan, invalid) = x87_propagate_nan(b0, b1);
                unsafe { x87_write_st_bits(ctx, 0, nan) };
                if invalid {
                    unsafe { x87_raise_exception_flags(ctx, X87_SW_IE) };
                }
                return;
            }
            let st0 = f64::from_bits(b0);
            let st1 = f64::from_bits(b1);
            if (st0 == 0.0 && st1.is_infinite() && st1.is_sign_positive())
                || (st0.is_infinite() && st1.is_infinite() && st1.is_sign_negative())
            {
                unsafe { x87_write_st_bits(ctx, 0, X87_F64_INDEFINITE_BITS) };
                unsafe { x87_raise_exception_flags(ctx, X87_SW_IE) };
                return;
            }
            if st0 == 0.0 || st0.is_infinite() {
                unsafe { x87_write_st_bits(ctx, 0, b0) };
                return;
            }
            if st1.is_infinite() {
                let sign = b0 & 0x8000_0000_0000_0000;
                let res = if st1.is_sign_negative() {
                    sign
                } else {
                    sign | 0x7FF0_0000_0000_0000
                };
                unsafe { x87_write_st_bits(ctx, 0, res) };
                return;
            }
            let n = libm::trunc(st1) as i32;
            unsafe { x87_write_st(ctx, 0, libm::scalbn(st0, n)) };
        }
        x87_sub::FXTRACT => {
            if !unsafe { x87_tag_present(ctx, 0) } {
                unsafe { x87_invalid_result_with_push(ctx) };
                return;
            }
            let bits = unsafe { x87_read_st_bits(ctx, 0) };
            let exp64 = (bits >> 52) & 0x7FF;
            let frac = bits & 0x000F_FFFF_FFFF_FFFF;
            if exp64 == 0 && frac == 0 {
                if (unsafe { (*ctx).guest.fp_control } & X87_SW_ZE) != 0 {
                    unsafe { x87_write_st_bits(ctx, 0, 0xFFF0_0000_0000_0000) };
                    unsafe { x87_push(ctx, f64::from_bits(bits)) };
                }
                unsafe { x87_raise_exception_flags(ctx, X87_SW_ZE) };
            } else if exp64 == 0x7FF {
                if frac == 0 {
                    unsafe { x87_write_st_bits(ctx, 0, 0x7FF0_0000_0000_0000) };
                    unsafe { x87_push(ctx, f64::from_bits(bits)) };
                } else {
                    let is_snan = (bits & 0x0008_0000_0000_0000) == 0;
                    if is_snan && (unsafe { (*ctx).guest.fp_control } & X87_SW_IE) == 0 {
                        unsafe { x87_raise_exception_flags(ctx, X87_SW_IE) };
                    } else {
                        let qnan = bits | 0x0008_0000_0000_0000;
                        unsafe { x87_write_st_bits(ctx, 0, qnan) };
                        unsafe { x87_push(ctx, f64::from_bits(qnan)) };
                        if is_snan {
                            unsafe { x87_raise_exception_flags(ctx, X87_SW_IE) };
                        }
                    }
                }
            } else {
                let v = f64::from_bits(bits);
                let (_, exp) = libm::frexp(v);
                let sig = libm::ldexp(v, -exp + 1);
                unsafe { x87_write_st(ctx, 0, (exp - 1) as f64) };
                unsafe { x87_push(ctx, sig) };
            }
        }
        x87_sub::FXAM => {
            let c = unsafe { &mut *ctx };
            let top = c.x87_top;
            let tag_bit = (c.x87_tag_abridged >> top) & 1;
            let mut c3: u16 = 0;
            let mut c2: u16 = 0;
            let mut c0: u16 = 0;
            let mut c1: u16 = 0;
            if tag_bit == 0 {
                c3 = 1;
                c0 = 1;
            } else if ((c.x87_precise_valid >> top) & 1) != 0 {
                let signif = c.x87_precise_signif[top as usize];
                let signexp = c.x87_precise_signexp[top as usize];
                let exp = signexp & 0x7FFF;
                let int_bit = signif >> 63;
                let frac = signif & 0x7FFF_FFFF_FFFF_FFFF;
                c1 = (signexp >> 15) & 1;
                if exp == 0 {
                    if signif == 0 {
                        c3 = 1;
                    } else {
                        c3 = 1;
                        c2 = 1;
                    }
                } else if int_bit == 0 {
                } else if exp == 0x7FFF {
                    if frac == 0 {
                        c2 = 1;
                        c0 = 1;
                    } else {
                        c0 = 1;
                    }
                } else {
                    c2 = 1;
                }
            } else {
                let bits = c.x87_stack[top as usize];
                let v = f64::from_bits(bits);
                c1 = ((bits >> 63) & 1) as u16;
                if v.is_nan() {
                    c0 = 1;
                } else if v.is_infinite() {
                    c2 = 1;
                    c0 = 1;
                } else if bits & 0x7FFF_FFFF_FFFF_FFFF == 0 {
                    c3 = 1;
                } else {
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
        x87_sub::EXT80_BINARY => {
            let arg0 = unsafe { (*ctx).runtime.exit.arg0 };
            let arg1 = unsafe { (*ctx).runtime.exit.arg1 };
            let target = (arg1 & 7) as u8;
            let kind = ((arg1 >> 3) & 3) as u8;
            let reverse = ((arg1 >> 5) & 1) != 0;
            let pop_count = ((arg1 >> 6) & 3) as u8;
            let src_kind = ((arg1 >> 8) & 3) as u8;
            let src_st = ((arg1 >> 10) & 7) as u8;
            let track_exc = ((arg1 >> 13) & 1) != 0;
            let target_ok = unsafe { x87_tag_present(ctx, target) };
            let src_ok = src_kind != 0 || unsafe { x87_tag_present(ctx, src_st) };
            if !target_ok || !src_ok {
                unsafe { x87_invalid_result(ctx, target, pop_count) };
                return;
            }
            let lhs = unsafe { x87_read_ext80_slot(ctx, target) };
            let rhs = match src_kind {
                0 => unsafe { x87_read_ext80_slot(ctx, src_st) },
                1 => {
                    let bits = arg0 as u32;
                    let denorm = ((bits >> 23) & 0xff) == 0 && (bits & 0x007f_ffff) != 0;
                    let (sig, se) = x87_softfloat::f32_to_ext80_parts(bits);
                    (sig, se, denorm)
                }
                2 => {
                    let denorm = ((arg0 >> 52) & 0x7ff) == 0 && (arg0 & 0x000f_ffff_ffff_ffff) != 0;
                    let (sig, se) = x87_softfloat::f64_to_ext80_parts(arg0);
                    (sig, se, denorm)
                }
                _ => {
                    let (sig, se) = x87_softfloat::i64_to_ext80_parts(arg0 as i64);
                    (sig, se, false)
                }
            };
            let (a, b) = if reverse { (rhs, lhs) } else { (lhs, rhs) };
            let fcw = unsafe { (*ctx).guest.fp_control };
            let result = x87_softfloat::binary_ext80(kind, a.0, a.1, b.0, b.1, fcw);
            let slot = unsafe { x87_physical_slot(ctx, target) };
            let denorm = (result.exception_flags & SOFTFLOAT_INVALID) == 0
                && (result.denormal_input != 0 || a.2 || b.2);
            unsafe {
                x87_write_st_bits(ctx, target, result.value);
                x87_set_precise_slot(ctx, slot, result.precise_signif, result.precise_signexp);
                if track_exc {
                    x87_apply_softfloat_status(
                        ctx,
                        result.exception_flags,
                        result.c1 != 0,
                        denorm,
                    );
                } else {
                    x87_clear_c1(ctx);
                }
                for _ in 0..pop_count {
                    x87_pop(ctx);
                }
            }
        }
        x87_sub::EXT80_COMPARE => {
            let arg0 = unsafe { (*ctx).runtime.exit.arg0 };
            let arg1 = unsafe { (*ctx).runtime.exit.arg1 };
            let src_st = (arg1 & 7) as u8;
            let src_kind = ((arg1 >> 3) & 3) as u8;
            let signaling = ((arg1 >> 5) & 1) != 0;
            let pop_count = ((arg1 >> 6) & 3) as u8;
            let track_exc = ((arg1 >> 8) & 1) != 0;
            let clear_c1 = ((arg1 >> 9) & 1) != 0;
            let st0_ok = unsafe { x87_tag_present(ctx, 0) };
            let src_ok = src_kind != 0 || unsafe { x87_tag_present(ctx, src_st) };
            if !st0_ok || !src_ok {
                unsafe {
                    (*ctx).runtime.exit.arg0 = 0x45;
                    x87_raise_invalid_stack_fault(ctx);
                    for _ in 0..pop_count {
                        x87_pop(ctx);
                    }
                }
                return;
            }
            let lhs = unsafe { x87_read_ext80_slot(ctx, 0) };
            let rhs = match src_kind {
                0 => unsafe { x87_read_ext80_slot(ctx, src_st) },
                1 => {
                    let bits = arg0 as u32;
                    let denorm = ((bits >> 23) & 0xff) == 0 && (bits & 0x007f_ffff) != 0;
                    let (sig, se) = x87_softfloat::f32_to_ext80_parts(bits);
                    (sig, se, denorm)
                }
                2 => {
                    let denorm = ((arg0 >> 52) & 0x7ff) == 0 && (arg0 & 0x000f_ffff_ffff_ffff) != 0;
                    let (sig, se) = x87_softfloat::f64_to_ext80_parts(arg0);
                    (sig, se, denorm)
                }
                _ => {
                    let (sig, se) = x87_softfloat::i64_to_ext80_parts(arg0 as i64);
                    (sig, se, false)
                }
            };
            let (flags, exc, cmp_denorm) =
                x87_softfloat::compare_ext80(lhs.0, lhs.1, rhs.0, rhs.1, signaling);
            let denorm = (exc & SOFTFLOAT_INVALID) == 0 && (cmp_denorm || lhs.2 || rhs.2);
            unsafe {
                (*ctx).runtime.exit.arg0 = u64::from(flags);
                if track_exc {
                    x87_apply_softfloat_status(ctx, exc, false, denorm);
                } else if (exc & SOFTFLOAT_INVALID) != 0 {
                    x87_apply_softfloat_status(ctx, SOFTFLOAT_INVALID, false, false);
                } else if clear_c1 {
                    x87_clear_c1(ctx);
                }
                for _ in 0..pop_count {
                    x87_pop(ctx);
                }
            }
        }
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
            let tw16 = x87_full_tag_word(c);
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
