use crate::x87_softfloat;

pub(super) const CANONICAL_CONTROL_WORD: u16 = 0x037f;
pub(super) const F64_INDEFINITE_BITS: u64 = 0xfff8_0000_0000_0000;

#[inline]
pub(super) unsafe fn read_parts(ptr: *const u8) -> (u64, u16) {
    let mut buf = [0u8; 10];
    for (i, byte) in buf.iter_mut().enumerate() {
        *byte = unsafe { *ptr.add(i) };
    }
    let signexp = u16::from_le_bytes([buf[8], buf[9]]);
    let significand = u64::from_le_bytes([
        buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
    ]);
    (significand, signexp)
}

#[inline]
pub(super) unsafe fn write_parts(significand: u64, signexp: u16, ptr: *mut u8) {
    let bytes = significand.to_le_bytes();
    for (i, byte) in bytes.iter().enumerate() {
        unsafe { *ptr.add(i) = *byte };
    }
    unsafe { *ptr.add(8) = (signexp & 0xff) as u8 };
    unsafe { *ptr.add(9) = (signexp >> 8) as u8 };
}

/// Converts an x87 extended-precision value to the protocol's rounded f64 bits.
#[inline]
pub(super) unsafe fn to_f64_bits(ptr: *const u8) -> u64 {
    let (significand, signexp) = unsafe { read_parts(ptr) };
    let exponent = signexp & 0x7fff;
    let integer_bit = (significand >> 63) & 1;
    if exponent != 0 && integer_bit == 0 {
        return F64_INDEFINITE_BITS;
    }
    x87_softfloat::store_f64_from_ext80(significand, signexp, CANONICAL_CONTROL_WORD).value
}

/// Converts f64 to the little-endian 80-bit format used by x87 state images.
#[inline]
pub(super) unsafe fn from_f64(value: f64, ptr: *mut u8) {
    let bits = value.to_bits();
    let sign = (bits >> 63) as u8;
    let exponent = ((bits >> 52) & 0x7ff) as u16;
    let fraction = bits & 0x000f_ffff_ffff_ffff;

    let (extended_exponent, significand) = if exponent == 0x7ff {
        if fraction == 0 {
            (0x7fff, 0x8000_0000_0000_0000)
        } else {
            (0x7fff, 0xc000_0000_0000_0000)
        }
    } else if exponent == 0 {
        (0, 0)
    } else {
        let extended_exponent = (i32::from(exponent) - 1023 + 16383) as u16;
        let significand = 0x8000_0000_0000_0000 | (fraction << 11);
        (extended_exponent, significand)
    };

    let bytes = significand.to_le_bytes();
    for (i, byte) in bytes.iter().enumerate() {
        unsafe { *ptr.add(i) = *byte };
    }
    unsafe { *ptr.add(8) = (extended_exponent & 0xff) as u8 };
    unsafe { *ptr.add(9) = ((extended_exponent >> 8) as u8) | (sign << 7) };
}
