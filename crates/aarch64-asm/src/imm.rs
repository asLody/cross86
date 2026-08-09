#[inline]
fn bitmask(bits: u8) -> u32 {
    if bits >= 32 {
        u32::MAX
    } else {
        (1u32 << bits) - 1
    }
}

#[inline]
fn bitmask64(bits: u8) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

pub fn encode_logical_imm_32(value: u32) -> Option<u16> {
    if value == 0 || value == u32::MAX {
        return None;
    }
    let transitions = value ^ value.rotate_right(1);
    let element_size = (64u32).checked_div(transitions.count_ones())?;
    if value != value.rotate_left(element_size) {
        return None;
    }
    let element = value & bitmask(element_size as u8);
    let ones = element.count_ones();
    let imms = (!((element_size << 1) - 1) & 0x3F) | (ones - 1);
    let immr = if (element & 1) != 0 {
        ones - (!element).trailing_zeros()
    } else {
        element_size - element.trailing_zeros()
    };
    Some(((immr as u16) << 6) | (imms as u16))
}

pub fn encode_logical_imm_64(value: u64) -> Option<u16> {
    if value == 0 || value == u64::MAX {
        return None;
    }
    let transitions = value ^ value.rotate_right(1);
    let element_size = (128u32).checked_div(transitions.count_ones())?;
    if value != value.rotate_left(element_size) {
        return None;
    }
    let element = value & bitmask64(element_size as u8);
    let ones = element.count_ones();
    let imms = (!((element_size << 1) - 1) & 0x7F) | (ones - 1);
    let immr = if (element & 1) != 0 {
        ones - (!element).trailing_zeros()
    } else {
        element_size - element.trailing_zeros()
    };
    let n = imms & 0x40 == 0;
    let imms = imms & 0x3F;
    Some(((n as u16) << 12) | ((immr as u16) << 6) | (imms as u16))
}

pub fn encode_wide_imm_64(value: u64) -> Option<u32> {
    let offset = value.trailing_zeros() & 0b11_0000;
    let masked = 0xFFFF & (value >> offset);
    if (masked << offset) == value {
        Some((masked as u32) | (offset << 12))
    } else {
        None
    }
}

pub fn encode_wide_imm_32(value: u32) -> Option<u32> {
    let offset = value.trailing_zeros() & 0b1_0000;
    let masked = 0xFFFF & (value >> offset);
    if (masked << offset) == value {
        Some(masked | (offset << 12))
    } else {
        None
    }
}

/// Encode an add/subtract immediate and its optional 12-bit shift.
pub fn encode_add_sub_imm(value: u64) -> Option<(u32, u32)> {
    if value <= 0xfff {
        Some((value as u32, 0))
    } else if value & 0xfff == 0 && value >> 12 <= 0xfff {
        Some(((value >> 12) as u32, 1))
    } else {
        None
    }
}

/// Encode an unsigned load/store offset scaled by its access size.
pub fn encode_unsigned_offset(value: i32, scale: u32) -> Option<u32> {
    let value = u32::try_from(value).ok()?;
    if scale == 0 || !value.is_multiple_of(scale) {
        return None;
    }
    let encoded = value / scale;
    (encoded <= 0xfff).then_some(encoded)
}

/// Validate a signed immediate and return it unchanged for an encoder.
pub fn encode_signed_immediate(value: i32, bits: u8) -> Option<i32> {
    let shift = bits.checked_sub(1)?;
    let limit = 1_i32.checked_shl(u32::from(shift))?;
    (-limit..limit).contains(&value).then_some(value)
}

pub fn encode_logical_imm(value: u64, bits: u32) -> Option<(u32, u32, u32)> {
    if bits == 32 {
        let packed = encode_logical_imm_32(value as u32)?;
        let immr = ((packed >> 6) & 0x3F) as u32;
        let imms = (packed & 0x3F) as u32;
        Some((0, immr, imms))
    } else {
        let packed = encode_logical_imm_64(value)?;
        let n = ((packed >> 12) & 1) as u32;
        let immr = ((packed >> 6) & 0x3F) as u32;
        let imms = (packed & 0x3F) as u32;
        Some((n, immr, imms))
    }
}

/// Encode an f64 value into the 8-bit ARM64 floating-point immediate format.
///
/// Returns `Some(imm8)` if the value is representable, `None` otherwise.
pub fn encode_fp_imm(value: f64) -> Option<u8> {
    let bits = value.to_bits();
    // FMOV (scalar, immediate) uses ARM's VFPExpandImm encoding.
    // For f64 the encodable pattern is determined entirely by bits [63],
    // [61], and [53:48], with all lower mantissa bits zero and the masked
    // exponent field either all-zeros or all-ones.
    if (bits & 0x0000_FFFF_FFFF_FFFF) != 0 {
        return None;
    }

    let exponent_mask = 0x3FC0_0000_0000_0000_u64;
    let masked_exponent = bits & exponent_mask;
    if masked_exponent != 0 && masked_exponent != exponent_mask {
        return None;
    }

    let inverse = bits ^ (bits << 1);
    if (inverse & (1_u64 << 62)) == 0 {
        return None;
    }

    let sign = ((bits & 0x8000_0000_0000_0000_u64) >> 56) as u8;
    let expb2 = ((bits & 0x2000_0000_0000_0000_u64) >> 55) as u8;
    let low6 = ((bits >> 48) & 0x3F) as u8;
    Some(sign | expb2 | low6)
}
