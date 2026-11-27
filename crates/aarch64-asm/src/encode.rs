#![allow(clippy::too_many_arguments)]

#[inline(always)]
const fn r(v: u32) -> u32 {
    v & 0x1F
}

// === Data Processing (Register) ===

#[inline(always)]
pub fn add_shifted(sf: u32, rd: u32, rn: u32, rm: u32, shift: u32, imm6: u32) -> u32 {
    (sf << 31)
        | 0x0B000000
        | (shift << 22)
        | (r(rm) << 16)
        | ((imm6 & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn adds_shifted(sf: u32, rd: u32, rn: u32, rm: u32, shift: u32, imm6: u32) -> u32 {
    (sf << 31)
        | 0x2B000000
        | (shift << 22)
        | (r(rm) << 16)
        | ((imm6 & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn sub_shifted(sf: u32, rd: u32, rn: u32, rm: u32, shift: u32, imm6: u32) -> u32 {
    (sf << 31)
        | 0x4B000000
        | (shift << 22)
        | (r(rm) << 16)
        | ((imm6 & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn subs_shifted(sf: u32, rd: u32, rn: u32, rm: u32, shift: u32, imm6: u32) -> u32 {
    (sf << 31)
        | 0x6B000000
        | (shift << 22)
        | (r(rm) << 16)
        | ((imm6 & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn add_ext(sf: u32, rd: u32, rn: u32, rm: u32, ext: u32, imm3: u32) -> u32 {
    (sf << 31)
        | 0x0B200000
        | (r(rm) << 16)
        | ((ext & 7) << 13)
        | ((imm3 & 7) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn adds_ext(sf: u32, rd: u32, rn: u32, rm: u32, ext: u32, imm3: u32) -> u32 {
    (sf << 31)
        | 0x2B200000
        | (r(rm) << 16)
        | ((ext & 7) << 13)
        | ((imm3 & 7) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn sub_ext(sf: u32, rd: u32, rn: u32, rm: u32, ext: u32, imm3: u32) -> u32 {
    (sf << 31)
        | 0x4B200000
        | (r(rm) << 16)
        | ((ext & 7) << 13)
        | ((imm3 & 7) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn subs_ext(sf: u32, rd: u32, rn: u32, rm: u32, ext: u32, imm3: u32) -> u32 {
    (sf << 31)
        | 0x6B200000
        | (r(rm) << 16)
        | ((ext & 7) << 13)
        | ((imm3 & 7) << 10)
        | (r(rn) << 5)
        | r(rd)
}

// === Add/Sub Immediate ===

#[inline(always)]
pub fn add_imm(sf: u32, rd: u32, rn: u32, imm12: u32, shift: u32) -> u32 {
    (sf << 31) | 0x11000000 | ((shift & 1) << 22) | ((imm12 & 0xFFF) << 10) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn adds_imm(sf: u32, rd: u32, rn: u32, imm12: u32, shift: u32) -> u32 {
    (sf << 31) | 0x31000000 | ((shift & 1) << 22) | ((imm12 & 0xFFF) << 10) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn sub_imm(sf: u32, rd: u32, rn: u32, imm12: u32, shift: u32) -> u32 {
    (sf << 31) | 0x51000000 | ((shift & 1) << 22) | ((imm12 & 0xFFF) << 10) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn subs_imm(sf: u32, rd: u32, rn: u32, imm12: u32, shift: u32) -> u32 {
    (sf << 31) | 0x71000000 | ((shift & 1) << 22) | ((imm12 & 0xFFF) << 10) | (r(rn) << 5) | r(rd)
}

// === Logical (Shifted Register) ===

#[inline(always)]
pub fn and_shifted(sf: u32, rd: u32, rn: u32, rm: u32, shift: u32, imm6: u32) -> u32 {
    (sf << 31)
        | 0x0A000000
        | (shift << 22)
        | (r(rm) << 16)
        | ((imm6 & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn ands_shifted(sf: u32, rd: u32, rn: u32, rm: u32, shift: u32, imm6: u32) -> u32 {
    (sf << 31)
        | 0x6A000000
        | (shift << 22)
        | (r(rm) << 16)
        | ((imm6 & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn orr_shifted(sf: u32, rd: u32, rn: u32, rm: u32, shift: u32, imm6: u32) -> u32 {
    (sf << 31)
        | 0x2A000000
        | (shift << 22)
        | (r(rm) << 16)
        | ((imm6 & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn orn_shifted(sf: u32, rd: u32, rn: u32, rm: u32, shift: u32, imm6: u32) -> u32 {
    (sf << 31)
        | 0x2A200000
        | (shift << 22)
        | (r(rm) << 16)
        | ((imm6 & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn eor_shifted(sf: u32, rd: u32, rn: u32, rm: u32, shift: u32, imm6: u32) -> u32 {
    (sf << 31)
        | 0x4A000000
        | (shift << 22)
        | (r(rm) << 16)
        | ((imm6 & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn eon_shifted(sf: u32, rd: u32, rn: u32, rm: u32, shift: u32, imm6: u32) -> u32 {
    (sf << 31)
        | 0x4A200000
        | (shift << 22)
        | (r(rm) << 16)
        | ((imm6 & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn bic_shifted(sf: u32, rd: u32, rn: u32, rm: u32, shift: u32, imm6: u32) -> u32 {
    (sf << 31)
        | 0x0A200000
        | (shift << 22)
        | (r(rm) << 16)
        | ((imm6 & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn bics_shifted(sf: u32, rd: u32, rn: u32, rm: u32, shift: u32, imm6: u32) -> u32 {
    (sf << 31)
        | 0x6A200000
        | (shift << 22)
        | (r(rm) << 16)
        | ((imm6 & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

// === Logical (Immediate) ===

#[inline(always)]
pub fn and_imm(sf: u32, rd: u32, rn: u32, n: u32, immr: u32, imms: u32) -> u32 {
    (sf << 31)
        | 0x12000000
        | ((n & 1) << 22)
        | ((immr & 0x3F) << 16)
        | ((imms & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn ands_imm(sf: u32, rd: u32, rn: u32, n: u32, immr: u32, imms: u32) -> u32 {
    (sf << 31)
        | 0x72000000
        | ((n & 1) << 22)
        | ((immr & 0x3F) << 16)
        | ((imms & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn orr_imm(sf: u32, rd: u32, rn: u32, n: u32, immr: u32, imms: u32) -> u32 {
    (sf << 31)
        | 0x32000000
        | ((n & 1) << 22)
        | ((immr & 0x3F) << 16)
        | ((imms & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn eor_imm(sf: u32, rd: u32, rn: u32, n: u32, immr: u32, imms: u32) -> u32 {
    (sf << 31)
        | 0x52000000
        | ((n & 1) << 22)
        | ((immr & 0x3F) << 16)
        | ((imms & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

// === ADC/SBC ===

#[inline(always)]
pub fn adc(sf: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (sf << 31) | 0x1A000000 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn adcs(sf: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (sf << 31) | 0x3A000000 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn sbc(sf: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (sf << 31) | 0x5A000000 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn sbcs(sf: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (sf << 31) | 0x7A000000 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

// === Conditional Compare ===

#[inline(always)]
pub fn ccmp_reg(sf: u32, rn: u32, rm: u32, nzcv: u32, cond: u32) -> u32 {
    (sf << 31) | 0x7A400000 | (r(rm) << 16) | ((cond & 0xF) << 12) | (r(rn) << 5) | (nzcv & 0xF)
}

#[inline(always)]
pub fn ccmp_imm(sf: u32, rn: u32, imm5: u32, nzcv: u32, cond: u32) -> u32 {
    (sf << 31)
        | 0x7A400800
        | ((imm5 & 0x1F) << 16)
        | ((cond & 0xF) << 12)
        | (r(rn) << 5)
        | (nzcv & 0xF)
}

#[inline(always)]
pub fn ccmn_reg(sf: u32, rn: u32, rm: u32, nzcv: u32, cond: u32) -> u32 {
    (sf << 31) | 0x3A400000 | (r(rm) << 16) | ((cond & 0xF) << 12) | (r(rn) << 5) | (nzcv & 0xF)
}

#[inline(always)]
pub fn ccmn_imm(sf: u32, rn: u32, imm5: u32, nzcv: u32, cond: u32) -> u32 {
    (sf << 31)
        | 0x3A400800
        | ((imm5 & 0x1F) << 16)
        | ((cond & 0xF) << 12)
        | (r(rn) << 5)
        | (nzcv & 0xF)
}

// === Conditional Select ===

#[inline(always)]
pub fn csel(sf: u32, rd: u32, rn: u32, rm: u32, cond: u32) -> u32 {
    (sf << 31) | 0x1A800000 | (r(rm) << 16) | ((cond & 0xF) << 12) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn csinc(sf: u32, rd: u32, rn: u32, rm: u32, cond: u32) -> u32 {
    (sf << 31) | 0x1A800400 | (r(rm) << 16) | ((cond & 0xF) << 12) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn csinv(sf: u32, rd: u32, rn: u32, rm: u32, cond: u32) -> u32 {
    (sf << 31) | 0x5A800000 | (r(rm) << 16) | ((cond & 0xF) << 12) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn csneg(sf: u32, rd: u32, rn: u32, rm: u32, cond: u32) -> u32 {
    (sf << 31) | 0x5A800400 | (r(rm) << 16) | ((cond & 0xF) << 12) | (r(rn) << 5) | r(rd)
}

// === Multiply ===

#[inline(always)]
pub fn madd(sf: u32, rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    (sf << 31) | 0x1B000000 | (r(rm) << 16) | (r(ra) << 10) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn msub(sf: u32, rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    (sf << 31) | 0x1B008000 | (r(rm) << 16) | (r(ra) << 10) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn smull(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9B200000 | (r(rm) << 16) | (31 << 10) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn umull(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9BA00000 | (r(rm) << 16) | (31 << 10) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn smulh(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9B400000 | (r(rm) << 16) | (31 << 10) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn umulh(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9BC00000 | (r(rm) << 16) | (31 << 10) | (r(rn) << 5) | r(rd)
}

// === Divide ===

#[inline(always)]
pub fn sdiv(sf: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (sf << 31) | 0x1AC00C00 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn udiv(sf: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (sf << 31) | 0x1AC00800 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

// === Variable Shift ===

#[inline(always)]
pub fn lslv(sf: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (sf << 31) | 0x1AC02000 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn lsrv(sf: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (sf << 31) | 0x1AC02400 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn asrv(sf: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (sf << 31) | 0x1AC02800 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn rorv(sf: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (sf << 31) | 0x1AC02C00 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

// === Bitfield ===

#[inline(always)]
pub fn sbfm(sf: u32, rd: u32, rn: u32, immr: u32, imms: u32) -> u32 {
    (sf << 31)
        | (sf << 22)
        | 0x13000000
        | ((immr & 0x3F) << 16)
        | ((imms & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn ubfm(sf: u32, rd: u32, rn: u32, immr: u32, imms: u32) -> u32 {
    (sf << 31)
        | (sf << 22)
        | 0x53000000
        | ((immr & 0x3F) << 16)
        | ((imms & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn bfm(sf: u32, rd: u32, rn: u32, immr: u32, imms: u32) -> u32 {
    (sf << 31)
        | (sf << 22)
        | 0x33000000
        | ((immr & 0x3F) << 16)
        | ((imms & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn extr(sf: u32, rd: u32, rn: u32, rm: u32, imms: u32) -> u32 {
    (sf << 31)
        | (sf << 22)
        | 0x13800000
        | (r(rm) << 16)
        | ((imms & 0x3F) << 10)
        | (r(rn) << 5)
        | r(rd)
}

// === Bit Manipulation ===

#[inline(always)]
pub fn clz(sf: u32, rd: u32, rn: u32) -> u32 {
    (sf << 31) | 0x5AC01000 | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn rbit(sf: u32, rd: u32, rn: u32) -> u32 {
    (sf << 31) | 0x5AC00000 | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn rev16_gpr(sf: u32, rd: u32, rn: u32) -> u32 {
    (sf << 31) | 0x5AC00400 | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn rev32(rd: u32, rn: u32) -> u32 {
    0xDAC00800 | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn rev_w(rd: u32, rn: u32) -> u32 {
    0x5AC00800 | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn rev_x(rd: u32, rn: u32) -> u32 {
    0xDAC00C00 | (r(rn) << 5) | r(rd)
}

// === PC-relative Addressing ===

/// Encode `ADR Xd, label` from a signed byte displacement.
#[inline(always)]
pub fn adr(rd: u32, imm21: i32) -> u32 {
    let imm21 = (imm21 as u32) & 0x001F_FFFF;
    0x1000_0000 | ((imm21 & 3) << 29) | (((imm21 >> 2) & 0x7_FFFF) << 5) | r(rd)
}

/// Encode `ADRP Xd, label` from a signed page displacement.
#[inline(always)]
pub fn adrp(rd: u32, imm21: i32) -> u32 {
    let imm21 = (imm21 as u32) & 0x001F_FFFF;
    0x9000_0000 | ((imm21 & 3) << 29) | (((imm21 >> 2) & 0x7_FFFF) << 5) | r(rd)
}

/// Encode `LDR Wt/Xt, label` from a signed word displacement.
#[inline(always)]
pub fn ldr_literal(sf: u32, rt: u32, imm19: i32) -> u32 {
    ((sf & 1) << 30) | 0x1800_0000 | (((imm19 as u32) & 0x7_FFFF) << 5) | r(rt)
}

/// Encode `LDR St/Dt/Qt, label` from a signed word displacement.
#[inline(always)]
pub fn ldr_simd_literal(opc: u32, rt: u32, imm19: i32) -> u32 {
    ((opc & 3) << 30) | 0x1C00_0000 | (((imm19 as u32) & 0x7_FFFF) << 5) | r(rt)
}

// === Branch ===

#[inline(always)]
pub fn b(imm26: i32) -> u32 {
    0x14000000 | ((imm26 as u32) & 0x03FFFFFF)
}

#[inline(always)]
pub fn bl(imm26: i32) -> u32 {
    0x94000000 | ((imm26 as u32) & 0x03FFFFFF)
}

#[inline(always)]
pub fn br(rn: u32) -> u32 {
    0xD61F0000 | (r(rn) << 5)
}

#[inline(always)]
pub fn blr(rn: u32) -> u32 {
    0xD63F0000 | (r(rn) << 5)
}

#[inline(always)]
pub fn ret(rn: u32) -> u32 {
    0xD65F0000 | (r(rn) << 5)
}

#[inline(always)]
pub fn b_cond(cond: u32, imm19: i32) -> u32 {
    0x54000000 | (((imm19 as u32) & 0x7FFFF) << 5) | (cond & 0xF)
}

#[inline(always)]
pub fn cbz(sf: u32, rt: u32, imm19: i32) -> u32 {
    (sf << 31) | 0x34000000 | (((imm19 as u32) & 0x7FFFF) << 5) | r(rt)
}

#[inline(always)]
pub fn cbnz(sf: u32, rt: u32, imm19: i32) -> u32 {
    (sf << 31) | 0x35000000 | (((imm19 as u32) & 0x7FFFF) << 5) | r(rt)
}

#[inline(always)]
pub fn tbz(b5: u32, b40: u32, rt: u32, imm14: i32) -> u32 {
    (b5 << 31) | 0x36000000 | ((b40 & 0x1F) << 19) | (((imm14 as u32) & 0x3FFF) << 5) | r(rt)
}

#[inline(always)]
pub fn tbnz(b5: u32, b40: u32, rt: u32, imm14: i32) -> u32 {
    (b5 << 31) | 0x37000000 | ((b40 & 0x1F) << 19) | (((imm14 as u32) & 0x3FFF) << 5) | r(rt)
}

#[inline(always)]
pub fn nop() -> u32 {
    0xD503201F
}

#[inline(always)]
pub fn yield_hint() -> u32 {
    0xD503203F
}

#[inline(always)]
pub fn hlt(imm16: u32) -> u32 {
    0xD4400000 | ((imm16 & 0xffff) << 5)
}

#[inline(always)]
pub fn brk(imm16: u32) -> u32 {
    0xD4200000 | ((imm16 & 0xffff) << 5)
}

#[inline(always)]
pub fn clrex() -> u32 {
    0xD5033F5F
}

#[inline(always)]
pub fn wfet(rt: u32) -> u32 {
    0xD5031000 | r(rt)
}

#[inline(always)]
pub fn wfit(rt: u32) -> u32 {
    0xD5031020 | r(rt)
}

// === Load/Store Register (Unsigned Offset) ===

#[inline(always)]
pub fn ldr_uoff(sf: u32, rt: u32, rn: u32, imm12: u32) -> u32 {
    let size = if sf != 0 { 3u32 } else { 2u32 };
    (size << 30) | 0x39400000 | ((imm12 & 0xFFF) << 10) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldrb_uoff(rt: u32, rn: u32, imm12: u32) -> u32 {
    0x39400000 | ((imm12 & 0xFFF) << 10) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldrh_uoff(rt: u32, rn: u32, imm12: u32) -> u32 {
    0x79400000 | ((imm12 & 0xFFF) << 10) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldrsb_uoff(sf: u32, rt: u32, rn: u32, imm12: u32) -> u32 {
    let opc = if sf != 0 { 2u32 } else { 3u32 };
    0x39000000 | (opc << 22) | ((imm12 & 0xFFF) << 10) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldrsh_uoff(sf: u32, rt: u32, rn: u32, imm12: u32) -> u32 {
    let opc = if sf != 0 { 2u32 } else { 3u32 };
    0x79000000 | (opc << 22) | ((imm12 & 0xFFF) << 10) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldrsw_uoff(rt: u32, rn: u32, imm12: u32) -> u32 {
    0xB9800000 | ((imm12 & 0xFFF) << 10) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn str_uoff(sf: u32, rt: u32, rn: u32, imm12: u32) -> u32 {
    let size = if sf != 0 { 3u32 } else { 2u32 };
    (size << 30) | 0x39000000 | ((imm12 & 0xFFF) << 10) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn strb_uoff(rt: u32, rn: u32, imm12: u32) -> u32 {
    0x39000000 | ((imm12 & 0xFFF) << 10) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn strh_uoff(rt: u32, rn: u32, imm12: u32) -> u32 {
    0x79000000 | ((imm12 & 0xFFF) << 10) | (r(rn) << 5) | r(rt)
}

// === Load/Store Register (Register Offset) ===

#[inline(always)]
pub fn ldr_reg(sf: u32, rt: u32, rn: u32, rm: u32, ext: u32, s: u32) -> u32 {
    let size = if sf != 0 { 3u32 } else { 2u32 };
    (size << 30)
        | 0x38600800
        | (r(rm) << 16)
        | ((ext & 7) << 13)
        | ((s & 1) << 12)
        | (r(rn) << 5)
        | r(rt)
}

#[inline(always)]
pub fn ldrb_reg(rt: u32, rn: u32, rm: u32, ext: u32, s: u32) -> u32 {
    0x38600800 | (r(rm) << 16) | ((ext & 7) << 13) | ((s & 1) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldrh_reg(rt: u32, rn: u32, rm: u32, ext: u32, s: u32) -> u32 {
    0x78600800 | (r(rm) << 16) | ((ext & 7) << 13) | ((s & 1) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldrsb_reg(sf: u32, rt: u32, rn: u32, rm: u32, ext: u32, s: u32) -> u32 {
    let opc = if sf != 0 { 2u32 } else { 3u32 };
    0x38200800
        | (opc << 22)
        | (r(rm) << 16)
        | ((ext & 7) << 13)
        | ((s & 1) << 12)
        | (r(rn) << 5)
        | r(rt)
}

#[inline(always)]
pub fn ldrsh_reg(sf: u32, rt: u32, rn: u32, rm: u32, ext: u32, s: u32) -> u32 {
    let opc = if sf != 0 { 2u32 } else { 3u32 };
    0x78200800
        | (opc << 22)
        | (r(rm) << 16)
        | ((ext & 7) << 13)
        | ((s & 1) << 12)
        | (r(rn) << 5)
        | r(rt)
}

#[inline(always)]
pub fn ldrsw_reg(rt: u32, rn: u32, rm: u32, ext: u32, s: u32) -> u32 {
    0xB8A00800 | (r(rm) << 16) | ((ext & 7) << 13) | ((s & 1) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn str_reg(sf: u32, rt: u32, rn: u32, rm: u32, ext: u32, s: u32) -> u32 {
    let size = if sf != 0 { 3u32 } else { 2u32 };
    (size << 30)
        | 0x38200800
        | (r(rm) << 16)
        | ((ext & 7) << 13)
        | ((s & 1) << 12)
        | (r(rn) << 5)
        | r(rt)
}

#[inline(always)]
pub fn strb_reg(rt: u32, rn: u32, rm: u32, ext: u32, s: u32) -> u32 {
    0x38200800 | (r(rm) << 16) | ((ext & 7) << 13) | ((s & 1) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn strh_reg(rt: u32, rn: u32, rm: u32, ext: u32, s: u32) -> u32 {
    0x78200800 | (r(rm) << 16) | ((ext & 7) << 13) | ((s & 1) << 12) | (r(rn) << 5) | r(rt)
}

// === Load/Store Unscaled ===

#[inline(always)]
pub fn ldur(sf: u32, rt: u32, rn: u32, imm9: i32) -> u32 {
    let size = if sf != 0 { 3u32 } else { 2u32 };
    (size << 30) | 0x38400000 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldurb(rt: u32, rn: u32, imm9: i32) -> u32 {
    0x38400000 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldurh(rt: u32, rn: u32, imm9: i32) -> u32 {
    (1u32 << 30) | 0x38400000 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldursb(sf: u32, rt: u32, rn: u32, imm9: i32) -> u32 {
    let opc = if sf != 0 { 2u32 } else { 3u32 };
    0x38000000 | (opc << 22) | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldursh(sf: u32, rt: u32, rn: u32, imm9: i32) -> u32 {
    let opc = if sf != 0 { 2u32 } else { 3u32 };
    0x78000000 | (opc << 22) | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldursw(rt: u32, rn: u32, imm9: i32) -> u32 {
    0xB8800000 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn stur(sf: u32, rt: u32, rn: u32, imm9: i32) -> u32 {
    let size = if sf != 0 { 3u32 } else { 2u32 };
    (size << 30) | 0x38000000 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn sturb(rt: u32, rn: u32, imm9: i32) -> u32 {
    0x38000000 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn sturh(rt: u32, rn: u32, imm9: i32) -> u32 {
    (1u32 << 30) | 0x38000000 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldr_unsigned(sf: u32, rt: u32, rn: u32, imm12: u32) -> u32 {
    let size = if sf != 0 { 3u32 } else { 2u32 };
    (size << 30) | 0x39400000 | ((imm12 & 0xFFF) << 10) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn str_unsigned(sf: u32, rt: u32, rn: u32, imm12: u32) -> u32 {
    let size = if sf != 0 { 3u32 } else { 2u32 };
    (size << 30) | 0x39000000 | ((imm12 & 0xFFF) << 10) | (r(rn) << 5) | r(rt)
}

// === Load/Store Pair ===

#[inline(always)]
pub fn ldp_off(sf: u32, rt: u32, rt2: u32, rn: u32, imm7: i32) -> u32 {
    let opc = if sf != 0 { 2u32 } else { 0u32 };
    (opc << 30)
        | 0x29400000
        | (((imm7 as u32) & 0x7F) << 15)
        | (r(rt2) << 10)
        | (r(rn) << 5)
        | r(rt)
}

#[inline(always)]
pub fn stp_off(sf: u32, rt: u32, rt2: u32, rn: u32, imm7: i32) -> u32 {
    let opc = if sf != 0 { 2u32 } else { 0u32 };
    (opc << 30)
        | 0x29000000
        | (((imm7 as u32) & 0x7F) << 15)
        | (r(rt2) << 10)
        | (r(rn) << 5)
        | r(rt)
}

#[inline(always)]
pub fn ldp_pre(sf: u32, rt: u32, rt2: u32, rn: u32, imm7: i32) -> u32 {
    let opc = if sf != 0 { 2u32 } else { 0u32 };
    (opc << 30)
        | 0x29C00000
        | (((imm7 as u32) & 0x7F) << 15)
        | (r(rt2) << 10)
        | (r(rn) << 5)
        | r(rt)
}

#[inline(always)]
pub fn stp_pre(sf: u32, rt: u32, rt2: u32, rn: u32, imm7: i32) -> u32 {
    let opc = if sf != 0 { 2u32 } else { 0u32 };
    (opc << 30)
        | 0x29800000
        | (((imm7 as u32) & 0x7F) << 15)
        | (r(rt2) << 10)
        | (r(rn) << 5)
        | r(rt)
}

#[inline(always)]
pub fn ldp_post(sf: u32, rt: u32, rt2: u32, rn: u32, imm7: i32) -> u32 {
    let opc = if sf != 0 { 2u32 } else { 0u32 };
    (opc << 30)
        | 0x28C00000
        | (((imm7 as u32) & 0x7F) << 15)
        | (r(rt2) << 10)
        | (r(rn) << 5)
        | r(rt)
}

#[inline(always)]
pub fn stp_post(sf: u32, rt: u32, rt2: u32, rn: u32, imm7: i32) -> u32 {
    let opc = if sf != 0 { 2u32 } else { 0u32 };
    (opc << 30)
        | 0x28800000
        | (((imm7 as u32) & 0x7F) << 15)
        | (r(rt2) << 10)
        | (r(rn) << 5)
        | r(rt)
}

// === Pre/Post Index Load/Store ===

#[inline(always)]
pub fn ldr_pre(sf: u32, rt: u32, rn: u32, imm9: i32) -> u32 {
    let size = if sf != 0 { 3u32 } else { 2u32 };
    (size << 30) | 0x38400C00 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldr_post(sf: u32, rt: u32, rn: u32, imm9: i32) -> u32 {
    let size = if sf != 0 { 3u32 } else { 2u32 };
    (size << 30) | 0x38400400 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldrb_post(rt: u32, rn: u32, imm9: i32) -> u32 {
    0x38400400 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldrh_post(rt: u32, rn: u32, imm9: i32) -> u32 {
    0x78400400 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn str_pre(sf: u32, rt: u32, rn: u32, imm9: i32) -> u32 {
    let size = if sf != 0 { 3u32 } else { 2u32 };
    (size << 30) | 0x38000C00 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn strb_pre(rt: u32, rn: u32, imm9: i32) -> u32 {
    0x38000C00 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn strh_pre(rt: u32, rn: u32, imm9: i32) -> u32 {
    0x78000C00 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn str_post(sf: u32, rt: u32, rn: u32, imm9: i32) -> u32 {
    let size = if sf != 0 { 3u32 } else { 2u32 };
    (size << 30) | 0x38000400 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn strb_post(rt: u32, rn: u32, imm9: i32) -> u32 {
    0x38000400 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn strh_post(rt: u32, rn: u32, imm9: i32) -> u32 {
    0x78000400 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

// === Prefetch ===

#[inline(always)]
pub fn prfm_uoff(rt: u32, rn: u32, imm12: u32) -> u32 {
    0xF9800000 | ((imm12 & 0xFFF) << 10) | (r(rn) << 5) | (rt & 0x1F)
}

// === System ===

#[inline(always)]
pub fn mrs(rt: u32, sysreg: u32) -> u32 {
    0xD5200000 | ((sysreg & 0xFFFF) << 5) | r(rt)
}

pub const FPCR_SYSREG: u32 = (3 << 14) | (3 << 11) | (4 << 7) | (4 << 3);
pub const FPSR_SYSREG: u32 = FPCR_SYSREG | 1;
pub const NZCV_SYSREG: u32 = (3 << 14) | (3 << 11) | (4 << 7) | (2 << 3);

#[inline(always)]
pub fn msr(sysreg: u32, rt: u32) -> u32 {
    0xD5000000 | ((sysreg & 0xFFFF) << 5) | r(rt)
}

#[inline(always)]
pub fn dmb(crm: u32) -> u32 {
    0xD5033000 | ((crm & 0xF) << 8) | 0xBF
}

#[inline(always)]
pub fn dsb(crm: u32) -> u32 {
    0xD5033000 | ((crm & 0xF) << 8) | 0x9F
}

#[inline(always)]
pub fn isb() -> u32 {
    0xD5033FDF
}

#[inline(always)]
pub fn dc_cvac(rt: u32) -> u32 {
    0xD50B7A20 | r(rt)
}

#[inline(always)]
pub fn dc_civac(rt: u32) -> u32 {
    0xD50B7E20 | r(rt)
}

#[inline(always)]
pub fn cfinv() -> u32 {
    0xD500401F
}

#[inline(always)]
pub fn axflag() -> u32 {
    0xD500405F
}

#[inline(always)]
pub fn rmif(rn: u32, shift: u32, mask: u32) -> u32 {
    0xBA000400 | ((shift & 0x3F) << 15) | (r(rn) << 5) | (mask & 0xF)
}

#[inline(always)]
pub fn setf8(rn: u32) -> u32 {
    0x3A00080D | (r(rn) << 5)
}

#[inline(always)]
pub fn setf16(rn: u32) -> u32 {
    0x3A00480D | (r(rn) << 5)
}

// === Move Wide ===

#[inline(always)]
pub fn movz(sf: u32, rd: u32, imm16: u32, hw: u32) -> u32 {
    (sf << 31) | 0x52800000 | ((hw & 3) << 21) | ((imm16 & 0xFFFF) << 5) | r(rd)
}

#[inline(always)]
pub fn movk(sf: u32, rd: u32, imm16: u32, hw: u32) -> u32 {
    (sf << 31) | 0x72800000 | ((hw & 3) << 21) | ((imm16 & 0xFFFF) << 5) | r(rd)
}

#[inline(always)]
pub fn movn(sf: u32, rd: u32, imm16: u32, hw: u32) -> u32 {
    (sf << 31) | 0x12800000 | ((hw & 3) << 21) | ((imm16 & 0xFFFF) << 5) | r(rd)
}

// === CRC32 ===

#[inline(always)]
pub fn crc32b(rd: u32, rn: u32, rm: u32) -> u32 {
    0x1AC04000 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn crc32h(rd: u32, rn: u32, rm: u32) -> u32 {
    0x1AC04400 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn crc32w(rd: u32, rn: u32, rm: u32) -> u32 {
    0x1AC04800 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn crc32x(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9AC04C00 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn crc32cb(rd: u32, rn: u32, rm: u32) -> u32 {
    0x1AC05000 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn crc32ch(rd: u32, rn: u32, rm: u32) -> u32 {
    0x1AC05400 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn crc32cw(rd: u32, rn: u32, rm: u32) -> u32 {
    0x1AC05800 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn crc32cx(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9AC05C00 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

// === Atomic (LSE) ===

#[inline(always)]
fn atomic_memop(size: u32, base: u32, rs: u32, rn: u32, rt: u32) -> u32 {
    (size << 30) | base | (r(rs) << 16) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldaddal(size: u32, rs: u32, rt: u32, rn: u32) -> u32 {
    atomic_memop(size, 0x38E00000, rs, rn, rt)
}

#[inline(always)]
pub fn ldclral(size: u32, rs: u32, rt: u32, rn: u32) -> u32 {
    atomic_memop(size, 0x38E01000, rs, rn, rt)
}

#[inline(always)]
pub fn ldeoral(size: u32, rs: u32, rt: u32, rn: u32) -> u32 {
    atomic_memop(size, 0x38E02000, rs, rn, rt)
}

#[inline(always)]
pub fn ldsetal(size: u32, rs: u32, rt: u32, rn: u32) -> u32 {
    atomic_memop(size, 0x38E03000, rs, rn, rt)
}

#[inline(always)]
pub fn swpal(size: u32, rs: u32, rt: u32, rn: u32) -> u32 {
    atomic_memop(size, 0x38E08000, rs, rn, rt)
}

#[inline(always)]
pub fn casal(size: u32, rs: u32, rt: u32, rn: u32) -> u32 {
    (size << 30) | 0x08A0FC00 | (1 << 22) | (r(rs) << 16) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn caspal(sf: u32, rs: u32, rt: u32, rn: u32) -> u32 {
    0x0860FC00 | ((sf & 1) << 30) | (r(rs) << 16) | (r(rn) << 5) | r(rt)
}

// === Exclusive Load/Store ===

#[inline(always)]
pub fn ldaxr(size: u32, rt: u32, rn: u32) -> u32 {
    (size << 30) | 0x085FFC00 | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn stlxr(size: u32, rs: u32, rt: u32, rn: u32) -> u32 {
    (size << 30) | 0x0800FC00 | (r(rs) << 16) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldaxp(sf: u32, rt: u32, rt2: u32, rn: u32) -> u32 {
    0x887F8000 | ((sf & 1) << 30) | (r(rt2) << 10) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn stlxp(sf: u32, rs: u32, rt: u32, rt2: u32, rn: u32) -> u32 {
    0x88208000 | ((sf & 1) << 30) | (r(rs) << 16) | (r(rt2) << 10) | (r(rn) << 5) | r(rt)
}

// === Acquire/Release Load/Store ===

#[inline(always)]
pub fn ldar(size: u32, rt: u32, rn: u32) -> u32 {
    (size << 30) | 0x08DFFC00 | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn stlr(size: u32, rt: u32, rn: u32) -> u32 {
    (size << 30) | 0x089FFC00 | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldapr(size: u32, rt: u32, rn: u32) -> u32 {
    (size << 30) | 0x38BFC000 | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldapur(size: u32, rt: u32, rn: u32, imm9: i32) -> u32 {
    (size << 30) | 0x19400000 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldapursb(sf: u32, rt: u32, rn: u32, imm9: i32) -> u32 {
    let opc = if sf != 0 { 2u32 } else { 3u32 };
    0x19000000 | (opc << 22) | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldapursh(sf: u32, rt: u32, rn: u32, imm9: i32) -> u32 {
    let opc = if sf != 0 { 2u32 } else { 3u32 };
    0x59000000 | (opc << 22) | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldapursw(rt: u32, rn: u32, imm9: i32) -> u32 {
    0x99800000 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn stlur(size: u32, rt: u32, rn: u32, imm9: i32) -> u32 {
    (size << 30) | 0x19000000 | (((imm9 as u32) & 0x1FF) << 12) | (r(rn) << 5) | r(rt)
}

// === SIMD 3-Same ===

#[inline(always)]
fn simd_3same(q: u32, u: u32, size: u32, opcode: u32, rm: u32, rn: u32, rd: u32) -> u32 {
    (q << 30)
        | (u << 29)
        | 0x0E200400
        | ((size & 3) << 22)
        | (r(rm) << 16)
        | ((opcode & 0x1F) << 11)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn add_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 0, size, 0b10000, rm, rn, rd)
}

#[inline(always)]
pub fn sub_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 1, size, 0b10000, rm, rn, rd)
}

#[inline(always)]
pub fn and_vec(q: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 0, 0, 0b00011, rm, rn, rd)
}

#[inline(always)]
pub fn orr_vec(q: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 0, 2, 0b00011, rm, rn, rd)
}

#[inline(always)]
pub fn eor_vec(q: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 1, 0, 0b00011, rm, rn, rd)
}

#[inline(always)]
pub fn bsl_vec(q: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 1, 1, 0b00011, rm, rn, rd)
}

#[inline(always)]
pub fn bit_vec(q: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 1, 2, 0b00011, rm, rn, rd)
}

#[inline(always)]
pub fn bif_vec(q: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 1, 3, 0b00011, rm, rn, rd)
}

#[inline(always)]
pub fn cmeq_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 1, size, 0b10001, rm, rn, rd)
}

#[inline(always)]
pub fn cmgt_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 0, size, 0b00110, rm, rn, rd)
}

#[inline(always)]
pub fn cmhi_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 1, size, 0b00110, rm, rn, rd)
}

#[inline(always)]
pub fn cmge_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 0, size, 0b00111, rm, rn, rd)
}

#[inline(always)]
pub fn cmhs_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 1, size, 0b00111, rm, rn, rd)
}

#[inline(always)]
pub fn addp_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 0, size, 0b10111, rm, rn, rd)
}

#[inline(always)]
pub fn smax_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 0, size, 0b01100, rm, rn, rd)
}

#[inline(always)]
pub fn smin_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 0, size, 0b01101, rm, rn, rd)
}

#[inline(always)]
pub fn umax_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 1, size, 0b01100, rm, rn, rd)
}

#[inline(always)]
pub fn umin_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 1, size, 0b01101, rm, rn, rd)
}

#[inline(always)]
pub fn sqadd_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 0, size, 0b00001, rm, rn, rd)
}

#[inline(always)]
pub fn uqadd_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 1, size, 0b00001, rm, rn, rd)
}

#[inline(always)]
pub fn sqsub_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 0, size, 0b00101, rm, rn, rd)
}

#[inline(always)]
pub fn uqsub_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 1, size, 0b00101, rm, rn, rd)
}

#[inline(always)]
pub fn sqrdmulh_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 1, size, 0b10110, rm, rn, rd)
}

#[inline(always)]
pub fn sshl_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 0, size, 0b01000, rm, rn, rd)
}

#[inline(always)]
pub fn ushl_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 1, size, 0b01000, rm, rn, rd)
}

#[inline(always)]
pub fn urhadd_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 1, size, 0b00010, rm, rn, rd)
}

#[inline(always)]
pub fn uabd_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 1, size, 0b01110, rm, rn, rd)
}

#[inline(always)]
pub fn mul_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3same(q, 0, size, 0b10011, rm, rn, rd)
}

// === SIMD 3-Different ===

#[inline(always)]
fn simd_3diff(q: u32, u: u32, size: u32, opcode: u32, rm: u32, rn: u32, rd: u32) -> u32 {
    (q << 30)
        | (u << 29)
        | 0x0E200000
        | ((size & 3) << 22)
        | (r(rm) << 16)
        | ((opcode & 0xF) << 12)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn smull_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3diff(q, 0, size, 0b1100, rm, rn, rd)
}

#[inline(always)]
pub fn umull_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3diff(q, 1, size, 0b1100, rm, rn, rd)
}

#[inline(always)]
pub fn pmull_vec(q: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3diff(q, 0, 3, 0b1110, rm, rn, rd)
}

#[inline(always)]
pub fn uabdl_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_3diff(q, 1, size, 0b0111, rm, rn, rd)
}

// === SIMD 2-Register Misc ===

#[inline(always)]
fn simd_2misc(q: u32, u: u32, size: u32, opcode: u32, rn: u32, rd: u32) -> u32 {
    (q << 30)
        | (u << 29)
        | 0x0E200800
        | ((size & 3) << 22)
        | ((opcode & 0x1F) << 12)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn abs_vec(q: u32, size: u32, rd: u32, rn: u32) -> u32 {
    simd_2misc(q, 0, size, 0b01011, rn, rd)
}

#[inline(always)]
pub fn neg_vec(q: u32, size: u32, rd: u32, rn: u32) -> u32 {
    simd_2misc(q, 1, size, 0b01011, rn, rd)
}

#[inline(always)]
pub fn not_vec(q: u32, rd: u32, rn: u32) -> u32 {
    simd_2misc(q, 1, 0, 0b00101, rn, rd)
}

#[inline(always)]
pub fn cnt_vec(q: u32, size: u32, rd: u32, rn: u32) -> u32 {
    simd_2misc(q, 0, size, 0b00101, rn, rd)
}

#[inline(always)]
pub fn cnt_gpr(sf: u32, rd: u32, rn: u32) -> u32 {
    (sf << 31) | 0x5AC01C00 | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn rev64_vec(q: u32, size: u32, rd: u32, rn: u32) -> u32 {
    simd_2misc(q, 0, size, 0b00000, rn, rd)
}

#[inline(always)]
pub fn rev32_vec(q: u32, size: u32, rd: u32, rn: u32) -> u32 {
    simd_2misc(q, 1, size, 0b00000, rn, rd)
}

#[inline(always)]
pub fn saddlp_vec(q: u32, size: u32, rd: u32, rn: u32) -> u32 {
    simd_2misc(q, 0, size, 0b00010, rn, rd)
}

#[inline(always)]
pub fn uaddlp_vec(q: u32, size: u32, rd: u32, rn: u32) -> u32 {
    simd_2misc(q, 1, size, 0b00010, rn, rd)
}

#[inline(always)]
pub fn sqxtn_vec(q: u32, size: u32, rd: u32, rn: u32) -> u32 {
    simd_2misc(q, 0, size, 0b10100, rn, rd)
}

#[inline(always)]
pub fn sqxtun_vec(q: u32, size: u32, rd: u32, rn: u32) -> u32 {
    simd_2misc(q, 1, size, 0b10010, rn, rd)
}

#[inline(always)]
pub fn uqxtn_vec(q: u32, size: u32, rd: u32, rn: u32) -> u32 {
    simd_2misc(q, 1, size, 0b10100, rn, rd)
}

#[inline(always)]
pub fn xtn_vec(q: u32, size: u32, rd: u32, rn: u32) -> u32 {
    simd_2misc(q, 0, size, 0b10010, rn, rd)
}

// === SIMD Across Lanes ===

#[inline(always)]
pub fn addv_vec(q: u32, size: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0E31B800 | ((size & 3) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn umaxv_vec(q: u32, size: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | (1 << 29) | 0x0E30A800 | ((size & 3) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn uminv_vec(q: u32, size: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | (1 << 29) | 0x0E31A800 | ((size & 3) << 22) | (r(rn) << 5) | r(rd)
}

// === SIMD Shift by Immediate ===

#[inline(always)]
pub fn shl_vec(q: u32, immh_immb: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0F005400 | ((immh_immb & 0x7F) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn sli_vec(q: u32, immh_immb: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | (1 << 29) | 0x0F005400 | ((immh_immb & 0x7F) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn uqshl_vec(q: u32, immh_immb: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | (1 << 29) | 0x0F007400 | ((immh_immb & 0x7F) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn sqshl_vec(q: u32, immh_immb: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0F007400 | ((immh_immb & 0x7F) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn sshr_vec(q: u32, immh_immb: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0F000400 | ((immh_immb & 0x7F) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn ushr_vec(q: u32, immh_immb: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | (1 << 29) | 0x0F000400 | ((immh_immb & 0x7F) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn usra_vec(q: u32, immh_immb: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | (1 << 29) | 0x0F001400 | ((immh_immb & 0x7F) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn srshr_vec(q: u32, immh_immb: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0F002400 | ((immh_immb & 0x7F) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn rshrn_vec(q: u32, immh_immb: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0F008C00 | ((immh_immb & 0x7F) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn sqshrn_vec(q: u32, immh_immb: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0F009400 | ((immh_immb & 0x7F) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn uqshrn_vec(q: u32, immh_immb: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | (1 << 29) | 0x0F009400 | ((immh_immb & 0x7F) << 16) | (r(rn) << 5) | r(rd)
}

// === SIMD Permute/Table ===

#[inline(always)]
fn movi_vec(q: u32, cmode: u32, imm8: u32, rd: u32) -> u32 {
    (q << 30)
        | 0x0F000400
        | ((imm8 & 0xE0) << 11)
        | ((cmode & 0xF) << 12)
        | ((imm8 & 0x1F) << 5)
        | r(rd)
}

#[inline(always)]
pub fn movi_byte_vec(q: u32, imm8: u32, rd: u32) -> u32 {
    movi_vec(q, 0xE, imm8, rd)
}

#[inline(always)]
pub fn movi_word_vec(q: u32, imm8: u32, shift: u32, rd: u32) -> u32 {
    debug_assert!(shift <= 24 && shift.is_multiple_of(8));
    movi_vec(q, shift / 4, imm8, rd)
}

#[inline(always)]
pub fn tbl_vec(q: u32, rm: u32, len: u32, rn: u32, rd: u32) -> u32 {
    (q << 30) | 0x0E000000 | (r(rm) << 16) | ((len & 3) << 13) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn tbx_vec(q: u32, rm: u32, len: u32, rn: u32, rd: u32) -> u32 {
    (q << 30) | 0x0E001000 | (r(rm) << 16) | ((len & 3) << 13) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn trn1_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | 0x0E002800 | ((size & 3) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn trn2_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | 0x0E006800 | ((size & 3) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn uzp1_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | 0x0E001800 | ((size & 3) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn uzp2_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | 0x0E005800 | ((size & 3) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn zip1_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | 0x0E003800 | ((size & 3) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn zip2_vec(q: u32, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | 0x0E007800 | ((size & 3) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn ext_vec(q: u32, rd: u32, rn: u32, rm: u32, imm4: u32) -> u32 {
    (q << 30) | 0x2E000000 | (r(rm) << 16) | ((imm4 & 0xF) << 11) | (r(rn) << 5) | r(rd)
}

// === SIMD Scalar/Element ===

#[inline(always)]
pub fn dup_elem(q: u32, imm5: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0E000400 | ((imm5 & 0x1F) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn dup_gpr(q: u32, imm5: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0E000C00 | ((imm5 & 0x1F) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn ins_elem(imm5_dst: u32, imm4_src: u32, rd: u32, rn: u32) -> u32 {
    0x6E000400 | ((imm5_dst & 0x1F) << 16) | ((imm4_src & 0xF) << 11) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn ins_gpr(imm5: u32, rd: u32, rn: u32) -> u32 {
    0x4E001C00 | ((imm5 & 0x1F) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn umov(q: u32, imm5: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0E003C00 | ((imm5 & 0x1F) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn smov(q: u32, imm5: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0E002C00 | ((imm5 & 0x1F) << 16) | (r(rn) << 5) | r(rd)
}

// === SIMD Long/Narrow ===

#[inline(always)]
pub fn sxtl_vec(q: u32, immh_immb: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0F00A400 | ((immh_immb & 0x7F) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn uxtl_vec(q: u32, immh_immb: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | (1 << 29) | 0x0F00A400 | ((immh_immb & 0x7F) << 16) | (r(rn) << 5) | r(rd)
}

// === FP Scalar ===

#[inline(always)]
fn fp_2src(ftype: u32, opcode: u32, rm: u32, rn: u32, rd: u32) -> u32 {
    0x1E200800 | ((ftype & 3) << 22) | (r(rm) << 16) | ((opcode & 0xF) << 12) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fadd_scalar(ftype: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    fp_2src(ftype, 0b0010, rm, rn, rd)
}

#[inline(always)]
pub fn fsub_scalar(ftype: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    fp_2src(ftype, 0b0011, rm, rn, rd)
}

#[inline(always)]
pub fn fmul_scalar(ftype: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    fp_2src(ftype, 0b0000, rm, rn, rd)
}

#[inline(always)]
pub fn fdiv_scalar(ftype: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    fp_2src(ftype, 0b0001, rm, rn, rd)
}

#[inline(always)]
pub fn fmax_scalar(ftype: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    fp_2src(ftype, 0b0100, rm, rn, rd)
}

#[inline(always)]
pub fn fmin_scalar(ftype: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    fp_2src(ftype, 0b0101, rm, rn, rd)
}

#[inline(always)]
fn fp_3src(
    ftype: u32,
    negate_product: u32,
    subtract: u32,
    rd: u32,
    rn: u32,
    rm: u32,
    ra: u32,
) -> u32 {
    0x1F000000
        | ((ftype & 3) << 22)
        | ((negate_product & 1) << 21)
        | (r(rm) << 16)
        | ((subtract & 1) << 15)
        | (r(ra) << 10)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn fmadd_scalar(ftype: u32, rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    fp_3src(ftype, 0, 0, rd, rn, rm, ra)
}

#[inline(always)]
pub fn fmsub_scalar(ftype: u32, rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    fp_3src(ftype, 0, 1, rd, rn, rm, ra)
}

#[inline(always)]
pub fn fnmadd_scalar(ftype: u32, rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    fp_3src(ftype, 1, 0, rd, rn, rm, ra)
}

#[inline(always)]
pub fn fnmsub_scalar(ftype: u32, rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    fp_3src(ftype, 1, 1, rd, rn, rm, ra)
}

#[inline(always)]
pub fn fabs_scalar(ftype: u32, rd: u32, rn: u32) -> u32 {
    0x1E20C000 | ((ftype & 3) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fneg_scalar(ftype: u32, rd: u32, rn: u32) -> u32 {
    0x1E214000 | ((ftype & 3) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fsqrt_scalar(ftype: u32, rd: u32, rn: u32) -> u32 {
    0x1E21C000 | ((ftype & 3) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn frecpe_scalar(ftype: u32, rd: u32, rn: u32) -> u32 {
    0x5EA1D800 | ((ftype & 1) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn frecps_scalar(ftype: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    0x5E20FC00 | ((ftype & 1) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn frsqrte_scalar(ftype: u32, rd: u32, rn: u32) -> u32 {
    0x7EA1D800 | ((ftype & 1) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn frsqrts_scalar(ftype: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    0x5EA0FC00 | ((ftype & 1) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fcmp_scalar(ftype: u32, rn: u32, rm: u32) -> u32 {
    0x1E202000 | ((ftype & 3) << 22) | (r(rm) << 16) | (r(rn) << 5)
}

#[inline(always)]
pub fn fcmpe_scalar(ftype: u32, rn: u32, rm: u32) -> u32 {
    fcmp_scalar(ftype, rn, rm) | 0x10
}

#[inline(always)]
pub fn fcsel_scalar(ftype: u32, rd: u32, rn: u32, rm: u32, cond: u32) -> u32 {
    0x1E200C00 | ((ftype & 3) << 22) | (r(rm) << 16) | ((cond & 0xF) << 12) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fcvt_scalar(ftype: u32, opc: u32, rd: u32, rn: u32) -> u32 {
    0x1E224000 | ((ftype & 3) << 22) | ((opc & 3) << 15) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fcvtzs_scalar(sf: u32, ftype: u32, rd: u32, rn: u32) -> u32 {
    (sf << 31) | 0x1E380000 | ((ftype & 3) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fcvtns_scalar(sf: u32, ftype: u32, rd: u32, rn: u32) -> u32 {
    (sf << 31) | 0x1E200000 | ((ftype & 3) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn scvtf_scalar(sf: u32, ftype: u32, rd: u32, rn: u32) -> u32 {
    (sf << 31) | 0x1E220000 | ((ftype & 3) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fmov_reg(ftype: u32, rd: u32, rn: u32) -> u32 {
    0x1E204000 | ((ftype & 3) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fmov_to_gpr(sf: u32, ftype: u32, rd: u32, rn: u32) -> u32 {
    (sf << 31) | 0x1E260000 | ((ftype & 3) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fmov_from_gpr(sf: u32, ftype: u32, rd: u32, rn: u32) -> u32 {
    (sf << 31) | 0x1E270000 | ((ftype & 3) << 22) | (r(rn) << 5) | r(rd)
}

/// FMOV (scalar, immediate): `fmov Sd/Dd, #imm8`
#[inline(always)]
pub fn fmov_imm(ftype: u32, rd: u32, imm8: u32) -> u32 {
    0x1E201000 | ((ftype & 3) << 22) | ((imm8 & 0xFF) << 13) | r(rd)
}

// === FP Rounding ===

#[inline(always)]
fn fp_1src(ftype: u32, opcode: u32, rn: u32, rd: u32) -> u32 {
    0x1E204000 | ((ftype & 3) << 22) | ((opcode & 0x3F) << 15) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn frintn_scalar(ftype: u32, rd: u32, rn: u32) -> u32 {
    fp_1src(ftype, 0b001000, rn, rd)
}
#[inline(always)]
pub fn frintp_scalar(ftype: u32, rd: u32, rn: u32) -> u32 {
    fp_1src(ftype, 0b001001, rn, rd)
}
#[inline(always)]
pub fn frintm_scalar(ftype: u32, rd: u32, rn: u32) -> u32 {
    fp_1src(ftype, 0b001010, rn, rd)
}
#[inline(always)]
pub fn frintz_scalar(ftype: u32, rd: u32, rn: u32) -> u32 {
    fp_1src(ftype, 0b001011, rn, rd)
}
#[inline(always)]
pub fn frinti_scalar(ftype: u32, rd: u32, rn: u32) -> u32 {
    fp_1src(ftype, 0b001111, rn, rd)
}
#[inline(always)]
pub fn frintx_scalar(ftype: u32, rd: u32, rn: u32) -> u32 {
    fp_1src(ftype, 0b001110, rn, rd)
}

#[inline(always)]
pub fn frint32z_scalar(ftype: u32, rd: u32, rn: u32) -> u32 {
    fp_1src(ftype, 0b010000, rn, rd)
}
#[inline(always)]
pub fn frint32x_scalar(ftype: u32, rd: u32, rn: u32) -> u32 {
    fp_1src(ftype, 0b010001, rn, rd)
}
#[inline(always)]
pub fn frint64z_scalar(ftype: u32, rd: u32, rn: u32) -> u32 {
    fp_1src(ftype, 0b010010, rn, rd)
}
#[inline(always)]
pub fn frint64x_scalar(ftype: u32, rd: u32, rn: u32) -> u32 {
    fp_1src(ftype, 0b010011, rn, rd)
}

#[inline(always)]
fn fp_2same_vec(base: u32, q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | base | ((sz & 1) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn frintn_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    fp_2same_vec(0x0E218800, q, sz, rd, rn)
}
#[inline(always)]
pub fn frintp_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    fp_2same_vec(0x0EA18800, q, sz, rd, rn)
}
#[inline(always)]
pub fn frintm_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    fp_2same_vec(0x0E219800, q, sz, rd, rn)
}
#[inline(always)]
pub fn frintz_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    fp_2same_vec(0x0EA19800, q, sz, rd, rn)
}
#[inline(always)]
pub fn frinti_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    fp_2same_vec(0x2EA19800, q, sz, rd, rn)
}
#[inline(always)]
pub fn frintx_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    fp_2same_vec(0x2E219800, q, sz, rd, rn)
}
#[inline(always)]
pub fn frint32z_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    fp_2same_vec(0x0E21E800, q, sz, rd, rn)
}
#[inline(always)]
pub fn frint32x_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    fp_2same_vec(0x2E21E800, q, sz, rd, rn)
}

// === FP SIMD ===

#[inline(always)]
pub fn fadd_vec(q: u32, sz: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | 0x0E20D400 | ((sz & 1) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fcadd_vec(q: u32, sz: u32, rotation: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    let rotate_270 = match rotation {
        90 => 0,
        270 => 1,
        _ => panic!("FCADD rotation must be 90 or 270 degrees"),
    };
    (q << 30)
        | 0x2E80E400
        | ((sz & 1) << 22)
        | (rotate_270 << 12)
        | (r(rm) << 16)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn faddp_vec(q: u32, sz: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | (1 << 29) | 0x0E20D400 | ((sz & 1) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fcmeq_vec(q: u32, sz: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | 0x0E20E400 | ((sz & 1) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fcmge_vec(q: u32, sz: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | (1 << 29) | 0x0E20E400 | ((sz & 1) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fcmgt_vec(q: u32, sz: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | (1 << 29) | 0x0EA0E400 | ((sz & 1) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fmax_vec(q: u32, sz: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | 0x0E20F400 | ((sz & 1) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fmin_vec(q: u32, sz: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | 0x0EA0F400 | ((sz & 1) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fmla_vec(q: u32, sz: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | 0x0E20CC00 | ((sz & 1) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fmls_vec(q: u32, sz: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | 0x0EA0CC00 | ((sz & 1) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fcvtl_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0E217800 | ((sz & 1) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fcvtn_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0E216800 | ((sz & 1) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fcvtns_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0E21A800 | ((sz & 1) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fcvtms_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0E21B800 | ((sz & 1) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fcvtps_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0EA1A800 | ((sz & 1) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fcvtzs_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0EA1B800 | ((sz & 1) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn scvtf_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0E21D800 | ((sz & 1) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fsub_vec(q: u32, sz: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | 0x0EA0D400 | ((sz & 1) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fmul_vec(q: u32, sz: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | (1 << 29) | 0x0E20DC00 | ((sz & 1) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fmul_elem(q: u32, sz: u32, rd: u32, rn: u32, rm: u32, index: u32) -> u32 {
    let (l, h) = if sz == 0 {
        (index & 1, (index >> 1) & 1)
    } else {
        (0, index & 1)
    };
    (q << 30)
        | 0x0F80_9000
        | ((sz & 1) << 22)
        | (l << 21)
        | (r(rm) << 16)
        | (h << 11)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn fmla_elem(q: u32, sz: u32, rd: u32, rn: u32, rm: u32, index: u32) -> u32 {
    let (l, h) = if sz == 0 {
        (index & 1, (index >> 1) & 1)
    } else {
        (0, index & 1)
    };
    (q << 30)
        | 0x0F80_1000
        | ((sz & 1) << 22)
        | (l << 21)
        | (r(rm) << 16)
        | (h << 11)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn fmls_elem(q: u32, sz: u32, rd: u32, rn: u32, rm: u32, index: u32) -> u32 {
    let (l, h) = if sz == 0 {
        (index & 1, (index >> 1) & 1)
    } else {
        (0, index & 1)
    };
    (q << 30)
        | 0x0F80_5000
        | ((sz & 1) << 22)
        | (l << 21)
        | (r(rm) << 16)
        | (h << 11)
        | (r(rn) << 5)
        | r(rd)
}

#[inline(always)]
pub fn fdiv_vec(q: u32, sz: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | (1 << 29) | 0x0E20FC00 | ((sz & 1) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fsqrt_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | (1 << 29) | 0x0EA1F800 | ((sz & 1) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn frecpe_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x0EA1D800 | ((sz & 1) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn frecps_vec(q: u32, sz: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | 0x0E20FC00 | ((sz & 1) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn frsqrte_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x2EA1D800 | ((sz & 1) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn frsqrts_vec(q: u32, sz: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | 0x0EA0FC00 | ((sz & 1) << 22) | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn fneg_vec(q: u32, sz: u32, rd: u32, rn: u32) -> u32 {
    (q << 30) | 0x2EA0F800 | ((sz & 1) << 22) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn bic_vec(q: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (q << 30) | 0x0E601C00 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn aese(rd: u32, rn: u32) -> u32 {
    0x4E284800 | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn aesd(rd: u32, rn: u32) -> u32 {
    0x4E285800 | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn aesmc(rd: u32, rn: u32) -> u32 {
    0x4E286800 | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn aesimc(rd: u32, rn: u32) -> u32 {
    0x4E287800 | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn sha1c(rd: u32, rn: u32, rm: u32) -> u32 {
    0x5E000000 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn sha1m(rd: u32, rn: u32, rm: u32) -> u32 {
    0x5E002000 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn sha1p(rd: u32, rn: u32, rm: u32) -> u32 {
    0x5E001000 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn sha1h(rd: u32, rn: u32) -> u32 {
    0x5E280800 | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn sha1su1(rd: u32, rn: u32) -> u32 {
    0x5E281800 | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn sha256h(rd: u32, rn: u32, rm: u32) -> u32 {
    0x5E004000 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn sha256h2(rd: u32, rn: u32, rm: u32) -> u32 {
    0x5E005000 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn sha256su0(rd: u32, rn: u32) -> u32 {
    0x5E282800 | (r(rn) << 5) | r(rd)
}

#[inline(always)]
pub fn sha256su1(rd: u32, rn: u32, rm: u32) -> u32 {
    0x5E006000 | (r(rm) << 16) | (r(rn) << 5) | r(rd)
}

// === SIMD Load/Store ===

#[inline(always)]
pub fn ld1_lane(size: u32, rt: u32, rn: u32, lane: u32) -> u32 {
    simd_ldst_lane(0x0D400000, size, rt, rn, lane)
}

#[inline(always)]
pub fn st1_lane(size: u32, rt: u32, rn: u32, lane: u32) -> u32 {
    simd_ldst_lane(0x0D000000, size, rt, rn, lane)
}

#[inline(always)]
fn simd_ldst_lane(base: u32, size: u32, rt: u32, rn: u32, lane: u32) -> u32 {
    match size {
        0 => {
            debug_assert!(lane < 16);
            (((lane >> 3) & 1) << 30)
                | base
                | (((lane >> 2) & 1) << 12)
                | ((lane & 3) << 10)
                | (r(rn) << 5)
                | r(rt)
        }
        1 => {
            debug_assert!(lane < 8);
            (((lane >> 2) & 1) << 30)
                | base
                | 0x4000
                | (((lane >> 1) & 1) << 12)
                | ((lane & 1) << 11)
                | (r(rn) << 5)
                | r(rt)
        }
        2 => {
            debug_assert!(lane < 4);
            (((lane >> 1) & 1) << 30) | base | 0x8000 | ((lane & 1) << 12) | (r(rn) << 5) | r(rt)
        }
        3 => {
            debug_assert!(lane < 2);
            ((lane & 1) << 30) | base | 0x8400 | (r(rn) << 5) | r(rt)
        }
        _ => panic!("invalid single-lane SIMD load/store element size"),
    }
}

#[inline(always)]
pub fn ldr_simd_uoff(size: u32, opc: u32, rt: u32, rn: u32, imm12: u32) -> u32 {
    (size << 30) | 0x3D400000 | ((opc & 3) << 22) | ((imm12 & 0xFFF) << 10) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn str_simd_uoff(size: u32, opc: u32, rt: u32, rn: u32, imm12: u32) -> u32 {
    (size << 30) | 0x3D000000 | ((opc & 3) << 22) | ((imm12 & 0xFFF) << 10) | (r(rn) << 5) | r(rt)
}

#[inline(always)]
pub fn ldur_simd(size: u32, opc: u32, rt: u32, rn: u32, imm9: i32) -> u32 {
    (size << 30)
        | 0x3C400000
        | ((opc & 3) << 22)
        | (((imm9 as u32) & 0x1FF) << 12)
        | (r(rn) << 5)
        | r(rt)
}

#[inline(always)]
pub fn stur_simd(size: u32, opc: u32, rt: u32, rn: u32, imm9: i32) -> u32 {
    (size << 30)
        | 0x3C000000
        | ((opc & 3) << 22)
        | (((imm9 as u32) & 0x1FF) << 12)
        | (r(rn) << 5)
        | r(rt)
}

#[inline(always)]
pub fn ldr_simd_reg(size: u32, opc: u32, rt: u32, rn: u32, rm: u32, opt: u32, s: u32) -> u32 {
    (size << 30)
        | 0x3C600800
        | ((opc & 3) << 22)
        | (r(rm) << 16)
        | ((opt & 7) << 13)
        | ((s & 1) << 12)
        | (r(rn) << 5)
        | r(rt)
}

#[inline(always)]
pub fn str_simd_reg(size: u32, opc: u32, rt: u32, rn: u32, rm: u32, opt: u32, s: u32) -> u32 {
    (size << 30)
        | 0x3C200800
        | ((opc & 3) << 22)
        | (r(rm) << 16)
        | ((opt & 7) << 13)
        | ((s & 1) << 12)
        | (r(rn) << 5)
        | r(rt)
}

// === SIMD Pair Load/Store ===

#[inline(always)]
pub fn ldp_simd_off(opc: u32, rt: u32, rt2: u32, rn: u32, imm7: i32) -> u32 {
    ((opc & 3) << 30)
        | 0x2D400000
        | (((imm7 as u32) & 0x7F) << 15)
        | (r(rt2) << 10)
        | (r(rn) << 5)
        | r(rt)
}

#[inline(always)]
pub fn stp_simd_off(opc: u32, rt: u32, rt2: u32, rn: u32, imm7: i32) -> u32 {
    ((opc & 3) << 30)
        | 0x2D000000
        | (((imm7 as u32) & 0x7F) << 15)
        | (r(rt2) << 10)
        | (r(rn) << 5)
        | r(rt)
}

#[inline(always)]
pub fn ldnp_simd_off(opc: u32, rt: u32, rt2: u32, rn: u32, imm7: i32) -> u32 {
    ((opc & 3) << 30)
        | 0x2C400000
        | (((imm7 as u32) & 0x7F) << 15)
        | (r(rt2) << 10)
        | (r(rn) << 5)
        | r(rt)
}

#[inline(always)]
pub fn stnp_simd_off(opc: u32, rt: u32, rt2: u32, rn: u32, imm7: i32) -> u32 {
    ((opc & 3) << 30)
        | 0x2C000000
        | (((imm7 as u32) & 0x7F) << 15)
        | (r(rt2) << 10)
        | (r(rn) << 5)
        | r(rt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrs_encodes_el0_system_registers_correctly() {
        assert_eq!(mrs(1, FPCR_SYSREG), 0xD53B_4401);
        assert_eq!(mrs(2, FPSR_SYSREG), 0xD53B_4422);
        assert_eq!(mrs(3, NZCV_SYSREG), 0xD53B_4203);
    }

    #[test]
    fn msr_encodes_el0_system_registers_correctly() {
        assert_eq!(msr(FPCR_SYSREG, 1), 0xD51B_4401);
        assert_eq!(msr(FPSR_SYSREG, 2), 0xD51B_4422);
        assert_eq!(msr(NZCV_SYSREG, 3), 0xD51B_4203);
    }

    #[test]
    fn wfxt_system_instructions_encode_register_operands() {
        assert_eq!(clrex(), 0xD503_3F5F);
        assert_eq!(wfet(30), 0xD503_101E);
        assert_eq!(wfit(30), 0xD503_103E);
    }

    #[test]
    fn rev32_vec_encodes_halfword_elements_correctly() {
        assert_eq!(rev32_vec(1, 1, 0, 1), 0x6E60_0820);
    }

    #[test]
    fn byte_sad_reduction_matches_gnu_assembler() {
        assert_eq!(uabd_vec(1, 0, 0, 1, 2), 0x6E22_7420);
        assert_eq!(uaddlp_vec(1, 0, 0, 0), 0x6E20_2800);
        assert_eq!(uaddlp_vec(1, 1, 0, 0), 0x6E60_2800);
        assert_eq!(uaddlp_vec(1, 2, 0, 0), 0x6EA0_2800);
    }

    #[test]
    fn usra_vec_encodes_vector_width_and_shift() {
        assert_eq!(usra_vec(1, 25, 0, 1), 0x6F19_1420);
        assert_eq!(usra_vec(0, 26, 2, 3), 0x2F1A_1462);
    }

    #[test]
    fn frintn_scalar_encodes_single_and_double_precision() {
        assert_eq!(frintn_scalar(0, 0, 1), 0x1E24_4020);
        assert_eq!(frintn_scalar(1, 12, 13), 0x1E64_41AC);
    }

    #[test]
    fn adrp_encodes_signed_page_displacements() {
        assert_eq!(adrp(0, 0), 0x9000_0000);
        assert_eq!(adrp(5, 1), 0xB000_0005);
        assert_eq!(adrp(7, -1), 0xF0FF_FFE7);
    }

    #[test]
    fn adr_encodes_signed_byte_displacements() {
        assert_eq!(adr(0, 0), 0x1000_0000);
        assert_eq!(adr(5, 1), 0x3000_0005);
        assert_eq!(adr(7, -1), 0x70FF_FFE7);
    }
}
