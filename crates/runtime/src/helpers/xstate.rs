use crate::block::LegacyStateFormat;
use crate::context::{Gpr, GuestContext};
use crate::fault::{SynchronousFault, TrapVector};

use super::bytes::{
    read_u16 as read_le16, read_u32 as read_le32, read_u64 as read_le64, write_u16 as write_le16,
    write_u32 as write_le32, write_u64 as write_le64,
};
use super::ext80::{
    from_f64 as f64_to_st80, read_parts as ld80_parts, to_f64_bits as ld80_to_f64_bits,
    write_parts as write_st80_parts,
};
use super::x87::{canonical_x87_control_word, cross86_x87_op, x87_sub};

pub(super) const XSTATE_X87: u64 = 1 << 0;
pub(super) const XSTATE_SSE: u64 = 1 << 1;
pub(super) const XSTATE_AVX: u64 = 1 << 2;
pub(super) const XSTATE_SUPPORTED: u64 = XSTATE_X87 | XSTATE_SSE | XSTATE_AVX;
pub(super) const XCOMP_BV_COMPACTION: u64 = 1 << 63;
pub const XSAVE_AREA_ALIGNMENT: u64 = 64;
const MXCSR_INIT: u32 = 0x1f80;
const XSAVE_XSTATE_BV_OFFSET: usize = 0x200;
const XSAVE_XCOMP_BV_OFFSET: usize = 0x208;
const XSAVE_HEADER_SIZE: usize = 0x40;
const XSAVE_YMM_HI_OFFSET: usize = 0x240;
pub(super) const FXSAVE_FCW_OFFSET: usize = 0x00;
pub(super) const FXSAVE_FSW_OFFSET: usize = 0x02;
const FXSAVE_RESERVED0_OFFSET: usize = 0x05;
const FXSAVE_FOP_OFFSET: usize = 0x06;
const FXSAVE_FIP_OFFSET: usize = 0x08;
const FXSAVE_FDP_OFFSET: usize = 0x10;
pub(super) const FXSAVE_MXCSR_OFFSET_USIZE: usize = 0x18;
const FXSAVE_MXCSR_MASK_OFFSET_USIZE: usize = 0x1c;
pub(super) const FXSAVE_XMM_OFFSET: usize = 0xa0;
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
fn active_xcr0_mask(ctx: &GuestContext) -> u64 {
    ctx.backend.xcr0 & XSTATE_SUPPORTED
}

#[inline]
fn request_xstate_mask(ctx: &GuestContext) -> u64 {
    let raw = (ctx.gpr[Gpr::Rax.index()] & 0xffff_ffff) | (ctx.gpr[Gpr::Rdx.index()] << 32);
    raw & active_xcr0_mask(ctx)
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
    if (0..ctx.ymm_hi.len()).any(|index| ctx.ymm_hi_value(index).iter().any(|&byte| byte != 0)) {
        in_use |= XSTATE_AVX;
    }
    in_use
}

#[derive(Copy, Clone)]
pub struct XstateRestore {
    requested: u64,
    present: u64,
    compacted: bool,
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
        if self.compacted {
            self.requested & (XSTATE_SSE | XSTATE_AVX) != 0
                && self.present & (XSTATE_SSE | XSTATE_AVX) != 0
        } else {
            self.requested & (XSTATE_SSE | XSTATE_AVX) != 0
        }
    }
}

#[must_use]
pub fn xrstor_components(ctx: &GuestContext, xstate_bv: u64) -> XstateRestore {
    XstateRestore {
        requested: request_xstate_mask(ctx),
        present: xstate_bv,
        compacted: false,
    }
}

#[must_use]
fn xrstor_selection(
    ctx: &GuestContext,
    xstate_bv: u64,
    xcomp_bv: u64,
    header_reserved: &[u8; 48],
) -> Option<XstateRestore> {
    if header_reserved.iter().any(|&byte| byte != 0) {
        return None;
    }
    let enabled = active_xcr0_mask(ctx);
    if xcomp_bv & XCOMP_BV_COMPACTION != 0 {
        let compact_mask = xcomp_bv & !XCOMP_BV_COMPACTION;
        if compact_mask & !enabled != 0 || xstate_bv & !compact_mask != 0 {
            return None;
        }
        return Some(XstateRestore {
            requested: request_xstate_mask(ctx),
            present: xstate_bv,
            compacted: true,
        });
    }
    if xstate_bv & !enabled != 0 || xcomp_bv != 0 {
        return None;
    }
    Some(xrstor_components(ctx, xstate_bv))
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct XstateByteRanges {
    ranges: [(usize, usize); 6],
    len: usize,
}

impl XstateByteRanges {
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            ranges: [(0, 0); 6],
            len: 0,
        }
    }

    #[must_use]
    pub const fn single(start: usize, end: usize) -> Self {
        let mut out = Self::empty();
        out.ranges[0] = (start, end);
        out.len = 1;
        out
    }

    fn push(&mut self, start: usize, end: usize) {
        if start < end && self.len < self.ranges.len() {
            self.ranges[self.len] = (start, end);
            self.len += 1;
        }
    }

    #[must_use]
    pub fn as_slice(&self) -> &[(usize, usize)] {
        &self.ranges[..self.len]
    }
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

#[must_use]
pub fn xsave_read_ranges(compact: bool) -> XstateByteRanges {
    if compact {
        XstateByteRanges::empty()
    } else {
        XstateByteRanges::single(XSAVE_XSTATE_BV_OFFSET, XSAVE_XSTATE_BV_OFFSET + 8)
    }
}

#[must_use]
pub fn xsave_written_ranges(ctx: &GuestContext, compact: bool) -> XstateByteRanges {
    let requested = request_xstate_mask(ctx);
    let present = requested & xstate_in_use(ctx);
    let saved = if compact { present } else { requested };
    let mut out = XstateByteRanges::empty();
    if (saved & XSTATE_X87) != 0 {
        out.push(0x00, FXSAVE_MXCSR_OFFSET_USIZE);
        out.push(0x20, FXSAVE_XMM_OFFSET);
    }
    if (saved & XSTATE_SSE) != 0 {
        out.push(FXSAVE_MXCSR_OFFSET_USIZE, 0x20);
        out.push(FXSAVE_XMM_OFFSET, FXSAVE_XMM_OFFSET + 16 * 16);
    } else if (saved & XSTATE_AVX) != 0 {
        out.push(FXSAVE_MXCSR_OFFSET_USIZE, 0x20);
    }
    if compact {
        out.push(XSAVE_XSTATE_BV_OFFSET, XSAVE_XSTATE_BV_OFFSET + XSAVE_HEADER_SIZE);
    } else {
        out.push(XSAVE_XSTATE_BV_OFFSET, XSAVE_XSTATE_BV_OFFSET + 8);
    }
    if (saved & XSTATE_AVX) != 0 {
        out.push(XSAVE_YMM_HI_OFFSET, XSAVE_YMM_HI_OFFSET + 16 * 16);
    }
    out
}

#[must_use]
pub fn legacy_state_written_ranges(format: LegacyStateFormat, xmm_count: u64) -> XstateByteRanges {
    match format {
        LegacyStateFormat::Fx => {
            let register_count = usize::try_from(xmm_count)
                .ok()
                .filter(|count| matches!(count, 8 | 16))
                .unwrap_or(16);
            XstateByteRanges::single(0, FXSAVE_XMM_OFFSET + register_count * 16)
        }
        LegacyStateFormat::X87Word | LegacyStateFormat::X87Dword => {
            XstateByteRanges::single(0, format.size() as usize)
        }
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
        let value = ctx.ymm_hi_value(slot);
        unsafe { copy_16_to_ptr(area.add(XSAVE_YMM_HI_OFFSET + slot * 16), &value) };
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
    ctx.set_mxcsr(MXCSR_INIT);
    ctx.xmm = [[0; 16]; 16];
}

fn default_avx_state(ctx: &mut GuestContext) {
    ctx.set_ymm_hi_values([[0; 16]; 16]);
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
    let mut values = [[0; 16]; 16];
    for slot in 0..16usize {
        unsafe { copy_16_from_ptr(&mut values[slot], area.add(XSAVE_YMM_HI_OFFSET + slot * 16)) };
    }
    ctx.set_ymm_hi_values(values);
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
    let requested = request_xstate_mask(c);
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
    let mut header_reserved = [0_u8; 48];
    for (idx, byte) in header_reserved.iter_mut().enumerate() {
        *byte = unsafe { *area.add(XSAVE_XCOMP_BV_OFFSET + 8 + idx) };
    }
    let Some(selection) = xrstor_selection(c, xstate_bv, xcomp_bv, &header_reserved) else {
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
