// ============================================================================
// Single-Pass ARM64 x87 SoftFloat Kernels for cross86 (with Exact C1 Tracking)
//
// Computes result value, 80-bit precise sidecar, IEEE exception flags, x87 C1
// round-up bit, and denormal-input flag in a SINGLE pass — eliminating all
// triple extF80_sqrt / extF80_to_f64 / extF80_to_i64 calls and libm calls.
//
// Register discipline:
//   - Touch ONLY x0..x12, x15, x16, x17 (+ x19, x20 saved/restored on stack).
//   - NEVER touch x13, x14, x18, v0..v31, FPCR, or FPSR.
// ============================================================================

.macro DECODE_FCW_RM w_fcw, w_rm, w_tmp
    ubfx    \w_rm, \w_fcw, #10, #2
    lsl     \w_rm, \w_rm, #2
    mov     \w_tmp, #0x1320
    lsr     \w_rm, \w_tmp, \w_rm
    and     \w_rm, \w_rm, #3
.endm

.macro DECODE_FCW_PREC w_fcw, w_prec, w_tmp
    ubfx    \w_prec, \w_fcw, #8, #2
    lsl     \w_prec, \w_prec, #3
    movz    \w_tmp, #0x5020
    movk    \w_tmp, #0x5040, lsl #16
    lsr     \w_prec, \w_tmp, \w_prec
    and     \w_prec, \w_prec, #0xff
.endm

// Pack X87SoftFloatResult bytes [16..24] into x_meta:
//   [15:0]  = precise_signexp (w_pse)
//   [23:16] = exception_flags (w_flags)
//   [31:24] = c1              (w_c1)
//   [39:32] = denormal_input  (w_denorm)
//   [47:40] = precise_valid   (imm_valid: 0 or 1)
.macro PACK_SF_META x_meta, w_pse, w_flags, w_c1, w_denorm, imm_valid, x_tmp
    uxth    \x_meta, \w_pse
    uxtb    \x_tmp, \w_flags
    orr     \x_meta, \x_meta, \x_tmp, lsl #16
    uxtb    \x_tmp, \w_c1
    orr     \x_meta, \x_meta, \x_tmp, lsl #24
    uxtb    \x_tmp, \w_denorm
    orr     \x_meta, \x_meta, \x_tmp, lsl #32
    mov     \x_tmp, #\imm_valid
    orr     \x_meta, \x_meta, \x_tmp, lsl #40
.endm

// ============================================================================
// Internal Helper 1: L_k_f64_to_ext80
// Input:  x1 = f64 bits
// Output: x1 = signif, w2 = signexp, w6 = sNaN_invalid_flag (16 or 0), w5 = denorm (1 or 0)
// Clobbers: x1, x2, x3, x4, x5, x6, x16, NZCV (preserves x0, x7..x12, x15, x17, x30)
// ============================================================================
L_k_f64_to_ext80:
    lsr     x2, x1, #48
    and     w2, w2, #0x8000
    ubfx    x3, x1, #52, #11
    and     x4, x1, #0x000fffffffffffff
    mov     w6, #0
    mov     w5, #0
    sub     w16, w3, #1
    cmp     w16, #0x7fe
    b.hs    L_k_f64_special
    add     w3, w3, #0x3000
    add     w3, w3, #0xc00
    orr     w2, w2, w3
    orr     x1, x4, #0x0010000000000000
    lsl     x1, x1, #11
    ret

L_k_f64_special:
    cmp     w3, #0x7ff
    b.ne    L_k_f64_zero_or_sub
    cbz     x4, L_k_f64_inf
    tbnz    x1, #51, 1f
    mov     w6, #SF_FLAG_INVALID
1:
    lsl     x1, x4, #11
    orr     x1, x1, #0xC000000000000000
    orr     w2, w2, #0x7fff
    ret

L_k_f64_inf:
    orr     w2, w2, #0x7fff
    mov     x1, #0x8000000000000000
    ret

L_k_f64_zero_or_sub:
    cbz     x4, L_k_f64_zero
    mov     w5, #1
    clz     x16, x4
    mov     w3, #0x3000
    add     w3, w3, #0xc0c              // 0x3C0C - clz64(frac)
    sub     w3, w3, w16
    orr     w2, w2, w3
    lsl     x1, x4, x16
    ret

L_k_f64_zero:
    mov     x1, #0
    ret

// ============================================================================
// Internal Helper 2: L_k_ext80_to_f64_c1
// Input:  x1 = signif, w2 = signexp, w7 = rm (0=RNE, 1=MINMAG, 2=MIN, 3=MAX)
// Output: x0 = f64_bits, w1 = exception_flags, w2 = c1 (0 or 1)
// Clobbers: x0..x6, x8, x16, x17, NZCV (preserves x7, x9..x12, x15, x30)
// ============================================================================
L_k_ext80_to_f64_c1:
    ubfx    w3, w2, #15, #1
    and     w4, w2, #0x7fff

    sub     w5, w4, #0x3000
    sub     w5, w5, #0xc01
    mov     w6, #0x7fd
    cmp     w5, w6
    ccmp    w7, #0, #0, lo
    ccmp    x1, #0, #0, eq
    b.pl    L_k_to_f64_slow

    and     x2, x1, #1
    orr     x2, x2, x1, lsr #1
    and     x8, x2, #0x3ff
    lsr     x16, x2, #10
    add     x0, x2, #0x200
    lsr     x0, x0, #10
    cmp     x8, #0x200
    bic     x17, x0, #1
    csel    x0, x17, x0, eq
    cmp     x8, #0
    cset    w1, ne
    cmp     x0, x16
    cset    w2, hi
    uxtw    x5, w5
    lsl     x5, x5, #52
    add     x0, x0, x5
    orr     x0, x0, x3, lsl #63
    ret

L_k_to_f64_slow:
    orr     x8, x1, x4
    cbz     x8, L_k_to_f64_zero

    mov     w2, #0x7fff
    cmp     w4, w2
    b.ne    L_k_to_f64_rp
    tst     x1, #0x7fffffffffffffff
    b.ne    L_k_to_f64_nan
    mov     x0, #0x7ff0000000000000
    orr     x0, x0, x3, lsl #63
    mov     w1, #0
    mov     w2, #0
    ret

L_k_to_f64_nan:
    lsl     x4, x1, #1
    cmp     x4, #0
    cset    w1, gt
    lsl     w1, w1, #4
    lsr     x0, x4, #12
    mov     x5, #0x7ff8000000000000
    orr     x0, x0, x5
    orr     x0, x0, x3, lsl #63
    mov     w2, #0
    ret

L_k_to_f64_zero:
    lsl     x0, x3, #63
    mov     w1, #0
    mov     w2, #0
    ret

L_k_to_f64_rp:
    and     x2, x1, #1
    orr     x2, x2, x1, lsr #1
    cmp     w7, #SF_ROUND_NEAR_EVEN
    cset    w8, eq
    mov     x1, #0x200
    cbnz    w8, 1f
    mov     w4, #3
    sub     w4, w4, w3
    cmp     w7, w4
    mov     x16, #0x3ff
    csel    x1, x16, xzr, eq
1:
    mov     w16, #0
    and     x4, x2, #0x3ff
    cmp     w5, w6
    b.lo    L_k_to_f64_rp_norm

    cmp     w5, #0
    b.ge    L_k_to_f64_rp_ovf_chk

    mov     w17, #1
    cmn     w5, #1
    b.lt    2f
    add     x17, x2, x1
    lsr     x17, x17, #63
    eor     w17, w17, #1
2:
    neg     w4, w5
    cmp     w4, #63
    b.hs    3f
    lsl     x0, x2, x5
    lsr     x2, x2, x4
    cmp     x0, #0
    cset    x0, ne
    orr     x2, x2, x0
    b       4f
3:
    cmp     x2, #0
    cset    x2, ne
4:
    mov     w5, #0
    and     x4, x2, #0x3ff
    cmp     w17, #0
    ccmp    x4, #0, #0, ne
    mov     w17, #SF_FLAG_UNDERFLOW
    csel    w16, w17, wzr, ne
    b       L_k_to_f64_rp_norm

L_k_to_f64_rp_ovf_chk:
    cmp     w5, w6
    b.gt    L_k_to_f64_rp_ovf
    add     x17, x2, x1
    tbz     x17, #63, L_k_to_f64_rp_norm

L_k_to_f64_rp_ovf:
    cmp     x1, #0
    cset    w2, ne
    cset    x17, eq
    mov     x0, #0x7ff0000000000000
    orr     x0, x0, x3, lsl #63
    sub     x0, x0, x17
    mov     w1, #5
    ret

L_k_to_f64_rp_norm:
    lsr     x17, x2, #10
    add     x0, x2, x1
    lsr     x0, x0, #10
    cmp     x4, #0x200
    ccmp    w8, #0, #4, eq
    bic     x6, x0, #1
    csel    x0, x6, x0, ne
    cmp     x4, #0
    cset    w1, ne
    cmp     x0, x17
    cset    w2, hi
    and     w2, w2, w1
    orr     w1, w1, w16
    cmp     x0, #0
    csel    w5, wzr, w5, eq
    uxtw    x5, w5
    lsl     x5, x5, #52
    add     x0, x0, x5
    orr     x0, x0, x3, lsl #63
    ret

// ============================================================================
// Internal Helper 3: L_k_ext80_to_f32_c1
// Input:  x1 = signif, w2 = signexp, w7 = rm
// Output: x0 = f32_bits (zero-extended), w1 = exception_flags, w2 = c1
// Clobbers: x0..x6, x8, x16, x17, NZCV (preserves x7, x9..x12, x15, x30)
// ============================================================================
L_k_ext80_to_f32_c1:
    ubfx    w3, w2, #15, #1
    and     w4, w2, #0x7fff

    sub     w5, w4, #0x3000
    sub     w5, w5, #0xf81
    cmp     w5, #0xfd
    ccmp    w7, #0, #0, lo
    ccmp    x1, #0, #0, eq
    b.pl    L_k_to_f32_slow

    lsr     x2, x1, #33
    tst     x1, #0x1ffffffff
    cset    w6, ne
    orr     w2, w2, w6
    and     w8, w2, #0x7f
    lsr     w16, w2, #7
    add     w0, w2, #0x40
    lsr     w0, w0, #7
    cmp     w8, #0x40
    bic     w17, w0, #1
    csel    w0, w17, w0, eq
    cmp     w8, #0
    cset    w1, ne
    cmp     w0, w16
    cset    w2, hi
    lsl     w5, w5, #23
    add     w0, w0, w5
    orr     w0, w0, w3, lsl #31
    ret

L_k_to_f32_slow:
    mov     w2, #0x7fff
    cmp     w4, w2
    b.ne    L_k_to_f32_finite
    tst     x1, #0x7fffffffffffffff
    b.ne    L_k_to_f32_nan
    mov     w0, #0x7f800000
    orr     w0, w0, w3, lsl #31
    mov     w1, #0
    mov     w2, #0
    ret

L_k_to_f32_nan:
    lsl     x4, x1, #1
    cmp     x4, #0
    cset    w1, gt
    lsl     w1, w1, #4
    lsr     x0, x4, #41
    mov     w5, #0x7fc00000
    orr     w0, w0, w5
    orr     w0, w0, w3, lsl #31
    mov     w2, #0
    ret

L_k_to_f32_finite:
    lsr     x2, x1, #33
    tst     x1, #0x1ffffffff
    cset    w6, ne
    orr     w2, w2, w6
    orr     w16, w4, w2
    cbz     w16, L_k_to_f32_zero

    cmp     w7, #SF_ROUND_NEAR_EVEN
    cset    w8, eq
    mov     w1, #0x40
    cbnz    w8, 1f
    mov     w6, #3
    sub     w6, w6, w3
    cmp     w7, w6
    mov     w16, #0x7f
    csel    w1, w16, wzr, eq
1:
    mov     w16, #0
    and     w4, w2, #0x7f
    cmp     w5, #0xfd
    b.lo    L_k_to_f32_rp_norm

    cmp     w5, #0
    b.ge    L_k_to_f32_rp_ovf_chk

    mov     w17, #1
    cmn     w5, #1
    b.lt    2f
    uxtw    x2, w2
    add     x17, x2, w1, uxtw
    lsr     x17, x17, #31
    eor     w17, w17, #1
    and     w17, w17, #1
2:
    neg     w6, w5
    cmp     w6, #31
    b.hs    3f
    lsl     w0, w2, w5
    lsr     w2, w2, w6
    cmp     w0, #0
    cset    w0, ne
    orr     w2, w2, w0
    b       4f
3:
    cmp     w2, #0
    cset    w2, ne
4:
    mov     w5, #0
    and     w4, w2, #0x7f
    cmp     w17, #0
    ccmp    w4, #0, #0, ne
    mov     w17, #SF_FLAG_UNDERFLOW
    csel    w16, w17, wzr, ne
    b       L_k_to_f32_rp_norm

L_k_to_f32_rp_ovf_chk:
    cmp     w5, #0xfd
    b.gt    L_k_to_f32_rp_ovf
    uxtw    x2, w2
    add     x17, x2, w1, uxtw
    tbz     x17, #31, L_k_to_f32_rp_norm

L_k_to_f32_rp_ovf:
    cmp     w1, #0
    cset    w2, ne
    cset    w17, eq
    mov     w0, #0x7f800000
    orr     w0, w0, w3, lsl #31
    sub     w0, w0, w17
    mov     w1, #5
    ret

L_k_to_f32_rp_norm:
    lsr     w17, w2, #7
    uxtw    x2, w2
    add     x0, x2, w1, uxtw
    lsr     w0, w0, #7
    cmp     w4, #0x40
    ccmp    w8, #0, #4, eq
    bic     w6, w0, #1
    csel    w0, w6, w0, ne
    cmp     w4, #0
    cset    w1, ne
    cmp     w0, w17
    cset    w2, hi
    and     w2, w2, w1
    orr     w1, w1, w16
    cmp     w0, #0
    csel    w5, wzr, w5, eq
    lsl     w5, w5, #23
    add     w0, w0, w5
    orr     w0, w0, w3, lsl #31
    ret

L_k_to_f32_zero:
    lsl     w0, w3, #31
    mov     w1, #0
    mov     w2, #0
    ret

// ============================================================================
// Internal Helper 4: L_k_sqrt_ext80_c1
// Single-pass 80-bit square root with exact C1 direction bit!
// Input:  x1 = signif, w2 = signexp, w7 = rm (0..3), w8 = prec (32, 64, 80)
// Output: x1 = res_signif, w2 = res_signexp, w3 = flags, w4 = c1 (preserves w7!)
// Clobbers: x0..x6, x8..x12, x15..x17, NZCV (saves/restores x19, x20)
// ============================================================================
L_k_sqrt_ext80_c1:
    orr     w12, w7, w8, lsl #8         // preserve (prec << 8) | rm in w12
    uxth    w3, w2
    sub     w4, w3, #1
    mov     w5, #0x7ffe
    cmp     w4, w5
    ccmp    x1, #0, #0, lo
    b.pl    L_k_sqrt_slow

L_k_sqrt_norm_ready:
    mov     w5, #0x3fff
    sub     w4, w3, w5
    asr     w4, w4, #1
    add     w4, w4, w5                  // w4 = expZ in [0x1FE0 .. 0x5FFE]
    and     w6, w3, #1                  // oddExpA

    // Power-of-four exact fast path (exact across ALL precisions & rounding modes!)
    cbz     w6, 1f
    lsl     x9, x1, #1
    cbnz    x9, 1f
    mov     w2, w4
    mov     w3, #0
    mov     w4, #0
    ret

1:
    stp     x19, x20, [sp, #-16]!

    lsr     x0, x1, #32                 // w0 = sig32A
    ubfx    w9, w0, #27, #4
    bic     w9, w9, #1
    add     w9, w9, w6
    adr     x8, L_sf_rsqrt_tab
    ldr     w9, [x8, w9, uxtw #2]
    uxth    w10, w9
    lsr     w11, w9, #16

    ubfx    w19, w0, #12, #16
    mul     w11, w11, w19
    sub     w10, w10, w11, lsr #20

    mul     w11, w10, w10
    eor     w19, w6, #1
    lsl     w11, w11, w19
    umull   x11, w11, w0
    lsr     x11, x11, #23
    mvn     w11, w11

    umull   x19, w10, w11
    lsr     x19, x19, #25
    add     w19, w19, w10, lsl #16

    umull   x11, w11, w11
    lsr     x11, x11, #32

    lsr     w20, w19, #1
    add     w20, w20, w19, lsr #3
    sub     w20, w20, w10, lsl #14
    umull   x20, w20, w11
    lsr     x20, x20, #48
    add     w19, w19, w20

    mov     w20, #0x80000000
    tst     w19, w20
    csel    w8, w19, w20, ne            // w8 = recipSqrt32

    umull   x9, w0, w8
    lsr     x9, x9, #32
    lsr     x9, x9, x6

    mov     w20, #2
    add     w20, w20, w6
    lsr     x10, x1, x20
    neg     w20, w20
    lsl     x11, x1, x20

    umull   x20, w9, w9
    sub     x10, x10, x20

    lsr     x20, x10, #2
    umull   x20, w20, w8
    lsr     x20, x20, #32
    lsl     x15, x9, #32
    add     x5, x15, x20, lsl #3

    lsl     x16, x10, #29
    orr     x16, x16, x11, lsr #35
    lsl     x17, x11, #29

2:
    add     x9, x15, x5
    uxtw    x11, w9
    umull   x11, w11, w20
    lsr     x10, x11, #32
    lsr     x9, x9, #32
    umaddl  x10, w9, w20, x10
    lsl     x11, x11, #32
    subs    x11, x17, x11
    sbc     x10, x16, x10
    tbz     x10, #63, 3f
    sub     x20, x20, #1
    sub     x5, x5, #8
    b       2b
3:
    lsr     x20, x10, #2
    mul     x20, x20, x8
    lsr     x20, x20, #32
    add     x20, x20, #2
    mov     x15, x5
    lsr     x9, x20, #25
    add     x3, x9, x5, lsl #1          // x3 = sigZ
    lsl     x6, x20, #39                // x6 = sigZExtra

    and     x9, x20, #0xffffff
    cmp     x9, #2
    b.ls    L_k_sqrt_tie_check

L_k_sqrt_done_calc:
    ldp     x19, x20, [sp], #16

    // Restore w7 = rm, w8 = prec from w12
    and     w7, w12, #0xff
    lsr     w8, w12, #8

    cmp     w8, #80
    b.ne    L_k_sqrt_prec_narrow

    // Precision 80: expZ in [0x1FE0..0x5FFE], sign == 0
    cbz     x6, L_k_sqrt_exact80
    cbz     w7, L_k_sqrt_rne80
    cmp     w7, #SF_ROUND_MAX
    cset    w16, eq                     // sign == 0 => inc iff rm == MAX(3)
    b       L_k_sqrt_apply80

L_k_sqrt_rne80:
    and     x17, x3, #1
    orr     x17, x17, x6, lsl #1
    cmp     x6, #0
    ccmp    x17, #0, #4, mi
    cset    w16, ne

L_k_sqrt_apply80:
    adds    x1, x3, w16, uxtw
    b.eq    L_k_sqrt_carry80
    mov     w2, w4
    mov     w3, #SF_FLAG_INEXACT
    mov     w4, w16
    ret

L_k_sqrt_carry80:
    add     w2, w4, #1
    mov     x1, #0x8000000000000000
    mov     w3, #SF_FLAG_INEXACT
    mov     w4, #1
    ret

L_k_sqrt_exact80:
    mov     x1, x3
    mov     w2, w4
    mov     w3, #0
    mov     w4, #0
    ret

L_k_sqrt_prec_narrow:
    cmp     x6, #0
    cset    x16, ne
    orr     x3, x3, x16                 // fold sigZExtra into bit 0
    cmp     w8, #64
    b.ne    4f
    mov     x5, #0x7ff                  // roundMask (64)
    mov     x6, #0x400                  // halfBit (64)
    b       5f
4:
    mov     x5, #0x000000ffffffffff     // roundMask (32)
    movz    x6, #0x80, lsl #32          // halfBit (32)
5:
    and     x16, x3, x5                 // roundBits
    cbz     x16, L_k_sqrt_exact80
    bic     x3, x3, x5                  // sig_trunc
    add     x17, x5, #1                 // ulp = roundMask + 1
    cbz     w7, 6f
    cmp     w7, #SF_ROUND_MAX
    cset    w9, eq
    b       7f
6:
    cmp     x16, x6
    b.ne    8f
    tst     x3, x17
    cset    w9, ne
    b       7f
8:
    cset    w9, hi
7:
    cbz     w9, 9f
    adds    x1, x3, x17
    b.hs    L_k_sqrt_carry80
    mov     w2, w4
    mov     w3, #SF_FLAG_INEXACT
    mov     w4, #1
    ret
9:
    mov     x1, x3
    mov     w2, w4
    mov     w3, #SF_FLAG_INEXACT
    mov     w4, #0
    ret

L_k_sqrt_tie_check:
    bic     x20, x20, #0xffff
    lsl     x6, x20, #39
    add     x9, x15, x20, lsr #27
    uxtw    x17, w9
    umull   x17, w17, w20
    lsr     x16, x17, #32
    lsr     x9, x9, #32
    umaddl  x16, w9, w20, x16
    lsl     x17, x17, #32

    lsl     w9, w20, #5
    umull   x9, w9, w20
    adds    x17, x17, x9
    adc     x16, x16, xzr

    lsl     x10, x10, #28
    orr     x10, x10, x11, lsr #36
    lsl     x11, x11, #28
    subs    x11, x11, x17
    sbc     x10, x10, x16

    tbz     x10, #63, 10f
    cmp     x6, #0
    cset    x9, eq
    sub     x3, x3, x9
    sub     x6, x6, #1
    b       L_k_sqrt_done_calc
10:
    orr     x9, x10, x11
    cmp     x9, #0
    cset    x9, ne
    orr     x6, x6, x9
    b       L_k_sqrt_done_calc

L_k_sqrt_slow:
    and     w3, w2, #0x7fff
    ubfx    w6, w2, #15, #1
    mov     w9, #0x7fff
    cmp     w3, w9
    b.ne    11f
    tst     x1, #0x7fffffffffffffff
    b.ne    L_k_sqrt_nan
    cbnz    w6, L_k_sqrt_invalid
    uxth    w2, w2
    mov     w3, #0
    mov     w4, #0
    ret
11:
    cbz     w6, 12f
    cbz     x1, L_k_sqrt_neg_zero
    b       L_k_sqrt_invalid
12:
    cmp     w3, #0
    cset    w9, eq
    add     w3, w3, w9
    tbnz    x1, #63, L_k_sqrt_norm_ready
    cbz     x1, L_k_sqrt_pos_zero
    clz     x9, x1
    sub     w3, w3, w9
    lsl     x1, x1, x9
    b       L_k_sqrt_norm_ready

L_k_sqrt_nan:
    lsl     x9, x1, #1
    cmp     x9, #0
    cset    w3, gt
    lsl     w3, w3, #4
    orr     x1, x1, #0xC000000000000000
    uxth    w2, w2
    mov     w4, #0
    ret

L_k_sqrt_invalid:
    mov     x1, #0xC000000000000000
    mov     w2, #0xffff
    mov     w3, #SF_FLAG_INVALID
    mov     w4, #0
    ret

L_k_sqrt_neg_zero:
    mov     x1, #0
    mov     w2, #0x8000
    mov     w3, #0
    mov     w4, #0
    ret

L_k_sqrt_pos_zero:
    mov     x1, #0
    mov     w2, #0
    mov     w3, #0
    mov     w4, #0
    ret

// ============================================================================
// Internal Helper 5: L_k_rint_ext80_c1
// Single-pass 80-bit roundToInt (exact=true) with C1 round-away-from-zero bit!
// Input:  x1 = signif, w2 = signexp, w7 = rm (0=RNE, 1=MINMAG, 2=MIN, 3=MAX)
// Output: x1 = res_signif, w2 = res_signexp, w3 = flags, w4 = c1 (preserves w7!)
// Clobbers: x0..x6, x8..x11, x16, x17, NZCV
// ============================================================================
L_k_rint_ext80_c1:
    and     w5, w2, #0x8000
    and     w6, w2, #0x7fff

    mov     w8, #0x403e
    subs    w8, w8, w6
    ccmp    w7, #0, #0, gt
    ccmp    x1, #0, #0, eq
    b.pl    L_k_rint_slow

    cmp     w8, #64
    b.hs    L_k_rint_fast_lt1

    mov     x9, #1
    lsl     x9, x9, x8                  // ulp
    sub     x10, x9, #1                 // mask
    and     x11, x1, x10                // roundBits
    cbz     x11, L_k_rint_fast_exact
    bic     x16, x1, x10                // trunc
    lsr     x17, x9, #1                 // half
    cmp     x11, x17
    b.ne    1f
    tst     x16, x9
    cset    w4, ne
    b       2f
1:
    cset    w4, hi
2:
    mov     w3, #SF_FLAG_INEXACT
    cbz     w4, 3f
    adds    x1, x16, x9
    b.eq    L_k_rint_fast_carry
    orr     w2, w5, w6
    ret
3:
    mov     x1, x16
    orr     w2, w5, w6
    ret

L_k_rint_fast_carry:
    add     w6, w6, #1
    mov     x1, #0x8000000000000000
    orr     w2, w5, w6
    ret

L_k_rint_fast_exact:
    orr     w2, w5, w6
    mov     w3, #0
    mov     w4, #0
    ret

L_k_rint_fast_lt1:
    lsl     x9, x1, #1
    ccmp    x9, #0, #4, eq              // ne iff w8 == 64 && (sig << 1) != 0
    cset    w4, ne
    mov     w16, #0x3fff
    orr     w16, w5, w16
    mov     x17, #0x8000000000000000
    csel    w2, w16, w5, ne
    csel    x1, x17, xzr, ne
    mov     w3, #SF_FLAG_INEXACT
    ret

L_k_rint_slow:
    tbnz    x1, #63, 1f
    mov     w8, #0x7fff
    cmp     w6, w8
    b.eq    1f
    cbnz    x1, 2f
    mov     x1, #0
    mov     w2, w5
    mov     w3, #0
    mov     w4, #0
    ret
2:
    clz     x8, x1
    sub     w6, w6, w8
    lsl     x1, x1, x8
1:
    mov     w8, #0x403e
    cmp     w6, w8
    b.lt    3f
    mov     w8, #0x7fff
    cmp     w6, w8
    b.ne    4f
    tst     x1, #0x7fffffffffffffff
    b.ne    L_k_rint_nan
    mov     x1, #0x8000000000000000
4:
    orr     w2, w5, w6
    mov     w3, #0
    mov     w4, #0
    ret

L_k_rint_nan:
    lsl     x8, x1, #1
    cmp     x8, #0
    cset    w3, gt
    lsl     w3, w3, #4
    orr     x1, x1, #0xC000000000000000
    uxth    w2, w2
    mov     w4, #0
    ret

3:
    mov     w8, #0x3ffe
    cmp     w6, w8
    b.gt    L_k_rint_mid

    mov     w3, #SF_FLAG_INEXACT
    cbnz    w7, 5f
    lsl     x9, x1, #1
    cmp     w6, w8
    ccmp    x9, #0, #4, eq
    cset    w4, ne
    b       6f
5:
    lsr     w9, w5, #15                 // sign (0 or 1)
    mov     w10, #3
    sub     w10, w10, w9                // sign ? MIN(2) : MAX(3)
    cmp     w7, w10
    cset    w4, eq
6:
    cmp     w4, #0
    mov     w16, #0x3fff
    orr     w16, w5, w16
    mov     x17, #0x8000000000000000
    csel    w2, w16, w5, ne
    csel    x1, x17, xzr, ne
    ret

L_k_rint_mid:
    mov     w8, #0x403e
    sub     w8, w8, w6
    mov     x9, #1
    lsl     x9, x9, x8                  // ulp
    sub     x10, x9, #1                 // mask
    and     x11, x1, x10                // roundBits
    cbz     x11, L_k_rint_fast_exact
    bic     x16, x1, x10                // trunc
    mov     w3, #SF_FLAG_INEXACT
    cbnz    w7, 7f
    lsr     x17, x9, #1
    cmp     x11, x17
    b.ne    8f
    tst     x16, x9
    cset    w4, ne
    b       9f
8:
    cset    w4, hi
    b       9f
7:
    lsr     w17, w5, #15
    mov     w8, #3
    sub     w8, w8, w17
    cmp     w7, w8
    cset    w4, eq
9:
    cbz     w4, 10f
    adds    x1, x16, x9
    b.eq    L_k_rint_fast_carry
    orr     w2, w5, w6
    ret
10:
    mov     x1, x16
    orr     w2, w5, w6
    ret

// ============================================================================
// Internal Helper 6: L_k_frndint_f64_c1
// Ultra-fast zero-call f64 roundToInt with exact C1 direction bit!
// Input:  x1 = f64_bits, w7 = rm (0=RNE, 1=MINMAG, 2=MIN, 3=MAX)
// Output: x0 = res_f64_bits, w1 = flags, w2 = c1, w3 = denorm_input
// Clobbers: x0..x6, x8..x10, x16, x17, NZCV
// ============================================================================
L_k_frndint_f64_c1:
    lsr     x3, x1, #63                 // w3 = sign (0 or 1)
    ubfx    x4, x1, #52, #11            // w4 = exp64
    and     x5, x1, #0x000fffffffffffff // x5 = frac

    mov     w6, #0x433
    subs    w6, w6, w4                  // shift = 0x433 - exp64
    b.le    L_k_rint64_ge_2p52
    cmp     w6, #52
    b.hi    L_k_rint64_lt1

    // 1.0 <= |x| < 2^52 (shift in 1..52)
    mov     x8, #1
    lsl     x8, x8, x6                  // ulp
    sub     x9, x8, #1                  // mask
    and     x10, x1, x9                 // roundBits
    cbz     x10, L_k_rint64_exact
    bic     x16, x1, x9                 // trunc_bits
    cbnz    w7, 1f
    lsr     x17, x8, #1                 // half
    cmp     x10, x17
    b.ne    2f
    tst     x16, x8
    cset    w2, ne
    b       3f
2:
    cset    w2, hi
    b       3f
1:
    mov     w17, #3
    sub     w17, w17, w3
    cmp     w7, w17
    cset    w2, eq
3:
    add     x0, x16, x8                 // IEEE-754 mantissa overflow carries into exp!
    cmp     w2, #0
    csel    x0, x0, x16, ne
    mov     w1, #SF_FLAG_INEXACT
    mov     w3, #0                      // denorm = 0
    ret

L_k_rint64_exact:
    mov     x0, x1
    mov     w1, #0
    mov     w2, #0
    mov     w3, #0
    ret

L_k_rint64_lt1:
    lsl     x8, x1, #1
    cbz     x8, L_k_rint64_exact        // +/-0.0
    cmp     w4, #0
    cset    w8, eq                      // w8 = denorm_input (1 iff exp64==0 && frac!=0)
    cbnz    w7, 4f
    mov     w9, #0x3fe
    cmp     w4, w9
    ccmp    x5, #0, #4, eq              // ne iff exp64 == 0x3FE && frac != 0
    cset    w2, ne
    b       5f
4:
    mov     w9, #3
    sub     w9, w9, w3
    cmp     w7, w9
    cset    w2, eq
5:
    mov     x9, #0x3ff0000000000000
    cmp     w2, #0
    csel    x0, x9, xzr, ne
    orr     x0, x0, x3, lsl #63
    mov     w1, #SF_FLAG_INEXACT
    mov     w3, w8
    ret

L_k_rint64_ge_2p52:
    mov     w8, #0x7ff
    cmp     w4, w8
    b.ne    L_k_rint64_exact
    cbz     x5, L_k_rint64_exact        // +/-Inf
    // NaN: quieten bit 51, raise INVALID if sNaN (bit 51 == 0)
    orr     x0, x1, #0x0008000000000000
    tbz     x1, #51, 6f
    mov     w1, #0
    b       7f
6:
    mov     w1, #SF_FLAG_INVALID
7:
    mov     w2, #0
    mov     w3, #0
    ret

// ============================================================================
// Internal Helper 7: L_k_fist_ext80_c1
// Single-pass extF80 -> i16/i32/i64 with exact C1 direction bit!
// Input:  x1 = signif, w2 = signexp, w7 = effective_rm, w4 = width (2/4/8), w5 = trunc (0/1)
// Output: x0 = int_bits (masked to width), w1 = flags, w2 = c1
// Clobbers: x0..x3, x6, x8..x11, x16, x17, NZCV
// ============================================================================
L_k_fist_ext80_c1:
    ubfx    w3, w2, #15, #1             // w3 = sign
    and     w6, w2, #0x7fff             // w6 = exp

    mov     w8, #0x403e
    subs    w8, w8, w6                  // w8 = shift = 0x403E - exp
    b.lt    L_k_fist_invalid

    cbz     w8, L_k_fist_shift0
    cmp     w8, #64
    b.hs    L_k_fist_ge64
    lsr     x9, x1, x8                  // intMag
    neg     w16, w8
    lsl     x10, x1, x16                // sigExtra
    b       L_k_fist_round

L_k_fist_shift0:
    mov     x9, x1
    mov     x10, #0
    b       L_k_fist_round

L_k_fist_ge64:
    mov     x9, #0
    b.hi    1f
    mov     x10, x1
    b       L_k_fist_round
1:
    cmp     x1, #0
    cset    x10, ne

L_k_fist_round:
    cbz     x10, L_k_fist_inc0
    cbz     w7, L_k_fist_rne
    cmp     w7, #SF_ROUND_MINMAG
    b.eq    L_k_fist_inc0
    mov     w16, #3
    sub     w16, w16, w3
    cmp     w7, w16
    cset    w11, eq
    b       L_k_fist_range

L_k_fist_rne:
    and     x16, x9, #1
    orr     x16, x16, x10, lsl #1
    cmp     x10, #0
    ccmp    x16, #0, #4, mi
    cset    w11, ne
    b       L_k_fist_range

L_k_fist_inc0:
    mov     w11, #0

L_k_fist_range:
    adds    x9, x9, w11, uxtw
    b.hs    L_k_fist_invalid

    cmp     w4, #8
    b.eq    2f
    cmp     w4, #2
    mov     w16, #0x7fff
    mov     w17, #0x7fffffff
    csel    x16, x16, x17, eq
    b       3f
2:
    mov     x16, #0x7fffffffffffffff
3:
    add     x16, x16, w3, uxtw          // maxMag = (2^(8*w-1) - 1) + sign
    cmp     x9, x16
    b.hi    L_k_fist_invalid

    cmp     w3, #0
    cneg    x0, x9, ne
    cmp     w4, #8
    b.eq    4f
    cmp     w4, #2
    uxth    x16, w0
    uxtw    x17, w0
    csel    x0, x16, x17, eq
4:
    cmp     x10, #0
    cset    w1, ne
    cmp     w5, #0
    csel    w2, wzr, w11, ne
    ret

L_k_fist_invalid:
    mov     w1, #SF_FLAG_INVALID
    mov     w2, #0
    cmp     w4, #8
    b.eq    5f
    cmp     w4, #2
    mov     w16, #0x8000
    mov     w17, #0x80000000
    csel    w0, w16, w17, eq
    ret
5:
    mov     x0, #0x8000000000000000
    ret

// ============================================================================
// Internal Helper 8: L_k_i64_to_ext80_f64
// Exact i64 -> ext80 + rounded f64 (100% inline, zero calls!)
// Input:  x1 = i64_bits, w7 = rm
// Output: x0 = f64_bits, x1 = signif, w2 = signexp
// Clobbers: x0..x6, x8, x16, x17, NZCV
// ============================================================================
L_k_i64_to_ext80_f64:
    cbz     x1, L_k_i64_zero
    cmp     x1, #0
    cneg    x3, x1, lt                  // mag
    cset    w4, lt                      // sign (0 or 1)
    clz     x5, x3                      // lz in [0..63]
    lsl     x1, x3, x5                  // signif (bit 63 == 1)
    mov     w6, #0x403e
    sub     w6, w6, w5
    orr     w2, w6, w4, lsl #15         // signexp

    // Round signif (x1) to f64 with exp64 = 0x43D - lz (always normal!)
    mov     w6, #0x43d
    sub     w6, w6, w5                  // exp64
    and     x3, x1, #1
    orr     x3, x3, x1, lsr #1          // sig64
    and     x8, x3, #0x3ff              // roundBits
    cbnz    w7, 1f
    add     x0, x3, #0x200
    lsr     x0, x0, #10
    cmp     x8, #0x200
    bic     x16, x0, #1
    csel    x0, x16, x0, eq
    b       2f
1:
    mov     w16, #3
    sub     w16, w16, w4                // sign ? MIN(2) : MAX(3)
    cmp     w7, w16
    mov     x17, #0x3ff
    csel    x17, x17, xzr, eq
    add     x0, x3, x17
    lsr     x0, x0, #10
2:
    uxtw    x6, w6
    lsl     x6, x6, #52
    add     x0, x0, x6
    orr     x0, x0, x4, lsl #63
    ret

L_k_i64_zero:
    mov     x0, #0
    mov     w2, #0
    ret

// ============================================================================
// Exported C-ABI Entry Points for crates/runtime/src/x87_softfloat.rs
// All take x0 = out: *mut X87SoftFloatResult and <= 3 integer args in x1..x3!
// ============================================================================

.macro WRITE_SF_RESULT out, val, psig, meta
    stp     \val, \psig, [\out]
    stp     \meta, xzr, [\out, #16]
.endm

// 1. cross86_sf_arm64_fsqrt_f64(out: *mut X87SoftFloatResult, bits: u64, fcw: u32)
SYM_BEGIN cross86_sf_arm64_fsqrt_f64
    stp     x19, x20, [sp, #-32]!
    str     x30, [sp, #16]
    mov     x19, x0                     // x19 = out
    DECODE_FCW_RM w2, w7, w16
    DECODE_FCW_PREC w2, w8, w16
    bl      L_k_f64_to_ext80            // x1=signif, w2=signexp, w6=sNaN_inv, w5=denorm
    orr     w20, w5, w6, lsl #8         // w20 = (sNaN_inv << 8) | denorm
    bl      L_k_sqrt_ext80_c1           // x1=psig, w2=pse, w3=flags, w4=c1 (w7=rm kept)
    orr     w3, w3, w20, lsr #8
    and     w5, w20, #0xff
    mov     x9, x1                      // save psig in x9 (preserved by L_k_ext80_to_f64_c1!)
    PACK_SF_META x10, w2, w3, w4, w5, 1, x16 // save meta in x10 (preserved!)
    bl      L_k_ext80_to_f64_c1         // x0 = f64_bits
    WRITE_SF_RESULT x19, x0, x9, x10
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret
SYM_END cross86_sf_arm64_fsqrt_f64

// 2. cross86_sf_arm64_fsqrt_ext80(out, signif: u64, signexp: u32, fcw: u32)
SYM_BEGIN cross86_sf_arm64_fsqrt_ext80
    stp     x19, x30, [sp, #-16]!
    mov     x19, x0                     // x19 = out
    DECODE_FCW_RM w3, w7, w16
    DECODE_FCW_PREC w3, w8, w16
    and     w9, w2, #0x7fff
    cmp     w9, #0
    ccmp    x1, #0, #4, eq              // ne iff (signexp & 0x7FFF) == 0 && signif != 0
    cset    w11, ne                     // w11 = denorm (preserved? save in w11? Wait: sqrt clobbers w11!)
    // Compute denorm into x19 low bit? out is 8-byte aligned! Use bit 0 of x19!
    orr     x19, x19, x11
    bl      L_k_sqrt_ext80_c1           // x1=psig, w2=pse, w3=flags, w4=c1 (w7=rm kept)
    and     w5, w19, #1
    bic     x19, x19, #1
    mov     x9, x1
    PACK_SF_META x10, w2, w3, w4, w5, 1, x16
    bl      L_k_ext80_to_f64_c1
    WRITE_SF_RESULT x19, x0, x9, x10
    ldp     x19, x30, [sp], #16
    ret
SYM_END cross86_sf_arm64_fsqrt_ext80

// 3. cross86_sf_arm64_frndint_f64(out, bits: u64, fcw: u32)
SYM_BEGIN cross86_sf_arm64_frndint_f64
    mov     x12, x0                     // x12 = out (preserved by L_k_frndint_f64_c1!)
    mov     x15, x30                    // save lr in x15 (zero stack!)
    DECODE_FCW_RM w2, w7, w16
    bl      L_k_frndint_f64_c1          // x0=val, w1=flags, w2=c1, w3=denorm
    PACK_SF_META x10, wzr, w1, w2, w3, 0, x16
    WRITE_SF_RESULT x12, x0, xzr, x10
    ret     x15
SYM_END cross86_sf_arm64_frndint_f64

// 4. cross86_sf_arm64_frndint_ext80(out, signif: u64, signexp: u32, fcw: u32)
SYM_BEGIN cross86_sf_arm64_frndint_ext80
    mov     x12, x0                     // x12 = out (preserved by both helpers!)
    mov     x15, x30                    // save lr in x15 (zero stack!)
    DECODE_FCW_RM w3, w7, w16
    and     w9, w2, #0x7fff
    cmp     w9, #0
    ccmp    x1, #0, #4, eq
    cset    w9, ne
    orr     x12, x12, x9                // stash denorm in aligned bit 0 of x12
    bl      L_k_rint_ext80_c1           // x1=psig, w2=pse, w3=flags, w4=c1
    and     w5, w12, #1
    bic     x12, x12, #1
    mov     x9, x1
    PACK_SF_META x10, w2, w3, w4, w5, 1, x16
    bl      L_k_ext80_to_f64_c1
    WRITE_SF_RESULT x12, x0, x9, x10
    ret     x15
SYM_END cross86_sf_arm64_frndint_ext80

// 5. cross86_sf_arm64_fist_f64(out, bits: u64, packed_ctrl: u32)
// packed_ctrl: [15:0]=fcw, [23:16]=width, [31:24]=truncate
SYM_BEGIN cross86_sf_arm64_fist_f64
    mov     x12, x0
    mov     x15, x30
    DECODE_FCW_RM w2, w7, w16
    ubfx    w4, w2, #16, #8             // width
    lsr     w5, w2, #24                 // truncate
    cmp     w5, #0
    mov     w16, #SF_ROUND_MINMAG
    csel    w7, w16, w7, ne             // effective_rm
    mov     w9, w4                      // stash width in w9, trunc in w10
    mov     w10, w5
    bl      L_k_f64_to_ext80            // x1=signif, w2=signexp, w6=sNaN_inv, w5=denorm
    mov     w11, w5                     // Wait: L_k_fist_ext80_c1 clobbers w11! Stash denorm in x12 bit 0!
    orr     x12, x12, x5
    mov     w4, w9
    mov     w5, w10
    bl      L_k_fist_ext80_c1           // x0=val, w1=flags, w2=c1
    and     w5, w12, #1
    bic     x12, x12, #1
    PACK_SF_META x10, wzr, w1, w2, w5, 0, x16
    WRITE_SF_RESULT x12, x0, xzr, x10
    ret     x15
SYM_END cross86_sf_arm64_fist_f64

// 6. cross86_sf_arm64_fist_ext80(out, signif: u64, signexp_fcw: u32, width_trunc: u32)
// signexp_fcw: [15:0]=signexp, [31:16]=fcw; width_trunc: [7:0]=width, [15:8]=truncate
SYM_BEGIN cross86_sf_arm64_fist_ext80
    mov     x12, x0
    mov     x15, x30
    lsr     w16, w2, #16                // fcw
    uxth    w2, w2                      // signexp
    DECODE_FCW_RM w16, w7, w17
    and     w4, w3, #0xff               // width
    ubfx    w5, w3, #8, #8              // truncate
    cmp     w5, #0
    mov     w16, #SF_ROUND_MINMAG
    csel    w7, w16, w7, ne
    and     w9, w2, #0x7fff
    cmp     w9, #0
    ccmp    x1, #0, #4, eq
    cset    w9, ne
    orr     x12, x12, x9                // stash denorm in x12 bit 0
    bl      L_k_fist_ext80_c1
    and     w5, w12, #1
    bic     x12, x12, #1
    PACK_SF_META x10, wzr, w1, w2, w5, 0, x16
    WRITE_SF_RESULT x12, x0, xzr, x10
    ret     x15
SYM_END cross86_sf_arm64_fist_ext80

// 7. cross86_sf_arm64_store_f64_from_ext80(out, signif: u64, signexp: u32, fcw: u32)
SYM_BEGIN cross86_sf_arm64_store_f64_from_ext80
    mov     x12, x0
    mov     x15, x30
    DECODE_FCW_RM w3, w7, w16
    bl      L_k_ext80_to_f64_c1
    PACK_SF_META x10, wzr, w1, w2, wzr, 0, x16
    WRITE_SF_RESULT x12, x0, xzr, x10
    ret     x15
SYM_END cross86_sf_arm64_store_f64_from_ext80

// 8. cross86_sf_arm64_store_f32_from_f64(out, bits: u64, fcw: u32)
SYM_BEGIN cross86_sf_arm64_store_f32_from_f64
    mov     x12, x0
    mov     x15, x30
    DECODE_FCW_RM w2, w7, w16
    bl      L_k_f64_to_ext80            // x1=signif, w2=signexp, w6=sNaN_inv, w5=denorm
    mov     w9, w5                      // w9 = denorm (preserved by L_k_ext80_to_f32_c1!)
    bl      L_k_ext80_to_f32_c1         // x0=f32_bits, w1=flags, w2=c1
    PACK_SF_META x10, wzr, w1, w2, w9, 0, x16
    WRITE_SF_RESULT x12, x0, xzr, x10
    ret     x15
SYM_END cross86_sf_arm64_store_f32_from_f64

// 9. cross86_sf_arm64_store_f32_from_ext80(out, signif: u64, signexp: u32, fcw: u32)
SYM_BEGIN cross86_sf_arm64_store_f32_from_ext80
    mov     x12, x0
    mov     x15, x30
    DECODE_FCW_RM w3, w7, w16
    and     w9, w2, #0x7fff
    cmp     w9, #0
    ccmp    x1, #0, #4, eq
    cset    w9, ne                      // w9 = denorm (preserved!)
    bl      L_k_ext80_to_f32_c1
    PACK_SF_META x10, wzr, w1, w2, w9, 0, x16
    WRITE_SF_RESULT x12, x0, xzr, x10
    ret     x15
SYM_END cross86_sf_arm64_store_f32_from_ext80

// 10. cross86_sf_arm64_load_i64_to_f64(out, bits: u64, fcw: u32)
SYM_BEGIN cross86_sf_arm64_load_i64_to_f64
    mov     x12, x0
    mov     x15, x30
    DECODE_FCW_RM w2, w7, w16
    bl      L_k_i64_to_ext80_f64        // x0=f64_bits, x1=signif, w2=signexp
    PACK_SF_META x10, w2, wzr, wzr, wzr, 1, x16
    WRITE_SF_RESULT x12, x0, x1, x10
    ret     x15
SYM_END cross86_sf_arm64_load_i64_to_f64
