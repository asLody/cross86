// ============================================================================
// Pure ARM64 Assembly SoftFloat-3e 80-bit Extended Floating-Point (extF80)
//
// Targets: Linux AArch64 ELF, macOS Apple Silicon Mach-O, Windows ARM64 COFF,
//          and Windows ARM64EC COFF (via core::arch::global_asm!).
//
// Register discipline:
//   - Touch ONLY standard caller-saved GPRs x0..x12, x15, x16, x17 (+ NZCV),
//     plus callee-saved x19, x20 (saved/restored on stack in div/sqrt/rem).
//   - NEVER touch x13, x14 (ARM64EC reserved), x18 (platform/TEB), or v0..v31.
//   - NEVER read or write FPCR / FPSR.
// ============================================================================

.equ SF_STATE_TININESS,     0
.equ SF_STATE_RM,           1
.equ SF_STATE_FLAGS,        2
.equ SF_STATE_PREC,         3

.equ SF_ROUND_NEAR_EVEN,    0
.equ SF_ROUND_MINMAG,       1
.equ SF_ROUND_MIN,          2
.equ SF_ROUND_MAX,          3
.equ SF_ROUND_NEAR_MAXMAG,  4
.equ SF_ROUND_ODD,          6

.equ SF_TININESS_BEFORE,    0
.equ SF_TININESS_AFTER,     1

.equ SF_FLAG_INEXACT,       1
.equ SF_FLAG_UNDERFLOW,     2
.equ SF_FLAG_OVERFLOW,      4
.equ SF_FLAG_INFINITE,      8
.equ SF_FLAG_INVALID,       16

.macro SF_LOAD_RM_PREC x_state, w_out, w_tmp
    ldrb    \w_out, [\x_state, #SF_STATE_RM]
    ldrb    \w_tmp, [\x_state, #SF_STATE_PREC]
    orr     \w_out, \w_out, \w_tmp, lsl #8
.endm

.macro SF_LOAD_RM x_state, w_out
    ldrb    \w_out, [\x_state, #SF_STATE_RM]
.endm

.macro SF_LOAD_TININESS x_state, w_out
    ldrb    \w_out, [\x_state, #SF_STATE_TININESS]
.endm

.macro SF_SET_INEXACT x_state, w_tmp
    ldrb    \w_tmp, [\x_state, #SF_STATE_FLAGS]
    tbnz    \w_tmp, #0, 9901f
    orr     \w_tmp, \w_tmp, #SF_FLAG_INEXACT
    strb    \w_tmp, [\x_state, #SF_STATE_FLAGS]
9901:
.endm

.macro SF_RAISE_FLAGS x_state, imm, w_tmp
    ldrb    \w_tmp, [\x_state, #SF_STATE_FLAGS]
    orr     \w_tmp, \w_tmp, #\imm
    strb    \w_tmp, [\x_state, #SF_STATE_FLAGS]
.endm

.macro SF_RAISE_OVF_INX x_state, w_tmp
    ldrb    \w_tmp, [\x_state, #SF_STATE_FLAGS]
    orr     \w_tmp, \w_tmp, #SF_FLAG_OVERFLOW
    orr     \w_tmp, \w_tmp, #SF_FLAG_INEXACT
    strb    \w_tmp, [\x_state, #SF_STATE_FLAGS]
.endm

    TEXT_SECTION

// ============================================================================
// 1. State, NaN Propagation, and Rounding/Packing Core
// ============================================================================

SYM_BEGIN cross86_softfloat_raiseFlags
    and     w1, w1, #0xff
    cbz     w1, 1f
    ldrb    w2, [x0, #SF_STATE_FLAGS]
    orr     w2, w2, w1
    strb    w2, [x0, #SF_STATE_FLAGS]
1:
    ret
SYM_END cross86_softfloat_raiseFlags

SYM_BEGIN cross86_extF80_isSignalingNaN
    mvn     w1, w1
    lsl     x0, x0, #1
    tst     w1, #0x7fff
    ccmp    x0, #0, #4, eq
    cset    w0, gt
    ret
SYM_END cross86_extF80_isSignalingNaN

SYM_BEGIN cross86_softfloat_extF80UIToCommonNaN
    mvn     w4, w1
    lsl     x5, x2, #1
    tst     w4, #0x7fff
    ccmp    x5, #0, #4, eq
    b.le    1f
    SF_RAISE_FLAGS x0, SF_FLAG_INVALID, w6
1:
    ubfx    w4, w1, #15, #1
    strb    w4, [x3]
    stp     xzr, x5, [x3, #8]
    ret
SYM_END cross86_softfloat_extF80UIToCommonNaN

SYM_BEGIN cross86_softfloat_commonNaNToExtF80UI
    ldrb    w2, [x0]
    ldr     x3, [x0, #16]
    mov     w1, #0x7fff
    bfi     w1, w2, #15, #1
    lsr     x0, x3, #1
    orr     x0, x0, #0xC000000000000000
    ret
SYM_END cross86_softfloat_commonNaNToExtF80UI

SYM_BEGIN cross86_softfloat_propagateNaNExtF80UI
L_sf_propagateNaNExtF80UI:
    uxth    w1, w1
    uxth    w3, w3

    mvn     w16, w1
    lsl     x17, x2, #1
    tst     w16, #0x7fff
    ccmp    x17, #0, #4, eq
    cset    w5, ne
    cset    w6, gt

    mvn     w16, w3
    lsl     x17, x4, #1
    tst     w16, #0x7fff
    ccmp    x17, #0, #4, eq
    cset    w7, ne
    cset    w8, gt

    orr     w16, w6, w8
    cbz     w16, L_sf_prop_larger_mag

    SF_RAISE_FLAGS x0, SF_FLAG_INVALID, w16

    cbz     w6, L_sf_prop_b_snan
    cbnz    w8, L_sf_prop_larger_mag
    cbnz    w7, L_sf_prop_ret_b
    b       L_sf_prop_ret_a

L_sf_prop_b_snan:
    cbnz    w5, L_sf_prop_ret_a
    b       L_sf_prop_ret_b

L_sf_prop_larger_mag:
    and     w5, w1, #0x7fff
    and     w6, w3, #0x7fff
    cmp     w5, w6
    b.lo    L_sf_prop_ret_b
    b.hi    L_sf_prop_ret_a
    cmp     x2, x4
    b.lo    L_sf_prop_ret_b
    b.hi    L_sf_prop_ret_a
    cmp     w1, w3
    b.lo    L_sf_prop_ret_a

L_sf_prop_ret_b:
    orr     x0, x4, #0xC000000000000000
    mov     w1, w3
    ret

L_sf_prop_ret_a:
    orr     x0, x2, #0xC000000000000000
    ret
SYM_END cross86_softfloat_propagateNaNExtF80UI

SYM_BEGIN cross86_softfloat_normSubnormalExtF80Sig
    clz     x2, x0
    lsl     x1, x0, x2
    neg     x0, x2
    ret
SYM_END cross86_softfloat_normSubnormalExtF80Sig

SYM_BEGIN cross86_softfloat_normRoundPackToExtF80
L_sf_normRoundPackToExtF80:
    cbnz    x3, 1f
    sub     w2, w2, #64
    mov     x3, x4
    mov     x4, #0
    cbnz    x3, 1f
    sub     w2, w2, #64
    b       L_sf_rp_entry
1:
    clz     x6, x3
    cbz     w6, L_sf_rp_entry
    sub     w2, w2, w6
    lsl     x3, x3, x6
    neg     x7, x6
    lsr     x8, x4, x7
    orr     x3, x3, x8
    lsl     x4, x4, x6
    b       L_sf_rp_entry
SYM_END cross86_softfloat_normRoundPackToExtF80

SYM_BEGIN cross86_softfloat_roundPackToExtF80
L_sf_rp_entry:
    and     w1, w1, #1
    and     w8, w5, #0xff
    SF_LOAD_RM x0, w6
    cmp     w6, #SF_ROUND_NEAR_EVEN
    cset    w5, eq

    cmp     w8, #80
    b.eq    L_sf_rp_prec80
    cmp     w8, #64
    b.ne    1f
    mov     x7, #0x400
    mov     x16, #0x7ff
    b       L_sf_rp_prec_narrow
1:
    cmp     w8, #32
    b.ne    L_sf_rp_prec80
    movz    x7, #0x80, lsl #32
    mov     x16, #0x000000ffffffffff

L_sf_rp_prec_narrow:
    cmp     x4, #0
    cset    x8, ne
    orr     x3, x3, x8
    mov     x4, x16

    cbnz    w5, 2f
    cmp     w6, #SF_ROUND_NEAR_MAXMAG
    b.eq    2f
    mov     w8, #3
    sub     w8, w8, w1
    cmp     w6, w8
    csel    x7, x4, xzr, eq
2:
    and     x8, x3, x4

    sub     w16, w2, #1
    mov     w17, #0x7ffd
    cmp     w16, w17
    b.hs    L_sf_rp_narrow_special

L_sf_rp_narrow_normal:
    cbz     x8, 3f
    SF_SET_INEXACT x0, w16
    cmp     w6, #SF_ROUND_ODD
    b.ne    3f
    bic     x3, x3, x4
    add     x16, x4, #1
    orr     x3, x3, x16
    b       L_sf_rp_pack
3:
    adds    x3, x3, x7
    b.lo    4f
    add     w2, w2, #1
    mov     x3, #0x8000000000000000
4:
    add     x16, x4, #1
    cbz     w5, 5f
    cmp     x16, x8, lsl #1
    orr     x17, x4, x16
    csel    x4, x17, x4, eq
5:
    bic     x3, x3, x4
    b       L_sf_rp_pack

L_sf_rp_narrow_special:
    cmp     w2, #0
    b.gt    L_sf_rp_narrow_check_ovf

    SF_LOAD_TININESS x0, w16
    cbz     w16, L_sf_rp_narrow_tiny1
    cmp     w2, #0
    b.lt    L_sf_rp_narrow_tiny1
    adds    x16, x3, x7
    cset    w8, lo
    b       L_sf_rp_narrow_shift
L_sf_rp_narrow_tiny1:
    mov     w8, #1

L_sf_rp_narrow_shift:
    mov     w16, #1
    sub     w16, w16, w2
    cmp     w16, #63
    b.hs    6f
    neg     w17, w16
    lsl     x17, x3, x17
    lsr     x3, x3, x16
    cmp     x17, #0
    cset    x17, ne
    orr     x3, x3, x17
    b       7f
6:
    cmp     x3, #0
    cset    x3, ne
7:
    and     x16, x3, x4
    cbz     x16, 9f
    cbz     w8, 8f
    SF_RAISE_FLAGS x0, 3, w17
    b       10f
8:
    SF_SET_INEXACT x0, w17
10:
    cmp     w6, #SF_ROUND_ODD
    b.ne    9f
    add     x17, x4, #1
    orr     x3, x3, x17
9:
    add     x3, x3, x7
    lsr     x2, x3, #63
    add     x17, x4, #1
    cbz     w5, 11f
    cmp     x17, x16, lsl #1
    orr     x17, x4, x17
    csel    x4, x17, x4, eq
11:
    bic     x3, x3, x4
    b       L_sf_rp_pack

L_sf_rp_narrow_check_ovf:
    mov     w16, #0x7ffe
    cmp     w2, w16
    b.gt    L_sf_rp_overflow
    adds    x16, x3, x7
    b.hs    L_sf_rp_overflow
    b       L_sf_rp_narrow_normal

L_sf_rp_prec80:
    lsr     x7, x4, #63
    cbnz    w5, 12f
    cmp     w6, #SF_ROUND_NEAR_MAXMAG
    b.eq    12f
    mov     w8, #3
    sub     w8, w8, w1
    cmp     w6, w8
    ccmp    x4, #0, #4, eq
    cset    w7, ne
12:
    sub     w8, w2, #1
    mov     w16, #0x7ffd
    cmp     w8, w16
    b.hs    L_sf_rp_80_special

L_sf_rp_80_normal:
    cbz     x4, L_sf_rp_pack
    SF_SET_INEXACT x0, w8
    cmp     w6, #SF_ROUND_ODD
    b.ne    13f
    orr     x3, x3, #1
    b       L_sf_rp_pack
13:
    cbz     w7, L_sf_rp_pack
    adds    x3, x3, #1
    b.ne    14f
    add     w2, w2, #1
    mov     x3, #0x8000000000000000
    b       L_sf_rp_pack
14:
    cbz     w5, L_sf_rp_pack
    lsl     x8, x4, #1
    cmp     x8, #0
    bic     x16, x3, #1
    csel    x3, x16, x3, eq
    b       L_sf_rp_pack

L_sf_rp_80_special:
    cmp     w2, #0
    b.gt    L_sf_rp_80_check_ovf

    SF_LOAD_TININESS x0, w16
    cmp     w16, #0
    ccmp    w2, #0, #0, ne
    ccmp    w7, #0, #4, eq
    b.eq    L_sf_rp_80_tiny1
    cmn     x3, #1
    cset    w8, ne
    b       L_sf_rp_80_shift
L_sf_rp_80_tiny1:
    mov     w8, #1

L_sf_rp_80_shift:
    mov     w16, #1
    sub     w16, w16, w2
    mov     w2, #0
    cmp     x4, #0
    cset    x7, ne
    cmp     w16, #64
    b.hs    15f
    neg     w17, w16
    lsl     x4, x3, x17
    lsr     x3, x3, x16
    b       17f
15:
    b.hi    16f
    mov     x4, x3
    mov     x3, #0
    b       17f
16:
    cmp     x3, #0
    cset    x4, ne
    mov     x3, #0
17:
    orr     x4, x4, x7
    cbz     x4, L_sf_rp_pack

    cbz     w8, 18f
    SF_RAISE_FLAGS x0, 3, w16
    b       19f
18:
    SF_SET_INEXACT x0, w16
19:
    cmp     w6, #SF_ROUND_ODD
    b.ne    20f
    orr     x3, x3, #1
    b       L_sf_rp_pack
20:
    lsr     x7, x4, #63
    cbnz    w5, 21f
    cmp     w6, #SF_ROUND_NEAR_MAXMAG
    b.eq    21f
    mov     w16, #3
    sub     w16, w16, w1
    cmp     w6, w16
    cset    w7, eq
21:
    cbz     w7, L_sf_rp_pack
    add     x3, x3, #1
    cbz     w5, 22f
    lsl     x16, x4, #1
    cmp     x16, #0
    bic     x17, x3, #1
    csel    x3, x17, x3, eq
22:
    lsr     x2, x3, #63
    b       L_sf_rp_pack

L_sf_rp_80_check_ovf:
    mov     w16, #0x7ffe
    cmp     w2, w16
    b.gt    L_sf_rp_80_ovf
    cmn     x3, #1
    ccmp    w7, #0, #4, eq
    b.eq    L_sf_rp_80_normal
L_sf_rp_80_ovf:
    mov     x4, #0

L_sf_rp_overflow:
    SF_RAISE_OVF_INX x0, w16
    cbnz    w5, L_sf_rp_ovf_inf
    cmp     w6, #SF_ROUND_NEAR_MAXMAG
    b.eq    L_sf_rp_ovf_inf
    mov     w16, #3
    sub     w16, w16, w1
    cmp     w6, w16
    b.eq    L_sf_rp_ovf_inf
    mov     w2, #0x7ffe
    mvn     x3, x4
    b       L_sf_rp_pack

L_sf_rp_ovf_inf:
    mov     w2, #0x7fff
    mov     x3, #0x8000000000000000

L_sf_rp_pack:
    and     w2, w2, #0x7fff
    orr     w1, w2, w1, lsl #15
    mov     x0, x3
    ret
SYM_END cross86_softfloat_roundPackToExtF80

// ============================================================================
// 2. Addition & Subtraction
// ============================================================================

SYM_BEGIN cross86_softfloat_addMagsExtF80
    mov     x8, x2
    mov     w2, w1
    mov     x1, x8
    mov     x8, x4
    mov     w4, w3
    mov     x3, x8
    and     w6, w5, #1
    lsl     w6, w6, #15
    b       L_sf_add_mags
SYM_END cross86_softfloat_addMagsExtF80

SYM_BEGIN cross86_softfloat_subMagsExtF80
    mov     x8, x2
    mov     w2, w1
    mov     x1, x8
    mov     x8, x4
    mov     w4, w3
    mov     x3, x8
    and     w6, w5, #1
    lsl     w6, w6, #15
    b       L_sf_sub_mags
SYM_END cross86_softfloat_subMagsExtF80

SYM_BEGIN cross86_extF80_sub
    and     w6, w2, #0x8000
    eor     w7, w2, w4
    tbz     w7, #15, L_sf_sub_mags
    b       L_sf_add_mags
SYM_END cross86_extF80_sub

SYM_BEGIN cross86_extF80_add
    and     w6, w2, #0x8000
    eor     w7, w2, w4
    tbnz    w7, #15, L_sf_sub_mags

L_sf_add_mags:
    and     w5, w2, #0x7fff
    and     w7, w4, #0x7fff
    SF_LOAD_RM_PREC x0, w8, w16

    cmp     w8, #0x5000
    b.ne    L_sf_add_mags_slow
    sub     w16, w5, #1
    sub     w17, w7, #1
    mov     w8, #0x7ffd
    cmp     w16, w8
    ccmp    w17, w8, #2, lo
    b.hs    L_sf_add_mags_slow_5000
    and     x16, x1, x3
    tbz     x16, #63, L_sf_add_mags_slow_5000

    subs    w8, w5, w7
    b.eq    L_sf_add_fast_eq_exp

    csneg   w8, w8, w8, gt
    csel    w5, w5, w7, gt
    csel    x16, x1, x3, gt
    csel    x17, x3, x1, gt

    cmp     w8, #64
    b.hs    L_sf_add_fast_d64

    lsr     x1, x17, x8
    neg     w2, w8
    lsl     x4, x17, x2
    adds    x3, x16, x1
    b.lo    L_sf_add_fast_rne

    cmp     x4, #0
    cset    x1, ne
    lsl     x4, x3, #63
    orr     x4, x4, x1
    lsr     x3, x3, #1
    orr     x3, x3, #0x8000000000000000
    add     w5, w5, #1
    b       L_sf_add_fast_rne

L_sf_add_fast_eq_exp:
    add     x16, x1, x3
    lsl     x4, x16, #63
    lsr     x3, x16, #1
    orr     x3, x3, #0x8000000000000000
    add     w5, w5, #1
    b       L_sf_add_fast_rne

L_sf_add_fast_d64:
    cmp     w8, #64
    mov     x1, #1
    csel    x4, x17, x1, eq
    mov     x3, x16

L_sf_add_fast_rne:
    cbz     x4, L_sf_add_fast_exact
    SF_SET_INEXACT x0, w1
    and     x8, x3, #1
    orr     x8, x8, x4, lsl #1
    cmp     x4, #0
    ccmp    x8, #0, #4, mi
    add     x0, x3, #1
    csel    x0, x0, x3, ne
    cbz     x0, L_sf_add_fast_carry
    orr     w1, w6, w5
    ret

L_sf_add_fast_exact:
    mov     x0, x3
    orr     w1, w6, w5
    ret

L_sf_add_fast_carry:
    add     w5, w5, #1
    mov     x0, #0x8000000000000000
    orr     w1, w6, w5
    ret

L_sf_add_mags_slow_5000:
    mov     w8, #0x5000

L_sf_add_mags_slow:
    subs    w16, w5, w7
    b.ne    L_sf_add_slow_diff_nz

    mov     w17, #0x7fff
    cmp     w5, w17
    b.ne    2f
    orr     x17, x1, x3
    tst     x17, #0x7fffffffffffffff
    b.ne    L_sf_mag_prop_nan
    mov     x0, x1
    uxth    w1, w2
    ret
2:
    add     x3, x1, x3
    mov     x4, #0
    cbnz    w5, L_sf_add_slow_shr1_set_expA
    clz     x16, x3
    mov     w2, #1
    sub     w2, w2, w16
    lsl     x3, x3, x16
    b       L_sf_add_slow_round_pack

L_sf_add_slow_shr1_set_expA:
    mov     w2, w5
    b       L_sf_add_slow_shr1

L_sf_add_slow_diff_nz:
    b.gt    L_sf_add_slow_a_bigger

    mov     w17, #0x7fff
    cmp     w7, w17
    b.ne    3f
    tst     x3, #0x7fffffffffffffff
    b.ne    L_sf_mag_prop_nan
    orr     w1, w6, #0x7fff
    mov     x0, x3
    ret
3:
    mov     w2, w7
    cbnz    w5, 4f
    adds    w16, w16, #1
    mov     x4, #0
    b.eq    L_sf_add_slow_newly_aligned
4:
    neg     w16, w16
    cmp     w16, #64
    b.hs    5f
    neg     w17, w16
    lsl     x4, x1, x17
    lsr     x1, x1, x16
    b       L_sf_add_slow_newly_aligned
5:
    b.hi    6f
    mov     x4, x1
    mov     x1, #0
    b       L_sf_add_slow_newly_aligned
6:
    cmp     x1, #0
    cset    x4, ne
    mov     x1, #0
    b       L_sf_add_slow_newly_aligned

L_sf_add_slow_a_bigger:
    mov     w17, #0x7fff
    cmp     w5, w17
    b.ne    7f
    tst     x1, #0x7fffffffffffffff
    b.ne    L_sf_mag_prop_nan
    mov     x0, x1
    uxth    w1, w2
    ret
7:
    mov     w2, w5
    cbnz    w7, 8f
    subs    w16, w16, #1
    mov     x4, #0
    b.eq    L_sf_add_slow_newly_aligned
8:
    cmp     w16, #64
    b.hs    9f
    neg     w17, w16
    lsl     x4, x3, x17
    lsr     x3, x3, x16
    b       L_sf_add_slow_newly_aligned
9:
    b.hi    10f
    mov     x4, x3
    mov     x3, #0
    b       L_sf_add_slow_newly_aligned
10:
    cmp     x3, #0
    cset    x4, ne
    mov     x3, #0

L_sf_add_slow_newly_aligned:
    add     x3, x1, x3
    tbnz    x3, #63, L_sf_add_slow_round_pack

L_sf_add_slow_shr1:
    cmp     x4, #0
    cset    x16, ne
    lsl     x4, x3, #63
    orr     x4, x4, x16
    lsr     x3, x3, #1
    orr     x3, x3, #0x8000000000000000
    add     w2, w2, #1

L_sf_add_slow_round_pack:
    lsr     w1, w6, #15
    lsr     w5, w8, #8
    b       L_sf_rp_entry

L_sf_sub_mags:
    and     w5, w2, #0x7fff
    and     w7, w4, #0x7fff
    SF_LOAD_RM_PREC x0, w8, w16

    cmp     w8, #0x5000
    b.ne    L_sf_sub_mags_slow
    add     w16, w5, #1
    add     w17, w7, #1
    and     w16, w16, #0x7ffe
    and     w17, w17, #0x7ffe
    cmp     w16, #0
    ccmp    w17, #0, #4, ne
    b.eq    L_sf_sub_mags_slow
    and     x16, x1, x3
    tbz     x16, #63, L_sf_sub_mags_slow

    subs    w8, w5, w7
    b.ne    L_sf_sub_fast_diff_nz

    subs    x16, x1, x3
    b.eq    L_sf_sub_fast_zero
    cneg    x16, x16, lo
    eor     w17, w6, #0x8000
    csel    w6, w17, w6, lo
    clz     x17, x16
    lsl     x0, x16, x17
    subs    w5, w5, w17
    b.le    L_sf_sub_fast_subnorm
    orr     w1, w6, w5
    ret

L_sf_sub_fast_zero:
    mov     x0, #0
    mov     w1, #0
    ret

L_sf_sub_fast_subnorm:
    mov     w16, #1
    sub     w16, w16, w5
    lsr     x0, x0, x16
    mov     w1, w6
    ret

L_sf_sub_fast_diff_nz:
    eor     w16, w6, #0x8000
    csel    w6, w6, w16, gt
    csneg   w8, w8, w8, gt
    csel    w5, w5, w7, gt
    csel    x16, x1, x3, gt
    csel    x17, x3, x1, gt

    cmp     w8, #64
    b.hs    L_sf_sub_fast_d64

    lsr     x1, x17, x8
    neg     w2, w8
    lsl     x2, x17, x2
    negs    x4, x2
    sbc     x3, x16, x1
    cbz     x3, L_sf_sub_fast_norm_slow
    clz     x1, x3
    cbz     w1, L_sf_sub_fast_check_exp
    sub     w5, w5, w1
    lsl     x3, x3, x1
    neg     x2, x1
    lsr     x2, x4, x2
    orr     x3, x3, x2
    lsl     x4, x4, x1
    b       L_sf_sub_fast_check_exp

L_sf_sub_fast_d64:
    cmp     w8, #64
    b.hi    11f
    mov     x2, x17
    b       13f
11:
    cmp     w8, #128
    b.hs    12f
    sub     w1, w8, #64
    lsr     x2, x17, x1
    neg     w1, w8
    lsl     x7, x17, x1
    cmp     x7, #0
    cset    x7, ne
    orr     x2, x2, x7
    b       13f
12:
    mov     x2, #1
13:
    neg     x4, x2
    sub     x3, x16, #1
    tbnz    x3, #63, L_sf_sub_fast_check_exp
    sub     w5, w5, #1
    adds    x4, x4, x4
    adc     x3, x3, x3

L_sf_sub_fast_check_exp:
    cmp     w5, #0
    b.le    L_sf_sub_fast_norm_slow
    cbz     x4, L_sf_add_fast_exact
    SF_SET_INEXACT x0, w1
    and     x8, x3, #1
    orr     x8, x8, x4, lsl #1
    cmp     x4, #0
    ccmp    x8, #0, #4, mi
    add     x0, x3, #1
    csel    x0, x0, x3, ne
    cbz     x0, L_sf_add_fast_carry
    orr     w1, w6, w5
    ret

L_sf_sub_fast_norm_slow:
    lsr     w1, w6, #15
    mov     w2, w5
    mov     w5, #80
    b       L_sf_normRoundPackToExtF80

L_sf_sub_mags_slow:
    subs    w16, w5, w7
    b.gt    L_sf_sub_slow_expA_bigger
    b.lt    L_sf_sub_slow_expB_bigger

    mov     w17, #0x7fff
    cmp     w5, w17
    b.ne    14f
    orr     x17, x1, x3
    tst     x17, #0x7fffffffffffffff
    b.ne    L_sf_mag_prop_nan
    SF_RAISE_FLAGS x0, SF_FLAG_INVALID, w16
    mov     w1, #0xffff
    mov     x0, #0xC000000000000000
    ret
14:
    cmp     w5, #0
    cset    w17, eq
    add     w2, w5, w17
    mov     x4, #0
    cmp     x1, x3
    b.hi    L_sf_sub_slow_a_bigger
    b.lo    L_sf_sub_slow_b_bigger

    and     w16, w8, #0xff
    cmp     w16, #SF_ROUND_MIN
    cset    w1, eq
    lsl     w1, w1, #15
    mov     x0, #0
    ret

L_sf_sub_slow_expB_bigger:
    mov     w17, #0x7fff
    cmp     w7, w17
    b.ne    15f
    tst     x3, #0x7fffffffffffffff
    b.ne    L_sf_mag_prop_nan
    eor     w1, w6, #0x8000
    orr     w1, w1, #0x7fff
    mov     x0, #0x8000000000000000
    ret
15:
    cbnz    w5, 16f
    adds    w16, w16, #1
    mov     x4, #0
    b.eq    L_sf_sub_slow_newly_b
16:
    neg     w16, w16
    cmp     w16, #64
    b.hs    17f
    neg     w17, w16
    lsl     x4, x1, x17
    lsr     x1, x1, x16
    b       L_sf_sub_slow_newly_b
17:
    b.hi    18f
    mov     x4, x1
    mov     x1, #0
    b       L_sf_sub_slow_newly_b
18:
    cmp     w16, #128
    b.hs    19f
    sub     w17, w16, #64
    lsr     x2, x1, x17
    neg     w17, w16
    lsl     x17, x1, x17
    cmp     x17, #0
    cset    x17, ne
    orr     x4, x2, x17
    mov     x1, #0
    b       L_sf_sub_slow_newly_b
19:
    cmp     x1, #0
    cset    x4, ne
    mov     x1, #0

L_sf_sub_slow_newly_b:
    mov     w2, w7
L_sf_sub_slow_b_bigger:
    eor     w6, w6, #0x8000
    negs    x4, x4
    sbc     x3, x3, x1
    b       L_sf_sub_slow_norm_pack

L_sf_sub_slow_expA_bigger:
    mov     w17, #0x7fff
    cmp     w5, w17
    b.ne    20f
    tst     x1, #0x7fffffffffffffff
    b.ne    L_sf_mag_prop_nan
    mov     x0, x1
    uxth    w1, w2
    ret
20:
    cbnz    w7, 21f
    subs    w16, w16, #1
    mov     x4, #0
    b.eq    L_sf_sub_slow_newly_a
21:
    cmp     w16, #64
    b.hs    22f
    neg     w17, w16
    lsl     x4, x3, x17
    lsr     x3, x3, x16
    b       L_sf_sub_slow_newly_a
22:
    b.hi    23f
    mov     x4, x3
    mov     x3, #0
    b       L_sf_sub_slow_newly_a
23:
    cmp     w16, #128
    b.hs    24f
    sub     w17, w16, #64
    lsr     x2, x3, x17
    neg     w17, w16
    lsl     x17, x3, x17
    cmp     x17, #0
    cset    x17, ne
    orr     x4, x2, x17
    mov     x3, #0
    b       L_sf_sub_slow_newly_a
24:
    cmp     x3, #0
    cset    x4, ne
    mov     x3, #0

L_sf_sub_slow_newly_a:
    mov     w2, w5
L_sf_sub_slow_a_bigger:
    negs    x4, x4
    sbc     x3, x1, x3

L_sf_sub_slow_norm_pack:
    lsr     w1, w6, #15
    lsr     w5, w8, #8
    b       L_sf_normRoundPackToExtF80

L_sf_mag_prop_nan:
    mov     x8, x1
    mov     w1, w2
    mov     x2, x8
    mov     x8, x3
    mov     w3, w4
    mov     x4, x8
    b       L_sf_propagateNaNExtF80UI
SYM_END cross86_extF80_add

// ============================================================================
// 3. Multiplication
// ============================================================================

SYM_BEGIN cross86_extF80_mul
    and     w5, w2, #0x7fff
    and     w6, w4, #0x7fff
    eor     w7, w2, w4
    and     w7, w7, #0x8000

    add     w8, w5, #1
    add     w16, w6, #1
    and     w8, w8, #0x7ffe
    and     w16, w16, #0x7ffe
    and     x17, x1, x3
    cmp     w8, #0
    ccmp    w16, #0, #4, ne
    ccmp    x17, #0, #0, ne
    b.pl    L_sf_mul_slow

L_sf_mul_norm_ready:
    mul     x8, x1, x3
    umulh   x16, x1, x3
    SF_LOAD_RM_PREC x0, w1, w2

    add     w5, w5, w6
    mov     w2, #0x3fff
    sub     w5, w5, w2

    adds    x2, x8, x8
    adc     x3, x16, x16
    lsr     x4, x16, #63
    add     w5, w5, w4
    cmp     x16, #0
    csel    x3, x16, x3, mi
    csel    x4, x8, x2, mi

    cmp     w1, #0x5000
    b.ne    L_sf_mul_round_pack
    sub     w2, w5, #1
    mov     w6, #0x7ffd
    cmp     w2, w6
    b.hs    L_sf_mul_round_pack

    cbz     x4, L_sf_mul_pack_exact
    SF_SET_INEXACT x0, w2

    and     x6, x3, #1
    orr     x6, x6, x4, lsl #1
    cmp     x4, #0
    ccmp    x6, #0, #4, mi
    add     x0, x3, #1
    csel    x0, x0, x3, ne
    cbz     x0, L_sf_mul_carry_out
    orr     w1, w7, w5
    ret

L_sf_mul_pack_exact:
    mov     x0, x3
    orr     w1, w7, w5
    ret

L_sf_mul_carry_out:
    add     w5, w5, #1
    mov     x0, #0x8000000000000000
    orr     w1, w7, w5
    ret

L_sf_mul_round_pack:
    mov     w2, w5
    lsr     w5, w1, #8
    lsr     w1, w7, #15
    b       L_sf_rp_entry

L_sf_mul_slow:
    mov     w8, #0x7fff
    cmp     w5, w8
    b.ne    1f
    tst     x1, #0x7fffffffffffffff
    b.ne    L_sf_mul_prop_nan
    cmp     w6, w8
    b.ne    2f
    tst     x3, #0x7fffffffffffffff
    b.ne    L_sf_mul_prop_nan
2:
    orr     x16, x3, x6
    b       L_sf_mul_inf_arg
1:
    cmp     w6, w8
    b.ne    3f
    tst     x3, #0x7fffffffffffffff
    b.ne    L_sf_mul_prop_nan
    orr     x16, x1, x5
    b       L_sf_mul_inf_arg
3:
    cmp     w5, #0
    cset    w8, eq
    add     w5, w5, w8
    tbnz    x1, #63, 4f
    cbz     x1, L_sf_mul_zero
    clz     x8, x1
    sub     w5, w5, w8
    lsl     x1, x1, x8
4:
    cmp     w6, #0
    cset    w8, eq
    add     w6, w6, w8
    tbnz    x3, #63, L_sf_mul_norm_ready
    cbz     x3, L_sf_mul_zero
    clz     x8, x3
    sub     w6, w6, w8
    lsl     x3, x3, x8
    b       L_sf_mul_norm_ready

L_sf_mul_prop_nan:
    mov     x8, x1
    mov     w1, w2
    mov     x2, x8
    mov     x8, x3
    mov     w3, w4
    mov     x4, x8
    b       L_sf_propagateNaNExtF80UI

L_sf_mul_inf_arg:
    cbz     x16, L_sf_mul_invalid
    orr     w1, w7, #0x7fff
    mov     x0, #0x8000000000000000
    ret

L_sf_mul_invalid:
    SF_RAISE_FLAGS x0, SF_FLAG_INVALID, w8
    mov     w1, #0xffff
    mov     x0, #0xC000000000000000
    ret

L_sf_mul_zero:
    mov     w1, w7
    mov     x0, #0
    ret
SYM_END cross86_extF80_mul

// ============================================================================
// 4. Division (uses x19, x20 instead of x13, x14 for 100% ARM64EC cleanliness)
// ============================================================================

SYM_BEGIN cross86_extF80_div
    and     w5, w2, #0x7fff
    and     w6, w4, #0x7fff
    eor     w7, w2, w4
    and     w7, w7, #0x8000

    add     w8, w5, #1
    add     w16, w6, #1
    and     w8, w8, #0x7ffe
    and     w16, w16, #0x7ffe
    and     x17, x1, x3
    cmp     w8, #0
    ccmp    w16, #0, #4, ne
    ccmp    x17, #0, #0, ne
    b.pl    L_sf_div_slow

L_sf_div_norm_ready:
    lsl     x8, x3, #1
    cbnz    x8, L_sf_div_general_norm

    SF_LOAD_RM_PREC x0, w8, w16
    sub     w5, w5, w6
    mov     w16, #0x3fff
    add     w5, w5, w16
    cmp     w8, #0x5000
    b.ne    L_sf_div_pow2_rp
    sub     w16, w5, #1
    mov     w17, #0x7ffe
    cmp     w16, w17
    b.hs    L_sf_div_pow2_rp
    mov     x0, x1
    orr     w1, w7, w5
    ret

L_sf_div_pow2_rp:
    mov     x3, x1
    mov     x4, #0
    lsr     w1, w7, #15
    mov     w2, w5
    lsr     w5, w8, #8
    b       L_sf_rp_entry

L_sf_div_general_norm:
    lsr     x2, x3, #32
    mov     x8, #0x7fffffffffffffff
    udiv    x8, x8, x2

    stp     x19, x20, [sp, #-16]!

    SF_LOAD_RM_PREC x0, w12, w19
    sub     w5, w5, w6
    mov     w9, #0x3fff
    add     w5, w5, w9

    cmp     x1, x3
    cset    w10, lo
    sub     w5, w5, w10
    lsr     x10, x1, #32
    lsr     x11, x1, #33
    csel    x10, x10, x11, lo
    lsl     x11, x1, #32
    lsl     x20, x1, #31
    csel    x11, x11, x20, lo

    uxtw    x9, w3
    lsl     x15, x3, #32

    lsr     x20, x10, #2
    umull   x20, w20, w8
    mov     w16, #0x80000000
    add     x20, x20, x16
    lsr     x20, x20, #32

    lsl     x10, x10, #29
    orr     x10, x10, x11, lsr #35
    lsl     x11, x11, #29

    umull   x16, w9, w20
    lsr     x17, x16, #32
    umaddl  x17, w2, w20, x17
    lsl     x16, x16, #32

    subs    x11, x11, x16
    sbc     x10, x10, x17
    tbz     x10, #63, 1f
    sub     w20, w20, #1
    adds    x11, x11, x15
    adc     x10, x10, x2
1:
    uxtw    x6, w20

    lsr     x20, x10, #2
    umull   x20, w20, w8
    mov     w16, #0x80000000
    add     x20, x20, x16
    lsr     x20, x20, #32

    lsl     x10, x10, #29
    orr     x10, x10, x11, lsr #35
    lsl     x11, x11, #29

    umull   x16, w9, w20
    lsr     x17, x16, #32
    umaddl  x17, w2, w20, x17
    lsl     x16, x16, #32

    subs    x11, x11, x16
    sbc     x10, x10, x17
    tbz     x10, #63, 2f
    sub     w20, w20, #1
    adds    x11, x11, x15
    adc     x10, x10, x2
2:
    uxtw    x20, w20
    add     x6, x20, x6, lsl #29

    lsr     x20, x10, #2
    umull   x20, w20, w8
    mov     w16, #0x80000000
    add     x20, x20, x16
    lsr     x20, x20, #32

    add     w16, w20, #1
    and     w16, w16, #0x3fffff
    cmp     w16, #2
    b.lo    L_sf_div_exact_tie_check

L_sf_div_pack_from_q2:
    lsr     x16, x20, #23
    add     x3, x16, x6, lsl #6
    lsl     x4, x20, #41
    mov     w8, w12

    ldp     x19, x20, [sp], #16

    cmp     w8, #0x5000
    b.ne    L_sf_div_round_pack
    sub     w16, w5, #1
    mov     w17, #0x7ffd
    cmp     w16, w17
    b.hs    L_sf_div_round_pack

    cbz     x4, L_sf_div_pack_exact
    SF_SET_INEXACT x0, w16
    and     x16, x3, #1
    orr     x16, x16, x4, lsl #1
    cmp     x4, #0
    ccmp    x16, #0, #4, mi
    add     x0, x3, #1
    csel    x0, x0, x3, ne
    cbz     x0, L_sf_div_carry_out
    orr     w1, w7, w5
    ret

L_sf_div_pack_exact:
    mov     x0, x3
    orr     w1, w7, w5
    ret

L_sf_div_carry_out:
    add     w5, w5, #1
    mov     x0, #0x8000000000000000
    orr     w1, w7, w5
    ret

L_sf_div_round_pack:
    lsr     w1, w7, #15
    mov     w2, w5
    lsr     w5, w8, #8
    b       L_sf_rp_entry

L_sf_div_exact_tie_check:
    lsl     x10, x10, #29
    orr     x10, x10, x11, lsr #35
    lsl     x11, x11, #29

    umull   x16, w9, w20
    lsr     x17, x16, #32
    umaddl  x17, w2, w20, x17
    lsl     x16, x16, #32

    subs    x11, x11, x16
    sbc     x10, x10, x17
    tbnz    x10, #63, L_sf_div_tie_neg

    subs    x16, x11, x15
    sbcs    x17, x10, x2
    b.lo    3f
    add     x20, x20, #1
    mov     x10, x17
    mov     x11, x16
    b       3f

L_sf_div_tie_neg:
    sub     x20, x20, #1
    adds    x11, x11, x15
    adc     x10, x10, x2
3:
    orr     x16, x10, x11
    cmp     x16, #0
    cset    x16, ne
    orr     x20, x20, x16
    b       L_sf_div_pack_from_q2

L_sf_div_slow:
    mov     w8, #0x7fff
    cmp     w5, w8
    b.ne    4f
    tst     x1, #0x7fffffffffffffff
    b.ne    L_sf_div_prop_nan
    cmp     w6, w8
    b.ne    L_sf_div_infinity
    tst     x3, #0x7fffffffffffffff
    b.ne    L_sf_div_prop_nan
    b       L_sf_div_invalid
4:
    cmp     w6, w8
    b.ne    5f
    tst     x3, #0x7fffffffffffffff
    b.ne    L_sf_div_prop_nan
    b       L_sf_div_zero
5:
    cmp     w6, #0
    cset    w8, eq
    add     w6, w6, w8
    tbnz    x3, #63, 6f
    cbnz    x3, 7f
    cbz     x1, L_sf_div_invalid
    SF_RAISE_FLAGS x0, SF_FLAG_INFINITE, w8
    b       L_sf_div_infinity
7:
    clz     x8, x3
    sub     w6, w6, w8
    lsl     x3, x3, x8
6:
    cmp     w5, #0
    cset    w8, eq
    add     w5, w5, w8
    tbnz    x1, #63, L_sf_div_norm_ready
    cbz     x1, L_sf_div_zero
    clz     x8, x1
    sub     w5, w5, w8
    lsl     x1, x1, x8
    b       L_sf_div_norm_ready

L_sf_div_prop_nan:
    mov     x8, x1
    mov     w1, w2
    mov     x2, x8
    mov     x8, x3
    mov     w3, w4
    mov     x4, x8
    b       L_sf_propagateNaNExtF80UI

L_sf_div_invalid:
    SF_RAISE_FLAGS x0, SF_FLAG_INVALID, w8
    mov     w1, #0xffff
    mov     x0, #0xC000000000000000
    ret

L_sf_div_infinity:
    orr     w1, w7, #0x7fff
    mov     x0, #0x8000000000000000
    ret

L_sf_div_zero:
    mov     w1, w7
    mov     x0, #0
    ret
SYM_END cross86_extF80_div

// ============================================================================
// 5. Square Root, Remainder, and RoundToInt
// ============================================================================

    .p2align 4
L_sf_rsqrt_tab:
    .long 0xA5A5B4C9, 0xEA42FFAB, 0x8C21AA7D, 0xC62DF11C
    .long 0x788FA1C5, 0xAA7FE4C7, 0x69289A43, 0x94B6DA29
    .long 0x5CC793B5, 0x8335D0E5, 0x52A68DED, 0x74E2C8B7
    .long 0x4A3E88C6, 0x68FEC16D, 0x432B8424, 0x5EFDBAE1

SYM_BEGIN cross86_extF80_sqrt
    uxth    w3, w2
    sub     w4, w3, #1
    mov     w5, #0x7ffe
    cmp     w4, w5
    ccmp    x1, #0, #0, lo
    b.pl    L_sf_sqrt_slow

L_sf_sqrt_norm_ready:
    mov     w5, #0x3fff
    sub     w4, w3, w5
    asr     w4, w4, #1
    add     w4, w4, w5
    and     w6, w3, #1

    cbz     w6, 1f
    lsl     x7, x1, #1
    cbnz    x7, 1f
    SF_LOAD_RM_PREC x0, w8, w16
    cmp     w8, #0x5000
    b.ne    L_sf_sqrt_pow4_rp
    mov     x0, x1
    mov     w1, w4
    ret

L_sf_sqrt_pow4_rp:
    mov     x3, x1
    mov     w2, w4
    mov     w1, #0
    mov     x4, #0
    lsr     w5, w8, #8
    b       L_sf_rp_entry

1:
    stp     x19, x20, [sp, #-16]!

    lsr     x7, x1, #32
    ubfx    w9, w7, #27, #4
    bic     w9, w9, #1
    add     w9, w9, w6
    adr     x8, L_sf_rsqrt_tab
    ldr     w9, [x8, w9, uxtw #2]
    uxth    w10, w9
    lsr     w11, w9, #16

    ubfx    w19, w7, #12, #16
    mul     w11, w11, w19
    sub     w10, w10, w11, lsr #20

    mul     w11, w10, w10
    eor     w19, w6, #1
    lsl     w11, w11, w19
    umull   x11, w11, w7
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
    csel    w8, w19, w20, ne

    umull   x9, w7, w8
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
    add     x3, x9, x5, lsl #1
    lsl     x6, x20, #39

    and     x9, x20, #0xffffff
    cmp     x9, #2
    b.ls    L_sf_sqrt_tie_check

L_sf_sqrt_done_calc:
    ldp     x19, x20, [sp], #16

    SF_LOAD_RM_PREC x0, w8, w16
    cmp     w8, #0x5000
    b.ne    L_sf_sqrt_round_pack

    cbz     x6, L_sf_sqrt_pack_exact
    SF_SET_INEXACT x0, w16
    and     x7, x3, #1
    orr     x7, x7, x6, lsl #1
    cmp     x6, #0
    ccmp    x7, #0, #4, mi
    add     x0, x3, #1
    csel    x0, x0, x3, ne
    cbz     x0, L_sf_sqrt_carry
    mov     w1, w4
    ret

L_sf_sqrt_pack_exact:
    mov     x0, x3
    mov     w1, w4
    ret

L_sf_sqrt_carry:
    add     w1, w4, #1
    mov     x0, #0x8000000000000000
    ret

L_sf_sqrt_round_pack:
    mov     w1, #0
    mov     w2, w4
    mov     x4, x6
    lsr     w5, w8, #8
    b       L_sf_rp_entry

L_sf_sqrt_tie_check:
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

    tbz     x10, #63, 4f
    cmp     x6, #0
    cset    x9, eq
    sub     x3, x3, x9
    sub     x6, x6, #1
    b       L_sf_sqrt_done_calc
4:
    orr     x9, x10, x11
    cmp     x9, #0
    cset    x9, ne
    orr     x6, x6, x9
    b       L_sf_sqrt_done_calc

L_sf_sqrt_slow:
    and     w3, w2, #0x7fff
    ubfx    w6, w2, #15, #1
    mov     w7, #0x7fff
    cmp     w3, w7
    b.ne    5f
    tst     x1, #0x7fffffffffffffff
    b.ne    L_sf_sqrt_nan
    cbnz    w6, L_sf_sqrt_invalid
    mov     x0, x1
    uxth    w1, w2
    ret
5:
    cbz     w6, 6f
    cbz     x1, L_sf_sqrt_neg_zero
    b       L_sf_sqrt_invalid
6:
    cmp     w3, #0
    cset    w7, eq
    add     w3, w3, w7
    tbnz    x1, #63, L_sf_sqrt_norm_ready
    cbz     x1, L_sf_sqrt_pos_zero
    clz     x7, x1
    sub     w3, w3, w7
    lsl     x1, x1, x7
    b       L_sf_sqrt_norm_ready

L_sf_sqrt_nan:
    mov     x8, x1
    mov     w1, w2
    mov     x2, x8
    mov     w3, #0
    mov     x4, #0
    b       L_sf_propagateNaNExtF80UI

L_sf_sqrt_invalid:
    SF_RAISE_FLAGS x0, SF_FLAG_INVALID, w8
    mov     w1, #0xffff
    mov     x0, #0xC000000000000000
    ret

L_sf_sqrt_neg_zero:
    mov     w1, #0x8000
    mov     x0, #0
    ret

L_sf_sqrt_pos_zero:
    mov     w1, #0
    mov     x0, #0
    ret
SYM_END cross86_extF80_sqrt

SYM_BEGIN cross86_extF80_rem
    uxth    w2, w2
    uxth    w4, w4
    and     w5, w2, #0x7fff
    and     w6, w4, #0x7fff

    add     w7, w5, #1
    add     w8, w6, #1
    and     w7, w7, #0x7ffe
    and     w8, w8, #0x7ffe
    and     x16, x1, x3
    cmp     w7, #0
    ccmp    w8, #0, #4, ne
    ccmp    x16, #0, #0, ne
    b.mi    4f

    mov     w7, #0x7fff
    cmp     w5, w7
    b.ne    1f
    tst     x1, #0x7fffffffffffffff
    b.ne    L_sf_rem_prop_nan
    cmp     w6, w7
    b.ne    L_sf_rem_invalid
    tst     x3, #0x7fffffffffffffff
    b.ne    L_sf_rem_prop_nan
    b       L_sf_rem_invalid
1:
    cmp     w6, w7
    b.ne    2f
    tst     x3, #0x7fffffffffffffff
    b.ne    L_sf_rem_prop_nan
    add     w6, w6, w6
2:
    cmp     w6, #0
    cset    w7, eq
    add     w6, w6, w7
    tbnz    x3, #63, 3f
    cbz     x3, L_sf_rem_invalid
    clz     x7, x3
    sub     w6, w6, w7
    lsl     x3, x3, x7
3:
    cmp     w5, #0
    cset    w7, eq
    add     w5, w5, w7
    tbnz    x1, #63, 4f
    cbnz    x1, 5f
    mov     w5, #0
    b       L_sf_rem_copyA
5:
    clz     x7, x1
    sub     w5, w5, w7
    lsl     x1, x1, x7
4:
    subs    w7, w5, w6
    cmn     w7, #1
    b.lt    L_sf_rem_copyA

    stp     x19, x20, [sp, #-16]!

    lsr     x10, x1, #32
    lsl     x11, x1, #32
    lsr     x12, x3, #32
    lsl     x19, x3, #32

    cmp     w7, #1
    b.ge    L_sf_rem_large_diff

    cbz     w7, 6f
    sub     w6, w6, #1
    lsr     x12, x3, #31
    lsl     x19, x3, #33
    mov     w20, #0
    b       L_sf_rem_finish_loop
6:
    cmp     x1, x3
    cset    w20, hs
    b.lo    L_sf_rem_finish_loop
    subs    x11, x11, x19
    sbc     x10, x10, x12
    b       L_sf_rem_finish_loop

L_sf_rem_large_diff:
    mov     x9, #0x7fffffffffffffff
    udiv    x8, x9, x12
    uxtw    x9, w3
    sub     w7, w7, #30

7:
    lsr     x15, x10, #2
    umull   x15, w15, w8
    cmp     w7, #0
    b.lt    8f
    mov     w16, #0x80000000
    add     x20, x15, x16
    lsr     x20, x20, #32
    lsl     x10, x10, #29
    orr     x10, x10, x11, lsr #35
    lsl     x11, x11, #29

    umull   x16, w9, w20
    lsr     x17, x16, #32
    umaddl  x17, w12, w20, x17
    lsl     x16, x16, #32
    subs    x11, x11, x16
    sbc     x10, x10, x17
    tbz     x10, #63, 9f
    adds    x11, x11, x19
    adc     x10, x10, x12
9:
    sub     w7, w7, #29
    b       7b

8:
    lsr     x20, x15, #32
    mvn     w16, w7
    lsr     w20, w20, w16

    add     w16, w7, #30
    lsl     x10, x10, x16
    neg     x17, x16
    lsr     x17, x11, x17
    orr     x10, x10, x17
    lsl     x11, x11, x16

    umull   x16, w9, w20
    lsr     x17, x16, #32
    umaddl  x17, w12, w20, x17
    lsl     x16, x16, #32
    subs    x11, x11, x16
    sbc     x10, x10, x17
    tbz     x10, #63, L_sf_rem_finish_loop
    adds    x17, x11, x19
    adc     x16, x10, x12
    b       L_sf_rem_select

L_sf_rem_finish_loop:
    mov     x16, x10
    mov     x17, x11
    add     w20, w20, #1
    subs    x11, x11, x19
    sbc     x10, x10, x12

    subs    x9, x11, x19
    sbc     x8, x10, x12
    cmp     x10, #0
    csel    x16, x10, x16, pl
    csel    x17, x11, x17, pl
    csel    x10, x8, x10, pl
    csel    x11, x9, x11, pl
    cinc    w20, w20, pl
    tbz     x10, #63, L_sf_rem_finish_loop

L_sf_rem_select:
    adds    x9, x11, x17
    adc     x8, x10, x16
    tbnz    x8, #63, 10f
    orr     x9, x8, x9
    cbnz    x9, 11f
    tbz     w20, #0, 11f
10:
    mov     x10, x16
    mov     x11, x17
11:
    ubfx    w1, w2, #15, #1
    tbz     x10, #63, 12f
    eor     w1, w1, #1
    negs    x11, x11
    ngc     x10, x10
12:
    orr     x8, x10, x11
    add     w2, w6, #32
    cmp     x8, #0
    csel    w2, w2, wzr, ne
    mov     x3, x10
    mov     x4, x11
    mov     w5, #80

    ldp     x19, x20, [sp], #16
    b       L_sf_normRoundPackToExtF80

L_sf_rem_copyA:
    cmp     w5, #1
    b.ge    13f
    mov     w8, #1
    sub     w8, w8, w5
    lsr     x1, x1, x8
    mov     w5, #0
13:
    mov     x0, x1
    and     w1, w2, #0x8000
    orr     w1, w1, w5
    ret

L_sf_rem_prop_nan:
    mov     x8, x1
    mov     w1, w2
    mov     x2, x8
    mov     x8, x3
    mov     w3, w4
    mov     x4, x8
    b       L_sf_propagateNaNExtF80UI

L_sf_rem_invalid:
    SF_RAISE_FLAGS x0, SF_FLAG_INVALID, w8
    mov     w1, #0xffff
    mov     x0, #0xC000000000000000
    ret
SYM_END cross86_extF80_rem

SYM_BEGIN cross86_extF80_roundToInt
    and     w3, w3, #0xff
    and     w4, w4, #0xff
    and     w5, w2, #0x8000
    and     w6, w2, #0x7fff

    mov     w7, #0x403e
    subs    w7, w7, w6
    ccmp    w3, #0, #0, gt
    ccmp    x1, #0, #0, eq
    b.pl    L_sf_rint_slow

    cmp     w7, #64
    b.hs    L_sf_rint_fast_lt1

    orr     w2, w5, w6
    mov     x8, #1
    lsl     x8, x8, x7
    sub     x16, x8, #1
    add     x17, x1, x8, lsr #1
    tst     x17, x16
    bic     x7, x17, x8
    csel    x17, x7, x17, eq
    bic     x17, x17, x16
    cbz     x17, L_sf_rint_fast_carry
    cmp     x17, x1
    ccmp    w4, #0, #4, ne
    b.ne    L_sf_rint_fast_inexact
    mov     x0, x17
    mov     w1, w2
    ret

L_sf_rint_fast_lt1:
    lsl     x8, x1, #1
    ccmp    x8, #0, #4, eq
    mov     w16, #0x3fff
    orr     w16, w5, w16
    mov     x17, #0x8000000000000000
    csel    w2, w16, w5, ne
    csel    x17, x17, xzr, ne
    cbnz    w4, L_sf_rint_fast_inexact
    mov     x0, x17
    mov     w1, w2
    ret

L_sf_rint_fast_carry:
    add     w2, w2, #1
    mov     x17, #0x8000000000000000
    cbz     w4, 15f
L_sf_rint_fast_inexact:
    SF_SET_INEXACT x0, w8
15:
    mov     x0, x17
    mov     w1, w2
    ret

L_sf_rint_slow:
    tbnz    x1, #63, 1f
    mov     w7, #0x7fff
    cmp     w6, w7
    b.eq    1f
    cbnz    x1, 2f
    mov     x0, #0
    mov     w1, w5
    ret
2:
    clz     x7, x1
    sub     w6, w6, w7
    lsl     x1, x1, x7
1:
    mov     w7, #0x403e
    cmp     w6, w7
    b.lt    3f
    mov     w7, #0x7fff
    cmp     w6, w7
    b.ne    4f
    tst     x1, #0x7fffffffffffffff
    b.ne    L_sf_rint_nan
    mov     x1, #0x8000000000000000
4:
    mov     x0, x1
    orr     w1, w5, w6
    ret
3:
    mov     w7, #0x3ffe
    cmp     w6, w7
    b.gt    L_sf_rint_mid

    cbz     w4, 5f
    SF_SET_INEXACT x0, w8
5:
    cbnz    w3, 6f
    tst     x1, #0x7fffffffffffffff
    b.eq    L_sf_rint_zero
    cmp     w6, w7
    b.eq    L_sf_rint_mag1
    b       L_sf_rint_zero
6:
    cmp     w3, #SF_ROUND_NEAR_MAXMAG
    b.ne    7f
    cmp     w6, w7
    b.eq    L_sf_rint_mag1
    b       L_sf_rint_zero
7:
    cmp     w3, #SF_ROUND_MIN
    b.ne    8f
    cbnz    w5, L_sf_rint_mag1
    b       L_sf_rint_zero
8:
    cmp     w3, #SF_ROUND_MAX
    b.ne    9f
    cbz     w5, L_sf_rint_mag1
    b       L_sf_rint_zero
9:
    cmp     w3, #SF_ROUND_ODD
    b.eq    L_sf_rint_mag1

L_sf_rint_zero:
    mov     w1, w5
    mov     x0, #0
    ret

L_sf_rint_mag1:
    mov     w7, #0x3fff
    orr     w1, w5, w7
    mov     x0, #0x8000000000000000
    ret

L_sf_rint_mid:
    orr     w2, w5, w6
    mov     w7, #0x403e
    sub     w7, w7, w6
    mov     x8, #1
    lsl     x8, x8, x7
    sub     x16, x8, #1
    mov     x17, x1

    cbnz    w3, 10f
    add     x17, x17, x8, lsr #1
    tst     x17, x16
    bic     x7, x17, x8
    csel    x17, x7, x17, eq
    b       12f
10:
    cmp     w3, #SF_ROUND_NEAR_MAXMAG
    b.ne    11f
    add     x17, x17, x8, lsr #1
    b       12f
11:
    lsr     w7, w5, #15
    mov     w6, #3
    sub     w6, w6, w7
    cmp     w3, w6
    b.ne    12f
    add     x17, x17, x16
12:
    bic     x17, x17, x16
    cbnz    x17, 13f
    add     w2, w2, #1
    mov     x17, #0x8000000000000000
13:
    cmp     x17, x1
    b.eq    14f
    cmp     w3, #SF_ROUND_ODD
    orr     x7, x17, x8
    csel    x17, x7, x17, eq
    cbz     w4, 14f
    SF_SET_INEXACT x0, w7
14:
    mov     x0, x17
    mov     w1, w2
    ret

L_sf_rint_nan:
    mov     x8, x1
    mov     w1, w2
    mov     x2, x8
    mov     w3, #0
    mov     x4, #0
    b       L_sf_propagateNaNExtF80UI
SYM_END cross86_extF80_roundToInt

// ============================================================================
// 6. Comparisons (eq, le, lt)
// ============================================================================

SYM_BEGIN cross86_extF80_eq
    uxth    w2, w2
    uxth    w4, w4

    mvn     w5, w2
    lsl     x6, x1, #1
    tst     w5, #0x7fff
    ccmp    x6, #0, #4, eq
    b.ne    L_sf_quiet_a_nan

    mvn     w7, w4
    lsl     x8, x3, #1
    tst     w7, #0x7fff
    ccmp    x8, #0, #4, eq
    b.ne    L_sf_quiet_b_nan

    cmp     x1, x3
    b.ne    L_sf_cmp_false
    eor     w5, w2, w4
    orr     w6, w2, w4
    and     w6, w6, #0x7fff
    orr     x6, x1, x6
    cmp     w5, #0
    ccmp    x6, #0, #4, ne
    cset    w0, eq
    ret
SYM_END cross86_extF80_eq

SYM_BEGIN cross86_extF80_le
    uxth    w2, w2
    uxth    w4, w4

    mvn     w5, w2
    lsl     x6, x1, #1
    tst     w5, #0x7fff
    ccmp    x6, #0, #4, eq
    b.ne    L_sf_sig_nan_invalid

    mvn     w7, w4
    lsl     x8, x3, #1
    tst     w7, #0x7fff
    ccmp    x8, #0, #4, eq
    b.ne    L_sf_sig_nan_invalid

    ubfx    w16, w2, #15, #1
    eor     w17, w2, w4
    tbnz    w17, #15, L_sf_le_diff_sign

    cbnz    w16, 1f
    subs    xzr, x3, x1
    sbcs    xzr, x4, x2
    cset    w0, hs
    ret
1:
    subs    xzr, x1, x3
    sbcs    xzr, x2, x4
    cset    w0, hs
    ret

L_sf_le_diff_sign:
    cbnz    w16, L_sf_cmp_true
    orr     w5, w2, w4
    and     w5, w5, #0x7fff
    orr     x6, x1, x3
    orr     x6, x6, x5
    cmp     x6, #0
    cset    w0, eq
    ret
SYM_END cross86_extF80_le

SYM_BEGIN cross86_extF80_lt
    uxth    w2, w2
    uxth    w4, w4

    mvn     w5, w2
    lsl     x6, x1, #1
    tst     w5, #0x7fff
    ccmp    x6, #0, #4, eq
    b.ne    L_sf_sig_nan_invalid

    mvn     w7, w4
    lsl     x8, x3, #1
    tst     w7, #0x7fff
    ccmp    x8, #0, #4, eq
    b.ne    L_sf_sig_nan_invalid

    ubfx    w16, w2, #15, #1
    eor     w17, w2, w4
    tbnz    w17, #15, L_sf_lt_diff_sign

    cbnz    w16, 2f
    subs    xzr, x1, x3
    sbcs    xzr, x2, x4
    cset    w0, lo
    ret
2:
    subs    xzr, x3, x1
    sbcs    xzr, x4, x2
    cset    w0, lo
    ret

L_sf_lt_diff_sign:
    cbz     w16, L_sf_cmp_false
    orr     w5, w2, w4
    and     w5, w5, #0x7fff
    orr     x6, x1, x3
    orr     x6, x6, x5
    cmp     x6, #0
    cset    w0, ne
    ret

L_sf_quiet_a_nan:
    b.gt    L_sf_sig_nan_invalid
    mvn     w7, w4
    lsl     x8, x3, #1
    tst     w7, #0x7fff
    ccmp    x8, #0, #4, eq
L_sf_quiet_b_nan:
    b.gt    L_sf_sig_nan_invalid
L_sf_cmp_false:
    mov     w0, #0
    ret

L_sf_sig_nan_invalid:
    SF_RAISE_FLAGS x0, SF_FLAG_INVALID, w16
    mov     w0, #0
    ret

L_sf_cmp_true:
    mov     w0, #1
    ret
SYM_END cross86_extF80_lt

// ============================================================================
// 7. Integer & FP Conversions
// ============================================================================

SYM_BEGIN cross86_ui32_to_extF80
    uxtw    x0, w0
    clz     w2, w0
    mov     w3, #0x401e
    sub     w3, w3, w2
    add     w2, w2, #32
    lsl     x2, x0, x2
    cmp     w0, #0
    csel    w1, w3, wzr, ne
    mov     x0, x2
    ret
SYM_END cross86_ui32_to_extF80

SYM_BEGIN cross86_ui64_to_extF80
    clz     x2, x0
    mov     w3, #0x403e
    sub     w3, w3, w2
    lsl     x2, x0, x2
    cmp     x0, #0
    csel    w1, w3, wzr, ne
    mov     x0, x2
    ret
SYM_END cross86_ui64_to_extF80

SYM_BEGIN cross86_i32_to_extF80
    cmp     w0, #0
    cneg    w2, w0, lt
    cset    w4, lt
    uxtw    x2, w2
    clz     w3, w2
    mov     w5, #0x401e
    sub     w5, w5, w3
    orr     w5, w5, w4, lsl #15
    add     w3, w3, #32
    lsl     x0, x2, x3
    csel    w1, w5, wzr, ne
    ret
SYM_END cross86_i32_to_extF80

SYM_BEGIN cross86_i64_to_extF80
    cmp     x0, #0
    cneg    x2, x0, lt
    cset    w4, lt
    clz     x3, x2
    mov     w5, #0x403e
    sub     w5, w5, w3
    orr     w5, w5, w4, lsl #15
    lsl     x0, x2, x3
    csel    w1, w5, wzr, ne
    ret
SYM_END cross86_i64_to_extF80

SYM_BEGIN cross86_extF80_to_i32
    ubfx    w5, w2, #15, #1
    and     w6, w2, #0x7fff
    and     w3, w3, #0xff
    and     w4, w4, #0xff

    mov     w2, #0x4032
    subs    w2, w2, w6
    mov     w7, #1
    csel    w2, w2, w7, gt

    cmp     w2, #63
    b.hs    1f
    lsr     x7, x1, x2
    neg     w8, w2
    lsl     x8, x1, x8
    cmp     x8, #0
    cset    x8, ne
    orr     x1, x7, x8
    b       2f
1:
    cmp     x1, #0
    cset    x1, ne
2:
    mov     x7, #0x800
    cbz     w3, 5f
    cmp     w3, #SF_ROUND_NEAR_MAXMAG
    b.eq    5f
    mov     x7, #0
    cbz     w5, 3f
    cmp     w3, #SF_ROUND_MIN
    b.eq    4f
    cmp     w3, #SF_ROUND_ODD
    b.ne    5f
4:
    mov     x7, #0xfff
    b       5f
3:
    cmp     w3, #SF_ROUND_MAX
    mov     x8, #0xfff
    csel    x7, x8, xzr, eq
5:
    and     x8, x1, #0xfff
    add     x1, x1, x7
    lsr     x16, x1, #44
    cbnz    x16, L_sf_i32_invalid
    lsr     x6, x1, #12
    cmp     x8, #0x800
    ccmp    w3, #SF_ROUND_NEAR_EVEN, #0, eq
    bic     x16, x6, #1
    csel    x6, x16, x6, eq

    cmp     w5, #0
    cneg    w6, w6, ne
    cbz     w6, 6f
    lsr     w16, w6, #31
    cmp     w16, w5
    b.ne    L_sf_i32_invalid
6:
    cbz     x8, 7f
    cmp     w3, #SF_ROUND_ODD
    orr     w16, w6, #1
    csel    w6, w16, w6, eq
    cbz     w4, 7f
    SF_SET_INEXACT x0, w16
7:
    sxtw    x0, w6
    ret
SYM_END cross86_extF80_to_i32

SYM_BEGIN cross86_extF80_to_ui64
    ubfx    w5, w2, #15, #1
    and     w6, w2, #0x7fff
    and     w3, w3, #0xff
    and     w4, w4, #0xff

    mov     w2, #0x403e
    subs    w2, w2, w6
    b.lt    L_sf_ui64_invalid

    orr     w16, w3, w5
    cmp     w2, #1
    ccmp    w16, #0, #0, ge
    b.ne    L_sf_to_ui64_general

    lsr     x16, x1, x2
    neg     w8, w2
    lsl     x7, x1, x8
    cmp     x1, #0
    cset    x17, ne
    cmp     w2, #64
    csel    x17, x1, x17, eq
    csel    x7, x7, x17, lo
    csel    x1, x16, xzr, lo

    and     x8, x1, #1
    orr     x8, x8, x7, lsl #1
    cmp     x7, #0
    ccmp    x8, #0, #4, mi
    cinc    x1, x1, ne
    cmp     x7, #0
    ccmp    w4, #0, #4, ne
    b.eq    9f
    SF_SET_INEXACT x0, w16
9:
    mov     x0, x1
    ret

L_sf_to_ui64_general:
    cmp     w2, #0
    mov     x7, #0
    b.eq    3f

    cmp     w2, #64
    b.hs    1f
    neg     w8, w2
    lsl     x7, x1, x8
    lsr     x1, x1, x2
    b       3f
1:
    b.hi    2f
    mov     x7, x1
    mov     x1, #0
    b       3f
2:
    cmp     x1, #0
    cset    x7, ne
    mov     x1, #0
3:
    cbz     w3, 4f
    cmp     w3, #SF_ROUND_NEAR_MAXMAG
    b.ne    5f
4:
    tbnz    x7, #63, L_sf_ui64_inc
    b       L_sf_ui64_after_inc
5:
    cbz     w5, 6f
    orr     x8, x1, x7
    cbz     x8, L_sf_ret_zero
    cmp     w3, #SF_ROUND_MIN
    b.eq    L_sf_ui64_invalid
    cmp     w3, #SF_ROUND_ODD
    b.eq    L_sf_ui64_invalid
    b       L_sf_ui64_after_inc
6:
    cmp     w3, #SF_ROUND_MAX
    b.ne    L_sf_ui64_after_inc
    cbz     x7, L_sf_ui64_after_inc

L_sf_ui64_inc:
    adds    x1, x1, #1
    b.eq    L_sf_ui64_invalid
    lsl     x8, x7, #1
    cmp     x8, #0
    ccmp    w3, #SF_ROUND_NEAR_EVEN, #0, eq
    bic     x16, x1, #1
    csel    x1, x16, x1, eq

L_sf_ui64_after_inc:
    cbz     w5, 7f
    cbnz    x1, L_sf_ui64_invalid
7:
    cbz     x7, 8f
    cmp     w3, #SF_ROUND_ODD
    orr     x16, x1, #1
    csel    x1, x16, x1, eq
    cbz     w4, 8f
    SF_SET_INEXACT x0, w16
8:
    mov     x0, x1
    ret
SYM_END cross86_extF80_to_ui64

SYM_BEGIN cross86_extF80_to_i64
    ubfx    w5, w2, #15, #1
    and     w6, w2, #0x7fff
    and     w3, w3, #0xff
    and     w4, w4, #0xff

    mov     w2, #0x403e
    subs    w2, w2, w6
    b.lt    L_sf_i64_invalid

    cmp     w2, #1
    ccmp    w3, #0, #0, ge
    b.ne    L_sf_to_i64_general

    lsr     x16, x1, x2
    neg     w8, w2
    lsl     x7, x1, x8
    cmp     x1, #0
    cset    x17, ne
    cmp     w2, #64
    csel    x17, x1, x17, eq
    csel    x7, x7, x17, lo
    csel    x1, x16, xzr, lo

    and     x8, x1, #1
    orr     x8, x8, x7, lsl #1
    cmp     x7, #0
    ccmp    x8, #0, #4, mi
    cinc    x1, x1, ne
    tbnz    x1, #63, L_sf_i64_fast_2p63
    cmp     w5, #0
    cneg    x1, x1, ne
    cmp     x7, #0
    ccmp    w4, #0, #4, ne
    b.eq    9f
    SF_SET_INEXACT x0, w16
9:
    mov     x0, x1
    ret

L_sf_i64_fast_2p63:
    cbz     w5, L_sf_i64_invalid
    cmp     x7, #0
    ccmp    w4, #0, #4, ne
    b.eq    10f
    SF_SET_INEXACT x0, w16
10:
    mov     x0, x1
    ret

L_sf_to_i64_general:
    cmp     w2, #0
    mov     x7, #0
    b.eq    3f

    cmp     w2, #64
    b.hs    1f
    neg     w8, w2
    lsl     x7, x1, x8
    lsr     x1, x1, x2
    b       3f
1:
    b.hi    2f
    mov     x7, x1
    mov     x1, #0
    b       3f
2:
    cmp     x1, #0
    cset    x7, ne
    mov     x1, #0
3:
    cbz     w3, 4f
    cmp     w3, #SF_ROUND_NEAR_MAXMAG
    b.ne    5f
4:
    tbnz    x7, #63, L_sf_i64_inc
    b       L_sf_i64_after_inc
5:
    cbz     x7, L_sf_i64_after_inc
    cbz     w5, 6f
    cmp     w3, #SF_ROUND_MIN
    b.eq    L_sf_i64_inc
    cmp     w3, #SF_ROUND_ODD
    b.eq    L_sf_i64_inc
    b       L_sf_i64_after_inc
6:
    cmp     w3, #SF_ROUND_MAX
    b.ne    L_sf_i64_after_inc

L_sf_i64_inc:
    adds    x1, x1, #1
    b.eq    L_sf_i64_invalid
    lsl     x8, x7, #1
    cmp     x8, #0
    ccmp    w3, #SF_ROUND_NEAR_EVEN, #0, eq
    bic     x16, x1, #1
    csel    x1, x16, x1, eq

L_sf_i64_after_inc:
    cmp     w5, #0
    cneg    x1, x1, ne
    cbz     x1, 7f
    lsr     x8, x1, #63
    cmp     w8, w5
    b.ne    L_sf_i64_invalid
7:
    cbz     x7, 8f
    cmp     w3, #SF_ROUND_ODD
    orr     x16, x1, #1
    csel    x1, x16, x1, eq
    cbz     w4, 8f
    SF_SET_INEXACT x0, w16
8:
    mov     x0, x1
    ret

L_sf_ret_zero:
    mov     x0, #0
    ret

L_sf_ui64_invalid:
    SF_RAISE_FLAGS x0, SF_FLAG_INVALID, w16
    mov     x0, #-1
    ret

L_sf_i32_invalid:
    SF_RAISE_FLAGS x0, SF_FLAG_INVALID, w16
    mov     w0, #0x80000000
    sxtw    x0, w0
    ret

L_sf_i64_invalid:
    SF_RAISE_FLAGS x0, SF_FLAG_INVALID, w16
    mov     x0, #0x8000000000000000
    ret
SYM_END cross86_extF80_to_i64

SYM_BEGIN cross86_f32_to_extF80
    uxtw    x1, w1
    lsr     w2, w1, #16
    and     w2, w2, #0x8000
    ubfx    w3, w1, #23, #8
    and     w4, w1, #0x007fffff
    sub     w5, w3, #1
    cmp     w5, #0xfe
    b.hs    L_sf_f32_special
    mov     w5, #0x3f80
    add     w3, w3, w5
    orr     w1, w2, w3
    orr     x0, x4, #0x00800000
    lsl     x0, x0, #40
    ret

L_sf_f32_special:
    cmp     w3, #0xff
    b.ne    L_sf_f32_zero_or_sub
    cbz     w4, L_sf_f32_inf
    tbnz    w1, #22, 1f
    SF_RAISE_FLAGS x0, SF_FLAG_INVALID, w5
1:
    lsl     x0, x4, #40
    orr     x0, x0, #0xC000000000000000
    orr     w1, w2, #0x7fff
    ret

L_sf_f32_inf:
    orr     w1, w2, #0x7fff
    mov     x0, #0x8000000000000000
    ret

L_sf_f32_zero_or_sub:
    cbz     w4, L_sf_f32_zero
    clz     w5, w4
    sub     w5, w5, #8
    mov     w3, #1
    sub     w3, w3, w5
    lsl     w4, w4, w5
    mov     w5, #0x3f80
    add     w3, w3, w5
    orr     w1, w2, w3
    lsl     x0, x4, #40
    ret

L_sf_f32_zero:
    mov     w1, w2
    mov     x0, #0
    ret
SYM_END cross86_f32_to_extF80

SYM_BEGIN cross86_f64_to_extF80
    lsr     x2, x1, #48
    and     w2, w2, #0x8000
    ubfx    x3, x1, #52, #11
    and     x4, x1, #0x000fffffffffffff
    sub     w5, w3, #1
    mov     w6, #0x7fe
    cmp     w5, w6
    b.hs    L_sf_f64_special
    mov     w6, #0x3c00
    add     w3, w3, w6
    orr     w1, w2, w3
    orr     x0, x4, #0x0010000000000000
    lsl     x0, x0, #11
    ret

L_sf_f64_special:
    mov     w6, #0x7ff
    cmp     w3, w6
    b.ne    L_sf_f64_zero_or_sub
    cbz     x4, L_sf_f64_inf
    tbnz    x1, #51, 1f
    SF_RAISE_FLAGS x0, SF_FLAG_INVALID, w5
1:
    lsl     x0, x4, #11
    orr     x0, x0, #0xC000000000000000
    orr     w1, w2, #0x7fff
    ret

L_sf_f64_inf:
    orr     w1, w2, #0x7fff
    mov     x0, #0x8000000000000000
    ret

L_sf_f64_zero_or_sub:
    cbz     x4, L_sf_f64_zero
    clz     x5, x4
    sub     w5, w5, #11
    mov     w3, #1
    sub     w3, w3, w5
    lsl     x4, x4, x5
    mov     w6, #0x3c00
    add     w3, w3, w6
    orr     w1, w2, w3
    lsl     x0, x4, #11
    ret

L_sf_f64_zero:
    mov     w1, w2
    mov     x0, #0
    ret
SYM_END cross86_f64_to_extF80

SYM_BEGIN cross86_extF80_to_f64
    ubfx    w3, w2, #15, #1
    and     w4, w2, #0x7fff
    SF_LOAD_RM x0, w7

    mov     w2, #0x3c01
    sub     w5, w4, w2
    mov     w6, #0x7fd
    cmp     w5, w6
    ccmp    w7, #0, #0, lo
    ccmp    x1, #0, #0, eq
    b.pl    L_sf_to_f64_slow

    and     x2, x1, #1
    orr     x2, x2, x1, lsr #1
    and     x8, x2, #0x3ff
    add     x2, x2, #0x200
    lsr     x2, x2, #10
    cmp     x8, #0x200
    bic     x16, x2, #1
    csel    x2, x16, x2, eq
    cbz     x8, 1f
    SF_SET_INEXACT x0, w16
1:
    lsl     x5, x5, #52
    add     x0, x2, x5
    orr     x0, x0, x3, lsl #63
    ret

L_sf_to_f64_slow:
    orr     x8, x1, x4
    cbz     x8, L_sf_to_f64_zero

    mov     w2, #0x7fff
    cmp     w4, w2
    b.ne    L_sf_to_f64_round_pack
    tst     x1, #0x7fffffffffffffff
    b.ne    L_sf_to_f64_nan
    mov     x0, #0x7ff0000000000000
    orr     x0, x0, x3, lsl #63
    ret

L_sf_to_f64_nan:
    lsl     x4, x1, #1
    cmp     x4, #0
    b.le    2f
    SF_RAISE_FLAGS x0, SF_FLAG_INVALID, w16
2:
    lsr     x0, x4, #12
    mov     x5, #0x7ff8000000000000
    orr     x0, x0, x5
    orr     x0, x0, x3, lsl #63
    ret

L_sf_to_f64_zero:
    lsl     x0, x3, #63
    ret

L_sf_to_f64_round_pack:
    and     x2, x1, #1
    orr     x2, x2, x1, lsr #1
    cmp     w7, #SF_ROUND_NEAR_EVEN
    cset    w8, eq
    mov     x1, #0x200
    cbnz    w8, 3f
    cmp     w7, #SF_ROUND_NEAR_MAXMAG
    b.eq    3f
    mov     w4, #3
    sub     w4, w4, w3
    cmp     w7, w4
    mov     x16, #0x3ff
    csel    x1, x16, xzr, eq
3:
    and     x4, x2, #0x3ff
    cmp     w5, w6
    b.lo    L_sf_to_f64_rp_norm

    cmp     w5, #0
    b.ge    L_sf_to_f64_rp_ovf_chk

    SF_LOAD_TININESS x0, w16
    cbz     w16, 4f
    cmn     w5, #1
    b.lt    4f
    add     x17, x2, x1
    tbz     x17, #63, 4f
    mov     w16, #0
    b       5f
4:
    mov     w16, #1
5:
    neg     w17, w5
    cmp     w17, #63
    b.hs    6f
    lsl     x4, x2, x5
    lsr     x2, x2, x17
    cmp     x4, #0
    cset    x4, ne
    orr     x2, x2, x4
    b       7f
6:
    cmp     x2, #0
    cset    x2, ne
7:
    mov     w5, #0
    and     x4, x2, #0x3ff
    cbz     w16, L_sf_to_f64_rp_norm
    cbz     x4, L_sf_to_f64_rp_norm
    SF_RAISE_FLAGS x0, SF_FLAG_UNDERFLOW, w17
    b       L_sf_to_f64_rp_norm

L_sf_to_f64_rp_ovf_chk:
    cmp     w5, w6
    b.gt    L_sf_to_f64_rp_ovf
    add     x16, x2, x1
    tbz     x16, #63, L_sf_to_f64_rp_norm

L_sf_to_f64_rp_ovf:
    SF_RAISE_OVF_INX x0, w16
    cmp     x1, #0
    cset    x16, eq
    mov     x0, #0x7ff0000000000000
    orr     x0, x0, x3, lsl #63
    sub     x0, x0, x16
    ret

L_sf_to_f64_rp_norm:
    add     x2, x2, x1
    lsr     x2, x2, #10
    cbz     x4, 8f
    SF_SET_INEXACT x0, w16
    cmp     w7, #SF_ROUND_ODD
    b.ne    8f
    orr     x2, x2, #1
    b       9f
8:
    cmp     x4, #0x200
    ccmp    w8, #0, #4, eq
    bic     x16, x2, #1
    csel    x2, x16, x2, ne
    cmp     x2, #0
    csel    w5, wzr, w5, eq
9:
    uxtw    x5, w5
    lsl     x5, x5, #52
    add     x0, x2, x5
    orr     x0, x0, x3, lsl #63
    ret
SYM_END cross86_extF80_to_f64

SYM_BEGIN cross86_extF80_to_f32
    ubfx    w3, w2, #15, #1
    and     w4, w2, #0x7fff
    SF_LOAD_RM x0, w7

    mov     w2, #0x3f81
    sub     w5, w4, w2
    cmp     w5, #0xfd
    ccmp    w7, #0, #0, lo
    ccmp    x1, #0, #0, eq
    b.pl    L_sf_to_f32_slow

    lsr     x2, x1, #33
    tst     x1, #0x1ffffffff
    cset    w6, ne
    orr     w2, w2, w6
    and     w8, w2, #0x7f
    add     w2, w2, #0x40
    lsr     w2, w2, #7
    cmp     w8, #0x40
    bic     w16, w2, #1
    csel    w2, w16, w2, eq
    cbz     w8, 1f
    SF_SET_INEXACT x0, w16
1:
    lsl     w5, w5, #23
    add     w0, w2, w5
    orr     w0, w0, w3, lsl #31
    ret

L_sf_to_f32_slow:
    mov     w2, #0x7fff
    cmp     w4, w2
    b.ne    L_sf_to_f32_finite
    tst     x1, #0x7fffffffffffffff
    b.ne    L_sf_to_f32_nan
    mov     w0, #0x7f800000
    orr     w0, w0, w3, lsl #31
    ret

L_sf_to_f32_nan:
    lsl     x4, x1, #1
    cmp     x4, #0
    b.le    2f
    SF_RAISE_FLAGS x0, SF_FLAG_INVALID, w16
2:
    lsr     x0, x4, #41
    mov     w5, #0x7fc00000
    orr     w0, w0, w5
    orr     w0, w0, w3, lsl #31
    ret

L_sf_to_f32_finite:
    lsr     x2, x1, #33
    tst     x1, #0x1ffffffff
    cset    w6, ne
    orr     w2, w2, w6
    orr     w16, w4, w2
    cbz     w16, L_sf_to_f32_zero

    cmp     w7, #SF_ROUND_NEAR_EVEN
    cset    w8, eq
    mov     w1, #0x40
    cbnz    w8, 3f
    cmp     w7, #SF_ROUND_NEAR_MAXMAG
    b.eq    3f
    mov     w6, #3
    sub     w6, w6, w3
    cmp     w7, w6
    mov     w16, #0x7f
    csel    w1, w16, wzr, eq
3:
    and     w4, w2, #0x7f
    cmp     w5, #0xfd
    b.lo    L_sf_to_f32_rp_norm

    cmp     w5, #0
    b.ge    L_sf_to_f32_rp_ovf_chk

    SF_LOAD_TININESS x0, w16
    cbz     w16, 4f
    cmn     w5, #1
    b.lt    4f
    uxtw    x2, w2
    add     x17, x2, w1, uxtw
    tbz     x17, #31, 4f
    mov     w16, #0
    b       5f
4:
    mov     w16, #1
5:
    neg     w17, w5
    cmp     w17, #31
    b.hs    6f
    lsl     w6, w2, w5
    lsr     w2, w2, w17
    cmp     w6, #0
    cset    w6, ne
    orr     w2, w2, w6
    b       7f
6:
    cmp     w2, #0
    cset    w2, ne
7:
    mov     w5, #0
    and     w4, w2, #0x7f
    cbz     w16, L_sf_to_f32_rp_norm
    cbz     w4, L_sf_to_f32_rp_norm
    SF_RAISE_FLAGS x0, SF_FLAG_UNDERFLOW, w17
    b       L_sf_to_f32_rp_norm

L_sf_to_f32_rp_ovf_chk:
    cmp     w5, #0xfd
    b.gt    L_sf_to_f32_rp_ovf
    uxtw    x2, w2
    add     x16, x2, w1, uxtw
    tbz     x16, #31, L_sf_to_f32_rp_norm

L_sf_to_f32_rp_ovf:
    SF_RAISE_OVF_INX x0, w16
    cmp     w1, #0
    cset    w16, eq
    mov     w0, #0x7f800000
    orr     w0, w0, w3, lsl #31
    sub     w0, w0, w16
    ret

L_sf_to_f32_rp_norm:
    uxtw    x2, w2
    add     x2, x2, w1, uxtw
    lsr     w2, w2, #7
    cbz     w4, 8f
    SF_SET_INEXACT x0, w16
    cmp     w7, #SF_ROUND_ODD
    b.ne    8f
    orr     w2, w2, #1
    b       9f
8:
    cmp     w4, #0x40
    ccmp    w8, #0, #4, eq
    bic     w16, w2, #1
    csel    w2, w16, w2, ne
    cmp     w2, #0
    csel    w5, wzr, w5, eq
9:
    lsl     w5, w5, #23
    add     w0, w2, w5
    orr     w0, w0, w3, lsl #31
    ret

L_sf_to_f32_zero:
    lsl     w0, w3, #31
    ret
SYM_END cross86_extF80_to_f32
