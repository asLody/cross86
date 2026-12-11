SYM_BEGIN cross86_x87_ext80_reg_op_c
    b       L_er_core
SYM_END cross86_x87_ext80_reg_op_c

SYM_BEGIN cross86_x87_ext80_reg_op
    EXT80_REG_ENTRY
SYM_END cross86_x87_ext80_reg_op

L_er_core:
    stp     x4, x5, [sp, #-80]!
    stp     x6, x7, [sp, #16]
    stp     x8, x9, [sp, #32]
    stp     x10, x11, [sp, #48]
    mrs     x4, nzcv
    stp     x4, x30, [sp, #64]

    lsr     w4, w1, #16
    uxth    w1, w1
    uxth    w3, w3

    cmp     w4, #2
    b.eq    L_er_mul
    b.hi    L_er_div_or_sqrt
    cbnz    w4, L_er_sub

L_er_add:
    and     w6, w1, #0x8000
    eor     w7, w1, w3
    tbnz    w7, #15, L_er_sub_mags
    b       L_er_add_mags

L_er_sub:
    and     w6, w1, #0x8000
    eor     w7, w1, w3
    tbz     w7, #15, L_er_sub_mags

L_er_add_mags:
    and     w5, w1, #0x7fff
    and     w7, w3, #0x7fff
    sub     w8, w5, #1
    sub     w9, w7, #1
    mov     w10, #0x7ffd
    cmp     w8, w10
    ccmp    w9, w10, #2, lo
    b.hs    L_er_cold
    and     x11, x0, x2
    tbz     x11, #63, L_er_cold

    subs    w8, w5, w7
    b.eq    L_er_add_eq_exp

    csneg   w8, w8, w8, gt
    csel    w5, w5, w7, gt
    csel    x9, x0, x2, gt
    csel    x10, x2, x0, gt

    cmp     w8, #64
    b.hs    L_er_add_d64

    lsr     x11, x10, x8
    neg     w7, w8
    lsl     x7, x10, x7
    adds    x9, x9, x11
    b.lo    L_er_add_rne

    cmp     x7, #0
    cset    x11, ne
    lsl     x7, x9, #63
    orr     x7, x7, x11
    lsr     x9, x9, #1
    orr     x9, x9, #0x8000000000000000
    add     w5, w5, #1
    b       L_er_add_rne

L_er_add_eq_exp:
    add     x11, x0, x2
    lsl     x7, x11, #63
    lsr     x9, x11, #1
    orr     x9, x9, #0x8000000000000000
    add     w5, w5, #1
    b       L_er_add_rne

L_er_add_d64:
    cmp     w8, #64
    mov     x11, #1
    csel    x7, x10, x11, eq

L_er_add_rne:
    cbz     x7, L_er_add_exact
    and     x8, x9, #1
    orr     x8, x8, x7, lsl #1
    cmp     x7, #0
    ccmp    x8, #0, #4, mi
    add     x0, x9, #1
    csel    x0, x0, x9, ne
    cbz     x0, L_er_add_carry
    orr     w1, w6, w5
    b       L_er_ret

L_er_add_exact:
    mov     x0, x9
    orr     w1, w6, w5
    b       L_er_ret

L_er_add_carry:
    add     w5, w5, #1
    mov     x0, #0x8000000000000000
    orr     w1, w6, w5
    b       L_er_ret

L_er_sub_mags:
    and     w5, w1, #0x7fff
    and     w7, w3, #0x7fff
    sub     w8, w5, #1
    sub     w9, w7, #1
    mov     w10, #0x7ffe
    cmp     w8, w10
    ccmp    w9, w10, #2, lo
    b.hs    L_er_cold
    and     x11, x0, x2
    tbz     x11, #63, L_er_cold

    subs    w8, w5, w7
    b.ne    L_er_sub_diff_nz

    subs    x9, x0, x2
    b.eq    L_er_sub_zero
    cneg    x9, x9, lo
    eor     w10, w6, #0x8000
    csel    w6, w10, w6, lo
    clz     x11, x9
    subs    w5, w5, w11
    b.le    L_er_cold
    lsl     x0, x9, x11
    orr     w1, w6, w5
    b       L_er_ret

L_er_sub_zero:
    mov     x0, #0
    mov     w1, #0
    b       L_er_ret

L_er_sub_diff_nz:
    eor     w11, w6, #0x8000
    csel    w6, w6, w11, gt
    csneg   w8, w8, w8, gt
    csel    w5, w5, w7, gt
    csel    x9, x0, x2, gt
    csel    x10, x2, x0, gt

    cmp     w8, #64
    b.hs    L_er_sub_d64

    lsr     x11, x10, x8
    neg     w7, w8
    lsl     x7, x10, x7
    negs    x7, x7
    sbc     x9, x9, x11
    cbz     x9, L_er_cold
    clz     x11, x9
    cbz     w11, L_er_sub_check_exp
    sub     w5, w5, w11
    lsl     x9, x9, x11
    neg     x10, x11
    lsr     x10, x7, x10
    orr     x9, x9, x10
    lsl     x7, x7, x11
    b       L_er_sub_check_exp

L_er_sub_d64:
    cmp     w8, #64
    b.hi    1f
    mov     x11, x10
    b       3f
1:
    cmp     w8, #128
    b.hs    2f
    sub     w7, w8, #64
    lsr     x11, x10, x7
    neg     w7, w8
    lsl     x10, x10, x7
    cmp     x10, #0
    cset    x10, ne
    orr     x11, x11, x10
    b       3f
2:
    mov     x11, #1
3:
    neg     x7, x11
    sub     x9, x9, #1
    tbnz    x9, #63, L_er_sub_check_exp
    sub     w5, w5, #1
    adds    x7, x7, x7
    adc     x9, x9, x9

L_er_sub_check_exp:
    cmp     w5, #0
    b.le    L_er_cold
    b       L_er_add_rne

L_er_mul:
    and     w5, w1, #0x7fff
    and     w6, w3, #0x7fff
    eor     w7, w1, w3
    and     w7, w7, #0x8000

    sub     w8, w5, #1
    sub     w9, w6, #1
    mov     w10, #0x7ffe
    cmp     w8, w10
    ccmp    w9, w10, #2, lo
    b.hs    L_er_cold
    and     x11, x0, x2
    tbz     x11, #63, L_er_cold

    mul     x8, x0, x2
    umulh   x9, x0, x2
    add     w5, w5, w6
    mov     w10, #0x3fff
    sub     w5, w5, w10

    adds    x10, x8, x8
    adc     x11, x9, x9
    lsr     x6, x9, #63
    add     w5, w5, w6
    cmp     x9, #0
    csel    x11, x9, x11, mi
    csel    x10, x8, x10, mi

    sub     w8, w5, #1
    mov     w9, #0x7ffd
    cmp     w8, w9
    b.hs    L_er_cold

    cbz     x10, L_er_mul_exact
    and     x6, x11, #1
    orr     x6, x6, x10, lsl #1
    cmp     x10, #0
    ccmp    x6, #0, #4, mi
    add     x0, x11, #1
    csel    x0, x0, x11, ne
    cbz     x0, L_er_mul_carry
    orr     w1, w7, w5
    b       L_er_ret

L_er_mul_exact:
    mov     x0, x11
    orr     w1, w7, w5
    b       L_er_ret

L_er_mul_carry:
    add     w5, w5, #1
    mov     x0, #0x8000000000000000
    orr     w1, w7, w5
    b       L_er_ret

L_er_div_or_sqrt:
    cmp     w4, #3
    b.ne    L_er_sqrt

L_er_div:
    and     w5, w1, #0x7fff
    and     w6, w3, #0x7fff
    eor     w7, w1, w3
    and     w7, w7, #0x8000

    sub     w8, w5, #1
    sub     w9, w6, #1
    mov     w10, #0x7ffe
    cmp     w8, w10
    ccmp    w9, w10, #2, lo
    b.hs    L_er_cold
    and     x11, x0, x2
    tbz     x11, #63, L_er_cold

    lsl     x8, x2, #1
    cbnz    x8, L_er_div_general

    sub     w5, w5, w6
    mov     w9, #0x3fff
    add     w5, w5, w9
    sub     w8, w5, #1
    cmp     w8, w10
    b.hs    L_er_cold
    orr     w1, w7, w5
    b       L_er_ret

L_er_div_general:
    cmp     x0, x2
    cset    w8, lo
    sub     w5, w5, w6
    mov     w9, #0x3fff
    add     w5, w5, w9
    sub     w5, w5, w8
    sub     w8, w5, #1
    mov     w9, #0x7ffd
    cmp     w8, w9
    b.hs    L_er_cold

    mov     w1, w5
    mov     w3, w7
    cmp     x0, x2
    lsr     x4, x0, #1
    csel    x4, x0, x4, lo
    lsl     x5, x0, #63
    csel    x5, xzr, x5, lo

    ubfx    x9, x0, #11, #52
    movz    x10, #0x3ff0, lsl #48
    movz    x11, #0x4000, lsl #48
    csel    x10, x11, x10, lo
    orr     x9, x9, x10
    EXT80_FMOV_TO_D0 x9

    ubfx    x9, x2, #11, #52
    movz    x10, #0x3ff0, lsl #48
    orr     x9, x9, x10
    EXT80_FMOV_TO_D1 x9

    mrs     x11, fpsr
    EXT80_FDIV_D0_D1
    EXT80_FMOV_FROM_D0 x6
    mrs     x9, fpsr
    eor     x9, x9, x11
    cbz     x9, 9f
    msr     fpsr, x11
9:

    ubfx    x9, x6, #52, #11
    lsl     x6, x6, #11
    orr     x6, x6, #0x8000000000000000
    mov     w10, #0x3ff
    cmp     w9, w10
    mov     x11, #0xffffffffffffffff
    csel    x6, x11, x6, hi
    mov     x11, #0x8000000000000000
    csel    x6, x11, x6, lo

    mul     x9, x6, x2
    umulh   x10, x6, x2
    subs    x8, x5, x9
    sbc     x7, x4, x10

    extr    x9, x7, x8, #16
    lsr     x10, x2, #16
    sdiv    x9, x9, x10
    add     x6, x6, x9
    tbnz    x6, #63, 1f
    cmp     x9, #0
    mov     x10, #0xffffffffffffffff
    mov     x11, #0x8000000000000000
    csel    x6, x10, x11, ge
1:
    mul     x9, x6, x2
    umulh   x10, x6, x2
    subs    x8, x5, x9
    sbc     x7, x4, x10
    tbz     x7, #63, 3f
2:
    sub     x6, x6, #1
    adds    x8, x8, x2
    adc     x7, x7, xzr
    tbnz    x7, #63, 2b
    b       5f
3:
    cbnz    x7, 4f
    cmp     x8, x2
    b.lo    5f
4:
    add     x6, x6, #1
    subs    x8, x8, x2
    sbc     x7, x7, xzr
    b       3b
5:
    adds    x9, x8, x8
    b.cs    6f
    cmp     x9, x2
    b.hi    6f
    b.lo    7f
    tbz     x6, #0, 7f
6:
    adds    x6, x6, #1
    b.ne    7f
    mov     x6, #0x8000000000000000
    add     w1, w1, #1
7:
    mov     x0, x6
    orr     w1, w3, w1
    b       L_er_ret

L_er_sqrt:
    sub     w5, w1, #1
    mov     w6, #0x7ffe
    cmp     w5, w6
    ccmp    x0, #0, #0, lo
    b.pl    L_er_cold

    mov     w5, #0x3fff
    sub     w6, w1, w5
    asr     w1, w6, #1
    add     w1, w1, w5
    and     w6, w6, #1

    cmp     w6, #0
    lsr     x4, x0, #1
    csel    x4, x0, x4, ne
    lsl     x5, x0, #63
    csel    x5, xzr, x5, ne

    ubfx    x9, x0, #11, #52
    movz    x10, #0x3ff0, lsl #48
    movz    x11, #0x4000, lsl #48
    csel    x10, x11, x10, ne
    orr     x9, x9, x10
    EXT80_FMOV_TO_D0 x9
    mrs     x11, fpsr
    EXT80_FSQRT_D0
    EXT80_FMOV_FROM_D0 x6
    mrs     x9, fpsr
    eor     x9, x9, x11
    cbz     x9, 9f
    msr     fpsr, x11
9:

    ubfx    x9, x6, #52, #11
    lsl     x6, x6, #11
    orr     x6, x6, #0x8000000000000000
    mov     w10, #0x3ff
    cmp     w9, w10
    mov     x11, #0xffffffffffffffff
    csel    x6, x11, x6, hi
    mov     x11, #0x8000000000000000
    csel    x6, x11, x6, lo

    mul     x9, x6, x6
    umulh   x10, x6, x6
    subs    x8, x5, x9
    sbc     x7, x4, x10

    extr    x9, x7, x8, #16
    lsr     x10, x6, #15
    sdiv    x9, x9, x10
    add     x6, x6, x9
    tbnz    x6, #63, 1f
    cmp     x9, #0
    mov     x10, #0xffffffffffffffff
    mov     x11, #0x8000000000000000
    csel    x6, x10, x11, ge
1:
    mul     x9, x6, x6
    umulh   x10, x6, x6
    subs    x8, x5, x9
    sbc     x7, x4, x10
    mov     x10, #1
    tbz     x7, #63, 3f
2:
    sub     x6, x6, #1
    orr     x9, x10, x6, lsl #1
    adds    x8, x8, x9
    adc     x7, x7, x10
    tbnz    x7, #63, 2b
    b       5f
3:
    cbz     x7, 5f
    orr     x9, x10, x6, lsl #1
    cmp     x7, #1
    b.hi    4f
    cmp     x8, x9
    b.lo    5f
4:
    add     x6, x6, #1
    subs    x8, x8, x9
    sbc     x7, x7, x10
    b       3b
5:
    cmp     x8, x6
    ccmp    x7, #0, #0, ls
    b.eq    6f
    adds    x6, x6, #1
    b.ne    6f
    mov     x6, #0x8000000000000000
    add     w1, w1, #1
6:
    mov     x0, x6
    b       L_er_ret

L_er_cold:
    stp     x12, x15, [sp, #-48]!
    stp     x16, x17, [sp, #16]
    tst     w1, #0x7fff
    b.eq    10f
    tbz     x0, #63, L_er_cold_indef
    b       11f
10:
    tbz     x0, #63, 11f
    orr     w1, w1, #1
11:
    cmp     w4, #4
    b.eq    13f
    tst     w3, #0x7fff
    b.eq    12f
    tbz     x2, #63, L_er_cold_indef
    b       13f
12:
    tbz     x2, #63, 13f
    orr     w3, w3, #1
13:
    movz    w5, #0x0001
    movk    w5, #0x5000, lsl #16
    str     w5, [sp, #32]
    mov     w6, w4
    mov     w4, w3
    mov     x3, x2
    mov     w2, w1
    mov     x1, x0
    add     x0, sp, #32
    cmp     w6, #2
    b.eq    1f
    b.hi    2f
    cbnz    w6, 3f
    CALL_SYM cross86_extF80_add
    b       4f
3:
    CALL_SYM cross86_extF80_sub
    b       4f
1:
    CALL_SYM cross86_extF80_mul
    b       4f
2:
    cmp     w6, #3
    b.eq    5f
    CALL_SYM cross86_extF80_sqrt
    b       4f
5:
    CALL_SYM cross86_extF80_div
    b       4f
L_er_cold_indef:
    mov     x0, #0xc000000000000000
    mov     w1, #0xffff
4:
    ldp     x16, x17, [sp, #16]
    ldp     x12, x15, [sp], #48

L_er_ret:
    ldp     x4, x30, [sp, #64]
    msr     nzcv, x4
    ldp     x10, x11, [sp, #48]
    ldp     x8, x9, [sp, #32]
    ldp     x6, x7, [sp, #16]
    ldp     x4, x5, [sp], #80
    ret

SYM_BEGIN cross86_sf_arm64_binary_ext80
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    str     x30, [sp, #32]
    mov     x19, x0
    lsr     w20, w2, #16
    uxth    w2, w2
    lsr     w21, w4, #16
    uxth    w4, w4

    mov     w8, #0
    tst     w2, #0x7fff
    b.eq    10f
    tbz     x1, #63, L_sf_bin_indef
    b       11f
10:
    cbz     x1, 11f
    mov     w8, #1
    tbz     x1, #63, 11f
    orr     w2, w2, #1
11:
    tst     w4, #0x7fff
    b.eq    12f
    tbz     x3, #63, L_sf_bin_indef
    b       13f
12:
    cbz     x3, 13f
    mov     w8, #1
    tbz     x3, #63, 13f
    orr     w4, w4, #1
13:
    str     x1, [sp, #40]
    str     x3, [sp, #48]
    str     w2, [sp, #56]
    str     w4, [sp, #60]
    str     w8, [sp, #72]

    DECODE_FCW_RM w21, w5, w7
    DECODE_FCW_PREC w21, w6, w7
    orr     w22, w5, w6, lsl #8
    mov     w7, #1
    strb    w7, [sp, #64]
    strb    w5, [sp, #65]
    strb    wzr, [sp, #66]
    strb    w6, [sp, #67]
    add     x0, sp, #64

    cmp     w20, #2
    b.eq    1f
    b.hi    2f
    cbnz    w20, 3f
    CALL_SYM cross86_extF80_add
    b       4f
3:
    CALL_SYM cross86_extF80_sub
    b       4f
1:
    CALL_SYM cross86_extF80_mul
    b       4f
2:
    CALL_SYM cross86_extF80_div
4:
    mov     x21, x0
    uxth    w5, w1
    str     w5, [sp, #76]
    ldrb    w6, [sp, #66]
    str     w6, [sp, #68]

    tst     w6, #16
    b.eq    20f
    str     wzr, [sp, #72]
    mov     w20, #0
    b       25f
20:
    tbz     w6, #0, 21f
    and     w5, w22, #0xff
    cmp     w5, #1
    b.eq    21f

    mov     w7, #1
    strb    w7, [sp, #64]
    strb    w7, [sp, #65]
    strb    wzr, [sp, #66]
    lsr     w6, w22, #8
    strb    w6, [sp, #67]
    add     x0, sp, #64
    ldr     x1, [sp, #40]
    ldr     w2, [sp, #56]
    ldr     x3, [sp, #48]
    ldr     w4, [sp, #60]

    cmp     w20, #2
    b.eq    22f
    b.hi    23f
    cbnz    w20, 24f
    CALL_SYM cross86_extF80_add
    b       26f
24:
    CALL_SYM cross86_extF80_sub
    b       26f
22:
    CALL_SYM cross86_extF80_mul
    b       26f
23:
    CALL_SYM cross86_extF80_div
26:
    ldr     w5, [sp, #76]
    and     w5, w5, #0x7fff
    and     w1, w1, #0x7fff
    cmp     w5, w1
    ccmp    x21, x0, #0, eq
    cset    w20, ne
    b       25f
21:
    mov     w20, #0
25:
    mov     w7, #1
    strb    w7, [sp, #64]
    and     w5, w22, #0xff
    strb    w5, [sp, #65]
    strb    wzr, [sp, #66]
    mov     w6, #80
    strb    w6, [sp, #67]
    add     x0, sp, #64
    mov     x1, x21
    ldr     w2, [sp, #76]
    CALL_SYM cross86_extF80_to_f64

    ldr     w2, [sp, #76]
    ldr     w5, [sp, #68]
    ldr     w4, [sp, #72]
    PACK_SF_META x6, w2, w5, w20, w4, 1, x7
    WRITE_SF_RESULT x19, x0, x21, x6
    b       L_sf_bin_ret

L_sf_bin_indef:
    mov     x0, #0xfff8000000000000
    mov     x1, #0xc000000000000000
    mov     w2, #0xffff
    mov     w5, #16
    PACK_SF_META x6, w2, w5, wzr, wzr, 1, x7
    WRITE_SF_RESULT x19, x0, x1, x6

L_sf_bin_ret:
    ldr     x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret
SYM_END cross86_sf_arm64_binary_ext80
