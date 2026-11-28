// ============================================================================
// Pure-GPR ARM64 x87 Runtime Helper Fast Path: cross86_x87_fast_op
//
// Signature: unsafe extern "C" fn cross86_x87_fast_op(ctx: *mut GuestContext, sub: u64)
//
// Contract:
//   - Standard C-compatible entry point (zero translated-register assumptions).
//   - Uses ONLY caller-saved GPRs x0..x12, x15, x16, x17 (+ x19, x20 saved on
//     stack when needed) and integer NZCV.
//   - NEVER touches v0..v31, FPCR, FPSR, x13, x14, or x18!
//   - Allows backend-aarch64's JIT_GPR_HELPER_CALL_ENTRY to skip saving all
//     24 caller-saved 128-bit vector registers AND skip both pipeline-draining
//     mrs/msr FPCR + FPSR system-register serializations!
// ============================================================================

// Apply SoftFloat exception flags + C1 + denormal_input to GuestContext.fp_status
// Clobbers: w_tmp1, w_tmp2, NZCV
.macro APPLY_X87_SF_STATUS x_ctx, w_sf_flags, w_c1, w_denorm, w_fcw, w_top, w_sw, w_tmp1, w_tmp2
    ldrh    \w_sw, [\x_ctx, #{CTX_FP_STATUS}]
    and     \w_tmp1, \w_sf_flags, #0x0f
    rbit    \w_tmp1, \w_tmp1
    lsr     \w_tmp1, \w_tmp1, #26           // PE(5), UE(4), OE(3), ZE(2)
    ubfx    \w_tmp2, \w_sf_flags, #4, #1    // IE(0)
    orr     \w_tmp1, \w_tmp1, \w_tmp2
    orr     \w_tmp1, \w_tmp1, \w_denorm, lsl #1 // DE(1)
    mov     \w_tmp2, #0x457f                // clear TOP[13:11], C1[9], ES[7], B[15]
    and     \w_sw, \w_sw, \w_tmp2
    orr     \w_sw, \w_sw, \w_tmp1
    orr     \w_sw, \w_sw, \w_c1, lsl #9
    orr     \w_sw, \w_sw, \w_top, lsl #11
    bic     \w_tmp1, \w_sw, \w_fcw
    tst     \w_tmp1, #0x3f
    mov     \w_tmp2, #0x8080
    orr     \w_tmp2, \w_sw, \w_tmp2
    csel    \w_sw, \w_tmp2, \w_sw, ne
    strh    \w_sw, [\x_ctx, #{CTX_FP_STATUS}]
.endm

// Pop ST(0) given w_meta = [x_ctx + CTX_X87_TOP] and w_top = w_meta & 7;
// updates metadata AND TOP[13:11] in fp_status!
.macro FAST_POP_ST0 x_ctx, w_meta, w_top, w_tmp1, w_tmp2
    movz    \w_tmp1, #0x0100
    movk    \w_tmp1, #0x0001, lsl #16       // 0x00010100 (tag + precise_valid bit 0)
    lsl     \w_tmp1, \w_tmp1, \w_top
    bic     \w_meta, \w_meta, \w_tmp1
    add     \w_top, \w_top, #1
    and     \w_top, \w_top, #7
    bfi     \w_meta, \w_top, #0, #8
    str     \w_meta, [\x_ctx, #{CTX_X87_TOP}]
    ldrh    \w_tmp1, [\x_ctx, #{CTX_FP_STATUS}]
    bfi     \w_tmp1, \w_top, #11, #3
    strh    \w_tmp1, [\x_ctx, #{CTX_FP_STATUS}]
.endm

PUB_SYM_BEGIN cross86_x87_op
SYM_BEGIN cross86_x87_fast_op
    // Fast dispatch on hot sub-opcodes (x0 = ctx, x1 = sub)
    cmp     x1, #26
    b.lo    L_fop_lt26
    cmp     x1, #30
    b.ls    L_fop_26_30
    cmp     x1, #35
    b.eq    L_fop_fild_m64
    cmp     x1, #37
    b.ls    L_fop_36_37
    cmp     x1, #41
    b.eq    L_fop_precise_copy
    cmp     x1, #42
    b.eq    L_fop_precise_swap
L_fop_slow_fallback:
    TAIL_SYM cross86_x87_op_slow

L_fop_lt26:
    cmp     x1, #12
    b.eq    L_fop_fxam
    cmp     x1, #13
    b.eq    L_fop_fld_m80
    cmp     x1, #14
    b.eq    L_fop_fstp_m80
    cmp     x1, #25
    b.eq    L_fop_fldcw
    cmp     x1, #10
    b.eq    L_fop_fscale
    cmp     x1, #11
    b.eq    L_fop_fxtract
    cmp     x1, #17
    b.eq    L_fop_fldenv
    cmp     x1, #21
    b.eq    L_fop_fldenv16
    TAIL_SYM cross86_x87_op_slow

L_fop_26_30:
    // 26=FSQRT, 27=FRNDINT, 28=FIST_STORE, 29=FST_M64, 30=FSTP_M64
    cmp     x1, #28
    b.eq    L_fop_fist_store
    b.hi    L_fop_fst_m64
    cmp     x1, #26
    b.eq    L_fop_fsqrt
    b       L_fop_frndint

L_fop_36_37:
    cmp     x1, #36
    b.hs    L_fop_fst_m32
    TAIL_SYM cross86_x87_op_slow

// ----------------------------------------------------------------------------
// 12: FXAM (zero-stack leaf)
// ----------------------------------------------------------------------------
L_fop_fxam:
    ldr     w2, [x0, #{CTX_X87_TOP}]
    and     w3, w2, #7
    lsr     w4, w2, w3
    tbz     w4, #8, L_fop_fxam_empty
    tbnz    w4, #16, L_fop_fxam_precise

    add     x5, x0, #{CTX_X87_STACK}
    ldr     x5, [x5, w3, uxtw #3]
    lsr     x6, x5, #63
    lsl     x7, x5, #1
    cbz     x7, L_fop_fxam_zero

    lsr     x8, x7, #53
    cmp     w8, #0x7ff
    b.eq    L_fop_fxam_inf_nan
    mov     w7, #0x0400
    b       L_fop_fxam_commit

L_fop_fxam_precise:
    add     x5, x0, #{CTX_X87_PRECISE_SIGNEXP}
    ldrh    w5, [x5, w3, uxtw #1]
    add     x7, x0, #{CTX_X87_PRECISE_SIGNIF}
    ldr     x7, [x7, w3, uxtw #3]
    lsr     w6, w5, #15
    and     w8, w5, #0x7fff
    cbz     w8, L_fop_fxam_precise_exp0
    tbz     x7, #63, L_fop_fxam_unsupported
    add     w8, w8, #1
    tbnz    w8, #15, L_fop_fxam_precise_inf_nan
    mov     w7, #0x0400
    b       L_fop_fxam_commit

L_fop_fxam_precise_exp0:
    cbz     x7, L_fop_fxam_zero
    mov     w7, #0x4400
    b       L_fop_fxam_commit

L_fop_fxam_precise_inf_nan:
    lsl     x9, x7, #1
    cmp     x9, #0
    mov     w7, #0x0100
    mov     w8, #0x0500
    csel    w7, w7, w8, ne
    b       L_fop_fxam_commit

L_fop_fxam_unsupported:
    mov     w7, #0
    b       L_fop_fxam_commit

L_fop_fxam_inf_nan:
    lsl     x9, x5, #12
    cmp     x9, #0
    mov     w7, #0x0100
    mov     w8, #0x0500
    csel    w7, w7, w8, ne
    b       L_fop_fxam_commit

L_fop_fxam_zero:
    mov     w7, #0x4000

L_fop_fxam_commit:
    orr     w7, w7, w6, lsl #9
    b       L_fop_fxam_write

L_fop_fxam_empty:
    mov     w7, #0x4100

L_fop_fxam_write:
    ldrh    w4, [x0, #{CTX_FP_STATUS}]
    mov     w8, #0xb8ff
    and     w4, w4, w8
    orr     w4, w4, w7
    strh    w4, [x0, #{CTX_FP_STATUS}]
    ret

// ----------------------------------------------------------------------------
// 13: FLD_M80 (zero-stack leaf on normal inputs)
// ----------------------------------------------------------------------------
L_fop_fld_m80:
    ldr     x8, [x0, #{CTX_EXIT_ARG0}]      // addr
    ldr     x1, [x8]                        // signif
    ldrh    w2, [x8, #8]                    // signexp

    // Fast path: normal f64-range ext80 (0 <= exp - 0x3C01 < 0x7FD && signif[63]==1)
    and     w4, w2, #0x7fff
    sub     w5, w4, #0x3000
    sub     w5, w5, #0xc01
    mov     w6, #0x7fd
    cmp     w5, w6
    ccmp    x1, #0, #0, lo
    b.pl    L_fop_fld_m80_slow

    and     x6, x1, #1
    orr     x6, x6, x1, lsr #1
    and     x7, x6, #0x3ff
    add     x6, x6, #0x200
    lsr     x6, x6, #10
    cmp     x7, #0x200
    bic     x9, x6, #1
    csel    x6, x9, x6, eq
    uxtw    x5, w5
    lsl     x5, x5, #52
    add     x6, x6, x5
    and     x9, x2, #0x8000
    orr     x6, x6, x9, lsl #48             // x6 = f64_bits

L_fop_fld_m80_push:
    ldr     w3, [x0, #{CTX_X87_TOP}]
    sub     w4, w3, #1
    and     w4, w4, #7                      // new_top
    movz    w5, #0x0100
    movk    w5, #0x0001, lsl #16            // set tag + precise_valid
    lsl     w5, w5, w4
    bfi     w3, w4, #0, #8
    orr     w3, w3, w5
    str     w3, [x0, #{CTX_X87_TOP}]

    add     x9, x0, #{CTX_X87_STACK}
    str     x6, [x9, w4, uxtw #3]
    add     x9, x0, #{CTX_X87_PRECISE_SIGNIF}
    str     x1, [x9, w4, uxtw #3]
    add     x9, x0, #{CTX_X87_PRECISE_SIGNEXP}
    strh    w2, [x9, w4, uxtw #1]

    ldrh    w5, [x0, #{CTX_FP_STATUS}]
    mov     w7, #0xc5ff                     // clear TOP[13:11] and C1[9]
    and     w5, w5, w7
    orr     w5, w5, w4, lsl #11
    strh    w5, [x0, #{CTX_FP_STATUS}]
    ret

L_fop_fld_m80_slow:
    // Unnormal check: exp != 0 && signif[63] == 0 => F64_INDEFINITE_BITS
    cbz     w4, 1f
    tbnz    x1, #63, 1f
    mov     x6, #0xfff8000000000000
    b       L_fop_fld_m80_push
1:
    mov     x12, x0                         // save ctx
    mov     x9, x1                          // save signif
    mov     w10, w2                         // save signexp
    mov     x15, x30                        // save lr
    mov     w7, #SF_ROUND_NEAR_EVEN         // CANONICAL_CONTROL_WORD (0x037F) -> RNE
    bl      L_k_ext80_to_f64_c1             // x0 = f64_bits
    mov     x6, x0
    mov     x0, x12
    mov     x1, x9
    mov     w2, w10
    mov     x30, x15
    b       L_fop_fld_m80_push

// ----------------------------------------------------------------------------
// 14: FSTP_M80 (zero-stack leaf!)
// ----------------------------------------------------------------------------
L_fop_fstp_m80:
    ldr     x8, [x0, #{CTX_EXIT_ARG0}]      // addr
    ldr     w3, [x0, #{CTX_X87_TOP}]
    and     w4, w3, #7                      // top
    lsr     w5, w3, w4
    tbz     w5, #8, L_fop_fstp_m80_empty
    tbz     w5, #16, L_fop_fstp_m80_f64

    add     x9, x0, #{CTX_X87_PRECISE_SIGNIF}
    ldr     x1, [x9, w4, uxtw #3]
    add     x9, x0, #{CTX_X87_PRECISE_SIGNEXP}
    ldrh    w2, [x9, w4, uxtw #1]

L_fop_fstp_m80_store_pop:
    str     x1, [x8]
    strh    w2, [x8, #8]
    FAST_POP_ST0 x0, w3, w4, w5, w6
    ret

L_fop_fstp_m80_f64:
    add     x9, x0, #{CTX_X87_STACK}
    ldr     x1, [x9, w4, uxtw #3]           // f64 bits
    lsr     x2, x1, #48
    and     w2, w2, #0x8000                 // sign << 15
    ubfx    x6, x1, #52, #11                // exp64
    and     x7, x1, #0x000fffffffffffff     // frac
    sub     w9, w6, #1
    cmp     w9, #0x7fe
    b.hs    1f
    add     w6, w6, #0x3000
    add     w6, w6, #0xc00
    orr     w2, w2, w6
    orr     x1, x7, #0x0010000000000000
    lsl     x1, x1, #11
    b       L_fop_fstp_m80_store_pop
1:
    cmp     w6, #0x7ff
    b.ne    2f
    orr     w2, w2, #0x7fff
    cmp     x7, #0
    mov     x1, #0x8000000000000000
    mov     x9, #0xC000000000000000
    csel    x1, x1, x9, eq                  // matches ext80::from_f64 NaN canonicalization
    b       L_fop_fstp_m80_store_pop
2:
    cbz     x7, 3f
    clz     x9, x7
    mov     w6, #0x3000
    add     w6, w6, #0xc0c
    sub     w6, w6, w9
    orr     w2, w2, w6
    lsl     x1, x7, x9
    b       L_fop_fstp_m80_store_pop
3:
    mov     x1, #0
    b       L_fop_fstp_m80_store_pop

L_fop_fstp_m80_empty:
    ldrh    w5, [x0, #{CTX_FP_CONTROL}]
    ldrh    w6, [x0, #{CTX_FP_STATUS}]
    mov     w7, #0x0041                     // IE | SF
    orr     w6, w6, w7
    mov     w7, #0x457f                     // clear TOP, C1, ES, B
    and     w6, w6, w7
    orr     w6, w6, w4, lsl #11
    bic     w7, w6, w5
    tst     w7, #0x3f
    mov     w9, #0x8080
    orr     w9, w6, w9
    csel    w6, w9, w6, ne
    strh    w6, [x0, #{CTX_FP_STATUS}]
    mov     x1, #0xC000000000000000
    mov     w2, #0xffff
    b       L_fop_fstp_m80_store_pop

// ----------------------------------------------------------------------------
// 25: FLDCW (zero-stack leaf)
// ----------------------------------------------------------------------------
L_fop_fldcw:
    ldrh    w2, [x0, #{CTX_EXIT_ARG0}]
    mov     w3, #0x1f7f
    and     w2, w2, w3
    orr     w2, w2, #0x0040
    strh    w2, [x0, #{CTX_FP_CONTROL}]
    ldrb    w4, [x0, #{CTX_X87_TOP}]
    and     w4, w4, #7
    ldrh    w5, [x0, #{CTX_FP_STATUS}]
    mov     w6, #0x477f                     // keep C1, clear TOP, ES, B
    and     w5, w5, w6
    orr     w5, w5, w4, lsl #11
    bic     w6, w5, w2
    tst     w6, #0x3f
    mov     w7, #0x8080
    orr     w7, w5, w7
    csel    w5, w7, w5, ne
    strh    w5, [x0, #{CTX_FP_STATUS}]
    ret

L_fop_fldenv:
    ldr     x8, [x0, #{CTX_EXIT_ARG0}]
    ldrh    w2, [x8]
    ldrh    w3, [x8, #4]
    ldrh    w4, [x8, #8]
    b       L_fop_fldenv_apply

L_fop_fldenv16:
    ldr     x8, [x0, #{CTX_EXIT_ARG0}]
    ldrh    w2, [x8]
    ldrh    w3, [x8, #2]
    ldrh    w4, [x8, #4]

L_fop_fldenv_apply:
    mov     w5, #0x1f7f
    and     w2, w2, w5
    orr     w2, w2, #0x0040
    strh    w2, [x0, #{CTX_FP_CONTROL}]
    eor     w4, w4, #0xffff
    orr     w4, w4, w4, lsr #1
    and     w4, w4, #0x55555555
    orr     w4, w4, w4, lsr #1
    and     w4, w4, #0x33333333
    orr     w4, w4, w4, lsr #2
    and     w4, w4, #0x0f0f0f0f
    orr     w4, w4, w4, lsr #4
    and     w4, w4, #0xff
    ubfx    w5, w3, #11, #3
    orr     w6, w5, w4, lsl #8
    strh    w6, [x0, #{CTX_X87_TOP}]
    mov     w6, #0x477f
    and     w3, w3, w6
    orr     w3, w3, w5, lsl #11
    bic     w6, w3, w2
    tst     w6, #0x3f
    mov     w7, #0x8080
    orr     w7, w3, w7
    csel    w3, w7, w3, ne
    strh    w3, [x0, #{CTX_FP_STATUS}]
    ret

L_fop_fscale:
    ldr     w3, [x0, #{CTX_X87_TOP}]
    and     w4, w3, #7
    lsr     w5, w3, w4
    tbz     w5, #8, L_fop_invalid_st0
    add     w6, w4, #1
    and     w6, w6, #7
    lsr     w10, w3, w6
    tbz     w10, #8, L_fop_invalid_st0
    orr     w11, w5, w10
    tbnz    w11, #16, L_fop_fscale_precise
    add     x9, x0, #{CTX_X87_STACK}
    ldr     x7, [x9, w4, uxtw #3]
    ldr     x8, [x9, w6, uxtw #3]
    ubfx    x10, x7, #52, #11
    ubfx    x11, x8, #52, #11
    cmp     w10, #0x7ff
    b.eq    L_fop_fscale_st0_inf_nan
    cmp     w11, #0x7ff
    b.eq    L_fop_fscale_st1_inf_nan
    lsl     x15, x7, #1
    cbz     x15, L_fop_fscale_done
    and     x12, x7, #0x8000000000000000
    cmp     w11, #0x3ff
    b.lo    L_fop_fscale_done
    b       1f

L_fop_fscale_precise:
    stp     x19, x20, [sp, #-32]!
    str     x30, [sp, #16]
    mov     x12, x0
    orr     w11, w4, w6, lsl #8
    mov     w15, #0
    tbz     w5, #16, 10f
    add     x9, x12, #{CTX_X87_PRECISE_SIGNIF}
    ldr     x19, [x9, w4, uxtw #3]
    add     x9, x12, #{CTX_X87_PRECISE_SIGNEXP}
    ldrh    w20, [x9, w4, uxtw #1]
    b       11f
10:
    add     x9, x12, #{CTX_X87_STACK}
    ldr     x1, [x9, w4, uxtw #3]
    bl      L_k_f64_to_ext80
    mov     x19, x1
    mov     w20, w2
    orr     w15, w15, w6
11:
    ldr     w3, [x12, #{CTX_X87_TOP}]
    ubfx    w4, w11, #8, #3
    lsr     w5, w3, w4
    tbz     w5, #16, 12f
    add     x9, x12, #{CTX_X87_PRECISE_SIGNIF}
    ldr     x9, [x9, w4, uxtw #3]
    add     x10, x12, #{CTX_X87_PRECISE_SIGNEXP}
    ldrh    w10, [x10, w4, uxtw #1]
    b       13f
12:
    add     x9, x12, #{CTX_X87_STACK}
    ldr     x1, [x9, w4, uxtw #3]
    bl      L_k_f64_to_ext80
    mov     x9, x1
    mov     w10, w2
    orr     w15, w15, w6
13:
    mov     w7, #0x7fff
    and     w1, w20, #0x7fff
    cbz     w1, 14f
    tbz     x19, #63, L_fop_fscale_prec_indef
14:
    and     w2, w10, #0x7fff
    cbz     w2, 15f
    tbz     x9, #63, L_fop_fscale_prec_indef
15:
    and     x3, x19, #0x7fffffffffffffff
    and     x4, x9, #0x7fffffffffffffff
    cmp     w1, w7
    ccmp    x3, #0, #4, eq
    cset    w5, ne
    cmp     w2, w7
    ccmp    x4, #0, #4, eq
    cset    w6, ne
    orr     w8, w5, w6
    cbnz    w8, L_fop_fscale_prec_nan
    cbnz    w1, 16f
    cbnz    x19, 16f
    cmp     w2, w7
    b.ne    L_fop_fscale_prec_ret
    tbnz    w10, #15, L_fop_fscale_prec_ret
    b       L_fop_fscale_prec_indef
16:
    cmp     w1, w7
    b.ne    17f
    cmp     w2, w7
    b.ne    L_fop_fscale_prec_ret
    tbz     w10, #15, L_fop_fscale_prec_ret
    b       L_fop_fscale_prec_indef
17:
    cmp     w2, w7
    b.ne    18f
    and     w20, w20, #0x8000
    tbnz    w10, #15, L_fop_fscale_prec_zero
    b       L_fop_fscale_prec_inf
18:
    mov     w8, #0x3fff
    cmp     w2, w8
    b.lo    L_fop_fscale_prec_ret
    sub     w3, w2, w8
    cmp     w3, #16
    b.lo    19f
    and     w20, w20, #0x8000
    tbnz    w10, #15, L_fop_fscale_prec_zero
    b       L_fop_fscale_prec_inf
19:
    mov     w4, #63
    sub     w4, w4, w3
    lsr     x3, x9, x4
    tst     w10, #0x8000
    cneg    x3, x3, ne
    and     w20, w20, #0x8000
    uxtw    x1, w1
    cbnz    x1, 20f
    clz     x4, x19
    lsl     x19, x19, x4
    mov     x1, #1
    sub     x1, x1, x4
20:
    add     x1, x1, x3
    uxtw    x7, w7
    cmp     x1, x7
    b.ge    L_fop_fscale_prec_inf
    cmp     x1, #1
    b.lt    L_fop_fscale_prec_subnorm
    orr     w20, w20, w1
    b       L_fop_fscale_prec_commit_ok

L_fop_fscale_prec_subnorm:
    mov     x4, #1
    sub     x4, x4, x1
    cmp     x4, #64
    b.hi    L_fop_fscale_prec_zero
    b.ne    21f
    mov     x5, #0x8000000000000000
    cmp     x19, x5
    cset    x19, hi
    b       L_fop_fscale_prec_commit_ok
21:
    lsr     x5, x19, x4
    mov     x6, #64
    sub     x6, x6, x4
    lsl     x6, x19, x6
    mov     x16, #0x8000000000000000
    cmp     x6, x16
    b.lo    22f
    b.hi    23f
    and     x16, x5, #1
    add     x5, x5, x16
    b       22f
23:
    add     x5, x5, #1
22:
    mov     x19, x5
    tbz     x19, #63, L_fop_fscale_prec_commit_ok
    orr     w20, w20, #1
    b       L_fop_fscale_prec_commit_ok

L_fop_fscale_prec_nan:
    cbz     w5, 24f
    tbnz    x19, #62, 24f
    orr     w15, w15, #1
24:
    cbz     w6, 25f
    tbnz    x9, #62, 25f
    orr     w15, w15, #1
25:
    cbz     w5, 26f
    cbz     w6, 27f
    cmp     x3, x4
    csel    x19, x19, x9, hs
    csel    w20, w20, w10, hs
    b       27f
26:
    mov     x19, x9
    mov     w20, w10
27:
    orr     x19, x19, #0x4000000000000000
    b       L_fop_fscale_prec_commit

L_fop_fscale_prec_zero:
    mov     x19, #0
    b       L_fop_fscale_prec_commit_ok

L_fop_fscale_prec_inf:
    mov     x19, #0x8000000000000000
    orr     w20, w20, w7
    b       L_fop_fscale_prec_commit_ok

L_fop_fscale_prec_indef:
    mov     x19, #0xC000000000000000
    mov     w20, #0xffff
    mov     w15, #1
    b       L_fop_fscale_prec_commit

L_fop_fscale_prec_commit_ok:
    mov     w15, #0

L_fop_fscale_prec_commit:
    mov     x1, x19
    mov     w2, w20
    mov     w7, #0
    bl      L_k_ext80_to_f64_c1
    and     w4, w11, #7
    add     x9, x12, #{CTX_X87_STACK}
    str     x0, [x9, w4, uxtw #3]
    add     x9, x12, #{CTX_X87_PRECISE_SIGNIF}
    str     x19, [x9, w4, uxtw #3]
    add     x9, x12, #{CTX_X87_PRECISE_SIGNEXP}
    strh    w20, [x9, w4, uxtw #1]
    ldr     w3, [x12, #{CTX_X87_TOP}]
    mov     w5, #0x10000
    lsl     w5, w5, w4
    orr     w3, w3, w5
    str     w3, [x12, #{CTX_X87_TOP}]
    cbz     w15, L_fop_fscale_prec_ret
    ldrh    w5, [x12, #{CTX_FP_STATUS}]
    ldrh    w6, [x12, #{CTX_FP_CONTROL}]
    orr     w5, w5, #0x0001
    mov     w7, #0x477f
    and     w5, w5, w7
    orr     w5, w5, w4, lsl #11
    bic     w7, w5, w6
    tst     w7, #0x3f
    mov     w10, #0x8080
    orr     w10, w5, w10
    csel    w5, w10, w5, ne
    strh    w5, [x12, #{CTX_FP_STATUS}]

L_fop_fscale_prec_ret:
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

L_fop_fscale_st0_inf_nan:
    and     x15, x7, #0x000fffffffffffff
    and     x16, x8, #0x000fffffffffffff
    cbnz    x15, L_fop_fscale_st0_is_nan
    cmp     w11, #0x7ff
    b.ne    L_fop_fscale_done
    cbnz    x16, L_fop_fscale_st1_only_nan
    tbz     x8, #63, L_fop_fscale_done
    mov     x17, #0xfff8000000000000
    b       L_fop_fscale_set_ie_store

L_fop_fscale_st0_is_nan:
    cmp     w11, #0x7ff
    b.ne    L_fop_fscale_st0_only_nan
    cbz     x16, L_fop_fscale_st0_only_nan
    cmp     x15, x16
    csel    x17, x7, x8, hs
    orr     x17, x17, #0x0008000000000000
    tbz     x7, #51, L_fop_fscale_set_ie_store
    tbz     x8, #51, L_fop_fscale_set_ie_store
    str     x17, [x9, w4, uxtw #3]
    ret

L_fop_fscale_st0_only_nan:
    orr     x17, x7, #0x0008000000000000
    tbz     x7, #51, L_fop_fscale_set_ie_store
    str     x17, [x9, w4, uxtw #3]
    ret

L_fop_fscale_st1_inf_nan:
    and     x16, x8, #0x000fffffffffffff
    cbnz    x16, L_fop_fscale_st1_only_nan
    lsl     x15, x7, #1
    cbnz    x15, L_fop_fscale_st1_inf_finite
    tbnz    x8, #63, L_fop_fscale_done
    mov     x17, #0xfff8000000000000
    b       L_fop_fscale_set_ie_store

L_fop_fscale_st1_inf_finite:
    and     x12, x7, #0x8000000000000000
    tbnz    x8, #63, L_fop_fscale_zero
    b       L_fop_fscale_ovf

L_fop_fscale_st1_only_nan:
    orr     x17, x8, #0x0008000000000000
    tbz     x8, #51, L_fop_fscale_set_ie_store
    str     x17, [x9, w4, uxtw #3]
    ret

L_fop_fscale_set_ie_store:
    str     x17, [x9, w4, uxtw #3]
    ldrh    w5, [x0, #{CTX_FP_STATUS}]
    ldrh    w6, [x0, #{CTX_FP_CONTROL}]
    orr     w5, w5, #0x0001
    mov     w7, #0x477f
    and     w5, w5, w7
    orr     w5, w5, w4, lsl #11
    bic     w7, w5, w6
    tst     w7, #0x3f
    mov     w10, #0x8080
    orr     w10, w5, w10
    csel    w5, w10, w5, ne
    strh    w5, [x0, #{CTX_FP_STATUS}]
    ret
1:
    cmp     w11, #0x41e
    b.lo    2f
    tbnz    x8, #63, L_fop_fscale_zero
    b       L_fop_fscale_ovf
2:
    mov     w15, #0x433
    sub     w15, w15, w11
    and     x11, x8, #0x000fffffffffffff
    orr     x11, x11, #0x0010000000000000
    lsr     x11, x11, x15
    tst     x8, x8
    cneg    x11, x11, mi
    and     x15, x7, #0x000fffffffffffff
    cbnz    w10, 3f
    clz     x16, x15
    sub     x16, x16, #11
    lsl     x15, x15, x16
    and     x15, x15, #0x000fffffffffffff
    mov     x10, #1
    sub     x10, x10, x16
3:
    add     x10, x10, x11
    sub     x16, x10, #1
    cmp     x16, #0x7fd
    b.hi    L_fop_fscale_edge
    orr     x7, x12, x15
    orr     x7, x7, x10, lsl #52
    str     x7, [x9, w4, uxtw #3]
    ret

L_fop_fscale_edge:
    cmp     x10, #0x7ff
    b.ge    L_fop_fscale_ovf
    mov     x16, #1
    sub     x16, x16, x10
    cmp     x16, #53
    b.hi    L_fop_fscale_zero
    orr     x15, x15, #0x0010000000000000
    lsr     x7, x15, x16
    mov     x17, #64
    sub     x17, x17, x16
    lsl     x15, x15, x17
    mov     x17, #0x8000000000000000
    cmp     x15, x17
    b.lo    4f
    b.hi    5f
    and     x16, x7, #1
    add     x7, x7, x16
    b       4f
5:
    add     x7, x7, #1
4:
    orr     x7, x7, x12
    str     x7, [x9, w4, uxtw #3]
    ret

L_fop_fscale_ovf:
    mov     x16, #0x7ff0000000000000
    orr     x7, x12, x16
    str     x7, [x9, w4, uxtw #3]
    ret

L_fop_fscale_zero:
    str     x12, [x9, w4, uxtw #3]

L_fop_fscale_done:
    ret

L_fop_fxtract:
    ldr     w3, [x0, #{CTX_X87_TOP}]
    and     w4, w3, #7
    lsr     w5, w3, w4
    tbz     w5, #8, L_fop_fxtract_empty
    add     x9, x0, #{CTX_X87_STACK}
    ldr     x7, [x9, w4, uxtw #3]
    ubfx    x10, x7, #52, #11
    sub     w11, w10, #1
    cmp     w11, #0x7fe
    b.hs    L_fop_fxtract_special
    and     x8, x7, #0x800fffffffffffff
    orr     x8, x8, #0x3ff0000000000000
    sub     w10, w10, #0x3ff

L_fop_fxtract_i2f:
    cbz     w10, 1f
    mov     x12, #0
    cmp     w10, #0
    b.ge    2f
    neg     w10, w10
    mov     x12, #0x8000000000000000
2:
    clz     w15, w10
    mov     w16, #0x41e
    sub     w16, w16, w15
    uxtw    x11, w10
    add     w15, w15, #21
    lsl     x11, x11, x15
    and     x11, x11, #0x000fffffffffffff
    orr     x11, x11, x16, lsl #52
    orr     x11, x11, x12
    b       L_fop_fxtract_commit
1:
    mov     x11, #0
    b       L_fop_fxtract_commit

L_fop_fxtract_special:
    cbnz    w10, L_fop_fxtract_inf_nan
    and     x11, x7, #0x000fffffffffffff
    cbz     x11, L_fop_fxtract_zero
    clz     x15, x11
    sub     w15, w15, #11
    lsl     x8, x11, x15
    and     x8, x8, #0x000fffffffffffff
    and     x12, x7, #0x8000000000000000
    orr     x8, x8, x12
    orr     x8, x8, #0x3ff0000000000000
    mov     w10, #-1022
    sub     w10, w10, w15
    b       L_fop_fxtract_i2f

L_fop_fxtract_zero:
    mov     x8, x7
    mov     x11, #0xfff0000000000000
    mov     w12, #0x0004
    b       L_fop_fxtract_commit_exc

L_fop_fxtract_inf_nan:
    and     x11, x7, #0x000fffffffffffff
    cbnz    x11, L_fop_fxtract_nan
    mov     x8, x7
    mov     x11, #0x7ff0000000000000
    b       L_fop_fxtract_commit

L_fop_fxtract_nan:
    orr     x8, x7, #0x0008000000000000
    mov     x11, x8
    tbnz    x7, #51, L_fop_fxtract_commit
    mov     w12, #0x0001
    b       L_fop_fxtract_commit_exc

L_fop_fxtract_commit:
    str     x11, [x9, w4, uxtw #3]
    mov     w5, #0x10000
    lsl     w6, w5, w4
    bic     w3, w3, w6
    sub     w4, w4, #1
    and     w4, w4, #7
    str     x8, [x9, w4, uxtw #3]
    mov     w6, #0x0100
    lsl     w6, w6, w4
    orr     w3, w3, w6
    lsl     w6, w6, #8
    bic     w3, w3, w6
    bfi     w3, w4, #0, #8
    str     w3, [x0, #{CTX_X87_TOP}]
    ldrh    w5, [x0, #{CTX_FP_STATUS}]
    bfi     w5, w4, #11, #3
    strh    w5, [x0, #{CTX_FP_STATUS}]
    ret

L_fop_fxtract_commit_exc:
    ldrh    w5, [x0, #{CTX_FP_STATUS}]
    ldrh    w6, [x0, #{CTX_FP_CONTROL}]
    tst     w6, w12
    b.eq    L_fop_fxtract_unmasked_exc
    str     x11, [x9, w4, uxtw #3]
    mov     w5, #0x10000
    lsl     w6, w5, w4
    bic     w3, w3, w6
    sub     w4, w4, #1
    and     w4, w4, #7
    str     x8, [x9, w4, uxtw #3]
    mov     w6, #0x0100
    lsl     w6, w6, w4
    orr     w3, w3, w6
    lsl     w6, w6, #8
    bic     w3, w3, w6
    bfi     w3, w4, #0, #8
    str     w3, [x0, #{CTX_X87_TOP}]
    ldrh    w5, [x0, #{CTX_FP_STATUS}]
    ldrh    w6, [x0, #{CTX_FP_CONTROL}]
    orr     w5, w5, w12
    mov     w7, #0x477f
    and     w5, w5, w7
    orr     w5, w5, w4, lsl #11
    bic     w7, w5, w6
    tst     w7, #0x3f
    mov     w10, #0x8080
    orr     w10, w5, w10
    csel    w5, w10, w5, ne
    strh    w5, [x0, #{CTX_FP_STATUS}]
    ret

L_fop_fxtract_unmasked_exc:
    orr     w5, w5, w12
    mov     w7, #0x477f
    and     w5, w5, w7
    orr     w5, w5, w4, lsl #11
    mov     w10, #0x8080
    orr     w5, w5, w10
    strh    w5, [x0, #{CTX_FP_STATUS}]
    ret

L_fop_fxtract_empty:
    mov     x8, #0xfff8000000000000
    add     x9, x0, #{CTX_X87_STACK}
    str     x8, [x9, w4, uxtw #3]
    mov     w6, #0x0100
    lsl     w6, w6, w4
    orr     w3, w3, w6
    lsl     w6, w6, #8
    bic     w3, w3, w6
    sub     w4, w4, #1
    and     w4, w4, #7
    str     x8, [x9, w4, uxtw #3]
    mov     w6, #0x0100
    lsl     w6, w6, w4
    orr     w3, w3, w6
    lsl     w6, w6, #8
    bic     w3, w3, w6
    bfi     w3, w4, #0, #8
    str     w3, [x0, #{CTX_X87_TOP}]
    ldrh    w5, [x0, #{CTX_FP_CONTROL}]
    ldrh    w6, [x0, #{CTX_FP_STATUS}]
    mov     w7, #0x0041
    orr     w6, w6, w7
    mov     w7, #0x457f
    and     w6, w6, w7
    orr     w6, w6, w4, lsl #11
    bic     w7, w6, w5
    tst     w7, #0x3f
    mov     w10, #0x8080
    orr     w10, w6, w10
    csel    w6, w10, w6, ne
    strh    w6, [x0, #{CTX_FP_STATUS}]
    ret

// ----------------------------------------------------------------------------
// 26: FSQRT_SOFT
// ----------------------------------------------------------------------------
L_fop_fsqrt:
    ldr     w3, [x0, #{CTX_X87_TOP}]
    and     w4, w3, #7                      // top
    lsr     w5, w3, w4
    tbz     w5, #8, L_fop_invalid_st0

    stp     x19, x20, [sp, #-32]!
    str     x30, [sp, #16]
    mov     x19, x0                         // x19 = ctx

    ldrh    w2, [x19, #{CTX_FP_CONTROL}]
    DECODE_FCW_RM w2, w7, w16
    DECODE_FCW_PREC w2, w8, w16

    tbz     w5, #16, 1f
    // Precise ST(0) input
    add     x9, x19, #{CTX_X87_PRECISE_SIGNIF}
    ldr     x1, [x9, w4, uxtw #3]
    add     x9, x19, #{CTX_X87_PRECISE_SIGNEXP}
    ldrh    w2, [x9, w4, uxtw #1]
    and     w9, w2, #0x7fff
    cmp     w9, #0
    ccmp    x1, #0, #4, eq
    cset    w20, ne                         // w20 = denorm (sNaN_f64 = 0)
    b       2f
1:
    // f64 ST(0) input
    add     x9, x19, #{CTX_X87_STACK}
    ldr     x1, [x9, w4, uxtw #3]
    bl      L_k_f64_to_ext80                // x1=signif, w2=signexp, w6=sNaN_inv, w5=denorm
    orr     w20, w5, w6, lsl #8
2:
    bl      L_k_sqrt_ext80_c1               // x1=psig, w2=pse, w3=flags, w4=c1 (w7=rm kept)
    orr     w3, w3, w20, lsr #8             // merge f64 sNaN flag if any
    and     w5, w20, #0xff                  // denorm
    mov     x9, x1                          // save psig in x9 (preserved by L_k_ext80_to_f64_c1!)
    orr     w10, w2, w3, lsl #16            // [15:0]=pse, [23:16]=flags
    orr     w10, w10, w4, lsl #24           // [31:24]=c1
    mov     w11, w5                         // save denorm in w11 (preserved!)
    bl      L_k_ext80_to_f64_c1             // x0 = f64_bits

    ldr     w3, [x19, #{CTX_X87_TOP}]
    and     w4, w3, #7
    movz    w5, #0x0100
    movk    w5, #0x0001, lsl #16
    lsl     w5, w5, w4
    orr     w3, w3, w5                      // ensure tag + precise_valid set
    str     w3, [x19, #{CTX_X87_TOP}]

    add     x6, x19, #{CTX_X87_STACK}
    str     x0, [x6, w4, uxtw #3]
    add     x6, x19, #{CTX_X87_PRECISE_SIGNIF}
    str     x9, [x6, w4, uxtw #3]
    add     x6, x19, #{CTX_X87_PRECISE_SIGNEXP}
    strh    w10, [x6, w4, uxtw #1]

    ubfx    w1, w10, #16, #8                // flags
    lsr     w2, w10, #24                    // c1
    ldrh    w6, [x19, #{CTX_FP_CONTROL}]
    APPLY_X87_SF_STATUS x19, w1, w2, w11, w6, w4, w7, w8, w16

    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// ----------------------------------------------------------------------------
// 27: FRNDINT_SOFT (zero-stack on f64 ST(0)!)
// ----------------------------------------------------------------------------
L_fop_frndint:
    ldr     w3, [x0, #{CTX_X87_TOP}]
    and     w4, w3, #7
    lsr     w5, w3, w4
    tbz     w5, #8, L_fop_invalid_st0
    tbnz    w5, #16, L_fop_frndint_ext80

    // Fast zero-stack f64 ST(0) path
    mov     x12, x0
    mov     w11, w4                         // save top in w11 (preserved by L_k_frndint_f64_c1!)
    mov     x15, x30
    ldrh    w6, [x12, #{CTX_FP_CONTROL}]
    DECODE_FCW_RM w6, w7, w16
    add     x9, x12, #{CTX_X87_STACK}
    ldr     x1, [x9, w11, uxtw #3]
    bl      L_k_frndint_f64_c1              // x0=val, w1=flags, w2=c1, w3=denorm

    add     x9, x12, #{CTX_X87_STACK}
    str     x0, [x9, w11, uxtw #3]
    ldrh    w6, [x12, #{CTX_FP_CONTROL}]
    APPLY_X87_SF_STATUS x12, w1, w2, w3, w6, w11, w7, w8, w16
    ret     x15

L_fop_frndint_ext80:
    mov     x12, x0
    mov     x15, x30
    ldrh    w6, [x12, #{CTX_FP_CONTROL}]
    DECODE_FCW_RM w6, w7, w16
    add     x9, x12, #{CTX_X87_PRECISE_SIGNIF}
    ldr     x1, [x9, w4, uxtw #3]
    add     x9, x12, #{CTX_X87_PRECISE_SIGNEXP}
    ldrh    w2, [x9, w4, uxtw #1]
    and     w9, w2, #0x7fff
    cmp     w9, #0
    ccmp    x1, #0, #4, eq
    cset    w9, ne
    orr     x12, x12, x9                    // stash denorm in aligned bit 0 of x12
    bl      L_k_rint_ext80_c1               // x1=psig, w2=pse, w3=flags, w4=c1
    and     w11, w12, #1
    bic     x12, x12, #1
    mov     x9, x1
    orr     w10, w2, w3, lsl #16
    orr     w10, w10, w4, lsl #24
    bl      L_k_ext80_to_f64_c1             // x0 = f64_bits

    ldr     w3, [x12, #{CTX_X87_TOP}]
    and     w4, w3, #7
    add     x6, x12, #{CTX_X87_STACK}
    str     x0, [x6, w4, uxtw #3]
    add     x6, x12, #{CTX_X87_PRECISE_SIGNIF}
    str     x9, [x6, w4, uxtw #3]
    add     x6, x12, #{CTX_X87_PRECISE_SIGNEXP}
    strh    w10, [x6, w4, uxtw #1]

    ubfx    w1, w10, #16, #8
    lsr     w2, w10, #24
    ldrh    w6, [x12, #{CTX_FP_CONTROL}]
    APPLY_X87_SF_STATUS x12, w1, w2, w11, w6, w4, w7, w8, w16
    ret     x15

// ----------------------------------------------------------------------------
// 28: FIST_STORE_SOFT (zero-stack!)
// ----------------------------------------------------------------------------
L_fop_fist_store:
    ldr     w3, [x0, #{CTX_X87_TOP}]
    and     w4, w3, #7                      // top
    lsr     w5, w3, w4
    tbz     w5, #8, L_fop_fist_empty

    mov     x12, x0                         // x12 = ctx
    mov     x15, x30                        // x15 = lr
    ldrh    w6, [x12, #{CTX_FP_CONTROL}]
    DECODE_FCW_RM w6, w7, w16
    ldr     x8, [x12, #{CTX_EXIT_ARG1}]     // store_arg
    ubfx    w9, w8, #9, #1                  // trunc (0 or 1)
    cmp     w9, #0
    mov     w16, #SF_ROUND_MINMAG
    csel    w7, w16, w7, ne                 // effective_rm

    tbz     w5, #16, 1f
    add     x10, x12, #{CTX_X87_PRECISE_SIGNIF}
    ldr     x1, [x10, w4, uxtw #3]
    add     x10, x12, #{CTX_X87_PRECISE_SIGNEXP}
    ldrh    w2, [x10, w4, uxtw #1]
    and     w10, w2, #0x7fff
    cmp     w10, #0
    ccmp    x1, #0, #4, eq
    cset    w10, ne
    orr     x12, x12, x10                   // stash denorm in bit 0 of x12
    and     w4, w8, #0xff                   // width
    mov     w5, w9                          // trunc
    b       2f
1:
    add     x10, x12, #{CTX_X87_STACK}
    ldr     x1, [x10, w4, uxtw #3]
    ubfx    x6, x1, #52, #11
    sub     w16, w6, #1
    cmp     w16, #0x7fe
    b.hs    11f
    lsr     x2, x1, #48
    and     w2, w2, #0x8000
    add     w6, w6, #0x3000
    add     w6, w6, #0xc00
    orr     w2, w2, w6
    orr     x1, x1, #0x0010000000000000
    lsl     x1, x1, #11
    and     w4, w8, #0xff
    mov     w5, w9
    b       2f
11:
    bl      L_k_f64_to_ext80
    orr     x12, x12, x5
    and     w4, w8, #0xff
    ubfx    w5, w8, #9, #1
2:
    bl      L_k_fist_ext80_c1               // x0=val, w1=flags, w2=c1
    and     w11, w12, #1                    // denorm
    bic     x12, x12, #1                    // ctx

    ldr     x8, [x12, #{CTX_EXIT_ARG0}]     // addr
    ldr     x9, [x12, #{CTX_EXIT_ARG1}]     // store_arg
    and     w4, w9, #0xff                   // width
    cmp     w4, #8
    b.eq    3f
    cmp     w4, #2
    b.eq    4f
    str     w0, [x8]
    b       5f
3:
    str     x0, [x8]
    b       5f
4:
    strh    w0, [x8]
5:
    ldr     w3, [x12, #{CTX_X87_TOP}]
    and     w4, w3, #7
    ldrh    w6, [x12, #{CTX_FP_CONTROL}]
    APPLY_X87_SF_STATUS x12, w1, w2, w11, w6, w4, w7, w8, w16
    tbz     w9, #8, 6f                      // POP bit (1 << 8)
    FAST_POP_ST0 x12, w3, w4, w7, w8
6:
    ret     x15

L_fop_fist_empty:
    // Empty ST(0): raise IE|SF, clear C1, write indefinite, pop if POP
    ldr     x8, [x0, #{CTX_EXIT_ARG0}]
    ldr     x9, [x0, #{CTX_EXIT_ARG1}]
    and     w5, w9, #0xff
    cmp     w5, #8
    b.eq    1f
    cmp     w5, #2
    b.eq    2f
    mov     w6, #0x80000000
    str     w6, [x8]
    b       3f
1:
    mov     x6, #0x8000000000000000
    str     x6, [x8]
    b       3f
2:
    mov     w6, #0x8000
    strh    w6, [x8]
3:
    ldrh    w5, [x0, #{CTX_FP_CONTROL}]
    ldrh    w6, [x0, #{CTX_FP_STATUS}]
    mov     w7, #0x0041
    orr     w6, w6, w7
    mov     w7, #0x457f
    and     w6, w6, w7
    orr     w6, w6, w4, lsl #11
    bic     w7, w6, w5
    tst     w7, #0x3f
    mov     w10, #0x8080
    orr     w10, w6, w10
    csel    w6, w10, w6, ne
    strh    w6, [x0, #{CTX_FP_STATUS}]
    tbz     w9, #8, 4f
    FAST_POP_ST0 x0, w3, w4, w7, w10
4:
    ret

// ----------------------------------------------------------------------------
// 29 & 30: FST_STORE_M64_SOFT (29) / FSTP_STORE_M64_SOFT (30) (zero-stack!)
// ----------------------------------------------------------------------------
L_fop_fst_m64:
    ldr     w3, [x0, #{CTX_X87_TOP}]
    and     w4, w3, #7
    lsr     w5, w3, w4
    tbz     w5, #8, L_fop_fst_m64_empty
    tbnz    w5, #16, L_fop_fst_m64_precise

    ldr     x8, [x0, #{CTX_EXIT_ARG0}]
    add     x9, x0, #{CTX_X87_STACK}
    ldr     x6, [x9, w4, uxtw #3]
    str     x6, [x8]
    ldrh    w6, [x0, #{CTX_FP_STATUS}]
    bic     w6, w6, #0x0200                 // clear C1
    strh    w6, [x0, #{CTX_FP_STATUS}]
    cmp     x1, #30
    b.ne    1f
    FAST_POP_ST0 x0, w3, w4, w7, w8
1:
    ret

L_fop_fst_m64_precise:
    mov     x12, x0
    cmp     x1, #30
    cset    w9, eq
    orr     x12, x12, x9                    // stash is_pop in aligned bit 0 of x12
    mov     x15, x30
    ldrh    w6, [x0, #{CTX_FP_CONTROL}]
    DECODE_FCW_RM w6, w7, w16
    add     x9, x0, #{CTX_X87_PRECISE_SIGNIF}
    ldr     x1, [x9, w4, uxtw #3]
    add     x9, x0, #{CTX_X87_PRECISE_SIGNEXP}
    ldrh    w2, [x9, w4, uxtw #1]
    bl      L_k_ext80_to_f64_c1             // x0=f64_bits, w1=flags, w2=c1

    and     w9, w12, #1                     // is_pop
    bic     x12, x12, #1                    // ctx
    ldr     x8, [x12, #{CTX_EXIT_ARG0}]
    str     x0, [x8]
    ldr     w3, [x12, #{CTX_X87_TOP}]
    and     w4, w3, #7
    ldrh    w6, [x12, #{CTX_FP_CONTROL}]
    APPLY_X87_SF_STATUS x12, w1, w2, wzr, w6, w4, w7, w8, w16
    cbz     w9, 2f
    FAST_POP_ST0 x12, w3, w4, w7, w8
2:
    ret     x15

L_fop_fst_m64_empty:
    ldr     x8, [x0, #{CTX_EXIT_ARG0}]
    mov     x6, #0xfff8000000000000
    str     x6, [x8]
    ldrh    w5, [x0, #{CTX_FP_CONTROL}]
    ldrh    w6, [x0, #{CTX_FP_STATUS}]
    mov     w7, #0x0041
    orr     w6, w6, w7
    mov     w7, #0x457f
    and     w6, w6, w7
    orr     w6, w6, w4, lsl #11
    bic     w7, w6, w5
    tst     w7, #0x3f
    mov     w10, #0x8080
    orr     w10, w6, w10
    csel    w6, w10, w6, ne
    strh    w6, [x0, #{CTX_FP_STATUS}]
    cmp     x1, #30
    b.ne    3f
    FAST_POP_ST0 x0, w3, w4, w7, w10
3:
    ret

// ----------------------------------------------------------------------------
// 35: FILD_M64_SOFT (zero-stack!)
// ----------------------------------------------------------------------------
L_fop_fild_m64:
    ldr     w3, [x0, #{CTX_X87_TOP}]
    sub     w4, w3, #1
    and     w4, w4, #7                      // next
    lsr     w5, w3, w4
    tbnz    w5, #8, L_fop_fild_overflow

    mov     x12, x0
    mov     x15, x30
    ldr     x1, [x12, #{CTX_EXIT_ARG0}]
    ldrh    w6, [x12, #{CTX_FP_CONTROL}]
    DECODE_FCW_RM w6, w7, w16
    bl      L_k_i64_to_ext80_f64            // x0=f64_bits, x1=signif, w2=signexp

    ldr     w3, [x12, #{CTX_X87_TOP}]
    sub     w4, w3, #1
    and     w4, w4, #7
    movz    w5, #0x0100
    movk    w5, #0x0001, lsl #16
    lsl     w5, w5, w4
    bfi     w3, w4, #0, #8
    orr     w3, w3, w5
    str     w3, [x12, #{CTX_X87_TOP}]

    add     x9, x12, #{CTX_X87_STACK}
    str     x0, [x9, w4, uxtw #3]
    add     x9, x12, #{CTX_X87_PRECISE_SIGNIF}
    str     x1, [x9, w4, uxtw #3]
    add     x9, x12, #{CTX_X87_PRECISE_SIGNEXP}
    strh    w2, [x9, w4, uxtw #1]

    ldrh    w5, [x12, #{CTX_FP_STATUS}]
    mov     w7, #0xc5ff
    and     w5, w5, w7
    orr     w5, w5, w4, lsl #11
    strh    w5, [x12, #{CTX_FP_STATUS}]
    ret     x15

L_fop_fild_overflow:
    // Stack overflow on push: set top=next, tag|=1<<next, precise_valid&=!(1<<next), IE|SF|C1, indefinite
    mov     w6, #0x0100
    lsl     w6, w6, w4
    orr     w3, w3, w6
    lsl     w6, w6, #8
    bic     w3, w3, w6
    bfi     w3, w4, #0, #8
    str     w3, [x0, #{CTX_X87_TOP}]
    add     x9, x0, #{CTX_X87_STACK}
    mov     x6, #0xfff8000000000000
    str     x6, [x9, w4, uxtw #3]
    ldrh    w5, [x0, #{CTX_FP_CONTROL}]
    ldrh    w6, [x0, #{CTX_FP_STATUS}]
    mov     w7, #0x457f
    and     w6, w6, w7
    mov     w7, #0x0241                     // IE(0x1) | SF(0x40) | C1(0x200)
    orr     w6, w6, w7
    orr     w6, w6, w4, lsl #11
    bic     w7, w6, w5
    tst     w7, #0x3f
    mov     w10, #0x8080
    orr     w10, w6, w10
    csel    w6, w10, w6, ne
    strh    w6, [x0, #{CTX_FP_STATUS}]
    ret

// ----------------------------------------------------------------------------
// 36 & 37: FST_STORE_M32_SOFT (36) / FSTP_STORE_M32_SOFT (37) (zero-stack!)
// ----------------------------------------------------------------------------
L_fop_fst_m32:
    ldr     w3, [x0, #{CTX_X87_TOP}]
    and     w4, w3, #7
    lsr     w5, w3, w4
    tbz     w5, #8, L_fop_fst_m32_empty

    mov     x12, x0
    cmp     x1, #37
    cset    w10, eq
    orr     x12, x12, x10                   // stash is_pop in bit 0 of x12
    mov     x15, x30
    ldrh    w6, [x0, #{CTX_FP_CONTROL}]
    DECODE_FCW_RM w6, w7, w16

    tbz     w5, #16, 1f
    add     x9, x0, #{CTX_X87_PRECISE_SIGNIF}
    ldr     x1, [x9, w4, uxtw #3]
    add     x9, x0, #{CTX_X87_PRECISE_SIGNEXP}
    ldrh    w2, [x9, w4, uxtw #1]
    and     w9, w2, #0x7fff
    cmp     w9, #0
    ccmp    x1, #0, #4, eq
    cset    w11, ne                         // w11 = denorm (preserved!)
    b       2f
1:
    add     x9, x0, #{CTX_X87_STACK}
    ldr     x1, [x9, w4, uxtw #3]
    ubfx    x6, x1, #52, #11
    sub     w16, w6, #1
    cmp     w16, #0x7fe
    b.hs    11f
    lsr     x2, x1, #48
    and     w2, w2, #0x8000
    add     w6, w6, #0x3000
    add     w6, w6, #0xc00
    orr     w2, w2, w6
    orr     x1, x1, #0x0010000000000000
    lsl     x1, x1, #11
    mov     w11, #0
    b       2f
11:
    bl      L_k_f64_to_ext80
    mov     w11, w5
2:
    bl      L_k_ext80_to_f32_c1             // x0=f32_bits, w1=flags, w2=c1
    and     w10, w12, #1                    // is_pop
    bic     x12, x12, #1                    // ctx
    ldr     x8, [x12, #{CTX_EXIT_ARG0}]
    str     w0, [x8]
    ldr     w3, [x12, #{CTX_X87_TOP}]
    and     w4, w3, #7
    ldrh    w6, [x12, #{CTX_FP_CONTROL}]
    APPLY_X87_SF_STATUS x12, w1, w2, w11, w6, w4, w7, w8, w16
    cbz     w10, 3f
    FAST_POP_ST0 x12, w3, w4, w7, w8
3:
    ret     x15

L_fop_fst_m32_empty:
    ldr     x8, [x0, #{CTX_EXIT_ARG0}]
    mov     w6, #0xffc00000
    str     w6, [x8]
    ldrh    w5, [x0, #{CTX_FP_CONTROL}]
    ldrh    w6, [x0, #{CTX_FP_STATUS}]
    mov     w7, #0x0041
    orr     w6, w6, w7
    mov     w7, #0x457f
    and     w6, w6, w7
    orr     w6, w6, w4, lsl #11
    bic     w7, w6, w5
    tst     w7, #0x3f
    mov     w10, #0x8080
    orr     w10, w6, w10
    csel    w6, w10, w6, ne
    strh    w6, [x0, #{CTX_FP_STATUS}]
    cmp     x1, #37
    b.ne    4f
    FAST_POP_ST0 x0, w3, w4, w7, w10
4:
    ret

// ----------------------------------------------------------------------------
// 41 & 42: PRECISE_COPY (41) / PRECISE_SWAP (42) (zero-stack leaves!)
// ----------------------------------------------------------------------------
L_fop_precise_copy:
    ldr     x2, [x0, #{CTX_EXIT_ARG1}]
    ldr     w3, [x0, #{CTX_X87_TOP}]
    and     w4, w3, #7
    add     w5, w4, w2                      // top + src_i
    and     w5, w5, #7                      // src
    lsr     w6, w2, #8
    add     w6, w4, w6                      // top + dst_i
    and     w6, w6, #7                      // dst
    cmp     w5, w6
    b.eq    1f
    mov     w7, #0x10000
    lsl     w8, w7, w6
    bic     w3, w3, w8                      // clear precise_valid[dst]
    lsl     w9, w7, w5
    tst     w3, w9
    b.eq    2f
    orr     w3, w3, w8
    add     x10, x0, #{CTX_X87_PRECISE_SIGNIF}
    ldr     x11, [x10, w5, uxtw #3]
    str     x11, [x10, w6, uxtw #3]
    add     x10, x0, #{CTX_X87_PRECISE_SIGNEXP}
    ldrh    w11, [x10, w5, uxtw #1]
    strh    w11, [x10, w6, uxtw #1]
2:
    str     w3, [x0, #{CTX_X87_TOP}]
1:
    ret

L_fop_precise_swap:
    ldr     x2, [x0, #{CTX_EXIT_ARG1}]
    ldr     w3, [x0, #{CTX_X87_TOP}]
    and     w4, w3, #7
    add     w5, w4, w2
    and     w5, w5, #7                      // lhs
    lsr     w6, w2, #8
    add     w6, w4, w6
    and     w6, w6, #7                      // rhs
    cmp     w5, w6
    b.eq    1f
    lsr     w7, w3, #16                     // precise_valid byte
    lsr     w8, w7, w5
    and     w8, w8, #1                      // lhs_valid
    lsr     w9, w7, w6
    and     w9, w9, #1                      // rhs_valid
    mov     w10, #1
    lsl     w11, w10, w5
    lsl     w12, w10, w6
    bic     w7, w7, w11
    bic     w7, w7, w12
    lsl     w8, w8, w6                      // old lhs_valid -> rhs
    lsl     w9, w9, w5                      // old rhs_valid -> lhs
    orr     w7, w7, w8
    orr     w7, w7, w9
    bfi     w3, w7, #16, #8
    str     w3, [x0, #{CTX_X87_TOP}]

    add     x10, x0, #{CTX_X87_PRECISE_SIGNIF}
    ldr     x11, [x10, w5, uxtw #3]
    ldr     x12, [x10, w6, uxtw #3]
    str     x12, [x10, w5, uxtw #3]
    str     x11, [x10, w6, uxtw #3]

    add     x10, x0, #{CTX_X87_PRECISE_SIGNEXP}
    ldrh    w11, [x10, w5, uxtw #1]
    ldrh    w12, [x10, w6, uxtw #1]
    strh    w12, [x10, w5, uxtw #1]
    strh    w11, [x10, w6, uxtw #1]
1:
    ret

// Shared empty ST(0) fault handler for unary in-place ops (FSQRT / FRNDINT)
L_fop_invalid_st0:
    mov     w6, #0x0100
    lsl     w6, w6, w4
    orr     w3, w3, w6                      // tag |= 1 << top
    lsl     w6, w6, #8
    bic     w3, w3, w6                      // precise_valid &= !(1 << top)
    str     w3, [x0, #{CTX_X87_TOP}]
    add     x9, x0, #{CTX_X87_STACK}
    mov     x6, #0xfff8000000000000
    str     x6, [x9, w4, uxtw #3]
    ldrh    w5, [x0, #{CTX_FP_CONTROL}]
    ldrh    w6, [x0, #{CTX_FP_STATUS}]
    mov     w7, #0x0041                     // IE | SF
    orr     w6, w6, w7
    mov     w7, #0x457f
    and     w6, w6, w7
    orr     w6, w6, w4, lsl #11
    bic     w7, w6, w5
    tst     w7, #0x3f
    mov     w10, #0x8080
    orr     w10, w6, w10
    csel    w6, w10, w6, ne
    strh    w6, [x0, #{CTX_FP_STATUS}]
    ret
SYM_END cross86_x87_fast_op
PUB_SYM_END cross86_x87_op


// ============================================================================
// Direct `JIT_ABI`-Native Entry Point: cross86_x87_jit_fast_op
//
// Entry ABI (all cross86 AArch64 & ARM64EC JIT_ABIs):
//   - x28 = *mut GuestContext (JIT_ABI.context)
//   - w16 = x87_sub opcode
//   - x30 = return address into translated code
//   - x16 and x30 are caller-saved at the call site; ALL other GPRs
//     (x0..x15, x17..x29), v0..v31, NZCV, FPCR, and FPSR are preserved!
// ============================================================================
SYM_BEGIN cross86_x87_jit_fast_op
    // Tier-1 Light Frame (64B = 4 stp): saves x0..x5 + NZCV + jit_lr(x30)
    stp     x0, x1, [sp, #-64]!
    stp     x2, x3, [sp, #16]
    stp     x4, x5, [sp, #32]
    mrs     x0, nzcv
    stp     x0, x30, [sp, #48]

    cmp     w16, #28
    b.eq    L_jit_fop_fist
    cmp     w16, #27
    b.eq    L_jit_fop_frndint
    sub     w0, w16, #29
    cmp     w0, #1
    b.ls    L_jit_fop_fst_m64
    sub     w0, w16, #36
    cmp     w0, #1
    b.ls    L_jit_fop_fst_m32
    cmp     w16, #25
    b.eq    L_jit_fop_fldcw
    b       L_jit_fop_tier2

L_jit_fop_fldcw:
    ldrh    w0, [x28, #{CTX_EXIT_ARG0}]
    mov     w1, #0x1f7f
    and     w0, w0, w1
    orr     w0, w0, #0x0040
    strh    w0, [x28, #{CTX_FP_CONTROL}]
    ldrb    w2, [x28, #{CTX_X87_TOP}]
    and     w2, w2, #7
    ldrh    w3, [x28, #{CTX_FP_STATUS}]
    mov     w4, #0x477f
    and     w3, w3, w4
    orr     w3, w3, w2, lsl #11
    bic     w4, w3, w0
    tst     w4, #0x3f
    mov     w5, #0x8080
    orr     w5, w3, w5
    csel    w3, w5, w3, ne
    strh    w3, [x28, #{CTX_FP_STATUS}]
    b       L_jit_fop_epilogue

L_jit_fop_fist:
    ldr     w0, [x28, #{CTX_X87_TOP}]
    and     w2, w0, #7
    lsr     w3, w0, w2
    tbz     w3, #8, L_jit_fop_tier2
    tbnz    w3, #16, L_jit_fop_tier2
    add     x3, x28, #{CTX_X87_STACK}
    ldr     x1, [x3, w2, uxtw #3]
    ldr     x0, [x28, #{CTX_EXIT_ARG1}]
    ldrh    w3, [x28, #{CTX_FP_CONTROL}]
    DECODE_FCW_RM w3, w4, w5
    tbz     w0, #9, 1f
    mov     w4, #SF_ROUND_MINMAG
1:
    lsl     x5, x1, #1
    cbz     x5, L_jit_fist_zero
    lsr     x5, x5, #53
    cbz     w5, L_jit_fop_tier2
    subs    w30, w5, #0x3ff
    b.lt    L_jit_fist_lt1
    and     w3, w0, #0xff
    mov     w5, #29
    cmp     w3, #4
    b.eq    2f
    mov     w5, #13
    cmp     w3, #2
    mov     w3, #51
    csel    w5, w5, w3, eq
2:
    cmp     w30, w5
    b.hi    L_jit_fop_tier2
    mov     w5, #52
    sub     w5, w5, w30
    and     x3, x1, #0x000fffffffffffff
    orr     x3, x3, #0x0010000000000000
    mov     w30, #64
    sub     w30, w30, w5
    lsl     x30, x3, x30
    lsr     x3, x3, x5
    cbz     x30, L_jit_fist_exact
    cbnz    w4, 3f
    mov     x5, #0x8000000000000000
    cmp     x30, x5
    b.ne    4f
    and     w4, w3, #1
    b       5f
4:
    cset    w4, hi
    b       5f
3:
    lsr     x5, x1, #63
    mov     w30, #3
    sub     w30, w30, w5
    cmp     w4, w30
    cset    w4, eq
5:
    add     x3, x3, x4
    mov     w5, w4
    mov     w4, #SF_FLAG_INEXACT
    b       L_jit_fist_sign_store

L_jit_fist_lt1:
    cbnz    w4, 6f
    mov     w3, #0x3fe
    cmp     w5, w3
    b.ne    7f
    tst     x1, #0x000fffffffffffff
    cset    w4, ne
    b       8f
7:
    mov     w4, #0
    b       8f
6:
    lsr     x5, x1, #63
    mov     w30, #3
    sub     w30, w30, w5
    cmp     w4, w30
    cset    w4, eq
8:
    uxtw    x3, w4
    mov     w5, w4
    mov     w4, #SF_FLAG_INEXACT
    b       L_jit_fist_sign_store

L_jit_fist_zero:
    mov     x3, #0

L_jit_fist_exact:
    mov     w4, #0
    mov     w5, #0

L_jit_fist_sign_store:
    tst     x1, x1
    cneg    x3, x3, mi
    ldr     x1, [x28, #{CTX_EXIT_ARG0}]
    and     w30, w0, #0xff
    cmp     w30, #4
    b.ne    9f
    str     w3, [x1]
    b       10f
9:
    cmp     w30, #8
    b.eq    11f
    strh    w3, [x1]
    b       10f
11:
    str     x3, [x1]
10:
    ldrh    w3, [x28, #{CTX_FP_CONTROL}]
    APPLY_X87_SF_STATUS x28, w4, w5, wzr, w3, w2, w1, w16, w30
    tbz     w0, #8, L_jit_fop_epilogue
    ldr     w0, [x28, #{CTX_X87_TOP}]
    FAST_POP_ST0 x28, w0, w2, w3, w4
    b       L_jit_fop_epilogue

L_jit_fop_fst_m32:
    ldr     w0, [x28, #{CTX_X87_TOP}]
    and     w2, w0, #7
    lsr     w3, w0, w2
    tbz     w3, #8, L_jit_fop_tier2
    tbnz    w3, #16, L_jit_fop_tier2
    ldrh    w3, [x28, #{CTX_FP_CONTROL}]
    tst     w3, #0x0c00
    b.ne    L_jit_fop_tier2
    add     x4, x28, #{CTX_X87_STACK}
    ldr     x1, [x4, w2, uxtw #3]
    lsl     x4, x1, #1
    cbz     x4, L_jit_fst_m32_zero
    lsr     x4, x4, #53
    sub     w5, w4, #0x381
    cmp     w5, #0xfc
    b.hi    L_jit_fop_tier2
    lsr     x4, x1, #29
    mov     w0, #0x40000000
    add     w4, w4, w0
    lsr     x5, x1, #63
    bfi     w4, w5, #31, #1
    and     w5, w1, #0x1fffffff
    cbz     w5, L_jit_fst_m32_exact
    and     w0, w4, #1
    add     w5, w5, w0
    movz    w0, #0xffff
    movk    w0, #0x0fff, lsl #16
    add     w5, w5, w0
    lsr     w5, w5, #29
    add     w4, w4, w5
    mov     w1, #SF_FLAG_INEXACT
    b       L_jit_fst_m32_store

L_jit_fst_m32_zero:
    lsr     x4, x1, #32

L_jit_fst_m32_exact:
    mov     w1, #0
    mov     w5, #0

L_jit_fst_m32_store:
    ldr     x0, [x28, #{CTX_EXIT_ARG0}]
    str     w4, [x0]
    APPLY_X87_SF_STATUS x28, w1, w5, wzr, w3, w2, w0, w4, w30
    cmp     w16, #37
    b.ne    L_jit_fop_epilogue
    ldr     w0, [x28, #{CTX_X87_TOP}]
    FAST_POP_ST0 x28, w0, w2, w3, w4
    b       L_jit_fop_epilogue

// Tier-1 inline f64 FRNDINT (zero extra register spills, zero bl!)
L_jit_fop_frndint:
    ldr     w0, [x28, #{CTX_X87_TOP}]
    and     w2, w0, #7
    lsr     w3, w0, w2
    tbz     w3, #8, L_jit_fop_tier2
    tbnz    w3, #16, L_jit_fop_tier2

    add     x3, x28, #{CTX_X87_STACK}
    ldr     x1, [x3, w2, uxtw #3]
    ldrh    w3, [x28, #{CTX_FP_CONTROL}]
    DECODE_FCW_RM w3, w4, w5                // w4 = rm

    ubfx    x3, x1, #52, #11                // w3 = exp64
    mov     w5, #0x433
    subs    w5, w5, w3                      // w5 = shift = 0x433 - exp64
    b.le    L_jit_frndint_ge2p52
    cmp     w5, #52
    b.hi    L_jit_fop_tier2                 // |x| < 1.0 (incl subnormal/zero) -> Tier-2

    mov     x3, #1
    lsl     x3, x3, x5                      // ulp
    sub     x5, x3, #1                      // mask
    ands    x16, x1, x5                     // roundBits
    b.eq    L_jit_frndint_exact

    bic     x5, x1, x5                      // trunc_bits
    cbnz    w4, 1f
    lsr     x30, x3, #1
    cmp     x16, x30
    b.ne    2f
    tst     x5, x3
    cset    w4, ne
    b       3f
2:
    cset    w4, hi
    b       3f
1:
    lsr     x30, x1, #63
    mov     w16, #3
    sub     w16, w16, w30
    cmp     w4, w16
    cset    w4, eq
3:
    add     x1, x5, x3
    cmp     w4, #0
    csel    x1, x1, x5, ne
    add     x3, x28, #{CTX_X87_STACK}
    str     x1, [x3, w2, uxtw #3]
    mov     w1, #SF_FLAG_INEXACT
    ldrh    w3, [x28, #{CTX_FP_CONTROL}]
    APPLY_X87_SF_STATUS x28, w1, w4, wzr, w3, w2, w5, w16, w30
    b       L_jit_fop_epilogue

L_jit_frndint_ge2p52:
    mov     w5, #0x7ff
    cmp     w3, w5
    b.eq    L_jit_fop_tier2                 // Inf/NaN -> Tier-2
L_jit_frndint_exact:
    ldrh    w3, [x28, #{CTX_FP_CONTROL}]
    APPLY_X87_SF_STATUS x28, wzr, wzr, wzr, w3, w2, w5, w16, w30
    b       L_jit_fop_epilogue

// Tier-1 FST_M64 (29) / FSTP_M64 (30)
L_jit_fop_fst_m64:
    ldr     w0, [x28, #{CTX_X87_TOP}]
    and     w2, w0, #7
    lsr     w3, w0, w2
    tbz     w3, #8, L_jit_fop_tier2
    tbnz    w3, #16, L_jit_fop_fst_m64_precise

    ldr     x3, [x28, #{CTX_EXIT_ARG0}]
    add     x4, x28, #{CTX_X87_STACK}
    ldr     x5, [x4, w2, uxtw #3]
    str     x5, [x3]
    ldrh    w4, [x28, #{CTX_FP_STATUS}]
    bic     w4, w4, #0x0200
    strh    w4, [x28, #{CTX_FP_STATUS}]
    cmp     w16, #30
    b.ne    L_jit_fop_epilogue
    FAST_POP_ST0 x28, w0, w2, w3, w4
    b       L_jit_fop_epilogue

L_jit_fop_fst_m64_precise:
    stp     x6, x7, [sp, #-48]!
    stp     x8, x17, [sp, #16]
    str     x16, [sp, #32]
    ldrh    w5, [x28, #{CTX_FP_CONTROL}]
    DECODE_FCW_RM w5, w7, w16
    add     x4, x28, #{CTX_X87_PRECISE_SIGNIF}
    ldr     x1, [x4, w2, uxtw #3]
    add     x4, x28, #{CTX_X87_PRECISE_SIGNEXP}
    ldrh    w2, [x4, w2, uxtw #1]
    bl      L_k_ext80_to_f64_c1             // x0=f64_bits, w1=flags, w2=c1
    ldr     x3, [x28, #{CTX_EXIT_ARG0}]
    str     x0, [x3]
    ldr     w3, [x28, #{CTX_X87_TOP}]
    and     w4, w3, #7
    ldrh    w5, [x28, #{CTX_FP_CONTROL}]
    APPLY_X87_SF_STATUS x28, w1, w2, wzr, w5, w4, w6, w7, w8
    ldr     x16, [sp, #32]
    cmp     w16, #30
    b.ne    1f
    FAST_POP_ST0 x28, w3, w4, w6, w7
1:
    ldp     x8, x17, [sp, #16]
    ldp     x6, x7, [sp], #48
    b       L_jit_fop_epilogue

// Tier-2 SoftFloat Frame (+80B = 5 stp: saves x6..x12, x15, x17 ONLY; x13,x14,x18..x29 untouched!)
L_jit_fop_tier2:
    stp     x6, x7, [sp, #-80]!
    stp     x8, x9, [sp, #16]
    stp     x10, x11, [sp, #32]
    stp     x12, x15, [sp, #48]
    str     x17, [sp, #64]
    mov     x0, x28
    mov     w1, w16
    CALL_SYM cross86_x87_fast_op
    ldr     x17, [sp, #64]
    ldp     x12, x15, [sp, #48]
    ldp     x10, x11, [sp, #32]
    ldp     x8, x9, [sp, #16]
    ldp     x6, x7, [sp], #80

L_jit_fop_epilogue:
    ldp     x0, x30, [sp, #48]
    msr     nzcv, x0
    ldp     x4, x5, [sp, #32]
    ldp     x2, x3, [sp, #16]
    ldp     x0, x1, [sp], #64
    ret     x30
SYM_END cross86_x87_jit_fast_op
