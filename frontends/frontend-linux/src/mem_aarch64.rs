//! AArch64 memory routines for the freestanding loader.
//!
//! Derived from musl `src/string/aarch64/memcpy.S` and `memset.S`.
//! Copyright (c) 2012-2020, Arm Limited.
//! SPDX-License-Identifier: MIT

use core::arch::global_asm;

global_asm!(
    r#"
    .text

    .p2align 4
    .global memcpy
    .type memcpy,%function
memcpy:
    add     x4, x1, x2
    add     x5, x0, x2
    cmp     x2, 128
    b.hi    8f
    cmp     x2, 32
    b.hi    4f

    cmp     x2, 16
    b.lo    1f
    ldp     x6, x7, [x1]
    ldp     x12, x13, [x4, -16]
    stp     x6, x7, [x0]
    stp     x12, x13, [x5, -16]
    ret

1:
    tbz     x2, 3, 2f
    ldr     x6, [x1]
    ldr     x7, [x4, -8]
    str     x6, [x0]
    str     x7, [x5, -8]
    ret

    .p2align 3
2:
    tbz     x2, 2, 3f
    ldr     w6, [x1]
    ldr     w8, [x4, -4]
    str     w6, [x0]
    str     w8, [x5, -4]
    ret

3:
    cbz     x2, 99f
    lsr     x14, x2, 1
    ldrb    w6, [x1]
    ldrb    w10, [x4, -1]
    ldrb    w8, [x1, x14]
    strb    w6, [x0]
    strb    w8, [x0, x14]
    strb    w10, [x5, -1]
99:
    ret

    .p2align 4
4:
    ldp     x6, x7, [x1]
    ldp     x8, x9, [x1, 16]
    ldp     x10, x11, [x4, -32]
    ldp     x12, x13, [x4, -16]
    cmp     x2, 64
    b.hi    5f
    stp     x6, x7, [x0]
    stp     x8, x9, [x0, 16]
    stp     x10, x11, [x5, -32]
    stp     x12, x13, [x5, -16]
    ret

    .p2align 4
5:
    ldp     x14, x15, [x1, 32]
    ldp     x16, x17, [x1, 48]
    cmp     x2, 96
    b.ls    6f
    ldp     x2, x3, [x4, -64]
    ldp     x1, x4, [x4, -48]
    stp     x2, x3, [x5, -64]
    stp     x1, x4, [x5, -48]
6:
    stp     x6, x7, [x0]
    stp     x8, x9, [x0, 16]
    stp     x14, x15, [x0, 32]
    stp     x16, x17, [x0, 48]
    stp     x10, x11, [x5, -32]
    stp     x12, x13, [x5, -16]
    ret

    .p2align 4
8:
    ldp     x12, x13, [x1]
    and     x14, x0, 15
    bic     x3, x0, 15
    sub     x1, x1, x14
    add     x2, x2, x14
    ldp     x6, x7, [x1, 16]
    stp     x12, x13, [x0]
    ldp     x8, x9, [x1, 32]
    ldp     x10, x11, [x1, 48]
    ldp     x12, x13, [x1, 64]!
    subs    x2, x2, 144
    b.ls    10f

9:
    stp     x6, x7, [x3, 16]
    ldp     x6, x7, [x1, 16]
    stp     x8, x9, [x3, 32]
    ldp     x8, x9, [x1, 32]
    stp     x10, x11, [x3, 48]
    ldp     x10, x11, [x1, 48]
    stp     x12, x13, [x3, 64]!
    ldp     x12, x13, [x1, 64]!
    subs    x2, x2, 64
    b.hi    9b

10:
    ldp     x14, x15, [x4, -64]
    stp     x6, x7, [x3, 16]
    ldp     x6, x7, [x4, -48]
    stp     x8, x9, [x3, 32]
    ldp     x8, x9, [x4, -32]
    stp     x10, x11, [x3, 48]
    ldp     x10, x11, [x4, -16]
    stp     x12, x13, [x3, 64]
    stp     x14, x15, [x5, -64]
    stp     x6, x7, [x5, -48]
    stp     x8, x9, [x5, -32]
    stp     x10, x11, [x5, -16]
    ret
    .size memcpy,.-memcpy

    .p2align 4
    .global memset
    .type memset,%function
memset:
    dup     v0.16b, w1
    add     x4, x0, x2

    cmp     x2, 96
    b.hi    20f
    cmp     x2, 16
    b.hs    14f
    fmov    x1, d0

    tbz     x2, 3, 11f
    str     x1, [x0]
    str     x1, [x4, -8]
    ret
    nop
11:
    tbz     x2, 2, 12f
    str     w1, [x0]
    str     w1, [x4, -4]
    ret
12:
    cbz     x2, 13f
    strb    w1, [x0]
    tbz     x2, 1, 13f
    strh    w1, [x4, -2]
13:
    ret

14:
    str     q0, [x0]
    tbnz    x2, 6, 15f
    str     q0, [x4, -16]
    tbz     x2, 5, 13b
    str     q0, [x0, 16]
    str     q0, [x4, -32]
    ret

    .p2align 4
15:
    str     q0, [x0, 16]
    stp     q0, q0, [x0, 32]
    stp     q0, q0, [x4, -32]
    ret

    .p2align 4
20:
    and     w1, w1, 255
    bic     x3, x0, 15
    str     q0, [x0]
    cmp     x2, 160
    ccmp    w1, 0, 0, hs
    b.ne    23f

    mrs     x5, dczid_el0
    and     x5, x5, 31
    cmp     x5, 4
    b.ne    23f

    str     q0, [x3, 16]
    stp     q0, q0, [x3, 32]
    bic     x3, x3, 63
    sub     x2, x4, x3
    sub     x2, x2, 128

    .p2align 4
21:
    add     x3, x3, 64
    dc      zva, x3
    subs    x2, x2, 64
    b.hi    21b
    stp     q0, q0, [x4, -64]
    stp     q0, q0, [x4, -32]
    ret

23:
    sub     x2, x4, x3
    sub     x3, x3, 16
    sub     x2, x2, 80
24:
    stp     q0, q0, [x3, 32]
    stp     q0, q0, [x3, 64]!
    subs    x2, x2, 64
    b.hi    24b
    stp     q0, q0, [x4, -64]
    stp     q0, q0, [x4, -32]
    ret
    .size memset,.-memset
"#
);
