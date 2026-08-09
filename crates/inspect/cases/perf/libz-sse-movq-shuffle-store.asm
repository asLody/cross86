--------
; Reduced from libz.so.1.3.1 crc32 hot block at file offset 0x9930.
; The hot loop loads four 16-bit values, reverses low words, filters them, then
; stores the low 64 bits back:
;   movq    xmm1, [rax]
;   pshuflw xmm1, xmm1, 0x1b
;   pand    xmm0, xmm1
;   pshuflw xmm0, xmm0, 0x1b
;   movq    [rax+8], xmm0
;
; FEX keeps the low-lane transfer in SIMD:
;   ldr dN, [base]
;   tbl vN.16b, {vN.16b}, mask
;   str dN, [base,#8]
; cross86 should not bridge through a GPR:
;   ldr xTmp, [base]
;   mov vN.d[0], xTmp
;   mov xTmp, vN.d[0]
;   str xTmp, [base,#8]
db 0xF3, 0x0F, 0x7E, 0x08             ; 0x200000: movq xmm1, qword [rax]
db 0xF2, 0x0F, 0x70, 0xC9, 0x1B       ; 0x200004: pshuflw xmm1, xmm1, 0x1b
db 0x66, 0x0F, 0xDB, 0xC1             ; 0x200009: pand xmm0, xmm1
db 0xF2, 0x0F, 0x70, 0xC0, 0x1B       ; 0x20000d: pshuflw xmm0, xmm0, 0x1b
db 0x66, 0x0F, 0xD6, 0x40, 0x08       ; 0x200012: movq qword [rax+8], xmm0
db 0xC3                               ; 0x200017: ret
