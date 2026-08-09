--------
; Reduced from libz.so.1.3.1 hot block at file offset 0x3418:
;   movzx eax, word [rcx+4]
;   cmp   word [r13+4], ax
;   jne   ...
; FEX keeps the zero-extended load as the compare RHS directly:
;   ldrh rhs, [rcx,#4]
;   ldrh lhs, [r13,#4]
;   lsl  tmp, lhs,#16
;   cmp  tmp, rhs,lsl #16
; cross86 should not insert an extra uxth after a known-zero 16-bit load.
db 0x0F, 0xB7, 0x41, 0x04             ; 0x200000: movzx eax, word [rcx+4]
db 0x66, 0x41, 0x39, 0x45, 0x04       ; 0x200004: cmp word [r13+4], ax
db 0x0F, 0x85, 0x0D, 0x00, 0x00, 0x00 ; 0x200009: jne 0x20001c
db 0x0F, 0xB7, 0x41, 0x06             ; 0x20000f: movzx eax, word [rcx+6]
db 0x66, 0x41, 0x39, 0x45, 0x06       ; 0x200013: cmp word [r13+6], ax
db 0x0F, 0x85, 0x03, 0x00, 0x00, 0x00 ; 0x200018: jne 0x200021
db 0xC3                               ; 0x20001e: ret
db 0xC3                               ; 0x20001f: ret
db 0xC3                               ; 0x200020: ret
db 0xC3                               ; 0x200021: ret
