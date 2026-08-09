; ZF-only 16-bit memory/register compare.
; Expected shape: ldrh + cmp W(mem), W(reg), uxth, not lsl #16 + shifted cmp.

bits 64
movzx eax, word [rcx+4]
cmp word [r13+4], ax
jne .done
xor edx, edx
.done:
xor esi, esi
hlt
