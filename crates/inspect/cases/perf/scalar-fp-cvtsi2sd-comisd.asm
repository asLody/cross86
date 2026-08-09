--------
; Minimal scalar-double chain reduced from a PyByteArray_Resize hot block:
; pxor zeroing, signed int64-to-double conversion, scalar multiply, COMISD,
; and the unsigned branch that consumes CF/ZF.
mov r13, 0x200000
mov rax, 0x100000
pxor xmm1, xmm1
cvtsi2sd xmm1, r13
pxor xmm0, xmm0
cvtsi2sd xmm0, rax
mulsd xmm0, [rel scale]
comisd xmm0, xmm1
jae above
add rax, 3
jmp done
above:
add rax, 5
done:
hlt
align 8
scale:
dq 0x3ff8000000000000
