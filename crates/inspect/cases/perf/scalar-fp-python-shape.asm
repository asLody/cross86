--------
; Reduced from tools/perf-targets/scalar_fp_python_shape.S hot loop.
; Keeps the integer-to-float conversion, scalar arithmetic, COMISS, and branch
; shape that currently runs much slower than the same ELF under the reference.
mov rax, 0x100000
mov rdx, 0x200000
pxor xmm0, xmm0
pxor xmm1, xmm1
movss xmm2, [rel threshold]
mov rsi, rax
and rax, 1
shr rsi, 1
or rsi, rax
cvtsi2ss xmm0, rsi
addss xmm0, xmm0
pxor xmm1, xmm1
cvtsi2ss xmm1, rdx
divss xmm0, xmm1
comiss xmm0, xmm2
ja above
below:
add rdx, 3
jmp next
above:
add rdx, 5
next:
add rax, rdx
dec ecx
jnz near 0
hlt
align 4
threshold:
dd 0x3fc00000
