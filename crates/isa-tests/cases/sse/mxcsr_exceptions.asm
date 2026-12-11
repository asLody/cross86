[init.reg]
rdi = 0x10000000
mxcsr = 0x1f80

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = u32:0x1f80
0x10000004 = u32:0x5f90
0x10000008 = u32:0x3f800000
0x1000000c = u32:0x40400000
0x10000010 = u32:0x7f7fffff
0x10000014 = u32:0x00800000
0x10000018 = u32:0x3fc00000

[expect.reg]
mxcsr = 0x1fa0

[expect.mem]
0x10000020 = u32:0x1f84
0x10000024 = u32:0x1f85
0x10000028 = u32:0x1f81
0x1000002c = u32:0x5f94
0x10000030 = u32:0x1fa8
0x10000034 = u32:0x1fb0
0x10000038 = u32:0x1f80
0x1000003c = u32:0x1fa0

--------
; Exercise the same STMXCSR after the dispatcher links the blocks.
mov ecx, 8
.again:
ldmxcsr [rdi]
movss xmm0, [rdi + 8]
pxor xmm1, xmm1
divss xmm0, xmm1
stmxcsr [rdi + 0x20]
divss xmm1, xmm1
stmxcsr [rdi + 0x24]
dec ecx
jnz .again

ldmxcsr [rdi]
pxor xmm0, xmm0
divss xmm0, xmm0
stmxcsr [rdi + 0x28]

; Keep the loaded status and rounding mode even if the result is dead.
ldmxcsr [rdi + 4]
movss xmm0, [rdi + 8]
shufps xmm0, xmm0, 0
pxor xmm1, xmm1
divps xmm0, xmm1
pxor xmm0, xmm0
stmxcsr [rdi + 0x2c]

ldmxcsr [rdi]
movss xmm0, [rdi + 0x10]
addss xmm0, xmm0
stmxcsr [rdi + 0x30]
ldmxcsr [rdi]
movss xmm0, [rdi + 0x14]
divss xmm0, [rdi + 0x0c]
stmxcsr [rdi + 0x34]

; Approximate reciprocals and suppressed rounding leave PE clear.
ldmxcsr [rdi]
rcpss xmm0, xmm1
roundss xmm1, [rdi + 0x18], 8
stmxcsr [rdi + 0x38]
roundss xmm0, [rdi + 0x18], 0
stmxcsr [rdi + 0x3c]
hlt
