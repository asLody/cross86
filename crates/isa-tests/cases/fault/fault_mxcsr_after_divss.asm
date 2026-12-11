[init.reg]
rdi = 0
mxcsr = 0x1fa0

[expect.fault]
signal = sigsegv
address = 0
rip = 8

[expect.reg]
mxcsr = 0x1fa1

--------
pxor xmm0, xmm0
divss xmm0, xmm0
mov eax, [rdi]
