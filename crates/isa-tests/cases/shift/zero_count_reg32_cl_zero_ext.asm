; Zero-count CL shifts on r32 keep the low 32-bit value, preserve flags, and
; still perform the architectural x86-64 zero-extension of the destination GPR.

[init.reg]
rcx = 0
r8 = 0xfedcba9876543210
r9 = 0x0f1e2d3c4b5a6978
r10 = 0x8877665544332211
rflags = 0x8d7

[expect.reg]
rcx = 0
r8 = 0x0000000076543210
r9 = 0x000000004b5a6978
r10 = 0x0000000044332211
rflags = 0x8d7

--------
shl r8d, cl
shr r9d, cl
sar r10d, cl
hlt
