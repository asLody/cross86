features = AES

--------
aesimc xmm0, xmm1
aesenc xmm2, xmm3
aesenclast xmm4, xmm5
aesdec xmm6, xmm7
aesdeclast xmm8, xmm9
aesenc xmm10, [rax]
aesenclast xmm11, [rax + 0x10]
aesdec xmm12, [rax + 0x20]
aesdeclast xmm13, [rax + 0x30]
