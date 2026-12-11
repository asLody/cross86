; PCLMULQDQ feature-gated coverage.
; Covers: pclmulqdq xmm, xmmm128, imm8 for canonical lane selectors,
; plus memory-source and high-bit noncanonical imm aliases

@stack

[profile]
has pclmulqdq

[init.reg]
rbx = 0x10010000
rdi = 0x10011000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 8192

[init.mem]
0x10010000 = e0 fc 2b a1 06 4f 6c a7 0f 06 6a 1e 7f 76 80 9b
0x10010010 = e0 56 ed aa f3 c3 68 68 de e6 e6 94 e2 e9 fc f0

[expect.mem]
0x10011000 = 00 94 e2 be c5 17 20 1e 7a 7c 36 cc 40 8e 35 38
0x10011010 = a0 57 de 52 79 14 08 e2 c9 0d c8 86 0f 36 7d 31
0x10011020 = 40 2b 87 da 87 4c a5 bb e6 eb 41 76 8b 42 95 64
0x10011030 = ea 42 dd 5c 1b 5a 0b 17 a1 8c 35 b2 4b 09 9f 71
0x10011040 = 00 94 e2 be c5 17 20 1e 7a 7c 36 cc 40 8e 35 38
0x10011050 = a0 57 de 52 79 14 08 e2 c9 0d c8 86 0f 36 7d 31

--------
movdqu xmm1, [rbx]
movdqu xmm2, [rbx + 0x10]
pclmulqdq xmm1, xmm2, 0
movdqu [rdi], xmm1

movdqu xmm3, [rbx]
pclmulqdq xmm3, xmm2, 1
movdqu [rdi + 0x10], xmm3

movdqu xmm4, [rbx]
pclmulqdq xmm4, xmm2, 16
movdqu [rdi + 0x20], xmm4

movdqu xmm5, [rbx]
pclmulqdq xmm5, xmm2, 17
movdqu [rdi + 0x30], xmm5

movdqu xmm6, [rbx]
pclmulqdq xmm6, [rbx + 0x10], 0
movdqu [rdi + 0x40], xmm6

movdqu xmm7, [rbx]
pclmulqdq xmm7, [rbx + 0x10], 0x81
movdqu [rdi + 0x50], xmm7

hlt
