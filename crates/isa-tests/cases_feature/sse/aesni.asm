; AES-NI feature-gated coverage.
; Covers: aesimc plus aesenc/aesenclast/aesdec/aesdeclast register and memory-source forms

@stack

[profile]
has aes

[init.reg]
rbx = 0x10010000
rdi = 0x10011000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 8192

[init.mem]
0x10010000 = 01 00 00 00 01 00 00 00 01 00 00 00 01 00 00 00
0x10010010 = 02 02 02 02 02 02 02 02 03 03 03 03 03 03 03 03
0x10010020 = 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
0x10010030 = 02 02 02 02 02 02 02 02 03 03 03 03 03 03 03 03
0x10010040 = ff ff ff ff ff ff ff ff ff ff ff ff ff ff ff ff
0x10010050 = 02 02 02 02 02 02 02 02 03 03 03 03 03 03 03 03
0x10010060 = 01 00 00 00 01 00 00 00 01 00 00 00 01 00 00 00
0x10010070 = 02 02 02 02 02 02 02 02 03 03 03 03 03 03 03 03
0x10010080 = 00 00 00 00 ff ff ff ff ff ff ff ff 01 00 00 00

[expect.mem]
0x10011000 = 0e 09 0d 0b 0e 09 0d 0b 0e 09 0d 0b 0e 09 0d 0b
0x10011010 = 77 6f 7b 63 6f 7b 63 77 7b 63 77 6f 63 77 6f 7b
0x10011020 = 88 88 84 84 88 84 84 88 84 84 88 88 84 88 88 84
0x10011030 = c4 1f 7a a0 a1 c5 1f 7a 7b a0 c5 1f 1e 7a a0 c5
0x10011040 = 6a d5 d5 6a 95 95 2a 2a 2a 95 95 2a d4 d5 6a 6a
0x10011050 = 77 6f 7b 63 6f 7b 63 77 7b 63 77 6f 63 77 6f 7b
0x10011060 = 88 88 84 84 88 84 84 88 84 84 88 88 84 88 88 84
0x10011070 = c4 1f 7a a0 a1 c5 1f 7a 7b a0 c5 1f 1e 7a a0 c5
0x10011080 = 6a d5 d5 6a 95 95 2a 2a 2a 95 95 2a d4 d5 6a 6a

--------
pxor xmm0, xmm0
aesimc xmm0, [rbx]
movdqu [rdi], xmm0

movdqu xmm1, [rbx + 0x10]
movdqu xmm2, [rbx + 0x20]
aesenc xmm1, xmm2
movdqu [rdi + 0x10], xmm1

movdqu xmm3, [rbx + 0x30]
movdqu xmm4, [rbx + 0x40]
aesenclast xmm3, xmm4
movdqu [rdi + 0x20], xmm3

movdqu xmm5, [rbx + 0x50]
movdqu xmm6, [rbx + 0x60]
aesdec xmm5, xmm6
movdqu [rdi + 0x30], xmm5

movdqu xmm7, [rbx + 0x70]
movdqu xmm8, [rbx + 0x80]
aesdeclast xmm7, xmm8
movdqu [rdi + 0x40], xmm7

movdqu xmm9, [rbx + 0x10]
aesenc xmm9, [rbx + 0x20]
movdqu [rdi + 0x50], xmm9

movdqu xmm10, [rbx + 0x30]
aesenclast xmm10, [rbx + 0x40]
movdqu [rdi + 0x60], xmm10

movdqu xmm11, [rbx + 0x50]
aesdec xmm11, [rbx + 0x60]
movdqu [rdi + 0x70], xmm11

movdqu xmm12, [rbx + 0x70]
aesdeclast xmm12, [rbx + 0x80]
movdqu [rdi + 0x80], xmm12

hlt
