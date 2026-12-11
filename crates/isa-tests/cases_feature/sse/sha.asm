; SHA feature-gated coverage.
; Covers: sha1nexte, sha1msg1, sha1msg2, sha1rnds4, sha256rnds2, sha256msg1, sha256msg2,
; plus sha1rnds4/sha256rnds2 memory-source forms and a high-bit sha1rnds4 imm alias

@stack

[profile]
has sha

[init.reg]
rbx = 0x10010000
rdi = 0x10011000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 8192

[init.mem]
0x10010000 = 01 00 00 00 02 00 00 00 03 00 00 00 04 00 00 00
0x10010010 = 00 00 00 80 67 45 23 01 00 00 00 00 ff ff ff ff

[expect.mem]
0x10011000 = 00 00 00 80 67 45 23 01 00 00 00 00 00 00 00 00
0x10011010 = 01 00 00 00 fd ff ff ff 02 00 00 00 06 00 00 00
0x10011020 = 12 00 00 00 05 00 00 00 c8 8a 46 02 08 00 00 00
0x10011030 = 01 80 00 04 02 c0 00 06 03 00 01 08 04 20 00 11
0x10011040 = 01 00 00 00 01 00 40 00 03 a0 00 00 2c b0 00 00
0x10011050 = 00 01 40 88 a8 cd 53 03 01 11 60 88 0a 0f a4 6d
0x10011060 = 66 9e a0 16 29 6b b4 2a 95 53 db b5 73 78 6d 98
0x10011070 = e8 7a b6 1b eb d7 85 92 71 12 c3 21 0b 5f dd 78
0x10011080 = 36 ef c6 e3 13 d6 a4 5c f1 0b aa e2 1c 83 df c6
0x10011090 = 75 b0 98 72 23 bf ae c5 f4 5a 48 6d 5d 6d 90 57
0x100110a0 = 00 01 40 88 a8 cd 53 03 01 11 60 88 0a 0f a4 6d
0x100110b0 = 66 9e a0 16 29 6b b4 2a 95 53 db b5 73 78 6d 98
0x100110c0 = 75 b0 98 72 23 bf ae c5 f4 5a 48 6d 5d 6d 90 57

--------
movdqu xmm1, [rbx]
sha1nexte xmm1, [rbx + 0x10]
movdqu [rdi], xmm1

movdqu xmm1, [rbx]
sha1msg1 xmm1, [rbx + 0x10]
movdqu [rdi + 0x10], xmm1

movdqu xmm1, [rbx]
sha1msg2 xmm1, [rbx + 0x10]
movdqu [rdi + 0x20], xmm1

movdqu xmm1, [rbx]
sha256msg1 xmm1, [rbx + 0x10]
movdqu [rdi + 0x30], xmm1

movdqu xmm1, [rbx]
sha256msg2 xmm1, [rbx + 0x10]
movdqu [rdi + 0x40], xmm1

pxor xmm1, xmm1
movdqu xmm2, [rbx]
movdqu xmm0, [rbx + 0x10]
sha256rnds2 xmm1, xmm2
movdqu [rdi + 0x50], xmm1

pxor xmm1, xmm1
movdqu xmm5, [rbx + 0x10]
sha1rnds4 xmm1, xmm5, 0
movdqu [rdi + 0x60], xmm1

pxor xmm2, xmm2
sha1rnds4 xmm2, xmm5, 1
movdqu [rdi + 0x70], xmm2

pxor xmm3, xmm3
sha1rnds4 xmm3, xmm5, 2
movdqu [rdi + 0x80], xmm3

pxor xmm4, xmm4
sha1rnds4 xmm4, xmm5, 3
movdqu [rdi + 0x90], xmm4

pxor xmm6, xmm6
movdqu xmm0, [rbx + 0x10]
sha256rnds2 xmm6, [rbx]
movdqu [rdi + 0xa0], xmm6

pxor xmm7, xmm7
sha1rnds4 xmm7, [rbx + 0x10], 0
movdqu [rdi + 0xb0], xmm7

pxor xmm8, xmm8
sha1rnds4 xmm8, [rbx + 0x10], 0x83
movdqu [rdi + 0xc0], xmm8

hlt
