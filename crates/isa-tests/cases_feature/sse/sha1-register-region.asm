; Register-only SHA1 sequence long enough to keep state in ARM SHA lane order.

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
0x10010000 = 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f
0x10010010 = 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f
0x10010020 = 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f
0x10010030 = 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f
0x10010040 = 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f
0x10010050 = 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f

[expect.mem]
0x10011000 = 22 05 9b 12 85 41 aa c3 eb 2b 4a f4 a2 28 71 ff
0x10011010 = 40 41 42 43 44 45 46 47 48 49 4a 4b 35 87 17 f0
0x10011020 = 50 51 52 53 54 55 56 57 58 59 5a 5b 6e 44 f1 0a
0x10011030 = c0 c2 c4 c6 18 18 18 18 28 28 28 28 38 38 38 38
0x10011040 = a1 a7 ad ab d9 df d5 d3 90 92 94 96 f8 fa fc fe
0x10011050 = 33 3f 2b 27 43 4f 5b 57 f3 ff eb e7 41 45 49 4d
0x10011060 = 78 79 7a 7b 6c 6d 6e 6f 08 08 08 08 08 08 08 08
0x10011070 = 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f

--------
movdqu xmm0, [rbx]
movdqu xmm1, [rbx + 0x10]
movdqu xmm4, [rbx + 0x20]
movdqu xmm5, [rbx + 0x30]
movdqu xmm6, [rbx + 0x40]
movdqu xmm7, [rbx + 0x50]

movdqa xmm8, xmm0
sha1msg1 xmm4, xmm5
movdqa xmm2, xmm0
sha1rnds4 xmm0, xmm1, 0
sha1nexte xmm2, xmm5
pxor xmm4, xmm6
sha1msg1 xmm5, xmm6
sha1msg2 xmm4, xmm7
movdqa xmm1, xmm0
sha1rnds4 xmm0, xmm2, 0
sha1nexte xmm1, xmm6
pxor xmm5, xmm7
sha1msg2 xmm5, xmm4
sha1msg1 xmm6, xmm7
movdqa xmm2, xmm0
sha1rnds4 xmm0, xmm1, 0
sha1nexte xmm2, xmm7
pxor xmm6, xmm4
sha1msg1 xmm7, xmm4
sha1msg2 xmm6, xmm5

movdqu [rdi + 0x00], xmm0
movdqu [rdi + 0x10], xmm1
movdqu [rdi + 0x20], xmm2
movdqu [rdi + 0x30], xmm4
movdqu [rdi + 0x40], xmm5
movdqu [rdi + 0x50], xmm6
movdqu [rdi + 0x60], xmm7
movdqu [rdi + 0x70], xmm8
hlt
