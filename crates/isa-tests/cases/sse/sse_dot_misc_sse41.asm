; Legacy SSE4.1 dot-product and MPSADBW coverage.
; Covers:
;   dpps xmm, xmmm128, imm8
;   dppd xmm, xmmm128, imm8
;   mpsadbw xmm, xmmm128, imm8

@stack

[init.reg]
rbx = 0x10010000
rdi = 0x10012000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  00 00 80 3f 00 00 00 40 00 00 40 40 00 00 80 40
0x10010010 =
  00 00 a0 40 00 00 c0 40 00 00 e0 40 00 00 00 41
0x10010020 =
  00 00 00 00 00 00 f0 3f 00 00 00 00 00 00 00 40
0x10010030 =
  00 00 00 00 00 00 24 40 00 00 00 00 00 00 34 40
0x10010040 =
  00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f
0x10010050 =
  0a 14 1e 28 32 3c 46 50 5a 64 6e 78 82 8c 96 a0

[expect.mem]
0x10012000 =
  00 00 8c 42 00 00 8c 42 00 00 8c 42 00 00 8c 42
0x10012010 =
  00 00 40 41 00 00 00 00 00 00 00 00 00 00 00 00
0x10012020 =
  00 00 00 00 00 00 00 00 00 00 82 42 00 00 00 00
0x10012030 =
  00 00 00 00 00 00 88 41 00 00 00 00 00 00 88 41
0x10012040 =
  00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
0x10012050 =
  00 00 00 00 00 00 49 40 00 00 00 00 00 00 49 40
0x10012060 =
  00 00 00 00 00 00 24 40 00 00 00 00 00 00 00 00
0x10012070 =
  00 00 00 00 00 00 00 00 00 00 00 00 00 00 44 40
0x10012080 =
  00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
0x10012090 =
  5e 00 5a 00 56 00 52 00 4e 00 4a 00 46 00 42 00
0x100120a0 =
  2e 02 2a 02 26 02 22 02 1e 02 1a 02 16 02 12 02
0x100120b0 =
  4e 00 4a 00 46 00 42 00 3e 00 3a 00 36 00 34 00

--------
movdqu xmm0, [rbx + 0x000]
movdqu xmm1, [rbx + 0x010]
dpps xmm0, xmm1, 0xFF
movdqu [rdi + 0x000], xmm0

movdqu xmm2, [rbx + 0x000]
dpps xmm2, [rbx + 0x010], 0x21
movdqu [rdi + 0x010], xmm2

movdqu xmm3, [rbx + 0x000]
dpps xmm3, xmm1, 0xE4
movdqu [rdi + 0x020], xmm3

movdqu xmm4, [rbx + 0x000]
dpps xmm4, [rbx + 0x010], 0x3A
movdqu [rdi + 0x030], xmm4

movdqu xmm5, [rbx + 0x000]
dpps xmm5, xmm1, 0x00
movdqu [rdi + 0x040], xmm5

movdqu xmm6, [rbx + 0x020]
movdqu xmm7, [rbx + 0x030]
dppd xmm6, xmm7, 0xFF
movdqu [rdi + 0x050], xmm6

movdqu xmm8, [rbx + 0x020]
dppd xmm8, [rbx + 0x030], 0x11
movdqu [rdi + 0x060], xmm8

movdqu xmm9, [rbx + 0x020]
dppd xmm9, xmm7, 0x22
movdqu [rdi + 0x070], xmm9

movdqu xmm10, [rbx + 0x020]
dppd xmm10, xmm7, 0x00
movdqu [rdi + 0x080], xmm10

movdqu xmm11, [rbx + 0x040]
movdqu xmm12, [rbx + 0x050]
mpsadbw xmm11, xmm12, 0
movdqu [rdi + 0x090], xmm11

movdqu xmm13, [rbx + 0x040]
mpsadbw xmm13, [rbx + 0x050], 7
movdqu [rdi + 0x0a0], xmm13

movdqu xmm14, [rbx + 0x040]
mpsadbw xmm14, xmm12, 4
movdqu [rdi + 0x0b0], xmm14
hlt
