; AVX VEX.128 lane-control coverage.
; Covers:
;   vpshufd/vpshufhw/vpshuflw
;   vblendps/vblendpd
;   vpermilps/vpermilpd

@stack

[profile]
has avx

[init.reg]
rbx = 0x10070000
rdi = 0x10071000
rsp = 0x10073000

[init.map]
0x10070000 = rw, 16384

[init.mem]
0x10070000 =
  00 00 01 00 02 00 03 00 04 00 05 00 06 00 07 00
0x10070020 =
  01 00 00 00 02 00 00 00 03 00 00 00 04 00 00 00
0x10070030 =
  0a 00 00 00 14 00 00 00 1e 00 00 00 28 00 00 00
0x10070040 =
  01 00 00 00 00 00 00 00 02 00 00 00 00 00 00 00
0x10070050 =
  0a 00 00 00 00 00 00 00 14 00 00 00 00 00 00 00
0x10070060 =
  0a 00 00 00 14 00 00 00 1e 00 00 00 28 00 00 00
0x10070070 =
  03 00 00 00 00 00 00 00 01 00 00 00 02 00 00 00
0x10070080 =
  0a 00 00 00 00 00 00 00 14 00 00 00 00 00 00 00
0x10070090 =
  02 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00

[expect.mem]
0x10071000 =
  06 00 07 00 04 00 05 00 02 00 03 00 00 00 01 00
0x10071010 =
  00 00 01 00 02 00 03 00 05 00 04 00 07 00 06 00
0x10071020 =
  02 00 03 00 00 00 01 00 04 00 05 00 06 00 07 00
0x10071030 =
  01 00 00 00 14 00 00 00 03 00 00 00 28 00 00 00
0x10071040 =
  0a 00 00 00 00 00 00 00 02 00 00 00 00 00 00 00
0x10071050 =
  28 00 00 00 0a 00 00 00 14 00 00 00 1e 00 00 00
0x10071060 =
  14 00 00 00 00 00 00 00 0a 00 00 00 00 00 00 00
0x10071070 =
  28 00 00 00 0a 00 00 00 14 00 00 00 1e 00 00 00
0x10071080 =
  14 00 00 00 00 00 00 00 0a 00 00 00 00 00 00 00

--------
movdqu xmm1, [rbx + 0x000]
vpshufd xmm0, xmm1, 0x1b
movdqu [rdi + 0x00], xmm0

vpshufhw xmm2, [rbx + 0x000], 0xb1
movdqu [rdi + 0x10], xmm2

vpshuflw xmm3, xmm1, 0x4e
movdqu [rdi + 0x20], xmm3

movdqu xmm6, [rbx + 0x020]
movdqu xmm7, [rbx + 0x030]
vblendps xmm5, xmm6, xmm7, 0x0a
movdqu [rdi + 0x30], xmm5

movupd xmm9, [rbx + 0x040]
vblendpd xmm8, xmm9, [rbx + 0x050], 0x01
movupd [rdi + 0x40], xmm8

movdqu xmm11, [rbx + 0x060]
movdqu xmm12, [rbx + 0x070]
vpermilps xmm10, xmm11, xmm12
movdqu [rdi + 0x50], xmm10

movupd xmm14, [rbx + 0x080]
vpermilpd xmm13, xmm14, [rbx + 0x090]
movupd [rdi + 0x60], xmm13

vpermilps xmm15, [rbx + 0x060], 0x93
movdqu [rdi + 0x70], xmm15

vpermilpd xmm1, xmm14, 0x01
movupd [rdi + 0x80], xmm1

hlt
