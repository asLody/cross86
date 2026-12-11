; AVX VEX.128 unpack and shuffle coverage.
; Covers:
;   vunpcklps/vunpcklpd
;   vunpckhps/vunpckhpd
;   vshufps/vshufpd

@stack

[profile]
has avx

[init.reg]
rbx = 0x10060000
rdi = 0x10061000
rsp = 0x10063000

[init.map]
0x10060000 = rw, 16384

[init.mem]
0x10060000 =
  00 00 80 3f 00 00 00 40 00 00 40 40 00 00 80 40
0x10060010 =
  00 00 a0 40 00 00 c0 40 00 00 e0 40 00 00 00 41
0x10060020 =
  00 00 00 00 00 00 f8 3f 00 00 00 00 00 00 04 c0
0x10060030 =
  00 00 00 00 00 00 10 40 00 00 00 00 00 00 1c 40

[expect.mem]
0x10061000 =
  00 00 80 3f 00 00 a0 40 00 00 00 40 00 00 c0 40
0x10061010 =
  00 00 00 00 00 00 f8 3f 00 00 00 00 00 00 10 40
0x10061020 =
  00 00 40 40 00 00 e0 40 00 00 80 40 00 00 00 41
0x10061030 =
  00 00 00 00 00 00 04 c0 00 00 00 00 00 00 1c 40
0x10061040 =
  00 00 80 40 00 00 40 40 00 00 c0 40 00 00 a0 40
0x10061050 =
  00 00 00 00 00 00 f8 3f 00 00 00 00 00 00 1c 40

--------
movdqu xmm1, [rbx + 0x000]
movdqu xmm2, [rbx + 0x010]
vunpcklps xmm0, xmm1, xmm2
movdqu [rdi + 0x00], xmm0

movupd xmm4, [rbx + 0x020]
vunpcklpd xmm3, xmm4, [rbx + 0x030]
movupd [rdi + 0x10], xmm3

movdqu xmm6, [rbx + 0x000]
movdqu xmm7, [rbx + 0x010]
vunpckhps xmm5, xmm6, xmm7
movdqu [rdi + 0x20], xmm5

movupd xmm9, [rbx + 0x020]
vunpckhpd xmm8, xmm9, [rbx + 0x030]
movupd [rdi + 0x30], xmm8

movdqu xmm11, [rbx + 0x000]
movdqu xmm12, [rbx + 0x010]
vshufps xmm10, xmm11, xmm12, 0x1b
movdqu [rdi + 0x40], xmm10

movupd xmm14, [rbx + 0x020]
vshufpd xmm13, xmm14, [rbx + 0x030], 0x2
movupd [rdi + 0x50], xmm13

hlt
