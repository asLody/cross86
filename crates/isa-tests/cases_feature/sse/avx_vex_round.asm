; AVX VEX.128 round coverage.
; Covers:
;   vroundps/vroundpd/vroundss/vroundsd

@stack

[profile]
has avx

[init.reg]
rbx = 0x10040000
rdi = 0x10041000
rsp = 0x10043000

[init.map]
0x10040000 = rw, 16384

[init.mem]
0x10040000 =
  00 00 e0 3f 00 00 10 c0 00 00 60 40 00 00 98 c0
0x10040010 =
  00 00 00 00 00 00 f4 3f 00 00 00 00 00 00 06 c0
0x10040020 =
  00 00 f6 42 00 00 20 41 00 00 30 41 00 00 40 41
0x10040030 = u32:0x40300000
0x10040040 =
  00 00 00 00 00 c0 58 40 00 00 00 00 00 00 45 40
0x10040050 = u64:0x4006000000000000

[expect.mem]
0x10041000 =
  00 00 80 3f 00 00 00 c0 00 00 40 40 00 00 80 c0
0x10041010 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 c0
0x10041020 =
  00 00 00 40 00 00 20 41 00 00 30 41 00 00 40 41
0x10041030 =
  00 00 00 00 00 00 08 40 00 00 00 00 00 00 45 40

--------
vroundps xmm0, [rbx + 0x000], 3
movdqu [rdi + 0x00], xmm0

vroundpd xmm1, [rbx + 0x010], 2
movupd [rdi + 0x10], xmm1

movdqu xmm3, [rbx + 0x020]
vroundss xmm2, xmm3, [rbx + 0x030], 1
movdqu [rdi + 0x20], xmm2

movupd xmm5, [rbx + 0x040]
vroundsd xmm4, xmm5, [rbx + 0x050], 0
movupd [rdi + 0x30], xmm4

hlt
