; AVX VEX.128 div/min/max coverage.
; Covers:
;   vdivps/vdivpd/vdivss/vdivsd
;   vminpd
;   vmaxps/vmaxsd

@stack

[profile]
has avx

[init.reg]
rbx = 0x10020000
rdi = 0x10021000
rsp = 0x10023000

[init.map]
0x10020000 = rw, 16384

[init.mem]
0x10020000 =
  00 00 00 41 00 00 10 c1 00 00 a0 40 00 00 f0 40
0x10020010 =
  00 00 00 40 00 00 40 40 00 00 20 c0 00 00 00 3f
0x10020020 =
  00 00 00 00 00 00 22 40 00 00 00 00 00 00 20 c0
0x10020030 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 e0 3f
0x10020040 =
  00 00 a0 40 00 00 20 41 00 00 30 41 00 00 40 41
0x10020050 = u32:0x40000000
0x10020058 =
  00 00 00 00 00 00 1e 40 00 00 00 00 00 00 45 40
0x10020068 = u64:0x4004000000000000
0x10020070 =
  34 12 00 00 00 00 f8 7f 00 00 00 00 00 00 00 80
0x10020080 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 00
0x10020090 =
  00 00 80 3f 00 00 80 c0 00 00 40 40 00 00 a0 40
0x100200a0 =
  00 00 00 40 00 00 a0 c0 00 00 80 3f 00 00 c0 40
0x100200b0 =
  00 00 00 00 00 00 00 80 00 00 00 00 00 40 53 40
0x100200c0 = u64:0x0000000000000000

[expect.mem]
0x10021000 =
  00 00 80 40 00 00 40 c0 00 00 00 c0 00 00 70 41
0x10021010 =
  00 00 00 00 00 00 12 40 00 00 00 00 00 00 30 c0
0x10021020 =
  00 00 20 40 00 00 20 41 00 00 30 41 00 00 40 41
0x10021030 =
  00 00 00 00 00 00 08 40 00 00 00 00 00 00 45 40
0x10021040 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 00
0x10021050 =
  00 00 00 40 00 00 80 c0 00 00 40 40 00 00 c0 40
0x10021060 =
  00 00 00 00 00 00 00 00 00 00 00 00 00 40 53 40

--------
movdqu xmm1, [rbx + 0x000]
movdqu xmm2, [rbx + 0x010]
vdivps xmm0, xmm1, xmm2
movdqu [rdi + 0x00], xmm0

movupd xmm4, [rbx + 0x020]
movupd xmm5, [rbx + 0x030]
vdivpd xmm3, xmm4, xmm5
movupd [rdi + 0x10], xmm3

movdqu xmm7, [rbx + 0x040]
vdivss xmm6, xmm7, [rbx + 0x050]
movdqu [rdi + 0x20], xmm6

movupd xmm9, [rbx + 0x058]
vdivsd xmm8, xmm9, [rbx + 0x068]
movupd [rdi + 0x30], xmm8

movupd xmm11, [rbx + 0x070]
movupd xmm12, [rbx + 0x080]
vminpd xmm10, xmm11, xmm12
movupd [rdi + 0x40], xmm10

movdqu xmm14, [rbx + 0x090]
vmaxps xmm13, xmm14, [rbx + 0x0a0]
movdqu [rdi + 0x50], xmm13

movupd xmm1, [rbx + 0x0b0]
vmaxsd xmm15, xmm1, [rbx + 0x0c0]
movupd [rdi + 0x60], xmm15

hlt
