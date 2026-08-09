; AVX VEX.128 floating-point arithmetic coverage.
; Covers:
;   vsqrtps/vsqrtpd/vsqrtss/vsqrtsd
;   vaddps/vaddpd/vaddss/vaddsd
;   vmulps/vmulpd/vmulss/vmulsd
;   vsubps/vsubpd/vsubss/vsubsd

@stack

[profile]
has avx

[init.reg]
rbx = 0x10010000
rdi = 0x10011000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  00 00 c0 3f 00 00 00 c0 00 00 40 40 00 00 90 c0
0x10010010 =
  00 00 00 40 00 00 00 3f 00 00 80 bf 00 00 00 c0
0x10010020 =
  00 00 00 00 00 00 f8 3f 00 00 00 00 00 00 10 c0
0x10010030 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 e0 3f
0x10010040 =
  00 00 80 40 00 00 10 41 00 00 80 41 00 00 c8 41
0x10010050 =
  00 00 00 00 00 00 10 40 00 00 00 00 00 00 22 40
0x10010060 =
  00 00 14 41 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x10010070 = u32:0x40000000
0x10010074 = u32:0x40800000
0x10010080 =
  00 00 00 00 00 80 22 40 00 00 00 00 00 00 1e c0
0x10010090 = u64:0x4000000000000000
0x10010098 = u64:0x4010000000000000

[expect.mem]
0x10011000 =
  00 00 60 40 00 00 c0 bf 00 00 00 40 00 00 d0 c0
0x10011010 =
  00 00 00 00 00 00 0c 40 00 00 00 00 00 00 0c c0
0x10011020 =
  00 00 00 bf 00 00 20 c0 00 00 80 40 00 00 20 c0
0x10011030 =
  00 00 00 00 00 00 e0 bf 00 00 00 00 00 00 12 c0
0x10011040 =
  00 00 40 40 00 00 80 bf 00 00 40 c0 00 00 10 41
0x10011050 =
  00 00 00 00 00 00 08 40 00 00 00 00 00 00 00 c0
0x10011060 =
  00 00 00 40 00 00 40 40 00 00 80 40 00 00 a0 40
0x10011070 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 08 40
0x10011080 =
  00 00 34 41 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x10011090 =
  00 00 00 00 00 80 26 40 00 00 00 00 00 00 1e c0
0x100110a0 =
  00 00 94 41 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x100110b0 =
  00 00 00 00 00 80 32 40 00 00 00 00 00 00 1e c0
0x100110c0 =
  00 00 e8 40 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x100110d0 =
  00 00 00 00 00 00 1d 40 00 00 00 00 00 00 1e c0
0x100110e0 =
  00 00 00 40 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x100110f0 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 1e c0

--------
movdqu xmm1, [rbx + 0x000]
movdqu xmm2, [rbx + 0x010]
vaddps xmm0, xmm1, xmm2
movdqu [rdi + 0x00], xmm0

movupd xmm4, [rbx + 0x020]
movupd xmm5, [rbx + 0x030]
vaddpd xmm3, xmm4, xmm5
movupd [rdi + 0x10], xmm3

movdqu xmm7, [rbx + 0x000]
vsubps xmm6, xmm7, [rbx + 0x010]
movdqu [rdi + 0x20], xmm6

movupd xmm9, [rbx + 0x020]
movupd xmm10, [rbx + 0x030]
vsubpd xmm8, xmm9, xmm10
movupd [rdi + 0x30], xmm8

movdqu xmm12, [rbx + 0x000]
movdqu xmm13, [rbx + 0x010]
vmulps xmm11, xmm12, xmm13
movdqu [rdi + 0x40], xmm11

movupd xmm15, [rbx + 0x020]
vmulpd xmm14, xmm15, [rbx + 0x030]
movupd [rdi + 0x50], xmm14

vsqrtps xmm0, [rbx + 0x040]
movdqu [rdi + 0x60], xmm0

vsqrtpd xmm1, [rbx + 0x050]
movupd [rdi + 0x70], xmm1

movdqu xmm3, [rbx + 0x060]
vaddss xmm2, xmm3, [rbx + 0x070]
movdqu [rdi + 0x80], xmm2

movupd xmm5, [rbx + 0x080]
vaddsd xmm4, xmm5, [rbx + 0x090]
movupd [rdi + 0x90], xmm4

movdqu xmm7, [rbx + 0x060]
vmulss xmm6, xmm7, [rbx + 0x070]
movdqu [rdi + 0xa0], xmm6

movupd xmm9, [rbx + 0x080]
vmulsd xmm8, xmm9, [rbx + 0x090]
movupd [rdi + 0xb0], xmm8

movdqu xmm11, [rbx + 0x060]
vsubss xmm10, xmm11, [rbx + 0x070]
movdqu [rdi + 0xc0], xmm10

movupd xmm13, [rbx + 0x080]
vsubsd xmm12, xmm13, [rbx + 0x090]
movupd [rdi + 0xd0], xmm12

movdqu xmm15, [rbx + 0x060]
vsqrtss xmm14, xmm15, [rbx + 0x074]
movdqu [rdi + 0xe0], xmm14

movupd xmm1, [rbx + 0x080]
vsqrtsd xmm0, xmm1, [rbx + 0x098]
movupd [rdi + 0xf0], xmm0

hlt
