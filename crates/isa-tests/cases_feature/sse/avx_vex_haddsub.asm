; AVX VEX.128 horizontal add/sub and addsub coverage.
; Covers:
;   vaddsubpd/vaddsubps
;   vhaddpd/vhaddps
;   vhsubpd/vhsubps

@stack

[profile]
has avx

[init.reg]
rbx = 0x10050000
rdi = 0x10051000
rsp = 0x10053000

[init.map]
0x10050000 = rw, 16384

[init.mem]
0x10050000 =
  00 00 00 00 00 00 20 40 00 00 00 00 00 00 10 c0
0x10050010 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 f8 3f
0x10050020 =
  00 00 20 41 00 00 00 c1 00 00 60 40 00 00 00 c0
0x10050030 =
  00 00 80 3f 00 00 00 40 00 00 00 bf 00 00 80 40
0x10050040 =
  00 00 00 00 00 00 f8 3f 00 00 00 00 00 00 04 c0
0x10050050 =
  00 00 00 00 00 00 10 40 00 00 00 00 00 00 1c 40
0x10050060 =
  00 00 80 3f 00 00 00 40 00 00 80 40 00 00 00 41
0x10050070 =
  00 00 00 3f 00 00 00 bf 00 00 40 40 00 00 80 bf
0x10050080 =
  00 00 00 00 00 00 24 40 00 00 00 00 00 00 0c 40
0x10050090 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 1c 40
0x100500a0 =
  00 00 10 41 00 00 80 40 00 00 00 c0 00 00 c0 c0
0x100500b0 =
  00 00 80 3f 00 00 c0 3f 00 00 a0 40 00 00 40 c0

[expect.mem]
0x10051000 =
  00 00 00 00 00 00 18 40 00 00 00 00 00 00 04 c0
0x10051010 =
  00 00 10 41 00 00 c0 c0 00 00 80 40 00 00 00 40
0x10051020 =
  00 00 00 00 00 00 f0 bf 00 00 00 00 00 00 26 40
0x10051030 =
  00 00 40 40 00 00 40 41 00 00 00 00 00 00 00 40
0x10051040 =
  00 00 00 00 00 00 1a 40 00 00 00 00 00 00 14 c0
0x10051050 =
  00 00 a0 40 00 00 80 40 00 00 00 bf 00 00 00 41

--------
movupd xmm1, [rbx + 0x000]
movupd xmm2, [rbx + 0x010]
vaddsubpd xmm0, xmm1, xmm2
movupd [rdi + 0x00], xmm0

movdqu xmm4, [rbx + 0x020]
vaddsubps xmm3, xmm4, [rbx + 0x030]
movdqu [rdi + 0x10], xmm3

movupd xmm6, [rbx + 0x040]
movupd xmm7, [rbx + 0x050]
vhaddpd xmm5, xmm6, xmm7
movupd [rdi + 0x20], xmm5

movdqu xmm9, [rbx + 0x060]
vhaddps xmm8, xmm9, [rbx + 0x070]
movdqu [rdi + 0x30], xmm8

movupd xmm11, [rbx + 0x080]
movupd xmm12, [rbx + 0x090]
vhsubpd xmm10, xmm11, xmm12
movupd [rdi + 0x40], xmm10

movdqu xmm14, [rbx + 0x0a0]
vhsubps xmm13, xmm14, [rbx + 0x0b0]
movdqu [rdi + 0x50], xmm13

hlt
