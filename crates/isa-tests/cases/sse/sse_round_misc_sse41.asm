; Legacy SSE4.1 ROUND* coverage.
; Covers:
;   roundps xmm, xmmm128, imm8
;   roundpd xmm, xmmm128, imm8
;   roundss xmm, xmmm32, imm8
;   roundsd xmm, xmmm64, imm8
;   ldmxcsr m32 (current rounding mode path)

@stack

[init.reg]
rbx = 0x10010000
rdi = 0x10012000
rsp = 0x10013000
mxcsr = 0x00001f80

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  00 00 c0 3f 00 00 c0 bf 00 00 20 40 00 00 20 c0
0x10010010 =
  00 00 c0 3f 00 00 c0 bf 00 00 20 40 00 00 20 c0
0x10010020 =
  00 00 00 00 00 00 f8 3f 00 00 00 00 00 00 f8 bf
0x10010030 =
  00 00 00 00 00 00 f8 3f 00 00 00 00 00 00 f8 bf
0x10010040 =
  00 00 14 41 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x10010050 = u32:0x3fc00000
0x10010060 =
  00 00 00 00 00 80 22 40 00 00 00 00 00 00 1e c0
0x10010070 =
  00 00 00 00 00 00 f8 3f
0x10010080 = u32:0x00005f80
0x10010084 = u32:0x00003f80

[expect.reg]
mxcsr = 0x00003f80

[expect.mem]
0x10012000 =
  00 00 00 40 00 00 00 c0 00 00 00 40 00 00 00 c0
0x10012010 =
  00 00 80 3f 00 00 00 c0 00 00 00 40 00 00 40 c0
0x10012020 =
  00 00 00 40 00 00 80 bf 00 00 40 40 00 00 00 c0
0x10012030 =
  00 00 80 3f 00 00 80 bf 00 00 00 40 00 00 00 c0
0x10012040 =
  00 00 00 40 00 00 80 bf 00 00 40 40 00 00 00 c0
0x10012050 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 c0
0x10012060 =
  00 00 00 00 00 00 f0 3f 00 00 00 00 00 00 00 c0
0x10012070 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 f0 bf
0x10012080 =
  00 00 00 00 00 00 f0 3f 00 00 00 00 00 00 f0 bf
0x10012090 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 f0 bf
0x100120a0 =
  00 00 80 3f 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x100120b0 =
  00 00 00 40 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x100120c0 =
  00 00 00 00 00 00 f0 3f 00 00 00 00 00 00 1e c0
0x100120d0 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 1e c0
; Fast FP does not accumulate masked precision status in MXCSR.
0x100120e0 = u32:0x00005f80
0x100120e4 = u32:0x00003f80

--------
movdqu xmm0, [rbx + 0x000]
roundps xmm0, xmm0, 0x00
movdqu [rdi + 0x000], xmm0

roundps xmm1, [rbx + 0x010], 0x01
movdqu [rdi + 0x010], xmm1

movdqu xmm2, [rbx + 0x000]
roundps xmm2, xmm2, 0x02
movdqu [rdi + 0x020], xmm2

roundps xmm3, [rbx + 0x010], 0x03
movdqu [rdi + 0x030], xmm3

ldmxcsr [rbx + 0x080]
roundps xmm4, [rbx + 0x010], 0x04
movdqu [rdi + 0x040], xmm4

movupd xmm5, [rbx + 0x020]
roundpd xmm5, xmm5, 0x00
movupd [rdi + 0x050], xmm5

roundpd xmm6, [rbx + 0x030], 0x01
movupd [rdi + 0x060], xmm6

movupd xmm7, [rbx + 0x020]
roundpd xmm7, xmm7, 0x02
movupd [rdi + 0x070], xmm7

roundpd xmm8, [rbx + 0x030], 0x03
movupd [rdi + 0x080], xmm8

roundpd xmm9, [rbx + 0x030], 0x04
movupd [rdi + 0x090], xmm9

movdqu xmm10, [rbx + 0x040]
roundss xmm10, [rbx + 0x050], 0x01
movdqu [rdi + 0x0a0], xmm10

movdqu xmm11, [rbx + 0x040]
roundss xmm11, [rbx + 0x050], 0x04
movdqu [rdi + 0x0b0], xmm11

movupd xmm12, [rbx + 0x060]
roundsd xmm12, [rbx + 0x070], 0x03
movupd [rdi + 0x0c0], xmm12

movupd xmm13, [rbx + 0x060]
roundsd xmm13, [rbx + 0x070], 0x04
movupd [rdi + 0x0d0], xmm13

stmxcsr [rdi + 0x0e0]
ldmxcsr [rbx + 0x084]
stmxcsr [rdi + 0x0e4]
hlt
