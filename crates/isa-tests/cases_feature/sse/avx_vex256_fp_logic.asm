; AVX VEX.256 floating-point, convert, and logic coverage.
; Uses XMM alias stores to verify the low 128-bit half while backend tests
; check full-YMM architectural state.

@stack

[profile]
has avx

[init.reg]
rbx = 0x10080000
rdi = 0x10081000
rsp = 0x10083000

[init.map]
0x10080000 = rw, 16384

[init.mem]
0x10080000 =
  01 00 00 00 fe ff ff ff 03 00 00 00 fc ff ff ff
  05 00 00 00 fa ff ff ff 07 00 00 00 f8 ff ff ff
0x10080020 =
  00 00 e0 3f 00 00 10 c0 00 00 60 40 00 00 98 c0
  00 00 a0 40 00 00 c0 c0 00 00 e0 40 00 00 00 c1
0x10080040 =
  00 00 80 40 00 00 10 41 00 00 80 41 00 00 c8 41
  00 00 10 42 00 00 44 42 00 00 80 42 00 00 a2 42
0x10080060 =
  00 00 00 00 00 00 f4 3f 00 00 00 00 00 00 1a c0
  00 00 00 00 00 80 25 40 00 00 00 00 00 40 34 c0
0x10080080 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 00
  00 00 00 00 00 00 69 40 00 00 00 00 00 00 3e c0
0x100800a0 =
  00 00 80 3f 00 00 00 c0 00 00 40 40 00 00 80 c0
  00 00 a0 40 00 00 c0 c0 00 00 e0 40 00 00 00 c1
0x100800c0 =
  00 00 80 3f 00 00 00 c0 00 00 40 40 00 00 80 c0
  00 00 a0 40 00 00 c0 c0 00 00 e0 40 00 00 00 c1
0x100800e0 =
  01 00 00 00 02 00 00 00 03 00 00 00 04 00 00 00
  05 00 00 00 06 00 00 00 07 00 00 00 08 00 00 00
0x10080100 =
  0a 00 00 00 14 00 00 00 1e 00 00 00 28 00 00 00
  32 00 00 00 3c 00 00 00 46 00 00 00 50 00 00 00

[expect.mem]
0x10081000 =
  00 00 80 3f 00 00 00 c0 00 00 40 40 00 00 80 c0
0x10081010 =
  00 00 80 3f 00 00 00 c0 00 00 40 40 00 00 80 c0
0x10081020 =
  00 00 00 40 00 00 40 40 00 00 80 40 00 00 a0 40
0x10081030 =
  00 00 40 40 00 00 80 3f 00 00 e0 40 00 00 80 3f
0x10081040 =
  00 00 00 40 00 00 c0 c0 00 00 40 41 00 00 a0 c1
0x10081050 =
  00 00 00 40 00 00 40 40 00 00 80 40 00 00 a0 40
0x10081060 =
  00 00 80 3f 00 00 00 c0 00 00 40 40 00 00 80 c0
0x10081070 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 18 c0
0x10081080 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 18 c0
0x10081090 =
  01 00 00 00 fe ff ff ff 03 00 00 00 fc ff ff ff
0x100810a0 =
  01 00 00 00 fe ff ff ff 03 00 00 00 fc ff ff ff
0x100810b0 =
  00 00 00 00 02 00 00 00 00 00 00 00 00 00 00 00

--------
vcvtdq2ps ymm1, [rbx + 0x000]
movdqu [rdi + 0x00], xmm1

vroundps ymm2, [rbx + 0x020], 3
movdqu [rdi + 0x10], xmm2

vsqrtps ymm3, [rbx + 0x040]
movdqu [rdi + 0x20], xmm3

vaddps ymm4, ymm2, ymm3
movdqu [rdi + 0x30], xmm4

vmulps ymm5, ymm2, ymm3
movdqu [rdi + 0x40], xmm5

vsubps ymm6, ymm4, ymm2
movdqu [rdi + 0x50], xmm6

vdivps ymm7, ymm5, ymm3
movdqu [rdi + 0x60], xmm7

vroundpd ymm8, [rbx + 0x060], 2
movupd [rdi + 0x70], xmm8

vminpd ymm9, ymm8, [rbx + 0x080]
movupd [rdi + 0x80], xmm9

vcvtps2dq ymm10, [rbx + 0x0a0]
movdqu [rdi + 0x90], xmm10

vcvttps2dq ymm11, [rbx + 0x0c0]
movdqu [rdi + 0xa0], xmm11

vpshufd ymm12, [rbx + 0x0e0], 0x1b
vpermilps ymm13, [rbx + 0x100], 0x93
vandps ymm14, ymm12, ymm13
movdqu [rdi + 0xb0], xmm14

hlt
