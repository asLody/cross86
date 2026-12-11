; A 256-bit double-to-float conversion must pack both source halves into XMM.
; The broadcast case also verifies that a tied result cannot clobber a late input.

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 =
  00 00 00 00 00 00 f0 3f
  00 00 00 00 00 00 04 c0
  00 00 00 00 00 00 0a 40
  00 00 00 00 00 00 13 c0

[expect.mem]
0x10000040 =
  00 00 80 3f
  00 00 20 c0
  00 00 50 40
  00 00 98 c0
0x10000060 =
  00 00 80 3f
  00 00 20 c0
  00 00 80 3f
  00 00 20 c0

--------
vmovupd ymm0, [rdi]
vcvtpd2ps xmm1, ymm0
vmovups [rdi + 0x40], xmm1
vbroadcastf128 ymm2, [rdi]
vcvtpd2ps xmm2, ymm2
vmovups [rdi + 0x60], xmm2
hlt
