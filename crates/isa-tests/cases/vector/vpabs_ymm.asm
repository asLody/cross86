; Packed absolute value must process both 128-bit halves of a YMM operand.
; Covers: vpabsb_ymm_ymmm256, vpabsw_ymm_ymmm256, vpabsd_ymm_ymmm256.

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 =
  80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f
  90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f

[expect.mem]
0x10000040 =
  80 7f 7e 7d 7c 7b 7a 79 78 77 76 75 74 73 72 71
  70 6f 6e 6d 6c 6b 6a 69 68 67 66 65 64 63 62 61
0x10000060 =
  80 7e 7e 7c 7c 7a 7a 78 78 76 76 74 74 72 72 70
  70 6e 6e 6c 6c 6a 6a 68 68 66 66 64 64 62 62 60
0x10000080 =
  80 7e 7d 7c 7c 7a 79 78 78 76 75 74 74 72 71 70
  70 6e 6d 6c 6c 6a 69 68 68 66 65 64 64 62 61 60

--------
vmovdqu ymm0, [rdi]
vpabsb ymm1, ymm0
vpabsw ymm2, ymm0
vpabsd ymm3, ymm0
vmovdqu [rdi + 0x40], ymm1
vmovdqu [rdi + 0x60], ymm2
vmovdqu [rdi + 0x80], ymm3
hlt
