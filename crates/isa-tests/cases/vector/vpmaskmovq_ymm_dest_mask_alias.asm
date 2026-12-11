; VPMASKMOVQ zeros the destination before loading selected lanes.
; When dest==mask and the high-half mask is already live in a host vreg
; from an earlier YMM write in the same unit, dest must not reuse that
; register or the high-half predicate is cleared and both high qwords
; become zero.
;
; Covers: vmovdqu_ymm_m256, vpmaskmovq_ymm_ymm_m256, vmovdqu_m256_ymm

[init.reg]
rdi = 0x10000000
rsi = 0x10000040

[init.map]
0x10000000 = rw, 256

[init.mem]
0x10000000 =
  00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 80
  00 00 00 00 00 00 00 80 00 00 00 00 00 00 00 00
0x10000020 =
  11 11 11 11 11 11 11 11 22 22 22 22 22 22 22 22
  33 33 33 33 33 33 33 33 44 44 44 44 44 44 44 44

[expect.mem]
0x10000040 =
  00 00 00 00 00 00 00 00 22 22 22 22 22 22 22 22
  33 33 33 33 33 33 33 33 00 00 00 00 00 00 00 00

--------
vmovdqu ymm0, [rdi]
vpmaskmovq ymm0, ymm0, [rdi + 0x20]
vmovdqu [rsi], ymm0
hlt
