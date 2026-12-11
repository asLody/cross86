; VTEST examines only lane sign bits and combines both 128-bit halves.
; Covers: vtestps_ymm_ymmm256, vtestpd_ymm_ymmm256

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 128

[init.mem]
0x10000000 = 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
0x10000010 = 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 80
0x10000020 = 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
0x10000030 = 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 80
0x10000040 = 00 00 00 00 00 00 00 80 00 00 00 00 00 00 00 00
0x10000050 = 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00

[expect.reg]
r8 = 1
r9 = 0x40
r10 = 1

--------
vmovdqu ymm0, [rdi]
vmovdqu ymm1, [rdi + 32]
vtestpd ymm0, ymm1
pushfq
pop r8
and r8d, 0x41

vmovdqu ymm1, [rdi + 64]
vtestpd ymm0, ymm1
pushfq
pop r9
and r9d, 0x41

vtestps ymm0, [rdi + 32]
pushfq
pop r10
and r10d, 0x41
hlt
