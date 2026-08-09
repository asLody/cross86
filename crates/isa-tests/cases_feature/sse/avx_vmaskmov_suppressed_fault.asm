; A masked-off VMASKMOV lane must not access its address.
; The null source/destination would fault if lowering touched any lane.

@stack

[profile]
has avx

[init.reg]
rbx = 0
rsi = 0x10110000
rdi = 0x10111000
rsp = 0x10113000

[init.map]
0x10110000 = rw, 16384

[init.mem]
0x10110000 =
  00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
  00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
0x10110020 =
  01 00 00 00 02 00 00 00 03 00 00 00 04 00 00 00
  05 00 00 00 06 00 00 00 07 00 00 00 08 00 00 00

[expect.mem]
0x10111000 =
  00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
  00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
  00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
  00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00

--------
vmovdqu ymm1, [rsi]
vmovdqu ymm2, [rsi + 0x20]

vmaskmovps xmm0, xmm1, [rbx]
vmovdqu [rdi], xmm0
vmaskmovpd xmm3, xmm1, [rbx]
vmovdqu [rdi + 0x10], xmm3
vmaskmovps [rbx], xmm1, xmm2
vmaskmovpd [rbx], xmm1, xmm2

vmaskmovps ymm4, ymm1, [rbx]
vmovdqu [rdi + 0x20], ymm4
vmaskmovpd ymm5, ymm1, [rbx]
vmovdqu [rdi + 0x40], ymm5
vmaskmovps [rbx], ymm1, ymm2
vmaskmovpd [rbx], ymm1, ymm2

hlt
