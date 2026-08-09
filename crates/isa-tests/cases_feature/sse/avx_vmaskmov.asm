; AVX masked vector memory operations.
; Inactive loads must produce zero and inactive stores must not touch memory.

@stack

[profile]
has avx

[init.reg]
rbx = 0x10100000
rdi = 0x10101000
rsp = 0x10103000

[init.map]
0x10100000 = rw, 16384

[init.mem]
0x10100000 =
  01 00 00 00 02 00 00 00 03 00 00 00 04 00 00 00
  05 00 00 00 06 00 00 00 07 00 00 00 08 00 00 00
0x10100040 =
  00 00 00 80 00 00 00 00 ff ff ff ff ff ff ff 7f
  00 00 00 00 00 00 00 80 01 00 00 00 ff ff ff ff
0x10100060 =
  00 00 00 00 00 00 00 80 00 00 00 00 00 00 00 00
  ff ff ff ff ff ff ff ff 01 00 00 00 00 00 00 00
0x10101020 =
  aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa
0x10101060 =
  aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa
0x101010a0 =
  aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa
  aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa
0x101010e0 =
  aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa
  aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa

[expect.mem]
0x10101000 =
  01 00 00 00 00 00 00 00 03 00 00 00 00 00 00 00
0x10101020 =
  01 00 00 00 aa aa aa aa 03 00 00 00 aa aa aa aa
0x10101040 =
  01 00 00 00 02 00 00 00 00 00 00 00 00 00 00 00
0x10101060 =
  01 00 00 00 02 00 00 00 aa aa aa aa aa aa aa aa
0x10101080 =
  01 00 00 00 00 00 00 00 03 00 00 00 00 00 00 00
  00 00 00 00 06 00 00 00 00 00 00 00 08 00 00 00
0x101010a0 =
  01 00 00 00 aa aa aa aa 03 00 00 00 aa aa aa aa
  aa aa aa aa 06 00 00 00 aa aa aa aa 08 00 00 00
0x101010c0 =
  01 00 00 00 02 00 00 00 00 00 00 00 00 00 00 00
  05 00 00 00 06 00 00 00 00 00 00 00 00 00 00 00
0x101010e0 =
  01 00 00 00 02 00 00 00 aa aa aa aa aa aa aa aa
  05 00 00 00 06 00 00 00 aa aa aa aa aa aa aa aa

--------
vmovdqu xmm1, [rbx + 0x40]
vmaskmovps xmm0, xmm1, [rbx]
vmovdqu [rdi], xmm0
vmovdqu xmm2, [rbx]
vmaskmovps [rdi + 0x20], xmm1, xmm2

vmovdqu xmm3, [rbx + 0x60]
vmaskmovpd xmm4, xmm3, [rbx]
vmovdqu [rdi + 0x40], xmm4
vmaskmovpd [rdi + 0x60], xmm3, xmm2

vmovdqu ymm5, [rbx + 0x40]
vmaskmovps ymm6, ymm5, [rbx]
vmovdqu [rdi + 0x80], ymm6
vmovdqu ymm7, [rbx]
vmaskmovps [rdi + 0xa0], ymm5, ymm7

vmovdqu ymm8, [rbx + 0x60]
vmaskmovpd ymm9, ymm8, [rbx]
vmovdqu [rdi + 0xc0], ymm9
vmaskmovpd [rdi + 0xe0], ymm8, ymm7

hlt
