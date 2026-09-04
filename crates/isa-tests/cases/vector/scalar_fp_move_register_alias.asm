; Register moves preserve source bits, clear YMM upper lanes, and keep aliases separate.
[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 =
  00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f
  10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f

[expect.mem]
0x10000040 =
  00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f
  00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
0x10000060 =
  00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f
  00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
0x10000080 =
  10 11 12 13 14 15 16 17 08 09 0a 0b 0c 0d 0e 0f
0x10000090 =
  08 09 0a 0b 0c 0d 0e 0f 08 09 0a 0b 0c 0d 0e 0f
0x100000a0 =
  00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f
  10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f

--------
vmovdqu ymm0, [rdi]
vmovdqu ymm1, ymm0
vmovsd xmm1, xmm0, xmm0
vmovss xmm2, xmm0, xmm0
vmovdqu [rdi+0x40], ymm1
pxor xmm1, xmm1
vmovdqu [rdi+0x60], ymm2
vmovdqu [rdi+0xa0], ymm0

vmovdqu xmm4, [rdi+0x10]
vmovsd xmm3, xmm0, xmm4
vmovdqu [rdi+0x80], xmm3

pextrq rax, xmm0, 1
pinsrq xmm0, rax, 0
vmovdqu [rdi+0x90], xmm0
hlt
