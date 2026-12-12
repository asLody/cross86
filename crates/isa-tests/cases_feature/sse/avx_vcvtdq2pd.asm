; Widen signed dwords from memory and an overlapping XMM source.

@stack

[profile]
has avx

[init.reg]
rdi = 0x10081000
rsp = 0x10083000

[init.map]
0x10080000 = rw, 16384

[init.mem]
0x10081000 =
  01 00 00 00 fe ff ff ff 03 00 00 00 fc ff ff ff
  00 00 00 80 ff ff ff 7f ff ff ff ff 00 00 00 00

[expect.mem]
0x10081020 =
  00 00 00 00 00 00 f0 3f 00 00 00 00 00 00 00 c0
  00 00 00 00 00 00 08 40 00 00 00 00 00 00 10 c0
0x10081040 =
  00 00 00 00 00 00 e0 c1 00 00 c0 ff ff ff df 41
  00 00 00 00 00 00 f0 bf 00 00 00 00 00 00 00 00

--------
vcvtdq2pd ymm0, [rdi]
vmovdqu [rdi + 0x20], ymm0
vmovdqu xmm1, [rdi + 0x10]
vcvtdq2pd ymm1, xmm1
vmovdqu [rdi + 0x40], ymm1
hlt
