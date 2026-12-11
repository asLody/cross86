[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 00 00 80 3f 00 00 00 40 00 00 40 40 00 00 c0 7f 00 00 80 3f 00 00 00 40 00 00 40 40 00 00 00 00 00 00 80 40 00 00 a0 40 00 00 c0 40 00 00 80 7f 00 00 00 00 00 00 08 40 00 00 00 00 00 00 f8 7f

[expect.mem]
0x10000040 = 00 00 60 41 00 00 60 41 00 00 60 41 00 00 60 41 00 00 00 42 00 00 00 42 00 00 00 42 00 00 00 42 00 00 00 42 00 00 00 42 00 00 00 42 00 00 00 42 00 00 00 00 00 00 22 40 00 00 00 00 00 00 22 40
--------
movups xmm0, [rdi]
dpps xmm0, xmm0, 0x7f
movups [rdi + 0x40], xmm0
movups xmm0, [rdi + 0x10]
movups xmm1, [rdi + 0x20]
dpps xmm0, xmm1, 0x7f
movups [rdi + 0x50], xmm0
vmovups xmm0, [rdi + 0x10]
vmovups xmm1, [rdi + 0x20]
vdpps xmm1, xmm0, xmm1, 0x7f
vmovups [rdi + 0x60], xmm1
movupd xmm2, [rdi + 0x30]
dppd xmm2, xmm2, 0x13
movupd [rdi + 0x70], xmm2
hlt
