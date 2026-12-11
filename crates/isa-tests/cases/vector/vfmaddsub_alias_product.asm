[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 00 00 00 40 00 00 40 40 00 00 80 40 00 00 a0 40 00 00 a0 40 00 00 e0 40 00 00 30 41 00 00 50 41

[expect.mem]
0x10000040 = 00 00 00 41 00 00 c0 41 00 00 20 42 00 00 8c 42 00 00 40 41 00 00 90 41 00 00 40 42 00 00 70 42
--------
vmovups xmm0, [rdi]
vmovups xmm1, [rdi + 0x10]
vmovups xmm2, [rdi]
vfmaddsub213ps xmm0, xmm1, xmm0
vmovups [rdi + 0x40], xmm0
vfmsubadd213ps xmm2, xmm1, xmm2
vmovups [rdi + 0x50], xmm2
hlt
