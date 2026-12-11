[init.reg]
rdi = 0x10000000
rax = 0x40000000
rcx = 7

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 00 00 00 40 00 00 40 40 00 00 80 40 00 00 a0 40 00 00 a0 40 00 00 e0 40 00 00 30 41 00 00 50 41 00 00 c8 42 00 00 48 43 00 00 96 43 00 00 c8 43 00 00 80 41 00 00 e0 40 00 00 30 41 00 00 50 41

[expect.mem]
0x10000040 = 00 00 4d 43 00 00 00 00 00 00 00 00 00 00 00 00 00 00 e0 40 00 00 00 00 00 00 00 00 00 00 00 00 00 00 80 40 00 00 00 00 00 00 00 00 00 00 00 00 00 00 c8 42 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 30 40 00 00 00 00 00 00 00 00 00 00 80 40 00 00 00 00 00 00 00 00 00 00 00 00
--------
vmovups xmm1, [rdi + 0x10]
vmovups xmm2, [rdi + 0x20]
vmovd xmm0, eax
vfmadd132ss xmm0, xmm1, xmm2
vmovups [rdi + 0x40], xmm0
vmovups xmm0, [rdi]
vmovss xmm1, dword [rdi + 0x30]
vcvtsi2ss xmm0, xmm1, ecx
vmovups [rdi + 0x50], xmm0
vmovups xmm0, [rdi]
vmovss xmm1, dword [rdi + 0x30]
vsqrtss xmm0, xmm1, xmm1
vmovups [rdi + 0x60], xmm0
vmovups xmm0, [rdi]
vmovss xmm1, dword [rdi + 0x30]
vroundss xmm0, xmm1, xmm2, 1
vmovups [rdi + 0x70], xmm0
vmovups xmm0, [rdi]
vmovss xmm1, dword [rdi + 0x30]
vcvtss2sd xmm0, xmm1, xmm1
vmovups [rdi + 0x80], xmm0
vmovups xmm0, [rdi + 0x30]
vmovss xmm1, dword [rdi + 0x30]
vsqrtss xmm0, xmm1, xmm0
vmovups [rdi + 0x90], xmm0
hlt
