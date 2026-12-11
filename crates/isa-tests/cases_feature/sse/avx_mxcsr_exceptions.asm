[profile]
has avx

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = u32:0x1f80

[expect.reg]
mxcsr = 0x1f81

[expect.mem]
0x10000004 = u32:0x1f81
0x10000008 = u32:0x1f80

--------
vldmxcsr [rdi]
vxorps ymm0, ymm0, ymm0
vdivps ymm1, ymm0, ymm0
vstmxcsr [rdi + 4]
vldmxcsr [rdi]
vstmxcsr [rdi + 8]
vdivsd xmm2, xmm0, xmm0
hlt
