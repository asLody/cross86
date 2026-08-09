--------
dpps xmm0, xmm1, 0xFF
dpps xmm2, [rax], 0x21
dpps xmm3, xmm1, 0xE4
dpps xmm4, [rax], 0x3A
dpps xmm5, xmm1, 0x00
dppd xmm6, xmm7, 0xFF
dppd xmm8, [rax], 0x11
dppd xmm9, xmm7, 0x22
dppd xmm10, xmm7, 0x00
mpsadbw xmm11, xmm12, 0
mpsadbw xmm13, [rax], 7
mpsadbw xmm14, xmm12, 4
hlt
