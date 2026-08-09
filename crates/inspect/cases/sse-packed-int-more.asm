--------
paddb xmm0, xmm1
paddw xmm2, [rax]
paddd xmm3, xmm4
psubb xmm5, [rax]
psubw xmm6, xmm7
psubd xmm8, [rax]
pshufb xmm9, xmm10
pshufb xmm11, [rax]
pmulhrsw xmm12, xmm13
pmulhrsw xmm14, [rax]
pabsb xmm15, xmm0
pabsw xmm1, [rax]
pabsd xmm2, xmm3
hlt
