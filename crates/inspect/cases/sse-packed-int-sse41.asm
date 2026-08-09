--------
pblendvb xmm1, xmm2
blendvps xmm3, [rax]
blendvpd xmm4, xmm5
pblendw xmm6, [rax], 0xB2
pblendw xmm6, xmm7, 0x0F
pblendw xmm8, xmm9, 0xF0
pblendw xmm10, xmm11, 0x33
pblendw xmm12, xmm13, 0xCC
pcmpgtq xmm7, xmm8
pminsb xmm9, [rax]
pminsd xmm10, xmm11
pminuw xmm12, [rax]
pminud xmm13, xmm14
pmaxsb xmm15, [rax]
pmaxsd xmm1, xmm2
pmaxuw xmm3, [rax]
pmaxud xmm4, xmm5
pmuldq xmm6, [rax]
pmulld xmm7, xmm8
hlt
