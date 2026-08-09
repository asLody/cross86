--------
pmuludq xmm0, xmm1
pmuludq xmm2, [rax]
addsubps xmm3, xmm4
addsubps xmm5, [rax]
addsubpd xmm6, xmm7
addsubpd xmm8, [rax]
hlt
