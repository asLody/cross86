--------
psignb xmm0, xmm1
psignb xmm2, [rax]
psignw xmm3, xmm4
psignd xmm5, [rax]
palignr xmm6, xmm7, 5
palignr xmm8, [rax], 20
palignr xmm9, xmm10, 40
hlt
